# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.
"""CPU tests for the gate; no torch, TE, or PPU required."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GATE = load_module("rtc_gate", ROOT / ".github/scripts/rtc_grouped_gemm_gate.py")
REPLAY = load_module("replay_tag", ROOT / "benchmarks/gemm/replay_tag.py")
CASES = GATE.load_cases(GATE.DEFAULT_CASES)


def test_case_inventory():
    fields = [REPLAY.parse_tag(tag)[1] for tag in CASES]
    assert {"NT", "NN"}.issubset(f["layout"] for f in fields)
    assert any(f["k"] == "512" and f["n"] == "2048" for f in fields)
    assert any(f["k"] == "3072" for f in fields)
    assert any(f["layout"] == "NT" and f["m"].startswith("[") and f["k"] == "768" for f in fields)


@pytest.mark.parametrize("tag", [
    *CASES,
    pytest.param(
        "[TE] --format=GroupedGemmRtc,data_type:bf16,groups:3,layout:TN,"
        "m:64,n:32,k:[8,32,16],tile:256x256x64s3,accumulate:0,gpu:0",
        id="ragged-k-wgrad",
    ),
])
def test_operand_mapping(tag):
    _, f = REPLAY.parse_tag(tag)
    layout, a, b, outputs, splits, single = REPLAY.rtc_operand_specs(f)
    groups = int(f["groups"])
    assert len(a) == len(b) == len(outputs) == len(splits) == groups
    for index in range(groups):
        # Reconstruct the 2D lhs @ rhs shapes to check that GEMM axes are not swapped.
        lhs = b[index][::-1] if layout == "NT" else b[index]
        rhs = a[index][::-1] if layout == "TN" else a[index]
        assert lhs[1] == rhs[0]
        assert outputs[index] == (lhs[0], rhs[1])
    assert single == (f["layout"] != "TN")
    assert layout == {"NT": "TN", "TN": "NT", "NN": "NN"}[f["layout"]]
    axis = "k" if f["layout"] == "TN" else "m"
    assert splits == REPLAY.extent(f[axis]) * (groups if not f[axis].startswith("[") else 1)


def test_scalar_and_invalid_split():
    _, f = REPLAY.parse_tag(CASES[0])
    f.update(layout="TN", m="2048", k="1536")
    assert REPLAY.rtc_operand_specs(f)[-2] == [1536] * 16
    f["m"] = "[2048]"
    with pytest.raises(ValueError, match="16"):
        REPLAY.rtc_operand_specs(f)


@pytest.mark.parametrize(
    "subject,labels,manual,expected",
    [
        ("perf(gemm): optimize", [], False, "perf"),
        ("[perf:890p] optimize", [], False, "perf"),
        ("refactor: cleanup", [], False, "refactor"),
        ("[refactor] cleanup", [], False, "refactor"),
        ("fix: correct output", [], False, "advisory"),
        ("fix: correct output", ["perf"], False, "perf"),
        ("docs: description", ["refactor"], False, "refactor"),
        ("docs: description", [], True, "enforced"),
    ],
)
def test_policy(subject, labels, manual, expected):
    assert GATE.policy_for(subject, labels, manual) == expected


@pytest.mark.parametrize(
    "path,expected",
    [
        ("transformer_engine/common/gemm/rtc/cutlass_grouped_gemm.cu", True),
        ("transformer_engine/common/gemm/actlize_overlay/include/cutlass/a.hpp", True),
        ("transformer_engine/common/CMakeLists.txt", True),
        ("transformer_engine/pytorch/csrc/extensions/gemm.cpp", True),
        ("build_tools/build_ext.py", True),
        ("3rdparty/actlize", True),
        ("benchmarks/gemm/replay_tag.py", True),
        ("transformer_engine/common/util/rtc.h", True),
        ("transformer_engine/common/gemm/cutlass_grouped_gemm_rtc.cu", True),
        ("transformer_engine/common/gemm/ppu_adaptive_tile.hpp", True),
        ("transformer_engine/pytorch/cpp_extensions/gemm.py", True),
        ("3rdparty/cudafy-for-sail", True),
        ("qa/L0_pytorch_grouped_gemm_rtc/test.sh", True),
        (".github/workflows/ppu-890-rtc-grouped-gemm-gate.yml", True),
        ("docs/installation.rst", False),
        ("docs/transformer_engine/common/util/rtc.h", False),
        ("transformer_engine/common/gemm/cublaslt_gemm.cu", False),
        ("transformer_engine/common/normalization/rtc_dispatch.cpp", False),
        ("transformer_engine/common/util/logging.h", False),
        ("transformer_engine/pytorch/csrc/extensions/attention.cpp", False),
        ("transformer_engine/pytorch/cpp_extensions/normalization.py", False),
        ("build_tools/jax.py", False),
        ("3rdparty/nccl", False),
        ("benchmarks/gemm/benchmark_gemm.py", False),
        ("transformer_engine/pytorch/cpp_extensions/gemm.py.bak", False),
        ("transformer_engine/pytorch/attention/dot_product_attention.py", False),
    ],
)
def test_scope(path, expected):
    assert bool(GATE.SCOPE.search(path)) == expected


def workflow_config(name="ppu-890-rtc-grouped-gemm-gate"):
    import yaml

    return yaml.load(
        (ROOT / ".github/workflows" / f"{name}.yml").read_text(),
        Loader=yaml.BaseLoader,
    )


@pytest.mark.parametrize(
    "name,benchmark,publisher",
    [
        ("ppu-890-rtc-grouped-gemm-gate", "gate", "publish"),
        ("ppu-890-mega-moe-replay", "replay", "publish"),
        ("ppu-build-890", "qwen-ep16", "publish-ep16"),
    ],
)
def test_fork_pr_runs_benchmark_without_publishing(name, benchmark, publisher):
    workflow = workflow_config(name)
    assert "pull_request" in workflow["on"] and "pull_request_target" not in workflow["on"]
    job = workflow["jobs"][benchmark]
    assert "if" not in job  # GitHub applies the repository's fork approval policy.
    assert job.get("permissions", workflow["permissions"]) == {"contents": "read"}
    assert job["steps"][0]["with"]["persist-credentials"] == "false"

    publish = workflow["jobs"][publisher]
    assert publish["needs"] == benchmark
    assert "github.event_name == 'pull_request'" in publish["if"]
    assert "github.event.pull_request.head.repo.full_name == github.repository" in publish["if"]


def test_workflow_paths_match_scope():
    workflow = workflow_config()
    trigger = workflow["on"]["pull_request"]
    assert trigger["branches"] == ["main"]
    assert set(trigger["paths"]) == set(GATE.SCOPE_PATHS)
    assert len(trigger["paths"]) == len(GATE.SCOPE_PATHS)
    assert "workflow_dispatch" in workflow["on"]
    assert "push" not in workflow["on"] and "schedule" not in workflow["on"]
    assert {"edited", "labeled", "unlabeled", "synchronize"} <= set(trigger["types"])
    for pattern in trigger["paths"]:
        assert GATE.SCOPE.fullmatch(pattern.replace("**", "a/b").replace("*", "a"))
    scope = next(step for step in workflow["jobs"]["gate"]["steps"] if step.get("id") == "scope")
    assert "run = manual or any(gate.SCOPE.search(path) for path in changed)" in scope["run"]


def test_workflow_installs_cpu_build_tools():
    steps = workflow_config()["jobs"]["gate"]["steps"]
    install = next(step for step in steps if step.get("name") == "Install CPU build tools")
    validate = next(step for step in steps if "pytest -q" in step.get("run", ""))
    assert steps.index(install) < steps.index(validate)
    assert "sudo -n apt-get install -y --no-install-recommends cmake g++" in install["run"]
    assert "cmake --version" in install["run"] and "c++ --version" in install["run"]


@pytest.mark.parametrize(
    "result,report,charts,error",
    [
        ("failure", True, False, None),
        ("success", True, False, "Successful comparison table has no stage charts"),
        ("success", True, True, None),
        ("failure", True, True, None),
        ("failure", False, False, None),
        ("success", False, False, "Successful replay is missing its report"),
    ],
)
def test_mega_moe_publisher_failed_replay(result, report, charts, error):
    import quickjs
    import yaml

    workflow = yaml.load(
        (ROOT / ".github/workflows/publish-mega-moe-report.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    script = workflow["jobs"]["publish"]["steps"][-1]["with"]["script"]
    vm = quickjs.Context()
    vm.eval("const scenario = " + json.dumps(dict(result=result, report=report, charts=charts)) + ";")
    vm.eval(
        r"""
        const calls = [], failures = [], notices = [];
        let done = false, failure = null;
        const context = {serverUrl: 'https://github.com', repo: {owner: 'owner', repo: 'repo'},
                         runId: 123};
        const process = {env: {REPORT_DIR: '/report', REPORT: 'replay', PR_NUMBER: '38',
                              PR_AUTHOR: 'author', HEAD_SHA: 'abcdef123456',
                              GITHUB_RUN_ATTEMPT: '2', REPLAY_RESULT: scenario.result}};
        const fs = {
            existsSync: () => scenario.report,
            readdirSync: () => scenario.charts ? ['stages-test.png'] : [],
            readFileSync: path => path.endsWith('.md') ? 'Replay report' : {
                length: 8, subarray: () => ({toString: () => '89504e470d0a1a0a'}),
                toString: () => 'iVBORw0KGgo='
            }
        };
        const require = name => {if (name !== 'fs') throw new Error(name); return fs;};
        const core = {notice: message => notices.push(message),
                      setFailed: message => failures.push(message),
                      summary: {addRaw: body => ({write: async () => calls.push({name: 'summary', body})})}};
        const issues = {listComments: 'list',
                        createComment: async args => calls.push({name: 'comment', ...args})};
        const repos = {createOrUpdateFileContents: async args => {
            calls.push({name: 'image', ...args});
            return {data: {commit: {sha: 'image-commit'}}};
        }};
        const github = {rest: {issues, repos}, paginate: async () => []};
        """
    )
    vm.eval(
        "(async () => {\n"
        + script
        + "\n})().then(() => done = true, error => {failure = String(error); done = true;});"
    )
    for _ in range(100):
        if not vm.execute_pending_job():
            break
    assert vm.eval("done")
    calls = json.loads(vm.eval("JSON.stringify(calls)"))
    assert not json.loads(vm.eval("JSON.stringify(failures)"))
    if error:
        assert error in vm.eval("failure")
        assert not calls
        return
    assert vm.eval("failure") is None
    if not report:
        assert not calls and json.loads(vm.eval("JSON.stringify(notices)"))
        return
    comment = next(call for call in calls if call["name"] == "comment")
    assert comment["issue_number"] == 38
    assert "Replay report" in comment["body"] and "actions/runs/123" in comment["body"]
    assert ("Replay did not complete" in comment["body"]) == (not charts)
    assert any(call["name"] == "image" for call in calls) == charts


def api_payload(tag, latency, api="ordinary", samples=5):
    kernel = f"nvte_grouped_gemm3_{api}"
    if "n_expand:4" in tag.split(","):
        kernel += "_ne4"
    if api == "ordinary" and "indexed_wgrad:1" in tag.split(","):
        kernel += "_indexed_wgrad"
    return {
        "tag": tag,
        "api": api,
        "median_us": latency,
        "samples_us": [latency] * samples,
        "e2e_us": latency,
        "e2e_samples_us": [latency] * samples,
        "max_relative_error": 0.001,
        "kernels": [kernel],
        "device": "ZW-M890P",
        "device_uuid": "test-ppu-0",
        "capability": [8, 9],
        "torch": "2.11",
        "te_path": "/venv/transformer_engine/__init__.py",
    }


def payload(times):
    return {
        "case_digest": hashlib.sha256("\n".join(CASES).encode()).hexdigest(),
        "settings": {"iters": 20, "samples": 5, "warmup": 5},
        "errors": [],
        "results": [
            {
                "id": i + 1,
                "ordinary": api_payload(tag, t),
                "grouped_tensor": api_payload(tag, t, "grouped_tensor"),
            }
            for i, (tag, t) in enumerate(zip(CASES, times))
        ],
    }


def test_no_regression_hidden_by_geomean():
    base = payload([100.0] * len(CASES))
    head = payload([50.0] * (len(CASES) - 1) + [106.0])
    rows = GATE.compare(CASES, [(base, head)] * 4, 0.05)
    assert sum(row["regression"] for row in rows) == 1
    assert rows[-1]["regression"]


def test_paired_sweep_median_and_boundary():
    base = payload([100.0] * len(CASES))
    heads = [payload([t] * len(CASES)) for t in (104.0, 105.0, 105.0, 300.0)]
    rows = GATE.compare(CASES, [(base, h) for h in heads], 0.05)
    assert rows[0]["ordinary_ratio"] == pytest.approx(1.05)
    assert not any(row["regression"] for row in rows)


@pytest.mark.parametrize(
    "corruption", ["missing", "errors", "tag", "nan", "zero", "device", "device_uuid", "digest", "settings"]
)
def test_fail_closed(corruption):
    base, head = payload([100.0] * len(CASES)), payload([100.0] * len(CASES))
    if corruption == "missing":
        head["results"].pop()
    elif corruption == "errors":
        head["errors"] = ["RTC fallback"]
    elif corruption == "tag":
        head["results"][0]["ordinary"]["tag"] = "wrong"
    elif corruption in ("nan", "zero"):
        head["results"][0]["ordinary"]["median_us"] = float("nan") if corruption == "nan" else 0
    elif corruption in ("device", "device_uuid"):
        head["results"][0]["ordinary"][corruption] = "other"
    elif corruption == "digest":
        head["case_digest"] = "old case list"
    else:
        head["settings"]["iters"] = 1
    with pytest.raises(ValueError):
        GATE.compare(CASES, [(base, head)], 0.05)


@pytest.mark.parametrize(
    "policy,expected", [("advisory", 0), ("perf", 2), ("refactor", 2), ("enforced", 2)]
)
def test_report_exit_codes(tmp_path, policy, expected):
    for arm, times in (("base", [100.0] * len(CASES)), ("head", [106.0] * len(CASES))):
        directory = tmp_path / arm / "sweep-0"
        directory.mkdir(parents=True)
        (directory / "results.json").write_text(json.dumps(payload(times)))
    args = argparse.Namespace(
        output=str(tmp_path),
        cases=GATE.DEFAULT_CASES,
        sweeps=1,
        tolerance=0.05,
        policy=policy,
        base_sha="base",
        head_sha="head",
    )
    assert GATE.report(args) == expected
    assert json.loads((tmp_path / "gate.json").read_text())["verdict"] == "REGRESSION"
    assert f"{len(CASES)}/{len(CASES)}" in (tmp_path / "gate.md").read_text()
    # Missing or invalid measurements must fail even on changes unrelated to performance.
    args.sweeps = 2
    assert GATE.report(args) == 3


@pytest.mark.parametrize(
    "head_time,missing,expected,verdict",
    [(100.0, False, 0, "PASS"), (106.0, False, 2, "REGRESSION"), (100.0, True, 3, "ERROR")],
)
def test_report_readonly_input(tmp_path, monkeypatch, head_time, missing, expected, verdict):
    measurements = tmp_path / "nas"
    output = tmp_path / "runner" / "report"
    for arm, time in (("base", 100.0), ("head", head_time)):
        directory = measurements / arm / "sweep-0"
        directory.mkdir(parents=True)
        if not (missing and arm == "head"):
            (directory / "results.json").write_text(json.dumps(payload([time] * len(CASES))))
    before = {p: p.read_bytes() for p in measurements.rglob("*.json")}
    original_open, original_mkdir = Path.open, Path.mkdir

    # Enforce read-only behavior even as root, where chmod alone would not suffice.
    def readonly_open(path, mode="r", *args, **kwargs):
        if path.is_relative_to(measurements) and any(flag in mode for flag in "wax+"):
            raise PermissionError(f"Read-only NAS: {path}")
        return original_open(path, mode, *args, **kwargs)

    def readonly_mkdir(path, *args, **kwargs):
        if path.is_relative_to(measurements):
            raise PermissionError(f"Read-only NAS: {path}")
        return original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", readonly_open)
    monkeypatch.setattr(Path, "mkdir", readonly_mkdir)
    args = argparse.Namespace(
        input=str(measurements),
        output=str(output),
        cases=GATE.DEFAULT_CASES,
        sweeps=1,
        tolerance=0.05,
        policy="enforced",
        base_sha="base",
        head_sha="head",
    )
    assert GATE.report(args) == expected
    assert json.loads((output / "gate.json").read_text())["verdict"] == verdict
    assert verdict in (output / "gate.md").read_text()
    assert {p: p.read_bytes() for p in measurements.rglob("*.json")} == before
    assert not (measurements / "gate.json").exists()


@pytest.mark.parametrize("separate_input", [False, True])
def test_report_cli_input_compatibility(tmp_path, separate_input):
    output = tmp_path / "report"
    measurements = tmp_path / "nas" if separate_input else output
    for arm in ("base", "head"):
        directory = measurements / arm / "sweep-0"
        directory.mkdir(parents=True)
        (directory / "results.json").write_text(json.dumps(payload([100.0] * len(CASES))))
    command = [
        sys.executable,
        str(ROOT / ".github/scripts/rtc_grouped_gemm_gate.py"),
        "report",
        "--output",
        str(output),
        "--base-sha",
        "base",
        "--head-sha",
        "head",
        "--sweeps",
        "1",
    ]
    if separate_input:
        command += ["--input", str(measurements)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads((output / "gate.json").read_text())["verdict"] == "PASS"


@pytest.mark.parametrize(
    "failure", ["", "packaging==24.2", "nvidia-cudnn-frontend==1.31.0", "pydantic", "preflight"]
)
def test_build_bootstrap_before_frontend(tmp_path, failure):
    script = (ROOT / "qa/L0_pytorch_grouped_gemm_rtc/test.sh").read_text()
    function = re.search(r"(?ms)^build_arm\(\) \{.*?^\}", script).group()
    calls = tmp_path / "calls.jsonl"
    fake_python = tmp_path / "fake-python"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "code = sys.stdin.read() if args == ['-'] else ''\n"
        "with open(os.environ['CALLS'], 'a') as stream:\n"
        "    stream.write(json.dumps({'args': args, 'code': code, 'cwd': os.getcwd()}) + '\\n')\n"
        "if os.environ['FAILURE'] == 'preflight' and 'general_grouped_gemm' in code:\n"
        "    sys.exit(17)\n"
        "if os.environ['FAILURE'] and os.environ['FAILURE'] in args:\n"
        "    sys.exit(17)\n"
        "if args[:3] == ['-m', 'pip', 'wheel']:\n"
        "    (Path(args[args.index('-w') + 1]) / 'transformer_engine-test.whl').touch()\n"
    )
    fake_python.chmod(0o755)
    tree = tmp_path / "tree"
    tree.mkdir()
    shell = (
        "set -euo pipefail\n"
        "git() { :; }\n"
        "python3() {\n"
        '  [[ "$*" == "-m venv --system-site-packages $SCRATCH/base-venv" ]]\n'
        '  mkdir -p "$SCRATCH/base-venv/bin"\n'
        '  ln -s "$FAKE_PYTHON" "$SCRATCH/base-venv/bin/python"\n'
        "}\n" + function + '\nbuild_arm base "$TREE"\n'
    )
    result = subprocess.run(
        ["bash"],
        input=shell,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        env={
            **os.environ,
            "SCRATCH": str(tmp_path),
            "TREE": str(tree),
            "FAKE_PYTHON": str(fake_python),
            "CALLS": str(calls),
            "FAILURE": failure,
        },
    )
    recorded = [json.loads(line) for line in calls.read_text().splitlines()]
    assert result.returncode == (17 if failure else 0), result.stderr
    bootstrap = recorded[0]["args"]
    assert bootstrap[:3] == ["-m", "pip", "install"]
    assert "--upgrade" in bootstrap and "--only-binary=:all:" in bootstrap
    assert "packaging==24.2" in bootstrap and "setuptools==75.8.0" in bootstrap
    assert not any("cudnn" in arg for arg in bootstrap)
    if failure == "packaging==24.2":
        assert len(recorded) == 1
        return
    assert recorded[1]["args"] == ["-"]
    assert "strip_trailing_zero=False" in recorded[1]["code"]
    compile(recorded[1]["code"], str(ROOT / "qa/L0_pytorch_grouped_gemm_rtc/test.sh"), "exec")
    frontend = recorded[2]["args"]
    assert frontend[:3] == ["-m", "pip", "install"]
    assert "--no-deps" in frontend and "--only-binary=:all:" in frontend
    assert "nvidia-cudnn-frontend==1.31.0" in frontend
    if failure == "nvidia-cudnn-frontend==1.31.0":
        assert len(recorded) == 3
        return
    assert "cudnn_frontend.h" in recorded[3]["code"]
    assert "torch==" in recorded[4]["code"]
    runtime = recorded[5]["args"]
    assert runtime[:3] == ["-m", "pip", "install"]
    assert "--constraint" in runtime and "--only-binary=:all:" in runtime
    assert "--no-deps" not in runtime
    assert {
        "pydantic",
        "importlib-metadata>=1.0",
        "einops",
        "onnx",
        "onnxscript",
        "nvdlfw-inspect",
    } <= set(runtime)
    assert not any(arg.startswith(("torch", "nvidia-")) for arg in runtime)
    if failure == "pydantic":
        assert len(recorded) == 6
        return
    assert recorded[6]["args"][:3] == ["-m", "pip", "wheel"]
    assert "--no-build-isolation" in recorded[6]["args"]
    assert "--no-deps" in recorded[7]["args"]
    assert "--ignore-installed" in recorded[7]["args"]
    assert "general_grouped_gemm" in recorded[8]["code"]
    assert recorded[8]["cwd"] == str(tmp_path), "Import preflight must run outside the source tree"
    assert len(recorded) == 9
    for call in recorded:
        if call["code"]:
            compile(call["code"], str(ROOT / "qa/L0_pytorch_grouped_gemm_rtc/test.sh"), "exec")


def test_runtime_dependencies_match_project():
    import ast

    def declared(path, variable):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == variable:
                return set(ast.literal_eval(node.value))
            if isinstance(node, ast.Return) and isinstance(node.value, ast.List):
                return set(ast.literal_eval(node.value))
        raise AssertionError(f"Dependency declaration not found: {path}")

    requirements = declared(ROOT / "setup.py", "install_reqs")
    requirements |= declared(ROOT / "build_tools/pytorch.py", None)
    required = requirements - {"torch>=2.8", "packaging", "nvidia-cudnn-frontend>=1.31.0"}
    script = (ROOT / "qa/L0_pytorch_grouped_gemm_rtc/test.sh").read_text()
    runtime = shlex.split(re.search(r'--constraint "[^"\n]+" \\\n(.*?)\n', script).group(1))
    assert set(runtime) == required


@pytest.mark.parametrize(
    "failure",
    [
        "",
        "pydantic",
        "system-te",
        "system-core",
        "torch-version",
        "torch-path",
        "headers",
        "device",
    ],
)
def test_import_preflight(tmp_path, monkeypatch, failure):
    import builtins
    import importlib.metadata

    script = (ROOT / "qa/L0_pytorch_grouped_gemm_rtc/test.sh").read_text()
    code = re.findall(r'"\$py" - <<\'PY\'\n(.*?)\nPY', script, re.S)[-1]
    site = tmp_path / "lib/site-packages"
    package = site / "transformer_engine"
    header = site / "include/cutlass3/cutlass/cutlass.h"
    header.parent.mkdir(parents=True)
    if failure != "headers":
        header.touch()
    torch = ModuleType("torch")
    torch.__file__ = str(tmp_path / "sdk/torch/__init__.py")
    torch.cuda = SimpleNamespace(
        is_available=lambda: failure != "device", get_device_capability=lambda _: (8, 9)
    )
    sdk = {"version": "2.11.0", "path": torch.__file__}
    (tmp_path / "rtc-ci-sdk.json").write_text(json.dumps(sdk))
    if failure == "torch-path":
        torch.__file__ = str(tmp_path / "other/torch/__init__.py")
    te = ModuleType("transformer_engine")
    te.__file__ = str(package / "__init__.py")
    if failure == "system-te":
        te.__file__ = "/system/transformer_engine/__init__.py"
    te.pytorch = ModuleType("transformer_engine.pytorch")
    te.pytorch.__file__ = str(package / "pytorch/__init__.py")
    common = ModuleType("transformer_engine.common")
    common._get_shared_object_file = lambda name: (
        Path("/system/libtransformer_engine.so")
        if failure == "system-core" and name == "core"
        else site / f"{name}.so"
    )
    gemm = ModuleType("transformer_engine.pytorch.cpp_extensions.gemm")
    gemm.general_grouped_gemm = lambda: None
    for name, module in {
        "torch": torch,
        "transformer_engine": te,
        "transformer_engine.pytorch": te.pytorch,
        "transformer_engine.common": common,
        "transformer_engine.pytorch.cpp_extensions.gemm": gemm,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda _: "2.10.0" if failure == "torch-version" else "2.11.0",
    )
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if failure == "pydantic" and name == "transformer_engine.pytorch":
            raise ModuleNotFoundError("No module named 'pydantic'")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    if failure:
        with pytest.raises(ModuleNotFoundError if failure == "pydantic" else AssertionError):
            exec(compile(code, "rtc-preflight", "exec"), {})
    else:
        exec(compile(code, "rtc-preflight", "exec"), {})


def test_workflow_report_paths():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.load(
        (ROOT / ".github/workflows/ppu-890-rtc-grouped-gemm-gate.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    steps = workflow["jobs"]["gate"]["steps"]
    report = next(step for step in steps if "--tolerance" in step.get("run", ""))
    assert report["env"]["REPORT_OUT"] == "${{ runner.temp }}/rtc-grouped-gemm-report"
    assert "$GITHUB_ENV" not in report["run"]
    assert '--input "$NAS_OUT" --output "$REPORT_OUT"' in report["run"]
    assert 'mkdir -p "$NAS_OUT"' not in report["run"]
    assert 'cat "$REPORT_OUT/gate.md"' in report["run"]
    assert 'exit "$rc"' in report["run"]
    comment = workflow["jobs"]["publish"]["steps"][-1]
    assert "process.env.REPORT_OUT" in comment["with"]["script"]
    assert "dir + '/gate.md'" in comment["with"]["script"]
    assert comment["env"]["REPORT_OUT"] == report["env"]["REPORT_OUT"]
    deps = next(step for step in steps if "GATE_DEPS" in step.get("env", {}))
    assert deps["env"]["GATE_DEPS"] == report["env"]["PYTHONPATH"]
    assert "--plot" in report["run"]
    artifact = next(
        step for step in steps if "base/**/*.json" in step.get("with", {}).get("path", "")
    )
    paths = artifact["with"]["path"].splitlines()
    assert "${{ runner.temp }}/rtc-grouped-gemm-report/gate.*" in paths
    assert not any("env.REPORT_OUT" in path for path in paths)
    assert "${{ env.NAS_OUT }}/*.log" in paths
    assert "${{ env.NAS_OUT }}/base/**/*.json" in paths
    assert "${{ env.NAS_OUT }}/head/**/*.json" in paths


@pytest.mark.parametrize("missing", [False, True])
def test_report_paths_after_failed_step(tmp_path, missing):
    yaml = pytest.importorskip("yaml")
    workflow = yaml.load(
        (ROOT / ".github/workflows/ppu-890-rtc-grouped-gemm-gate.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    steps = workflow["jobs"]["gate"]["steps"]
    report = next(step for step in steps if "--tolerance" in step.get("run", ""))
    source = tmp_path / "nas"
    if not missing:
        for arm in ("base", "head"):
            for sweep in range(4):
                directory = source / arm / f"sweep-{sweep}"
                directory.mkdir(parents=True)
                (directory / "results.json").write_text(json.dumps(payload([100.0] * len(CASES))))
    directory = report["env"]["REPORT_OUT"].replace("${{ runner.temp }}", str(tmp_path))
    summary = tmp_path / "summary.md"
    env = {
        **os.environ,
        "NAS_OUT": str(source),
        "REPORT_OUT": directory,
        "BASE_SHA": "base",
        "HEAD_SHA": "head",
        "POLICY": "advisory",
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    env.pop("GITHUB_ENV", None)
    result = subprocess.run(
        ["bash"], input=report["run"], cwd=ROOT, env=env, text=True, capture_output=True
    )
    assert result.returncode == (3 if missing else 0), result.stderr
    assert ("ERROR" if missing else "PASS") in summary.read_text()
    # The publish job gets its report from an artifact, not the preceding job's environment.
    comment = workflow["jobs"]["publish"]["steps"][-1]
    comment_directory = comment["env"]["REPORT_OUT"].replace("${{ runner.temp }}", str(tmp_path))
    assert (Path(comment_directory) / "gate.md").is_file()
    artifact = next(step for step in steps if step.get("uses") == "actions/upload-artifact@v4")
    pattern = artifact["with"]["path"].splitlines()[0].replace("${{ runner.temp }}", str(tmp_path))
    assert {p.name for p in Path(pattern).parent.glob(Path(pattern).name)} == {
        "gate.md",
        "gate.json",
        "gate.png",
    }


def test_workflow_publisher_isolated():
    workflow = workflow_config()
    gate, publisher = workflow["jobs"]["gate"], workflow["jobs"]["publish"]
    assert publisher["permissions"] == {"contents": "write", "pull-requests": "write"}
    assert "always()" in publisher["if"] and "!cancelled()" in publisher["if"]
    assert publisher["steps"][0]["uses"] == "actions/download-artifact@v4"
    publish = publisher["steps"][-1]
    assert publish["env"]["PR_NUMBER"] == "${{ github.event.pull_request.number }}"
    assert "context.issue" not in publish["with"]["script"]
    assert publisher["steps"][0]["with"]["artifact-ids"] == "${{ needs.gate.outputs.report_id }}"
    assert gate["outputs"]["report_id"] == "${{ steps.report_artifact.outputs.artifact-id }}"
    assert not any(
        step.get("run") or step.get("uses", "").startswith("actions/checkout")
        for step in publisher["steps"]
    )
    artifact = next(step for step in gate["steps"] if step.get("id") == "report_artifact")
    assert "always()" in artifact["if"]
    assert artifact["with"]["path"] == "${{ runner.temp }}/rtc-grouped-gemm-report/gate.*"


@pytest.mark.parametrize("missing,regression", [(False, False), (False, True), (True, False)])
def test_report_plot_cli(tmp_path, missing, regression):
    if not missing:
        for arm, latency in (("base", 100.0), ("head", 106.0 if regression else 98.0)):
            directory = tmp_path / arm / "sweep-0"
            directory.mkdir(parents=True)
            (directory / "results.json").write_text(json.dumps(payload([latency] * len(CASES))))
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / ".github/scripts/rtc_grouped_gemm_gate.py"),
            "report",
            "--output",
            str(tmp_path),
            "--base-sha",
            "base",
            "--head-sha",
            "head",
            "--sweeps",
            "1",
            "--plot",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == (3 if missing else 2 if regression else 0), result.stderr
    assert (tmp_path / "gate.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    from PIL import Image

    with Image.open(tmp_path / "gate.png") as image:
        assert image.size == (2240, 1260)


@pytest.mark.parametrize("missing,regression", [(False, False), (False, True), (True, False)])
def test_plot_failure_preserves_verdict(tmp_path, monkeypatch, capsys, missing, regression):
    if not missing:
        for arm, latency in (("base", 100.0), ("head", 106.0 if regression else 98.0)):
            directory = tmp_path / arm / "sweep-0"
            directory.mkdir(parents=True)
            (directory / "results.json").write_text(json.dumps(payload([latency] * len(CASES))))

    def unavailable(*_):
        raise ImportError("Simulated missing plotting dependency")

    monkeypatch.setattr(GATE, "plot_report", unavailable)
    args = argparse.Namespace(
        output=str(tmp_path),
        cases=GATE.DEFAULT_CASES,
        sweeps=1,
        tolerance=0.05,
        policy="enforced",
        base_sha="base",
        head_sha="head",
        plot=True,
    )
    assert GATE.report(args) == (3 if missing else 2 if regression else 0)
    verdict = "ERROR" if missing else "REGRESSION" if regression else "PASS"
    assert json.loads((tmp_path / "gate.json").read_text())["verdict"] == verdict
    assert verdict in (tmp_path / "gate.md").read_text()
    assert "chart generation failed" in capsys.readouterr().err
    assert not (tmp_path / "gate.png").exists()


def test_grouped_speedup_compares_apis_within_each_sweep():
    pairs = []
    for head_time, grouped_time in [(100, 200), (100, 50), (400, 400), (400, 800)]:
        base = payload([100] * len(CASES))
        head = payload([head_time] * len(CASES))
        del base["results"][0]["grouped_tensor"]
        head["results"][0]["grouped_tensor"] = api_payload(CASES[0], grouped_time, "grouped_tensor")
        pairs.append((base, head))
    row = GATE.compare(CASES, pairs, 0.05)[0]
    assert row["base_grouped_us"] is None  # Historical three-series report
    assert row["head_us"] == 250 and row["grouped_us"] == 300
    assert row["grouped_e2e_ratio"] == 1.5
    assert row["regression"]


@pytest.mark.parametrize(
    "scenario",
    [
        "new",
        "existing",
        "conflict",
        "create-race",
        "forbidden",
        "missing-png",
        "bad-png",
        "oversized",
        "exhausted",
        "error-report",
        "missing-commit",
        "missing-pr",
        "invalid-pr",
        "zero-pr",
        "fractional-pr",
        "unsafe-pr",
    ],
)
@pytest.mark.parametrize("context_number", [38, None, 999])
def test_publisher_api(scenario, context_number):
    import quickjs

    script = workflow_config()["jobs"]["publish"]["steps"][-1]["with"]["script"]
    vm = quickjs.Context()
    vm.eval("const scenario = " + json.dumps(scenario) + ";")
    vm.eval("const contextNumber = " + json.dumps(context_number) + ";")
    vm.eval(
        r"""
        const calls = [], warnings = [];
        let done = false, failure = null, branches = 0, commits = 0, updates = 0, reads = 0;
        const context = {serverUrl: 'https://github.com', repo: {owner: 'owner', repo: 'repo'},
                         runId: 123};
        // Do not use context.issue to get the PR number when the event file is missing.
        Object.defineProperty(context, 'issue', {get: () => {
            if (contextNumber === null) throw new Error('Event file does not exist');
            return {number: contextNumber};
        }});
        const invalidPr = {'missing-pr': undefined, 'invalid-pr': 'abc', 'zero-pr': '0',
                           'fractional-pr': '38.5', 'unsafe-pr': '9007199254740992'};
        const prNumber = scenario in invalidPr ? invalidPr[scenario] : '38';
        const process = {env: {REPORT_OUT: '/report', GITHUB_RUN_ATTEMPT: '2', PR_NUMBER: prNumber}};
        const core = {warning: message => warnings.push(message)};
        function fail(status) { throw Object.assign(new Error('Simulated API failure'), {status}); }
        const fs = {readFileSync: path => {
            reads++;
            if (path.endsWith('.md')) return scenario === 'error-report' ? 'ERROR: Missing measurement' : 'PASS';
            if (scenario === 'missing-png') throw new Error('PNG does not exist');
            return {length: scenario === 'oversized' ? 6000000 : 8,
                    subarray: () => ({toString: () => scenario === 'bad-png' ? 'bad' : '89504e470d0a1a0a'}),
                    toString: () => 'iVBORw0KGgo='};
        }};
        const require = name => { if (name !== 'fs') throw new Error(name); return fs; };
        const git = {};
        for (const name of ['createBlob', 'getRef', 'getCommit', 'createTree',
                            'createCommit', 'createRef', 'updateRef']) {
            git[name] = async args => {
                calls.push({name, args});
                if (scenario === 'forbidden') fail(403);
                if (name === 'getRef') {
                    branches++;
                    if (['new', 'create-race', 'error-report'].includes(scenario) && branches === 1) fail(404);
                    return {data: {object: {sha: 'parent-' + branches}}};
                }
                if (name === 'getCommit') {
                    if (scenario === 'missing-commit') fail(404);
                    return {data: {tree: {sha: 'old-tree'}}};
                }
                if (name === 'createCommit') return {data: {sha: 'commit-' + (++commits)}};
                if (name === 'createRef' && scenario === 'create-race') fail(422);
                if (name === 'updateRef') {
                    updates++;
                    if (scenario === 'exhausted' || (scenario === 'conflict' && updates === 1)) fail(422);
                }
                return {data: {sha: name === 'createBlob' ? 'blob' : 'tree'}};
            };
        }
        const issues = {listComments: 'list',
                        createComment: async args => calls.push({name: 'createComment', args}),
                        updateComment: async args => calls.push({name: 'updateComment', args})};
        const github = {rest: {git, issues}, paginate: async (method, args) => {
            calls.push({name: 'listComments', args});
            return scenario === 'existing' ? [
                {id: 7, user: {login: 'someone'}, body: '<!-- te-rtc-grouped-gemm-gate:ZW-M890P -->'},
                {id: 9, user: {login: 'github-actions[bot]'}, body: '<!-- te-rtc-grouped-gemm-gate:ZW-M890P -->'}
            ] : [];
        }};
    """
    )
    vm.eval(
        "(async () => {\n"
        + script
        + "\n})().then(() => done = true, error => {failure = String(error); done = true;});"
    )
    for _ in range(200):
        if not vm.execute_pending_job():
            break
    assert vm.eval("done")
    calls = json.loads(vm.eval("JSON.stringify(calls)"))
    if scenario in ("missing-pr", "invalid-pr", "zero-pr", "fractional-pr", "unsafe-pr"):
        assert "PR_NUMBER" in vm.eval("failure")
        assert not calls and vm.eval("reads") == 0
        return
    assert vm.eval("failure") is None
    comments = [call for call in calls if call["name"] in ("createComment", "updateComment")]
    assert len(comments) == 1
    body = comments[0]["args"]["body"]
    assert body.startswith("<!-- te-rtc-grouped-gemm-gate:ZW-M890P -->")
    assert ("ERROR: Missing measurement" if scenario == "error-report" else "PASS") in body
    assert "actions/runs/123" in body
    if scenario == "existing":
        assert comments[0]["name"] == "updateComment" and comments[0]["args"]["comment_id"] == 9
    fallback = scenario in (
        "forbidden",
        "missing-png",
        "bad-png",
        "oversized",
        "exhausted",
        "missing-commit",
    )
    if fallback:
        assert "Could not embed the chart" in body and "![" not in body
        assert json.loads(vm.eval("JSON.stringify(warnings)"))
    else:
        assert "/raw/commit-" in body and "/rtc-grouped-gemm/pr-38/run-123-2/gate.png" in body
        assert "![RTC GroupGemm" in body
    for call in calls:
        args = call["args"]
        if "ref" in args:
            assert args["ref"] in ("heads/ci-reports", "refs/heads/ci-reports")
        if call["name"] in ("listComments", "createComment"):
            assert args["issue_number"] == 38
        if call["name"] == "createCommit":
            assert "PR #38" in args["message"]
        if call["name"] == "updateRef":
            assert args["force"] is False
        if call["name"] == "createTree":
            assert args["tree"] == [
                {
                    "path": "rtc-grouped-gemm/pr-38/run-123-2/gate.png",
                    "mode": "100644",
                    "type": "blob",
                    "sha": "blob",
                }
            ]
    commits = [call for call in calls if call["name"] == "createCommit"]
    if scenario in ("new", "create-race", "error-report"):
        assert commits[0]["args"]["parents"] == []
    if scenario in ("conflict", "create-race"):
        assert len(commits) == 2
        assert commits[1]["args"]["parents"] == ["parent-2"]
    if scenario == "exhausted":
        assert len(commits) == 5
    if scenario == "missing-commit":
        assert not any(
            call["name"] in ("createTree", "createCommit", "updateRef", "createRef")
            for call in calls
        )
    trees = [call for call in calls if call["name"] == "createTree"]
    for tree, commit in zip(trees, commits):
        assert tree["args"].get("base_tree") == ("old-tree" if commit["args"]["parents"] else None)


def test_worker_failure_is_recorded(tmp_path):
    args = argparse.Namespace(
        output=str(tmp_path),
        cases=GATE.DEFAULT_CASES,
        replay=str(tmp_path / "nonexistent.py"),
        python=sys.executable,
        warmup=1,
        iters=1,
        samples=1,
        timeout=5,
        only_case=1,
        sweep=0,
        arm="head",
    )
    assert GATE.measure(args) == 1
    result = json.loads((tmp_path / "results.json").read_text())
    assert len(result["errors"]) == 2
    assert {error["api"] for error in result["errors"]} == {"ordinary", "grouped_tensor"}


def test_workflow_bootstraps_cpu_python():
    yaml = pytest.importorskip("yaml")
    path = ROOT / ".github/workflows/ppu-890-rtc-grouped-gemm-gate.yml"
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    steps = workflow["jobs"]["gate"]["steps"]
    setups = [i for i, step in enumerate(steps) if step.get("uses") == "actions/setup-python@v5"]
    assert len(setups) == 1, "The minimal runner must explicitly set up Python with pip"
    setup_index = setups[0]
    setup = steps[setup_index]
    assert setup["with"]["python-version"] == "3.12"
    assert setup["with"]["update-environment"] == "true"
    assert setup["env"]["AGENT_TOOLSDIRECTORY"] == "${{ runner.temp }}/rtc-python"
    assert not setup.get("if")
    assert setup.get("continue-on-error", "false") == "false"
    # Inspect only runner steps; the PPU pod command uses Python from the SDK image.
    consumers = [(i, step) for i, step in enumerate(steps) if "python3" in step.get("run", "")]
    assert len(consumers) >= 3
    for index, step in consumers:
        assert index > setup_index, "Dependency setup, scope detection, and reporting require Python setup"
        assert step["shell"] == "bash"
    install = next(step["run"] for _, step in consumers if "python3 -m pip install" in step["run"])
    assert "python3 -m pip --version" in install
    assert install.index("python3 -m pip --version") < install.index("python3 -m pip install")
    assert '--target "$GATE_DEPS"' in install
    assert "pytest==8.2.1 pyyaml==6.0.2 matplotlib==3.10.0 quickjs==1.19.4" in install
    assert "--only-binary=:all:" in install


def test_workflow_and_shell_syntax():
    path = ROOT / ".github/workflows/ppu-890-rtc-grouped-gemm-gate.yml"
    steps = workflow_config()["jobs"]["gate"]["steps"]
    for step in steps:
        command = step.get("run") or step.get("with", {}).get("command")
        if not command:
            continue
        subprocess.run(["bash", "-n"], input=command, text=True, check=True, capture_output=True)
        python = re.search(r"python3 - <<'PY'\n(.*?)\nPY", command, re.S)
        if python:
            compile(python[1], str(path), "exec")
    subprocess.run(
        ["bash", "-n", str(ROOT / "qa/L0_pytorch_grouped_gemm_rtc/test.sh")],
        check=True,
        capture_output=True,
    )
    report_step = next(s for s in steps if "--tolerance" in s.get("run", ""))
    assert "always()" in report_step["if"]
    assert "--tolerance 0.05" in report_step["run"]


@pytest.mark.parametrize("failure", ["missing", "fallback", "no_e2e"])
def test_grouped_measurement_required(failure):
    base = payload([100] * len(CASES))
    head = payload([100] * len(CASES))
    row = head["results"][0]
    if failure == "missing":
        del row["grouped_tensor"]
    elif failure == "fallback":
        row["grouped_tensor"]["kernels"] = row["ordinary"]["kernels"]
    else:
        row["grouped_tensor"]["e2e_samples_us"] = []
    with pytest.raises((ValueError, KeyError)):
        GATE.compare(CASES, [(base, head)], 0.05)


def test_base_grouped_series_uses_base_api_samples(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    base, head = [payload([t] * len(CASES)) for t in (100, 95)]
    base["results"][0]["grouped_tensor"] = api_payload(CASES[0], 123, "grouped_tensor")
    row = GATE.compare(CASES, [(base, head)], 0.05)[0]
    assert row["base_grouped_us"] == 123
    assert row["base_grouped_e2e_us"] == base["results"][0]["grouped_tensor"]["e2e_us"]
    assert row["grouped_us"] == 95

    def check_bars(figure, *args, **kwargs):
        for axis, suffix in zip(figure.axes, ("", "_e2e")):
            bars = {series.get_label(): series[0].get_height() for series in axis.containers}
            assert bars == {"Base ordinary": row[f"base{suffix}_us"],
                            "PR ordinary": row[f"head{suffix}_us"],
                            "Base GroupedTensor": row[f"base_grouped{suffix}_us"],
                            "PR GroupedTensor": row[f"grouped{suffix}_us"]}

    monkeypatch.setattr(Figure, "savefig", check_bars)
    GATE.plot_report({"rows": [row], "error": None, "verdict": "PASS", "sweeps": 1,
                      "base_sha": "base", "head_sha": "head"}, tmp_path / "gate.png")

    base["apis"] = ["ordinary", "grouped_tensor"]
    del base["results"][0]["grouped_tensor"]
    with pytest.raises(KeyError):
        GATE.compare(CASES, [(base, head)], 0.05)


@pytest.mark.parametrize("location", ["nccl-home", "pccl-home", "python", "explicit"])
def test_nccl_discovery_hints(tmp_path, location):
    cmake = (ROOT / "transformer_engine/common/CMakeLists.txt").read_text()
    find = re.search(r"find_path\(NCCL_INCLUDE_DIR\s.*?REQUIRED\)", cmake, re.S).group()
    prefix = tmp_path / "sdk"
    include = prefix / ("nccl_wrapper/include" if location == "pccl-home" else "include")
    if location == "python":
        include = prefix / "nvidia/nccl/include"
    include.mkdir(parents=True)
    (include / "nccl.h").write_text("#define NCCL_MAJOR 2\n")
    setup = ('set(CMAKE_IGNORE_PREFIX_PATH "/usr/local/pccl/nccl_wrapper;/opt/nvidia/nccl;/usr/local/nccl")\n'
             'set(CMAKE_IGNORE_PATH "/usr/local/pccl/nccl_wrapper/include")\n')
    if location == "explicit":
        setup += f'set(NCCL_INCLUDE_DIR "{include}" CACHE PATH "")\n'
    if location == "python":
        setup += f'set(Python_SITEARCH "{prefix}")\n'
    script = tmp_path / "find.cmake"
    script.write_text(setup + find + f'\nif(NOT NCCL_INCLUDE_DIR STREQUAL "{include}")\n'
                      'message(FATAL_ERROR "Unexpected NCCL header path: ${NCCL_INCLUDE_DIR}")\nendif()\n')
    env = {**os.environ, "NCCL_HOME": "", "PCCL_HOME": "", "CUDA_SDK": ""}
    if location == "nccl-home":
        env["NCCL_HOME"] = str(prefix)
    if location == "pccl-home":
        env["PCCL_HOME"] = str(prefix)
    subprocess.run(["cmake", "-P", str(script)], env=env, check=True, capture_output=True)


def checkout_baseline(tmp_path, sha):
    tree = tmp_path / "baseline"
    subprocess.run(
        ["git", "clone", "--shared", "--no-checkout", str(ROOT), str(tree)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(tree), "checkout", "--detach", sha], check=True, capture_output=True
    )
    return tree


@pytest.fixture
def baseline_tree(tmp_path):
    sha = "3326e96e83035d66662b6e613cefa70e7087819f"
    return checkout_baseline(tmp_path, sha), sha


@pytest.mark.parametrize("mega_moe", [False, True])
def test_migrated_baseline_needs_no_overlay(tmp_path, mega_moe):
    sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    tree = checkout_baseline(tmp_path, sha)
    args = argparse.Namespace(
        source=ROOT, tree=tree, base_sha=sha, output=tmp_path / "out", mega_moe=mega_moe
    )
    assert GATE.prepare_baseline(args) == 0
    metadata = GATE.load_baseline_metadata(args.output, sha)
    assert metadata["status"] == "unmodified"
    assert (args.output / "base-compatibility.patch").read_bytes() == b""
    assert not subprocess.check_output(["git", "-C", str(tree), "status", "--porcelain"])
    if mega_moe:
        assert "no build overlay" in (args.output / "comparison.md").read_text()


def test_baseline_rejects_partial_attention_removal(baseline_tree):
    tree, _ = baseline_tree
    (tree / GATE.LEGACY_ATTN_PATHS[1]).unlink()
    with pytest.raises(ValueError, match="Incomplete legacy C attention"):
        GATE.baseline_compat_patches(ROOT, tree)


def test_baseline_rejects_modified_bundle(tmp_path):
    bundle = tmp_path / GATE.BASELINE_COMPAT_PATCH
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes((ROOT / GATE.BASELINE_COMPAT_PATCH).read_bytes() + b"\n")
    with pytest.raises(ValueError, match="compatibility patch digest"):
        GATE.baseline_compat_patches(tmp_path, ROOT)


def test_baseline_overlay_preserves_kernels(tmp_path, baseline_tree, monkeypatch):
    tree, sha = baseline_tree
    args = argparse.Namespace(source=ROOT, tree=tree, base_sha=sha,
                              output=tmp_path / "out", mega_moe=True)
    before = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"])
    assert GATE.prepare_baseline(args) == 0
    metadata = GATE.load_baseline_metadata(args.output, sha)
    assert metadata["status"] == "patched"
    assert set(metadata["paths"]) == set(GATE.BASELINE_COMPAT_PATHS) | set(GATE.BASELINE_BUILD_PATHS)
    assert subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"]) == before
    changed = subprocess.check_output(["git", "-C", str(tree), "diff", "--name-only"], text=True).splitlines()
    assert set(changed) == set(metadata["paths"])
    assert "Patched base" in (args.output / "comparison.md").read_text()
    assert (tree / "transformer_engine/common/cmake/cuDNN.cmake").read_text().count('VERSION_LESS "8.9.5"') == 1
    original = subprocess.check_output

    def clean_status(command, *a, **kw):
        if command[-2:] == ["status", "--porcelain"]:
            return b""
        return original(command, *a, **kw)

    monkeypatch.setattr(subprocess, "check_output", clean_status)
    assert GATE.prepare_baseline(args) == 0
    assert GATE.load_baseline_metadata(args.output, sha)["status"] == "unmodified"
    assert (args.output / "base-compatibility.patch").read_bytes() == b""


@pytest.mark.parametrize("failure", ["dirty", "sha", "patch"])
def test_baseline_overlay_fail_closed(tmp_path, baseline_tree, monkeypatch, failure):
    tree, sha = baseline_tree
    args = argparse.Namespace(source=ROOT, tree=tree, base_sha=sha, output=tmp_path / "out")
    if failure == "dirty":
        (tree / "setup.py").write_text("modified baseline\n")
    elif failure == "sha":
        args.base_sha = "wrong"
    else:
        monkeypatch.setattr(GATE, "baseline_compat_patches", lambda *a: [
            ("transformer_engine/common/__init__.py", b"not an applicable patch")
        ])
    before = subprocess.check_output(["git", "-C", str(tree), "diff"])
    assert GATE.prepare_baseline(args) == 3
    assert subprocess.check_output(["git", "-C", str(tree), "diff"]) == before
    with pytest.raises(ValueError):
        GATE.load_baseline_metadata(args.output, args.base_sha)


@pytest.mark.parametrize("cached,requested,expected", [
    (None, "", 0), (None, "overlay", 1), ("overlay", "overlay", 0),
    ("overlay", "", 1), ("other-overlay", "overlay", 1),
])
def test_wheel_overlay_marker(tmp_path, cached, requested, expected):
    directory = tmp_path / "wheel"
    directory.mkdir()
    (directory / "commit").write_text("base\n")
    (directory / "transformer_engine-test.whl").touch()
    if cached is not None:
        (directory / "baseline-patch").write_text(cached + "\n")
    script = (ROOT / "qa/L0_pytorch_grouped_gemm_rtc/test.sh").read_text()
    function = re.search(r"(?ms)^verify_wheel_dir\(\) \{.*?^\}", script).group()
    result = subprocess.run(["bash", "-c", function + '\nverify_wheel_dir "$1" base "$2"',
                             "cache-test", str(directory), requested], capture_output=True)
    assert result.returncode == expected


def test_publish_overlay_cache(tmp_path):
    script = (ROOT / "qa/L0_pytorch_grouped_gemm_rtc/test.sh").read_text()
    functions = "\n".join(re.search(rf"(?ms)^{name}\(\) \{{.*?^\}}", script).group()
                           for name in ("verify_wheel_dir", "publish_wheel_cache"))
    source, dest = tmp_path / "source", tmp_path / "cache-base-compat-overlay"
    source.mkdir()
    wheel = source / "transformer_engine-test.whl"
    wheel.write_bytes(b"first wheel")
    command = ["bash", "-c", functions + '\npublish_wheel_cache "$1" "$2" base overlay',
               "cache-test", str(dest), str(source)]
    subprocess.run(command, check=True, capture_output=True)
    assert (dest / "baseline-patch").read_text().strip() == "overlay"
    wheel.write_bytes(b"replacement wheel")
    subprocess.run(command, check=True, capture_output=True)
    assert (dest / wheel.name).read_bytes() == b"first wheel"
    assert 'cache-$BASE_SHA$BASE_CACHE_SUFFIX' in script
    assert 'cache-$sha${compat_digest:+-compat-$compat_digest}' in script


@pytest.mark.parametrize("failure", ["", "measurements", "digest", "sha", "kernel-path", "preparation"])
def test_patched_baseline_report(tmp_path, failure):
    patch = b"audited compatibility patch"
    metadata = {"base_sha": "base", "status": "patched",
                "source_commit": GATE.BASELINE_COMPAT_COMMIT,
                "patch_digest": hashlib.sha256(patch).hexdigest(),
                "paths": ["transformer_engine/common/cmake/cuDNN.cmake"]}
    if failure == "digest":
        metadata["patch_digest"] = "wrong"
    elif failure == "sha":
        metadata["base_sha"] = "other"
    elif failure == "kernel-path":
        metadata["paths"] = ["transformer_engine/common/gemm/rtc/kernel.cu"]
    elif failure == "preparation":
        metadata["status"] = "incompatible"
    (tmp_path / "base-compatibility.json").write_text(json.dumps(metadata))
    (tmp_path / "base-compatibility.patch").write_bytes(patch)
    if failure != "measurements":
        for arm in ("base", "head"):
            directory = tmp_path / arm / "sweep-0"
            directory.mkdir(parents=True)
            (directory / "results.json").write_text(json.dumps(payload([100.0] * len(CASES))))
    args = argparse.Namespace(output=tmp_path, cases=GATE.DEFAULT_CASES, sweeps=1,
                              tolerance=0.05, policy="advisory", base_sha="base", head_sha="head")
    assert GATE.report(args) == (3 if failure else 0)
    gate = json.loads((tmp_path / "gate.json").read_text())
    assert gate["baseline_compatibility"] == metadata
    assert ("Patched base" if failure != "preparation" else "incompatible") in (tmp_path / "gate.md").read_text()


@pytest.mark.parametrize("shift,valid", [(3, True), (-3, True), (0, False), (2, False), (-2, False)])
def test_swizzle_constant_expression(tmp_path, shift, valid):
    header = ROOT / "transformer_engine/common/cast/mxfp8/specialized/swizzle.cuh"
    source = tmp_path / "swizzle.cpp"
    source.write_text(
        '#include <algorithm>\n#include <type_traits>\n'
        '#define __host__\n#define __device__\n#define __forceinline__ inline\n'
        f'#include "{header}"\n'
        f'using Swizzle = transformer_engine::swz::Swizzle<3, 0, {shift}>;\n'
        'static_assert(sizeof(Swizzle) > 0);\n'
        'static_assert(Swizzle::swz(0) == 0);\n'
        'static_assert(Swizzle::swz(Swizzle::swz(8)) == 8);\n'
    )
    result = subprocess.run(["c++", "-std=c++17", "-fsyntax-only", str(source)], capture_output=True)
    assert (result.returncode == 0) == valid, result.stderr.decode()


@pytest.mark.parametrize("status", ["patched", "unmodified", "incompatible"])
def test_mega_moe_baseline_report(tmp_path, status):
    patch = b"audited build overlay"
    metadata = {"base_sha": "base", "status": status,
                "source_commit": GATE.BASELINE_COMPAT_COMMIT,
                "patch_digest": hashlib.sha256(patch).hexdigest() if status == "patched" else "",
                "paths": [GATE.BASELINE_BUILD_PATHS[0]] if status == "patched" else []}
    (tmp_path / "base-compatibility.json").write_text(json.dumps(metadata))
    (tmp_path / "base-compatibility.patch").write_bytes(patch)
    (tmp_path / "cases.txt").write_text("")
    result = subprocess.run([
        sys.executable, str(ROOT / "qa/L0_pytorch_mega_moe_rtc/compare.py"),
        str(tmp_path), "--baseline-commit", "base",
    ], capture_output=True, text=True)
    assert (result.returncode == 0) == (status != "incompatible"), result.stderr
    if status != "incompatible":
        report = (tmp_path / "comparison.md").read_text()
        assert GATE.baseline_description(metadata) in report
        assert "merge-base `base`" in report
        if status == "patched":
            assert "(patched base)" in report
    else:
        assert not (tmp_path / "comparison.md").exists()


def test_qwen_training_replay_presets():
    cases = ROOT / "qa/L0_pytorch_mega_moe_rtc/cases.txt"
    presets = [
        line.split()
        for line in cases.read_text().splitlines()
        if line.startswith(("8 synthetic-qwen", "32 "))
    ]
    assert {row[1] for row in presets if row[0] == "8"} == {
        "synthetic-qwen122-1024",
        "synthetic-qwen122-4096",
    }
    assert {(row[4], row[5]) for row in presets if row[0] == "32"} == {
        ("qwen35-397b-a17b", "4096"),
        ("qwen38-2.4t-a95b", "16384"),
    }
    for world, _, key, _, *preset in presets:
        model = preset[0] if preset else "qwen35-122b-a10b"
        ranks = ".".join(map(str, range(int(world))))
        assert key == f"{model}/0/0/{ranks}/0"


@pytest.mark.parametrize("panels", [False, True])
def test_qwen_ep16_training_path(panels):
    verify = load_module("ep16", ROOT / "qa/L0_pytorch_mega_moe_rtc/verify_ep16.py").verify
    # Rank 0 owns 256 tiles. The other ranks own 240 after per-expert padding,
    # which needs one fewer dH panel even though FC1 uses five panels on both.
    rows = [4096] * 16
    n, extra = divmod(952664 - sum(rows), 240)
    rows.extend(n + (i < extra) for i in range(240))
    paths = []
    for rank in range(16):
        fwd = {"nvte_mega_moe_fwd_pull": 10, "nvte_mega_moe_fwd_scatter": 14}
        bwd = {"nvte_mega_moe_dgrad_pull": 8 if rank else 10, "nvte_mega_moe_dgrad_scatter": 14}
        if not panels:
            fwd, bwd = dict.fromkeys(fwd, 1), dict.fromkeys(bwd, 1)
        bwd["nvte_mega_moe_tensor_wgrad"] = 2
        paths.append(
            dict(
                rank=rank,
                node=rank // 8,
                local_rank=rank % 8,
                forward=dict(kernels=fwd, collectives={}),
                backward=dict(kernels=bwd, collectives={}),
            )
        )
    report = dict(
        world=16,
        backend="megamoe",
        backward=True,
        autograd_node="_TrainBackward",
        rank_paths=paths,
        rows_per_global_expert=rows,
    )
    verify(report)
    for phase in ("forward", "backward"):
        kernels = paths[-1][phase]["kernels"]
        for key, count in kernels.copy().items():
            for invalid in (0, count * 2):
                kernels[key] = invalid
                with pytest.raises(ValueError, match="rank 15"):
                    verify(report)
            kernels[key] = count
    paths[-1]["backward"]["collectives"]["c10d::alltoall_"] = 1
    with pytest.raises(ValueError, match="rank 15"):
        verify(report)


@pytest.mark.parametrize("native_situ", [False, True])
def test_k3_replay_report(tmp_path, native_situ):
    """Require a real SwiGLU baseline, a SiTU control, and DeepEP for both activations."""
    qa = ROOT / "qa/L0_pytorch_mega_moe_rtc"
    cases = [
        line.split()
        for line in (qa / "cases.txt").read_text().splitlines()
        if line.startswith("8 synthetic-") and " kimi-k3-" in line
    ]
    assert [case[1] for case in cases] == ["synthetic-swiglu", "synthetic-situglu"]
    stages = ("fwd_l1", "fwd_l2", "dgrad_l2", "dgrad_l1", "wgrad_l2", "wgrad_l1")
    rows, remainder = divmod(8 * 8192 * 16, 896)
    loads = [rows + (i < remainder) for i in range(896)]
    manifest = []
    for world, source, tag, name in cases:
        activation = source.removeprefix("synthetic-")
        situ = activation == "situglu"
        control = ("arithmetic", 10.0) if situ and not native_situ else ("base", 20.0)
        manifest.append(f"{name} {world} {tag} {activation} {control[0]}")
        for arm, total in (control, ("head", 8.0), ("deepep", 12.0)):
            (tmp_path / arm).mkdir(exist_ok=True)
            deep = arm == "deepep"
            kernels = {key: ["nvte_mega_moe_fwd_pull"] for key in stages}
            if deep:
                kernels = {key: ["nvte_grouped_gemm3_ordinary"] for key in stages}
                for key in stages[:4]:
                    kernels[key].append("dispatch" if key in ("fwd_l1", "dgrad_l2") else "combine")
            for sweep in (0, 1):
                result = {
                    "tag": tag,
                    "world": 8,
                    "backend": "deepep" if deep else "megamoe",
                    "activation": activation,
                    "lut": situ and arm == "head",
                    "backward": True,
                    "route_sha256": "a" * 64,
                    "autograd_node": "DeepTrainingBackward" if deep else "_TrainBackward",
                    "relative_l2": 0.0001,
                    "rows_per_global_expert": loads,
                    "median_ms": {"forward": total - 5, "backward": 5, "total": total},
                }
                if not sweep:
                    result["kernel_profile"] = {
                        "steps": 3,
                        "layers_per_step": 4,
                        "mean_ms": dict.fromkeys(stages, 1.0),
                        "kernels": kernels,
                    }
                (tmp_path / arm / f"{name}-{sweep}.json").write_text(json.dumps(result))
    (tmp_path / "cases.txt").write_text("\n".join(manifest) + "\n")
    command = [sys.executable, str(qa / "compare.py"), str(tmp_path), "--baseline-commit", "base"]
    subprocess.run(command, check=True, capture_output=True)
    report = (tmp_path / "comparison.md").read_text()
    swiglu, situ = (case[-1] for case in cases)
    assert f"| {swiglu} | 8 | total | 20.000 | 8.000 | 12.000 | 2.500× | 1.500× |" in report
    if native_situ:
        assert f"| {situ} | 8 | total | 20.000 | 8.000 | 12.000 | 2.500× | 1.500× |" in report
        assert "SiTU arithmetic (PR)" not in report
    else:
        assert f"| {situ} | 8 | total | 10.000 | 8.000 | 12.000 | 1.250× | 1.500× |" in report
        assert "SiTU arithmetic (PR)" in report and "SiTU lookup (PR)" in report
    for name in (swiglu, situ):
        assert (tmp_path / f"stages-{name}.png").stat().st_size

    def reject(arm, case, sweep, edit, reason):
        path = tmp_path / arm / f"{case}-{sweep}.json"
        original = path.read_text()
        run = json.loads(original)
        edit(run)
        path.write_text(json.dumps(run))
        failure = subprocess.run(command, capture_output=True, text=True)
        assert failure.returncode and reason in failure.stderr
        path.write_text(original)

    reject("base", swiglu, 1, lambda r: r.update(route_sha256="b" * 64), "inconsistent K3")
    reject("head", situ, 1, lambda r: r.update(lut=False), "inconsistent K3")
    reject(
        "deepep",
        situ,
        0,
        lambda r: r["kernel_profile"]["kernels"].update(wgrad_l1=["nvte_mega_moe_tensor_wgrad"]),
        "expected TE RTC GroupGEMM",
    )


def test_nexpand_required_on_designated_head_cases():
    tag = next(case for case in CASES if ",n_expand:4" in case)
    for api in ("ordinary", "grouped_tensor"):
        result = api_payload(tag, 1, api)
        result["kernels"] = [f"nvte_grouped_gemm3_{api}"]
        GATE.validate_result(result, api, tag, 5)
        with pytest.raises(ValueError, match="N_expand"):
            GATE.validate_result(result, api, tag, 5, head=True)


@pytest.mark.parametrize("source_id,wgrad_id", [(7, 13), (8, 14)])
def test_ci_accumulating_wgrad(source_id, wgrad_id):
    source = REPLAY.parse_tag(CASES[source_id - 1])[1]
    tag = CASES[wgrad_id - 1]
    grad = REPLAY.parse_tag(tag)[1]
    assert grad["groups"] == source["groups"]
    assert grad["k"] == source["m"]
    assert grad["tile"] == source["tile"]
    weight_shape = (source["n"], source["k"])
    if source["layout"] == "NN":
        weight_shape = weight_shape[::-1]
    assert (grad["m"], grad["n"]) == weight_shape
    assert (grad["layout"], grad["accumulate"], grad["out_dtype"]) == ("TN", "1", "fp32")
    base = api_payload(tag, 100)
    base["kernels"] = ["nvte_grouped_gemm3_generic"]
    GATE.validate_result(base, "ordinary", tag, 5)
    with pytest.raises(ValueError, match="indexed_wgrad"):
        GATE.validate_result(base, "ordinary", tag, 5, head=True)
    grouped = api_payload(tag, 100, "grouped_tensor")
    GATE.validate_result(grouped, "grouped_tensor", tag, 5, head=True)


@pytest.mark.parametrize(
    "old,new",
    [
        ("layout:TN", "layout:NN"),
        ("out_dtype:fp32", "out_dtype:bf16"),
        ("accumulate:1", "accumulate:0"),
        ("accumulate:1", "accumulate:2"),
    ],
)
def test_ci_rejects_invalid_accumulation(old, new, tmp_path):
    tag = next(tag for tag in CASES if "indexed_wgrad:1" in tag)
    with pytest.raises(ValueError, match="CI"):
        REPLAY.run_ci_case(tag.replace(old, new), tmp_path / "result.json", 1, 1, 1)

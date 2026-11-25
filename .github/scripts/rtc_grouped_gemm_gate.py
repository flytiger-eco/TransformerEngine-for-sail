#!/usr/bin/env python3
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.
"""Measure RTC GroupGemm cases, check paired performance, and report without torch."""

import argparse
import fnmatch
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ROOT / "benchmarks/gemm/grouped_gemm_rtc_ci_cases.txt"
DEFAULT_REPLAY = ROOT / "benchmarks/gemm/replay_tag.py"
# Keep in sync with pull_request.paths; don't include all of util, csrc, or 3rdparty.
SCOPE_PATHS = (
    "transformer_engine/common/gemm/cutlass_grouped_gemm*",
    "transformer_engine/common/gemm/rtc/**",
    "transformer_engine/common/gemm/actlize_overlay/**",
    "transformer_engine/common/gemm/ppu_adaptive_tile.hpp",
    "transformer_engine/common/gemm/cublaslt_grouped_gemm.cu",
    "transformer_engine/common/gemm/config.cpp",
    "transformer_engine/common/gemm/config.h",
    "transformer_engine/common/gemm/te_profiling_interface.h",
    "transformer_engine/common/util/rtc.cpp",
    "transformer_engine/common/util/rtc.h",
    "transformer_engine/common/include/transformer_engine/gemm.h",
    "transformer_engine/common/CMakeLists.txt",
    "transformer_engine/common/common.h",
    "transformer_engine/pytorch/cpp_extensions/gemm.py",
    "transformer_engine/pytorch/csrc/extensions/gemm.cpp",
    "transformer_engine/pytorch/csrc/type_converters.cpp",
    "transformer_engine/pytorch/module/grouped_linear.py",
    "transformer_engine/pytorch/ops/basic/grouped_linear.py",
    "3rdparty/actlize",
    "3rdparty/actlize/**",
    "3rdparty/cudafy-for-sail",
    "3rdparty/cudafy-for-sail/**",
    "include/cutlass3/**",
    "include/cutlass3_overlay/**",
    "build_tools/build_ext.py",
    "build_tools/pytorch.py",
    "build_tools/utils.py",
    "setup.py",
    "pyproject.toml",
    "MANIFEST.in",
    ".gitmodules",
    "benchmarks/gemm/replay_tag.py",
    "benchmarks/gemm/grouped_gemm_rtc_ci_cases.txt",
    "tests/pytorch/test_grouped*",
    "tests/pytorch/test_rtc_grouped_gemm_ci.py",
    "qa/L0_pytorch_grouped_gemm_rtc/**",
    ".github/scripts/rtc_grouped_gemm_gate.py",
    ".github/workflows/ppu-890-rtc-grouped-gemm-gate.yml",
)
SCOPE = re.compile("^(?:" + "|".join(fnmatch.translate(path) for path in SCOPE_PATHS) + ")")


def policy_for(subjects, labels, manual=False):
    """Block regressions on manual, perf, and refactor runs; report them otherwise."""
    if manual:
        return "enforced"
    for policy in ("perf", "refactor"):
        pattern = rf"(?im)(\[{policy}(?::[^\]]*)?\]|^{policy}(\([^)]*\))?!?:)"
        if re.search(pattern, subjects) or any(label.lower() == policy for label in labels):
            return policy
    return "advisory"


def load_cases(path):
    cases = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Case list must be nonempty and contain no duplicates")
    return cases


def validate_result(result, api, tag, samples, *, head=False):
    if result.get("tag") != tag or result.get("api") != api:
        raise ValueError(f"Case tag or API does not match {api}")
    names = result.get("kernels")
    if not names or not all(
        isinstance(name, str) and name.startswith("nvte_grouped_gemm3_")
        and ("_grouped_tensor" in name) == (api == "grouped_tensor") for name in names
    ):
        raise ValueError(f"{api} RTC kernel is missing or the wrong path was selected")
    if head and "n_expand:4" in tag.split(",") and any("_ne4" not in name for name in names):
        raise ValueError(f"{api} did not select the required N_expand=4 path for this case")
    if not 0 <= result["max_relative_error"] < 4e-3:
        raise ValueError(f"{api} numerical comparison failed")
    for values, median in (("samples_us", "median_us"), ("e2e_samples_us", "e2e_us")):
        times = result[values]
        if not isinstance(times, list) or len(times) != samples or not all(
            type(t) in (int, float) and math.isfinite(t) and t > 0 for t in times
        ) or result[median] != statistics.median(times):
            raise ValueError(f"{api} has an invalid {median} measurement")


def measure(args):
    cases = load_cases(args.cases)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    results, errors = [], []
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NVTE_GG_RTC_CACHE_DIR=str(out.parent / "rtc-cache"))
    apis = ("ordinary", "grouped_tensor")
    if args.sweep % 2:
        apis = apis[::-1]
    for index, tag in enumerate(cases, 1):
        if args.only_case and index != args.only_case:
            continue
        row = {"id": index}
        for api in apis:
            log = out / f"case-{index:02d}.{api}.log"
            result_file = log.with_suffix(".json")
            print(f"[RTC CI] case {index}/{len(cases)} {api}: {tag}", flush=True)
            try:
                result_file.unlink(missing_ok=True)
                with log.open("w", encoding="utf-8") as stream:
                    subprocess.run([
                        args.python, str(Path(args.replay).resolve()), "--tag", tag, "--api", api,
                        "--ci-output", str(result_file), "--warmup", str(args.warmup),
                        "--iters", str(args.iters), "--profile-samples", str(args.samples),
                    ], env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=args.timeout,
                       check=True)
                result = json.loads(result_file.read_text())
                validate_result(result, api, tag, args.samples, head=args.arm == "head")
                prefix = env.get("RTC_CI_EXPECTED_PREFIX")
                if prefix and not Path(result["te_path"]).resolve().is_relative_to(Path(prefix).resolve()):
                    raise ValueError(f"Imported TE from the wrong path: {result['te_path']}")
                row[api] = result
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                message = f"{exc} ({log.name})"
                errors.append({"id": index, "tag": tag, "api": api, "error": message})
                print(f"[RTC CI] ERROR: {message}", flush=True)
        results.append(row)
        payload = {
            "results": results, "errors": errors, "apis": list(apis),
            "case_digest": hashlib.sha256("\n".join(cases).encode()).hexdigest(),
            "settings": {"iters": args.iters, "samples": args.samples, "warmup": args.warmup},
        }
        (out / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 1 if errors else 0


def compare(cases, measurements, tolerance):
    """Compare adjacent arms within each sweep before aggregating across sweeps."""
    if not measurements or not cases or not 0 <= tolerance < 1:
        raise ValueError("Paired measurements are required and tolerance must be in [0, 1)")
    digest = hashlib.sha256("\n".join(cases).encode()).hexdigest()
    settings = measurements[0][0]["settings"]
    if not all(type(settings[key]) is int and settings[key] > 0 for key in ("samples", "iters", "warmup")):
        raise ValueError("Invalid measurement settings")
    for pair in measurements:
        for arm in pair:
            if arm["errors"] != [] or arm["case_digest"] != digest or arm["settings"] != settings:
                raise ValueError(f"Measurement failed or settings differ: {arm['errors']}")
            if [r["id"] for r in arm["results"]] != list(range(1, len(cases) + 1)):
                raise ValueError("Missing, duplicated, or out-of-order results")
    rows = []
    for index, tag in enumerate(cases):
        sweeps = []
        environment = None
        base_grouped = []
        for base, head in measurements:
            b, h = base["results"][index], head["results"][index]
            trio = b["ordinary"], h["ordinary"], h["grouped_tensor"]
            for arm, result in zip(("base", "head", "grouped_tensor"), trio):
                api = "grouped_tensor" if arm == "grouped_tensor" else "ordinary"
                validate_result(result, api, tag, settings["samples"], head=arm != "base")
                current = tuple(result[key] for key in ("device", "device_uuid", "capability", "torch"))
                if not all(current) or (environment is not None and environment != current):
                    raise ValueError("Runtime environments differ across base, head, APIs, or sweeps")
                environment = current
            if "grouped_tensor" in b or "grouped_tensor" in base.get("apis", ()):
                result = b["grouped_tensor"]
                validate_result(result, "grouped_tensor", tag, settings["samples"])
                if tuple(result[key] for key in ("device", "device_uuid", "capability", "torch")) != environment:
                    raise ValueError("Base GroupedTensor runtime environment mismatch")
                base_grouped.append(result)
            sweeps.append(trio)
        if base_grouped and len(base_grouped) != len(sweeps):
            raise ValueError("Base GroupedTensor measurements are missing from some sweeps")

        row = {"id": index + 1, "tag": tag}
        for metric, suffix in (("median_us", ""), ("e2e_us", "_e2e")):
            row[f"base_grouped{suffix}_us"] = (
                statistics.median(result[metric] for result in base_grouped) if base_grouped else None
            )
            for arm, times in zip(("base", "head", "grouped"), zip(*sweeps)):
                row[f"{arm}{suffix}_us"] = statistics.median(t[metric] for t in times)
            row[f"ordinary{suffix}_ratio"] = statistics.median(h[metric] / b[metric] for b, h, g in sweeps)
            row[f"grouped{suffix}_ratio"] = statistics.median(g[metric] / h[metric] for b, h, g in sweeps)
        row["regression"] = max(row["ordinary_ratio"], row["ordinary_e2e_ratio"],
                                row["grouped_e2e_ratio"]) > 1 + tolerance
        rows.append(row)
    return rows


def plot_report(gate, output):
    """Plot device and end-to-end latency for both APIs on base and head."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = gate["rows"]
    figure, axes = plt.subplots(2, 1, figsize=(16, 9), constrained_layout=True)
    try:
        figure.suptitle(
            f"RTC GroupGemm (890P) | {gate['verdict']} | "
            f"{gate['base_sha'][:8]} -> {gate['head_sha'][:8]} | {gate['sweeps']} AB/BA sweeps"
        )
        if gate["error"]:
            # Do not plot empty bars that could suggest a pass when measurements are missing.
            for axis in axes:
                axis.set_axis_off()
            axes[0].text(0.5, 0.5, "ERROR: no valid paired measurements", ha="center", fontsize=18)
            axes[1].text(0.5, 0.5, "See the report and case/build logs.", ha="center", fontsize=14)
        else:
            ids = [row["id"] for row in rows]
            for axis, suffix, label in zip(axes, ("", "_e2e"), ("Device", "End-to-end")):
                series = [("base", "Base ordinary"), ("head", "PR ordinary"),
                          ("base_grouped", "Base GroupedTensor"), ("grouped", "PR GroupedTensor")]
                for i, (arm, name) in enumerate(series):
                    values = [r[f"{arm}{suffix}_us"] for r in rows]
                    points = [(case + (i - 1.5) * 0.2, value) for case, value in zip(ids, values)
                              if value is not None]
                    if points:
                        x, y = zip(*points)
                        axis.bar(x, y, 0.2, label=name)
                axis.set_ylabel(f"{label} latency (μs)")
                axis.legend()
            for axis in axes:
                axis.set_xticks(ids, [f"{i:02d}" for i in ids])
                axis.set_xlabel("case (lower latency is better)")
                axis.grid(axis="y", alpha=0.25)
                axis.set_axisbelow(True)
        figure.savefig(output, dpi=140)
    finally:
        plt.close(figure)


def report(args):
    out = Path(args.output)
    # The pod writes to NAS; the runner reads measurements and writes reports locally.
    source = Path(getattr(args, "input", None) or args.output)
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.cases)
    rows, error = [], None
    try:
        measurements = []
        for sweep in range(args.sweeps):
            pair = []
            for arm in ("base", "head"):
                path = source / arm / f"sweep-{sweep}" / "results.json"
                pair.append(json.loads(path.read_text(encoding="utf-8")))
            measurements.append(pair)
        rows = compare(cases, measurements, args.tolerance)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        error = str(exc)
    regressions = [r for r in rows if r["regression"]]
    verdict = "ERROR" if error else "REGRESSION" if regressions else "PASS"
    gate = {
        "verdict": verdict,
        "policy": args.policy,
        "tolerance": args.tolerance,
        "base_sha": args.base_sha,
        "head_sha": args.head_sha,
        "sweeps": args.sweeps,
        "rows": rows,
        "error": error,
    }
    (out / "gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    lines = [
        "### TE RTC GroupGemm performance gate (890P)",
        "",
        f"**{verdict}**. Policy: `{args.policy}`. Per-case latency tolerance: {args.tolerance:.0%}.",
        f"Compared base `{args.base_sha}` with PR `{args.head_sha}` over {args.sweeps} paired sweeps.",
        "",
        "Device time includes RTC GEMM and any launched metadata kernels. End-to-end time also includes Python submission and synchronization at the end of each batch.",
        "All groups use the same inputs and tile. Speedups use paired latency ratios; above 1× means faster.",
        "",
    ]
    if error:
        lines += ["Measurement or validation failed.", "", f"`{error}`", "", "See the build and per-case logs."]
    else:
        case_ids = ", ".join(f"{row['id']:02d}" for row in regressions)
        lines += [
            f"{len(regressions)}/{len(rows)} cases exceed tolerance" + (f" ({case_ids})." if case_ids else "."),
            "Device and end-to-end latency compare the standard API. GroupedTensor end-to-end latency is relative to the PR's standard API.",
        ]
        for suffix, title in (("", "Device"), ("_e2e", "End-to-end")):
            lines += ["", f"**{title}**", "",
                      "| Case | Base standard μs | PR standard μs | Base GroupedTensor μs | PR GroupedTensor μs | Standard speedup | Additional API speedup |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for row in rows:
                baseline = row[f"base_grouped{suffix}_us"]
                baseline_text = "Not measured" if baseline is None else f"{baseline:.2f}"
                lines.append(
                    f"| {row['id']:02d} | {row[f'base{suffix}_us']:.2f} | {row[f'head{suffix}_us']:.2f} | "
                    f"{baseline_text} | {row[f'grouped{suffix}_us']:.2f} | {1/row[f'ordinary{suffix}_ratio']:.3f}× | "
                    f"{1/row[f'grouped{suffix}_ratio']:.3f}× |"
                )
        lines += [
            "",
            "<details><summary>Full case list</summary>",
            "",
            "```text",
            *cases,
            "```",
            "</details>",
        ]
    (out / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if getattr(args, "plot", False):
        try:
            plot_report(gate, out / "gate.png")
        except Exception as exc:
            # Plots are for display only. Measurements still determine the report and gate exit code.
            print(f"::warning::RTC GroupGemm chart generation failed: {exc}", file=sys.stderr)
    print(
        f"::notice::RTC GroupGemm: {verdict}, policy={args.policy}, regressions={len(regressions)}"
    )
    if error:
        return 3
    if regressions and args.policy != "advisory":
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure")
    run.add_argument("--sweep", type=int, default=0, help="Reverse the API measurement order on odd sweeps")
    run.add_argument("--arm", choices=("base", "head"), default="head")
    run.add_argument("--python", default=sys.executable)
    run.add_argument("--replay", default=str(DEFAULT_REPLAY))
    run.add_argument("--output", required=True)
    run.add_argument("--cases", default=str(DEFAULT_CASES))
    run.add_argument("--warmup", type=int, default=5)
    run.add_argument("--iters", type=int, default=20)
    run.add_argument("--samples", type=int, default=5)
    run.add_argument("--timeout", type=int, default=600)
    run.add_argument("--only-case", type=int, help="Run only this case for local debugging (1-based)")
    summary = commands.add_parser("report")
    summary.add_argument("--output", required=True, help="Output directory for gate.json and gate.md")
    summary.add_argument("--input", help="Measurement input directory (defaults to --output)")
    summary.add_argument("--plot", action="store_true", help="Generate gate.png (requires matplotlib)")
    summary.add_argument("--cases", default=str(DEFAULT_CASES))
    summary.add_argument("--base-sha", required=True)
    summary.add_argument("--head-sha", required=True)
    summary.add_argument("--sweeps", type=int, default=4)
    summary.add_argument("--tolerance", type=float, default=0.05)
    summary.add_argument(
        "--policy", choices=("perf", "refactor", "advisory", "enforced"), default="enforced"
    )
    args = parser.parse_args()
    if args.command == "measure":
        if min(args.warmup, args.iters, args.samples, args.timeout) <= 0:
            parser.error("Measurement parameters must be positive")
        if args.only_case and not 1 <= args.only_case <= len(load_cases(args.cases)):
            parser.error("--only-case is out of range")
        return measure(args)
    return report(args)


if __name__ == "__main__":
    sys.exit(main())

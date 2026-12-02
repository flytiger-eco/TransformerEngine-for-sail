#!/usr/bin/env bash
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

# Usage: bash test.sh <head source directory> <merge-base SHA> <results directory>
# Build separate wheels and venvs and measure every case in AB/BA order on one PPU pod.
set -euo pipefail
SOURCE=$(realpath "$1")
BASE_SHA="$2"
OUT=$(realpath -m "$3")
SCRATCH=$(mktemp -d /tmp/te-rtc-ci.XXXXXX)
mkdir -p "$OUT/base" "$OUT/head"
GATE="$SOURCE/.github/scripts/rtc_grouped_gemm_gate.py"
REPLAY="$SOURCE/benchmarks/gemm/replay_tag.py"
CASES="$SOURCE/benchmarks/gemm/grouped_gemm_rtc_ci_cases.txt"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NVTE_FRAMEWORK=pytorch NVTE_WITH_NCCL_EP=0 NVTE_CUDA_ARCHS="80;89"
export MAX_JOBS="${MAX_JOBS:-16}" NVTE_BUILD_THREADS_PER_JOB="${NVTE_BUILD_THREADS_PER_JOB:-4}"
# Container PYTHONPATH and header paths must not reference another TE build.
unset PYTHONPATH NVTE_CUTLASS3_INCLUDE_DIR

git -C "$SOURCE" worktree add --detach "$SCRATCH/base" "$BASE_SHA"

build_arm() {
    local arm="$1" tree="$2"
    git -C "$tree" submodule update --init --recursive
    python3 -m venv --system-site-packages "$SCRATCH/$arm-venv"
    local py="$SCRATCH/$arm-venv/bin/python"
    # Install wheel-only build tools first so dependencies use newer packaging for metadata.
    "$py" -m pip install --upgrade --only-binary=:all: \
        packaging==24.2 setuptools==75.8.0 wheel==0.45.1 pybind11==3.1.0
    "$py" - <<'PY'
import packaging
import setuptools
from packaging.utils import canonicalize_version
from setuptools import _core_metadata

assert canonicalize_version("1.0.0", strip_trailing_zero=False) == "1.0.0"
assert _core_metadata._distribution_fullname("rtc-ci", "1.0.0") == "rtc_ci-1.0.0"
print(f"[RTC CI] packaging={packaging.__version__} ({packaging.__file__})")
print(f"[RTC CI] setuptools={setuptools.__version__} ({setuptools.__file__})")
PY
    # TE uses package metadata to locate C++ headers, not the frontend Python or DSL runtime.
    # Pin the required version to avoid extra CUDA bindings or replacing SDK dependencies.
    "$py" -m pip install --upgrade --no-deps --only-binary=:all: nvidia-cudnn-frontend==1.25.0
    "$py" - <<'PY'
from importlib.metadata import distribution
from pathlib import Path

frontend = distribution("nvidia-cudnn-frontend")
header = Path(frontend.locate_file("include/cudnn_frontend.h"))
assert header.is_file(), f"cuDNN frontend is missing a build header: {header}"
print(f"[RTC CI] cuDNN frontend={frontend.version}, header={header}")
PY
    # Install non-GPU dependencies before TE with --no-deps; keep transitive deps from replacing SDK torch.
    "$py" - <<'PY'
import json
import sys
from importlib.metadata import version
from pathlib import Path
import torch

prefix = Path(sys.prefix)
sdk = {"version": version("torch"), "path": str(Path(torch.__file__).resolve())}
(prefix / "rtc-ci-sdk.json").write_text(json.dumps(sdk), encoding="utf-8")
(prefix / "rtc-ci-sdk-constraints.txt").write_text(
    f"torch=={sdk['version']}\npackaging==24.2\nnvidia-cudnn-frontend==1.25.0\n",
    encoding="utf-8",
)
print(f"[RTC CI] Keeping SDK torch: {sdk}")
PY
    "$py" -m pip install --only-binary=:all: --constraint "$SCRATCH/$arm-venv/rtc-ci-sdk-constraints.txt" \
        pydantic 'importlib-metadata>=1.0' einops onnx onnxscript nvdlfw-inspect
    mkdir -p "$SCRATCH/$arm-wheel"
    (
        cd "$tree"
        "$py" -m pip wheel -v --no-build-isolation --no-deps . -w "$SCRATCH/$arm-wheel"
    )
    # Keep the preinstalled TE and torch; the current TE wheel must take precedence in the venv.
    "$py" -m pip install --ignore-installed --no-deps "$SCRATCH/$arm-wheel"/transformer_engine*.whl
    # Import outside the source tree and fail early rather than launching workers that will all fail.
    (
        cd "$SCRATCH"
        "$py" - <<'PY'
import json
import sys
from importlib.metadata import version
from pathlib import Path
import torch
import transformer_engine
import transformer_engine.pytorch
from transformer_engine.common import _get_shared_object_file
from transformer_engine.pytorch.cpp_extensions.gemm import general_grouped_gemm

prefix = Path(sys.prefix).resolve()
sdk = json.loads((prefix / "rtc-ci-sdk.json").read_text(encoding="utf-8"))
assert version("torch") == sdk["version"], "SDK torch version changed"
assert str(Path(torch.__file__).resolve()) == sdk["path"], "SDK torch path changed"
for path in (transformer_engine.__file__, transformer_engine.pytorch.__file__,
             _get_shared_object_file("core"), _get_shared_object_file("torch")):
    assert Path(path).resolve().is_relative_to(prefix), f"TE must come from the current venv: {path}"
    print(f"[RTC CI] Import preflight: {path}")
site = Path(transformer_engine.__file__).resolve().parent.parent
headers = site / "include/cutlass3/cutlass/cutlass.h"
assert headers.is_file(), f"Wheel is missing RTC headers: {headers}"
assert callable(general_grouped_gemm), "GroupedGemm entry point is not callable"
assert torch.cuda.is_available(), "An available PPU is required; the test cannot be skipped"
assert torch.cuda.get_device_capability(0) in ((8, 0), (8, 9)), "Device does not support RTC"
print(f"[RTC CI] Runtime preflight passed; RTC headers={headers}")
PY
    )
}

build_arm base "$SCRATCH/base" 2>&1 | tee "$OUT/base-build.log"
build_arm head "$SOURCE" 2>&1 | tee "$OUT/head-build.log"

# Use the same harness and cases from head for both arms, not the older tests from base.
cd "$SCRATCH"
for sweep in 0 1 2 3; do
    if (( sweep % 2 == 0 )); then
        arms=(base head)
    else
        arms=(head base)
    fi
    for arm in "${arms[@]}"; do
        export RTC_CI_EXPECTED_PREFIX="$SCRATCH/$arm-venv"
        python3 "$GATE" measure --python "$SCRATCH/$arm-venv/bin/python" \
            --replay "$REPLAY" --cases "$CASES" --output "$OUT/$arm/sweep-$sweep" \
            --warmup 5 --iters 20 --samples 5 \
            2>&1 | tee "$OUT/$arm/sweep-$sweep.log" || true
    done
done
# Collect the remaining cases after failures; the runner always evaluates the final verdict.

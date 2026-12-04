#!/usr/bin/env bash
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

# Usage: bash test.sh <head source directory> <merge-base SHA> <results directory> [wheel reuse directory]
# Build separate wheels and venvs and measure every case in AB/BA order on one PPU pod.
# The optional fourth argument points to a NAS wheel cache with a commit file beside each wheel:
#   - Head: Prefer the wheel produced by ppu-890-build and skip the local build on a hit.
#   - Base: Use the merge-base SHA plus the build-overlay digest as the cache key.
# Check both commit and baseline-patch markers before reuse; a mismatch builds locally.
# Cached and local wheels use identical build settings (same image, NVTE_CUDA_ARCHS="80;89",
# and pip wheel --no-build-isolation --no-deps), so paired measurements stay comparable.
set -euo pipefail
SOURCE=$(realpath "$1")
BASE_SHA="$2"
OUT=$(realpath -m "$3")
WHEEL_REUSE="${4:-}"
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
compat_flags=()
if [[ "${5:-grouped-gemm}" == "mega-moe" ]]; then compat_flags+=(--mega-moe); fi
BASE_COMPAT_DIGEST=$(python3 "$GATE" prepare-baseline --source "$SOURCE" --tree "$SCRATCH/base" \
    --base-sha "$BASE_SHA" --output "$OUT" "${compat_flags[@]}")
BASE_CACHE_SUFFIX="${BASE_COMPAT_DIGEST:+-compat-$BASE_COMPAT_DIGEST}"

# Verify a wheel directory against the requested SHA and print the directory path on success.
# The directory must contain transformer_engine*.whl and a commit file matching the requested SHA.
verify_wheel_dir() {
    local dir="$1" sha="$2" compat_digest="${3:-}"
    [[ -n "$dir" && -d "$dir" ]] || return 1
    local marker
    marker=$(cat "$dir/commit" 2>/dev/null || true)
    [[ "$marker" == "$sha" ]] || return 1
    [[ "$(cat "$dir/baseline-patch" 2>/dev/null || true)" == "$compat_digest" ]] || return 1
    ls "$dir"/transformer_engine*.whl >/dev/null 2>&1 || return 1
    printf '%s\n' "$dir"
}

# Publish a wheel and its commit marker to the NAS reuse directory for the base cache.
# PRs share the cache by SHA and overlay digest. Never replace another job's valid entry.
# Treat an existing nonempty directory with the same name as another job's successful publication.
# Rename the staged directory atomically. If staging fails, return an error without publishing it.
publish_wheel_cache() {
    local dest="$1" src_dir="$2" sha="$3" compat_digest="${4:-}"
    mkdir -p "$(dirname "$dest")"
    if verify_wheel_dir "$dest" "$sha" "$compat_digest" >/dev/null; then
        echo "[RTC CI] A valid cache already exists; leaving it unchanged: $dest"
        return 0
    fi
    local tmp
    tmp=$(mktemp -d "$(dirname "$dest")/.tmp-XXXXXX") || return 1
    # Abort on staging errors so later jobs cannot install an incomplete wheel.
    if ! { cp "$src_dir"/transformer_engine*.whl "$tmp/" \
            && printf '%s\n' "$sha" > "$tmp/commit" \
            && printf '%s\n' "$compat_digest" > "$tmp/baseline-patch" \
            && ls "$tmp"/transformer_engine*.whl >/dev/null 2>&1; }; then
        rm -rf "$tmp" 2>/dev/null || true
        return 1
    fi
    if [[ -d "$dest" ]] && ls "$dest"/transformer_engine*.whl >/dev/null 2>&1; then
        # Another job published different contents for the same SHA. Leave its directory alone.
        rm -rf "$tmp" 2>/dev/null || true
        echo "[RTC CI] Another job owns the cache directory; leaving it unchanged: $dest"
        return 0
    fi
    # Moving to a new path publishes atomically; the caller handles errors or cleanup.
    mv "$tmp" "$dest" || { rm -rf "$tmp" 2>/dev/null || true; return 1; }
}

build_arm() {
    # sha identifies the arm's commit for validation; reuse_dir is the candidate wheel directory. Both are optional.
    # The legacy two-argument form (used by CPU tests) leaves both empty and builds locally.
    local arm="$1" tree="$2"
    local sha="" reuse_dir="" compat_digest="${5:-}"
    if (( $# >= 3 )); then sha="$3"; fi
    if (( $# >= 4 )); then reuse_dir="$4"; fi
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
    "$py" -m pip install --upgrade --no-deps --only-binary=:all: nvidia-cudnn-frontend==1.31.0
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
    f"torch=={sdk['version']}\npackaging==24.2\nnvidia-cudnn-frontend==1.31.0\n",
    encoding="utf-8",
)
print(f"[RTC CI] Keeping SDK torch: {sdk}")
PY
    "$py" -m pip install --only-binary=:all: --constraint "$SCRATCH/$arm-venv/rtc-ci-sdk-constraints.txt" \
        pydantic 'importlib-metadata>=1.0' einops onnx onnxscript nvdlfw-inspect
    mkdir -p "$SCRATCH/$arm-wheel"
    local reuse_from=""
    # If the caller only passes arm and tree, as in CPU tests, fall back to a local build.
    if [[ -n "${WHEEL_REUSE:-}" && -n "$reuse_dir" ]]; then
        reuse_from=$(verify_wheel_dir "$reuse_dir" "$sha" "$compat_digest" || true)
    fi
    if [[ -n "$reuse_from" ]]; then
        echo "[RTC CI] $arm arm is reusing wheel: $reuse_from (commit=$sha; skipping local build)"
        cp "$reuse_from"/transformer_engine*.whl "$SCRATCH/$arm-wheel/"
    else
        echo "[RTC CI] $arm arm is building a wheel locally (commit=${sha})"
        (
            cd "$tree"
            "$py" -m pip wheel -v --no-build-isolation --no-deps . -w "$SCRATCH/$arm-wheel"
        )
        # Cache the base wheel after a successful build. The head cache is populated by ppu-890-build.
        if [[ "$arm" == "base" && -n "${WHEEL_REUSE:-}" ]]; then
            local cache_dir="$WHEEL_REUSE/cache-$sha${compat_digest:+-compat-$compat_digest}"
            publish_wheel_cache "$cache_dir" "$SCRATCH/$arm-wheel" "$sha" "$compat_digest" \
                && echo "[RTC CI] Base wheel cached at $cache_dir" \
                || echo "[RTC CI] warning: Failed to cache the base wheel; measurements are unaffected"
        fi
    fi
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

build_arm base "$SCRATCH/base" "$BASE_SHA" \
    "${WHEEL_REUSE:+$WHEEL_REUSE/cache-$BASE_SHA$BASE_CACHE_SUFFIX}" "$BASE_COMPAT_DIGEST" \
    2>&1 | tee "$OUT/base-build.log"

# If the workflow is waiting for the parallel ppu-890-build wheel, let its background
# subshell publish it to wheels/build-<sha>/. Wait until its PID file is gone or the wheel is ready,
# then call build_arm head. Reuse on a hit; build locally on timeout or failure.
HEAD_SHA=$(git -C "$SOURCE" rev-parse HEAD)
if [[ -n "${WHEEL_REUSE:-}" && -f "$OUT/.head-wait.pid" ]]; then
    WAIT_PID=$(cat "$OUT/.head-wait.pid")
    while kill -0 "$WAIT_PID" 2>/dev/null; do
        sleep 10
    done
    # Waiting is over. Check whether reuse is possible; build_arm verifies the commit again.
    if [[ -f "$WHEEL_REUSE/build-$HEAD_SHA/commit" ]] \
       && ls "$WHEEL_REUSE/build-$HEAD_SHA"/transformer_engine*.whl >/dev/null 2>&1; then
        echo "[RTC CI] Found the ppu-890-build wheel for head: $WHEEL_REUSE/build-$HEAD_SHA"
    else
        echo "[RTC CI] Head wheel unavailable after waiting (timeout or failure); building locally"
    fi
fi
build_arm head "$SOURCE" "$HEAD_SHA" "${WHEEL_REUSE:+$WHEEL_REUSE/build-$HEAD_SHA}" 2>&1 | tee "$OUT/head-build.log"

# Use the same harness and cases from head for both arms, not the older tests from base.
cd "$SCRATCH"
if [[ "${5:-grouped-gemm}" == "mega-moe" ]]; then
    exec bash "$SOURCE/qa/L0_pytorch_mega_moe_rtc/test.sh" "$SOURCE" "$SCRATCH" "$OUT"
fi
for sweep in 0 1 2 3; do
    if (( sweep % 2 == 0 )); then
        arms=(base head)
    else
        arms=(head base)
    fi
    for arm in "${arms[@]}"; do
        export RTC_CI_EXPECTED_PREFIX="$SCRATCH/$arm-venv"
        python3 "$GATE" measure --arm "$arm" --sweep "$sweep" --python "$SCRATCH/$arm-venv/bin/python" \
            --replay "$REPLAY" --cases "$CASES" --output "$OUT/$arm/sweep-$sweep" \
            --warmup 5 --iters 20 --samples 5 \
            2>&1 | tee "$OUT/$arm/sweep-$sweep.log" || true
    done
done
# Collect the remaining cases after failures; the runner always evaluates the final verdict.

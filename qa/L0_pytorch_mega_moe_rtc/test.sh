#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.
set -euo pipefail
source_dir=$1
scratch=$2
out=$3
base_sha=$(git -C "$scratch/base" rev-parse HEAD)
world_size=${MEGA_MOE_CI_WORLD_SIZE:-8}
[[ "$world_size" =~ ^(8|32)$ ]] || exit 2
node_rank=${NODE_RANK:-0}
if [[ "$world_size" == 8 ]]; then
    node_rank=0
else
    [[ ${NNODES:-0} == 4 && ${NPROC_PER_NODE:-0} == 8 && "$node_rank" =~ ^[0-3]$ ]]
    : "${MASTER_ADDR:?EP32 requires MASTER_ADDR}" "${MASTER_PORT:?EP32 requires MASTER_PORT}"
    export NVTE_MOE_FUSED_TRAINING=1 DEEPEP_NUM_MAX_ICN_PEERS=32 PCCL_MNNVL_ENABLE=1
    launch=(-m torch.distributed.run --nnodes=4 --nproc-per-node=8 --node-rank="$node_rank"
            --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT")
fi
mkdir -p "$out"/{base,head,deepep,captures}
if [[ "$node_rank" == 0 ]]; then : > "$out/cases.txt"; fi
if [[ "$world_size" == 8 ]]; then
    "$scratch/head-venv/bin/python" -m pip install --no-deps --no-build-isolation \
        --index-url https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple \
        'deep-ep==2.2.1+v0.1.0.ppu2.2.0'
    "$scratch/head-venv/bin/python" -m pip install --only-binary=:all: 'matplotlib>=3.7,<4'
else
    # Install dependencies once before launching all hosts against the shared venv.
    "$scratch/head-venv/bin/python" -c 'import deep_ep, matplotlib'
fi
while read -r world file call name model tokens extra; do
    [[ -z "$world" || "$world" == \#* ]] && continue
    [[ "$world" =~ ^([1-8]|32)$ && -n "$call" && "$name" =~ ^[a-zA-Z0-9_.-]+$ && -z "$extra" ]] || exit 2
    if [[ "$world_size" == 8 ]]; then
        [[ "$world" != 32 ]] || continue
        launch=(-m torch.distributed.run --standalone --nproc-per-node="$world")
    else
        [[ "$world" == 32 ]] || continue
    fi
    if [[ "$file" == synthetic-swiglu || "$file" == synthetic-situglu ]]; then
        [[ "$world" == 8 && "$call" == kimi-k3-ep8-random-8192-s73 ]] || exit 2
        activation=${file#synthetic-}
        control=base
        if [[ "$activation" == situglu ]]; then
            # A wheel predating the activation argument can only run SwiGLU.
            control=$("$scratch/base-venv/bin/python" -c '
import inspect
from transformer_engine.pytorch import bf16_mega_moe
print("base" if "activation" in inspect.signature(bf16_mega_moe).parameters else "arithmetic")')
        fi
        echo "$name $world $call $activation $control" >> "$out/cases.txt"
        k3=("$source_dir/qa/L0_pytorch_mega_moe_rtc/replay_k3.py" "$out" "$name" "$call"
            --activation "$activation" --control "$control")
        # Bracket the two head/DeepEP sweeps with the actual merge-base wheel.
        if [[ "$control" == base ]]; then
            "$scratch/base-venv/bin/python" "${launch[@]}" "${k3[@]}" --base-sweep 0
        fi
        "$scratch/head-venv/bin/python" "${launch[@]}" "${k3[@]}"
        if [[ "$control" == base ]]; then
            "$scratch/base-venv/bin/python" "${launch[@]}" "${k3[@]}" --base-sweep 1
        fi
        continue
    fi
    head_flags=()
    if [[ "$file" =~ ^synthetic-qwen122-(1024|4096)$ ]]; then
        [[ "$world" == 8 ]] || exit 2
        model=qwen35-122b-a10b
        tokens=${BASH_REMATCH[1]}
        file="$file.tags"
    fi
    [[ "$file" =~ ^[a-zA-Z0-9_-]+(\.[a-zA-Z0-9_-]+)*\.tags$ ]] || exit 2
    if [[ "$world" == 32 || -n "$model" ]]; then
        [[ -n "$model" && "$tokens" =~ ^[1-9][0-9]*$ ]] || exit 2
        log="$out/captures/$file"
        NVTE_MOE_CAPTURE_TAG=routes NVTE_MOE_CAPTURE_RUN="$model" \
            "$scratch/head-venv/bin/python" "${launch[@]}" \
            "$source_dir/qa/L0_pytorch_mega_moe_rtc/capture_case.py" \
            --model "$model" --tokens "$tokens" --output "$log"
        # The merge base may fall back at 1K or on EP32. Require fused training on the head only.
        head_flags+=(--expect-ep8-training)
    else
        log="$source_dir/qa/L0_pytorch_mega_moe_rtc/tags/$file"
        if [[ ! -f "$log" ]]; then log="${MEGA_MOE_CI_CAPTURES:-/mnt/wl_nas/te-ci/mega-moe/captures}/$file"; fi
    fi
    if [[ "$node_rank" == 0 ]]; then echo "$name $world $call" >> "$out/cases.txt"; fi
    for sweep in 0 1; do
        flags=()
        if (( sweep == 0 )); then flags+=(--profile-stages); fi
        "$scratch/base-venv/bin/python" "${launch[@]}" "$source_dir/benchmarks/gemm/replay_mega_moe.py" \
            "$log" --call "$call" "${flags[@]}" --output "$out/base/$name-$sweep.json"
        if (( sweep == 0 )); then
            "$scratch/head-venv/bin/python" "${launch[@]}" \
                "$source_dir/qa/L0_pytorch_mega_moe_rtc/replay_head_sweeps.py" \
                "$out" "$name" "$log" --call "$call" "${head_flags[@]}"
        fi
    done
done < "$source_dir/qa/L0_pytorch_mega_moe_rtc/cases.txt"
if [[ "$node_rank" == 0 ]]; then
    "$scratch/head-venv/bin/python" "$source_dir/qa/L0_pytorch_mega_moe_rtc/compare.py" "$out" \
        --baseline-commit "$base_sha"
fi

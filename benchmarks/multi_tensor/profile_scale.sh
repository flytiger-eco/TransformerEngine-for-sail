#!/usr/bin/env bash
# Run from the checkout root with the PPU SDK environment active.
set -euo pipefail
libdir=$(realpath "${1:?pass the directory containing libtransformer_engine.so}")
dest=$(realpath -m "${2:?pass a fresh results directory}")
mkdir "$dest"
export LD_LIBRARY_PATH="$libdir:${LD_LIBRARY_PATH:-}"
c++ -O3 -std=c++17 benchmarks/multi_tensor/scale_bench.cpp \
    -Itransformer_engine/common/include -I"$CUDA_HOME/include" \
    -L"$libdir" -L"$CUDA_HOME/lib64" -ltransformer_engine -lcudart -o "$dest/scale_bench"

cases=(
    '1 1 65536 fp32 fp32 0'
    '64 32 65536 fp32 fp32 0'
    '1024 32 65536 fp32 fp32 0'
    '16 65536 65536 bf16 fp32 0'
    '16 65537 65536 bf16 fp32 0'
    '16 1048577 65536 fp32 fp32 0'
    '16 1048577 65536 fp16 fp16 0'
    '16 1048577 65536 fp32 bf16 0'
    '16 65537 65536 bf16 fp32 1'
    '65 555 333 fp16 fp32 0'
    '1 20971521 65536 fp32 fp32 0'
)
echo 'count,numel,chunk,in,out,offset,batches,reps,submit_us,elapsed_us' > "$dest/timing.csv"
for spec in "${cases[@]}"; do
    read -ra args <<< "$spec"
    "$dest/scale_bench" "${args[@]}" 31 5 >> "$dest/timing.csv"
done

# All selected cases use one grid per call. Skip five complete warmups.
for i in 1 3 4 5 6 8; do
    read -ra args <<< "${cases[i]}"
    name="$dest/${args[0]}x${args[1]}-${args[3]}-${args[4]}-o${args[5]}"
    CUDA_LAUNCH_BLOCKING=1 acu --set full -k 'regex:multi_tensor_apply_kernel' -s 5 -c 1 \
        -o "$name.acurep" "$dest/scale_bench" "${args[@]}" 1 1 > "$name.log" 2>&1
    LC_ALL=C LANG=C acu -i "$name.acurep" --page details > "$name.details"
    LC_ALL=C LANG=C acu -i "$name.acurep" --page raw --csv-file "$name.csv" >/dev/null
done

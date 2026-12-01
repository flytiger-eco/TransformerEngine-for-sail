# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare eager kernel profiles or state digests for pointwise optimizer workloads."""

import argparse
import hashlib

import torch

import transformer_engine.pytorch
import transformer_engine_torch as tex
from transformer_engine.pytorch.optimizers import MultiTensorApply

from benchmark_multi_tensor_scale import graph_time_us


F, H, B = torch.float32, torch.float16, torch.bfloat16
# We exercise each supported SGD layout and both Adam layouts.
CASES = {
    "sgd_fp32": ("sgd", [65536], [F, F, F], 65536),
    "sgd_half": ("sgd", [65539] * 17, [H, H, H], 65536),
    "sgd_master": ("sgd", [131073, 65535, 3], [H, F, F, H], 65536),
    "sgd_many": ("sgd", [333] * 77, [F, F, F, H], 333),
    "adam_fp32": ("adam", [65536], [F, F, F, F], 65536),
    "adam_bf16": ("adam", [31 * 65536 + 1], [B, B, F, F], 65536),
    "adam_master": ("adam", [65535, 65536, 65537], [H, H, B, B, F], 65536),
    "adam_many": ("adam", [777] * 75, [B, F, F, F], 333),
    "adam_rollover": ("adam", [333 * 321 + 1, 17], [F, F, F, F], 333),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "time", "check"))
    args = parser.parse_args()
    for name, (kind, sizes, dtypes, chunk) in CASES.items():
        generator = torch.Generator().manual_seed(71)
        buffers, lists = [], []
        for dtype in dtypes:
            tensors = []
            for n in sizes:
                # Nonnegative initial second moments. Keep guards on both sides.
                storage = torch.rand(n + 2, generator=generator).to(device="cuda", dtype=dtype)
                buffers.append(storage)
                tensors.append(storage[1:-1])
            lists.append(tensors)
        flag = torch.zeros(1, device="cuda", dtype=torch.int32)
        apply = MultiTensorApply(chunk)

        def run(step=1):
            if kind == "adam":
                apply(tex.multi_tensor_adam, flag, lists, 0.001, 0.9, 0.999, 1e-8,
                      step, step % 2, 1, 0.03)
            else:
                apply(tex.multi_tensor_sgd, flag, lists, 0.03, 0.9, 0.0, 0.001,
                      step % 2 == 1, step == 1, step % 2 == 0, 0.75)

        run()
        torch.cuda.synchronize()
        if args.mode == "check":
            for step in (2, 3, 4):
                flag.fill_(int(kind == "sgd" and step == 3))
                run(step)
            digest = hashlib.sha256()
            for storage in buffers:
                digest.update(storage.view(torch.uint8).cpu().numpy().tobytes())
            print(name, digest.hexdigest(), flush=True)
        elif args.mode == "time":
            print(f"{name},{graph_time_us(run):.3f}", flush=True)
        else:
            print(name, flush=True)


if __name__ == "__main__":
    main()

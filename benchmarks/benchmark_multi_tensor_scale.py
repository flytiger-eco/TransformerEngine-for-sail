# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Profile multi-tensor scale through its PyTorch entry point on a fixed case matrix."""

import argparse
import statistics

import torch

import transformer_engine.pytorch
import transformer_engine_torch as tex
from transformer_engine.pytorch.optimizers import MultiTensorApply


# sizes, input/output dtype, storage offset, logical chunk size, device scale
F, H, B = torch.float32, torch.float16, torch.bfloat16
CASES = {
    "odd_fp32": ([127 * 65536 + 3], F, F, 0, 65536, False),
    "aligned_fp32": ([127 * 65536], F, F, 0, 65536, False),
    "odd_bf16_fp32": ([31 * 65536 + 1], B, F, 0, 65536, True),
    "single_chunk": ([65536], H, H, 0, 65536, False),
    "short_list": ([4095, 8193, 777, 555], F, B, 0, 65536, True),
    "many_tensors": ([2048] * 64, H, F, 0, 65536, False),
    "offset": ([16 * 65536 + 1], F, F, 1, 65536, False),
    "odd_chunk": ([60001], B, B, 0, 333, True),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "time"))
    parser.add_argument("cases", nargs="*", help="Case names in profiling order")
    args = parser.parse_args()
    torch.manual_seed(103)
    for name in args.cases or CASES:
        sizes, itype, otype, offset, chunk, device_scale = CASES[name]
        xs = [torch.randn(n + offset, device="cuda", dtype=itype)[offset:] for n in sizes]
        ys = [torch.empty(n + offset, device="cuda", dtype=otype)[offset:] for n in sizes]
        scale = torch.tensor(0.75, device="cuda") if device_scale else 0.75
        op = tex.multi_tensor_scale_tensor if device_scale else tex.multi_tensor_scale
        flag = torch.zeros(1, device="cuda", dtype=torch.int32)
        apply = MultiTensorApply(chunk)

        def run():
            apply(op, flag, [xs, ys], scale)

        run()
        torch.cuda.synchronize()
        for x, y in zip(xs, ys):
            torch.testing.assert_close(y, (x.float() * 0.75).to(otype), rtol=0, atol=0)
        assert flag.item() == 0
        if args.mode == "time":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(32):
                    run()
            graph.replay()
            samples = []
            for _ in range(11):
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples.append(begin.elapsed_time(end) * 1000 / 32)
            print(f"{name},{statistics.median(samples):.3f}", flush=True)
        else:
            print(name, flush=True)


if __name__ == "__main__":
    main()

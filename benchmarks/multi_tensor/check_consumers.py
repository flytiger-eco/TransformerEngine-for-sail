# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.
"""Fingerprint public multi-tensor consumers on mixed shapes and nonconstant inputs."""

import argparse
import hashlib
import statistics
import time

import torch
from transformer_engine.pytorch.optimizers import FusedAdam, FusedSGD, MultiTensorApply
import transformer_engine_torch as tex


def digest(tensors):
    result = hashlib.sha256()
    for t in tensors:
        result.update(t.detach().flatten().view(torch.uint8).cpu().numpy().tobytes())
    return result.hexdigest()


def main(profile, timing):
    generator = torch.Generator().manual_seed(314)
    shapes = [(3,), (11, 21), (16, 4096), (1, 65537), (7, 3, 37)]
    inputs = [torch.randn(s, generator=generator).cuda().bfloat16() for s in shapes]
    outputs = [torch.empty_like(x, dtype=torch.float32) for x in inputs]
    amax = [x.float().abs() for x in inputs]
    scales = [torch.empty_like(x) for x in amax]
    inverses = [torch.empty_like(x) for x in amax]
    adam_params = [torch.nn.Parameter(x.clone()) for x in inputs]
    sgd_params = [torch.nn.Parameter(x.float()) for x in inputs]
    for p in adam_params + sgd_params:
        p.grad = torch.randn(p.shape, generator=generator).to(p)
    adam = FusedAdam(adam_params, lr=0.001)
    sgd = FusedSGD(sgd_params, lr=0.01, momentum=0.9)
    apply = MultiTensorApply(65536)
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    factor = torch.tensor(-0.75, device="cuda")

    calls = {
        "scale_tensor": lambda: apply(tex.multi_tensor_scale_tensor, flag, [inputs, outputs], factor),
        "l2": lambda: apply(tex.multi_tensor_l2norm, flag, [inputs], True),
        "compute_scale": lambda: apply(
            tex.multi_tensor_compute_scale_and_scale_inv,
            flag,
            [amax, scales, inverses],
            448.0,
            True,
            0.0,
        ),
        "adam": adam.step,
        "sgd": sgd.step,
    }
    for i in range(4):
        if profile and i == 3:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
        results = {name: call() for name, call in calls.items()}
    torch.cuda.synchronize()
    if profile:
        torch.cuda.cudart().cudaProfilerStop()
    for name, values in (
        ("scale_tensor", outputs + [flag]),
        ("l2", results["l2"]),
        ("compute_scale", scales + inverses),
    ):
        print(name, digest(values))
    for name, optimizer, params in (("adam", adam, adam_params), ("sgd", sgd, sgd_params)):
        state = [
            v
            for p in params
            for _, v in sorted(optimizer.state[p].items())
            if isinstance(v, torch.Tensor)
        ]
        print(name, digest(params + state))
    if timing:
        for name, call in calls.items():
            samples = []
            for _ in range(31):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                for _ in range(5):
                    call()
                torch.cuda.synchronize()
                samples.append((time.perf_counter_ns() - start) / 5000)
            print("elapsed_us", name, statistics.median(samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true", help="profile the fourth invocation")
    parser.add_argument("--timing", action="store_true", help="time complete Python calls")
    args = parser.parse_args()
    main(args.profile, args.timing)

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare TE permutation + all-to-all with wheel-provided SAIL EP8 transport.

torchrun --standalone --nproc-per-node=8 benchmarks/benchmark_sail_ep8.py
Timings cover transport forward and backward only, excluding expert compute.
"""

import argparse
import json
import math
import os
import statistics
import time

import torch
import torch.distributed as dist

from transformer_engine.pytorch.ep import FusedMoETransport
from transformer_engine.pytorch.permutation import (
    moe_permute_with_probs,
    moe_sort_chunks_by_index,
    moe_sort_chunks_by_index_with_probs,
    moe_unpermute,
)

CASES = {
    "pair2049": ([2049] * 8, "pair"),
    "uneven": ([17, 65, 257, 513, 1025, 1537, 2047, 2048], "pair"),
    "uniform": ([2048] * 8, "uniform"),
    "single_owner": ([4099] * 8, "single_owner"),
    "skew": ([8192] * 8, "skew"),
    "mixed": ([8192] * 8, "mixed"),
    "pair8192": ([8192] * 8, "pair"),
}


def routes(n, rank, kind):
    token = torch.arange(n)[:, None]
    slot = torch.arange(8)[None, :]
    if kind == "mixed":
        gen = torch.Generator().manual_seed(42 + rank)
        return torch.rand((n, 256), generator=gen).topk(8, dim=1).indices
    if kind in ("pair", "single_owner"):
        owner = (token + rank + (slot // 2 if kind == "pair" else 0)) % 8
        return owner * 32 + (token * 7 + slot + rank) % 32
    ids = slot * 32 + (token * 7 + slot * 5 + rank) % 32
    if kind == "skew":
        selected = token[:, 0] % 5 != 0
        ids[selected, :3] = (token[selected] * 5 + slot[:, :3] + rank) % 32
    return ids


def inputs(sizes, kind, rank, device):
    ids = [routes(n, r, kind) for r, n in enumerate(sizes)]
    rows = sum(int((idx // 32 == rank).sum()) for idx in ids)
    n = sizes[rank]
    mask = torch.zeros(n, 256, dtype=torch.bool).scatter_(1, ids[rank], True).to(device)
    gen = torch.Generator(device=device).manual_seed(7139 + rank)
    probs = torch.rand((n, 256), device=device, generator=gen).add_(0.01) * mask
    probs = (probs / probs.sum(-1, keepdim=True)).requires_grad_()

    def sample(length):
        return torch.randn((length, 2048), dtype=torch.bfloat16, device=device, generator=gen)

    return (
        sample(n).requires_grad_(),
        mask,
        probs,
        sample(rows).requires_grad_(),
        sample(n),
        sample(rows),
        torch.randn(rows, device=device, generator=gen),
    )


class AllToAll(torch.autograd.Function):
    """Variable-length all-to-all with the reverse exchange in backward."""

    @staticmethod
    def forward(ctx, x, send, recv):
        ctx.send, ctx.recv = send, recv
        out = x.new_empty((sum(recv), *x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), recv, send)
        return out

    @staticmethod
    def backward(ctx, grad):
        return AllToAll.apply(grad, ctx.recv, ctx.send), None, None


def native(x, mask, probs, y, order, inverse):
    counts = mask.sum(0, dtype=torch.int32)
    reports = counts.new_empty(8 * 256)
    dist.all_gather_into_tensor(reports, counts)
    packed, weights, restore = moe_permute_with_probs(x, probs, mask, num_out_tokens=len(x) * 8)
    local = reports.view(8, 8, 32)[:, dist.get_rank()].contiguous()
    # Transfer all split metadata with a single host synchronization.
    splits = torch.cat((counts.view(8, 32).sum(1), local.sum(1), local.sum(0))).cpu()
    send, recv, per_expert = splits[:8].tolist(), splits[8:16].tolist(), splits[16:]
    packed = AllToAll.apply(packed, send, recv)
    weights = AllToAll.apply(weights, send, recv)
    packed, weights = moe_sort_chunks_by_index_with_probs(packed, weights, local.flatten(), order)
    returned = moe_sort_chunks_by_index(y, local.T.contiguous().flatten(), inverse)
    returned = AllToAll.apply(returned, recv, send)
    return packed, per_expert, weights, moe_unpermute(returned, restore, restore_shape=x.shape)


def run(transport, sample, order, inverse):
    x, mask, probs, y, dy, dpacked, dw = sample
    if transport is None:
        packed, counts, weights, output = native(x, mask, probs, y, order, inverse)
    else:
        packed, counts, weights, handle = transport.try_dispatch(x, routing_map=mask, probs=probs)
        output = transport.combine(y, handle=handle)
    (dy_owner,) = torch.autograd.grad(output, y, dy)
    dx, dp = torch.autograd.grad((packed, weights), (x, probs), (dpacked, dw.view_as(weights)))
    return packed.detach(), counts, weights.detach().flatten(), output.detach(), dy_owner, dx, dp


def timed(*args):
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = run(*args)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    duration = torch.tensor(elapsed, dtype=torch.float64, device=result[0].device)
    dist.all_reduce(duration, op=dist.ReduceOp.MAX)
    return result, duration.item()


def benchmark(case, args, transport, device):
    sample = inputs(*CASES[case], dist.get_rank(), device)
    index = torch.arange(256, device=device, dtype=torch.int32)
    params = (sample, index.view(8, 32).T.flatten(), index.view(32, 8).T.flatten())
    reference, first_a = timed(None, *params)
    candidate, first_b = timed(transport, *params)
    checks = [
        a.shape == b.shape
        and a.dtype == b.dtype
        and a.device == b.device
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        for a, b in zip(reference, candidate, strict=True)
    ]
    flags = torch.tensor(checks, device=device, dtype=torch.int32)
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if not all(flags.tolist()):
        raise AssertionError(f"{case} bitwise checks failed: {flags.tolist()}")
    del reference, candidate
    times = {"native": [], "fused": []}
    for pair in range(-args.warmup, args.pairs):
        order = list(times) if pair % 2 == 0 else list(reversed(times))
        for label in order:
            result, ms = timed(None if label == "native" else transport, *params)
            del result
            if pair >= 0:
                times[label].append(ms)
    if dist.get_rank() == 0:
        report = {
            "case": case,
            "first_ms": {"native": first_a, "fused": first_b},
            "paired_ms": times,
        }
        for label, series in times.items():
            report[label] = {
                "mean_ms": statistics.mean(series),
                "median_ms": statistics.median(series),
                "p95_ms": sorted(series)[math.ceil(len(series) * 0.95) - 1],
            }
        report["latency_reduction_pct"] = 100 * (1 - sum(times["fused"]) / sum(times["native"]))
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    if args.warmup < 0 or args.pairs < 1:
        parser.error("Expected nonnegative warmup and positive pair count")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=False)
    dist.init_process_group("nccl")
    try:
        transport = FusedMoETransport.try_create(
            ep_group=dist.group.WORLD,
            device=device,
            num_experts=256,
            top_k=8,
            hidden_size=2048,
            dtype=torch.bfloat16,
            mode="1",
        )
        for case in [args.case] if args.case else CASES:
            benchmark(case, args, transport, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

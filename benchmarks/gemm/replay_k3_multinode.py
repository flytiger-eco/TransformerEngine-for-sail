# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Validate and time K3 SiTU training on 16 or 32 peer-accessible SM89 ranks."""

import argparse
import json
import os
import statistics
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from k3_routes import LOCAL, PER_HOST, SEED, route_metrics, route_signature, routes


HIDDEN, WIDTH = 3584, 3072


def exchange(values, receive, send):
    result = values.new_empty((sum(receive), *values.shape[1:]))
    dist.all_to_all_single(result, values.contiguous(), receive, send)
    return result


def reference(x, dy, ids, probs, w1, w2):
    """Independently dispatch rows, differentiate once per expert and return source gradients."""
    world = dist.get_world_size()
    tokens, topk = ids.shape
    counts = torch.from_numpy(np.bincount(ids.ravel(), minlength=world * LOCAL)).to(x.device)
    dist.all_reduce(counts)
    sizes = counts.view(world, LOCAL)[dist.get_rank()].tolist()
    inputs = x.new_empty(sum(sizes), HIDDEN)
    grads = torch.empty_like(inputs)
    weights = probs.new_empty(sum(sizes))
    batches, experts = [], []
    start = 0
    # Bound the number of BF16 elements in each collective at long sequence lengths.
    chunk = 65536 // topk
    for first in range(0, tokens, chunk):
        rows = slice(first, first + chunk)
        flat = ids[rows].ravel()
        owners = flat // LOCAL
        order = np.argsort(owners, kind="stable")
        send = np.bincount(owners, minlength=world).tolist()
        counts = torch.tensor(send, dtype=torch.int32, device=x.device)
        received = torch.empty_like(counts)
        dist.all_to_all_single(received, counts)
        receive = received.tolist()
        segment = slice(start, start + sum(receive))
        idx = torch.from_numpy(order).to(x.device)
        ids_in = exchange(torch.from_numpy(flat[order]).to(x.device), receive, send)
        experts.append(ids_in.cpu().numpy() % LOCAL)
        for value, dest in ((x, inputs), (dy, grads)):
            dest[segment] = exchange(value[rows].detach()[idx // topk], receive, send)
        weights[segment] = exchange(probs[rows].detach().flatten()[idx], receive, send)
        batches.append((rows, segment, torch.argsort(idx), receive, send))
        start += sum(receive)

    perm = np.argsort(np.concatenate(experts), kind="stable")
    dw1, dw2 = [], []
    # Reuse each expert's disjoint input rows for its output and gradients.
    for expert, index in enumerate(torch.from_numpy(perm).to(x.device).split(sizes)):
        a = inputs[index].requires_grad_()
        p = weights[index].requires_grad_()
        gate, up = (a @ w1[expert].T).float().chunk(2, dim=1)
        h = 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * (25 * torch.tanh(up / 25))
        y = (h * p[:, None]).bfloat16() @ w2[expert].T
        dx, dp, da, db = torch.autograd.grad(y, (a, p, w1[expert], w2[expert]), grads[index])
        dw1.append(da)
        dw2.append(db)
        inputs.index_copy_(0, index, y.detach())
        grads.index_copy_(0, index, dx)
        weights.index_copy_(0, index, dp)

    output, dx, dp = torch.empty_like(x), torch.empty_like(x), torch.empty_like(probs)
    for rows, segment, inverse, receive, send in batches:
        for src, dest in ((inputs, output), (grads, dx)):
            slots = exchange(src[segment], send, receive)[inverse].view(-1, topk, HIDDEN)
            dest[rows] = slots.sum(1, dtype=torch.float32).to(x.dtype)
        dp[rows] = exchange(weights[segment], send, receive)[inverse].view(-1, topk)
    return (output, dx, dp, *dw1, *dw2)


def check(actual, expected):
    errors = []
    for got, ref in zip(actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        ref = ref.float()
        errors.append((got.detach().float() - ref).norm() / ref.norm().clamp_min(1e-12))
    worst = torch.stack(errors)
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    if not worst.max().item() < 0.012:
        raise AssertionError(f"K3 output or gradient mismatch: {worst.tolist()}")
    return worst.max().item()


def replay(target, fixed, drop, device, calibrated=False):
    import transformer_engine.pytorch as te
    from replay_mega_moe import measure_steps

    rank, world = dist.get_rank(), dist.get_world_size()
    if world not in (16, 32):
        raise ValueError("Launch on 16 or 32 ranks")
    if calibrated and (
        int(os.environ["LOCAL_WORLD_SIZE"]) != PER_HOST or rank % PER_HOST != device.index
    ):
        raise ValueError("Calibrated routing requires eight consecutive ranks per host")
    ids, weights = routes(world, rank, target, fixed, calibrated)
    tokens, topk = ids.shape
    traffic = {}
    if not drop:
        signatures = [None] * world
        dist.all_gather_object(signatures, route_signature(ids, weights, rank))
        traffic = route_metrics(signatures, ids.size, HIDDEN)
    # An omitted slot has zero contribution and no probability gradient.
    idx = torch.from_numpy(ids).to(device, copy=True)
    if drop and rank == 0:
        weights[0, 0] = 0
        idx[0, 0] = -1
    probs = torch.from_numpy(weights).to(device).requires_grad_()
    torch.manual_seed(1217 + rank)

    def draw(m, n):
        return [
            torch.empty(m, n, dtype=torch.bfloat16, device=device)
            .normal_(std=n**-0.5)
            .requires_grad_()
            for _ in range(LOCAL)
        ]

    w1, w2 = draw(2 * WIDTH, HIDDEN), draw(HIDDEN, WIDTH)
    torch.manual_seed(1700 + SEED + rank)
    x = torch.randn(tokens, HIDDEN, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)

    def forward():
        return te.bf16_mega_moe(
            x, idx, probs, w1, w2, ep_group=dist.group.WORLD, activation="situglu"
        )

    def backward(y):
        return torch.autograd.grad(y, (x, probs, *w1, *w2), dy)

    expected = reference(x, dy, ids, probs, w1, w2)
    if drop and rank == 0:
        expected[2][0, 0] = 0
    # Keep the calibrated top-8 control on the same schedule as top-16.
    tuned = not (fixed or drop or calibrated) and target in (8192, 32768)
    errors = {}
    arms = ("default",) if calibrated else ("default", "tuned")
    for arm in arms:
        with patch.dict(os.environ, NVTE_MOE_K3_TUNED=str(int(arm == "tuned"))):
            y = forward()
            assert type(y.grad_fn).__name__ == "_TrainBackward"
            plan = y.grad_fn.plan
            assert plan.situ and plan.topk == topk and plan.any_dropped == drop
            assert plan.tuned_k3 == (arm == "tuned" and tuned)
            errors[arm] = check((y.detach(), *backward(y)), expected)
            del y
    del expected
    torch.cuda.empty_cache()
    # Measure only distinct configurations, reversing order on alternate sweeps.
    samples = {"default": []}
    if tuned:
        samples["tuned"] = []
    for sweep in range(4):
        for arm in reversed(samples) if sweep % 2 else samples:
            with patch.dict(os.environ, NVTE_MOE_K3_TUNED=str(int(arm == "tuned"))):
                samples[arm].extend(measure_steps(forward, backward, True, device, 2, 10))

    if rank == 0:
        slots_per_rank = ids.size - int(drop) / world
        for arm, values in samples.items():
            forward_ms, backward_ms, total_ms = map(statistics.median, zip(*values))
            report = {
                "world": world,
                "target": target,
                "tokens": tokens,
                "topk": topk,
                "route": "calibrated" if calibrated else "uniform",
                "mpe": slots_per_rank / LOCAL,
                **traffic,
                "drop": drop,
                "arm": arm,
                "relative_l2": errors[arm],
                "median_ms": {"forward": forward_ms, "backward": backward_ms, "total": total_ms},
                "p95_total_ms": float(np.percentile(np.asarray(values)[:, 2], 95)),
                "tflops_per_rank": 18 * slots_per_rank * HIDDEN * WIDTH / (1e9 * total_ms),
                "samples_ms": values,
            }
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", type=int, nargs="+", choices=(8192, 16384, 32768, 65536), default=[8192]
    )
    parser.add_argument(
        "--fixed", action="store_true", help="Use T tokens per rank with top-16 routing"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--drop", action="store_true", help="Skip one slot on rank zero")
    mode.add_argument(
        "--calibrated",
        action="store_true",
        help="Map virtual EP64 routes to EP32 using the default schedule",
    )
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        for target in args.target:
            replay(target, args.fixed, args.drop, device, args.calibrated)
            torch.cuda.empty_cache()
    finally:
        dist.destroy_process_group()

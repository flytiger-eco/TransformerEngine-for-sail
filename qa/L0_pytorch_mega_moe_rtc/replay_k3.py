# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Replay the same K3 layer on the merge-base, PR and DeepEP + TE RTC paths."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/gemm"))

EP, LOCAL, TOPK = 8, 112, 16
HIDDEN, WIDTH, TOKENS, SEED = 3584, 3072, 8192, 73


def routes():
    """Generate all sources in rank order so every arm sees the same expert loads."""
    rng = np.random.default_rng(SEED + TOKENS)
    ids = np.empty((EP * TOKENS, TOPK), dtype=np.int32)
    probs = np.empty_like(ids, dtype=np.float32)
    for start in range(0, len(ids), 512):
        rows = slice(start, start + 512)
        scores = rng.standard_normal((512, EP * LOCAL), dtype=np.float32)
        top = np.argpartition(-scores, TOPK - 1, axis=1)[:, :TOPK]
        ids[rows] = top
        probs[rows] = np.take_along_axis(scores, top, axis=1)
    probs = 1.0 / (1.0 + np.exp(-probs))
    probs /= probs.sum(axis=1, keepdims=True)
    return ids, probs


def shared_routes(out):
    """Reuse the exact FP32 probabilities across both venvs and all sweeps."""
    path = out / f"kimi-k3-ep8-random-{TOKENS}-s{SEED}.npz"
    if dist.get_rank() == 0 and not path.exists():
        out.mkdir(exist_ok=True, parents=True)
        ids, probs = routes()
        np.savez(path, ids=ids, probs=probs)
    dist.barrier()
    with np.load(path, allow_pickle=False) as data:
        return data["ids"], data["probs"]


def check_reference(rank, ids, probs, x, dy, w1, w2, actual, situ):
    """Use one native PyTorch graph per local expert, independently of the fused router."""

    def gather(t):
        out = t.new_empty((EP * TOKENS, HIDDEN))
        dist.all_gather_into_tensor(out, t.detach())
        return out

    def error(a, b):
        return (a.detach().float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)

    inputs, upstream = gather(x), gather(dy)
    output = torch.zeros_like(inputs, dtype=torch.float32)
    dx = torch.zeros_like(output)
    weights = torch.from_numpy(probs.ravel()).to(x.device)
    dp = torch.zeros_like(weights)
    flat = ids.ravel()
    local = np.flatnonzero(flat // LOCAL == rank)
    order = local[np.argsort(flat[local], kind="stable")]
    sizes = np.bincount(flat[local] % LOCAL, minlength=LOCAL).tolist()
    # Bound the number of matmul specializations across ragged expert batches.
    rows = (max(sizes) + 255) // 256 * 256
    errors = []
    for i, slots in enumerate(torch.from_numpy(order).to(x.device).split(sizes)):
        idx = slots // TOPK
        n = slots.numel()
        a = x.new_zeros((rows, HIDDEN))
        grad = torch.zeros_like(a)
        q = weights.new_zeros(rows)
        a[:n] = inputs[idx]
        grad[:n] = upstream[idx]
        q[:n] = weights[slots]
        a.requires_grad_()
        q.requires_grad_()
        g, u = (a @ w1[i].T).float().chunk(2, dim=1)
        if situ:
            h = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
        else:
            h = g * torch.sigmoid(g) * u
        y = (h * q[:, None]).bfloat16() @ w2[i].T
        da, dq, dw1, dw2 = torch.autograd.grad(y, (a, q, w1[i], w2[i]), grad)
        output.index_add_(0, idx, y[:n].detach().float())
        dx.index_add_(0, idx, da[:n].float())
        dp[slots] = dq[:n]
        errors.extend((error(actual[3 + i], dw1), error(actual[3 + LOCAL + i], dw2)))
    for value in (output, dx, dp):
        dist.all_reduce(value)
    src = slice(rank * TOKENS, (rank + 1) * TOKENS)
    for got, ref in zip(
        actual[:3], (output[src].bfloat16(), dx[src].bfloat16(), dp.view(-1, TOPK)[src])
    ):
        errors.append(error(got, ref))
    worst = torch.stack(errors).max()
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    if not worst.item() < 0.012:
        raise AssertionError(f"K3 reference relative L2 error {worst.item()}")
    return worst.item()


def sweeps(control, base_sweep):
    if base_sweep is not None:
        if control != "base":
            raise ValueError("Only the merge-base wheel runs an isolated sweep")
        return [(base_sweep, ("base",))]
    arms = ("arithmetic", "head", "deepep") if control == "arithmetic" else ("head", "deepep")
    return [(0, arms), (1, arms[::-1])]


@contextmanager
def training_op(arm, situ, x, idx, p, w1, w2):
    """Keep buffer allocation and backend selection outside the measured steps."""
    import transformer_engine.pytorch as te

    group = dist.group.WORLD
    with patch.dict(os.environ):
        os.environ.pop("NVTE_MOE_CAPTURE_TAG", None)
        if arm == "deepep":
            os.environ.update(
                NVTE_USE_CUTLASS_GROUPED_GEMM="1",
                NVTE_USE_CUTLASS_GROUPED_GEMM_RTC="1",
                NVTE_FORCE_RTC_NO_FALLBACK="1",
            )
            from benchmark_mega_moe_deepep import DeepEPLegacyForward
            from benchmark_mega_moe_ep8_training import DeepTraining

            base = DeepEPLegacyForward(group, TOKENS, HIDDEN, LOCAL, None, w1, w2, 0, situ=situ)
            try:
                yield lambda: DeepTraining.apply(x, idx, p, base, *w1, *w2)
            finally:
                base.buffer.destroy()
        elif situ:
            if arm != "base":
                os.environ["NVTE_MOE_SITU_FC1_LUT"] = str(int(arm == "head"))
            yield lambda: te.bf16_mega_moe(x, idx, p, w1, w2, ep_group=group, activation="situglu")
        else:
            # Both wheels expose the same original SwiGLU API.
            yield lambda: te.bf16_mega_moe(x, idx, p, w1, w2, ep_group=group)


def replay(out, name, tag, device, activation, control, base_sweep):
    from mega_moe_kernel_profile import profile_steps
    from replay_mega_moe import measure_steps

    if dist.get_world_size() != EP:
        raise ValueError("Kimi K3 random replay requires eight ranks")
    situ = activation == "situglu"
    if not situ and control == "arithmetic":
        raise ValueError("SwiGLU requires the merge-base wheel")
    if situ and torch.cuda.get_device_properties(device).shared_memory_per_block_optin < 240 * 1024:
        raise RuntimeError("The SiTU lookup comparison requires 240 KiB opt-in shared memory")
    rank = dist.get_rank()
    ids, probs = shared_routes(out)
    route_hash = hashlib.sha256(ids.tobytes() + probs.tobytes()).hexdigest()
    src = slice(rank * TOKENS, (rank + 1) * TOKENS)
    idx = torch.from_numpy(ids[src]).to(device)
    p = torch.from_numpy(probs[src]).to(device).requires_grad_()
    torch.manual_seed(1217 + rank)

    def draw(rows, cols):
        return [
            torch.empty((rows, cols), dtype=torch.bfloat16, device=device)
            .normal_(std=cols**-0.5)
            .requires_grad_()
            for _ in range(LOCAL)
        ]

    w1, w2 = draw(2 * WIDTH, HIDDEN), draw(HIDDEN, WIDTH)
    torch.manual_seed(1700 + SEED + rank)
    x = torch.randn((TOKENS, HIDDEN), dtype=torch.bfloat16, device=device, requires_grad=True)
    dy = torch.randn_like(x)

    def backward(y):
        return torch.autograd.grad(y, (x, p, *w1, *w2), dy)

    for sweep, arms in sweeps(control, base_sweep):
        for arm in arms:
            with training_op(arm, situ, x, idx, p, w1, w2) as forward:
                y = forward()
                node = type(y.grad_fn).__name__
                if arm in ("head", "arithmetic") and node != "_TrainBackward":
                    raise AssertionError(f"Expected fused EP8 training, got {node}")
                if arm == "deepep" and node != "DeepTrainingBackward":
                    raise AssertionError(f"Expected DeepEP training, got {node}")
                actual = (y.detach(), *backward(y))
                drift = check_reference(rank, ids, probs, x, dy, w1, w2, actual, situ)
                del y, actual
                samples = measure_steps(forward, backward, True, device, 4, 12)
                result = {
                    "tag": tag,
                    "world": EP,
                    "backend": "deepep" if arm == "deepep" else "megamoe",
                    "activation": activation,
                    "lut": None if arm == "base" else situ and arm == "head",
                    "route_sha256": route_hash,
                    "backward": True,
                    "autograd_node": node,
                    "relative_l2": drift,
                    "samples_ms": samples,
                    "median_ms": dict(
                        zip(("forward", "backward", "total"), map(statistics.median, zip(*samples)))
                    ),
                    "rows_per_global_expert": np.bincount(
                        ids.ravel(), minlength=EP * LOCAL
                    ).tolist(),
                }
                if sweep == 0:
                    result["kernel_profile"] = profile_steps(forward, backward, True, device, LOCAL)
                if rank == 0:
                    (out / arm).mkdir(exist_ok=True, parents=True)
                    (out / arm / f"{name}-{sweep}.json").write_text(
                        json.dumps(result, indent=2) + "\n"
                    )
                    print(name, sweep, arm, drift, result["median_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    parser.add_argument("tag")
    parser.add_argument("--activation", choices=("swiglu", "situglu"), default="situglu")
    parser.add_argument("--control", choices=("base", "arithmetic"), default="arithmetic")
    parser.add_argument("--base-sweep", type=int, choices=(0, 1))
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        replay(device=device, **vars(args))
    finally:
        dist.destroy_process_group()

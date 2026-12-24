# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Paired EP8 K3 layer measurements with 14 experts per device."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from cuda.bindings import driver as cu

import transformer_engine.pytorch as te
from transformer_engine.pytorch import _mega_moe_mx_rtc as rtc
from transformer_engine.pytorch import _mega_moe_mx_single as single
from ep64_routes import LOCAL, routes


def select(overlay, k48):
    # A path change alone is insufficient. Both the driver module and the
    # in-process compile cache must distinguish the two sets of headers.
    path = Path(overlay).resolve(strict=True)
    if not (path / "nvte/v900_moe.hpp").is_file():
        raise ValueError(f"Not a V900 RTC overlay: {path}")
    os.environ["NVTE_CUTLASS3_INCLUDE_DIR"] = str(path)
    os.environ["NVTE_V900_MOE_FWD_DX_K48"] = str(int(k48))
    rtc._kernel.cache_clear()
    key = hashlib.sha256(str(path).encode()).hexdigest()

    def load_overlay(device, header, source=None):
        if source is None:
            source = f"#include <nvte/{header}.hpp>\n".encode()
        return _load(device, header, f"// overlay {key}\n".encode() + source)

    rtc._module = load_overlay


_load = rtc._module
_launch = single.launch


def resources(accumulate, k48, fwd_only):
    out = {}
    nn = os.getenv("NVTE_V900_MOE_NN") == "1"
    for direction in ["fwd", "bwd"]:
        fn = rtc._kernel(
            torch.cuda.current_device(),
            "nvte_mega_moe_" + direction,
            rtc._NN_SMEM if nn else rtc._SMEM,
            True,
            accumulate and direction == "bwd",
            k48 or (direction == "fwd" and fwd_only),
            nn,
        )
        out[direction] = {
            key: rtc._checked(
                cu.cuFuncGetAttribute(
                    getattr(cu.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + key), fn
                )
            )
            for key in ("NUM_REGS", "LOCAL_SIZE_BYTES")
        }
    return out


@torch.no_grad()
def error(candidate, reference):
    worst = []
    for x, y in zip(candidate, reference, strict=True):
        stats = torch.zeros(3, device=x.device, dtype=torch.float64)
        for a, b in zip(x.flatten().split(2**22), y.flatten().split(2**22), strict=True):
            delta = a.float() - b.float()
            stats[0] += delta.square().sum()
            stats[1] += b.float().square().sum()
            stats[2] = torch.maximum(stats[2], delta.abs().amax())
        worst.append(torch.stack([(stats[0] / stats[1].clamp_min(1e-30)).sqrt(), stats[2]]))
    values = torch.stack(worst).float()
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    if not torch.isfinite(values).all() or values[:, 0].max() > 0.01:
        raise AssertionError(values.tolist())
    return dict(zip(("y", "dx", "dp", "dw1", "dw2"), values.tolist()))


def run(args, tokens, seed):
    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    torch.manual_seed(73 + rank)
    host_ids, probabilities, _ = routes(8, rank, tokens, seed, args.route == "fold")
    ids = torch.tensor(host_ids, device=device)
    p = torch.tensor(probabilities, device=device, requires_grad=True)
    digest = hashlib.sha256(host_ids)
    digest.update(probabilities)
    hashes = [None] * 8
    dist.all_gather_object(hashes, digest.digest())
    fingerprint = hashlib.sha256(b"".join(hashes)).hexdigest()
    hist = torch.bincount(ids.flatten().long(), minlength=8 * LOCAL)
    dist.all_reduce(hist)

    def rand(*shape, std=1.0):
        return torch.empty(shape, device=device, dtype=torch.bfloat16).normal_(std=std)

    x = rand(tokens, 3584).requires_grad_()
    dy = rand(tokens, 3584, std=0.125)
    weights = [
        torch.nn.Parameter(rand(LOCAL, m, n, std=n**-0.5)) for m, n in [(6144, 3584), (3584, 3072)]
    ]
    if args.accumulate:
        for w in weights:
            w.main_grad = torch.zeros_like(w, dtype=torch.float32)
            w.grad_added_to_main_grad = False
    cache = {}

    def step(ev=None):
        x.grad = p.grad = None
        for w in weights:
            w.grad = None
            if args.accumulate:
                w.grad_added_to_main_grad = False
        if ev:
            ev[0].record()
        y = te.mxfp8_mega_moe(
            x, ids, p, *weights, ep_group=dist.group.WORLD, weight_cache=cache, activation="k3"
        )
        if ev:
            ev[1].record()
        y.backward(dy)
        if ev:
            ev[2].record()
        if type(y.grad_fn).__name__ != "MXTrainBackward":
            raise RuntimeError("Did not use the cooperative MXFP8 kernel")
        if args.accumulate and not all(w.grad_added_to_main_grad for w in weights):
            raise AssertionError("main_grad was not accumulated")
        return (
            y.detach(),
            x.grad,
            p.grad,
            *(w.main_grad if args.accumulate else w.grad for w in weights),
        )

    fwd_only = getattr(args, "fwd_k48", ())

    def select_variant(index, path):
        select(path, index in args.k48)
        os.environ["NVTE_V900_MOE_FWD_K48"] = str(int(index in args.k48 or index in fwd_only))
        if getattr(args, "grids", None):
            # The grid is selected at the Python call site, outside the
            # compiled overlay. Reproduce the PR's original grid as well.
            def launch(name, **fields):
                if name in ("nvte_mega_moe_fwd", "nvte_mega_moe_bwd"):
                    fields["grid"] = args.grids[index]
                return _launch(name, **fields)

            single.launch = launch

    variants = list(enumerate(args.overlay))
    checks, attrs = {}, {}
    for index, path in variants:
        k48 = index in args.k48
        select_variant(index, path)
        if rank == 0:
            print("RUN", tokens, seed, path, fingerprint, flush=True)
        if args.accumulate:
            for w in weights:
                w.main_grad.zero_()
            step()
        tensors = step()
        torch.cuda.synchronize()
        if rank == 0:
            print("RUN backward complete", flush=True)
        if index == 0:
            reference = tuple(t.clone() if args.accumulate else t for t in tensors)
        checks[index] = error(tensors, reference)
        if rank == 0:
            print("RUN checked", flush=True)
        attrs[index] = resources(args.accumulate, k48, index in fwd_only)
        if rank == 0:
            print("CHECK", tokens, index, checks[index], attrs[index], flush=True)
        del tensors
    del reference
    sequence = variants + variants[::-1] if len(variants) > 1 else variants
    for block, (index, path) in enumerate(sequence * args.rounds):
        select_variant(index, path)
        if args.accumulate:
            for w in weights:
                w.main_grad.zero_()
        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()
        dist.barrier()
        events = [
            [torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.steps)
        ]
        for ev in events:
            step(ev)
        torch.cuda.synchronize()
        times = torch.tensor(
            [[ev[a].elapsed_time(ev[b]) for a, b in [(0, 1), (1, 2), (0, 2)]] for ev in events],
            device=device,
        )
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        if rank == 0:
            ms = times.tolist()
            print("BENCH", seed, tokens, block, index, np.median(ms, axis=0).round(4), flush=True)
            record = dict(
                seed=seed,
                tokens=tokens,
                route=args.route,
                route_sha=fingerprint,
                expert_rows=hist.tolist(),
                main_grad=args.accumulate,
                k48=index in args.k48,
                fwd_only_k48=index in fwd_only,
                variant=index,
                grid=args.grids[index] if getattr(args, "grids", None) else None,
                overlay=Path(path).name,
                block=block,
                ms=ms,
                error=checks[index],
                attributes=attrs[index],
            )
            with open(args.out, "a", encoding="utf-8") as fp:
                print(json.dumps(record, allow_nan=False), file=fp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 8192])
    parser.add_argument("--seeds", type=int, nargs="+", default=[73])
    parser.add_argument("--route", choices=["fold", "random"], default="fold")
    parser.add_argument("--overlay", nargs="+", help="Full RTC include trees, PR baseline first")
    parser.add_argument("--grids", type=int, nargs="+", help="Cooperative CTA count per overlay")
    parser.add_argument("--k48", nargs="*", type=int, default=[])
    parser.add_argument("--fwd-k48", nargs="+", type=int, default=[])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--accumulate", action="store_true")
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    if not options.overlay:
        options.overlay = [rtc._include_paths()[1]]
    if min(options.tokens) < 2048 or min(options.seeds) < 0:
        parser.error("Use at least 2048 tokens per rank and nonnegative seeds")
    if min(options.steps, options.rounds) < 1 or options.warmup < 0:
        parser.error("Use positive steps and rounds and a nonnegative warmup")
    if options.grids and (len(options.grids) != len(options.overlay) or min(options.grids) < 1):
        parser.error("Provide a positive CTA count for each overlay")
    if any(k not in range(len(options.overlay)) for k in options.k48 + options.fwd_k48):
        parser.error("K48 options expect zero-based overlay indices")
    if set(options.k48) & set(options.fwd_k48):
        parser.error("Select either --k48 or --fwd-k48 for each overlay")
    if Path(options.out).exists():
        parser.error("Provide a new output path")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    try:
        if dist.get_world_size() != 8 or dist.get_rank() != local:
            raise ValueError("Launch on one V900 node with torchrun --nproc-per-node=8")
        for route_seed in options.seeds:
            for n in options.tokens:
                run(options, n, route_seed)
    finally:
        single.launch = _launch
        rtc._module = _load
        rtc._kernel.cache_clear()
        dist.destroy_process_group()

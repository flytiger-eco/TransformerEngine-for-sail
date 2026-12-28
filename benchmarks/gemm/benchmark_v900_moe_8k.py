# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.
"""EP8 MXFP8 training. Larger EP values replay local work on the same eight ranks."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from deep_ep import Buffer, topk_idx_t

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch import _mega_moe_mx as mx
from transformer_engine.pytorch import _mega_moe_mx_single as single
from transformer_engine.pytorch._mega_moe_train import _save_activation, _activation_grad
from transformer_engine.pytorch._mega_moe_train_route import _count_blocks, _scan_blocks, _max_index


# Routed hidden size, intermediate size, total experts, top-k.
SHAPES = {"k3": (3584, 3072, 896, 16), "q4": (8192, 2048, 768, 10), "ds": (5120, 2304, 384, 6)}
T = 8192


@triton.jit
def _place(ids, p, start, prefix, key, prob, inv, n, K: tl.constexpr, E: tl.constexpr):
    block = tl.program_id(0)
    lane = tl.arange(0, 256)
    pos = block * 256 + lane
    g = tl.load(ids + pos, pos < n, -1)
    sorted_slots = tl.sort(tl.where(g >= 0, g, 128) * 256 + lane)
    group = sorted_slots // 256
    prev = tl.gather(group, tl.maximum(lane - 1, 0), 0)
    first = tl.associative_scan(tl.where(group != prev, lane, 0), 0, _max_index)
    live = group < E
    row = tl.load(start + group, live, 0) + tl.load(prefix + block * 128 + group, live, 0)
    row += lane - first
    slot = block * 256 + sorted_slots % 256
    tl.store(inv + slot, tl.where(live, row, -1), slot < n)
    tl.store(key + row, slot // K, live)
    tl.store(prob + row, tl.load(p + slot, live, 0), live)


def permute(idx, p, chunks):
    """Stable group-by on live DeepEP slots. Padded rows have zero values and probability."""
    idx = idx.int()
    n, k = idx.shape
    e, slots, m = len(chunks), idx.numel(), sum(chunks)
    blocks = triton.cdiv(slots, 256)

    def buf(*shape):
        return torch.empty(shape, device=idx.device, dtype=torch.int32)

    bounds = torch.tensor(
        list(itertools.accumulate(chunks, initial=0)), device=idx.device, dtype=torch.int32
    )
    hist, prefix, header = buf(blocks, 130), buf(blocks, 128), buf(136)
    _count_blocks[(blocks,)](idx, hist, slots, k, *idx.stride(), e, 1, 128, 256)
    _scan_blocks[(130,)](
        hist, prefix, header, blocks, e, 0, 0, n, k, 1, 128, triton.next_power_of_2(blocks)
    )
    key, inv = buf(m).fill_(-1), buf(n, k)
    prob = p.new_zeros(m)
    _place[(blocks,)](idx, p, bounds, prefix, key, prob, inv, slots, k, e)
    return key, prob, inv


@triton.jit
def _gather(x, key, out, H: tl.constexpr):
    i = tl.program_id(0)
    src = tl.load(key + i)
    j = tl.program_id(1) * 512 + tl.arange(0, 512)
    tl.store(out + i * H + j, tl.load(x + src * H + j, src >= 0, 0.0))


@triton.jit
def _restore(x, inv, out, dp, rdp, K: tl.constexpr, H: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1) * 512 + tl.arange(0, 512)
    acc = tl.full((512,), 0.0, tl.float32)
    for t in range(K):
        key = tl.load(inv + i * K + t)
        acc += tl.load(x + key * H + j, key >= 0, 0.0).to(tl.float32)
        if dp is not None:
            if tl.program_id(1) == 0:
                tl.store(rdp + i * K + t, tl.load(dp + key, key >= 0, 0.0))
    tl.store(out + i * H + j, acc)


@triton.jit
def _situ(z, prob, out, dh, dp, I: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, 4096)
    base = 2 * r * I + j
    g = tl.load(z + base, j < I, 0.0).to(tl.float32)
    u = tl.load(z + base + I, j < I, 0.0).to(tl.float32)
    p = tl.load(prob + r)
    s = 0.5 + 0.5 * libdevice.tanh(0.5 * g)
    a, b = libdevice.tanh(0.25 * g), libdevice.tanh(0.04 * u)
    gate, up = 4.0 * a * s, 25.0 * b
    if dh is None:
        tl.store(out + r * I + j, p * gate * up, j < I)
    else:
        grad = tl.load(dh + r * I + j, j < I, 0.0).to(tl.float32)
        tl.store(out + base, grad * p * up * (s * (1 - a * a) + gate * (1 - s)), j < I)
        tl.store(out + base + I, grad * p * gate * (1 - b * b), j < I)
        tl.store(dp + r, tl.sum(grad * gate * up, 0))


def dual(x, splits):
    data, trans, scales, st = tex._v900_mxfp8_quantize_transpose(x, splits)
    return mx._mx_storage(data, scales, splits, x.size(1)), (trans, st)


class Grouped:
    """DeepEP + TE native grouped RTC. Both weight orientations are prepacked."""

    def __init__(self, model, buf, x, dy, w1, w2, ids, prob):
        self.x, self.dy, self.ids, self.prob = x, dy, ids.to(topk_idx_t), prob
        self.buf, self.e = buf, len(w1)
        self.h, self.i = x.size(1), w2[0].size(1)
        self.kimi = model == "k3"
        self.limit = 10.0 if model == "ds" else None
        self.packs = []
        # The fused quantize+transpose kernel accepts up to 64 groups.
        for start in range(0, self.e, 64):
            a, b = w1[start : start + 64], w2[start : start + 64]

            def pack(w):
                data, trans, scales, st = single._pack(w, None, "", self.kimi, nn=False)
                return (
                    mx._weight_storage(w, data, scales),
                    mx._weight_storage(w, trans, st, transposed=True),
                )

            self.packs.append((a, b, pack(a), pack(b)))

    def restore(self, x, dp=None):
        out = x.new_empty(len(self.inv), self.h)
        rdp = torch.empty_like(self.inv, dtype=torch.float32) if dp is not None else None
        _restore[(len(out), self.h // 512)](x, self.inv, out, dp, rdp, self.inv.size(1), self.h)
        return self.buf.combine(out, self.handle, topk_weights=rdp)[:2]

    def gather(self, x):
        out = x.new_empty(len(self.key), self.h)
        _gather[(len(out), self.h // 512)](x, self.key, out, self.h)
        return out

    def forward(self):
        nr, nrd, ne, it, _ = self.buf.get_dispatch_layout(self.ids, self.e * 8)
        rx, ri, rp, counts, self.handle, _ = self.buf.dispatch(
            self.x,
            topk_idx=self.ids,
            topk_weights=self.prob,
            num_tokens_per_rank=nr,
            num_tokens_per_rdma_rank=nrd,
            num_tokens_per_expert=ne,
            is_token_in_rank=it,
            expert_alignment=1,
        )
        chunks = [(c + 127) // 128 * 128 for c in counts]
        self.key, self.p, self.inv = permute(ri, rp, chunks)
        data = self.gather(rx)
        splits = torch.tensor(chunks, dtype=torch.int64, device=data.device)
        self.saved = []
        outputs = []
        start = 0
        for j, (_, _, (w1, _), (w2, _)) in enumerate(self.packs):
            part = splits[64 * j : 64 * (j + 1)]
            m = sum(chunks[64 * j : 64 * (j + 1)])
            prob = self.p[start : start + m]
            q, xt = dual(data[start : start + m], part)
            z = mx._linear(q, w1, part)
            act = z.new_empty(m, self.i)
            if self.kimi:
                _situ[(m,)](z, prob, act, None, None, self.i)
            else:
                _save_activation(z, prob, None, act, clamp_value=self.limit)
            qa, at = dual(act, part)
            outputs.append(mx._linear(qa, w2, part))
            self.saved.append((z, prob, part, xt, at))
            start += m
        return self.restore(outputs[0] if len(outputs) == 1 else torch.cat(outputs))[0]

    def backward(self):
        packed = self.gather(self.buf.dispatch(self.dy, handle=self.handle)[0])
        outputs, dp, dw1, dw2 = [], torch.empty_like(self.p), [], []
        start = 0
        for weights, saved in zip(self.packs, self.saved, strict=True):
            a, b, (_, t1), (_, t2) = weights
            z, prob, part, (xt, sx), (at, sa) = saved
            m = len(z)
            q, (yt, sy) = dual(packed[start : start + m], part)
            dh = mx._linear(q, t2, part)
            dz = torch.empty_like(z)
            if self.kimi:
                _situ[(m,)](z, prob, dz, dh, dp[start : start + m], self.i)
            else:
                _activation_grad[(m,)](
                    dh,
                    z,
                    prob,
                    None,
                    dz,
                    dp[start : start + m],
                    self.i,
                    triton.next_power_of_2(self.i),
                    LIMIT=self.limit,
                )
            qz, (zt, sz) = dual(dz, part)
            outputs.append(mx._linear(qz, t1, part))
            dw2.extend(mx._wgrad(at, yt, b, part, sa, sy))
            dw1.extend(mx._wgrad(xt, zt, a, part, sx, sz))
            start += m
        dx, dp = self.restore(outputs[0] if len(outputs) == 1 else torch.cat(outputs), dp)
        return dx, dp, dw1, dw2


def log(*args):
    if not dist.get_rank():
        print(*args, flush=True)


@torch.no_grad()
def compare(ref, got):
    errors = []
    for left, right in zip(ref, got, strict=True):
        if torch.is_tensor(left):
            left, right = [left], [right]
        a = torch.zeros(2, device="cuda", dtype=torch.float64)
        for gold, actual in zip(left, right, strict=True):
            assert gold.shape == actual.shape and gold.dtype == actual.dtype
            for u, v in zip(
                gold.flatten().split(2**24), actual.flatten().split(2**24), strict=True
            ):
                a[0] += (u.float() - v.float()).square().sum()
                a[1] += u.float().square().sum()
        errors.append((a[0] / a[1].clamp_min(1e-30)).sqrt())
    worst = torch.stack(errors)
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    log("ERROR", worst.tolist())
    if not torch.isfinite(worst).all() or worst.max().item() > 0.01:
        raise AssertionError(worst.tolist())
    return worst.tolist()


def run(model, ep, seed, buf, args):
    rank = dist.get_rank()
    h, i, total, top = SHAPES[model]
    e = total // ep
    log("CASE", model, ep, seed, e)
    torch.manual_seed(123 + rank)

    def rand(*shape, std=1.0):
        return torch.empty(*shape, device="cuda", dtype=torch.bfloat16).normal_(std=std)

    x = rand(T, h).requires_grad_()
    dy = rand(T, h, std=0.125)
    w1, w2 = [torch.nn.Parameter(rand(e, n, k, std=k**-0.5)) for n, k in [(2 * i, h), (h, i)]]
    a, b = [tuple(torch.nn.Parameter(v) for v in w.unbind()) for w in (w1, w2)]
    masters = (w1, w2) if model == "k3" else (*a, *b)
    options = {"k3": dict(activation="k3"), "ds": dict(clamp_value=10.0), "q4": {}}[model]
    torch.manual_seed(seed + rank)
    scores, ids = torch.randn(T, e * 8, device="cuda").topk(top)
    ids = ids.int()
    p = scores.sigmoid()
    p = (p / p.sum(-1, keepdim=True)).requires_grad_()
    digest = hashlib.sha256(ids.cpu().numpy())
    digest.update(p.detach().cpu().numpy())
    hashes = [None] * 8
    dist.all_gather_object(hashes, digest.digest())
    fingerprint = hashlib.sha256(b"".join(hashes)).hexdigest()
    counts = torch.bincount(ids.flatten().long(), minlength=8 * e)
    dist.all_reduce(counts)
    assert counts.sum().item() == 8 * T * top and counts.min().item() > 0
    cache = {}
    packs = 0
    launch = single.launch

    def audit(name, **kwargs):
        nonlocal packs
        if name.startswith("mx_weight"):
            packs += 1
        return launch(name, **kwargs)

    # Independent FP32 buffers allow checking the first accumulated gradient
    # on the same BF16 masters. No zero-fill or optimizer work is timed.
    ra, rb = a, b
    if args.accumulate:
        if model != "k3":
            ra, rb = [tuple(torch.nn.Parameter(t) for t in group) for group in (a, b)]
        for w in (*masters, *ra, *rb):
            w.main_grad = torch.zeros_like(w, dtype=torch.float32)
            w.grad_added_to_main_grad = False
    with torch.no_grad():
        ref = Grouped(model, buf, x, dy, ra, rb, ids, p) if buf is not None else None

    def step(mode, events=None, check=False):
        x.grad = p.grad = None
        for v in masters:
            v.grad = None
        if events:
            events[0].record()
        with torch.set_grad_enabled(mode != "base"):
            if mode == "base":
                y = ref.forward()
            else:
                y = te.mxfp8_mega_moe(
                    x,
                    ids,
                    p,
                    w1 if model == "k3" else a,
                    w2 if model == "k3" else b,
                    ep_group=dist.group.WORLD,
                    weight_cache=cache,
                    **options,
                )
                assert type(y.grad_fn).__name__ == "MXTrainBackward"
            if events:
                events[1].record()
            if not args.fwd:
                if mode == "base":
                    grads = ref.backward()
                else:
                    y.backward(dy)
                if events:
                    events[2].record()
            if check:
                if args.fwd:
                    return (y.detach(),)
                if args.accumulate:
                    params = (*ra, *rb) if mode == "base" else masters
                    assert all(v.grad_added_to_main_grad for v in params)
                    if mode == "base":
                        return y, *grads[:2], [v.main_grad for v in ra], [v.main_grad for v in rb]
                    if model == "k3":
                        return y.detach(), x.grad, p.grad, *[w.main_grad.unbind() for w in masters]
                    return (
                        y.detach(),
                        x.grad,
                        p.grad,
                        [v.main_grad for v in a],
                        [v.main_grad for v in b],
                    )
                if mode == "base":
                    return y, *grads
                dw = (
                    ([*w1.grad.unbind()], [*w2.grad.unbind()])
                    if model == "k3"
                    else ([v.grad for v in a], [v.grad for v in b])
                )
                return y.detach(), x.grad, p.grad, *dw

    single.launch = audit
    try:
        error = compare(step("base", check=True), step("te", check=True)) if ref else []
        if not ref:
            step("te")
        cached_error = []
        if args.check_cache:
            # Check again with live packs and the early routing path. In
            # accumulation mode this also checks the second add to main_grad.
            cached_error = compare(step("base", check=True), step("te", check=True))
        assert packs == 2
        modes = ["base", "te", "te", "base"] if ref else ["te"]
        for block, mode in enumerate(modes * args.repeat):
            for _ in range(args.warmup):
                step(mode)
            torch.cuda.synchronize()
            dist.barrier()
            events = [
                [torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.steps)
            ]
            for ev in events:
                step(mode, ev)
            torch.cuda.synchronize()
            times = torch.tensor(
                [
                    (
                        [a.elapsed_time(b)]
                        if args.fwd
                        else [a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c)]
                    )
                    for a, b, c in events
                ],
                device="cuda",
            )
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            assert packs == 2
            ms = times.tolist()
            log("BLOCK", model, ep, seed, block, mode, np.median(ms, axis=0))
            if rank == 0:
                record = dict(
                    model=model,
                    ep=ep,
                    seed=seed,
                    local=e,
                    tokens=T,
                    route=fingerprint,
                    counts=counts.tolist(),
                    mode=mode,
                    block=block,
                    ms=ms,
                    rel_l2=error,
                    cached_rel_l2=cached_error,
                    fwd=args.fwd,
                    main_grad=args.accumulate,
                    packs=packs,
                    sms=args.sms,
                )
                with args.output.open("a") as f:
                    print(json.dumps(record, allow_nan=False), file=f)
    finally:
        single.launch = launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(SHAPES), choices=SHAPES)
    parser.add_argument(
        "--ep", type=int, nargs="+", default=[8, 16, 32, 64], choices=[8, 16, 32, 64]
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[73])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--sms", type=int, default=54)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fwd", action="store_true")
    parser.add_argument(
        "--accumulate", action="store_true", help="Accumulate dW into FP32 main_grad"
    )
    parser.add_argument("--te-only", action="store_true")
    parser.add_argument("--check-cache", action="store_true", help="Also verify a warm cache hit")
    args = parser.parse_args()
    if args.check_cache and args.te_only:
        parser.error("--check-cache requires the grouped reference")
    if args.accumulate and (args.fwd or os.getenv("NVTE_V900_MAIN_GRAD") != "1"):
        parser.error("--accumulate needs backward and NVTE_V900_MAIN_GRAD=1")
    if args.steps < 1 or args.repeat < 1 or args.warmup < 0:
        parser.error("steps and repeat must be positive and warmup must be nonnegative")
    if args.output.exists() and args.output.stat().st_size:
        parser.error("Choose a new output path to keep different measurements separate")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    assert dist.get_world_size() == 8
    log("BUILD", te.__file__, torch.__version__, torch.cuda.get_device_name(rank))
    Buffer.set_num_sms(args.sms)
    try:
        for model in args.models:
            h = SHAPES[model][0]
            buf = None
            if not args.te_only:
                configs = (
                    Buffer.get_intranode_dispatch_config(8, h, "bf16"),
                    Buffer.get_intranode_combine_config(8, h),
                )
                size = max(c.get_nvl_buffer_size_hint(h * 2, 8) for c in configs)
                buf = Buffer(dist.group.WORLD, num_nvl_bytes=size, explicitly_destroy=True)
            try:
                for ep in args.ep:
                    for seed in args.seeds:
                        run(model, ep, seed, buf, args)
                        dist.barrier()
                        torch.cuda.empty_cache()
            finally:
                if buf:
                    buf.destroy()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

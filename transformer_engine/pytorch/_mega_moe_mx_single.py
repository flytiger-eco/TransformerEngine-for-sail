# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""V900 EP8 BF16 pull and local MXFP8, one cooperative projection kernel per direction."""

import struct

import torch
import transformer_engine_torch as tex

from ._mega_moe_mx_rtc import launch
from ._mega_moe_peer import _workspace
from ._mega_moe_train_route import return_grad, stage_source
from .cpp_extensions import v900_gemm


def _views(weights):
    if weights[0].ndim == 3:
        return tuple(view for w in weights for view in w.unbind(0))
    return weights


def _cache_key(weights):
    stream = torch.cuda.current_stream(weights[0].device).cuda_stream
    # Inference weights lack version counters. Packs created under inference_mode
    # cannot be saved for backward by a subsequent training call either.
    if torch.is_inference_mode_enabled() or any(w.is_inference() for w in weights):
        return None
    return stream, tuple((id(w), w.data_ptr(), w.shape, w._version) for w in weights)


def _pack(weights, cache, slot, kimi, *, sgd_lr=None):
    """Build independent row and transposed K32 blocks from BF16 masters."""
    ref = weights[0]
    key = _cache_key(weights) if cache is not None else None
    if key is not None and sgd_lr is None:
        hit = cache.get(slot)
        if hit is not None and hit[0] == key:
            return hit[1]
    update = {}
    if sgd_lr is not None:
        if (
            len(weights) != 1
            or ref.ndim != 3
            or ref.grad is None
            or ref.grad.dtype != torch.bfloat16
            or not ref.grad.is_contiguous()
            or ref.grad.data_ptr() % 16
        ):
            raise ValueError("SGD packing requires a contiguous BF16 stacked gradient")
        update = dict(input=ref.grad, lr_bits=struct.unpack("I", struct.pack("f", sgd_lr))[0])
    m, k = ref.shape[-2:]
    views = _views(weights)
    size = len(views) * m * k
    row = ref.new_empty(size, dtype=torch.uint8)
    col = torch.empty_like(row)
    sr = row.new_empty(size // 32)
    sc = torch.empty_like(sr)
    launch(
        "mx_weight_nt",
        kimi=kimi,
        weights=views,
        rows=m,
        k=k,
        data=row,
        out=col,
        sa=sr,
        sb=sc,
        grid=size // 8192,
        threads=128,
        cooperative=False,
        **update,
    )
    if sgd_lr is not None:
        torch.autograd.graph.increment_version(ref)
        key = _cache_key(weights)
    packed = row, col, sr, sc
    if cache is not None and key is not None:
        cache[slot] = key, packed
    return packed


def _mx(ref, m, n):
    q = ref.new_empty((m, n), dtype=torch.uint8)
    return q, q.new_empty(m * n // 32)


def _apply(plan, peers, route, tiles, offsets, prob, z, first, second, *, backward=None):
    """Map the same [M,K] x [N,K] descriptors for FC1/FC2 and their gradients."""
    rows, twice_i = z.shape
    experts = offsets.numel() - 1
    i, h = twice_i // 2, peers[0].size(1)
    back = backward is not None
    n, k = (i, twice_i) if back else (twice_i, i)
    q, sf = _mx(z, rows, h)
    y, sy = _mx(z, rows, k)
    c, sc = _mx(z, k, rows)
    if not rows:
        # No TMA maps can be encoded for a zero token dimension. The owner
        # still joins the peer barriers and receives its own remote outputs.
        if back:
            *_, outputs, accumulate = backward
            if not accumulate:
                for out in outputs:
                    out.zero_()
            return torch.empty_like(prob)
        return q.view(h, 0), sf, c, sc
    w1, s1 = first
    w2, s2 = second
    maps = [
        (q, rows, h, 256),
        (w1, experts * n, h, 128),
        (y, rows, k, 256),
        (w2, experts * h, k, 128),
    ]
    if not back:
        cx, csx = _mx(z, h, rows)
        extra = dict(cx=cx, csx=csx)
    else:
        cx, csx, cy, csy, outputs, accumulate = backward
        cdy, csdy = _mx(z, h, rows)
        maps.extend(
            ((c, k, rows, 256), (cx, h, rows, 128), (cdy, h, rows, 256), (cy, i, rows, 128))
        )
        dp = torch.empty_like(prob)
        extra = dict(
            cx=cx,
            csx=csx,
            cdy=cdy,
            csdy=csdy,
            cy=cy,
            csy=csy,
            sums=prob.new_empty(rows, 128),
            dp=dp,
            dh=z.new_empty(rows, i),
            weights=_views(outputs),
            accumulate=accumulate,
        )
    launch(
        "nvte_mega_moe_bwd" if back else "nvte_mega_moe_fwd",
        kimi=h == 3584,
        peers=peers,
        maps=maps,
        # A 140-CTA grid spans five full sets of 28 output panels for K3.
        # Keep the existing cooperative grid for the other EP8 workloads.
        grid=140 if h == 3584 and experts == 14 else 141,
        threads=384,
        rank=plan.group.rank(),
        cap=plan.cap,
        experts=experts,
        rows=rows,
        route=route,
        tiles=tiles,
        offsets=offsets,
        prob=prob,
        src=q,
        src_sf=sf,
        dest=torch.empty_like(route),
        sync=tiles.new_zeros(6),
        z=z,
        act=y,
        act_sf=sy,
        act_col=c,
        act_csf=sc,
        w1_sf=s1,
        w2_sf=s2,
        **extra,
    )
    if back:
        return dp
    # Save the actual column representation. The row inputs can be released now.
    return cx, csx, c, sc


class MXTrain(torch.autograd.Function):
    """Only owner-private storage may survive the combine barrier."""

    @staticmethod
    def forward(ctx, x, probs, peer, cache, *weights):
        plan, route, tiles, offsets, prob, (peers, slots), _, _ = peer
        half = len(weights) // 2
        kimi = x.size(1) == 3584
        w1, t1, s1, st1 = _pack(weights[:half], cache, "fc1", kimi)
        w2, t2, s2, st2 = _pack(weights[half:], cache, "fc2", kimi)
        z = x.new_empty(route.numel(), weights[0].size(-2))
        inputs = _apply(plan, peers, route, tiles, offsets, prob, z, (w1, s1), (w2, s2))
        _workspace(plan.group).handle.barrier(channel=2)
        ctx.plan = plan
        ctx.save_for_backward(route, tiles, offsets, prob, z, *inputs, t1, st1, t2, st2, *weights)
        return tex.mega_moe_combine(slots)

    @staticmethod
    def backward(ctx, dy):
        route, tiles, offsets, prob, z, cx, csx, cy, csy, t1, st1, t2, st2, *weights = (
            ctx.saved_tensors
        )
        plan = ctx.plan
        state = _workspace(plan.group)
        with torch.cuda.device(dy.device), state.lock:
            cur = torch.cuda.current_stream(dy.device)
            cur.wait_event(state.done)
            try:
                peers = state.buffers(plan.group, ((plan.topk + 1) * plan.cap, dy.size(1)), dy)
                state.handle.barrier(channel=0)
                slots = stage_source(
                    peers[plan.group.rank()], dy, plan.cap, plan.topk, plan.dropped
                )
                state.handle.barrier(channel=1)
                accumulate = all(v900_gemm.has_main_grad(w) for w in weights)
                outputs = [w.main_grad if accumulate else torch.empty_like(w) for w in weights]
                dp = _apply(
                    plan,
                    peers,
                    route,
                    tiles,
                    offsets,
                    prob,
                    z,
                    (t2, st2),
                    (t1, st1),
                    backward=(cx, csx, cy, csy, outputs, accumulate),
                )
                state.handle.barrier(channel=2)
                dx = tex.mega_moe_combine(slots)
                dprob = return_grad(dp, route, plan)
                if accumulate:
                    outputs = [v900_gemm.mark_accumulated(w) for w in weights]
                return dx, dprob, None, None, *outputs
            finally:
                state.done.record(cur)

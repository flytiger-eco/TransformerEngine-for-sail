# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Saved owner-local activations for eager BF16 peer-accessible EP training."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import transformer_engine_torch as tex

from ._mega_moe_peer import _workspace
from ._mega_moe_train_route import (
    collect_grad,
    grad_scratch,
    prepare,
    push_grad,
    return_grad,
    stage_source,
)


@triton.jit
def _activation(
    z,
    prob,
    raw,
    y,
    I: tl.constexpr,
    B: tl.constexpr,
    SITU: tl.constexpr = False,
    CLAMP: tl.constexpr = 0.0,
):
    r = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    base = r.to(tl.int64) * I
    g = tl.load(z + 2 * base + j, j < I, 0).to(tl.float32)
    u = tl.load(z + 2 * base + I + j, j < I, 0).to(tl.float32)
    if CLAMP > 0:
        g = tl.minimum(g, CLAMP)
        u = tl.maximum(-CLAMP, tl.minimum(u, CLAMP))
    if SITU:
        h = (4.0 * libdevice.tanh(g / 4.0) * tl.sigmoid(g)) * (25.0 * libdevice.tanh(u / 25.0))
    else:
        h = g * tl.sigmoid(g) * u
    if raw is not None:
        tl.store(raw + base + j, h, j < I)
    tl.store(y + base + j, h * tl.load(prob + r), j < I)


@triton.jit
def _activation_flat(z, prob, raw, y, count, I: tl.constexpr, B: tl.constexpr, route=None):
    index = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    row = index // I
    src = index + row * I
    valid = index < count
    readable = valid
    if route is not None:
        # A flat block spans at most two owner rows. Skip all input reads and
        # nonlinear math for padding-only blocks; a boundary block masks each row.
        tl.static_assert(B <= I)
        first = tl.program_id(0).to(tl.int64) * B // I
        last = tl.minimum(tl.program_id(0).to(tl.int64) * B + B - 1, count - 1) // I
        first_live = tl.load(route + first) >= 0
        last_live = tl.load(route + last) >= 0
        if not (first_live or last_live):
            tl.store(y + index, 0.0, valid)
            if raw is not None:
                tl.store(raw + index, 0.0, valid)
            return
        readable = valid & tl.where(row == first, first_live, last_live)
    gate = tl.load(z + src, readable, 0).to(tl.float32)
    up = tl.load(z + src + I, readable, 0).to(tl.float32)
    activation = gate * tl.sigmoid(gate) * up
    if raw is not None:
        tl.store(raw + index, activation, valid)
    scale = tl.load(prob + row, readable, 0)
    tl.store(y + index, activation * scale, valid)


def _save_activation(z, prob, raw, y, route=None, *, situ=False, clamp_value=0.0):
    rows, width = y.shape
    if not y.numel():
        return
    if width in (512, 2304) and not situ and not clamp_value:
        block = 2048
        _activation_flat[(triton.cdiv(y.numel(), block),)](
            z, prob, raw, y, y.numel(), width, block, route, num_warps=8
        )
    else:
        block = 1024 if width == 3072 else 256
        _activation[(rows, triton.cdiv(width, block))](
            z, prob, raw, y, width, block, SITU=situ, CLAMP=clamp_value
        )


@triton.jit
def _sum_grad_lanes(partial):
    # Sum the 32 lanes in each original warp, then combine its four warp totals.
    for bit in tl.static_range(5):
        partial = tl.sum(tl.reshape(partial, (4, 2, 16 >> bit)), axis=1)
    return tl.sum(tl.sum(tl.reshape(partial, (2, 2)), axis=0), axis=0)


@triton.jit
def _sum_grad_512(terms):
    # Preserve the four-warp reduction tree while using two warps per row.
    # Each original lane first summed four adjacent elements left to right.
    even, odd = tl.split(tl.reshape(terms, (128, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    return _sum_grad_lanes(((x0 + x1) + x2) + x3)


@triton.jit
def _accumulate_grad_1024(terms, partial, FIRST: tl.constexpr):
    # The width-4096 reduction assigns eight adjacent columns to each of
    # 128 lanes, then continues that lane's sum at column + 1024.
    even, odd = tl.split(tl.reshape(terms, (128, 2, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    x0, x4 = tl.split(a)
    x1, x5 = tl.split(b)
    x2, x6 = tl.split(c)
    x3, x7 = tl.split(d)
    if FIRST:
        partial = x0 + x1
    else:
        partial = (partial + x0) + x1
    return (((((partial + x2) + x3) + x4) + x5) + x6) + x7


@triton.jit
def _activation_grad(
    dy,
    z,
    prob,
    raw,
    dz,
    dp,
    I: tl.constexpr,
    B: tl.constexpr,
    route=None,
    TWO_WARPS: tl.constexpr = False,
    SITU: tl.constexpr = False,
    CLAMP: tl.constexpr = 0.0,
    TUNED_K3: tl.constexpr = False,
):
    r = tl.program_id(0)
    lanes = tl.arange(0, B)
    base = r.to(tl.int64) * I
    if route is not None:
        if tl.load(route + r) < 0:
            for block in tl.static_range(triton.cdiv(I, B)):
                j = block * B + lanes
                tl.store(dz + 2 * base + j, 0.0, j < I)
                tl.store(dz + 2 * base + I + j, 0.0, j < I)
            tl.store(dp + r, 0.0)
            return
    weight = tl.load(prob + r)
    if TUNED_K3:
        tl.static_assert(SITU and I == 3072 and B == 1024)
        columns = tl.full((1024,), 0.0, tl.float32)
    elif B < I:
        tl.static_assert(B == 1024 and (I == 2304 or I == 3072))
        partial = tl.full((128,), 0.0, tl.float32)
    for block in tl.static_range(triton.cdiv(I, B)):
        j = block * B + lanes
        g = tl.load(z + 2 * base + j, j < I, 0).to(tl.float32)
        u = tl.load(z + 2 * base + I + j, j < I, 0).to(tl.float32)
        grad = tl.load(dy + base + j, j < I, 0).to(tl.float32)
        if CLAMP > 0:
            gate_live = g <= CLAMP
            up_live = tl.abs(u) <= CLAMP
            g = tl.minimum(g, CLAMP)
            u = tl.maximum(-CLAMP, tl.minimum(u, CLAMP))
        s = tl.sigmoid(g)
        scaled = grad * weight
        if SITU:
            if TUNED_K3:
                # tanh(x) = 2 * sigmoid(2x) - 1 with different FP32 rounding.
                t1 = 2.0 * tl.sigmoid(0.5 * g) - 1.0
                t2 = 2.0 * tl.sigmoid(0.08 * u) - 1.0
            else:
                t1 = libdevice.tanh(g / 4.0)
                t2 = libdevice.tanh(u / 25.0)
            a, b = 4.0 * t1, 25.0 * t2
            dg = scaled * b * s * (1.0 - t1 * t1 + a * (1.0 - s))
            du = scaled * (a * s) * (1.0 - t2 * t2)
            h = a * s * b
        else:
            dg = scaled * u * s * (1.0 + g * (1.0 - s))
            du = scaled * (g * s)
            h = g * s * u if raw is None else tl.load(raw + base + j, j < I, 0)
        if CLAMP > 0:
            dg = tl.where(gate_live, dg, 0.0)
            du = tl.where(up_live, du, 0.0)
        tl.store(dz + 2 * base + j, dg, j < I)
        tl.store(dz + 2 * base + I + j, du, j < I)
        if TUNED_K3:
            # Accumulate the three 1024-column spans before reducing across lanes.
            columns += grad * h
        elif B < I:
            partial = _accumulate_grad_1024(grad * h, partial, block == 0)
        elif TWO_WARPS:
            tl.static_assert(I == 512 and B == 512)
            tl.store(dp + r, _sum_grad_512(grad * h))
        else:
            tl.store(dp + r, tl.sum(grad * h, 0))
    if TUNED_K3:
        tl.store(dp + r, tl.sum(columns, 0))
    elif B < I:
        tl.store(dp + r, _sum_grad_lanes(partial))


@triton.jit
def _k3_combine(slots, out, K: tl.constexpr):
    # Seven contiguous 512-element spans cover one K3 token without masking.
    i = tl.program_id(0)
    row = (i // 7).to(tl.int64)
    col = (i % 7) * 512 + tl.arange(0, 512)
    total = tl.full((512,), 0.0, tl.float32)
    for slot in tl.static_range(K):
        total += tl.load(slots + (row * K + slot) * 3584 + col).to(tl.float32)
    tl.store(out + row * 3584 + col, total)


def _combine(slots, tuned_k3):
    if not tuned_k3:
        return tex.mega_moe_combine(slots)
    tokens, topk, hidden = slots.shape
    out = slots.new_empty((tokens, hidden))
    if tokens:
        _k3_combine[(tokens * 7,)](slots, out, topk, num_warps=2)
    return out


def _stage(state, group, source, cap, topk, dropped):
    peers = state.buffers(group, ((1 + topk) * cap, source.size(1)), source)
    # Other ranks can still be combining the previous invocation's slots.
    state.handle.barrier(channel=0)
    slots = stage_source(peers[group.rank()], source, cap, topk, dropped)
    state.handle.barrier(channel=1)
    return peers, slots


class _Train(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, probs, plan, route, tiles, offsets, prob, staged, reduction_rows, links, *weights
    ):
        cap = plan.cap
        group = plan.group
        e = len(weights) // 2
        w1, w2 = weights[:e], weights[e:]
        state = _workspace(group)
        rows, width = route.numel(), w2[0].size(1)
        packed = x.new_empty((rows, x.size(1)))
        with state.lock:
            peers, slots = staged
            args = (route, tiles, peers, group.rank(), cap)
            # Sparse expert owners have significant 256-row GEMM padding.
            ctx.mask_padding = width == 2304 and rows <= 512 * e
            z, raw, y = tex._mega_moe_train_fc1(
                packed,
                w1,
                *args,
                prob,
                topk=plan.topk,
                links=links,
                mask_padding=ctx.mask_padding,
                situ=plan.situ,
                clamp_value=plan.clamp_value,
                tuned_k3=plan.tuned_k3,
            )
            # Backward recomputes h from z; only save raw when the fused kernel fills it.
            raw = raw if raw.numel() else None
            tex._mega_moe_train_linear(y, w2, *args, False, True, True, topk=plan.topk)
            state.handle.barrier(channel=2)
            out = _combine(slots, plan.tuned_k3)
        ctx.save_for_backward(
            packed, z, raw, y, prob, route, tiles, offsets, reduction_rows, links, *weights
        )
        ctx.plan, ctx.cap, ctx.experts = plan, cap, e
        return out

    @staticmethod
    def backward(ctx, dy):
        x, z, raw, y, prob, route, tiles, offsets, reduction_rows, links, *weights = (
            ctx.saved_tensors
        )
        # Saved-tensor hooks may restore a strided view of the packed links.
        if links is not None:
            links = links.contiguous()
        plan, cap, e = ctx.plan, ctx.cap, ctx.experts
        group = plan.group
        w1, w2 = weights[:e], weights[e:]
        state = _workspace(group)
        routed_dy = torch.empty_like(x)
        with state.lock:
            # Wait for both workspaces before the first group barrier in _stage.
            scratch = grad_scratch(plan, dy.device) if plan.tuned_k3 else None
            peers, slots = _stage(state, group, dy, cap, plan.topk, plan.dropped)
            args = (route, tiles, peers, group.rank(), cap)
            if plan.fuse_fc2_grads:
                dh, dw2 = tex._mega_moe_train_dgrad(
                    routed_dy, w2, *args, plan.topk, links, y, offsets, reduction_rows
                )
            else:
                dh = tex._mega_moe_train_linear(
                    routed_dy,
                    w2,
                    *args,
                    True,
                    False,
                    topk=plan.topk,
                    links=links,
                    tuned_k3=plan.tuned_k3,
                )
                dw2 = []
            dz, dp = torch.empty_like(z), torch.empty_like(prob)
            if x.size(0):
                width = y.size(1)
                two_warps = width == 512 and x.size(0) >= 4096
                block = 1024 if width in (2304, 3072) else triton.next_power_of_2(width)
                _activation_grad[(x.size(0),)](
                    dh,
                    z,
                    prob,
                    raw,
                    dz,
                    dp,
                    width,
                    block,
                    route if ctx.mask_padding else None,
                    TWO_WARPS=two_warps,
                    SITU=plan.situ,
                    CLAMP=plan.clamp_value,
                    TUNED_K3=plan.tuned_k3,
                    num_warps=8 if plan.tuned_k3 else (2 if two_warps else 4),
                )
            tex._mega_moe_train_linear(dz, w1, *args, False, False, True, topk=plan.topk)
            if scratch is not None:
                # Every source slot has one writer. Publish dP before the dX barrier.
                push_grad(scratch, dp, route)
            state.handle.barrier(channel=2)
            dx = _combine(slots, plan.tuned_k3)
            if scratch is not None:
                dp = collect_grad(scratch, plan)
            state.done.record(torch.cuda.current_stream(x.device))
        dw1 = [torch.empty_like(w) for w in w1]
        if not dw2:
            dw2 = [torch.empty_like(w) for w in w2]
            tex.mega_moe_wgrad(routed_dy, y, offsets, dw2, False, reduction_rows)
        tex.mega_moe_wgrad(dz, x, offsets, dw1, False, reduction_rows)
        return (
            dx,
            dp if plan.tuned_k3 else return_grad(dp, route, plan),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *dw1,
            *dw2,
        )


def training_forward(x, ids, probs, w1, w2, group, situ=False, clamp_value=0.0):
    i = w2[0].size(1)
    aligned = all(w.is_contiguous() and w.data_ptr() % 16 == 0 for w in (*w1, *w2))
    state = _workspace(group)
    # Keep the payload exclusively staged until forward records its completion event.
    with state.lock:
        grad = torch.is_grad_enabled()
        with torch.no_grad():
            result = prepare(
                x,
                ids,
                probs,
                len(w1),
                i,
                aligned,
                group,
                situ=situ,
                clamp_value=clamp_value,
                grad=grad,
            )
        if result is None:
            return None
        try:
            return _Train.apply(x, probs, *result, *w1, *w2)
        finally:
            state.done.record(torch.cuda.current_stream(x.device))

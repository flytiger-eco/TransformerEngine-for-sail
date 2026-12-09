# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Saved owner-local activations for eager BF16 peer-accessible EP training."""
import torch
import triton
import triton.language as tl
import transformer_engine_torch as tex

from ._mega_moe_peer import _workspace
from ._mega_moe_train_route import _push_grad, _scratch, prepare, return_grad, stage_source


@triton.jit
def _activation(z, prob, raw, y, I: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    base = r.to(tl.int64) * I
    g = tl.load(z + 2 * base + j, j < I, 0).to(tl.float32)
    u = tl.load(z + 2 * base + I + j, j < I, 0).to(tl.float32)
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


def _save_activation(z, prob, raw, y, route=None):
    rows, width = y.shape
    if not y.numel():
        return
    if width in (512, 2304):
        block = 2048
        _activation_flat[(triton.cdiv(y.numel(), block),)](
            z, prob, raw, y, y.numel(), width, block, route, num_warps=8
        )
    else:
        block = 1024 if width == 3072 else 256
        _activation[(rows, triton.cdiv(width, block))](z, prob, raw, y, width, block)


@triton.jit
def _activation_grad(dy, z, prob, raw, dz, dp, I: tl.constexpr, B: tl.constexpr, route=None):
    r = tl.program_id(0)
    j = tl.arange(0, B)
    base = r.to(tl.int64) * I
    if route is not None:
        if tl.load(route + r) < 0:
            tl.store(dz + 2 * base + j, 0.0, j < I)
            tl.store(dz + 2 * base + I + j, 0.0, j < I)
            tl.store(dp + r, 0.0)
            return
    g = tl.load(z + 2 * base + j, j < I, 0).to(tl.float32)
    u = tl.load(z + 2 * base + I + j, j < I, 0).to(tl.float32)
    grad = tl.load(dy + base + j, j < I, 0).to(tl.float32)
    s = tl.sigmoid(g)
    scaled = grad * tl.load(prob + r)
    tl.store(dz + 2 * base + j, scaled * u * s * (1.0 + g * (1.0 - s)), j < I)
    tl.store(dz + 2 * base + I + j, scaled * (g * s), j < I)
    h = g * s * u if raw is None else tl.load(raw + base + j, j < I, 0)
    tl.store(dp + r, tl.sum(grad * h, 0))


@triton.jit
def _activation_grad_qwen_two_rows(dy, z, prob, dz, dp, width: tl.constexpr):
    rows = tl.program_id(0) * 2 + tl.arange(0, 2)
    columns = tl.arange(0, width)
    offsets = rows[:, None] * (2 * width) + columns[None, :]
    g = tl.load(z + offsets).to(tl.float32)
    u = tl.load(z + offsets + width).to(tl.float32)
    grad = tl.load(dy + rows[:, None] * width + columns[None, :]).to(tl.float32)
    scale = tl.load(prob + rows)
    s = tl.sigmoid(g)
    h = g * s
    scaled = grad * scale[:, None]
    tl.store(dz + offsets, scaled * u * s * (1.0 + g * (1.0 - s)))
    tl.store(dz + offsets + width, scaled * h)
    tl.store(dp + rows, tl.sum(grad * (h * u), 1))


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
            z = tex._mega_moe_train_linear(
                packed, w1, *args, True, True, topk=plan.topk, links=links
            )
            y = x.new_empty((rows, width))
            # Sparse expert owners have significant 256-row GEMM padding.
            ctx.mask_padding = width == 2304 and rows <= 512 * e
            _save_activation(z, prob, None, y, route if ctx.mask_padding else None)
            tex._mega_moe_train_linear(y, w2, *args, False, True, True, topk=plan.topk)
            state.handle.barrier(channel=2)
            out = tex.mega_moe_combine(slots)
        ctx.save_for_backward(
            packed, z, y, prob, route, tiles, offsets, reduction_rows, links, *weights
        )
        ctx.plan, ctx.cap, ctx.experts = plan, cap, e
        # prepare() agreed on these dimensions across the process group.
        # Every rank must make the same choice about removing return_grad's barriers,
        # including ranks whose local expert loads require the fallback W2 schedule.
        ctx.merge_prob_return = (
            group.size() == 8
            and cap == 4096
            and plan.topk == 8
            and e == 32
            and x.size(1) == 2048
            and width == 512
            and x.dtype == torch.bfloat16
        )
        ctx.overlap_w2 = (
            ctx.merge_prob_return
            and links is not None
            and 4 * e <= tiles.numel() < 5 * e
            and torch.cuda.get_device_properties(x.device).multi_processor_count == 39
        )
        return out

    @staticmethod
    def backward(ctx, dy):
        if not ctx.overlap_w2:
            return _Train._backward(ctx, dy, None)
        w2_done = torch.cuda.Event()
        try:
            return _Train._backward(ctx, dy, w2_done)
        finally:
            # Join this invocation's side work even if a later backward operation raises.
            torch.cuda.current_stream(dy.device).wait_event(w2_done)

    @staticmethod
    def _backward(ctx, dy, w2_done):
        x, z, y, prob, route, tiles, offsets, reduction_rows, links, *weights = ctx.saved_tensors
        # Saved-tensor hooks may restore a strided view of the packed links.
        if links is not None:
            links = links.contiguous()
        plan, cap, e = ctx.plan, ctx.cap, ctx.experts
        group = plan.group
        w1, w2 = weights[:e], weights[e:]
        state = _workspace(group)
        routed_dy = torch.empty_like(x)
        with state.lock:
            if ctx.merge_prob_return:
                scratch = _scratch(group, x.device, (cap * plan.topk + 1) // 2)
                values = scratch.grad_peers[group.rank()][: plan.tokens * plan.topk].view(
                    plan.tokens, plan.topk
                )
                if plan.dropped:
                    values.zero_()
                # _stage's entry barrier joins the prior local readers and zero-fills.
            peers, slots = _stage(state, group, dy, cap, plan.topk, plan.dropped)
            args = (route, tiles, peers, group.rank(), cap)
            dh = tex._mega_moe_train_linear(
                routed_dy, w2, *args, True, False, topk=plan.topk, links=links
            )
            dz, dp = torch.empty_like(z), torch.empty_like(prob)
            if ctx.overlap_w2:
                _activation_grad_qwen_two_rows[(x.size(0) // 2,)](
                    dh, z, prob, dz, dp, y.size(1), num_warps=4
                )
            elif x.size(0):
                width = y.size(1)
                _activation_grad[(x.size(0),)](
                    dh,
                    z,
                    prob,
                    None,
                    dz,
                    dp,
                    width,
                    triton.next_power_of_2(width),
                    route if ctx.mask_padding else None,
                )
            if ctx.merge_prob_return and route.numel():
                _push_grad[(triton.cdiv(route.numel(), 256),)](
                    route, dp, tuple(scratch.grad_peers), route.numel(), 256
                )
            if w2_done is None:
                tex._mega_moe_train_linear(dz, w1, *args, False, False, True, topk=plan.topk)
            else:
                if state.training_w2_stream is None:
                    state.training_w2_stream = torch.cuda.Stream(device=x.device)
                side = state.training_w2_stream
                dw2 = [torch.empty_like(w) for w in w2]
                # Both projections can start after the activation gradient. Capture W2's
                # dependency before the caller joins D1 for the peer barrier below.
                caller = torch.cuda.current_stream(x.device)
                side.wait_stream(caller)
                # Give D1 priority to publish the remote dX slots needed for combine.
                if state.training_d1_stream is None:
                    priority = min(tex.get_stream_priority_range())
                    state.training_d1_stream = torch.cuda.Stream(device=x.device, priority=priority)
                d1_stream = state.training_d1_stream
                d1_stream.wait_stream(caller)
                try:
                    with torch.cuda.stream(d1_stream):
                        for tensor in (dz, route, tiles, *w1, *peers):
                            tensor.record_stream(d1_stream)
                        tex._mega_moe_train_linear(
                            dz, w1, *args, False, False, True, topk=plan.topk
                        )
                finally:
                    # Queue the join even if the launch records only partial work.
                    # The W2 stream already captured its independent pre-D1 dependency.
                    caller.wait_stream(d1_stream)
                with torch.cuda.stream(side):
                    for tensor in (routed_dy, y, offsets, reduction_rows, *dw2):
                        tensor.record_stream(side)
                    try:
                        tex._mega_moe_w2_prefix(routed_dy, y, offsets, dw2, reduction_rows)
                    finally:
                        w2_done.record(side)
            state.handle.barrier(channel=2)
            dx = tex.mega_moe_combine(slots)
            if ctx.merge_prob_return:
                # Every rank published both its dX slots and dprob before channel 2.
                prob_grad = values.clone()
                scratch.done.record(torch.cuda.current_stream(x.device))
            state.done.record(torch.cuda.current_stream(x.device))
        dw1 = [torch.empty_like(w) for w in w1]
        if w2_done is None:
            dw2 = [torch.empty_like(w) for w in w2]
            tex.mega_moe_wgrad(routed_dy, y, offsets, dw2, False, reduction_rows)
            tex.mega_moe_wgrad(dz, x, offsets, dw1, False, reduction_rows)
        else:
            tex._mega_moe_w1_w2_tail(dz, x, routed_dy, y, offsets, dw1, dw2, reduction_rows)
        return (
            dx,
            prob_grad if ctx.merge_prob_return else return_grad(dp, route, plan),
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


def training_forward(x, ids, probs, w1, w2, group):
    i = w2[0].size(1)
    aligned = all(w.is_contiguous() and w.data_ptr() % 16 == 0 for w in (*w1, *w2))
    state = _workspace(group)
    # Keep the payload exclusively staged until forward records its completion event.
    with state.lock:
        with torch.no_grad():
            result = prepare(x, ids, probs, len(w1), i, aligned, group)
        if result is None:
            return None
        try:
            return _Train.apply(x, probs, *result, *w1, *w2)
        finally:
            state.done.record(torch.cuda.current_stream(x.device))

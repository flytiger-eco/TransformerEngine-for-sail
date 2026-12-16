# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compact routing and autograd for the SAIL BF16 EP8 transport."""

import torch
import transformer_engine_torch as tex
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ._fused_moe_transport import FusedMoETransport, TransportFallback
from ._mega_moe_peer import _workspace
from ._mega_moe_train_route import (
    _MAX_LOCAL_EXPERTS,
    TrainingRoute,
    _count_blocks,
    _gather_headers,
    _push,
    _scan_blocks,
    _scratch,
    return_grad,
    stage_source,
)

_WORLD, _LOCAL, _TOPK = 8, 32, 8
_BLOCK = 256
_BINS = triton.next_power_of_2(_WORLD * _MAX_LOCAL_EXPERTS)
_REJECT = "The SAIL route planner rejected fixed EP8."


@triton.jit
def _bases(reports, bases, summary, rank, E: tl.constexpr, WORLD: tl.constexpr, BINS: tl.constexpr):
    owner = tl.program_id(0)
    expert = tl.arange(0, E)
    source = tl.arange(0, WORLD)
    headers = reports + source * (BINS + 8)
    count = tl.load(headers[:, None] + owner * E + expert[None, :])
    total = tl.sum(count, 0)
    # Each expert starts immediately after its predecessor. Within an expert,
    # the original push kernel preserves source rank and then source slot order.
    begin = tl.cumsum(total) - total
    previous = tl.sum(tl.where(source[:, None] < rank, count, 0), 0)
    tl.store(bases + owner * E + expert, begin + previous)
    tl.store(summary + owner, tl.sum(total, 0))
    if owner == rank:
        invalid_id = tl.max(tl.load(headers + BINS), 0) != 0
        dropped = tl.load(headers + BINS + 1)
        tokens = tl.load(headers + BINS + 5)
        flags = tl.load(headers + BINS + 7)
        cap = tl.max(tokens, 0)
        tl.store(summary + WORLD + 4 + E, tl.min(tokens, 0))
        # Keep the original planner's conservative 32-bit row limit.
        slots = tl.sum(tokens.to(tl.int64), 0) * 8
        # Check agreement about the backward collective before any peer access.
        low = tl.min(flags, 0)
        rejected = (low == 0) | (low != tl.max(flags, 0)) | (slots + E * 256 >= 2147483648)
        status = tl.where(invalid_id, 2, tl.where(cap < 2048, 3, 0))
        tl.store(summary + WORLD, tl.where(rejected, 1, status))
        tl.store(summary + WORLD + 1, cap)
        tl.store(summary + WORLD + 2, tl.load(reports + rank * (BINS + 8) + BINS + 1))
        tl.store(summary + WORLD + 3, tl.max(dropped, 0))
        tl.store(summary + WORLD + 4 + expert, total)


@triton.jit
def _unpack_compact(buf, route, prob, links, rows, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    src = buf + 2 * row.to(tl.int64)
    payload = tl.load(src + 1, row < rows, 0)
    tl.store(route + row, tl.load(src, row < rows, -1), row < rows)
    tl.store(links + row, (payload >> 32).to(tl.int32), row < rows)
    tl.store(prob + row, payload.to(tl.int32).to(tl.float32, bitcast=True), row < rows)


def _prepare(x, ids, probs, group, device, grad, auto, state):
    """Plan expert-major rows while dispatch holds the workspace lock."""
    rank = group.rank()
    kwargs = {"device": device, "dtype": torch.int32}
    header = torch.empty(_BINS + 8, **kwargs)
    if ids is not None:
        tokens, slots = x.size(0), ids.numel()
        blocks = max(1, triton.cdiv(slots, _BLOCK))
        hist = torch.empty((blocks, _BINS + 2), **kwargs)
        prefix = torch.empty((blocks, _BINS), **kwargs)
        _count_blocks[(blocks,)](
            ids, hist, slots, _TOPK, *ids.stride(), _LOCAL, _WORLD, _BINS, _BLOCK
        )
        scan = blocks if blocks <= 4096 else 1
        _scan_blocks[(_BINS + 2,)](
            hist,
            prefix,
            header,
            scan,
            _LOCAL,
            2048,
            0,  # Expert intermediate width is unused for transport.
            tokens,
            _TOPK,
            4 | (int(grad) << 1) | 1 | (int(auto) << 3),  # Agree on mode and backward.
            _BINS,
            triton.next_power_of_2(scan),
        )
        if blocks > scan:
            cumulative = torch.cumsum(hist, dim=0, dtype=torch.int32)
            torch.sub(cumulative[:, :_BINS], hist[:, :_BINS], out=prefix)
            header[: _BINS + 2].copy_(cumulative[-1])
    else:
        header.zero_()
    reports = _gather_headers(header, group)
    bases = torch.empty(_WORLD * _LOCAL, **kwargs)
    summary = torch.empty(_WORLD + 5 + _LOCAL, **kwargs)
    _bases[(_WORLD,)](reports, bases, summary, rank, _LOCAL, _WORLD, _BINS)
    host = summary.cpu().tolist()
    status, cap, dropped, any_dropped = host[_WORLD : _WORLD + 4]
    if status == 2:
        raise ValueError("Expected at most eight selected experts per token")
    if status == 3:
        return TransportFallback.SHORT_BATCH
    if status or ids is None:
        raise RuntimeError(_REJECT)

    if auto and not FusedMoETransport.is_profitable(min_tokens=host[-1], max_tokens=cap):
        return TransportFallback.UNPROFITABLE

    rows = host[rank]
    counts = torch.tensor(host[_WORLD + 4 : -1], dtype=torch.long, device="cpu")
    scratch = _scratch(group, device, max(2 * max(host[:_WORLD]), cap * _TOPK // 2))
    peers = state.buffers(group, ((1 + _TOPK) * cap, 2048), x)
    scratch.handle.barrier(channel=0)
    stage_source(peers[rank], x, cap, _TOPK, bool(dropped))
    if slots:
        _push[(blocks,)](
            ids,
            probs,
            prefix,
            bases,
            tuple(scratch.peers),
            slots,
            *ids.stride(),
            *probs.stride(),
            rank,
            _LOCAL,
            _TOPK,
            _BINS,
            _BLOCK,
            True,  # Reuse one peer read for all local experts of a token.
        )
    scratch.handle.barrier(channel=1)
    route = torch.empty(rows, device=device, dtype=torch.int64)
    packed_prob = torch.empty(rows, device=device, dtype=torch.float32)
    links = torch.empty(rows, **kwargs)
    if rows:
        _unpack_compact[(triton.cdiv(rows, _BLOCK),)](
            scratch.peers[rank], route, packed_prob, links, rows, _BLOCK
        )
    scratch.done.record(torch.cuda.current_stream(device))
    plan = TrainingRoute(group, cap, tokens, _TOPK, bool(dropped), bool(any_dropped))
    return plan, route, counts, packed_prob, peers, links


def transfer(data, route, peers, plan, pull, probs=None, links=None):
    tex.sail_ep8_move(data, route, peers, plan.group.rank(), plan.cap, pull, probs, links)


def owner_to_source(data, route, plan):
    # A contiguous view may still have an unaligned storage offset.
    if data.data_ptr() % 16:
        data = data.clone()
    state = _workspace(plan.group)
    with state.lock:
        peers = state.buffers(plan.group, ((1 + plan.topk) * plan.cap, data.shape[1]), data)
        state.handle.barrier(channel=0)
        local = peers[plan.group.rank()]
        slots = local[plan.cap : plan.cap + plan.tokens * plan.topk].view(
            plan.tokens, plan.topk, data.shape[1]
        )
        if plan.any_dropped:
            if plan.dropped:
                slots.zero_()
            state.handle.barrier(channel=1)
        transfer(data, route, peers, plan, False)
        state.handle.barrier(channel=2)
        result = tex.sail_ep8_reduce(slots)
        state.done.record(torch.cuda.current_stream(data.device))
    return result


@triton.jit
def _write_scores(ids, slots, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = i < n
    expert = tl.load(ids + i, active, 0)
    bits = tl.load(slots + i, active, 0.0).to(tl.int32, bitcast=True)
    # Gather backward adds to a fresh +0. Map either sign of zero to +0.
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    dest = (i // 8).to(tl.int64) * 256 + expert
    tl.store(out + dest, bits.to(tl.float32, bitcast=True), active)


def _score_grad(ids, slots):
    # topk returns distinct indices per token. TE zeros the dropped slots.
    out = slots.new_zeros((ids.size(0), 256))
    n = slots.numel()
    if n:
        _write_scores[(triton.cdiv(n, 256),)](ids.contiguous(), slots.contiguous(), out, n, 256)
    return out


class Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scores, packed, packed_prob, route, plan, ids):
        ctx.save_for_backward(route, ids)
        ctx.plan = plan
        return packed, packed_prob

    @staticmethod
    @once_differentiable
    def backward(ctx, dx, dp):
        route, ids = ctx.saved_tensors
        plan = ctx.plan
        dx = owner_to_source(dx.contiguous(), route, plan)
        # Every rank must return its peers' gradients, even if its own router is frozen.
        slots = return_grad(dp.contiguous(), route, plan)
        ds = _score_grad(ids, slots) if ctx.needs_input_grad[1] else None
        return dx, ds, None, None, None, None, None


class Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, route, plan, links):
        ctx.save_for_backward(route, links)
        ctx.plan = plan
        return owner_to_source(x.contiguous(), route, plan)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        route, links = ctx.saved_tensors
        plan = ctx.plan
        grad = torch.empty((route.numel(), dy.shape[1]), dtype=dy.dtype, device=dy.device)
        state = _workspace(plan.group)
        with state.lock:
            peers = state.buffers(plan.group, ((1 + plan.topk) * plan.cap, dy.shape[1]), dy)
            state.handle.barrier(channel=0)
            stage_source(peers[plan.group.rank()], dy, plan.cap, plan.topk, False)
            state.handle.barrier(channel=1)
            transfer(grad, route, peers, plan, True, links=links)
            state.done.record(torch.cuda.current_stream(dy.device))
        return grad, None, None, None


def select_ids(mask):
    # TE sums expert contributions in descending global expert order.
    return (
        mask.to(torch.int32)
        .topk(8, dim=-1, sorted=False)
        .indices.sort(dim=-1, descending=True)
        .values
    )


def dispatch(x, scores, mask, group, device, auto):
    if group.size() != _WORLD:
        raise RuntimeError(_REJECT)
    valid = (
        all(isinstance(t, torch.Tensor) and t.layout == torch.strided for t in (x, scores, mask))
        and x.ndim == 2
        and x.size(1) == 2048
        and x.dtype == torch.bfloat16
        and x.size(0) * _TOPK + _LOCAL * _BLOCK < 2**31
        and scores.shape == mask.shape == (x.size(0), 256)
        and scores.dtype == torch.float32
        and mask.dtype == torch.bool
        and x.device == scores.device == mask.device == device
        and torch.cuda.current_device() == device.index
    )
    grad = valid and torch.is_grad_enabled() and (x.requires_grad or scores.requires_grad)
    state = _workspace(group)
    with torch.no_grad(), state.lock:
        # Invalid ranks send an ineligible header instead of leaving peers in the gather.
        ids = route_ids = probabilities = None
        if valid:
            ids = select_ids(mask)
            probabilities = scores.gather(-1, ids).contiguous()
            route_ids = ids.to(torch.int32).masked_fill(~mask.gather(-1, ids), -1)
            # Use the collective invalid-ID path to reject overfull masks.
            route_ids.masked_fill_((mask.sum(-1, dtype=torch.int32) > 8)[:, None], 256)
        result = _prepare(x, route_ids, probabilities, group, device, grad, auto, state)
        if isinstance(result, TransportFallback):
            return result
        plan, route, counts, local_prob, peers, links = result
        packed = x.new_empty((route.numel(), x.shape[1]))
        transfer(packed, route, peers, plan, True, local_prob, links)
        state.done.record(torch.cuda.current_stream(device))
    packed, pp = Dispatch.apply(x, scores, packed, local_prob, route, plan, ids)
    return packed, counts, pp, (route, plan, links)

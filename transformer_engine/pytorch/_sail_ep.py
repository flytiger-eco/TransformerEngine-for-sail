# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compact routing and autograd for the SAIL BF16 EP8 transport."""

from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist
import transformer_engine_torch as tex
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ._fused_moe_transport import _BULK_ALIGNMENT, _bulk_rows, _empty_rows, _record_stream
from ._mega_moe_peer import _collective_allocation, _workspace
from ._mega_moe_train_route import (
    TrainingRoute,
    _count_blocks,
    _push,
    _push_grad,
    _scan_blocks,
    _scratch,
)

_WORLD, _LOCAL, _TOPK = 8, 32, 8
_BLOCK = 256
_BINS = triton.next_power_of_2(_WORLD * _LOCAL)
_REJECT = "The SAIL route planner rejected fixed EP8."


@contextmanager
def initialize(group, device):
    """Reserve the failure flag and the fixed-size routing exchange before training."""
    state = _workspace(group)
    with state.lock:
        # NCCL object collectives need device memory too. Bootstrap the first
        # allocation vote on the host, with fresh keys for retries.
        if state.allocation_status is None:
            store = group.get_group_store()
            attempt = store.add(f"te/sail_ep/attempt/{group.rank()}", 1)
            keys = [f"te/sail_ep/status/{attempt}/{rank}" for rank in range(group.size())]
            error = None
            try:
                status = torch.empty(1, dtype=torch.int32, device=device)
                result = b"1"
            except RuntimeError as exc:
                error = exc
                result = b"0" if isinstance(exc, torch.OutOfMemoryError) else b"error"
            store.set(keys[group.rank()], result)
            results = store.multi_get(keys)
            if error is not None:
                raise error
            if b"error" in results:
                raise RuntimeError("An EP rank failed to allocate the status buffer")
            if b"0" in results:
                raise torch.OutOfMemoryError("An EP rank could not allocate the status buffer")
            state.allocation_status = status
        with _collective_allocation(group, state.allocation_status):
            if not hasattr(state, "sail_planner"):
                # The last row is the local input. The first eight are the gather output.
                def reserve(*shape):
                    return torch.empty(shape, device=device, dtype=torch.int32)

                state.sail_vote_stream = torch.cuda.Stream(device=device)
                headers = reserve(_WORLD + 1, _BINS + 8)
                state.sail_planner = (
                    headers[-1],
                    headers[:-1].view(-1),
                    reserve(_WORLD * _LOCAL),
                    reserve(_WORLD + 4 + _LOCAL),
                )
            yield state.sail_vote_stream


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
        # Keep the original planner's conservative 32-bit row limit.
        slots = tl.sum(tokens.to(tl.int64), 0) * 8
        # Check agreement about the backward collective before any peer access.
        low = tl.min(flags, 0)
        rejected = (low == 0) | (low != tl.max(flags, 0)) | (slots + E * 256 >= 2147483648)
        status = tl.where(rejected, 1, tl.where(invalid_id, 2, 0))
        tl.store(summary + WORLD, tl.where(low < 0, 3, status))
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


def _local_routes(x, scores, mask, grad, header):
    """Compute local routes without entering a collective."""
    kwargs = {"device": x.device, "dtype": torch.int32}
    tokens = x.size(0)
    route_ids = torch.full((tokens, _TOPK), -1, **kwargs)
    probs = scores.new_empty((tokens, _TOPK))
    if tokens:
        scores = scores.resolve_neg()
        _select[(tokens,)](mask, scores, route_ids, probs, *mask.stride(), *scores.stride())
    slots = route_ids.numel()
    blocks = max(1, triton.cdiv(slots, _BLOCK))
    hist = torch.empty((blocks, _BINS + 2), **kwargs)
    prefix = torch.empty((blocks, _BINS), **kwargs)
    _count_blocks[(blocks,)](
        route_ids, hist, slots, _TOPK, *route_ids.stride(), _LOCAL, _WORLD, _BINS, _BLOCK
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
        4 | (int(grad) << 1) | 1,  # BF16, backward participation, eligible.
        _BINS,
        triton.next_power_of_2(scan),
    )
    if blocks > scan:
        cumulative = torch.cumsum(hist, dim=0, dtype=torch.int32)
        torch.sub(cumulative[:, :_BINS], hist[:, :_BINS], out=prefix)
        header[: _BINS + 2].copy_(cumulative[-1])
    return route_ids, probs, blocks, prefix


def _prepare(x, scores, mask, group, device, grad, valid, state, stream):
    """Include local allocation failures in the existing header gather."""
    rank = group.rank()
    kwargs = {"device": device, "dtype": torch.int32}
    header, reports, bases, summary = state.sail_planner
    routes = error = None
    try:
        if valid:
            _record_stream(x, stream)
            routes = _local_routes(x, scores, mask, grad, header)
        else:
            header.zero_()
        # Order the gather after the previous peer reads on every rank. Once the
        # summary is on the host we can reuse the cached source rows in this vote.
        if state.done is not None:
            stream.wait_event(state.done)
    except RuntimeError as exc:
        error = exc
        header.fill_(-1 if isinstance(exc, torch.OutOfMemoryError) else 0)
    dist.all_gather_into_tensor(reports, header, group=group)
    # The summary copy and row allocations must reach the same vote on failure.
    with _collective_allocation(group, state.allocation_status, stream=state.sail_vote_stream):
        if error is not None:
            raise error
        _bases[(_WORLD,)](reports, bases, summary, rank, _LOCAL, _WORLD, _BINS)
        try:
            host = summary.cpu().tolist()
        except (RuntimeError, ValueError):
            # The queued kernel must finish before a retry can reuse the planner buffers.
            stream.synchronize()
            raise
        status, cap, dropped, any_dropped = host[_WORLD : _WORLD + 4]
        if status == 3:
            raise torch.OutOfMemoryError("An EP rank could not allocate the local routes")
        if status == 2:
            raise ValueError("Expected at most eight selected experts per token")
        if status or routes is None:
            raise RuntimeError(_REJECT)
        if cap < 2048:
            raise RuntimeError("Fused MoE transport requires at least 2048 tokens on one EP rank")

        route_ids, probs, blocks, prefix = routes
        tokens, slots = x.size(0), route_ids.numel()
        rows = host[rank]
        counts = torch.tensor(host[_WORLD + 4 :], dtype=torch.long, device="cpu")
        route = torch.empty(rows, device=device, dtype=torch.int64)
        packed_prob = torch.empty(rows, device=device, dtype=torch.float32)
        links = torch.empty(rows, **kwargs)
        packed = _empty_rows(x, rows)
        shape = ((1 + _TOPK) * cap, 2048)
        peers = state.cached_peers(shape, x.dtype, _BULK_ALIGNMENT)
        if peers is not None:
            peers[rank][:tokens].copy_(x)
            state.done.record(stream)
    scratch = _scratch(group, device, max(2 * max(host[:_WORLD]), cap * _TOPK // 2))
    if peers is None:
        peers = state.buffers(group, shape, x, alignment=_BULK_ALIGNMENT)
        # A new mapping needs its own vote before any rank enters the barrier.
        with _collective_allocation(group, state.allocation_status, stream=state.sail_vote_stream):
            peers[rank][:tokens].copy_(x)
            state.done.record(stream)
    scratch.handle.barrier(channel=0)
    if slots:
        _push[(blocks,)](
            route_ids,
            probs,
            prefix,
            bases,
            tuple(scratch.peers),
            slots,
            *route_ids.stride(),
            *probs.stride(),
            rank,
            _LOCAL,
            _TOPK,
            _BINS,
            _BLOCK,
            True,  # Reuse one peer read for all local experts of a token.
        )
    scratch.handle.barrier(channel=1)
    if rows:
        _unpack_compact[(triton.cdiv(rows, _BLOCK),)](
            scratch.peers[rank], route, packed_prob, links, rows, _BLOCK
        )
    scratch.done.record(stream)
    plan = TrainingRoute(group, cap, tokens, _TOPK, bool(dropped), bool(any_dropped))
    transfer(packed, route, peers, plan, True, links)
    return packed, counts, packed_prob, route, plan, links, route_ids


def transfer(data, route, peers, plan, pull, links=None):
    """Move selected rows between source tokens and expert owners."""
    tex.sail_ep8_move(data, route, peers, plan.group.rank(), plan.cap, pull, links)


def owner_to_source(data, route, plan, out, dp=None, ids=None, ds=None):
    """Return rows to source slots and reduce them in expert order."""
    state = _workspace(plan.group)
    with state.lock:
        peers = state.buffers(
            plan.group, ((1 + plan.topk) * plan.cap, data.shape[1]), data, alignment=_BULK_ALIGNMENT
        )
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
        # A push writes only the rows after cap. The source staging area is
        # idle until the next pull and fits eight FP32 score gradients per
        # token. Return them in the same exchange, even for a frozen router.
        if dp is not None and route.numel():
            _push_grad[(triton.cdiv(route.numel(), _BLOCK),)](
                route, dp, state.score_views, route.numel(), _BLOCK
            )
        state.handle.barrier(channel=2)
        result = tex.sail_ep8_reduce(slots, out)
        if ds is not None:
            values = state.score_views[plan.group.rank()][: plan.tokens * plan.topk]
            _score_grad(ids, values, ds)
        state.done.record(torch.cuda.current_stream(data.device))
    return result


@triton.jit
def _write_scores(ids, slots, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = i < n
    expert = tl.load(ids + i, active, 0)
    bits = tl.load(slots + i, active & (expert >= 0), 0.0).to(tl.int32, bitcast=True)
    # Gather backward adds to a fresh +0. Map either sign of zero to +0.
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    dest = (i // 8).to(tl.int64) * 256 + expert
    tl.store(out + dest, bits.to(tl.float32, bitcast=True), active & (expert >= 0))


def _score_grad(ids, slots, out=None):
    # Selected experts are unique. Skip the -1 sentinel for a missing route.
    if out is None:
        out = slots.new_zeros((ids.size(0), 256))
    n = slots.numel()
    if n:
        _write_scores[(triton.cdiv(n, 256),)](ids.contiguous(), slots.contiguous(), out, n, 256)
    return out


def _restore(tensor, stream, *, recorded_by_move=False):
    """Materialize saved metadata before raw pointer access."""
    if not tensor.is_neg() and tensor.is_contiguous():
        # move records the original storage for contiguous routes and links.
        if not recorded_by_move:
            tensor.record_stream(stream)
        return tensor
    _record_stream(tensor, stream)
    return tensor.resolve_neg().contiguous()


class Dispatch(torch.autograd.Function):
    """Connect packed rows and weights to the original tokens and router."""

    @staticmethod
    def forward(ctx, _x, _scores, packed, packed_prob, route, plan, ids):
        """Save the routing metadata without retaining activations."""
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(route, ids)
        ctx.plan = plan
        # Avoid returning input views that forbid in-place operations after apply.
        return packed.detach(), packed_prob.detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, dx, dp):
        """Return both gradients even when the local router is frozen."""
        plan = ctx.plan
        state = _workspace(plan.group)
        with state.lock:
            with _collective_allocation(
                plan.group, state.allocation_status, stream=state.sail_vote_stream
            ):
                route, ids = ctx.saved_tensors
                stream = torch.cuda.current_stream(route.device)
                route, ids = _restore(route, stream, recorded_by_move=True), _restore(ids, stream)
                # All owners must push both gradients, including unused outputs.
                if dx is None:
                    dx = torch.zeros(
                        (route.numel(), 2048), dtype=torch.bfloat16, device=route.device
                    )
                dx = _bulk_rows(dx)
                if dp is None:
                    dp = torch.zeros(route.numel(), dtype=torch.float32, device=route.device)
                else:
                    dp = _restore(dp, stream)
                result = dx.new_empty((plan.tokens, 2048))
                ds = dp.new_zeros((plan.tokens, 256)) if ctx.needs_input_grad[1] else None
            owner_to_source(dx, route, plan, result, dp, ids, ds)
        return result, ds, None, None, None, None, None


class Combine(torch.autograd.Function):
    """Combine weighted expert rows and reverse the exchange in backward."""

    @staticmethod
    def forward(ctx, x, route, plan, links, out):
        """Write the reduced tokens to the collectively reserved output."""
        ctx.save_for_backward(route, links)
        ctx.plan = plan
        ctx.mark_dirty(out)
        return owner_to_source(x, route, plan, out)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        """Send each source gradient to its selected experts."""
        plan = ctx.plan
        state = _workspace(plan.group)
        with state.lock:
            peers = state.buffers(
                plan.group, ((1 + plan.topk) * plan.cap, dy.shape[1]), dy, alignment=_BULK_ALIGNMENT
            )
            state.handle.barrier(channel=0)
            try:
                with _collective_allocation(
                    plan.group, state.allocation_status, stream=state.sail_vote_stream
                ):
                    route, links = ctx.saved_tensors
                    stream = torch.cuda.current_stream(dy.device)
                    _record_stream(dy, stream)
                    route, links = _restore(route, stream, recorded_by_move=True), _restore(
                        links, stream, recorded_by_move=True
                    )
                    grad = _empty_rows(dy, route.numel())
                    peers[plan.group.rank()][: plan.tokens].copy_(dy)
            finally:
                state.done.record(torch.cuda.current_stream(dy.device))
            state.handle.barrier(channel=1)
            transfer(grad, route, peers, plan, True, links)
            state.done.record(stream)
        return grad, None, None, None, None


@triton.jit
def _select(mask, scores, ids, probs, m0, m1, s0, s1):
    # One program per token. Slot order controls the BF16 reduction order.
    token = tl.program_id(0).to(tl.int64)
    expert = 255 - tl.arange(0, 256)
    # A legal transposed view may have a column stride larger than INT_MAX / 255.
    column = expert.to(tl.int64)
    selected = tl.load(mask + token * m0 + column * m1).to(tl.int32)
    slot = tl.cumsum(selected, 0) - 1
    valid = (selected != 0) & (slot < 8)
    # Send an invalid ID to the collective validator for an overfull mask.
    index = tl.where(tl.sum(selected, 0) > 8, 256, expert)
    value = tl.load(scores + token * s0 + column * s1, valid, 0.0)
    tl.store(ids + token * 8 + slot, index, valid)
    tl.store(probs + token * 8 + slot, value, valid)


def dispatch(x, scores, mask, group, device):
    """Collectively validate and dispatch one batch."""
    if group.size() != _WORLD:
        raise RuntimeError(_REJECT)
    valid = (
        all(
            isinstance(t, torch.Tensor) and t.layout == torch.strided and not t.is_nested
            for t in (x, scores, mask)
        )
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
    # Persistent scratch and handle metadata can outlive an inference-mode call.
    outer = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
    with outer, torch.no_grad(), state.lock:
        stream = torch.cuda.current_stream(device)
        packed, counts, local_prob, route, plan, links, ids = _prepare(
            x, scores, mask, group, device, grad, valid, state, stream
        )
        state.done.record(stream)
    packed, pp = Dispatch.apply(x, scores, packed, local_prob, route, plan, ids)
    return packed, counts, pp, (route, plan, links)

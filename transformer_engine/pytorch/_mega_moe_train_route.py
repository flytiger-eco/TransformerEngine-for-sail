# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Build stable expert-major training rows from source slots on the training EP group."""

import os
import struct
from dataclasses import dataclass
from weakref import finalize

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import triton
import triton.language as tl

from ._mega_moe_peer import _collective_allocation, _workspace


_MAX_LOCAL_EXPERTS = 64


def _expert_capacity(world):
    return 112 if world == 8 else _MAX_LOCAL_EXPERTS


@triton.jit
def _count_blocks(
    ids,
    hist,
    slots,
    k,
    s0,
    s1,
    experts,
    WORLD: tl.constexpr,
    BINS: tl.constexpr,
    B: tl.constexpr,
):
    block = tl.program_id(0)
    slot = block * B + tl.arange(0, B)
    value = tl.load(ids + slot // k * s0 + slot % k * s1, slot < slots, -1)
    valid = (value >= 0) & (value < experts * WORLD)
    bins = tl.arange(0, BINS)
    counts = tl.histogram(tl.where(valid, value, 0), BINS)
    counts -= tl.where(bins == 0, tl.sum((~valid).to(tl.int32), 0), 0)
    row = hist + block * (BINS + 2)
    tl.store(row + bins, counts)
    tl.store(row + BINS, tl.sum(((value != -1) & ~valid).to(tl.int32), 0))
    tl.store(row + (BINS + 1), tl.sum(((value == -1) & (slot < slots)).to(tl.int32), 0))


@triton.jit
def _scan_blocks(
    hist,
    prefix,
    header,
    blocks,
    experts,
    hidden,
    width,
    tokens,
    k,
    eligible,
    BINS: tl.constexpr,
    REPORT_BINS: tl.constexpr,
    B: tl.constexpr,
    beta_or_clamp_bits,
    linear_beta_bits,
):
    expert = tl.program_id(0)
    index = tl.arange(0, B)
    count = tl.load(hist + index * (BINS + 2) + expert, index < blocks, 0)
    if expert < BINS:
        tl.store(prefix + index * BINS + expert, tl.cumsum(count) - count, index < blocks)
    # Ranks may have different histogram sizes. Keep status at a fixed offset.
    slot = tl.where(expert < BINS, expert, REPORT_BINS + expert - BINS)
    tl.store(header + slot, tl.sum(count, 0))
    if expert == 0:
        tl.store(header + (REPORT_BINS + 2), experts)
        tl.store(header + (REPORT_BINS + 3), hidden)
        tl.store(header + (REPORT_BINS + 4), width)
        tl.store(header + (REPORT_BINS + 5), tokens)
        tl.store(header + (REPORT_BINS + 6), k)
        tl.store(header + (REPORT_BINS + 7), eligible)
        # SiTU and clamped SwiGLU are mutually exclusive. Reuse the recipe
        # words and compare FP32 bit patterns, including subnormal limits.
        tl.store(header + (REPORT_BINS + 8), beta_or_clamp_bits)
        tl.store(header + (REPORT_BINS + 9), linear_beta_bits)


@triton.jit
def _varies(values):
    return tl.min(values, 0) != tl.max(values, 0)


@triton.jit
def _bases(
    reports,
    bases,
    offsets,
    sizes,
    report,
    rank,
    E: tl.constexpr,
    NE: tl.constexpr,
    WORLD: tl.constexpr,
    BINS: tl.constexpr,
):
    owner = tl.program_id(0)
    expert = tl.arange(0, NE)
    source = tl.arange(0, WORLD)
    if WORLD <= 32:
        headers = _peer(reports, source)
    else:
        headers = reports + source * (BINS + 10)
    count = tl.load(
        headers[:, None] + owner * E + expert[None, :],
        (expert[None, :] < E) & (owner * E + expert[None, :] < BINS),
        0,
    )
    total = tl.sum(count, 0)
    padded = tl.cdiv(total, 256) * 256
    begin = tl.cumsum(padded) - padded
    previous = tl.sum(tl.where(source[:, None] < rank, count, 0), 0)
    tl.store(bases + owner * E + expert, begin + previous, expert < E)
    tl.store(report + owner, tl.sum(padded, 0))
    if owner == rank:
        bad = tl.max(tl.load(headers + BINS), 0) != 0
        dropped = tl.load(headers + (BINS + 1))
        experts = tl.load(headers + (BINS + 2))
        hidden = tl.load(headers + (BINS + 3))
        width = tl.load(headers + (BINS + 4))
        tokens = tl.load(headers + (BINS + 5))
        topk = tl.load(headers + (BINS + 6))
        flags = tl.load(headers + (BINS + 7))
        eligible = flags & 1
        bf16, grad = flags & 4, flags & 2
        cap = tl.max(tokens, 0)
        minimum_cap = tl.where(tl.max(topk, 0) == 6, 1024, 2048)
        if WORLD == 8 and E == 32:
            # This narrow MLP supports half-filled owner tiles without falling
            # back to recomputation. All ranks select from the same reports.
            narrow_mlp = (
                (tl.max(hidden, 0) == 3072) & (tl.max(width, 0) == 1024) & (tl.max(topk, 0) == 8)
            )
            minimum_cap = tl.where(narrow_mlp, 512, minimum_cap)
        if WORLD == 8 and E == 64:
            h, i = tl.max(hidden, 0), tl.max(width, 0)
            short_bf16 = tl.min(bf16, 0) != 0
            supported = (
                ((h == 4096) & (i == 1024))
                | ((h == 8192) & (i == 2048))
                | ((h == 2560) & (i == 640))
            )
            minimum_cap = tl.where(
                short_bf16 & supported & (tl.max(topk, 0) == 10), 512, minimum_cap
            )
        mismatch = _varies(experts) | _varies(hidden)
        fallback = (
            (tl.min(eligible, 0) == 0)
            | _varies(width)
            | _varies(topk)
            | (cap < minimum_cap)
            | (tl.sum(tokens.to(tl.int64) * topk, 0) + E * 256 >= 2147483648)
        )
        status = tl.where(bad, 2, tl.where(fallback, 1, 0))
        status = tl.where(_varies(flags & 128), 9, status)
        beta_or_clamp = tl.load(headers + (BINS + 8))
        linear_beta = tl.load(headers + (BINS + 9))
        recipe_mismatch = _varies(beta_or_clamp) | _varies(linear_beta)
        recipe_error = tl.where(tl.max(flags & 16, 0) != 0, 10, 16)
        status = tl.where(recipe_mismatch, recipe_error, status)
        status = tl.where(_varies(flags & 32), 8, status)
        # Training can stay fused under no_grad (e.g. checkpointing). Check the
        # residual policy before either a fused launch or fallback collectives.
        residual_mismatch = _varies(flags & 2048)
        status = tl.where((status <= 1) & residual_mismatch, 14, status)
        status = tl.where(_varies(flags & 16), 7, status)
        status = tl.where(_varies(flags & 4096), 15, status)
        status = tl.where(mismatch, 3, status)
        # A non-training rank participates in this same gather before falling back.
        # Check the mode first so every participant raises the same error.
        status = tl.where(_varies(grad), 5, status)
        status = tl.where(_varies(bf16), 4, status)
        grad_mode = flags & (256 | 512)
        status = tl.where(_varies(grad_mode), 13, status)
        status = tl.where(
            (tl.min(flags & 1024, 0) == 0)
            | ((tl.max(flags & 256, 0) != 0) & (tl.min(grad, 0) == 0)),
            12,
            status,
        )
        tl.store(report + WORLD, status)
        tl.store(report + WORLD + 1, cap)
        tl.store(report + WORLD + 2, tl.sum(tl.where(source == rank, dropped, 0), 0))
        tl.store(sizes + expert, total, expert < E)
        # Wgrad reduces along the token dimension in groups of 64. The remaining
        # padding has zero input and adds no contributions to either weight gradient.
        tl.store(sizes + E + expert, tl.cdiv(total, 64) * 64, expert < E)
        tl.store(offsets + expert, begin, expert < E)
        tl.store(offsets + E, tl.sum(padded, 0))


@triton.jit
def _peer(peers, rank):
    ptr = peers[0]
    for i in tl.static_range(1, len(peers)):
        ptr = tl.where(rank == i, peers[i], ptr)
    return ptr


@triton.jit
def _max_index(a, b):
    return tl.maximum(a, b)


@triton.jit
def _push(
    ids,
    probs,
    restore,
    prefix,
    bases,
    peers,
    n,
    is0,
    is1,
    ps0,
    ps1,
    rank,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    BINS: tl.constexpr,
    B: tl.constexpr,
    FANOUT: tl.constexpr = False,
):
    block = tl.program_id(0)
    lane = tl.arange(0, B)
    slot = block * B + lane
    exp = tl.load(ids + slot // TOPK * is0 + slot % TOPK * is1, slot < n, -1)
    # Sort only one CTA's slots. The prefix table preserves the order across CTAs.
    key = tl.sort(tl.where(exp >= 0, exp, BINS) * B + lane, descending=False)
    expert = key // B
    previous = tl.gather(expert, tl.maximum(lane - 1, 0), 0)
    first = tl.associative_scan(tl.where(expert != previous, lane, 0), 0, _max_index)
    valid = expert < E * len(peers)
    row = (
        tl.load(bases + expert, valid, 0)
        + tl.load(prefix + block * BINS + expert, valid, 0)
        + lane
        - first
    )
    source_slot = block * B + key % B
    if FANOUT:
        # Invert the expert sort once. Slots of one source token pointing to
        # the same owner share one activation and one output gradient.
        inverse = tl.sort((key % B) * B + lane, descending=False) % B
        owner = expert // E
        head = tl.full((B,), 1, tl.int1)
        successor = tl.full((B,), 2147483647, tl.int32)
    # Return y and dX in stable expert order. For complete rows reuse the
    # fanout sort. Top-6 and top-10 can span two blocks, so compare all source IDs.
    ordinal = tl.full((B,), 0, tl.int32)
    for k in tl.static_range(TOPK):
        other_slot = source_slot // TOPK * TOPK + k
        if FANOUT:
            other_lane = tl.gather(inverse, other_slot % B, 0)
            same = (other_slot // B == block) & (tl.gather(owner, other_lane, 0) == owner)
            other_row = tl.gather(row, other_lane, 0)
            head = head & (~same | (other_row >= row))
            successor = tl.minimum(
                successor, tl.where(same & (other_row > row), other_row, 2147483647)
            )
        if FANOUT and B % TOPK == 0:
            before = other_lane < lane
        else:
            other = tl.load(ids + source_slot // TOPK * is0 + k * is1, source_slot < n, -1)
            other = tl.where(other >= 0, other, BINS)
            before = (other < expert) | ((other == expert) & (other_slot < source_slot))
        ordinal += before.to(tl.int32)
    if FANOUT:
        # A chain only moves forward in packed-row order. The pull for a projected
        # prefix therefore also populates every duplicate row needed by the prefix.
        link = tl.where(successor == 2147483647, 0, successor + 1)
        link = tl.where(head, link, ~link)
    prob = tl.load(probs + source_slot // TOPK * ps0 + source_slot % TOPK * ps1, valid, 0)
    target = _peer(peers, expert // E) + 2 * row.to(tl.int64)
    # The caller zeros skipped slots. Keep their distinct indices to recover dP.
    tl.store(restore + source_slot, ordinal, source_slot < n)
    ordered_slot = source_slot // TOPK * TOPK + ordinal
    route = ((tl.full((1,), 0, tl.int64) + rank) << 32) | ordered_slot.to(tl.int64)
    tl.store(target, route, valid)
    if FANOUT:
        bits = prob.to(tl.uint32, bitcast=True).to(tl.uint64)
        payload = (link.to(tl.int64) << 32) | bits.to(tl.int64)
    else:
        payload = prob.to(tl.int32, bitcast=True).to(tl.int64)
    tl.store(target + 1, payload, valid)


@triton.jit
def _unpack(buf, offsets, sizes, route, prob, links, tiles, E: tl.constexpr, NE: tl.constexpr):
    tile = tl.program_id(0)
    row = tile * 256 + tl.arange(0, 256)
    index = tl.arange(0, NE)
    starts = tl.load(offsets + index, index < E, 2147483647)
    expert = tl.sum((starts <= tile * 256).to(tl.int32), 0) - 1
    valid = row < tl.load(offsets + expert) + tl.load(sizes + expert)
    tl.store(tiles + tile, expert)
    source = buf + 2 * row.to(tl.int64)
    tl.store(route + row, tl.load(source, valid, -1))
    payload = tl.load(source + 1, valid, 0)
    if links is not None:
        tl.store(links + row, (payload >> 32).to(tl.int32))
    bits = payload.to(tl.int32)
    tl.store(prob + row, bits.to(tl.float32, bitcast=True))


@triton.jit
def _push_grad(
    route,
    dp,
    peers,
    n,
    B: tl.constexpr,
    PARTS: tl.constexpr = 1,
    BLOCK_PARTS: tl.constexpr = 1,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    entry = tl.load(route + row, row < n, -1)
    valid = entry >= 0
    peer = _peer(peers, (entry >> 32).to(tl.int32))
    slot = (entry & 0xFFFFFFFF).to(tl.int32)
    if PARTS > 1:
        col = tl.arange(0, BLOCK_PARTS)
        partial = tl.load(
            dp + row[:, None].to(tl.int64) * PARTS + col[None, :],
            valid[:, None] & (col[None, :] < PARTS),
            0.0,
        )
        value = tl.sum(partial, 1)
    else:
        value = tl.load(dp + row, valid, 0)
    tl.store(peer + slot, value, valid)


class _Scratch:
    def __init__(self, group, device, count):
        # A rank that fails to allocate must still reach its peers before rendezvous.
        status = torch.empty(1, dtype=torch.int32, device=device)
        with _collective_allocation(group, status):
            self.storage = symm.empty(count, device=device, dtype=torch.int64)
        self.handle = symm.rendezvous(self.storage, group)
        self.peers = [
            self.handle.get_buffer(rank, self.storage.shape, self.storage.dtype)
            for rank in range(group.size())
        ]
        self.grad_peers = [p.view(torch.float32) for p in self.peers]
        self.done = torch.cuda.Event()


def _scratch(group, device, count):
    state = _workspace(group)
    scratch = getattr(state, "training_routes", None)
    if scratch is None or scratch.storage.numel() < count:
        if scratch is not None:
            scratch.done.synchronize()
        scratch = _Scratch(group, device, triton.next_power_of_2(count))
        if not hasattr(state, "training_routes"):
            finalize(group, _finish, state).atexit = False
        state.training_routes = scratch
    torch.cuda.current_stream(device).wait_event(scratch.done)
    return scratch


def _finish(state):
    state.training_routes.done.synchronize()


@dataclass
class TrainingRoute:
    """Rank-local metadata saved by the training graph."""

    group: dist.ProcessGroup
    cap: int
    tokens: int
    topk: int
    dropped: bool
    fuse_fc2_grads: bool = False
    clamp_value: float = 0.0


def stage_source(local, source, cap, topk, dropped):
    """Stage source rows and clear any result slots skipped by routing."""
    tokens, hidden = source.shape
    local[:tokens].copy_(source)
    slots = local[cap : cap + tokens * topk].view(tokens, topk, hidden)
    if dropped:
        slots.zero_()
    return slots


def _header_pages(state, group, device, count):
    # Each rank writes its own header. The next barrier retires all remote
    # reads of the previous page before it can be reused. Capacity is fixed
    # per group, including on fallback or mismatched expert counts.
    if not hasattr(state, "training_headers"):
        stride = triton.cdiv(count, 32) * 32
        scratch = _Scratch(group, device, stride)
        # Rejected calls can inspect a wider prefix than a peer wrote.
        # Initialize the unused tail once. Only admitted counts are consumed.
        scratch.storage.zero_()
        pages = tuple(p.view(torch.int32).view(2, stride) for p in scratch.peers)
        state.training_headers = scratch, tuple(zip(*pages))
        state.header_page = 0
    scratch, pages = state.training_headers
    return scratch, pages[state.header_page]


def _fp32_bits(value):
    return struct.unpack("i", struct.pack("f", value))[0]


_ROUTE_ERRORS = {
    2: "Expected expert IDs in range or -1",
    3: "Expert-parallel input width and expert count must match on every rank",
    4: "Expert-parallel input dtype must match on every rank",
    5: "Expert-parallel grad mode must match on every rank",
    9: "Expert-parallel training mode must match on every rank",
    16: "SwiGLU clamp must match on every rank",
    15: "NVTE_MOE_K3_FANOUT must match on every rank",
    7: "Expert-parallel activation must match on every rank",
    8: "Expert-parallel shared GEMM policy must match on every rank",
    10: "Expert-parallel SiTU parameters must match on every rank",
    12: "Invalid weight_grad_buffers: expected independent aligned contiguous BF16/FP32 "
    "destinations matching the expert weights with grad enabled. "
    "accumulate requires external buffers",
    13: "Expert-parallel external weight gradient and accumulation policy must match on every rank",
    14: "Expert-parallel shared residual policy must match on every rank",
}


def prepare(
    x,
    ids,
    probs,
    experts,
    width,
    aligned,
    group,
    *,
    fanout=True,
    mode=(True, True),
    active=True,
    training=False,
    activation=(False, 4.0, 25.0),
    shared=False,
    shared_residual=False,
    grad_mode=(False, False, True),
    situ=None,
    clamp_value=0.0
):
    """Agree on dimensions, then publish each (slot, probability) in owner-row order."""
    world = group.size()
    state = _workspace(group)
    report_bins = triton.next_power_of_2(world * _expert_capacity(world))
    tokens, k = ids.shape
    hidden = x.size(1)
    if situ is not None:
        activation = (situ, *activation[1:])
    k3 = (world, experts, hidden, width, k) == (8, 112, 3584, 3072, 16)
    k3_fanout = k3 and os.getenv("NVTE_MOE_K3_FANOUT", "1") == "1"
    limit = 112 if k3 else _MAX_LOCAL_EXPERTS
    slots = ids.numel()
    eligible = (
        active
        and k in (6, 8, 10, 16)
        and 256 <= width <= 16384
        and width % 128 == 0
        and hidden > 0
        and hidden % 256 == 0
        and 0 < experts <= limit
        and aligned
        and slots + experts * 256 < 2**31
    )
    # Compact the per-CTA histogram independently of the rank-uniform report.
    bins = triton.next_power_of_2(max(256, world * experts)) if eligible else 256
    if eligible:
        ids, probs = ids.resolve_neg(), probs.resolve_neg()
    kwargs = {"device": x.device, "dtype": torch.int32}
    blocks = max(1, triton.cdiv(slots, 256)) if eligible else 1
    hist = torch.empty((blocks, bins + 2), **kwargs)
    prefix = torch.empty((blocks, bins), **kwargs)
    rank = group.rank()
    if world <= 32:
        header_scratch, reports = _header_pages(state, group, x.device, report_bins + 10)
        header = reports[rank]
    else:
        header = torch.zeros(report_bins + 10, **kwargs)
    _count_blocks[(blocks,)](
        ids,
        hist,
        slots if eligible else 0,
        k,
        *ids.stride(),
        experts,
        world,
        bins,
        256,
    )
    scan_blocks = blocks if blocks <= 4096 else 1
    _scan_blocks[(bins + 2,)](
        hist,
        prefix,
        header,
        scan_blocks,
        experts,
        hidden,
        width,
        tokens,
        k,
        (
            int(mode[0]) * 4
            | int(mode[1]) * 2
            | int(activation[0]) * 16
            | int(shared) * 32
            | int(training) * 128
            | int(grad_mode[0]) * 256
            | int(grad_mode[1]) * 512
            | int(grad_mode[2]) * 1024
            | int(shared_residual) * 2048
            | int(k3_fanout) * 4096
            | int(eligible)
        ),
        bins,
        report_bins,
        triton.next_power_of_2(scan_blocks),
        _fp32_bits(activation[1] if activation[0] else clamp_value),
        _fp32_bits(activation[2]) if activation[0] else 0,
    )
    if blocks > scan_blocks:
        cumulative = torch.cumsum(hist, dim=0, dtype=torch.int32)
        torch.sub(cumulative[:, :bins], hist[:, :bins], out=prefix)
        header[:bins].copy_(cumulative[-1, :bins])
        header[report_bins : report_bins + 2].copy_(cumulative[-1, bins:])
    if world <= 32:
        header_scratch.handle.barrier(channel=0)
        state.header_page ^= 1
    else:
        reports = header.new_empty((world, header.numel()))
        dist.all_gather_into_tensor(reports.view(-1), header, group=group)
    # Read only the fixed-size summary. Bases and segment sizes stay on the device.
    e = min(experts, limit)
    bases = torch.empty(world * e, **kwargs)
    offsets = torch.empty(e + 1, **kwargs)
    sizes = torch.empty(2 * e, **kwargs)
    summary = torch.empty(world + 3, **kwargs)
    _bases[(world,)](
        reports,
        bases,
        offsets,
        sizes,
        summary,
        rank,
        e,
        triton.next_power_of_2(e),
        world,
        report_bins,
    )
    host = summary.cpu().tolist()
    status, cap, dropped = host[world:]
    if world <= 32 and status:
        # A rejected call has no payload rendezvous to protect peer reads
        # if the caller immediately destroys the group.
        header_scratch.handle.barrier(channel=1)
        torch.cuda.current_stream(x.device).synchronize()
    if status in _ROUTE_ERRORS:
        raise ValueError(_ROUTE_ERRORS[status])
    if status:
        return None
    rows = host[rank]
    # Reuse each remote source row across experts on the same owner. Wider
    # SwiGLU layers amortize the link table even when top-k is below EP.
    use_fanout = fanout and (
        width <= 512
        or (world == 8 and (hidden, width, k) == (2048, 768, 8) and cap >= 2048)
        or (width <= 1024 and hidden >= 3 * width and k >= world)
        or (world <= 32 and k in (8, 10) and width <= 2048 and hidden >= 3 * width)
        or (world, experts, hidden, width, k, cap) == (8, 48, 5120, 2304, 6, 1024)
        or k3_fanout
        or (not k3 and activation[0] and (hidden, width, k) == (3584, 3072, 16))
    )
    # Storage is shared across steps. The results saved for backward have independent lifetimes.
    with state.lock:
        scratch = _scratch(group, x.device, max(2 * max(host[:world]), (cap * k + 1) // 2))
        peers = state.buffers(group, ((1 + k) * cap, hidden), x)
        # Both workspace completion events are queued before this cross-rank barrier.
        # It protects the previous generation's local reads of routes and output slots.
        scratch.handle.barrier(channel=0)
        output_slots = stage_source(peers[rank], x, cap, k, bool(dropped))
        inverse = ids.new_empty(ids.shape, dtype=torch.long)
        if slots:
            _push[(blocks,)](
                ids,
                probs,
                inverse,
                prefix,
                bases,
                tuple(scratch.peers),
                slots,
                *ids.stride(),
                *probs.stride(),
                rank,
                experts,
                k,
                bins,
                256,
                use_fanout,
            )
        scratch.handle.barrier(channel=1)
        route = torch.empty(rows, dtype=torch.int64, device=x.device)
        packed_prob = torch.empty(rows, dtype=torch.float32, device=x.device)
        links = torch.empty(rows, **kwargs) if use_fanout else None
        tiles = torch.empty(rows // 256, **kwargs)
        if rows:
            _unpack[(rows // 256,)](
                scratch.peers[rank],
                offsets,
                sizes,
                route,
                packed_prob,
                links,
                tiles,
                experts,
                triton.next_power_of_2(experts),
            )
        scratch.done.record(torch.cuda.current_stream(x.device))
    fuse_fc2_grads = (
        not shared
        and world == 8
        and width == 512
        and k == 8
        and all(130 * 256 <= n <= 149 * 256 for n in host[:world])
    )
    plan = TrainingRoute(group, cap, tokens, k, bool(dropped), fuse_fc2_grads, clamp_value)
    return (
        plan,
        route,
        tiles,
        offsets,
        packed_prob,
        (peers, output_slots),
        sizes[e:],
        links,
        inverse,
    )


@triton.jit
def _selected_routes(
    prob,
    mask,
    ids,
    weights,
    tokens,
    E: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    expert = tl.arange(0, E)
    index = row[:, None] * E + expert[None, :]
    selected = tl.load(mask + index, row[:, None] < tokens, 0).to(tl.int32)
    # Keep the first K selected experts in ID order, including zero scores.
    slot = tl.cumsum(selected, axis=1) - 1
    valid = (selected != 0) & (slot < K) & (row[:, None] < tokens)
    value = tl.load(prob + index, valid, 0.0)
    tl.store(ids + row[:, None] * K + slot, expert[None, :], valid)
    tl.store(weights + row[:, None] * K + slot, value, valid)
    col = tl.arange(0, 16)
    missing = (
        (row[:, None] < tokens)
        & (col[None, :] < K)
        & (col[None, :] >= tl.sum(selected, axis=1)[:, None])
    )
    tl.store(ids + row[:, None] * K + col[None, :], -1, missing)
    tl.store(weights + row[:, None] * K + col[None, :], 0.0, missing)


@triton.jit
def _selected_grad(
    ids,
    dw,
    output,
    rows,
    row_stride,
    slot_stride,
    E: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
):
    index = tl.program_id(0) * B + tl.arange(0, B)
    expert = tl.load(ids + index, index < rows * K, -1)
    row = index // K
    value = tl.load(dw + row * row_stride + index % K * slot_stride, expert >= 0, 0.0)
    tl.store(output + row * E + expert, value, expert >= 0)


class _SelectedRoutes(torch.autograd.Function):
    """Compact a dense routing mask without selecting the experts again."""

    @staticmethod
    def forward(ctx, probs, mask, topk):
        """Emit compact IDs and differentiable route probabilities."""
        tokens, experts = probs.shape
        ctx.experts = experts
        ids = torch.empty((tokens, topk), dtype=torch.int32, device=probs.device)
        weights = probs.new_empty((tokens, topk))
        if tokens:
            with torch.cuda.device(probs.device):
                _selected_routes[(triton.cdiv(tokens, 4),)](
                    probs, mask, ids, weights, tokens, experts, topk, 4
                )
        ctx.save_for_backward(ids)
        ctx.mark_non_differentiable(ids)
        return ids, weights

    @staticmethod
    def backward(ctx, _dids, dweights):
        """Scatter each selected score gradient back to its unique column."""
        (ids,) = ctx.saved_tensors
        ids = ids.resolve_neg().contiguous()
        dweights = dweights.resolve_neg()
        tokens, topk = ids.shape
        grad = dweights.new_zeros((tokens, ctx.experts))
        if tokens:
            with torch.cuda.device(ids.device):
                _selected_grad[(triton.cdiv(ids.numel(), 256),)](
                    ids,
                    dweights,
                    grad,
                    tokens,
                    *dweights.stride(),
                    ctx.experts,
                    topk,
                    256,
                )
        return grad, None, None

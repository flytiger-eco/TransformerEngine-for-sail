# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Build stable expert-major training rows from source slots on the training EP group."""

from dataclasses import dataclass
from weakref import finalize

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import triton
import triton.language as tl

from ._mega_moe_peer import _workspace


_MAX_LOCAL_EXPERTS = 64


@triton.jit
def _count_blocks(
    ids, hist, slots, k, s0, s1, experts, WORLD: tl.constexpr, BINS: tl.constexpr, B: tl.constexpr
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
    B: tl.constexpr,
    BETA: tl.constexpr = 4.0,
    LINEAR_BETA: tl.constexpr = 25.0,
):
    expert = tl.program_id(0)
    index = tl.arange(0, B)
    count = tl.load(hist + index * (BINS + 2) + expert, index < blocks, 0)
    if expert < BINS:
        tl.store(prefix + index * BINS + expert, tl.cumsum(count) - count, index < blocks)
    tl.store(header + expert, tl.sum(count, 0))
    if expert == 0:
        tl.store(header + (BINS + 2), experts)
        tl.store(header + (BINS + 3), hidden)
        tl.store(header + (BINS + 4), width)
        tl.store(header + (BINS + 5), tokens)
        tl.store(header + (BINS + 6), k)
        tl.store(header + (BINS + 7), eligible)
        tl.store(header + (BINS + 8), tl.full((), BETA, tl.float32).to(tl.int32, bitcast=True))
        tl.store(header + (BINS + 9), tl.full((), LINEAR_BETA, tl.float32).to(tl.int32, bitcast=True))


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
    PEER_HEADERS: tl.constexpr = False,
    PAD: tl.constexpr = 256,
):
    owner = tl.program_id(0)
    expert = tl.arange(0, NE)
    source = tl.arange(0, WORLD)
    if PEER_HEADERS:
        headers = _peer(reports, source)
    else:
        headers = reports + source * (BINS + 10)
    count = tl.load(
        headers[:, None] + owner * E + expert[None, :],
        (expert[None, :] < E) & (owner * E + expert[None, :] < BINS),
        0,
    )
    total = tl.sum(count, 0)
    padded = tl.cdiv(total, PAD) * PAD
    begin = tl.cumsum(padded) - padded
    previous = tl.sum(tl.where(source[:, None] < rank, count, 0), 0)
    tl.store(bases + owner * E + expert, begin + previous, expert < E)
    tl.store(report + owner, tl.sum(padded, 0))
    if owner == rank:
        counts = headers
        bad = tl.max(tl.load(counts + BINS), 0) != 0
        dropped = tl.load(counts + (BINS + 1))
        experts = tl.load(counts + (BINS + 2))
        hidden = tl.load(counts + (BINS + 3))
        width = tl.load(counts + (BINS + 4))
        tokens = tl.load(counts + (BINS + 5))
        topk = tl.load(counts + (BINS + 6))
        flags = tl.load(counts + (BINS + 7))
        eligible = flags & 1
        bf16, grad = flags & 4, flags & 2
        cap = tl.max(tokens, 0)
        minimum_cap = tl.where(tl.max(topk, 0) == 6, 1024, 2048)
        if WORLD == 8 and E == 32:
            # This narrow MLP supports half-filled owner tiles without falling
            # back to recomputation. All ranks select from the same reports.
            narrow_mlp = ((tl.max(hidden, 0) == 3072) & (tl.max(width, 0) == 1024)
                          & (tl.max(topk, 0) == 8) & (tl.max(flags & 8, 0) != 0))
            minimum_cap = tl.where(narrow_mlp, 512, minimum_cap)
        if WORLD == 8 and E == 64:
            h, i = tl.max(hidden, 0), tl.max(width, 0)
            supported = ((h == 4096) & (i == 1024)) | ((h == 8192) & (i == 2048)) | (
                (h == 2560) & (i == 640)
            )
            fp8_short = (tl.min(flags & 8, 0) != 0) & supported & (tl.max(topk, 0) == 10)
            minimum_cap = tl.where(fp8_short, 512, minimum_cap)
        mismatch = (tl.min(experts, 0) != tl.max(experts, 0)) | (
            tl.min(hidden, 0) != tl.max(hidden, 0)
        )
        fallback = (
            (tl.min(eligible, 0) == 0)
            | (tl.min(width, 0) != tl.max(width, 0))
            | (tl.min(topk, 0) != tl.max(topk, 0))
            | (cap < minimum_cap)
            | (tl.sum(tokens.to(tl.int64) * topk, 0) + E * 256 >= 2147483648)
        )
        status = tl.where(bad, 2, tl.where(mismatch, 3, tl.where(fallback, 1, 0)))
        # Cached histogram capacity is common to the group. A larger expert
        # count requests one collective resize before any route payload is used.
        status = tl.where((tl.max(flags & 128, 0) != 0) & ~mismatch & ~bad, 11, status)
        beta = tl.load(counts + (BINS + 8)).to(tl.float32, bitcast=True)
        linear_beta = tl.load(counts + (BINS + 9)).to(tl.float32, bitcast=True)
        recipe_mismatch = (tl.min(beta, 0) != tl.max(beta, 0)) | (
            tl.min(linear_beta, 0) != tl.max(linear_beta, 0)
        )
        status = tl.where((tl.max(flags & 16, 0) != 0) & recipe_mismatch, 10, status)
        # The residual and overlapping shared paths can use different
        # gradient-return barriers even when every rank is eligible.
        shared_residual = flags & (2048 | 32768)
        residual_mismatch = tl.min(shared_residual, 0) != tl.max(shared_residual, 0)
        status = tl.where(residual_mismatch, 14, status)
        status = tl.where(tl.min(flags & 32, 0) != tl.max(flags & 32, 0), 8, status)
        status = tl.where(tl.min(flags & 16, 0) != tl.max(flags & 16, 0), 7, status)
        status = tl.where(mismatch, 3, status)
        status = tl.where(tl.min(flags & 8, 0) != tl.max(flags & 8, 0), 6, status)
        # A non-training rank participates in this same gather before falling back.
        # Check the mode first so every participant raises the same error.
        status = tl.where(tl.min(grad, 0) != tl.max(grad, 0), 5, status)
        status = tl.where(tl.min(bf16, 0) != tl.max(bf16, 0), 4, status)
        status = tl.where(tl.min(flags & 64, 0) == 0, 9, status)
        grad_mode = flags & (256 | 512 | 4096 | 8192)
        status = tl.where(tl.min(grad_mode, 0) != tl.max(grad_mode, 0), 13, status)
        status = tl.where((tl.min(flags & 1024, 0) == 0)
                          | ((tl.max(flags & 256, 0) != 0) & (tl.min(grad, 0) == 0)),
                          12, status)
        status = tl.where(tl.max(flags & 16384, 0) != 0, 15, status)
        tl.store(report + WORLD, status)
        tl.store(report + WORLD + 1, cap)
        tl.store(report + WORLD + 2, tl.sum(tl.where(source == rank, dropped, 0), 0))
        tl.store(report + WORLD + 3, tl.max(dropped, 0))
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
        for k in tl.static_range(TOPK):
            other_slot = source_slot // TOPK * TOPK + k
            other_lane = tl.gather(inverse, other_slot % B, 0)
            same = (other_slot // B == block) & (tl.gather(owner, other_lane, 0) == owner)
            other_row = tl.gather(row, other_lane, 0)
            head = head & (~same | (other_row >= row))
            successor = tl.minimum(
                successor, tl.where(same & (other_row > row), other_row, 2147483647)
            )
        # A chain only moves forward in packed-row order. The pull for a projected
        # prefix therefore also populates every duplicate row needed by the prefix.
        link = tl.where(successor == 2147483647, 0, successor + 1)
        link = tl.where(head, link, ~link)
    prob = tl.load(probs + source_slot // TOPK * ps0 + source_slot % TOPK * ps1, valid, 0)
    target = _peer(peers, expert // E) + 2 * row.to(tl.int64)
    route = ((tl.full((1,), 0, tl.int64) + rank) << 32) | source_slot.to(tl.int64)
    tl.store(target, route, valid)
    if FANOUT:
        bits = prob.to(tl.uint32, bitcast=True).to(tl.uint64)
        payload = (link.to(tl.int64) << 32) | bits.to(tl.int64)
    else:
        payload = prob.to(tl.int32, bitcast=True).to(tl.int64)
    tl.store(target + 1, payload, valid)


@triton.jit
def _unpack(buf, offsets, sizes, route, prob, links, tiles, E: tl.constexpr, NE: tl.constexpr,
            TILE: tl.constexpr = 256):
    tile = tl.program_id(0)
    row = tile * TILE + tl.arange(0, TILE)
    index = tl.arange(0, NE)
    starts = tl.load(offsets + index, index < E, 2147483647)
    expert = tl.sum((starts <= tile * TILE).to(tl.int32), 0) - 1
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
        partial = tl.load(dp + row[:, None].to(tl.int64) * PARTS + col[None, :],
                          valid[:, None] & (col[None, :] < PARTS), 0.0)
        value = tl.sum(partial, 1)
    else:
        value = tl.load(dp + row, valid, 0)
    tl.store(peer + slot, value, valid)


class _Scratch:
    def __init__(self, group, device, count):
        # A rank that fails to allocate must still reach its peers before rendezvous.
        failed = torch.zeros(1, dtype=torch.int32, device=device)
        error = None
        try:
            self.storage = symm.empty(count, device=device, dtype=torch.int64)
        except RuntimeError as exc:
            error = exc
            failed.fill_(2 if isinstance(exc, torch.OutOfMemoryError) else 1)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
        status = failed.item()
        if status:
            if error is not None:
                raise error
            if status == 2:
                raise torch.OutOfMemoryError("A peer could not allocate the MegaMoE route buffer")
            raise RuntimeError("A peer could not allocate the MegaMoE route buffer")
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


def _header_pages(state, group, x, count):
    # The next iteration may start immediately after the peer barrier. Alternate
    # pages so every rank has entered that iteration before a page is overwritten.
    # prepare() completes its local header reads before returning the summary.
    cache = getattr(state, "training_headers", None)
    if cache is None or cache[0] != count:
        stride = triton.cdiv(count, 32) * 32
        scratch = _Scratch(group, x.device, stride)
        views = [p.view(torch.int32) for p in scratch.peers]
        pages = [tuple(p[i * stride:i * stride + count] for p in views) for i in range(2)]
        cache = (count, scratch, pages)
        state.training_headers = cache
        state.training_header_page = 0
    state.training_header_page ^= 1
    return cache[1], cache[2][state.training_header_page]


def _finish(state):
    state.training_routes.done.synchronize()


@dataclass
class TrainingRoute:
    group: dist.ProcessGroup
    cap: int
    tokens: int
    topk: int
    dropped: bool
    any_dropped: bool
    needs_backward: bool = True
    replayed: bool = False


@triton.jit
def _stage_fp8(source, payload, scales, rows, row_stride, H: tl.constexpr, STRIDE: tl.constexpr,
               BLOCKS: tl.constexpr):
    """Quantize 128-feature groups into the source rank's symmetric input prefix."""
    block = tl.program_id(0) * BLOCKS + tl.arange(0, BLOCKS)
    row = (block // (H // 128)).to(tl.int64)
    group = block % (H // 128)
    col = group[:, None] * 128 + tl.arange(0, 128)[None, :]
    valid = row < rows
    x = tl.load(source + row[:, None] * row_stride + col, valid[:, None], 0.).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), 1), 1.e-4)
    q = (x * (448.0 / amax)[:, None]).to(tl.float8e4nv)
    tl.store(payload + row[:, None] * H + col, q, valid[:, None])
    tl.store(scales + row * STRIDE + group, amax * (1.0 / 448.0), valid)


def stage_source(local, source, cap, topk, dropped, *, fp8=False, staged=False):
    tokens, hidden = source.shape
    if staged:
        # The following peer barrier publishes payload and scales together.
        # Neither the dispatch nor the projection needs to poll remote flags.
        if tokens:
            data = local.view(torch.uint8).view(-1)
            offset = cap * hidden
            scales = data[offset:].view(torch.float32)
            stride = triton.cdiv(hidden // 128, 32) * 32
            _stage_fp8[(triton.cdiv(tokens * (hidden // 128), 32),)](
                source, data[:offset].view(torch.float8_e4m3fn), scales, tokens,
                source.stride(0), hidden, stride, 32, num_warps=8,
            )
    elif fp8:
        # The cooperative FP8 kernel publishes each source block after quantizing
        # it. Zero only its generation flags before the cross-rank rendezvous.
        stride = triton.cdiv(hidden // 128, 32) * 32
        offset = cap * hidden + cap * stride * 4
        local.view(torch.uint8).view(-1)[offset : offset + triton.cdiv(cap, 128) * 4].zero_()
    else:
        local[:tokens].copy_(source)
    slots = local[cap : cap + tokens * topk].view(tokens, topk, hidden)
    if dropped:
        slots.zero_()
    return slots


def _gather_headers(header, group):
    reports = header.new_empty((group.size(), header.numel()))
    dist.all_gather_into_tensor(reports.view(-1), header, group=group)
    return reports


@triton.jit
def _refresh_prob(route, tables, output, n, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    entry = tl.load(route + row, row < n, -1)
    source = _peer(tables, (entry >> 32).to(tl.int32))
    slot = (entry & 0xFFFFFFFF).to(tl.int32)
    tl.store(output + row, tl.load(source + slot, entry >= 0, 0.0), row < n)


def _ep8_shape(hidden, width, experts, topk):
    """Local expert count and geometry for fully staged deterministic FP8."""
    return (hidden, width, experts, topk) in (
        (2048, 512, 32, 8),
        (2048, 768, 16, 8),
        (3072, 1024, 32, 8),
        (4096, 1024, 64, 10),
        (2560, 640, 64, 10),
        (8192, 2048, 64, 10),
        (3584, 3072, 112, 16),
    )


def _ep32_shape(hidden, width, experts, topk):
    """Staged owner projections with enough reuse for a split peer transfer."""
    return (hidden, width, experts, topk) in (
        (2560, 640, 16, 10),
        (3072, 1024, 8, 8),
        (4096, 1024, 16, 10),
        (8192, 2048, 16, 10),
    )


class CheckpointRoutes:
    """Route metadata for one deterministic, reentrant, single-microbatch step.

    Use one object per EP group. Pair one no-grad forward with one recomputation
    for each layer. Call verify on every rank before using gradients or updating
    parameters. A mismatch invalidates the entire step.
    """

    def __init__(self, group, weight_cache_bytes=0):
        self.group = group
        self._weights = {}
        self._limit = weight_cache_bytes
        self._used = 0
        self._stale = False
        self._saved = {}
        self._changed = []

    def prepare_weights(self, w1, w2):
        """Retain a whole layer or leave both projections on the ordinary path."""
        if not self._limit:
            return None
        # Each orientation stores E4M3 bytes plus FP32 scales padded to 64 entries.
        size = 0
        for family in (w1, w2):
            n = family[0].numel()
            size += 2 * len(family) * (n + ((n // (128 * 128) + 63) // 64) * 256)
        key = id(w1[0])
        if self._used + size > self._limit or key in self._weights:
            return None
        if any(w.is_inference() for w in (*w1, *w2)):
            return None
        from ._mega_moe_fp8 import _PreparedWeights

        prepared = _PreparedWeights.from_checkpoint(w1, w2)
        self._weights[key] = (size, prepared)
        self._used += size
        return prepared

    def take_weights(self, w1, w2):
        entry = self._weights.pop(id(w1[0]), None)
        if entry is None:
            return None
        size, prepared = entry
        self._used -= size
        if prepared.matches(w1, w2):
            return prepared
        # Rebuild from the current weights so all peers can finish. Reject
        # the step collectively at verify(), even for a single stale rank.
        self._stale = True
        return None

    def verify(self):
        # Even a rank with a missing local pair must join the final check.
        changed = (torch.stack(self._changed).sum() if self._changed
                   else torch.zeros((), dtype=torch.long, device="cuda"))
        if self._saved or self._weights or self._stale or not self._changed:
            changed.fill_(1)
        self._weights.clear()
        self._used = 0
        self._stale = False
        self._saved.clear()
        self._changed.clear()
        dist.all_reduce(changed, group=self.group)
        if changed.item():
            raise RuntimeError(
                "Checkpoint routes changed or weights became stale. "
                "Discard gradients and rerun without replay"
            )

    def save(self, key, ids, prepared):
        plan, route, tiles, offsets, _, _, live, links = prepared
        if key in self._saved or plan.any_dropped or plan.group is not self.group:
            raise ValueError("Expected unique layers without token dropping on one EP group")
        self._saved[key] = (ids.clone(), plan, route, tiles, offsets, live, links)

    def can_restore(self, key, ids, probs):
        entry = self._saved.get(key)
        return (entry is not None and ids.shape == entry[0].shape
                and ids.device == entry[0].device and probs.dtype == torch.float32)

    def restore(self, key, x, ids, probs):
        old, plan, route, tiles, offsets, live, links = self._saved.pop(key)
        group, cap = plan.group, plan.cap
        self._changed.append(torch.count_nonzero(ids != old))
        state = _workspace(group)
        stream = torch.cuda.current_stream(x.device)
        stream.wait_event(state.training_routes.done)
        stream.wait_event(state.done)
        hidden = x.size(1)
        peers = state.buffers(group, (cap * (1 + plan.topk), hidden), x)
        # Only the local source region is rewritten. All remote reads of the
        # previous source completed before its FC2/dX return barrier. The
        # publication barrier below still precedes reuse of any output slots.
        slots = stage_source(peers[group.rank()], x, cap, plan.topk, False, fp8=True, staged=True)
        # Publish new FP32 scores after the staged E4M3 rows and scales.
        # Output starts at byte 2 * cap * hidden, leaving space for all scores.
        stride = triton.cdiv(hidden // 128, 32) * 32
        start = cap * (hidden // 4 + stride)
        stop = start + cap * plan.topk
        tables = tuple(b.view(torch.float32).view(-1)[start:stop] for b in peers)
        tables[group.rank()][:probs.numel()].copy_(probs.reshape(-1))
        state.handle.barrier(channel=1)
        scores = probs.new_empty(route.shape)
        if route.numel():
            _refresh_prob[(triton.cdiv(route.numel(), 256),)](route, tables, scores, route.numel(), 256)
        plan.needs_backward = True
        plan.replayed = True
        return plan, route, tiles, offsets, scores, (peers, slots), live, links


def prepare(x, ids, probs, experts, width, aligned, group, *, fp8=False, fanout=True,
            checkpoint=None, key=None,
            mode=(True, True, True), active=True, activation=(False, 4.0, 25.0), shared=False,
            shared_residual=False, independent=False, grad_mode=(False, False, True, False), on_summary=None):
    """Agree on dimensions, then publish each (slot, probability) in owner-row order."""
    replay = checkpoint is not None and mode[1]
    # Reuse the admission header before consuming a saved plan. A local
    # exception here would leave peers waiting at the publication barrier.
    invalid_checkpoint = checkpoint is not None and (
        not fp8 or not fanout or not aligned or not active or not all((mode[0], mode[2]))
        or group is not checkpoint.group or shared or shared_residual
        or (activation[0] and activation != (True, 4.0, 25.0))
        or not 0 < x.size(0) <= 8192 or not grad_mode[2]
        or group.size() != 8 or not _ep8_shape(x.size(1), width, experts, ids.size(1))
        or grad_mode[0] != mode[1] or grad_mode[3] != mode[1] or grad_mode[1]
        or (not checkpoint.can_restore(key, ids, probs) if replay else key in checkpoint._saved)
    )
    if invalid_checkpoint:
        on_summary = None
    world = group.size()
    state = _workspace(group)
    bins = getattr(state, "training_histogram_bins", triton.next_power_of_2(world * 8))
    # EP8 can own 112 of 896 experts. Keep histogram sizing common to all
    # ranks before the collective checks the requested precision.
    limit = 128 if world == 8 else _MAX_LOCAL_EXPERTS
    resize = active and 0 < experts <= limit and world * experts > bins
    tokens, k = ids.shape
    hidden = x.size(1)
    slots = ids.numel()
    eligible = (
        active and not resize and k in (6, 8, 10, 16)
        and 256 <= width <= 16384
        and width % 128 == 0
        and hidden > 0
        and hidden % 256 == 0
        and 0 < experts <= limit
        and aligned
        and slots + experts * 256 < 2**31
        and ((hidden % 512 == 0 and width >= 512) if fp8
             else (world in (8, 16) and k in (6, 8) and experts <= 48 and width % 256 == 0))
    )
    kwargs = dict(device=x.device, dtype=torch.int32)
    # Replays need only the common header, never a fresh token histogram.
    count_slots = slots if eligible and not replay else 0
    blocks = max(1, triton.cdiv(count_slots, 256))
    hist = torch.empty((blocks, bins + 2), **kwargs)
    prefix = torch.empty((blocks, bins), **kwargs)
    peer_headers = world in (8, 32)
    if peer_headers:
        header_scratch, pages = _header_pages(state, group, x, bins + 10)
        header = pages[group.rank()]
    else:
        header = torch.empty(bins + 10, **kwargs)
    _count_blocks[(blocks,)](
        ids,
        hist,
        count_slots,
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
        (int(mode[0]) * 4 | int(mode[1]) * 2 | int(fp8) * 8 |
         int(activation[0]) * 16 | int(shared) * 32 | int(mode[2]) * 64 |
         int(resize) * 128 | int(grad_mode[0]) * 256 | int(grad_mode[1]) * 512 |
         int(grad_mode[2]) * 1024 | int(shared_residual) * 2048 |
         int(grad_mode[3]) * 4096 | int(checkpoint is not None) * 8192 |
         int(invalid_checkpoint) * 16384 | int(independent) * 32768 | int(eligible)),
        bins,
        triton.next_power_of_2(scan_blocks),
        activation[1], activation[2],
    )
    if blocks > scan_blocks:
        cumulative = torch.cumsum(hist, dim=0, dtype=torch.int32)
        torch.sub(cumulative[:, :bins], hist[:, :bins], out=prefix)
        header[: bins + 2].copy_(cumulative[-1])
    # Every rank uses the same header transport, even when admission fails.
    # For staged EP32 projections, publish duplicate links just as on EP8.
    staged_ep32 = world == 32 and fp8 and not shared and _ep32_shape(hidden, width, experts, k)
    joined = staged_ep32 or (world == 8 and fp8 and _ep8_shape(hidden, width, experts, k))
    if joined:
        # Order local reads of both workspaces before publishing the header.
        # All peers then reach this barrier before any payload can be reused.
        previous = getattr(state, "training_routes", None)
        stream = torch.cuda.current_stream(x.device)
        if previous is not None:
            stream.wait_event(previous.done)
        if state.done is not None:
            stream.wait_event(state.done)
    if peer_headers:
        header_scratch.handle.barrier(channel=0)
        reports = pages
    else:
        reports = _gather_headers(header, group)
    rank = group.rank()
    # Read only the fixed-size summary. Bases and segment sizes stay on the device.
    e = min(experts, limit)
    bases = torch.empty(world * e, **kwargs)
    offsets = torch.empty(e + 1, **kwargs)
    sizes = torch.empty(2 * e, **kwargs)
    summary = torch.empty(world + 4, **kwargs)
    _bases[(world,)](
        reports, bases, offsets, sizes, summary, rank, e, triton.next_power_of_2(e), world, bins,
        PEER_HEADERS=peer_headers, PAD=128 if fp8 and not shared else 256,
    )
    if on_summary is None and not joined:
        host = summary.cpu().tolist()
    else:
        # The routing lock serializes use of this pinned page. Queue FC2 after
        # the copy but wait only for the summary, so host-side route setup can
        # overlap weight conversion. A histogram resize retries without it.
        if not hasattr(state, "training_summary"):
            state.training_summary = torch.empty_like(summary, device="cpu", pin_memory=True)
            state.summary_ready = torch.cuda.Event()
        state.training_summary.copy_(summary, non_blocking=True)
        state.summary_ready.record()
        try:
            if on_summary is not None:
                on_summary()
        finally:
            state.summary_ready.synchronize()
        host = state.training_summary.tolist()
    status, cap, dropped, any_dropped = host[world:]
    if peer_headers and status:
        # Rejected calls have no payload rendezvous. Finish every peer's
        # header read before a rank may discard or resize the subgroup.
        header_scratch.handle.barrier(channel=1)
        torch.cuda.current_stream(x.device).synchronize()
    if status == 11:
        state.training_histogram_bins = triton.next_power_of_2(world * experts)
        return prepare(x, ids, probs, experts, width, aligned, group, fp8=fp8, fanout=fanout,
                       mode=mode, active=active, activation=activation, shared=shared,
                       shared_residual=shared_residual, independent=independent,
                       grad_mode=grad_mode, checkpoint=checkpoint, key=key)
    if status == 4:
        raise ValueError("Expert-parallel input dtype must match on every rank")
    if status == 5:
        raise ValueError("Expert-parallel grad mode must match on every rank")
    if status == 2:
        raise ValueError("Expected expert IDs in range or -1")
    if status == 3:
        raise ValueError("Expert-parallel input width and expert count must match on every rank")
    errors = {
        6: "Expert-parallel FP8 compute policy must match on every rank",
        7: "Expert-parallel activation must match on every rank",
        8: "Expert-parallel shared GEMM policy must match on every rank",
        9: "Prequantized FP8 weights are stale or do not match expert parameters; "
           "quantize again after updating or replacing weights on any rank",
        10: "Expert-parallel SiTU parameters must match on every rank",
        12: "Invalid weight_grad_buffers: expected independent aligned contiguous BF16/FP32 "
            "destinations matching the expert weights, with grad enabled; "
            "accumulate requires external buffers",
        13: ("Expert-parallel external weight gradient and accumulation policy must match on every rank"
             " (including rounding and checkpoint route reuse)"),
        14: "Expert-parallel shared residual policy must match on every rank",
        15: ("Replay requires deterministic EP8 FP8 with fresh rounded DW buffers "
             "and a matching no-grad forward on every rank"),
    }
    if status in errors:
        raise ValueError(errors[status])
    if status:
        return None
    if replay:
        return checkpoint.restore(key, x, ids, probs)
    rows = host[rank]
    # Multiple slots of a token may share an owner. Publish the
    # chain once and reuse it when fetching both FP8 activations and dY.
    use_fanout = fanout and ((world == 8 or staged_ep32) if fp8 else width <= 512)
    # Storage is shared across steps. The results saved for backward have independent lifetimes.
    with state.lock:
        scratch = _scratch(group, x.device, max(2 * max(host[:world]), (cap * k + 1) // 2))
        peers = state.buffers(group, ((1 + k) * cap, hidden), x)
        # Both workspace completion events are queued before this cross-rank barrier.
        # It protects the previous generation's local reads of routes and output slots.
        if not joined:
            scratch.handle.barrier(channel=0)
        output_slots = stage_source(
            peers[rank], x, cap, k, bool(dropped), fp8=fp8, staged=fp8 and not shared,
        )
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
        tile = 128 if fp8 else 256
        tiles = torch.empty(rows // tile, **kwargs)
        if rows:
            _unpack[(rows // tile,)](
                scratch.peers[rank],
                offsets,
                sizes,
                route,
                packed_prob,
                links,
                tiles,
                experts,
                triton.next_power_of_2(experts),
                tile,
            )
        scratch.done.record(torch.cuda.current_stream(x.device))
    plan = TrainingRoute(group, cap, tokens, k, bool(dropped), bool(any_dropped), mode[1])
    result = plan, route, tiles, offsets, packed_prob, (peers, output_slots), sizes[e:], links
    if checkpoint is not None:
        checkpoint.save(key, ids, result)
    return result


def return_grad(dp, route, plan):
    """Write the owner gradient to its unique source slot, leaving skipped slots at zero."""
    state = _workspace(plan.group)
    with state.lock:
        scratch = _scratch(plan.group, dp.device, (plan.cap * plan.topk + 1) // 2)
        rank = plan.group.rank()
        values = scratch.grad_peers[rank][: plan.tokens * plan.topk].view(plan.tokens, plan.topk)
        scratch.handle.barrier(channel=0)
        if plan.any_dropped:
            if plan.dropped:
                values.zero_()
            scratch.handle.barrier(channel=1)
        if route.numel():
            _push_grad[(triton.cdiv(route.numel(), 256),)](
                route, dp, tuple(scratch.grad_peers), route.numel(), 256
            )
        scratch.handle.barrier(channel=2)
        result = values.clone()
        scratch.done.record(torch.cuda.current_stream(dp.device))
    return result


@triton.jit
def _selected_routes(prob, mask, ids, weights, tokens, E: tl.constexpr, K: tl.constexpr,
                     ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    expert = tl.arange(0, E)
    index = row[:, None] * E + expert[None, :]
    selected = tl.load(mask + index, row[:, None] < tokens, 0).to(tl.int32)
    # Keep the first K selected experts in ID order, including zero scores.
    slot = tl.cumsum(selected, axis=1) - 1
    valid = (selected != 0) & (slot < K) & (row[:, None] < tokens)
    value = tl.load(prob + index, valid, 0.)
    tl.store(ids + row[:, None] * K + slot, expert[None, :], valid)
    tl.store(weights + row[:, None] * K + slot, value, valid)
    col = tl.arange(0, 16)
    missing = ((row[:, None] < tokens) & (col[None, :] < K)
               & (col[None, :] >= tl.sum(selected, axis=1)[:, None]))
    tl.store(ids + row[:, None] * K + col[None, :], -1, missing)
    tl.store(weights + row[:, None] * K + col[None, :], 0., missing)


@triton.jit
def _selected_grad(ids, dw, output, rows, row_stride, slot_stride,
                   E: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    index = tl.program_id(0) * B + tl.arange(0, B)
    expert = tl.load(ids + index, index < rows * K, -1)
    row = index // K
    value = tl.load(dw + row * row_stride + index % K * slot_stride, expert >= 0, 0.)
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
        ids, = ctx.saved_tensors
        ids = ids.resolve_neg().contiguous()
        dweights = dweights.resolve_neg()
        tokens, topk = ids.shape
        grad = dweights.new_zeros((tokens, ctx.experts))
        if tokens:
            with torch.cuda.device(ids.device):
                _selected_grad[(triton.cdiv(ids.numel(), 256),)](
                    ids, dweights, grad, tokens, *dweights.stride(), ctx.experts, topk, 256
                )
        return grad, None, None

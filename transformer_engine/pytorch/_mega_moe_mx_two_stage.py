# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Two-stage MXFP8 dispatch and combine for V900 EP8 training."""

import os

import torch
import transformer_engine_torch as tex

from ._mega_moe_mx import _weights
from ._mega_moe_mx_rtc import launch
from ._mega_moe_peer import _workspace
from ._mega_moe_train import _activation_grad, _save_activation
from ._mega_moe_train_route import MX_COMPACT_TOKENS, return_grad


_HIDDEN = 5120
_WIDTH = 2304
_BATCH = 2048


def _row(q):
    return q._rowwise_data, q._rowwise_scale_inv


def _column(tensor, scales=None, *, tiles=0, offsets=0, parallel=False, one_tile=False):
    """Pack columns in K-major order, decoding the dispatched MXFP8 dY if needed."""
    m, n = tensor.shape
    values = tensor.new_empty((n, m), dtype=torch.uint8)
    sf = tensor.new_empty((n, m // 32), dtype=torch.uint8)
    kernel = "mx_pack_col" if scales is None else "mx_pack_dy_col"
    if (
        scales is not None
        and isinstance(tiles, torch.Tensor)
        and isinstance(offsets, torch.Tensor)
        and n == _HIDDEN
        and tensor.data_ptr() % 4 == 0
        and os.getenv("NVTE_V900_MOE_WARP_COL") == "1"
    ):
        kernel = "mx_pack_dy_warp"
    # A persistent grid works well alongside dispatch. During the fused
    # SwiGLU gradient, use short-lived CTAs so dY and dZ can share the SMs
    # without a long tail of striding warps. The X repack stays unchanged.
    parallel = parallel and kernel == "mx_pack_dy_warp"
    grid = 282 if parallel else 141
    if parallel and one_tile:
        grid = (m // 32) * (n // 32) // 8  # 8 warps per CTA
    launch(
        kernel,
        grid=grid,
        cooperative=not parallel,
        input=tensor,
        tiles=tiles,
        offsets=offsets,
        data=values,
        sa=sf,
        sb=0 if scales is None else scales,
        rows=m,
        k=n,
    )
    if isinstance(tiles, torch.Tensor):
        return values.flatten(), sf.flatten()
    return values, sf


def _pull_links(plan, route):
    """Build a destination-local copy list once and reuse it for X and dY."""
    slots = route.new_full((8 * plan.cap * 6,), -1, dtype=torch.int32)
    links = torch.empty_like(route, dtype=torch.int32)
    launch(
        "mx_pull_slots",
        route=route,
        data=links,
        out=slots,
        rows=route.numel(),
        cap=plan.cap,
        grid=route.numel() // 256,
        cooperative=False,
    )
    launch(
        "mx_pull_links",
        input=slots,
        out=links,
        cap=plan.cap,
        rows=route.numel(),
        grid=(8 * plan.cap + 255) // 256,
        cooperative=False,
    )
    return links


def _first(plan, route, packed, peers, weight, *, backward=False, tiles=None, links=None):
    """Dispatch X or dY, then overlap the tail with FC1 or dH."""
    m, h = route.numel(), _HIDDEN
    n = _WIDTH if backward else 2 * _WIDTH
    b, sb = weight
    out = packed.new_empty((m, n))
    a = packed.new_empty((m, h), dtype=torch.uint8)
    sa = a.new_empty((m, h // 32))
    # Only prefetch complete 256-row panels. Two extra warps per CTA
    # publish the remaining 2048-row batches to the TMA producer.
    batch = _BATCH
    prefix = (m // 256 * 3 // 4) * 256
    if tiles is not None and plan.cap == 8192 and os.getenv("NVTE_V900_MOE_PREFETCH") == "1":
        # FC1 has twice as many output channels as dH and can hide more transfer.
        prefix = (m // 256 * (3 if backward else 1) // 8) * 256
        batch = 4096
    if (
        tiles is not None
        and plan.cap in (16384, 24576, 32768)
        and os.getenv("NVTE_V900_MOE_PREFETCH") == "1"
    ):
        prefix = (m // 256 * (4 if backward else 2) // 8) * 256
        batch = 8192
        # Fewer unique reads let the first FC1 panels overlap more of the pull.
        # Keep dH's larger prefix. Its N is half as large.
        if (
            not backward
            and plan.cap == 16384
            and links is not None
            and plan.sf_suffix == "_160"
            and os.getenv("NVTE_V900_MOE_SHORT_PREFETCH", "1") == "1"
        ):
            prefix = m // (16 * 256) * 256
    suffix = plan.sf_suffix + ("_unique" if links is not None else "")
    params = dict(
        peers=peers,
        route=route,
        input=links if links is not None else (0 if backward or tiles is not None else packed),
        tiles=0 if tiles is None else tiles,
        data=a,
        sa=sa,
        sb=sb,
        out=out,
        rows=m,
        cap=plan.cap,
        prefix=prefix,
        batch=batch,
        rank=plan.group.rank(),
    )
    if prefix:
        launch(("mx_prep_dy" if backward or tiles is not None else "mx_prep_x") + suffix, **params)
    ready = route.new_zeros(((m - prefix + batch - 1) // batch,), dtype=torch.int32)
    launch(
        (
            "nvte_mega_moe_dgrad_pull"
            if backward
            else ("nvte_mega_moe_fwd_pull_mx" if tiles is not None else "nvte_mega_moe_fwd_pull")
        )
        + suffix,
        **params,
        ready=ready,
        maps=[(a, m, h, 256), (b, b.numel() // h, h, 128)],
        threads=352,
    )
    return (out, (a, sa)) if backward or tiles is not None else out


def _fused_activation(z, prob, tiles, offsets):
    """Form both MXFP8 orientations from the same BF16-rounded SwiGLU output."""
    m = z.size(0)
    row = z.new_empty((m * _WIDTH,), dtype=torch.uint8)
    col = torch.empty_like(row)
    sr = row.new_empty((row.numel() // 32,))
    sc = torch.empty_like(sr)
    launch(
        "mx_swiglu_quantize",
        input=z,
        route=prob,
        data=row,
        out=col,
        sa=sr,
        sb=sc,
        tiles=tiles,
        offsets=offsets,
        grid=(m // 32) * (_WIDTH // 128),
        threads=128,
        cooperative=False,
    )
    return row, col, sr, sc


def _fused_grad(dh, z, prob, tiles, offsets):
    """Preserve the original FP32 probability reduction and skip the BF16 dZ workspace."""
    m = z.size(0)
    dp = torch.empty_like(prob)
    partial = prob.new_empty((m, 128))
    row = z.new_empty((m * 2 * _WIDTH,), dtype=torch.uint8)
    col = torch.empty_like(row)
    sr = row.new_empty((row.numel() // 32,))
    sc = torch.empty_like(sr)
    launch(
        "mx_swiglu_grad_quantize",
        input=z,
        route=prob,
        ready=dh,
        prefix=partial,
        data=row,
        out=col,
        sa=sr,
        sb=sc,
        tiles=tiles,
        offsets=offsets,
        grid=(m // 32) * 8,
        threads=128,
        cooperative=False,
    )
    launch("mx_reduce_prob", input=partial, out=dp, grid=m // 4, threads=128, cooperative=False)
    return row, col, sr, sc, dp


def _scatter(plan, route, peers, operand, weight, *, backward=False, tiles=None):
    """Project a rowwise MXFP8 operand into peer slots. Barrier before combine."""
    a, sa = operand
    b, sb = weight
    m = route.numel()
    k = 2 * _WIDTH if backward else _WIDTH
    destinations = torch.empty_like(route)
    launch(
        "mx_pointer",
        peers=peers,
        route=route,
        cap=plan.cap,
        rank=plan.group.rank(),
        out=destinations,
        rows=m,
        grid=128,
        threads=128,
    )
    name = "nvte_mega_moe_dgrad_scatter" if backward else "nvte_mega_moe_fwd_scatter"
    if (
        not backward
        and tiles is not None
        and plan.cap == 16384
        and b.numel() == 6 * _WIDTH * _HIDDEN
        and os.getenv("NVTE_V900_MOE_FC2_STRIPED", "1") == "1"
    ):
        name += "_striped"
    launch(
        name,
        rank=plan.group.rank(),
        sa=sa,
        sb=sb,
        out=destinations,
        tiles=0 if tiles is None else tiles,
        rows=m,
        threads=288,
        maps=[(a, m, k, 256), (b, b.numel() // k, k, 128)],
    )


def _second(plan, route, x, peers, weight, *, backward=False):
    operand = _row(_weights([x], False)[0])
    _scatter(plan, route, peers, operand, weight, backward=backward)


def _stage_dy(state, plan, dy):
    h = dy.size(1)
    peers = state.buffers(plan.group, ((1 + plan.topk) * plan.cap, h), dy)
    local = peers[plan.group.rank()]
    slots = local[plan.cap :].view(plan.cap, plan.topk, h)
    state.handle.barrier(channel=0)
    # The value bytes and padded scale rows fit in the BF16 input region.
    dy = dy.contiguous()
    if dy.data_ptr() % 16:
        dy = dy.clone()
    launch("mx_source_dy" + plan.sf_suffix, input=dy, data=local, cap=plan.cap, grid=128)
    if plan.dropped:
        slots.zero_()
    state.handle.barrier(channel=1)
    return peers, slots


def _wgrad(name, activation, grad, w):
    """The 720 FC1 and 360 FC2 tiles fit exactly six and three waves of 120 CTAs."""
    a, sa = grad
    b, sb = activation
    m, k = a.shape
    out = torch.empty_like(w)
    launch(
        name,
        sa=sa,
        sb=sb,
        out=out,
        k=k,
        grid=120,
        threads=288,
        maps=[(a, m, k, 256), (b, b.size(0), k, 128)],
    )
    return out


class MXTwoStage(torch.autograd.Function):
    """Specialized for 4096 BF16 source tokens, Top-6, one expert per rank."""

    @staticmethod
    def forward(ctx, x, probs, peer, clamp, w1, w2):
        plan, route, _, _, prob, (peers, slots), _, _ = peer
        packed = x.new_empty((route.numel(), _HIDDEN))
        qw1, qw2 = _weights((w1, w2), False)
        z = _first(plan, route, packed, peers, _row(qw1))
        y = x.new_empty((route.numel(), _WIDTH))
        _save_activation(z, prob, None, y, clamp_value=clamp)
        _second(plan, route, y, peers, _row(qw2))
        _workspace(plan.group).handle.barrier(channel=2)
        ctx.plan, ctx.clamp = plan, clamp
        ctx.save_for_backward(packed, z, y, prob, route, w1, w2)
        return tex.mega_moe_combine(slots)

    @staticmethod
    def backward(ctx, dy):
        x, z, y, prob, route, w1, w2 = ctx.saved_tensors
        plan = ctx.plan
        state = _workspace(plan.group)
        with state.lock:
            peers, slots = _stage_dy(state, plan, dy)
            if not hasattr(state, "mx_aux"):
                state.mx_aux = torch.cuda.Stream(device=x.device)
            aux, cur = state.mx_aux, torch.cuda.current_stream(x.device)
            # Pack the two wgrad inputs alongside dH and dX. Generate
            # K-major weights directly from their saved BF16 masters.
            aux.wait_stream(cur)
            with torch.cuda.stream(aux):
                yq = _column(y)
                xq = _column(x)
                for tensor in (y, x):
                    tensor.record_stream(aux)
            dh, routed = _first(plan, route, x, peers, _column(w2), backward=True)
            dz, dp = torch.empty_like(z), torch.empty_like(prob)
            _activation_grad[(dh.size(0),)](
                dh, z, prob, None, dz, dp, _WIDTH, 4096, LIMIT=ctx.clamp
            )
            _second(plan, route, dz, peers, _column(w1), backward=True)
            cur.wait_stream(aux)
            aux.wait_stream(cur)
            with torch.cuda.stream(aux):
                state.handle.barrier(channel=2)
                dp_out = return_grad(dp, route, plan)
                dp_out.record_stream(cur)
            # Pack both gradients while the auxiliary stream returns dP.
            # The two long reductions can then issue back to back.
            dzq = _column(dz)
            dyq = _column(*routed)
            dw1 = _wgrad("mx_dw1", xq, dzq, w1)
            dw2 = _wgrad("mx_dw2", yq, dyq, w2)
            # Keep the auxiliary allocations alive through the last NT
            # GEMM and wait for peer writes before reducing the slots.
            aux.wait_stream(cur)
            cur.wait_stream(aux)
            dx = tex.mega_moe_combine(slots)
            state.done.record(cur)
        return dx, dp_out, None, None, dw1, dw2


def _source_weights(weights, cache, slot):
    """Reuse only within the caller's accumulation window on the original stream."""
    if cache is None:
        return tex._v900_mxfp8_multi_quantize(weights)
    # The optimizer can write via other views without bumping the version.
    # Step invalidation is mandatory even with these extra guards.
    stream = torch.cuda.current_stream(weights[0].device).cuda_stream
    key = (stream, tuple((id(w), w.data_ptr(), w.shape, w._version) for w in weights))
    hit = cache.get(slot)
    if hit is None or hit[0] != key:
        hit = (key, tex._v900_mxfp8_multi_quantize(weights))
        cache[slot] = hit
    return hit[1]


class MXSourceTrain(torch.autograd.Function):
    """Two-stage EP8. Pull E4M3 + E8M0 X/dY, write BF16 FC2/dX to peer slots."""

    @staticmethod
    def forward(ctx, x, probs, peer, clamp, cache, *weights):
        plan, route, tiles, offsets, prob, (peers, slots), _, _ = peer
        splits = offsets.diff().long()
        e = len(weights) // 2
        a, t1, s, s1 = _source_weights(weights[:e], cache, "fc1")
        links = None
        dedup_default = "1" if plan.cap in MX_COMPACT_TOKENS else "0"
        if e == 6 and os.getenv("NVTE_V900_MOE_DEDUP", dedup_default) == "1":
            links = _pull_links(plan, route)
        z, (qx, sx) = _first(plan, route, x, peers, (a, s), tiles=tiles, links=links)
        # This switch only changes owner-local work. Both paths publish
        # exactly the same peer format, slots and barrier sequence.
        ctx.optimized = (
            e == 6 and clamp == 10.0 and os.getenv("NVTE_V900_MOE_OPTIMIZED", "1") == "1"
        )
        if ctx.optimized:
            qy, cy, ry, sy = _fused_activation(z, prob, tiles, offsets)
        else:
            y = x.new_empty((route.numel(), _WIDTH))
            _save_activation(z, prob, None, y, clamp_value=clamp)
            qy, cy, ry, sy = tex._v900_mxfp8_quantize_transpose(y, splits)
        b, t2, sb, s2 = _source_weights(weights[e:], cache, "fc2")
        _scatter(plan, route, peers, (qy, ry), (b, sb), tiles=tiles)
        _workspace(plan.group).handle.barrier(channel=2)
        ctx.plan, ctx.clamp, ctx.e = plan, clamp, e
        ctx.save_for_backward(
            qx, sx, z, cy, sy, prob, route, tiles, offsets, splits, t1, s1, t2, s2, links, *weights
        )
        return tex.mega_moe_combine(slots)

    @staticmethod
    def backward(ctx, dy):
        from ._mega_moe_mx import _wgrad as grouped_dw

        qx, sx, z, cy, sy, prob, route, tiles, offsets, splits, t1, s1, t2, s2, links, *w = (
            ctx.saved_tensors
        )
        plan = ctx.plan
        state = _workspace(plan.group)
        with state.lock:
            # Saved owner-local qx/sx do not alias the symmetric peer workspace.
            # Begin their columnwise repack while dY crosses the two peer barriers.
            early = os.getenv("NVTE_V900_EARLY_COLUMN") == "1"
            if not early:
                peers, slots = _stage_dy(state, plan, dy)
            if not hasattr(state, "mx_aux"):
                state.mx_aux = torch.cuda.Stream(device=dy.device)
            aux, cur = state.mx_aux, torch.cuda.current_stream(dy.device)
            aux.wait_stream(cur)
            with torch.cuda.stream(aux):
                cx, csx = _column(qx, sx, tiles=tiles, offsets=offsets, parallel=ctx.optimized)
            if early:
                peers, slots = _stage_dy(state, plan, dy)
            dh, (g, sg) = _first(
                plan, route, z, peers, (t2, s2), backward=True, tiles=tiles, links=links
            )
            fused = (
                ctx.optimized
                and plan.cap == 16384
                and os.getenv("NVTE_V900_MOE_BWD_FUSED", "1") == "1"
            )
            aux.wait_stream(cur)
            with torch.cuda.stream(aux):
                cg, csg = _column(
                    g, sg, tiles=tiles, offsets=offsets, parallel=ctx.optimized, one_tile=fused
                )
            if fused:
                qdz, cdz, rdz, sdz, dp = _fused_grad(dh, z, prob, tiles, offsets)
            else:
                dz, dp = torch.empty_like(z), torch.empty_like(prob)
                _activation_grad[(dh.size(0),)](
                    dh, z, prob, None, dz, dp, _WIDTH, 4096, LIMIT=ctx.clamp
                )
                qdz, cdz, rdz, sdz = tex._v900_mxfp8_quantize_transpose(dz, splits)
            _scatter(plan, route, peers, (qdz, rdz), (t1, s1), backward=True, tiles=tiles)
            del qdz, rdz
            cur.wait_stream(aux)
            aux.wait_stream(cur)
            with torch.cuda.stream(aux):
                state.handle.barrier(channel=2)
                dp_out = return_grad(dp, route, plan)
                dp_out.record_stream(cur)
                if ctx.optimized:
                    # The peer barrier above publishes all dX slots. Only
                    # dW needs the column buffers, so reduce dX alongside it.
                    dx = tex.mega_moe_combine(slots)
                    dx.record_stream(cur)
            # Consume the auxiliary column buffers on the main stream before
            # reusing them. Both source operands are grouped by destination expert.
            dw1 = grouped_dw(cx, cdz, w[: ctx.e], splits, csx, sdz)
            dw2 = grouped_dw(cy, cg, w[ctx.e :], splits, sy, csg)
            aux.wait_stream(cur)
            cur.wait_stream(aux)
            if not ctx.optimized:
                dx = tex.mega_moe_combine(slots)
            state.done.record(cur)
        return dx, dp_out, None, None, None, *dw1, *dw2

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
from ._mega_moe_train_route import _push_grad, _scratch, prepare, stage_source


@triton.jit
def _native_tanh(value):
    return tl.inline_asm_elementwise(
        "ppu.tanh.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[value],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _gated(g, u, SITU: tl.constexpr, BETA: tl.constexpr, LINEAR_BETA: tl.constexpr):
    s = tl.sigmoid(g)
    if SITU:  # pylint: disable=no-else-return
        gate_tanh = _native_tanh(g / BETA)
        gate = BETA * gate_tanh
        gate_grad = (1.0 - gate_tanh * gate_tanh) * s + gate * s * (1.0 - s)
        if LINEAR_BETA > 0:
            up_tanh = _native_tanh(u / LINEAR_BETA)
            up = LINEAR_BETA * up_tanh
            up_grad = 1.0 - up_tanh * up_tanh
        else:
            up, up_grad = u, 1.0
        value = gate * s * up
        return value, gate_grad * up, gate * s * up_grad
    else:
        return g * s * u, u * s * (1.0 + g * (1.0 - s)), g * s


@triton.jit
def _activation(
    z,
    prob,
    raw,
    y,
    I: tl.constexpr,
    B: tl.constexpr,
    SITU: tl.constexpr = False,
    BETA: tl.constexpr = 4.0,
    LINEAR_BETA: tl.constexpr = 25.0,
    WEIGHTED: tl.constexpr = True,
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
    h, _, _ = _gated(g, u, SITU, BETA, LINEAR_BETA)
    if WEIGHTED:
        if raw is not None:
            tl.store(raw + base + j, h, j < I)
        h *= tl.load(prob + r)
    tl.store(y + base + j, h, j < I)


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


def _save_activation(
    z, prob, raw, y, route=None, *, activation=(False, 4.0, 25.0), clamp_value=0.0
):
    rows, width = y.shape
    if not y.numel():
        return
    plain = not activation[0] and not clamp_value
    if prob is None:
        block, warps = (512, 1) if activation[0] and width == 6144 else (256, 4)
    elif plain and width in (512, 640, 2304):
        block = 2048
        _activation_flat[(triton.cdiv(y.numel(), block),)](
            z, prob, raw, y, y.numel(), width, block, route, num_warps=8
        )
        return
    elif plain and width in (1024, 2048):
        block, warps = width, width // 512
    else:
        block, warps = (1024 if width == 3072 else 256), 4
    _activation[(rows, triton.cdiv(width, block))](
        z,
        prob,
        raw,
        y,
        width,
        block,
        SITU=activation[0],
        BETA=activation[1],
        LINEAR_BETA=activation[2],
        CLAMP=clamp_value,
        WEIGHTED=prob is not None,
        num_warps=warps,
    )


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
    SITU: tl.constexpr = False,
    BETA: tl.constexpr = 4.0,
    LINEAR_BETA: tl.constexpr = 25.0,
    WEIGHTED: tl.constexpr = True,
    SPLIT: tl.constexpr = False,
):
    r = tl.program_id(0)
    j = tl.arange(0, B)
    dp_index = r
    if SPLIT:
        tl.static_assert(I % B == 0)
        part = tl.program_id(1)
        j += part * B
        dp_index = r * (I // B) + part
    base = r.to(tl.int64) * I
    if route is not None:
        if tl.load(route + r) < 0:
            tl.store(dz + 2 * base + j, 0.0, j < I)
            tl.store(dz + 2 * base + I + j, 0.0, j < I)
            tl.store(dp + dp_index, 0.0)
            return
    g = tl.load(z + 2 * base + j, j < I, 0).to(tl.float32)
    u = tl.load(z + 2 * base + I + j, j < I, 0).to(tl.float32)
    grad = tl.load(dy + base + j, j < I, 0).to(tl.float32)
    scaled = grad
    if WEIGHTED:
        scaled *= tl.load(prob + r)
    if SITU:
        h, dg, du = _gated(g, u, SITU, BETA, LINEAR_BETA)
        gate_grad, up_grad = scaled * dg, scaled * du
    else:
        s = tl.sigmoid(g)
        gate_grad = scaled * u * s * (1.0 + g * (1.0 - s))
        up_grad = scaled * (g * s)
    tl.store(dz + 2 * base + j, gate_grad, j < I)
    tl.store(dz + 2 * base + I + j, up_grad, j < I)
    if WEIGHTED:
        if raw is not None:
            h = tl.load(raw + base + j, j < I, 0)
        elif not SITU:
            # Keep the probability reduction after gradient stores so sparse
            # SwiGLU rows do not carry its intermediates across the epilogue.
            h = g * s * u
        # Both constexpr activation branches define h before this reduction.
        # pylint: disable-next=possibly-used-before-assignment
        tl.store(dp + dp_index, tl.sum(grad * h, 0))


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
def _activation_derivative_table(out, B: tl.constexpr, SITU: tl.constexpr):
    # Evaluate the same FP32 functions as _routed_grad once per BF16 bit pattern.
    bits = tl.program_id(0) * B + tl.arange(0, B)
    x = (bits << 16).to(tl.float32, bitcast=True)
    s = tl.sigmoid(x)
    full = out + (3 if SITU else 1) * 8192
    tl.store(full + bits, s)
    mag = (bits & 32767) - 0x3380
    hot = (mag >= 0) & (mag < 4096)
    slot = mag + ((bits & 32768) >> 3)
    tl.store(out + slot, s, hot)
    if SITU:
        g, u = libdevice.tanh(x / 4.0), libdevice.tanh(x / 25.0)
        tl.store(full + 65536 + bits, g)
        tl.store(full + 131072 + bits, u)
        tl.store(out + 8192 + slot, g, hot)
        tl.store(out + 16384 + slot, u, hot)


@triton.jit
def _routed_grad(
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
    if B < I:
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
        if B < I:
            partial = _accumulate_grad_1024(grad * h, partial, block == 0)
        elif TWO_WARPS:
            tl.static_assert(I == 512 and B == 512)
            tl.store(dp + r, _sum_grad_512(grad * h))
        else:
            tl.store(dp + r, tl.sum(grad * h, 0))
    if B < I:
        tl.store(dp + r, _sum_grad_lanes(partial))


class _GatedActivation(torch.autograd.Function):
    """The same fused activation and derivative for a source-local shared MLP."""

    @staticmethod
    def forward(ctx, z, activation):
        """Save the shared projection and apply its gated activation."""
        y = z.new_empty((z.size(0), z.size(1) // 2))
        _save_activation(z, None, None, y, activation=activation)
        ctx.save_for_backward(z)
        ctx.activation = activation
        return y

    @staticmethod
    def backward(ctx, dy):
        """Differentiate the shared gated activation without routed probabilities."""
        (z,) = ctx.saved_tensors
        z = z.resolve_neg().contiguous()
        dz, _ = _activation_backward(dy.resolve_neg().contiguous(), z, ctx.activation)
        return dz, None


def _activation_backward(dy, z, activation, prob=None, route=None, *, split=False, paired=False):
    """Differentiate the same gated MLP with or without route probabilities."""
    rows, width = z.size(0), z.size(1) // 2
    shared = prob is None
    if shared:
        split = not paired and activation[0] and width == 6144
    block = (512 if shared else 1024) if split else triton.next_power_of_2(width)
    warps = 8 if shared and activation[0] and width >= 4096 else 4
    dz = torch.empty_like(z)
    dp = None
    if not shared:
        dp = prob.new_empty((rows, width // block)) if split and rows else torch.empty_like(prob)
    if rows:
        _activation_grad[(rows, triton.cdiv(width, block))](
            dy,
            z,
            prob,
            None,
            dz,
            dp,
            width,
            block,
            route,
            WEIGHTED=not shared,
            SPLIT=split,
            SITU=activation[0],
            BETA=activation[1],
            LINEAR_BETA=activation[2],
            num_warps=1 if shared and split else warps,
        )
    return dz, dp


def _routed_backward(dy, z, prob, route=None, *, situ=False, clamp_value=0.0, two_warps=False):
    """Use the TE reduction order for paired FC1 and clamped SwiGLU, including fallback."""
    rows, width = z.size(0), z.size(1) // 2
    dz, dp = torch.empty_like(z), torch.empty_like(prob)
    if z.numel():
        block = 1024 if width in (2304, 3072) else triton.next_power_of_2(width)
        _routed_grad[(rows,)](
            dy,
            z,
            prob,
            None,
            dz,
            dp,
            width,
            block,
            route,
            TWO_WARPS=two_warps,
            SITU=situ,
            CLAMP=clamp_value,
            num_warps=2 if two_warps else 4,
        )
    elif dp.numel():
        dp.zero_()
    return dz, dp


@triton.jit
def _shared_gate_dgrad(
    grad,
    weight,
    dx,
    TOTAL: tl.constexpr,
    H: tl.constexpr,
    GS: tl.constexpr,
    WS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(grad + index // H * GS, index < TOTAL, 0).to(tl.float32)
    w = tl.load(weight + index % H * WS, index < TOTAL, 0).to(tl.float32)
    product = g * w
    # Match a zero-initialized GEMM accumulator for exact signed-zero inputs.
    tl.store(dx + index, tl.where(product == 0.0, 0.0, product), index < TOTAL)


def _gate_input_grad(grad, x, weight):
    dx = x.new_empty(x.shape)
    if dx.numel():
        _shared_gate_dgrad[(triton.cdiv(dx.numel(), 4096),)](
            grad,
            weight,
            dx,
            dx.numel(),
            x.size(1),
            grad.stride(0),
            weight.stride(1),
            4096,
            num_warps=4,
        )
    return dx


class _SharedGateLinear(torch.autograd.Function):
    """BF16 scalar gate with a broadcast input gradient instead of K=1 GEMM."""

    @staticmethod
    def forward(ctx, x, weight):
        """Compute source-local shared gate logits and save their input."""
        ctx.save_for_backward(x, weight)
        return torch.nn.functional.linear(x, weight)

    @staticmethod
    def backward(ctx, grad):
        """Return shared gate input and parameter gradients."""
        x, weight = ctx.saved_tensors
        grad, weight = grad.resolve_neg(), weight.resolve_neg()
        with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
            dw = torch.mm(grad.T, x) if ctx.needs_input_grad[1] else None
            dx = _gate_input_grad(grad, x, weight) if ctx.needs_input_grad[0] else None
        return dx, dw


@triton.jit
def _combine_shared(
    slots,
    shared,
    gate,
    output,
    TOTAL: tl.constexpr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    GATED: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    source = (index // H) * (TOPK * H) + index % H
    total = tl.full((BLOCK,), 0, tl.float32)
    for slot in tl.static_range(TOPK):
        total += tl.load(slots + source + slot * H, index < TOTAL, 0).to(tl.float32)
        total = total.to(tl.bfloat16).to(tl.float32)
    if shared is not None:
        # Preserve the original combine-BF16 then shared-add rounding boundary.
        routed = total.to(tl.bfloat16).to(tl.float32)
        value = tl.load(shared + index, index < TOTAL, 0).to(tl.float32)
        if GATED:
            logit = tl.load(gate + index // H, index < TOTAL, 0).to(tl.float32)
            sigmoid = tl.sigmoid(logit).to(tl.bfloat16).to(tl.float32)
            value = (value * sigmoid).to(tl.bfloat16).to(tl.float32)
        total = routed + value
    tl.store(output + index, total, index < TOTAL)


@triton.jit
def _shared_gate_grad(dy, shared, gate, ds, dg, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    index = row.to(tl.int64) * H + col
    grad = tl.load(dy + index, col < H, 0).to(tl.float32)
    value = tl.load(shared + index, col < H, 0).to(tl.float32)
    logit = tl.load(gate + row).to(tl.float32)
    sigmoid = tl.sigmoid(logit).to(tl.bfloat16).to(tl.float32)
    tl.store(ds + index, grad * sigmoid, col < H)
    # Match BF16 multiply, broadcast-gradient reduction and sigmoid boundaries.
    product = (grad * value).to(tl.bfloat16).to(tl.float32)
    gate_grad = tl.sum(product, 0).to(tl.bfloat16).to(tl.float32)
    complement = (1.0 - sigmoid).to(tl.bfloat16).to(tl.float32)
    first_product = (gate_grad * complement).to(tl.bfloat16).to(tl.float32)
    tl.store(dg + row, first_product * sigmoid)


def _combine_output(slots, residual=None):
    if residual is None:
        if slots.dtype != torch.bfloat16 or not slots.is_contiguous():
            return tex.mega_moe_combine(slots)
        shared, gate = None, None
        output = tex._mega_moe_train_rows(slots, slots.size(0), slots.size(2))
    else:
        shared, ready, gate = residual
        main = torch.cuda.current_stream(slots.device)
        if ready is not None:
            main.wait_event(ready)
            shared.record_stream(main)
            if gate is not None:
                gate.record_stream(main)
        output = torch.empty_like(shared)
    if output.numel():
        _combine_shared[(triton.cdiv(output.numel(), 512),)](
            slots,
            shared,
            gate,
            output,
            output.numel(),
            output.size(1),
            slots.size(1),
            512,
            GATED=gate is not None,
            num_warps=4,
        )
    return output


def _shared_output_grads(dy, shared, gate, *, paired=False):
    if gate is None:
        return dy, None
    if not paired:
        shared = shared.resolve_neg().contiguous()
        gate = gate.resolve_neg().contiguous()
    ds, dg = torch.empty_like(shared), torch.empty_like(gate)
    if dy.size(0):
        h = dy.size(1)
        _shared_gate_grad[(dy.size(0),)](
            dy.resolve_neg().contiguous(),
            shared,
            gate,
            ds,
            dg,
            h,
            triton.next_power_of_2(h),
            num_warps=8 if h >= 4096 and not paired else 4,
        )
    return ds, dg


class _SharedResidual(torch.autograd.Function):
    """Attach the shared derivative to an already numerically fused output.

    The routed custom Function receives residual metadata as a non-Tensor.
    This node supplies its single shared gradient edge. Both backward branches
    become ready here, so shared gradients need not wait for routed DW.
    """

    @staticmethod
    def forward(ctx, output, shared, gate):
        # A fresh TensorImpl keeps the fused storage without imposing a custom
        # autograd view restriction on the caller's subsequent residual add_.
        """Combine shared output and optional gate with the routed result."""
        ctx.save_for_backward(shared, gate)
        return output.detach()

    @staticmethod
    def backward(ctx, dy):
        """Distribute residual gradients to the shared output and gate."""
        shared, gate = ctx.saved_tensors
        return dy, *_shared_output_grads(dy, shared, gate)


@triton.jit
def _restore_probs(slots, inverse, output, n, K: tl.constexpr, B: tl.constexpr):
    # The inverse permutation is local to each token, including dropped routes.
    idx = tl.program_id(0) * B + tl.arange(0, B)
    slot = tl.load(inverse + idx, idx < n, 0).to(tl.int32)
    value = tl.load(slots + idx // K * K + slot, idx < n, 0)
    tl.store(output + idx, value, idx < n)


def _stage(state, group, source, cap, topk, dropped, grad_slots):
    peers = state.buffers(group, ((1 + topk) * cap, source.size(1)), source)
    # Other ranks can still be combining the previous invocation's slots.
    state.handle.barrier(channel=0)
    if dropped:
        grad_slots.zero_()
    slots = stage_source(peers[group.rank()], source, cap, topk, dropped)
    state.handle.barrier(channel=1)
    return peers, slots


def _weight_grad_targets(weights, buffers):
    if buffers is None:
        e = len(weights) // 2
        gradients = tex._mega_moe_train_gradients(weights)
        return gradients[:e], gradients[e:], False
    first, second, accumulate = buffers
    stream = torch.cuda.current_stream(first[0].device)
    for target in (*first, *second):
        target.record_stream(stream)
    return first, second, accumulate


def _routed_weight_grads(weights, buffers, fused_dw2, routed_dy, dz, x, y, offsets, reduction_rows):
    """Queue local reductions independently of the dX peer barrier."""
    e, width = len(weights) // 2, y.size(1)
    if fused_dw2:
        dw1, dw2, accumulate = tex._mega_moe_train_gradients(weights[:e]), fused_dw2, False
    else:
        dw1, dw2, accumulate = _weight_grad_targets(weights, buffers)
    # Only overwrite kernels specialize on the padded stride. Accumulating
    # kernels can skip the padding and prefetch the next live reduction.
    direct_tiles = e in (16, 32) and x.size(1) == 2048 and width == 512
    if (
        not accumulate
        and not direct_tiles
        and dw1[0].dtype != torch.float32
        and x.size(0) // e >= 2560
        and x.size(1) >= 2 * width
    ):
        reduction_rows = None
    if not fused_dw2:
        tex.mega_moe_wgrad(routed_dy, y, offsets, dw2, accumulate, reduction_rows)
    tex.mega_moe_wgrad(dz, x, offsets, dw1, accumulate, reduction_rows)
    return dw1, dw2


class _SharedMLP:
    """Source-local BF16 work paired with the four routed projections."""

    def __init__(self, inputs, activation):
        self.x, self.w1, self.w2, self.gate, self.overlap = inputs
        self.activation = activation

    def projection(self, source, weight, transpose=True):
        """Prepare aligned source-local tiles for a paired routed projection."""
        rows = source.size(0)
        if rows % 256:
            source = torch.nn.functional.pad(source, (0, 0, 0, (-rows) % 256))
        source, weight = source.contiguous(), weight.contiguous()
        # A contiguous storage view can still begin between AIU vector boundaries.
        if source.data_ptr() % 16:
            source = source.clone()
        if weight.data_ptr() % 16:
            weight = weight.clone()
        n = weight.size(0 if transpose else 1)
        output = source.new_empty((source.size(0), n))
        return {
            "shared_input": source,
            "shared_weight": weight,
            "shared_output": output,
            "shared_transpose": transpose,
        }, output[:rows]

    def activate(self, z):
        """Save the shared projection and compute its gated activation."""
        self.z = z
        self.y = _GatedActivation.apply(z, self.activation)

    def finish_forward(self, output):
        """Save shared output and optional gate for residual combination."""
        self.output = output
        self.logits = (
            torch.nn.functional.linear(self.x, self.gate) if self.gate is not None else None
        )
        return output, None, self.logits

    def saved_tensors(self):
        """Expose shared tensors whose lifetime spans backward."""
        return self.x, self.w1, self.w2, self.gate, self.z, self.y, self.output, self.logits

    @classmethod
    def restore(cls, tensors, activation, overlap):
        """Reconstruct shared backward state from saved tensors."""
        # Unpack hooks may restore the same values with arbitrary strides.
        # Shared kernels index the restored inputs and gradients as flat rows.
        x, w1, w2, gate, z, y, output, logits = (
            t.resolve_neg().contiguous() if t is not None else None for t in tensors
        )
        result = cls((x, w1, w2, gate, overlap), activation)
        result.z, result.y, result.output, result.logits = z, y, output, logits
        return result

    def start_backward(self, dy):
        """Prepare shared output gradients and select the overlap stream."""
        from .mega_moe import _shared_expert_stream

        self.main = torch.cuda.current_stream(dy.device)
        self.side = _shared_expert_stream(dy.device) if self.overlap else self.main
        self.ds, self.dg = _shared_output_grads(dy, self.output, self.logits, paired=True)

    def weight_gradient(self, gradient, source):
        """Schedule shared DW with its input lifetime and stream dependencies."""
        if not self.overlap:
            return None
        self.side.wait_stream(self.main)
        for tensor in (gradient, source):
            tensor.record_stream(self.side)
        with torch.cuda.stream(self.side):
            return torch.mm(gradient.T, source)

    def activation_backward(self, dh):
        """Differentiate the shared activation and prepare its first DW."""
        self.dz, _ = _activation_backward(dh, self.z, self.activation, paired=True)
        self.dw1 = self.weight_gradient(self.dz, self.x)

    def gradients(self, dx):
        """Join shared gradients and add the optional gate contribution to dX."""
        if self.dw1 is None:
            self.dw1 = torch.mm(self.dz.T, self.x)
            self.dw2 = torch.mm(self.ds.T, self.y)
        self.dw1.record_stream(self.main)
        self.dw2.record_stream(self.main)
        dgate = None
        if self.gate is not None:
            dgate = torch.mm(self.dg.T, self.x)
            dx.add_(_gate_input_grad(self.dg, self.x, self.gate))
        return dx, self.dw1, self.dw2, dgate, None


class _Train(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        _probs,  # Autograd edge for source routing scores.
        routed,
        activation,
        residual,
        weight_grad_buffers,
        paired,
        shared_x,
        shared_w1,
        shared_w2,
        shared_gate,
        shared_overlap,
        *weights,
    ):
        """Save owner-local routed activations and optional paired shared state."""
        plan, route, tiles, offsets, prob, staged, reduction_rows, links, inverse = routed
        cap = plan.cap
        group = plan.group
        e = len(weights) // 2
        w1, w2 = weights[:e], weights[e:]
        state = _workspace(group)
        rows, width = route.numel(), w2[0].size(1)
        shared = None
        if shared_x is not None:
            shared = _SharedMLP(
                (shared_x, shared_w1, shared_w2, shared_gate, shared_overlap), activation
            )
        with state.lock:
            peers, slots = staged
            args = (route, tiles, peers, group.rank(), cap)
            shared_args, shared_z = shared.projection(shared.x, shared.w1) if shared else ({}, None)
            ctx.paired_fc1 = paired is not None
            # Empty owners still take part in peer barriers, but have no route storage to mask.
            ctx.mask_padding = width == 2304 and 0 < rows <= 512 * e
            ctx.warp_situ = (
                group.size() == 32
                and rows >= 65536
                and shared is None
                and (x.size(1), width, plan.topk) == (3584, 3072, 16)
                and activation == (True, 4.0, 25.0)
            )
            if paired is not None:
                packed, z, y = paired
            else:
                packed = tex._mega_moe_train_rows(x, rows, x.size(1))
                z = tex._mega_moe_train_linear(
                    packed, w1, *args, True, True, topk=plan.topk, links=links, **shared_args
                )
                if shared:
                    shared.activate(shared_z)
                if ctx.warp_situ:
                    y, _ = tex._mega_moe_train_activation(z, prob, None)
                else:
                    y = tex._mega_moe_train_rows(x, rows, width)
                    _save_activation(
                        z,
                        prob,
                        None,
                        y,
                        route if ctx.mask_padding else None,
                        activation=activation,
                        clamp_value=plan.clamp_value,
                    )
            shared_args, shared_output = (
                shared.projection(shared.y, shared.w2) if shared else ({}, None)
            )
            tex._mega_moe_train_linear(
                y, w2, *args, False, True, True, topk=plan.topk, **shared_args
            )
            if shared:
                residual = shared.finish_forward(shared_output)
            state.handle.barrier(channel=2)
            out = _combine_output(slots, residual)
        ctx.save_for_backward(
            packed,
            z,
            y,
            prob,
            route,
            tiles,
            offsets,
            reduction_rows,
            links,
            inverse,
            *weights,
            *(shared.saved_tensors() if shared else ()),
        )
        ctx.plan = plan
        ctx.activation = activation
        ctx.shared, ctx.shared_overlap = shared is not None, shared_overlap
        ctx.weight_grad_buffers = weight_grad_buffers
        return out

    @staticmethod
    def backward(ctx, dy):
        """Return routed and shared gradients with their stream dependencies."""
        tensors = ctx.saved_tensors
        if not ctx.shared:
            return _Train._backward(ctx, dy, None, tensors)
        shared = _SharedMLP.restore(tensors[-8:], ctx.activation, ctx.shared_overlap)
        with torch.autocast("cuda", enabled=False):
            shared.start_backward(dy.resolve_neg().contiguous())
            try:
                shared.dw2 = shared.weight_gradient(shared.ds, shared.y)
                return _Train._backward(ctx, dy, shared, tensors[:-8])
            finally:
                # Join outstanding parameter reads even when a routed launch fails.
                shared.main.wait_stream(shared.side)

    @staticmethod
    def _backward(ctx, dy, shared, tensors):
        # Saved-tensor hooks may restore views. Native kernels read dense storage.
        x, z, y, prob, route, tiles, offsets, reduction_rows, links, inverse, *weights = (
            t.resolve_neg().contiguous() if t is not None else None for t in tensors
        )
        plan, cap, e = ctx.plan, ctx.plan.cap, len(weights) // 2
        group = plan.group
        w1, w2 = weights[:e], weights[e:]
        state = _workspace(group)
        routed_dy = tex._mega_moe_train_rows(x, *x.shape)
        width = y.size(1)
        with state.lock:
            # The route payload is saved independently. Reuse its symmetric
            # buffer for dp, sharing the two dY barriers and the dX return barrier.
            scratch = _scratch(group, dy.device, (cap * plan.topk + 1) // 2)
            grad_slots = scratch.grad_peers[group.rank()][: plan.tokens * plan.topk]
            peers, slots = _stage(state, group, dy, cap, plan.topk, plan.dropped, grad_slots)
            args = (route, tiles, peers, group.rank(), cap)
            shared_args, shared_dh = (
                shared.projection(shared.ds, shared.w2, False) if shared else ({}, None)
            )
            shape = (x.size(1), width)
            mlp = (*shape, plan.topk)
            fuse_dh = (
                not ctx.activation[0]
                and (not shared_args or shape == (3072, 1024))
                and (
                    shape in ((2048, 512), (2560, 640), (3072, 1024), (4096, 1024), (8192, 2048))
                    or (group.size() == 8 and mlp in ((3584, 3072, 8), (5120, 2304, 6)))
                )
            )
            fuse_situ = (
                ctx.activation == (True, 4.0, 25.0) and not shared_args and mlp == (3584, 3072, 16)
            )
            # Keep SiTU's rounding consistent with TE across EP32 batch sizes.
            # Three tiles per row also let the dH GEMM overlap its peer reads.
            split_situ = fuse_situ and (group.size() == 32 or plan.tokens >= 16384)
            fused_dw2 = []
            # Only the routed derivative uses the saved, unclipped z to mask
            # saturated lanes. Keep it for every clamped shape, including 122B.
            routed_grad = plan.clamp_value or (ctx.paired_fc1 and mlp != (3072, 1024, 8))
            dh_args = (routed_dy, w2, *args, True, False)
            if not routed_grad and (fuse_dh or (fuse_situ and not split_situ)):
                dp = prob.new_empty((x.size(0), (width + 255) // 256))
                dz = tex._mega_moe_train_linear(
                    *dh_args,
                    topk=plan.topk,
                    links=links,
                    grad_z=z,
                    prob=prob,
                    partial_dp=dp,
                    situ_grad=fuse_situ,
                    **shared_args,
                )
            else:
                if routed_grad and plan.fuse_fc2_grads and ctx.weight_grad_buffers is None:
                    dh, fused_dw2 = tex._mega_moe_train_dgrad(
                        routed_dy, w2, *args, plan.topk, links, y, offsets, reduction_rows
                    )
                else:
                    dh = tex._mega_moe_train_linear(
                        *dh_args, topk=plan.topk, links=links, **shared_args
                    )
                mask = route if ctx.mask_padding else None
                if (
                    ctx.paired_fc1
                    and mlp == (3584, 3072, 16)
                    and cap == 8192
                    and not plan.clamp_value
                    and 65536 <= x.size(0) <= 1 << 20
                    and z.data_ptr() % 512 == 0
                    and dh.data_ptr() % 512 == 0
                ):
                    situ = ctx.activation[0]
                    table = prob.new_empty((3 if situ else 1) * (8192 + 65536))
                    _activation_derivative_table[(128,)](table, 512, SITU=situ)
                    dz, dp = tex._mega_moe_train_activation(z, prob, dh, table, situ)
                elif routed_grad:
                    dz, dp = _routed_backward(
                        dh,
                        z,
                        prob,
                        mask,
                        situ=ctx.activation[0],
                        clamp_value=plan.clamp_value,
                        two_warps=width == 512 and x.size(0) >= 4096,
                    )
                elif split_situ and ctx.warp_situ:
                    dz, dp = tex._mega_moe_train_activation(z, prob, dh)
                else:
                    dz, dp = _activation_backward(
                        dh, z, ctx.activation, prob, mask, split=split_situ
                    )
                del dh
            if shared:
                shared.activation_backward(shared_dh)
            shared_args, shared_dx = (
                shared.projection(shared.dz, shared.w1, False) if shared else ({}, None)
            )
            tex._mega_moe_train_linear(
                dz, w1, *args, False, False, True, topk=plan.topk, **shared_args
            )
            if route.numel():
                columns = dp.size(1) if dp.ndim == 2 else 1
                block = 128 if columns > 1 else 256
                _push_grad[(triton.cdiv(route.numel(), block),)](
                    route,
                    dp,
                    tuple(scratch.grad_peers),
                    route.numel(),
                    block,
                    columns,
                    triton.next_power_of_2(columns),
                )
            # With short reductions, the slowest dX owner need not have
            # the most live DW rows. Wait for peer writes after the two local
            # reductions to avoid making both tails visible in one step.
            early_dw = (
                mlp == (5120, 2304, 6)
                and (group.size(), e, cap) == (8, 48, 1024)
                and shared is None
                and ctx.weight_grad_buffers is None
            )
            dw_args = (
                weights,
                ctx.weight_grad_buffers,
                fused_dw2,
                routed_dy,
                dz,
                x,
                y,
                offsets,
                reduction_rows,
            )
            dw = _routed_weight_grads(*dw_args) if early_dw else None
            state.handle.barrier(channel=2)
            grad_probs = grad_slots.new_empty(inverse.shape)
            if inverse.numel():
                _restore_probs[(triton.cdiv(inverse.numel(), 256),)](
                    grad_slots, inverse, grad_probs, inverse.numel(), plan.topk, 256
                )
            scratch.done.record(torch.cuda.current_stream(dy.device))
            dx = _combine_output(slots)
            state.done.record(torch.cuda.current_stream(x.device))
        dw1, dw2 = dw if dw is not None else _routed_weight_grads(*dw_args)
        shared_grads = shared.gradients(shared_dx) if shared else (None,) * 5
        routed_grads = (None,) * (2 * e) if ctx.weight_grad_buffers is not None else (*dw1, *dw2)
        return (dx, grad_probs, *((None,) * 5), *shared_grads, *routed_grads)


def training_forward(
    x,
    ids,
    probs,
    w1,
    w2,
    group,
    *,
    activation=(False, 4.0, 25.0),
    residual=None,
    shared_inputs=None,
    weight_grad_buffers=None,
    grad_buffers_valid=True,
    training=False,
    aligned=False,
    clamp_value=0.0,
):
    """Publish owner routes and run the selected saved-activation training path."""
    i = w2[0].size(1)
    state = _workspace(group)
    mode = (x.dtype == torch.bfloat16, torch.is_grad_enabled())
    active = mode[0] and (mode[1] or training or bool(clamp_value))
    if active and not aligned:
        # Resolve negative views while autograd can still track their source weights.
        w1 = tuple(w.resolve_neg() for w in w1)
        w2 = tuple(w.resolve_neg() for w in w2)
        aligned = all(w.is_contiguous() and w.data_ptr() % 16 == 0 for w in (*w1, *w2))
    # Keep the payload exclusively staged until forward records its completion event.
    with state.lock:
        with torch.no_grad():
            result = prepare(
                x,
                ids,
                probs,
                len(w1),
                i,
                aligned,
                group,
                fanout=shared_inputs is None,
                mode=mode,
                active=active,
                training=training,
                activation=activation,
                shared=shared_inputs is not None,
                clamp_value=clamp_value,
                shared_residual=residual is not None,
                grad_mode=(
                    weight_grad_buffers is not None,
                    weight_grad_buffers[2] if weight_grad_buffers is not None else False,
                    grad_buffers_valid,
                ),
            )
        if result is None:
            return None
        try:
            # Queue the first projection before constructing the autograd edges for
            # all expert weights. The paired path has no shared work to schedule.
            paired = None
            if shared_inputs is None and group.size() in (8, 16) and i % 256 == 0:
                plan, route, tiles, _, prob, staged, _, links, _ = result
                k3 = (group.size(), len(w1), plan.topk) == (8, 112, 16)
                paired_activation = not activation[0] or activation == (True, 4.0, 25.0)
                if paired_activation and (plan.topk in (6, 8) or k3):
                    with torch.no_grad():
                        rows = route.numel()
                        packed = tex._mega_moe_train_rows(x, rows, x.size(1))
                        z, _, y = tex._mega_moe_train_fc1(
                            packed,
                            w1,
                            route,
                            tiles,
                            staged[0],
                            group.rank(),
                            plan.cap,
                            prob,
                            topk=plan.topk,
                            links=links,
                            situ=activation[0],
                            clamp_value=clamp_value,
                            mask_padding=i == 2304 and 0 < rows <= 512 * len(w1),
                        )
                        paired = (packed, z, y)
            shared_args = shared_inputs if shared_inputs is not None else (None,) * 5
            output = _Train.apply(
                x,
                probs,
                result,
                activation,
                residual,
                weight_grad_buffers,
                paired,
                *shared_args,
                *w1,
                *w2,
            )
            if residual is None:
                return output
            return _SharedResidual.apply(output, residual[0], residual[2])
        finally:
            state.done.record(torch.cuda.current_stream(x.device))

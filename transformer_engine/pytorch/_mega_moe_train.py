# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Saved owner-local activations for eager BF16 peer-accessible EP training."""
import torch
import triton
import triton.language as tl
import transformer_engine_torch as tex

from ._mega_moe_peer import _workspace
from ._mega_moe_train_route import _ep8_shape, _ep32_shape, prepare, return_grad, stage_source


@triton.jit
def _native_tanh(value):
    return tl.inline_asm_elementwise(
        "ppu.tanh.approx.f32 $0, $1;", constraints="=f,f", args=[value],
        dtype=tl.float32, is_pure=True, pack=1,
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
def _activation(z, prob, raw, y, I: tl.constexpr, B: tl.constexpr,
                SITU: tl.constexpr = False, BETA: tl.constexpr = 4.0,
                LINEAR_BETA: tl.constexpr = 25.0, WEIGHTED: tl.constexpr = True):
    r = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    base = r.to(tl.int64) * I
    g = tl.load(z + 2 * base + j, j < I, 0).to(tl.float32)
    u = tl.load(z + 2 * base + I + j, j < I, 0).to(tl.float32)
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


def _save_activation(z, prob, raw, y, route=None, *, activation=(False, 4.0, 25.0)):
    rows, width = y.shape
    if not y.numel():
        return
    if width in (512, 2304) and not activation[0]:
        block = 2048
        _activation_flat[(triton.cdiv(y.numel(), block),)](
            z, prob, raw, y, y.numel(), width, block, route, num_warps=8
        )
    else:
        block = 1024 if width == 3072 else 256
        _activation[(rows, triton.cdiv(width, block))](
            z, prob, raw, y, width, block,
            SITU=activation[0], BETA=activation[1], LINEAR_BETA=activation[2]
        )


@triton.jit
def _activation_grad(dy, z, prob, raw, dz, dp, I: tl.constexpr, B: tl.constexpr, route=None,
                     SITU: tl.constexpr = False, BETA: tl.constexpr = 4.0,
                     LINEAR_BETA: tl.constexpr = 25.0, WEIGHTED: tl.constexpr = True):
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
        tl.store(dp + r, tl.sum(grad * h, 0))  # pylint: disable=possibly-used-before-assignment


class _GatedActivation(torch.autograd.Function):
    """The same fused activation and derivative for a source-local shared MLP."""

    @staticmethod
    def forward(ctx, z, activation):
        """Save the shared projection and apply its gated activation."""
        rows, twice_width = z.shape
        width = twice_width // 2
        y = z.new_empty((rows, width))
        if rows:
            _activation[(rows, triton.cdiv(width, 256))](
                z, None, None, y, width, 256, WEIGHTED=False,
                SITU=activation[0], BETA=activation[1], LINEAR_BETA=activation[2]
            )
        ctx.save_for_backward(z)
        ctx.activation = activation
        return y

    @staticmethod
    def backward(ctx, dy):
        """Differentiate the shared gated activation without routed probabilities."""
        z, = ctx.saved_tensors
        z = z.resolve_neg().contiguous()
        rows, twice_width = z.shape
        width = twice_width // 2
        dz = torch.empty_like(z)
        if rows:
            activation = ctx.activation
            _activation_grad[(rows,)](
                dy.resolve_neg().contiguous(), z, None, None, dz, None, width,
                triton.next_power_of_2(width), WEIGHTED=False,
                SITU=activation[0], BETA=activation[1], LINEAR_BETA=activation[2],
                num_warps=8 if activation[0] and width >= 4096 else 4,
            )
        return dz, None


@triton.jit
def _shared_gate_dgrad(grad, weight, dx, TOTAL: tl.constexpr, H: tl.constexpr,
                       GS: tl.constexpr, WS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(grad + index // H * GS, index < TOTAL, 0).to(tl.float32)
    w = tl.load(weight + index % H * WS, index < TOTAL, 0).to(tl.float32)
    product = g * w
    # Match a zero-initialized GEMM accumulator for exact signed-zero inputs.
    tl.store(dx + index, tl.where(product == 0.0, 0.0, product), index < TOTAL)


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
            dx = x.new_empty(x.shape) if ctx.needs_input_grad[0] else None
            if dx is not None and dx.numel():
                _shared_gate_dgrad[(triton.cdiv(dx.numel(), 4096),)](
                    grad, weight, dx, dx.numel(), x.size(1), grad.stride(0),
                    weight.stride(1), 4096, num_warps=4,
                )
        return dx, dw


@triton.jit
def _combine_shared(slots, shared, gate, output, TOTAL: tl.constexpr, H: tl.constexpr,
                    TOPK: tl.constexpr, BLOCK: tl.constexpr, GATED: tl.constexpr,
                    gate_weight, WS: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    source = (index // H) * (TOPK * H) + index % H
    total = tl.full((BLOCK,), 0, tl.float32)
    for slot in tl.static_range(TOPK):
        total += tl.load(slots + source + slot * H, index < TOTAL, 0).to(tl.float32)
    if shared is not None:
        # Preserve the original combine-BF16 then shared-add rounding boundary.
        routed = total.to(tl.bfloat16).to(tl.float32)
        value = tl.load(shared + index, index < TOTAL, 0).to(tl.float32)
        if gate_weight is not None:
            # Reproduce shared dX + gate dX in BF16 before adding routed dX.
            grad = tl.load(gate + index // H, index < TOTAL, 0).to(tl.float32)
            weight = tl.load(gate_weight + index % H * WS, index < TOTAL, 0).to(tl.float32)
            product = grad * weight
            dx = tl.where(product == 0.0, 0.0, product).to(tl.bfloat16).to(tl.float32)
            value = (value + dx).to(tl.bfloat16).to(tl.float32)
        elif GATED:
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


def _combine_output(slots, residual, *, gate_weight=None):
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
            slots, shared, gate, output, output.numel(), output.size(1), slots.size(1), 512,
            GATED=gate is not None, gate_weight=gate_weight,
            WS=1 if gate_weight is None else gate_weight.stride(1),
            num_warps=4,
        )
    return output


class _SharedResidual(torch.autograd.Function):
    """Attach the shared derivative to an already numerically fused output.

    The routed custom Function receives residual metadata as a non-Tensor;
    this node supplies its single shared gradient edge. Both backward branches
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
        if gate is None:
            return dy, dy, None
        shared = shared.resolve_neg().contiguous()
        gate = gate.resolve_neg().contiguous()
        ds, dg = torch.empty_like(shared), torch.empty_like(gate)
        if dy.size(0):
            h = dy.size(1)
            _shared_gate_grad[(dy.size(0),)](
                dy.resolve_neg().contiguous(), shared, gate, ds, dg, h, triton.next_power_of_2(h),
                num_warps=8 if h >= 4096 else 4,
            )
        return dy, ds, dg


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
        return out

    @staticmethod
    def backward(ctx, dy):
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
            peers, slots = _stage(state, group, dy, cap, plan.topk, plan.dropped)
            args = (route, tiles, peers, group.rank(), cap)
            dh = tex._mega_moe_train_linear(
                routed_dy, w2, *args, True, False, topk=plan.topk, links=links
            )
            dz, dp = torch.empty_like(z), torch.empty_like(prob)
            if x.size(0):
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
            tex._mega_moe_train_linear(dz, w1, *args, False, False, True, topk=plan.topk)
            state.handle.barrier(channel=2)
            dx = tex.mega_moe_combine(slots)
            state.done.record(torch.cuda.current_stream(x.device))
        dw1 = [torch.empty_like(w) for w in w1]
        dw2 = [torch.empty_like(w) for w in w2]
        tex.mega_moe_wgrad(routed_dy, y, offsets, dw2, False, reduction_rows)
        tex.mega_moe_wgrad(dz, x, offsets, dw1, False, reduction_rows)
        return (
            dx,
            return_grad(dp, route, plan),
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


def training_forward(x, ids, probs, w1, w2, group, *, fp8=False,
                     activation=(False, 4.0, 25.0), residual=None, shared_inputs=None,
                     fp8_weights=None, admission=None, weight_grad_buffers=None,
                     grad_buffers_valid=True, inline_fc1=None, aligned=None, checkpoint_routes=None):
    """Publish owner routes and run the selected saved-activation training path."""
    i = w2[0].size(1)
    if aligned is None:
        aligned = all(w.is_contiguous() and w.data_ptr() % 16 == 0 for w in (*w1, *w2))
    state = _workspace(group)
    mode = admission if admission is not None else (
        x.dtype == torch.bfloat16, torch.is_grad_enabled(), True
    )
    paired = shared_inputs is not None and residual is None
    active = mode[0] and (mode[1] or fp8 or activation[0] or residual is not None
                          or shared_inputs is not None or weight_grad_buffers is not None)
    # Keep the payload exclusively staged until forward records its completion event.
    with state.lock:
        with torch.no_grad():
            # Quantize while waiting for route counts. Only the gradient-enabled
            # pass needs transposed weights. Replay may already own both layouts.
            queue_weights = (
                fp8_weights is None and (
                    (checkpoint_routes is not None and not mode[1]) or (
                        fp8 and aligned and active and not paired and inline_fc1 is None
                        and 2048 <= x.size(0) <= 16384 and checkpoint_routes is None
                        and (
                            (group.size() == 8 and _ep8_shape(x.size(1), i, len(w1), ids.size(1)))
                            or (group.size() == 32 and _ep32_shape(x.size(1), i, len(w1), ids.size(1)))
                        )
                    )
                )
            )
            # At EP16, queue the routed SiTU weights around the host route
            # summary. Do not build backward layouts on the first forward.
            if (fp8 and aligned and not paired and fp8_weights is None and inline_fc1 is None
                    and group.size() == 16 and (x.size(1), i, len(w1)) == (3584, 3072, 56)
                    and activation == (True, 4.0, 25.0) and checkpoint_routes is None):
                from ._mega_moe_fp8 import _weights

                inline_fc1 = (_weights(w1, aligned=True, cache_transposes=mode[1]), False)
            inline_fc2 = None

            def convert_weights():
                nonlocal inline_fc1, inline_fc2, fp8_weights
                from ._mega_moe_fp8 import _weights

                if queue_weights:
                    if checkpoint_routes is not None:
                        fp8_weights = checkpoint_routes.prepare_weights(w1, w2)
                        if fp8_weights is not None:
                            return
                    inline_fc1 = (_weights(w1, aligned=True, cache_transposes=mode[1]), False)
                elif checkpoint_routes is not None and x.shape == (2048, 2048) and i == 512:
                    # Let the short I512 replay overlap FC2 conversion with FC1.
                    return
                inline_fc2 = _weights(w2, aligned=True, cache_transposes=mode[1],
                                      pack=2 if inline_fc1[1] else 0)

            result = prepare(x, ids, probs, len(w1), i, aligned, group, fp8=fp8,
                             on_summary=convert_weights if queue_weights or inline_fc1 is not None else None,
                             fanout=not paired, mode=mode, active=active,
                             checkpoint=checkpoint_routes, key=id(w1[0]),
                             activation=activation, shared=paired,
                             shared_residual=residual is not None,
                             independent=residual is not None and shared_inputs is not None,
                             grad_mode=(weight_grad_buffers is not None,
                                        weight_grad_buffers[2] if weight_grad_buffers is not None else False,
                                        grad_buffers_valid,
                                        weight_grad_buffers is not None and len(weight_grad_buffers) == 4))
        if result is None:
            return None
        try:
            if not fp8:
                return _Train.apply(x, probs, *result, *w1, *w2)
            if callable(residual):
                residual = residual()
            from ._mega_moe_fp8 import _Train as FP8Train
            shared_args = shared_inputs if shared_inputs is not None else (None,) * 4 + (False, False)
            operands = (*fp8_weights.operands(), fp8_weights.packed) if fp8_weights is not None else None
            if inline_fc1 is not None:
                operands = (inline_fc1[0], inline_fc2, inline_fc1[1])
            output = FP8Train.apply(
                x, probs, *result, activation, residual, weight_grad_buffers,
                *shared_args, operands, *w1, *w2
            )
            if residual is None or shared_inputs is not None:
                return output
            return _SharedResidual.apply(output, residual[0], residual[2])
        finally:
            state.done.record(torch.cuda.current_stream(x.device))

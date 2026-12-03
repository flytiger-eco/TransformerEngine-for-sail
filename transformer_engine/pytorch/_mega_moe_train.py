# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Saved owner-local activations for eager BF16 peer-accessible EP training."""
import torch
import triton
import triton.language as tl
import transformer_engine_torch as tex

from ._mega_moe_peer import _workspace
from ._mega_moe_train_route import _push_grad, _scratch, prepare, stage_source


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
    if width in (512, 640, 2304) and not activation[0]:
        block = 2048
        _activation_flat[(triton.cdiv(y.numel(), block),)](
            z, prob, raw, y, y.numel(), width, block, route, num_warps=8
        )
    elif width in (1024, 2048) and not activation[0]:
        _activation[(rows, 1)](z, prob, raw, y, width, width, num_warps=width // 512)
    else:
        block = 1024 if width == 3072 else 256
        _activation[(rows, triton.cdiv(width, block))](
            z, prob, raw, y, width, block,
            SITU=activation[0], BETA=activation[1], LINEAR_BETA=activation[2]
        )


@triton.jit
def _activation_grad(dy, z, prob, raw, dz, dp, I: tl.constexpr, B: tl.constexpr, route=None,
                     SITU: tl.constexpr = False, BETA: tl.constexpr = 4.0,
                     LINEAR_BETA: tl.constexpr = 25.0, WEIGHTED: tl.constexpr = True,
                     SPLIT: tl.constexpr = False):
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
        tl.store(dp + dp_index, tl.sum(grad * h, 0))  # pylint: disable=possibly-used-before-assignment


class _GatedActivation(torch.autograd.Function):
    """The same fused activation and derivative for a source-local shared MLP."""

    @staticmethod
    def forward(ctx, z, activation):
        """Save the shared projection and apply its gated activation."""
        rows, twice_width = z.shape
        width = twice_width // 2
        y = z.new_empty((rows, width))
        if rows:
            split = activation[0] and width == 6144
            block = 512 if split else 256
            _activation[(rows, triton.cdiv(width, block))](
                z, None, None, y, width, block, WEIGHTED=False, num_warps=1 if split else 4,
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
            split = activation[0] and width == 6144
            block = 512 if split else triton.next_power_of_2(width)
            warps = 8 if activation[0] and width >= 4096 else 4
            _activation_grad[(rows, triton.cdiv(width, block))](
                dy.resolve_neg().contiguous(), z, None, None, dz, None, width, block,
                WEIGHTED=False, SPLIT=split,
                SITU=activation[0], BETA=activation[1], LINEAR_BETA=activation[2],
                num_warps=1 if split else warps,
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
                    TOPK: tl.constexpr, BLOCK: tl.constexpr, GATED: tl.constexpr):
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


def _combine_output(slots, residual):
    if residual is None:
        if slots.dtype != torch.bfloat16 or not slots.is_contiguous():
            return tex.mega_moe_combine(slots)
        shared, gate = None, None
        output = slots.new_empty((slots.size(0), slots.size(2)))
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
            GATED=gate is not None,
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
        return ([torch.empty_like(w) for w in weights[:e]],
                [torch.empty_like(w) for w in weights[e:]], False)
    first, second, accumulate = buffers
    stream = torch.cuda.current_stream(first[0].device)
    for target in (*first, *second):
        target.record_stream(stream)
    return first, second, accumulate


class _SharedMLP:
    """Source-local BF16 work paired with the four routed projections."""

    def __init__(self, inputs, activation, defer_wgrad=False):
        self.defer_wgrad = defer_wgrad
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
        return {"shared_input": source, "shared_weight": weight,
                "shared_output": output, "shared_transpose": transpose}, output[:rows]

    def activate(self, z):
        """Save the shared projection and compute its gated activation."""
        self.z = z
        self.y = _GatedActivation.apply(z, self.activation)

    def finish_forward(self, output, residual):
        """Save shared output and optional gate for residual combination."""
        self.output = output
        self.logits = torch.nn.functional.linear(self.x, self.gate) if self.gate is not None else None
        if residual is not None:
            residual[:] = [output, None, self.logits]

    def separate_output(self):
        """Return the optional sigmoid-gated shared result."""
        if self.logits is None:
            return self.output
        return self.output * torch.sigmoid(self.logits)

    def saved_tensors(self):
        """Expose shared tensors whose lifetime spans backward."""
        return self.x, self.w1, self.w2, self.gate, self.z, self.y, self.output, self.logits

    @classmethod
    def restore(cls, tensors, activation, overlap, defer_wgrad=False):
        """Reconstruct shared backward state from saved tensors."""
        # Unpack hooks may restore the same values with arbitrary strides.
        # Shared kernels index the restored inputs and gradients as flat rows.
        x, w1, w2, gate, z, y, output, logits = (
            t.resolve_neg().contiguous() if t is not None else None for t in tensors
        )
        result = cls((x, w1, w2, gate, overlap), activation, defer_wgrad)
        result.z, result.y, result.output, result.logits = z, y, output, logits
        return result

    def start_backward(self, dy):
        """Prepare shared output gradients and select the overlap stream."""
        from .mega_moe import _shared_expert_stream

        self.main = torch.cuda.current_stream(dy.device)
        self.side = _shared_expert_stream(dy.device) if self.overlap else self.main
        self.ds, self.dg = dy, None
        if self.gate is not None:
            self.ds, self.dg = torch.empty_like(self.output), torch.empty_like(self.logits)
            if self.x.size(0):
                _shared_gate_grad[(self.x.size(0),)](
                    dy, self.output, self.logits, self.ds, self.dg, self.x.size(1),
                    triton.next_power_of_2(self.x.size(1)), num_warps=4,
                )

    def __enter__(self):
        try:
            self.dw2 = self.weight_gradient(self.ds, self.y)
        except Exception:
            self.main.wait_stream(self.side)
            raise
        return self

    def __exit__(self, *_):
        # Join outstanding parameter reads even when a routed launch fails.
        self.main.wait_stream(self.side)

    def weight_gradient(self, gradient, source):
        """Schedule shared DW with its input lifetime and stream dependencies."""
        if self.defer_wgrad and not self.overlap:
            return None
        self.side.wait_stream(self.main)
        for tensor in (gradient, source):
            tensor.record_stream(self.side)
        with torch.cuda.stream(self.side):
            return torch.mm(gradient.T, source)

    def activation_backward(self, dh):
        """Differentiate the shared activation and prepare its first DW."""
        rows, width = self.y.shape
        self.dz = torch.empty_like(self.z)
        if rows:
            _activation_grad[(rows,)](
                dh, self.z, None, None, self.dz, None, width,
                triton.next_power_of_2(width), WEIGHTED=False,
                SITU=self.activation[0], BETA=self.activation[1],
                LINEAR_BETA=self.activation[2],
                num_warps=8 if self.activation[0] and width >= 4096 else 4,
            )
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
            dx_gate = torch.empty_like(self.x)
            if dx_gate.numel():
                _shared_gate_dgrad[(triton.cdiv(dx_gate.numel(), 4096),)](
                    self.dg, self.gate, dx_gate, dx_gate.numel(), self.x.size(1),
                    self.dg.stride(0), self.gate.stride(1), 4096, num_warps=4,
                )
            dx.add_(dx_gate)
        return dx, self.dw1, self.dw2, dgate, None


class _Train(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, probs, plan, route, tiles, offsets, prob, staged, reduction_rows, links,  # pylint: disable=unused-argument
                activation, residual, weight_grad_buffers,
                shared_x, shared_w1, shared_w2, shared_gate, shared_overlap, shared_separate, *weights):
        """Save owner-local routed activations and optional paired shared state."""
        cap = plan.cap
        group = plan.group
        e = len(weights) // 2
        w1, w2 = weights[:e], weights[e:]
        state = _workspace(group)
        rows, width = route.numel(), w2[0].size(1)
        packed = x.new_empty((rows, x.size(1)))
        shared = None
        if shared_x is not None:
            shared = _SharedMLP((shared_x, shared_w1, shared_w2, shared_gate, shared_overlap),
                                activation, defer_wgrad=True)
        with state.lock:
            peers, slots = staged
            args = (route, tiles, peers, group.rank(), cap)
            shared_args, shared_z = shared.projection(shared.x, shared.w1) if shared else ({}, None)
            z = tex._mega_moe_train_linear(packed, w1, *args, True, True, topk=plan.topk,
                                            links=links, **shared_args)
            if shared:
                shared.activate(shared_z)
            ctx.mask_padding = width == 2304 and rows <= 512 * e
            ctx.warp_situ = (group.size() == 32 and rows >= 65536 and shared is None and
                             (x.size(1), width, plan.topk) == (3584, 3072, 16) and
                             activation == (True, 4.0, 25.0))
            if ctx.warp_situ:
                y, _ = tex._mega_moe_train_situ(z, prob, None)
            else:
                y = x.new_empty((rows, width))
                _save_activation(z, prob, None, y, route if ctx.mask_padding else None,
                                 activation=activation)
            shared_args, shared_output = shared.projection(shared.y, shared.w2) if shared else ({}, None)
            tex._mega_moe_train_linear(y, w2, *args, False, True, True, topk=plan.topk, **shared_args)
            if shared:
                shared.finish_forward(shared_output, residual)
            state.handle.barrier(channel=2)
            out = _combine_output(slots, residual)
        ctx.save_for_backward(packed, z, y, prob, route, tiles, offsets, reduction_rows, links, *weights,
                               *(shared.saved_tensors() if shared else ()))
        ctx.plan, ctx.cap, ctx.experts = plan, cap, e
        ctx.activation = activation
        ctx.shared, ctx.shared_overlap = shared is not None, shared_overlap
        ctx.shared_separate = shared_separate
        ctx.weight_grad_buffers = weight_grad_buffers
        return (out, shared.separate_output()) if shared_separate else out

    @staticmethod
    def backward(ctx, dy, shared_dy=None):
        """Return routed and shared gradients with their stream dependencies."""
        tensors = ctx.saved_tensors
        if not ctx.shared:
            return _Train._backward(ctx, dy, None, tensors)
        shared = _SharedMLP.restore(tensors[-8:], ctx.activation,
                                    ctx.shared_overlap, defer_wgrad=True)
        with torch.autocast("cuda", enabled=False):
            grad = shared_dy if ctx.shared_separate else dy
            shared.start_backward(grad.resolve_neg().contiguous())
            with shared:
                return _Train._backward(ctx, dy, shared, tensors[:-8])

    @staticmethod
    def _backward(ctx, dy, shared, tensors):
        x, z, y, prob, route, tiles, offsets, reduction_rows, links, *weights = tensors
        if links is not None:
            links = links.contiguous()
        plan, cap, e = ctx.plan, ctx.cap, ctx.experts
        group = plan.group
        w1, w2 = weights[:e], weights[e:]
        state = _workspace(group)
        routed_dy = torch.empty_like(x)
        width = y.size(1)
        with state.lock:
            # The route payload is saved independently. Reuse its symmetric
            # buffer for dp, sharing the two dY barriers and the dX return barrier.
            scratch = _scratch(group, dy.device, (cap * plan.topk + 1) // 2)
            grad_slots = scratch.grad_peers[group.rank()][:plan.tokens * plan.topk]
            peers, slots = _stage(state, group, dy, cap, plan.topk, plan.dropped, grad_slots)
            args = (route, tiles, peers, group.rank(), cap)
            shared_args, shared_dh = shared.projection(shared.ds, shared.w2, False) if shared else ({}, None)
            shape = (x.size(1), width)
            fuse_dh = (
                not ctx.activation[0] and (not shared_args or shape == (3072, 1024))
                and (shape in ((2048, 512), (2560, 640), (3072, 1024), (4096, 1024), (8192, 2048))
                     or (group.size() == 8 and (*shape, plan.topk) in ((3584, 3072, 8), (5120, 2304, 6))))
            )
            fuse_situ = (ctx.activation == (True, 4.0, 25.0) and not shared_args and
                         (x.size(1), width, plan.topk) == (3584, 3072, 16))
            # Keep SiTU's rounding consistent with TE across EP32 batch sizes.
            # Three tiles per row also let the dH GEMM overlap its peer reads.
            split_situ = fuse_situ and (group.size() == 32 or plan.tokens >= 16384)
            if fuse_dh or (fuse_situ and not split_situ):
                parts = prob.new_empty((x.size(0), (width + 255) // 256))
                dz = tex._mega_moe_train_linear(routed_dy, w2, *args, True, False, topk=plan.topk,
                                                links=links, grad_z=z, prob=prob, partial_dp=parts,
                                                situ_grad=fuse_situ, **shared_args)
                dp = parts
            else:
                dh = tex._mega_moe_train_linear(routed_dy, w2, *args, True, False, topk=plan.topk,
                                                 links=links, **shared_args)
                if not x.size(0):
                    dz, dp = torch.empty_like(z), torch.empty_like(prob)
                elif split_situ:
                    if ctx.warp_situ:
                        dz, parts = tex._mega_moe_train_situ(z, prob, dh)
                    else:
                        block = 1024
                        dz = torch.empty_like(z)
                        parts = prob.new_empty((x.size(0), width // block))
                        _activation_grad[(x.size(0), width // block)](
                            dh, z, prob, None, dz, parts, width, block,
                            SITU=True, SPLIT=True, num_warps=4,
                        )
                    del dh
                    dp = parts
                else:
                    dz, dp = torch.empty_like(z), torch.empty_like(prob)
                    _activation_grad[(x.size(0),)](
                        dh, z, prob, None, dz, dp, width, triton.next_power_of_2(width),
                        route if ctx.mask_padding else None,
                        SITU=ctx.activation[0], BETA=ctx.activation[1], LINEAR_BETA=ctx.activation[2]
                    )
            if shared:
                shared.activation_backward(shared_dh)
            shared_args, shared_dx = shared.projection(shared.dz, shared.w1, False) if shared else ({}, None)
            tex._mega_moe_train_linear(dz, w1, *args, False, False, True, topk=plan.topk, **shared_args)
            if route.numel():
                columns = dp.size(1) if dp.ndim == 2 else 1
                _push_grad[(triton.cdiv(route.numel(), 128),)](
                    route, dp, tuple(scratch.grad_peers), route.numel(), 128, columns,
                    triton.next_power_of_2(columns),
                )
            state.handle.barrier(channel=2)
            dx = _combine_output(slots, None)
            dp = grad_slots.view(plan.tokens, plan.topk).clone()
            scratch.done.record(torch.cuda.current_stream(x.device))
            state.done.record(torch.cuda.current_stream(x.device))
        dw1, dw2, accumulate = _weight_grad_targets(weights, ctx.weight_grad_buffers)
        # Only overwrite kernels specialize on the padded stride. Accumulating
        # kernels can skip the padding and prefetch the next live reduction.
        direct_tiles = e in (16, 32) and x.size(1) == 2048 and width == 512
        if not accumulate and not direct_tiles and x.size(0) // e >= 2560 and x.size(1) >= 2 * width:
            reduction_rows = None
        tex.mega_moe_wgrad(routed_dy, y, offsets, dw2, accumulate, reduction_rows)
        tex.mega_moe_wgrad(dz, x, offsets, dw1, accumulate, reduction_rows)
        shared_grads = (*shared.gradients(shared_dx), None) if shared else (None,) * 6
        routed_grads = (None,) * (2 * e) if ctx.weight_grad_buffers is not None else (*dw1, *dw2)
        return (dx, dp, *((None,) * 11), *shared_grads, *routed_grads)


def training_forward(x, ids, probs, w1, w2, group, *,
                     activation=(False, 4.0, 25.0), residual=None, shared_inputs=None,
                     admission=None, weight_grad_buffers=None,
                     grad_buffers_valid=True, training=False):
    """Publish owner routes and run the selected saved-activation training path."""
    i = w2[0].size(1)
    aligned = all(w.is_contiguous() and w.data_ptr() % 16 == 0 for w in (*w1, *w2))
    state = _workspace(group)
    mode = admission if admission is not None else (
        x.dtype == torch.bfloat16, torch.is_grad_enabled()
    )
    active = mode[0] and (mode[1] or training)
    if active:
        # TE unpermutes expert-major rows with a deterministic index_add.
        ids, order = ids.sort(dim=1, stable=True)
        probs = probs.gather(1, order)
    # Keep the payload exclusively staged until forward records its completion event.
    with state.lock:
        with torch.no_grad():
            result = prepare(x, ids, probs, len(w1), i, aligned, group,
                             fanout=shared_inputs is None, mode=mode, active=active,
                             activation=activation, shared=shared_inputs is not None,
                             shared_residual=residual is not None,
                             grad_mode=(weight_grad_buffers is not None,
                                        weight_grad_buffers[2] if weight_grad_buffers is not None else False,
                                        grad_buffers_valid))
        if result is None:
            return None
        try:
            shared_args = shared_inputs if shared_inputs is not None else (None,) * 4 + (False, False)
            if shared_inputs is not None:
                residual = None if shared_inputs[-1] else [None, None, None]
            output = _Train.apply(
                x, probs, *result, activation, residual, weight_grad_buffers,
                *shared_args, *w1, *w2
            )
            if residual is None or shared_inputs is not None:
                return output
            return _SharedResidual.apply(output, residual[0], residual[2])
        finally:
            state.done.record(torch.cuda.current_stream(x.device))

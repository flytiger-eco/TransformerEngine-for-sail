# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Routed BF16 and FP16 gated experts on the PPU RTC backend."""

import ctypes
import os
import sys
from functools import lru_cache
from typing import Optional, Sequence

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake
import transformer_engine_torch as tex

from ._mega_moe_routing import dispatch, redispatch, return_routes


@lru_cache(maxsize=1)
def _show_replay_hint():
    print(
        "[TE] MegaMoE UT capture and replay guide (NVTE_MOE_CAPTURE_TAG=routes, "
        "one stdout log per EP rank): "
        "https://github.com/flytiger-eco/TransformerEngine-for-sail/blob/75e03bc/"
        "benchmarks/gemm/README.md#capturing-and-replaying-a-distributed-megamoe-call",
        file=sys.stderr,
        flush=True,
    )


def _pack(x, ids, probs, experts, group):
    if not x.is_cuda:
        raise NotImplementedError("MegaMoE RTC requires a CUDA/PPU device")
    x, probs, local_ids, plan = dispatch(x, ids, probs, experts, group)
    # Keep variable-size expert segments entirely on the device, including
    # repeated boundaries for empty experts.
    sorted_ids, order = local_ids.sort(stable=True)
    boundaries = torch.arange(experts + 1, device=x.device, dtype=torch.int32)
    offsets = torch.searchsorted(sorted_ids, boundaries, out_int32=True)
    return x.index_select(0, order), probs.index_select(0, order), offsets, order, plan


def _restore(values, order, plan):
    received = torch.empty_like(values).index_copy_(0, order, values)
    return return_routes(received, plan)


class _GroupedExperts:
    """Share row counts and element offsets across the local BF16 projections."""

    def __init__(self, offsets):
        self.offsets = offsets
        self.splits = offsets.diff()
        self.element_offsets = {}

    def storage(self, tensor):
        from .tensor.storage.grouped_tensor_storage import GroupedTensorStorage

        # The unaligned backend splits the buffer into views, so it needs offsets
        # in elements even when some experts own zero rows.
        width = tensor.size(1)
        if width not in self.element_offsets:
            self.element_offsets[width] = self.offsets * width
        return GroupedTensorStorage(
            tensor.shape,
            tensor.dtype,
            num_tensors=self.splits.numel(),
            data=tensor.flatten(),
            first_dims=self.splits,
            tensor_offsets=self.element_offsets[width],
        )

    def project(self, x, weights, *, backward=False):
        from .cpp_extensions.gemm import general_grouped_gemm_for_grouped_tensor as grouped_gemm

        out = x.new_empty((x.size(0), weights[0].size(int(backward))))
        if not x.size(1):
            return out.zero_()
        if out.numel():
            grouped_gemm(
                [w.contiguous() for w in weights],
                self.storage(x),
                self.storage(out),
                layout="NN" if backward else "TN",
            )
        return out

    def wgrad(self, x, dy, weights):
        from .cpp_extensions.gemm import general_grouped_gemm_for_grouped_tensor as grouped_gemm

        # An empty expert has no reduction rows. Its gradient must still be zero.
        dw = [torch.zeros_like(w, memory_format=torch.contiguous_format) for w in weights]
        if x.numel() and dy.numel():
            grouped_gemm(self.storage(x), self.storage(dy), dw, layout="NT")
        return dw


class _ClampedFallback(torch.autograd.Function):
    """Variable-split routing with BF16 grouped projections and a separate Triton activation."""

    @staticmethod
    def forward(ctx, x, ids, probs, group, limit, *weights):
        from ._mega_moe_train import _save_activation

        n = len(weights) // 2
        with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
            x, probs, offsets, order, plan = _pack(x, ids, probs, n, group)
            offsets = offsets.long()
            experts = _GroupedExperts(offsets)
            z = experts.project(x, weights[:n])
            y = x.new_empty((x.size(0), weights[n].size(1)))
            _save_activation(z, probs, None, y, clamp_value=limit)
            routed = experts.project(y, weights[n:])
            ctx.plan, ctx.limit = plan, limit
            ctx.save_for_backward(x, z, y, probs, offsets, order, *weights)
            return tex.mega_moe_combine(_restore(routed, order, plan))

    @staticmethod
    def backward(ctx, dy):
        import triton
        from ._mega_moe_train import _activation_grad

        x, z, y, probs, offsets, order, *weights = ctx.saved_tensors
        plan = ctx.plan
        n = len(weights) // 2
        w1, w2 = weights[:n], weights[n:]
        with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
            # Even empty owners must participate in all three inverse exchanges.
            received = redispatch(dy[:, None, :].expand(-1, plan.topk, -1), plan)
            routed = received.index_select(0, order)
            experts = _GroupedExperts(offsets.contiguous())
            dh = experts.project(routed, w2, backward=True)
            z, probs = z.contiguous(), probs.contiguous()
            dz, dp = torch.empty_like(z), torch.empty_like(probs)
            if z.numel():
                width = y.size(1)
                block = 1024 if width in (2304, 3072) else triton.next_power_of_2(width)
                _activation_grad[(z.size(0),)](
                    dh, z, probs, None, dz, dp, width, block, CLAMP=ctx.limit, num_warps=4
                )
            else:
                dp.zero_()
            dx = experts.project(dz, w1, backward=True)
            dx = tex.mega_moe_combine(_restore(dx, order, plan))
            dp = _restore(dp, order, plan)
            dw2 = experts.wgrad(y, routed, w2)
            dw1 = experts.wgrad(x, dz, w1)
            return dx, None, dp, None, None, *dw1, *dw2


def _rtc_forward(
    x: Tensor,
    ids: Tensor,
    probs: Tensor,
    fc1: list[Tensor],
    fc2: list[Tensor],
    ep_group: str,
    mode: int,
) -> Tensor:
    if x.is_cuda:
        _show_replay_hint()
    if ep_group and x.is_cuda:
        from ._mega_moe_peer import peer_forward

        output = peer_forward(x, ids, probs, fc1, fc2, ep_group, mode)
        if output is not None:
            return output
    x, probs, offsets, order, plan = _pack(x, ids, probs, len(fc1), ep_group)
    routed = tex.mega_moe_local_forward(x, probs, offsets, fc1, fc2)
    return tex.mega_moe_combine(_restore(routed, order, plan))


def _rtc_backward(
    dy: Tensor,
    x: Tensor,
    ids: Tensor,
    probs: Tensor,
    fc1: list[Tensor],
    fc2: list[Tensor],
    ep_group: str,
) -> tuple[Tensor, Tensor, list[Tensor], list[Tensor]]:
    if ep_group and x.is_cuda:
        from ._mega_moe_peer import peer_backward

        gradients = peer_backward(dy, x, ids, probs, fc1, fc2, ep_group)
        if gradients is not None:
            return gradients
    x, probs, offsets, order, plan = _pack(x, ids, probs, len(fc1), ep_group)
    routed_dy = redispatch(dy.unsqueeze(1).expand(-1, ids.size(1), -1), plan)
    dx, dp, dw1, dw2 = tex.mega_moe_local_backward(
        routed_dy.index_select(0, order), x, probs, offsets, fc1, fc2
    )
    dx = tex.mega_moe_combine(_restore(dx, order, plan))
    return dx, _restore(dp, order, plan), dw1, dw2


def _forward_shape(x, ids, probs, fc1, fc2, ep_group, mode):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _backward_shapes(dy, x, ids, probs, fc1, fc2, ep_group):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(probs, memory_format=torch.contiguous_format),
        [torch.empty_like(w, memory_format=torch.contiguous_format) for w in fc1],
        [torch.empty_like(w, memory_format=torch.contiguous_format) for w in fc2],
    )


def _save_inputs(ctx, inputs, output):
    x, ids, probs, fc1, fc2, ctx.ep_group, _ = inputs
    ctx.num_experts = len(fc1)
    ctx.save_for_backward(x, ids, probs, *fc1, *fc2)


def _register_ops(dtype_name):
    prefix = f"te_moe::{dtype_name}_mega_moe"
    forward = torch.library.custom_op(prefix + "_fwd", _rtc_forward, mutates_args=())
    backward = torch.library.custom_op(prefix + "_bwd", _rtc_backward, mutates_args=())
    forward.register_fake(_forward_shape)
    backward.register_fake(_backward_shapes)

    def autograd_backward(ctx, dy):
        x, ids, probs, *weights = ctx.saved_tensors
        dx, dp, dw1, dw2 = backward(
            dy, x, ids, probs, weights[: ctx.num_experts], weights[ctx.num_experts :], ctx.ep_group
        )
        return dx, None, dp, dw1, dw2, None, None

    forward.register_autograd(autograd_backward, setup_context=_save_inputs)
    return forward


_bf16_forward = _register_ops("bf16")
_fp16_forward = _register_ops("fp16")


def _mega_moe(x, expert_ids, routing_weights, fc1_weights, fc2_weights, ep_group, dtype, forward):
    if not torch.compiler.is_compiling() and x.is_cuda and not is_fake(x):
        _show_replay_hint()
        if mode := os.getenv("NVTE_MOE_CAPTURE_TAG"):
            from ._mega_moe_capture import capture

            tag = capture(mode, x, expert_ids, routing_weights, fc1_weights, fc2_weights, ep_group)
            if tag is not None:
                with torch.cuda.nvtx.range(tag):
                    return _run_mega_moe(
                        x,
                        expert_ids,
                        routing_weights,
                        fc1_weights,
                        fc2_weights,
                        ep_group,
                        dtype,
                        forward,
                    )
    return _run_mega_moe(
        x, expert_ids, routing_weights, fc1_weights, fc2_weights, ep_group, dtype, forward
    )


def _run_mega_moe(
    x,
    expert_ids,
    routing_weights,
    fc1_weights,
    fc2_weights,
    ep_group,
    dtype,
    forward,
    situ=False,
    clamp_value=0.0,
):
    if x.ndim != 2 or x.dtype != dtype:
        raise ValueError(f"x must have dtype {dtype} and shape [T,H]")
    if expert_ids.dtype != torch.int32 or routing_weights.dtype != torch.float32:
        raise ValueError("expert_ids must be int32 and routing_weights must be float32")
    if (
        expert_ids.ndim != 2
        or expert_ids.shape != routing_weights.shape
        or expert_ids.size(0) != x.size(0)
        or expert_ids.size(1) == 0
    ):
        raise ValueError("expert_ids and routing_weights must have the same [T,K] shape with K > 0")
    if x.device != expert_ids.device or x.device != routing_weights.device:
        raise ValueError("routes and x must be on the same device")
    if not fc1_weights or len(fc1_weights) != len(fc2_weights):
        raise ValueError("expected one FC1/FC2 weight pair per local expert")
    hidden = x.size(1)
    if fc2_weights[0].ndim != 2:
        raise ValueError("FC2 weight must be [H,I]")
    intermediate = fc2_weights[0].size(1)
    for w1, w2 in zip(fc1_weights, fc2_weights):
        if w1.shape != (2 * intermediate, hidden) or w2.shape != (hidden, intermediate):
            raise ValueError("FC1 and FC2 weights must have shapes [2I,H] and [H,I]")
        if any(w.dtype != dtype or w.device != x.device for w in (w1, w2)):
            raise ValueError("expert weights must have the same dtype and device as x")
    peer_mode = 0
    if (
        not torch.compiler.is_compiling()
        and not is_fake(x)
        and ep_group is not None
        and ep_group.size() > 1
        and x.is_cuda
    ):
        from ._mega_moe_peer import _peer_supported, _workspace

        with torch.cuda.device(x.device):
            state = _workspace(ep_group)
            bf16, grad = dtype == torch.bfloat16, torch.is_grad_enabled()
            if (
                ep_group.size() in (8, 16)
                and _peer_supported(ep_group, x.device)
                and state.training_supported
            ):
                # Order the admission collective after outstanding peer work, including
                # a training call on another stream that only recorded state.done.
                if state.fused is not None:
                    torch.cuda.current_stream(x.device).wait_event(state.fused.done)
                if state.done is not None:
                    torch.cuda.current_stream(x.device).wait_event(state.done)
                # Use identical arithmetic for eval and both passes of reentrant checkpointing.
                if bf16 and (grad or clamp_value):
                    from ._mega_moe_train import training_forward

                    output = training_forward(
                        x,
                        expert_ids,
                        routing_weights,
                        fc1_weights,
                        fc2_weights,
                        ep_group,
                        situ=situ,
                        clamp_value=clamp_value,
                    )
                    if output is not None:
                        return output
                else:
                    from ._mega_moe_train_route import agree_fallback_mode

                    agree_fallback_mode(x, ep_group, bf16, grad, situ=situ, clamp_value=clamp_value)
            elif (
                ep_group.size() == 2
                and _peer_supported(ep_group, x.device)
                and state.fused_supported
            ):
                # Carry the caller's grad mode through the custom op (which runs under
                # no_grad). Nonstandard activations enter pre-dispatch for agreement
                # only. Plain SwiGLU enters via peer_forward and keeps its three launches.
                peer_mode = (int(situ) << 3) | (int(bf16) << 2) | (int(grad) << 1)
                if clamp_value or situ:
                    from ._mega_moe_peer import fused_peer_forward
                    from ._mega_moe_train_route import _clamp_bits

                    fused_peer_forward(
                        state,
                        ep_group,
                        x,
                        expert_ids,
                        routing_weights,
                        fc1_weights,
                        fc2_weights,
                        peer_mode,
                        _clamp_bits(clamp_value),
                    )
            else:
                # Without the symmetric route there is no admission header. Check before
                # choosing between peer inference and variable-size expert dispatch.
                mode = x.new_tensor([bf16, grad, situ, clamp_value], dtype=torch.float32)
                modes = mode.new_empty((ep_group.size(), mode.numel()))
                torch.distributed.all_gather_into_tensor(modes.view(-1), mode, group=ep_group)
                same = (modes == mode).all(dim=0).tolist()
                if not all(same[:3]):
                    raise ValueError("Expert dtype, grad mode and activation must agree")
                if not same[3]:
                    raise ValueError("SwiGLU clamp must match on every rank")
    if clamp_value:
        group = "" if ep_group is None else ep_group.group_name
        return _ClampedFallback.apply(
            x, expert_ids, routing_weights, group, clamp_value, *fc1_weights, *fc2_weights
        )
    if situ:
        raise NotImplementedError("SiTU-GLU requires the Kimi K3 EP8 training path")
    return forward(
        x,
        expert_ids,
        routing_weights,
        list(fc1_weights),
        list(fc2_weights),
        "" if ep_group is None else ep_group.group_name,
        peer_mode,
    )


def bf16_mega_moe(
    x: Tensor,
    expert_ids: Tensor,
    routing_weights: Tensor,
    fc1_weights: Sequence[Tensor],
    fc2_weights: Sequence[Tensor],
    *,
    ep_group: Optional[torch.distributed.ProcessGroup] = None,
    activation: str = "swiglu",
    clamp_value: Optional[float] = None,
) -> Tensor:
    """Apply routed BF16 experts and return BF16 [tokens, hidden].

    The input is [T,H]. Global expert IDs (int32) and routing weights (float32)
    are [T,K]. ID -1 skips a slot. Each rank supplies an equal number of experts
    in contiguous group-rank order, with FC1 [2I,H] (gate then up) and FC2 [H,I].
    Multiply the activation by the routing weight before FC2. Accumulate the returned
    routes in FP32. Shared experts are caller-owned. ep_group=None is local.

    The default activation is "swiglu". For Kimi K3, all ranks may instead set
    activation="situglu" to compute (4*tanh(gate/4)*sigmoid(gate)) * (25*tanh(up/25))
    on the BF16 projections. Both activations support the K3 shape (112 experts per
    rank, H=3584, I=3072, K=16) in eager fused EP8 training with aligned weights
    and at least 2048 tokens on one rank. SiTU-GLU requires this path and raises
    NotImplementedError if it is unavailable.

    For SwiGLU, an optional positive FP32 clamp_value L applies min(gate, L)
    and clamp(up, -L, L) before activation. Use the same limit on all ranks.
    Clamped eager calls use the training epilogue even under no_grad, with
    variable-size dispatch, BF16 grouped GEMMs and Triton SwiGLU for unsupported shapes.

    The PPU runtime compiles the expert kernels for the input precision. On
    peer-accessible EP groups, tokens and results travel through symmetric buffers.
    Inference batches with K <= 8 on two or eight SM89 PPUs use three kernels after workspace
    setup and collective admission when H and I are multiples of 256, the BF16 weights are
    contiguous and aligned, each rank has at most 16 experts, and at least one rank has 2048 or
    more input tokens. Pre-dispatch builds expert route lists. FC1
    overlaps fetching expert input tiles with the gate/up projection and weighted
    SwiGLU. FC2 makes output columns available for cross-rank FP32 reduction.
    Other peer shapes use the bulk or generic peer implementation. Groups without
    peer access use variable-split all-to-all.

    Eager BF16 training on eight peer-accessible SM89 PPUs with Triton, K=6 or K=8,
    aligned weights, H and I divisible by 256, I <= 16384, at most 48 experts per
    rank, and at least 1024 (K=6) or 2048 (K=8) input tokens on one rank saves expert-local
    inputs, gate/up and SwiGLU outputs for backward. FC2 dgrad gathers source
    output gradients, FC1 dgrad scatters per-route input gradients, and both
    expert weight gradients are local grouped GEMMs. Backward returns gradients
    for x, routing weights, and both expert weight lists. Set NVTE_MOE_EP16_FUSED=1
    on all sixteen ranks to use this training path on an ICN fabric with cross-host
    CUDA symmetric memory. All ranks must use a compatible symmetric-memory runtime.

    The fallback first-order backward recomputes FC1 and returns gradients for x, routing
    weights and both local expert weight lists. Two peer-accessible SM89 PPUs
    with Triton use symmetric backward dispatch when H >= 256 and I >= 128
    are multiples of eight, each rank has at most 64 experts and K <= 8, and
    at least one rank has 4096 or more T*K slots. The sources send x, output
    gradients and routing weights to expert-major rows on their owners. On the
    grouped GEMM path, a separate stream returns the per-route input and
    routing-weight gradients once FC1 dgrad finishes, while the owner computes
    its two weight gradients on the caller's stream. Other EP shapes use
    variable-split all-to-all for backward dispatch and return.
    """
    if clamp_value is not None:
        if activation != "swiglu":
            raise ValueError("clamp_value only supports the swiglu activation")
        clamp_value = ctypes.c_float(float(clamp_value)).value
        if not 0 < clamp_value < float("inf"):
            raise ValueError("Expected a finite positive FP32 SwiGLU clamp")
        return _run_mega_moe(
            x,
            expert_ids,
            routing_weights,
            fc1_weights,
            fc2_weights,
            ep_group,
            torch.bfloat16,
            _bf16_forward,
            clamp_value=clamp_value,
        )
    if activation == "situglu":
        return _run_mega_moe(
            x,
            expert_ids,
            routing_weights,
            fc1_weights,
            fc2_weights,
            ep_group,
            torch.bfloat16,
            _bf16_forward,
            situ=True,
        )
    if activation != "swiglu":
        raise ValueError("Expected swiglu or situglu")
    return _mega_moe(
        x,
        expert_ids,
        routing_weights,
        fc1_weights,
        fc2_weights,
        ep_group,
        torch.bfloat16,
        _bf16_forward,
    )


def fp16_mega_moe(
    x: Tensor,
    expert_ids: Tensor,
    routing_weights: Tensor,
    fc1_weights: Sequence[Tensor],
    fc2_weights: Sequence[Tensor],
    *,
    ep_group: Optional[torch.distributed.ProcessGroup] = None,
) -> Tensor:
    """FP16 MegaMoE with the routing, weight layouts and gradients of bf16_mega_moe."""
    return _mega_moe(
        x,
        expert_ids,
        routing_weights,
        fc1_weights,
        fc2_weights,
        ep_group,
        torch.float16,
        _fp16_forward,
    )


def zero_cta_mega_moe(
    x: Tensor,
    expert_ids: Tensor,
    routing_weights: Tensor,
    fc1_weights: Sequence[Tensor],
    fc2_weights: Sequence[Tensor],
    *,
    ep_group: torch.distributed.ProcessGroup,
    capacity: int,
    schedule=None,
    weight_gate=None,
) -> Tensor:
    """Compute routed SwiGLU experts with two chunks and FP32 main-gradient accumulation.

    The caller supplies BF16 tokens [T,H], group-global int64 expert IDs [T,K],
    FP32 route weights [T,K] and local expert matrices [2I,H] and [H,I] in
    group-rank order. Capacity is the two-chunk route budget per peer. The
    optional schedule and weight gate connect caller-owned overlap streams.
    Every rank must use the same precision, transport and packet sizes.
    """
    from ._mega_moe_ppu.direct_pipelined import DirectPipelinedExperts, expert_weight_gate

    if os.environ.get("MEGA_MOE_PCCL_ZERO_CTA") != "1":
        raise ValueError("Zero-CTA requires the registered PCCL training transport")
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("Expected a BF16 token matrix on the PPU")
    if (
        expert_ids.ndim != 2
        or expert_ids.shape != routing_weights.shape
        or expert_ids.size(0) != x.size(0)
        or not expert_ids.size(1)
    ):
        raise ValueError("Expert IDs and routing weights must both have shape [tokens, top_k]")
    if expert_ids.dtype != torch.int64 or routing_weights.dtype != torch.float32:
        raise ValueError("Expected int64 expert IDs and FP32 routing weights")
    if expert_ids.device != x.device or routing_weights.device != x.device:
        raise ValueError("Routing data and tokens must be on the same device")
    if ep_group is None or capacity <= 0 or capacity % 2:
        raise ValueError("An EP group and a positive even peer capacity are required")
    if len(fc1_weights) == 0 or len(fc1_weights) != len(fc2_weights):
        raise ValueError("Expected one FC1 and FC2 matrix per local expert")
    weights = (*fc1_weights, *fc2_weights)
    if weight_gate is None:
        weight_gate = expert_weight_gate(weights)
    return DirectPipelinedExperts.apply(
        x, expert_ids, routing_weights, ep_group, capacity, 2, len(fc1_weights),
        schedule, weight_gate, *weights,
    )


def close_zero_cta_workspaces():
    """Collectively release native training windows before group destruction."""
    from ._mega_moe_ppu.pccl_zero_cta import close_workspaces

    close_workspaces()

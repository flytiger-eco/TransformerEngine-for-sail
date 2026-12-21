# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""PPU MegaMoE training with routed BF16/FP8 and optional shared/latent experts."""

from ctypes import c_float
from functools import lru_cache
import math
import os
import sys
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


def _rtc_forward(
    x: Tensor, ids: Tensor, probs: Tensor, fc1: list[Tensor], fc2: list[Tensor], ep_group: str
) -> Tensor:
    if x.is_cuda:
        _show_replay_hint()
    if ep_group and x.is_cuda:
        from ._mega_moe_peer import peer_forward

        output = peer_forward(x, ids, probs, fc1, fc2, ep_group)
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


def _forward_shape(x, ids, probs, fc1, fc2, ep_group):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _backward_shapes(dy, x, ids, probs, fc1, fc2, ep_group):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(probs, memory_format=torch.contiguous_format),
        [torch.empty_like(w, memory_format=torch.contiguous_format) for w in fc1],
        [torch.empty_like(w, memory_format=torch.contiguous_format) for w in fc2],
    )


def _save_inputs(ctx, inputs, output):
    x, ids, probs, fc1, fc2, ctx.ep_group = inputs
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
        return dx, None, dp, dw1, dw2, None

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


def _validate_inputs(x, expert_ids, routing_weights, fc1_weights, fc2_weights, dtype, *, hidden=None, fp8=False):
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
    hidden = x.size(1) if hidden is None else hidden
    if fc2_weights[0].ndim != 2:
        raise ValueError("FC2 weight must be [H,I]")
    if fp8 and x.is_cuda:
        return tex._mega_moe_fp8_check_weights(x, fc1_weights, fc2_weights, hidden)
    intermediate = fc2_weights[0].size(1)
    for w1, w2 in zip(fc1_weights, fc2_weights):
        if w1.shape != (2 * intermediate, hidden) or w2.shape != (hidden, intermediate):
            raise ValueError("FC1 and FC2 weights must have shapes [2I,H] and [H,I]")
        if any(w.dtype != dtype or w.device != x.device for w in (w1, w2)):
            raise ValueError("expert weights must have the same dtype and device as x")


def _weight_grad_buffers(buffers, accumulate, weights, protected):
    """Validate external destinations without synchronizing or writing a tensor."""
    if buffers is None and accumulate is False:
        return None, True
    invalid = ((), (), False)
    try:
        # Only a native bool is accepted for this collective policy flag.
        if type(accumulate) is not bool or not torch.is_grad_enabled() or len(buffers) != 2:  # pylint: disable=unidiomatic-typecheck
            return invalid, False
        first, second = tuple(buffers[0]), tuple(buffers[1])
        targets = first + second
        if len(first) != len(weights[0]) or len(second) != len(weights[1]):
            return invalid, False
        if not tex._mega_moe_valid_grad_buffers(
            targets, (*weights[0], *weights[1]), tuple(t for t in protected if t is not None)
        ):
            return invalid, False
        return (first, second, accumulate), True
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError):
        return invalid, False


def _prepare_fc1(x, fc1_weights, fc2_weights, group, aligned):
    """Queue this step's FP8 conversion before route setup on an eligible EP8 rank."""
    if not (aligned and torch.is_grad_enabled() and group is not None and group.size() == 8):
        return None
    h, width = x.size(1), fc2_weights[0].size(1)
    if (h <= 0 or h % 512 or not 512 <= width <= 16384 or width % 128
            or len(fc1_weights) > 128 or 2 * width * h >= 2**31 or h // 128 > 65535):
        return None
    from ._mega_moe_fp8 import _compact_layout, _weights

    with torch.no_grad():
        packed = _compact_layout(h, width, len(fc1_weights), x.size(0))
        return _weights(fc1_weights, aligned=True, pack=1 if packed else 0), packed


def _run_mega_moe(
    x, expert_ids, routing_weights, fc1_weights, fc2_weights, ep_group, dtype, forward, *, fp8=False,
    activation=(False, 4.0, 25.0),
    residual=None,
    shared_inputs=None,
    validated=False,
    fp8_weights=None,
    weight_grad_buffers=None,
    grad_buffers_valid=True,
    inline_fc1=None,
    aligned=None,
    checkpoint_routes=None,
):
    if not validated:
        aligned = _validate_inputs(
            x, expert_ids, routing_weights, fc1_weights, fc2_weights, dtype, fp8=fp8,
        )
        if fp8 and fp8_weights is None:
            inline_fc1 = _prepare_fc1(x, fc1_weights, fc2_weights, ep_group, aligned)
    weights_valid = True
    if fp8_weights is not None:
        from ._mega_moe_fp8 import _PreparedWeights

        weights_valid = (fp8 and isinstance(fp8_weights, _PreparedWeights)
                         and fp8_weights.matches(fc1_weights, fc2_weights))
    if (
        not torch.compiler.is_compiling()
        and not is_fake(x)
        and ep_group is not None
        and ep_group.size() in (8, 16, 32, 64)
        and x.is_cuda
    ):
        from ._mega_moe_peer import _peer_supported, _workspace

        with torch.cuda.device(x.device):
            state = _workspace(ep_group)
            if _peer_supported(ep_group, x.device) and state.training_supported:
                stream = torch.cuda.current_stream(x.device)
                if state.fused is not None:
                    stream.wait_event(state.fused.done)
                if state.done is not None:
                    stream.wait_event(state.done)
                # Every eager mode joins the routing header gather, including
                # fallback ranks. It also validates precision and shared/SiTU
                # policy before any mode-specific payload is published.
                from ._mega_moe_train import training_forward

                # The route kernels read storage directly. Keep the score edge
                # in autograd by resolving views before the no-grad route setup.
                if fp8:
                    expert_ids = expert_ids.resolve_neg()
                    routing_weights = routing_weights.resolve_neg()
                output = training_forward(
                    x, expert_ids, routing_weights, fc1_weights, fc2_weights, ep_group, fp8=fp8,
                    activation=activation, residual=residual, shared_inputs=shared_inputs,
                    fp8_weights=fp8_weights, inline_fc1=inline_fc1,
                    aligned=aligned, admission=(dtype == torch.bfloat16, torch.is_grad_enabled(), weights_valid),
                    weight_grad_buffers=weight_grad_buffers, grad_buffers_valid=grad_buffers_valid,
                    checkpoint_routes=checkpoint_routes,
                )
                if output is not None:
                    return output
    if fp8 or activation[0] or residual is not None or shared_inputs is not None or weight_grad_buffers is not None:
        raise NotImplementedError(
            "Native FP8 MegaMoE requires supported eager PPU0015 peer training "
            "with EP8/16/32/64 and top-k6/8/10/16"
        )
    return forward(
        x,
        expert_ids,
        routing_weights,
        list(fc1_weights),
        list(fc2_weights),
        "" if ep_group is None else ep_group.group_name,
    )


def pack_mega_moe_routes(probs: Tensor, routing_map: Tensor, topk: int):
    """Convert dense router outputs to MegaMoE expert IDs and routing weights.

    Both inputs have shape [tokens, experts]. The boolean routing map determines
    selection, even for zero scores. Return the first topk selected columns in
    ascending expert order and pad missing slots with ID -1 and weight zero.
    Gradients flow only to the retained entries in the FP32 probability matrix.
    """
    if (not probs.is_cuda or probs.device != routing_map.device
            or probs.dtype != torch.float32 or routing_map.dtype != torch.bool
            or probs.ndim != 2 or probs.shape != routing_map.shape):
        raise ValueError("Expected FP32 probabilities and a matching boolean mask on one PPU")
    if (type(topk) is not int or topk not in (6, 8, 10, 16)
            or probs.size(1) not in (128, 256, 512) or probs.numel() >= 2**31):
        raise ValueError("Expected 128/256/512 experts, topk 6/8/10/16 and fewer than 2**31 entries")
    from ._mega_moe_train_route import _SelectedRoutes

    return _SelectedRoutes.apply(probs.resolve_neg().contiguous(), routing_map.contiguous(), topk)


def create_mega_moe_checkpoint_routes(ep_group, *, weight_cache_bytes: int = 0):
    """Create per-step route storage for deterministic EP8 activation recomputation.

    Pass the same object to each no-grad forward and its reentrant recomputation.
    All ranks must call verify() once after backward, before consuming gradients.
    Discard the update if verification fails.

    A positive weight_cache_bytes limits the per-rank FP8 payload retained
    between passes by this object. A layer that fits quantizes both weight
    layouts during its initial forward. Replay consumes them once. Other
    layers quantize again on replay. The default retains only route metadata.
    Use version-tracked parameters and never update their storage between
    passes (including via .data). Explicit fp8_weights take precedence.
    """
    from ._mega_moe_train_route import CheckpointRoutes

    if ep_group is None or ep_group.size() != 8:
        raise ValueError("Checkpoint route reuse requires EP8")
    if type(weight_cache_bytes) is not int or weight_cache_bytes < 0:
        raise ValueError("weight_cache_bytes must be a nonnegative integer")
    return CheckpointRoutes(ep_group, weight_cache_bytes)


def quantize_mega_moe_weights(
    fc1_weights: Sequence[Tensor], fc2_weights: Sequence[Tensor], *, cache_transposes: bool = True
):
    """Prepare version-checked native FP8 weights outside the MegaMoE call.

    Return an opaque handle for ``fp8_weights=`` on ``fp8_mega_moe`` or
    ``mega_moe_training(compute='fp8')``. Reuse it across forwards/microbatches
    while the same BF16 parameters are unchanged; prepare a new handle after
    each optimizer update or parameter replacement. Version-tracked in-place
    updates are checked collectively before entering the peer kernels. Writes
    through ``.data`` or external storage bypass version tracking and require
    explicit refresh by the caller. Gradients still target the original BF16
    parameters. Cross-stream uses wait for preparation automatically.

    By default this eager PPU operation allocates both weight orientations.
    Measure it separately when reporting prequantized-operator latency.
    With ``cache_transposes=False``, retain one FP8 orientation and both scale
    layouts. Large expert matrices can share a packed layout across directions.
    Other shapes transpose the quantized bytes during backward without requantizing.
    """
    from ._mega_moe_fp8 import _PreparedWeights

    return _PreparedWeights(fc1_weights, fc2_weights, cache_transposes=cache_transposes)


def fp8_mega_moe(
    x: Tensor,
    expert_ids: Tensor,
    routing_weights: Tensor,
    fc1_weights: Sequence[Tensor],
    fc2_weights: Sequence[Tensor],
    *,
    ep_group: Optional[torch.distributed.ProcessGroup] = None,
    fp8_weights=None,
    activation: str = "silu",
    activation_beta: float = 4.0,
    activation_linear_beta: Optional[float] = 25.0,
) -> Tensor:
    """Native blockwise E4M3 MegaMoE with BF16 parameters and gradients.

    FC1 and FC2 dgrad dispatch FP8 rows and block scales from a quantized
    source buffer before projection. FC2 and FC1 dgrad return BF16
    route outputs directly. Saved FP8 operands feed FP8 weight-gradient GEMMs
    with FP32 accumulation. By default BF16 expert weights are refreshed each
    forward. Pass ``fp8_weights=quantize_mega_moe_weights(w1, w2)`` to prepare
    them outside the call and reuse them until the parameters change. Router
    probabilities multiply SwiGLU before FC2, as in BF16.

    Requires the eager peer training runtime, EP8/16/32/64 in one physical peer
    domain, top-k 6/8/10/16, H divisible by 512, I divisible by 128 with I >= 512,
    and native split gate/up weights. A rank can own up to 128 experts at EP8
    or 64 experts at larger EP sizes. The maximum token count across ranks
    must reach 2,048 (1,024 for top-6). Selected EP8 shapes support 512 tokens.
    This explicit precision policy rejects unsupported shapes. Graph capture,
    torch.compile and higher-order derivatives are unsupported.
    """
    if torch.compiler.is_compiling() or is_fake(x):
        raise NotImplementedError("Native FP8 MegaMoE requires eager tensors")
    if x.is_cuda:
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                raise NotImplementedError("Native FP8 MegaMoE does not support graph capture")
    return _run_mega_moe(
        x.resolve_neg().contiguous(),
        expert_ids,
        routing_weights,
        fc1_weights,
        fc2_weights,
        ep_group,
        torch.bfloat16,
        None,
        fp8=True,
        fp8_weights=fp8_weights,
        activation=_activation_options(activation, activation_beta, activation_linear_beta),
    )


def bf16_mega_moe(
    x: Tensor,
    expert_ids: Tensor,
    routing_weights: Tensor,
    fc1_weights: Sequence[Tensor],
    fc2_weights: Sequence[Tensor],
    *,
    ep_group: Optional[torch.distributed.ProcessGroup] = None,
) -> Tensor:
    """Apply routed BF16 SwiGLU experts and return BF16 [tokens, hidden].

    The input is [T,H]. Global expert IDs (int32) and routing weights (float32)
    are [T,K]. ID -1 skips a slot. Each rank supplies an equal number of experts
    in contiguous group-rank order, with FC1 [2I,H] (gate then up) and FC2 [H,I].
    Multiply SwiGLU by the routing weight before FC2. Accumulate the returned
    routes in FP32. Shared experts are caller-owned. ep_group=None is local.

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


def _activation_options(activation, beta, linear_beta):
    if activation not in ("silu", "situ"):
        raise ValueError("MegaMoE activation must be 'silu' or 'situ'")
    # FP32 rounds half the smallest subnormal to zero, including the tie.
    fp32_zero_cutoff = 2.0**-150
    beta = float(beta)
    if not fp32_zero_cutoff < beta <= 3.4e38:
        raise ValueError("SiTU beta must be finite and positive in FP32")
    cap = 0.0 if linear_beta is None else float(linear_beta)
    if linear_beta is not None and not fp32_zero_cutoff < cap <= 3.4e38:
        raise ValueError("SiTU linear_beta must be None or finite and positive in FP32")
    # Peer admission compares FP32 values. Use the same precision for
    # native activation selection so all ranks take the same backward barriers.
    return activation == "situ", c_float(beta).value, c_float(cap).value


@lru_cache(maxsize=None)
def _shared_expert_stream(device):
    return torch.cuda.Stream(device=device)


def mega_moe_training(
    x: Tensor,
    expert_ids: Tensor,
    routing_weights: Tensor,
    fc1_weights: Sequence[Tensor],
    fc2_weights: Sequence[Tensor],
    *,
    ep_group: Optional[torch.distributed.ProcessGroup] = None,
    compute: str = "fp8",
    fp8_weights=None,
    weight_grad_buffers=None,
    accumulate: bool = False,
    round_wgrad_to_bf16: bool = False,
    checkpoint_routes=None,
    activation: str = "silu",
    activation_beta: float = 4.0,
    activation_linear_beta: Optional[float] = 25.0,
    latent_down_weight: Optional[Tensor] = None,
    latent_up_weight: Optional[Tensor] = None,
    latent_norm_weight: Optional[Tensor] = None,
    norm_eps: float = 1.0e-5,
    shared_fc1_weight: Optional[Tensor] = None,
    shared_fc2_weight: Optional[Tensor] = None,
    shared_gate_weight: Optional[Tensor] = None,
    overlap_shared: Optional[bool] = None,
    fuse_shared: bool = True,
    fuse_shared_gemm: bool = False,
) -> Tensor:
    """Eager routed training with optional latent and source-local shared experts.

    Latent weights are [L,H] and [H,L]. Apply optional weighted RMSNorm to the
    combined routed [T,L] result, then project back to H. Shared weights are
    [2J,H] and [H,J]; they operate on the original x and are replicated across EP.
    An optional [1,H] shared gate multiplies the shared output by sigmoid(xW.T).
    Replicated parameter gradients are LOCAL contributions; the caller must
    reduce them across EP token shards and any data-parallel replicas, including
    latent/norm parameters. This entry does not perform that parameter reduction.
    Routing weights are caller supplied and include any router scaling factor.

    ``activation='situ'`` computes beta*tanh(g/beta)*sigmoid(g) times
    linear_beta*tanh(u/linear_beta); None disables the up cap. The same activation
    applies to shared experts. Shared/latent matrices stay BF16 under FP8 routed
    compute, including under caller autocast. By default only non-latent shared
    experts use a separate stream; overlap_shared explicitly overrides this. The
    latent-up addmm epilogue merges shared output without a separate output add.
    Without latent projections, fuse_shared merges shared output into routed
    combine, preserving its BF16 rounding boundary. False provides an unfused
    comparison. Both shared and routed backward branches are ready at the merge.
    ``fuse_shared_gemm=True`` additionally pairs the four BF16 shared projections
    with the corresponding routed FP8 kernels. It requires shared experts and
    fuse_shared.
    Latent experts keep separate shared and routed outputs until RMSNorm and
    the latent-up addmm. Shared parameter gradients remain
    source-local BF16 GEMMs, optionally overlapped with the routed backward.
    With compute='fp8', ``fp8_weights`` can hold explicitly prequantized routed
    weights; refresh it after each parameter update. Shared/latent weights stay
    BF16 and are not part of that handle.
    ``checkpoint_routes`` accepts the result of ``create_mega_moe_checkpoint_routes``.
    All ranks must use the same policy and verify the routes before consuming
    gradients. Scores are always read from the current pass.

    ``round_wgrad_to_bf16=True`` preserves the BF16 autograd gradient boundary
    on direct FP32 overwrite. Only request it for fresh, exclusively owned
    gradient buffers on a supported EP8 geometry with T <= 8192.
    For latent MoE, only routed expert gradients are written directly.
    Shared and latent projections remain in the ordinary autograd graph.
    This does not run parameter gradient hooks or perform gradient reduction.

    ``weight_grad_buffers=(fc1_grads, fc2_grads)`` supplies independent contiguous
    BF16 or FP32 routed-expert destinations. Backward overwrites them by default;
    ``accumulate=True`` adds to their existing values. They must not require grad
    or overlap inputs, parameters, or each other, and their metadata must remain
    unchanged until backward completes. Routed parameter ``.grad`` fields are
    not populated in this mode; their autograd hooks may receive None. The caller
    owns gradient-ready notification, reductions and optimizer integration. Shared
    and latent parameters retain their normal autograd gradients.
    First-order eager training only, within the routed entry's supported domain.
    """
    if torch.compiler.is_compiling() or is_fake(x):
        raise NotImplementedError("MegaMoE training requires eager tensors")
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2:
        raise ValueError("MegaMoE training requires BF16 PPU x with shape [T,H]")
    with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
        if torch.cuda.is_current_stream_capturing():
            raise NotImplementedError("MegaMoE training does not support graph capture")
        if compute != "fp8":
            raise ValueError("MegaMoE training compute must be 'fp8'")
        options = _activation_options(activation, activation_beta, activation_linear_beta)
        if not math.isfinite(norm_eps) or norm_eps <= 0:
            raise ValueError("RMSNorm epsilon must be finite and positive")
        latent = latent_down_weight is not None
        shared = shared_fc1_weight is not None
        if fuse_shared_gemm and (not shared or not fuse_shared):
            raise ValueError("Shared GEMM fusion requires shared experts and fuse_shared")
        if latent != (latent_up_weight is not None):
            raise ValueError("Both latent projection weights are required")
        if shared != (shared_fc2_weight is not None):
            raise ValueError("Both shared expert weights are required")
        if latent_norm_weight is not None and not latent:
            raise ValueError("Latent RMSNorm requires latent projections")
        if shared_gate_weight is not None and (not shared or shared_gate_weight.shape != (1, x.size(1))):
            raise ValueError("Shared gate requires shared experts and shape [1,H]")
        h = x.size(1)
        if latent:
            if (latent_down_weight.ndim != 2 or latent_down_weight.size(1) != h
                    or latent_up_weight.shape != (h, latent_down_weight.size(0))):
                raise ValueError("Latent weights must have shapes [L,H] and [H,L]")
            if latent_norm_weight is not None and latent_norm_weight.shape != (latent_down_weight.size(0),):
                raise ValueError("Latent norm weight must have shape [L]")
        if shared:
            if (shared_fc1_weight.ndim != 2 or shared_fc2_weight.ndim != 2
                    or shared_fc2_weight.size(0) != h
                    or shared_fc1_weight.shape != (2 * shared_fc2_weight.size(1), h)):
                raise ValueError("Shared weights must have shapes [2J,H] and [H,J]")
            if fuse_shared_gemm and (h <= 0 or shared_fc2_weight.size(1) <= 0
                                    or h % 128 or shared_fc2_weight.size(1) % 128):
                raise ValueError("Shared GEMM fusion requires positive widths divisible by 128")
        for weight in (latent_down_weight, latent_up_weight, latent_norm_weight,
                       shared_fc1_weight, shared_fc2_weight, shared_gate_weight):
            if weight is not None and (weight.device != x.device or weight.dtype != x.dtype):
                raise ValueError("Latent/shared weights must match x dtype and device")
        aligned = _validate_inputs(
            x, expert_ids, routing_weights, fc1_weights, fc2_weights, torch.bfloat16, fp8=True,
            hidden=latent_down_weight.size(0) if latent else h,
        )
        replayable = not fuse_shared_gemm and (latent or not shared)
        if checkpoint_routes is not None and torch.is_grad_enabled():
            cached = checkpoint_routes.take_weights(fc1_weights, fc2_weights)
            if fp8_weights is None:
                fp8_weights = cached
        inline_fc1 = None
        # For short EP8 projections, issue both conversions after the
        # route summary copy so the host can continue preparing the route.
        defer_weights = (
            checkpoint_routes is None and h == 2048 and expert_ids.size(1) == 8
            and (fc2_weights[0].size(1), len(fc1_weights)) in ((512, 32), (768, 16))
            and 2048 <= x.size(0) <= 8192 and ep_group is not None and ep_group.size() == 8
        )
        if not latent and not fuse_shared_gemm and fp8_weights is None and not defer_weights:
            inline_fc1 = _prepare_fc1(x, fc1_weights, fc2_weights, ep_group, aligned)
        grad_buffers, buffers_valid = _weight_grad_buffers(
            weight_grad_buffers, accumulate, (fc1_weights, fc2_weights),
            (x, expert_ids, routing_weights, *fc1_weights, *fc2_weights,
             latent_down_weight, latent_up_weight, latent_norm_weight,
             shared_fc1_weight, shared_fc2_weight, shared_gate_weight),
        )
        if round_wgrad_to_bf16 is not False:
            from ._mega_moe_train_route import _ep8_shape
            buffers_valid = (
                buffers_valid and round_wgrad_to_bf16 is True and grad_buffers is not None
                and not accumulate and not fuse_shared_gemm and (latent or not shared)
                and ep_group is not None and ep_group.size() == 8
                and _ep8_shape(
                    latent_down_weight.size(0) if latent else h,
                    fc2_weights[0].size(1), len(fc1_weights), expert_ids.size(1),
                )
                and x.size(0) <= 8192
                and all(g.dtype == torch.float32 for family in grad_buffers[:2] for g in family)
            )
            if buffers_valid:
                grad_buffers = (*grad_buffers, True)
        from ._mega_moe_train import _GatedActivation, _SharedGateLinear
        from torch.nn import functional as F

        if checkpoint_routes is not None and not replayable:
            buffers_valid = False
        x = x.resolve_neg().contiguous()
        if shared:
            shared_fc1_weight = shared_fc1_weight.resolve_neg()
            shared_fc2_weight = shared_fc2_weight.resolve_neg()
            if shared_gate_weight is not None:
                shared_gate_weight = shared_gate_weight.resolve_neg()
        routed_input = F.linear(x, latent_down_weight) if latent else x  # pylint: disable=not-callable
        if latent and checkpoint_routes is not None and fp8_weights is None:
            inline_fc1 = _prepare_fc1(routed_input, fc1_weights, fc2_weights, ep_group, aligned)
        if fuse_shared_gemm:
            output = _run_mega_moe(
                routed_input, expert_ids, routing_weights, fc1_weights, fc2_weights,
                ep_group, torch.bfloat16, None, fp8=True, activation=options, validated=True, aligned=aligned,
                fp8_weights=fp8_weights,
                weight_grad_buffers=grad_buffers, grad_buffers_valid=buffers_valid,
                checkpoint_routes=checkpoint_routes,
                shared_inputs=(x, shared_fc1_weight, shared_fc2_weight, shared_gate_weight,
                               not latent if overlap_shared is None else overlap_shared, latent),
            )
            if not latent:
                return output
            routed_output, shared_output = output
            if latent_norm_weight is not None:
                routed_output = F.rms_norm(routed_output, (routed_output.size(1),), latent_norm_weight, norm_eps)
            return torch.addmm(shared_output, routed_output, latent_up_weight.T)
        main = torch.cuda.current_stream(x.device)
        overlap = not latent if overlap_shared is None else overlap_shared
        background = _shared_expert_stream(x.device) if shared and overlap else main
        if background != main:
            background.wait_stream(main)
            for tensor in (x, shared_fc1_weight, shared_fc2_weight):
                tensor.record_stream(background)
            if shared_gate_weight is not None:
                shared_gate_weight.record_stream(background)
        shared_output = None
        shared_gate = None
        # Keep the shared forward on its stream. With a fused residual the
        # routed backward can launch the independent shared gradients itself.
        parallel = shared and not latent and fuse_shared and overlap
        # In latent MoE, only FC1 needs to precede the routed work. Scheduling
        # the remaining shared branch later also makes its backward ready earlier.
        delay_shared = latent and shared and background != main

        def finish_shared(z):
            y = _GatedActivation.apply(z, options)  # pylint: disable=not-callable
            output = F.linear(y, shared_fc2_weight)  # pylint: disable=not-callable
            gate = None
            if shared_gate_weight is not None:
                gate = _SharedGateLinear.apply(x, shared_gate_weight)
                if latent or not fuse_shared:
                    output = output * torch.sigmoid(gate)
                    gate = None
            return output, gate, y

        # Queue the EP8 route and both online weight layouts before shared
        # work can occupy the CUs needed to publish the route summary.
        defer_shared = (parallel and aligned and ep_group is not None and ep_group.size() == 8
                        and fp8_weights is None and 2048 <= x.size(0) <= 8192)

        def project_shared():
            with torch.cuda.stream(background), torch.no_grad():
                z = F.linear(x, shared_fc1_weight)  # pylint: disable=not-callable
                output, gate, y = finish_shared(z)
                return output, background.record_event(), gate, z, y

        try:
            if shared and not defer_shared:
                with torch.cuda.stream(background), torch.set_grad_enabled(
                    torch.is_grad_enabled() and not parallel
                ):
                    z = F.linear(x, shared_fc1_weight)  # pylint: disable=not-callable
                    if not delay_shared:
                        shared_output, shared_gate, y = finish_shared(z)
            if shared and not latent and fuse_shared:
                inputs = None
                if parallel:
                    inputs = (x, shared_fc1_weight, shared_fc2_weight, shared_gate_weight, True, False)
                if defer_shared:
                    residual = project_shared
                else:
                    ready = background.record_event() if background != main else None
                    residual = (shared_output, ready, shared_gate)
                    if parallel:
                        residual += (z, y)
                return _run_mega_moe(
                    x, expert_ids, routing_weights, fc1_weights, fc2_weights,
                    ep_group, torch.bfloat16, None, fp8=True, activation=options,
                    residual=residual, shared_inputs=inputs, validated=True, aligned=aligned,
                    checkpoint_routes=checkpoint_routes,
                    fp8_weights=fp8_weights, inline_fc1=inline_fc1,
                    weight_grad_buffers=grad_buffers, grad_buffers_valid=buffers_valid,
                )
            routed_output = _run_mega_moe(
                routed_input, expert_ids, routing_weights, fc1_weights, fc2_weights,
                ep_group, torch.bfloat16, _bf16_forward, fp8=True,
                activation=options, validated=True, aligned=aligned,
                fp8_weights=fp8_weights, inline_fc1=inline_fc1,
                weight_grad_buffers=grad_buffers, grad_buffers_valid=buffers_valid,
                checkpoint_routes=checkpoint_routes,
            )
            if delay_shared:
                with torch.cuda.stream(background):
                    shared_output, _, _ = finish_shared(z)
            if latent_norm_weight is not None:
                routed_output = F.rms_norm(routed_output, (routed_output.size(1),), latent_norm_weight, norm_eps)
            if shared and background != main:
                main.wait_stream(background)
                shared_output.record_stream(main)
            if latent:
                if shared and fuse_shared:
                    return torch.addmm(shared_output, routed_output, latent_up_weight.T)
                routed_output = F.linear(routed_output, latent_up_weight)  # pylint: disable=not-callable
            return routed_output + shared_output if shared else routed_output
        except Exception:
            # A failed routed launch must still join outstanding reads of x and
            # shared weights before the caller can reuse them on its stream.
            if background != main:
                main.wait_stream(background)
            raise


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

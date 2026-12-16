# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Public interface for optional fused MoE transport, independent of the expert MLP."""

from __future__ import annotations

import os
from enum import Enum
from typing import NamedTuple

import torch
import torch.distributed as dist


class TransportFallback(Enum):
    """Collective decision to run the caller's regular transport on every rank."""

    DISABLED = "disabled"
    UNSUPPORTED = "unsupported"
    SHORT_BATCH = "short_batch"
    UNPROFITABLE = "unprofitable"


class DispatchResult(NamedTuple):
    """Expert-major activations, CPU int64 counts, FP32 weights and a single-use handle."""

    tokens: torch.Tensor
    tokens_per_expert: torch.Tensor
    probs: torch.Tensor
    handle: object


class _Handle:
    """Keep per-call routing metadata, without retaining activations or a backward graph."""

    __slots__ = ("context", "owner", "sequence")

    def __init__(self, owner, sequence, context):
        self.owner = owner
        self.sequence = sequence
        self.context = context


class FusedMoETransport:
    """Transport BF16 tokens and routing weights on an intra-node SAIL EP8 group.

    Use :meth:`try_create` once per group. All ranks must call the same operations
    in the same order, including backward on ranks receiving zero expert rows.
    The caller runs the experts and applies the returned weights exactly once.
    """

    API_VERSION = 1

    def __init__(self, group, device, backend, auto):
        self._group = group
        self._device = device
        self._backend = backend
        self._auto = auto
        self._sequence = 0

    @staticmethod
    def is_supported(*, device, num_experts, top_k, hidden_size, dtype, ep_size):
        """Local build and shape check. Group topology is verified by try_create."""
        if (ep_size, num_experts, top_k, hidden_size, dtype) != (8, 256, 8, 2048, torch.bfloat16):
            return False
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            return False
        import transformer_engine_torch as tex

        if not (
            getattr(tex, "sail_ep8_available", lambda: False)()
            and torch.device(device).index in (None, torch.cuda.current_device())
            and torch.cuda.get_device_capability(device) == (8, 9)
        ):
            return False
        # Inspect the APIs needed by our planner before entering the topology
        # collective. A missing optional dependency on one rank vetoes the group.
        try:
            import torch.distributed._symmetric_memory as symm
            import triton.language as tl
        except ImportError:
            return False
        return all(hasattr(tl, op) for op in ("histogram", "gather", "sort")) and all(
            hasattr(symm, op) for op in ("empty", "rendezvous", "get_backend")
        )

    @staticmethod
    def is_profitable(*, min_tokens, max_tokens):
        """Conservative auto policy for per-rank source lengths. No runtime profiling."""
        return min_tokens == max_tokens == 8192

    @classmethod
    def try_create(
        cls, *, ep_group, device, num_experts, top_k, hidden_size, dtype, mode=None
    ) -> FusedMoETransport | TransportFallback:
        """Collectively select a backend before the first batch.

        Explicit mode overrides NVTE_MOE_FUSED_DISPATCH. "0" (default) disables,
        "auto" permits fallback and "1" requires the backend. Even disabled ranks
        join the initialization handshake to detect mismatched settings.
        """
        if mode is None:
            mode = os.getenv("NVTE_MOE_FUSED_DISPATCH", "0")
        config = (mode, num_experts, top_k, hidden_size, str(dtype), cls.API_VERSION)
        supported = mode in ("auto", "1") and cls.is_supported(
            device=device,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            dtype=dtype,
            ep_size=ep_group.size(),
        )
        reports = [None] * ep_group.size()
        dist.all_gather_object(reports, (config, supported), group=ep_group)
        if any(other != config for other, _ in reports):
            raise ValueError("Inconsistent MoE transport configuration across EP ranks")
        if mode == "0":
            return TransportFallback.DISABLED
        if mode not in ("auto", "1"):
            raise ValueError("NVTE_MOE_FUSED_DISPATCH must be 0, auto or 1")
        if all(ready for _, ready in reports):
            from ._mega_moe_peer import _peer_supported

            current = torch.device("cuda", torch.cuda.current_device())
            if _peer_supported(ep_group, current):
                from . import _sail_ep

                return cls(ep_group, current, _sail_ep, mode == "auto")
        if mode == "1":
            raise RuntimeError("Fused MoE transport requires a supported intra-node SAIL EP8 group")
        return TransportFallback.UNSUPPORTED

    def try_dispatch(self, tokens, *, routing_map, probs) -> DispatchResult | TransportFallback:
        """Pack [T,2048] tokens using a bool mask and FP32 probabilities [T,256].

        A fallback is safe only before publishing peer data. Invalid inputs and
        failures after selection propagate to the caller.
        """
        result = self._backend.dispatch(
            tokens, probs, routing_map, self._group, self._device, self._auto
        )
        if isinstance(result, TransportFallback):
            if not self._auto:
                raise RuntimeError(f"Required fused MoE transport unavailable ({result.value})")
            return result
        packed, counts, weights, context = result
        self._sequence += 1
        return DispatchResult(packed, counts, weights, _Handle(self, self._sequence, context))

    def combine(self, expert_output, *, handle) -> torch.Tensor:
        """Sum already-weighted BF16 expert rows, consuming a successful dispatch handle."""
        valid = (
            isinstance(handle, _Handle)
            and handle.owner is self
            and handle.context is not None
            and isinstance(expert_output, torch.Tensor)
            and expert_output.layout == torch.strided
            and expert_output.dtype == torch.bfloat16
            and expert_output.device == self._device
            and expert_output.shape == (handle.context[0].numel(), 2048)
            and self._device.index == torch.cuda.current_device()
        )
        # One collective checks input, matching autograd participation and the
        # dispatch sequence. Reject on all ranks before entering a peer barrier.
        grad = valid and torch.is_grad_enabled() and expert_output.requires_grad
        sequence = handle.sequence if valid else 0
        modes = torch.tensor(
            [valid and not grad, grad, sequence, -sequence], dtype=torch.int64, device=self._device
        )
        dist.all_reduce(modes, op=dist.ReduceOp.MIN, group=self._group)
        inference, training, low, negative_high = modes.tolist()
        if not (inference or training) or low != -negative_high:
            raise ValueError("Expected matching EP8 handles, BF16 expert rows and backward mode")
        context, handle.context = handle.context, None
        return self._backend.Combine.apply(expert_output, *context)

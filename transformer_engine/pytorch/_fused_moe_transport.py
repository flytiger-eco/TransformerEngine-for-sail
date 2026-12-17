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

    API_VERSION = 2

    def __init__(self, group, device, backend):
        self._group = group
        self._device = device
        self._backend = backend
        self._sequence = 0
        self._vote_stream = None
        self._modes = torch.empty(5, device=device, dtype=torch.int64)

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

    @classmethod
    def try_create(
        cls, *, ep_group, device, num_experts, top_k, hidden_size, dtype, mode=None
    ) -> FusedMoETransport | TransportFallback:
        """Collectively select a backend before the first batch.

        Explicit mode overrides NVTE_MOE_FUSED_TRANSPORT. "0" (default) disables
        both operations and "1" requires them. Even disabled ranks join the
        handshake so a configuration mismatch fails on every rank.
        """
        if mode is None:
            mode = os.getenv("NVTE_MOE_FUSED_TRANSPORT", "0")
        config = (mode, num_experts, top_k, hidden_size, str(dtype), cls.API_VERSION)
        supported = mode == "1" and cls.is_supported(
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
        if mode != "1":
            raise ValueError("NVTE_MOE_FUSED_TRANSPORT must be 0 or 1")
        if all(ready for _, ready in reports):
            from ._mega_moe_peer import _peer_supported

            current = torch.device("cuda", torch.cuda.current_device())
            if _peer_supported(ep_group, current):
                from . import _sail_ep

                with _sail_ep.initialize(ep_group, current) as stream:
                    transport = cls(ep_group, current, _sail_ep)
                    transport._vote_stream = stream
                    return transport
        raise RuntimeError("Fused MoE transport requires a supported intra-node SAIL EP8 group")

    def try_dispatch(self, tokens, *, routing_map, probs) -> DispatchResult:
        """Pack [T,2048] tokens using a bool mask and FP32 probabilities [T,256]."""
        packed, counts, weights, context = self._backend.dispatch(
            tokens, probs, routing_map, self._group, self._device
        )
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
        # Allocate the reduction output before the collective. Report allocation
        # failure in the same vote, without allocating another device tensor.
        out = None
        modes = self._modes
        try:
            if valid:
                expert_output = expert_output.contiguous()
                if expert_output.data_ptr() % 16:
                    expert_output = expert_output.clone()
                out = expert_output.new_empty((handle.context[1].tokens, 2048))
        except torch.OutOfMemoryError:
            # No output was allocated. Report the failure in the same collective.
            out = None
        # Only the validation result is needed on the host. Keep the input
        # and output on the caller stream, independent of this small vote.
        with torch.cuda.stream(self._vote_stream):
            if valid and out is None:
                modes.fill_(-1)
            else:
                try:
                    modes.copy_(
                        torch.tensor(
                            [valid and not grad, grad, sequence, -sequence, 0],
                            dtype=torch.int64,
                            device="cpu",
                        )
                    )
                except torch.OutOfMemoryError:
                    modes.fill_(-1)
            dist.all_reduce(modes, op=dist.ReduceOp.MIN, group=self._group)
            inference, training, low, negative_high, failure = modes.tolist()
        if failure:
            raise torch.OutOfMemoryError("An EP rank could not allocate the combine output")
        if out is None or not (inference or training) or low != -negative_high:
            raise ValueError("Expected matching EP8 handles, BF16 expert rows and backward mode")
        context, handle.context = handle.context, None
        return self._backend.Combine.apply(expert_output, *context, out)

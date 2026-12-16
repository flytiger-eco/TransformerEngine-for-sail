# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Transport policy and handle checks without a PPU or distributed launch."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from transformer_engine.pytorch._fused_moe_transport import (
    DispatchResult,
    FusedMoETransport,
    TransportFallback,
)


@pytest.fixture
def create(monkeypatch):
    """Emulate one collective at initialization, with no hardware backend."""
    group = SimpleNamespace(size=lambda: 8)

    def try_create(mode=None, *, peer=None):
        def gather(reports, local, group):
            reports[:] = [local] * group.size()
            if peer is not None:
                reports[-1] = peer(*local)

        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
        return FusedMoETransport.try_create(
            ep_group=group,
            device="cpu",
            num_experts=256,
            top_k=8,
            hidden_size=2048,
            dtype=torch.bfloat16,
            mode=mode,
        )

    return try_create


def test_modes(create, monkeypatch):
    monkeypatch.delenv("NVTE_MOE_FUSED_DISPATCH", raising=False)
    assert create() is TransportFallback.DISABLED
    monkeypatch.setenv("NVTE_MOE_FUSED_DISPATCH", "auto")
    assert create() is TransportFallback.UNSUPPORTED
    assert create(mode="0") is TransportFallback.DISABLED
    with pytest.raises(RuntimeError, match="intra-node"):
        create(mode="1")
    with pytest.raises(ValueError, match="NVTE_MOE_FUSED_DISPATCH"):
        create(mode="yes")


def test_unsupported_peer(create, monkeypatch):
    def unsupported(config, supported):
        assert supported
        return config, False

    monkeypatch.setattr(FusedMoETransport, "is_supported", staticmethod(lambda **kwargs: True))
    assert create(mode="auto", peer=unsupported) is TransportFallback.UNSUPPORTED
    with pytest.raises(RuntimeError, match="intra-node"):
        create(mode="1", peer=unsupported)


def test_mismatched_settings(create):
    with pytest.raises(ValueError, match="Inconsistent"):
        create(mode="0", peer=lambda config, ready: (("auto", *config[1:]), ready))


@pytest.mark.parametrize(
    "low, high, expected",
    [(8192, 8192, True), (2048, 2048, False), (8191, 8192, False), (8192, 16384, False)],
)
def test_policy(low, high, expected):
    assert FusedMoETransport.is_profitable(min_tokens=low, max_tokens=high) is expected


@pytest.mark.parametrize("reason", [TransportFallback.SHORT_BATCH, TransportFallback.UNPROFITABLE])
def test_safe_fallback(reason):
    backend = Mock()
    backend.dispatch.return_value = reason
    transport = FusedMoETransport(None, None, backend, auto=True)
    assert transport.try_dispatch(None, routing_map=None, probs=None) is reason
    strict = FusedMoETransport(None, None, backend, auto=False)
    with pytest.raises(RuntimeError, match=reason.value):
        strict.try_dispatch(None, routing_map=None, probs=None)
    backend.dispatch.side_effect = torch.OutOfMemoryError("workspace")
    with pytest.raises(torch.OutOfMemoryError):
        transport.try_dispatch(None, routing_map=None, probs=None)


def test_handle_lifetime(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kw: None)
    backend = Mock()
    rows = torch.empty((2, 2048), dtype=torch.bfloat16)
    route = torch.arange(2)
    backend.dispatch.return_value = (rows, torch.tensor([2]), torch.ones(2), (route, None, None))
    t = FusedMoETransport(None, rows.device, backend, auto=False)
    other = FusedMoETransport(None, rows.device, backend, auto=False)
    batch = t.try_dispatch(None, routing_map=None, probs=None)
    assert isinstance(batch, DispatchResult)
    with pytest.raises(ValueError):
        other.combine(rows, handle=batch.handle)
    with pytest.raises(ValueError):
        t.combine(rows[:1], handle=batch.handle)
    backend.Combine.apply.assert_not_called()
    assert t.combine(rows, handle=batch.handle) is backend.Combine.apply.return_value
    with pytest.raises(ValueError):
        t.combine(rows, handle=batch.handle)
    backend.Combine.apply.assert_called_once_with(rows, route, None, None)

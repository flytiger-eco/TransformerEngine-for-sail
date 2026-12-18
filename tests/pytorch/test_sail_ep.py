# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Transport policy and handle checks without a PPU or distributed launch."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from transformer_engine.pytorch import _fused_moe_transport as transport_module
from transformer_engine.pytorch._fused_moe_transport import (
    DispatchResult,
    FusedMoETransport,
    TransportFallback,
)


@pytest.fixture
def create(monkeypatch):
    """Emulate one collective at initialization, with no hardware backend."""
    store = Mock()
    store.add.return_value = 1
    group = SimpleNamespace(size=lambda: 8, rank=lambda: 0, get_group_store=lambda: store)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "nccl")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(transport_module, "_local_peer", lambda device: ("host", "id", ["id"]))

    def try_create(mode=None, *, peer=None):
        def gather(keys):
            payload = store.set.call_args.args[1]
            reports = [payload] * len(keys)
            if peer is not None:
                reports[-1] = json.dumps(peer(*json.loads(payload))).encode()
            return reports

        store.multi_get.side_effect = gather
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
    monkeypatch.delenv("NVTE_MOE_FUSED_TRANSPORT", raising=False)
    assert create() is TransportFallback.DISABLED
    monkeypatch.setenv("NVTE_MOE_FUSED_TRANSPORT", "1")
    with pytest.raises(RuntimeError, match="intra-node"):
        create()
    assert create(mode="0") is TransportFallback.DISABLED
    monkeypatch.setenv("NVTE_MOE_FUSED_TRANSPORT", "0")
    assert create() is TransportFallback.DISABLED
    with pytest.raises(RuntimeError, match="intra-node"):
        create(mode="1")


@pytest.mark.parametrize("mode", ["auto", "2", "", "true", " 1"])
def test_invalid_mode(create, monkeypatch, mode):
    monkeypatch.setenv("NVTE_MOE_FUSED_TRANSPORT", mode)
    with pytest.raises(ValueError, match="NVTE_MOE_FUSED_TRANSPORT"):
        create()
    with pytest.raises(ValueError, match="NVTE_MOE_FUSED_TRANSPORT"):
        create(mode=mode)


def test_reject_non_sail_sm89(monkeypatch):
    """An sm_89 target alone does not identify a SAIL device."""
    import transformer_engine_torch as tex

    monkeypatch.setattr(tex, "sail_ep8_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    name = Mock(return_value="NVIDIA Ada")
    monkeypatch.setattr(torch.cuda, "get_device_name", name)
    kwargs = dict(num_experts=256, top_k=8, hidden_size=2048, dtype=torch.bfloat16, ep_size=8)
    assert not FusedMoETransport.is_supported(device="cuda", **kwargs)
    name.assert_called_once()
    assert not FusedMoETransport.is_supported(device="cuda:invalid", **kwargs)


def test_unsupported_peer(create, monkeypatch):
    def unsupported(config, supported):
        assert supported
        return config, None

    # Simulate a supported local rank even on hosts without Triton.
    monkeypatch.setattr("transformer_engine.pytorch._sail_ep", Mock(), raising=False)
    monkeypatch.setattr(FusedMoETransport, "is_supported", staticmethod(lambda **kwargs: True))
    with pytest.raises(RuntimeError, match="intra-node"):
        create(mode="1", peer=unsupported)


def test_mismatched_settings(create):
    with pytest.raises(ValueError, match="Inconsistent"):
        create(mode="0", peer=lambda config, ready: (("1", *config[1:]), ready))


def test_dispatch_error():
    backend = Mock()
    transport = FusedMoETransport(None, None, backend)
    backend.dispatch.side_effect = torch.OutOfMemoryError("workspace")
    with pytest.raises(torch.OutOfMemoryError):
        transport.try_dispatch(None, routing_map=None, probs=None)


def test_handle_lifetime(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kw: None)
    backend = Mock()
    rows = torch.empty((2, 2048), dtype=torch.bfloat16)
    route = torch.arange(2)
    plan = SimpleNamespace(tokens=2)
    backend.dispatch.return_value = (rows, torch.tensor([2]), torch.ones(2), (route, plan, None))
    t = FusedMoETransport(None, rows.device, backend)
    other = FusedMoETransport(None, rows.device, backend)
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
    backend.Combine.apply.assert_called_once()
    x, saved, context, _, out = backend.Combine.apply.call_args.args
    assert x is rows and saved is route and context is plan and out.shape == rows.shape

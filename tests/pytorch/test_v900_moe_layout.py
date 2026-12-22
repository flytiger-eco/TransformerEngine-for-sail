# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""V900 BF16 source transport and paired-weight regression tests."""
import pytest
import torch

from transformer_engine.pytorch.utils import is_ppu_device

pytestmark = pytest.mark.skipif(
    not is_ppu_device() or torch.cuda.get_device_capability() != (9, 0), reason="requires V900"
)


@pytest.mark.parametrize("rows,cols", [(4608, 5120), (5120, 2304), (6144, 3584), (3584, 3072)])
def test_nt_weight_pair(rows, cols, monkeypatch):
    """Verify both independently scaled orientations, including cache invalidation."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import _mega_moe_mx_single as stage

    torch.manual_seed(104)
    weights = [torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda") for _ in range(6)]
    values = torch.arange(65536, device="cuda").short().view(torch.bfloat16)
    weights[0].flatten()[: 32 * values.numel()].copy_(values.repeat_interleave(32))
    weights[1].flatten()[: values.numel()].copy_(values)
    actual_launch = stage.launch
    calls = []

    def observe(name, **kwargs):
        calls.append(name)
        return actual_launch(name, **kwargs)

    monkeypatch.setattr(stage, "launch", observe)
    cache = {}
    for step in range(2):
        if step:
            weights[-1].neg_()
        result = stage._pack(weights, cache, "w", 3584 in (rows, cols))
        expected = tex._v900_mxfp8_multi_quantize(weights)
        assert all(torch.equal(x, y) for x, y in zip(result, expected, strict=True))
        assert result is stage._pack(weights, cache, "w", 3584 in (rows, cols))
    assert calls == ["mx_weight_nt"] * 2


@pytest.mark.parametrize("h", [3584, 5120])
@pytest.mark.parametrize("dropped", [False, True])
def test_bf16_source(h, dropped):
    """Preserve every BF16 bit, leave capacity padding and other slots alone."""
    from transformer_engine.pytorch._mega_moe_train_route import stage_source

    cap, tokens = 256, 193
    x = torch.randn(tokens, h * 2, device="cuda", dtype=torch.bfloat16)[:, ::2]
    x[::17, 0] = 512
    slab = x.new_full((cap * 3, h), 17)
    slots = stage_source(slab, x, cap, 2, dropped)
    assert torch.equal(slab[:tokens], x)
    assert (slab[tokens:cap] == 17).all()
    assert (slots == (0 if dropped else 17)).all()
    assert (slab[cap + 2 * tokens :] == 17).all()


def test_weight_cache_training_after_inference():
    """Never leak inference tensors into a cache that may be used for training."""
    from transformer_engine.pytorch import _mega_moe_mx_single as stage

    weight = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    cache = {}
    with torch.inference_mode():
        stage._pack([weight.clone()], cache, "fc1", False)
        stage._pack([weight], cache, "fc1", False)
    assert not cache
    packed = stage._pack([weight], cache, "fc1", False)
    assert all(not item.is_inference() for item in packed)
    with torch.inference_mode():
        assert stage._pack([weight], cache, "fc1", False) is not packed
    assert stage._pack([weight], cache, "fc1", False) is packed

    # Out-of-band writes can leave the master's version unchanged.
    version = weight._version
    weight.data.neg_()
    assert weight._version == version
    cache.clear()
    refreshed = stage._pack([weight], cache, "fc1", False)
    assert not torch.equal(packed[0], refreshed[0])
    assert not torch.equal(packed[1], refreshed[1])

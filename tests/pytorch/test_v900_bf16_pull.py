# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Exercise the two training launches with local slots on one V900."""
from types import SimpleNamespace

import pytest
import torch

from transformer_engine.pytorch.utils import is_ppu_device

pytestmark = pytest.mark.skipif(
    not is_ppu_device() or torch.cuda.get_device_capability() != (9, 0), reason="requires V900"
)


@pytest.mark.parametrize("kimi", [False, True])
@pytest.mark.parametrize("mixed_k", ["0", "1"])
def test_bf16_pull_quantizes_both_axes_from_original(monkeypatch, kimi, mixed_k):
    """Cover routing permutation, partial padding, an empty expert and distinct scale ranges."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import _mega_moe_mx_single as stage
    from transformer_engine.pytorch._mega_moe_train_route import stage_source

    h, w, top = (3584, 3072, 16) if kimi else (5120, 2304, 6)
    monkeypatch.setenv("NVTE_V900_MOE_FWD_DX_K48", mixed_k)
    cap = 512
    rows = 768
    device = "cuda"
    torch.manual_seed(74)
    opts = dict(dtype=torch.bfloat16, device=device)
    plan = SimpleNamespace(group=SimpleNamespace(rank=lambda: 0), cap=cap)
    slab = torch.empty((cap * (top + 1), h), **opts)
    tiles = torch.tensor([0, 2, 2], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, 256, 256, rows], dtype=torch.int32, device=device)
    route = torch.randperm(cap * top, device=device)[:rows].contiguous()
    route[195:256] = -1
    route[621:] = -1
    probs = torch.rand(rows, device=device).masked_fill_(route < 0, 0)
    z = torch.empty((rows, 2 * w), **opts)
    weights = [torch.randn(3, n, k, **opts) * k**-0.5 for n, k in [(2 * w, h), (h, w)]]
    a, ta, sa, sta = stage._pack(weights[:1], None, "fc1", kimi)
    b, tb, sb, stb = stage._pack(weights[1:], None, "fc2", kimi)
    outputs = [torch.full_like(t, float("nan")) for t in weights]
    observed = {}
    launch = stage.launch

    def capture(name, **fields):
        observed[name] = fields
        return launch(name, **fields)

    monkeypatch.setattr(stage, "launch", capture)
    saved = None
    for back in (False, True):
        x = torch.randn(cap, h, **opts)
        x[::13, ::32] *= 512
        slots = stage_source(slab, x, cap, top, True)
        args = (plan, [slab], route, tiles, offsets, probs, z)
        if back:
            assert saved is not None
            dp = stage._apply(*args, (tb, stb), (ta, sta), backward=(*saved, outputs, False))
            assert dp.isfinite().all()
            data = observed["nvte_mega_moe_bwd"]
            assert data["cx"].data_ptr() == saved[0].data_ptr()
            assert data["csx"].data_ptr() == saved[1].data_ptr()
            col, csf = data["cdy"], data["csdy"]
        else:
            saved = stage._apply(*args, (a, sa), (b, sb))
            col, csf = saved[:2]
            data = observed["nvte_mega_moe_fwd"]
        assert slots.isfinite().all()
        ordered = x[route.clamp_min(0) // top].masked_fill_((route < 0)[:, None], 0)
        for lo, hi in [(0, 256), (256, rows)]:
            ref = tex._v900_mxfp8_quantize_transpose(ordered[None, lo:hi])
            sl = slice(lo * (h // 32), hi * (h // 32))
            got = data["src"][lo:hi], col[:, lo:hi], data["src_sf"][sl], csf[sl]
            for t, gold in zip(got, ref, strict=True):
                assert torch.equal(t.flatten(), gold.view(torch.uint8).flatten())
    for dw in outputs:
        assert torch.isfinite(dw).all()
        assert torch.count_nonzero(dw[1]) == 0
    assert len(observed) == 2


@pytest.mark.parametrize("up", [False, True])
def test_clamped_swiglu_preserves_nan(up):
    """A NaN in either FC1 half must reach the output and the routing derivative."""
    from transformer_engine.pytorch import _mega_moe_mx_single as stage
    from transformer_engine.pytorch._mega_moe_train_route import stage_source

    h, w, top, rows = 5120, 2304, 6, 256
    opts = dict(device="cuda", dtype=torch.bfloat16)
    plan = SimpleNamespace(group=SimpleNamespace(rank=lambda: 0), cap=rows)
    slab = torch.empty((rows * (top + 1), h), **opts)
    route = torch.arange(rows, device="cuda") * top
    offsets = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    tiles = offsets[:1]
    prob = torch.ones(rows, device="cuda")
    z = torch.empty((rows, 2 * w), **opts)
    x = torch.ones((rows, h), **opts)
    fc1 = torch.zeros((2 * w, h), **opts)
    fc1[w if up else 0, 0] = float("nan")
    fc2 = torch.ones((h, w), **opts)
    a, ta, sa, sta = stage._pack([fc1], None, "fc1", False)
    b, tb, sb, stb = stage._pack([fc2], None, "fc2", False)
    args = (plan, [slab], route, tiles, offsets, prob, z)
    slots = stage_source(slab, x, rows, top, True)
    saved = stage._apply(*args, (a, sa), (b, sb))
    assert z[:, w if up else 0].isnan().all()
    assert slots[:, 0].isnan().any(dim=-1).all()
    stage_source(slab, torch.ones_like(x), rows, top, True)
    outputs = [torch.empty_like(v) for v in (fc1, fc2)]
    dp = stage._apply(*args, (tb, stb), (ta, sta), backward=(*saved, outputs, False))
    assert dp.isnan().all()

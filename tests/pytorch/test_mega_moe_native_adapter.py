# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check the native training adapter without starting distributed workers."""

from pathlib import Path

import pytest
import torch

from transformer_engine.pytorch._mega_moe_ppu.direct_pipelined import _expert_weight_gradients


def _bank():
    linear = torch.nn.Module()
    linear.num_gemms = 2
    linear.weight0 = torch.nn.Parameter(torch.zeros(8, 4))
    linear.weight1 = torch.nn.Parameter(torch.ones(8, 4))
    return linear


def test_routed_entry_passes_experts_and_gate(monkeypatch):
    """The caller supplies routing and keeps ownership of expert parameters."""
    from unittest.mock import Mock

    from transformer_engine.pytorch import mega_moe
    from transformer_engine.pytorch._mega_moe_ppu import direct_pipelined

    monkeypatch.setenv("MEGA_MOE_PCCL_ZERO_CTA", "1")
    launch = Mock()
    monkeypatch.setattr(direct_pipelined.DirectPipelinedExperts, "apply", launch)
    tokens = Mock(ndim=2, dtype=torch.bfloat16, is_cuda=True, device=torch.device("cpu"))
    tokens.size.return_value = 4
    ids = torch.zeros(4, 2, dtype=torch.int64)
    probs = torch.ones_like(ids, dtype=torch.float32)
    group, schedule, gate = object(), object(), object()
    weights = tuple(_bank().parameters())
    args = dict(ep_group=group, capacity=8, schedule=schedule, weight_gate=gate)
    result = mega_moe.zero_cta_mega_moe(tokens, ids, probs, weights[:1], weights[1:], **args)
    assert result is launch.return_value
    launch.assert_called_once_with(tokens, ids, probs, group, 8, 2, 1, schedule, gate, *weights)
    with pytest.raises(ValueError, match="positive even"):
        mega_moe.zero_cta_mega_moe(
            tokens, ids, probs, weights[:1], weights[1:], **{**args, "capacity": 7}
        )
    with pytest.raises(ValueError, match="shape"):
        mega_moe.zero_cta_mega_moe(tokens, ids, probs[:, :1], weights[:1], weights[1:], **args)
    assert launch.call_count == 1


def test_native_main_grad_contract(monkeypatch):
    """Run the installed GroupedLinear contract when TE has no dummy helper."""
    from transformer_engine.pytorch.module import base

    monkeypatch.delattr(base, "get_dummy_wgrad", raising=False)
    parameters = list(_bank().parameters())
    for weight in parameters:
        weight.grad_added_to_main_grad = False
        weight.main_grad = torch.ones_like(weight, dtype=torch.float32)
    assert _expert_weight_gradients(parameters) == [None, None]
    for weight in parameters:
        assert weight.grad_added_to_main_grad
        assert torch.all(weight.main_grad == 1)


def test_zero_cta_packaged_headers():
    """Ship the TE overlay and Actlize without a second kernel implementation."""
    import re

    from transformer_engine.pytorch._mega_moe_ppu import grouped_gemm as gemm

    assert (gemm.INCLUDE / "LICENSE").is_file()
    for path in ("cutlass/arch/memory_ppu.h", "cute/tensor.hpp",
                 "cutlass/gemm/collective/ppu_mma_aiu_multistage_with_scale.hpp"):
        assert (gemm.actlize() / path).is_file(), path
    assert (gemm.rtc_headers() / "cutlass/gemm/kernel/nvte_grouped_tensor.hpp").is_file()
    assert not (gemm.INCLUDE / "deep_gemm").exists()
    package = gemm.INCLUDE.parents[1]
    for path in [*package.glob("*.py"), *gemm.INCLUDE.glob("*.cuh")]:
        assert not re.search(r"deep_?gemm", path.read_text(), re.I), path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PPU required")
def test_zero_cta_grouped_experts_without_deep_gemm(monkeypatch):
    """Compare uneven expert batches and FP32 gradient accumulation with PyTorch."""
    import sys

    from transformer_engine.pytorch._mega_moe_ppu import grouped_gemm as gemm

    if not Path("/usr/local/PPU_SDK/bin/hgcc").exists():
        pytest.skip("Requires the PPU1.5 SDK")
    monkeypatch.setitem(sys.modules, "deep_gemm", None)

    def pointers(bank):
        return torch.tensor([matrix.data_ptr() for matrix in bank], dtype=torch.int64, device="cuda")

    def bf16(*shape):
        return torch.randn(*shape, device="cuda").mul_(0.125).bfloat16()

    splits = [211, 301]
    rows = torch.tensor([0, 211, 512], dtype=torch.int32, device="cuda")
    tiles = torch.tensor([0, 1, 3], dtype=torch.int32, device="cuda")
    x = bf16(512, 2048)
    w = bf16(2, 1024, 2048)
    dy = bf16(512, 1024)
    for transpose in (False, True):
        a, y = (dy, torch.empty_like(x)) if transpose else (x, torch.empty_like(dy))
        config = gemm.gemm_config(y.size(1), a.size(1))
        gemm.grouped_bf16(a, y, rows, tiles, pointers(w), transpose, **config)
        expected = torch.cat([v @ (u if transpose else u.T) for v, u in zip(a.split(splits), w)])
        torch.testing.assert_close(y, expected, atol=0.02, rtol=0.02)

    dw = torch.zeros_like(w, dtype=torch.float32)
    ref = torch.stack([a.float().T @ b.float() for a, b in zip(dy.split(splits), x.split(splits))])
    for step in (1, 2):
        gemm.grouped_wgrad(dy, x, dw, rows, pointers(dw), step == 2, 256, 256)
        torch.testing.assert_close(dw, ref * step, atol=0.001, rtol=0.001)

    # Reuse the graph with changed device offsets, including an empty first expert.
    ptr = pointers(dw)
    replay = torch.cuda.CUDAGraph()
    with torch.cuda.graph(replay):
        gemm.grouped_wgrad(dy, x, dw, rows, ptr, False, 256, 256)
    rows[1] = 0
    replay.replay()
    assert not dw[0].count_nonzero()
    torch.testing.assert_close(dw[1], dy.float().T @ x.float(), atol=0.001, rtol=0.001)
    rows[1] = splits[0]

    a = x.to(torch.float8_e4m3fn)
    b = w.to(torch.float8_e4m3fn)
    sa = torch.rand(512, 16, device="cuda") * 0.2
    sb = torch.rand(2, 8, 16, device="cuda") * 0.2
    y = torch.empty_like(dy)
    gemm.grouped_fp8(a, sa, b, sb, y, rows, None)
    aq = a.float() * sa.repeat_interleave(128, 1)
    bq = b.float() * sb.repeat_interleave(128, 1).repeat_interleave(128, 2)
    expected = torch.cat([v @ u.T for v, u in zip(aq.split(splits), bq)])
    torch.testing.assert_close(y.float(), expected, atol=0.02, rtol=0.02)


@pytest.mark.skipif(not Path("/usr/local/PPU_SDK/bin/hgcc").exists(), reason="PPU SDK required")
@pytest.mark.parametrize("depth", [192, 256])
def test_zero_cta_stream_short_reduction(depth, monkeypatch):
    """Cross an empty expert with zero or one steady-state iteration."""
    from transformer_engine.pytorch._mega_moe_ppu import grouped_gemm as gemm

    monkeypatch.setattr(gemm, "get_num_sms", lambda: 1)
    rows = torch.tensor([0, 11, 11, 268], device="cuda", dtype=torch.int32)
    tiles = torch.tensor([0, 1, 1, 3], device="cuda", dtype=torch.int32)
    data = torch.ones(268, depth, device="cuda", dtype=torch.bfloat16)
    weights = torch.ones(3, 256, depth, device="cuda", dtype=torch.bfloat16)
    weights[1].zero_()
    weights[2].mul_(2)
    ptr = torch.tensor([w.data_ptr() for w in weights], device="cuda", dtype=torch.int64)
    out = torch.empty(268, 256, device="cuda", dtype=torch.bfloat16)
    gemm.grouped_bf16(data, out, rows, tiles, ptr, False, 256, 256, 3)
    assert (out[:11] == depth).all()
    assert (out[11:] == 2 * depth).all()


@pytest.mark.skipif(not Path("/usr/local/PPU_SDK/bin/hgcc").exists(), reason="PPU SDK required")
@pytest.mark.parametrize("groups", [32, 33])
def test_zero_cta_bf16_expert_lookup(groups, monkeypatch):
    """Exercise lane 31 and the larger-table fallback across empty experts."""
    from transformer_engine.pytorch._mega_moe_ppu import grouped_gemm as gemm

    monkeypatch.setattr(gemm, "get_num_sms", lambda: 1)
    counts = torch.zeros(groups, device="cuda", dtype=torch.int32)
    counts[1], counts[-2], counts[-1] = 7, 257, 1
    zero = counts.new_zeros(1)
    rows = torch.cat([zero, counts]).cumsum(0, dtype=torch.int32)
    tiles = torch.cat([zero, (counts + 255) // 256]).cumsum(0, dtype=torch.int32)
    x = torch.ones(265, 2048, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(265, 1024, device="cuda", dtype=x.dtype)
    values = torch.arange(groups, device="cuda", dtype=torch.float32).bfloat16()
    weights = values[:, None, None].expand(groups, 1024, 2048).contiguous()
    ptr = torch.tensor([w.data_ptr() for w in weights], device="cuda", dtype=torch.int64)
    gemm.grouped_bf16(x, out, rows, tiles, ptr, False, 256, 256, 3)
    expected = values.repeat_interleave(counts) * 2048
    assert torch.equal(out, expected[:, None].expand_as(out))

    # Reuse the same table with a different assignment of weights to experts.
    ptr.copy_(ptr.flip(0))
    gemm.grouped_bf16(x, out, rows, tiles, ptr, False, 256, 256, 3)
    expected = values.flip(0).repeat_interleave(counts) * 2048
    assert torch.equal(out, expected[:, None].expand_as(out))


@pytest.mark.skipif(not Path("/usr/local/PPU_SDK/bin/hgcc").exists(), reason="PPU SDK required")
@pytest.mark.parametrize("scale_format", ["ue8m0", "bf16"])
def test_zero_cta_fp8_token_packets(scale_format, monkeypatch):
    """Two tokens sharing a packet keep independent scales through dY receive."""
    from transformer_engine.pytorch._mega_moe_ppu import blockscale_fp8, zero_cta_route

    monkeypatch.setenv("MEGA_MOE_FP8_TOKEN_SCALE_FORMAT", scale_format)
    x = torch.tensor([1, 32], device="cuda", dtype=torch.bfloat16)[:, None].expand(2, 2048).contiguous()
    width = 2048 + 16 * (1 if scale_format == "ue8m0" else 2)
    wire = torch.empty((1, 1, 2 * width), device="cuda", dtype=torch.uint8)
    offsets = torch.tensor([0, width // 2], device="cuda", dtype=torch.int32)
    mapping = torch.arange(2, device="cuda", dtype=torch.int32)
    blockscale_fp8.extension().encode_wire_into_packets(x, offsets[:, None], wire, 8, -1)
    restored, _, scales = zero_cta_route.extension().unpack_compact_dy_fp8(
        wire[0], offsets, mapping, 2048, True, True, True
    )
    torch.testing.assert_close(restored, x, rtol=0.01, atol=0)
    assert (scales[1] > scales[0]).all()


@pytest.mark.parametrize("bf16_scales", [False, True], ids=["ue8m0", "bf16"])
@pytest.mark.skipif(not Path("/usr/local/PPU_SDK/bin/hgcc").exists(), reason="PPU SDK required")
def test_zero_cta_fp8_wgrad_scales(bf16_scales, monkeypatch):
    """Exercise both compact formats with independent scales per expert and K tile."""
    import sys

    from transformer_engine.pytorch._mega_moe_ppu import blockscale_wgrad

    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    experts, m, n, k = 2, 1024, 2048, 1024
    dtype = torch.float8_e4m3fn

    def operand(width, transpose_scales):
        data = torch.randn(experts, width, k, device="cuda").clamp_(-2, 2).to(dtype)
        scales = torch.rand(experts, width // 128, k // 128, device="cuda") * 0.2 + 0.002
        if bf16_scales:
            packed = scales.bfloat16()
            decoded = packed.float()
        else:
            packed = (scales.log2().ceil() + 127).byte()
            decoded = 2.0 ** (packed.float() - 127)
        expected = data.float() * decoded.repeat_interleave(128, 1).repeat_interleave(128, 2)
        return data, packed.mT.contiguous() if transpose_scales else packed, expected

    a, sa, left = operand(m, True)
    b, sb, right = operand(n, False)
    output = torch.zeros(experts, m, n, device="cuda")
    addresses = torch.tensor([t.data_ptr() for t in output], dtype=torch.int64, device="cuda")
    offsets = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
    launch = blockscale_wgrad.kernel(stages=4, a_scale_rows=128, ue8m0=not bf16_scales,
                                    bf16_scales=bf16_scales, prefetch_main_grad=bf16_scales)
    assert launch(a, sa, b, sb, addresses, offsets, experts, m, n, torch.cuda.current_stream()) == 0
    expected = torch.stack([x @ y.T for x, y in zip(left, right)])
    torch.testing.assert_close(output, expected, atol=0.003, rtol=0.005)


@pytest.mark.skipif(not Path("/usr/local/PPU_SDK/bin/hgcc").exists(), reason="PPU SDK required")
def test_zero_cta_packed_fp8_experts():
    """Check row and weight offsets across empty experts and incomplete tiles."""
    from transformer_engine.pytorch._mega_moe_ppu.grouped_gemm import grouped_fp8

    counts = [0, 1, 63, 0, 64, 65, 0, 191]
    rows = torch.tensor([0, *counts], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
    m, n, k = sum(counts), 256, 512
    x = torch.ones(m, k, device="cuda", dtype=torch.float8_e4m3fn)
    w = torch.ones(len(counts), n, k, device="cuda", dtype=x.dtype)
    sa = torch.arange(m, device="cuda", dtype=torch.float32).remainder(8).add_(1)
    sb = torch.arange(1, len(counts) + 1, device="cuda", dtype=torch.float32)
    out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    grouped_fp8(x, sa[:, None].expand(-1, k // 128), w,
                sb[:, None, None].expand(-1, n // 128, k // 128).contiguous(), out, rows, None)
    expected = k * sa * sb.repeat_interleave(rows.diff())
    torch.testing.assert_close(out, expected.bfloat16()[:, None].expand_as(out), rtol=0, atol=0)


def test_zero_cta_return_rejects_unqualified_gemm(monkeypatch):
    """Check the launch guard before scatter compiles an extension."""
    from transformer_engine.pytorch._mega_moe_ppu.fused_ops import return_wire

    monkeypatch.setenv("MEGA_MOE_GEMM_PRESET", "unsupported")
    with pytest.raises(ValueError, match="qualified default GEMM"):
        return_wire(None, None, None, None, None, None, None)


@pytest.mark.skipif(not Path("/usr/local/PPU_SDK/bin/hgcc").exists(), reason="PPU SDK required")
def test_zero_cta_fused_return_headers():
    """Exercise the shared extension with live, empty and reordered return slots."""
    from transformer_engine.pytorch._mega_moe_ppu import fused_ops

    ext = fused_ops.extension()
    mapping = torch.tensor([1, -1, 0, 2], dtype=torch.int32, device="cuda")
    rows = torch.tensor([0, 0, 3], dtype=torch.int32, device="cuda")
    prob = torch.tensor([0.625, 0.25, 0.125, 0.0], device="cuda")
    wire, inverse, valid = ext.prepare(mapping, prob, rows, 2048)
    assert valid.item() and inverse.tolist() == [2, 0, 3, -1]
    assert wire[:, :16].view(torch.float32)[:, 1].tolist() == [0.25, 0.0, 0.625, 0.125]
    assert torch.equal(ext.prepare_cached(mapping, prob)[:, :16], wire[:, :16])
    packets = wire.new_empty((8, wire.size(1)))
    slots = ext.prepare_coalesced(mapping, prob, packets, 1, 2)
    assert slots[:3].tolist() == [6, 2, 7]
    assert torch.equal(packets[[2, 3, 6, 7], :16], wire[:, :16])


def test_zero_cta_fp8_tile_warp_shape(monkeypatch):
    """The large forward tile uses 16 warps, with different geometry for small K."""
    from transformer_engine.pytorch._mega_moe_ppu import grouped_gemm

    from transformer_engine.pytorch._mega_moe_ppu.blockscale_fp8 import fc2_config

    monkeypatch.setattr(grouped_gemm, "get_num_sms", lambda: 39)
    assert fc2_config(32768, 32, 2048, 512)[1:7] == (64, 128, 128, 32, 64, 2)
    assert fc2_config(32767, 32, 2048, 512) is None
    assert grouped_gemm.fp8_config(65536, 32, 1024, 2048)[1:7] == (192, 256, 128, 48, 64, 4)
    assert grouped_gemm.fp8_config(65536, 32, 2048, 512)[1:7] == (64, 128, 128, 32, 32, 3)


@pytest.mark.skipif(not Path("/usr/local/PPU_SDK/bin/hgcc").exists(), reason="PPU SDK required")
def test_zero_cta_staged_expert_epilogues():
    """Exercise short, empty and multi-tile experts through the native epilogues."""
    from transformer_engine.pytorch._mega_moe_ppu import fused_ops
    from transformer_engine.pytorch._mega_moe_ppu.pipelined import gemm

    def sample(*shape):
        return torch.randn(*shape, device="cuda").mul_(0.1).bfloat16()

    rows = torch.tensor([0, 0, 111, 400, 512], device="cuda", dtype=torch.int32)
    tiles = torch.tensor([0, 0, 1, 3, 4], device="cuda", dtype=torch.int32)
    for k, n, transpose in [(512, 2048, False), (1024, 2048, True), (2048, 512, True)]:
        x = sample(512, k)
        w = sample(4, k, n) if transpose else sample(4, n, k)
        table = torch.tensor([t.data_ptr() for t in w], device="cuda", dtype=torch.int64)
        out = gemm(x, w, rows, tiles, table, transpose=transpose)
        for expert, (begin, end) in enumerate(((0, 0), (0, 111), (111, 400), (400, 512))):
            if begin != end:
                weight = w[expert] if transpose else w[expert].T
                torch.testing.assert_close(out[begin:end], x[begin:end] @ weight,
                                           rtol=0.01, atol=1e-3)
        if n == 2048:
            permutation = torch.randperm(512, device="cuda", dtype=torch.int32)
            wire = torch.zeros((512, 2 * n + 16), device="cuda", dtype=torch.uint8)
            fused_ops.scatter(
                # One SM forces each CTA to prefetch across expert boundaries.
                x, w[0], table, rows, tiles, wire, permutation, transpose, 1
            )
            assert not wire[:, :16].count_nonzero()
            assert torch.equal(wire[:, 16:].view(torch.bfloat16)[permutation.long()], out)
        else:
            z = sample(512, 1024).requires_grad_()
            prob = torch.rand(512, device="cuda", requires_grad=True)
            dz, dp, h = fused_ops.extension().backward_recompute(out, z.detach(), prob.detach())
            gate, up = z.float().chunk(2, dim=1)
            ref = torch.nn.functional.silu(gate) * up * prob[:, None]
            ref.backward(out.float())
            for value, expected in [(dz, z.grad), (dp, prob.grad), (h, ref.bfloat16())]:
                torch.testing.assert_close(value, expected, rtol=0.01, atol=1e-4)


@pytest.mark.skipif(not Path("/usr/local/PPU_SDK/bin/hgcc").exists(), reason="PPU SDK required")
@pytest.mark.parametrize("header_bytes", [0, 16])
def test_zero_cta_fp8_expert_scatter(header_bytes):
    """The packed FC2 epilogue preserves the return header and the inverse row map."""
    from transformer_engine.pytorch._mega_moe_ppu import fp8_scatter, grouped_gemm

    m, n, k = 2048, 2048, 512
    live = m - 77
    counts = torch.tensor([0, live], device="cuda", dtype=torch.int32)
    x = torch.ones(m, k, device="cuda", dtype=torch.float8_e4m3fn)
    columns = torch.arange(n // 128, device="cuda", dtype=torch.float32)
    panels = torch.arange(1, 5, device="cuda", dtype=torch.float32)
    blocks = 1 + (columns[:, None] + panels).remainder(5)
    w = blocks.repeat_interleave(128, 0).repeat_interleave(128, 1)
    w = torch.stack([torch.zeros_like(w), w]).to(x.dtype)
    scales = torch.arange(m, device="cuda", dtype=torch.float32).remainder(8).add_(1)
    sa = (panels[:, None] * scales).t()
    sb = torch.stack([torch.ones_like(blocks), columns[:, None] + panels])
    wire = torch.full((m, 2 * n + header_bytes), 37, dtype=torch.uint8, device="cuda")
    inverse = torch.randperm(m, device="cuda", dtype=torch.int32)
    from transformer_engine.pytorch._mega_moe_ppu.blockscale_fp8 import fc2_config
    cfg = fc2_config(m, 2, n, k)
    launch = fp8_scatter.kernel(n, k, 2, cfg, dense_payload=header_bytes == 0)
    launch(x, sa, w, sb, wire, inverse, counts, m, cfg[0], torch.cuda.current_stream())
    assert (wire[:, :header_bytes] == 37).all()
    assert (wire[inverse[live:].long()] == 37).all()
    result = wire[:, header_bytes:].view(torch.bfloat16)[inverse[:live].long()]
    expected = (blocks * sb[1] * panels).sum(1).repeat_interleave(128) * 128
    assert torch.equal(result, (scales[:live, None] * expected).bfloat16())
    if header_bytes == 0:
        rows = torch.tensor([0, 0, live], device="cuda", dtype=torch.int32)
        dense = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16)
        grouped_gemm.grouped_fp8(x, sa, w, sb, dense, rows, cfg)
        assert torch.equal(dense[:live], result)
        assert not dense[live:].count_nonzero()


@pytest.mark.skipif(not Path("/usr/local/PPU_SDK/bin/hgcc").exists(), reason="PPU SDK required")
@pytest.mark.parametrize(
    "capacity,inline_chunks,fc2_only",
    [(256, 0, False), (448, 0, False), (256, 1, False), (448, 2, False),
     (448, 2, True), (256, 3, True), (256, 4, False)],
)
def test_zero_cta_segmented_weight_gradient(monkeypatch, capacity, inline_chunks, fc2_only):
    """Check device and inline pointer tables, including empty experts and FC2-only updates."""
    from transformer_engine.pytorch._mega_moe_ppu import segmented_wgrad

    def table(experts):
        return torch.tensor([w.data_ptr() for w in experts], device="cuda", dtype=torch.int64)

    fc1 = torch.rand(3, 1024, 2048, device="cuda")
    fc2 = torch.rand(3, 2048, 512, device="cuda")
    ref1, ref2 = fc1.clone(), fc2.clone()
    chunks = []
    # Include 321 and 385 rows to exercise the steady loop and a one-row tail.
    monkeypatch.setenv("MEGA_MOE_INLINE_WGRAD_TABLE", str(int(inline_chunks > 0)))
    for i in range(inline_chunks or 2):
        offsets = [0, 0, 127 if i % 2 == 0 else 63, capacity]
        dz, x, dy, h = [
            torch.randn(capacity, n, device="cuda").mul_(0.125).bfloat16()
            for n in (1024, 2048, 2048, 512)
        ]
        chunks.append((dz, x, dy, h, torch.tensor(offsets, device="cuda", dtype=torch.int32)))
        for expert, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
            if not fc2_only:
                ref1[expert].addmm_(dz[lo:hi].float().T, x[lo:hi].float())
            ref2[expert].addmm_(dy[lo:hi].float().T, h[lo:hi].float())
    ptr1, ptr2 = table(fc1), table(fc2)
    segmented_wgrad.accumulate(chunks, ptr1, ptr2, fc2_only=fc2_only)
    torch.testing.assert_close(fc1, ref1, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(fc2, ref2, rtol=1e-4, atol=1e-4)

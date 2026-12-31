# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Exercise the public V900 grouped cast against TE's independent generic implementation."""

import pytest
import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch.cpp_extensions.gemm import general_grouped_gemm_for_grouped_tensor
from transformer_engine.pytorch.tensor import (
    GroupedMXFP8Transpose,
    GroupedTensor,
    GroupedTensorStorage,
)
from transformer_engine.pytorch.utils import is_ppu_device

pytestmark = pytest.mark.skipif(
    not is_ppu_device() or torch.cuda.get_device_capability() != (9, 0), reason="requires V900"
)
_SWITCH = "NVTE_V900_MX_GROUP_QUANTIZE"
_FIELDS = ("rowwise_data", "scale_inv", "columnwise_data", "columnwise_scale_inv")


def _assert_bytes(actual, expected):
    for name in _FIELDS:
        a, b = getattr(actual, name), getattr(expected, name)
        if b is None:
            assert a is None
        else:
            assert a.dtype == b.dtype and torch.equal(a, b), name


@pytest.mark.parametrize("row,col", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("swizzled", [False, True])
@pytest.mark.parametrize(
    "sizes,k,precompute",
    [
        ([0, 128, 0, 384, 0], 512, False),
        ([0] * 32 + [128, 256], 256, True),
        ([128, 896], 5120, False),
        ([128, 0, 3968], 5120, True),
        # Search across more than a warp of experts on the large dual-output path.
        ([0, 128, 0, 384] * 16, 3072, False),
    ],
)
def test_group_quantize_bytes(monkeypatch, row, col, swizzled, sizes, k, precompute):
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=row, columnwise=col)
    q.optimize_for_gemm = swizzled
    x = torch.randn(sum(sizes), k, device="cuda", dtype=torch.bfloat16)
    x[:32, :32] = -0.0
    x[32:64, :32] = float("nan")
    x[64:96, :32] = float("inf")
    x[96:128, :32] = 448.0
    x[96:128, 32:64] = 450.0
    dims = torch.tensor(sizes, device="cuda", dtype=torch.int64)
    offsets = None
    if precompute:
        offsets = torch.tensor([0, *sizes], device="cuda", dtype=torch.int64).cumsum(0) * k
    monkeypatch.setenv(_SWITCH, "0")
    ref = tex.group_quantize(x, q, len(sizes), dims, None, offsets)
    monkeypatch.setenv(_SWITCH, "1")
    _assert_bytes(tex.group_quantize(x, q, len(sizes), dims, None, offsets), ref)


def test_group_quantize_bf16_patterns(monkeypatch):
    """Make every BF16 encoding the only value in a 32-element scaling block."""
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    rows = bits.view(torch.bfloat16).repeat_interleave(32).view(2048, 1024)
    for x in (rows, rows.T.contiguous()):
        dims = torch.tensor([128, x.size(0) - 128], device="cuda", dtype=torch.int64)
        monkeypatch.setenv(_SWITCH, "0")
        ref = tex.group_quantize(x, q, 2, dims)
        monkeypatch.setenv(_SWITCH, "1")
        _assert_bytes(tex.group_quantize(x, q, 2, dims), ref)


def test_group_quantize_uniform(monkeypatch):
    """Omitting first_dims must still start new column scale panels per expert."""
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
    dims = torch.full((4,), 256, device="cuda", dtype=torch.int64)
    monkeypatch.setenv(_SWITCH, "0")
    ref = tex.group_quantize(x, q, 4, dims)
    monkeypatch.setenv(_SWITCH, "1")
    _assert_bytes(tex.group_quantize(x, q, 4, None), ref)


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("precompute", [False, True])
def test_group_quantize_transpose(internal, precompute, monkeypatch):
    """A transpose is a second rowwise operand, with independent expert boundaries."""
    sizes, k = [128, 0, 384, 0], 256
    x = torch.randn(sum(sizes), k, device="cuda", dtype=torch.bfloat16)
    dims = torch.tensor(sizes, device=x.device, dtype=torch.int64)
    offsets = None
    if precompute:
        offsets = torch.tensor([0, *sizes], device=x.device, dtype=torch.int64).cumsum(0) * k
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3)
    q.internal = internal
    out = tex.group_quantize(
        x, q, len(sizes), dims, tensor_offsets=offsets, transpose_columnwise=True
    )
    assert q.rowwise_usage and q.columnwise_usage and not q.optimize_for_gemm
    assert isinstance(out, GroupedMXFP8Transpose)
    row, trans = out
    assert row is out.rowwise and trans is out.transposed
    assert row.logical_shape == (sum(sizes), k)
    assert trans.logical_shape == (k, sum(sizes))
    assert row.first_dims.data_ptr() == trans.last_dims.data_ptr() == dims.data_ptr()
    assert row.last_dims is None and trans.first_dims is None
    for operand in out:
        assert type(operand) is (GroupedTensorStorage if internal else GroupedTensor)
        assert operand.fake_dtype == x.dtype
        if not internal:
            assert operand.shape == operand.logical_shape
            assert operand.stride() == (operand.logical_shape[1], 1)
            assert operand.dtype == x.dtype and operand.device == x.device
            assert not operand.requires_grad and operand.storage_offset() == 0
        assert operand.columnwise_data is None and operand.columnwise_scale_inv is None
        assert operand._with_gemm_swizzled_scales and operand.quantizer.optimize_for_gemm
        assert operand.quantizer.rowwise_usage and not operand.quantizer.columnwise_usage
        if offsets is not None:
            assert operand.tensor_offsets.data_ptr() == offsets.data_ptr()

    legacy = tex._v900_mxfp8_quantize_transpose(x, dims)
    for a, b in zip((row.rowwise_data, trans.rowwise_data, row.scale_inv, trans.scale_inv), legacy):
        assert torch.equal(a, b)

    monkeypatch.setenv(_SWITCH, "0")
    q.optimize_for_gemm = True
    ref = tex.group_quantize(x, q, len(sizes), dims, transpose_columnwise=False)
    assert torch.equal(row.rowwise_data, ref.rowwise_data)
    assert torch.equal(row.scale_inv, ref.scale_inv)
    assert torch.equal(trans.scale_inv, ref.columnwise_scale_inv)
    parts = trans.split_into_quantized_tensors()
    assert len(parts) == len(sizes)
    for part, expected in zip(parts, ref.columnwise_data.view_as(x).split(sizes)):
        assert torch.equal(part._rowwise_data, expected.T)
        assert part._rowwise_scale_inv.shape == (k, expected.size(0) // 32)


def test_group_quantize_transpose_dispatch_mode():
    """A user dispatch mode can still observe all four output allocations."""
    from torch.utils._python_dispatch import TorchDispatchMode

    allocations = set()

    class TrackBuffers(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dtype == torch.uint8:
                allocations.add(out.data_ptr())
            return out

    x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
    dims = torch.tensor([128], device=x.device, dtype=torch.int64)
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3)
    q.internal = True
    with TrackBuffers():
        pair = tex.group_quantize(x, q, 1, dims, transpose_columnwise=True)
    buffers = [buf for operand in pair for buf in (operand.rowwise_data, operand.scale_inv)]
    assert len({buf.data_ptr() for buf in buffers}) == 4
    assert all(buf.data_ptr() in allocations for buf in buffers)


def test_group_quantize_transpose_uniform():
    """An omitted split vector packs a batch of equal-sized matrices."""
    x = torch.randn(3 * 128, 256, device="cuda", dtype=torch.bfloat16)
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3)
    row, trans = tex.group_quantize(x, q, 3, None, transpose_columnwise=True)
    assert row.all_same_shape() and trans.all_same_shape()
    assert row.logical_shape == (3 * 128, 256)
    assert trans.logical_shape == (3 * 256, 128)
    legacy = tex._v900_mxfp8_quantize_transpose(x.view(3, 128, 256))
    for a, b in zip((row.rowwise_data, trans.rowwise_data, row.scale_inv, trans.scale_inv), legacy):
        assert torch.equal(a, b)


def test_group_quantize_transpose_wgrad(monkeypatch):
    """Feed the public operands directly to TN grouped GEMM with exact E4M3 inputs."""
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "1")
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM_RTC", "1")
    monkeypatch.setenv("NVTE_FORCE_RTC_NO_FALLBACK", "1")
    sizes, k, n = [128, 384], 256, 128
    dims = torch.tensor(sizes, device="cuda", dtype=torch.int64)
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3)
    x = torch.randint(-1, 2, (sum(sizes), k), device=dims.device).bfloat16()
    dy = torch.randint(-1, 2, (sum(sizes), n), device=dims.device).bfloat16()
    xt = tex.group_quantize(x, q, len(sizes), dims, transpose_columnwise=True).transposed
    dyt = tex.group_quantize(dy, q, len(sizes), dims, transpose_columnwise=True).transposed
    dw = [torch.empty((n, k), device=dims.device, dtype=x.dtype) for _ in sizes]
    general_grouped_gemm_for_grouped_tensor(xt, dyt, dw, layout="TN")
    for actual, grad, inp in zip(dw, dy.split(sizes), x.split(sizes)):
        reference = (grad.float().T @ inp.float()).bfloat16()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_group_quantize_transpose_guards():
    """Unsupported transpose requests must never silently return the ordinary layout."""
    x = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    dims = torch.full((2,), 128, device=x.device, dtype=torch.int64)
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3)

    def cast(x=x, q=q, groups=2, dims=dims, **kwargs):
        return tex.group_quantize(x, q, groups, dims, transpose_columnwise=True, **kwargs)

    with pytest.raises(TypeError):
        tex.group_quantize(x, q, 2, dims, None, None, None, True)
    with pytest.raises(RuntimeError, match="E4M3"):
        cast(q=te.MXFP8Quantizer(te.DType.kFloat8E5M2))
    for rowwise in (False, True):
        with pytest.raises(RuntimeError, match="both rowwise and columnwise"):
            cast(q=te.MXFP8Quantizer(q.dtype, rowwise=rowwise, columnwise=not rowwise))
    with pytest.raises(RuntimeError, match="first_dims"):
        cast(groups=3)
    with pytest.raises(RuntimeError, match="equal-sized"):
        cast(groups=3, dims=None)
    with pytest.raises(RuntimeError, match="1..64"):
        cast(groups=65, dims=torch.zeros(65, device=x.device, dtype=torch.int64))
    with pytest.raises(RuntimeError, match="BF16"):
        cast(x=x.float())
    with pytest.raises(RuntimeError, match="contiguous"):
        cast(x=x.T)
    with pytest.raises(RuntimeError, match="last_dims"):
        cast(last_dims=dims)
    with pytest.raises(RuntimeError, match="noop_flag"):
        cast(noop_flag=torch.zeros(1, device=x.device))
    with pytest.raises(RuntimeError, match="tensor_offsets"):
        cast(tensor_offsets=dims)


@pytest.mark.parametrize("block,cols", [(128, 512), (1024, 3584)])
def test_group_quantize_graph_replay(monkeypatch, block, cols):
    """Replay with changing active rows, empty experts and device-side weight caching."""
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    monkeypatch.setenv(_SWITCH, "1")
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(8 * block, cols, device="cuda", dtype=torch.bfloat16)
        dims = torch.tensor([2 * block, 0, 6 * block], device="cuda", dtype=torch.int64)
        noop = torch.zeros(1, device="cuda")
        tex.group_quantize(x, q, 3, dims, None, None, noop)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = tex.group_quantize(x, q, 3, dims, None, None, noop)

        monkeypatch.setenv(_SWITCH, "0")
        for counts in ([2, 0, 6], [0, 1, 2], [0, 0, 0], [1, 5, 2]):
            sizes = [n * block for n in counts]
            dims.copy_(torch.tensor(sizes, device="cuda", dtype=torch.int64))
            for name in _FIELDS:
                getattr(out, name).fill_(37)
            graph.replay()
            ref = tex.group_quantize(x, q, 3, dims)
            for name in _FIELDS:
                a, b = getattr(out, name), getattr(ref, name)
                n = sum(sizes) * x.size(1) // (32 if "scale" in name else 1)
                assert torch.equal(a[:n], b[:n]), name
                assert (a[n:] == 37).all(), name

        noop.fill_(1)
        x.zero_()
        graph.replay()
        _assert_bytes(out, ref)
        noop.zero_()
        graph.replay()
        _assert_bytes(out, tex.group_quantize(x, q, 3, dims))


@pytest.mark.parametrize("m,k", [(32768, 512), (32896, 2048)])
@pytest.mark.parametrize("groups", [4, 32, 33, 56, 64, 65])
@pytest.mark.parametrize("precompute", [False, True])
def test_group_quantize_offset_replay(monkeypatch, groups, precompute, m, k):
    """Replay one graph across the warp boundary, empty panels and unused capacity."""
    monkeypatch.setenv(_SWITCH, "1")
    monkeypatch.setenv("NVTE_V900_GROUP_TILE", "1")
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        dims = torch.zeros(groups, dtype=torch.int64, device="cuda")
        dims[0] = m
        offsets = torch.zeros(groups + 1, dtype=torch.int64, device="cuda") if precompute else None
        if precompute:
            offsets[1:].fill_(m * k)
        tex.group_quantize(x, q, groups, dims, None, offsets)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = tex.group_quantize(x, q, groups, dims, None, offsets)

        # Include the last expert, holes across lanes 31/32 and a live tail shorter than m.
        for counts in ([1, 2, m // 128 - 3], [0, 0, 0], [2, 0, 1], [0, m // 128 - 4, 4]):
            sizes = [0] * groups
            sizes[0], sizes[min(31, groups - 2)], sizes[-1] = [n * 128 for n in counts]
            dims.copy_(torch.tensor(sizes, device="cuda", dtype=torch.int64))
            expected = torch.tensor([0, *sizes], device="cuda", dtype=torch.int64).cumsum(0) * k
            if precompute:
                offsets.copy_(expected)
            else:
                out.tensor_offsets.fill_(-1)
            for name in _FIELDS:
                getattr(out, name).fill_(37)
            graph.replay()
            assert torch.equal(out.tensor_offsets, expected)
            if precompute:
                assert out.tensor_offsets.data_ptr() == offsets.data_ptr()
                assert torch.equal(offsets, expected)
            monkeypatch.setenv(_SWITCH, "0")
            ref = tex.group_quantize(x, q, groups, dims)
            for name in _FIELDS:
                n = sum(sizes) * k // (32 if "scale" in name else 1)
                a, b = getattr(out, name), getattr(ref, name)
                assert torch.equal(a[:n], b[:n]), name
                assert (a[n:] == 37).all(), name


@pytest.mark.parametrize("repeats", [8, 32, 33])
def test_group_quantize_panel_patterns(monkeypatch, repeats):
    """All BF16 codes at the entry threshold, the tile cutoff and just above it."""
    monkeypatch.setenv("NVTE_V900_GROUP_TILE", "1")
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    rows = bits.view(torch.bfloat16).repeat_interleave(32).repeat(repeats).view(-1, 512)
    for x in (rows, rows.T.contiguous()):
        dims = torch.tensor([128, 0, x.size(0) - 128], device="cuda", dtype=torch.int64)
        monkeypatch.setenv(_SWITCH, "0")
        ref = tex.group_quantize(x, q, 3, dims)
        monkeypatch.setenv(_SWITCH, "1")
        out = tex.group_quantize(x, q, 3, dims)
        _assert_bytes(out, ref)
        assert torch.equal(out.tensor_offsets, ref.tensor_offsets)


@pytest.mark.parametrize("switch", [_SWITCH, "NVTE_V900_GROUP_TILE"])
def test_group_quantize_panel_fallback_offsets(monkeypatch, switch):
    """Disabled fast paths must still initialize offsets on every graph replay."""
    monkeypatch.setenv(_SWITCH, "1")
    monkeypatch.setenv("NVTE_V900_GROUP_TILE", "1")
    monkeypatch.setenv(switch, "0")
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(32768, 512, device="cuda", dtype=torch.bfloat16)
        dims = torch.tensor([0, 32768, 0], device="cuda", dtype=torch.int64)
        tex.group_quantize(x, q, 3, dims)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = tex.group_quantize(x, q, 3, dims)
        for sizes in ([0, 32768, 0], [128, 0, 32640]):
            dims.copy_(torch.tensor(sizes, dtype=torch.int64, device=x.device))
            out.tensor_offsets.fill_(-1)
            graph.replay()
            expected = torch.tensor([0, *sizes], device=x.device).cumsum(0) * x.size(1)
            assert torch.equal(out.tensor_offsets, expected)
            _assert_bytes(out, tex.group_quantize(x, q, 3, dims, None, expected))

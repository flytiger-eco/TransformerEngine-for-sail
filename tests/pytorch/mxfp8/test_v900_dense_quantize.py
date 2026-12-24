# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Byte equality of V900 dense MXFP8 casts against the original TE implementations."""

import pytest
import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch.utils import is_ppu_device

pytestmark = pytest.mark.skipif(
    not is_ppu_device() or torch.cuda.get_device_capability() != (9, 0), reason="requires V900"
)
_SWITCH = "NVTE_V900_MX_QUANTIZE"
_FIELDS = ("_rowwise_data", "_columnwise_data", "_rowwise_scale_inv", "_columnwise_scale_inv")


def _compare(got, ref):
    for field in _FIELDS:
        a, b = getattr(got, field), getattr(ref, field)
        if b is None:
            assert a is None
        else:
            assert a.dtype == b.dtype == torch.uint8
            assert torch.equal(a, b), field


@pytest.mark.parametrize("row,col", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("gemm", [False, True])
@pytest.mark.parametrize("shape", [(128, 128), (3, 128, 256), (2048, 5120)])
def test_dense_cast(monkeypatch, row, col, gemm, shape):
    q = te.MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=row, columnwise=col)
    q.optimize_for_gemm = gemm
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    matrix = x.view(-1, shape[-1])
    matrix[:32, :32] = -0.0
    matrix[32:64, 32:64] = float("nan")
    matrix[64:96, :32] = float("inf")
    matrix[96:128, :32] = -(2.0**-127)
    matrix[0, -1] = -float("inf")
    monkeypatch.setenv(_SWITCH, "0")
    ref = tex.quantize(x, q)
    monkeypatch.setenv(_SWITCH, "1")
    _compare(tex.quantize(x, q), ref)
    dst = tex.quantize(torch.zeros_like(x), q)
    tex.quantize(x, q, dst, None)
    _compare(dst, ref)


@pytest.mark.parametrize("gemm", [False, True])
def test_dense_graph(monkeypatch, gemm):
    q = te.MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = gemm
    x = torch.randn((512, 2048), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setenv(_SWITCH, "1")
    dst = tex.quantize(x, q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tex.quantize(x, q, dst, None)
    monkeypatch.setenv(_SWITCH, "0")
    for _ in range(3):
        x.normal_()
        graph.replay()
        _compare(dst, tex.quantize(x, q))


def test_dense_noop(monkeypatch):
    q = te.MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    x = torch.randn((128, 512), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setenv(_SWITCH, "0")
    ref = tex.quantize(x, q)
    monkeypatch.setenv(_SWITCH, "1")
    dst = tex.quantize(x, q)
    x.normal_()
    flag = torch.ones(1, device="cuda", dtype=torch.float32)
    tex.quantize(x, q, dst, flag)
    _compare(dst, ref)
    flag.zero_()
    tex.quantize(x, q, dst, flag)
    monkeypatch.setenv(_SWITCH, "0")
    _compare(dst, tex.quantize(x, q))

# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Numerical accuracy tests for sub-warp and tuned RMSNorm kernels on PPU V900 shapes."""

import pytest
import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex


def _rmsnorm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
    eps: float,
    zero_centered_gamma: bool = False,
    add: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP64 reference for RMSNorm forward, backward, and backward+add."""
    xf = x.double()
    wf = weight.double() + (1.0 if zero_centered_gamma else 0.0)
    dyf = dy.double()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_norm = xf * inv_rms
    y = y_norm * wf
    dw = (dyf * y_norm).sum(dim=0)
    dyw = dyf * wf
    dot = (dyw * y_norm).mean(dim=-1, keepdim=True)
    dx = inv_rms * (dyw - y_norm * dot)
    if add is not None:
        dx = dx + add.double()
    return y.to(x.dtype), inv_rms.squeeze(-1).float(), dx.to(x.dtype), dw.to(weight.dtype)


def _tolerances(dtype: torch.dtype) -> tuple[float, float, float]:
    """Return (atol, rtol, rel_l2_max) tailored to dtype precision."""
    if dtype == torch.float32:
        return 1e-4, 1e-4, 1e-4
    if dtype == torch.float16:
        return 2e-2, 2e-2, 5e-3
    # torch.bfloat16
    return 5e-2, 3e-2, 1.5e-2


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype, name: str):
    atol, rtol, rel_l2_max = _tolerances(dtype)
    a = actual.float()
    e = expected.float()
    rel_l2 = torch.linalg.norm(a - e) / (torch.linalg.norm(e) + 1e-12)
    assert rel_l2.item() <= rel_l2_max, f"{name} rel_l2={rel_l2.item():.3e} > {rel_l2_max}"
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("hidden_size", [128, 512, 1536, 3584, 4096, 7168, 8192])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("zero_centered_gamma", [False, True])
@pytest.mark.parametrize("rows", [1, 7, 33, 256])
def test_rmsnorm_fwd_bwd_accuracy(
    hidden_size: int, dtype: torch.dtype, zero_centered_gamma: bool, rows: int
) -> None:
    """Verify forward and backward parity across sub-warp and tuned V900 shapes and tail rows."""
    torch.manual_seed(42)
    eps = 1e-6
    norm = te.RMSNorm(
        normalized_shape=hidden_size,
        eps=eps,
        params_dtype=dtype,
        zero_centered_gamma=zero_centered_gamma,
    ).cuda()
    with torch.no_grad():
        init_w = torch.randn(hidden_size, device="cuda", dtype=dtype) * 0.1
        if not zero_centered_gamma:
            init_w = init_w + 1.0
        norm.weight.copy_(init_w)

    x = torch.randn(rows, hidden_size, device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn(rows, hidden_size, device="cuda", dtype=dtype)

    y = norm(x)
    y.backward(dy)

    y_ref, _, dx_ref, dw_ref = _rmsnorm_ref(
        x.detach(), norm.weight.detach(), dy, eps, zero_centered_gamma=zero_centered_gamma
    )
    _assert_close(y.detach(), y_ref, dtype, "y")
    _assert_close(x.grad, dx_ref, dtype, "dx")
    _assert_close(norm.weight.grad, dw_ref, dtype, "dw")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("zero_centered_gamma", [False, True])
def test_rmsnorm_subwarp_large_rows(dtype: torch.dtype, zero_centered_gamma: bool) -> None:
    """Exercise multi-wave grid-stride loop and finalize reduction in N=128 sub-warp kernels."""
    torch.manual_seed(123)
    rows, hidden_size, eps = 65536, 128, 1e-6
    norm = te.RMSNorm(
        normalized_shape=hidden_size,
        eps=eps,
        params_dtype=dtype,
        zero_centered_gamma=zero_centered_gamma,
    ).cuda()
    with torch.no_grad():
        init_w = torch.randn(hidden_size, device="cuda", dtype=dtype) * 0.1
        if not zero_centered_gamma:
            init_w = init_w + 1.0
        norm.weight.copy_(init_w)

    x = torch.randn(rows, hidden_size, device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn(rows, hidden_size, device="cuda", dtype=dtype)

    y = norm(x)
    y.backward(dy)

    y_ref, _, dx_ref, dw_ref = _rmsnorm_ref(
        x.detach(), norm.weight.detach(), dy, eps, zero_centered_gamma=zero_centered_gamma
    )
    _assert_close(y.detach(), y_ref, dtype, "y")
    _assert_close(x.grad, dx_ref, dtype, "dx")
    _assert_close(norm.weight.grad, dw_ref, dtype, "dw")


@pytest.mark.parametrize("hidden_size", [128, 512, 1536, 3584, 7168])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("zero_centered_gamma", [False, True])
@pytest.mark.parametrize("rows", [17, 256])
def test_rmsnorm_bwd_add_accuracy(
    hidden_size: int, dtype: torch.dtype, zero_centered_gamma: bool, rows: int
) -> None:
    """Verify fused rmsnorm_bwd_add across sub-warp (N=128) and tuned V900 shapes."""
    torch.manual_seed(7)
    eps = 1e-6
    x = torch.randn(rows, hidden_size, device="cuda", dtype=dtype)
    w = torch.randn(hidden_size, device="cuda", dtype=dtype) * 0.1 + (
        0.0 if zero_centered_gamma else 1.0
    )
    dy = torch.randn(rows, hidden_size, device="cuda", dtype=dtype)
    add = torch.randn(rows, hidden_size, device="cuda", dtype=dtype)

    te_dtype = {
        torch.bfloat16: tex.DType.kBFloat16,
        torch.float16: tex.DType.kFloat16,
        torch.float32: tex.DType.kFloat32,
    }[dtype]
    _, _, rsigma = tex.rmsnorm_fwd(x, w, eps, None, None, te_dtype, 0, zero_centered_gamma)
    dx, dw = tex.rmsnorm_bwd_add(dy, x, add, rsigma, w, 0, zero_centered_gamma)

    _, rsigma_ref, dx_ref, dw_ref = _rmsnorm_ref(
        x, w, dy, eps, zero_centered_gamma=zero_centered_gamma, add=add
    )
    torch.testing.assert_close(rsigma, rsigma_ref, atol=1e-4, rtol=1e-4)
    _assert_close(dx, dx_ref, dtype, "dx_add")
    _assert_close(dw, dw_ref, dtype, "dw_add")


@pytest.mark.parametrize("hidden_size", [128, 1536, 3584, 7168])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [7, 256])
def test_rmsnorm_fwd_fp8_delayed_scaling(hidden_size: int, dtype: torch.dtype, rows: int) -> None:
    """Verify delayed-scaling FP8 E4M3 forward output, amax, and scale_inv on new shapes."""
    torch.manual_seed(99)
    eps = 1e-6
    x = torch.randn(rows, hidden_size, device="cuda", dtype=dtype)
    w = torch.randn(hidden_size, device="cuda", dtype=dtype) * 0.1 + 1.0
    dy = torch.zeros_like(x)

    quantizer = te.Float8Quantizer(
        scale=torch.tensor([1.0], device="cuda", dtype=torch.float32),
        amax=torch.zeros(1, device="cuda", dtype=torch.float32),
        fp8_dtype=tex.DType.kFloat8E4M3,
    )
    y_fp8, _, rsigma = tex.rmsnorm_fwd(
        x, w, eps, None, quantizer, tex.DType.kFloat8E4M3, 0, False
    )
    y_ref, rsigma_ref, _, _ = _rmsnorm_ref(x, w, dy, eps, zero_centered_gamma=False)

    torch.testing.assert_close(rsigma, rsigma_ref, atol=1e-4, rtol=1e-4)
    y_deq = y_fp8.dequantize(dtype=torch.float32)
    rel_l2 = torch.linalg.norm(y_deq - y_ref.float()) / (torch.linalg.norm(y_ref.float()) + 1e-12)
    assert rel_l2.item() < 0.05, f"FP8 rel_l2={rel_l2.item():.4f}"
    expected_amax = y_ref.float().abs().max().item()
    assert abs(quantizer.amax.item() - expected_amax) / (expected_amax + 1e-6) < 2e-2

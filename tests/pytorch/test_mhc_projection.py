# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Four-stream mHC projection backward, including the BF16 rounding boundaries."""

import pytest
import torch

import transformer_engine.pytorch as te


@pytest.mark.skipif(
    not torch.cuda.is_available() or not te.is_mhc_projection_backward_available(),
    reason="Fused mHC projection backward is unavailable",
)
@pytest.mark.parametrize("n", [64, 192])
def test_mhc_projection_backward(n):
    """Exactly representable inputs expose lost low parts and reordered gradient sums."""
    x = torch.ones(n, 1, 20480, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(24, 20480, device="cuda", dtype=torch.float32)
    g = torch.zeros(n, 1, 24, device="cuda", dtype=torch.float32)
    g[..., 0] = 1 + 2**-9
    g[..., 1] = -1
    w[0] += 2**-9
    a = torch.zeros(n, device="cuda", dtype=torch.float32)
    a[1::2] = -1 - 2**-8
    residual, aggregate = torch.zeros_like(x), torch.zeros_like(x)
    residual[1::2] = 1
    aggregate[1::2] = 2**-8
    dx, dw = te.mhc_projection_backward(x, w, g, a, residual, aggregate)
    # Even tokens retain both cross terms. Odd tokens round (1 + 2^-8) to 1
    # before adding the projected -1, which a single FP32 sum cannot reproduce.
    expected_dx = torch.zeros_like(x)
    expected_dx[::2] = 2**-8
    expected_dw = torch.zeros_like(w)
    expected_dw[0] = n * (1 + 2**-9)
    expected_dw[1] = -n
    torch.testing.assert_close(dx, expected_dx, atol=0, rtol=0)
    torch.testing.assert_close(dw, expected_dw, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="64-token"):
        te.mhc_projection_backward(x[:-1], w, g[:-1], a[:-1], residual[:-1], aggregate[:-1])
    with pytest.raises(RuntimeError, match="16B alignment"):
        misaligned = torch.zeros(n + 1, device="cuda", dtype=a.dtype)[1:]
        te.mhc_projection_backward(x, w, g, misaligned, residual, aggregate)
    with pytest.raises(RuntimeError, match="FP32"):
        te.mhc_projection_backward(x, w.bfloat16(), g, a, residual, aggregate)

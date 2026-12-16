"""Opt-in V900 E4M3/E8M0 GEMM using CUTLASS RTC or Triton."""

import math
import os
from collections import Counter

import torch
import triton
import triton.language as tl
import transformer_engine_torch as tex

from ..utils import is_ppu_device

calls = Counter()


@triton.jit
def _dot(
    X,
    W,
    SX,
    SW,
    Out,
    M,
    N,
    K,
    xm: tl.constexpr,
    xk: tl.constexpr,
    wn: tl.constexpr,
    wk: tl.constexpr,
    s_m,
    s_n,
    alpha,
    beta,
    ADD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        k = tile * BK + tl.arange(0, BK)
        s = tile * (BK // 32) + tl.arange(0, BK // 32)
        a = tl.load(X + m[:, None] * xm + k[None, :] * xk, (m[:, None] < M) & (k[None, :] < K), 0)
        b = tl.load(W + n[None, :] * wn + k[:, None] * wk, (n[None, :] < N) & (k[:, None] < K), 0)
        sa = tl.load(
            SX + m[:, None] * s_m + s[None, :], (m[:, None] < M) & (s[None, :] < K // 32), 127
        )
        sb = tl.load(
            SW + n[:, None] * s_n + s[None, :], (n[:, None] < N) & (s[None, :] < K // 32), 127
        )
        acc = tl.dot_scaled(a, sa, "e4m3", b, sb, "e4m3", acc=acc)
    dst = Out + m[:, None] * N + n[None, :]
    valid = (m[:, None] < M) & (n[None, :] < N)
    y = acc * alpha
    if ADD:
        y += tl.load(dst, valid, 0.0).to(tl.float32) * beta
    tl.store(dst, y, valid)


def _operand(t, col):
    """Select the quantization axis without converting RTC-ready scale storage."""
    if t._fp8_dtype != tex.DType.kFloat8E4M3:
        raise ValueError("Expected MXFP8 E4M3")
    x, scale = (
        (t._columnwise_data, t._columnwise_scale_inv)
        if col
        else (t._rowwise_data, t._rowwise_scale_inv)
    )
    if x is None or scale is None:
        raise ValueError("Missing MXFP8 data or scales for the requested reduction axis")
    return x, scale


def _triton_operand(t, x, scale, col):
    """Triton consumes [output rows, reduction] with compact scales."""
    x = x.reshape(-1, x.shape[-1])
    if col:
        x = x.T
    if t._with_gemm_swizzled_scales:
        # 128x4 scale tiles in [row%32, row//32, scale] order.
        panels = triton.cdiv(x.size(1), 128)
        scale = scale.view(-1, panels, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(-1, 4 * panels)
    elif col:
        scale = scale.T.contiguous()
    return x, scale


def _use_rtc(x, w, sx, sw, out):
    """Follow the strict V900 grouped path. Never opt into a cuBLAS fallback."""
    return (
        os.getenv("NVTE_USE_CUTLASS_GROUPED_GEMM") == "1"
        and os.getenv("NVTE_USE_CUTLASS_GROUPED_GEMM_RTC", "1") == "1"
        and os.getenv("NVTE_FORCE_RTC_NO_FALLBACK") == "1"
        and os.getenv("NVTE_V900_MXFP8_DENSE_RTC", "1") == "1"
        and out.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and out.data_ptr() % 16 == 0
        # The host-staged RTC list API rejects CUDA graph capture.
        and not torch.cuda.is_current_stream_capturing()
        and all(
            t.is_contiguous() and t.size(-1) % 16 == 0 and t.data_ptr() % 16 == 0 for t in (x, w)
        )
        and all(s.is_contiguous() and s.data_ptr() % 4 == 0 for s in (sx, sw))
    )


def _rtc_gemm(a, b, layout, out, alpha, beta):
    """Reuse TE's one-group path, including swizzle and the stream-local workspace."""
    from .gemm import general_grouped_gemm

    # Flatten batch dimensions without transposing the stored MXFP8 data or scales.
    if len(a.size()) != 2:
        a = a.view((-1, a.size(-1)))
    if len(b.size()) != 2:
        b = b.view((-1, b.size(-1)))
    # The native RTC epilogue supports only alpha=1 and beta in {0, 1}.
    direct = alpha == 1 and beta in (0, 1)
    dst = out if direct else torch.empty_like(out, dtype=torch.float32)
    general_grouped_gemm(
        [a],
        [b],
        [dst],
        [None],
        dst.dtype,
        layout=layout,
        m_splits=[b.size(0)],
        grad=layout != "TN",
        accumulate=direct and bool(beta),
    )
    if not direct:
        dst.mul_(alpha)
        if beta:
            dst.add_(out, alpha=beta)
        out.copy_(dst)


def mx_gemm(a, b, layout, dtype, out, alpha, beta):
    if not is_ppu_device(a.device) or torch.cuda.get_device_capability(a.device) != (9, 0):
        raise RuntimeError("NVTE_V900_TRITON_MXFP8 is only supported on V900")
    x_col, w_col = layout[1] == "T", layout[0] == "N"
    x, sx = _operand(b, x_col)
    w, sw = _operand(a, w_col)
    x_rows, w_rows = math.prod(x.shape[:-1]), math.prod(w.shape[:-1])
    m, k = (x.size(-1), x_rows) if x_col else (x_rows, x.size(-1))
    n, wk = (w.size(-1), w_rows) if w_col else (w_rows, w.size(-1))
    if wk != k or k % 32 or x.device != w.device:
        raise ValueError(f"Invalid MXFP8 operands {x.shape} and {w.shape}")
    if out is None:
        if beta:
            raise ValueError("Accumulation requires an output buffer")
        out = torch.empty((m, n), dtype=dtype or torch.bfloat16, device=x.device)
    if not out.is_contiguous() or out.shape != (m, n) or out.device != x.device:
        raise ValueError("Expected a contiguous output matrix on the same device")
    if m and n:
        with torch.cuda.device(x.device):
            if k and _use_rtc(x, w, sx, sw, out):
                _rtc_gemm(a, b, layout, out, alpha, beta)
                calls[layout] += 1
                return out
            x, sx = _triton_operand(b, x, sx, x_col)
            w, sw = _triton_operand(a, w, sw, w_col)
            _dot[(triton.cdiv(m, 64), triton.cdiv(n, 64))](
                x,
                w,
                sx,
                sw,
                out,
                m,
                n,
                k,
                *x.stride(),
                *w.stride(),
                sx.stride(0),
                sw.stride(0),
                float(alpha),
                float(beta),
                bool(beta),
                64,
                64,
                128,
                num_warps=4,
                num_stages=2,
            )
    calls[layout] += 1
    return out


def _quant(x, both):
    from ..tensor.mxfp8_tensor import MXFP8Quantizer

    return MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=both)(x.contiguous())


class _Projection(torch.autograd.Function):
    """A single group of the V4.1 output projection for TE without BatchedLinear."""

    @staticmethod
    def forward(ctx, x, w):
        qx, qw = _quant(x, True), _quant(w, True)
        ctx.save_for_backward(qx, qw)
        return mx_gemm(qw, qx, "TN", x.dtype, None, 1, 0)

    @staticmethod
    def backward(ctx, dy):
        qx, qw = ctx.saved_tensors
        qdy = _quant(dy, True)
        dx = mx_gemm(qw, qdy, "NN", dy.dtype, None, 1, 0)
        dw = mx_gemm(qx, qdy, "NT", dy.dtype, None, 1, 0)
        return dx, dw


def grouped_projection(x, weight):
    """Retain the flat optimizer parameter and split the views by projection group."""
    groups, width = x.shape[-2:]
    xs = x.reshape(-1, groups, width).unbind(1)
    ws = weight.view(groups, -1, width).unbind(0)
    ys = [_Projection.apply(a, b) for a, b in zip(xs, ws, strict=True)]
    return torch.stack(ys, dim=1).view(*x.shape[:-1], -1)


@torch.no_grad()
def indexer_scores(q, k, scaled_weights):
    """Score the SBHD selection path in MXFP8 without changing the KL backward."""
    s, b, h, d = q.shape
    if k.shape[1:] != (b, d) or d % 32:
        raise ValueError("Expected SBHD queries and TBD keys with D divisible by 32")
    outputs = []
    for batch in range(b):
        x = q[:, batch].reshape(s * h, d)
        y = k[:, batch]
        qx = _quant(torch.nn.functional.pad(x, (0, 0, 0, -x.size(0) % 32)), False)
        qk = _quant(torch.nn.functional.pad(y, (0, 0, 0, -y.size(0) % 32)), False)
        dots = mx_gemm(qk, qx, "TN", torch.float32, None, 1, 0)[: s * h, : y.size(0)]
        dots = dots.view(s, h, y.size(0)).relu_()
        outputs.append((dots * scaled_weights[:, batch, :, None]).sum(dim=1))
    return torch.stack(outputs)

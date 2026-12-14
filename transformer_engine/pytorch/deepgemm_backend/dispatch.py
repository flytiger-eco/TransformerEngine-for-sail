# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Dense GEMM dispatch to DeepGEMM.

The hook receives the raw operands of ``general_gemm`` before TE unwraps
quantized storages, so MXFP8 scale tensors are still available. Anything that
does not match the contract below returns ``None`` and the caller proceeds with
the native TE path.

TE layout -> canonical DeepGEMM operation
-----------------------------------------
* ``layout="TN"`` (fprop)             -> ``nt``: ``B @ A.T``
* ``layout="NN"`` + ``grad`` (dgrad)  -> ``tn``: ``(B.T).T @ A``
* ``layout="NT"`` + ``grad`` (wgrad)  -> ``tn``: ``B.T @ A``

TE computes in column-major terms, so the row-major output shape is ``(n, m)``
with ``m = A0 if transa else A1`` and ``n = B1 if transb else B0``.

Backend-specific capabilities live in ``backends/``; this module only performs
the shared contract checks and operand normalization.
"""

import torch

from . import env
from .availability import backend
from .scale_layout import packed_scales_int32

_MXFP8_DTYPE = torch.float8_e4m3fn
_WARNED = set()

# Simple hit counters for tests and debugging.
STATS = {"bf16": 0, "mxfp8": 0}

if env.stats_enabled():
    import atexit

    atexit.register(lambda: print(f"[NVTE deepgemm] hit stats: {STATS}", flush=True))


def _warn(reason: str) -> None:
    if env.debug() and reason not in _WARNED:
        _WARNED.add(reason)
        print(f"[NVTE deepgemm] fallback: {reason}")


def _is_mxfp8(x) -> bool:
    return hasattr(x, "_rowwise_data") and hasattr(x, "_rowwise_scale_inv")


def _shape(x):
    shape = getattr(x, "shape", None)
    if shape is None and _is_mxfp8(x):
        shape = x._rowwise_data.shape
    return tuple(shape) if shape is not None else None


def _device(x):
    device = getattr(x, "device", None)
    if device is None and _is_mxfp8(x):
        device = x._rowwise_data.device
    return device


def _mxfp8_swizzled(x) -> bool:
    meta = getattr(x, "get_metadata", None)
    if callable(meta):
        try:
            return bool(meta().get("with_gemm_swizzled_scales", False))
        except Exception:
            return True
    return False


def _mxfp8_operand(x, rows: int, k: int):
    data = x._rowwise_data
    if data.dtype != torch.uint8 or not data.is_contiguous():
        raise ValueError("MXFP8 rowwise data must be contiguous uint8")
    scale = packed_scales_int32(x._rowwise_scale_inv, rows, k, _mxfp8_swizzled(x))
    return data.view(_MXFP8_DTYPE), scale


def try_gemm(
    A,
    B,
    out,
    out_dtype,
    quantization_params,
    gelu,
    gelu_in,
    alpha,
    beta,
    accumulate,
    layout,
    bias,
    grad,
    ub,
    extra_output,
    bulk_overlap,
):
    """Attempt a DeepGEMM launch; return TE's 4-tuple or ``None``."""
    if not env.enabled():
        return None
    if ub is not None or extra_output is not None or bulk_overlap:
        return None
    if gelu or bias is not None or quantization_params is not None:
        return None
    if alpha != 1.0:
        return None
    if (layout, bool(grad)) not in (("TN", False), ("NN", True), ("NT", True)):
        return None

    shape_a, shape_b = _shape(A), _shape(B)
    if shape_a is None or shape_b is None or len(shape_a) != 2 or len(shape_b) != 2:
        return None

    transa = layout[0] == "T"
    transb = layout[1] == "T"
    a0, a1 = shape_a
    b0, b1 = shape_b
    k = a1 if transa else a0
    m = a0 if transa else a1
    n = b1 if transb else b0
    if (b0 if transb else b1) != k or k <= 0 or m <= 0 or n <= 0:
        return None

    out_shape = (n, m)
    device = _device(A)
    if device is None or device != _device(B):
        return None
    dtype = out_dtype if out_dtype is not None else torch.bfloat16
    if dtype not in (torch.bfloat16, torch.float32):
        return None

    is_mxfp8 = _is_mxfp8(A) and _is_mxfp8(B)
    if is_mxfp8:
        is_bf16 = False
    else:
        is_bf16 = (
            isinstance(A, torch.Tensor)
            and isinstance(B, torch.Tensor)
            and A.dtype == torch.bfloat16
            and B.dtype == torch.bfloat16
        )
    if not is_mxfp8 and not is_bf16:
        return None
    if is_mxfp8 and (grad or not env.mxfp8_enabled() or k % 32 != 0):
        return None
    if is_bf16 and not env.bf16_enabled():
        return None

    if out is None:
        out = torch.empty(out_shape, dtype=dtype, device=device)
    elif tuple(out.shape) != out_shape or not out.is_contiguous() or out.device != device:
        return None

    bk = backend()
    if bk is None:
        return None

    dtype_name = "mxfp8" if is_mxfp8 else "bf16"
    try:
        if is_bf16:
            if layout == "TN":
                op, lhs, rhs = "nt", B, A
            elif layout == "NN":
                op, lhs, rhs = "tn", B.transpose(0, 1), A
            else:  # NT
                op, lhs, rhs = "tn", B, A
            if not bk.supports(op=op, dtype=dtype_name, grad=bool(grad)):
                return None
            bk.gemm(op=op, dtype=dtype_name, a=lhs, b=rhs, out=out, accumulate=accumulate)
        else:
            op = "nt"
            if not bk.supports(op=op, dtype=dtype_name, grad=bool(grad)):
                return None
            a_data, a_scale = _mxfp8_operand(B, rows=b0, k=k)
            b_data, b_scale = _mxfp8_operand(A, rows=a0, k=k)
            bk.gemm(
                op=op,
                dtype=dtype_name,
                a=(a_data, a_scale),
                b=(b_data, b_scale),
                out=out,
                accumulate=accumulate,
            )
    except Exception as exc:  # fall back on any shape/layout/kernel mismatch
        _warn(f"{type(exc).__name__}: {exc}")
        return None

    STATS[dtype_name] += 1
    return out, None, None, None

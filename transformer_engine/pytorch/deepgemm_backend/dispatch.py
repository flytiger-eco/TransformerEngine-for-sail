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

Operands may have leading dimensions; TE folds them with
``flat_2d_dims = (prod(shape[:-1]), shape[-1])``. The row-major output shape is
``(n, m)`` for ``transb=True`` and ``(*B.shape[:-1], m)`` otherwise, where
``m = A0 if transa else A1`` and ``n = B1 if transb else B0`` on the folded
2-D shapes.

Backend-specific capabilities live in ``backends/``; this module only performs
the shared contract checks and operand normalization.
"""

import torch

from . import env
from .availability import backend
from .scale_layout import MXFP8_BLOCK, columnwise_scales_to_compact, packed_scales_int32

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


def _flat2d_dims(shape):
    rows = 1
    for dim in shape[:-1]:
        rows *= dim
    return rows, shape[-1]


def _flat2d(x, shape):
    if len(shape) == 2:
        return x
    rows, cols = _flat2d_dims(shape)
    return x.reshape(rows, cols)


def _mxfp8_swizzled(x) -> bool:
    meta = getattr(x, "get_metadata", None)
    if callable(meta):
        try:
            return bool(meta().get("with_gemm_swizzled_scales", False))
        except Exception:
            return True
    return False


def _mxfp8_operand(x, usage: str):
    """Return DeepGEMM ``(data, packed_scale)`` for an MXFP8 storage operand.

    ``rowwise`` serves the tensor as-is (``[rows, cols]``); ``columnwise``
    serves its transposed view (``[cols, rows]``), matching TE's operand
    selection in ``general_gemm``.
    """
    shape = tuple(x.shape)
    if len(shape) < 2:
        raise ValueError("MXFP8 operands must have at least 2 dims")
    rows, cols = _flat2d_dims(shape)
    if rows % MXFP8_BLOCK != 0 or cols % MXFP8_BLOCK != 0:
        raise ValueError("MXFP8 operands require 32-aligned dimensions")
    swizzled = _mxfp8_swizzled(x)
    if usage == "rowwise":
        data = x._rowwise_data
        scale_inv = x._rowwise_scale_inv
        if data is None or scale_inv is None:
            raise ValueError("missing MXFP8 rowwise data or scales")
        if data.dtype != torch.uint8 or not data.is_contiguous():
            raise ValueError("MXFP8 rowwise data must be contiguous uint8")
        data_2d = _flat2d(data, tuple(data.shape))
        return data_2d.view(_MXFP8_DTYPE), packed_scales_int32(scale_inv, rows, cols, swizzled)
    if usage == "columnwise":
        data = x._columnwise_data
        scale_inv = x._columnwise_scale_inv
        if data is None or scale_inv is None:
            raise ValueError("missing MXFP8 columnwise data or scales")
        if data.dtype != torch.uint8 or not data.is_contiguous():
            raise ValueError("MXFP8 columnwise data must be contiguous uint8")
        compact = columnwise_scales_to_compact(scale_inv, rows, cols, swizzled)
        scale = packed_scales_int32(
            compact.transpose(0, 1).contiguous(), rows=cols, k=rows, swizzled=False
        )
        data_2d = _flat2d(data, tuple(data.shape)).view(_MXFP8_DTYPE)
        return data_2d.transpose(0, 1), scale
    raise ValueError(f"unknown MXFP8 usage: {usage!r}")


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
        _warn("userbuffers/extra_output/bulk_overlap")
        return None
    if gelu or bias is not None or quantization_params is not None:
        _warn("epilogue (gelu/bias/output-quant)")
        return None
    if alpha != 1.0:
        _warn(f"alpha={alpha}")
        return None
    if (layout, bool(grad)) not in (("TN", False), ("NN", True), ("NT", True)):
        _warn(f"layout/grad ({layout}, {grad})")
        return None

    shape_a, shape_b = _shape(A), _shape(B)
    if shape_a is None or shape_b is None or min(len(shape_a), len(shape_b)) < 2:
        _warn(f"shape ({shape_a}, {shape_b})")
        return None

    transa = layout[0] == "T"
    transb = layout[1] == "T"
    a0, a1 = _flat2d_dims(shape_a)
    b0, b1 = _flat2d_dims(shape_b)
    k = a1 if transa else a0
    m = a0 if transa else a1
    n = b1 if transb else b0
    if (b0 if transb else b1) != k or k <= 0 or m <= 0 or n <= 0:
        _warn(f"incompatible dims a={shape_a} b={shape_b}")
        return None

    out_shape = (n, m) if transb else tuple(shape_b[:-1]) + (m,)
    device = _device(A)
    if device is None or device != _device(B):
        _warn("device mismatch")
        return None
    dtype = out_dtype if out_dtype is not None else torch.bfloat16
    if dtype not in (torch.bfloat16, torch.float32):
        _warn(f"out dtype {dtype}")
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
        _warn(f"input dtype unsupported ({getattr(A, 'dtype', None)})")
        return None
    if is_mxfp8 and (not env.mxfp8_enabled() or k % 32 != 0):
        _warn("mxfp8 gate (disabled/k%32)")
        return None
    if is_bf16 and not env.bf16_enabled():
        _warn("bf16 disabled")
        return None

    if out is None:
        out = torch.empty(out_shape, dtype=dtype, device=device)
    elif (
        tuple(out.shape) != out_shape
        or not out.is_contiguous()
        or out.device != device
    ):
        _warn(f"out mismatch shape={tuple(out.shape)} want={out_shape} contig={out.is_contiguous()}")
        return None

    bk = backend()
    if bk is None:
        _warn("backend unavailable")
        return None

    dtype_name = "mxfp8" if is_mxfp8 else "bf16"
    try:
        out_2d = out.reshape(n, m)
        if is_bf16:
            a_2d = _flat2d(A, shape_a)
            b_2d = _flat2d(B, shape_b)
            if layout == "TN":
                op, lhs, rhs = "nt", b_2d, a_2d
            elif layout == "NN":
                op, lhs, rhs = "tn", b_2d.transpose(0, 1), a_2d
            else:  # NT
                op, lhs, rhs = "tn", b_2d, a_2d
            if not bk.supports(op=op, dtype=dtype_name, grad=bool(grad)):
                _warn(f"{bk.name} does not support op={op} dtype={dtype_name} grad={grad}")
                return None
            bk.gemm(op=op, dtype=dtype_name, a=lhs, b=rhs, out=out_2d, accumulate=accumulate)
        else:
            op = "nt"
            if not bk.supports(op=op, dtype=dtype_name, grad=bool(grad)):
                _warn(f"{bk.name} does not support op={op} dtype={dtype_name} grad={grad}")
                return None
            usage_a = "rowwise" if transa else "columnwise"
            usage_b = "columnwise" if transb else "rowwise"
            a_data, a_scale = _mxfp8_operand(B, usage_b)
            b_data, b_scale = _mxfp8_operand(A, usage_a)
            bk.gemm(
                op=op,
                dtype=dtype_name,
                a=(a_data, a_scale),
                b=(b_data, b_scale),
                out=out_2d,
                accumulate=accumulate,
            )
    except Exception as exc:  # fall back on any shape/layout/kernel mismatch
        _warn(f"{type(exc).__name__}: {exc}")
        return None

    STATS[dtype_name] += 1
    op_key = f"{dtype_name}_{op}"
    STATS[op_key] = STATS.get(op_key, 0) + 1
    return out, None, None, None

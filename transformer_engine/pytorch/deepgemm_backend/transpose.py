# SPDX-License-Identifier: Apache-2.0
"""Private V900 MXFP8 GEMM operands. Model parameters retain their native layout."""

from functools import lru_cache

import torch

from . import env
from .availability import backend


@lru_cache(maxsize=None)
def _has_casts(device, grouped):
    """Cache static device and extension capabilities, never stream or flag state."""
    import transformer_engine_torch as tex
    from ..utils import is_ppu_device

    return (
        torch.cuda.get_device_capability(device) == (9, 0)
        and is_ppu_device(device)
        and callable(getattr(tex, "_v900_mxfp8_quantize_transpose", None))
        and (not grouped or callable(getattr(tex, "_v900_mxfp8_multi_quantize", None)))
    )


def unavailable(reason):
    """Only used before creating private SS buffers."""
    if env.transpose_ss(explicit=True):
        raise RuntimeError(f"NVTE_DEEPGEMM_TRANSPOSE_SS=1 requires {reason}")
    return False


def required(*, grouped=False):
    """Require the Sail route only when explicitly requested for this path."""
    return env.transpose_ss(explicit=True) and enabled(grouped=grouped)


def enabled(*, grouped=False):
    """Check the whole forward/backward path before choosing a storage layout."""
    if not env.transpose_ss() or (grouped and not env.grouped_enabled()):
        return False
    bk = backend()
    if bk is None:
        return unavailable("DeepGEMM-for-sail")
    if bk.name != "sail":
        return False
    if not bk.supports(op="nt", dtype="mxfp8", grad=False):
        return unavailable("ppu0017_fp8_gemm_nt and prepacked TE scales")
    if grouped and not all(
        bk.supports_grouped(layout=layout, dtype="mxfp8") for layout in ("TN", "NN", "NT")
    ):
        return unavailable("both M-grouped and K-grouped NT APIs")
    if not torch.cuda.is_initialized() or not _has_casts(torch.cuda.current_device(), grouped):
        return unavailable("V900 with native MXFP8 transpose casts")
    if torch.cuda.is_current_stream_capturing():
        return unavailable("eager execution")
    return True


def pack(x, cast):
    """Pad the cast tile only. Keep the scale panels but trim both data matrices."""
    if x.ndim < 2 or not x.numel() or x.dtype != torch.bfloat16:
        raise ValueError("Expected a nonempty BF16 matrix")
    n = x.size(-1)
    m = x.numel() // n
    if m % 32 or n % 32:
        raise ValueError("MXFP8 transpose requires complete 32-element blocks")
    mp, np = (m + 127) // 128 * 128, (n + 127) // 128 * 128
    if mp * np >= 2**31 or mp // 32 > 65535:
        raise ValueError("Matrix exceeds the V900 transpose kernel limits")
    src = x.reshape(m, n).contiguous()
    if (m, n) != (mp, np):
        src = torch.nn.functional.pad(src, (0, np - n, 0, mp - m))
    elif src.data_ptr() % 16:
        src = src.clone()
    # One global transpose even for an activation shared across experts.
    row, col, sr, sc = cast(src.unsqueeze(0))
    row = row.view(mp, np)[:m, :n].contiguous()
    col = col.view(np, mp)[:n, :m].contiguous()
    return row, col, sr.view(mp, np // 32), sc.view(mp // 32, np)


def _wrap(x, q, buffers, cache):
    from ..tensor.mxfp8_tensor import MXFP8Tensor, MXFP8TensorStorage

    row, col, sr, sc = buffers
    cls = MXFP8Tensor if cache else MXFP8TensorStorage
    attrs = (
        dict(shape=x.shape, dtype=x.dtype, device=x.device) if cache else dict(fake_dtype=x.dtype)
    )
    # Preserve logical tensor shape and semantics. The column strides survive
    # save_for_backward and make the transposed GEMM operand a zero-copy view.
    result = cls(
        rowwise_data=row.view(x.shape) if q.rowwise_usage else None,
        columnwise_data=col.t().view(x.shape) if q.columnwise_usage else None,
        rowwise_scale_inv=sr if q.rowwise_usage else None,
        columnwise_scale_inv=sc if q.columnwise_usage else None,
        quantizer=q,
        fp8_dtype=q.dtype,
        with_gemm_swizzled_scales=True,
        **attrs,
    )
    # A saved activation or cached weight can outlive the SS dispatch setting.
    result._v900_ss_column = q.columnwise_usage
    return result


def quantize(x, q, *, cache=False):
    """Dual cast for a private activation or a BF16 weight workspace."""
    import transformer_engine_torch as tex

    return _wrap(x, q, pack(x, tex._v900_mxfp8_quantize_transpose), cache)


def batch_weights(weights, quantizers, cache):
    """Batch equally shaped BF16 experts within the native pointer-table limit."""
    import transformer_engine_torch as tex

    m, n = weights[0].shape
    if not m or not n:
        raise ValueError("Expected nonempty expert matrices")
    # The native launch accepts at most 32 pointers and INT_MAX elements.
    batch = min(32, (2**31 - 1) // (m * n))
    if (
        not batch
        or m % 128
        or n % 128
        or any(w.shape != (m, n) or not w.is_contiguous() or w.data_ptr() % 16 for w in weights)
    ):
        return [quantize(w, q, cache=cache) for w, q in zip(weights, quantizers)]
    result = []
    for start in range(0, len(weights), batch):
        chunk = weights[start : start + batch]
        row, col, sr, sc = tex._v900_mxfp8_multi_quantize(chunk)
        buffers = zip(
            row.view(-1, m, n),
            col.view(-1, n, m),
            sr.view(-1, m, n // 32),
            sc.view(-1, m // 32, n),
        )
        for i, parts in enumerate(buffers):
            result.append(_wrap(chunk[i], quantizers[start + i], parts, cache))
    return result


def valid_splits(rows):
    """Empty experts are allowed within a nonempty, tile-aligned batch."""
    return sum(rows) > 0 and all(r >= 0 and r % 128 == 0 for r in rows)


def valid_main_grads(weights):
    """Inspect already allocated gradients without triggering deferred FSDP allocation."""
    for weight in weights:
        grad = vars(weight).get("main_grad")
        if grad is None:
            continue
        data = getattr(grad, "rowwise_data", grad)
        if (
            not isinstance(data, torch.Tensor)
            or data.dtype != torch.float32
            or not data.is_contiguous()
        ):
            return False
    return True


def grouped_cast(x, q, splits, offsets, rows):
    """Keep global column scales in the same tile order as the global transpose."""
    import transformer_engine_torch as tex
    from ..tensor.storage.grouped_tensor_storage import GroupedTensorStorage

    if len(rows) != splits.numel() or sum(rows) != x.size(0) or not valid_splits(rows):
        raise ValueError("V900 MXFP8 requires 128-aligned per-expert token counts")
    row, col, sr, sc = pack(x, tex._v900_mxfp8_quantize_transpose)
    result = GroupedTensorStorage(
        shape=tuple(x.shape),
        dtype=x.dtype,
        num_tensors=len(rows),
        shapes=[(r, x.size(1)) for r in rows],
        quantizer=q,
        data=row.view(-1) if q.rowwise_usage else None,
        columnwise_data=col.view(-1) if q.columnwise_usage else None,
        scale_inv=sr.view(-1) if q.rowwise_usage else None,
        columnwise_scale_inv=sc.view(-1) if q.columnwise_usage else None,
        first_dims=splits,
        tensor_offsets=offsets * x.size(1),
        with_gemm_swizzled_scales=True,
    )
    result._global_mxfp8_transpose = True
    return result

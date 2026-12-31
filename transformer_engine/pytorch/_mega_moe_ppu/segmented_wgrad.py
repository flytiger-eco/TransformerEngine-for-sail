"""Accumulate segmented BF16 expert weight gradients in FP32."""

from functools import lru_cache
import hashlib
import os

INFO = {}


def _check_tile(block_m, block_n):
    if (block_m, block_n) not in ((256, 256), (128, 256), (256, 128)):
        raise ValueError("Unsupported segmented wgrad tile")


@lru_cache(None)
def kernel(block_m=256, block_n=256, inline_chunks=0, fc2_only=False):
    import torch
    from . import grouped_gemm as compiler

    _check_tile(block_m, block_n)
    if inline_chunks not in range(5):
        raise ValueError("Require zero to four inline chunks")
    options = {
        "NVTE_SEGMENT_M": block_m,
        "NVTE_SEGMENT_N": block_n,
        "NVTE_INLINE_CHUNKS": inline_chunks,
        "NVTE_FC2_ONLY": fc2_only,
    }
    source = "".join(f"#define {name} {int(value)}\n" for name, value in options.items())
    source += (compiler.INCLUDE.parent / "segmented_wgrad.cu").read_text()
    if inline_chunks:
        types = (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.int32)
        operands = tuple((f"operand_{i}", t) for i, t in enumerate(types * inline_chunks))
    else:
        operands = (("table", torch.int64),)
    args = operands + (
        ("d1", torch.int64),
        ("d2", torch.int64),
        ("chunks", int),
        ("experts", int),
        ("grid", int),
        ("stream", torch.cuda.Stream),
    )
    INFO.update(
        generated_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        block_m=block_m,
        block_n=block_n,
        accumulate="FP32 across segments",
    )
    suffix = str(inline_chunks) if inline_chunks else ""
    name = "mega_segmented_fp32_wgrad" + suffix + ("_fc2" if fc2_only else "")
    return compiler.build(name, args, source)


def accumulate(segments, d1, d2, grid=None, fc2_only=False):
    import torch
    from .grouped_gemm import get_num_sms

    if not 1 <= len(segments) <= 4:
        raise ValueError("Require 1..4 segments")
    device = d1.device
    for dz, x, gy, h, rows in segments:
        operands = (gy, h) if fc2_only else (dz, x, gy, h)
        expected_widths = [2048, 512] if fc2_only else [1024, 2048, 2048, 512]
        if any(
            a.device != device or not a.is_contiguous() or a.dtype != torch.bfloat16 or a.ndim != 2
            for a in operands
        ):
            raise ValueError("Expected contiguous BF16 segments on one device")
        if [a.shape[1] for a in operands] != expected_widths or len(
            {a.shape[0] for a in operands}
        ) != 1:
            raise ValueError("Expected Qwen expert shapes")
        if (
            rows.dtype != torch.int32
            or rows.device != device
            or not rows.is_contiguous()
            or rows.ndim != 1
            or rows.numel() != d1.numel() + 1
        ):
            raise ValueError("Invalid row offsets")
    if (
        d1.ndim != 1
        or d2.ndim != 1
        or d1.numel() < 1
        or device.type != "cuda"
        or d1.dtype != torch.int64
        or d2.dtype != torch.int64
        or d2.device != device
        or d1.numel() != d2.numel()
        or not d1.is_contiguous()
        or not d2.is_contiguous()
    ):
        raise ValueError("Invalid FP32 gradient-pointer tables")
    block_m, block_n = map(
        int, os.environ.get("MEGA_MOE_SEGMENTED_WGRAD_TILE", "256x256").split("x")
    )
    _check_tile(block_m, block_n)
    grid = int(os.environ.get("MEGA_MOE_SEGMENTED_WGRAD_GRID", "0")) if grid is None else grid
    if grid < 0:
        raise ValueError("Grid must be nonnegative")
    grid = grid or get_num_sms()
    inline = os.environ.get("MEGA_MOE_INLINE_WGRAD_TABLE") == "1"
    if inline:
        inputs = tuple(tensor for segment in segments for tensor in segment)
    else:
        inputs = (
            torch.tensor([[a.data_ptr() for a in s] for s in segments], dtype=torch.int64).to(
                device, non_blocking=True
            ),
        )
    with torch.cuda.device(device):
        torch.cuda.current_blas_handle()
        result = kernel(block_m, block_n, len(segments) if inline else 0, fc2_only)(
            *inputs,
            d1,
            d2,
            len(segments),
            d1.numel(),
            grid,
            torch.cuda.current_stream(),
        )
    if result:
        raise RuntimeError("Segmented wgrad launch failed: " + str(result))
    INFO.update(chunks=len(segments), grid=grid)

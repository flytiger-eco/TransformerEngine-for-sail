# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Conversion of TE MXFP8 (E8M0, 1x32) scales into DeepGEMM's FP32 form.

TE stores scale inverses as padded ``uint8`` E8M0 tensors:

* rowwise:    ``[round_up(rows, 128), round_up(k / 32, 4)]``
* columnwise: ``[round_up(rows / 32, 4), round_up(k, 128)]``

DeepGEMM accepts unpacked FP32 scales of shape ``[rows, ceil(k / 32)]`` whose
values are exact powers of two, and performs the UE8M0 packing itself. Feeding
it FP32 avoids duplicating the packing/transpose logic and keeps the adapter
correct across DeepGEMM revisions.
"""

import torch

MXFP8_BLOCK = 32


def _to_fp32_pow2(sf_u8: torch.Tensor) -> torch.Tensor:
    # E8M0: value = 2 ** (byte - 127); 0xFF is NaN and is left as inf.
    return torch.pow(2.0, sf_u8.to(torch.int32).to(torch.float32) - 127.0)


def unswizzle_128x4(sf_u8: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Invert TE's cuBLAS 128x4 scale swizzle (mirrors TE's reference recipe).

    The swizzled buffer is a permutation of a ``[round_up(rows,128),
    round_up(k_blocks,4)]`` tile viewed as ``[m_tiles, k_tiles, 32, 4, 4]``.
    """
    k_blocks = (k + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    rounded_m = ((rows + 127) // 128) * 128
    rounded_k = ((k_blocks + 3) // 4) * 4
    if sf_u8.numel() != rounded_m * rounded_k:
        raise ValueError(
            f"swizzled scale buffer has {sf_u8.numel()} elements, expected {rounded_m * rounded_k}"
        )
    tmp = sf_u8.reshape(rounded_m // 128, rounded_k // 4, 32, 4, 4)
    tmp = tmp.permute(0, 3, 2, 1, 4)
    return tmp.reshape(rounded_m, rounded_k)[:rows, :k_blocks]


def packed_scales_int32(sf_u8: torch.Tensor, rows: int, k: int, swizzled: bool) -> torch.Tensor:
    """Convert TE E8M0 scales to DeepGEMM's packed int32, MN-major layout.

    Output: ``[rows, ceil(k/128)]`` int32 with strides ``(1, align(rows,4))``.
    Four consecutive 32-element blocks are packed little-endian into one int32,
    which is exactly TE's byte order after unswizzling.
    """
    k_blocks = (k + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    if swizzled:
        sf_u8 = unswizzle_128x4(sf_u8, rows, k)
    padded_k = ((k_blocks + 3) // 4) * 4
    if sf_u8.shape[0] < rows or sf_u8.shape[1] < padded_k:
        padded = torch.zeros((rows, padded_k), dtype=torch.uint8, device=sf_u8.device)
        copy_rows = min(rows, sf_u8.shape[0])
        copy_k = min(padded_k, sf_u8.shape[1])
        padded[:copy_rows, :copy_k] = sf_u8[:copy_rows, :copy_k]
        sf_u8 = padded
    else:
        sf_u8 = sf_u8[:rows, :padded_k].contiguous()

    packed = sf_u8.view(torch.int32)  # [rows, padded_k / 4]
    align_rows = ((rows + 3) // 4) * 4
    buf = torch.zeros((packed.shape[1], align_rows), dtype=torch.int32, device=sf_u8.device)
    buf[:, :rows] = packed.t()
    return buf.t()[:rows]


def rowwise_scales_to_fp32(sf_u8: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Slice TE rowwise E8M0 scales to ``[rows, k / 32]`` FP32."""
    k_blocks = (k + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    if sf_u8 is None or sf_u8.dim() != 2:
        raise ValueError("MXFP8 rowwise scales must be a 2-D uint8 tensor")
    if sf_u8.dtype != torch.uint8:
        raise ValueError(f"expected uint8 E8M0 scales, got {sf_u8.dtype}")
    if sf_u8.shape[0] < rows or sf_u8.shape[1] < k_blocks:
        raise ValueError(
            f"scale tensor {tuple(sf_u8.shape)} too small for rows={rows}, k_blocks={k_blocks}"
        )
    return _to_fp32_pow2(sf_u8[:rows, :k_blocks]).contiguous()


def columnwise_scales_to_fp32(sf_u8: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Expand TE columnwise E8M0 scales to ``[rows, k / 32]`` FP32.

    Columnwise scales hold one value per ``(32 rows, 128 k)`` tile. Expanding
    repeats each value along both axes, which matches DeepGEMM's broadcast
    semantics for ``gran_mn > 1`` inputs.
    """
    k_blocks = (k + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    if sf_u8 is None or sf_u8.dim() != 2:
        raise ValueError("MXFP8 columnwise scales must be a 2-D uint8 tensor")
    if sf_u8.dtype != torch.uint8:
        raise ValueError(f"expected uint8 E8M0 scales, got {sf_u8.dtype}")
    row_blocks = (rows + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    k_groups = (k + 127) // 128
    if sf_u8.shape[0] < row_blocks or sf_u8.shape[1] < k_groups:
        raise ValueError(
            f"scale tensor {tuple(sf_u8.shape)} too small for row_blocks={row_blocks}, "
            f"k_groups={k_groups}"
        )
    vals = _to_fp32_pow2(sf_u8[:row_blocks, :k_groups])
    vals = vals.repeat_interleave(MXFP8_BLOCK, dim=0)[:rows]
    vals = vals.repeat_interleave(128, dim=1)[:, :k_blocks]
    return vals.contiguous()

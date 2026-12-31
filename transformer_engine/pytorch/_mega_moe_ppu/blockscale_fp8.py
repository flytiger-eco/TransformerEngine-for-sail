"""Native PPU FP8 expert math for the live-slot pipeline."""

import os
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import torch

BLOCK_SIZE = 128


def enabled():
    value = os.environ.get("MEGA_MOE_FP8_BLOCK_SIZE")
    if value is None:
        return False
    if value != str(BLOCK_SIZE):
        raise ValueError(f"Live-slot FP8 requires block size {BLOCK_SIZE}")
    return True


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    from transformer_engine.common import _get_shared_object_file

    # Torch extensions use the CUDA-translated headers installed with TE core.
    headers = Path(_get_shared_object_file("core")).resolve().parents[1] / "include/cutlass3"
    paired = os.environ.get("MEGA_MOE_FP8_PAIRED_DECODE") == "1"
    flags = ["-O3", "-no-simt"]
    if paired:
        flags.append("-DMEGA_MOE_PAIRED_FP8_DECODE")
    return load(
        name="mega_moe_blockscale_fp8_reblock_compact_dp_paired_cuda" if paired else "mega_moe_blockscale_fp8_reblock_compact_dp_cuda",
        sources=[str(Path(__file__).parent / "csrc/blockscale_fp8.cu")],
        extra_include_paths=[str(headers)],
        extra_cuda_cflags=flags,
        verbose=False,
    )


def weights(table, weight, both=False):
    return extension().weights(
        table, *weight.shape, both,
        both and os.environ.get("MEGA_MOE_FP8_WEIGHT_CAST_AIU") == "1",
        both and os.environ.get("MEGA_MOE_FP8_WEIGHT_CAST_VECTOR") == "1",
    )


def transpose_weights(pair):
    q, scales = pair
    # Transposing a square quantization tile preserves its scale and FP8 values.
    q = extension().transposed_weights(q)
    return q, scales.transpose(1, 2).contiguous()


def linear(x, weight, rows, probabilities=None):
    return matmul(extension().rows(x, rows, probabilities), weight, rows)


def fc2_config(rows, experts, n, k):
    if (n, k) == (2048, 512) and rows >= experts * 1024:
        from .grouped_gemm import get_num_sms

        return get_num_sms(), 64, 128, 128, 32, 64, 2
    return None


def matmul(activations, weight, rows):
    x, scales = activations
    if x.size(0) and scales.stride(0) == 0:
        raise ValueError("FP8 expert projections require independent scales per token")
    experts, n, k = weight[0].shape
    output = x.new_empty((x.size(0), n), dtype=torch.bfloat16)
    config = fc2_config(x.size(0), experts, n, k)
    from .grouped_gemm import grouped_fp8
    grouped_fp8(x, scales, *weight, output, rows, config)
    return output


@lru_cache(None)
def _dz_pack_stream(device):
    return torch.cuda.Stream(device=device)


def launch_weight_gradient(a, sa, b, sb, table, offsets, m, n, scale_rows, stream):
    from .blockscale_wgrad import kernel

    vendor_schedule = os.environ.get("MEGA_MOE_FP8_WGRAD_VENDOR_SCHEDULE") == "1"
    packed_scales = sa.dtype == torch.uint8
    bf16_scales = sa.dtype == torch.bfloat16
    if sa.dtype != sb.dtype:
        raise ValueError("Expert wgrad operands must use the same scale format")
    prefetch_main_grad = (
        packed_scales and os.environ.get("MEGA_MOE_FP8_UE8M0_PREFETCH_MAIN_GRAD") == "1"
        or bf16_scales and os.environ.get("MEGA_MOE_FP8_BF16_SCALES_PREFETCH_MAIN_GRAD", "1") == "1"
    )
    launch = kernel(stages=5 if vendor_schedule else 4, vendor_schedule=vendor_schedule,
                    a_scale_rows=scale_rows, ue8m0=packed_scales,
                    prefetch_main_grad=prefetch_main_grad, bf16_scales=bf16_scales)
    status = launch(a, sa, b, sb, table, offsets, table.numel(), m, n, stream)
    if status:
        raise RuntimeError(f"Native blockscale FP8 wgrad launch failed: {status}")


def accumulate(segments, table1, table2, compressed=None, packed_x=(), combine_ready=None,
               second_projection_first=False, bf16_fc2=False, dense_bf16_dy=False):
    first, second = segments
    threads = int(os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_THREADS", "512"))
    stream = torch.cuda.current_stream(first[0].device)
    first_operands = list(first[:4])
    second_operands = list(second[:4])
    parallel_fc1_pack = (
        bf16_fc2 and second_projection_first
        and os.environ.get("MEGA_MOE_FP8_OVERLAP_BF16_FC2_PACK") == "1"
    )
    pack_stream = _dz_pack_stream(first[0].device) if parallel_fc1_pack else None
    if pack_stream is not None:
        pack_stream.wait_stream(stream)
    if bf16_fc2:
        if len(packed_x) != 3:
            raise ValueError("BF16 FC2 weight gradients require two segments with prepacked X and BF16 dZ")
        from .segmented_wgrad import accumulate as accumulate_bf16

        first_operands[2] = first_operands[2][:0]
        second_operands[2] = second_operands[2][:0]
        if second_projection_first:
            accumulate_bf16(segments, table1, table2, fc2_only=True)
            if combine_ready is not None:
                combine_ready.record(stream)
    with torch.cuda.stream(pack_stream) if pack_stream is not None else nullcontext():
        offsets, a1, sa1, b1, sb1, *second_pack = extension().wgrad_tiles(
            first_operands, second_operands,
            first[4], second[4], threads=threads,
            compressed=[] if compressed is None else compressed,
            aiu=compressed is not None and os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_AIU") == "1",
            prefetch_scales=compressed is not None and os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_PREFETCH_SCALES") == "1",
            aiu_bf16=compressed is not None and os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_AIU_BF16") == "1",
            store_words=int(os.environ.get("MEGA_MOE_FP8_WGRAD_STORE_WORDS", "1")) if compressed is not None else 1,
            packed_x=list(packed_x),
            reuse_dz_staging=compressed is not None and os.environ.get("MEGA_MOE_FP8_REUSE_DZ_STAGING") == "1",
            first_projection_only=bf16_fc2, dense_bf16_dy=dense_bf16_dy and not bf16_fc2,
        )
    if pack_stream is not None:
        for tensor in (*first, *second, *(compressed or ()), *packed_x):
            tensor.record_stream(pack_stream)
        stream.wait_stream(pack_stream)
        for tensor in (offsets, a1, sa1, b1, sb1):
            tensor.record_stream(stream)
    if bf16_fc2:
        launch_weight_gradient(a1, sa1, b1, sb1, table1, offsets, first[0].size(1), first[1].size(1), 1, stream)
        if not second_projection_first:
            if combine_ready is not None:
                combine_ready.record(stream)
            accumulate_bf16(segments, table1, table2, fc2_only=True)
        return
    a2, sa2, b2, sb2 = second_pack
    projections = (
        (a1, sa1, b1, sb1, table1, first[0].size(1), first[1].size(1), 1),
        (a2, sa2, b2, sb2, table2, first[2].size(1), first[3].size(1), 1),
    )
    if second_projection_first:
        projections = projections[::-1]
    for index, (a, sa, b, sb, table, m, n, scale_rows) in enumerate(projections):
        launch_weight_gradient(a, sa, b, sb, table, offsets, m, n, scale_rows, stream)
        if index == 0 and combine_ready is not None:
            combine_ready.record(stream)

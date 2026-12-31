"""Weighted SwiGLU recomputation and direct expert returns for Zero-CTA."""

import os
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load

    ppu = torch.cuda.get_device_name().startswith(("ZW-M890", "PPU-ZW"))
    return load(
        name="mega_moe_fused_ops_cuda",
        sources=[str(Path(__file__).parent / "csrc/fused_ops.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math"] + (["-no-simt"] if ppu else []),
        verbose=False,
    )


@lru_cache(None)
def _scatter_kernel(transpose, dense_payload):
    from . import grouped_gemm as compiler

    bm = 256
    bn, st, ctas = (256, 3, 1) if transpose else (128, 2, 2)
    k = 1024 if transpose else 512
    header_bytes = 0 if dense_payload else 16
    stride_bf16 = 2048 + header_bytes // 2
    code = f"""#define NVTE_MOE_SCATTER
#include <zero_cta_bf16.cuh>
using Kernel=moe_gemm::Projection<{bm},{bn},{st},{int(transpose)},2048,{k}>;
extern "C" __global__ __launch_bounds__(Kernel::kThreads,{ctas}) void scatter_kernel(moe_gemm::GroupedParams p){{extern __shared__ char smem[];Kernel::run(p,smem);}}
extern "C" void launch(void* x,void* table,void* rows,void* tiles,void* wire,void* inverse,int g,int sms,void* stream,int& return_code){{
 moe_gemm::GroupedParams p{{(const moe_gemm::bf16*)x,(const moe_gemm::bf16*const*)table,(moe_gemm::bf16*)((char*)wire+{header_bytes}),(const int*)rows,(const int*)tiles,g,2048,{k},(const int*)inverse,{stride_bf16}}};
 static bool configured=false;
 if(!configured){{return_code=hggcFuncSetAttribute(scatter_kernel,hggcFuncAttributeMaxDynamicSharedMemorySize,Kernel::kSmem);if(return_code)return;configured=true;}}
 scatter_kernel<<<sms*{ctas},Kernel::kThreads,Kernel::kSmem,(hggcStream_t)stream>>>(p);
 return_code=hggcGetLastError();
}}
"""
    args = (
        ("x", torch.bfloat16),
        ("table", torch.int64),
        ("rows", torch.int32),
        ("tiles", torch.int32),
        ("wire", torch.uint8),
        ("inverse", torch.int32),
        ("g", int),
        ("sms", int),
        ("stream", torch.cuda.Stream),
    )
    name = "mega_scatter_dx" if transpose else "mega_scatter_down"
    return compiler.build(name, args, code)


def scatter(
    x,
    weight,
    table,
    rows,
    tiles,
    wire,
    inverse,
    transpose,
    sms,
    coalesced=False,
    dense_payload=False,
):
    tensors = (x, weight, table, rows, tiles, wire, inverse)
    dtypes = (
        torch.bfloat16,
        torch.bfloat16,
        torch.int64,
        torch.int32,
        torch.int32,
        torch.uint8,
        torch.int32,
    )
    if any(
        not t.is_cuda or not t.is_contiguous() or t.dtype != d or t.device != x.device
        for t, d in zip(tensors, dtypes)
    ):
        raise ValueError("Invalid scatter tensor dtype, layout or device")
    n, k = 2048, 1024 if transpose else 512
    shape = (k, n) if transpose else (n, k)
    if dense_payload and (coalesced or not transpose):
        raise ValueError("Headerless BF16 scatter requires split dX")
    wire_width = n * 2 + (0 if dense_payload else 16)
    if (
        x.ndim != 2
        or x.shape[1] != k
        or tuple(weight.shape) != shape
        or tuple(wire.shape) != (x.shape[0] * (2 if coalesced else 1), wire_width)
        or inverse.numel() != x.shape[0]
        or rows.numel() != table.numel() + 1
        or tiles.numel() != table.numel() + 1
        or sms <= 0
    ):
        raise ValueError("Invalid scatter GEMM dimensions")
    if os.environ.get("HGGC_WARM_UP"):
        raise RuntimeError("Scatter verification requires actual kernel execution")
    if not x.shape[0]:
        return
    with torch.cuda.device(x.device):
        _scatter_kernel(transpose, dense_payload)(
            x,
            table,
            rows,
            tiles,
            wire,
            inverse,
            table.numel(),
            int(sms),
            torch.cuda.current_stream(),
        )


def return_wire(
    x,
    weight,
    table,
    rows,
    tiles,
    probability,
    mapping,
    transpose=False,
    inverse=None,
    return_inverse=False,
    output=None,
):
    """Write the expert projection directly into the return buffer."""
    if os.environ.get("MEGA_MOE_GEMM_PRESET", "default") != "default":
        raise ValueError("Scatter epilogue requires qualified default GEMM configuration")
    from .grouped_gemm import get_num_sms

    ext = extension()
    if inverse is None:
        wire, inverse, ok = ext.prepare(mapping, probability, rows, 2048, output)
        torch._assert_async(ok.bool(), "Invalid fused return permutation")
    else:
        # This exact map/inverse pair was validated in forward and saved by autograd.
        wire = ext.prepare_cached(mapping, probability, output)
    scatter(x, weight, table, rows, tiles, wire, inverse, transpose, get_num_sms())
    return (wire, inverse) if return_inverse else wire

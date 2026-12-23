# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""In-process NVRTC and cooperative launches for V900 MegaMoE."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

import torch
from cuda.bindings import driver as cu, nvrtc


# Four FP8 data and E8M0 scale stages, their barriers and the BF16 epilogue.
_SMEM = 4 * 384 * 132 + 4 * 16 + 8 * 8 * 68 * 4
# NN projections reuse the wgrad scratch, with additional space for the NN pipeline.
_NN_SMEM = max(_SMEM, 231424)
_U64 = ct.c_uint64


class _Args(ct.Structure):
    """Match Args in v900_moe.hpp. Unused arguments are initialized to zero."""

    _fields_ = [("peers", _U64 * 8), ("weights", _U64 * 224)] + [
        (name, _U64)
        for name in (
            "lr_bits route tiles offsets prob rows cap k rank experts input data sa sb out "
            "src src_sf dest sync z dh act act_sf act_col act_csf w1_sf w2_sf sums dp "
            "cx csx cdy csdy cy csy"
        ).split()
    ]


def _checked(result):
    code, *values = result
    if int(code):
        raise RuntimeError(f"V900 MegaMoE RTC failed with {code!r}")
    return values[0] if values else None


def _include_paths():
    root = Path(__file__).resolve().parents[2]
    paths = [
        root / "transformer_engine/common/gemm/actlize_overlay/include",
        root / "include/cutlass3",
    ]
    if os.getenv("NVTE_CUTLASS3_INCLUDE_DIR"):
        paths.insert(0, Path(os.environ["NVTE_CUTLASS3_INCLUDE_DIR"]))
    overlay = next((p for p in paths if (p / "nvte/v900_moe.hpp").is_file()), None)
    if overlay is None:
        raise RuntimeError("Set NVTE_CUTLASS3_INCLUDE_DIR to the updated TE RTC include tree")
    paths = [root / "include/cutlass3_v900", root / "3rdparty/cutlass3/include"]
    if os.getenv("NVTE_V900_CUTLASS_DIR"):
        paths.insert(0, Path(os.environ["NVTE_V900_CUTLASS_DIR"]) / "include")
    vendor = next((p for p in paths if (p / "ppu/cute/arch/mma_acompute10700.hpp").is_file()), None)
    if vendor is None:
        raise RuntimeError("Set NVTE_V900_CUTLASS_DIR to the V900 CUTLASS checkout")
    sdk = Path(
        os.getenv(
            "NVTE_CUDA_INCLUDE_PATH",
            Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include",
        )
    )
    return vendor, overlay, sdk, sdk / "cccl"


@lru_cache(None)
def _compile(header, source):
    # Match the grouped backend. The PPU disk cache can miss changes in
    # included headers. Cache the image and per-device modules in process.
    options = [
        b"--no-cache",
        b"--std=c++17",
        b"--gpu-architecture=sm_90a",
        b"-DNDEBUG",
        b"-DCUTE_ARCH_MMA_SM90A_ENABLED",
        b"-DCUTE_ARCH_TMA_SM90_ENABLED",
        *(f"-I{p}".encode() for p in _include_paths()),
    ]
    program = _checked(nvrtc.nvrtcCreateProgram(source, f"{header}.cu".encode(), 0, [], []))
    try:
        (status,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if int(status):
            log = bytes(_checked(nvrtc.nvrtcGetProgramLogSize(program)))
            _checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(
                f"{header} compilation failed ({status!r})\n{log.decode(errors='replace')}"
            )
        image = bytes(_checked(nvrtc.nvrtcGetCUBINSize(program)))
        _checked(nvrtc.nvrtcGetCUBIN(program, image))
        return image
    finally:
        _checked(nvrtc.nvrtcDestroyProgram(program))


@lru_cache(None)
def _module(device, header, source=None):
    """Load the RTC module in the requested device context."""
    if source is None:
        source = f"#include <nvte/{header}.hpp>\n".encode()
    return _checked(cu.cuModuleLoadData(_compile(header, source)))


def _dx_only(name, kimi, mixed_k):
    # The joint switch takes precedence. A separate K3 choice keeps dH and
    # both weight gradients on K32 while changing only the final dX dot.
    return (
        kimi
        and name.startswith("nvte_mega_moe_bwd")
        and not mixed_k
        and os.getenv("NVTE_V900_MOE_DX_K48") == "1"
    )


def _kernel(device, name, smem, kimi, accumulate, mixed_k=False, nn=False):
    return _kernel_for_mode(
        device, name, smem, kimi, accumulate, mixed_k, nn, _dx_only(name, kimi, mixed_k)
    )


@lru_cache(None)
def _kernel_for_mode(device, name, smem, kimi, accumulate, mixed_k, nn, dx_only):
    backward = name.startswith("nvte_mega_moe_bwd")
    source = (
        f"#define NVTE_GG_FWD_DX_K48 {int(mixed_k or dx_only)}\n"
        f"#define NVTE_MOE_DX_ONLY {int(dx_only)}\n"
        f"#define NVTE_MOE_KIMI {int(kimi)}\n"
        f"#define NVTE_MOE_NN {int(nn)}\n"
        f"#define NVTE_MOE_BACKWARD {int(backward)}\n"
        f"#define NVTE_MOE_ACCUMULATE {int(accumulate)}\n"
        "#include <nvte/v900_moe.hpp>\n"
    )
    module = _module(device, "v900_moe", source.encode())
    fn = _checked(cu.cuModuleGetFunction(module, name.encode()))
    if smem:
        attr = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        _checked(cu.cuFuncSetAttribute(fn, attr, smem))
    return fn


_kernel.cache_clear = _kernel_for_mode.cache_clear


def _map(tensor, rows, cols, height):
    u32, u64 = cu.cuuint32_t, cu.cuuint64_t
    return _checked(
        cu.cuTensorMapEncodeTiled(
            cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
            u32(2),
            tensor.data_ptr(),
            [u64(cols), u64(rows)],
            [u64(cols)],
            [u32(128), u32(height)],
            [u32(1), u32(1)],
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )


def launch(
    name,
    *,
    kimi,
    nn=False,
    accumulate=False,
    weights=(),
    peers=(),
    maps=(),
    grid=141,
    threads=256,
    cooperative=True,
    combine_barrier=None,
    **fields,
):
    """Pass TMA descriptors by value. Cooperative residency is required by the producer warps."""
    if len(maps) > 8 or len(peers) > 8 or len(weights) > 224:
        raise ValueError("V900 MegaMoE launch exceeds the descriptor or pointer table")
    args = _Args(
        **{key: v.data_ptr() if isinstance(v, torch.Tensor) else v for key, v in fields.items()}
    )
    args.peers = (_U64 * 8)(*(p.data_ptr() for p in peers))
    args.weights = (_U64 * 224)(*(w.data_ptr() for w in weights))
    descriptors = (_U64 * 128)()
    for i, spec in enumerate(maps):
        # K3 NN pulls contiguous SW128 panels except for the two strided
        # B operands (saved X and activation) of the weight gradients.
        if kimi and nn and i not in (5, 7):
            continue
        descriptor = _map(*spec)
        ct.memmove(ct.addressof(descriptors) + i * 128, descriptor.getPtr(), 128)
    argv = (ct.c_void_p * 2)(ct.addressof(args), ct.addressof(descriptors))
    smem = (_NN_SMEM if nn else _SMEM) if maps else 0
    mixed_k = (
        bool(maps)
        and os.getenv("NVTE_V900_MOE_FWD_DX_K48", os.getenv("NVTE_V900_MX_FWD_DX_K48")) == "1"
    )
    if kimi and name == "nvte_mega_moe_fwd":
        # K3 can benefit from K48 in FC1/FC2 while dgrad prefers K32.
        mixed_k = os.getenv("NVTE_V900_MOE_FWD_K48", "1" if mixed_k else "0") == "1"
    device = torch.cuda.current_device()
    func = _kernel(device, name, smem, kimi, accumulate, mixed_k, nn)
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    if not cooperative:
        _checked(
            cu.cuLaunchKernel(func, grid, 1, 1, threads, 1, 1, smem, stream, ct.addressof(argv), 0)
        )
        return
    launch_args = (grid, 1, 1, threads, 1, 1, smem, stream, ct.addressof(argv))
    tail = None
    finish_dx = None
    if kimi and nn:
        # Resolve all functions before the first launch. The stream boundary
        # isolates register lifetimes while keeping the same by-value ABI.
        backward = name == "nvte_mega_moe_bwd"
        if backward != (combine_barrier is not None):
            raise ValueError("K3 NN backward needs a peer barrier before dW1")
        suffix = "_wgrad" if backward else "_fc2"
        tail = _kernel(device, name + suffix, smem, kimi, accumulate, mixed_k, nn)
        if _dx_only(name, kimi, mixed_k):
            finish_dx = _kernel(device, name + "_dx", smem, kimi, accumulate, mixed_k, nn)
    _checked(cu.cuLaunchCooperativeKernel(func, *launch_args))
    if finish_dx is not None:
        _checked(
            cu.cuLaunchCooperativeKernel(
                finish_dx, grid, 1, 1, 288, 1, 1, smem, stream, ct.addressof(argv)
            )
        )
    if tail is not None:
        if combine_barrier is not None:
            combine_barrier.barrier(channel=2)
        _checked(cu.cuLaunchCooperativeKernel(tail, *launch_args))

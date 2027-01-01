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


def _all_k48(nn):
    return nn and os.getenv("NVTE_V900_MOE_ALL_K48") == "1"


def _separate_dx(name, kimi, nn, mixed_k):
    # Keep the dX suffix and the short-expert split when all six NN
    # projections use K48. Otherwise preserve the legacy switch precedence.
    return (
        (kimi or nn)
        and name.startswith("nvte_mega_moe_bwd")
        and (_all_k48(nn) or (not mixed_k and os.getenv("NVTE_V900_MOE_DX_K48") == "1"))
    )


def _kernel(
    device,
    name,
    smem,
    kimi,
    accumulate,
    mixed_k=False,
    nn=False,
    qwen=False,
    split=False,
    mapped_dw1=False,
    bulk_dw=0,
    release_dw=False,
    local_experts=0,
):
    all_k48 = _all_k48(nn) and name.startswith("nvte_mega_moe_")
    mixed_dw = (
        nn
        and name.startswith("nvte_mega_moe_bwd")
        and (all_k48 or os.getenv("NVTE_V900_MOE_DW_K48") == "1")
    )
    dx_only = _separate_dx(name, kimi, nn, mixed_k)
    # Qwen FC2 can share the full barrier of two K128 panels on longer
    # expert runs. Cache by schedule so FC1 and FC2 share a single module.
    pair_fc2 = (
        all_k48
        and qwen
        and name.startswith("nvte_mega_moe_fwd")
        and 0 < local_experts <= 48
    )
    # Only the 96-expert split has enough vacant M128 tails to shorten dH.
    # All backward entry points must agree on which saved rows are live.
    short_dh = all_k48 and qwen and split and local_experts == 96 and dx_only
    # With 12 local experts Qwen has longer dW1 reductions. Return the
    # last TMA slot before the register transpose on this BF16 path.
    if (
        all_k48
        and qwen
        and not accumulate
        and not split
        and local_experts == 12
        and name.startswith("nvte_mega_moe_bwd")
    ):
        release_dw = True
    return _kernel_for_mode(
        device,
        name,
        smem,
        kimi,
        accumulate,
        mixed_k,
        nn,
        dx_only,
        qwen,
        mixed_dw,
        split,
        mapped_dw1,
        bulk_dw,
        release_dw,
        all_k48,
        pair_fc2,
        short_dh,
    )


@lru_cache(None)
def _kernel_for_mode(
    device,
    name,
    smem,
    kimi,
    accumulate,
    mixed_k,
    nn,
    dx_only,
    qwen=False,
    mixed_dw=False,
    split=False,
    mapped_dw1=False,
    bulk_dw=0,
    release_dw=False,
    all_k48=False,
    pair_fc2=False,
    short_dh=False,
):
    backward = name.startswith("nvte_mega_moe_bwd")
    source = (
        f"#define NVTE_GG_FWD_DX_K48 {int(all_k48 or mixed_k or dx_only)}\n"
        f"#define NVTE_MOE_ALL_K48 {int(all_k48)}\n"
        f"#define NVTE_MOE_DX_ONLY {int(dx_only)}\n"
        f"#define NVTE_MOE_WGRAD_K48 {int(mixed_dw)}\n"
        f"#define NVTE_MOE_SPLIT_BACKWARD {int(split)}\n"
        f"#define NVTE_MOE_MAPPED_DW1 {int(mapped_dw1)}\n"
        f"#define NVTE_MOE_BULK_DW {int(bulk_dw)}\n"
        f"#define NVTE_MOE_DW_RELEASE {int(release_dw)}\n"
        f"#define NVTE_MOE_KIMI {int(kimi)}\n"
        f"#define NVTE_MOE_QWEN {int(qwen)}\n"
        f"#define NVTE_MOE_NN {int(nn)}\n"
        f"#define NVTE_MOE_BACKWARD {int(backward)}\n"
        f"#define NVTE_MOE_ACCUMULATE {int(accumulate)}\n"
        "#include <nvte/v900_moe.hpp>\n"
    )
    if pair_fc2:
        source = "#define NVTE_MOE_PAIR_FC2 1\n" + source
    if short_dh:
        source = "#define NVTE_MOE_SHORT_DH 1\n" + source
    module = _module(device, "v900_moe", source.encode())
    fn = _checked(cu.cuModuleGetFunction(module, name.encode()))
    if smem:
        attr = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        _checked(cu.cuFuncSetAttribute(fn, attr, smem))
    return fn


_kernel.cache_clear = _kernel_for_mode.cache_clear


def _map(tensor, rows, cols, height, *, packed=False):
    u32, u64 = cu.cuuint32_t, cu.cuuint64_t
    swizzle = cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
    if packed:
        # A pre-swizzled pack is a flat sequence of contiguous 128-byte
        # rows. W uses [expert, K/128, N, 128], saved inputs [K/128, N, 128].
        rows, cols = rows * cols // 128, 128
        swizzle = cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE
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
            swizzle,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )


def _grad_map(ptr, rows, cols):
    """One FP32 warp strip, 16 rows by 32 columns."""
    u32, u64 = cu.cuuint32_t, cu.cuuint64_t
    return _checked(
        cu.cuTensorMapEncodeTiled(
            cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
            u32(2),
            ptr,
            [u64(cols), u64(rows)],
            [u64(cols * 4)],
            [u32(32), u32(16)],
            [u32(1), u32(1)],
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )


@lru_cache(128)
def _grad_maps(device, stream, addresses, rows, cols):
    """Only reuse the descriptor upload on its original stream and device."""
    table = bytearray()
    for ptr in addresses:
        desc = _grad_map(ptr, rows, cols)
        table.extend(ct.string_at(desc.getPtr(), 128))
    return torch.frombuffer(table, dtype=torch.uint8).to(device=device, non_blocking=True)


def _independent_rows(addresses, size):
    """Whole-row read/modify/write requires disjoint, 512-byte aligned outputs."""
    ptrs = sorted(addresses)
    return all(p % 512 == 0 for p in ptrs) and all(
        b - a >= size for a, b in zip(ptrs, ptrs[1:])
    )


def _bulk_dw_mask(kimi, qwen, count, addresses, weights):
    """Select independent 512-byte updates for dW1 (bit 0) and dW2 (bit 1)."""
    # dW2 completes before dW1 starts. Aliasing within either projection
    # requires the original atomic epilogue for that projection only.
    if kimi:
        mask = {112: 3, 56: 2, 28: 2, 14: 3}.get(count, 0)
    elif qwen:
        mask = {96: 3, 48: 1, 24: 3, 12: 3}.get(count, 0)
    else:
        mask = 3 if count in (48, 24, 12, 6) else 0
    if mask & 1 and not _independent_rows(addresses[:count], weights[0].nbytes):
        mask &= ~1
    if mask & 2 and not _independent_rows(addresses[count : 2 * count], weights[count].nbytes):
        mask &= ~2
    return mask


def _fwd_mixed_k():
    joint = os.getenv("NVTE_V900_MOE_FWD_DX_K48", os.getenv("NVTE_V900_MX_FWD_DX_K48"))
    return os.getenv("NVTE_V900_MOE_FWD_K48", joint) == "1"


def combine_nn(slots, local_experts=0):
    """Launch the ordered local sum, or return None for the generic combine."""
    tokens, top, h = slots.shape
    if (
        tokens == 0
        or slots.dtype != torch.bfloat16
        or not slots.is_contiguous()
        or (h, top) not in ((3584, 16), (8192, 10), (5120, 6))
        or slots.data_ptr() % 512
    ):
        return None
    out = slots.new_empty(tokens, h)
    if out.data_ptr() % 512:
        return None
    # Reuse the FC1/FC2 module, including the forward K mode in its key.
    func = _kernel(
        slots.device.index, "nvte_mega_moe_fwd_sum", 0, h == 3584, False, _fwd_mixed_k(), True,
        h == 8192, local_experts=local_experts,
    )
    args = (_U64 * 3)(slots.data_ptr(), out.data_ptr(), tokens)
    argv = (ct.c_void_p * 3)(*(ct.addressof(args) + i * ct.sizeof(_U64) for i in range(3)))
    threads = 256
    grid = (tokens * (h // 8) + threads - 1) // threads
    stream = cu.CUstream(torch.cuda.current_stream(slots.device).cuda_stream)
    _checked(cu.cuLaunchKernel(func, grid, 1, 1, threads, 1, 1, 0, stream, ct.addressof(argv), 0))
    return out


def launch(
    name,
    *,
    kimi,
    qwen=False,
    nn=False,
    accumulate=False,
    weights=(),
    peers=(),
    maps=(),
    grid=141,
    threads=256,
    cooperative=True,
    combine_barrier=None,
    grad_stack=None,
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
    bulk_dw = 0
    mapped_dw1 = release_dw = False
    if nn and accumulate and name == "nvte_mega_moe_bwd":
        count = args.experts
        bulk_dw = _bulk_dw_mask(kimi, qwen, count, args.weights, weights)
        # Skip building an unused descriptor. A stack can use one TMA
        # map, while separate parameters need one descriptor per expert.
        if not (bulk_dw & 1) and kimi and count >= 28 and grad_stack is not None:
            args.data = grad_stack.data_ptr()
            desc = _grad_map(args.data, count * grad_stack.size(1), grad_stack.size(2))
            ct.memmove(ct.addressof(descriptors), desc.getPtr(), 128)
        elif (
            not (bulk_dw & 1)
            and not kimi
            and count >= (48 if qwen else 24)
            and not torch.cuda.is_current_stream_capturing()
        ):
            # During capture, keep the original pointer-only path so
            # replay never depends on the lifetime of an LRU entry.
            table = _grad_maps(
                weights[0].device,
                torch.cuda.current_stream().cuda_stream,
                tuple(args.weights[:count]),
                *weights[0].shape,
            )
            args.data = table.data_ptr()
        mapped_dw1 = bool(args.data and ((kimi and count == 56) or (qwen and count == 48)))
        if count != (112 if kimi else 96 if qwen else 48):
            release_dw = count == 56 if kimi else qwen or count in (6, 12)
    for i, spec in enumerate(maps):
        # NN uses bulk copies for A and tensor maps for B. Only K3 uses
        # strided saved inputs for the weight gradients (maps 5 and 7).
        if nn and i % 2 == 0:
            continue
        descriptor = _map(*spec, packed=nn and (not kimi or i in (1, 3)))
        ct.memmove(ct.addressof(descriptors) + i * 128, descriptor.getPtr(), 128)
    argv = (ct.c_void_p * 2)(ct.addressof(args), ct.addressof(descriptors))
    smem = (_NN_SMEM if nn else _SMEM) if maps else 0
    mixed_k = (
        bool(maps)
        and os.getenv("NVTE_V900_MOE_FWD_DX_K48", os.getenv("NVTE_V900_MX_FWD_DX_K48")) == "1"
    )
    if (kimi or nn) and name == "nvte_mega_moe_fwd":
        # FC1 and FC2 can benefit from K48 while dgrad prefers K32.
        mixed_k = _fwd_mixed_k()
    device = torch.cuda.current_device()
    backward = name == "nvte_mega_moe_bwd"
    # Local experts identify the shorter reductions. Splitting dH, dW2
    # and the dX prefix lets the compiler allocate registers separately.
    split = (
        nn
        and backward
        and _separate_dx(name, kimi, nn, mixed_k)
        and args.experts >= (56 if kimi else 48 if qwen else 24)
    )

    def resolve(suffix=""):
        return _kernel(
            device, name + suffix, smem, kimi, accumulate, mixed_k, nn, qwen, split, mapped_dw1,
            bulk_dw, release_dw, local_experts=args.experts,
        )

    func = resolve()
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    if not cooperative:
        _checked(
            cu.cuLaunchKernel(func, grid, 1, 1, threads, 1, 1, smem, stream, ct.addressof(argv), 0)
        )
        return
    launch_args = (grid, 1, 1, threads, 1, 1, smem, stream, ct.addressof(argv))
    tail = None
    finish_dx = None
    if nn:
        # Resolve all functions before the first launch. The stream boundary
        # isolates register lifetimes while keeping the same by-value ABI.
        if backward != (combine_barrier is not None):
            raise ValueError("NN backward needs a peer barrier before dW1")
        suffix = "_wgrad" if backward else "_fc2"
        tail = resolve(suffix)
        if _separate_dx(name, kimi, nn, mixed_k):
            finish_dx = resolve("_dx")
    middle = (resolve("_dw2"), resolve("_dx_prefix")) if split else ()
    # The paired gate/up projection uses eight consumer warps, one TMA
    # warp and seven activation warps. FC2 keeps the usual 384 threads.
    if nn and not backward:
        _checked(
            cu.cuLaunchCooperativeKernel(func, grid, 1, 1, 512, 1, 1, smem, stream, ct.addressof(argv))
        )
    else:
        _checked(cu.cuLaunchCooperativeKernel(func, *launch_args))
    for stage in middle:
        _checked(cu.cuLaunchCooperativeKernel(stage, *launch_args))
    if finish_dx is not None:
        # This independent queue starts at ticket zero. Match the 28-panel
        # K3 projection without taking a CTA away from dH or dW.
        dx_grid = 140 if kimi and args.experts == 112 and grid == 141 else grid
        _checked(
            cu.cuLaunchCooperativeKernel(
                finish_dx, dx_grid, 1, 1, 288, 1, 1, smem, stream, ct.addressof(argv)
            )
        )
    if tail is not None:
        if combine_barrier is not None:
            combine_barrier.barrier(channel=2)
        _checked(cu.cuLaunchCooperativeKernel(tail, *launch_args))

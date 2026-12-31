"""PPU1.5 grouped launches. Only the SDK compiler and TE's Actlize tree are needed."""

import ctypes
import fcntl
import hashlib
import subprocess
import shutil
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import get_default_build_root

INCLUDE = Path(__file__).resolve().parent / "csrc/include"


def actlize():
    packaged = INCLUDE / "actlize"
    if packaged.is_dir():
        return packaged / "include"
    return INCLUDE.parents[4] / "3rdparty/actlize/include"


def rtc_headers():
    packaged = INCLUDE / "rtc"
    if packaged.is_dir():
        return packaged
    return INCLUDE.parents[3] / "common/gemm/actlize_overlay/include"


def get_num_sms():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


@lru_cache(None)
def header_digest(bf16):
    header = "zero_cta_bf16.cuh" if bf16 else "zero_cta_fp8.cuh"
    digest = hashlib.sha256((INCLUDE / header).read_bytes())
    digest.update((INCLUDE / "zero_cta_scatter.cuh").read_bytes())
    if bf16:
        for path in sorted(rtc_headers().rglob("*.hpp")):
            digest.update(path.read_bytes())
        digest.update((actlize() / "ppu_include.hpp").read_bytes())
    else:
        digest.update((actlize() / "cutlass/gemm/collective/ppu_mma_aiu_multistage_with_scale.hpp").read_bytes())
    return digest.digest()


def build(name, args, code):
    """Compile once across EP ranks and keep the shared library alive with its launcher."""
    compiler = Path("/usr/local/PPU_SDK/bin/hgcc")
    flags = ["-std=c++17", "-shared", "-x", "hg", "-arch=ppu_15", "-O3", "-Xcompiler",
             "-fPIC", "-ftemplate-depth=8192", "-DUSE_HGGC", "-DUSE_CLANG", "-DUSE_ACWRAPPER",
             "-I" + str(INCLUDE), "-I" + str(actlize()), "-I" + str(actlize().parent), "-I" + str(actlize().parent / "tools/util/include")]
    tuning = ["-ppu-patch-fence-ppu=false", "-wno-loop-miss-transform",
              "-ppu-cg-to-kp1=true", "-ppu-fix-uninit=true"]
    if "gemm_fp8" in name:
        tuning += ["-ppu-blksync-nb-schedule-boundary=true", "-ppu-simt-branch=false",
                   "-ppu-adjust-tsm-valu-war=13", "-ppu-reassign-subregs=true",
                   "-ppu-pref-fma-reuse=true", "-ppu-pref-mma-reuse=true"]
    else:
        tuning.append("-ppu-simt-branch=false")
    for flag in tuning:
        flags.extend(["-Xllvm", flag])
    bf16 = "#include <zero_cta_bf16.cuh>" in code
    key = hashlib.sha256(header_digest(bf16))
    key.update(str((compiler.stat().st_mtime_ns, flags, code)).encode())
    directory = Path(get_default_build_root()) / "te_zero_cta" / key.hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    lib = directory / "kernel.so"
    if not lib.exists():
        with (directory / "build.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not lib.exists():
                if bf16:
                    # Quoted paths in the umbrella must resolve TE's overrides first.
                    shutil.copyfile(actlize() / "ppu_include.hpp", directory / "ppu_include.hpp")
                    flags[:0] = ["-I" + str(directory), "-I" + str(rtc_headers())]
                src = directory / "kernel.cu"
                src.write_text(code)
                tmp = lib.with_suffix(".tmp.so")
                subprocess.run([str(compiler), *flags, str(src), "-o", str(tmp)], check=True)
                tmp.replace(lib)
    launch = ctypes.CDLL(str(lib)).launch
    launch.restype = None
    launch.argtypes = [ctypes.c_int if kind is int else ctypes.c_void_p for _, kind in args]
    launch.argtypes += [ctypes.POINTER(ctypes.c_int)]

    def invoke(*values):
        status = ctypes.c_int()
        launch(*(v if isinstance(v, int) else v.cuda_stream if hasattr(v, "cuda_stream")
                 else v.data_ptr() for v in values), ctypes.byref(status))
        if status.value:
            raise RuntimeError(f"{name} launch failed with PPU status {status.value}")
        return status.value

    return invoke


@lru_cache(None)
def _bf16_kernel(ctas, template, wgrad):
    if wgrad:
        header = "wgrad"
        params = "WgradParams"
        values = """(const moe_gemm::bf16*)a, (const moe_gemm::bf16*)b,
                    (void* const*)table, rows, g, m, n"""
    else:
        header = "projection"
        params = "GroupedParams"
        values = """(const moe_gemm::bf16*)a, (const moe_gemm::bf16*const*)table,
                    (moe_gemm::bf16*)b, rows, tiles, g, m, n"""
    source = f"""
#include <zero_cta_bf16.cuh>
using Kernel = moe_gemm::{template};
extern "C" __global__ __launch_bounds__(Kernel::kThreads,{ctas})
void grouped(moe_gemm::{params} p) {{
    extern __shared__ char smem[];
    Kernel::run(p,smem);
}}
extern "C" void launch(void* a, void* b, void* table, int* rows, int* tiles,
                       int g, int m, int n, int sms, void* stream, int& status) {{
    moe_gemm::{params} p{{{values}}};
    status = hggcFuncSetAttribute(grouped,hggcFuncAttributeMaxDynamicSharedMemorySize,Kernel::kSmem);
    if (status) return;
    grouped<<<sms*{ctas},Kernel::kThreads,Kernel::kSmem,(hggcStream_t)stream>>>(p);
    status = hggcGetLastError();
}}
"""
    args = (("a", torch.bfloat16), ("b", torch.bfloat16), ("table", torch.int64),
            ("rows", torch.int32), ("tiles", torch.int32), ("g", int), ("m", int),
            ("n", int), ("sms", int), ("stream", torch.cuda.Stream))
    return build(header, args, source)


def gemm_config(n, k):
    if k <= 512 and n % 128 == 0:
        return dict(block_m=256, block_n=128, stages=2, ctas_per_cu=2)
    width = next((size for size in (256, 128) if n % size == 0), 64)
    return dict(block_m=256, block_n=width, stages=3)


def wgrad_config(m, n):
    def tile(size):
        return next((block for block in (256, 128, 64) if size % block == 0), 64)

    return dict(block_m=tile(m), block_n=tile(n))


def grouped_bf16(x, output, rows, tiles, pointers, transpose, block_m, block_n, stages,
                 ctas_per_cu=1):
    if x.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise TypeError("Grouped BF16 requires BF16 operands and output")
    if not x.size(0):
        return
    template = f"Projection<{block_m},{block_n},{stages},{int(transpose)},{output.size(1)},{x.size(1)}>"
    launch = _bf16_kernel(ctas_per_cu, template, False)
    launch(x, output, pointers, rows, tiles, pointers.numel(), output.size(1), x.size(1),
           get_num_sms(), torch.cuda.current_stream())


def grouped_wgrad(dy, x, out, rows, pointers, accumulate, block_m, block_n):
    mode = 2 if accumulate else int(out.dtype == torch.float32)
    if out.dtype != torch.float32 and (accumulate or out.dtype != torch.bfloat16):
        raise ValueError("Accumulation requires FP32 expert gradients")
    template = f"WgradKernel<{block_m},{block_n},{mode}>"
    launch = _bf16_kernel(1, template, True)
    launch(dy, x, pointers, rows, rows, pointers.numel(), dy.size(1), x.size(1),
           get_num_sms(), torch.cuda.current_stream())


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def column_scales(scales):
    if scales.ndim != 2 or scales.dtype != torch.float32:
        raise ValueError("Expected FP32 [tokens, K/128] activation scales")
    if scales.stride() == (1, scales.size(0)):
        return scales
    return scales.t().contiguous().t()


def fp8_config(rows, experts, n, k):
    """Grouped no-pad tiles for the PPU1.5 expert projections."""
    m = ceil_div(rows, experts)
    if m > 256 and n % 256 == 0 and k > 512:
        bm, bn, wm, wn, stages = 192, 256, 48, 64, 4
    else:
        bm = 64 if m >= 64 else 32
        bn = 128 if n % 128 == 0 else 64
        wm, wn = bm // 2, bn // 2 if bm == 32 else bn // 4
        stages = 3 if k > 384 and bn == 128 and bm == 64 else 2
    return get_num_sms(), bm, bn, 128, wm, wn, stages


@lru_cache(None)
def _fp8_kernel(n, k, experts, config):
    _, bm, bn, _, wm, wn, stages = config
    code = f"""
#include <zero_cta_fp8.cuh>
using Gemm = moe_gemm::BlockScaled<{n},{k},{bm},{bn},{wm},{wn},{experts},{stages},-1>;
extern "C" void launch(void* a,void* sa,void* b,void* sb,void* out,int* counts,
                       int m,int sms,void* stream,int& status) {{
    status = Gemm::run(static_cast<__ppu_bfloat16*>(out),static_cast<__hg_fp8_e4m3*>(a),
              static_cast<__hg_fp8_e4m3*>(b),static_cast<float*>(sa),static_cast<float*>(sb),
              counts,m,static_cast<hggcStream_t>(stream),sms);
}}
"""
    args = (("a", torch.float8_e4m3fn), ("sa", torch.float32), ("b", torch.float8_e4m3fn),
            ("sb", torch.float32), ("out", torch.bfloat16), ("counts", torch.int32),
            ("m", int), ("sms", int), ("stream", torch.cuda.Stream))
    return build("grouped_gemm_fp8", args, code)


def grouped_fp8(a, sa, b, sb, output, rows, config):
    m, k = a.shape
    experts, n, _ = b.shape
    if not m:
        return
    if sb.dtype != torch.float32 or not sb.is_contiguous():
        raise ValueError("Expected contiguous FP32 projection scales")
    config = config or fp8_config(m, experts, n, k)
    sms = config[0]
    launch = _fp8_kernel(n, k, experts, config)
    launch(a, column_scales(sa), b, sb, output, rows.diff(), m, sms,
           torch.cuda.current_stream(a.device))

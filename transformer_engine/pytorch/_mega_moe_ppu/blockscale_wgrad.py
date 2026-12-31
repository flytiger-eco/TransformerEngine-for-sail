"""Actlize grouped FP8 weight gradients with FP32 accumulation."""
from functools import lru_cache


SOURCE=r'''
#include <hggc_fp8.h>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/trace.h>
#include <cutlass/arch/mma.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_types.h>
#include <cute/ppu_util.hpp>
#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cutlass/gemm/collective/ppu_mma_aiu_multistage_with_scale.hpp>
#include <tools/util/include/cutlass/util/packed_stride.hpp>
using namespace cute;
using TrainingTileShape=Shape<Int<BM>,Int<BN>,_128>;
using ScaleShape=Shape<_1,_128,_128>;
using Scale=decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<ScaleShape,false,true>(ScaleShape{}));
using LA=decltype(Scale::deduce_layoutSFA());using LB=decltype(Scale::deduce_layoutSFB());
using FP8=cutlass::float_e4m3_t;
using Mainloop=typename cutlass::gemm::collective::CollectiveBuilder<
 cutlass::arch::PPU0015,cutlass::arch::OpClassTensorOp,
 FP8,cute::tuple<cutlass::layout::RowMajor,LA>,1,
 FP8,cute::tuple<cutlass::layout::ColumnMajor,LB>,1,
 float,TrainingTileShape,Shape<Int<WM>,Int<WN>,_128>,Int<STAGES>,
 cutlass::gemm::KernelAiuMultistageWithBlockWiseScale>::CollectiveOp;
using MMA=typename Mainloop::TiledMma;
static constexpr int kThreads=int(size(MMA{}));
using Out=float;
static constexpr int kEpilogueBytes=BM*(BN+8)*sizeof(Out);
static constexpr int kMainloopBytes=sizeof(typename Mainloop::SharedStorage);
static constexpr int kSharedBytes=kMainloopBytes>kEpilogueBytes?kMainloopBytes:kEpilogueBytes;
__global__ __launch_bounds__(kThreads,1) void grouped_fp8_train(
 const FP8* a,const float* sa,const FP8* b,const float* sb,const int64_t* tables,const int* offsets,int m,int n){
 extern __shared__ __align__(128) char smem[];
 int e=blockIdx.z,mi=blockIdx.x,ni=blockIdx.y,t=threadIdx.x;
 const int begin=offsets[e], k=(offsets[e+1]-begin)*128;
 if(k==0)return;
 Out* out=reinterpret_cast<Out*>(tables[e]);
 auto problem=make_shape(m,n,k,1);
 typename Mainloop::Params p{
 a+int64_t(begin)*m*128,cutlass::make_cute_packed_stride(typename Mainloop::StrideA{},make_shape(m,k,1)),
 b+int64_t(begin)*n*128,cutlass::make_cute_packed_stride(typename Mainloop::StrideB{},make_shape(n,k,1)),4,
 sa+int64_t(begin)*m,Scale::tile_atom_to_shape_SFA(problem),
 sb+int64_t(begin)*(n/128),Scale::tile_atom_to_shape_SFB(problem)};
 Mainloop loop;auto inputs=loop.load_init(problem,make_coord(mi,ni,_,0),p);
 auto gA=get<0>(inputs);MMA mma;auto acc=partition_fragment_C(mma,take<0,2>(TrainingTileShape{}));clear(acc);
 auto it=make_coord_iterator(shape<2>(gA));
 loop(p,inputs,acc,it,int(size<2>(gA)),t,smem);
 auto identity=make_identity_tensor(make_shape(m,n));
 auto tile=local_tile(identity,take<0,2>(TrainingTileShape{}),make_coord(mi,ni));
 auto coords=mma.get_thread_slice(t).partition_C(tile);
 // Reuse mainloop storage for vectorized updates of FP32 main gradients.
 __syncthreads();auto* scratch=reinterpret_cast<Out*>(smem);
 CUTLASS_PRAGMA_UNROLL
 for(int i=0;i<size(acc);++i){auto c=coords(i);int r=get<0>(c),col=get<1>(c);
  int rr=r-mi*BM,cc=col-ni*BN;
  if(r<m&&col<n)scratch[rr*(BN+8)+cc]=acc(i);}
 __syncthreads();
 for(int j=t*4;j<BM*BN;j+=kThreads*4){int rr=j/BN,cc=j%BN,r=mi*BM+rr,col=ni*BN+cc;
  if(r<m&&col+3<n){
   const float4 value=*reinterpret_cast<const float4*>(scratch+rr*(BN+8)+cc);
   auto* dst=reinterpret_cast<float4*>(out+int64_t(r)*n+col);
   const float4 prior=*dst;
   *dst=make_float4(prior.x+value.x,prior.y+value.y,prior.z+value.z,prior.w+value.w);
  }
 }
}
extern "C" void launch(void* a,void* sa,void* b,void* sb,void* tables,void* offsets,int e,int m,int n,void* stream,int& return_code){
 constexpr int smem=kSharedBytes;
 static bool configured=false;
 if(!configured){return_code=hggcFuncSetAttribute(grouped_fp8_train,hggcFuncAttributeMaxDynamicSharedMemorySize,smem);if(return_code)return;configured=true;}
 grouped_fp8_train<<<dim3((m+BM-1)/BM,(n+BN-1)/BN,e),kThreads,smem,(hggcStream_t)stream>>>(
 (FP8*)a,(float*)sa,(FP8*)b,(float*)sb,(const int64_t*)tables,(const int*)offsets,m,n);return_code=hggcGetLastError();
}
'''


def _compact_scale_mainloop(header, bf16_scales=False):
    """Stage compact scale products for the native FP32 promotion."""
    scale_type = "uint16_t" if bf16_scales else "uint8_t"
    # Compact scales use the two dedicated load warps. The per-row Actlize
    # fallback copies sizeof(float) bytes from each byte/half scale address.
    start = header.index("  static constexpr bool IsAiuLoadSFA =")
    header = header[:start] + "  static constexpr bool IsAiuLoadSFA = true;" + header[header.index(";", start) + 1:]
    for operand in ("SFA", "SFB"):
        argument = "A" if operand == "SFA" else "B"
        old = f"ElementScale const* ptr_scale_{argument};"
        if header.count(old) != 1:
            raise RuntimeError("Unexpected native scale argument")
        header = header.replace(old, f"{scale_type} const* ptr_scale_{argument};")
        start = header.index(f"        gmem_tiled_copy_{operand}.desc_.template init")
        end = header.index(";", start) + 1
        header = header[:start] + header[end:]
        start = header.index(f"        auto gmem_thr_copy_{operand} =")
        end = header.index(";", header.index(f"partition_D(s{operand})", start)) + 1
        header = header[:start] + header[end:]
        header = header.replace(f"return cute::make_tuple(0, t{operand}g{operand}, t{operand}s{operand}, 0, 0);",
                                "return cute::make_tuple(0, 0, 0, 0, 0);")
        line = f"copy(gmem_tiled_copy_{operand}, t{operand}g{operand}(_,_,_,k_scale_idx), t{operand}s{operand}(_,_,_,k_scale_pipe_write));"
        if header.count(line) != 1:
            raise RuntimeError("Unexpected native scale copy")
        if operand == "SFA":
            header = header.replace(line, "")
        else:
            panel_copy = line
    header = header.replace("  struct SharedStorage\n  {", "  struct SharedStorage\n  {\n    CUTE_ALIGNAS(128) cute::array<float,128> combined;")
    source = "    auto copy_to_tsm ="
    if header.count(source) != 1:
        raise RuntimeError("Unexpected native scale loader")
    header = header.replace(source, """    static_assert(ScaleMsPerTile == 1 && ScaleNsPerTile == 2);
    float* combined = storage.combined.data();
    const int tile_count = k_tile_count;
    const auto combined_scale = [&](int column_panel, int k_index) {
      const auto& a_layout = mainloop_params.layout_SFA;
      const auto& b_layout = mainloop_params.layout_SFB;
      const int64_t offset_a = int64_t(blockIdx.x) * int(stride<0,1>(a_layout))
                             + int64_t(k_index) * int(stride<1,1>(a_layout));
      const int panel_b = int(blockIdx.y) * ScaleNsPerTile + column_panel;
      const int64_t offset_b = int64_t(panel_b) * int(stride<0,1>(b_layout))
                             + int64_t(k_index) * int(stride<1,1>(b_layout));
      const unsigned a = mainloop_params.ptr_scale_A[offset_a];
      const unsigned b = mainloop_params.ptr_scale_B[offset_b];
      const int sum = int(a) + int(b) - 127;
      if (a > 0 && a < 255 && b > 0 && b < 255 && sum > 0 && sum < 255)
        return __uint_as_float(unsigned(sum) << 23);
      const auto decode = [](unsigned code) {
        return __uint_as_float(code == 0 ? 0x00400000u : code == 255 ? 0x7fc00000u : code << 23);
      };
      return decode(a) * decode(b);
    };
    if (tile_count <= 64) {
      if (thread_idx < 2 * tile_count)
        combined[thread_idx] = combined_scale(thread_idx / tile_count, thread_idx % tile_count);
      __syncthreads();
    }
""" + source, 1)
    if bf16_scales:
        start_product = header.index("      const int sum = int(a) + int(b) - 127;")
        end_product = header.index("    };\n    if (tile_count", start_product)
        header = (header[:start_product] +
                  "      return __uint_as_float(a << 16) * __uint_as_float(b << 16);\n" +
                  header[end_product:])
    # Only the B loader stages the combined panel products.
    header = header.replace(panel_copy, """const int lane = thread_idx % 32;
          if (lane < ScaleNsPerTile) {
            sSFB(lane, 0, k_scale_pipe_write) = tile_count <= 64
                ? combined[lane * tile_count + k_scale_idx] : combined_scale(lane, k_scale_idx);
          }""")
    for old,new in (
        ("      copy(tCsSFA(_,_,_,make_coord(_0{}, _0{})), tCrSFA);", ""),
        ("      copy(tCsSFA(_,_,_,make_coord(k_idx, k_pipe_read)), tCrSFA);", ""),
        ("accumulation.scale_with_scalar(tCrSFB, tCrSFA(_0{}));", "accumulation.scale_with_scalar(tCrSFB, 1.f);"),
    ):
        if header.count(old) != 1:
            raise RuntimeError("Unexpected native scale promotion")
        header = header.replace(old, new)
    return header


@lru_cache(None)
def kernel(bm=128,bn=256,wm=32,wn=64,stages=3,vendor_schedule=False,a_scale_rows=1, ue8m0=False, prefetch_main_grad=False, bf16_scales=False):
    # The pinned mainloop stages SFA using float-sized AIU copies. For
    # compact scales, fuse the product and stage only the decoded SFB panel.
    if ue8m0 and bf16_scales:
        raise ValueError("Select only one compact scale format")
    if (ue8m0 or bf16_scales) and (a_scale_rows != 128 or (bm, bn) != (128, 256)):
        raise ValueError("Compact wgrad scales require the 128 by 256 tile")
    if a_scale_rows not in (1, 128) or bm % a_scale_rows:
        raise ValueError("Invalid FP8 gradient scale granularity")
    if min(bm,bn,wm,wn)<=0 or bm%wm or bn%wn:raise ValueError("Invalid native FP8 tile geometry")
    threads=(bm//wm)*(bn//wn)*32
    if not 128<=threads<=1024:raise ValueError("Qualified native FP8 training tiles require128..1024 threads")
    import ctypes,hashlib,os,re,subprocess
    if ue8m0 or bf16_scales:
        import torch
    from pathlib import Path
    from .grouped_gemm import actlize
    compiler=Path('/usr/local/PPU_SDK/bin/hgcc')
    source='#define USE_HGGC\n#define USE_CLANG\n#define USE_ACWRAPPER\n'+SOURCE
    if a_scale_rows == 128:
        source = source.replace("ScaleShape=Shape<_1,", "ScaleShape=Shape<_128,")
        source = source.replace("begin)*m,Scale::tile_atom_to_shape_SFA(",
                                "begin)*(m/128),Scale::tile_atom_to_shape_SFA(")
    if prefetch_main_grad:
        marker = " Out* out=reinterpret_cast<Out*>(tables[e]);"
        source = "#include <hgrt/hggc_extend_device_functions.h>\n" + source
        source = source.replace(marker, marker + """
 constexpr int floats_per_line=32;
 for(int line=t;line<BM*BN/floats_per_line;line+=kThreads){
  const int row=mi*BM+line/(BN/floats_per_line);
  const int col=ni*BN+line%(BN/floats_per_line)*floats_per_line;
  if(row<m&&col<n)__ppu_prefetch_nonebulk_LLC(out+int64_t(row)*n+col);
 }""")
    if ue8m0 or bf16_scales:
        scale_type = "uint16_t" if bf16_scales else "uint8_t"
        source = source.replace("const float* sa", f"const {scale_type}* sa").replace("const float* sb", f"const {scale_type}* sb")
        source = source.replace("(float*)sa", f"({scale_type}*)sa").replace("(float*)sb", f"({scale_type}*)sb")
    for k,v in dict(BM=bm,BN=bn,WM=wm,WN=wn,STAGES=stages).items():
        source=re.sub(r'\b'+k+r'\b',str(v),source)
    llvm = ['-ppu-simt-branch=false', '-ppu-fix-uninit=true']
    if vendor_schedule:
        # Match the SDK22 grouped FP8 math pipeline's compiler scheduling.
        llvm += ['-ppu-patch-fence-ppu=false', '-wno-loop-miss-transform',
                 '-ppu-cg-to-kp1=true', '-ppu-blksync-nb-schedule-boundary=true',
                 '-ppu-adjust-tsm-valu-war=13', '-ppu-reassign-subregs=true',
                 '-ppu-pref-fma-reuse=true', '-ppu-pref-mma-reuse=true']
    digest=hashlib.sha256(source.encode())
    scale_headers = {}
    if a_scale_rows == 128 and bm == 128 and bn > 128:
        collective = Path("cutlass/gemm/collective")
        promotion = collective / "ppu_promotion_with_scale_accumulation.hpp"
        mainloop = collective / "ppu_mma_aiu_multistage_with_scale.hpp"
        sdk = actlize()
        header = (sdk / promotion).read_text()
        marker = "  /// scale (multiply_add) the residue results"
        if header.count(marker) != 1:
            raise RuntimeError("Unexpected SDK scale promotion header")
        header = header.replace(marker, """  template<class EngineScale, class LayoutScale>
  CUTLASS_DEVICE
  void scale_with_scalar(const cute::Tensor<EngineScale, LayoutScale> &scale, ElementAccumulator scalar) {
    static_assert(size(LayoutAccum{}) == size(LayoutScale{}),
                  "Scale and accumulator fragments must cover the same entries.");
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(accum_); ++i) {
      accum_(i) += accum_temp_(i) * (scalar * scale(i));
    }
  }

""" + marker)
        scale_headers[promotion] = header
        header = (sdk / mainloop).read_text()
        inplace = """        if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile  > 1) {
          ElementScale scale_a = tCrSFA(_0{});
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(filter_zeros(tCrSFB)); i++) {
            filter_zeros(tCrSFB)(i) = filter_zeros(tCrSFB)(i) * scale_a;
          }
        }
"""
        promotion_call = "          accumulation.scale(tCrSFB);"
        # TE's pinned Actlize uses a shallower indentation for this block.
        if inplace not in header:
            inplace = "\n".join(line[2:] for line in inplace.splitlines()) + "\n"
            promotion_call = promotion_call[2:]
        if header.count(inplace) != 1 or header.count(promotion_call) != 1:
            raise RuntimeError("Unexpected SDK mainloop scale promotion")
        header = header.replace(inplace, "").replace(
            promotion_call, "          accumulation.scale_with_scalar(tCrSFB, tCrSFA(_0{}));",
        )
        scale_headers[mainloop] = header
        for header in scale_headers.values():
            digest.update(header.encode())
    if ue8m0 or bf16_scales:
        scale_headers[mainloop] = _compact_scale_mainloop(scale_headers[mainloop], bf16_scales)
        digest.update(scale_headers[mainloop].encode())
    if vendor_schedule:
        digest.update(' '.join(llvm).encode())
    digest.update(str(actlize()).encode());digest.update(compiler.resolve().stat().st_mtime_ns.to_bytes(8,'little'))
    digest.update((actlize() / 'cutlass/gemm/collective/ppu_mma_aiu_multistage_with_scale.hpp').read_bytes())
    cache=Path(os.environ.get('MEGA_MOE_FP8_CACHE',str(Path.home()/'.cache/mega_moe_fp8')))/digest.hexdigest()[:20]
    cache.mkdir(parents=True,exist_ok=True);src=cache/'kernel.cu';lib=cache/'kernel.so'
    if not lib.exists():
        import fcntl
        with (cache/'build.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not lib.exists():
                src.write_text(source)
                command=[str(compiler),str(src),'-o',str(lib.with_suffix('.tmp.so')),'-std=c++17','-shared','-x','hg',
                    '-arch=ppu_15','-O3','-Xcompiler','-fPIC','-ftemplate-depth=8192']
                if scale_headers:
                    overlay = cache / "include"
                    for filename, contents in scale_headers.items():
                        header = overlay / filename
                        header.parent.mkdir(parents=True, exist_ok=True)
                        header.write_text(contents)
                    command.append('-I'+str(overlay))
                command.extend(('-I'+str(actlize()), '-I'+str(actlize().parent)))
                for flag in llvm:
                    command.extend(('-Xllvm', flag))
                with (cache/'build.log').open('w') as log:
                    result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:raise RuntimeError('Native FP8 build failed; see '+str(cache/'build.log'))
                lib.with_suffix('.tmp.so').replace(lib)
    handle=ctypes.CDLL(str(lib));fn=handle.launch
    fn.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*3+[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int)]
    fn.restype=None
    def invoke(a,sa,b,sb,tables,offsets,e,m,n,stream):
        if ue8m0 and (sa.dtype != torch.uint8 or sb.dtype != torch.uint8):
            raise ValueError("Expected packed UE8M0 bytes for both inputs")
        if bf16_scales and (sa.dtype != torch.bfloat16 or sb.dtype != torch.bfloat16):
            raise ValueError("Expected BF16 scales for both inputs")
        result=ctypes.c_int(0)
        fn(*(v.data_ptr() for v in (a,sa,b,sb,tables,offsets)),e,m,n,stream.cuda_stream,ctypes.byref(result))
        return result.value
    invoke.library=handle
    return invoke

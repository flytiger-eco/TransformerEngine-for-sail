#pragma once
#include <hggc_fp8.h>
#include <cute/tensor.hpp>
#include <cutlass/device_kernel.h>
#include <cutlass/cutlass.h>
#include <cutlass/trace.h>
#include <cutlass/arch/mma.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_types.h>
#include <cute/ppu_util.hpp>
#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cutlass/gemm/collective/ppu_mma_aiu_multistage_with_scale.hpp>
#include <tools/util/include/cutlass/util/packed_stride.hpp>

#include "zero_cta_scatter.cuh"

namespace moe_gemm {
using namespace cute;
using FP8 = cutlass::float_e4m3_t;
using BF = cutlass::bfloat16_t;
using Granularity = Shape<_1, _128, _128>;
using Scales = decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<
                        Granularity, false, true>(Granularity{}));

template<int N, int K, int BM, int BN, int WM, int WN, int Groups, int Stages, int Header>
struct BlockScaled {
  using Tile = Shape<Int<BM>, Int<BN>, _128>;
  using Loop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::PPU0015, cutlass::arch::OpClassTensorOp,
      FP8, tuple<cutlass::layout::RowMajor, decltype(Scales::deduce_layoutSFA())>, 1,
      FP8, tuple<cutlass::layout::ColumnMajor, decltype(Scales::deduce_layoutSFB())>, 1,
      float, Tile, Shape<Int<WM>, Int<WN>, _128>, Int<Stages>,
      cutlass::gemm::KernelAiuMultistageWithBlockWiseScale>::CollectiveOp;
  using Stride = cutlass::detail::TagToStrideA_t<cutlass::layout::RowMajor>;
  using Convert = cutlass::epilogue::thread::LinearCombination<
      BF, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing>;
  using Epilogue = cutlass::epilogue::collective::DefaultEpilogueNoTsm<
      Stride, Stride, Convert, cutlass::gemm::EpilogueDefault, N % BN == 0>;
  using MMA = typename Loop::TiledMma;
  static constexpr int threads = size(MMA{});
  static constexpr int bytes = sizeof(typename Loop::SharedStorage);

  static constexpr int MaxThreadsPerBlock = threads;
  static constexpr int fanout = N == 2048 && K == 512 && BM == 64 && BN == 128 &&
                                WM == 32 && WN == 64 && Stages == 2 ? 4 : 1;
  static constexpr int MinBlocksPerMultiprocessor = fanout;
  struct Params {
    BF* out;
    const FP8 *a, *b;
    const float *sa, *sb;
    const int* counts;
    int capacity, reduction;
    const int* inverse;
  };

  // Actlize's standard collective drains at each N tile. FC2 keeps the two
  // shared stages live across four tiles, with one warp per operand.
  template<class Inputs, class Acc, class Store>
  CUTLASS_DEVICE void fc2(Loop& loop, const Inputs& inputs, Acc& acc, Store store,
                          char* smem, const float* sa, const float* sb, int capacity, int valid) {
    auto& storage = *reinterpret_cast<typename Loop::SharedStorage*>(smem);
    auto a = make_tensor(make_smem_ptr(storage.smem_a.data()), typename Loop::SmemLayoutA{});
    auto b = make_tensor(make_smem_ptr(storage.smem_b.data()), typename Loop::SmemLayoutB{});
    auto scale = make_tensor(make_smem_ptr(storage.smem_SFA.data()),
                             Layout<Shape<_64, _128, _2>, cute::Stride<_1, _0, _64>>{});
    int tid = threadIdx.x;
    int warp = cutlass::canonical_warp_idx_sync();
    auto ga = loop.gmem_tiled_copy_A.get_slice(tid);
    auto gb = loop.gmem_tiled_copy_B.get_slice(tid);
    auto src_a = ga.partition_S(get<0>(inputs));
    auto src_b = gb.partition_S(get<1>(inputs));
    auto dst_a = ga.partition_D(a);
    auto dst_b = gb.partition_D(b);
    auto fetch = [&](int stage, int panel) {
      if (warp == 0) {
        copy(loop.gmem_tiled_copy_A, src_a(_,_,_,panel), dst_a(_,_,_,stage));
      } else if (warp == 1) {
        copy(loop.gmem_tiled_copy_B, src_b(_,_,_,panel), dst_b(_,_,_,stage));
      } else {
        int row = tid - 64;
        auto src = make_tensor(make_gmem_ptr(sa + panel * capacity), Layout<Shape<_64>>{});
        copy_if(typename Loop::CopyAtomSFA{}, [&]() { return row < valid; },
                local_tile(src, cute::Tile<_1>{}, make_coord(row)),
                local_tile(scale(_,0,stage), cute::Tile<_1>{}, make_coord(row)));
      }
    };
    static_assert(threads == 128 && !Loop::IsAiuLoadSFA);
    fetch(0, 0);
    cp_async_fence();
    fetch(1, 1);
    cp_async_fence();
    MMA mma;
    auto lane = mma.get_thread_slice(tid);
    auto ra = lane.partition_fragment_A(a(_,_,_0{}));
    auto rb = lane.partition_fragment_B(b(_,_,_0{}));
    auto scales = lane.partition_C(scale);
    auto rs = make_fragment_like<float>(scales(_,_,_,_0{}));
    auto ca = make_tiled_copy_A(typename Loop::SmemCopyAtomA{}, mma);
    auto cb = make_tiled_copy_B(typename Loop::SmemCopyAtomB{}, mma);
    auto ta = ca.get_thread_slice(warp * 32);
    auto tb = cb.get_thread_slice(warp * 32);
    auto from_a = ta.partition_S(make_mix_tensor_like(a));
    auto from_b = tb.partition_S(make_mix_tensor_like(b));
    auto to_a = ta.retile_D(ra);
    auto to_b = tb.retile_D(rb);
    auto load = [&](int stage, auto part) {
      copy(ca, from_a(_,_,part,stage), to_a(_,_,part));
      copy(cb, from_b(_,_,part,stage), to_b(_,_,part));
    };
    constexpr int parts = size<2>(to_a);
    constexpr int atoms = size<2>(ra) / parts;
    cutlass::gemm::collective::MixAccumulation<typename Acc::engine_type, typename Acc::layout_type,
        float> partial(acc, Loop::ScalePromotionInterval, size<2>(ra));
    __ppu_prefetch_KSD((void*)sb);
    for (int col = 0; col < fanout; ++col) {
      cp_async_wait<1>();
      __syncthreads();
      load(0, _0{});
      if (col == 0) copy(scales(_,_,_,0), rs);
      clear(acc);
      CUTLASS_PRAGMA_NO_UNROLL
      for (int panel = 0; panel < K / 128; ++panel) {
        float weight = sb[col * (K / 128) + panel];
        clear(partial());
        auto factors = filter_zeros(rs);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(factors); ++i) factors(i) *= weight;
        for_each(make_int_sequence<parts>{}, [&](auto part) {
          constexpr int next = (decltype(part)::value + 1) % parts;
          load((panel + (next == 0)) % 2, Int<next>{});
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < atoms; ++j) {
            int idx = part * atoms + j;
            cute::transform(ra(_,_,idx), typename Loop::TransformA{});
            cute::transform(rb(_,_,idx), typename Loop::TransformB{});
            cute::gemm(mma, ra(_,_,idx), rb(_,_,idx), partial());
          }
          // The last fragment is now in registers. Refill its shared stage
          // two panels ahead, advancing B only on the first panel of a tile.
          if constexpr (decltype(part)::value == parts - 2) {
            cp_async_wait<0>();
            __syncthreads();
            if (panel < 2 || col + 1 < fanout) {
              if (panel == 2) src_b.data() = src_b.data() + K * BN;
              fetch(panel % 2, (panel + 2) % 4);
            }
            cp_async_fence();
          }
        });
        partial.scale(rs);
        copy(scales(_,_,_,(panel + 1) % 2), rs);
      }
      store(col);
    }
  }

  CUTLASS_DEVICE void operator()(const Params& p, char* smem) {
    const auto& [out, a, b, sa, sb, counts, capacity, reduction, inverse] = p;
    // The K-panel stride in SFA is the physical capacity, including unused rows.
    auto physical = make_shape(capacity, N, K, 1);
    auto da = cutlass::make_cute_packed_stride(typename Loop::StrideA{}, make_shape(capacity, K, 1));
    auto db = cutlass::make_cute_packed_stride(typename Loop::StrideB{}, make_shape(N, K, 1));
    constexpr int columns = (N + BN * fanout - 1) / (BN * fanout);
    int group = 0, begin = 0, limit = 0, rows = 0, tiles = 0;
    // Keep one persistent work loop across experts. Load new bounds only
    // when the grid stride crosses an expert boundary.
    #pragma clang loop licm(disable)
    for (int linear = blockIdx.x; ; linear += gridDim.x) {
        while (linear >= limit) {
          if (group == Groups) return;
          begin += rows;
          rows = counts[group++];
          tiles = (rows + BM - 1) / BM * columns;
          limit += tiles;
        }
        int task = linear - (limit - tiles);
        // Pair neighboring row tiles so concurrent CTAs reuse expert weights.
        int first = (task / (2 * columns)) * 2;
        bool pair = (first + 1) * columns < tiles;
        int mi = first + (pair ? task % 2 : 0);
        int start = ((pair ? task / 2 : task) % columns) * fanout;
        typename Loop::Params params{
            a + int64_t(begin) * K, da, b + int64_t(group - 1) * N * K, db, 4,
            sa + begin, Scales::tile_atom_to_shape_SFA(physical),
            sb + (group - 1) * ((N + 127) / 128) * (K / 128), Scales::tile_atom_to_shape_SFB(physical)};
        Loop loop;
        auto inputs = loop.load_init(make_shape(rows, N, reduction, 1), make_coord(mi, start, _, 0), params);
        MMA mma;
        auto acc = partition_fragment_C(mma, take<0, 2>(Tile{}));
        auto store_tile = [&](int col) {
          int ni = start + col;
          if constexpr (Header < 0) {
            auto stride = cutlass::make_cute_packed_stride(Stride{}, make_shape(rows, N, 1));
            typename Epilogue::Params ep{{1, 0}, nullptr, stride, out + int64_t(begin) * N, stride};
            Epilogue store(ep);
            store(make_shape(rows, N, reduction, 1), Tile{}, make_coord(mi, ni, _, 0), acc, mma,
                  make_tuple(rows - mi * BM, N - ni * BN, 0), threadIdx.x, smem);
          } else {
            auto coords = mma.get_thread_slice(threadIdx.x).partition_C(
                make_identity_tensor(take<0, 2>(Tile{})));
            scatter<BM, BN>(out, inverse + begin, N + Header / 2, N, rows, mi, ni, acc, coords);
          }
        };
        if constexpr (fanout == 4) {
          fc2(loop, inputs, acc, store_tile, smem, params.ptr_scale_A + mi * BM,
              params.ptr_scale_B + start * (K / 128), capacity, rows - mi * BM);
        } else {
          clear(acc);
          auto iter = make_coord_iterator(shape<2>(get<0>(inputs)));
          loop(params, inputs, acc, iter, reduction / 128, threadIdx.x, smem);
          store_tile(0);
        }
    }
  }

  static int run(void* out, void* a, void* b, float* sa, float* sb, int* counts,
                 int capacity, hggcStream_t stream, int sms, int* inverse = nullptr) {
    auto project = cutlass::device_kernel<BlockScaled>;
    auto status = hggcFuncSetAttribute(project, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status) return status;
    int blocks = 0;
    status = hggcOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, project, threads, bytes);
    if (status) return status;
    Params params{static_cast<BF*>(out), static_cast<FP8*>(a), static_cast<FP8*>(b),
                  sa, sb, counts, capacity, K, inverse};
    cutlass::device_kernel<BlockScaled><<<sms * blocks, threads, bytes, stream>>>(params);
    return hggcGetLastError();
  }
};
}  // namespace moe_gemm

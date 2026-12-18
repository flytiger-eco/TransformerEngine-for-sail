/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#ifndef NVTE_MOE_DW_ADD
#define NVTE_MOE_DW_ADD 0
#endif
#if NVTE_MOE_FP8_DW
#include "mega_moe_fp8.cuh"
extern "C" __global__ __launch_bounds__(NVTE_MOE_FP8_DW_THREADS, 1) void nvte_mega_moe_fp8_wgrad(
    transformer_engine::rtc::MegaMoEGradArgs p) {
  extern __shared__ __align__(128) char smem[];
  transformer_engine::rtc::fp8::wgrad<NVTE_GG_OUT_FP32>(p, smem);
}
#else
#include "cutlass/gemm/kernel/nvte_grouped_gemm_traits.hpp"
#include "cutlass/gemm/kernel/nvte_grouped_tensor.hpp"
#include "mega_moe_grad_args.h"
#include "mega_moe_bf16_mainloop.cuh"

#ifndef NVTE_MOE_DW_PREFETCH
#define NVTE_MOE_DW_PREFETCH 0
#endif

#ifndef NVTE_MOE_WGRAD_M128
#define NVTE_MOE_WGRAD_M128 0
#endif

namespace {
using namespace transformer_engine;
using Args = rtc::MegaMoEGradArgs;
using Element = cute::conditional_t<NVTE_MOE_FP16, cutlass::half_t, cutlass::bfloat16_t>;
using GradOutput = cute::conditional_t<NVTE_GG_OUT_FP32, float, Element>;
constexpr bool kWgrad = NVTE_GG_TRANS_A, kRecompute = NVTE_GG_TRANS_B;
constexpr int kTileM = NVTE_MOE_WGRAD_M128 ? 128 : 256;
constexpr int kStages = NVTE_MOE_WGRAD_M128 ? 2 : 3;
using Traits = grouped_gemm_rtc::GemmTraits<kWgrad, kRecompute, 89, Element, kTileM, 256, 64,
                                            kStages, NVTE_GG_OUT_FP32>;
using DefaultEpilogue = Traits::CollectiveEpilogue;

// Exchange one packed word between neighboring lanes to store each 8-byte span.
struct WgradRegisterEpilogue : DefaultEpilogue {
  template <class Shape, class Coord, class Acc, class Mma>
  CUTLASS_DEVICE static void store_full_tile(Element *dst, int m, int n, Shape shape, Coord coord,
                                             const Acc &acc, Mma mma, int tid) {
    using namespace cute;
    // The dense host admission verifies every expert destination and the full N tile.
#if !NVTE_MOE_DENSE_WGRAD
    if (reinterpret_cast<uintptr_t>(dst) % 16 || n % 8) {
      DefaultEpilogue::store_full_tile(dst, m, n, shape, coord, acc, mma, tid);
      return;
    }
#endif
    auto copy = make_tiled_copy_C(typename DefaultEpilogue::CopyAtomR2S{}, mma);
    // The C copy tile covers 32x64 elements for M128 and 64x64 for M256.
    // Both layouts give neighboring lanes the pairs needed for the same 8-byte store.
    using Copy = decltype(copy);
    using CopyM = Int<kTileM / 4>;
    using ThreadMap = Layout<cute::Shape<_4, _8, Int<kTileM / 64>, _4>,
                             Stride<Int<kTileM / 2>, _1, _16, Int<kTileM * 4>>>;
    using ValueMap = Layout<cute::Shape<_2, _2, _2>, Stride<CopyM, _8, Int<kTileM * 2>>>;
    constexpr auto tv = Copy::get_layoutD_TV();
    static_assert(Copy::AtomNumThr::value == 1 && Copy::AtomNumVal::value == 1 &&
                      is_same_v<typename Copy::Tiler_MN, cute::Shape<CopyM, _64>> &&
                      is_same_v<decltype(coalesce(get<0>(tv))), ThreadMap> &&
                      is_same_v<decltype(coalesce(get<1>(tv))), ValueMap>,
                  "Wgrad register exchange requires the native C-fragment layout");
    auto thread = copy.get_thread_slice(tid);
    auto regs = thread.retile_S(acc);
    auto index = thread.partition_D(make_identity_tensor(take<0, 2>(shape)));
    static_assert(decltype(size(regs))::value == 128 && decltype(size<0>(shape))::value == kTileM &&
                  decltype(size<1>(shape))::value == 256);
    auto *tile = dst + static_cast<int64_t>(get<0>(coord)) * kTileM * n +
                 static_cast<int64_t>(get<1>(coord)) * 256;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(regs); i += 8) {
      CUTLASS_PRAGMA_UNROLL
      for (int mrow = 0; mrow != 2; ++mrow) {
        uint32_t words[2];
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j != 2; ++j) {
          const int value = i + mrow * 2 + j * 4;
          cutlass::Array<float, 2> values;
          values[0] = regs(value);
          values[1] = regs(value + 1);
          auto pair = cutlass::NumericArrayConverter<Element, float, 2>{}(values);
          words[j] = __builtin_bit_cast(uint32_t, pair);
        }
        const bool odd = tid & 1;
        const uint32_t neighbor = __shfl_xor_sync(0xffffffffu, odd ? words[0] : words[1], 1);
        const auto addr = index(i + mrow * 2);
        const int row = get<0>(addr);
        const int col = get<1>(addr) + (tid & 1) * 6;
        *reinterpret_cast<uint2 *>(tile + static_cast<int64_t>(row) * n + col) =
            make_uint2(odd ? neighbor : words[0], odd ? words[1] : neighbor);
      }
    }
  }
};
using WgradEpilogue = cute::conditional_t<kWgrad && !NVTE_GG_OUT_FP32 && !NVTE_MOE_FP16 &&
                                            !NVTE_MOE_STATIC_WGRAD,
                                          WgradRegisterEpilogue, DefaultEpilogue>;
using Gemm =
    cutlass::gemm::kernel::NvteNativeGrouped<typename Traits::CollectiveMainloop, WgradEpilogue,
                                             false, NVTE_MOE_COMMON_N, NVTE_MOE_COMMON_K>;
using RaggedGemm = cutlass::gemm::kernel::NvteNativeGrouped<typename Traits::CollectiveMainloop,
                                                            WgradEpilogue, false>;
constexpr int kWeightRows = NVTE_MOE_WEIGHT_ROWS;
static_assert(Gemm::MaxThreadsPerBlock == 2 * kTileM);
static_assert(Gemm::SharedStorageSize == (NVTE_MOE_WGRAD_M128 ? 98304 : 196608));

#if NVTE_MOE_WGRAD_M128
// Every expert owns a complete, identically shaped dW matrix. A work item
// always owns the same columns, even when a ragged K uses individual GEMMs.
__device__ void compact_wgrad(const Args &p, char *smem) {
  constexpr int n = NVTE_MOE_COMMON_N, m = NVTE_MOE_WEIGHT_ROWS;
  constexpr int ntiles = n / RaggedGemm::BN, groups_of_four = ntiles / 4;
  // These wide gradients have enough independent rows to traverse all N
  // tiles in one pipeline. Other shapes keep four-column strips and singles.
  constexpr bool full_row = (m == 4608 && n == 5120) || (m == 5120 && n == 2304);
  constexpr int items_per_row = full_row ? 1 : groups_of_four + ntiles % 4;
  constexpr int per_group = (m / RaggedGemm::BM) * items_per_row;
  static_assert(n % RaggedGemm::BN == 0 && m % RaggedGemm::BM == 0);
  for (int work = blockIdx.x; work < p.groups * per_group; work += gridDim.x) {
    const int group = work / per_group;
    const int row = work % per_group / items_per_row;
    const int item = work % items_per_row;
    const int first_col = item < groups_of_four ? 4 * item : item + 3 * groups_of_four;
    const int columns = full_row ? ntiles : (item < groups_of_four ? 4 : 1);
    const int begin = min(max(0, p.offsets[group]), p.rows);
    const int end = min(max(begin, p.offsets[group + 1]), p.rows);
    cutlass::gemm::kernel::NativeExpert e{};
    e.a = reinterpret_cast<uint64_t>(p.a) + int64_t(begin) * m * sizeof(Element);
    e.b = reinterpret_cast<uint64_t>(p.b) + int64_t(begin) * n * sizeof(Element);
    e.d = reinterpret_cast<uint64_t>(p.expert[group]);
    e.m = m;
    e.n = n;
    e.k = min(end - begin, max(0, p.reduction_rows[group]));
    e.alpha = 1.f;
    if (columns > 1 && e.k > 0 && e.k <= 512 && e.k % 64 == 0) {
      RaggedGemm::run_nexpand(e, row, first_col, smem, columns);
    } else {
      CUTLASS_PRAGMA_NO_UNROLL
      for (int col = 0; col < columns; ++col)
        RaggedGemm::run_tile<true>(e, row, first_col + col, smem);
    }
  }
}
#endif

#if NVTE_MOE_DW_PIPELINE || NVTE_MOE_DW_PREFETCH
template <int M, int N, bool Prefetch = false>
__device__ __forceinline__ void k_grouped_tile(const cutlass::gemm::kernel::NativeExpert &e,
                                               int mi, int ni, char *storage, bool first = true,
                                               int next_row = 0, int next_col = 0, int head = 0);
#endif

#if NVTE_MOE_DENSE_WGRAD
// Dense wgrad has fixed, complete M/N tiles. The expert's true K still comes
// from its row range and can be empty, short, or not divisible by BK.
#if NVTE_MOE_DW_RING
__device__ __forceinline__ void dense_wgrad(const Args &p, char *smem) {
  using namespace cute;
  constexpr int m = NVTE_MOE_WEIGHT_ROWS, n = NVTE_MOE_COMMON_N;
  constexpr int columns = 4;
  static_assert(m % 256 == 0 && n % 1024 == 0);
  constexpr int mt = m / 256, nt = n / 256;
  constexpr int strips = nt / columns;
  constexpr int tasks = mt * strips;
  int64_t work = blockIdx.x;
  const int mean =
      (min(max(0, p.offsets[p.groups]), p.rows) - min(max(0, p.offsets[0]), p.rows)) / p.groups;
  for (int pass = 0; pass < 2; ++pass) {
    for (int g = 0; g < p.groups; ++g) {
      const int begin = min(max(0, p.offsets[g]), p.rows);
      const int end = min(max(begin, p.offsets[g + 1]), p.rows);
      const int k = min(end - begin, max(0, p.reduction_rows[g]));
      if ((k < mean) != (pass == 1)) continue;
      cutlass::gemm::kernel::NativeExpert e{};
      e.m = m;
      e.n = n;
      e.k = k;
      e.alpha = 1.f;
      e.a = reinterpret_cast<uint64_t>(p.a) + int64_t(begin) * m * sizeof(Element);
      e.b = reinterpret_cast<uint64_t>(p.b) + int64_t(begin) * n * sizeof(Element);
      e.d = reinterpret_cast<uint64_t>(p.expert[g]);
      e.c = e.d;
      for (; work < tasks; work += gridDim.x) {
        const int row = work % mt;
        const int col = (work / mt) * columns;
        constexpr int width = columns;
        // A complete 1024-row expert lets the compiler specialize the K
        // loop and tensor strides. Other live lengths retain the ragged loop.
        if (m == 2048 && n == 3072 && k == 1024) {
          using Fixed =
              cutlass::gemm::kernel::NvteNativeGrouped<typename Traits::CollectiveMainloop,
                                                       WgradEpilogue, false, n, 1024>;
          Fixed::run_nexpand(e, row, col, smem, width);
        } else if (k >= 192) {
          RaggedGemm::run_nexpand(e, row, col, smem, width);
        } else {
          for (int i = 0; i < width; ++i) RaggedGemm::run_tile<true>(e, row, col + i, smem);
        }
      }
      work -= tasks;
    }
  }
}
#else
__device__ __forceinline__ void dense_wgrad(const Args &p, char *smem) {
  using namespace cute;
  static_assert(kWgrad && !NVTE_MOE_FP16 && (!NVTE_GG_OUT_FP32 || NVTE_MOE_DW_PREFETCH));
  using Loop = Traits::CollectiveMainloop;
  using Shape = Loop::TileShape;
  constexpr int m = NVTE_MOE_WEIGHT_ROWS, n = NVTE_MOE_COMMON_N;
  constexpr int mt = m / 256, nt = n / 256;
  constexpr bool full_band = NVTE_MOE_DW_PREFETCH && (m == 3584 || n == 8192);
  constexpr int band = full_band ? mt : 8;
  static_assert(m > 0 && n > 0 && m % 256 == 0 && n % 256 == 0);
  static_assert(sizeof(Loop::SharedStorage) == Gemm::SharedStorageSize);
  static_assert(decltype(size(Loop::TiledMma{}))::value == 512);
  int64_t work = blockIdx.x;
  const int mean =
      (min(max(0, p.offsets[p.groups]), p.rows) - min(max(0, p.offsets[0]), p.rows)) / p.groups;
  for (int pass = 0; pass < 2; ++pass) {
    for (int g = 0; g < p.groups; ++g) {
      const int begin = min(max(0, p.offsets[g]), p.rows);
      const int end = min(max(begin, p.offsets[g + 1]), p.rows);
      const int k = min(end - begin, max(0, p.reduction_rows[g]));
      if ((k < mean) != (pass == 1)) continue;
      const auto *a = static_cast<const Element *>(p.a) + static_cast<int64_t>(begin) * m;
      const auto *b = static_cast<const Element *>(p.b) + static_cast<int64_t>(begin) * n;
      auto *d = static_cast<GradOutput *>(p.expert[g]);
#if NVTE_MOE_DW_PREFETCH
      int head = 0;
      bool first = true;
#endif
      for (; work < static_cast<int64_t>(mt) * nt; work += gridDim.x) {
        int row, col;
        const int strip = static_cast<int>(work / (static_cast<int64_t>(band) * nt)) * band;
        const int local = static_cast<int>(work - static_cast<int64_t>(strip) * nt);
        if (strip + band <= mt) {
          row = strip + local % band;
          col = local / band;
        } else {
          const int left = mt - strip;
          row = strip + local % left;
          col = local / left;
        }
#if NVTE_MOE_DW_PREFETCH
        cutlass::gemm::kernel::NativeExpert e{};
        e.m = m;
        e.n = n;
        e.k = k;
        e.alpha = 1.f;
        e.a = reinterpret_cast<uint64_t>(a);
        e.b = reinterpret_cast<uint64_t>(b);
        e.d = reinterpret_cast<uint64_t>(d);
        if (k >= 256 && k % 64 == 0) {
          static_assert(mt % band == 0);
          // Only chain tiles of this expert. At the tail, issue the final
          // speculative loads against the current tile, then drain the ring.
          const bool last = work + gridDim.x >= mt * nt;
          const int next = last ? work : work + gridDim.x;
          const int next_row = next / (band * nt) * band + next % band;
          const int next_col = next / band % nt;
          k_grouped_tile<m, n, true>(e, row, col, smem, first, next_row, next_col, head);
          first = false;
          head = (head + k / 64 + (NVTE_MOE_DW_ADD ? 2 : 0)) % 4;
          if (last) {
            cp_async_wait<0>();
            __syncthreads();
          }
          continue;
        }
#if NVTE_MOE_DW_ADD
        // Empty experts preserve the existing gradient. Use CUTLASS for ragged K.
        if (k) {
          e.c = e.d;
          e.beta = 1.f;
          RaggedGemm::run_tile(e, row, col, smem);
        }
        continue;
#endif
#endif
        auto coord = make_coord(row, col, _, 0);
        Loop::TiledMma mma;
        auto acc = partition_fragment_C(mma, take<0, 2>(Shape{}));
        clear(acc);
        if (k > 0) {
          auto da = Gemm::template packed_stride<Loop::InternalStrideA>(m, k);
          auto db = Gemm::template packed_stride<Loop::InternalStrideB>(n, k);
          auto ta = make_tensor(make_gmem_ptr(a), make_shape(Int<m>{}, k), da);
          auto tb = make_tensor(make_gmem_ptr(b), make_shape(Int<n>{}, k), db);
          auto ga = local_tile(make_mix_tensor_like(ta), Shape{}, take<0, 3>(coord),
                               Step<_1, Underscore, _1>{});
          auto gb = local_tile(make_mix_tensor_like(tb), Shape{}, take<0, 3>(coord),
                               Step<Underscore, _1, _1>{});
          const int kt = size<2>(ga);
          Loop loop(make_shape(Int<m>{}, Int<n>{}, k), da, db);
          loop(acc, ga, gb, acc, make_coord_iterator(shape<2>(ga)), kt,
               make_coord(256, 256, k - static_cast<int64_t>(kt) * 64), threadIdx.x, smem);
        }
        cp_async_wait<0>();
        __syncthreads();
        // No warp reads shared memory after this barrier. The next tile may
        // fill it while slower warps finish their register-to-global stores.
        WgradEpilogue::store_full_tile(d, m, n, Shape{}, coord, acc, mma, threadIdx.x);
      }
      work -= static_cast<int64_t>(mt) * nt;
    }
  }
}
#endif

#endif

#if NVTE_MOE_DIRECT_WGRAD
__device__ void direct_wgrad(const Args &p, char *smem) {
  constexpr int m = NVTE_MOE_WEIGHT_ROWS, n = NVTE_MOE_COMMON_N;
  static_assert((m == 1024 && n == 2048) || (m == 2048 && n == 512));
  using Op = cutlass::gemm::kernel::NvteNativeGrouped<typename Traits::CollectiveMainloop,
                                                       DefaultEpilogue, false>;
  constexpr int columns = NVTE_MOE_DIRECT_WGRAD;
  constexpr int tasks_per_row = n / (256 * columns);
  constexpr int tasks_per_expert = (m / 256) * tasks_per_row;
  static_assert(Args::kMaxExperts == 32 && n % (256 * columns) == 0);
  // Rank the live lengths in registers. Tie-breaking on lane makes the
  // mapping a permutation even for empty experts and equal padded lengths.
  const int lane = threadIdx.x % 32;
  const int length = lane < p.groups ? max(0, p.reduction_rows[lane]) : -1;
  int position = 0;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int other = __shfl_sync(0xffffffffu, length, i);
    position += other > length || (other == length && i < lane);
  }
  const int task = blockIdx.x;
  const int g = __ffs(__ballot_sync(0xffffffffu, position == task / tasks_per_expert)) - 1;
  const int row = (task % tasks_per_expert) / tasks_per_row;
  const int col = (task % tasks_per_row) * columns;
  const int begin = min(max(0, p.offsets[g]), p.rows);
  const int end = min(max(begin, p.offsets[g + 1]), p.rows);
  cutlass::gemm::kernel::NativeExpert e{};
  e.m = m;
  e.n = n;
  e.k = min(end - begin, max(0, p.reduction_rows[g]));
  e.alpha = 1.f;
  e.a = reinterpret_cast<uint64_t>(p.a) + int64_t(begin) * m * sizeof(Element);
  e.b = reinterpret_cast<uint64_t>(p.b) + int64_t(begin) * n * sizeof(Element);
  e.d = reinterpret_cast<uint64_t>(p.expert[g]);
  e.c = e.d;
  e.beta = NVTE_MOE_DW_ADD ? 1.f : 0.f;
  if (NVTE_MOE_DW_ADD && !e.k) return;
  if (columns > 1 && e.k >= 192 && e.k % 64 == 0) {
    Op::run_nexpand<NVTE_MOE_DW_ADD>(e, row, col, smem, columns);
  } else {
    for (int i = 0; i < columns; ++i)
      Op::run_tile<!NVTE_MOE_DW_ADD>(e, row, col + i, smem);
  }
}
#endif

#if NVTE_MOE_DW_PIPELINE || NVTE_MOE_DW_PREFETCH
// K-grouped TN pipeline: fixed feature strides, device-side K, S-1 prefills
// and integer K-tile refills. Inputs and outputs retain TE's native layouts.
template <int M, int N, bool Prefetch>
__device__ __forceinline__ void k_grouped_tile(const cutlass::gemm::kernel::NativeExpert &e,
                                               int mi, int ni, char *storage, bool first,
                                               int next_row, int next_col, int head) {
  using namespace cute;
  using BlockShape = Shape<Int<256>, Int<256>, Int<64>>;
  using Arch = cutlass::arch::PPU0015;
  using Atom = typename cutlass::gemm::config::GetAiuMmaInst<Arch, Element, Element, float>::type;
  using Inst = typename MMA_Traits<Atom>::Shape_MNK;
  constexpr int im = get<0>(Inst{}), in = get<1>(Inst{});
  using WM = Layout<Shape<Int<im>, Int<4>, Int<64 / im>>,
                    Stride<_1, Int<64>, Int<im>>>;
  using WN = Layout<Shape<Int<in>, Int<4>, Int<64 / in>>,
                    Stride<_1, Int<64>, Int<in>>>;
  using Mma = TiledMMA<MMA_Atom<Atom>, Layout<Shape<_4, _4, _1>>, Tile<WM, WN, Underscore>>;
  Mma mma;
  auto lane = mma.get_thread_slice(static_cast<int>(threadIdx.x));
  auto acc = partition_fragment_C(mma, take<0, 2>(BlockShape{}));
  const auto *a = reinterpret_cast<const Element *>(e.a);
  const auto *b = reinterpret_cast<const Element *>(e.b);
#if NVTE_MOE_DW_ADD
  // Each retired A/B stage pair holds 64 KiB of C. The AIU copies 16-bit
  // words without conversion, so an FP32 value occupies two adjacent words.
  constexpr int words = sizeof(GradOutput) / sizeof(Element);
  // FP32 fills all four stages, so no next-tile inputs survive. Pick the
  // starting stage so the first stripe always lands at stage zero.
  if constexpr (words == 2) head = (4 - (e.k / 64) % 4) % 4;
  const int low = (head + e.k / 64) % 4;
  const int high = (low + 1) % 4;
  auto stripe = [&](int section) {
    const int stage = words == 1 ? (section < 2 ? low : high) : section / 2;
    return reinterpret_cast<Element *>(storage) + (stage + (section % 2) * 4) * 16384;
  };
  auto load_c = [&](int phase) {
    const int warp = threadIdx.x / 32;
    if (warp >= 8) return;
    using Load = PPU0015_AIU_LOAD<Int<64 * 64 * 16>, Element, false, 64, 64, false>;
    auto *dst = reinterpret_cast<Element *>(e.d);
    AiuDesc desc;
    desc.init(reinterpret_cast<const uint8_t *>(dst), M, N * words, N * words);
    const int section = phase * 2 + warp / 4;
    const int column = ni * 256 * words + (warp % (4 * words)) * 64;
    Load::copy(stripe(section) + (warp % 4) * 4096, dst, desc, column,
               mi * 256 + (section / words) * 64);
  };
#else
  constexpr auto load_c = nullptr;
#endif
  constexpr int c_stages = NVTE_MOE_DW_ADD ? 2 * sizeof(GradOutput) / sizeof(Element) : 0;
  rtc::bf16_mainloop<M, N, 0, true, Prefetch, c_stages>(
      a, b, mi, ni, e.k, mma, acc, storage, first, a, b, next_col, next_row, head, load_c);
#if NVTE_MOE_DW_ADD
  if constexpr (c_stages == 4) {
    // The last stage becomes available only after the final K iteration.
    load_c(3);
    cp_async_fence();
    cp_async_wait<0>();
  } else {
    cp_async_wait<1>();
  }
  __syncthreads();
#endif
  // Keep paired, aligned loads and stores for either gradient type.
  using PackedGrad = cute::conditional_t<NVTE_GG_OUT_FP32, float2, uint32_t>;
  auto positions = lane.partition_C(make_identity_tensor(take<0, 2>(BlockShape{})));
  CUTLASS_PRAGMA_UNROLL
  for (int wm = 0; wm < size<1>(positions); ++wm) {
    CUTLASS_PRAGMA_UNROLL
    for (int mm = 0; mm < size<0, 1>(positions); ++mm) {
      const int row = mi * 256 + get<0>(positions(make_coord(_0{}, mm, _0{}), wm, _0{}));
      auto *dst = reinterpret_cast<GradOutput *>(e.d) + int64_t(row) * N + ni * 256;
      CUTLASS_PRAGMA_UNROLL
      for (int wn = 0; wn < size<2>(positions); ++wn) {
        CUTLASS_PRAGMA_UNROLL
        for (int mn = 0; mn < size<0, 2>(positions); ++mn) {
          const int col = get<1>(positions(make_coord(_0{}, mm, mn), wm, wn));
          const auto *values = raw_pointer_cast(acc(make_coord(_, mm, mn), wm, wn).data());
          cutlass::Array<float, 2> pair{{values[0], values[1]}};
#if NVTE_MOE_DW_ADD
          const int word = col * words;
          const int section = (row % 256) / 64 * words + (words == 1 ? 0 : col / 128);
          const int chunk = (words == 1 ? col : word % 256) / 64;
          const auto *src = stripe(section) + chunk * 4096 + (row % 64) * 64 + word % 64;
          const auto old = __builtin_bit_cast(cutlass::Array<GradOutput, 2>,
                                              *reinterpret_cast<const PackedGrad *>(src));
          pair[0] += float(old[0]);
          pair[1] += float(old[1]);
#endif
          // Add in FP32 before the single conversion to the destination type.
          auto result = cutlass::NumericArrayConverter<GradOutput, float, 2>{}(pair);
          PackedGrad packed;
          __builtin_memcpy(&packed, &result, sizeof(packed));
          *reinterpret_cast<PackedGrad *>(dst + col) = packed;
        }
      }
    }
  }
  if constexpr (!Prefetch || NVTE_MOE_DW_ADD) __syncthreads();
}
#endif

__device__ void compute(const Args &p, char *smem) {
  using Expert = cutlass::gemm::kernel::NativeExpert;
  // For NN and TN, A is dY [R,O]. Recompute receives X [R,I] and W [O,I].
  const int row_a = kWeightRows ? kWeightRows : (kRecompute ? p.input_width : p.output_width);
  const int n = kWeightRows ? NVTE_MOE_COMMON_N : (kRecompute ? p.output_width : p.input_width);
  const int ntiles = (n + Gemm::BN - 1) / Gemm::BN;
  const auto *a = static_cast<const Element *>(p.a);
  int64_t work = blockIdx.x;
  // A weight tile reduces all rows for one expert. Schedule the long
  // reductions first to avoid leaving a single CU busy at the end.
  const int passes = kWgrad && p.groups > 1 ? 2 : 1;
  const int mean_rows =
      kWgrad ? (min(max(0, p.offsets[p.groups]), p.rows) - min(max(0, p.offsets[0]), p.rows)) /
                   p.groups
             : 0;
  for (int pass = 0; pass < passes; ++pass) {
    for (int g = 0; g < p.groups; ++g) {
      const int begin = min(max(0, p.offsets[g]), p.rows);
      const int end = min(max(begin, p.offsets[g + 1]), p.rows);
      const int count =
          kWgrad && p.reduction_rows ? min(end - begin, max(0, p.reduction_rows[g])) : end - begin;
      if (passes == 2 && (count < mean_rows) != (pass == 1)) continue;
      Expert e{};
      e.m = kWeightRows ? kWeightRows : (kWgrad ? p.output_width : count);
      e.n = n;
      e.k = kWgrad ? count : row_a;
      e.alpha = 1;
      e.a = reinterpret_cast<uint64_t>(a) + int64_t(begin) * row_a * sizeof(Element);
      if constexpr (kWgrad) {
        // dW = dY^T X (one writer per output tile, FP32 reduction). K=0
        // writes zero or leaves an accumulation destination untouched.
        e.b = reinterpret_cast<uint64_t>(p.b) + int64_t(begin) * n * sizeof(Element);
        e.d = reinterpret_cast<uint64_t>(p.expert[g]);
        e.c = e.d;
        e.beta = p.accumulate ? 1.f : 0.f;
        if (!count && p.accumulate) continue;
      } else {
        e.b = reinterpret_cast<uint64_t>(p.expert[g]);
        e.d = reinterpret_cast<uint64_t>(p.d) + int64_t(begin) * n * sizeof(Element);
      }
      int mtiles = int((int64_t(e.m) + Gemm::BM - 1) / Gemm::BM);
      // With four complete N tiles per work item, keep the MMA pipeline
      // live across columns instead of draining it after each epilogue.
      const bool four_columns = NVTE_MOE_FOUR_COLUMNS >= 2
                                    ? count > 0 && count <= 512 && count % 64 == 0
                                    : NVTE_MOE_FOUR_COLUMNS == 1 && count == NVTE_MOE_COMMON_K;
      int groups_of_four = four_columns ? ntiles / 4 : 0;
      if constexpr (NVTE_MOE_FOUR_COLUMNS == 3) {
        if (count >= 960 && count <= 1152 && count % 64 == 0) groups_of_four = ntiles / 4;
      }
      const int per_row = ntiles - 3 * groups_of_four;
      int64_t tiles = int64_t(mtiles) * per_row;
      for (; work < tiles; work += gridDim.x) {
        const int mi = int(work / per_row), item = int(work % per_row);
#if NVTE_MOE_DW_PIPELINE
        if constexpr (kWgrad && kWeightRows != 0) {
          if (count > 0 && count % 128 == 0 && !four_columns) {
            k_grouped_tile<kWeightRows, NVTE_MOE_COMMON_N>(e, mi, item, smem);
            continue;
          }
        }
#endif
        if constexpr (NVTE_MOE_FOUR_COLUMNS) {
          if (item < groups_of_four) {
            if constexpr (NVTE_MOE_FOUR_COLUMNS >= 2)
              RaggedGemm::run_nexpand(e, mi, 4 * item, smem);
            else
              Gemm::run_nexpand(e, mi, 4 * item, smem);
            continue;
          }
        }
        const int ni = item + 3 * groups_of_four;
        if constexpr (NVTE_MOE_FOUR_COLUMNS >= 2) {
          RaggedGemm::run_tile(e, mi, ni, smem);
          continue;
        }
        if constexpr (kWeightRows != 0 && NVTE_MOE_COMMON_K != 0) {
          if (count != NVTE_MOE_COMMON_K) {
            RaggedGemm::run_tile(e, mi, ni, smem);
            continue;
          }
        }
        Gemm::run_tile(e, mi, ni, smem);
      }
      work -= tiles;
    }
  }
}
#if NVTE_MOE_ACCUMULATE_COLUMNS
template <int M, int N, int columns>
__device__ void accumulate_wgrad(const Args &p, char *smem) {
  static_assert((N / 256) % columns == 0 && M % 256 == 0);
  constexpr int tasks_per_row = (N + 256 * columns - 1) / (256 * columns);
  constexpr int tasks = M / 256 * tasks_per_row;
  using Ragged =
      cutlass::gemm::kernel::NvteNativeGrouped<Traits::CollectiveMainloop, DefaultEpilogue, false>;
  using Fixed = cutlass::gemm::kernel::NvteNativeGrouped<Traits::CollectiveMainloop,
                                                         DefaultEpilogue, false, N, 1024>;
  for (int task = blockIdx.x; task < p.groups * tasks; task += gridDim.x) {
    const int group = task / tasks, local = task % tasks;
    const int begin = min(max(0, p.offsets[group]), p.rows);
    const int end = min(max(begin, p.offsets[group + 1]), p.rows);
    const int k =
        p.reduction_rows ? min(end - begin, max(0, p.reduction_rows[group])) : end - begin;
    if (!k) continue;
    cutlass::gemm::kernel::NativeExpert e{};
    e.m = M;
    e.n = N;
    e.k = k;
    e.alpha = 1.f;
    e.beta = 1.f;
    e.a = reinterpret_cast<uint64_t>(p.a) + int64_t(begin) * M * sizeof(Element);
    e.b = reinterpret_cast<uint64_t>(p.b) + int64_t(begin) * N * sizeof(Element);
    e.c = e.d = reinterpret_cast<uint64_t>(p.expert[group]);
    const int mi = local / tasks_per_row, ni = (local % tasks_per_row) * columns;
    if constexpr (N % 256 != 0) {
      if (ni == N / 256) {
        // The final partial N tile needs predicated BF16 gradient stores.
        Ragged::run_tile(e, mi, ni, smem);
        continue;
      }
    }
    if constexpr (columns == 8) {
      // Short reductions benefit from amortizing the accumulated-gradient load
      // over a longer column strip. Keep independent tiles for longer experts.
      if (k > 832) {
        for (int c = 0; c < columns; ++c) Ragged::run_tile(e, mi, ni + c, smem);
        continue;
      }
    }
    if (k == 1024) {
      Fixed::template run_nexpand<true>(e, mi, ni, smem, columns);
    } else if (k >= 192) {
      Ragged::template run_nexpand<true>(e, mi, ni, smem, columns);
    } else {
      for (int c = 0; c < columns; ++c) Ragged::run_tile(e, mi, ni + c, smem);
    }
  }
}
#endif
}  // namespace

#if NVTE_GG_TRANS_A
#define NVTE_MOE_GRAD_KERNEL nvte_mega_moe_tensor_wgrad
#elif NVTE_GG_TRANS_B
#define NVTE_MOE_GRAD_KERNEL nvte_mega_moe_tensor_recompute
#else
#define NVTE_MOE_GRAD_KERNEL nvte_mega_moe_tensor_dgrad
#endif
// Wide DW1 benefits from the smaller register budget used for FP32 overwrite.
#if NVTE_MOE_DW_PREFETCH && ((NVTE_GG_OUT_FP32 && !NVTE_MOE_DW_ADD) || NVTE_MOE_COMMON_N == 8192)
extern "C" __global__ __maxnreg__(224) void NVTE_MOE_GRAD_KERNEL(Args p) {
#elif NVTE_MOE_DW_ADD && !NVTE_GG_OUT_FP32
extern "C" __global__ __maxnreg__(240) void NVTE_MOE_GRAD_KERNEL(Args p) {
#else
extern "C" __global__ __launch_bounds__(2 * kTileM, 1) void NVTE_MOE_GRAD_KERNEL(Args p) {
#endif
  extern __shared__ char smem[];
#if NVTE_MOE_ACCUMULATE_COLUMNS
  accumulate_wgrad<NVTE_MOE_WEIGHT_ROWS, NVTE_MOE_COMMON_N, NVTE_MOE_ACCUMULATE_COLUMNS>(p, smem);
#elif NVTE_MOE_DIRECT_WGRAD
  direct_wgrad(p, smem);
#elif NVTE_MOE_WGRAD_M128
  compact_wgrad(p, smem);
#elif NVTE_MOE_DENSE_WGRAD
  dense_wgrad(p, smem);
#else
  compute(p, smem);
#endif
}
#endif

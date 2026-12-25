/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#include "cutlass/gemm/kernel/nvte_grouped_gemm_traits.hpp"
#include "cutlass/gemm/kernel/nvte_grouped_tensor.hpp"
#include "mega_moe_grad_args.h"
#include "mega_moe_wgrad.cuh"

namespace {
using namespace transformer_engine;
using Args = rtc::MegaMoEGradArgs;
using Expert = cutlass::gemm::kernel::NativeExpert;
using Element = cute::conditional_t<NVTE_MOE_FP16, cutlass::half_t, cutlass::bfloat16_t>;
using GradOutput = cute::conditional_t<NVTE_GG_OUT_FP32, float, Element>;
constexpr bool kWgrad = NVTE_GG_TRANS_A, kRecompute = NVTE_GG_TRANS_B;
constexpr int kTileM = NVTE_MOE_WGRAD_M128 ? 128 : 256;
constexpr int kStages = NVTE_MOE_WGRAD_M128 ? 2 : 3;
using Traits = grouped_gemm_rtc::GemmTraits<kWgrad, kRecompute, 89, Element, kTileM, 256, 64,
                                            kStages, NVTE_GG_OUT_FP32>;
using DefaultEpilogue = Traits::CollectiveEpilogue;

using RegisterEpilogue =
    rtc::WgradRegisterEpilogue<DefaultEpilogue, Element, kTileM, NVTE_MOE_DENSE_WGRAD>;
using WgradEpilogue =
    cute::conditional_t<kWgrad && !NVTE_GG_OUT_FP32 && !NVTE_MOE_FP16 && !NVTE_MOE_STATIC_WGRAD,
                        RegisterEpilogue, DefaultEpilogue>;
using Gemm =
    cutlass::gemm::kernel::NvteNativeGrouped<typename Traits::CollectiveMainloop, WgradEpilogue,
                                             false, NVTE_MOE_COMMON_N, NVTE_MOE_COMMON_K>;
using RaggedGemm = cutlass::gemm::kernel::NvteNativeGrouped<typename Traits::CollectiveMainloop,
                                                            WgradEpilogue, false>;
constexpr int kWeightRows = NVTE_MOE_WEIGHT_ROWS;
static_assert(Gemm::MaxThreadsPerBlock == 2 * kTileM);
static_assert(Gemm::SharedStorageSize == (NVTE_MOE_WGRAD_M128 ? 98304 : 196608));

// Specialized dW kernels share the same packed inputs and per-expert destination.
// A zero K still owns its tiles for overwrite, but accumulation can skip the stores.
template <int M, int N, bool Accumulate = false>
__device__ __forceinline__ Expert wgrad_expert(const Args &p, int group) {
  const int begin = min(max(0, p.offsets[group]), p.rows);
  const int end = min(max(begin, p.offsets[group + 1]), p.rows);
  Expert e{};
  e.m = M;
  e.n = N;
  e.k = end - begin;
  if (p.reduction_rows) e.k = min(e.k, max(0, p.reduction_rows[group]));
  e.a = reinterpret_cast<uint64_t>(p.a) + int64_t(begin) * M * sizeof(Element);
  e.b = reinterpret_cast<uint64_t>(p.b) + int64_t(begin) * N * sizeof(Element);
  e.c = e.d = reinterpret_cast<uint64_t>(p.expert[group]);
  e.alpha = 1.f;
  e.beta = Accumulate ? 1.f : 0.f;
  return e;
}

#if NVTE_MOE_WGRAD_M128
// Every expert owns a complete, identically shaped dW matrix. A work item
// always owns the same columns, even when a ragged K uses individual GEMMs.
__device__ void compact_wgrad(const Args &p, char *smem) {
  constexpr int n = NVTE_MOE_COMMON_N, m = NVTE_MOE_WEIGHT_ROWS;
  constexpr int ntiles = n / RaggedGemm::BN, rows = m / RaggedGemm::BM;
  constexpr bool w1 = m == 4608 && n == 5120, w2 = m == 5120 && n == 2304;
  // Split the 20 columns of W1 evenly. Each W2 row has nine columns.
  // Neighboring CTAs project different rows against the same B tiles.
  constexpr int span = w1 ? 10 : (w2 ? 9 : 4);
  constexpr int runs = ntiles / span, items = runs + ntiles % span;
  constexpr int per_group = rows * items;
  static_assert(n % RaggedGemm::BN == 0 && m % RaggedGemm::BM == 0);
  for (int work = blockIdx.x; work < p.groups * per_group; work += gridDim.x) {
    const int group = work / per_group;
    const int row = (w1 || w2) ? work % rows : work % per_group / items;
    const int item = (w1 || w2) ? work % per_group / rows : work % items;
    const int first_col = item < runs ? span * item : item + (span - 1) * runs;
    const int columns = item < runs ? span : 1;

    const auto e = wgrad_expert<m, n>(p, group);
    if (columns > 1 && e.k > 0 && e.k <= 512 && e.k % 64 == 0) {
      RaggedGemm::run_nexpand<w1 || w2>(e, row, first_col, smem, columns);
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
__device__ __forceinline__ void k_grouped_tile(const Expert &e, int mi, int ni, char *storage,
                                               bool first = true, int next_row = 0,
                                               int next_col = 0, int head = 0);
#endif

#if NVTE_MOE_DENSE_WGRAD
// Dense wgrad has fixed, complete M/N tiles. The expert's true K still comes
// from its row range and can be empty, short, or not divisible by BK.
__device__ __forceinline__ void dense_wgrad(const Args &p, char *smem) {
  using namespace cute;
  static_assert(kWgrad && !NVTE_MOE_FP16 && (!NVTE_GG_OUT_FP32 || NVTE_MOE_DW_PREFETCH));
  using Loop = Traits::CollectiveMainloop;
  constexpr int m = NVTE_MOE_WEIGHT_ROWS, n = NVTE_MOE_COMMON_N;
  constexpr int mt = m / 256, nt = n / 256;
  constexpr int columns = NVTE_MOE_DW_RING ? 4 : 1;
  static_assert(nt % columns == 0);
  constexpr int64_t tasks = static_cast<int64_t>(mt) * (nt / columns);
#if !NVTE_MOE_DW_RING
  constexpr bool full_band = NVTE_MOE_DW_PREFETCH && (m == 3584 || n == 8192);
  // Prefetch computes the next coordinate with a fixed band height.
  // Use a single band for shapes such as 3072, which have 12 row tiles.
  constexpr int band = full_band || (NVTE_MOE_DW_PREFETCH && mt % 8 != 0) ? mt : 8;
#endif
  static_assert(m > 0 && n > 0 && m % 256 == 0 && n % 256 == 0);
  static_assert(sizeof(Loop::SharedStorage) == Gemm::SharedStorageSize);
  static_assert(decltype(size(Loop::TiledMma{}))::value == 512);
  int64_t work = blockIdx.x;
  const int mean =
      (min(max(0, p.offsets[p.groups]), p.rows) - min(max(0, p.offsets[0]), p.rows)) / p.groups;
  for (int pass = 0; pass < 2; ++pass) {
    for (int g = 0; g < p.groups; ++g) {
      const auto e = wgrad_expert<m, n, NVTE_MOE_DW_ADD>(p, g);
      const int k = e.k;
      if ((k < mean) != (pass == 1)) continue;
#if NVTE_MOE_DW_PREFETCH
      int head = 0;
      bool first = true;
#endif
      for (; work < tasks; work += gridDim.x) {
#if NVTE_MOE_DW_RING
        const int row = work % mt;
        const int col = (work / mt) * columns;
        // A complete 1024-row expert lets the compiler specialize the K
        // loop and tensor strides. Other live lengths retain the ragged loop.
        if (m == 2048 && n == 3072 && k == 1024) {
          using Fixed =
              cutlass::gemm::kernel::NvteNativeGrouped<typename Traits::CollectiveMainloop,
                                                       WgradEpilogue, false, n, 1024>;
          Fixed::run_nexpand(e, row, col, smem, columns);
        } else if (k >= 192) {
          RaggedGemm::run_nexpand(e, row, col, smem, columns);
        } else {
          for (int i = 0; i < columns; ++i) RaggedGemm::run_tile<true>(e, row, col + i, smem);
        }
#else
        const int strip = static_cast<int>(work / (static_cast<int64_t>(band) * nt)) * band;
        const int local = static_cast<int>(work - static_cast<int64_t>(strip) * nt);
        const int height = mt % band == 0 ? band : min(band, mt - strip);
        const int row = strip + local % height;
        const int col = local / height;
#if NVTE_MOE_DW_PREFETCH
        if (k >= 256 && k % 64 == 0) {
          static_assert(mt % band == 0);
          // Only chain tiles of this expert. At the tail, issue the final
          // speculative loads against the current tile, then drain the ring.
          const bool last = work + gridDim.x >= tasks;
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
        if (k) RaggedGemm::run_tile(e, row, col, smem);
        continue;
#endif
#endif
        RaggedGemm::run_tile<true>(e, row, col, smem);
#endif
      }
      work -= tasks;
    }
  }
}
#endif

// Rank expert lengths in registers. Stable ties keep empty experts distinct.
template <int Groups>
__device__ __forceinline__ int reduction_rank(int length) {
  const int lane = threadIdx.x & 31;
  int position = 0;
#pragma unroll
  for (int i = 0; i < Groups; ++i) {
    const int other = __shfl_sync(0xffffffffu, length, i);
    position += other > length || (other == length && i < lane);
  }
  return position;
}

#if NVTE_MOE_STREAM_WGRAD
__device__ void direct_wgrad(const Args &p, char *smem) {
  constexpr int m = NVTE_MOE_WEIGHT_ROWS, n = NVTE_MOE_COMMON_N;
  constexpr bool k3 = (m == 6144 && n == 3584) || (m == 3584 && n == 3072);
  constexpr bool sorted = NVTE_MOE_SORTED_WGRAD;
  constexpr bool qwen122 = (m == 2048 && n == 3072) || (m == 3072 && n == 1024);
  static_assert(k3 || qwen122 || (m == 1024 && n == 2048) || (m == 2048 && n == 512));
  // Both projections have complete output tiles. K is the live reduction
  // length and can differ between successive tasks on the same CTA.
  constexpr int cols = n / 256;
  constexpr int tiles = (m / 256) * cols;
  // Pair adjacent row tiles for the 122B shape to reuse B across CTAs.
  constexpr int band = qwen122 ? 2 : 1;
  static_assert((m / 256) % band == 0 && Args::kMaxExperts == 32);

  // Preload one descriptor per lane. A stream can cross many experts
  // and no warp has to wait for a device metadata read between tiles.
  const int lane = threadIdx.x & 31;
  int start = 0, live = 0;
  uint64_t dst = 0;
  if (lane < p.groups) {
    start = min(max(0, p.offsets[lane]), p.rows);
    const int end = min(max(start, p.offsets[lane + 1]), p.rows);
    live = min(end - start, max(0, p.reduction_rows[lane]));
    dst = reinterpret_cast<uint64_t>(p.expert[lane]);
  }
#if NVTE_MOE_SORTED_WGRAD
  constexpr int groups = 16;
  const int position = reduction_rank<groups>(live);
#endif
  auto fetch = [&](int task) {
#if NVTE_MOE_SORTED_WGRAD
    // Give the CTAs with the longest reductions shorter ones in the
    // following wave. Reverse only live tasks in the final partial wave.
    const int wave = task / gridDim.x;
    if (wave & 1) {
      const int first = wave * gridDim.x;
      task = first + min(groups * tiles, first + static_cast<int>(gridDim.x)) - 1 - task;
    }
    const int g = __ffs(__ballot_sync(0xffffffffu, position == task / tiles)) - 1;
#else
    const int g = task / tiles;
#endif
    const int begin = __shfl_sync(0xffffffffu, start, g);
    const int k = __shfl_sync(0xffffffffu, live, g);
    const uint64_t ptr = __shfl_sync(0xffffffffu, dst, g);
    const auto a =
        reinterpret_cast<uint64_t>(p.a) + static_cast<int64_t>(begin) * m * sizeof(Element);
    const auto b =
        reinterpret_cast<uint64_t>(p.b) + static_cast<int64_t>(begin) * n * sizeof(Element);
    const int local = task % tiles;
    int row, col;
    if constexpr (k3 || sorted) {
      constexpr int rows = m / 256;
      static_assert(cols % 2 == 0);
      // Reuse A across two adjacent columns.
      // Rotate the starting row between experts to spread the loads.
      col = local / (2 * rows) * 2 + local % 2;
      row = (local / 2 + 3 * g) % rows;
    } else {
      row = local / (band * cols) * band + local % band;
      col = local / band % cols;
    }
    return RaggedGemm::OutputTile{a, b, ptr, col, row, k};
  };
  if constexpr (k3 || qwen122 || sorted || n == 2048) {
    // The last pointer window of a 112-expert owner has only 16 entries.
    const int count = k3 || sorted ? p.groups : Args::kMaxExperts;
    RaggedGemm::run_stream<m, n>(static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x),
                                 count * tiles, fetch, smem);
  } else {
    for (int task = blockIdx.x; task < Args::kMaxExperts * tiles; task += gridDim.x) {
      const auto t = fetch(task);
      Expert e{};
      e.m = m;
      e.n = n;
      e.k = t.k;
      e.a = t.a;
      e.b = t.b;
      e.d = t.d;
      e.alpha = 1.f;
      RaggedGemm::run_tile<true, true>(e, t.mi, t.ni, smem);
    }
  }
}
#elif NVTE_MOE_DIRECT_WGRAD
__device__ void direct_wgrad(const Args &p, char *smem) {
  constexpr int m = NVTE_MOE_WEIGHT_ROWS, n = NVTE_MOE_COMMON_N;
  static_assert((m == 1024 && n == 2048) || (m == 2048 && n == 512));
  using Op = cutlass::gemm::kernel::NvteNativeGrouped<typename Traits::CollectiveMainloop,
                                                      DefaultEpilogue, false>;
  constexpr int columns = NVTE_MOE_DIRECT_WGRAD;
  constexpr int tasks_per_row = n / (256 * columns);
  constexpr int tasks_per_expert = (m / 256) * tasks_per_row;
  static_assert(Args::kMaxExperts == 32 && n % (256 * columns) == 0);
  const int lane = threadIdx.x & 31;
  const int position = reduction_rank<32>(lane < p.groups ? max(0, p.reduction_rows[lane]) : -1);
  const int task = blockIdx.x;
  const int g = __ffs(__ballot_sync(0xffffffffu, position == task / tasks_per_expert)) - 1;
  const int row = (task % tasks_per_expert) / tasks_per_row;
  const int col = (task % tasks_per_row) * columns;
  const auto e = wgrad_expert<m, n, NVTE_MOE_DW_ADD>(p, g);
  if (NVTE_MOE_DW_ADD && !e.k) return;
  if (columns > 1 && e.k >= 192 && e.k % 64 == 0) {
    Op::run_nexpand<false, NVTE_MOE_DW_ADD>(e, row, col, smem, columns);
  } else {
    for (int i = 0; i < columns; ++i) Op::run_tile<!NVTE_MOE_DW_ADD>(e, row, col + i, smem);
  }
}
#endif

#if NVTE_MOE_DW_PIPELINE || NVTE_MOE_DW_PREFETCH
// K-grouped TN pipeline: fixed feature strides, device-side K, S-1 prefills
// and integer K-tile refills. Inputs and outputs retain TE's native layouts.
template <int M, int N, bool Prefetch>
__device__ __forceinline__ void k_grouped_tile(const Expert &e, int mi, int ni, char *storage,
                                               bool first, int next_row, int next_col, int head) {
  using namespace cute;
  // Reuse the grouped GEMM operand layout and K pipeline. Only the
  // prefetched form needs a fourth 64 KiB stage for the tile handoff.
  using Pipeline = grouped_gemm_rtc::GemmTraits<true, false, 89, Element, 256, 256, 64,
                                                Prefetch ? 4 : 3, NVTE_GG_OUT_FP32>;
  using Op = cutlass::gemm::kernel::NvteNativeGrouped<typename Pipeline::CollectiveMainloop,
                                                      WgradEpilogue, false>;
  using BlockShape = typename Op::TileShape;
  static_assert(Op::SharedStorageSize == (Prefetch ? 262144 : 196608));
  typename Op::TiledMma mma;
  auto lane = mma.get_thread_slice(static_cast<int>(threadIdx.x));
  auto acc = partition_fragment_C(mma, take<0, 2>(BlockShape{}));
  clear(acc);
  auto data = Op::template stream_operands<M, N>({e.a, e.b, e.d, ni, mi, e.k});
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
  const auto start = make_coord_iterator(shape<2>(data.a));
  const auto residue = make_coord(256, 256, 0);
  if constexpr (Prefetch) {
    auto next = Op::template stream_operands<M, N>({e.a, e.b, e.d, next_col, next_row, e.k});
    data.loop.template operator()<0, true, true>(
        acc, data.a, data.b, acc, start, e.k / 64, residue, threadIdx.x, storage, next, &head,
        !first && c_stages != 4, c_stages != 4, load_c, Int<c_stages>{});
  } else {
    data.loop.template operator()<0, true, true>(acc, data.a, data.b, acc, start, e.k / 64, residue,
                                                 threadIdx.x, storage);
    cp_async_wait<0>();
    __syncthreads();
  }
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
    const auto e = wgrad_expert<M, N, true>(p, group);
    const int k = e.k;
    if (!k) continue;
    const int mi = local / tasks_per_row, ni = (local % tasks_per_row) * columns;
    if constexpr (N % 256 != 0) {
      if (ni == N / 256) {
        // The final partial N tile needs predicated BF16 gradient stores.
        Ragged::run_tile(e, mi, ni, smem);
        continue;
      }
    }
    // For long K, eight-column strips lose to independent tiles.
    if (k < 192 || (columns == 8 && k > 832)) {
      for (int c = 0; c < columns; ++c) Ragged::run_tile(e, mi, ni + c, smem);
    } else if (k == 1024) {
      Fixed::template run_nexpand<false, true>(e, mi, ni, smem, columns);
    } else {
      Ragged::template run_nexpand<false, true>(e, mi, ni, smem, columns);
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
#elif NVTE_MOE_STREAM_WGRAD
extern "C" __global__ __maxnreg__(248) void NVTE_MOE_GRAD_KERNEL(Args p) {
#elif NVTE_MOE_DW_ADD && !NVTE_GG_OUT_FP32
extern "C" __global__ __maxnreg__(240) void NVTE_MOE_GRAD_KERNEL(Args p) {
#else
extern "C" __global__ __launch_bounds__(2 * kTileM, 1) void NVTE_MOE_GRAD_KERNEL(Args p) {
#endif
  extern __shared__ char smem[];
#if NVTE_MOE_ACCUMULATE_COLUMNS
  accumulate_wgrad<NVTE_MOE_WEIGHT_ROWS, NVTE_MOE_COMMON_N, NVTE_MOE_ACCUMULATE_COLUMNS>(p, smem);
#elif NVTE_MOE_STREAM_WGRAD || NVTE_MOE_DIRECT_WGRAD
  direct_wgrad(p, smem);
#elif NVTE_MOE_WGRAD_M128
  compact_wgrad(p, smem);
#elif NVTE_MOE_DENSE_WGRAD
  dense_wgrad(p, smem);
#else
  compute(p, smem);
#endif
}

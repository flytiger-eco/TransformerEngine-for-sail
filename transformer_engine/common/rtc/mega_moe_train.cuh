/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#pragma once

#include "cutlass/gemm/kernel/nvte_grouped_gemm_traits.hpp"
#include "cutlass/gemm/kernel/nvte_grouped_tensor.hpp"
#include "mega_moe_fused_args.h"
#include "mega_moe_fused_protocol.cuh"


#if TRAIN_ACTIVATION
namespace cute {

struct MegaMoETrainPairedBLoad {};
template <>
struct Copy_Traits<MegaMoETrainPairedBLoad>
    : Copy_Traits<PPU0015_AIU_LOAD<Int<256 * 64 * 16>, cutlass::bfloat16_t, false, 256, 64, true>> {
  template <class TS, class LS, class TD, class LD>
  CUTE_DEVICE friend void copy_unpack(Copy_Traits const &, Tensor<TS, LS> const &src,
                                      Tensor<TD, LD> &dst) {
    auto *out = raw_pointer_cast(dst.data());
    auto const *input = src.data().ptr_.get();
    auto c = src.data().coord_;
    const int k = get<0>(c), n = get<1>(c) / 2;
    auto const *base = static_cast<const cutlass::bfloat16_t *>(input) + size_t(n) * TRAIN_K;
    constexpr uint64_t row = uint64_t(sizeof(cutlass::bfloat16_t)) * TRAIN_K;
    constexpr uint64_t part = uint64_t(TRAIN_N / 2) * row;
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
        "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;" ::"r"(out),
        "l"(base), "r"(TRAIN_K), "r"(128), "r"(2), "r"(64), "r"(128), "r"(2),
        "l"(row), "l"(part), "r"(k), "r"(0), "r"(0), "r"(0));
  }
};
}  // namespace cute
#endif


namespace {
using namespace transformer_engine::rtc;
using B = cutlass::bfloat16_t;
using Traits = transformer_engine::grouped_gemm_rtc::GemmTraits<false, NVTE_GG_TRANS_B, 89, B, 256,
                                                                256, 64, 3>;
using Gemm =
    cutlass::gemm::kernel::NvteNativeGrouped<Traits::CollectiveMainloop, Traits::CollectiveEpilogue,
                                             false, TRAIN_N, TRAIN_K>;
static_assert(Gemm::MaxThreadsPerBlock == 512 && Gemm::SharedStorageSize == 196608);
#if TRAIN_ACTIVATION
static_assert(TRAIN_PULL && NVTE_GG_TRANS_B && !TRAIN_SCATTER_ONLY);
static_assert(TRAIN_N % 256 == 0 && TRAIN_K % 256 == 0);
using NormalMainloop = Traits::CollectiveMainloop;
using NormalBCopy = NormalMainloop::GmemTiledCopyB;
using PairedBCopy = cute::TiledCopy<cute::Copy_Atom<cute::MegaMoETrainPairedBLoad, B>,
                                   NormalBCopy::TiledLayout_TV, NormalBCopy::Tiler_MN>;
using ActivationMainloop = cutlass::gemm::collective::CollectiveMma<
    NormalMainloop::ArchTag, NormalMainloop::DispatchPolicy, NormalMainloop::TileShape,
    NormalMainloop::ElementA, NormalMainloop::StrideA, NormalMainloop::ElementB,
    NormalMainloop::StrideB, NormalMainloop::TiledMma, NormalMainloop::GmemTiledCopyA,
    NormalMainloop::SmemLayoutAtomA, NormalMainloop::SmemCopyAtomA, NormalMainloop::TransformA,
    PairedBCopy, NormalMainloop::SmemLayoutAtomB, NormalMainloop::SmemCopyAtomB,
    NormalMainloop::TransformB>;
static_assert(sizeof(ActivationMainloop::SharedStorage) == 196608);
static_assert(cute::size(ActivationMainloop::TiledMma{}) == 512);
static_assert(cute::size<0>(ActivationMainloop::TileShape{}) == 256 &&
              cute::size<1>(ActivationMainloop::TileShape{}) == 256 &&
              cute::size<2>(ActivationMainloop::TileShape{}) == 64 &&
              ActivationMainloop::DispatchPolicy::Stages == 3);

// Match Triton's div.full semantics at the FP32 underflow boundary.
__device__ __forceinline__ float training_sigmoid(float gate) {
  const float exponent = __fmul_rn(-gate, 1.4426950408889634f);
  const float denominator = __fadd_rn(1.f, __exp2f(exponent));
  float result;
  asm("ppu.div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(1.f), "f"(denominator));
  return result;
}

struct ActivationEpilogue {
  template <class Acc, class Mma, class Shape>
  CUTLASS_DEVICE static void store(const MegaMoETrainArgs &p, int start, int column,
                                   const Acc &acc, Mma mma, Shape shape, int tid) {
    using namespace cute;
    constexpr int intermediate = TRAIN_N / 2;
    static_assert(decltype(size(acc))::value == 128);
    auto ident = make_identity_tensor(take<0, 2>(shape));
    auto coords = mma.get_thread_slice(tid).partition_C(ident);
    auto *z = static_cast<B *>(p.d) + int64_t(start) * TRAIN_N + column * 128;
    auto *raw = p.raw + int64_t(start) * intermediate + column * 128;
    auto *y = static_cast<B *>(p.y) + int64_t(start) * intermediate + column * 128;
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < 8; ++row) {
      const int first = (row / 2) * 8 + (row % 2) * 2;
      const int r = get<0>(coords(first));
      const float prob = __ldbl(p.prob + start + r);
      CUTLASS_PRAGMA_UNROLL
      for (int pair = 0; pair < 4; ++pair) {
        const int j = first + (pair / 2) * 32 + (pair % 2) * 4;
        const int c = get<1>(coords(j));
        cutlass::Array<float, 2> gate_acc, up_acc;
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 2; ++k) {
          gate_acc[k] = acc(j + k);
          up_acc[k] = acc(j + 64 + k);
        }
        // Same NumericArrayConverter as the linear BF16 epilogue, before
        // activation. Never evaluate SiLU on unrounded FP32 accumulators.
        const auto gate = cutlass::NumericArrayConverter<B, float, 2>{}(gate_acc);
        const auto up = cutlass::NumericArrayConverter<B, float, 2>{}(up_acc);
        cutlass::AlignedArray<B, 2> gate_out, up_out, y_out;
        cutlass::AlignedArray<float, 2> raw_out;
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 2; ++k) {
          gate_out[k] = gate[k];
          up_out[k] = up[k];
          const float g = static_cast<float>(gate[k]), u = static_cast<float>(up[k]);
          const float h = __fmul_rn(__fmul_rn(g, training_sigmoid(g)), u);
          // Padding rows stay neutral for FC2/wgrad, matching the masked save path.
          const bool live = !p.mask_padding ||
                            static_cast<const int64_t *>(p.route)[start + r] >= 0;
          // raw is only stored when requested; backward recomputes h from z otherwise.
          raw_out[k] = live ? h : 0.f;
          y_out[k] = B(live ? __fmul_rn(h, prob) : 0.f);
        }
        *reinterpret_cast<cutlass::AlignedArray<B, 2> *>(z + int64_t(r) * TRAIN_N + c) = gate_out;
        *reinterpret_cast<cutlass::AlignedArray<B, 2> *>(
            z + int64_t(r) * TRAIN_N + intermediate + c) = up_out;
        if (p.raw != nullptr)
          *reinterpret_cast<cutlass::AlignedArray<float, 2> *>(
              raw + int64_t(r) * intermediate + c) = raw_out;
        *reinterpret_cast<cutlass::AlignedArray<B, 2> *>(y + int64_t(r) * intermediate + c) = y_out;
      }
    }
  }
};
#endif

#ifndef TRAIN_SCATTER_ONLY
#define TRAIN_SCATTER_ONLY 0
#endif

// Pad each shared-memory row by one vector to distribute the transpose stores across banks.
constexpr int kReturnStride = 264;

// Reuse the staged GEMM mainloop storage to transpose the accumulator fragments
// into complete rows before sending them to the originating top-k slots.
struct ScatterEpilogue : Traits::CollectiveEpilogue {
  template <class Shape, class Coord, class Acc, class Mma>
  CUTLASS_DEVICE static void store_full_tile(B *staging, int, int, Shape shape, Coord,
                                             const Acc &acc, Mma mma, int tid) {
    using namespace cute;
    auto tile = make_tensor(make_smem_ptr(staging), take<0, 2>(shape),
                            make_stride(Int<kReturnStride>{}, _1{}));
    auto thread = make_tiled_copy_C(CopyAtomR2S{}, mma).get_thread_slice(tid);
    auto regs = thread.retile_S(acc);
    auto dest = thread.partition_D(tile);
    constexpr int frag = decltype(size(regs(_, 0, 0)))::value;
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < size<1>(regs); ++m) {
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < size<2>(regs); ++n) {
        auto src = regs(_, m, n);
        cutlass::Array<float, frag> values;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < frag; ++i) values[i] = src(i);
        auto bf16 = cutlass::NumericArrayConverter<B, float, frag>{}(values);
        auto result = make_tensor(bf16.data(), src.layout());
        auto output = dest(_, m, n);
        copy(AutoVectorizingCopyWithAssumedAlignment<128>{}, result, output);
      }
    }
  }
};

// A warp-bulk x4 store sends four consecutive 128-byte stripes. Each lane
// contributes the word at the same position in each stripe.
__device__ __forceinline__ uint4 shared_row(const B *staging, int row) {
  const auto *words =
      reinterpret_cast<const uint32_t *>(staging + row * kReturnStride) + (threadIdx.x & 31);
  return make_uint4(words[0], words[32], words[64], words[96]);
}

__device__ __forceinline__ void scatter_shared(const MegaMoETrainArgs &p, int tile, int col,
                                               const B *staging) {
  const auto *route = static_cast<const int64_t *>(p.route) + tile * 256;
  const int warp = threadIdx.x / 32;
  constexpr int kRowBatch = 2;
  // One warp owns sixteen adjacent rows. Its lanes fetch the route descriptors
  // together, then broadcast two row destinations at a time to the senders.
  const int64_t key = route[warp * 16 + (threadIdx.x & 15)];
  const int peer = static_cast<int>(key >> 32);
  const auto dest =
      key < 0 ? 0ull
              : reinterpret_cast<uint64_t>(
                    static_cast<B *>(p.peer[peer]) +
                    (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N + col * 256);
  for (int first = 0; first < 16; first += kRowBatch) {
    uint4 values[kRowBatch];
    uint64_t targets[kRowBatch];
    bool local[kRowBatch];
#pragma unroll
    for (int r = 0; r < kRowBatch; ++r) {
      values[r] = shared_row(staging, warp * 16 + first + r);
      targets[r] = __shfl_sync(0xffffffffu, dest, first + r);
      local[r] = __shfl_sync(0xffffffffu, peer, first + r) == p.rank;
    }
#pragma unroll
    for (int r = 0; r < kRowBatch; ++r) {
      if (!targets[r]) continue;
      auto *dst = reinterpret_cast<void *>(targets[r]);
      if (local[r])
        __ppu_global_store_bulk_volatile_b32x4(dst, values[r]);
      else
        __ppu_remote_store_bulk_volatile_b32x4(dst, values[r]);
    }
  }
  // All warps must finish reading their rows before the next GEMM uses smem.
  __syncthreads();
}

// Each warp transfers one row, keeping independent 512-byte segments in flight.
template <int Batch>
__device__ __forceinline__ void pull_row(const MegaMoETrainArgs &p, int row) {
  constexpr int segments = TRAIN_K / 256;
  int first_link = 0;
  if constexpr (TRAIN_FANOUT) {
    first_link = p.links[row];
    if (first_link < 0) return;
  }
  const int64_t route = static_cast<const int64_t *>(p.route)[row];
  const int src = route < 0 ? 0 : static_cast<int>(route >> 32);
  const auto token = route < 0 ? 0u : static_cast<unsigned>(route) / TRAIN_TOPK;
  const auto *from = static_cast<const B *>(p.peer[src]) + int64_t(token) * TRAIN_K;
  for (int first = 0; first < segments; first += Batch) {
    uint4 values[Batch];
    if (route < 0) {
#pragma unroll
      for (int j = 0; j < Batch; ++j) values[j] = make_uint4(0, 0, 0, 0);
    } else if (src == p.rank) {
#pragma unroll
      for (int j = 0; j < Batch; ++j)
        if (first + j < segments)
          values[j] = __ppu_global_ldcg_bulk_b32x4(from + (first + j) * 256);
    } else {
#pragma unroll
      for (int j = 0; j < Batch; ++j)
        if (first + j < segments)
          values[j] = __ppu_remote_load_bulk_b32x4(from + (first + j) * 256);
    }
    int dest = row, next = first_link;
#pragma unroll 1
    for (int copy = 0; copy < (TRAIN_FANOUT ? TRAIN_TOPK : 1); ++copy) {
      auto *to = static_cast<B *>(p.a) + int64_t(dest) * TRAIN_K;
#pragma unroll
      for (int j = 0; j < Batch; ++j)
        if (first + j < segments)
          __ppu_global_store_bulk_volatile_b32x4(to + (first + j) * 256, values[j]);
      if constexpr (TRAIN_FANOUT) {
        if (!next || next - 1 <= dest || next > p.tiles * 256) break;
        dest = next - 1;
        next = ~p.links[dest];
      }
    }
  }
}

__device__ void scatter_output(const MegaMoETrainArgs &p, int tile, int column) {
  for (int r = threadIdx.x / 32; r < 256; r += blockDim.x / 32) {
    const int row = tile * 256 + r;
    const int64_t route = static_cast<const int64_t *>(p.route)[row];
    if (route < 0) continue;
    const int src = static_cast<int>(route >> 32);
    const unsigned slot = static_cast<unsigned>(route);
    auto *from = static_cast<B *>(p.d) + int64_t(row) * TRAIN_N + column * 256;
    auto *dst =
        static_cast<B *>(p.peer[src]) + (int64_t(p.capacity) + slot) * TRAIN_N + column * 256;
    auto value = __ppu_global_ldcg_bulk_b32x4(from);
    if (src == p.rank)
      __ppu_global_store_bulk_volatile_b32x4(dst, value);
    else
      __ppu_remote_store_bulk_volatile_b32x4(dst, value);
  }
  fused_moe::release_warp_writes();
  __syncthreads();
}

// The router pads owner blocks to 256 rows. Every output tile is full and
// aligned, so the matrix loop can use the native full-tile BF16 store directly.
template <class Epilogue = Traits::CollectiveEpilogue>
__device__ __forceinline__ void project_full_tile(const B *x, const B *weight, B *out, int column,
                                                  char *smem) {
  using namespace cute;
  using Mainloop = Traits::CollectiveMainloop;
  using Shape = Mainloop::TileShape;
  auto da = Gemm::template packed_stride<Mainloop::InternalStrideA>(256, TRAIN_K);
  auto db = Gemm::template packed_stride<Mainloop::InternalStrideB>(TRAIN_N, TRAIN_K);
  auto a = make_tensor(make_gmem_ptr(x), make_shape(Int<256>{}, Int<TRAIN_K>{}), da);
  auto b = make_tensor(make_gmem_ptr(weight), make_shape(Int<TRAIN_N>{}, Int<TRAIN_K>{}), db);
  auto coordinate = make_coord(0, column, _, 0);
  auto ga = local_tile(make_mix_tensor_like(a), Shape{}, take<0, 3>(coordinate),
                       Step<_1, Underscore, _1>{});
  auto gb = local_tile(make_mix_tensor_like(b), Shape{}, take<0, 3>(coordinate),
                       Step<Underscore, _1, _1>{});
  Mainloop::TiledMma mma;
  auto acc = partition_fragment_C(mma, take<0, 2>(Shape{}));
  clear(acc);
  Mainloop mainloop(make_shape(256, TRAIN_N, TRAIN_K), da, db);
  mainloop(acc, ga, gb, acc, make_coord_iterator(shape<2>(ga)), Int<TRAIN_K / 64>{},
           make_coord(256, TRAIN_N - column * 256, 0), static_cast<int>(threadIdx.x), smem);
  cp_async_wait<0>();
  __syncthreads();
  Epilogue::store_full_tile(out, 256, TRAIN_N, Shape{}, coordinate, acc, mma,
                            static_cast<int>(threadIdx.x));
  __syncthreads();
}


#if TRAIN_ACTIVATION
__device__ __forceinline__ void project_activation_tile(const MegaMoETrainArgs &p, int tile,
                                                        int column, char *smem) {
  using namespace cute;
  using Mainloop = ActivationMainloop;
  using Shape = Mainloop::TileShape;
  const int start = tile * 256;
  const auto *x = static_cast<const B *>(p.a) + int64_t(start) * TRAIN_K;
  const auto *weight = static_cast<const B *>(p.weight[p.expert[tile]]);
  auto da = Gemm::template packed_stride<typename Mainloop::InternalStrideA>(256, TRAIN_K);
  auto db = Gemm::template packed_stride<typename Mainloop::InternalStrideB>(TRAIN_N, TRAIN_K);
  auto a = make_tensor(make_gmem_ptr(x), make_shape(Int<256>{}, Int<TRAIN_K>{}), da);
  auto b = make_tensor(make_gmem_ptr(weight), make_shape(Int<TRAIN_N>{}, Int<TRAIN_K>{}), db);
  auto coordinate = make_coord(0, column, _, 0);
  auto ga = local_tile(make_mix_tensor_like(a), Shape{}, take<0, 3>(coordinate),
                       Step<_1, Underscore, _1>{});
  auto gb = local_tile(make_mix_tensor_like(b), Shape{}, take<0, 3>(coordinate),
                       Step<Underscore, _1, _1>{});
  typename Mainloop::TiledMma mma;
  auto acc = partition_fragment_C(mma, take<0, 2>(Shape{}));
  clear(acc);
  Mainloop mainloop(make_shape(256, TRAIN_N, TRAIN_K), da, db);
  mainloop(acc, ga, gb, acc, make_coord_iterator(shape<2>(ga)), Int<TRAIN_K / 64>{},
           make_coord(256, TRAIN_N - column * 256, 0), static_cast<int>(threadIdx.x), smem);
  cp_async_wait<0>();
  __syncthreads();
  ActivationEpilogue::store(p, start, column, acc, mma, Shape{}, static_cast<int>(threadIdx.x));
  __syncthreads();
}
#endif
__device__ __forceinline__ void pull_rows(const MegaMoETrainArgs &p, int cta, int ctas, int first,
                                          int end) {
  constexpr int segments = TRAIN_K / 256;
  for (int row =
           first * 256 + (cta * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) / 32;
       row < end * 256; row += ctas * static_cast<int>(blockDim.x) / 32) {
    // Bound register pressure for unusually wide inputs. One segment is 512 bytes.
    pull_row<(segments < 32 ? segments : 32)>(p, row);
  }
  fused_moe::release_warp_writes();
  __syncthreads();
}

__device__ __forceinline__ void grid_barrier(int *counter) {
  // Every CTA is resident in this cooperative launch. A separate zeroed
  // counter per transition ensures that a fast CTA cannot skip a generation.
  if (!threadIdx.x) {
    atomicAdd(counter, 1);
    fused_moe::wait_epoch(counter, gridDim.x);
  }
  __syncthreads();
}

__device__ __forceinline__ void project_rows(const MegaMoETrainArgs &p, int cta, int ctas,
                                             int first, int end, char *smem) {
  constexpr int columns = TRAIN_N / 256;
  for (int task = first * columns + cta; task < end * columns; task += ctas) {
    int tile = task / columns, column = task % columns;
    if constexpr (NVTE_GG_TRANS_B && TRAIN_N == 6144) {
      // Interleave two adjacent N tiles across eight M tiles. At MPE=2048
      // these CTAs reuse the same expert's W1 tiles in the last-level cache.
      constexpr int m_group = 8, n_group = 2;
      const int local = task - first * columns;
      const int base = first + (local / (m_group * columns)) * m_group;
      if (base + m_group <= end) {
        const int index = local % (m_group * columns);
        tile = base + (index / n_group) % m_group;
        column = (index / (m_group * n_group)) * n_group + index % n_group;
      }
    }
#if TRAIN_ACTIVATION
    project_activation_tile(p, tile, column, smem);
#else
    const auto *x = static_cast<const B *>(p.a) + int64_t(tile) * 256 * TRAIN_K;
    const auto *weight = static_cast<const B *>(p.weight[p.expert[tile]]);
    auto *out = static_cast<B *>(p.d) + int64_t(tile) * 256 * TRAIN_N;
    project_full_tile(x, weight, out, column, smem);
#endif
  }
}

__device__ __forceinline__ void pull_then_project(const MegaMoETrainArgs &p, char *smem) {
  const int cta = blockIdx.x, ctas = gridDim.x;
  if constexpr ((NVTE_GG_TRANS_B && TRAIN_N == 6144) || (!NVTE_GG_TRANS_B && TRAIN_N == 3072)) {
    // Warm up a prefix using all CTAs, then overlap the remaining peer reads
    // with FC1 or dgrad2 on the rows that are already local. Dgrad2 has half
    // as many output tiles, so it uses more producers and a longer prefix.
    constexpr int copy_ctas = NVTE_GG_TRANS_B ? 7 : 10;
    constexpr int prefix_divisor = NVTE_GG_TRANS_B ? 4 : 3;
    const int producers = min(copy_ctas, ctas - 1);
    const int first_tiles = producers ? max(1, p.tiles / prefix_divisor) : p.tiles;
    pull_rows(p, cta, ctas, 0, first_tiles);
    grid_barrier(p.ready);
    if (cta < producers)
      pull_rows(p, cta, producers, first_tiles, p.tiles);
    else
      project_rows(p, cta - producers, ctas - producers, 0, first_tiles, smem);
    grid_barrier(p.ready + 1);
    project_rows(p, cta, ctas, first_tiles, p.tiles, smem);
  } else {
    pull_rows(p, cta, ctas, 0, p.tiles);
    grid_barrier(p.ready);
    project_rows(p, cta, ctas, 0, p.tiles, smem);
  }
}
}  // namespace

extern "C" __global__ __launch_bounds__(512, 1) void TRAIN_KERNEL(MegaMoETrainArgs p) {
  extern __shared__ char smem[];
  if constexpr (TRAIN_PULL) {
    pull_then_project(p, smem);
    return;
  }
  constexpr int columns = TRAIN_N / 256;
  for (int task = blockIdx.x; task < p.tiles * columns; task += gridDim.x) {
    const int tile = task / columns, col = task % columns;
    const auto *x = static_cast<const B *>(p.a) + int64_t(tile) * 256 * TRAIN_K;
    const auto *weight = static_cast<const B *>(p.weight[p.expert[tile]]);
    if constexpr (TRAIN_SCATTER_ONLY) {
      // Adjacent row tiles visit weight columns in opposite order.
      const int column = tile & 1 ? columns - 1 - col : col;
      auto *staging = reinterpret_cast<B *>(smem);
      project_full_tile<ScatterEpilogue>(x, weight, staging, column, smem);
      scatter_shared(p, tile, column, staging);
    } else {
      cutlass::gemm::kernel::NativeExpert e{};
      e.m = 256;
      e.n = TRAIN_N;
      e.k = TRAIN_K;
      e.alpha = 1.f;
      e.a = reinterpret_cast<uint64_t>(x);
      e.b = reinterpret_cast<uint64_t>(weight);
      e.d = reinterpret_cast<uint64_t>(p.d) + int64_t(tile) * 256 * TRAIN_N * sizeof(B);
      Gemm::run_tile(e, 0, col, smem);
      fused_moe::release_warp_writes();
      __syncthreads();
      scatter_output(p, tile, col);
    }
  }
  // The following stream-ordered peer barrier publishes the completed slots.
  if constexpr (TRAIN_SCATTER_ONLY) fused_moe::release_warp_writes();
}

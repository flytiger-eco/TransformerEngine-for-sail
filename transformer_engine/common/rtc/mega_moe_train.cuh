/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#pragma once

#include "cutlass/gemm/kernel/nvte_grouped_gemm_traits.hpp"
#include "cutlass/gemm/kernel/nvte_grouped_tensor.hpp"
#include "mega_moe_fused_args.h"
#include "mega_moe_fused_protocol.cuh"

namespace {
using namespace transformer_engine::rtc;
using B = cutlass::bfloat16_t;
using Traits = transformer_engine::grouped_gemm_rtc::GemmTraits<false, NVTE_GG_TRANS_B, 89, B, 256,
                                                                256, 64, 3>;
using Gemm =
    cutlass::gemm::kernel::NvteNativeGrouped<Traits::CollectiveMainloop, Traits::CollectiveEpilogue,
                                             false, TRAIN_N, TRAIN_K>;
static_assert(Gemm::MaxThreadsPerBlock == 512 && Gemm::SharedStorageSize == 196608);

#ifndef TRAIN_SPLIT_DGRAD
#define TRAIN_SPLIT_DGRAD 0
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

#if TRAIN_SPLIT_DGRAD
template <int Rows, int Stripes>
__device__ __forceinline__ void pull_row_batch(const MegaMoETrainArgs &p, int first, int row_stride,
                                               int stop) {
  static_assert(TRAIN_K == 2048 && TRAIN_TOPK == 8 && TRAIN_FANOUT);
  static_assert(8 % Stripes == 0);
  int link[Rows], src[Rows], row[Rows];
  const B *from[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    row[r] = first + r * row_stride;
    link[r] = row[r] < stop ? p.links[row[r]] : -1;
    const auto route = link[r] < 0 ? int64_t(-1) : static_cast<const int64_t *>(p.route)[row[r]];
    src[r] = route < 0 ? -1 : static_cast<int>(route >> 32);
    const auto token = static_cast<unsigned>(route) / TRAIN_TOPK;
    from[r] =
        src[r] < 0 ? nullptr : static_cast<const B *>(p.peer[src[r]]) + int64_t(token) * TRAIN_K;
  }
#pragma unroll 1
  for (int stripe = 0; stripe < 8; stripe += Stripes) {
    uint4 packets[Rows][Stripes];
    // Issue independent warp-bulk loads for several rows before any fanout consumes the results.
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      if (link[r] < 0) continue;
#pragma unroll
      for (int s = 0; s < Stripes; ++s) {
        if (src[r] < 0) {
          packets[r][s] = make_uint4(0, 0, 0, 0);
        } else if (src[r] == p.rank) {
          packets[r][s] = __ppu_global_ldcg_bulk_b32x4(from[r] + (stripe + s) * 256);
        } else {
          packets[r][s] = __ppu_remote_load_bulk_b32x4(from[r] + (stripe + s) * 256);
        }
      }
    }
    asm volatile("" ::: "memory");
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      if (link[r] < 0) continue;
      int dest = row[r], next = link[r];
#pragma unroll 1
      for (int copy = 0; copy < TRAIN_TOPK; ++copy) {
        auto *to = static_cast<B *>(p.a) + int64_t(dest) * TRAIN_K;
#pragma unroll
        for (int s = 0; s < Stripes; ++s)
          __ppu_global_store_bulk_volatile_b32x4(to + (stripe + s) * 256, packets[r][s]);
        if (next <= dest + 1 || next > p.tiles * 256) break;
        dest = next - 1;
        next = ~p.links[dest];
      }
    }
  }
}

__device__ __forceinline__ void pull_rows(const MegaMoETrainArgs &p, int cta, int ctas, int first,
                                          int end) {
  // Each group of Rows physical warp rows belongs to the same CTA and stays inside its phase.
  constexpr int rows_per_warp = 4, stripes_per_batch = 4;
  const int warps = blockDim.x / 32;
  const int warp = threadIdx.x / 32;
  for (int row = first * 256 + cta * rows_per_warp * warps + warp; row < end * 256;
       row += ctas * rows_per_warp * warps)
    pull_row_batch<rows_per_warp, stripes_per_batch>(p, row, warps, end * 256);
  fused_moe::release_warp_writes();
  __syncthreads();
}
#else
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
#endif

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
    const auto *x = static_cast<const B *>(p.a) + int64_t(tile) * 256 * TRAIN_K;
    const auto *weight = static_cast<const B *>(p.weight[p.expert[tile]]);
    auto *out = static_cast<B *>(p.d) + int64_t(tile) * 256 * TRAIN_N;
    project_full_tile(x, weight, out, column, smem);
  }
}

__device__ __forceinline__ void pull_then_project(const MegaMoETrainArgs &p, char *smem) {
  const int cta = blockIdx.x, ctas = gridDim.x;
  if constexpr (TRAIN_SPLIT_DGRAD || (NVTE_GG_TRANS_B && TRAIN_N == 6144) ||
                (!NVTE_GG_TRANS_B && TRAIN_N == 3072)) {
    // Warm up a prefix using all CTAs, then overlap the remaining peer reads
    // with FC1 or dgrad2 on the rows that are already local. Dgrad2 has half
    // as many output tiles, so it uses more producers and a longer prefix.
    constexpr int copy_ctas = NVTE_GG_TRANS_B ? 7 : (TRAIN_SPLIT_DGRAD ? 14 : 10);
    constexpr int prefix_divisor = NVTE_GG_TRANS_B ? 4 : (TRAIN_SPLIT_DGRAD ? 2 : 3);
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

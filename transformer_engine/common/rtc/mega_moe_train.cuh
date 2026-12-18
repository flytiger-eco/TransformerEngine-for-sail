/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#pragma once

#if TRAIN_SITU_POINTWISE
#include "cutlass/array.h"
#include "cutlass/bfloat16.h"
#include "cutlass/numeric_conversion.h"

namespace {
using B = cutlass::bfloat16_t;
using Vec = cutlass::Array<B, 8>;

__device__ __forceinline__ float situ_tanh(float x) {
  float t;
  asm("ppu.tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
  return t;
}

__device__ __forceinline__ float situ_sigmoid(float g) {
  float exp;
  asm("ppu.ex2.approx.f32 %0, %1;" : "=f"(exp) : "f"(-g * 1.4426950408889634f));
  const float den = 1.f + exp;
  // Match TE's full division for very large denominators, including g = -88.5.
  if constexpr (TRAIN_SITU_BACKWARD) {
    if (__builtin_expect(den > 1.7e38f, 0)) {
      float result;
      asm("ppu.div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(1.f), "f"(den));
      return result;
    }
    return __ppu_rcpf(den);
  }
  const float scale = den > 1.7e38f ? 0.25f : 1.f;
  return __ppu_rcpf(den * scale) * scale;
}
}  // namespace

// A separate activation pass over the saved BF16 projection. Each warp reads
// 256 contiguous elements per operand at a time. Backward reduces four
// stripes before the warp shuffle, producing three partials per row.
extern "C" __global__ __launch_bounds__(256, 4) void TRAIN_KERNEL(
    const B *__restrict__ z, const float *__restrict__ prob, const B *__restrict__ dh,
    B *__restrict__ out, float *__restrict__ dp, int rows) {
  constexpr int width = 3072, stripes = TRAIN_SITU_BACKWARD ? 4 : 1;
  constexpr int groups = width / (256 * stripes);
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  for (int i = warp; i < rows * groups; i += gridDim.x * blockDim.x / 32) {
    const int row = i / groups;
    const float p = prob[row];
    float sum = 0.f;
#pragma unroll
    for (int stripe = 0; stripe < stripes; ++stripe) {
      const uint32_t col = (i * stripes + stripe) * 256u;
      const uint32_t pos = col + row * unsigned(width);
      const auto gate = __builtin_bit_cast(Vec, __ppu_global_ldba_bulk_b32x4(z + pos));
      const auto up = __builtin_bit_cast(Vec, __ppu_global_ldba_bulk_b32x4(z + pos + width));
      Vec grad;
      if constexpr (TRAIN_SITU_BACKWARD)
        grad = __builtin_bit_cast(Vec, __ppu_global_ldba_bulk_b32x4(dh + col));
      cutlass::Array<float, 8> first, second;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float g = float(gate[j]), u = float(up[j]);
        const float t = situ_tanh(g * 0.25f), v = situ_tanh(u * 0.04f);
        const float s = situ_sigmoid(g), a = 4.f * t * s, b = 25.f * v;
        if constexpr (TRAIN_SITU_BACKWARD) {
          const float h = float(grad[j]), scaled = h * p;
          first[j] = scaled * (((1.f - t * t) * s + a * (1.f - s)) * b);
          second[j] = scaled * (a * (1.f - v * v));
          sum += h * (a * b);
        } else {
          first[j] = (a * b) * p;
        }
      }
      cutlass::NumericArrayConverter<B, float, 8> convert;
      __ppu_global_store_bulk_b32x4(out + (TRAIN_SITU_BACKWARD ? pos : col),
                                    __builtin_bit_cast(uint4, convert(first)));
      if constexpr (TRAIN_SITU_BACKWARD) {
        __ppu_global_store_bulk_b32x4(out + pos + width, __builtin_bit_cast(uint4, convert(second)));
      }
    }
    if constexpr (TRAIN_SITU_BACKWARD) {
#pragma unroll
      for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffffu, sum, d);
      if (!(threadIdx.x & 31)) dp[i] = sum;
    }
  }
}
#else

#include "cutlass/gemm/kernel/nvte_grouped_gemm_traits.hpp"
#include "cutlass/gemm/kernel/nvte_grouped_tensor.hpp"
#include "mega_moe_fused_args.h"
#include "mega_moe_fused_protocol.cuh"
#if TRAIN_PANEL_PROJECT
#include "mega_moe_bf16_mainloop.cuh"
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

/*
 * Register scatter adapted from t-head/DeepGEMM-for-sail (MIT License).
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * Copyright (c) 2025 DeepSeek
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
// Send register-owned BF16 pairs to the original route slots. The following
// stream-ordered peer barrier publishes them before combine reads those slots.
template <class Acc, class Mma>
__device__ __forceinline__ void scatter_registers(const MegaMoETrainArgs &p, int tile,
                                                  int column, const Acc &acc, Mma mma) {
  using namespace cute;
  auto thread = mma.get_thread_slice(static_cast<int>(threadIdx.x));
  auto positions = thread.partition_C(make_identity_tensor(Shape<Int<256>, Int<256>>{}));
  const auto *routes = static_cast<const int64_t *>(p.route) + tile * 256;
  CUTLASS_PRAGMA_UNROLL
  for (int wm = 0; wm < size<1>(positions); ++wm) {
    CUTLASS_PRAGMA_UNROLL
    for (int mm = 0; mm < size<0, 1>(positions); ++mm) {
      const int row = get<0>(positions(make_coord(_0{}, mm, _0{}), wm, _0{}));
      const int64_t key = routes[row];
      if (key < 0) continue;
      const int peer = static_cast<int>(key >> 32);
      auto *dst = static_cast<B *>(p.peer[peer]) +
                  (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N + column * 256;
      CUTLASS_PRAGMA_UNROLL
      for (int wn = 0; wn < size<2>(positions); ++wn) {
        CUTLASS_PRAGMA_UNROLL
        for (int mn = 0; mn < size<0, 2>(positions); ++mn) {
          const int col = get<1>(positions(make_coord(_0{}, mm, mn), wm, wn));
          const auto *values = raw_pointer_cast(acc(make_coord(_, mm, mn), wm, wn).data());
          cutlass::Array<float, 2> pair{{values[0], values[1]}};
          auto bf16 = cutlass::NumericArrayConverter<B, float, 2>{}(pair);
          uint32_t packed;
          __builtin_memcpy(&packed, bf16.data(), sizeof(packed));
          *reinterpret_cast<uint32_t *>(dst + col) = packed;
        }
      }
    }
  }
}

#if TRAIN_ACTIVATION_GRAD
__device__ __forceinline__ void activation_grad(const MegaMoETrainArgs *p, int tile, int column,
                                                 const B *staging) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  using Vec = cutlass::AlignedArray<B, 8>;
  for (int row = warp; row < 256; row += 16) {
    const int global_row = tile * 256 + row;
    const int64_t offset = int64_t(global_row) * (2 * TRAIN_N) + column * 256 + lane * 8;
    float sum = 0.f;
    // In a partial N tile, inactive lanes contribute zero to the warp's dp.
    if (TRAIN_N % 256 == 0 || column * 256 + lane * 8 < TRAIN_N) {
      const auto *z = static_cast<const B *>(p->grad_z) + offset;
      auto *dz = static_cast<B *>(p->d) + offset;
      const Vec gate = *reinterpret_cast<const Vec *>(z);
      const Vec up = *reinterpret_cast<const Vec *>(z + TRAIN_N);
      const Vec grad = *reinterpret_cast<const Vec *>(staging + row * kReturnStride + lane * 8);
      Vec dg, du;
      const float prob = p->prob[global_row];
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 8; ++i) {
        const float g = static_cast<float>(gate[i]);
        const float u = static_cast<float>(up[i]);
        const float h = static_cast<float>(grad[i]);
        const float sig = __ppu_rcpf(1.f + __expf(-g));
        const float scaled = h * prob;
#if TRAIN_SITU_GRAD
        // Default SiTU limits on gate and up match the unfused training path.
        float gate_tanh, up_tanh;
        asm("ppu.tanh.approx.f32 %0, %1;" : "=f"(gate_tanh) : "f"(g * 0.25f));
        asm("ppu.tanh.approx.f32 %0, %1;" : "=f"(up_tanh) : "f"(u * 0.04f));
        const float gate_value = 4.f * gate_tanh;
        const float up_value = 25.f * up_tanh;
        const float activated_gate = gate_value * sig;
        const float gate_derivative = (1.f - gate_tanh * gate_tanh) * sig +
                                      activated_gate * (1.f - sig);
        dg[i] = B(scaled * (gate_derivative * up_value));
        du[i] = B(scaled * (activated_gate * (1.f - up_tanh * up_tanh)));
        sum += h * (activated_gate * up_value);
#else
        const float silu = g * sig;
        dg[i] = B(scaled * u * sig * (1.f + g * (1.f - sig)));
        du[i] = B(scaled * silu);
        sum += h * (silu * u);
#endif
      }
      *reinterpret_cast<Vec *>(dz) = dg;
      *reinterpret_cast<Vec *>(dz + TRAIN_N) = du;
    }
    CUTLASS_PRAGMA_UNROLL
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) p->partial_dp[int64_t(global_row) * ((TRAIN_N + 255) / 256) + column] = sum;
  }
}
#endif

// Owner blocks have 256 rows. Keep the full-tile store for aligned N and use
// the native predicated epilogue only for the final partial local-output tile.
template <class Epilogue = Traits::CollectiveEpilogue, bool DirectReturn = false>
__device__ __forceinline__ void project_full_tile(const B *x, const B *weight, B *out, int column,
                                                  char *smem, const MegaMoETrainArgs *p = nullptr,
                                                  int tile = 0) {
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
#if TRAIN_ACTIVATION_GRAD
  static_assert(!NVTE_GG_TRANS_B && TRAIN_PULL && !TRAIN_SCATTER_ONLY && TRAIN_N % 128 == 0);
  auto *staging = reinterpret_cast<B *>(smem);
  ScatterEpilogue::store_full_tile(staging, 256, 256, Shape{}, coordinate, acc, mma, threadIdx.x);
  __syncthreads();
  activation_grad(p, tile, column, staging);
#else
  if constexpr (DirectReturn)
    scatter_registers(*p, tile, column, acc, mma);
  else if constexpr (TRAIN_N % 256 != 0) {
    if (column == TRAIN_N / 256)
      Epilogue::compute_native(static_cast<const B *>(nullptr), out, 256, TRAIN_N, Shape{},
                                coordinate, acc, mma, static_cast<int>(threadIdx.x), 1.f, 0.f,
                                true, smem, Int<Gemm::SharedStorageSize>{});
    else
      Epilogue::store_full_tile(out, 256, TRAIN_N, Shape{}, coordinate, acc, mma,
                                static_cast<int>(threadIdx.x));
  } else {
    Epilogue::store_full_tile(out, 256, TRAIN_N, Shape{}, coordinate, acc, mma,
                              static_cast<int>(threadIdx.x));
  }
#endif
  __syncthreads();
}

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

__device__ __forceinline__ void transfer(const MegaMoETrainArgs &p, int tile, int column) {
  if constexpr (TRAIN_PULL)
    pull_rows(p, 0, 1, tile, tile + 1);
  else
    scatter_output(p, tile, column);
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

__device__ __forceinline__ void tile_coords(int task, int first, int end, int &tile,
                                             int &column) {
  constexpr int columns = (TRAIN_N + 255LL) / 256;
  tile = task / columns;
  column = task % columns;
#if TRAIN_PANEL_SCATTER
  if (tile & 1) column = columns - 1 - column;
#elif TRAIN_PANEL_PROJECT && !TRAIN_PULL && TRAIN_N == 8192
  // Process three consecutive M tiles at a time. The last group can be short.
  const int base = first + (tile - first) / 3 * 3;
  const int rows = max(1, min(3, end - base));
  const int local = task - base * columns;
  tile = base + local % rows;
  column = local / rows;
  if (base & 1) column = columns - 1 - column;
#elif TRAIN_PANEL_PROJECT && (TRAIN_PULL || NVTE_GG_TRANS_B)
  // A full 39-tile panel has 13 groups of three M tiles. Visiting N in
  // alternating directions reuses weight columns across group boundaries.
  if (end - first == 39) {
    const int local = task - first * columns;
    const int group = local / (3 * columns);
    const int col = local / 3 % columns;
    tile = first + group * 3 + local % 3;
    column = group & 1 ? columns - 1 - col : col;
    return;
  }
#endif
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
}

__device__ __forceinline__ void project_rows(const MegaMoETrainArgs &p, int cta, int ctas,
                                             int first, int end, char *smem) {
  constexpr int columns = (TRAIN_N + 255LL) / 256;
  for (int task = first * columns + cta; task < end * columns; task += ctas) {
    int tile, column;
    tile_coords(task, first, end, tile, column);
    const auto *x = static_cast<const B *>(p.a) + int64_t(tile) * 256 * TRAIN_K;
    const auto *weight = static_cast<const B *>(p.weight[p.expert[tile]]);
    auto *out = static_cast<B *>(p.d) + int64_t(tile) * 256 * TRAIN_N;
    project_full_tile(x, weight, out, column, smem, &p, tile);
  }
}

__device__ __forceinline__ void pull_then_project(const MegaMoETrainArgs &p, char *smem) {
  const int cta = blockIdx.x, ctas = gridDim.x;
  if (!p.tiles) return;
  constexpr bool fanout_pipeline = TRAIN_FANOUT && TRAIN_K == 3072 &&
                                   ((NVTE_GG_TRANS_B && TRAIN_N == 2048) ||
                                    (!NVTE_GG_TRANS_B && TRAIN_N == 1024));
  if constexpr (fanout_pipeline || (NVTE_GG_TRANS_B && TRAIN_N == 6144) ||
                (!NVTE_GG_TRANS_B && TRAIN_N == 3072)) {
    // Warm up a prefix using all CTAs, then overlap the remaining peer reads
    // with FC1 or dgrad2 on the rows that are already local. Dgrad2 has half
    // as many output tiles, so it uses more producers and a longer prefix.
    constexpr int copy_ctas = fanout_pipeline ? 12 : NVTE_GG_TRANS_B ? 7 : 10;
    constexpr int prefix_divisor = fanout_pipeline ? 3 : NVTE_GG_TRANS_B ? 4 : 3;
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

#if TRAIN_PANEL_COPY && !TRAIN_PULL
extern "C" __global__ __launch_bounds__(256, 12) void TRAIN_KERNEL(MegaMoETrainArgs p, int first,
                                                                 int end) {
  // One warp transfers a row in pairs of 512-byte segments. Each valid slot
  // has one writer, and the normal peer barrier precedes the final reduction.
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  for (int row = first * 256 + warp; row < end * 256; row += gridDim.x * blockDim.x / 32) {
    const int64_t key = static_cast<const int64_t *>(p.route)[row];
    if (key < 0) continue;
    const int peer = key >> 32;
    const auto *src = static_cast<const B *>(p.d) + int64_t(row - first * 256) * TRAIN_N;
    auto *dst = static_cast<B *>(p.peer[peer]) +
                (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N;
    static_assert(TRAIN_N % 512 == 0);
    CUTLASS_PRAGMA_UNROLL
    for (int col = 0; col < TRAIN_N; col += 512) {
      const auto lo = __ppu_global_ldcg_bulk_b32x4(src + col);
      const auto hi = __ppu_global_ldcg_bulk_b32x4(src + col + 256);
      if (peer == p.rank) {
        __ppu_global_store_bulk_volatile_b32x4(dst + col, lo);
        __ppu_global_store_bulk_volatile_b32x4(dst + col + 256, hi);
      } else {
        __ppu_remote_store_bulk_bypass_b32x4(dst + col, lo);
        __ppu_remote_store_bulk_bypass_b32x4(dst + col + 256, hi);
      }
    }
  }
  fused_moe::release_warp_writes();
}
#elif TRAIN_PANEL_COPY
extern "C" __global__ __launch_bounds__(256, 8) void TRAIN_KERNEL(MegaMoETrainArgs p, int first,
                                                                int end) {
  // Seven 512-byte segments per request group keep the transfer CTA small
  // enough to share a CU with the 512-thread, four-stage GEMM.
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  for (int row = first * 256 + warp; row < end * 256; row += gridDim.x * blockDim.x / 32)
    pull_row<7>(p, row);
  fused_moe::release_warp_writes();
}
#elif TRAIN_PANEL_PROJECT
// Leave register space for the transfer CTA on each CU.
extern "C" __global__ __maxnreg__(224) void TRAIN_KERNEL(MegaMoETrainArgs p, int first, int end) {
  extern __shared__ char smem[];
#if TRAIN_ACTIVATION_GRAD && (TRAIN_K == 2048 || TRAIN_K == 2560 || TRAIN_K == 4096)
  project_rows(p, blockIdx.x, gridDim.x, first, end, smem);
#else
  using namespace cute;
#if TRAIN_PANEL_SCATTER || TRAIN_ACTIVATION_GRAD
  constexpr bool stage_output = true;
#else
  constexpr bool stage_output = false;
#endif
  using Loop = Traits::CollectiveMainloop;
  using Shape = Loop::TileShape;
  constexpr int columns = TRAIN_N / 256;
  Loop::TiledMma mma;
  auto acc = partition_fragment_C(mma, take<0, 2>(Shape{}));
  int tile, column;
  const int initial = first * columns + blockIdx.x;
  tile_coords(initial, first, end, tile, column);
  for (int task = initial; task < end * columns; task += gridDim.x) {
    int next_tile, next_column;
    const int next = task + gridDim.x;
    // Reuse the last valid addresses for speculative loads at the panel tail.
    tile_coords(next < end * columns ? next : task, first, end, next_tile, next_column);
    auto input = [&](int m) { return static_cast<const B *>(p.a) + int64_t(m) * 256 * TRAIN_K; };
    auto weight = [&](int m) { return static_cast<const B *>(p.weight[p.expert[m]]); };
    bf16_mainloop<256, TRAIN_N, TRAIN_K, !NVTE_GG_TRANS_B, true, 0, stage_output>(
        input(tile), weight(tile), 0, column, TRAIN_K, mma, acc, smem, task == initial,
        input(next_tile), weight(next_tile), next_column);
#if TRAIN_PANEL_SCATTER || TRAIN_ACTIVATION_GRAD
    // Keep the first operand pair for the next K loop intact while warps
    // consume the current output. Each staged row has eight padding elements.
    static_assert(TRAIN_N % 256 == 0 && 256 * kReturnStride * sizeof(B) <= 6 * 32768);
    auto *staging = reinterpret_cast<B *>(smem + 32768);
    __syncthreads();
    ScatterEpilogue::store_full_tile(staging, 256, 256, Shape{}, make_coord(0, column, _, 0),
                                     acc, mma, threadIdx.x);
    __syncthreads();
#if TRAIN_ACTIVATION_GRAD
    activation_grad(&p, tile, column, staging);
    __syncthreads();
#else
    scatter_shared(p, tile, column, staging);
#endif
#else
    const int row_tile = TRAIN_PULL ? tile : tile - first;
    auto *out = static_cast<B *>(p.d) + int64_t(row_tile) * 256 * TRAIN_N;
    Traits::CollectiveEpilogue::store_full_tile(out, 256, TRAIN_N, Shape{},
                                               make_coord(0, column, _, 0), acc, mma, threadIdx.x);
#endif
    tile = next_tile;
    column = next_column;
  }
  cp_async_wait<0>();
#if TRAIN_PANEL_SCATTER
  fused_moe::release_warp_writes();
#endif
#endif
}
#elif NVTE_MOE_BF16_SHARED
namespace {
using SharedGemm = cutlass::gemm::kernel::NvteNativeGrouped<
    Traits::CollectiveMainloop, Traits::CollectiveEpilogue, false,
    TRAIN_SHARED_N, TRAIN_SHARED_K>;

__device__ __forceinline__ void shared_routed_tile(const MegaMoETrainArgs &p,
                                                   int tile, int col, char *smem) {
  constexpr int columns = (TRAIN_N + 255LL) / 256;
    cutlass::gemm::kernel::NativeExpert e{};
    e.m = 256;
    e.n = TRAIN_N;
    e.k = TRAIN_K;
    e.alpha = 1.f;
    e.a = reinterpret_cast<uint64_t>(p.a) + int64_t(tile) * 256 * TRAIN_K * sizeof(B);
    e.b = reinterpret_cast<uint64_t>(p.weight[p.expert[tile]]);
    e.d = reinterpret_cast<uint64_t>(p.d) + int64_t(tile) * 256 * TRAIN_N * sizeof(B);
    if constexpr (TRAIN_SCATTER_ONLY) {
      static_assert(!TRAIN_SCATTER_ONLY || !TRAIN_PULL);
      const int column = tile & 1 ? columns - 1 - col : col;
      auto *staging = reinterpret_cast<B *>(smem);
      if constexpr (TRAIN_DIRECT_RETURN) {
        project_full_tile<Traits::CollectiveEpilogue, true>(
            reinterpret_cast<const B *>(e.a), reinterpret_cast<const B *>(e.b), nullptr,
            column, smem, &p, tile);
      } else {
        // Adjacent M tiles visit W2's column tiles in opposite orders.
        project_full_tile<ScatterEpilogue>(reinterpret_cast<const B *>(e.a),
                                           reinterpret_cast<const B *>(e.b), staging, column, smem);
      }
      if constexpr (!TRAIN_DIRECT_RETURN) scatter_shared(p, tile, column, staging);
    } else {
#if TRAIN_ACTIVATION_GRAD
      B *saved = nullptr;
      project_full_tile(reinterpret_cast<const B *>(e.a), reinterpret_cast<const B *>(e.b), saved,
                        col, smem, &p, tile);
#else
      Gemm::run_tile(e, 0, col, smem);
#endif
      if constexpr (!TRAIN_PULL) {
        fused_moe::release_warp_writes();
        __syncthreads();
        transfer(p, tile, col);
      }
    }
}

__device__ __forceinline__ void shared_tile(const MegaMoETrainSharedArgs &s,
                                            int task, char *smem) {
  constexpr int columns = (TRAIN_SHARED_N + 255LL) / 256;
  cutlass::gemm::kernel::NativeExpert e{};
  e.m = 256; e.n = TRAIN_SHARED_N; e.k = TRAIN_SHARED_K; e.alpha = 1.f;
  e.a = reinterpret_cast<uint64_t>(s.a) + int64_t(task / columns) * 256 * TRAIN_SHARED_K * sizeof(B);
  e.b = reinterpret_cast<uint64_t>(s.weight);
  e.d = reinterpret_cast<uint64_t>(s.d) + int64_t(task / columns) * 256 * TRAIN_SHARED_N * sizeof(B);
  SharedGemm::run_tile(e, 0, task % columns, smem);
}

__device__ __forceinline__ int claim_shared(const MegaMoETrainSharedArgs &s, int tasks) {
  const int task = atomicAdd(s.next, 1);
  return task < tasks ? task : -1;
}

__device__ __forceinline__ int shared_ready(const int *signal) {
  int value;
  asm volatile("ppu.ld.acquire.sys.b32 %0, [%1];" : "=r"(value) : "l"(signal) : "memory");
  return value;
}
}  // namespace

extern "C" __global__ __launch_bounds__(512, 1) void TRAIN_KERNEL(MegaMoETrainSharedArgs s) {
  extern __shared__ char smem[];
  const auto &p = s.routed;
  constexpr int columns = (TRAIN_N + 255LL) / 256;
  constexpr int shared_columns = (TRAIN_SHARED_N + 255LL) / 256;
  const int route_tasks = p.tiles * columns, shared_tasks = (s.rows / 256) * shared_columns;
  const int cta = blockIdx.x;
  // Return inputs are ready at entry. Keep native static stripes and let each
  // CTA take shared work after its own routed stripe, without a route atomic.
  if constexpr (!TRAIN_PULL) {
    for (int task = cta; task < route_tasks; task += gridDim.x)
      shared_routed_tile(p, task / columns, task % columns, smem);
    if (shared_tasks) {
      while (true) {
        auto *control = reinterpret_cast<int *>(smem);
        if (!threadIdx.x) *control = claim_shared(s, shared_tasks);
        __syncthreads();
        const int task = *control;
        __syncthreads();
        if (task < 0) break;
        shared_tile(s, task, smem);
        __syncthreads();
      }
    }
  } else {
    const int copies = min(8, static_cast<int>(gridDim.x) - 1);
    if (cta < copies) {
      for (int tile = cta; tile < p.tiles; tile += copies) {
        transfer(p, tile, 0);
        if (!threadIdx.x) fused_moe::publish(p.ready + tile, 1);
      }
    }
    // FC1 consumes routed work first; dH reserves eight early shared workers.
    const bool prefer_shared = cta >= copies && cta < copies + TRAIN_SHARED_WORKERS;
    int pending = -1, exhausted = 0, shared_exhausted = shared_tasks == 0;
    while (true) {
      int kind = 0, task = -1, finished = 0;
      if (!threadIdx.x) {
        if (prefer_shared) {
          task = shared_exhausted ? -1 : claim_shared(s, shared_tasks);
          if (task < 0) shared_exhausted = 1;
          else kind = 1;
        }
        if (!kind) {
          if (pending < 0 && !exhausted) {
            pending = atomicAdd(p.ready + p.tiles, 1);
            if (pending >= route_tasks) { pending = -1; exhausted = 1; }
          }
          if (pending >= 0 && shared_ready(p.ready + pending / columns) == 1) {
            task = pending; pending = -1; kind = 2;
          } else {
            task = shared_exhausted ? -1 : claim_shared(s, shared_tasks);
            if (task < 0) shared_exhausted = 1;
            else kind = 1;
          }
        }
        if (!kind && exhausted && shared_exhausted) finished = 1;
      }
      auto *control = reinterpret_cast<int *>(smem);
      if (!threadIdx.x) { control[0] = kind; control[1] = task; control[2] = finished; }
      __syncthreads();
      const int selected = control[0], work = control[1], done = control[2];
      __syncthreads();
      if (done) break;
      if (selected == 1) shared_tile(s, work, smem);
      else if (selected == 2) shared_routed_tile(p, work / columns, work % columns, smem);
      __syncthreads();
    }
  }
  if constexpr (TRAIN_SCATTER_ONLY) fused_moe::release_warp_writes();
}
#else
extern "C" __global__ __launch_bounds__(512, 1) void TRAIN_KERNEL(MegaMoETrainArgs p) {
  extern __shared__ char smem[];
  if constexpr (TRAIN_PULL) {
    pull_then_project(p, smem);
    return;
  }
  constexpr int columns = (TRAIN_N + 255LL) / 256;
  for (int task = blockIdx.x; task < p.tiles * columns; task += gridDim.x) {
    const int tile = task / columns, col = task % columns;
    const auto *x = static_cast<const B *>(p.a) + int64_t(tile) * 256 * TRAIN_K;
    const auto *weight = static_cast<const B *>(p.weight[p.expert[tile]]);
    if constexpr (TRAIN_SCATTER_ONLY) {
      // Adjacent row tiles visit weight columns in opposite order.
      const int column = tile & 1 ? columns - 1 - col : col;
      auto *staging = reinterpret_cast<B *>(smem);
      if constexpr (TRAIN_DIRECT_RETURN) {
        project_full_tile<Traits::CollectiveEpilogue, true>(
            x, weight, nullptr,
            column, smem, &p, tile);
      } else {
        // Adjacent M tiles visit W2's column tiles in opposite orders.
        project_full_tile<ScatterEpilogue>(x, weight, staging, column, smem);
      }
      if constexpr (!TRAIN_DIRECT_RETURN) scatter_shared(p, tile, column, staging);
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
#endif  // NVTE_MOE_BF16_SHARED
#endif  // TRAIN_SITU_POINTWISE

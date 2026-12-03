/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#pragma once

#include "cute/tensor.hpp"
#include "cutlass/arch/memory.h"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/gemm/collective/ppu_mma_aiu_multistage_with_scale.hpp"
#include "cutlass/gemm/kernel/nvte_grouped_gemm_traits.hpp"
#include "mega_moe_grad_args.h"

#if TRAIN_PACKED && TRAIN_SCATTER_ONLY
// E4M3 has no native transposed byte load. Load pairs as 16-bit elements
// and interleave their bytes into the K32 register order consumed by MMA.
namespace cute {
template <>
struct PPU0015_TSM_LD_SWZL_IMPL<cutlass::float_e4m3_t, true> {
  CUTE_DEVICE void operator()(int *v, int ptr, int, int, int mode) {
    int x[4];
    PPU0015_TSM_LD_SWZL_IMPL<cutlass::bfloat16_t, true>()(x, ptr, 64, 128, mode);
    v[0] = __byte_perm(x[0], x[2], 0x6420);
    v[1] = __byte_perm(x[1], x[3], 0x6420);
    v[2] = __byte_perm(x[0], x[2], 0x7531);
    v[3] = __byte_perm(x[1], x[3], 0x7531);
  }
};
}  // namespace cute
#endif

/*
 * Blockwise mainloop adapted from t-head/DeepGEMM-for-sail (MIT License).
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
#if TRAIN_FP8_ACTIVATION_GRAD || NVTE_MOE_FP8_WGRAD_PANELS
namespace transformer_engine::rtc::fp8 {
__device__ __forceinline__ unsigned halves(uint16_t x) {
  unsigned h;
  asm("ppu.cvt.rtte.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(x));
  return h;
}
__device__ __forceinline__ float f16(uint16_t x) {
  cutlass::half_t h;
  __builtin_memcpy(&h, &x, 2);
  return static_cast<float>(h);
}
__device__ __forceinline__ unsigned maxcode(unsigned x) {
  x &= 0x7f7f7f7fu;
  return max(max(x & 255u, (x >> 8) & 255u), max((x >> 16) & 255u, x >> 24));
}
}  // namespace transformer_engine::rtc::fp8
#endif

namespace transformer_engine::rtc::fp8 {
using namespace cute;
#if NVTE_MOE_FP8_DW || NVTE_MOE_FP8_LINEAR
// Each lane holds pairs at (r,c), (r+8,c), (r,c+8), (r+8,c+8).
// Transpose four lanes' pairs into four aligned 16-byte stores without
// borrowing the live operand pipeline as a shared-memory staging buffer.
template <int N, bool Streaming, class Acc, class Coord, class Pair>
__device__ __forceinline__ void store_bf16_pairs(const Acc &acc, const Coord &positions,
                                                  cutlass::bfloat16_t *dst, int rows, Pair pair) {
  static_assert(N % 8 == 0);
  const int lane = threadIdx.x % 4;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(acc); i += 8) {
    unsigned words[4];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      words[j] = pair(i + 2 * j);
    }
    CUTLASS_PRAGMA_UNROLL
    for (int shift = 1; shift < 4; shift *= 2) {
      const unsigned mask = 0u - static_cast<unsigned>((lane & shift) != 0);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j) {
        if (j & shift) continue;
        const unsigned src = (words[j] & mask) | (words[j + shift] & ~mask);
        __syncwarp();
        const unsigned peer = __shfl_xor_sync(0xffffffffu, src, shift, 32);
        words[j] = (peer & mask) | (words[j] & ~mask);
        words[j + shift] = (peer & ~mask) | (words[j + shift] & mask);
      }
    }
    const auto xy = positions(i);
    const int r = get<0>(xy) + (lane & 1) * 8;
    const int c = get<1>(xy) - 2 * lane + (lane & 2) * 4;
    if (r >= rows) continue;
    uint4 value;
    __builtin_memcpy(&value, words, sizeof(value));
    auto *target = reinterpret_cast<uint4 *>(dst + int64_t(r) * N + c);
    if constexpr (Streaming) {
      __stcs(target, value);
    } else {
      *target = value;
    }
  }
}

template <int N, class Acc, class Coord>
__device__ __forceinline__ void store_vector_tile(const Acc &acc, const Coord &positions,
                                                  cutlass::bfloat16_t *dst, int rows) {
  using B = cutlass::bfloat16_t;
  store_bf16_pairs<N, false>(acc, positions, dst, rows, [&](int i) {
    cutlass::Array<float, 2> values{{acc(i), acc(i + 1)}};
    auto pair = cutlass::NumericArrayConverter<B, float, 2>{}(values);
    unsigned bits;
    __builtin_memcpy(&bits, pair.data(), sizeof(bits));
    return bits;
  });
}
#endif

#if NVTE_MOE_FP8_DW
#ifndef NVTE_MOE_FP8_DW_PREFETCH
#define NVTE_MOE_FP8_DW_PREFETCH 0
#endif
#ifndef NVTE_MOE_FP8_DW_K384
#define NVTE_MOE_FP8_DW_K384 0
#endif
#ifndef NVTE_MOE_FP8_FIXED_K
#define NVTE_MOE_FP8_FIXED_K 0
#endif
#ifndef NVTE_MOE_FP8_SKIP_PANELS
#define NVTE_MOE_FP8_SKIP_PANELS 0
#endif
#ifndef NVTE_MOE_FP8_DW_STAGE3
#define NVTE_MOE_FP8_DW_STAGE3 0
#endif
#if NVTE_MOE_FP8_FIXED_K
#define NVTE_MOE_FP8_DW_M (128 / NVTE_MOE_FP8_FIXED_K)
#define NVTE_MOE_FP8_DW_N 128
#define NVTE_MOE_FP8_DW_STAGES 3
#define NVTE_MOE_FP8_DW_THREADS 128
#elif NVTE_MOE_FP8_DW_STRIP || defined(NVTE_MOE_FP8_DW_COMPACT_TILE)
#define NVTE_MOE_FP8_DW_M 128
#define NVTE_MOE_FP8_DW_N 128
#define NVTE_MOE_FP8_DW_STAGES (NVTE_MOE_FP8_DW_STRIP && !NVTE_MOE_FP8_DW_VECTOR_STORE && !NVTE_MOE_FP8_DW_STAGE3 ? 2 : 3)
#define NVTE_MOE_FP8_DW_THREADS 256
#else
#define NVTE_MOE_FP8_DW_THREADS 512
#endif
#ifndef NVTE_MOE_FP8_DW_M
#define NVTE_MOE_FP8_DW_M 192
#endif
#ifndef NVTE_MOE_FP8_DW_N
#define NVTE_MOE_FP8_DW_N 256
#endif
#ifndef NVTE_MOE_FP8_DW_STAGES
#define NVTE_MOE_FP8_DW_STAGES 4
#endif
constexpr int BM = NVTE_MOE_FP8_DW_M, BN = NVTE_MOE_FP8_DW_N;
constexpr int Stages = NVTE_MOE_FP8_DW_STAGES;
constexpr int SharedBytes = (BM + BN) * 128 * Stages + 4096;
// AIU scale copies also support the three feature-scale groups of M192.
using Tile = Shape<Int<BM>, Int<BN>, Int<128>>;
using ScaleShape = Shape<Int<64>, Int<128>, Int<128>>;
using ScaleConfig =
    decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<ScaleShape, false, true>(
        ScaleShape{}));
using SFA = decltype(ScaleConfig::deduce_layoutSFA());
using SFB = decltype(ScaleConfig::deduce_layoutSFB());
using RegularMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::PPU0015, cutlass::arch::OpClassTensorOp, cutlass::float_e4m3_t,
    tuple<cutlass::layout::RowMajor, SFA>, 1, cutlass::float_e4m3_t,
    tuple<cutlass::layout::ColumnMajor, SFB>, 1, float, Tile,
    Shape<Int<NVTE_MOE_FP8_FIXED_K ? BM / 2 : BM / 4>, Int<BN / (NVTE_MOE_FP8_DW_THREADS <= 256 ? 2 : 4)>, Int<128>>, Int<Stages>,
    cutlass::gemm::KernelAiuMultistageWithBlockWiseScale>::CollectiveOp;
#if NVTE_MOE_FP8_DW_PREFETCH
// The AIU mainloop issues Stages - 1 additional B copies while draining.
// Each retired BN x 128 FP8 slot fits 64 x BN BF16 gradient values.
template <class Copy>
struct GradientPrefetch : Copy {
  using B = cutlass::bfloat16_t;
  const B *gradient;
  B *cache;
  int remaining, first, row, col;

  template <class Source, class Destination>
  friend __device__ __forceinline__ void copy(GradientPrefetch &op, Source &&src, Destination &&dst) {
    const int step = -op.remaining--;
    if (step < 0) {
      cute::copy(static_cast<Copy &>(op), src, dst);
      return;
    }
    static_assert(BM % 64 == 0 && BN % 64 == 0 && BM / 64 < Stages);
    if (!op.gradient || step >= BM / 64) return;
    using Load = PPU0015_AIU_LOAD<Int<64 * 64 * 16>, B, false, 64, 64,
                                 NVTE_MOE_FP8_DW_DIRECT != 0>;
    AiuDesc desc;
    desc.init(reinterpret_cast<const uint8_t *>(op.gradient), NVTE_MOE_WEIGHT_ROWS,
              NVTE_MOE_COMMON_N, NVTE_MOE_COMMON_N);
    auto *stage = op.cache + (op.first + step) % Stages * 64 * BN;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < BN / 64; ++i) {
      Load::copy(stage + i * 4096, op.gradient, desc, op.col + i * 64, op.row + step * 64);
    }
  }
};

// Preserve the builder's MMA, layouts and scale copies. Only B's copy changes.
template <class>
struct PrefetchMainloop;
template <class Arch, class Policy, class Shape, class A, class SA, class B, class SB, class Mma,
          class CA, class LA, class TA, class FA, class CB, class LB, class TB, class FB>
struct PrefetchMainloop<cutlass::gemm::collective::CollectiveMma<
    Arch, Policy, Shape, A, SA, B, SB, Mma, CA, LA, TA, FA, CB, LB, TB, FB>> {
  using Copies = tuple<GradientPrefetch<cute::tuple_element_t<0, CB>>, cute::tuple_element_t<1, CB>>;
  using Type = cutlass::gemm::collective::CollectiveMma<
      Arch, Policy, Shape, A, SA, B, SB, Mma, CA, LA, TA, FA, Copies, LB, TB, FB>;
};
using Mainloop = typename PrefetchMainloop<RegularMainloop>::Type;
#else
using Mainloop = RegularMainloop;
#endif
static_assert(size(typename Mainloop::TiledMma{}) == NVTE_MOE_FP8_DW_THREADS);
static_assert(sizeof(typename Mainloop::SharedStorage) <= SharedBytes);

template <bool FloatOutput, bool FullRows, bool Add, class Acc, class Coord>
__device__ __forceinline__ void store_dw_tile(const Acc &acc, const Coord &positions,
                                              void *destination, int mi, int ni) {
  constexpr int M = NVTE_MOE_WEIGHT_ROWS, N = NVTE_MOE_COMMON_N;
  using D = conditional_t<FloatOutput, float, cutlass::bfloat16_t>;
  auto *output = static_cast<D *>(destination);
  CUTLASS_PRAGMA_UNROLL
  for (int wm = 0; wm < size<1>(positions); ++wm) {
    CUTLASS_PRAGMA_UNROLL
    for (int mm = 0; mm < size<0, 1>(positions); ++mm) {
      const int row = mi * BM + get<0>(positions(make_coord(_0{}, mm, _0{}), wm, _0{}));
      if constexpr (!FullRows) {
        if (row >= M) continue;
      }
      CUTLASS_PRAGMA_UNROLL
      for (int wn = 0; wn < size<2>(positions); ++wn) {
        CUTLASS_PRAGMA_UNROLL
        for (int mn = 0; mn < size<0, 2>(positions); ++mn) {
          const int col = ni * BN + get<1>(positions(make_coord(_0{}, mm, mn), wm, wn));
          if constexpr (N % BN != 0) {
            if (col >= N) continue;
          }
          const auto *value = raw_pointer_cast(acc(make_coord(_, mm, mn), wm, wn).data());
          D *dst = output + int64_t(row) * N + col;
          cutlass::Array<float, 2> pair{{value[0], value[1]}};
          if constexpr (Add) {
            pair[0] += static_cast<float>(dst[0]);
            pair[1] += static_cast<float>(dst[1]);
          }
          if constexpr (FloatOutput) {
            // N is a multiple of 128. Every in-bounds pair is 8-byte aligned.
            *reinterpret_cast<float2 *>(dst) = make_float2(pair[0], pair[1]);
          } else {
            auto converted = cutlass::NumericArrayConverter<D, float, 2>{}(pair);
            uint32_t packed;
            __builtin_memcpy(&packed, converted.data(), sizeof(packed));
            *reinterpret_cast<uint32_t *>(dst) = packed;
          }
        }
      }
    }
  }
}

template <class Acc, class Coord>
__device__ __forceinline__ void accumulate_dw(const Acc &acc, const Coord &positions,
                                             void *destination, int mi, int ni, char *storage) {
  constexpr int M = NVTE_MOE_WEIGHT_ROWS, N = NVTE_MOE_COMMON_N, stride = BN + 8;
  static_assert(BM * stride * sizeof(float) <= SharedBytes);
  auto *staging = reinterpret_cast<float *>(storage);
  CUTLASS_PRAGMA_UNROLL
  for (int wm = 0; wm < size<1>(positions); ++wm) {
    CUTLASS_PRAGMA_UNROLL
    for (int mm = 0; mm < size<0, 1>(positions); ++mm) {
      CUTLASS_PRAGMA_UNROLL
      for (int wn = 0; wn < size<2>(positions); ++wn) {
        CUTLASS_PRAGMA_UNROLL
        for (int mn = 0; mn < size<0, 2>(positions); ++mn) {
          const auto coordinate = positions(make_coord(_0{}, mm, mn), wm, wn);
          const auto *value = raw_pointer_cast(acc(make_coord(_, mm, mn), wm, wn).data());
          auto *target = staging + get<0>(coordinate) * stride + get<1>(coordinate);
          *reinterpret_cast<float2 *>(target) = make_float2(value[0], value[1]);
        }
      }
    }
  }
  __syncthreads();
  using B = cutlass::bfloat16_t;
  for (int first = threadIdx.x * 8; first < BM * BN; first += blockDim.x * 8) {
    const int row = first / BN, column = first % BN;
    if (mi * BM + row >= M || ni * BN + column >= N) continue;
    cutlass::Array<float, 8> values;
    __builtin_memcpy(values.data(), staging + row * stride + column, sizeof(values));
    auto *target = static_cast<B *>(destination) + int64_t(mi * BM + row) * N + ni * BN + column;
    const uint4 packed = *reinterpret_cast<const uint4 *>(target);
    cutlass::Array<B, 8> previous;
    __builtin_memcpy(previous.data(), &packed, sizeof(packed));
    const auto old = cutlass::NumericArrayConverter<float, B, 8>{}(previous);
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 8; ++j) values[j] += old[j];
    const auto converted = cutlass::NumericArrayConverter<B, float, 8>{}(values);
    uint4 output;
    __builtin_memcpy(&output, converted.data(), sizeof(output));
    *reinterpret_cast<uint4 *>(target) = output;
  }
}

template <bool Swizzled = false, class Acc, class Coord>
__device__ __forceinline__ void store_accumulated_tile(const Acc &acc, const Coord &positions,
                                                       cutlass::bfloat16_t *gradient, int mi, int ni,
                                                       const cutlass::bfloat16_t *previous,
                                                       int first = -1) {
  using B = cutlass::bfloat16_t;
  constexpr int N = NVTE_MOE_COMMON_N;
  auto *dst = gradient + int64_t(mi * BM) * N + ni * BN;
  auto add_pair = [&](int i) {
    const auto xy = positions(i);
    const int r = get<0>(xy), c = get<1>(xy);
    const int stage = first < 0 ? r / 64 : (first + r / 64) % Stages;
    const int tile = stage * (BN / 64) + c / 64;
    const int col = (c % 64) ^ (Swizzled ? (r % 8) * 8 : 0);
    const auto *src = previous + tile * 4096 + (r % 64) * 64 + col;
    // The accumulator owns adjacent BF16 pairs. Both the aligned gradient
    // and the swizzled 64-column panel keep the pair on a 32-bit boundary.
    const auto packed = *reinterpret_cast<const uint32_t *>(src);
    cutlass::Array<B, 2> prior;
    __builtin_memcpy(prior.data(), &packed, sizeof(packed));
    cutlass::Array<float, 2> sum{{acc(i) + static_cast<float>(prior[0]),
                                  acc(i + 1) + static_cast<float>(prior[1])}};
    const auto value = cutlass::NumericArrayConverter<B, float, 2>{}(sum);
    unsigned bits;
    __builtin_memcpy(&bits, value.data(), sizeof(bits));
    return bits;
  };
  // Coalesce aligned 2K/4K/8K rows before streaming them to the gradient.
  // For narrower projections the register exchange can cost more than it saves.
  constexpr int M = NVTE_MOE_WEIGHT_ROWS;
  constexpr bool vector_store =
      (N == 2048 && (M == 1024 || M == 1536 || M == 8192)) ||
      (M == 2048 && (N == 512 || N == 4096)) ||
      (M == 4096 && (N == 1024 || N == 8192));
  if constexpr (vector_store) {
    store_bf16_pairs<N, true>(acc, positions, dst, BM, add_pair);
  } else {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(acc); i += 2) {
      const auto xy = positions(i);
      auto *out = reinterpret_cast<unsigned *>(dst + int64_t(get<0>(xy)) * N + get<1>(xy));
#if NVTE_MOE_FP8_DW_DIRECT
      __stcs(out, add_pair(i));
#else
      *out = add_pair(i);
#endif
    }
  }
}

// Load the existing BF16 gradient in warp-sized AIU tiles. The F32 accumulator
// stays in registers through the final add and conversion.
template <class Acc, class Coord>
__device__ __forceinline__ void accumulate_dw_aiu(const Acc &acc, const Coord &positions,
                                                     void *destination, int mi, int ni,
                                                     char *storage) {
  constexpr int M = NVTE_MOE_WEIGHT_ROWS, N = NVTE_MOE_COMMON_N;
  static_assert(BM % 64 == 0 && BN % 64 == 0 && BM * BN * sizeof(cutlass::bfloat16_t) <= SharedBytes);
  using B = cutlass::bfloat16_t;
  using Load = PPU0015_AIU_LOAD<Int<64 * 64 * 16>, B, false, 64, 64, false>;
  auto *gradient = static_cast<B *>(destination);
  auto *previous = reinterpret_cast<B *>(storage);
  AiuDesc desc;
  desc.init(reinterpret_cast<const uint8_t *>(gradient), M, N, N);
  const int warp = threadIdx.x / 32;
  if (warp < (BM / 64) * (BN / 64))
    Load::copy(previous + warp * 4096, gradient, desc, ni * BN + (warp % (BN / 64)) * 64,
               mi * BM + (warp / (BN / 64)) * 64);
  cp_async_fence();
  cp_async_wait<0>();
  __syncthreads();
  store_accumulated_tile(acc, positions, gradient, mi, ni, previous);
}

#if NVTE_MOE_FP8_DW_STRIP
// The strip mainloop retains both operand buffers. Write adjacent pairs
// from registers. Only the explicit BF16 policy rounds before the FP32 store.
template <int N, class Acc, class Coord>
__device__ __forceinline__ void store_vector_tile(const Acc &acc, const Coord &positions,
                                                  float *dst, int) {
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(acc); i += 2) {
    const auto xy = positions(i);
    auto *target = dst + int64_t(get<0>(xy)) * N + get<1>(xy);
#if NVTE_MOE_FP8_ROUND_BF16
    cutlass::Array<float, 2> pair{{acc(i), acc(i + 1)}};
    auto rounded = cutlass::NumericArrayConverter<cutlass::bfloat16_t, float, 2>{}(pair);
    unsigned bits;
    __builtin_memcpy(&bits, rounded.data(), sizeof(bits));
    *reinterpret_cast<uint2 *>(target) = make_uint2(bits << 16, bits & 0xffff0000u);
#else
    *reinterpret_cast<float2 *>(target) = make_float2(acc(i), acc(i + 1));
#endif
  }
}

// Share A across adjacent columns and rotate B through the next stages.
// Accumulation additionally prefetches two tiles of the previous gradient.
template <bool HalfTail, int UnrolledPanels = 0, class Acc, class Coord, class D>
__device__ __forceinline__ void wgrad_strip(
    Mainloop &loop, const typename Mainloop::Params &params, Acc &acc, const Coord &positions,
    D *gradient, int mi, int ni, int k, int live_k, char *storage) {
  constexpr int M = NVTE_MOE_WEIGHT_ROWS, N = NVTE_MOE_COMMON_N;
  constexpr int width = NVTE_MOE_FP8_DW_STRIP;
  constexpr int fixed = NVTE_MOE_FP8_FIXED_K;
  constexpr bool retain_a = fixed != 0;
  constexpr bool accumulate = !retain_a && !NVTE_MOE_FP8_DW_VECTOR_STORE;
  constexpr int b_loader = retain_a ? 0 : accumulate ? 5 : 1;
  // With one or two panels, keep the original two stages and both
  // gradient tiles. A longer reduction can prefetch the prior gradient
  // on its third panel, after the previous column has consumed the tile.
  constexpr bool reuse_a = accumulate && Stages == 3 && UnrolledPanels == 3;
  constexpr int depth = accumulate && UnrolledPanels && !reuse_a ? 2 : Stages;
  constexpr bool single = accumulate && depth == 3;
  constexpr int buffers = single ? 1 : 2;
  static_assert(BM == (fixed == 2 ? 64 : 128) && BN == 128);
  static_assert(M % BM == 0 && N % (BN * width) == 0);
  using Q = cutlass::float_e4m3_t;
  using B = cutlass::bfloat16_t;
  using Load = PPU0015_AIU_LOAD<Int<64 * 64 * 16>, B, false, 64, 64, accumulate>;
  typename Mainloop::TiledMma mma;
  auto inputs = loop.load_init(make_shape(M, N, k, 1),
                               make_coord(mi, ni, _, 0), params);
  static_assert(cosize_v<typename Mainloop::SmemLayoutA> == BM * 128 * Stages);
  static_assert(cosize_v<typename Mainloop::SmemLayoutB> == BN * 128 * Stages);
  auto *data = reinterpret_cast<Q *>(storage);
  auto sA = make_tensor(make_smem_ptr(data), typename Mainloop::SmemLayoutA{});
  constexpr int retained = retain_a ? fixed : depth;
  auto sB = make_tensor(make_smem_ptr(data + BM * 128 * retained), typename Mainloop::SmemLayoutB{});
  auto *prior = reinterpret_cast<B *>(data + (BM * retained + BN * depth) * 128);

  const int tid = threadIdx.x, warp = tid / 32;
  auto &copy_a = loop.gmem_tiled_copy_A;
  auto &copy_b = loop.gmem_tiled_copy_B;
  auto ga = copy_a.get_slice(tid).partition_S(get<0>(inputs));
  auto da = copy_a.get_slice(tid).partition_D(sA);
  auto db = copy_b.get_slice(tid).partition_D(sB);
  auto b = make_tensor(make_gmem_ptr(params.ptr_B), make_shape(N, k), take<0, 2>(params.dB));
  auto transfer = [&](int stage, int column, int index) {
    if (column < width && (warp == 0 || warp == b_loader)) {
      auto tile = local_tile(make_mix_tensor_like(b), Tile{}, make_coord(mi, ni + column, _),
                             Step<Underscore, _1, _1>{});
      auto gb = copy_b.get_slice(tid).partition_S(tile);
      if (warp == 0 && ((!retain_a && !reuse_a && !HalfTail) || !column))
        copy(copy_a, ga(_, _, _, index), da(_, _, _, retain_a ? index : stage));
      if (warp == b_loader)
        copy(copy_b, gb(_, _, _, index), db(_, _, _, stage));
    }
    if constexpr (accumulate) {
      if (column < width && index == (single ? 2 : 0) && warp >= 1 && warp <= 4) {
        AiuDesc desc;
        desc.init(reinterpret_cast<const uint8_t *>(gradient), M, N, N);
        const int tile = warp - 1;
        Load::copy(prior + (column % buffers) * BM * BN + tile * 4096, gradient, desc,
                   (ni + column) * BN + (tile % 2) * 64, mi * BM + (tile / 2) * 64);
      }
    }
    cp_async_fence();
  };

  auto ra = mma.get_thread_slice(tid).partition_fragment_A(sA(_, _, _0{}));
  auto rb = mma.get_thread_slice(tid).partition_fragment_B(sB(_, _, _0{}));
  auto load_a = make_tiled_copy_A(typename Mainloop::SmemCopyAtomA{}, mma);
  auto load_b = make_tiled_copy_B(typename Mainloop::SmemCopyAtomB{}, mma);
  auto ta = load_a.get_thread_slice(warp * 32);
  auto tb = load_b.get_thread_slice(warp * 32);
  auto sa = ta.partition_S(make_mix_tensor_like(sA));
  auto sb = tb.partition_S(make_mix_tensor_like(sB));
  auto va = ta.retile_D(ra);
  auto vb = tb.retile_D(rb);
  constexpr int fragments = decltype(size<2>(va))::value;
  constexpr int atoms = decltype(size<2>(ra))::value / fragments;
  const int panels = UnrolledPanels ? UnrolledPanels
                     : retain_a ? fixed : HalfTail ? 2 : (live_k + 127) / 128;
  const auto *scale_a = params.ptr_scale_A + mi * (BM / 64);
  const auto *scale_b = params.ptr_scale_B + ni * (k / 128);
  auto partial = make_fragment_like(acc);
  int next = 0, next_column = 0;
  CUTLASS_PRAGMA_UNROLL
  for (int stage = 0; stage < depth - 1; ++stage) {
    transfer(stage, next_column, next);
    if (++next == panels) {
      next = 0;
      ++next_column;
    }
  }
  int read = 0, write = depth - 1;
  CUTLASS_PRAGMA_NO_UNROLL
  for (int column = 0; column < width; ++column) {
    clear(acc);
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < panels; ++index) {
      clear(partial);
      const float weight = scale_b[column * (k / 128) + index];
      const float lo = scale_a[index * (M / 64)] * weight;
      const float hi = BM == 64 ? lo : scale_a[index * (M / 64) + 1] * weight;
      cp_async_wait<depth - 2>();
      __syncthreads();
      transfer(write, next_column, next);
      if (++next == panels) {
        next = 0;
        ++next_column;
      }
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < fragments; ++i) {
        if constexpr (HalfTail || reuse_a || fixed == 2 || NVTE_MOE_FP8_DW_K384) {
          // The final 64 zero rows have the same K128 scale as the live half.
          static_assert(fragments % 2 == 0);
          if (i >= fragments / 2 && index * 128 + 64 >= live_k) continue;
        }
        copy(load_a, sa(_, _, i, retain_a ? index : read), va(_, _, i));
        copy(load_b, sb(_, _, i, read), vb(_, _, i));
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < atoms; ++j)
          gemm(mma, partial, ra(_, _, i * atoms + j), rb(_, _, i * atoms + j), partial);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(acc); ++i)
        acc(i) = fmaf(partial(i), get<0>(positions(i)) < 64 ? lo : hi, acc(i));
      write = read;
      read = (read + 1) % depth;
    }
#if NVTE_MOE_FP8_FIXED_K || NVTE_MOE_FP8_DW_VECTOR_STORE
    auto *dst = gradient + int64_t(mi * BM) * N + (ni + column) * BN;
#if !NVTE_MOE_FP8_ROUND_BF16 && NVTE_MOE_FP8_DW_VECTOR_STORE
    if constexpr ((N == 8192 && M == 4096) || (N == 2048 && M == 8192)) {
      // Adjacent lanes hold the two halves of an aligned float4 for each
      // of two rows. Exchange one pair and let each lane store one row.
      const int odd = threadIdx.x & 1;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(acc); i += 4) {
        const auto a = positions(i), b = positions(i + 2);
        const float u = odd ? acc(i) : acc(i + 2);
        const float v = odd ? acc(i + 1) : acc(i + 3);
        const float x = __shfl_xor_sync(0xffffffffu, u, 1);
        const float y = __shfl_xor_sync(0xffffffffu, v, 1);
        const int row = odd ? get<0>(b) : get<0>(a);
        const int col = (odd ? get<1>(b) : get<1>(a)) - 2 * odd;
        *reinterpret_cast<float4 *>(dst + int64_t(row) * N + col) =
            odd ? make_float4(x, y, acc(i + 2), acc(i + 3)) : make_float4(acc(i), acc(i + 1), x, y);
      }
    } else
#endif
    {
      store_vector_tile<N>(acc, positions, dst, M - mi * BM);
    }
#else
    store_accumulated_tile<true>(acc, positions, gradient, mi, ni + column,
                                 prior + (column % buffers) * BM * BN, 0);
#endif
  }
  cp_async_wait<0>();
  __syncthreads();
}
#endif

template <bool FloatOutput, bool Add, class Acc, class Coord>
__device__ __forceinline__ void store_dw(const Acc &acc, const Coord &positions, void *output,
                                         int mi, int ni, char *storage, int live_k) {
  constexpr int M = NVTE_MOE_WEIGHT_ROWS;
  if constexpr (!FloatOutput && Add) {
    constexpr int N = NVTE_MOE_COMMON_N;
    // Full tiles can load the previous BF16 gradient into retired MMA storage.
    // Leave partial output tiles on the vector path.
    if (live_k > 128 && live_k <= 4096 && (mi + 1) * BM <= M && (ni + 1) * BN <= N) {
      accumulate_dw_aiu(acc, positions, output, mi, ni, storage);
      return;
    }
    accumulate_dw(acc, positions, output, mi, ni, storage);
  } else if constexpr (M % BM == 0) {
    store_dw_tile<FloatOutput, true, Add>(acc, positions, output, mi, ni);
  } else {
    if (mi * BM + BM <= M)
      store_dw_tile<FloatOutput, true, Add>(acc, positions, output, mi, ni);
    else
      store_dw_tile<FloatOutput, false, Add>(acc, positions, output, mi, ni);
  }
}

#if NVTE_MOE_FP8_ACCUMULATE_F32 || (NVTE_GG_OUT_FP32 && NVTE_MOE_FP8_DW_VECTOR_STORE)
// Collect neighboring accumulator pairs in shared memory. Issue independent
// vector reads before the stores to hide latency on both output paths.
template <class Acc, class Coord>
__device__ __forceinline__ void write_fp32(const Acc &acc, const Coord &positions,
                                           float *output, int mi, int ni, char *storage) {
  constexpr int M = NVTE_MOE_WEIGHT_ROWS, N = NVTE_MOE_COMMON_N;
  constexpr int stride = BN + 16, threads = NVTE_MOE_FP8_DW_THREADS;
  // The 2048 x 3072 FC1 projection can keep BF16 pairs packed through shared
  // memory. Expand them to FP32 only at the final main_grad store.
#if NVTE_MOE_FP8_ROUND_BF16
  constexpr bool packed = M == 2048 && N == 3072;
#else
  constexpr bool packed = false;
#endif
  using Vector = conditional_t<packed, uint2, float4>;
  // The final partial M tile also consists of whole 64-row groups.
  constexpr int rows_per_step = threads * 4 / BN, batch = 64 / rows_per_step;
  static_assert(BM * stride / 4 * sizeof(Vector) <= SharedBytes);
  static_assert(BM % (batch * rows_per_step) == 0 &&
                M % (batch * rows_per_step) == 0 && N % BN == 0);
  using Element = conditional_t<packed, cutlass::bfloat16_t, float>;
  auto *stage = reinterpret_cast<Element *>(storage);
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(acc); i += 2) {
    const auto xy = positions(i);
    auto *dst = stage + get<0>(xy) * stride + get<1>(xy);
#if NVTE_MOE_FP8_ROUND_BF16
    // Match the BF16 gradient returned to autograd before its FP32 main_grad copy.
    cutlass::Array<float, 2> pair{{acc(i), acc(i + 1)}};
    auto rounded = cutlass::NumericArrayConverter<cutlass::bfloat16_t, float, 2>{}(pair);
    if constexpr (packed)
      __builtin_memcpy(dst, rounded.data(), sizeof(unsigned));
    else
      *reinterpret_cast<float2 *>(dst) = make_float2(float(rounded[0]), float(rounded[1]));
#else
    *reinterpret_cast<float2 *>(dst) = make_float2(acc(i), acc(i + 1));
#endif
  }
  __syncthreads();
  const int col = threadIdx.x * 4 % BN;
  const int valid = min(BM, M - mi * BM);
  auto *base = output + int64_t(mi * BM) * N + ni * BN + col;
  CUTLASS_PRAGMA_NO_UNROLL
  for (int start = 0; start < valid; start += batch * rows_per_step) {
    Vector values[batch];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < batch; ++i) {
      const int row = start + i * rows_per_step + threadIdx.x * 4 / BN;
#if NVTE_MOE_FP8_ACCUMULATE_F32
      values[i] = __ldcg(reinterpret_cast<float4 *>(base + int64_t(row) * N));
#else
      values[i] = *reinterpret_cast<Vector *>(stage + row * stride + col);
#endif
    }
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < batch; ++i) {
      const int row = start + i * rows_per_step + threadIdx.x * 4 / BN;
      auto *dst = reinterpret_cast<float4 *>(base + int64_t(row) * N);
#if NVTE_MOE_FP8_ACCUMULATE_F32
      auto v = *reinterpret_cast<float4 *>(stage + row * stride + col);
      v.x += values[i].x;
      v.y += values[i].y;
      v.z += values[i].z;
      v.w += values[i].w;
      *dst = v;
#else
      if constexpr (packed) {
        const unsigned x = values[i].x, y = values[i].y;
        __stcs(reinterpret_cast<uint4 *>(dst),
               make_uint4(x << 16, x & 0xffff0000u, y << 16, y & 0xffff0000u));
      } else {
        __stcs(reinterpret_cast<Vector *>(dst), values[i]);
      }
#endif
    }
  }
}
#endif

template <bool FloatOutput>
__device__ __forceinline__ void wgrad(const MegaMoEGradArgs &p, char *storage) {
  constexpr int M = NVTE_MOE_WEIGHT_ROWS, N = NVTE_MOE_COMMON_N;
  using D = conditional_t<FloatOutput, float, cutlass::bfloat16_t>;
  using Mma = typename Mainloop::TiledMma;
  Mma mma;
  auto acc = partition_fragment_C(mma, take<0, 2>(Tile{}));
  auto positions = mma.get_thread_slice(threadIdx.x)
                       .partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
  constexpr int columns = (N + BN - 1) / BN;
#if NVTE_MOE_FP8_DW_STRIP
  constexpr int strips = columns / NVTE_MOE_FP8_DW_STRIP;
  constexpr int tiles = M / BM * strips;
#else
  constexpr int tiles = ((M + BM - 1) / BM) * columns;
#endif
#if NVTE_MOE_FP8_DW_DIRECT
  // Short reductions can have fewer tiles per expert than resident CTAs.
  // Map each task directly to its owner and avoid walking unrelated offsets.
  for (int task = blockIdx.x; task < p.groups * tiles; task += gridDim.x) {
    const int expert = task / tiles;
    const int work = task % tiles;
#else
  int64_t work = blockIdx.x;
  for (int expert = 0; expert < p.groups; ++expert) {
#endif
    const int begin = min(max(p.offsets[expert], 0), p.rows);
    const int end = min(max(p.offsets[expert + 1], begin), p.rows);
    const int k = end - begin;
    const int live_k = p.reduction_rows ? min(max(p.reduction_rows[expert], 0), k) : k;
#if NVTE_MOE_FP8_FIXED_K == 1
    if (live_k > 128) continue;
#elif NVTE_MOE_FP8_SKIP_PANELS
    if (live_k <= 128 * NVTE_MOE_FP8_SKIP_PANELS) continue;
#elif NVTE_MOE_FP8_FIXED_K == 2
    if (live_k <= 128 || live_k > 256) continue;
#endif
    if (live_k == 0 && p.accumulate) continue;
#if NVTE_MOE_FP8_DW_DIRECT
    {
#else
    for (; work < tiles; work += gridDim.x) {
#endif
#if NVTE_MOE_FP8_DW_STRIP
      const int mi = work / strips, ni = (work % strips) * NVTE_MOE_FP8_DW_STRIP;
#else
      // Interleave adjacent M tiles to reuse the same B panels and scales.
      constexpr int m_tiles = (M + BM - 1) / BM;
      // In wide projections a whole column of M tiles fits in one wave,
      // letting neighboring CTAs read the same weight-gradient B panel.
      constexpr int band = NVTE_MOE_FP8_DW_DIRECT && (M == 4096 || N == 4096) ? m_tiles : 2;
      const int first_m = static_cast<int>(work / (columns * band)) * band;
      const int in_group = work % (columns * band);
      const int group_m = min(band, m_tiles - first_m);
      const int mi = first_m + in_group % group_m, ni = in_group / group_m;
#endif
      clear(acc);
      if (live_k) {
        const auto shape = make_shape(M, N, k, 1);
        typename Mainloop::Params params{
            static_cast<const cutlass::float_e4m3_t *>(p.a) + int64_t(begin) * M,
            make_stride(int64_t(k), _1{}, int64_t(M) * k),
            static_cast<const cutlass::float_e4m3_t *>(p.b) + int64_t(begin) * N,
            make_stride(int64_t(k), _1{}, int64_t(N) * k),
            4,
            p.scale_a + int64_t(begin / 128) * (M / 64),
            ScaleConfig::tile_atom_to_shape_SFA(shape),
            p.scale_b + int64_t(begin / 128) * (N / 128),
            ScaleConfig::tile_atom_to_shape_SFB(shape)};
        Mainloop mainloop;
#if NVTE_MOE_FP8_DW_STRIP
        auto *dst = static_cast<D *>(p.expert[expert]);
        // The mean K only selects the schedule. Unroll from each expert's
        // live length and keep the physical K stride for data and scales.
        constexpr bool short_strip = NVTE_MOE_FP8_DW_K384 && NVTE_MOE_FP8_DW_STRIP == 4;
        if ((short_strip || NVTE_MOE_FP8_DW_STAGE3) && live_k <= 128) {
          wgrad_strip<false, 1>(mainloop, params, acc, positions, dst, mi, ni, k, live_k, storage);
        } else if (NVTE_MOE_FP8_DW_STAGE3 && live_k <= 256) {
          wgrad_strip<true, 2>(mainloop, params, acc, positions, dst, mi, ni, k, live_k, storage);
        } else if (short_strip && live_k <= 256) {
          wgrad_strip<false, 2>(mainloop, params, acc, positions, dst, mi, ni, k, live_k, storage);
        } else if ((NVTE_MOE_FP8_DW_K384 || NVTE_MOE_FP8_DW_STAGE3) &&
                   live_k > 256 && live_k <= 384) {
          wgrad_strip<false, 3>(mainloop, params, acc, positions, dst, mi, ni, k, live_k, storage);
        } else if (!NVTE_MOE_FP8_DW_VECTOR_STORE && !NVTE_MOE_FP8_FIXED_K &&
                   live_k > 128 && live_k <= 192) {
          wgrad_strip<true>(mainloop, params, acc, positions, dst, mi, ni, k, live_k, storage);
        } else {
          wgrad_strip<false>(mainloop, params, acc, positions, dst, mi, ni, k, live_k, storage);
        }
        continue;
#else
        auto inputs = mainloop.load_init(shape, make_coord(mi, ni, _, 0), params);
        auto ga = get<0>(inputs);
        auto k_iter = make_coord_iterator(cute::shape<2>(ga));
        int k_count = size<2>(ga);
        // Keep physical CSR/scaling strides while skipping complete zero K tiles.
        // The last 128-row tile retains the original calibration and zero padding.
        k_count = min(k_count, (live_k + 127) / 128);
#if NVTE_MOE_FP8_DW_PREFETCH
        auto &prefetch = mainloop.gmem_tiled_copy_B;
        auto *dst = static_cast<cutlass::bfloat16_t *>(p.expert[expert]);
        const bool complete = k_count >= Stages - 1 && (mi + 1) * BM <= M && (ni + 1) * BN <= N;
        auto *smem = reinterpret_cast<Mainloop::SharedStorage *>(storage);
        prefetch.gradient = complete ? dst : nullptr;
        prefetch.cache = reinterpret_cast<cutlass::bfloat16_t *>(smem->smem_b.data());
        prefetch.remaining = k_count;
        prefetch.first = k_count % Stages;
        prefetch.row = mi * BM;
        prefetch.col = ni * BN;
#endif
        mainloop(params, inputs, acc, k_iter, k_count, static_cast<int>(threadIdx.x), storage);
#if NVTE_MOE_FP8_DW_PREFETCH
        // Only producer warp zero issues the loads. Fall back to a separate
        // fetch if the installed mainloop does not issue all drain copies.
        const bool ready = __syncthreads_and(threadIdx.x || prefetch.remaining == 1 - Stages);
        if (complete && ready) {
          store_accumulated_tile<NVTE_MOE_FP8_DW_DIRECT != 0>(
              acc, positions, dst, mi, ni, prefetch.cache, prefetch.first);
          __syncthreads();
          continue;
        }
#endif
        cp_async_wait<0>();
        __syncthreads();
#endif
      }
#if NVTE_MOE_FP8_FIXED_K || (NVTE_MOE_FP8_DW_VECTOR_STORE && NVTE_MOE_FP8_DW_STRIP)
      auto *dst = static_cast<D *>(p.expert[expert]);
      for (int j = 0; j < NVTE_MOE_FP8_DW_STRIP; ++j)
        store_vector_tile<N>(acc, positions, dst + int64_t(mi * BM) * N + (ni + j) * BN, M - mi * BM);
#else
      auto *output = static_cast<D *>(p.expert[expert]);
#if NVTE_MOE_FP8_ACCUMULATE_F32 || (NVTE_GG_OUT_FP32 && NVTE_MOE_FP8_DW_VECTOR_STORE)
      write_fp32(acc, positions, output, mi, ni, storage);
#elif NVTE_MOE_FP8_DW_VECTOR_STORE
      // Reuse drained operand storage. Skew the rows so that a warp can
      // gather BF16 pairs into contiguous 16-byte stores without shuffles.
      constexpr int stride = BN + 32;
      static_assert(N % BN == 0 && BM * stride * sizeof(D) <= SharedBytes);
      auto index = [&](int row, int col) { return row * stride + col; };
      auto *stage = reinterpret_cast<D *>(storage);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < size(acc); j += 2) {
        auto xy = positions(j);
        cutlass::Array<float, 2> pair{{acc(j), acc(j + 1)}};
        auto converted = cutlass::NumericArrayConverter<D, float, 2>{}(pair);
        uint32_t word;
        __builtin_memcpy(&word, converted.data(), sizeof(word));
        *reinterpret_cast<uint32_t *>(stage + index(get<0>(xy), get<1>(xy))) = word;
      }
      __syncthreads();
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < BM * BN; j += NVTE_MOE_FP8_DW_THREADS * 8) {
        int idx = j + threadIdx.x * 8;
        int r = idx / BN, c = idx % BN;
        if (mi * BM + r < M)
          *reinterpret_cast<uint4 *>(output + int64_t(mi * BM + r) * N + ni * BN + c) =
              *reinterpret_cast<const uint4 *>(stage + index(r, c));
      }
#else
      if constexpr (FloatOutput)
        store_dw<FloatOutput, false>(acc, positions, output, mi, ni, storage, live_k);
      else if (NVTE_MOE_FP8_DW_PREFETCH || p.accumulate)
        store_dw<FloatOutput, true>(acc, positions, output, mi, ni, storage, live_k);
      else
        store_dw<FloatOutput, false>(acc, positions, output, mi, ni, storage, live_k);
#endif
      __syncthreads();
#endif
    }
#if !NVTE_MOE_FP8_DW_DIRECT
    work -= tiles;
#endif
  }
}
#endif  // NVTE_MOE_FP8_DW
}  // namespace transformer_engine::rtc::fp8

#if NVTE_MOE_FP8_DW
extern "C" __global__ __launch_bounds__(NVTE_MOE_FP8_DW_THREADS, 1) void nvte_mega_moe_fp8_wgrad(
    transformer_engine::rtc::MegaMoEGradArgs p) {
  extern __shared__ __align__(128) char smem[];
  transformer_engine::rtc::fp8::wgrad<NVTE_GG_OUT_FP32>(p, smem);
}
#endif

#if NVTE_MOE_FP8_SITU
namespace transformer_engine::rtc::fp8 {
// The default SiTU caps match _gated. Non-default caps stay on its generic path.
__device__ __forceinline__ float situ_tanh(float x) {
  float y;
  asm("ppu.tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
}  // namespace transformer_engine::rtc::fp8
#endif

#if NVTE_MOE_FP8_ACTIVATION_BACKWARD || TRAIN_FP8_ACTIVATION_GRAD
#include "mega_moe_fused_args.h"
namespace transformer_engine::rtc::fp8 {
struct ActivationGradBlock {
  uint32_t gate, up;
  float gate_scale, up_scale;
};
__device__ __forceinline__ ActivationGradBlock quantize_activation_grad_block(
    const MegaMoEActivationGradArgs &p, const cutlass::bfloat16_t *gradient, int row, int block,
    float &product) {
  using B = cutlass::bfloat16_t;
  using Q = cutlass::float_e4m3_t;
  const int lane = threadIdx.x & 31;
  const auto *z = static_cast<const B *>(p.z);
  auto *q = static_cast<Q *>(p.q);
  const float prob = p.prob[row];
  const int column = block * 128 + lane * 4;
  const int64_t zi = int64_t(row) * 2 * p.width + column;
  const auto gate = *reinterpret_cast<const cutlass::AlignedArray<B, 4> *>(z + zi);
  const auto up = *reinterpret_cast<const cutlass::AlignedArray<B, 4> *>(z + zi + p.width);
  const auto grad = *reinterpret_cast<const cutlass::AlignedArray<B, 4> *>(gradient);
  cutlass::Array<float, 4> dg, du;
  float mg = 1.e-4f, mu = 1.e-4f;
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < 4; ++j) {
    const float g = static_cast<float>(gate[j]), u = static_cast<float>(up[j]),
                d = static_cast<float>(grad[j]);
    const float sigmoid = __ppu_rcpf(1.f + __expf(-g));
    const float scaled = d * prob;
#if NVTE_MOE_FP8_SITU
    const float tg = situ_tanh(g * 0.25f), tu = situ_tanh(u * 0.04f);
    const float capped_up = 25.f * tu, gated = (4.f * tg) * sigmoid;
    const float dgate = (1.f - tg * tg) * sigmoid + gated * (1.f - sigmoid);
    dg[j] = static_cast<float>(B(scaled * (dgate * capped_up)));
    du[j] = static_cast<float>(B(scaled * (gated * (1.f - tu * tu))));
    product += d * (gated * capped_up);
#else
    dg[j] = static_cast<float>(B(((scaled * u) * sigmoid) * (1.f + g * (1.f - sigmoid))));
    du[j] = static_cast<float>(B(scaled * (g * sigmoid)));
    product += d * ((g * sigmoid) * u);
#endif
    mg = fmaxf(mg, fabsf(dg[j]));
    mu = fmaxf(mu, fabsf(du[j]));
  }
  mg = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mg)));
  mu = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mu)));
  const float sg = mg * (1.f / 448.f), su = mu * (1.f / 448.f);
  if (!lane) {
    p.scale[int64_t(block) * p.rows + row] = sg;
    p.scale[int64_t(block + p.width / 128) * p.rows + row] = su;
  }
  const float ig = __ppu_rcpf(sg), iu = __ppu_rcpf(su);
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < 4; ++j) {
    dg[j] *= ig;
    du[j] *= iu;
  }
  const auto qg = cutlass::NumericArrayConverter<Q, float, 4>{}(dg);
  const auto qu = cutlass::NumericArrayConverter<Q, float, 4>{}(du);
  uint32_t bg, bu;
  __builtin_memcpy(&bg, qg.data(), sizeof(bg));
  __builtin_memcpy(&bu, qu.data(), sizeof(bu));
  *reinterpret_cast<uint32_t *>(q + zi) = bg;
  *reinterpret_cast<uint32_t *>(q + zi + p.width) = bu;
  return {bg, bu, sg, su};
}
}  // namespace transformer_engine::rtc::fp8
#endif

#if NVTE_MOE_FP8_DISPATCH
#include "mega_moe_fused_args.h"

// One warp fetches a whole token. A negative link marks a non-head row.
// The head writes identical FP8 bytes and scales to every linked expert.
// Padding has link zero and still receives zero bytes and unit scales.
extern "C" __global__ void nvte_mega_moe_fp8_dispatch(
    transformer_engine::rtc::MegaMoEFP8TrainArgs p) {
  constexpr int stride = ((TRAIN_K / 128 + 31) / 32) * 32;
  constexpr int chunks = TRAIN_K / 512;
  const int lane = threadIdx.x % 32;
  const int rows = p.tiles * 128;
  const int start = p.first_tile * 128 + blockIdx.x * 8 + threadIdx.x / 32;
  for (int row = start; row < p.end_tile * 128; row += gridDim.x * 8) {
    const int link = p.links ? p.links[row] : 0;
    if (link < 0) continue;
    const int64_t key = static_cast<const int64_t *>(p.route)[row];
    const int peer = key < 0 ? p.rank : static_cast<int>(key >> 32);
    const unsigned token = key < 0 ? 0 : static_cast<unsigned>(key) / TRAIN_TOPK;
    const auto *base = static_cast<const unsigned char *>(p.peer[peer]);
    const auto *src = base + int64_t(token) * TRAIN_K;
    const auto *scale = reinterpret_cast<const float *>(base + int64_t(p.capacity) * TRAIN_K) +
                        int64_t(token) * stride;
    uint4 payload[chunks];
    uint32_t factors[stride / 32];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < chunks; ++j)
      payload[j] = key < 0          ? make_uint4(0, 0, 0, 0)
                   : peer == p.rank ? __ppu_global_ldcg_bulk_b32x4(src + j * 512)
                                    : __ppu_remote_load_bulk_b32x4(src + j * 512);
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < stride / 32; ++j)
      factors[j] = key < 0          ? 0x3f800000u
                   : peer == p.rank ? __ppu_global_ldcg_bulk_b32(scale + j * 32)
                                    : __ppu_remote_load_bulk_b32(scale + j * 32);
    int target = row;
    for (int step = 0; step < TRAIN_TOPK; ++step) {
      auto *dst = static_cast<unsigned char *>(p.a) + int64_t(target) * TRAIN_K;
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < chunks; ++j)
        __ppu_global_store_bulk_volatile_b32x4(dst + j * 512, payload[j]);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < stride / 32; ++j) {
        const int col = j * 32 + lane;
        if (col < TRAIN_K / 128)
          p.scale_a[int64_t(col) * rows + target] = __uint_as_float(factors[j]);
      }
      if (!link) break;
      const int next = step ? ~p.links[target] : link;
      if (next <= target + 1 || next > rows) break;
      target = next - 1;
    }
  }
}
#endif

#if NVTE_MOE_FP8_LINEAR
#ifndef TRAIN_FP8_PIPE_RETURN
#define TRAIN_FP8_PIPE_RETURN 0
#endif
#include "mega_moe_fused_args.h"
#include "mega_moe_fused_protocol.cuh"

namespace transformer_engine::rtc::fp8 {
using B = cutlass::bfloat16_t;
using Q = cutlass::float_e4m3_t;
#ifndef TRAIN_FP8_M
#define TRAIN_FP8_M 128
#endif
#ifndef TRAIN_FP8_N
#define TRAIN_FP8_N 256
#endif
#ifndef TRAIN_FP8_STAGES
#define TRAIN_FP8_STAGES 4
#endif
constexpr int LM = TRAIN_FP8_M, LN = TRAIN_FP8_N, LK = 128, LStages = TRAIN_FP8_STAGES;
#ifndef TRAIN_FP8_BULK_RETURN
#define TRAIN_FP8_BULK_RETURN (TRAIN_N < 8192 && LN == 256)
#endif
#ifndef TRAIN_FP8_PADDED_RETURN
#define TRAIN_FP8_PADDED_RETURN 0
#endif
#ifndef TRAIN_FP8_ACTIVATION_GRAD
#define TRAIN_FP8_ACTIVATION_GRAD 0
#endif
// A mixed-tile latent FC2 returns one 256-column block per warp. Keep
// the destinations in lanes across MMA and pad each staging row to 576 bytes.
#if TRAIN_FP8_MIXED && TRAIN_SCATTER_ONLY && TRAIN_FP8_PADDED_RETURN && TRAIN_K == 3072 && TRAIN_N == 3584
constexpr bool WarpReturn = true;
#else
constexpr bool WarpReturn = false;
#endif
constexpr int ReturnColumns = LN + (LM == 64 ? 8 : WarpReturn ? 32 :
    (TRAIN_FP8_PADDED_RETURN || TRAIN_FP8_ACTIVATION_GRAD ? 16 : 0));
#ifndef TRAIN_FP8_QUANT_CTAS
#define TRAIN_FP8_QUANT_CTAS 28
#endif
#ifndef TRAIN_FP8_COPY_CTAS
#define TRAIN_FP8_COPY_CTAS 8
#endif
#ifndef TRAIN_FP8_M_GROUP
#define TRAIN_FP8_M_GROUP 1
#endif
constexpr int LinearShared = (LM + LN) * LK * LStages + (LM == 128 ? 4096 : 8192);
using LinearScaleShape = Shape<_1, _128, _128>;
using LinearScale =
    decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<LinearScaleShape, false, true>(
        LinearScaleShape{}));
#if TRAIN_PACKED && TRAIN_SCATTER_ONLY
using WeightLayout = cutlass::layout::RowMajor;
#else
using WeightLayout = cutlass::layout::ColumnMajor;
#endif
template <int Rows>
using ProjectionMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::PPU0015, cutlass::arch::OpClassTensorOp, Q,
    tuple<cutlass::layout::RowMajor, decltype(LinearScale::deduce_layoutSFA())>, 1, Q,
    tuple<WeightLayout, decltype(LinearScale::deduce_layoutSFB())>, 1, float,
    Shape<Int<Rows>, Int<LN>, Int<LK>>, Shape<Int<Rows == 192 ? 48 : 32>, _64, _128>, Int<LStages>,
    cutlass::gemm::KernelAiuMultistageWithBlockWiseScale>::CollectiveOp;


// The BF16 symmetric input prefix has enough space for the FP8 payload, padded
// per-row scales and one ready flag per128 source rows. Return slots keep their
// existing BF16 offsets, so combine and the symmetric-memory lifetime stay shared.
constexpr int ScaleStride = ((TRAIN_K / 128 + 31) / 32) * 32;
__device__ __forceinline__ float *source_scales(const MegaMoEFP8TrainArgs &p, int peer) {
  return reinterpret_cast<float *>(static_cast<char *>(p.peer[peer]) +
                                   int64_t(p.capacity) * TRAIN_K);
}
__device__ __forceinline__ int *source_ready(const MegaMoEFP8TrainArgs &p, int peer) {
  return reinterpret_cast<int *>(source_scales(p, peer) + int64_t(p.capacity) * ScaleStride);
}

__device__ __forceinline__ void quantize_source(const MegaMoEFP8TrainArgs &p, int tile,
                                                char *storage) {
  const int lane = threadIdx.x & 31;
  const auto *source = static_cast<const B *>(p.source);
  auto *output = static_cast<Q *>(p.peer[p.rank]);
  float *scales = source_scales(p, p.rank);
  for (int r = threadIdx.x / 32; r < 128; r += 16) {
    const int row = tile * 128 + r;
    if (row >= p.capacity) continue;
    CUTLASS_PRAGMA_UNROLL
    for (int block = 0; block < TRAIN_K / 128; ++block) {
      cutlass::Array<float, 4> values;
      float maximum = 1.0e-4f;
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j) {
        const int column = block * 128 + lane * 4 + j;
        values[j] = row < p.source_rows ? static_cast<float>(source[int64_t(row) * TRAIN_K + column]) : 0.f;
        maximum = fmaxf(maximum, fabsf(values[j]));
      }
      // Positive IEEE float bit patterns have the same ordering as unsigned
      // integers. Use the SDK's native warp maximum rather than shuffled code.
      maximum = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(maximum)));
      const float scale = maximum * (1.f / 448.f);
      // Magnitudes are clamped above zero. Normalize the four values with
      // one native reciprocal instead of four full-precision divisions.
      const float inverse = 448.f * __ppu_rcpf(maximum);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j) values[j] *= inverse;
      auto quantized = cutlass::NumericArrayConverter<Q, float, 4>{}(values);
      uint32_t packed;
      __builtin_memcpy(&packed, quantized.data(), sizeof(packed));
      *reinterpret_cast<uint32_t *>(output + int64_t(row) * TRAIN_K + block * 128 + lane * 4) =
          packed;
      if (!lane) scales[int64_t(row) * ScaleStride + block] = scale;
    }
    for (int block = TRAIN_K / 128 + lane; block < ScaleStride; block += 32)
      scales[int64_t(row) * ScaleStride + block] = 0.f;
  }
  fused_moe::release_warp_writes();
  __syncthreads();
  if (!threadIdx.x) fused_moe::publish(source_ready(p, p.rank) + tile, 1);
}

__device__ __forceinline__ void dispatch_tile(const MegaMoEFP8TrainArgs &p, int tile, char *storage) {
  const int lane = threadIdx.x & 31;
  const int rows = p.tiles * 128;
  for (int r = threadIdx.x / 32; r < 128; r += 16) {
    const int row = tile * 128 + r;
    const int64_t key = static_cast<const int64_t *>(p.route)[row];
    const int peer = key < 0 ? p.rank : static_cast<int>(key >> 32);
    const auto token = key < 0 ? 0u : static_cast<unsigned>(key) / TRAIN_TOPK;
    if (key >= 0 && !lane) fused_moe::wait_epoch(source_ready(p, peer) + token / 128, 1);
    __syncwarp();
    const auto *from = static_cast<const Q *>(p.peer[peer]) + int64_t(token) * TRAIN_K;
    auto *to = static_cast<Q *>(p.a) + int64_t(row) * TRAIN_K;
    // Keep up to eight independent512-byte payload reads in flight per warp.
    for (int first = 0; first < TRAIN_K / 512; first += 8) {
      uint4 value[8];
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j) {
        if (first + j >= TRAIN_K / 512) break;
        value[j] = key < 0          ? make_uint4(0, 0, 0, 0)
                   : peer == p.rank ? __ppu_global_ldcg_bulk_b32x4(from + (first + j) * 512)
                                    : __ppu_remote_load_bulk_b32x4(from + (first + j) * 512);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j)
        if (first + j < TRAIN_K / 512)
          __ppu_global_store_bulk_volatile_b32x4(to + (first + j) * 512, value[j]);
    }
  }
  __syncthreads();
  // Source scales are row-major for peer reads; GEMM needs [K/128,owner rows].
  // Transpose32 scale columns at a time in padded shared memory, then emit
  // contiguous owner-row stripes instead of one sparse global write per lane.
  auto *staging = reinterpret_cast<float *>(storage);
  for (int block = 0; block < ScaleStride; block += 32) {
    for (int r = threadIdx.x / 32; r < 128; r += 16) {
      const int64_t key = static_cast<const int64_t *>(p.route)[tile * 128 + r];
      const int peer = key < 0 ? p.rank : static_cast<int>(key >> 32);
      const auto token = key < 0 ? 0u : static_cast<unsigned>(key) / TRAIN_TOPK;
      const float *src = source_scales(p, peer) + int64_t(token) * ScaleStride + block;
      uint32_t bits = key < 0          ? 0x3f800000u
                      : peer == p.rank ? __ppu_global_ldcg_bulk_b32(src)
                                       : __ppu_remote_load_bulk_b32(src);
      staging[r * 33 + lane] = __uint_as_float(bits);
    }
    __syncthreads();
    const int row = threadIdx.x % 128;
    CUTLASS_PRAGMA_UNROLL
    for (int column = threadIdx.x / 128; column < 32; column += 4)
      if (block + column < TRAIN_K / 128)
        p.scale_a[int64_t(block + column) * rows + tile * 128 + row] = staging[row * 33 + column];
    __syncthreads();
  }
  fused_moe::release_warp_writes();
  __syncthreads();
  if (!threadIdx.x) fused_moe::publish(p.ready + tile, 1);
}

#if TRAIN_FP8_ACTIVATION_GRAD
template <bool Swizzle>
__device__ __forceinline__ int slot(int r, int word) {
  return Swizzle ? word * 128 + (r ^ ((r >> 5) & 3) ^ word) : r * 33 + word;
}

__device__ __forceinline__ void store_grad_panel(const MegaMoEActivationGradArgs &grad, const B *dh,
                                                 int tile, int block, int expert, char *workspace) {
  constexpr int warps = 16, plane = 32 * 128;
  auto *tilebits = reinterpret_cast<unsigned *>(workspace);
  auto *sf = reinterpret_cast<float *>(tilebits + 2 * plane);
  auto *maxima = sf + 256;
  auto *reciprocals = maxima + 4 * warps;
  int width = grad.width, columns = width / 128;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int begin = grad.offsets[expert], count = grad.offsets[expert + 1] - begin;
  float top[4] = {1.e-4f, 1.e-4f, 1.e-4f, 1.e-4f};
  for (int r = warp; r < 128; r += warps) {
    int row = tile * 128 + r;
    float pg = 0.f;
    const auto q =
        quantize_activation_grad_block(grad, dh + r * ReturnColumns + lane * 4, row, block, pg);
    tilebits[slot<true>(r, lane)] = q.gate;
    tilebits[plane + slot<true>(r, lane)] = q.up;
    const float ag = f16(halves(maxcode(q.gate))) * q.gate_scale,
                au = f16(halves(maxcode(q.up))) * q.up_scale;
    if (lane < 16) {
      top[0] = fmaxf(top[0], ag);
      top[2] = fmaxf(top[2], au);
    } else {
      top[1] = fmaxf(top[1], ag);
      top[3] = fmaxf(top[3], au);
    }
    CUTLASS_PRAGMA_UNROLL
    for (int delta = 16; delta; delta /= 2) pg += __shfl_down_sync(0xffffffffu, pg, delta);
    if (!lane) {
      sf[r] = q.gate_scale;
      sf[128 + r] = q.up_scale;
      grad.dp[int64_t(row) * columns + block] = pg;
    }
  }
  CUTLASS_PRAGMA_UNROLL
  for (int b = 0; b < 4; ++b) {
    float v = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(top[b])));
    if (!lane) maxima[b * warps + warp] = v;
  }
  __syncthreads();
  if (warp < 4) {
    int b = warp;
    auto v = __reduce_max_sync(0xffffffffu,
                               lane < warps ? __float_as_uint(maxima[b * warps + lane]) : 0u);
    if (!lane) {
      float sc = __uint_as_float(v) * (1.f / 448.f);
      reciprocals[b] = __ppu_rcpf(sc);
      grad.columnwise_scale[int64_t(tile) * (2 * width / 64) + (b / 2) * width / 64 + block * 2 +
                            b % 2] = sc;
    }
  }
  __syncthreads();
  for (int col = warp; col < 256; col += warps) {
    int half = col / 128, c = col % 128, word = c / 4, shift = c % 4 * 8, base = lane * 4;
    unsigned bytes = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      bytes |= ((tilebits[half * plane + slot<true>(base + j, word)] >> shift) & 255u) << (j * 8);
    }
    unsigned lo = halves(bytes), hi = halves(bytes >> 16);
    float inv = reciprocals[half * 2 + c / 64];
    const float *scale = sf + half * 128 + base;
    cutlass::Array<float, 4> out;
    out[0] = (f16(lo) * scale[0]) * inv;
    out[1] = (f16(lo >> 16) * scale[1]) * inv;
    out[2] = (f16(hi) * scale[2]) * inv;
    out[3] = (f16(hi >> 16) * scale[3]) * inv;
    auto q = cutlass::NumericArrayConverter<Q, float, 4>{}(out);
    unsigned b;
    __builtin_memcpy(&b, q.data(), 4);
    auto *to = static_cast<Q *>(grad.columnwise) + int64_t(begin) * 2 * width +
               int64_t(half * width + block * 128 + c) * count + tile * 128 - begin + base;
    *reinterpret_cast<unsigned *>(to) = b;
  }
  // All panel reads must finish before the same scratch is reused by the next panel.
  __syncthreads();
}
#endif

// During a scatter, retire one warp row from the previous tile at each K
// advance. The staging tile lives beyond the mainloop's operand buffers.
// A drain also covers the last tile and mainloops that advance fewer times.
struct PendingReturn {
#if TRAIN_FP8_PIPE_RETURN
  static_assert(LM == 128 && LN == 256 && ReturnColumns == 272 && TRAIN_FP8_PADDED_RETURN);
  static constexpr int steps = LM / 16;
  int next = steps;
  B *values;
  uint64_t *destinations;

  __device__ __forceinline__ void send() {
    if (next == steps) return;
    const int row = (next++) * 16 + threadIdx.x / 32;
    const auto tagged = destinations[row];
    if (!tagged) return;
    auto *dst = reinterpret_cast<B *>(tagged & ~uint64_t(1));
    const auto *src = reinterpret_cast<const unsigned *>(values + row * ReturnColumns) +
                      threadIdx.x % 32;
    const uint4 data{src[0], src[32], src[64], src[96]};
    if (tagged & 1)
      __ppu_remote_store_bulk_volatile_b32x4(dst, data);
    else
      __ppu_global_store_bulk_volatile_b32x4(dst, data);
  }

  __device__ __forceinline__ void drain() {
    while (next < steps) send();
  }
#endif
};

#if TRAIN_FP8_PIPE_RETURN
struct ReturnIterator {
  PendingReturn &pending;
  int k = 0;
  __device__ __forceinline__ int operator*() const { return k; }
  __device__ __forceinline__ void operator++() {
    pending.send();
    ++k;
  }
};
#endif

template <int Rows = LM>
__device__ __forceinline__ void project(const MegaMoEFP8TrainArgs &p, int tile, int column,
                                        char *storage, const MegaMoEActivationGradArgs *grad,
                                        PendingReturn *pending = nullptr) {
  constexpr int LM = Rows;
  using LinearMainloop = ProjectionMainloop<LM>;
  using LinearTile = Shape<Int<LM>, Int<LN>, Int<LK>>;
  static_assert(size(typename LinearMainloop::TiledMma{}) == (LM == 192 ? 4 : LM / 32) * (LN / 64) * 32);
  static_assert(sizeof(typename LinearMainloop::SharedStorage) <= LinearShared);
  static_assert(LM * ReturnColumns * sizeof(B) <= LinearShared);
  const int rows = p.tiles * 128;
#if TRAIN_FP8_MIXED
  const int base = p.expert[2 * tile + 2];
  const int tag = p.expert[2 * tile + 3];
  const int expert = tag < 0 ? ~tag : tag;
  const int first = base, end = base + LM;
#if !TRAIN_SCATTER_ONLY
  // A negative tag marks a merged tail. Local activations and DW consume
  // all physical rows, so zero its padding. Peer returns skip those slots.
  if (tag < 0) {
    auto *pad = static_cast<B *>(p.d) + int64_t(end) * TRAIN_N + column * LN;
    for (int i = threadIdx.x * 8; i < 64 * LN; i += blockDim.x * 8)
      *reinterpret_cast<uint4 *>(pad + int64_t(i / LN) * TRAIN_N + i % LN) =
          make_uint4(0, 0, 0, 0);
  }
#endif
#else
  const int panel = LM == 192 ? tile : tile * LM / 128;
  const int expert = p.expert[panel];
  int base = LM == 64 ? tile * LM : panel * 128, first = base, end = base + LM;
  if constexpr (LM == 192) {
    // The boundary between adjacent panels of the same expert moves by
    // 64 rows. Each row belongs to exactly one CTA per output column,
    // even when a dispatch interval starts or ends inside an expert.
    if (panel > p.first_tile && p.expert[panel - 1] == expert) first += 64;
    if (panel + 1 == p.end_tile || p.expert[panel + 1] != expert) end -= 64;
    // Keep every input load inside the completed dispatch interval.
    base = min(first, p.end_tile * 128 - LM);
  }
#endif
  auto route_key = [&](int row) -> int64_t {
    if constexpr (LM == 192) {
      if (row < first || row >= end) return -1;
    }
    return static_cast<const int64_t *>(p.route)[row];
  };
#if TRAIN_FP8_SKIP_EMPTY && !TRAIN_FP8_ACTIVATION_GRAD
  if constexpr (LM <= 192) {
    // Check every row, including layouts with holes before the last live row.
    const bool live = threadIdx.x < LM && route_key(base + threadIdx.x) >= 0;
    if (!__syncthreads_or(live)) {
      if constexpr (!TRAIN_SCATTER_ONLY) {
        // Activation and DW packing still consume these padded output rows.
        auto *output = static_cast<B *>(p.d) + int64_t(first) * TRAIN_N + column * LN;
        for (int i = threadIdx.x * 8; i < (end - first) * LN; i += blockDim.x * 8)
          *reinterpret_cast<uint4 *>(output + int64_t(i / LN) * TRAIN_N + i % LN) =
              make_uint4(0, 0, 0, 0);
      }
      return;
    }
  }
#endif
#if TRAIN_SCATTER_ONLY && TRAIN_FP8_BULK_RETURN && TRAIN_FP8_PADDED_RETURN
  // Each destination is a BF16 pointer. Its low bit marks a remote store.
  auto tagged_destination = [&](int row) {
    const int64_t key = route_key(base + row);
    uint64_t destination = 0;
    if (key >= 0) {
      const int peer = static_cast<int>(key >> 32);
      destination = reinterpret_cast<uint64_t>(static_cast<B *>(p.peer[peer]) +
          (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N + column * LN);
      if (peer != p.rank) destination |= uint64_t(1);
    }
    return destination;
  };
  uint64_t target = 0;
  if constexpr (WarpReturn) {
    static_assert(LM % 16 == 0 && LM / 16 <= 32);
    const int lane = threadIdx.x % 32;
    if (lane < LM / 16) target = tagged_destination(threadIdx.x / 32 + 16 * lane);
  }
#endif
  // Keep the mainloop's M bounds local to the complete tile. Scales retain
  // their full-owner-row stride, independently of the matrix tile's M extent.
  const auto shape = make_shape(LM, TRAIN_N, TRAIN_K, 1);
  const auto scale_shape = make_shape(rows, TRAIN_N, TRAIN_K, 1);
  typename LinearMainloop::Params params{
      static_cast<const Q *>(p.a) + int64_t(base) * TRAIN_K,
      make_stride(int64_t(TRAIN_K), _1{}, int64_t(rows) * TRAIN_K),
      static_cast<const Q *>(p.weight[expert]),
#if TRAIN_PACKED && TRAIN_SCATTER_ONLY
      make_stride(_1{}, int64_t(TRAIN_N), int64_t(TRAIN_N) * TRAIN_K),
#else
      make_stride(int64_t(TRAIN_K), _1{}, int64_t(TRAIN_N) * TRAIN_K),
#endif
      4,
      p.scale_a + base,
      LinearScale::tile_atom_to_shape_SFA(scale_shape),
      p.weight_scale[expert],
      LinearScale::tile_atom_to_shape_SFB(scale_shape)};
  typename LinearMainloop::TiledMma mma;
  auto acc = partition_fragment_C(mma, take<0, 2>(LinearTile{}));
  clear(acc);
  LinearMainloop mainloop;
  auto inputs = mainloop.load_init(shape, make_coord(0, column, _, 0), params);
  auto ga = get<0>(inputs);
#if TRAIN_FP8_PIPE_RETURN
  ReturnIterator k_iter{*pending};
#else
  auto k_iter = make_coord_iterator(cute::shape<2>(ga));
#endif
  int k_count = size<2>(ga);
  mainloop(params, inputs, acc, k_iter, k_count, static_cast<int>(threadIdx.x), storage);
#if TRAIN_FP8_PIPE_RETURN
  pending->drain();
  pending->next = 0;
#endif
  cp_async_wait<0>();
  __syncthreads();
#if TRAIN_SCATTER_ONLY && TRAIN_FP8_BULK_RETURN && TRAIN_FP8_PADDED_RETURN
#if TRAIN_FP8_PIPE_RETURN
  auto *destinations = pending->destinations;
#else
  __shared__ uint64_t destinations[WarpReturn ? 1 : LM];
#endif
  if constexpr (!WarpReturn) {
    for (int row = threadIdx.x; row < LM; row += blockDim.x)
      destinations[row] = tagged_destination(row);
  }
#endif
  auto positions = mma.get_thread_slice(threadIdx.x)
                       .partition_C(make_identity_tensor(Shape<Int<LM>, Int<LN>>{}));
#if !TRAIN_SCATTER_ONLY && !TRAIN_FP8_ACTIVATION_GRAD && !TRAIN_PACKED && !TRAIN_PULL
  // Full local tiles use the same register transpose as DW. The overlapping
  // 192-row layout still needs the per-row bounds checks below.
#if TRAIN_FP8_MIXED || TRAIN_FP8_M == 128
  auto *out = static_cast<B *>(p.d) + int64_t(base) * TRAIN_N + column * LN;
  store_vector_tile<TRAIN_N>(acc, positions, out, LM);
  __syncthreads();
  return;
#endif
#endif
  CUTLASS_PRAGMA_UNROLL
  for (int wm = 0; wm < size<1>(positions); ++wm) {
    CUTLASS_PRAGMA_UNROLL
    for (int mm = 0; mm < size<0, 1>(positions); ++mm) {
      const int row = base + get<0>(positions(make_coord(_0{}, mm, _0{}), wm, _0{}));
      B *output;
      if constexpr ((TRAIN_SCATTER_ONLY && TRAIN_FP8_BULK_RETURN) || TRAIN_FP8_ACTIVATION_GRAD) {
#if TRAIN_FP8_PIPE_RETURN
        output = pending->values + int64_t(row - base) * ReturnColumns;
#else
        output = reinterpret_cast<B *>(storage) + int64_t(row - base) * ReturnColumns;
#endif
      } else if constexpr (TRAIN_SCATTER_ONLY) {
        const int64_t key = route_key(row);
        if (key < 0) continue;
        output = static_cast<B *>(p.peer[static_cast<int>(key >> 32)]) +
                 (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N;
      } else {
        if constexpr (LM == 192) {
          if (row < first || row >= end) continue;
        }
        output = static_cast<B *>(p.d) + int64_t(row) * TRAIN_N;
      }
      CUTLASS_PRAGMA_UNROLL
      for (int wn = 0; wn < size<2>(positions); ++wn) {
        CUTLASS_PRAGMA_UNROLL
        for (int mn = 0; mn < size<0, 2>(positions); ++mn) {
          const int col =
              ((TRAIN_SCATTER_ONLY && TRAIN_FP8_BULK_RETURN) || TRAIN_FP8_ACTIVATION_GRAD
                   ? 0
                   : column * LN) +
              get<1>(positions(make_coord(_0{}, mm, mn), wm, wn));
#if TRAIN_PACKED && TRAIN_SCATTER_ONLY
          static_assert(decltype(size<0, 2>(positions))::value == 2);
          cutlass::Array<float, 2> values{{acc(make_coord(mn, mm, _0{}), wm, wn),
                                          acc(make_coord(mn, mm, _1{}), wm, wn)}};
          const int offset = (col & ~15) + (col & 7) * 2 + mn * 2;
#else
          const auto *v = raw_pointer_cast(acc(make_coord(_, mm, mn), wm, wn).data());
          cutlass::Array<float, 2> values{{v[0], v[1]}};
#if TRAIN_PACKED
          const int offset = (col & ~14) | ((col & 8) >> 2) | ((col & 6) << 1);
#else
          const int offset = col;
#endif
#endif
          auto converted = cutlass::NumericArrayConverter<B, float, 2>{}(values);
          uint32_t packed;
          __builtin_memcpy(&packed, converted.data(), sizeof(packed));
          *reinterpret_cast<uint32_t *>(output + offset) = packed;
        }
      }
    }
  }
  __syncthreads();
#if TRAIN_FP8_ACTIVATION_GRAD
  const auto *tile_dh = reinterpret_cast<const B *>(storage);
  constexpr int scratch_offset = LM * ReturnColumns * sizeof(B);
  static_assert(scratch_offset + (2 * 32 * 128 + 256 + 64 + 4) * sizeof(unsigned) <= LinearShared);
  for (int r = 0; r < LM; r += 128) {
    for (int c = 0; c < LN; c += 128) {
      const int block = (column * LN + c) / 128;
      if (block < TRAIN_N / 128)
        store_grad_panel(*grad, tile_dh + r * ReturnColumns + c, (base + r) / 128, block,
                         expert, storage + scratch_offset);
    }
  }
#endif
  if constexpr (TRAIN_SCATTER_ONLY && TRAIN_FP8_BULK_RETURN && !TRAIN_FP8_PIPE_RETURN) {
    const auto *staging = reinterpret_cast<const B *>(storage);
    const int lane = threadIdx.x & 31;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < LM / 16; ++j) {
      const int r = threadIdx.x / 32 + 16 * j;
#if TRAIN_FP8_PADDED_RETURN
      const auto tagged = WarpReturn
          ? __shfl_sync(0xffffffffu, static_cast<unsigned long long>(target), j)
          : destinations[r];
      if (!tagged) continue;
      const bool remote = tagged & uint64_t(1);
      auto *destination = reinterpret_cast<B *>(tagged & ~uint64_t(1));
#else
      const int64_t key = route_key(base + r);
      if (key < 0) continue;
      const int peer = static_cast<int>(key >> 32);
      const bool remote = peer != p.rank;
      auto *destination = static_cast<B *>(p.peer[peer]) +
                          (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N +
                          column * LN;
#endif
      const auto *words = reinterpret_cast<const uint32_t *>(staging + r * ReturnColumns) + lane;
      if constexpr (WarpReturn) {
        const uint2 lo{words[0], words[32]}, hi{words[64], words[96]};
        if (remote) {
          __ppu_remote_store_bulk_volatile_b32x2(destination, lo);
          __ppu_remote_store_bulk_volatile_b32x2(destination + 128, hi);
        } else {
          __ppu_global_store_bulk_volatile_b32x2(destination, lo);
          __ppu_global_store_bulk_volatile_b32x2(destination + 128, hi);
        }
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int block = 0; block < LN / 256; ++block) {
          const auto *src = words + block * 128;
          auto *dst = destination + block * 256;
          const uint4 value{src[0], src[32], src[64], src[96]};
          if (remote)
            __ppu_remote_store_bulk_volatile_b32x4(dst, value);
          else
            __ppu_global_store_bulk_volatile_b32x4(dst, value);
        }
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void linear(const MegaMoEFP8TrainArgs &p, char *storage,
                                       const MegaMoEActivationGradArgs *grad) {
#if TRAIN_FP8_MIXED
  const int wide = p.expert[0], tasks = p.expert[1];
#if TRAIN_FP8_SPLIT_MIXED
  // Wide tiles are sorted by base row. A dispatch boundary may bisect
  // one such tile. Leave it and all 128-row tails to the second launch.
  const int stop = (p.first_tile ? p.first_tile : p.end_tile) * 128;
  int lo = 0, hi = wide;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (p.expert[2 * mid + 2] + 192 <= stop)
      lo = mid + 1;
    else
      hi = mid;
  }
  const int task_begin = p.first_tile ? lo : 0;
  const int tiles = p.first_tile ? tasks - lo : lo;
#else
  constexpr int task_begin = 0;
  const int tiles = tasks;
#endif
#else
  // A non-mixed 192-row CTA borrows 64 rows from its neighbor, but
  // project() still indexes one task per 128-row dispatch panel.
  const int panels = p.end_tile - p.first_tile;
  const int tiles = LM == 192 ? panels : panels * 128 / LM;
#endif
  const int dispatch_tiles = p.tiles, cta = blockIdx.x;
  if constexpr (TRAIN_PULL) {
    // Cooperative launch keeps every producer resident. Quantization, peer
    // transfers and GEMM advance independently; producers rejoin the compute queue.
    constexpr int quant_ctas = TRAIN_FP8_QUANT_CTAS, copy_ctas = TRAIN_FP8_COPY_CTAS;
    if (cta < quant_ctas) {
      for (int tile = cta; tile < (p.capacity + 127) / 128; tile += quant_ctas)
        quantize_source(p, tile, storage);
    } else if (cta < quant_ctas + copy_ctas) {
      for (int tile = cta - quant_ctas; tile < dispatch_tiles; tile += copy_ctas)
        dispatch_tile(p, tile, storage);
    }
  }
  PendingReturn pending;
#if TRAIN_FP8_PIPE_RETURN
  __shared__ uint64_t destinations[LM];
  pending.values = reinterpret_cast<B *>(storage + LinearShared);
  pending.destinations = destinations;
#endif
  int task = cta;
  while (true) {
    if constexpr (TRAIN_PULL) {
      auto *next = reinterpret_cast<int *>(storage);
      if (!threadIdx.x) *next = atomicAdd(p.ready + dispatch_tiles, 1);
      __syncthreads();
      task = *next;
      __syncthreads();
    }
    if (task >= tiles * (TRAIN_N / LN)) break;
#if TRAIN_FP8_M_GROUP == 1
    const int tile = task / (TRAIN_N / LN), column = task % (TRAIN_N / LN);
#else
    constexpr int columns = TRAIN_N / LN;
    const int first = task / (columns * TRAIN_FP8_M_GROUP) * TRAIN_FP8_M_GROUP;
    const int in_group = task % (columns * TRAIN_FP8_M_GROUP);
    const int group = min(TRAIN_FP8_M_GROUP, tiles - first);
    const int tile = first + in_group % group, column = in_group / group;
#endif
    if constexpr (TRAIN_PULL) {
      if (!threadIdx.x) {
        for (int i = 0; i < LM / 128; ++i)
          fused_moe::wait_epoch(p.ready + tile * (LM / 128) + i, 1);
      }
      __syncthreads();
    }
    int owner_tile = tile;
#if TRAIN_SCATTER_ONLY
    // Spread concurrent stores over source ranks without changing the
    // expert layout. Every column visits each owner tile exactly once.
    constexpr bool qwen_projection =
        (TRAIN_N == 3072 && TRAIN_TOPK == 8 && (TRAIN_K == 1024 || TRAIN_K == 2048)) ||
        ((TRAIN_N == 2560 || TRAIN_N == 4096 || TRAIN_N == 8192) && TRAIN_TOPK == 10 &&
         (TRAIN_K == TRAIN_N / 4 || TRAIN_K == TRAIN_N / 2));
    constexpr bool long_dx =
        (TRAIN_N == 4096 && TRAIN_K == 2048 && TRAIN_TOPK == 10) ||
        (TRAIN_N == 3072 && TRAIN_K == 2048 && TRAIN_TOPK == 8) ||
        (TRAIN_N == 2048 && (TRAIN_K == 1024 || TRAIN_K == 1536) && TRAIN_TOPK == 8);
    constexpr bool wide_return = TRAIN_N == 8192 && qwen_projection;
    constexpr bool latent_return = TRAIN_N == 3584 && TRAIN_TOPK == 16 &&
                                   (TRAIN_K == 3072 || TRAIN_K == 6144);
    if ((qwen_projection || latent_return) && p.peer[31] && !p.peer[32] &&
        p.capacity >= 2048 && p.capacity <= 16384) {
      owner_tile = (tile + p.rank * (wide_return || latent_return ? 32 : 4)) % tiles;
    } else if (TRAIN_FP8_MIXED && (long_dx || wide_return) && p.peer[7] && !p.peer[8] &&
               p.capacity >= (wide_return ? 3072 : 8192) && p.capacity <= 16384) {
      const int shift = wide_return && TRAIN_K == 4096 ? p.rank * 32 : p.rank * tiles * 3 / 8;
      owner_tile = (tile + shift) % tiles;
    }
#endif
#if TRAIN_FP8_MIXED
    const int index = task_begin + owner_tile;
    if (index < wide)
      project<192>(p, index, column, storage, grad);
    else
      project<128>(p, index, column, storage, grad);
#else
    int output_column = column;
#if TRAIN_SCATTER_ONLY && TRAIN_N == 2048 && TRAIN_K == 768 && TRAIN_TOPK == 8
    // Stagger the eight FC2 column stores across peers on long EP8
    // returns. Rotate within each tile so every slot is still written once.
    if (p.peer[7] && !p.peer[8] && p.capacity >= 16384)
      output_column = (column + p.rank + tile / 8) % (TRAIN_N / LN);
#endif
    project(p, (LM == 64 ? 2 : 1) * p.first_tile + owner_tile, output_column, storage, grad, &pending);
#endif
    if constexpr (!TRAIN_PULL) task += gridDim.x;
  }
#if TRAIN_FP8_PIPE_RETURN
  pending.drain();
#endif
  if constexpr (TRAIN_SCATTER_ONLY) fused_moe::release_warp_writes();
}
}  // namespace transformer_engine::rtc::fp8

#if NVTE_MOE_FP8_SHARED
#include "cutlass/gemm/kernel/nvte_grouped_tensor.hpp"
namespace transformer_engine::rtc::fp8 {
using SharedTraits = transformer_engine::grouped_gemm_rtc::GemmTraits<
    false, TRAIN_SHARED_TRANSPOSE, 89, B, 256, 256, 64, 3>;
using SharedGemm = cutlass::gemm::kernel::NvteNativeGrouped<
    SharedTraits::CollectiveMainloop, SharedTraits::CollectiveEpilogue, false,
    TRAIN_SHARED_N, TRAIN_SHARED_K>;
static_assert(SharedGemm::MaxThreadsPerBlock == 512 && SharedGemm::SharedStorageSize == 196608);

__device__ __forceinline__ int shared_acquire(const int *signal) {
  int value;
  asm volatile("ppu.ld.acquire.sys.b32 %0, [%1];" : "=r"(value) : "l"(signal) : "memory");
  return value;
}

__device__ __forceinline__ int shared_claim(int *cursor, int limit) {
  // Each CTA caches its first failed claim, bounding overshoot by gridDim.x.
  const int task = atomicAdd(cursor, 1);
  return task < limit ? task : -1;
}

__device__ __forceinline__ void linear_shared(const MegaMoEFP8TrainSharedArgs &s, char *storage,
                                              const MegaMoEActivationGradArgs *grad) {
  const auto &p = s.routed;
  constexpr int columns = (TRAIN_SHARED_N + 255) / 256;
  const int shared_tasks = (s.rows / 256) * columns;
  constexpr int route_columns = TRAIN_N / LN;
  const int route_tasks = p.tiles * 128 / LM * route_columns;
  const int cta = blockIdx.x;
  if constexpr (TRAIN_PULL) {
    constexpr int quant_ctas = TRAIN_FP8_QUANT_CTAS, copy_ctas = TRAIN_FP8_COPY_CTAS;
    if (cta < quant_ctas) {
      for (int tile = cta; tile < (p.capacity + 127) / 128; tile += quant_ctas)
        quantize_source(p, tile, storage);
    } else if (cta < quant_ctas + copy_ctas) {
      for (int tile = cta - quant_ctas; tile < p.tiles; tile += copy_ctas)
        dispatch_tile(p, tile, storage);
    }
  }
  const bool prefer_shared = cta >= static_cast<int>(gridDim.x) - 8;
  int pending = -1, exhausted = 0, shared_exhausted = shared_tasks == 0;
  while (true) {
    int kind = 0, task = -1, finished = 0;
    if (!threadIdx.x) {
      if (prefer_shared) {
        task = shared_exhausted ? -1 : shared_claim(s.next, shared_tasks);
        if (task < 0) shared_exhausted = 1;
        if (task >= 0) kind = 1;
      }
      if (!kind) {
        if (pending < 0 && !exhausted) {
          pending = atomicAdd(p.ready + p.tiles, 1);
          if (pending >= route_tasks) { pending = -1; exhausted = 1; }
        }
        bool ready = pending >= 0;
        if constexpr (TRAIN_PULL) {
          if (ready) {
            for (int i = 0; i < LM / 128; ++i)
              ready = ready && shared_acquire(p.ready +
                  (pending / route_columns) * (LM / 128) + i) == 1;
          }
        }
        if (ready) {
          kind = 2;
          task = pending;
          pending = -1;
        } else {
          task = shared_exhausted ? -1 : shared_claim(s.next, shared_tasks);
          if (task < 0) shared_exhausted = 1;
          if (task >= 0) kind = 1;
        }
      }
      if (!kind && exhausted && shared_exhausted) finished = 1;
    }
    auto *control = reinterpret_cast<int *>(storage);
    if (!threadIdx.x) { control[0] = kind; control[1] = task; control[2] = finished; }
    __syncthreads();
    const int selected_kind = control[0], selected_task = control[1], done = control[2];
    __syncthreads();
    if (done) break;
    if (selected_kind == 1) {
      const int tile = selected_task / columns, column = selected_task % columns;
      cutlass::gemm::kernel::NativeExpert e{};
      e.m = 256; e.n = TRAIN_SHARED_N; e.k = TRAIN_SHARED_K; e.alpha = 1.f;
      e.a = reinterpret_cast<uint64_t>(s.a) + int64_t(tile) * 256 * TRAIN_SHARED_K * sizeof(B);
      e.b = reinterpret_cast<uint64_t>(s.weight);
      e.d = reinterpret_cast<uint64_t>(s.d) + int64_t(tile) * 256 * TRAIN_SHARED_N * sizeof(B);
      SharedGemm::run_tile(e, 0, column, storage);
    } else if (selected_kind == 2) {
      project(p, selected_task / route_columns, selected_task % route_columns, storage, grad);
    }
    __syncthreads();
  }
  if constexpr (TRAIN_SCATTER_ONLY) fused_moe::release_warp_writes();
}
}  // namespace transformer_engine::rtc::fp8

extern "C" __global__ __launch_bounds__(512, 1) void TRAIN_KERNEL(
    transformer_engine::rtc::MegaMoEFP8TrainSharedArgs p
#if TRAIN_FP8_ACTIVATION_GRAD
    ,
    transformer_engine::rtc::MegaMoEActivationGradArgs grad
#endif
) {
  extern __shared__ __align__(128) char smem[];
#if TRAIN_FP8_ACTIVATION_GRAD
  transformer_engine::rtc::fp8::linear_shared(p, smem, &grad);
#else
  transformer_engine::rtc::fp8::linear_shared(p, smem, nullptr);
#endif
}
#else
extern "C" __global__ __launch_bounds__(512, 1) void TRAIN_KERNEL(
    transformer_engine::rtc::MegaMoEFP8TrainArgs p
#if TRAIN_FP8_ACTIVATION_GRAD
    ,
    transformer_engine::rtc::MegaMoEActivationGradArgs grad
#endif
) {
  extern __shared__ __align__(128) char smem[];
#if TRAIN_FP8_ACTIVATION_GRAD
  transformer_engine::rtc::fp8::linear(p, smem, &grad);
#else
  transformer_engine::rtc::fp8::linear(p, smem, nullptr);
#endif
}
#endif  // NVTE_MOE_FP8_SHARED
#endif  // NVTE_MOE_FP8_LINEAR

#if NVTE_MOE_FP8_ACTIVATION
#include "mega_moe_fused_args.h"

// Each warp keeps eight rows of rounded BF16 activations in registers. FC2
// uses one scale per row. DW2 reuses the same values with a 128x128 scale.
extern "C" __global__ __launch_bounds__(ACTIVATION_THREADS)
void nvte_mega_moe_fp8_activation(transformer_engine::rtc::MegaMoEActivationArgs p) {
  using B = cutlass::bfloat16_t;
  using Q = cutlass::float_e4m3_t;
  constexpr int warps = ACTIVATION_THREADS / 32, rows = 128 / warps;
  constexpr int pitch = 36;
  static_assert(rows % 4 == 0);
  const int tile = blockIdx.x / (p.width / 128), column = blockIdx.x % (p.width / 128);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int expert = p.expert[tile];
  const int begin = p.offsets[expert], count = p.offsets[expert + 1] - begin;
  extern __shared__ __align__(128) unsigned scratch[];
  auto *peaks = scratch + pitch * 128;
  const auto *z = static_cast<const B *>(p.z);
  cutlass::Array<float, 4> rounded[rows];
  float maximum = 1.e-4f;
  CUTLASS_PRAGMA_UNROLL
  for (int r = 0; r < rows; ++r) {
    const int row = tile * 128 + warp * rows + r;
    const int64_t input = int64_t(row) * 2 * p.width + column * 128 + lane * 4;
    auto gate = *reinterpret_cast<const cutlass::AlignedArray<B, 4> *>(z + input);
    auto up = *reinterpret_cast<const cutlass::AlignedArray<B, 4> *>(z + input + p.width);
    const float prob = p.prob[row];
    float local = 1.e-4f;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      const float g = static_cast<float>(gate[j]);
#if NVTE_MOE_FP8_SITU
      using transformer_engine::rtc::fp8::situ_tanh;
      const float capped_gate = 4.f * situ_tanh(g * 0.25f);
      const float capped_up = 25.f * situ_tanh(static_cast<float>(up[j]) * 0.04f);
      const float gated = capped_gate * __ppu_rcpf(1.f + __expf(-g));
      rounded[r][j] = static_cast<float>(B((gated * capped_up) * prob));
#else
      const float gated = g * __ppu_rcpf(1.f + __expf(-g));
      rounded[r][j] = static_cast<float>(B((gated * static_cast<float>(up[j])) * prob));
#endif
      local = fmaxf(local, fabsf(rounded[r][j]));
    }
    maximum = fmaxf(maximum, local);
    local = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(local)));
    const float scale = local * (1.f / 448.f), reciprocal = __ppu_rcpf(scale);
    if (!lane) p.scale[int64_t(column) * p.rows + row] = scale;
    cutlass::Array<float, 4> values;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) values[j] = rounded[r][j] * reciprocal;
    auto quantized = cutlass::NumericArrayConverter<Q, float, 4>{}(values);
    unsigned word;
    __builtin_memcpy(&word, quantized.data(), sizeof(word));
    *reinterpret_cast<unsigned *>(static_cast<Q *>(p.q) + int64_t(row) * p.width +
                                  column * 128 + lane * 4) = word;
  }
#if NVTE_MOE_FP8_ROW_ONLY
  return;
#endif
  unsigned peak = __reduce_max_sync(0xffffffffu, __float_as_uint(maximum));
  if (!lane) peaks[warp] = peak;
  __syncthreads();
  peak = __reduce_max_sync(0xffffffffu, lane < warps ? peaks[lane] : 0u);
  const float scale = __uint_as_float(peak) * (1.f / 448.f), reciprocal = __ppu_rcpf(scale);
  if (!threadIdx.x)
    p.column_scale[int64_t(begin / 128) * (p.width / 128) + column * (count / 128) +
                   tile - begin / 128] = scale;

  // Transpose 4x4 byte groups before staging contiguous DW2 vectors.
  CUTLASS_PRAGMA_UNROLL
  for (int u = 0; u < rows / 4; ++u) {
    unsigned v[4];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) {
      cutlass::Array<float, 4> values;
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j) values[j] = rounded[u * 4 + i][j] * reciprocal;
      auto quantized = cutlass::NumericArrayConverter<Q, float, 4>{}(values);
      __builtin_memcpy(v + i, quantized.data(), sizeof(unsigned));
    }
    const auto lo01 = __byte_perm(v[0], v[1], 0x5140);
    const auto lo23 = __byte_perm(v[2], v[3], 0x5140);
    const auto hi01 = __byte_perm(v[0], v[1], 0x7362);
    const auto hi23 = __byte_perm(v[2], v[3], 0x7362);
    auto *to = scratch + lane * 4 * pitch + warp * (rows / 4) + u;
    to[0] = __byte_perm(lo01, lo23, 0x5410);
    to[pitch] = __byte_perm(lo01, lo23, 0x7632);
    to[2 * pitch] = __byte_perm(hi01, hi23, 0x5410);
    to[3 * pitch] = __byte_perm(hi01, hi23, 0x7632);
  }
  __syncthreads();
  auto *out = static_cast<Q *>(p.columns) + int64_t(begin) * p.width +
              int64_t(column * 128) * count + tile * 128 - begin;
  CUTLASS_PRAGMA_UNROLL
  for (int i = threadIdx.x; i < 128 * 8; i += ACTIVATION_THREADS) {
    const int c = i / 8, word = (i % 8) * 4;
    const auto *src = scratch + c * pitch + word;
    auto *dst = out + int64_t(c) * count + word * 4;
    if (reinterpret_cast<uintptr_t>(p.columns) % 16 == 0) {
      *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
    } else {
      // The low-level API also permits slices aligned to just four bytes.
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j) reinterpret_cast<unsigned *>(dst)[j] = src[j];
    }
  }
}
#endif  // NVTE_MOE_FP8_ACTIVATION

#if NVTE_MOE_FP8_ACTIVATION_BACKWARD
#include "mega_moe_fused_args.h"
extern "C" __global__ __launch_bounds__(32)
void nvte_mega_moe_fp8_activation_backward(transformer_engine::rtc::MegaMoEActivationGradArgs p) {
  using B = cutlass::bfloat16_t;
  const int row = blockIdx.x, lane = threadIdx.x;
  const auto *dh = static_cast<const B *>(p.grad);
  // Interleave independent 128-column blocks in a single warp. Preserve the
  // previous per-warp dot products and their reduction order for dP.
  constexpr int groups = ACTIVATION_GROUPS;
  float product[groups]{};
  for (int block = 0; block < p.width / 128; block += groups) {
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < groups; ++j) {
      if (block + j >= p.width / 128) break;
      transformer_engine::rtc::fp8::quantize_activation_grad_block(
          p, dh + int64_t(row) * p.width + (block + j) * 128 + lane * 4, row, block + j,
          product[j]);
    }
  }
  CUTLASS_PRAGMA_UNROLL
  for (int delta = 16; delta; delta /= 2) {
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < groups; ++j)
      product[j] += __shfl_down_sync(0xffffffffu, product[j], delta);
  }
  if (!lane) {
    float total = 0.f;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < groups; ++j) total += product[j];
    p.dp[row] = total;
  }
}
#endif  // NVTE_MOE_FP8_ACTIVATION_BACKWARD

#if NVTE_MOE_FP8_WGRAD_PANELS
#include "mega_moe_fused_args.h"

namespace transformer_engine::rtc::fp8 {
__device__ __forceinline__ unsigned requantize_word(unsigned word, float row_scale,
                                                    float reciprocal) {
  const unsigned lo = halves(word), hi = halves(word >> 16);
  cutlass::Array<float, 4> v;
  v[0] = (f16(lo) * row_scale) * reciprocal;
  v[1] = (f16(lo >> 16) * row_scale) * reciprocal;
  v[2] = (f16(hi) * row_scale) * reciprocal;
  v[3] = (f16(hi >> 16) * row_scale) * reciprocal;
  const auto bytes = cutlass::NumericArrayConverter<cutlass::float_e4m3_t, float, 4>{}(v);
  unsigned out;
  __builtin_memcpy(&out, bytes.data(), sizeof(out));
  return out;
}

// Each lane retains four token rows by sixteen features. Once the block scale is
// known, transpose 4x4 byte groups in registers and store complete uint4 vectors.
template <int Width>
__device__ __forceinline__ void pack_wgrad_panel(const MegaMoEWgradPanelArgs &p, int operand,
                                                int group, int tile, unsigned *scratch) {
  constexpr int Threads = 128, Groups = Width / 16, Chunks = 32 * Groups / Threads;
  const int tid = threadIdx.x, lane = tid % 32, features = p.features[operand];
  const int expert = p.expert[tile];
  if (unsigned(expert) >= unsigned(p.experts)) return;
  const int begin = p.offsets[expert], end = p.offsets[expert + 1];
  const int first = tile * 128;
  if (begin < 0 || end > p.rows || first < begin || first + 128 > end ||
      (begin & 127) || (end & 127) || first - begin >= p.reduction_rows[expert]) return;
  const int extent = end - begin;
  unsigned words[Chunks][4][4];
  float scales[Chunks][4], maximum = 1.e-4f;
  CUTLASS_PRAGMA_UNROLL
  for (int k = 0; k < Chunks; ++k) {
    const int id = k * Threads + tid, row = tile * 128 + 4 * (id / Groups);
    const int col = group * Width + (id % Groups) * 16;
    const float4 sf = *reinterpret_cast<const float4 *>(
        p.row_scale[operand] + int64_t(group * Width / 128) * p.rows + row);
    __builtin_memcpy(scales[k], &sf, sizeof(sf));
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      const auto *src = p.input[operand] + int64_t(row + j) * features + col;
      // A sliced input can still be only eight-byte aligned.
      if constexpr (NVTE_MOE_FP8_PANEL_ALIGNED) {
        const auto v = __ldcg(reinterpret_cast<const uint4 *>(src));
        __builtin_memcpy(words[k][j], &v, sizeof(v));
      } else {
        const auto *parts = reinterpret_cast<const uint2 *>(src);
        for (int i = 0; i < 2; ++i) {
          const auto v = __ldcg(parts + i);
          __builtin_memcpy(words[k][j] + 2 * i, &v, sizeof(v));
        }
      }
#if NVTE_MOE_FP8_STAGED_X
      // The stage kernel scales each complete 128-wide X row to E4M3 max.
      // Clipped tiny rows cannot exceed the 1e-4 floor. The final panel may
      // contain zero padding with unit scales, so use the general reduction there.
      if constexpr (Width == 128) {
        if (first + 128 < end) {
          maximum = fmaxf(maximum, 448.f * scales[k][j]);
          continue;
        }
      }
#endif
      // Reduce absolute E4M3 byte codes as unsigned pairs before conversion.
      unsigned upper = 0, lower = 0;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        const unsigned word = words[k][j][i];
        upper = __vmaxu2((word >> 8) & 0x007f007fu, upper);
        lower = __vmaxu2(word & 0x007f007fu, lower);
      }
      const unsigned pair = __vmaxu2(upper, lower);
      const unsigned peak = max(pair & 255u, pair >> 16);
      maximum = fmaxf(maximum, f16(halves(peak)) * fabsf(scales[k][j]));
    }
  }

  unsigned bits = __reduce_max_sync(0xffffffffu, __float_as_uint(maximum));
  // Do not reuse the warp maxima for the transpose. Other warps may
  // still be reading them when the first result is ready.
  unsigned *peaks = scratch + Width * 33;
  if (!lane) peaks[tid / 32] = bits;
  __syncthreads();
  bits = __reduce_max_sync(0xffffffffu, lane < Threads / 32 ? peaks[lane] : 0u);
  float scale;
  asm("ppu.div.full.f32 %0,%1,%2;" : "=f"(scale) : "f"(__uint_as_float(bits)), "f"(448.f));
  const float reciprocal = __ppu_rcpf(scale);
  if (!tid) {
    const int groups = features / Width;
    const int64_t index = Width == 64 ? int64_t(tile) * groups + group
        : int64_t(begin / 128) * groups + group * (extent / 128) + tile - begin / 128;
    p.column_scale[operand][index] = scale;
  }

  auto *out = p.output[operand] + int64_t(begin) * features + int64_t(group * Width) * extent +
              tile * 128 - begin;
  CUTLASS_PRAGMA_UNROLL
  for (int k = 0; k < Chunks; ++k) {
    const int id = k * Threads + tid, row_group = id / Groups, c = (id % Groups) * 16;
    CUTLASS_PRAGMA_UNROLL
    for (int pair = 0; pair < 4; ++pair) {
      unsigned packed[4];
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j)
        packed[j] = requantize_word(words[k][j][pair], scales[k][j], reciprocal);
      // Pair adjacent token rows, then gather each feature's four bytes.
      const unsigned lo01 = __byte_perm(packed[0], packed[1], 0x5140);
      const unsigned lo23 = __byte_perm(packed[2], packed[3], 0x5140);
      const unsigned hi01 = __byte_perm(packed[0], packed[1], 0x7362);
      const unsigned hi23 = __byte_perm(packed[2], packed[3], 0x7362);
      unsigned *dst = scratch + (c + pair * 4) * 33 + row_group;
      dst[0] = __byte_perm(lo01, lo23, 0x5410);
      dst[33] = __byte_perm(lo01, lo23, 0x7632);
      dst[66] = __byte_perm(hi01, hi23, 0x5410);
      dst[99] = __byte_perm(hi01, hi23, 0x7632);
    }
  }
  __syncthreads();
  CUTLASS_PRAGMA_UNROLL
  for (int i = tid; i < Width * 8; i += Threads) {
    const int col = i / 8, word = (i % 8) * 4;
    const auto *s = scratch + col * 33 + word;
    *reinterpret_cast<uint4 *>(out + int64_t(col) * extent + word * 4) =
        make_uint4(s[0], s[1], s[2], s[3]);
  }
}
}  // namespace transformer_engine::rtc::fp8

extern "C" __global__ __launch_bounds__(128)
void nvte_mega_moe_fp8_wgrad_panels(transformer_engine::rtc::MegaMoEWgradPanelArgs p) {
  extern __shared__ __align__(128) unsigned scratch[];
  using transformer_engine::rtc::fp8::pack_wgrad_panel;
  const int a2 = p.features[0] / 64, a1 = p.features[1] / 64;
  // At long sequence lengths consecutive feature groups share the same
  // 128 token rows. Short sequences favor consecutive rows instead.
#if NVTE_MOE_FP8_STAGED_X
  constexpr bool feature_first = true;
#else
  const bool feature_first = p.rows >= 196608;
#endif
  const int group = feature_first ? blockIdx.x : blockIdx.y;
  const int tile = feature_first ? blockIdx.y : blockIdx.x;
  if (group < a2) pack_wgrad_panel<64>(p, 0, group, tile, scratch);
  else if (group < a2 + a1) pack_wgrad_panel<64>(p, 1, group - a2, tile, scratch);
  else pack_wgrad_panel<128>(p, 2, group - a2 - a1, tile, scratch);
}
#endif  // NVTE_MOE_FP8_WGRAD_PANELS

#if NVTE_MOE_FP8_WEIGHT_LAYOUT
#include "mega_moe_fused_args.h"

namespace transformer_engine::rtc::fp8 {

// The warp loads four rows at a time. Transpose 4x4 byte groups in registers,
// then read the padded columns as contiguous vectors for the backward layout.
template <int Words>
__device__ __forceinline__ void transpose_bytes(const unsigned (&values)[4][Words],
                                                unsigned *tile, int row, int col) {
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < Words; ++i) {
    const unsigned lo01 = __byte_perm(values[0][i], values[1][i], 0x5140);
    const unsigned lo23 = __byte_perm(values[2][i], values[3][i], 0x5140);
    const unsigned hi01 = __byte_perm(values[0][i], values[1][i], 0x7362);
    const unsigned hi23 = __byte_perm(values[2][i], values[3][i], 0x7362);
    auto *out = tile + (col + i * 4) * 33 + row / 4;
    out[0] = __byte_perm(lo01, lo23, 0x5410);
    out[33] = __byte_perm(lo01, lo23, 0x7632);
    out[66] = __byte_perm(hi01, hi23, 0x5410);
    out[99] = __byte_perm(hi01, hi23, 0x7632);
  }
}

// Permute pairs within a group of 16 rows, never across a scale block.
// FC1 and dH undo this permutation when storing their output columns.
__device__ __forceinline__ int packed_row(int r) {
  return (r & ~14) | ((r & 2) << 2) | ((r & 12) >> 1);
}

__device__ __forceinline__ void weight_layout(const MegaMoEFP8WeightArgs &p, unsigned *tile) {
  const int e = blockIdx.z, tid = threadIdx.x;
  const int row = blockIdx.y * 128, col = blockIdx.x * 128;
#if TRANSPOSE_BYTES
  const auto *source = static_cast<const unsigned char *>(p.input[e]);
  const int r = (tid / 8) * 4, c = (tid % 8) * 16;
  unsigned values[4][4];
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < 4; ++j) {
    const auto raw = *reinterpret_cast<const uint4 *>(source + (row + r + j) * p.k + col + c);
    __builtin_memcpy(values[j], &raw, sizeof(raw));
  }
  transpose_bytes(values, tile, r, c);
#else
  const auto *source = static_cast<const cutlass::bfloat16_t *>(p.input[e]);
  const int lane = tid % 32, c = (tid % 16) * 8;
  unsigned words[2][4][4];
  unsigned peak = 0;
  CUTLASS_PRAGMA_UNROLL
  for (int part = 0; part < 2; ++part) {
    const int r = part * 64 + (tid / 16) * 4;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      const int u = TRAIN_WEIGHT_PACK == 1 ? tid / 16 + (part * 4 + j) * 16 : r + j;
      const auto raw = __ldcg(reinterpret_cast<const uint4 *>(source + (row + u) * p.k + col + c));
      __builtin_memcpy(words[part][j], &raw, sizeof(raw));
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i)
        peak = __vmaxu2(peak, words[part][j][i] & 0x7fff7fffu);
    }
  }
  // Absolute BF16 bit patterns have the same order as their FP32 values.
  peak = __reduce_max_sync(0xffffffffu, max(peak >> 16, peak & 65535u));
  if (!lane) tile[tid / 32] = peak;
  __syncthreads();
  peak = __reduce_max_sync(0xffffffffu, lane < 8 ? tile[lane] : 0u);
  const float maximum = fmaxf(1.e-4f, __uint_as_float(peak << 16));
  float scale;
  asm("ppu.div.full.f32 %0,%1,%2;" : "=f"(scale) : "f"(maximum), "f"(448.f));
  const float reciprocal = __ppu_rcpf(scale);
  if (!tid) {
    p.scale[e][blockIdx.y * (p.k / 128) + blockIdx.x] = scale;
    p.transpose_scale[e][blockIdx.x * (p.n / 128) + blockIdx.y] = scale;
  }
  __syncthreads();
  CUTLASS_PRAGMA_UNROLL
  for (int part = 0; part < 2; ++part) {
    const int r = part * 64 + (tid / 16) * 4;
    unsigned values[4][2];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      cutlass::Array<float, 8> v;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        const unsigned word = words[part][j][i];
        v[2 * i] = __uint_as_float(word << 16) * reciprocal;
        v[2 * i + 1] = __uint_as_float(word & 0xffff0000u) * reciprocal;
      }
      const auto q = cutlass::NumericArrayConverter<cutlass::float_e4m3_t, float, 8>{}(v);
      uint2 packed;
      __builtin_memcpy(&packed, q.data(), sizeof(packed));
      if constexpr (TRAIN_WEIGHT_PACK != 2) {
        const int u = TRAIN_WEIGHT_PACK == 1 ? packed_row(tid / 16 + (part * 4 + j) * 16) : r + j;
        *reinterpret_cast<uint2 *>(p.output[e] + (row + u) * p.k + col + c) = packed;
      }
      __builtin_memcpy(values[j], &packed, sizeof(packed));
    }
    if (TRAIN_WEIGHT_PACK == 2 || (TRAIN_WEIGHT_PACK == 0 && p.transpose[e]))
      transpose_bytes(values, tile, r, c);
  }
  if (TRAIN_WEIGHT_PACK != 2 && !p.transpose[e]) return;
#endif
  __syncthreads();
  CUTLASS_PRAGMA_UNROLL
  for (int i = tid; i < 1024; i += 256) {
    const int feature = i / 8, word = (i % 8) * 4;
    const auto *s = tile + feature * 33 + word;
    auto *target = TRAIN_WEIGHT_PACK == 2 ? p.output[e] : p.transpose[e];
    const int u = TRAIN_WEIGHT_PACK == 2 ? packed_row(feature) : feature;
    *reinterpret_cast<uint4 *>(target + (col + u) * p.n + row + word * 4) =
        make_uint4(s[0], s[1], s[2], s[3]);
  }
}

}  // namespace transformer_engine::rtc::fp8

extern "C" __global__ __launch_bounds__(256)
void nvte_mega_moe_fp8_weight_layout(transformer_engine::rtc::MegaMoEFP8WeightArgs p) {
  __shared__ unsigned tile[128 * 33];
  transformer_engine::rtc::fp8::weight_layout(p, tile);
}
#endif  // NVTE_MOE_FP8_WEIGHT_LAYOUT

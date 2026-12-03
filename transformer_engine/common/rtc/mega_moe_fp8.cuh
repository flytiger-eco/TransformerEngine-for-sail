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
#if NVTE_MOE_FP8_DW
#ifndef NVTE_MOE_FP8_K128
#define NVTE_MOE_FP8_K128 0
#endif
#ifndef NVTE_MOE_FP8_LONG_ONLY
#define NVTE_MOE_FP8_LONG_ONLY 0
#endif
#if NVTE_MOE_FP8_K128
#define NVTE_MOE_FP8_DW_M 128
#define NVTE_MOE_FP8_DW_N 128
#define NVTE_MOE_FP8_DW_STAGES 2
#define NVTE_MOE_FP8_DW_THREADS 128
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
#if NVTE_MOE_FP8_K128
// A single K128 block needs one F32 accumulation and one scale-product FMA.
// Keep the original quantization; longer reductions retain K128 promotions.
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::PPU0015, cutlass::arch::OpClassTensorOp, cutlass::float_e4m3_t,
    cutlass::layout::RowMajor*, 16, cutlass::float_e4m3_t,
    cutlass::layout::ColumnMajor*, 16, float, Tile, Shape<_64, _64, _128>,
    cutlass::gemm::collective::StageCount<Stages>,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative>::CollectiveOp;
static_assert(sizeof(typename Mainloop::TiledMma::ValTypeA) == 1);
static_assert(sizeof(typename Mainloop::TiledMma::ValTypeB) == 1);
static_assert(NVTE_MOE_WEIGHT_ROWS % BM == 0 && NVTE_MOE_COMMON_N % BN == 0);
#else
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::PPU0015, cutlass::arch::OpClassTensorOp, cutlass::float_e4m3_t,
    tuple<cutlass::layout::RowMajor, SFA>, 1, cutlass::float_e4m3_t,
    tuple<cutlass::layout::ColumnMajor, SFB>, 1, float, Tile,
    Shape<Int<BM / 4>, Int<BN / 4>, Int<128>>, Int<Stages>,
    cutlass::gemm::KernelAiuMultistageWithBlockWiseScale>::CollectiveOp;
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
            if (col + 1 < N) pair[1] += static_cast<float>(dst[1]);
          }
          if constexpr (FloatOutput) {
            dst[0] = pair[0];
            if (col + 1 < N) dst[1] = pair[1];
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

// Load the existing BF16 gradient in warp-sized AIU tiles. The F32 accumulator
// stays in registers through the final add and conversion.
template <class Acc, class Coord>
__device__ __forceinline__ void accumulate_short_dw(const Acc &acc, const Coord &positions,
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
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < size(acc); i += 2) {
    const auto xy = positions(i);
    const int r = get<0>(xy), c = get<1>(xy);
    const int tile = (r / 64) * (BN / 64) + c / 64;
    const auto *src = previous + tile * 4096 + (r % 64) * 64 + c % 64;
    cutlass::Array<B, 2> prior;
    __builtin_memcpy(prior.data(), src, sizeof(prior));
    cutlass::Array<float, 2> sum{{acc(i) + static_cast<float>(prior[0]),
                                  acc(i + 1) + static_cast<float>(prior[1])}};
    const auto value = cutlass::NumericArrayConverter<B, float, 2>{}(sum);
    auto *dst = gradient + int64_t(mi * BM + r) * N + ni * BN + c;
    __builtin_memcpy(dst, value.data(), sizeof(value));
  }
}

template <bool FloatOutput, bool Add, class Acc, class Coord>
__device__ __forceinline__ void store_dw(const Acc &acc, const Coord &positions, void *output,
                                         int mi, int ni, char *storage, int live_k) {
  constexpr int M = NVTE_MOE_WEIGHT_ROWS;
  if constexpr (!FloatOutput && Add) {
    constexpr int N = NVTE_MOE_COMMON_N;
    if constexpr (!NVTE_MOE_FP8_K128 && ((M == 2048 && N == 3072) || (M == 3072 && N == 1024))) {
      if (live_k > 128 && live_k <= 384 && (mi + 1) * BM <= M && (ni + 1) * BN <= N) {
        accumulate_short_dw(acc, positions, output, mi, ni, storage);
        return;
      }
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

template <bool FloatOutput>
__device__ __forceinline__ void wgrad(const MegaMoEGradArgs &p, char *storage) {
  constexpr int M = NVTE_MOE_WEIGHT_ROWS, N = NVTE_MOE_COMMON_N;
  using D = conditional_t<FloatOutput, float, cutlass::bfloat16_t>;
  using Mma = typename Mainloop::TiledMma;
  Mma mma;
  auto acc = partition_fragment_C(mma, take<0, 2>(Tile{}));
  auto positions = mma.get_thread_slice(threadIdx.x)
                       .partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
  int64_t work = blockIdx.x;
  constexpr int columns = (N + BN - 1) / BN, tiles = ((M + BM - 1) / BM) * columns;
  for (int expert = 0; expert < p.groups; ++expert) {
    const int begin = min(max(p.offsets[expert], 0), p.rows);
    const int end = min(max(p.offsets[expert + 1], begin), p.rows);
    const int k = end - begin;
    const int live_k = p.reduction_rows ? min(max(p.reduction_rows[expert], 0), k) : k;
#if NVTE_MOE_FP8_K128
    if (live_k > 128) continue;
#elif NVTE_MOE_FP8_LONG_ONLY
    if (live_k <= 128) continue;
#endif
    if (live_k == 0 && p.accumulate) continue;
    for (; work < tiles; work += gridDim.x) {
      // Interleave adjacent M tiles to reuse the same B panels and scales.
      constexpr int m_tiles = (M + BM - 1) / BM;
      const int first_m = static_cast<int>(work / (columns * 2)) * 2;
      const int in_group = work % (columns * 2);
      const int group_m = min(2, m_tiles - first_m);
      const int mi = first_m + in_group % group_m, ni = in_group / group_m;
      clear(acc);
      if (live_k) {
#if NVTE_MOE_FP8_K128
        // One retained K128 panel: accumulate raw FP8 directly into F32,
        // then apply exactly the original panel scale product once.
        const auto *a = static_cast<const cutlass::float_e4m3_t *>(p.a) + int64_t(begin) * M;
        const auto *b = static_cast<const cutlass::float_e4m3_t *>(p.b) + int64_t(begin) * N;
        const auto da = make_stride(int64_t(k), _1{}, _0{});
        const auto db = make_stride(int64_t(k), _1{}, _0{});
        auto ta = make_tensor(make_gmem_ptr(a), make_shape(Int<M>{}, 128), take<0, 2>(da));
        auto tb = make_tensor(make_gmem_ptr(b), make_shape(Int<N>{}, 128), take<0, 2>(db));
        auto coord = make_coord(mi, ni, _);
        auto ga = local_tile(make_mix_tensor_like(ta), Tile{}, coord, Step<_1, Underscore, _1>{});
        auto gb = local_tile(make_mix_tensor_like(tb), Tile{}, coord, Step<Underscore, _1, _1>{});
        Mainloop loop(make_shape(Int<M>{}, Int<N>{}, 128), da, db);
        loop(acc, ga, gb, acc, make_coord_iterator(shape<2>(ga)), 1,
             make_coord(min(BM, M - mi * BM), min(BN, N - ni * BN), 0),
             threadIdx.x, storage);
        cp_async_wait<0>();
        __syncthreads();
        // Cache each scale product once per completed tile.
        // The MMA storage is no longer live after the wait above.
        constexpr int scale_rows = (BM + 63) / 64;
        constexpr int scale_cols = (BN + 127) / 128;
        auto *scale_cache = reinterpret_cast<float *>(storage);
        if (threadIdx.x < scale_rows * scale_cols) {
          const int sr = mi * (BM / 64) + threadIdx.x / scale_cols;
          const int sc = ni * (BN / 128) + threadIdx.x % scale_cols;
          float factor = 0.f;
          if (sr < M / 64 && sc < N / 128) {
            const float sa = p.scale_a[int64_t(begin / 128) * (M / 64) + sr];
            const float sb = p.scale_b[int64_t(begin / 128) * (N / 128) +
                                      int64_t(sc) * (k / 128)];
            factor = sa * sb;
          }
          scale_cache[threadIdx.x] = factor;
        }
        __syncthreads();
        CUTLASS_PRAGMA_UNROLL
        for (int item = 0; item < size(acc); ++item) {
          const int row = get<0>(positions(item));
          const int column = get<1>(positions(item));
          const float factor = scale_cache[(row / 64) * scale_cols + column / 128];
          acc(item) = fmaf(acc(item), factor, 0.f);
        }
#else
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
        auto inputs = mainloop.load_init(shape, make_coord(mi, ni, _, 0), params);
        auto ga = get<0>(inputs);
        auto k_iter = make_coord_iterator(cute::shape<2>(ga));
        int k_count = size<2>(ga);
        // Keep physical CSR/scaling strides while skipping complete zero K tiles.
        // The last 128-row tile retains the original calibration and zero padding.
        k_count = min(k_count, (live_k + 127) / 128);
        mainloop(params, inputs, acc, k_iter, k_count, static_cast<int>(threadIdx.x), storage);
        cp_async_wait<0>();
        __syncthreads();
#endif
      }
      auto *output = static_cast<D *>(p.expert[expert]);
      if (p.accumulate)
        store_dw<FloatOutput, true>(acc, positions, output, mi, ni, storage, live_k);
      else
        store_dw<FloatOutput, false>(acc, positions, output, mi, ni, storage, live_k);
      __syncthreads();
    }
    work -= tiles;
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
    dg[j] = static_cast<float>(B(((scaled * u) * sigmoid) * (1.f + g * (1.f - sigmoid))));
    du[j] = static_cast<float>(B(scaled * (g * sigmoid)));
    product += d * ((g * sigmoid) * u);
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

#if NVTE_MOE_FP8_LINEAR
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
constexpr int ReturnColumns = LN + (TRAIN_FP8_PADDED_RETURN || TRAIN_FP8_ACTIVATION_GRAD ? 16 : 0);
#ifndef TRAIN_FP8_QUANT_CTAS
#define TRAIN_FP8_QUANT_CTAS 28
#endif
#ifndef TRAIN_FP8_COPY_CTAS
#define TRAIN_FP8_COPY_CTAS 8
#endif
#ifndef TRAIN_FP8_M_GROUP
#define TRAIN_FP8_M_GROUP 1
#endif
constexpr int LinearShared = (LM + LN) * LK * LStages + (LM == 256 ? 8192 : 4096);
using LinearTile = Shape<Int<LM>, Int<LN>, Int<LK>>;
using LinearScaleShape = Shape<_1, _128, _128>;
using LinearScale =
    decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<LinearScaleShape, false, true>(
        LinearScaleShape{}));
using LinearMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::PPU0015, cutlass::arch::OpClassTensorOp, Q,
    tuple<cutlass::layout::RowMajor, decltype(LinearScale::deduce_layoutSFA())>, 1, Q,
    tuple<cutlass::layout::ColumnMajor, decltype(LinearScale::deduce_layoutSFB())>, 1, float,
    LinearTile, Shape<_32, _64, _128>, Int<LStages>,
    cutlass::gemm::KernelAiuMultistageWithBlockWiseScale>::CollectiveOp;
static_assert(size(typename LinearMainloop::TiledMma{}) == 512);
static_assert(sizeof(typename LinearMainloop::SharedStorage) <= LinearShared);
static_assert(LM * ReturnColumns * sizeof(B) <= LinearShared);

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
  const int rows = p.tiles * 256;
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
__device__ __forceinline__ void project(const MegaMoEFP8TrainArgs &p, int tile, int column,
                                        char *storage, const MegaMoEActivationGradArgs *grad) {
#if TRAIN_FP8_SKIP_EMPTY && !TRAIN_FP8_ACTIVATION_GRAD
  // Check every row, including layouts with holes before the last live row.
  if constexpr (LM == 128) {
    const bool live = threadIdx.x < LM &&
        static_cast<const int64_t *>(p.route)[int64_t(tile) * LM + threadIdx.x] >= 0;
    if (!__syncthreads_or(live)) {
      if constexpr (!TRAIN_SCATTER_ONLY) {
        // Activation and DW packing still consume these padded output rows.
        auto *output = static_cast<B *>(p.d) + int64_t(tile) * LM * TRAIN_N + column * LN;
        for (int first = threadIdx.x * 8; first < LM * LN; first += blockDim.x * 8)
          *reinterpret_cast<uint4 *>(output + int64_t(first / LN) * TRAIN_N + first % LN) =
              make_uint4(0, 0, 0, 0);
      }
      return;
    }
  }
#endif
  const int rows = p.tiles * 256, expert = p.expert[tile * LM / 256];
  // Keep the mainloop's M bounds local to the complete tile. Scales retain
  // their full-owner-row stride, independently of the matrix tile's M extent.
  const auto shape = make_shape(LM, TRAIN_N, TRAIN_K, 1);
  const auto scale_shape = make_shape(rows, TRAIN_N, TRAIN_K, 1);
  typename LinearMainloop::Params params{
      static_cast<const Q *>(p.a) + int64_t(tile) * LM * TRAIN_K,
      make_stride(int64_t(TRAIN_K), _1{}, int64_t(rows) * TRAIN_K),
      static_cast<const Q *>(p.weight[expert]),
      make_stride(int64_t(TRAIN_K), _1{}, int64_t(TRAIN_N) * TRAIN_K),
      4,
      p.scale_a + tile * LM,
      LinearScale::tile_atom_to_shape_SFA(scale_shape),
      p.weight_scale[expert],
      LinearScale::tile_atom_to_shape_SFB(scale_shape)};
  typename LinearMainloop::TiledMma mma;
  auto acc = partition_fragment_C(mma, take<0, 2>(LinearTile{}));
  clear(acc);
  LinearMainloop mainloop;
  auto inputs = mainloop.load_init(shape, make_coord(0, column, _, 0), params);
  auto ga = get<0>(inputs);
  auto k_iter = make_coord_iterator(cute::shape<2>(ga));
  int k_count = size<2>(ga);
  mainloop(params, inputs, acc, k_iter, k_count, static_cast<int>(threadIdx.x), storage);
  cp_async_wait<0>();
  __syncthreads();
#if TRAIN_SCATTER_ONLY && TRAIN_FP8_BULK_RETURN && TRAIN_FP8_PADDED_RETURN
  // Reuse one destination per row across the return warps. Its low bit marks
  // remote peers; BF16 row pointers are at least two-byte aligned.
  __shared__ uint64_t destinations[LM];
  for (int row = threadIdx.x; row < LM; row += blockDim.x) {
    const int64_t key = static_cast<const int64_t *>(p.route)[tile * LM + row];
    uint64_t destination = 0;
    if (key >= 0) {
      const int peer = static_cast<int>(key >> 32);
      destination = reinterpret_cast<uint64_t>(static_cast<B *>(p.peer[peer]) +
          (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N + column * LN);
      if (peer != p.rank) destination |= uint64_t(1);
    }
    destinations[row] = destination;
  }
#endif
  auto positions = mma.get_thread_slice(threadIdx.x)
                       .partition_C(make_identity_tensor(Shape<Int<LM>, Int<LN>>{}));
  CUTLASS_PRAGMA_UNROLL
  for (int wm = 0; wm < size<1>(positions); ++wm) {
    CUTLASS_PRAGMA_UNROLL
    for (int mm = 0; mm < size<0, 1>(positions); ++mm) {
      const int row = tile * LM + get<0>(positions(make_coord(_0{}, mm, _0{}), wm, _0{}));
      B *output;
      if constexpr ((TRAIN_SCATTER_ONLY && TRAIN_FP8_BULK_RETURN) || TRAIN_FP8_ACTIVATION_GRAD) {
        output = reinterpret_cast<B *>(storage) + int64_t(row - tile * LM) * ReturnColumns;
      } else if constexpr (TRAIN_SCATTER_ONLY) {
        const int64_t key = static_cast<const int64_t *>(p.route)[row];
        if (key < 0) continue;
        output = static_cast<B *>(p.peer[static_cast<int>(key >> 32)]) +
                 (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N;
      } else {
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
          const auto *v = raw_pointer_cast(acc(make_coord(_, mm, mn), wm, wn).data());
          cutlass::Array<float, 2> values{{v[0], v[1]}};
          auto converted = cutlass::NumericArrayConverter<B, float, 2>{}(values);
          uint32_t packed;
          __builtin_memcpy(&packed, converted.data(), sizeof(packed));
          *reinterpret_cast<uint32_t *>(output + col) = packed;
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
        store_grad_panel(*grad, tile_dh + r * ReturnColumns + c, (tile * LM + r) / 128, block,
                         expert, storage + scratch_offset);
    }
  }
#endif
  if constexpr (TRAIN_SCATTER_ONLY && TRAIN_FP8_BULK_RETURN) {
    const auto *staging = reinterpret_cast<const B *>(storage);
    const int lane = threadIdx.x & 31;
    for (int r = threadIdx.x / 32; r < LM; r += 16) {
#if TRAIN_FP8_PADDED_RETURN
      const auto tagged = destinations[r];
      if (!tagged) continue;
      const bool remote = tagged & uint64_t(1);
      auto *destination = reinterpret_cast<B *>(tagged & ~uint64_t(1));
#else
      const int64_t key = static_cast<const int64_t *>(p.route)[tile * LM + r];
      if (key < 0) continue;
      const int peer = static_cast<int>(key >> 32);
      const bool remote = peer != p.rank;
      auto *destination = static_cast<B *>(p.peer[peer]) +
                          (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N +
                          column * LN;
#endif
      const auto *words = reinterpret_cast<const uint32_t *>(staging + r * ReturnColumns) + lane;
      uint4 value{words[0], words[32], words[64], words[96]};
      if (!remote)
        __ppu_global_store_bulk_volatile_b32x4(destination, value);
      else
        __ppu_remote_store_bulk_volatile_b32x4(destination, value);
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void linear(const MegaMoEFP8TrainArgs &p, char *storage,
                                       const MegaMoEActivationGradArgs *grad) {
  const int tiles = p.tiles * (256 / LM), dispatch_tiles = p.tiles * 2, cta = blockIdx.x;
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
    project(p, tile, column, storage, grad);
    if constexpr (!TRAIN_PULL) task += gridDim.x;
  }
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
  const int route_tasks = p.tiles * (256 / LM) * route_columns;
  const int cta = blockIdx.x;
  if constexpr (TRAIN_PULL) {
    constexpr int quant_ctas = TRAIN_FP8_QUANT_CTAS, copy_ctas = TRAIN_FP8_COPY_CTAS;
    if (cta < quant_ctas) {
      for (int tile = cta; tile < (p.capacity + 127) / 128; tile += quant_ctas)
        quantize_source(p, tile, storage);
    } else if (cta < quant_ctas + copy_ctas) {
      for (int tile = cta - quant_ctas; tile < p.tiles * 2; tile += copy_ctas)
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
          pending = atomicAdd(p.ready + p.tiles * 2, 1);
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

// The BF16 weighted activation supplies both the row-scaled FC2 input and the
// expert-local column layout for DW2. Pad shared rows to avoid transpose conflicts.
extern "C" __global__ __launch_bounds__(ACTIVATION_THREADS)
void nvte_mega_moe_fp8_activation(transformer_engine::rtc::MegaMoEActivationArgs p) {
  using B = cutlass::bfloat16_t;
  using Q = cutlass::float_e4m3_t;
  constexpr int warps = ACTIVATION_THREADS / 32;
  const int tile = blockIdx.x / (p.width / 128), column = blockIdx.x % (p.width / 128);
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const int expert = p.expert[tile / 2];
  const int begin = p.offsets[expert], count = p.offsets[expert + 1] - begin;
  extern __shared__ char smem[];
  auto* weighted = reinterpret_cast<B*>(smem);
  auto* maxima = reinterpret_cast<float*>(weighted + 128 * 129);
  auto* inverse = maxima + 128;
  const auto* z = static_cast<const B*>(p.z);
  for (int r = warp; r < 128; r += warps) {
    const int row = tile * 128 + r;
    const int64_t input = int64_t(row) * 2 * p.width + column * 128 + lane * 4;
    auto gate = *reinterpret_cast<const cutlass::AlignedArray<B, 4>*>(z + input);
    auto up = *reinterpret_cast<const cutlass::AlignedArray<B, 4>*>(z + input + p.width);
    cutlass::Array<float, 4> value;
    float maximum = 1.e-4f;
    const float prob = p.prob[row];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      const float g = static_cast<float>(gate[j]);
      value[j] = static_cast<float>(B(((g * __ppu_rcpf(1.f + __expf(-g))) * static_cast<float>(up[j])) * prob));
      weighted[r * 129 + lane * 4 + j] = B(value[j]);
      maximum = fmaxf(maximum, fabsf(value[j]));
    }
    maximum = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(maximum)));
    // Preserve the rounded FP32 SF denominator used by the original quantizer.
    const float scale = maximum * (1.f / 448.f), reciprocal = __ppu_rcpf(scale);
    if (!lane) {
      p.scale[int64_t(column) * p.rows + row] = scale;
      maxima[r] = maximum;
    }
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) value[j] *= reciprocal;
    auto quantized = cutlass::NumericArrayConverter<Q, float, 4>{}(value);
    uint32_t bits;
    __builtin_memcpy(&bits, quantized.data(), sizeof(bits));
    *reinterpret_cast<uint32_t*>(static_cast<Q*>(p.q) + int64_t(row) * p.width +
                                 column * 128 + lane * 4) = bits;
  }
  __syncthreads();
  if (!warp) {
    float maximum = 1.e-4f;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) maximum = fmaxf(maximum, maxima[lane + j * 32]);
    maximum = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(maximum)));
    if (!lane) {
      const float scale = maximum * (1.f / 448.f);
      *inverse = __ppu_rcpf(scale);
      p.column_scale[int64_t(begin / 128) * (p.width / 128) + column * (count / 128) +
                       tile - begin / 128] = scale;
    }
  }
  __syncthreads();
  const float reciprocal = *inverse;
  for (int feature = warp; feature < 128; feature += warps) {
    cutlass::Array<float, 4> value;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j)
      value[j] = static_cast<float>(weighted[(lane * 4 + j) * 129 + feature]) * reciprocal;
    auto quantized = cutlass::NumericArrayConverter<Q, float, 4>{}(value);
    uint32_t bits;
    __builtin_memcpy(&bits, quantized.data(), sizeof(bits));
    auto* output = static_cast<Q*>(p.columns) + int64_t(begin) * p.width +
                   int64_t(column * 128 + feature) * count + tile * 128 + lane * 4 - begin;
    *reinterpret_cast<uint32_t*>(output) = bits;
  }
}
#endif  // NVTE_MOE_FP8_ACTIVATION

#if NVTE_MOE_FP8_ACTIVATION_BACKWARD
#include "mega_moe_fused_args.h"
extern "C" __global__ __launch_bounds__(ACTIVATION_THREADS)
void nvte_mega_moe_fp8_activation_backward(transformer_engine::rtc::MegaMoEActivationGradArgs p) {
  using B = cutlass::bfloat16_t;
  using Q = cutlass::float_e4m3_t;
  constexpr int warps = ACTIVATION_THREADS / 32;
  const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const auto *dh = static_cast<const B *>(p.grad);
  float product = 0.f;
  for (int block = warp; block < p.width / 128; block += warps) {
    transformer_engine::rtc::fp8::quantize_activation_grad_block(
        p, dh + int64_t(row) * p.width + block * 128 + lane * 4, row, block, product);
  }
  for (int delta = 16; delta; delta /= 2)
    product += __shfl_down_sync(0xffffffffu, product, delta);
  __shared__ float partial[warps];
  if (!lane) partial[warp] = product;
  __syncthreads();
  if (!threadIdx.x) {
    float total = 0.f;
    CUTLASS_PRAGMA_UNROLL
    for (int w = 0; w < warps; ++w) total += partial[w];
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

// Each lane retains four token rows by eight features. Once the block scale is
// known, transpose 4x4 byte groups in registers and store complete uint4 vectors.
template <int Width>
__device__ __forceinline__ void pack_wgrad_panel(const MegaMoEWgradPanelArgs &p, int operand,
                                                int group, int tile, unsigned *scratch) {
  constexpr int Threads = 256, Groups = Width / 8, Chunks = 32 * Groups / Threads;
  const int tid = threadIdx.x, lane = tid % 32, features = p.features[operand];
  const int expert = p.expert[tile / 2];
  if (unsigned(expert) >= unsigned(p.experts)) return;
  const int begin = p.offsets[expert], end = p.offsets[expert + 1];
  const int first = tile * 128;
  if (begin < 0 || end > p.rows || first < begin || first + 128 > end ||
      (begin & 127) || (end & 127) || first - begin >= p.reduction_rows[expert]) return;
  const int extent = end - begin;
  uint2 words[Chunks][4];
  float scales[Chunks][4], maximum = 1.e-4f;
  CUTLASS_PRAGMA_UNROLL
  for (int k = 0; k < Chunks; ++k) {
    const int id = k * Threads + tid, row = tile * 128 + 4 * (id / Groups);
    const int col = group * Width + (id % Groups) * 8;
    const float4 sf = *reinterpret_cast<const float4 *>(
        p.row_scale[operand] + int64_t(group * Width / 128) * p.rows + row);
    __builtin_memcpy(scales[k], &sf, sizeof(sf));
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      uint2 v = *reinterpret_cast<const uint2 *>(
          p.input[operand] + int64_t(row + j) * features + col);
      words[k][j] = v;
      unsigned peak = max(maxcode(v.x), maxcode(v.y));
      maximum = fmaxf(maximum, f16(halves(peak)) * fabsf(scales[k][j]));
    }
  }

  unsigned bits = __reduce_max_sync(0xffffffffu, __float_as_uint(maximum));
  if (!lane) scratch[tid / 32] = bits;
  __syncthreads();
  bits = __reduce_max_sync(0xffffffffu, lane < Threads / 32 ? scratch[lane] : 0u);
  float scale;
  asm("ppu.div.full.f32 %0,%1,%2;" : "=f"(scale) : "f"(__uint_as_float(bits)), "f"(448.f));
  const float reciprocal = __ppu_rcpf(scale);
  if (!tid) {
    const int groups = features / Width;
    const int64_t index = Width == 64 ? int64_t(tile) * groups + group
        : int64_t(begin / 128) * groups + group * (extent / 128) + tile - begin / 128;
    p.column_scale[operand][index] = scale;
  }
  __syncthreads();

  auto *out = p.output[operand] + int64_t(begin) * features + int64_t(group * Width) * extent +
              tile * 128 - begin;
  CUTLASS_PRAGMA_UNROLL
  for (int k = 0; k < Chunks; ++k) {
    const int id = k * Threads + tid, row_group = id / Groups, c = (id % Groups) * 8;
    CUTLASS_PRAGMA_UNROLL
    for (int pair = 0; pair < 2; ++pair) {
      unsigned packed[4];
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j)
        packed[j] = requantize_word(pair ? words[k][j].y : words[k][j].x, scales[k][j], reciprocal);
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

extern "C" __global__ __launch_bounds__(256)
void nvte_mega_moe_fp8_wgrad_panels(transformer_engine::rtc::MegaMoEWgradPanelArgs p) {
  extern __shared__ __align__(128) unsigned scratch[];
  using transformer_engine::rtc::fp8::pack_wgrad_panel;
  const int a2 = p.features[0] / 64, a1 = p.features[1] / 64;
  const int group = blockIdx.x, tile = blockIdx.y;
  if (group < a2) pack_wgrad_panel<64>(p, 0, group, tile, scratch);
  else if (group < a2 + a1) pack_wgrad_panel<64>(p, 1, group - a2, tile, scratch);
  else pack_wgrad_panel<128>(p, 2, group - a2 - a1, tile, scratch);
}
#endif  // NVTE_MOE_FP8_WGRAD_PANELS

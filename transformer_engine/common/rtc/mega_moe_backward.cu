/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#if TRAIN_LUT_GRAD
#include "cutlass/bfloat16.h"

// One 128-thread group per owner row. The hot table covers both signs of the
// BF16 magnitudes [2^-24, 256). Keep the full table for tails and special values.
namespace {
constexpr int kActivationThreads = TRAIN_SITU ? 1024 : 512;
constexpr int kHotElements = (TRAIN_SITU ? 3 : 1) * 8192;
struct alignas(16) ActivationPack {
  uint16_t bits[8];
};

__device__ __forceinline__ int activation_index(unsigned bits) {
  return static_cast<int>(bits & 32767) - 0x3380 + static_cast<int>((bits & 32768) >> 3);
}
}  // namespace

extern "C" __global__ __launch_bounds__(kActivationThreads) void TRAIN_KERNEL(
    const ActivationPack *__restrict__ z, const float *__restrict__ prob,
    const ActivationPack *__restrict__ dh, ActivationPack *__restrict__ dz, float *__restrict__ dp,
    int rows, const float *__restrict__ table) {
  extern __shared__ float hot[];
  __shared__ float sums[2][32];
  constexpr int width = 3072 / 8;
  for (int i = threadIdx.x; i < kHotElements; i += kActivationThreads) hot[i] = table[i];
  const int group = threadIdx.x / 128, lane = threadIdx.x % 128;
  const float *full = table + kHotElements;
  __syncthreads();
  // The reduction barrier also retires reads from the preceding bank.
  // Alternate banks so the next rows can start without a second barrier.
  constexpr int batch = kActivationThreads / 128;
  int bank = 0;
  for (int first = blockIdx.x * batch; first < rows; first += gridDim.x * batch, bank ^= 1) {
    const int row = first + group;
    float sum = 0.f;
    if (row < rows) {
      const float p = prob[row];
#if TRAIN_SITU
#pragma unroll 1
#else
#pragma unroll
#endif
      for (int base = lane; base < width; base += 128) {
        const int index = row * 2 * width + base;
        auto g = z[index], u = z[index + width], grad = dh[row * width + base];
        ActivationPack dg, du;
#if TRAIN_SITU
        // One range check covers the entire vector. Unsigned underflow also
        // selects the full table, including for zero and subnormal magnitudes.
        unsigned range = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          range |= (g.bits[j] & 32767u) - 0x3380u;
          range |= (u.bits[j] & 32767u) - 0x3380u;
        }
        const bool cached = range < 4096u;
#endif
        float h0, d0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const unsigned x = g.bits[j], y = u.bits[j];
          const int ix = activation_index(x);
#if TRAIN_SITU
          const int iy = activation_index(y);
          const float s = cached ? hot[ix] : full[x];
          const float t = cached ? hot[8192 + ix] : full[65536 + x];
          const float v = cached ? hot[16384 + iy] : full[131072 + y];
          // Issue the three table reads before expanding the incoming BF16 gradient.
          const float d = __uint_as_float(unsigned(grad.bits[j]) << 16);
          const float a = 4.f * t, b = 25.f * v, scaled = d * p;
          dg.bits[j] = cutlass::bfloat16_t(scaled * b * s * (1.f - t * t + a * (1.f - s))).raw();
          du.bits[j] = cutlass::bfloat16_t(scaled * (a * s) * (1.f - v * v)).raw();
          const float h = a * s * b;
#else
          const float d = __uint_as_float(unsigned(grad.bits[j]) << 16);
          const float s = (x & 32767u) - 0x3380u < 4096u ? hot[ix] : full[x];
          const float gate = __uint_as_float(x << 16), up = __uint_as_float(y << 16);
          const float scaled = d * p;
          dg.bits[j] = cutlass::bfloat16_t(scaled * up * s * (1.f + gate * (1.f - s))).raw();
          du.bits[j] = cutlass::bfloat16_t(scaled * (gate * s)).raw();
          const float h = gate * s * up;
#endif
          // Preserve the first pair's contraction and the subsequent left fold
          // in _accumulate_grad_1024. Reversing the first FMA changes dP.
          if (base < 128 && j == 0) {
            d0 = d;
            h0 = h;
          } else if (base < 128 && j == 1) {
            sum = __fmaf_rn(d0, h0, __fmul_rn(d, h));
          } else {
            sum = __fmaf_rn(d, h, sum);
          }
        }
        dz[index] = dg;
        dz[index + width] = du;
      }
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (!(lane & 31)) sums[bank][threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < batch && first + threadIdx.x < rows) {
      const auto *w = sums[bank] + 4 * threadIdx.x;
      dp[first + threadIdx.x] = (w[0] + w[2]) + (w[1] + w[3]);
    }
  }
}
#elif TRAIN_SITU_POINTWISE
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
        __ppu_global_store_bulk_b32x4(out + pos + width,
                                      __builtin_bit_cast(uint4, convert(second)));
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
#include "mega_moe_device.cuh"

namespace {

using namespace transformer_engine::rtc::mega_moe;

union alignas(32) Tiles {
  struct {
    unsigned short lhs[kRows * kDepth];
    unsigned short rhs[kDepth * kColumns];
  } operands;
  float result[kRows * kColumns];
};

// Dgrad multiplies dY [routes,O] by W [O,I]. Wgrad uses the same MMA
// shape, with dY transposed while staging, and reduces over one expert's routes.
template <bool Wgrad>
__device__ void grouped_grad(const Element* dy, const Element* x, const int* offsets,
                             const long long* table, Element* dx, int rows, int out_width,
                             int in_width, int experts, int table_group, Tiles& shared) {
  const long long out_tiles = (out_width + kRows - 1LL) / kRows;
  const long long row_tiles = Wgrad ? out_tiles * experts : (rows + kRows - 1LL) / kRows + experts;
  const long long col_tiles = (in_width + kColumns - 1LL) / kColumns;
  const int warp_col = (threadIdx.x / kWarpThreads) * kWarpTile;
  for (long long tile = blockIdx.x; tile < row_tiles * col_tiles; tile += gridDim.x) {
    const long long row_tile = tile / col_tiles;
    const long long col = (tile % col_tiles) * kColumns;
    const int expert = Wgrad ? static_cast<int>(row_tile / out_tiles)
                             : expert_for_tile(row_tile, offsets, rows, experts);
    const int begin = route_offset(offsets, expert, rows);
    const int end = route_offset(offsets, expert + 1, rows);
    const long long row =
        Wgrad ? (row_tile % out_tiles) * kRows : first_route_in_tile(row_tile, expert, begin);
    const int row_end = Wgrad ? out_width : end;
    if (row < 0 || row >= row_end) continue;
    const int k_begin = Wgrad ? begin : 0;
    const int k_end = Wgrad ? end : out_width;
    auto* expert_ptr =
        reinterpret_cast<Element*>(table[static_cast<long long>(table_group) * experts + expert]);
    const Element* rhs = Wgrad ? x : expert_ptr;
    Element* dst = Wgrad ? expert_ptr : dx;
    auto* a = reinterpret_cast<Element*>(shared.operands.lhs);
    auto* b = reinterpret_cast<Element*>(shared.operands.rhs);
    Accumulator acc;
    wmma::fill_fragment(acc, 0.f);
    for (long long k = k_begin; k < k_end; k += kDepth) {
      for (int i = threadIdx.x; i < kRows * kDepth; i += kThreads) {
        if constexpr (Wgrad) {
          const int rk = i / kRows, rm = i % kRows;
          a[rm * kDepth + rk] = k + rk < k_end && row + rm < row_end
                                    ? dy[(k + rk) * out_width + row + rm]
                                    : round_element(0.f);
        } else {
          const int rm = i / kDepth, rk = i % kDepth;
          a[i] = row + rm < row_end && k + rk < k_end ? dy[(row + rm) * out_width + k + rk]
                                                      : round_element(0.f);
        }
      }
      for (int i = threadIdx.x; i < kDepth * kColumns; i += kThreads) {
        const long long rk = k + i / kColumns, rn = col + i % kColumns;
        b[i] = rk < k_end && rn < in_width ? rhs[rk * in_width + rn] : round_element(0.f);
      }
      __syncthreads();
#pragma unroll
      for (int kk = 0; kk < kDepth; kk += kWarpTile) {
        MatrixA af;
        MatrixB<wmma::row_major> bf;
        wmma::load_matrix_sync(af, a + kk, kDepth);
        wmma::load_matrix_sync(bf, b + kk * kColumns + warp_col, kColumns);
        wmma::mma_sync(acc, af, bf, acc);
      }
      __syncthreads();
    }
    // Each weight tile has one owner, including the zero result of an empty expert.
    wmma::store_matrix_sync(shared.result + warp_col, acc, kColumns, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < kRows * kColumns; i += kThreads) {
      const long long rm = row + i / kColumns, rn = col + i % kColumns;
      if (rm < row_end && rn < in_width) dst[rm * in_width + rn] = round_element(shared.result[i]);
    }
    __syncthreads();
  }
}

__device__ float warp_sum(float val) {
#pragma unroll
  for (int step = kWarpThreads / 2; step; step /= 2) val += __shfl_down_sync(0xffffffff, val, step);
  return val;
}

}  // namespace

extern "C" __global__ __launch_bounds__(kThreads) void nvte_mega_moe_dgrad(
    const void* dy, const int* offsets, const long long* table, void* dx, int rows, int out_width,
    int in_width, int experts, int table_group) {
  __shared__ Tiles shared;
  grouped_grad<false>(static_cast<const Element*>(dy), nullptr, offsets, table,
                      static_cast<Element*>(dx), rows, out_width, in_width, experts, table_group,
                      shared);
}

extern "C" __global__ __launch_bounds__(kThreads) void nvte_mega_moe_wgrad(
    const void* dy, const void* x, const int* offsets, const long long* table, int rows,
    int out_width, int in_width, int experts, int table_group) {
  __shared__ Tiles shared;
  grouped_grad<true>(static_cast<const Element*>(dy), static_cast<const Element*>(x), offsets,
                     table, nullptr, rows, out_width, in_width, experts, table_group, shared);
}

extern "C" __global__ __launch_bounds__(kThreads) void nvte_mega_moe_swiglu_backward(
    const void* dact_ptr, const void* projection_ptr, const float* probs, void* dprojection_ptr,
    float* dp, void* activation_ptr, int rows, int intermediate) {
  const auto* dact = static_cast<const Element*>(dact_ptr);
  const auto* projection = static_cast<const Element*>(projection_ptr);
  auto* dprojection = static_cast<Element*>(dprojection_ptr);
  __shared__ float partial[kThreads / kWarpThreads];
  for (long long row = blockIdx.x; row < rows; row += gridDim.x) {
    float sum = 0.f;
    const float prob = probs[row];
    const long long base = row * intermediate;
    for (long long i = threadIdx.x; i < intermediate; i += kThreads) {
      const long long gate_pos = 2 * base + i, up_pos = gate_pos + intermediate;
      const float gate = promote(projection[gate_pos]), up = promote(projection[up_pos]);
      const float dh = promote(dact[base + i]);
      const float sigmoid = 1.f / (1.f + expf(-gate));
      const float silu = gate * sigmoid;
      if (activation_ptr != nullptr)
        static_cast<Element*>(activation_ptr)[base + i] =
            round_element((gate / (1.f + expf(-gate))) * up * prob);
      sum += dh * (silu * up);
      const float scaled = dh * prob;
      dprojection[gate_pos] = round_element(scaled * up * sigmoid * (1.f + gate * (1.f - sigmoid)));
      dprojection[up_pos] = round_element(scaled * silu);
    }
    sum = warp_sum(sum);
    const int lane = threadIdx.x % kWarpThreads;
    if (lane == 0) partial[threadIdx.x / kWarpThreads] = sum;
    __syncthreads();
    if (threadIdx.x < kWarpThreads) {
      sum = warp_sum(lane < kThreads / kWarpThreads ? partial[lane] : 0.f);
      if (lane == 0) dp[row] = sum;
    }
    __syncthreads();
  }
}
#endif  // TRAIN_LUT_GRAD

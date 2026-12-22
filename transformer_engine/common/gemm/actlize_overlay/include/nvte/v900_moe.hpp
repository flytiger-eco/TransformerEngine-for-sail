// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.

// V900 MXFP8, 256-token panels per expert. Compile with NVRTC for the EP8 fast path.
#pragma once
#define NVTE_GG_ARCH 90
#define NVTE_GG_DTYPE 2
#define NVTE_GG_TMA 1
#define NVTE_GG_MX_TMA 1
#define NVTE_GG_TRANS_A 0
#define NVTE_GG_TRANS_B 1
#define NVTE_GG_COMMON_M 0
#define NVTE_GG_COMMON_N 0
#define NVTE_GG_COMMON_K 0
#define NVTE_GG_VECTOR_MODE 3
#define NVTE_GG_SHORT_WGRAD 0
#define NVTE_GG_GROUPED_TENSOR 0
#define NVTE_GG_PACK_B_SCALES 0
#define NVTE_GG_DUAL_M 0
#define NVTE_GG_STAGES 4
#include <cuda_fp8.h>

#include <nvte/v900.hpp>
using namespace transformer_engine::v900;
using B = __nv_bfloat16;
using U = uint64_t;
using PG = Gemm<false, true, 2, false, 256, 128, 4, false, true>;
// One cooperative launch per direction. All six GEMMs use K-contiguous
// operands, K32 scales and the same four-stage shared/shared MMA pipeline.
struct alignas(64) Maps {
  char map[8][128];
};

// By-value launch ABI shared with _mega_moe_mx_rtc.py. When packing,
// weights holds master pointers. In backward it holds both dW destinations.
struct Args {
  U peers[8], weights[224];
  U lr_bits, route, tiles, offsets, prob, rows, cap, k, rank, experts, input, data, sa, sb, out,
      src, src_sf, dest, sync, z, dh, act, act_sf, act_col, act_csf, w1_sf, w2_sf, sums, dp, cx,
      csx, cdy, csdy, cy, csy;
};
static_assert(sizeof(Args) == 267 * sizeof(U));

#if NVTE_MOE_KIMI
constexpr int H = 3584, I = 3072, Top = 16;
#else
constexpr int H = 5120, I = 2304, Top = 6;
#endif
using Byte = unsigned char;
__device__ __forceinline__ void flush() {
  __syncwarp();
  if ((threadIdx.x & 31) == 0) __ppu_threadfence_system_uncache();
}
__device__ __forceinline__ int scale_off(int row, int c, int k) {
  return ((row >> 7) * (k >> 7) + (c >> 7)) * 512 + ((row & 31) * 4 + ((row >> 5) & 3)) * 4 +
         ((c >> 5) & 3);
}
__device__ __forceinline__ Byte exponent(float mx) {
  uint16_t e;
  float f = mx * (1.f / 448.f);
  asm volatile("cvt.rp.satfinite.ue8m0x2.f32 %0, 0.0, %1;" : "=h"(e) : "f"(f));
  return static_cast<Byte>(e);
}
__device__ __forceinline__ U encode8(uint4 val, Byte& exp) {
  const B* x = reinterpret_cast<B*>(&val);
  float mx = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(static_cast<float>(x[j])));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
  exp = exponent(mx);
  // Match the dense BF16 quantizer for special E8M0 exponents.
  const unsigned bits = (254u - static_cast<unsigned>(exp)) << 23;
  const float scale = __uint_as_float(exp == 255 ? 0x7fffffffu : exp == 254 ? 0x400000u : bits);
  U data = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 v =
        make_float2(static_cast<float>(x[2 * j]) * scale, static_cast<float>(x[2 * j + 1]) * scale);
    (reinterpret_cast<uint16_t*>(&data))[j] =
        __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
  }
  return data;
}
// One 64x128 BF16 read feeds two independent K32 reductions. The shared tile
// holds the rounded BF16 values, never the first orientation's FP8 output.
extern "C" __global__ __launch_bounds__(128) void mx_weight_nt(const __grid_constant__ Args a,
                                                               const __grid_constant__ Maps maps) {
  constexpr int pitch = 136;
  __shared__ __align__(16) B tile[64][pitch];
  const int m = a.rows, n = a.k;
  const int panel = blockIdx.x / 2;
  const int group = panel / ((m / 128) * (n / 128));
  const int r = (panel / (n / 128) % (m / 128)) * 128 + (blockIdx.x % 2) * 64;
  const int c = (panel % (n / 128)) * 128;
  const U base = U(group) * m * n;
  const int lane = threadIdx.x % 32;
  auto* w = reinterpret_cast<uint4*>(a.weights[group]);
#pragma unroll
  for (int t = threadIdx.x; t < 64 * 16; t += 128) {
    const int i = t / 16, j = (t % 16) * 8;
    const int offset = (r + i) * n + c + j;
    uint4 v = __ldcg(w + offset / 8);
    // Optional BF16 SGD at a step boundary. Both orientations consume
    // the very same rounded update as the stored master.
    if (a.input) {
      auto g = __ldcg(reinterpret_cast<const uint4*>(a.input) + (base + offset) / 8);
      const float lr = __uint_as_float(unsigned(a.lr_bits));
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        auto& x = reinterpret_cast<B*>(&v)[j];
        x = B(__fmaf_rn(-lr, float(reinterpret_cast<const B*>(&g)[j]), float(x)));
      }
      __stcg(w + offset / 8, v);
    }
    Byte e;
    reinterpret_cast<U*>(a.data)[(base + offset) / 8] = encode8(v, e);
    if (j % 32 == 0) reinterpret_cast<Byte*>(a.sa)[base / 32 + scale_off(r + i, c + j, n)] = e;
    *reinterpret_cast<uint4*>(&tile[i][j]) = v;
  }
  __syncthreads();
#pragma unroll
  for (int t = threadIdx.x; t < 64 * 16; t += 128) {
    // Four 8x8 submatrices. Adjacent lanes in a quad own consecutive
    // groups of eight BF16s from the same column of the master weight.
    const int x = (t / 32 % 2) * 32, y = (t / 64) * 8;
    const int row = x + lane / 8 * 2 + (lane % 8 / 2) * 8 + lane % 2;
    const unsigned ptr = static_cast<unsigned>(__cvta_generic_to_shared(&tile[row][y]));
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(ptr)
                 : "memory");
    const int i = x + lane % 4 * 8, j = y + lane / 4;
    Byte e;
    reinterpret_cast<U*>(a.out)[(base + (c + j) * m + r + i) / 8] = encode8(v, e);
    if (i % 32 == 0) reinterpret_cast<Byte*>(a.sb)[base / 32 + scale_off(c + j, r + i, m)] = e;
  }
}

__device__ __forceinline__ void grid_sync(int* signal) {
  __threadfence_system();
  flush();
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(signal, 1);
    int v;
    do {
      asm volatile("ppu.ld.acquire.sys.b32 %0, [%1];" : "=r"(v) : "l"(signal) : "memory");
    } while (v < int(gridDim.x));
  }
  __syncthreads();
}

__device__ __forceinline__ int warp_id() { return (blockIdx.x * blockDim.x + threadIdx.x) / 32; }
__device__ __forceinline__ int warp_count() { return gridDim.x * (blockDim.x / 32); }

#include <nvte/v900_moe_swiglu.hpp>

// Cooperative 32-row tiles. A warp reads consecutive chunks of one
// source row and writes them in the final expert order for both quantizers.
__device__ __forceinline__ void pull_bf16(const Args& a, char* smem) {
  constexpr int stride = H == 3584 ? 1792 : 1280;
  // Eight extra BF16s shift the bank index between successive rows.
  constexpr int pitch = stride + 8;
  constexpr int parts = H / stride;
  static_assert(H % stride == 0 && stride % 256 == 0);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
  // encode() uses the first 32x9 words of each warp for its transpose.
  constexpr int scratch = 12 * 32 * 9 * sizeof(unsigned);
  static_assert(scratch + 32 * pitch * sizeof(B) <= PG::SharedStorageSize);
  auto* tile = reinterpret_cast<B*>(smem + scratch);
  for (int task = blockIdx.x; task < int(a.rows) / 32 * parts; task += gridDim.x) {
    const int y = task / parts * 32, x = task % parts * stride;
    for (int r = warp; r < 32; r += warps) {
      const auto key = reinterpret_cast<const int64_t*>(a.route)[y + r];
      const int peer = key < 0 ? int(a.rank) : int(key >> 32);
      const int slot = key < 0 ? 0 : int(unsigned(key));
      const U base = a.peers[peer];
      if (x == 0 && lane == 0) {
        const int64_t dst = base + (a.cap + slot) * H * sizeof(B);
        reinterpret_cast<int64_t*>(a.dest)[y + r] =
            key < 0 ? 0 : (peer == int(a.rank) ? -dst : dst);
      }
      const auto* src = reinterpret_cast<const B*>(base) + U(slot / Top) * H + x;
      uint4 v[stride / 256]{};
      if (key >= 0 && peer != int(a.rank)) {
#pragma unroll
        for (int j = 0; j < stride / 256; ++j) v[j] = __ppu_remote_load_bulk_b32x4(src + j * 256);
      } else if (key >= 0) {
#pragma unroll
        for (int j = 0; j < stride / 256; ++j) v[j] = __ppu_global_ldcg_bulk_b32x4(src + j * 256);
      }
#pragma unroll
      for (int j = 0; j < stride / 256; ++j) {
        auto* dst = reinterpret_cast<unsigned*>(tile + r * pitch + j * 256) + lane;
        dst[0] = v[j].x;
        dst[32] = v[j].y;
        dst[64] = v[j].z;
        dst[96] = v[j].w;
      }
    }
    __syncthreads();
    for (int j = warp * 32; j < stride; j += warps * 32) {
      uint4 in[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int off = (lane / 4 * 4 + i) * pitch + j + lane % 4 * 8;
        in[i] = *reinterpret_cast<const uint4*>(tile + off);
      }
      moe_swiglu::encode<H, true>(a, smem, x + j, y, in);
    }
    __syncthreads();
  }
}

// TMA descriptors cover all experts. Only the producer shifts the N
// coordinate to select the expert weight. Consumers see a single matrix.
template <int N, int K, bool Scatter, bool Back>
__device__ __forceinline__ void project(const Args& a, const Maps& maps, char* smem) {
  PG::start_tma(smem);
  unsigned cursor = 0;
  NativeExpert e{};
  e.m = a.rows;
  e.n = N;
  e.k = K;
  e.alpha = 1;
  e.d = Scatter ? a.dest : (Back ? a.dh : a.z);
  constexpr int map = Scatter ? 2 : 0;
  constexpr int mode = Scatter ? PG::PeerMatrixStore : 3;
  const ScalePair sf{Scatter ? a.act_sf : a.src_sf, Scatter ? a.w2_sf : a.w1_sf};
  if (threadIdx.x <= 256) {
    for (int j = blockIdx.x; j < (e.m / 256) * (N / 128); j += gridDim.x) {
      int m = j / (N / 128) * 256, n = j % (N / 128) * 128;
      if (threadIdx.x == 256) n += reinterpret_cast<const int*>(a.tiles)[m / 256] * N;
      PG::tma_tile<false, mode, true, int, Back>(e, m, n, smem, cursor, maps.map[map],
                                                 maps.map[map + 1], 0, sf);
    }
  }
}

template <int M, int N, bool Second>
__device__ __forceinline__ void wgrad(const Args& a, const Maps& maps, char* smem) {
  using WG = Gemm<false, true, 2, NVTE_MOE_ACCUMULATE, 256, 128, 4, false, true, false>;
  WG::start_tma(smem);
  unsigned cursor = 0;
  constexpr int map = Second ? 6 : 4;
  constexpr int panels = (M / 256) * (N / 128);
  const int* offsets = reinterpret_cast<const int*>(a.offsets);
  if (threadIdx.x <= 256) {
    for (int j = blockIdx.x; j < int(a.experts) * panels; j += gridDim.x) {
      int g = j / panels, base = offsets[g];
      int m = j % panels / (N / 128) * 256, n = j % (N / 128) * 128;
      NativeExpert e{};
      e.m = M;
      e.n = N;
      e.k = offsets[g + 1] - base;
      e.alpha = 1;
      e.d = a.weights[g + (Second ? a.experts : 0)];
      if (!e.k) {
        // An empty expert contributes nothing to main_grad.
        if constexpr (!NVTE_MOE_ACCUMULATE) {
          if (threadIdx.x < 256) {
            auto* dst = reinterpret_cast<uint4*>(e.d) + (m + threadIdx.x) * N / 8 + n / 8;
            for (int i = 0; i < 16; i++) dst[i] = make_uint4(0, 0, 0, 0);
          }
        }
        continue;
      }
      if constexpr (NVTE_MOE_ACCUMULATE) {
        e.c = e.d;
        e.beta = 1.f;
      }
      ScalePair sf{(Second ? a.csdy : a.act_csf) + U(base) * M / 32,
                   (Second ? a.csy : a.csx) + U(base) * N / 32};
      WG::template tma_tile<false, 3, true>(e, m, n, smem, cursor, maps.map[map], maps.map[map + 1],
                                            base, sf);
    }
  }
}

#if NVTE_MOE_BACKWARD
extern "C" __global__ __launch_bounds__(384, 1) void nvte_mega_moe_bwd(
    const __grid_constant__ Args a, const __grid_constant__ Maps maps) {
  extern __shared__ __align__(1024) char smem[];
  auto* sync = reinterpret_cast<int*>(a.sync);
  pull_bf16(a, smem);
  grid_sync(sync);
  project<I, H, false, true>(a, maps, smem);
  grid_sync(sync + 1);
  moe_swiglu::backward(a, smem);
  grid_sync(sync + 2);
  project<H, 2 * I, true, true>(a, maps, smem);
  grid_sync(sync + 3);
  moe_swiglu::reduce_prob(a);
  grid_sync(sync + 4);
  wgrad<2 * I, H, false>(a, maps, smem);
  grid_sync(sync + 5);
  wgrad<H, I, true>(a, maps, smem);
}
#else
extern "C" __global__ __launch_bounds__(384, 1) void nvte_mega_moe_fwd(
    const __grid_constant__ Args a, const __grid_constant__ Maps maps) {
  extern __shared__ __align__(1024) char smem[];
  auto* sync = reinterpret_cast<int*>(a.sync);
  pull_bf16(a, smem);
  grid_sync(sync);
  project<2 * I, H, false, false>(a, maps, smem);
  grid_sync(sync + 1);
  moe_swiglu::forward(a, smem);
  grid_sync(sync + 2);
  project<H, I, true, false>(a, maps, smem);
  __syncthreads();
  flush();
}
#endif

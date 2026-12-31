/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <transformer_engine/mhc.h>

namespace {
using U = unsigned;
using B = __nv_bfloat162;
constexpr int D = 20480;
constexpr int W = 4;
struct Frag {
  U v[4];
};
struct Acc {
  float v[8];
};

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
__device__ __forceinline__ void mma(Acc &c, Frag a, Frag b) {
  asm volatile(
      "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3]), "+f"(c.v[4]), "+f"(c.v[5]),
        "+f"(c.v[6]), "+f"(c.v[7])
      : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]),
        "r"(b.v[3]));
}

__device__ __forceinline__ U bits(B x) { return reinterpret_cast<U &>(x); }
__device__ __forceinline__ void split(float x, float y, U &h, U &l) {
  B hi = __floats2bfloat162_rn(x, y);
  float2 f = __bfloat1622float2(hi);
  h = bits(hi);
  l = bits(__floats2bfloat162_rn(x - f.x, y - f.y));
}

__device__ __forceinline__ Frag trans(const U *ptr) {
  Frag f;
  U addr = __cvta_generic_to_shared(ptr);
  asm volatile(
      "ppu.tc02.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
      "{%0,%1,%2,%3}, [%4];\n"
      : "=r"(f.v[0]), "=r"(f.v[1]), "=r"(f.v[2]), "=r"(f.v[3])
      : "r"(addr)
      : "memory");
  return f;
}

__device__ __forceinline__ B combine(float p, float q, B x, float a, B res, B agg) {
  float2 xx = __bfloat1622float2(x);
  // Keep the product rounded separately. FMA changes BF16 ties in the RMS correction.
  B dx = __floats2bfloat162_rn(p + __fmul_rn(a, xx.x), q + __fmul_rn(a, xx.y));
  return __hadd2(__hadd2(res, agg), dx);
}
#endif

struct alignas(16) Vec {
  B p[4];
};
constexpr int STRIPE = D / (16 * W);

__global__ void mhc_bwd(const B *__restrict__ x, const float *__restrict__ w,
                        const float *__restrict__ g, const float *__restrict__ a,
                        const B *__restrict__ res, const B *__restrict__ agg, B *__restrict__ out,
                        float *__restrict__ dw, int n) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int r = lane / 4, c = (lane % 4) * 2;
  // CTA 0..319 own dW stripes. The other CTAs produce the final input
  // gradient independently. No scratch dX, atomic reduction or grid barrier.
  if (blockIdx.x < STRIPE) {
    __shared__ U gs[2][64][16];
    __shared__ U xs[64][32];
    int col = blockIdx.x * 64;
    Acc dwacc[2] = {};
#pragma unroll 1
    for (int i = 0; i < n; i += 64) {
      int row = threadIdx.x / 2;
      int sub = (threadIdx.x % 2) * 4;
      float4 gv[3];
      uint4 xv[4];
#pragma unroll
      for (int j = 0; j < 3; ++j)
        gv[j] = *reinterpret_cast<const float4 *>(g + (i + row) * 24 + sub + j * 8);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int offset = (i + j * 16 + threadIdx.x / 8) * D + col + threadIdx.x % 8 * 8;
        xv[j] = *reinterpret_cast<const uint4 *>(x + offset / 2);
      }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // Swizzle 16-byte segments to avoid bank conflicts on transposed loads.
        int xr = j * 16 + threadIdx.x / 8;
        int xc = (threadIdx.x % 8 ^ (xr % 8)) * 4;
        *reinterpret_cast<uint4 *>(&xs[xr][xc]) = xv[j];
        float4 v = j < 3 ? gv[j] : make_float4(0, 0, 0, 0);
        uint2 h, l;
        split(v.x, v.y, h.x, l.x);
        split(v.z, v.w, h.y, l.y);
        *reinterpret_cast<uint2 *>(&gs[0][row][(j * 4 + sub / 2) ^ ((row / 2 % 4) * 4)]) = l;
        *reinterpret_cast<uint2 *>(&gs[1][row][(j * 4 + sub / 2) ^ ((row / 2 % 4) * 4)]) = h;
      }
      __syncthreads();
      Frag xt[4];
#pragma unroll
      for (int t = 0; t < 4; t++) {
        int rr = t * 16 + (lane & 15);
        xt[t] = trans(&xs[rr][(warp * 8 + lane / 16 * 4) ^ ((rr % 8) * 4)]);
      }
#pragma unroll
      // Process all four low-part tiles before any high part, per 64 tokens.
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int t = 0; t < 4; t++) {
#pragma unroll
          for (int k = 0; k < 2; k++) {
            int rr = t * 16 + (lane & 7) + lane / 16 * 8;
            int cc = (k * 8 + (lane & 8) / 2) ^ ((rr / 2 % 4) * 4);
            mma(dwacc[k], trans(&gs[h][rr][cc]), xt[t]);
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < 2; k++) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        int row = k * 16 + r + (j % 2) * 8;
        int d = col + warp * 16 + c + (j / 2) * 8;
        if (row < 24) {
          *reinterpret_cast<float2 *>(dw + row * D + d) =
              make_float2(dwacc[k].v[2 * j], dwacc[k].v[2 * j + 1]);
        }
      }
    }
    return;
  }
  // Each remaining CTA handles 64 tokens x 64 columns. Interleave the
  // columns of four MMAs so each lane loads and stores eight adjacent BF16s.
  int block = blockIdx.x - STRIPE;
  int base = block / STRIPE * 64 + warp * 16;
  int col = block % STRIPE * 64;
  __shared__ U ws[2][4][32][8];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int wr = threadIdx.x / 8 + j * 16;
    int wc = threadIdx.x % 8;
    int sw = wc ^ (wr & 4);
    const float4 *p = reinterpret_cast<const float4 *>(w + min(wr, 23) * D + col + wc * 8);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      float4 z = wr < 24 ? p[m] : make_float4(0, 0, 0, 0);
      split(z.x, z.y, ws[0][2 * m][wr][sw], ws[1][2 * m][wr][sw]);
      split(z.z, z.w, ws[0][2 * m + 1][wr][sw], ws[1][2 * m + 1][wr][sw]);
    }
  }
  Frag gh[2], gl[2];
  Vec xx[4], rr[4], aa[4], yy[4];
  float rms[2] = {a[base + r], a[base + r + 8]};
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int row = base + r + (j % 2) * 8;
    int d = c + (j / 2) * 8;
    int idx = (row * D + col + d * 4) / 2;
    xx[j] = *reinterpret_cast<const Vec *>(x + idx);
    rr[j] = *reinterpret_cast<const Vec *>(res + idx);
    aa[j] = *reinterpret_cast<const Vec *>(agg + idx);
#pragma unroll
    for (int k = 0; k < 2; k++) {
      int off = k * 16 + d;
      float2 f =
          off < 24 ? *reinterpret_cast<const float2 *>(g + row * 24 + off) : make_float2(0.f, 0.f);
      split(f.x, f.y, gh[k].v[j], gl[k].v[j]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    Frag wf[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int k = 0; k < 2; k++) {
        int rr = k * 16 + (lane & 15);
        wf[h][k] = trans(&ws[h][m][rr][(lane / 16 * 4) ^ (lane & 4)]);
      }
    }
    Frag *wh = wf[0], *wl = wf[1];
    Acc dx = {};
    mma(dx, gl[0], wh[0]);
    mma(dx, gl[1], wh[1]);
    mma(dx, gh[0], wl[0]);
    mma(dx, gh[1], wl[1]);
    mma(dx, gh[0], wh[0]);
    mma(dx, gh[1], wh[1]);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      yy[j].p[m] =
          combine(dx.v[j * 2], dx.v[j * 2 + 1], xx[j].p[m], rms[j % 2], rr[j].p[m], aa[j].p[m]);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int row = base + r + (j % 2) * 8;
    int d = c + (j / 2) * 8;
    *reinterpret_cast<Vec *>(out + (row * D + col + d * 4) / 2) = yy[j];
  }
#else
  asm volatile("trap;");
#endif
}
}  // namespace

extern "C" cudaError_t nvte_mhc_projection_backward_check_support(void) {
#if !defined(__HGGC__)
  return cudaErrorNotSupported;
#else
  int device, major, minor;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
  if (status != cudaSuccess) return status;
  if (major != 8 || minor != 9) return cudaErrorNotSupported;
  return cudaSuccess;
#endif
}

extern "C" cudaError_t nvte_mhc_projection_backward(const void *x, const float *w, const float *g,
                                                    const float *a, const void *residual,
                                                    const void *aggregate, void *dx, float *dw,
                                                    int n, cudaStream_t stream) {
  if (n <= 0 || n % 64 || n > 2147483647 / D) return cudaErrorInvalidValue;
  const cudaError_t status = nvte_mhc_projection_backward_check_support();
  if (status != cudaSuccess) return status;
  mhc_bwd<<<STRIPE * (1 + n / 64), 32 * W, 0, stream>>>(
      static_cast<const B *>(x), w, g, a, static_cast<const B *>(residual),
      static_cast<const B *>(aggregate), static_cast<B *>(dx), dw, n);
  return cudaGetLastError();
}

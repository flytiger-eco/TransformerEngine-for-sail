// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.

#pragma once

// Specialization of common/cast/mxfp8/v900_quantize.cu for an expert-tiled
// source. Keep the rounded BF16 activation in registers for both orientations.
namespace moe_swiglu {
// Absolute BF16 magnitudes are ordered as unsigned integers. Ignore NaNs
// like maxNum(x, 0). Adding 127 sets the high bit iff a lane exceeds
// 0x7f80 (infinity), without a carry into its neighbour.
__device__ __forceinline__ unsigned magnitude(unsigned v) {
  unsigned a = v & 0x7fff7fffu;
  unsigned nan = (a + 0x007f007fu) & 0x80008000u;
  return a & ~(nan - (nan >> 15));
}

__device__ __forceinline__ unsigned amax2(unsigned a, unsigned b) {
  unsigned c;
  asm("max.u16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
  return c;
}

__device__ __forceinline__ unsigned scale_pair(float a, float b) {
  unsigned short s;
  asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %2, %1;"
      : "=h"(s)
      : "f"(a * (1.f / 448.f)), "f"(b * (1.f / 448.f)));
  return s;
}

__device__ __forceinline__ float inv(Byte e) {
  return __uint_as_float(e == 255 ? 0x7fffffffu : e == 254 ? 0x400000u : (254u - e) << 23);
}

__device__ __forceinline__ unsigned convert(unsigned v, float s0, float s1) {
  unsigned short out;
  unsigned f = (__float_as_uint(s0) >> 16) | (__float_as_uint(s1) & 0xffff0000u);
  asm("{ .reg.b16 a,b,s,t; .reg.f32 x,y; "
      "mov.b32 {a,b}, %1; mov.b32 {s,t}, %2; "
      "fma.rn.f32.bf16 x, a, s, 0f00000000; "
      "fma.rn.f32.bf16 y, b, t, 0f00000000; "
      "cvt.rn.satfinite.e4m3x2.f32 %0, y, x; }"
      : "=h"(out)
      : "r"(v), "r"(f));
  return out;
}

#if NVTE_MOE_KIMI
// K3 uses smooth caps on both halves instead of the DeepSeek clamp.
__device__ __forceinline__ float tanh_native(float x) {
  asm("tanh.approx.f32 %0, %0;" : "+f"(x));
  return x;
}

struct Capped {
  float gate, up, dg, du;
  __device__ Capped(float g, float u) {
    float s = .5f + .5f * tanh_native(g * .5f);
    float tg = tanh_native(g * .25f), tu = tanh_native(u * .04f);
    gate = 4.f * tg * s;
    up = 25.f * tu;
    dg = s * (1.f - tg * tg) + gate * (1.f - s);
    du = 1.f - tu * tu;
  }
};
#else
// Comparisons preserve NaNs from FC1 in both the activation and routing
// derivative. fminf/fmaxf would silently replace them with a clamp bound.
__device__ __forceinline__ float clamp_gate(float x) { return x > 10.f ? 10.f : x; }
__device__ __forceinline__ float clamp_up(float x) { return x < -10.f ? -10.f : clamp_gate(x); }
#endif

__device__ __forceinline__ uint4 activation(const B* src, float prob) {
  const uint4 gate = *reinterpret_cast<const uint4*>(src);
  const uint4 up = *reinterpret_cast<const uint4*>(src + I);
  uint4 result;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#if NVTE_MOE_KIMI
    Capped f(float(reinterpret_cast<const B*>(&gate)[j]),
             float(reinterpret_cast<const B*>(&up)[j]));
    reinterpret_cast<B*>(&result)[j] = B(prob * f.gate * f.up);
#else
    const float g = clamp_gate(float(reinterpret_cast<const B*>(&gate)[j]));
    const float u = clamp_up(float(reinterpret_cast<const B*>(&up)[j]));
    // Match tl.sigmoid: replacing exp2(log2(e) * x) with __expf(x)
    // changes BF16 ties and, in turn, the two sets of MXFP8 values.
    const float s = __fdividef(1.f, 1.f + exp2f(-g * 1.4426950408889634f));
    reinterpret_cast<B*>(&result)[j] = B(g * s * u * prob);
#endif
  }
  return result;
}

// The gate/up derivatives are rounded once before forming either MX orientation.
__device__ __forceinline__ void derivatives(const B* z, const B* dh, float prob, uint4& dg,
                                            uint4& du, float& partial, bool first) {
  float h0 = 0.f, v0 = 0.f;
  const uint4 gate = *reinterpret_cast<const uint4*>(z);
  const uint4 up = *reinterpret_cast<const uint4*>(z + I);
  const uint4 grad = *reinterpret_cast<const uint4*>(dh);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float a = float(reinterpret_cast<const B*>(&gate)[j]);
    const float b = float(reinterpret_cast<const B*>(&up)[j]);
    const float h = float(reinterpret_cast<const B*>(&grad)[j]);
#if NVTE_MOE_KIMI
    Capped f(a, b);
    reinterpret_cast<B*>(&dg)[j] = B(h * prob * f.up * f.dg);
    reinterpret_cast<B*>(&du)[j] = B(h * prob * f.gate * f.du);
    partial += h * f.gate * f.up;
#else
    const float g = clamp_gate(a), u = clamp_up(b);
    const float sig = __fdividef(1.f, 1.f + exp2f(-g * 1.4426950408889634f));
    const float scaled = h * prob;
    // The first addition contracts the even product with the rounded
    // odd product. Subsequent contributions contract against the sum.
    const float v = g * sig * u;
    if (first && j == 0) {
      h0 = h;
      v0 = v;
    } else if (first && j == 1)
      partial = fmaf(h0, v0, __fmul_rn(h, v));
    else
      partial = fmaf(h, v, partial);
    const float d = scaled * u * sig * fmaf(g, 1.f - sig, 1.f);
    reinterpret_cast<B*>(&dg)[j] = B(a <= 10.f ? d : 0.f);
    reinterpret_cast<B*>(&du)[j] = B(fabsf(b) <= 10.f ? scaled * (g * sig) : 0.f);
#endif
  }
}

template <int cols, bool Input = false>
__device__ __forceinline__ void encode(const Args& args, char* smem, int x0, int y0,
                                       const uint4 (&in)[4]) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int x = x0 + lane % 4 * 8, y = y0 + lane / 4 * 4;
  const int expert = reinterpret_cast<const int*>(args.tiles)[y0 / 256];
  const auto* offsets = reinterpret_cast<const int*>(args.offsets);
  const int first = offsets[expert], height = offsets[expert + 1] - first;
  const int base = first * cols, local_y = y0 - first;
  auto* row = reinterpret_cast<Byte*>(Input ? args.src : args.act);
  auto* sr = reinterpret_cast<Byte*>(Input ? args.src_sf : args.act_sf);
  auto* col =
      reinterpret_cast<Byte*>(Input ? (NVTE_MOE_BACKWARD ? args.cdy : args.cx) : args.act_col);
  auto* sc =
      reinterpret_cast<Byte*>(Input ? (NVTE_MOE_BACKWARD ? args.csdy : args.csx) : args.act_csf);
  const int start = y * cols + x;
  uint4 mag[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 v = in[i];
    mag[i] = make_uint4(magnitude(v.x), magnitude(v.y), magnitude(v.z), magnitude(v.w));
  }

#pragma unroll
  for (int i = 0; i < 4; i++) {
    uint4 v = in[i];
    const uint4 m4 = mag[i];
    unsigned a = amax2(amax2(m4.x, m4.y), amax2(m4.z, m4.w));
    a = amax2(a, __shfl_xor_sync(0xffffffff, a, 1));
    a = amax2(a, __shfl_xor_sync(0xffffffff, a, 2));
    const float m = __uint_as_float(amax2(a, __byte_perm(a, a, 0x1032)) & 0x7fff0000u);
    const Byte e = scale_pair(m, 0);
    const float f = inv(e);
    if ((lane & 3) == 0) {
      const int idx = scale_off(y + i, x, cols);
      sr[idx] = e;
    }
    uint2 packed = make_uint2(convert(v.x, f, f) | (convert(v.y, f, f) << 16),
                              convert(v.z, f, f) | (convert(v.w, f, f) << 16));
    *reinterpret_cast<uint2*>(row + start + i * cols) = packed;
  }

  uint2 result[4] = {};
#pragma unroll
  for (int j = 0; j < 4; j++) {
    unsigned a = reinterpret_cast<unsigned*>(&mag[0])[j];
#pragma unroll
    for (int i = 1; i < 4; i++) a = amax2(a, reinterpret_cast<unsigned*>(&mag[i])[j]);
#pragma unroll
    for (int d = 4; d < 32; d *= 2) a = amax2(a, __shfl_xor_sync(0xffffffff, a, d));
    const unsigned e =
        scale_pair(__uint_as_float((a << 16) & 0x7fff0000u), __uint_as_float(a & 0x7fff0000u));
    if (lane < 4) {
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int c = x + 2 * j + k;
        const int idx = base / 32 + scale_off(c, local_y, height);
        sc[idx] = e >> (8 * k);
      }
    }
    const float s0 = inv(e), s1 = inv(e >> 8);
#pragma unroll
    for (int i = 0; i < 4; i++)
      reinterpret_cast<unsigned*>(&result[i])[j / 2] |=
          convert(reinterpret_cast<const unsigned*>(&in[i])[j], s0, s1) << (16 * (j % 2));
  }

  // Transpose each 4x4 quadrant in registers. Padding the shared
  // pitch lets lanes exchange their packed words before coalesced stores.
  auto* tile = reinterpret_cast<unsigned(*)[32][9]>(smem);
#pragma unroll
  for (int j = 0; j < 2; j++) {
    unsigned a = reinterpret_cast<unsigned*>(&result[0])[j];
    unsigned b = reinterpret_cast<unsigned*>(&result[1])[j];
    unsigned c = reinterpret_cast<unsigned*>(&result[2])[j];
    unsigned d = reinterpret_cast<unsigned*>(&result[3])[j];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      unsigned ab = __byte_perm(a, b, 0x5140 + k * 0x2222);
      unsigned cd = __byte_perm(c, d, 0x5140 + k * 0x2222);
      int r = (lane % 4) * 8 + 4 * j + 2 * k;
      tile[warp][r][lane / 4] = __byte_perm(ab, cd, 0x5410);
      tile[warp][r + 1][lane / 4] = __byte_perm(ab, cd, 0x7632);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = i * 4 + lane / 8;
    const int dst = (x0 + r) * int(args.rows) + y0 + lane % 8 * 4;
    *reinterpret_cast<unsigned*>(col + dst) = tile[warp][r][lane % 8];
  }
  __syncwarp();
}

// One warp per 32 x 32 square. The peer protocol already provides the
// 256-row tile to expert map, including repeated offsets for empty experts.
__device__ __forceinline__ void forward(const Args& args, char* smem) {
  const int lane = threadIdx.x % 32;
  constexpr int tiles = (I / 32);
  for (int j = warp_id(); j < int(args.rows) / 32 * tiles; j += warp_count()) {
    int x0 = j % tiles * 32, y0 = j / tiles * 32;
    const int x = x0 + lane % 4 * 8, y = y0 + lane / 4 * 4;
    const auto* gate = reinterpret_cast<const B*>(args.z);
    const auto* probs = reinterpret_cast<const float*>(args.prob);
    uint4 in[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) in[i] = activation(gate + U(y + i) * (2 * I) + x, probs[y + i]);

    encode<I>(args, smem, x0, y0, in);
  }
}
__device__ __forceinline__ void backward(const Args& args, char* smem) {
  const int lane = threadIdx.x % 32;
  constexpr int tiles = 32;
  for (int j = warp_id(); j < int(args.rows) / 32 * tiles; j += warp_count()) {
    int x0 = j % tiles * 32, y0 = j / tiles * 32;
    const int x = x0 + lane % 4 * 8, y = y0 + lane / 4 * 4;
    const auto* z = reinterpret_cast<const B*>(args.z);
    const auto* probs = reinterpret_cast<const float*>(args.prob);
    const auto* dh = reinterpret_cast<const B*>(args.dh);
    auto* sums = reinterpret_cast<float*>(args.sums);
    float partial[4] = {};
#pragma unroll 1
    for (int off = 0; x0 + off < I; off += 1024) {
      uint4 dg[4], du[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        derivatives(z + U(y + i) * (2 * I) + x + off, dh + U(y + i) * I + x + off, probs[y + i],
                    dg[i], du[i], partial[i], off == 0);
#if NVTE_MOE_KIMI
      // Park up in the unused GEMM scratch while encoding gate. Each lane
      // owns four vectors beyond the 12 warp-local transpose tiles in encode.
      constexpr int scratch = 12 * 32 * 9 * sizeof(unsigned);
      static_assert(scratch + 384 * 4 * sizeof(uint4) <= PG::SharedStorageSize);
      auto* up = reinterpret_cast<uint4*>(smem + scratch);
#pragma unroll
      for (int i = 0; i < 4; ++i) up[threadIdx.x + i * blockDim.x] = du[i];
      __syncwarp();
#endif
      // Reuse one encoder for gate and up. Keeping both inlined copies live
      // increases register pressure. Preserve the exact FP32 reduction above.
#pragma unroll 1
      for (int u = 0; u < 2; ++u) {
        uint4 grad[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#if NVTE_MOE_KIMI
          grad[i] = u ? up[threadIdx.x + i * blockDim.x] : dg[i];
#else
          grad[i] = u ? du[i] : dg[i];
#endif
        }
        encode<2 * I>(args, smem, x0 + off + u * I, y0, grad);
        __syncwarp();
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) sums[(y + i) * 128 + x / 8] = partial[i];
  }
}
__device__ __forceinline__ void reduce_prob(const Args& args) {
  const int lane = threadIdx.x % 32;
  for (int y = warp_id(); y < args.rows; y += warp_count()) {
    const auto* sums = reinterpret_cast<const float*>(args.sums) + y * 128;
    float p[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) p[w] = sums[w * 32 + lane];
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
#pragma unroll
      for (int w = 0; w < 4; ++w) p[w] += __shfl_xor_sync(0xffffffff, p[w], delta);
    }
    if (lane == 0) reinterpret_cast<float*>(args.dp)[y] = (p[0] + p[2]) + (p[1] + p[3]);
  }
}
}  // namespace moe_swiglu

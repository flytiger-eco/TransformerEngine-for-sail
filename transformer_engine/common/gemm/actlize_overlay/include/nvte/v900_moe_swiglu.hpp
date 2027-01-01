// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.

#pragma once

// Specialization of common/cast/mxfp8/v900_quantize.cu for an expert-tiled
// source. Keep the rounded BF16 activation in registers for both orientations.
namespace moe_swiglu {

// Each matrix warp owns an 8x68-word epilogue. Each activation warp
// uses a separate 32x16 BF16 transpose, keeping the other half in registers.
constexpr int ForwardWarpBytes = 8 * 68 * sizeof(unsigned);
constexpr int HalfPanelBytes = 32 * 16 * sizeof(B);
static_assert(32 * 32 * sizeof(B) <= ForwardWarpBytes);

// See _mega_moe_mx_single._apply. Use a wide offset for the padded pitch.
__device__ __forceinline__ U column_stride(int rows) {
#if NVTE_MOE_NN
  return U(rows) + 128;
#else
  return U(rows);
#endif
}

#if NVTE_MOE_NN
// Emit the SW128 permutation of [K / 128, M, 128] while quantizing A.
// A whole M256 panel can then use one contiguous bulk copy. The same
// ordering serves dZ and dY, which are the A operands of dW1 and dW2.
__device__ __forceinline__ U panel_offset_a(int row, int col, int rows) {
  const int offset = row * 128 + (col & 127);
  return U(col / 128) * rows * 128 + (offset ^ ((offset >> 3) & 112));
}

// Only the ephemeral FC1/FC2 row buffers can change major order.
// Reuse the same SW128 transform within each whole panel.
template <int Height, int Cols>
__device__ __forceinline__ auto input_offset(int row, int col, int rows) {
  if constexpr (moe_schedule::panel_major) {
    return U(row / Height) * Height * Cols + panel_offset_a(row % Height, col, Height);
  } else if constexpr (Height == 256) {
    return int(panel_offset_a(row, col, rows));
  } else {
    return panel_offset_a(row, col, rows);
  }
}

// Pair the two adjacent M128 scale panels for each pair of K128 steps.
// This preserves the consumer's in-panel word and byte indices.
__device__ __forceinline__ int panel_scale_offset_a(int row, int col, int cols) {
  const int block = (row / 256) * (cols / 256) + col / 256;
  return block * 2048 + ((row / 128) % 2) * 1024 + scale_off(row & 127, col & 255, 256);
}
#endif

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
#if !NVTE_MOE_BACKWARD && NVTE_MOE_NN
  // 2^(127-e) is the E8M0 decode of uint8_t(254-e), including subnormal
  // 2^-127 at e=254 and canonical NaN from unsigned wraparound at e=255.
  unsigned value;
  const unsigned short inv_e = 254u - e;
  asm("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(value) : "h"(inv_e));
  return __uint_as_float(value << 16);
#else
  return __uint_as_float(e == 255 ? 0x7fffffffu : e == 254 ? 0x400000u : (254u - e) << 23);
#endif
}

__device__ __forceinline__ unsigned convert_pair(unsigned v, unsigned f) {
  unsigned short out;
#if NVTE_MOE_NN
  // Multiplying BF16 by a power of two preserves every significant bit
  // needed for E4M3. Keep +0 in the FMA to retain the signed-zero rule.
  unsigned product;
  asm("fma.rn.bf16x2 %0, %1, %2, 0x00000000;" : "=r"(product) : "r"(v), "r"(f));
  const float x = __uint_as_float(product << 16);
  const float y = __uint_as_float(product & 0xffff0000u);
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(x), "f"(y));
#else
  asm("{ .reg.b16 a,b,s,t; .reg.f32 x,y; "
      "mov.b32 {a,b}, %1; mov.b32 {s,t}, %2; "
      "fma.rn.f32.bf16 x, a, s, 0f00000000; "
      "fma.rn.f32.bf16 y, b, t, 0f00000000; "
      "cvt.rn.satfinite.e4m3x2.f32 %0, y, x; }"
      : "=h"(out)
      : "r"(v), "r"(f));
#endif
  return out;
}

__device__ __forceinline__ unsigned convert(unsigned v, float s0, float s1) {
  return convert_pair(v, (__float_as_uint(s0) >> 16) | (__float_as_uint(s1) & 0xffff0000u));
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
#elif NVTE_MOE_QWEN
__device__ __forceinline__ float clamp_gate(float x) { return x; }
__device__ __forceinline__ float clamp_up(float x) { return x; }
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
__device__ __forceinline__ void derivatives(uint4 gate, uint4 up, uint4 grad, float prob, uint4& dg,
                                            uint4& du, float& partial, bool first, int row = -1) {
  float h0 = 0.f, v0 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float a = float(reinterpret_cast<const B*>(&gate)[j]);
    const float b = float(reinterpret_cast<const B*>(&up)[j]);
    const float h = float(reinterpret_cast<const B*>(&grad)[j]);
#if NVTE_MOE_KIMI
    Capped f(a, b);
    reinterpret_cast<B*>(&dg)[j] = B(h * prob * f.up * f.dg);
    reinterpret_cast<B*>(&du)[j] = B(h * prob * f.gate * f.du);
#if NVTE_MOE_NN
    // Preserve the reference reduction order and FMA contraction at the
    // last element of each 4x8 derivative group.
    const float hg = __fmul_rn(h, f.gate);
    if (row == 3 && j == 7)
      partial = __fmaf_rn(hg, f.up, partial);
    else
      partial = __fadd_rn(partial, __fmul_rn(hg, f.up));
#else
    partial += h * f.gate * f.up;
#endif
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
#if NVTE_MOE_QWEN
    reinterpret_cast<B*>(&dg)[j] = B(d);
    reinterpret_cast<B*>(&du)[j] = B(scaled * (g * sig));
#else
    reinterpret_cast<B*>(&dg)[j] = B(a <= 10.f ? d : 0.f);
    reinterpret_cast<B*>(&du)[j] = B(fabsf(b) <= 10.f ? scaled * (g * sig) : 0.f);
#endif
#endif
  }
}

#if NVTE_MOE_NN
// One warp stages a 32x32 BF16 square as 128 vectors. The transpose
// instruction reads the same square in 8-column strips. XOR both axes
// to spread successive rows across shared-memory banks.
constexpr int PanelVectors = 128;

__device__ __forceinline__ int panel_offset(int row, int vec) {
  return (row ^ ((row >> 2) & 1)) * 4 + (vec ^ (row >> 3));
}

// A quartet of consecutive lanes owns two independent K32 vectors.
struct QuantizedPair {
  uint2 bytes[2];
  unsigned exponents;
};
template <bool Adjacent = false>
__device__ __forceinline__ QuantizedPair quantize_pair(uint4 a, uint4 b) {
  // max.bf16x2 ignores a lone NaN. If every reduction uses maxNum, we
  // only need to clear all-NaN halves once, after the final shuffle.
  constexpr bool defer_clear = NVTE_MOE_BACKWARD && NVTE_MOE_ALL_K48 && !NVTE_MOE_KIMI;
  auto mx = [](unsigned x, unsigned y) {
    unsigned result;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(x), "r"(y));
    return result;
  };
  auto reduce = [&](uint4 v) {
    constexpr unsigned mask = 0x7fff7fffu;
    const unsigned m = mx(mx(v.x & mask, v.y & mask), mx(v.z & mask, v.w & mask));
    return defer_clear ? m : mx(m, 0u);
  };
  auto merge = [&](unsigned x, unsigned y) {
    return defer_clear ? mx(x, y) : amax2(x, y);
  };
  const unsigned x = reduce(a), y = reduce(b);
  unsigned u;
  if constexpr (Adjacent) {
    // Two adjacent lanes cover one K32 group. Replicate its maximum
    // in both halves for the packed E8M0 conversion and BF16 multiply.
    u = merge(x, y);
    u = merge(u, __shfl_xor_sync(0xffffffff, u, 1));
    u = merge(u, __byte_perm(u, u, 0x1032));
  } else {
    // Four lanes cover two independent K32 groups.
    if constexpr (defer_clear) {
      u = merge(__byte_perm(x, y, 0x5410), __byte_perm(x, y, 0x7632));
    } else {
      u = merge((x & 0xffffu) | (y << 16), (x >> 16) | (y & 0xffff0000u));
    }
    u = merge(u, __shfl_xor_sync(0xffffffff, u, 1));
    u = merge(u, __shfl_xor_sync(0xffffffff, u, 2));
  }
  if constexpr (defer_clear) u = mx(u, 0u);
  const unsigned e = scale_pair(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000));
  // Neither exponent exceeds 254 after maxNum and satfinite. Subtracting
  // both at once therefore cannot borrow from the high byte.
  const unsigned short inv_e = 0xfefeu - e;
  unsigned pair;
  asm("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(pair) : "h"(inv_e));
  auto quant = [](uint4 v, unsigned f) {
    return make_uint2(convert_pair(v.x, f) | (convert_pair(v.y, f) << 16),
                      convert_pair(v.z, f) | (convert_pair(v.w, f) << 16));
  };
  if constexpr (Adjacent) return {{quant(a, pair), quant(b, pair)}, e};
  return {{quant(a, __byte_perm(pair, pair, 0x1010)), quant(b, __byte_perm(pair, pair, 0x3232))},
          e};
}

// A nonzero pitch reads directly from the full BF16 pull tile. Activation
// warps pass vectors 0-1 or 2-3 from a private 32x16 half panel.
template <int Cols, int Pitch = 0>
__device__ __forceinline__ void encode_columns(const uint4* panel, Byte* col, Byte* sc, int x0,
                                               int y0, int rows, int first, int height,
                                               int phase = 0) {
  const int lane = threadIdx.x % 32;
  Byte scale = 0;
#pragma unroll
  for (int k = phase; k < phase + (Pitch ? 4 : 2); k += 2) {
    uint4 v[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int i = k + q;
      const int r = lane / 8 * 2 + (lane % 8 / 2) * 8 + lane % 2;
      const int offset = Pitch ? r * Pitch + i : r * 2 + q;
      const unsigned ptr = static_cast<unsigned>(__cvta_generic_to_shared(panel + offset));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                   : "=r"(v[q].x), "=r"(v[q].y), "=r"(v[q].z), "=r"(v[q].w)
                   : "r"(ptr)
                   : "memory");
    }
    const auto data = quantize_pair(v[0], v[1]);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int i = k + q;
      const int c = x0 + i * 8 + lane / 4;
      const int y = y0 + (lane & 3) * 8;
      // dY and dZ always use SW128 panels. Saved X and H must match
      // the dW1 and dW2 maps selected by the launcher.
      constexpr bool packed = NVTE_MOE_BACKWARD || moe_schedule::pack_saved;
      const U dst = packed ? panel_offset_a(c, y, Cols) : c * column_stride(rows) + y;
      *reinterpret_cast<uint2*>(col + dst) = data.bytes[q];
      if ((lane & 3) == i) scale = data.exponents >> (q * 8);
    }
  }
  // Only the half being processed has valid exponents for this pass.
  const int x = x0 + (lane & 3) * 8 + lane / 4;
  if (Pitch || (lane & 2) == phase)
    sc[NVTE_MOE_BACKWARD ? panel_scale_offset_a(x, y0 - first, height)
                         : scale_off_b(x, y0 - first, height)] = scale;
}
#else

template <int cols, bool Input = false>
__device__ __forceinline__ void encode(const Args& args, char* smem, int x0, int y0,
                                       const uint4 (&in)[4]) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int x = x0 + lane % 4 * 8, y = y0 + lane / 4 * 4;
  const int expert = reinterpret_cast<const int*>(args.tiles)[y0 / 256];
  const auto* offsets = reinterpret_cast<const int*>(args.offsets);
  const int first = offsets[expert], height = offsets[expert + 1] - first;
  const int scale_base = first * (cols / 32), local_y = y0 - first;
  auto* row = reinterpret_cast<Byte*>(Input ? args.src : args.act);
  auto* sr = reinterpret_cast<Byte*>(Input ? args.src_sf : args.act_sf);
  auto* col =
      reinterpret_cast<Byte*>(Input ? (NVTE_MOE_BACKWARD ? args.cdy : args.cx) : args.act_col);
  auto* sc =
      reinterpret_cast<Byte*>(Input ? (NVTE_MOE_BACKWARD ? args.csdy : args.csx) : args.act_csf);
  const U start = U(y) * cols + x;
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
        const int idx = scale_base + scale_off(c, local_y, height);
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
  auto* tile = reinterpret_cast<unsigned (*)[32][8]>(smem);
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
      r ^= r >> 3;
      tile[warp][r][lane / 4] = __byte_perm(ab, cd, 0x5410);
      tile[warp][r ^ 1][lane / 4] = __byte_perm(ab, cd, 0x7632);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int r = i * 16 + lane / 2;
    const U dst = (x0 + r) * column_stride(args.rows) + y0 + (lane & 1) * 16;
    *reinterpret_cast<uint4*>(col + dst) =
        reinterpret_cast<const uint4*>(tile[warp][r ^ (r >> 3)])[lane & 1];
  }
  __syncwarp();
}

#endif

// One warp per 32 x 32 square. The peer protocol already provides the
// 256-row tile to expert map, including repeated offsets for empty experts.
template <int Width>
__device__ __forceinline__ void forward(const Args& args, char* smem, int m, int n, int begin,
                                        int end, int stride) {
  const int lane = threadIdx.x % 32;
  constexpr int tiles = Width / 32;
#if NVTE_MOE_NN
  // Each FC1 helper stays within one aligned M256 panel. Its 32-row
  // squares share the same expert, scale base and column stride.
  static_assert(Width == 128);
  const int expert = reinterpret_cast<const int*>(args.tiles)[m / 256];
  const auto* offsets = reinterpret_cast<const int*>(args.offsets);
  const int first = offsets[expert], height = offsets[expert + 1] - first;
  auto* panel = reinterpret_cast<uint4*>(smem + (threadIdx.x / 32 - 9) * HalfPanelBytes);
  auto* row = reinterpret_cast<Byte*>(args.act);
  auto* sr = reinterpret_cast<Byte*>(args.act_sf);
  auto* col = reinterpret_cast<Byte*>(args.act_col);
  auto* sc = reinterpret_cast<Byte*>(args.act_csf) + first * (I / 32);
#endif
  for (int j = begin; j < end; j += stride) {
    int x0 = n + j % tiles * 32, y0 = m + j / tiles * 32;
    const int x = x0 + lane % 4 * 8, y = y0 + lane / 4 * 4;
    const auto* gate = reinterpret_cast<const B*>(args.z);
    const auto* probs = reinterpret_cast<const float*>(args.prob);
#if NVTE_MOE_NN
    // Packed probabilities are aligned and each lane starts at a
    // multiple of four rows, including in the last padded panel.
    const float4 p = *reinterpret_cast<const float4*>(probs + y);
    const float weights[4] = {p.x, p.y, p.z, p.w};
    // Keep the rounded BF16 values until both column halves are encoded.
    Byte scale = 0;
    constexpr bool row_pairs = NVTE_MOE_ALL_K48 && H == 3584 && !NVTE_MOE_BACKWARD;
    static_assert(!row_pairs || !moe_schedule::pack_saved);
    // K3 streams two 16x32 halves through the same 1 KiB as a 32x16
    // tile. All lanes write two vectors per pass. The XORs distribute
    // adjacent sectors across banks without changing the column layout.
    auto offset = [](int r, int v) { return (r ^ ((r >> 1) & 1)) * 4 + (v ^ (r >> 2)); };
    uint4 saved[4];
#pragma unroll
    for (int k = 0; k < 4; k += 2) {
      uint4 v[2];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = k + q;
        v[q] = activation(gate + U(y + i) * (2 * I) + x, weights[i]);
        if constexpr (row_pairs) {
          panel[offset(lane / 4 * 2 + q, lane & 3)] = v[q];
        } else {
          saved[i] = v[q];
        }
      }
      const auto data = quantize_pair(v[0], v[1]);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = k + q;
        *reinterpret_cast<uint2*>(row + input_offset<128, I>(y + i, x, args.rows)) = data.bytes[q];
        if ((lane & 3) == i) scale = data.exponents >> (q * 8);
      }
      if constexpr (row_pairs) {
        __syncwarp();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r = (lane & 6) * 2 + (lane & 1) + ((lane & 8) >> 2);
          const int c = p * 2 + lane / 16;
          const unsigned ptr = static_cast<unsigned>(__cvta_generic_to_shared(panel + offset(r, c)));
          auto& fragment = saved[k + p];
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                       : "=r"(fragment.x), "=r"(fragment.y), "=r"(fragment.z), "=r"(fragment.w)
                       : "r"(ptr)
                       : "memory");
        }
        __syncwarp();
      }
    }
    sr[panel_scale_offset_a(y + (lane & 3), x0, I)] = scale;
    if constexpr (row_pairs) {
      // Gather rows 0,1,4,5 and 2,3,6,7 from the two passes. Reassemble
      // the original eight-row vector before the K32 scale reduction.
      Byte column_scale = 0;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const auto lo = saved[p], hi = saved[p + 2];
        const auto a = make_uint4(lo.x, hi.x, lo.y, hi.y);
        const auto b = make_uint4(lo.z, hi.z, lo.w, hi.w);
        const auto data = quantize_pair(a, b);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int i = p * 2 + t;
          const int c = x0 + i * 8 + lane / 4;
          const U dst = c * column_stride(int(args.rows)) + y0 + (lane & 3) * 8;
          *reinterpret_cast<uint2*>(col + dst) = data.bytes[t];
          if ((lane & 3) == i) column_scale = data.exponents >> (t * 8);
        }
      }
      sc[scale_off_b(x0 + (lane & 3) * 8 + lane / 4, y0 - first, height)] = column_scale;
    } else {
#pragma unroll
      for (int phase = 0; phase < 4; phase += 2) {
        if ((lane & 2) == phase) {
#pragma unroll
          for (int i = 0; i < 4; ++i) panel[(lane / 4 * 4 + i) * 2 + lane % 2] = saved[i];
        }
        __syncwarp();
        encode_columns<I>(panel, col, sc, x0, y0, int(args.rows), first, height, phase);
        __syncwarp();
      }
    }
#else
    uint4 in[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) in[i] = activation(gate + U(y + i) * (2 * I) + x, probs[y + i]);

    encode<I>(args, smem, x0, y0, in);
#endif
  }
}

enum class Part { Prefix, Middle, Suffix };
__device__ __forceinline__ void backward(const Args& args, char* smem, Part part = Part::Middle) {
  const int lane = threadIdx.x % 32;
  constexpr int tiles = 32;
#if NVTE_MOE_NN
  // Each ticket owns one 32-row strip and one 32-column group across
  // every 1024 channels, including its dP partials. Independent counters
  // keep the prefix and the remaining tickets disjoint even on overshoot.
  using namespace moe_schedule;
  const bool early = part == Part::Prefix, last = part == Part::Suffix;
  const int prefix = early_panels(int(args.rows)) * 256;
  const int limit = suffix_start(int(args.rows));
  const int start = last ? limit : (early ? 0 : prefix);
  const int end = last ? int(args.rows) : (early ? prefix : limit);
  const int slot = last ? suffix_queue : (early ? early_queue : late_queue);
  auto* counter = reinterpret_cast<int*>(args.sync) + slot;
  // Every CTA starts three helpers together in the dX prefix. Stripe
  // the deferred work across warps 9-11 without competing for a ticket.
  // dH and dW2 workers join at different times and still use the queues.
  // With FP32 accumulation, the combined Qwen kernel is faster when
  // the helpers claim work dynamically after dW2.
  constexpr bool dynamic_qwen = H == 8192 && NVTE_MOE_ACCUMULATE && !NVTE_MOE_SPLIT_BACKWARD;
  const bool striped = NVTE_MOE_ALL_K48 && NVTE_MOE_DX_ONLY && !dynamic_qwen && last;
  const int helper = int(threadIdx.x / 32) - 9;
  int ticket = start + int(blockIdx.x) * late_helpers + helper;
  while (true) {
    int j;
    if (striped) {
      j = ticket;
      ticket += int(gridDim.x) * late_helpers;
    } else {
      j = lane == 0 ? atomicAdd(counter, 1) : 0;
      j = __shfl_sync(0xffffffff, j, 0) - (last ? int(gridDim.x) : 0);
      j += start;
    }
    if (j >= end) break;
#else
  for (int j = warp_id(); j < int(args.rows) / 32 * tiles; j += warp_count()) {
#endif
    int x0 = j % tiles * 32, y0 = j / tiles * 32;
    const int x = x0 + lane % 4 * 8, y = y0 + lane / 4 * 4;
    const auto* z = reinterpret_cast<const B*>(args.z);
    const auto* probs = reinterpret_cast<const float*>(args.prob);
    const auto* dh = reinterpret_cast<const B*>(args.dh);
    auto* sums = reinterpret_cast<float*>(args.sums);
#if NVTE_MOE_NN
#if NVTE_MOE_SHORT_DH
    if ((y0 & 128) && reinterpret_cast<const int64_t*>(args.route)[y0 & ~127] < 0) {
      // No dH was produced here. dW1 omits the K128 tail, but dX and
      // the probability reduction still read complete row panels.
      static_assert(I == 2048 && NVTE_MOE_SPLIT_BACKWARD);
#pragma unroll
      for (int i = 0; i < 4; ++i) sums[(y + i) * 128 + x / 8] = 0;
      auto* row = reinterpret_cast<Byte*>(args.act);
      auto* sr = reinterpret_cast<Byte*>(args.act_sf);
      const Byte zero = Byte(scale_pair(0.f, 0.f));
#pragma unroll
      for (int c = x0; c < 2 * I; c += 1024) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = y0 + 16 * i + lane / 2;
          const auto dst = panel_offset_a(r, c + (lane & 1) * 16, int(args.rows));
          *reinterpret_cast<uint4*>(row + dst) = make_uint4(0, 0, 0, 0);
        }
        sr[panel_scale_offset_a(y0 + lane, c, 2 * I)] = zero;
      }
      continue;
    }
#endif
    const int warp = threadIdx.x / 32;
    const int expert = reinterpret_cast<const int*>(args.tiles)[y0 / 256];
    const auto* offsets = reinterpret_cast<const int*>(args.offsets);
    const int first = offsets[expert], height = offsets[expert + 1] - first;
    const int rows = int(args.rows);
    constexpr int cols = 2 * I;
    // Four adjacent rows start at a multiple of four. Each 1024-channel
    // step advances by whole SW128 panels on both axes. Hoist the common
    // row, column and scale bases out of that loop.
    const int row_base = int(panel_offset_a(y, x, rows));
    const int sr_base = panel_scale_offset_a(y, x, cols);
    const int col_base = int(panel_offset_a(x0 + lane / 4, y0 + (lane & 3) * 8, cols));
    const int sc_base = first * (cols / 32) +
                        panel_scale_offset_a(x0 + (lane & 3) * 8 + lane / 4, y0 - first, height);
    auto* row = reinterpret_cast<Byte*>(args.act);
    auto* sr = reinterpret_cast<Byte*>(args.act_sf);
    auto* col = reinterpret_cast<Byte*>(args.act_col);
    auto* sc = reinterpret_cast<Byte*>(args.act_csf);
    auto* trans = reinterpret_cast<uint4*>(smem) + warp * PanelVectors;
    const float4 weights = *reinterpret_cast<const float4*>(probs + y);
    const auto* g = z + U(y) * cols + x;
    const auto* h = dh + U(y) * I + x;
    float partial[4] = {};
#pragma unroll 1
    for (int off = 0; x0 + off < I; off += 1024) {
      // Load four rows before starting any activation math. Keep dUp in registers
      // until the same 32x32 transpose panel is free after dGate.
      uint4 saved_up[4];
      uint4 gate_row[4], up_row[4], h_row[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        gate_row[i] = *reinterpret_cast<const uint4*>(g + i * cols + off);
        up_row[i] = *reinterpret_cast<const uint4*>(g + i * cols + I + off);
        h_row[i] = *reinterpret_cast<const uint4*>(h + i * I + off);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint4 dg, du;
        derivatives(gate_row[i], up_row[i], h_row[i], reinterpret_cast<const float*>(&weights)[i],
                    dg, du, partial[i], off == 0, i);
        const auto duo = quantize_pair(dg, du);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint4 v = u ? du : dg;
          int r = (lane / 4) * 4 + i;
          if (u) {
            saved_up[i] = v;
          } else {
            trans[panel_offset(r, lane % 4)] = v;
          }
          const Byte e = duo.exponents >> (u * 8);
          const int delta = off + u * I;
          // The low two row bits toggle bits 4 and 5 of the SW128 offset.
          const int dst = (row_base ^ (i * 16)) + i * 128 + delta * rows;
          *reinterpret_cast<uint2*>(row + dst) = duo.bytes[u];
          if ((lane & 3) == 0) sr[sr_base + i * 16 + delta * 8] = e;
        }
      }
      __syncwarp();
#pragma unroll 2
      for (int u = 0; u < 2; ++u) {
        if (u) {
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 4; ++i) trans[panel_offset(lane / 4 * 4 + i, lane % 4)] = saved_up[i];
          __syncwarp();
        }
        const int delta = off + u * I;
        Byte scale = 0;
#pragma unroll
        for (int k = 0; k < 4; k += 2) {
          uint4 v[2];
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int r = lane / 8 * 2 + (lane % 8 / 2) * 8 + lane % 2;
            unsigned ptr =
                static_cast<unsigned>(__cvta_generic_to_shared(trans + panel_offset(r, k + q)));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v[q].x), "=r"(v[q].y), "=r"(v[q].z), "=r"(v[q].w)
                         : "r"(ptr)
                         : "memory");
          }
          const auto pair = quantize_pair(v[0], v[1]);
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int i = k + q;
            const int dst = col_base + (delta + i * 8) * 128;
            *reinterpret_cast<uint2*>(col + dst) = pair.bytes[q];
            if ((lane & 3) == i) scale = pair.exponents >> (8 * q);
          }
        }
        sc[sc_base + (delta / 32) * height] = scale;
      }
      __syncwarp();
#else
    float partial[4] = {};
#pragma unroll 1
    for (int off = 0; x0 + off < I; off += 1024) {
      uint4 dg[4], du[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const B* g = z + U(y + i) * (2 * I) + x + off;
        const B* h = dh + U(y + i) * I + x + off;
        derivatives(*reinterpret_cast<const uint4*>(g), *reinterpret_cast<const uint4*>(g + I),
                    *reinterpret_cast<const uint4*>(h), probs[y + i], dg[i], du[i], partial[i],
                    off == 0);
      }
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
#endif
    }
#pragma unroll
    for (int i = 0; i < 4; i++) sums[(y + i) * 128 + x / 8] = partial[i];
  }
}
__device__ __forceinline__ void reduce_prob(const Args& args) {
  const int lane = threadIdx.x % 32;
#if NVTE_MOE_NN
  const int start = int(blockIdx.x) * 2 + int(threadIdx.x / 32) - 10;
  const int step = gridDim.x * 2;
  constexpr int group = 8;
#else
  const int start = warp_id(), step = warp_count();
  constexpr int group = 1;
#endif
  // Expert rows are padded to 256. Use one lane per result to combine
  // destination lookups and writes. Retain lane 0's FP32 reduction order.
  for (int base = start * group; base < args.rows; base += step * group) {
    float value = 0;
#pragma unroll 1
    for (int i = 0; i < group; ++i) {
      const int y = base + i;
      const auto* sums = reinterpret_cast<const float*>(args.sums) + y * 128;
      float p[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) p[w] = sums[w * 32 + lane];
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
#pragma unroll
        for (int w = 0; w < 4; ++w) p[w] += __shfl_xor_sync(0xffffffff, p[w], delta);
      }
      const float sum = (p[0] + p[2]) + (p[1] + p[3]);
      const float result = __shfl_sync(0xffffffff, sum, 0);
      if (lane == i) value = result;
    }
    if (lane < group) {
      const int y = base + lane;
#if NVTE_MOE_NN
      if (!args.dp) {
        // The peer barrier before dW1 released the staged dY region.
        // The dX slots at cap * H are live and remain untouched.
        static_assert(Top * sizeof(float) <= H * sizeof(B));
        const auto key = reinterpret_cast<const int64_t*>(args.route)[y];
        if (key >= 0) {
          auto* target = reinterpret_cast<float*>(args.peers[int(key >> 32)]);
          target[unsigned(key)] = value;
        }
      } else
#endif
      {
        reinterpret_cast<float*>(args.dp)[y] = value;
      }
    }
  }
#if NVTE_MOE_NN
  if (!args.dp) flush();
#endif
}
}  // namespace moe_swiglu

// Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <type_traits>

#include "../../common.h"
#include "../../rtc/mega_moe.h"
#include "../../util/cuda_runtime.h"
#include "../../util/ptx.cuh"
#include "../../util/system.h"
#include "v900_quantize.h"

namespace transformer_engine::rtc {
#if defined(__HGGCCC__)
namespace {
using Byte = unsigned char;

// One pointer per expert fits in the kernel arguments. No device-side
// pointer upload or temporary concatenation of the BF16 weights.
struct WeightList {
  const unsigned short* data[32];
};

// maxNum drops NaNs unless both arguments are NaN. Apply the floor
// after reduction to cover all-NaN groups too.
__device__ __forceinline__ unsigned magnitude(unsigned v) { return v & 0x7fff7fffu; }

__device__ __forceinline__ unsigned amax2(unsigned a, unsigned b) {
  unsigned c;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
  return c;
}

// Each two-lane exchange keeps the maximum for the index selected by
// that lane's bit, and sends the other input to its partner.
template <int D>
__device__ __forceinline__ unsigned reduce_pair(unsigned a, unsigned b, int lane) {
  const unsigned mine = (lane & D) ? b : a;
  const unsigned peer = (lane & D) ? a : b;
  return amax2(mine, __shfl_xor_sync(0xffffffff, peer, D));
}

// Work on two positive BF16 bit patterns at once. For finite amax with
// biased exponent E, ceil(log2(amax / 448)) + 127 is E - 8 plus one iff
// the 7-bit fraction exceeds 96 (448 = 1.75 * 2^8). Adding 31 performs
// that rounding. Clamp E to at least 8, also covering all-zero/all-NaN
// groups. e stores (scale_byte + 8) << 7, so 0x8300 - e gives the exact
// BF16 inverse scale with biased exponent 254 - scale_byte.
// Only infinity carries into bit 15 after adding 128. Map it to 0x82c0:
// inverse 0x0040 = 2^-127, scale byte 254 after rounding e by 64.
// None of these additions or subtractions crosses a half-word boundary.
__device__ __forceinline__ unsigned exponents(unsigned a, unsigned& inverse) {
  a = amax2(a, 0x04000400u);
  unsigned inf = ((a + 0x00800080u) & 0x80008000u) >> 15;
  unsigned e = ((a + 0x001f001fu) & 0x7f807f80u) + inf * 0x340u;
  inverse = 0x83008300u - e;
  return e;
}

template <bool PreserveZero>
__device__ __forceinline__ unsigned convert(unsigned v, float s0, float s1) {
  unsigned short out;
  if constexpr (PreserveZero) {
    // Plain multiplication preserves negative zero, unlike FMA with +0.
    float x = __uint_as_float(v << 16) * s0;
    float y = __uint_as_float(v & 0xffff0000u) * s1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(x), "f"(y));
    return out;
  }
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

enum class Output { kTranspose, kRow, kColumn, kBoth };

// GroupedTensor stores both data buffers in the input order. Only the column
// scale panels need the local expert's height and start when scales are swizzled.
struct GroupedInput {
  const unsigned short* data;
  const int64_t* offsets;
  const float* noop;
  bool swizzled;
};

// Look up a 128-row panel in the CSR element offsets. Search 32 boundaries
// per warp and handle repeated offsets (empty experts) without a host sync.
__device__ __forceinline__ void grouped_panel(const int64_t* offsets, const int64_t* splits,
                                              int groups, int y, int rows, int cols, int& first,
                                              int& height) {
  const int lane = threadIdx.x % 32;
  const int pos = y * cols;
  // Narrow large expert lists first. For up to 32 experts all lookups are parallel.
  int lo = 0, hi = groups;
  while (hi - lo > 32) {
    const int mid = lo + (hi - lo) / 2;
    if (offsets[mid] <= pos)
      lo = mid;
    else
      hi = mid;
  }
  const int g = lo + lane;
  const int64_t end = g < hi ? offsets[g + 1] : 0;
  const int64_t count = g < hi ? splits[g] : 0;
  const unsigned mask = __ballot_sync(0xffffffff, pos < end);
  if (!mask) asm volatile("trap;");
  const int index = __ffs(mask) - 1;
  const int64_t size = __shfl_sync(0xffffffff, count, index);
  const int64_t limit = __shfl_sync(0xffffffff, end, index);
  if (size <= 0 || size > rows || size % 128 || limit > rows * cols) asm volatile("trap;");
  height = size;
  first = int(limit) / cols - height;
  if (first < 0 || first % 128 || first > y) asm volatile("trap;");
}

// The two directions use the same 128x4 scale-panel layout with opposite axes.
template <int M, int N>
__device__ __forceinline__ void store_panel(Byte* dst, Byte* scales, int by, int bx) {
  if constexpr (M == 128 && N == 128) {
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(scales);
  } else if constexpr (N == 128) {
    *reinterpret_cast<uint2*>(dst + by % 2 * 8) = *reinterpret_cast<uint2*>(scales);
  } else {
    dst += (M == 64 ? by % 2 * 8 : 0) + bx % 2 * 2;
#pragma unroll
    for (int j = 0; j < M / 32; ++j) {
      *reinterpret_cast<unsigned short*>(dst + j * 4) =
          *reinterpret_cast<unsigned short*>(scales + j * 2);
    }
  }
}

__device__ __forceinline__ void transpose_panel(int64_t count, int groups, int y0, int rows,
                                                int& first, int& height) {
  const int lane = threadIdx.x % 32;
  if (groups == 1) {
    if (__shfl_sync(0xffffffff, count, 0) != rows || rows % 128) asm volatile("trap;");
  } else {
    // Each expert starts a fresh set of scale panels. Find this warp's
    // expert on device. Repeated boundaries are valid for empty experts.
    if (__any_sync(0xffffffff, count < 0 || count > rows || count % 128)) {
      asm volatile("trap;");
      return;
    }
    unsigned end = count;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      unsigned prev = __shfl_up_sync(0xffffffff, end, d);
      if (lane >= d) end += prev;
    }
    if (__shfl_sync(0xffffffff, end, 31) != rows) {
      asm volatile("trap;");
      return;
    }
    const int g = __ffs(__ballot_sync(0xffffffff, y0 < end)) - 1;
    height = __shfl_sync(0xffffffff, int(count), g);
    first = __shfl_sync(0xffffffff, end, g) - height;
  }
}

// Both load paths own a 32x32 square per warp. The caller places the
// four packed vectors from each lane in the layout used for its stores.
template <Output Mode, bool weights, typename Store>
__device__ __forceinline__ void quantize_warp(const uint4 (&in)[4], const uint4 (&mag)[4], int lane,
                                              unsigned& er, unsigned& ec, Store store) {
  constexpr bool write_row = Mode != Output::kColumn;
  constexpr bool write_col = Mode != Output::kRow;
  unsigned inv_row = 0, inv_col = 0;
  if constexpr (write_row) {
    unsigned ar[4];
    // Reduce-scatter four local row maxima over the four adjacent lanes.
    // Lane t owns row t. Each row needs just one exponent calculation.
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint4 m4 = mag[i];
      ar[i] = amax2(amax2(m4.x, m4.y), amax2(m4.z, m4.w));
    }
    er = reduce_pair<2>(reduce_pair<1>(ar[0], ar[1], lane), reduce_pair<1>(ar[2], ar[3], lane),
                        lane);
    er = amax2(er, __byte_perm(er, er, 0x1032));
    er = exponents(er, inv_row);
  }

  unsigned invs[4];
  if constexpr (write_col) {
    unsigned ac[4];
    // For columns, lane bits 3 and 4 select one pair, bit 2 selects the
    // scale byte to write. Both lanes need the pair for conversion.
#pragma unroll
    for (int j = 0; j < 4; j++) {
      unsigned a = reinterpret_cast<const unsigned*>(&mag[0])[j];
#pragma unroll
      for (int i = 1; i < 4; i++) {
        a = amax2(a, reinterpret_cast<const unsigned*>(&mag[i])[j]);
      }
      ac[j] = a;
    }
    ec = reduce_pair<16>(reduce_pair<8>(ac[0], ac[1], lane), reduce_pair<8>(ac[2], ac[3], lane),
                         lane);
    ec = amax2(ec, __shfl_xor_sync(0xffffffff, ec, 4));
    ec = exponents(ec, inv_col);

    // Keep the low three lane bits and select each group of eight by immediate.
    asm("shfl.sync.idx.b32 %0, %1, 0, 0x071f, 0xffffffff;" : "=r"(invs[0]) : "r"(inv_col));
    asm("shfl.sync.idx.b32 %0, %1, 8, 0x071f, 0xffffffff;" : "=r"(invs[1]) : "r"(inv_col));
    asm("shfl.sync.idx.b32 %0, %1, 16, 0x071f, 0xffffffff;" : "=r"(invs[2]) : "r"(inv_col));
    asm("shfl.sync.idx.b32 %0, %1, 24, 0x071f, 0xffffffff;" : "=r"(invs[3]) : "r"(inv_col));
  }

  // Convert each live BF16 pair once per requested direction.
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float f = 0;
    if constexpr (write_row) f = __uint_as_float(__shfl_sync(0xffffffff, inv_row, i, 4) << 16);
    uint2 packed = {}, column = {};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const unsigned v = reinterpret_cast<const unsigned*>(&in[i])[j];
      if constexpr (write_row) {
        reinterpret_cast<unsigned*>(&packed)[j / 2] |= convert<weights>(v, f, f) << (16 * (j % 2));
      }
      if constexpr (write_col) {
        const float s0 = __uint_as_float(invs[j] << 16);
        const float s1 = __uint_as_float(invs[j] & 0xffff0000u);
        reinterpret_cast<unsigned*>(&column)[j / 2] |= convert<weights>(v, s0, s1)
                                                       << (16 * (j % 2));
      }
    }
    store(i, packed, column);
  }
}

// A warp resolves the expert containing this aligned 128-row band. Each lane
// handles at most two experts. Expert offsets are in rows and may repeat.
template <bool Wide>
__device__ __forceinline__ int2 transpose_bounds(const int64_t* splits, unsigned groups,
                                                unsigned rows, unsigned y) {
  const unsigned lane = threadIdx.x % 32;
  // The unsigned comparison also rejects negative int64 splits.
  const uint64_t a = lane < groups ? splits[lane] : 0;
  const uint64_t b = Wide && lane + 32 < groups ? splits[lane + 32] : 0;
  if (__any_sync(0xffffffff, a > rows || b > rows || ((a | b) & 127u))) {
    asm volatile("trap;");
  }
  unsigned lo = static_cast<unsigned>(a), hi = static_cast<unsigned>(b);
#pragma unroll
  for (unsigned d = 1; d < 32; d *= 2) {
    const unsigned left = __shfl_up_sync(0xffffffff, lo, d);
    const unsigned right = __shfl_up_sync(0xffffffff, hi, d);
    if (lane >= d) {
      lo += left;
      hi += right;
    }
  }
  if constexpr (Wide) hi += __shfl_sync(0xffffffff, lo, 31);
  const unsigned total = __shfl_sync(0xffffffff, Wide ? hi : lo, 31);
  if (total != rows) asm volatile("trap;");
  const unsigned mask = __ballot_sync(0xffffffff, y < lo);
  unsigned end = lo, count = static_cast<unsigned>(a);
  unsigned chosen = mask;
  if constexpr (Wide) {
    const unsigned upper = __ballot_sync(0xffffffff, y < hi);
    if (!mask) {
      end = hi;
      count = static_cast<unsigned>(b);
      chosen = upper;
    }
  }
  // The first end strictly beyond y skips zero-height experts.
  // End offsets are nondecreasing, so chosen consists of zeros then ones (low to high).
  const int g = __popc(~chosen);
  // Both values are 128-row multiples and rows / 128 <= 16383. One shuffle
  // broadcasts both panel indices, including across a run of empty experts.
  const unsigned packed = (end << 9) | (count >> 7);
  const unsigned bounds = __shfl_sync(0xffffffff, packed, g);
  const unsigned height = (bounds & 0xffffu) << 7;
  const unsigned first = ((bounds & 0xffff0000u) >> 9) - height;
  return make_int2(first, height);
}

// Spread the 16-byte operands of a byte transpose over shared-memory banks.
// Bits 0,1 select the row pair. Bits 4,3 select the lane group within a warp.
__device__ __forceinline__ unsigned transpose_slot_mask(unsigned r) {
  return r % 4 + r / 16 % 2 * 4 + r / 8 % 2 * 8;
}

template <bool Wide, unsigned Adjacent>
__global__ void __launch_bounds__(128) v900_warp_transpose_mxfp8(
    const __grid_constant__ CUtensorMap map, const int64_t* splits,
    int groups, int rows, int cols, Byte* __restrict__ row,
    Byte* __restrict__ col, Byte* __restrict__ sr, Byte* __restrict__ sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
  constexpr int kWarps = 4;
  const unsigned lane = threadIdx.x % 32, panel = threadIdx.x / 32;
  // On small even grids, schedule adjacent row panels together so that
  // transposed stores target neighboring 128-byte sections of each row.
  const unsigned bx = blockIdx.x / Adjacent;
  const unsigned by = blockIdx.y * Adjacent + blockIdx.x % Adjacent;
  const unsigned y = by * 128;
  __shared__ __align__(1024) uint4 buf[kWarps * 32][16];
  __shared__ uint64_t tokens[kWarps];
  uint64_t& ready = tokens[panel];
  __shared__ int2 expert;
  // Each warp owns a 32x128 tile and its own 8 KiB TMA transaction.
  if (lane == 0) {
    ptx::mbarrier_init(&ready, 1);
    ptx::fence_proxy_async_shared_cta();
    ptx::mbarrier_arrive_expect_tx(&ready, sizeof(buf) / kWarps);
    ptx::cp_async_bulk_tensor_2d_global_to_shared_cta(
        reinterpret_cast<uint64_t*>(buf + panel * 32), reinterpret_cast<const uint64_t*>(&map),
        bx * 128, y + panel * 32, &ready);
  }
  if (panel == 1) {
    const int2 bounds = transpose_bounds<Wide>(splits, groups, rows, y);
    if (lane == 0) expert = bounds;
  }
  if (lane == 0) {
    ptx::mbarrier_wait_parity(&ready, 0);
    ptx::mbarrier_invalid(&ready);
  }
  __syncwarp();

  // Four groups of eight lanes cover eight rows apiece. Each lane owns 8x16
  // values, so eight neighboring lanes write 128 contiguous rowwise bytes.
  __shared__ __align__(16) Byte rs[32][16];
  __shared__ __align__(16) Byte cs[32][4][4];
  const unsigned x0 = lane % 8 * 2, y0 = panel * 32 + lane / 8 * 8;
  unsigned ac[8], ar[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint4 a = buf[y0 + i][x0];
    const uint4 b = buf[y0 + i][x0 + 1];
    unsigned m[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const unsigned val = j < 4 ? reinterpret_cast<const unsigned*>(&a)[j]
                                 : reinterpret_cast<const unsigned*>(&b)[j - 4];
      m[j] = magnitude(val);
      ac[j] = i == 0 ? m[j] : amax2(ac[j], m[j]);
    }
    ar[i] = amax2(amax2(amax2(m[0], m[1]), amax2(m[2], m[3])),
                  amax2(amax2(m[4], m[5]), amax2(m[6], m[7])));
  }
  // Reload the tile from shared memory after reduction. Keeping all 128 BF16
  // values live through the conversion would increase register pressure.
  asm volatile("" ::: "memory");

  // Neighboring lanes own 16 elements each in the same 32-column block.
  // They each keep two row maxima per iteration as a packed BF16 pair.
  unsigned rs_inv[2];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const unsigned a0 = reduce_pair<1>(ar[t * 4], ar[t * 4 + 2], lane);
    const unsigned a1 = reduce_pair<1>(ar[t * 4 + 1], ar[t * 4 + 3], lane);
    const unsigned er =
        exponents(amax2(__byte_perm(a0, a1, 0x5410), __byte_perm(a0, a1, 0x7632)), rs_inv[t]);
    const unsigned re = (er + 0x00400040u) >> 7;
    const unsigned ri = lane / 8 * 8 + t * 4 + lane % 2 * 2;
    rs[ri][panel * 4 + lane / 2 % 4] = re - 8;
    rs[ri + 1][panel * 4 + lane / 2 % 4] = (re >> 16) - 8;
  }

  // Lanes spaced eight apart cover a column's full 32 rows. Each keeps two
  // pairs of adjacent column scales, with the second pair eight columns away.
  const unsigned lo = reduce_pair<16>(reduce_pair<8>(ac[0], ac[1], lane),
                                      reduce_pair<8>(ac[2], ac[3], lane), lane);
  const unsigned hi = reduce_pair<16>(reduce_pair<8>(ac[4], ac[5], lane),
                                      reduce_pair<8>(ac[6], ac[7], lane), lane);
  unsigned inv0, inv1;
  const unsigned e0 = (exponents(lo, inv0) + 0x00400040u) >> 7;
  const unsigned e1 = (exponents(hi, inv1) + 0x00400040u) >> 7;
  const unsigned ci = lane % 2 * 16 + lane / 8 * 2, seg = lane / 2 % 4;
  cs[ci][seg][panel] = e0 - 8;
  cs[ci + 1][seg][panel] = (e0 >> 16) - 8;
  cs[ci + 8][seg][panel] = e1 - 8;
  cs[ci + 9][seg][panel] = (e1 >> 16) - 8;

  const unsigned s[4] = {__shfl_sync(0xffffffff, rs_inv[0], 0, 2),
                         __shfl_sync(0xffffffff, rs_inv[0], 1, 2),
                         __shfl_sync(0xffffffff, rs_inv[1], 0, 2),
                         __shfl_sync(0xffffffff, rs_inv[1], 1, 2)};
  // Retain the low three lane bits when selecting a column scale.
  unsigned invs[8];
  asm("shfl.sync.idx.b32 %0, %1, 0, 0x071f, 0xffffffff;" : "=r"(invs[0]) : "r"(inv0));
  asm("shfl.sync.idx.b32 %0, %1, 8, 0x071f, 0xffffffff;" : "=r"(invs[1]) : "r"(inv0));
  asm("shfl.sync.idx.b32 %0, %1, 16, 0x071f, 0xffffffff;" : "=r"(invs[2]) : "r"(inv0));
  asm("shfl.sync.idx.b32 %0, %1, 24, 0x071f, 0xffffffff;" : "=r"(invs[3]) : "r"(inv0));
  asm("shfl.sync.idx.b32 %0, %1, 0, 0x071f, 0xffffffff;" : "=r"(invs[4]) : "r"(inv1));
  asm("shfl.sync.idx.b32 %0, %1, 8, 0x071f, 0xffffffff;" : "=r"(invs[5]) : "r"(inv1));
  asm("shfl.sync.idx.b32 %0, %1, 16, 0x071f, 0xffffffff;" : "=r"(invs[6]) : "r"(inv1));
  asm("shfl.sync.idx.b32 %0, %1, 24, 0x071f, 0xffffffff;" : "=r"(invs[7]) : "r"(inv1));
  // Convert r and r+4 consecutively. Retain just one FP8 vector so that
  // the pair can supply two aligned 16-byte operands to ldmatrix.
  uint4 upper;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int i = it % 2 * 4 + it / 2;
    uint4 rr = {}, cc = {};
    const uint4 a = buf[y0 + i][x0];
    const uint4 b = buf[y0 + i][x0 + 1];
    const float scale = __uint_as_float(i % 2 ? (s[i / 2] & 0xffff0000u) : (s[i / 2] << 16));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const unsigned val = j < 4 ? reinterpret_cast<const unsigned*>(&a)[j]
                                 : reinterpret_cast<const unsigned*>(&b)[j - 4];
      reinterpret_cast<unsigned*>(&rr)[j / 2] |= convert<false>(val, scale, scale) << (16 * (j % 2));
      float s0 = __uint_as_float(invs[j] << 16);
      float s1 = __uint_as_float(invs[j] & 0xffff0000u);
      reinterpret_cast<unsigned*>(&cc)[j / 2] |= convert<false>(val, s0, s1) << (16 * (j % 2));
    }
    const unsigned dst = (y + y0 + i) * cols + bx * 128 + x0 * 8;
    asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(row + dst), "r"(rr.x), "r"(rr.y), "r"(rr.z), "r"(rr.w) : "memory");
    if (i < 4) {
      upper = cc;
    } else {
      // All eight lanes reading this row must be finished before the
      // XOR permutation can reuse a neighbor's input slot.
      const unsigned r = y0 + i - 4;
      __syncwarp();
      const unsigned mask = transpose_slot_mask(r);
      buf[r][x0 ^ mask] = make_uint4(upper.x, upper.y, cc.x, cc.y);
      buf[r][(x0 + 1) ^ mask] = make_uint4(upper.z, upper.w, cc.z, cc.w);
    }
  }
  // The only block barrier publishes the transpose input, both scale panels
  // and the expert bounds. The rowwise stores have already been issued.
  __syncthreads();
  const unsigned first = expert.x, height = expert.y;
  const unsigned local = y - first;

  // One matrix load transposes eight columns of a 64-row stripe.
  // The row stride of the transposed output is this expert's height.
#pragma unroll
  for (unsigned t = 0; t < 8; ++t) {
    const unsigned x8 = panel + t / 2 * 4;
    const unsigned stripe = (t % 2) * 64;
    const unsigned r = stripe + lane / 4 % 4 * 16 + lane / 16 * 8 + lane % 4;
    const unsigned a = __cvta_generic_to_shared(&buf[r][x8 ^ transpose_slot_mask(r)]);
    uint4 z;
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                 : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
                 : "r"(a)
                 : "memory");
    const unsigned dst =
        first * cols + (bx * 128 + x8 * 8 + lane / 4) * height + local + stripe + lane % 4 * 16;
    asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(col + dst), "r"(z.x), "r"(z.y), "r"(z.z), "r"(z.w) : "memory");
  }
  // Keep the four warps together through the transposed stores. Only two
  // warps need to write the complete 512-byte scale panels.
  if (panel == 0) {
    const unsigned pr = (by * (static_cast<unsigned>(cols) / 128) + bx) * 512;
    *reinterpret_cast<uint4*>(sr + pr + lane * 16) = *reinterpret_cast<uint4*>(rs[lane]);
  }
  if (panel == 1) {
    const unsigned col_panel = first * (cols / 32) + (bx * (height / 128) + local / 128) * 512;
    *reinterpret_cast<uint4*>(sc + col_panel + lane * 16) = *reinterpret_cast<uint4*>(cs[lane]);
  }
#endif
}

// Each CTA spans one 128-column scale panel. It issues the second 8 KiB load
// before consuming the first, sharing the expert lookup and both output buffers.
template <Output Mode>
__global__ void __launch_bounds__(128)
    v900_stream_mxfp8(const __grid_constant__ CUtensorMap map, const int64_t* splits,
                      const int64_t* offsets, const float* noop, int groups, int rows, int cols,
                      Byte* __restrict__ row, Byte* __restrict__ col, Byte* __restrict__ sr,
                      Byte* __restrict__ sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
  static_assert(Mode == Output::kBoth || Mode == Output::kTranspose);
  constexpr bool transpose = Mode == Output::kTranspose;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int tx = blockIdx.x * 2, by = blockIdx.y;
  const int y = by * 64;
  if constexpr (!transpose) {
    // Both decisions are uniform across the CTA and must be read on each replay.
    if (noop && *noop == 1.0f) return;
    if (y * cols >= offsets[groups]) return;
  }

  __shared__ __align__(1024) uint4 stages[2][64][8];
  __shared__ uint64_t ready[2];
  __shared__ int2 expert;
  __shared__ __align__(16) uint2 data_r[4][16][2][4];
  union alignas(16) Columns {
    uint2 original[4][16][2][4];
    uint2 stripe[8][2][4][4][2];
  };
  __shared__ Columns data_c;
  __shared__ __align__(16) Byte rs[32][4], cs[32][4];

  // Only the issuing lane uses each barrier. Each slot is filled once.
  auto issue = [&](int s) {
    ptx::mbarrier_init(&ready[s], 1);
    ptx::fence_proxy_async_shared_cta();
    ptx::mbarrier_arrive_expect_tx(&ready[s], sizeof(stages[s]));
    ptx::cp_async_bulk_tensor_2d_global_to_shared_cta(reinterpret_cast<uint64_t*>(stages[s]),
                                                      reinterpret_cast<const uint64_t*>(&map),
                                                      (tx + s) * 64, y, &ready[s]);
  };
  if (threadIdx.x == 0) {
    issue(0);
    issue(1);
  }

  // A 64-row band cannot cross a 128-aligned expert boundary.
  if (warp == 1) {
    int first = 0, height = rows;
    if constexpr (transpose) {
      transpose_panel(lane < groups ? splits[lane] : 0, groups, y, rows, first, height);
    } else {
      grouped_panel(offsets, splits, groups, y, rows, cols, first, height);
    }
    if (lane == 0) expert = make_int2(first, height);
  }

#pragma unroll 1
  for (int t = 0; t < 2; ++t) {
    const int bx = tx + t;
    if (threadIdx.x == 0) {
      ptx::mbarrier_wait_parity(&ready[t], 0);
      ptx::mbarrier_invalid(&ready[t]);
    }
    // Publish the current input and finish reading the previous output.
    __syncthreads();
    const int first = expert.x, height = expert.y;
    uint4 in[4], mag[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = stages[t][warp / 2 * 32 + lane / 4 + i * 8][warp % 2 * 4 + lane % 4];
      in[i] = v;
      mag[i] = make_uint4(magnitude(v.x), magnitude(v.y), magnitude(v.z), magnitude(v.w));
    }
    unsigned er, ec;
    quantize_warp<Mode, false>(in, mag, lane, er, ec, [&](int i, uint2 r, uint2 c) {
      data_r[i][warp / 2 * 8 + lane / 4][warp % 2][lane % 4] = r;
      if constexpr (transpose) {
        // Pair rows r and r+4 into 16 bytes. Each half warp supplies one matrix.
        data_c
            .stripe[warp % 2 * 4 + lane % 4][i % 2][warp / 2 * 2 + i / 2][lane / 4 % 4][lane / 16] =
            c;
      } else {
        data_c.original[i][warp / 2 * 8 + lane / 4][warp % 2][lane % 4] = c;
      }
    });

    // Undo the 8-row spacing of the four source vectors in each lane.
    rs[lane / 4 + lane % 4 * 8][warp] = ((er + 64u) >> 7) - 8;
    cs[lane % 4 * 8 + lane / 4][warp % 2 * 2 + warp / 2] =
        ((ec + 0x00400040u) >> (7 + (lane & 4) * 4)) - 8;
    __syncthreads();
    if (warp == 0) {
      const int pr = (by / 2 * (cols / 128) + bx / 2) * 512;
      const int pc = first * (cols / 32) + (bx / 2 * (height / 128) + (y - first) / 128) * 512;
      store_panel<64, 64>(sr + pr + lane * 16, rs[lane], by, bx);
      store_panel<64, 64>(sc + pc + lane * 16, cs[lane], bx, by);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int m = y + i * 32 + lane / 4 + warp * 8;
      const int dst = m * cols + bx * 64 + lane % 4 * 16;
      *reinterpret_cast<uint4*>(row + dst) =
          *reinterpret_cast<uint4*>(&data_r[warp][i * 8 + lane / 4][lane / 2 % 2][lane % 2 * 2]);
      if constexpr (transpose) {
        const int x8 = warp * 2 + i;
        const unsigned a =
            __cvta_generic_to_shared(&data_c.stripe[x8][lane / 16][lane / 4 % 4][lane % 4][0]);
        uint4 z;
        asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                     : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
                     : "r"(a)
                     : "memory");
        const int out =
            first * cols + (bx * 64 + x8 * 8 + lane / 4) * height + (y - first) + lane % 4 * 16;
        *reinterpret_cast<uint4*>(col + out) = z;
      } else {
        *reinterpret_cast<uint4*>(col + dst) = *reinterpret_cast<uint4*>(
            &data_c.original[warp][i * 8 + lane / 4][lane / 2 % 2][lane % 2 * 2]);
      }
    }
  }
#endif
}

// Four source rows by eight columns per lane. One warp owns a complete
// 32x32 square, so neither scale reduction crosses a warp boundary.
template <int TileRows, int TileCols, Output Mode, typename Input>
__global__ void __launch_bounds__(TileRows* TileCols / 32)
    v900_quantize_mxfp8(const __grid_constant__ Input src, Byte* __restrict__ row,
                        Byte* __restrict__ col, Byte* __restrict__ sr, Byte* __restrict__ sc,
                        int rows, int cols, const int64_t* splits, int groups, int group_stride,
                        int row_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
  static_assert((TileCols == 128 && (TileRows == 64 || TileRows == 128)) ||
                (TileCols == 64 && TileRows == 64));
  constexpr int kWarpRows = TileRows / 32;
  constexpr int kWarpCols = TileCols / 32;
  constexpr int kWarps = kWarpCols * kWarpRows;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int x0 = blockIdx.x * TileCols + warp % kWarpCols * 32,
            y0 = blockIdx.y * TileRows + warp / kWarpCols * 32;
  const int x = x0 + lane % 4 * 8, y = y0 + lane / 4 * 4;
  // Uniform groups may be views of [tokens, groups, width]. Gather
  // directly while loading BF16, and return two group-major buffers.
  constexpr bool transpose = Mode == Output::kTranspose;
  constexpr bool write_row = Mode != Output::kColumn;
  constexpr bool write_col = Mode != Output::kRow;
  constexpr bool weights = std::is_same_v<Input, WeightList>;
  const unsigned short* input;
  bool swizzled = true;
  if constexpr (!transpose) {
    if (src.noop && *src.noop == 1.0f) return;
    // CUDA graphs may reserve more rows than the current routing needs.
    // The last CSR offset is the live element count, including the all-empty case.
    if (splits && blockIdx.y * TileRows * cols >= src.offsets[groups]) return;
    swizzled = src.swizzled;
    input = src.data + blockIdx.z * group_stride;
  } else if constexpr (weights) {
    input = src.data[blockIdx.z];
  } else {
    input = src + blockIdx.z * group_stride;
  }
  const int out = blockIdx.z * rows * cols;
  if constexpr (write_row) {
    row += out;
    sr += out / 32;
  }
  if constexpr (write_col) {
    col += out;
    sc += out / 32;
  }
  const int64_t count = (transpose && splits && lane < groups) ? splits[lane] : 0;
  uint4 in[4], mag[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    in[i] = *reinterpret_cast<const uint4*>(input + (y + i) * row_stride + x);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 v = in[i];
    mag[i] = make_uint4(magnitude(v.x), magnitude(v.y), magnitude(v.z), magnitude(v.w));
  }

  int height = rows, first = 0;
  if constexpr (!transpose) {
    // One warp per row tile still checks the grouped alignment contract for
    // row-only and plain-scale casts, which otherwise need no panel lookup.
    if (splits && ((write_col && swizzled) || (blockIdx.x == 0 && warp == 0))) {
      grouped_panel(src.offsets, splits, groups, y0, rows, cols, first, height);
    }
  } else if (splits) {
    transpose_panel(count, groups, y0, rows, first, height);
  }
  // Each expert begins on a 128-row boundary. A CTA covers a full
  // 128x4 GEMM scale panel, a half panel or a quarter panel.
  const int base = first * cols;
  const int panel_r =
      (blockIdx.y / (128 / TileRows) * (cols / 128) + blockIdx.x / (128 / TileCols)) * 512;
  const int panel_c = base / 32 + (blockIdx.x / (128 / TileCols) * (height / 128) +
                                   (blockIdx.y * TileRows - first) / 128) *
                                      512;

  unsigned er = 0, ec = 0;
  __shared__ __align__(16) uint2 rows_buf[4][TileRows / 4][kWarpCols][4];
  __shared__ __align__(16) uint2 cols_buf[4][TileRows / 4][kWarpCols][4];
  __shared__ __align__(16) Byte rs[32][kWarps], cs[32][kWarps];

  uint2 result[4] = {};
  quantize_warp<Mode, weights>(in, mag, lane, er, ec, [&](int i, uint2 packed, uint2 column) {
    const int stripe = (warp / kWarpCols) * 8 + lane / 4;
    const int slot = (warp % kWarpCols) ^ (TileCols == 64 ? 0 : lane / 4 % 4);
    if constexpr (write_row) rows_buf[i][stripe][slot][lane % 4] = packed;
    if constexpr (write_col && !transpose) cols_buf[i][stripe][slot][lane % 4] = column;
    if constexpr (transpose) result[i] = column;
  });

  if constexpr (write_row) rs[lane][warp] = ((er + 64u) >> 7) - 8;
  if constexpr (write_col) {
    const int c = lane % 4 * 8 + lane / 4;
    const Byte scale = ((ec + 0x00400040u) >> (7 + (lane & 4) * 4)) - 8;
    if (swizzled) {
      cs[c][warp % kWarpCols * kWarpRows + warp / kWarpCols] = scale;
    } else {
      sc[y0 / 32 * cols + x0 + c] = scale;
    }
  }

  __shared__ __align__(16) unsigned tile[8][4 * kWarps][8];
  if constexpr (transpose) {
    // Transpose two 4x4 byte squares per thread. XOR permutes 32-byte
    // segments in shared memory. The reader below undoes the same XOR.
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
        const int r = 4 * j + 2 * k;
        const int sector = ((warp % kWarpCols) * 4 + lane % 4) ^
                           (warp / kWarpCols * (4 * kWarpCols + 1)) ^ (r * kWarpRows);
        tile[r][sector][lane / 4] = __byte_perm(ab, cd, 0x5410);
        tile[r + 1][sector ^ kWarpRows][lane / 4] = __byte_perm(ab, cd, 0x7632);
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    if constexpr (write_row) {
      if (swizzled) {
        store_panel<TileRows, TileCols>(sr + panel_r + lane * 16, rs[lane], blockIdx.y, blockIdx.x);
      } else {
        using Pack = std::conditional_t<TileCols == 128, unsigned, unsigned short>;
#pragma unroll
        for (int i = 0; i < kWarpRows; ++i) {
          const int r = blockIdx.y * TileRows + i * 32 + lane;
          *reinterpret_cast<Pack*>(sr + r * (cols / 32) + blockIdx.x * kWarpCols) =
              *reinterpret_cast<Pack*>(&rs[lane][i * kWarpCols]);
        }
      }
    }
    if constexpr (write_col) {
      if (swizzled) {
        store_panel<TileCols, TileRows>(sc + panel_c + lane * 16, cs[lane], blockIdx.x, blockIdx.y);
      }
    }
  }

  // Each lane writes two 16-byte vectors per orientation.
#pragma unroll
  for (int i = 0; i < 2; i++) {
    if constexpr (transpose) {
      constexpr int kLanes = TileRows / 16;
      const int r = warp * (64 / kLanes) + i * (32 / kLanes) + lane / kLanes;
      const int dst = base + (blockIdx.x * TileCols + r) * height +
                      (blockIdx.y * TileRows - first) + lane % kLanes * 16;
      const int sector =
          (lane / 2 % kWarpRows * (4 * kWarpCols + 1)) ^ (r / 8) ^ (r % 8 * kWarpRows);
      *reinterpret_cast<uint4*>(col + dst) =
          *reinterpret_cast<uint4*>(&tile[r % 8][sector][lane % 2 * 4]);
    }
    const int stripe = i * (TileRows / 8) + warp / 4 * (TileCols / 32) + lane / (TileCols / 16);
    const int m = blockIdx.y * TileRows + stripe * 4 + warp % 4;
    const int slot = lane / 2 % kWarpCols ^ (TileCols == 64 ? 0 : lane / 8);
    const int dst_r = m * cols + blockIdx.x * TileCols + lane % (TileCols / 16) * 16;
    if constexpr (write_row) {
      *reinterpret_cast<uint4*>(row + dst_r) =
          *reinterpret_cast<uint4*>(&rows_buf[warp % 4][stripe][slot][lane % 2 * 2]);
    }
    if constexpr (write_col && !transpose) {
      *reinterpret_cast<uint4*>(col + dst_r) =
          *reinterpret_cast<uint4*>(&cols_buf[warp % 4][stripe][slot][lane % 2 * 2]);
    }
  }
#endif
}

template <Output Mode = Output::kTranspose, typename Input>
void launch_mxfp8(Input src, const int64_t* splits, int groups, int rows, int cols,
                  int group_stride, int row_stride, void* row, void* col, void* sr, void* sc,
                  cudaStream_t stream) {
  const int batches = splits ? 1 : groups;
  auto launch = [&](auto row_tag, auto col_tag) {
    constexpr int tile_m = decltype(row_tag)::value;
    constexpr int tile_n = decltype(col_tag)::value;
    const dim3 grid(cols / tile_n, rows / tile_m, batches);
    v900_quantize_mxfp8<tile_m, tile_n, Mode><<<grid, tile_m * tile_n / 32, 0, stream>>>(
        src, static_cast<Byte*>(row), static_cast<Byte*>(col), static_cast<Byte*>(sr),
        static_cast<Byte*>(sc), rows, cols, splits, groups, group_stride, row_stride);
  };
  // On V900P the smaller CTA avoids a long last wave for small grids.
  using Small = std::integral_constant<int, 64>;
  using Large = std::integral_constant<int, 128>;
  constexpr int kLarge = 20 * 1024 * 1024;
  const auto total = int64_t{rows} * cols * batches;
  // The private expert path requires a physically transposed second
  // output. Keep dense batches, weights and public grouped casts unchanged.
  if constexpr (Mode == Output::kTranspose && !std::is_same_v<Input, WeightList>) {
    if (splits && row_stride == cols && rows % 128 == 0 && cols % 128 == 0 &&
        rows / 32 <= 65535 && reinterpret_cast<uintptr_t>(src) % 16 == 0) {
      // The original split lookup handles one warp of experts. Use the
      // two-range lookup at every matrix size when there are more than 32.
      if (groups > 32 ||
          (total >= 16 * 1024 * 1024 && getenv<int>("NVTE_V900_MX_TRANSPOSE_TILE", 1))) {
        alignas(128) CUtensorMap map{};
        SimpleTensor tensor(const_cast<uint16_t*>(src), {}, DType::kBFloat16);
        create_2D_tensor_map(map, tensor, rows, cols, 32, 128, cols, 0, 16);
        auto run = [&](auto wide, auto adjacent) {
          constexpr unsigned step = decltype(adjacent)::value;
          const dim3 grid(cols / 128 * step, rows / (128 * step));
          v900_warp_transpose_mxfp8<decltype(wide)::value, step><<<grid, 128, 0, stream>>>(
              map, splits, groups, rows, cols, static_cast<Byte*>(row), static_cast<Byte*>(col),
              static_cast<Byte*>(sr), static_cast<Byte*>(sc));
        };
        auto dispatch = [&](auto wide) {
          if (rows % 256 == 0 && total <= 64 * 1024 * 1024)
            run(wide, std::integral_constant<unsigned, 2>{});
          else
            run(wide, std::integral_constant<unsigned, 1>{});
        };
        if (groups <= 32)
          dispatch(std::false_type{});
        else
          dispatch(std::true_type{});
        NVTE_CHECK_CUDA(cudaGetLastError());
        return;
      }
    }
  }
  // Use TMA for contiguous activations with explicit splits and both outputs.
  // This grid uses a 64-row tile, so check its y extent independently.
  if constexpr (Mode == Output::kBoth ||
                (Mode == Output::kTranspose && !std::is_same_v<Input, WeightList>)) {
    GroupedInput input;
    if constexpr (Mode == Output::kBoth) {
      input = src;
    } else {
      input = {src, nullptr, nullptr, true};
    }
    if (splits && input.swizzled && row_stride == cols && rows % 128 == 0 && cols % 128 == 0 &&
        total >= kLarge && rows / 64 <= 65535 &&
        reinterpret_cast<uintptr_t>(input.data) % 16 == 0) {
      CUtensorMap map{};
      SimpleTensor tensor(const_cast<unsigned short*>(input.data), {}, DType::kBFloat16);
      create_2D_tensor_map(map, tensor, rows, cols, 64, 64, cols, 0, 16);
      v900_stream_mxfp8<Mode><<<dim3(cols / 128, rows / 64), 128, 0, stream>>>(
          map, splits, input.offsets, input.noop, groups, rows, cols, static_cast<Byte*>(row),
          static_cast<Byte*>(col), static_cast<Byte*>(sr), static_cast<Byte*>(sc));
      NVTE_CHECK_CUDA(cudaGetLastError());
      return;
    }
  }
  if (total < 5 * 1024 * 1024)
    launch(Small{}, Small{});
  else if (total < kLarge)
    launch(Small{}, Large{});
  else
    launch(Large{}, Large{});
  NVTE_CHECK_CUDA(cudaGetLastError());
}

// Plain MXFP8 stores both E4M3 buffers in the original matrix order.
// One CTA handles four 32x32 squares. Each warp computes both reductions
// locally, then the CTA coalesces pairs of 8-byte results into 16-byte stores.
constexpr int kDenseRows = 32;
constexpr int kDenseCols = 128;

template <Output Mode, bool gemm>
__global__ void __launch_bounds__(128)
    v900_dense_mxfp8(const __grid_constant__ CUtensorMap src, Byte* __restrict__ row,
                     Byte* __restrict__ col, Byte* __restrict__ sr, Byte* __restrict__ sc, int rows,
                     int cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
  constexpr bool write_row = Mode != Output::kColumn;
  constexpr bool write_col = Mode != Output::kRow;
  // Match the existing cast-only specializations, including the sign of zero.
  constexpr bool kPreserveZero = gemm || !write_row;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int bx = blockIdx.x, by = blockIdx.y;

  // A single 8 KiB AIU read feeds both directions. Only the issuing
  // lane uses the mbarrier. Publish the completed tile to all four warps.
  __shared__ __align__(1024) uint4 buf[kDenseRows][kDenseCols / 8];
  __shared__ uint64_t done;
  if (threadIdx.x == 0) {
    ptx::mbarrier_init(&done, 1);
    ptx::fence_proxy_async_shared_cta();
    ptx::mbarrier_arrive_expect_tx(&done, sizeof(buf));
    ptx::cp_async_bulk_tensor_2d_global_to_shared_cta(reinterpret_cast<uint64_t*>(buf),
                                                      reinterpret_cast<const uint64_t*>(&src),
                                                      bx * kDenseCols, by * kDenseRows, &done);
    ptx::mbarrier_wait_parity(&done, 0);
    ptx::mbarrier_invalid(&done);
  }
  __syncthreads();
  __shared__ __align__(16) uint2 r_tmp[4][8][4][4], c_tmp[4][8][4][4];
  uint4 in[4], mag[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) in[i] = buf[lane / 4 * 4 + i][warp * 4 + lane % 4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 v = in[i];
    mag[i] = make_uint4(magnitude(v.x), magnitude(v.y), magnitude(v.z), magnitude(v.w));
  }
  unsigned er = 0, ec = 0, inv_row = 0, inv_col = 0;
  bool all_nan = false;
  __shared__ __align__(16) Byte rs[32][4], cs[32][4];
  if constexpr (write_row) {
    unsigned ar[4];
    // Reduce-scatter four local row maxima over the four adjacent lanes.
    // Lane t owns row t. Each row needs just one exponent calculation.
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint4 m4 = mag[i];
      ar[i] = amax2(amax2(m4.x, m4.y), amax2(m4.z, m4.w));
    }
    er = reduce_pair<2>(reduce_pair<1>(ar[0], ar[1], lane), reduce_pair<1>(ar[2], ar[3], lane),
                        lane);
    er = amax2(er, __byte_perm(er, er, 0x1032));
    er = exponents(er, inv_row);
  }

  unsigned invs[4];
  if constexpr (write_col) {
    unsigned ac[4];
    // For columns, lane bits 3 and 4 select one pair, bit 2 selects the
    // scale byte to write. Both lanes need the pair for conversion.
#pragma unroll
    for (int j = 0; j < 4; j++) {
      unsigned a = reinterpret_cast<unsigned*>(&mag[0])[j];
#pragma unroll
      for (int i = 1; i < 4; i++) {
        a = amax2(a, reinterpret_cast<unsigned*>(&mag[i])[j]);
      }
      ac[j] = a;
    }
    ec = reduce_pair<16>(reduce_pair<8>(ac[0], ac[1], lane), reduce_pair<8>(ac[2], ac[3], lane),
                         lane);
    ec = amax2(ec, __shfl_xor_sync(0xffffffff, ec, 4));
    // The plain two-direction cast emits 255 for all-NaN columns.
    // Inspect the selected half before exponents() applies its floor.
    if constexpr (write_row && !gemm) all_nan = ((ec >> ((lane & 4) * 4)) & 0x7fffu) > 0x7f80u;
    ec = exponents(ec, inv_col);

#pragma unroll
    for (int j = 0; j < 4; j++) invs[j] = __shfl_sync(0xffffffff, inv_col, (lane % 8) + j * 8);
  }

  // Convert each live BF16 pair once per requested direction.

#pragma unroll
  for (int i = 0; i < 4; i++) {
    float f = 0;
    if constexpr (write_row) f = __uint_as_float(__shfl_sync(0xffffffff, inv_row, i, 4) << 16);
    uint2 packed = {}, result = {};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const unsigned v = reinterpret_cast<unsigned*>(&in[i])[j];
      if constexpr (write_row) {
        reinterpret_cast<unsigned*>(&packed)[j / 2] |= convert<kPreserveZero>(v, f, f)
                                                       << (16 * (j % 2));
      }
      if constexpr (write_col) {
        const float s0 = __uint_as_float(invs[j] << 16);
        const float s1 = __uint_as_float(invs[j] & 0xffff0000u);
        reinterpret_cast<unsigned*>(&result)[j / 2] |= convert<kPreserveZero>(v, s0, s1)
                                                       << (16 * (j % 2));
      }
    }

    // XOR permutes the four 32-byte segments of each row in shared memory.
    const int slot = warp ^ (lane / 4 % 4);
    if constexpr (write_row) r_tmp[i][lane / 4][slot][lane % 4] = packed;
    if constexpr (write_col) c_tmp[i][lane / 4][slot][lane % 4] = result;
  }
  if constexpr (write_row) rs[lane][warp] = ((er + 64u) >> 7) - 8;
  if constexpr (write_col) {
    const int c = lane % 4 * 8 + lane / 4;
    const Byte val = all_nan ? 255 : ((ec + 0x00400040u) >> (7 + (lane & 4) * 4)) - 8;
    if constexpr (gemm)
      cs[c][warp] = val;
    else
      sc[by * cols + bx * kDenseCols + warp * 32 + c] = val;
  }
  __syncthreads();
  if (warp == 0) {
    // Each CTA contributes one quarter of each 512-byte GEMM scale panel.
    if constexpr (write_row) {
      const int panel = (by / 4 * (cols / 128) + bx) * 512;
      const int dst =
          gemm ? panel + lane * 16 + by % 4 * 4 : (by * kDenseRows + lane) * (cols / 32) + bx * 4;
      *reinterpret_cast<unsigned*>(sr + dst) = *reinterpret_cast<unsigned*>(rs[lane]);
    }
    if constexpr (write_col && gemm) {
      const int panel = (bx * (rows / 128) + by / 4) * 512;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        sc[panel + (lane + 32 * j) * 4 + by % 4] = cs[lane / 4 + j * 8][lane % 4];
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int strip = i * 4 + lane / 8;
    const int slot = lane / 2 % 4 ^ (lane / 8);
    const int dst = (by * kDenseRows + strip * 4 + warp) * cols + bx * kDenseCols + lane % 8 * 16;
    if constexpr (write_row)
      *reinterpret_cast<uint4*>(row + dst) =
          *reinterpret_cast<uint4*>(&r_tmp[warp][strip][slot][lane % 2 * 2]);
    if constexpr (write_col)
      *reinterpret_cast<uint4*>(col + dst) =
          *reinterpret_cast<uint4*>(&c_tmp[warp][strip][slot][lane % 2 * 2]);
  }
#endif
}

}  // namespace

bool try_v900_quantize(const Tensor& input, Tensor& output, cudaStream_t stream) {
  const auto [rows, cols] = input.flat_2d_dims();
  const bool row = output.has_data(), col = output.has_columnwise_data();
  // The original kernels handle padded panels, alternate dtypes, amax
  // collection and shapes that need wide indices or a different grid.
  const auto aligned = [](const void* p) { return p && reinterpret_cast<uintptr_t>(p) % 16 == 0; };
  if (input.dtype() != DType::kBFloat16 || output.dtype() != DType::kFloat8E4M3 ||
      output.amax.dptr || (!row && !col) || !rows || !cols || rows % 128 || cols % 128 ||
      rows > 65535 * kDenseRows || rows > INT_MAX / cols || !aligned(input.data.dptr) ||
      (row && (!aligned(output.data.dptr) || !aligned(output.scale_inv.dptr) ||
               output.scale_inv.shape.size() != 2 || output.scale_inv.shape[1] != cols / 32)) ||
      (col &&
       (output.columnwise_data.dtype != DType::kFloat8E4M3 ||
        !aligned(output.columnwise_data.dptr) || !aligned(output.columnwise_scale_inv.dptr) ||
        output.columnwise_scale_inv.shape.size() != 2 ||
        output.columnwise_scale_inv.shape[1] != cols)))
    return false;
  if (cuda::sm_arch() != 90 || !getenv<int>("NVTE_V900_MX_QUANTIZE", 1)) return false;
  const int m = rows, k = cols;
  alignas(128) CUtensorMap map{};
  create_2D_tensor_map(map, input.data, rows, cols, kDenseRows, kDenseCols, k, 0, 16);
  const dim3 grid(k / kDenseCols, m / kDenseRows);
  const bool gemm = output.with_gemm_swizzled_scales;
  auto launch = [&](auto mode) {
    constexpr auto dir = decltype(mode)::value;
    auto apply = [&](auto layout) {
      v900_dense_mxfp8<dir, decltype(layout)::value>
          <<<grid, 128, 0, stream>>>(map, static_cast<Byte*>(output.data.dptr),
                                     static_cast<Byte*>(output.columnwise_data.dptr),
                                     static_cast<Byte*>(output.scale_inv.dptr),
                                     static_cast<Byte*>(output.columnwise_scale_inv.dptr), m, k);
    };
    if (gemm)
      apply(std::true_type{});
    else
      apply(std::false_type{});
  };
  if (row && col)
    launch(std::integral_constant<Output, Output::kBoth>{});
  else if (row)
    launch(std::integral_constant<Output, Output::kRow>{});
  else
    launch(std::integral_constant<Output, Output::kColumn>{});
  NVTE_CHECK_CUDA(cudaGetLastError());
  return true;
}

bool try_v900_group_quantize(const GroupedTensor& input, GroupedTensor& output, const Tensor& noop,
                             cudaStream_t stream) {
  const size_t rows = input.logical_shape.data[0];
  const size_t cols = input.logical_shape.data[1];
  const size_t groups = output.num_tensors;
  const bool uniform = output.all_same_shape();
  const bool row = output.has_data(), col = output.has_columnwise_data();
  const auto aligned = [](const void* ptr) {
    return ptr && reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
  };
  // Only the cast-only BF16 -> E4M3 case has the same rounding as the V900
  // activation path. Keep the original kernel for padded widths and large indices.
  if (input.dtype() != DType::kBFloat16 || output.dtype() != DType::kFloat8E4M3 ||
      (col && output.columnwise_data.dtype != DType::kFloat8E4M3) || !aligned(input.data.dptr) ||
      (row && (!aligned(output.data.dptr) || !aligned(output.scale_inv.dptr))) ||
      (col &&
       (!aligned(output.columnwise_data.dptr) || !aligned(output.columnwise_scale_inv.dptr)))) {
    return false;
  }
  if (groups == 0 || groups > INT_MAX - 32 || rows == 0 || cols == 0 || cols % 128 ||
      rows > INT_MAX / cols) {
    return false;
  }
  const size_t m = uniform ? rows / groups : rows;
  if (m > 65535 * 64 || (uniform && (groups > 65535 || rows % groups || m % 128))) return false;
  if (!uniform && (!output.first_dims.dptr || output.first_dims.dtype != DType::kInt64 ||
                   output.first_dims.numel() < groups || !output.tensor_offsets.dptr ||
                   output.tensor_offsets.dtype != DType::kInt64 ||
                   output.tensor_offsets.numel() < groups + 1)) {
    return false;
  }
  if (cuda::sm_arch() != 90 || !getenv<int>("NVTE_V900_MX_GROUP_QUANTIZE", 1)) return false;

  const GroupedInput src{static_cast<const unsigned short*>(input.data.dptr),
                         static_cast<const int64_t*>(output.tensor_offsets.dptr),
                         static_cast<const float*>(noop.data.dptr),
                         output.with_gemm_swizzled_scales};
  const auto* splits = static_cast<const int64_t*>(output.first_dims.dptr);
  auto launch = [&](auto mode) {
    launch_mxfp8<decltype(mode)::value>(
        src, splits, groups, m, cols, m * cols, cols, output.data.dptr, output.columnwise_data.dptr,
        output.scale_inv.dptr, output.columnwise_scale_inv.dptr, stream);
  };
  if (row && col)
    launch(std::integral_constant<Output, Output::kBoth>{});
  else if (row)
    launch(std::integral_constant<Output, Output::kRow>{});
  else
    launch(std::integral_constant<Output, Output::kColumn>{});
  return true;
}
#endif

void v900_mxfp8_quantize_transpose(const void* input, const int64_t* splits, int groups, int rows,
                                   int cols, int group_stride, int row_stride, void* row, void* col,
                                   void* sr, void* sc, cudaStream_t stream) {
#if defined(__HGGCCC__)
  NVTE_CHECK(cuda::sm_arch() == 90, "MXFP8 expert transpose requires V900");
  // Wider expert lists require the aligned, explicit-split path.
  NVTE_CHECK(!splits || (groups > 0 && groups <= 32) ||
                 (groups > 32 && groups <= 64 && rows > 0 && cols > 0 && rows % 128 == 0 &&
                  cols % 128 == 0 && rows / 32 <= 65535 && row_stride == cols &&
                  reinterpret_cast<uintptr_t>(input) % 16 == 0),
             "Invalid V900 expert transpose shape or split count");
  launch_mxfp8(static_cast<const unsigned short*>(input), splits, groups, rows, cols, group_stride,
               row_stride, row, col, sr, sc, stream);
#else
  NVTE_ERROR("MXFP8 expert transpose requires the PPU compiler");
#endif
}

void v900_mxfp8_multi_quantize(const void* const* inputs, int groups, int rows, int cols, void* row,
                               void* col, void* sr, void* sc, cudaStream_t stream) {
#if defined(__HGGCCC__)
  NVTE_CHECK(cuda::sm_arch() == 90 && groups > 0 && groups <= 32,
             "MXFP8 weight list requires V900 and 1..32 tensors");
  WeightList list{};
  for (int i = 0; i < groups; ++i) list.data[i] = static_cast<const unsigned short*>(inputs[i]);
  launch_mxfp8(list, nullptr, groups, rows, cols, 0, cols, row, col, sr, sc, stream);
#else
  NVTE_ERROR("MXFP8 weight list requires the PPU compiler");
#endif
}

}  // namespace transformer_engine::rtc

/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#pragma once

#include "cutlass/gemm/kernel/nvte_grouped_gemm_traits.hpp"
#include "cutlass/gemm/kernel/nvte_grouped_tensor.hpp"
#include "mega_moe_fused_args.h"
#include "mega_moe_fused_protocol.cuh"
#if TRAIN_WGRAD
#include "mega_moe_grad_args.h"
#include "mega_moe_wgrad.cuh"
#endif

#if TRAIN_ACTIVATION
namespace cute {

struct MegaMoETrainPairedBLoad {};
template <>
struct Copy_Traits<MegaMoETrainPairedBLoad>
    : Copy_Traits<PPU0015_AIU_LOAD<Int<256 * 64 * 16>, cutlass::bfloat16_t, false, 256, 64, true>> {
  template <class TS, class LS, class TD, class LD>
  CUTE_DEVICE friend void copy_unpack(Copy_Traits const &, Tensor<TS, LS> const &src,
                                      Tensor<TD, LD> &dst) {
    auto *out = raw_pointer_cast(dst.data());
    auto const *input = src.data().ptr_.get();
    auto c = src.data().coord_;
    const int k = get<0>(c), n = get<1>(c) / 2;
    auto const *base = static_cast<const cutlass::bfloat16_t *>(input) + size_t(n) * TRAIN_K;
    constexpr uint64_t row = uint64_t(sizeof(cutlass::bfloat16_t)) * TRAIN_K;
    constexpr uint64_t part = uint64_t(TRAIN_N / 2) * row;
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
        "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;" ::"r"(out),
        "l"(base), "r"(TRAIN_K), "r"(128), "r"(2), "r"(64), "r"(128), "r"(2),
        "l"(row), "l"(part), "r"(k), "r"(0), "r"(0), "r"(0));
  }
};
}  // namespace cute
#endif


namespace {
using namespace transformer_engine::rtc;
using B = cutlass::bfloat16_t;
#ifdef TRAIN_HALF_SCATTER
static_assert(TRAIN_SCATTER_ONLY && !TRAIN_PULL && NVTE_GG_TRANS_B && TRAIN_K == 512 &&
              TRAIN_N == 2048);
constexpr int kTileRows = 128;
#else
constexpr int kTileRows = 256;
#endif
#ifdef TRAIN_NARROW_SCATTER
static_assert(TRAIN_SCATTER_ONLY && !TRAIN_PULL && !NVTE_GG_TRANS_B && TRAIN_K == 1024 &&
              TRAIN_N == 2048 && kTileRows == 256);
constexpr int kTileCols = 128;
#else
constexpr int kTileCols = 256;
#endif
constexpr bool kSplitScatter = kTileRows == 128 || kTileCols == 128;
// For Qwen's short FC2 projection, four 32-wide stages keep the same
// shared memory footprint as two 64-wide stages.
constexpr int kTileK = kTileRows == 128 ? 32 : 64;
constexpr int kStages = kTileRows == 128 ? 4 : 3;
using Traits = transformer_engine::grouped_gemm_rtc::GemmTraits<
    false, NVTE_GG_TRANS_B, 89, B, kTileRows, kTileCols, kTileK, kStages>;
using Gemm =
    cutlass::gemm::kernel::NvteNativeGrouped<Traits::CollectiveMainloop, Traits::CollectiveEpilogue,
                                             false, TRAIN_N, TRAIN_K>;
static_assert(Gemm::MaxThreadsPerBlock == (kSplitScatter ? 256 : 512));
static_assert(Gemm::SharedStorageSize ==
              (kTileCols == 128 ? 147456 : (kTileRows == 128 ? 98304 : 196608)));
#if TRAIN_ACTIVATION
static_assert(TRAIN_PULL && NVTE_GG_TRANS_B && !TRAIN_SCATTER_ONLY);
static_assert(TRAIN_N % 256 == 0 && TRAIN_K % 256 == 0);
using NormalMainloop = Traits::CollectiveMainloop;
using NormalBCopy = NormalMainloop::GmemTiledCopyB;
using PairedBCopy = cute::TiledCopy<cute::Copy_Atom<cute::MegaMoETrainPairedBLoad, B>,
                                   NormalBCopy::TiledLayout_TV, NormalBCopy::Tiler_MN>;
using ActivationMainloop = cutlass::gemm::collective::CollectiveMma<
    NormalMainloop::ArchTag, NormalMainloop::DispatchPolicy, NormalMainloop::TileShape,
    NormalMainloop::ElementA, NormalMainloop::StrideA, NormalMainloop::ElementB,
    NormalMainloop::StrideB, NormalMainloop::TiledMma, NormalMainloop::GmemTiledCopyA,
    NormalMainloop::SmemLayoutAtomA, NormalMainloop::SmemCopyAtomA, NormalMainloop::TransformA,
    PairedBCopy, NormalMainloop::SmemLayoutAtomB, NormalMainloop::SmemCopyAtomB,
    NormalMainloop::TransformB>;
static_assert(sizeof(ActivationMainloop::SharedStorage) == 196608);
static_assert(cute::size(ActivationMainloop::TiledMma{}) == 512);
static_assert(cute::size<0>(ActivationMainloop::TileShape{}) == 256 &&
              cute::size<1>(ActivationMainloop::TileShape{}) == 256 &&
              cute::size<2>(ActivationMainloop::TileShape{}) == 64 &&
              ActivationMainloop::DispatchPolicy::Stages == 3);

// Match Triton's div.full semantics at the FP32 underflow boundary.
__device__ __forceinline__ float arithmetic_sigmoid(float gate) {
  const float exponent = __fmul_rn(-gate, 1.4426950408889634f);
#if TRAIN_FAST_FC1
  // Scale the denominator to keep the reciprocal normal even at FLT_MAX.
  // Multiplication restores the subnormal sigmoid tail for BF16 gates.
  float e, reciprocal;
  asm("ppu.ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(exponent));
  const float denominator = __fmul_rn(0.25f, __fadd_rn(1.f, e));
  asm("ppu.rcp.approx.ftz.f32 %0, %1;" : "=f"(reciprocal) : "f"(denominator));
  return __fmul_rn(0.25f, reciprocal);
#else
  const float denominator = __fadd_rn(1.f, __exp2f(exponent));
  float result;
  asm("ppu.div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(1.f), "f"(denominator));
  return result;
#endif
}

#if TRAIN_FAST_FC1
__device__ __forceinline__ float *sigmoid_table() {
  extern __shared__ char smem[];
  return reinterpret_cast<float *>(smem + Gemm::SharedStorageSize);
}

constexpr unsigned kSigmoidMin = 0x32c0u;
constexpr unsigned kSigmoidMax = kSigmoidMin + 4095u;

#if TRAIN_SITU_LUT
// Rounded BF16 projections give exact indices, with no interpolation.
// Keep both signs of 4*tanh(g/4)*sigmoid(g) and only positive 25*tanh(u/25).
// In the tiny linear region, division by 25 and multiplication by 25
// still round separately. For normal quotients the rounding pattern
// repeats at every exponent. Keep one full mantissa interval for it.
// Keep all inputs below 0x0300 verbatim to cover subnormal quotients.
constexpr unsigned kUpTiny = 0x0300u;
constexpr unsigned kUpBase = 0x3700u;
constexpr unsigned kUpOffset = kUpBase - kUpTiny;
constexpr unsigned kUpMax = kUpOffset + 4095u;

__device__ __forceinline__ void fill_situ_table() {
  float *table = sigmoid_table();
  // Persistent CTAs reuse these values across all their tiles.
#pragma unroll 1
  for (unsigned i = threadIdx.x; i < 4096; i += blockDim.x) {
    const float g = __uint_as_float((kSigmoidMin + i) << 16);
    const unsigned up_bits = i < kUpTiny ? i : kUpOffset + i;
    const float u = __uint_as_float(up_bits << 16);
    const float a = 4.f * tanhf(g / 4.f);
    table[i] = __fmul_rn(a, arithmetic_sigmoid(g));
    table[4096 + i] = __fmul_rn(-a, arithmetic_sigmoid(-g));
    table[8192 + i] = 25.f * tanhf(u / 25.f);
  }
  __syncthreads();
}

__device__ __forceinline__ float situ_gate(float g) {
  const unsigned bits = __float_as_uint(g) >> 16;
  const unsigned mag = bits & 0x7fffu;
  const unsigned slot = min(max(mag, kSigmoidMin), kSigmoidMax) - kSigmoidMin;
  const float v = sigmoid_table()[slot + ((bits & 0x8000u) >> 3)];
  // Below this range sigmoid rounds to 0.5 and tanh is linear in FP32.
  const float y = mag < kSigmoidMin ? __fmul_rn(g, 0.5f) : v;
  return mag > 0x7f80u ? g : y;
}

__device__ __forceinline__ float situ_up(float u) {
  const unsigned bits = __float_as_uint(u);
  const unsigned mag = (bits >> 16) & 0x7fffu;
  const unsigned shift = mag >= kUpTiny && mag < kUpBase ? kUpBase - (mag & 0x7f80u) : 0u;
  const unsigned slot = mag < kUpTiny ? mag : min(mag + shift, kUpMax) - kUpOffset;
  const unsigned v = __float_as_uint(sigmoid_table()[8192 + slot]) - (shift << 16);
  return mag > 0x7f80u ? u : __uint_as_float(v | (bits & 0x80000000u));
}
#endif

__device__ __forceinline__ void fill_sigmoid_table() {
  // The table covers both signs. Its endpoints already round to 0.5
  // and 0 or 1 in arithmetic_sigmoid, including the scaled reciprocal tail.
  for (unsigned i = threadIdx.x; i < 8192; i += blockDim.x) {
    const unsigned bits = kSigmoidMin + (i & 4095u) + ((i & 4096u) << 3);
    sigmoid_table()[i] = arithmetic_sigmoid(__uint_as_float(bits << 16));
  }
  __syncthreads();
}
#endif

__device__ __forceinline__ float training_sigmoid(float gate) {
#if TRAIN_FAST_FC1
  const unsigned bits = __float_as_uint(gate) >> 16;
  // Clamp in BF16 bit order. All finite inputs and infinities then take
  // the same lookup path. Preserve the PPU arithmetic result for NaNs.
  const unsigned magnitude = bits & 0x7fffu;
  const unsigned index = min(max(magnitude, kSigmoidMin), kSigmoidMax) - kSigmoidMin;
  const float result = sigmoid_table()[index + ((bits & 0x8000u) >> 3)];
  const unsigned nan_mask = magnitude > 0x7f80u ? 0x7fffffffu : 0u;
  return __uint_as_float(__float_as_uint(result) | nan_mask);
#else
  return arithmetic_sigmoid(gate);
#endif
}

// Save the original BF16 projections in z. Backward needs the unclipped values
// to distinguish exact endpoints from values outside the clamp.
__device__ __forceinline__ float training_swiglu(float g, float u, float limit) {
  if (limit > 0.f) {
    g = g > limit ? limit : g;
    u = u > limit ? limit : (u < -limit ? -limit : u);
#if TRAIN_FAST_FC1
    // A clipped FP32 gate need not lie on the BF16 grid used by the lookup table.
    if ((__float_as_uint(g) & 0xffffu) != 0u) {
      return __fmul_rn(__fmul_rn(g, arithmetic_sigmoid(g)), u);
    }
#endif
  }
  return __fmul_rn(__fmul_rn(g, training_sigmoid(g)), u);
}

struct ActivationEpilogue {
  template <class Acc, class Mma, class Shape>
  CUTLASS_DEVICE static void store(const MegaMoETrainArgs &p, int start, int column,
                                   const Acc &acc, Mma mma, Shape shape, int tid) {
    using namespace cute;
    constexpr int intermediate = TRAIN_N / 2;
    static_assert(decltype(size(acc))::value == 128);
    auto ident = make_identity_tensor(take<0, 2>(shape));
    auto coords = mma.get_thread_slice(tid).partition_C(ident);
    auto *z = static_cast<B *>(p.d) + int64_t(start) * TRAIN_N + column * 128;
    auto *y = static_cast<B *>(p.y) + int64_t(start) * intermediate + column * 128;
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < 8; ++row) {
      const int first = (row / 2) * 8 + (row % 2) * 2;
      const int r = get<0>(coords(first));
      const float prob = __ldbl(p.prob + start + r);
      const bool live = !(TRAIN_FAST_FC1 ? TRAIN_FC1_MASK : p.mask_padding) ||
                        static_cast<const int64_t *>(p.route)[start + r] >= 0;
      CUTLASS_PRAGMA_UNROLL
      for (int pair = 0; pair < 4; ++pair) {
        const int j = first + (pair / 2) * 32 + (pair % 2) * 4;
        const int c = get<1>(coords(j));
        cutlass::Array<float, 2> gate_acc, up_acc;
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 2; ++k) {
          gate_acc[k] = acc(j + k);
          up_acc[k] = acc(j + 64 + k);
        }
        // Same NumericArrayConverter as the linear BF16 epilogue, before
        // activation. Never evaluate SiLU on unrounded FP32 accumulators.
        const auto gate = cutlass::NumericArrayConverter<B, float, 2>{}(gate_acc);
        const auto up = cutlass::NumericArrayConverter<B, float, 2>{}(up_acc);
        cutlass::AlignedArray<B, 2> gate_out, up_out, y_out;
        cutlass::AlignedArray<float, 2> raw_out;
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 2; ++k) {
          gate_out[k] = gate[k];
          up_out[k] = up[k];
          const float g = static_cast<float>(gate[k]), u = static_cast<float>(up[k]);
#if TRAIN_SITU_LUT
          const float h = __fmul_rn(situ_gate(g), situ_up(u));
#elif TRAIN_SITU
          // SiTU-GLU with the two soft caps from Kimi K3. Round projections first.
          const float a = 4.f * tanhf(g / 4.f);
          const float b = 25.f * tanhf(u / 25.f);
          const float h = __fmul_rn(__fmul_rn(a, training_sigmoid(g)), b);
#else
          const float h = (TRAIN_FAST_FC1 && !live)
                              ? 0.f
                              : training_swiglu(g, u, p.clamp_value);
#endif
          // Padding rows stay neutral for FC2/wgrad, matching the masked save path.
          // raw is only stored when requested; backward recomputes h from z otherwise.
          raw_out[k] = live ? h : 0.f;
          y_out[k] = B(live ? __fmul_rn(h, prob) : 0.f);
        }
        *reinterpret_cast<cutlass::AlignedArray<B, 2> *>(z + int64_t(r) * TRAIN_N + c) = gate_out;
        *reinterpret_cast<cutlass::AlignedArray<B, 2> *>(
            z + int64_t(r) * TRAIN_N + intermediate + c) = up_out;
        if (!TRAIN_FAST_FC1 && p.raw != nullptr) {
          auto *raw = p.raw + int64_t(start) * intermediate + column * 128;
          *reinterpret_cast<cutlass::AlignedArray<float, 2> *>(
              raw + int64_t(r) * intermediate + c) = raw_out;
        }
        *reinterpret_cast<cutlass::AlignedArray<B, 2> *>(y + int64_t(r) * intermediate + c) = y_out;
      }
    }
  }
};
#endif

#ifndef TRAIN_SCATTER_ONLY
#define TRAIN_SCATTER_ONLY 0
#endif

// Pad each shared-memory row by one vector to distribute the transpose stores across banks.
constexpr int kReturnStride = kTileCols + 8;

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
  const auto *route = static_cast<const int64_t *>(p.route) + tile * kTileRows;
  if constexpr (kTileCols == 128) {
    const int warp = (threadIdx.x - Gemm::MaxThreadsPerBlock) / 32;
    // Pairs of warps alternate rows.
    // Each warp sends two contiguous 128-byte stripes per row.
#pragma unroll 2
    for (int r = 0; r < 32; ++r) {
      const int row = (warp / 2) * 64 + (warp % 2) + r * 2;
      const int64_t key = __ldg(route + row);
      if (key < 0) continue;
      const int peer = static_cast<int>(key >> 32);
      const auto *words = reinterpret_cast<const uint32_t *>(staging + row * kReturnStride) +
                          (threadIdx.x & 31);
      const auto value = make_uint2(words[0], words[32]);
      auto *dst = static_cast<B *>(p.peer[peer]) +
                  (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N + col * kTileCols;
      if (peer == p.rank)
        __ppu_global_store_bulk_volatile_b32x2(dst, value);
      else
        __ppu_remote_store_bulk_volatile_b32x2(dst, value);
    }
  } else if constexpr (kTileRows == 128) {
    const int warp = (threadIdx.x - Gemm::MaxThreadsPerBlock) / 32;
    // All lanes of the sending warp use the same read-only route entry.
    // A compact loop keeps the sender instruction footprint small.
#pragma unroll 1
    for (int r = 0; r < 16; ++r) {
      const int row = warp * 16 + r;
      const int64_t key = __ldg(route + row);
      const int peer = static_cast<int>(key >> 32);
      if (key < 0) continue;
      const auto value = shared_row(staging, row);
      auto *dst = static_cast<B *>(p.peer[peer]) +
                  (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N + col * 256;
      if (peer == p.rank)
        __ppu_global_store_bulk_volatile_b32x4(dst, value);
      else
        __ppu_remote_store_bulk_volatile_b32x4(dst, value);
    }
  } else {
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
    // The full-tile path reuses one buffer for every iteration.
    __syncthreads();
  }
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
  auto da = Gemm::template packed_stride<Mainloop::InternalStrideA>(kTileRows, TRAIN_K);
  auto db = Gemm::template packed_stride<Mainloop::InternalStrideB>(TRAIN_N, TRAIN_K);
  auto a = make_tensor(make_gmem_ptr(x), make_shape(Int<kTileRows>{}, Int<TRAIN_K>{}), da);
  auto b = make_tensor(make_gmem_ptr(weight), make_shape(Int<TRAIN_N>{}, Int<TRAIN_K>{}), db);
  auto coordinate = make_coord(0, column, _, 0);
  auto ga = local_tile(make_mix_tensor_like(a), Shape{}, take<0, 3>(coordinate),
                       Step<_1, Underscore, _1>{});
  auto gb = local_tile(make_mix_tensor_like(b), Shape{}, take<0, 3>(coordinate),
                       Step<Underscore, _1, _1>{});
  Mainloop::TiledMma mma;
  auto acc = partition_fragment_C(mma, take<0, 2>(Shape{}));
  clear(acc);
  Mainloop mainloop(make_shape(kTileRows, TRAIN_N, TRAIN_K), da, db);
  constexpr bool split = kSplitScatter;
  constexpr int producers = split ? Gemm::MaxThreadsPerBlock : 0;
  // Dgrad's narrower B tile uses one warp to issue both operand loads.
  mainloop.template operator()<producers, split, kTileCols == 128>(
      acc, ga, gb, acc, make_coord_iterator(shape<2>(ga)), Int<TRAIN_K / kTileK>{},
      make_coord(kTileRows, TRAIN_N - column * kTileCols, 0), static_cast<int>(threadIdx.x), smem);
  cp_async_wait<0>();
  if constexpr (split)
    __barrier_sync_count(1, producers);
  else
    __syncthreads();
  Epilogue::store_full_tile(out, kTileRows, TRAIN_N, Shape{}, coordinate, acc, mma,
                            static_cast<int>(threadIdx.x));
  if constexpr (!split) __syncthreads();
}


#if TRAIN_ACTIVATION
#if TRAIN_VECTOR_FC1
#if TRAIN_SITU_LUT
// Rounded BF16 inputs in the central interval index both tables directly.
// Handle the rare scaled, saturated and non-finite values in the scalar path.
using SituVector = cutlass::AlignedArray<B, 8>;
__device__ __forceinline__ bool try_situ_vector(const SituVector &gate, const SituVector &up,
                                                float prob, SituVector &y) {
  unsigned outside = 0;
  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < 8; ++j) {
    const unsigned g = (__float_as_uint(static_cast<float>(gate[j])) >> 16) & 0x7fffu;
    const unsigned u = (__float_as_uint(static_cast<float>(up[j])) >> 16) & 0x7fffu;
    // Each index must fit in 12 bits. The low part of the up table is
    // reserved for tiny inputs, so also reject u below kUpBase.
    outside |= (g - kSigmoidMin) | (u - kUpOffset) | ((u - kUpBase) & 0x80000000u);
  }
  if (__builtin_expect(outside < 4096u, 1)) {
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 8; ++j) {
      const unsigned gb = __float_as_uint(static_cast<float>(gate[j])) >> 16;
      const unsigned ub = __float_as_uint(static_cast<float>(up[j])) >> 16;
      const unsigned gi = (gb & 0x7fffu) - kSigmoidMin + ((gb & 0x8000u) >> 3);
      const unsigned ui = (ub & 0x7fffu) - kUpOffset;
      const float g = sigmoid_table()[gi];
      const float u = sigmoid_table()[8192 + ui];
      const float h = __fmul_rn(g, __uint_as_float(__float_as_uint(u) | ((ub & 0x8000u) << 16)));
      y[j] = B(__fmul_rn(h, prob));
    }
    return true;
  }
  // Padded rows already have the required +0 output. Check all three bit
  // patterns so negative zero, NaNs and valid zero-weight routes stay exact.
  const auto g = __builtin_bit_cast(uint4, gate);
  const auto u = __builtin_bit_cast(uint4, up);
  return (g.x | g.y | g.z | g.w | u.x | u.y | u.z | u.w | __float_as_uint(prob)) == 0;
}
#endif

// A paired MMA tile contains the gate and up halves of the same 128 columns.
// Stage its rounded accumulators so each warp writes contiguous BF16 vectors.
__device__ __forceinline__ void save_paired_activation(const MegaMoETrainArgs &p, int start,
                                                       int column, const B *stage) {
  using Vec = cutlass::AlignedArray<B, 8>;
  constexpr int width = TRAIN_N / 2;
  // The paired tile reuses the drained MMA storage below the lookup tables.
  static_assert(256 * kReturnStride * sizeof(B) <= Gemm::SharedStorageSize);
  for (int item = threadIdx.x; item < 256 * 16; item += 512) {
    const int local = item / 16, row = start + local;
    const int offset = item % 16 * 8, col = column * 128 + offset;
    const auto *from = stage + local * kReturnStride + offset;
    const auto gate = *reinterpret_cast<const Vec *>(from);
    const auto up = *reinterpret_cast<const Vec *>(from + 128);
    auto *z = static_cast<B *>(p.d) + int64_t(row) * TRAIN_N + col;
    *reinterpret_cast<Vec *>(z) = gate;
    *reinterpret_cast<Vec *>(z + width) = up;
    Vec y{};
    if (!TRAIN_FC1_MASK || static_cast<const int64_t *>(p.route)[row] >= 0) {
      const float prob = p.prob[row];
#if TRAIN_SITU_LUT
      if (try_situ_vector(gate, up, prob, y)) {
        *reinterpret_cast<Vec *>(static_cast<B *>(p.y) + int64_t(row) * width + col) = y;
        continue;
      }
#endif
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j) {
        const float g = static_cast<float>(gate[j]);
        const float u = static_cast<float>(up[j]);
#if TRAIN_SITU_LUT
        const float h = __fmul_rn(situ_gate(g), situ_up(u));
#else
        const float h = training_swiglu(g, u, p.clamp_value);
#endif
        y[j] = B(__fmul_rn(h, prob));
      }
    }
    *reinterpret_cast<Vec *>(static_cast<B *>(p.y) + int64_t(row) * width + col) = y;
  }
}
#endif

__device__ __forceinline__ void project_activation_tile(const MegaMoETrainArgs &p, int tile,
                                                        int column, char *smem) {
  using namespace cute;
  using Mainloop = ActivationMainloop;
  using Shape = Mainloop::TileShape;
  const int start = tile * 256;
  const auto *x = static_cast<const B *>(p.a) + int64_t(start) * TRAIN_K;
  const auto *weight = static_cast<const B *>(p.weight[p.expert[tile]]);
  auto da = Gemm::template packed_stride<typename Mainloop::InternalStrideA>(256, TRAIN_K);
  auto db = Gemm::template packed_stride<typename Mainloop::InternalStrideB>(TRAIN_N, TRAIN_K);
  auto a = make_tensor(make_gmem_ptr(x), make_shape(Int<256>{}, Int<TRAIN_K>{}), da);
  auto b = make_tensor(make_gmem_ptr(weight), make_shape(Int<TRAIN_N>{}, Int<TRAIN_K>{}), db);
  auto coordinate = make_coord(0, column, _, 0);
  auto ga = local_tile(make_mix_tensor_like(a), Shape{}, take<0, 3>(coordinate),
                       Step<_1, Underscore, _1>{});
  auto gb = local_tile(make_mix_tensor_like(b), Shape{}, take<0, 3>(coordinate),
                       Step<Underscore, _1, _1>{});
  typename Mainloop::TiledMma mma;
  auto acc = partition_fragment_C(mma, take<0, 2>(Shape{}));
  clear(acc);
  Mainloop mainloop(make_shape(256, TRAIN_N, TRAIN_K), da, db);
  mainloop(acc, ga, gb, acc, make_coord_iterator(shape<2>(ga)), Int<TRAIN_K / 64>{},
           make_coord(256, TRAIN_N - column * 256, 0), static_cast<int>(threadIdx.x), smem);
  cp_async_wait<0>();
  __syncthreads();
#if TRAIN_VECTOR_FC1
  auto *stage = reinterpret_cast<B *>(smem);
  ScatterEpilogue::store_full_tile(stage, 256, TRAIN_N, Shape{}, coordinate, acc, mma,
                                   static_cast<int>(threadIdx.x));
  __syncthreads();
  save_paired_activation(p, start, column, stage);
#else
  ActivationEpilogue::store(p, start, column, acc, mma, Shape{}, static_cast<int>(threadIdx.x));
#endif
  __syncthreads();
}
#endif

// Many rows late in dgrad2 have already been filled by an earlier route head.
// Resolve several independent heads per warp before issuing any peer loads.
// A partial batch must not fetch rows owned by the next phase.
template <int Rows>
__device__ __forceinline__ void pull_dgrad_batch(const MegaMoETrainArgs &p, int first,
                                                 int row_stride, int stop) {
  constexpr int segments = TRAIN_K / 256;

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
  uint4 packets[Rows][segments];
  // Load all eight 512-byte segments of each head before walking any fanout chain.
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    if (link[r] < 0) continue;
#pragma unroll
    for (int s = 0; s < segments; ++s) {
      if (src[r] < 0) {
        packets[r][s] = make_uint4(0, 0, 0, 0);
      } else if (src[r] == p.rank) {
        packets[r][s] = __ppu_global_ldcg_bulk_b32x4(from[r] + s * 256);
      } else {
        packets[r][s] = __ppu_remote_load_bulk_b32x4(from[r] + s * 256);
      }
    }
  }
  // Keep the compiler from moving dependent stores into the load batch.
  asm volatile("" ::: "memory");
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    if (link[r] < 0) continue;
    int dest = row[r], next = link[r];
#pragma unroll 1
    for (int copy = 0; copy < TRAIN_TOPK; ++copy) {
      auto *to = static_cast<B *>(p.a) + int64_t(dest) * TRAIN_K;
#pragma unroll
      for (int j = 0; j < segments; ++j)
        __ppu_global_store_bulk_volatile_b32x4(to + j * 256, packets[r][j]);
      if (next <= dest + 1 || next > p.tiles * 256) break;
      dest = next - 1;
      next = ~p.links[dest];
    }
  }
}

template <int Stripes = 1, int Rows = 1>
__device__ __forceinline__ void pull_rows(const MegaMoETrainArgs &p, int cta, int ctas, int first,
                                          int end) {
  static_assert(256 % Stripes == 0);
  constexpr int segments = TRAIN_K / 256;
  for (int row =
           first * 256 + (cta * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) / 32;
       row < end * 256; row += Rows * ctas * static_cast<int>(blockDim.x) / 32) {
    if constexpr (Rows > 1) {
      static_assert(Stripes == 1 && TRAIN_K == 2048 && TRAIN_FANOUT);
      pull_dgrad_batch<Rows>(p, row, ctas * static_cast<int>(blockDim.x) / 32, end * 256);
      continue;
    }
    int source = row;
    if constexpr (Stripes > 1) {
      const int offset = row - first * 256;
      const int rows_per_stripe = (end - first) * (256 / Stripes);
      source = first * 256 + offset / Stripes + (offset % Stripes) * rows_per_stripe;
    }
    // Bound register pressure for unusually wide inputs. One segment is 512 bytes.
    pull_row<(segments < 32 ? segments : 32)>(p, source);
  }
  fused_moe::release_warp_writes();
  __syncthreads();
}

// The staged schedule assumes four FC1 column tiles and two dgrad2 column tiles.
constexpr bool kQwenFC1 =
    TRAIN_FAST_FC1 && TRAIN_FANOUT && TRAIN_TOPK == 8 && TRAIN_K == 2048 && TRAIN_N == 1024;
constexpr bool kQwenDgrad2 = TRAIN_PULL && !NVTE_GG_TRANS_B && TRAIN_FANOUT &&
                             TRAIN_TOPK == 8 && TRAIN_K == 2048 && TRAIN_N == 512;
constexpr bool kDeepSeek = TRAIN_PULL && !TRAIN_FANOUT && TRAIN_TOPK == 6 && TRAIN_K == 5120 &&
                           ((TRAIN_FAST_FC1 && TRAIN_FC1_MASK && TRAIN_N == 4608) ||
                            (!NVTE_GG_TRANS_B && TRAIN_N == 2304));

template <int generation = 1>
__device__ __forceinline__ void grid_barrier(int *counter) {
  // Every CTA is resident in this cooperative launch.
  if (!threadIdx.x) {
    atomicAdd(counter, 1);
    if constexpr (kQwenFC1 || kQwenDgrad2 || kDeepSeek) {
      // A fast CTA can reach the second barrier before all CTAs have left the first.
      unsigned arrived;
      do {
        asm volatile("ppu.ld.acquire.sys.b32 %0, [%1];" : "=r"(arrived) : "l"(counter) : "memory");
      } while (arrived < generation * gridDim.x);
    } else {
      fused_moe::wait_epoch(counter, gridDim.x);
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void project_rows(const MegaMoETrainArgs &p, int cta, int ctas,
                                             int first, int end, char *smem) {
#if TRAIN_WGRAD
  // FC2 dgrad has full 256-row tiles. A successor may use a different
  // expert's weight, so look it up before issuing the next prologue.
  static_assert(kQwenDgrad2 && kTileRows == 256 && TRAIN_N == 2 * kTileCols);
  using DgradGemm = cutlass::gemm::kernel::NvteNativeGrouped<
      Traits::CollectiveMainloop,
      WgradRegisterEpilogue<Traits::CollectiveEpilogue, B, kTileRows, true>, false, TRAIN_N,
      TRAIN_K>;
  DgradGemm::run_stream<kTileRows, TRAIN_N>(
      first * 2 + cta, ctas, end * 2,
      [&](int task) {
        const int tile = task / 2;
        const uint64_t offset = uint64_t(tile) * kTileRows * sizeof(B);
        return DgradGemm::OutputTile{reinterpret_cast<uint64_t>(p.a) + offset * TRAIN_K,
                                     reinterpret_cast<uint64_t>(p.weight[p.expert[tile]]),
                                     reinterpret_cast<uint64_t>(p.d) + offset * TRAIN_N, task % 2};
      },
      smem);
#else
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
#if TRAIN_ACTIVATION
    project_activation_tile(p, tile, column, smem);
#else
    const auto *x = static_cast<const B *>(p.a) + int64_t(tile) * 256 * TRAIN_K;
    const auto *weight = static_cast<const B *>(p.weight[p.expert[tile]]);
    auto *out = static_cast<B *>(p.d) + int64_t(tile) * 256 * TRAIN_N;
    project_full_tile(x, weight, out, column, smem);
#endif
  }
#endif
}

// The next group may have incremented the high byte before this wait starts.
__device__ __forceinline__ void wait_first_batch(const int *counter, int expected) {
  unsigned arrived;
  do {
    asm volatile("ppu.ld.acquire.sys.b32 %0, [%1];" : "=r"(arrived) : "l"(counter) : "memory");
  } while ((arrived & 255) != expected);
}

#if TRAIN_WGRAD
namespace fc2 {
static_assert(kQwenDgrad2 && MegaMoEGradArgs::kMaxExperts == MegaMoETrainArgs::kWgradExperts);
using WeightTraits =
    transformer_engine::grouped_gemm_rtc::GemmTraits<true, false, 89, B, 256, 256, 64, 3>;
using WeightGemm = cutlass::gemm::kernel::NvteNativeGrouped<
    WeightTraits::CollectiveMainloop,
    WgradRegisterEpilogue<WeightTraits::CollectiveEpilogue, B, 256>, false>;
static_assert(WeightGemm::SharedStorageSize == Gemm::SharedStorageSize);

// The two spare words before the aligned descriptor table are zeroed with
// the pull counters. Claiming a ticket does not publish any input rows.
constexpr int kNextTask = 2, kEarlyCount = 3;
constexpr int kOutputs = (TRAIN_K / kTileRows) * (TRAIN_N / kTileCols);
static_assert(kEarlyCount < MegaMoETrainArgs::kWgradStart && kOutputs == 16);

// Disperse simultaneous loads across the source ranks in the packed rows.
// The stride is coprime to the 60 * 256 rows in this batch.
__device__ __forceinline__ void pull_bulk(const MegaMoETrainArgs &p, int cta, int workers,
                                          int first, int end) {
  constexpr int warps = Gemm::MaxThreadsPerBlock / 32;
  const unsigned rows = (end - first) * kTileRows;
  const unsigned shift = p.rank * (rows / 8);
  for (unsigned i = cta * warps + threadIdx.x / 32; i < rows; i += workers * warps) {
    const unsigned row = (i * 31 + shift) % rows;
    pull_row<TRAIN_K / 256>(p, first * kTileRows + row);
  }
  fused_moe::release_warp_writes();
  __syncthreads();
}

// Each of the first 32 prefix producers ranks one expert by its live reduction
// length. The subsequent pull publishes the descriptors with the prefix.
__device__ __forceinline__ void order_experts(const MegaMoETrainArgs &p, const MegaMoEGradArgs &w,
                                              int cta, int prefix_tiles) {
  if (cta >= w.kMaxExperts || threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const int begin = min(max(w.offsets[lane], 0), p.tiles * 256);
  const int end = min(max(w.offsets[lane + 1], begin), p.tiles * 256);
  const int k = min(end - begin, max(w.reduction_rows[lane], 0));
  // Move a ready expert to the front without changing any other tie.
  const bool prefix = lane == 0 && begin == 0 && k > 0 && end <= prefix_tiles * kTileRows;
  const int key = prefix ? (1 << 16) : k;
  const int mine = __shfl_sync(0xffffffffu, key, cta);
  const int order = __popc(__ballot_sync(0xffffffffu, key > mine || (key == mine && lane < cta)));
  if (lane != cta) return;
  if (prefix) atomicExch(p.ready + kEarlyCount, kOutputs);
  int *table = p.ready + p.kWgradStart;
  if constexpr (TRAIN_FULL_SUFFIX) {
    const auto ptr = reinterpret_cast<uint64_t>(w.expert[cta]);
    reinterpret_cast<uint4 *>(table)[order] =
        make_uint4(begin, k, uint32_t(ptr), uint32_t(ptr >> 32));
  } else {
    // The router aligns starts to 256 rows. Both begin and K fit in 16 bits.
    table[order] = (uint32_t(k) << 16) | begin | lane;
  }
}

// Each of the first 16 retiring CTAs claims a distinct output. Read the
// expert from immutable inputs after the prefix release. The sorted table
// is only consumed at the usual tail handoff.
__device__ __forceinline__ void early_wgrad(const MegaMoETrainArgs &p, const MegaMoEGradArgs &w,
                                            int ctas, char *smem) {
  if (!threadIdx.x) *reinterpret_cast<int *>(smem) = atomicAdd(p.ready + kNextTask, 1);
  __syncthreads();
  const int task = *reinterpret_cast<volatile int *>(smem);
  __syncthreads();
  if (task >= kOutputs) return;
  if (!threadIdx.x) wait_first_batch(p.ready, ctas);
  __syncthreads();
  if (!p.ready[kEarlyCount]) return;
  cutlass::gemm::kernel::NativeExpert e{};
  e.a = reinterpret_cast<uint64_t>(p.a);
  e.b = reinterpret_cast<uint64_t>(w.b);
  e.d = reinterpret_cast<uint64_t>(w.expert[0]);
  e.m = TRAIN_K;
  e.n = TRAIN_N;
  e.k = min(w.reduction_rows[0], w.offsets[1]);
  e.alpha = 1.f;
  WeightGemm::run_tile<true, true>(e, task / 2, task % 2, smem);
}

__device__ __forceinline__ WeightGemm::OutputTile fetch_tile(const MegaMoETrainArgs &p,
                                                             const MegaMoEGradArgs &w, int task) {
  const int *table = p.ready + p.kWgradStart;
  cutlass::gemm::kernel::NativeExpert e{};
  int begin;
  if constexpr (TRAIN_FULL_SUFFIX) {
    const uint4 item = reinterpret_cast<const uint4 *>(table)[task / kOutputs];
    begin = item.x;
    e.k = item.y;
    e.d = (uint64_t(item.w) << 32) | item.z;
  } else {
    const uint32_t item = table[task / kOutputs];
    begin = item & 0xff00;
    e.k = item >> 16;
    e.d = reinterpret_cast<uint64_t>(w.expert[item & 31]);
  }
  e.a = reinterpret_cast<uint64_t>(p.a) + int64_t(begin) * TRAIN_K * sizeof(B);
  e.b = reinterpret_cast<uint64_t>(w.b) + int64_t(begin) * TRAIN_N * sizeof(B);
  return WeightGemm::OutputTile{e.a, e.b, e.d, task % 2, task / 2 % 8, e.k};
}

// Without early work, 32 experts x 16 outputs = 39 CTAs x 13 + 5. Each extra
// 14-tile worker beyond the first five is paired with a 12-tile worker.
__device__ __forceinline__ void wgrad(const MegaMoETrainArgs &p, const MegaMoEGradArgs &w, int cta,
                                      char *smem) {
  constexpr int workers = MegaMoETrainArgs::kDgradWorkers;
  constexpr int producers = MegaMoETrainArgs::kDgradProducers;
  const int front = p.ready[kEarlyCount];
  const bool overlap = front != 0;
  // Prioritize producers, then workers with one fewer Dgrad tile.
  const int cut = max(producers, 2 * (p.tiles - p.kDgradSuffix) - workers);
  const int id = cta < producers ? cta : (cta >= cut ? cta + producers - cut : cta + workers - cut);
  const int early = producers + workers - cut;
  // With 16 outputs already done, the 9 producers do 14 each,
  // 10 workers do 13 each, and the other 20 workers do 12 each.
  const int short_group = overlap ? 20 : min(17, early - 5);
  const int long_group = overlap ? producers : 5 + short_group;
  const int regular = workers - short_group - long_group;
  // Assign the longest reductions to CTAs with only 12 outputs, then
  // the 14-tile producers. Stripe successive outputs within each group.
  const bool more = id < long_group, less = id >= workers - short_group;
  const int count = more ? 14 : (less ? 12 : 13);
  const int stride = more ? long_group : (less ? short_group : regular);
  const int first = more ? 12 * short_group + id
                         : (less ? id - (workers - short_group)
                                 : 12 * short_group + 14 * long_group + id - long_group);
  WeightGemm::run_stream<TRAIN_K, TRAIN_N>(
      0, 1, count, [&](int i) { return fetch_tile(p, w, front + first + i * stride); }, smem);
}
}  // namespace fc2
#endif

__device__ __forceinline__ void pull_then_project(const MegaMoETrainArgs &p, char *smem,
                                                  const MegaMoEGradArgs *wgrad = nullptr) {
  const int cta = blockIdx.x, ctas = gridDim.x;
  // The peer array is zero-initialized. Only EP8 leaves slot 8 empty.
  if (((kQwenFC1 || kQwenDgrad2) && p.peer[8] == nullptr && ctas == 39 && p.capacity == 4096 &&
       p.tiles >= 3 * ctas && p.tiles <= 4 * ctas) ||
      (kDeepSeek && p.peer[8] == nullptr && ctas == 39 && p.capacity == 1024 && p.tiles >= 48 &&
       p.tiles <= 54)) {
    // Producers publish [first, middle) and [middle, tiles) while the other
    // CTAs project the preceding batch.
    struct Schedule {
      int first, middle, producers;
    };
    // 32 consumers process five full waves of four columns in each FC1 range.
    // Dgrad2 has two columns. After the short prefix, 30 consumers run
    // four full waves on 60 tiles, then three on the next 45.
    constexpr Schedule qwen =
        kQwenFC1 ? Schedule{40, 80, 7}
                 : Schedule{65, MegaMoETrainArgs::kDgradSuffix, MegaMoETrainArgs::kDgradProducers};
    // DeepSeek FC1 has 18 columns, so the second batch fills three waves of
    // 30 CTAs. With nine dgrad2 columns, the suffix after tile 18 exceeds
    // eight waves at 53 tiles. Splitting at 28 keeps it to six waves.
    const Schedule deepseek = TRAIN_ACTIVATION ? Schedule{3, 8, 9}
                              : p.tiles <= 52  ? Schedule{7, 18, 6}
                                               : Schedule{16, 28, 3};
    const Schedule plan = kDeepSeek ? deepseek : qwen;
    const int first = plan.first, middle = plan.middle, producers = plan.producers;
    const int consumers = ctas - producers;
    // Each of the two ready words can independently count two batches.
    // At most 39 CTAs increment each byte, so the counts cannot carry.
    constexpr int suffix_unit = 1 << 8;
    constexpr int rows_per_warp = kQwenDgrad2 ? 4 : 1;
    constexpr int early_consumers = 2;
    const int prefix_producers = ctas - early_consumers;
    const int prefix_ready = kQwenDgrad2 ? ctas + prefix_producers * suffix_unit : ctas;
    constexpr int start = kQwenDgrad2 ? 5 : 0;
    if constexpr (kQwenDgrad2) {
      // Two CTAs project the first five tiles while 37 pull the remaining 60.
      // The nine producers for the next range do not wait for the prefix.
#if TRAIN_WGRAD
      // Publish the eligibility flag before the first five tiles are released.
      fc2::order_experts(p, *wgrad, cta, start);
      pull_rows<32>(p, cta, ctas, 0, start);
#else
      pull_rows<4>(p, cta, ctas, 0, start);
#endif
      if (!threadIdx.x) atomicAdd(p.ready, 1);
      if (cta < prefix_producers) {
#if TRAIN_WGRAD
        fc2::pull_bulk(p, cta, prefix_producers, start, first);
#else
        pull_rows<4>(p, cta, prefix_producers, start, first);
#endif
        if (!threadIdx.x) atomicAdd(p.ready, suffix_unit);
#if TRAIN_WGRAD
        // Keep nine producers on the next pull. The other 28 can try dW.
        if (cta >= producers) fc2::early_wgrad(p, *wgrad, ctas, smem);
#endif
      } else {
        if (!threadIdx.x) wait_first_batch(p.ready, ctas);
        __syncthreads();
        project_rows(p, cta - prefix_producers, early_consumers, 0, start, smem);
      }
    } else {
      pull_rows(p, cta, ctas, 0, first);
      if constexpr (kQwenFC1) {
        if (!threadIdx.x) atomicAdd(p.ready, 1);
      } else {
        grid_barrier<1>(p.ready);
      }
    }

    // Fanout writes only to later rows. Count middle and suffix arrivals
    // in separate bytes so a fast suffix cannot release the middle early.
    if (cta < producers) {
      pull_rows<1, rows_per_warp>(p, cta, producers, first, middle);
      if (!threadIdx.x) atomicAdd(p.ready + 1, 1);
      pull_rows<1, rows_per_warp>(p, cta, producers, middle, p.tiles);
      if constexpr (kQwenFC1 || kQwenDgrad2) {
        if (!threadIdx.x) atomicAdd(p.ready + 1, suffix_unit);
      }
    } else {
      if constexpr (kQwenFC1 || kQwenDgrad2) {
        if (!threadIdx.x) fused_moe::wait_epoch(p.ready, prefix_ready);
        __syncthreads();
      }
      project_rows(p, cta - producers, consumers, start, first, smem);
      if (!threadIdx.x) {
        if constexpr (kQwenFC1 || kQwenDgrad2) {
          unsigned arrived;
          do {
            asm volatile("ppu.ld.acquire.sys.b32 %0, [%1];"
                         : "=r"(arrived)
                         : "l"(p.ready + 1)
                         : "memory");
          } while ((arrived & (suffix_unit - 1)) != producers);
        } else {
          fused_moe::wait_epoch(p.ready + 1, producers);
        }
      }
      __syncthreads();
      project_rows(p, cta - producers, consumers, first, middle, smem);
    }
    // Suffix tasks have disjoint outputs. They need every producer's
    // writes but do not have to wait for other consumers to finish.
    if (!threadIdx.x) {
      if constexpr (kQwenFC1 || kQwenDgrad2) {
        fused_moe::wait_epoch(p.ready, prefix_ready);
        fused_moe::wait_epoch(p.ready + 1, producers * (suffix_unit + 1));
      } else {
        if (cta < producers) atomicAdd(p.ready, 1);
        fused_moe::wait_epoch(p.ready, ctas + producers);
      }
    }
    __syncthreads();
    project_rows(p, cta, ctas, middle, p.tiles, smem);
#if TRAIN_WGRAD
    // The suffix wait covers all dy rows. Each CTA can switch independently.
    fc2::wgrad(p, *wgrad, cta, smem);
#endif
    return;
  }
  if constexpr ((NVTE_GG_TRANS_B && TRAIN_N == 6144) || (!NVTE_GG_TRANS_B && TRAIN_N == 3072)) {
    // Warm up a prefix using all CTAs, then overlap the remaining peer reads
    // with FC1 or dgrad2 on the rows that are already local. Dgrad2 has half
    // as many output tiles, so it uses more producers and a longer prefix.
    int copy_ctas = NVTE_GG_TRANS_B ? 7 : 10;
    int prefix = p.tiles / (NVTE_GG_TRANS_B ? 4 : 3);
    if constexpr (TRAIN_FANOUT && TRAIN_TOPK == 16 && TRAIN_K == 3584) {
      // Each K3 route head fills later rows on this rank. Fewer peer reads
      // remain after the prefix, so start projecting sooner with more CTAs.
      if (ctas == 39 && p.peer[8] == nullptr && (p.capacity == 4096 || p.capacity == 8192)) {
        if constexpr (!NVTE_GG_TRANS_B) {
          // K3 dgrad2 has twelve column tiles per row block. For 4K, 32
          // consumers cover 24 and 40 blocks in 9 and 15 full waves. For 8K,
          // 31 consumers cover 31 and 67 blocks in 12 and 26 waves.
          const bool small = p.capacity == 4096;
          const int first = small ? 24 : 31;
          const int middle = small ? 64 : 98;
          const int producers = small ? 7 : 8;
          if (p.tiles >= middle) {
            // The low byte counts the first batch. Producers need no wait
            // before pulling the next batch since fanout only writes forward.
            constexpr int unit = 1 << 8;
            pull_rows(p, cta, ctas, 0, first);
            if (!threadIdx.x) atomicAdd(p.ready, 1);
            if (cta < producers) {
              pull_rows(p, cta, producers, first, middle);
              if (!threadIdx.x) atomicAdd(p.ready, unit);
              pull_rows(p, cta, producers, middle, p.tiles);
            } else {
              if (!threadIdx.x) wait_first_batch(p.ready, ctas);
              __syncthreads();
              project_rows(p, cta - producers, ctas - producers, 0, first, smem);
              if (!threadIdx.x) fused_moe::wait_epoch(p.ready, ctas + producers * unit);
              __syncthreads();
              project_rows(p, cta - producers, ctas - producers, first, middle, smem);
            }
            grid_barrier(p.ready + 1);
            project_rows(p, cta, ctas, middle, p.tiles, smem);
            return;
          }
        }
        copy_ctas = NVTE_GG_TRANS_B ? 4 : 6;
        prefix = p.tiles * (NVTE_GG_TRANS_B ? 15 : 23) / 100;
      }
    }
    const int producers = min(copy_ctas, ctas - 1);
    const int first_tiles = producers ? max(1, prefix) : p.tiles;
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

#if TRAIN_WGRAD
extern "C" __global__ __launch_bounds__(512, 1) void TRAIN_KERNEL(MegaMoETrainArgs p,
                                                                  MegaMoEGradArgs wgrad) {
  extern __shared__ char smem[];
  pull_then_project(p, smem, &wgrad);
}
#else
extern "C" __global__ __launch_bounds__(512, 1) void TRAIN_KERNEL(MegaMoETrainArgs p) {
  extern __shared__ char smem[];
#if TRAIN_SITU_LUT
  fill_situ_table();
#elif TRAIN_FAST_FC1
  fill_sigmoid_table();
#endif
  if constexpr (TRAIN_PULL) {
    pull_then_project(p, smem);
    return;
  }
  constexpr int columns = TRAIN_N / kTileCols;
  constexpr int parts = 256 / kTileRows;
  const int tasks = p.tiles * parts * columns;
  if constexpr (kSplitScatter) {
    constexpr int producers = Gemm::MaxThreadsPerBlock;
    // The output slots start at 0 and scratch_bytes. Dgrad's MMA windows
    // share their middle 76 KiB. Phase 0 uses the left 144 KiB and phase 1
    // the right 144 KiB, leaving the opposite 68 KiB output intact.
    constexpr int scratch_bytes = Gemm::SharedStorageSize;
    constexpr int shift = kTileCols == 128 ? kTileRows * kReturnStride * sizeof(B) : scratch_bytes;
    static_assert(kTileCols != 128 || scratch_bytes + shift == 217088);
    int phase = 0;
    int previous = -1;
    for (int task = blockIdx.x;; task += gridDim.x) {
      const bool run = task < tasks;
      if (threadIdx.x < producers) {
        if (run) {
          const int tile = task / columns;
          const auto *x = static_cast<const B *>(p.a) + int64_t(tile) * kTileRows * TRAIN_K;
          const auto *weight = static_cast<const B *>(p.weight[p.expert[tile / parts]]);
          auto *buf = smem + phase * shift;
          auto *next = reinterpret_cast<B *>(smem + phase * scratch_bytes);
          project_full_tile<ScatterEpilogue>(x, weight, next, task % columns, buf);
        }
      } else if (previous >= 0) {
        const auto *out = reinterpret_cast<const B *>(smem + (phase ^ 1) * scratch_bytes);
        scatter_shared(p, previous / columns, previous % columns, out);
      }
      // The extra iteration drains the last tile. Until then a single
      // barrier publishes the new result and releases the old buffer.
      if (!run) break;
      __syncthreads();
      phase ^= 1;
      previous = task;
    }
    if (threadIdx.x >= producers) fused_moe::release_warp_writes();
    return;
  }
  for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
    const int tile = task / columns, col = task % columns;
    const auto *x = static_cast<const B *>(p.a) + int64_t(tile) * kTileRows * TRAIN_K;
    const auto *weight = static_cast<const B *>(p.weight[p.expert[tile / parts]]);
    if constexpr (TRAIN_SCATTER_ONLY) {
      // Full tiles alternate directions.
      const int column = kTileRows == 256 && (tile & 1) ? columns - 1 - col : col;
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
#endif

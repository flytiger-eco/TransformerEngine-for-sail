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

#ifndef TRAIN_HALF_ROWS
#define TRAIN_HALF_ROWS 0
#endif
// Small dH panels use the predicated epilogue for partial output tiles.
#if !TRAIN_ACTIVATION && TRAIN_PANEL_PROJECT && \
    !(TRAIN_ACTIVATION_GRAD && (TRAIN_K == 2048 || TRAIN_K == 2560 || TRAIN_K == 4096))
#define TRAIN_PREFETCH_PANEL 1
#endif
#if TRAIN_ACTIVATION
namespace cute {

constexpr int kPairedCols = TRAIN_HALF_ROWS ? 512 : 256;
struct MegaMoETrainPairedBLoad {};
template <>
struct Copy_Traits<MegaMoETrainPairedBLoad>
    : Copy_Traits<PPU0015_AIU_LOAD<Int<kPairedCols * 64 * 16>, cutlass::bfloat16_t, false,
                                   kPairedCols, 64, true>> {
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
        "l"(base), "r"(TRAIN_K), "r"(kPairedCols / 2), "r"(2), "r"(64), "r"(kPairedCols / 2),
        "r"(2), "l"(row), "l"(part), "r"(k), "r"(0), "r"(0), "r"(0));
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
constexpr int kTileRows = TRAIN_HALF_ROWS ? 128 : 256;
#endif
#ifdef TRAIN_NARROW_SCATTER
static_assert(TRAIN_SCATTER_ONLY && !TRAIN_PULL && !NVTE_GG_TRANS_B && TRAIN_K == 1024 &&
              TRAIN_N == 2048 && kTileRows == 256);
constexpr int kTileCols = 128;
#else
constexpr int kTileCols = TRAIN_HALF_ROWS ? 512 : 256;
#endif
constexpr bool kSplitScatter = kTileCols == 128 || (kTileRows == 128 && kTileCols == 256);
// For Qwen's short FC2 projection, four 32-wide stages keep the same
// shared memory footprint as two 64-wide stages.
constexpr int kTileK = kSplitScatter && kTileRows == 128 ? 32 : 64;
// A staged epilogue borrows the middle of the four-stage input ring.
// Register-only FC1 and half-row tiles use the original three-stage ring.
#if (TRAIN_PREFETCH_FC1 && !TRAIN_REGISTER_FC1) || (TRAIN_PREFETCH_PANEL && !TRAIN_HALF_ROWS)
constexpr int kStages = 4;
#else
constexpr int kStages = kTileK == 32 ? 4 : 3;
#endif
using Traits =
    transformer_engine::grouped_gemm_rtc::GemmTraits<false, NVTE_GG_TRANS_B, 89, B, kTileRows,
                                                     kTileCols, kTileK, kStages>;
template <int N, int K>
using Projection =
    cutlass::gemm::kernel::NvteNativeGrouped<Traits::CollectiveMainloop, Traits::CollectiveEpilogue,
                                             false, N, K>;
using Gemm = Projection<TRAIN_N, TRAIN_K>;
static_assert(Gemm::MaxThreadsPerBlock == (kSplitScatter ? 256 : 512));
static_assert(Gemm::SharedStorageSize == (kTileRows + kTileCols) * kTileK * kStages * sizeof(B));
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
static_assert(sizeof(ActivationMainloop::SharedStorage) == Gemm::SharedStorageSize);
static_assert(cute::size(ActivationMainloop::TiledMma{}) == 512);
static_assert(cute::size<0>(ActivationMainloop::TileShape{}) == kTileRows &&
              cute::size<1>(ActivationMainloop::TileShape{}) == kTileCols &&
              cute::size<2>(ActivationMainloop::TileShape{}) == 64 &&
              ActivationMainloop::DispatchPolicy::Stages == kStages);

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
#if TRAIN_PREFETCH_FC1 && !TRAIN_REGISTER_FC1
  return reinterpret_cast<float *>(smem + 176 * 1024);
#else
  return reinterpret_cast<float *>(smem + Gemm::SharedStorageSize);
#endif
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
#if TRAIN_FAST_FC1 && !TRAIN_HALF_ROWS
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
  CUTLASS_DEVICE static void store(const MegaMoETrainArgs &p, int start, int column, const Acc &acc,
                                   Mma mma, Shape shape, int tid) {
    using namespace cute;
    constexpr int intermediate = TRAIN_N / 2;
    static_assert(decltype(size(acc))::value == 128);
    auto ident = make_identity_tensor(take<0, 2>(shape));
    auto coords = mma.get_thread_slice(tid).partition_C(ident);
    auto *z = static_cast<B *>(p.d) + int64_t(start) * TRAIN_N + column * (kTileCols / 2);
    auto *y = static_cast<B *>(p.y) + int64_t(start) * intermediate + column * (kTileCols / 2);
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
          const float h = (TRAIN_FAST_FC1 && !live) ? 0.f : training_swiglu(g, u, p.clamp_value);
#endif
          // Padding rows stay neutral for FC2/wgrad, matching the masked save path.
          // raw is only stored when requested; backward recomputes h from z otherwise.
          raw_out[k] = live ? h : 0.f;
          y_out[k] = B(live ? __fmul_rn(h, prob) : 0.f);
        }
        *reinterpret_cast<cutlass::AlignedArray<B, 2> *>(z + int64_t(r) * TRAIN_N + c) = gate_out;
        *reinterpret_cast<cutlass::AlignedArray<B, 2> *>(z + int64_t(r) * TRAIN_N + intermediate +
                                                         c) = up_out;
        if (!TRAIN_FAST_FC1 && p.raw != nullptr) {
          auto *raw = p.raw + int64_t(start) * intermediate + column * (kTileCols / 2);
          *reinterpret_cast<cutlass::AlignedArray<float, 2> *>(raw + int64_t(r) * intermediate +
                                                               c) = raw_out;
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
  // Compact panels skip the padded half but keep a 256-row route stride.
  constexpr int route_rows = kSplitScatter ? kTileRows : 256;
  const auto *route = static_cast<const int64_t *>(p.route) + tile * route_rows;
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
      const auto *words =
          reinterpret_cast<const uint32_t *>(staging + row * kReturnStride) + (threadIdx.x & 31);
      const auto value = make_uint2(words[0], words[32]);
      auto *dst = static_cast<B *>(p.peer[peer]) +
                  (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N + col * kTileCols;
      if (peer == p.rank)
        __ppu_global_store_bulk_volatile_b32x2(dst, value);
      else
        __ppu_remote_store_bulk_volatile_b32x2(dst, value);
    }
  } else if constexpr (kSplitScatter) {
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
    // A warp sends sixteen 256-element packets. A wide tile needs two per row.
    constexpr int packets = kTileCols == 512 ? 2 : 1;
    const int slot = warp * 16 + (threadIdx.x & 15);
    const int64_t key = route[slot / packets];
    const int peer = static_cast<int>(key >> 32);
    const auto dest = key < 0 ? 0ull
                              : reinterpret_cast<uint64_t>(
                                    static_cast<B *>(p.peer[peer]) +
                                    (int64_t(p.capacity) + static_cast<unsigned>(key)) * TRAIN_N +
                                    col * kTileCols + (slot % packets) * 256);
    for (int first = 0; first < 16; first += kRowBatch) {
      uint4 values[kRowBatch];
      uint64_t targets[kRowBatch];
      bool local[kRowBatch];
#pragma unroll
      for (int r = 0; r < kRowBatch; ++r) {
        values[r] = shared_row(staging + (r % packets) * 256, (warp * 16 + first + r) / packets);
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

#if TRAIN_DIRECT_RETURN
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
__device__ __forceinline__ void scatter_registers(const MegaMoETrainArgs &p, int tile, int column,
                                                  const Acc &acc, Mma mma) {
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
#endif

#if TRAIN_ACTIVATION_GRAD
__device__ __forceinline__ void activation_grad(const MegaMoETrainArgs *p, int tile, int column,
                                                const B *staging) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  using Vec = cutlass::AlignedArray<B, 8>;
  // Fetch gate, up and probabilities for consecutive rows together on
  // the 1024-wide panel. The reduction still uses the same 32 lanes per row.
#if TRAIN_PANEL_PROJECT && TRAIN_K == 3072 && TRAIN_N == 1024
  constexpr int kRows = 4;
#else
  constexpr int kRows = 1;
#endif
  auto local_row = [&](int i) { return kRows == 1 ? warp + i * 16 : warp * 16 + i; };
  const int col = column * 256 + lane * 8;
  const bool valid = TRAIN_N % 256 == 0 || col < TRAIN_N;
  CUTLASS_PRAGMA_NO_UNROLL
  for (int base = 0; base < 16; base += kRows) {
    Vec gates[kRows], ups[kRows];
    float probs[kRows];
    if (valid) {
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kRows; ++j) {
        const int r = tile * 256 + local_row(base + j);
        const auto *z = static_cast<const B *>(p->grad_z) + int64_t(r) * (2 * TRAIN_N) + col;
        gates[j] = *reinterpret_cast<const Vec *>(z);
        ups[j] = *reinterpret_cast<const Vec *>(z + TRAIN_N);
        probs[j] = p->prob[r];
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kRows; ++j) {
      const int row = local_row(base + j);
      const int global_row = tile * 256 + row;
      float sum = 0.f;
      // In a partial N tile, inactive lanes contribute zero to the warp's dp.
      if (valid) {
        auto *dz = static_cast<B *>(p->d) + int64_t(global_row) * (2 * TRAIN_N) + col;
        const Vec gate = gates[j], up = ups[j];
        const Vec grad = *reinterpret_cast<const Vec *>(staging + row * kReturnStride + lane * 8);
        Vec dg, du;
        const float prob = probs[j];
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
          const float gate_derivative =
              (1.f - gate_tanh * gate_tanh) * sig + activated_gate * (1.f - sig);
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
}
#endif

#if TRAIN_ACTIVATION
#if TRAIN_VECTOR_FC1 && !TRAIN_HALF_ROWS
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
  constexpr bool adjacent = TRAIN_VECTOR_FC1 && !TRAIN_SITU;
  constexpr int unroll = adjacent ? 2 : 1;
#pragma unroll unroll
  for (int j = 0; j < 8; ++j) {
    const int item =
        adjacent ? ((threadIdx.x >> 5) * 8 + j) * 32 + (threadIdx.x & 31) : threadIdx.x + j * 512;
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
#endif

// The router pads owner blocks to 256 rows. Only the final output column
// of a non-aligned local projection needs a predicated store.
template <class Epilogue = Traits::CollectiveEpilogue>
__device__ __forceinline__ void project_full_tile(const B *x, const B *weight, B *out, int column,
                                                  char *smem, const MegaMoETrainArgs *p = nullptr,
                                                  int tile = 0) {
  using namespace cute;
#if TRAIN_ACTIVATION
  using Mainloop = ActivationMainloop;
#else
  using Mainloop = Traits::CollectiveMainloop;
#endif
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
#if TRAIN_ACTIVATION
#if TRAIN_VECTOR_FC1 && !TRAIN_HALF_ROWS
  auto *stage = reinterpret_cast<B *>(smem);
  ScatterEpilogue::store_full_tile(stage, 256, TRAIN_N, Shape{}, coordinate, acc, mma,
                                   static_cast<int>(threadIdx.x));
  __syncthreads();
  save_paired_activation(*p, tile * 256, column, stage);
#else
  ActivationEpilogue::store(*p, tile * 256, column, acc, mma, Shape{},
                            static_cast<int>(threadIdx.x));
#endif
#elif TRAIN_ACTIVATION_GRAD
  static_assert(!NVTE_GG_TRANS_B && TRAIN_PULL && !TRAIN_SCATTER_ONLY && TRAIN_N % 128 == 0);
  auto *staging = reinterpret_cast<B *>(smem);
  ScatterEpilogue::store_full_tile(staging, 256, 256, Shape{}, coordinate, acc, mma, threadIdx.x);
  __syncthreads();
  activation_grad(p, tile, column, staging);
#elif TRAIN_DIRECT_RETURN
  static_assert(TRAIN_SCATTER_ONLY && !TRAIN_PULL);
  scatter_registers(*p, tile, column, acc, mma);
#else
  if constexpr (TRAIN_N % kTileCols != 0) {
    if (column == TRAIN_N / kTileCols) {
      Epilogue::compute_native(static_cast<const B *>(nullptr), out, kTileRows, TRAIN_N, Shape{},
                               coordinate, acc, mma, static_cast<int>(threadIdx.x), 1.f, 0.f, true,
                               smem, Int<Gemm::SharedStorageSize>{});
      __syncthreads();
      return;
    }
  }
  Epilogue::store_full_tile(out, kTileRows, TRAIN_N, Shape{}, coordinate, acc, mma,
                            static_cast<int>(threadIdx.x));
#endif
  if constexpr (!split) __syncthreads();
}

// Shared and routed projections use the same native tile and output layout.
template <int N, int K>
__device__ __forceinline__ void native_tile(const B *x, const B *weight, void *out, int tile,
                                            int col, char *smem) {
  cutlass::gemm::kernel::NativeExpert e{};
  e.m = 256;
  e.n = N;
  e.k = K;
  e.alpha = 1.f;
  e.a = reinterpret_cast<uint64_t>(x);
  e.b = reinterpret_cast<uint64_t>(weight);
  e.d = reinterpret_cast<uint64_t>(out) + int64_t(tile) * 256 * N * sizeof(B);
  Projection<N, K>::run_tile(e, 0, col, smem);
}

// Shared and routed-only launches visit exactly the same routed GEMM tiles.
__device__ __forceinline__ void project_routed_tile(const MegaMoETrainArgs &p, int tile, int col,
                                                    char *smem) {
  constexpr int columns = (TRAIN_N + 255LL) / 256;
  const auto *x = static_cast<const B *>(p.a) + int64_t(tile) * 256 * TRAIN_K;
  const auto *weight = static_cast<const B *>(p.weight[p.expert[tile]]);
  if constexpr (TRAIN_SCATTER_ONLY) {
    const int column = tile & 1 ? columns - 1 - col : col;
#if TRAIN_DIRECT_RETURN
    project_full_tile(x, weight, nullptr, column, smem, &p, tile);
#else
    auto *staging = reinterpret_cast<B *>(smem);
    project_full_tile<ScatterEpilogue>(x, weight, staging, column, smem);
    scatter_shared(p, tile, column, staging);
#endif
  } else {
#if TRAIN_ACTIVATION_GRAD
    project_full_tile(x, weight, nullptr, col, smem, &p, tile);
#else
    native_tile<TRAIN_N, TRAIN_K>(x, weight, p.d, tile, col, smem);
#endif
    if constexpr (!TRAIN_PULL) {
      fused_moe::release_warp_writes();
      __syncthreads();
      scatter_output(p, tile, col);
    }
  }
}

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
constexpr bool kQwenDgrad2 = TRAIN_PULL && !NVTE_GG_TRANS_B && TRAIN_FANOUT && TRAIN_TOPK == 8 &&
                             TRAIN_K == 2048 && TRAIN_N == 512;
constexpr bool kDeepSeek = TRAIN_PULL && !TRAIN_FANOUT && TRAIN_TOPK == 6 && TRAIN_K == 5120 &&
                           ((TRAIN_FAST_FC1 && TRAIN_FC1_MASK && TRAIN_N == 4608) ||
                            (!NVTE_GG_TRANS_B && TRAIN_N == 2304));
constexpr bool kReuseCounter = kQwenFC1 || kQwenDgrad2 || kDeepSeek;

template <int generation = 1>
__device__ __forceinline__ void grid_barrier(int *counter) {
  // Every CTA is resident in this cooperative launch.
  if (!threadIdx.x) {
    atomicAdd(counter, 1);
    if constexpr (kReuseCounter) {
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

// Adjacent CTAs read the same weight columns for two row tiles. Reverse the
// column order on alternate pairs to reuse the last columns across pairs.
// Leave a final unpaired tile in row-major order.
template <int Columns>
__device__ __forceinline__ void paired_coords(int task, int first, int end, int &tile, int &col) {
  tile = task / Columns;
  col = task % Columns;
  const int local = task - first * Columns;
  const int pair = local / (2 * Columns);
  const int base = first + 2 * pair;
  if (base + 2 <= end) {
    const int n = (local / 2) % Columns;
    tile = base + local % 2;
    col = pair & 1 ? Columns - 1 - n : n;
  }
}

#if TRAIN_COMPACT_ROWS
// A 256-row route tile with an empty upper half can use 128x512 instead
// of 256x256. Form the two disjoint work lists on device. Use all 128
// route keys, so even a caller with holes in its routes keeps every row.
struct ProjectionTiles {
  unsigned lo, hi;
  int start, lower;

  __device__ int size() const { return lower + __popc(hi); }

  __device__ int operator[](int i) const {
    const unsigned mask = i < lower ? lo : hi;
    const int index = i < lower ? i : i - lower;
    const unsigned prefix = (1u << (threadIdx.x & 31)) - 1;
    const bool match = __popc(mask & prefix) == index;
    return start + (i < lower ? 0 : 32) + __ffs(mask & __ballot_sync(0xffffffffu, match)) - 1;
  }
};

// Reuse the first bytes of the idle GEMM ring before the first async copy.
__device__ __forceinline__ ProjectionTiles projection_tiles(const void *route, int first, int end,
                                                            char *storage) {
  auto *selected = reinterpret_cast<int *>(storage);
  const int lane = threadIdx.x & 31;
  for (int i = first + threadIdx.x / 32; i < end; i += blockDim.x / 32) {
    const auto *keys = static_cast<const int64_t *>(route) + i * 256 + 128 + lane;
    // Every padding key has its sign bit set.
    const bool live = (keys[0] & keys[32] & keys[64] & keys[96]) >= 0;
    const bool full = __any_sync(0xffffffffu, live);
    if (!lane) selected[i - first] = full != static_cast<bool>(TRAIN_HALF_ROWS);
  }
  __syncthreads();
  const unsigned lo = __ballot_sync(0xffffffffu, first + lane < end && selected[lane]);
  const unsigned hi = __ballot_sync(0xffffffffu, first + 32 + lane < end && selected[lane + 32]);
  __syncthreads();
  return {lo, hi, first, __popc(lo)};
}
#endif

__device__ __forceinline__ void project_rows(const MegaMoETrainArgs &p, int cta, int ctas,
                                             int first, int end, char *smem) {
#if TRAIN_COMPACT_ROWS && TRAIN_PANEL_PROJECT
  const auto selected = projection_tiles(p.route, first, end, smem);
  first = 0;
  end = selected.size();
  if (cta >= end * (TRAIN_N / kTileCols)) return;
#endif
  constexpr int columns = (TRAIN_N + kTileCols - 1) / kTileCols;
  auto coords = [&](int task, int &tile, int &column) {
#if TRAIN_COMPACT_ROWS && TRAIN_PANEL_PROJECT
    tile = selected[task / columns];
    column = task % columns;
#elif TRAIN_PREFETCH_FC1
    paired_coords<columns>(task, first, end, tile, column);
#else
#if TRAIN_PREFETCH_PANEL
    constexpr bool paired =
        (TRAIN_K == 1024 && TRAIN_N == 2048) || (TRAIN_K == 3072 && TRAIN_N == 1024) ||
        (TRAIN_N == 3072 && (TRAIN_K == 1024 || TRAIN_K == 2048 || TRAIN_K == 3584)) ||
        (TRAIN_N == 3584 && (TRAIN_K == 3072 || TRAIN_K == 6144));
    if (paired && !p.peer[8]) {
      paired_coords<columns>(task, first, end, tile, column);
      return;
    }
#endif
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
#elif !TRAIN_ACTIVATION && TRAIN_PANEL_PROJECT && (TRAIN_PULL || NVTE_GG_TRANS_B)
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
    if constexpr (NVTE_GG_TRANS_B &&
                  (TRAIN_N == 6144 || (TRAIN_K == 2048 && TRAIN_N == 1024 && TRAIN_VECTOR_FC1))) {
      // Interleave two adjacent N tiles across eight M tiles. At MPE=2048
      // these CTAs reuse the same expert's W1 tiles in the last-level cache.
      constexpr int m_group = TRAIN_N == 6144 ? 8 : 4, n_group = 2;
      const int local = task - first * columns;
      const int base = first + (local / (m_group * columns)) * m_group;
      if (base + m_group <= end) {
        const int index = local % (m_group * columns);
        tile = base + (index / n_group) % m_group;
        column = (index / (m_group * n_group)) * n_group + index % n_group;
      }
    }
#endif
  };
#if TRAIN_PREFETCH_FC1 || TRAIN_PREFETCH_PANEL
  using namespace cute;
#if TRAIN_PREFETCH_FC1
  using Loop = ActivationMainloop;
#else
  using Loop = Traits::CollectiveMainloop;
#endif
  using Shape = Loop::TileShape;
  typename Loop::TiledMma mma;
  auto acc = partition_fragment_C(mma, take<0, 2>(Shape{}));
#if TRAIN_PREFETCH_FC1
#if !TRAIN_REGISTER_FC1
  // Keep the table in registers while the four GEMM stages occupy all 256 KiB.
  // During the drain, the next tile owns [0,32) and [224,256) KiB. The
  // rounded result occupies [32,164) and the lookup table starts at 176 KiB.
  static_assert(256 * kReturnStride * sizeof(B) <= (176 - 32) * 1024);
  constexpr int count = TRAIN_SITU_LUT ? 24 : 16;
  float saved[count];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < count; ++i) saved[i] = sigmoid_table()[threadIdx.x + 512 * i];
  __syncthreads();
#endif
#endif
  using Stream = cutlass::gemm::kernel::NvteNativeGrouped<Loop, Traits::CollectiveEpilogue, false,
                                                          TRAIN_N, TRAIN_K>;
  auto operands = [&](int tile, int col) {
    return Stream::template stream_operands<kTileRows, TRAIN_N>(
        {reinterpret_cast<uint64_t>(static_cast<const B *>(p.a) + int64_t(tile) * 256 * TRAIN_K),
         reinterpret_cast<uint64_t>(p.weight[p.expert[tile]]), 0, col});
  };
#if TRAIN_PANEL_SCATTER || TRAIN_ACTIVATION_GRAD || (TRAIN_PREFETCH_FC1 && !TRAIN_REGISTER_FC1)
  constexpr bool stage_output = true;
  static_assert((TRAIN_K / 64) % kStages == 0);
#else
  constexpr bool stage_output = false;
#endif
  int head = 0;
  const int initial = first * columns + cta;
  for (int task = initial; task < end * columns; task += ctas) {
    int tile, col, next_tile, next_col;
    coords(task, tile, col);
    const bool more = task + ctas < end * columns;
    coords(more ? task + ctas : task, next_tile, next_col);
    auto data = operands(tile, col);
    auto next = operands(next_tile, next_col);
    clear(acc);
    data.loop.template operator()<0, true, TRAIN_K != 5120 || !TRAIN_ACTIVATION, stage_output>(
        acc, data.a, data.b, acc, make_coord_iterator(shape<2>(data.a)), TRAIN_K / 64,
        make_coord(kTileRows, kTileCols, 0), threadIdx.x, smem, next, &head, task != initial, more);
#if TRAIN_PREFETCH_PANEL
#if TRAIN_PANEL_SCATTER || TRAIN_ACTIVATION_GRAD
    // Keep the first operand pair for the next K loop intact while warps
    // consume the current output. Each staged row has eight padding elements.
    constexpr int ring_bytes = TRAIN_HALF_ROWS ? 245760 : 262144;
    constexpr int reserved = (kTileRows + kTileCols) * 64 * sizeof(B);
    static_assert(TRAIN_N % kTileCols == 0 &&
                  kTileRows * kReturnStride * sizeof(B) <= ring_bytes - reserved);
    auto *staging = reinterpret_cast<B *>(smem + kTileRows * 64 * sizeof(B));
    __syncthreads();
    ScatterEpilogue::store_full_tile(staging, kTileRows, kTileCols, Shape{},
                                     make_coord(0, col, _, 0), acc, mma, threadIdx.x);
    __syncthreads();
#if TRAIN_ACTIVATION_GRAD
    activation_grad(&p, tile, col, staging);
    __syncthreads();
#else
    scatter_shared(p, tile, col, staging);
#endif
#else
    const int row_tile = TRAIN_PULL ? tile : tile - first;
    auto *out = static_cast<B *>(p.d) + int64_t(row_tile) * 256 * TRAIN_N;
    Traits::CollectiveEpilogue::store_full_tile(out, 256, TRAIN_N, Shape{},
                                                make_coord(0, col, _, 0), acc, mma, threadIdx.x);
#endif
#elif !TRAIN_REGISTER_FC1
    auto *stage = reinterpret_cast<B *>(smem + 32768);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < count; ++i) sigmoid_table()[threadIdx.x + 512 * i] = saved[i];
    ScatterEpilogue::store_full_tile(stage, 256, TRAIN_N, Shape{}, make_coord(0, col, _, 0), acc,
                                     mma, threadIdx.x);
    __syncthreads();
    save_paired_activation(p, tile * 256, col, stage);
    __syncthreads();
#else
    ActivationEpilogue::store(p, tile * 256, col, acc, mma, Shape{}, threadIdx.x);
#endif
  }
#if TRAIN_PREFETCH_PANEL
  cp_async_wait<0>();
#if TRAIN_PANEL_SCATTER
  fused_moe::release_warp_writes();
#endif
#endif
#else
  for (int task = first * columns + cta; task < end * columns; task += ctas) {
    int tile, column;
    coords(task, tile, column);
    const auto *x = static_cast<const B *>(p.a) + int64_t(tile) * 256 * TRAIN_K;
    const auto *weight = static_cast<const B *>(p.weight[p.expert[tile]]);
    auto *out = static_cast<B *>(p.d) + int64_t(tile) * 256 * TRAIN_N;
    project_full_tile(x, weight, out, column, smem, &p, tile);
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

// Each of the first 32 prefix producers ranks one expert by its live reduction
// length. The subsequent pull publishes the descriptors with the prefix.
__device__ __forceinline__ void order_experts(const MegaMoETrainArgs &p, const MegaMoEGradArgs &w,
                                              int cta) {
  if (cta >= w.kMaxExperts || threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const int begin = min(max(w.offsets[lane], 0), p.tiles * 256);
  const int end = min(max(w.offsets[lane + 1], begin), p.tiles * 256);
  const int k = min(end - begin, max(w.reduction_rows[lane], 0));
  const int mine = __shfl_sync(0xffffffffu, k, cta);
  const int order = __popc(__ballot_sync(0xffffffffu, k > mine || (k == mine && lane < cta)));
  if (lane != cta) return;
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

__device__ __forceinline__ WeightGemm::OutputTile weight_tile(const MegaMoETrainArgs &p,
                                                              const MegaMoEGradArgs &w, int task) {
  const int *table = p.ready + p.kWgradStart;
  WeightGemm::OutputTile tile{};
  int begin;
  if constexpr (TRAIN_FULL_SUFFIX) {
    const uint4 item = reinterpret_cast<const uint4 *>(table)[task / 16];
    begin = item.x;
    tile.k = item.y;
    tile.d = (uint64_t(item.w) << 32) | item.z;
  } else {
    const uint32_t item = table[task / 16];
    begin = item & 0xff00;
    tile.k = item >> 16;
    tile.d = reinterpret_cast<uint64_t>(w.expert[item & 31]);
  }
  tile.a = reinterpret_cast<uint64_t>(p.a) + int64_t(begin) * TRAIN_K * sizeof(B);
  tile.b = reinterpret_cast<uint64_t>(w.b) + int64_t(begin) * TRAIN_N * sizeof(B);
  tile.mi = task / 2 % 8;
  tile.ni = task % 2;
  return tile;
}

// Stream successive output tiles through the GEMM ring after the last dH wave.
// 32 experts x 16 output tiles = 39 CTAs x 13 tiles + 5. Each extra
// 14-tile worker beyond the first five is paired with a 12-tile worker.
__device__ __forceinline__ void wgrad(const MegaMoETrainArgs &p, const MegaMoEGradArgs &w, int cta,
                                      char *smem) {
  constexpr int workers = MegaMoETrainArgs::kDgradWorkers;
  constexpr int producers = MegaMoETrainArgs::kDgradProducers;
  if constexpr (TRAIN_FULL_SUFFIX) {
    // Two full Dgrad waves. Interleave the sorted experts, shifting two
    // tiles to the producers that skipped the preceding Dgrad waves.
    const int count = cta < 7 ? 14 : (cta < 37 ? 13 : 12);
    auto fetch = [&](int i) { return weight_tile(p, w, i * workers + cta - (i == 13 ? 2 : 0)); };
    WeightGemm::run_stream<TRAIN_K, TRAIN_N>(0, 1, count, fetch, smem);
  } else {
    // Prioritize producers, then workers with one fewer Dgrad tile.
    const int cut = max(producers, 2 * (p.tiles - p.kDgradSuffix) - workers);
    const int id =
        cta < producers ? cta : (cta >= cut ? cta + producers - cut : cta + workers - cut);
    const int early = producers + workers - cut;
    const int short_group = min(17, early - 5);
    const int long_group = 5 + short_group;
    const int regular = workers - short_group - long_group;

    // Assign the longest reductions to CTAs with only 12 outputs, then
    // the 14-tile producers. Stripe successive outputs within each group.
    const bool more = id < long_group, less = id >= workers - short_group;
    const int count = more ? 14 : (less ? 12 : 13);
    const int stride = more ? long_group : (less ? short_group : regular);
    const int first = more ? 12 * short_group + id
                           : (less ? id - (workers - short_group)
                                   : 12 * short_group + 14 * long_group + id - long_group);
    auto fetch = [&](int i) { return weight_tile(p, w, first + i * stride); };
    WeightGemm::run_stream<TRAIN_K, TRAIN_N>(0, 1, count, fetch, smem);
  }
}
}  // namespace fc2
#endif

__device__ __forceinline__ void pull_then_project(const MegaMoETrainArgs &p, char *smem,
                                                  const MegaMoEGradArgs *wgrad = nullptr) {
  const int cta = blockIdx.x, ctas = gridDim.x;
  if (!p.tiles) return;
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
    // With 18 FC1 columns, a five-tile prefix gives the 30 consumers three
    // full waves. Start the all-CTA suffix earlier for larger owners.
    // With nine dgrad2 columns, splitting at 28 keeps the suffix to six waves.
    const Schedule deepseek = TRAIN_ACTIVATION ? Schedule{5, p.tiles <= 52 ? 10 : 8, 9}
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
      // Only consumers wait. Producers can move directly to their next range.
      pull_rows<4>(p, cta, ctas, 0, start);
      if (!threadIdx.x) atomicAdd(p.ready, 1);
      if (cta < prefix_producers) {
#if TRAIN_WGRAD
        fc2::order_experts(p, *wgrad, cta);
#endif
        pull_rows<4>(p, cta, prefix_producers, start, first);
        if (!threadIdx.x) atomicAdd(p.ready, suffix_unit);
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
          wait_first_batch(p.ready + 1, producers);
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
  constexpr bool qwen122 =
      TRAIN_FANOUT && TRAIN_K == 3072 && TRAIN_N == (NVTE_GG_TRANS_B ? 2048 : 1024);
  if constexpr (qwen122 || (NVTE_GG_TRANS_B && TRAIN_N == 6144) ||
                (!NVTE_GG_TRANS_B && TRAIN_N == 3072)) {
    // Warm up a prefix using all CTAs, then overlap the remaining peer reads
    // with FC1 or dgrad2 on the rows that are already local. The 122B
    // projections both use 12 producers and a one-third prefix.
    int copy_ctas = qwen122 ? 12 : (NVTE_GG_TRANS_B ? 7 : 10);
    int prefix = p.tiles / (qwen122 || !NVTE_GG_TRANS_B ? 3 : 4);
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

#if TRAIN_PANEL_COPY
extern "C" __global__ __launch_bounds__(256,
                                        TRAIN_PULL ? 8 : 12) void TRAIN_KERNEL(MegaMoETrainArgs p,
                                                                               int first, int end) {
  // Each warp owns one row. Fence all writes before the panel is consumed.
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  for (int task = warp; task < (end - first) * 256; task += gridDim.x * blockDim.x / 32) {
#if TRAIN_PULL
    const int row = fused_moe::panel_row<TRAIN_K, 2>(p, first, end, task);
    constexpr bool narrow_dh = !TRAIN_ACTIVATION && TRAIN_K == 3072 && TRAIN_N == 1024;
    constexpr int batch = TRAIN_K == 2048 ? 8 : narrow_dh ? 4 : 7;
    pull_row<batch>(p, row);
#if TRAIN_COMPACT_ROWS
    // The 128-row projection omits the padded upper half. Initialize its
    // saved activation and FC2 input before the panel becomes visible.
    if ((row & 128) && static_cast<const int64_t *>(p.route)[row] < 0) {
      auto *z = static_cast<B *>(p.d) + int64_t(row) * TRAIN_N;
      auto *y = static_cast<B *>(p.y) + int64_t(row) * (TRAIN_N / 2);
      const auto zero = make_uint4(0, 0, 0, 0);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < TRAIN_N / 2; j += 256) {
        __ppu_global_store_bulk_volatile_b32x4(z + j, zero);
        __ppu_global_store_bulk_volatile_b32x4(z + TRAIN_N / 2 + j, zero);
        __ppu_global_store_bulk_volatile_b32x4(y + j, zero);
      }
    }
#endif
#else
    // FC2 sends a contiguous stripe. The longer dX projection hides
    // the latency of interleaving individual rows.
    constexpr int stripe = TRAIN_K == 512 ? 32 : 1;
    const int row = fused_moe::panel_row<TRAIN_N, stripe, TRAIN_K == 512>(p, first, end, task);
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
#endif
  }
  fused_moe::release_warp_writes();
}
#elif NVTE_MOE_BF16_SHARED
namespace {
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
  const int copies = min(8, static_cast<int>(gridDim.x) - 1);
  if constexpr (!TRAIN_PULL) {
    // Return inputs are ready at entry. Keep static stripes without a route atomic.
    for (int task = cta; task < route_tasks; task += gridDim.x)
      project_routed_tile(p, task / columns, task % columns, smem);
  } else if (cta < copies) {
    for (int tile = cta; tile < p.tiles; tile += copies) {
      pull_rows(p, 0, 1, tile, tile + 1);
      if (!threadIdx.x) fused_moe::publish(p.ready + tile, 1);
    }
  }

  // dH reserves early workers for shared work. Other CTAs take shared work
  // when waiting for a routed tile or after draining their routed stripe.
  const bool prefer_shared = cta >= copies && cta < copies + TRAIN_SHARED_WORKERS;
  int pending = -1;
  bool routed_done = !TRAIN_PULL, shared_done = shared_tasks == 0;
  auto *control = reinterpret_cast<int *>(smem);
  while (true) {
    if (!threadIdx.x) {
      auto claim_shared = [&]() {
        if (shared_done) return -1;
        const int task = atomicAdd(s.next, 1);
        shared_done = task >= shared_tasks;
        return shared_done ? -1 : task;
      };
      int task = prefer_shared ? claim_shared() : -1;
      bool shared = true;
      if constexpr (TRAIN_PULL) {
        if (task < 0 && !routed_done) {
          if (pending < 0) {
            pending = atomicAdd(p.ready + p.tiles, 1);
            routed_done = pending >= route_tasks;
          }
          if (!routed_done && shared_ready(p.ready + pending / columns) == 1) {
            task = pending;
            pending = -1;
            shared = false;
          }
        }
      }
      if (task < 0) task = claim_shared();
      control[0] = task;
      control[1] = shared;
      control[2] = task < 0 && routed_done;
    }
    __syncthreads();
    const int work = control[0], shared = control[1], done = control[2];
    __syncthreads();
    if (done) break;
    if (work >= 0) {
      if (shared) {
        const int tile = work / shared_columns;
        const auto *x = static_cast<const B *>(s.a) + int64_t(tile) * 256 * TRAIN_SHARED_K;
        native_tile<TRAIN_SHARED_N, TRAIN_SHARED_K>(x, static_cast<const B *>(s.weight), s.d, tile,
                                                    work % shared_columns, smem);
      } else {
        project_routed_tile(p, work / columns, work % columns, smem);
      }
    }
    __syncthreads();
  }
  if constexpr (TRAIN_SCATTER_ONLY) fused_moe::release_warp_writes();
}
#elif TRAIN_PANEL_PROJECT
extern "C" __global__ __maxnreg__(TRAIN_HALF_ROWS && !NVTE_GG_TRANS_B
                                      ? 240
                                      : 224) void TRAIN_KERNEL(MegaMoETrainArgs p, int first,
                                                               int end) {
  extern __shared__ char smem[];
#if TRAIN_SITU_LUT
  fill_situ_table();
#elif TRAIN_FAST_FC1 && !TRAIN_HALF_ROWS
  fill_sigmoid_table();
#endif
  project_rows(p, blockIdx.x, gridDim.x, first, end, smem);
}
#elif TRAIN_WGRAD
extern "C" __global__ __maxnreg__(240) void TRAIN_KERNEL(MegaMoETrainArgs p,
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
  constexpr int columns = (TRAIN_N + kTileCols - 1) / kTileCols;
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
    project_routed_tile(p, task / columns, task % columns, smem);
  }
  // The following stream-ordered peer barrier publishes the completed slots.
  if constexpr (TRAIN_SCATTER_ONLY) fused_moe::release_warp_writes();
}
#endif

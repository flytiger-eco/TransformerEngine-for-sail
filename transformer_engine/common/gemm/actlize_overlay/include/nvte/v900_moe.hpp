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

#if NVTE_MOE_ALL_K48 && NVTE_MOE_NN && NVTE_MOE_QWEN && !NVTE_MOE_PAIR_FC2 && !NVTE_MOE_BACKWARD
#define NVTE_MOE_FC1_TAIL 1
#endif
#include <nvte/v900.hpp>
using namespace transformer_engine::v900;
using B = __nv_bfloat16;
using U = uint64_t;
using PG = Gemm<false, true, 2, false, 256, 128, 4, false, true>;
#ifndef NVTE_MOE_DX_ONLY
#define NVTE_MOE_DX_ONLY 0
#endif
#ifndef NVTE_MOE_SPLIT_BACKWARD
#define NVTE_MOE_SPLIT_BACKWARD 0
#endif
#ifndef NVTE_MOE_PAIR_FC2
#define NVTE_MOE_PAIR_FC2 0
#endif
#ifndef NVTE_MOE_ALL_K48
#define NVTE_MOE_ALL_K48 0
#endif
// The dX suffix schedule is independent of dH's instruction width.
template <bool Scatter>
using ProjectionGemm = Gemm<false, true, 2, false, 256, 128, 4, false, true,
                            NVTE_GG_FWD_DX_K48 && (NVTE_MOE_ALL_K48 || !NVTE_MOE_DX_ONLY || Scatter)>;
// NN keeps independent K32 scales
// but reads the projection weights in [expert, K, N] order.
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

  // The projected row count may be known on device before the host has
  // consumed the EP summary. A negative value cancels a guarded launch.
  __device__ __forceinline__ int active_rows() const {
#if NVTE_MOE_NN && !NVTE_MOE_BACKWARD
    if (data) return __ldg(reinterpret_cast<const int*>(data));
#endif
    return int(rows);
  }
};
static_assert(sizeof(Args) == 267 * sizeof(U));

#if NVTE_MOE_KIMI
constexpr int H = 3584, I = 3072, Top = 16;
#elif NVTE_MOE_QWEN
constexpr int H = 8192, I = 2048, Top = 10;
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
// NN consumes each 16-byte B scale vector in lane order. Permute
// only the low five row bits within the standard 128x128 scale panel.
// Both orientations of W, and the saved X and H for Wgrad, use this order.
__device__ __forceinline__ int scale_off_b(int row, int c, int k) {
#if NVTE_MOE_NN
  const int lane = (row & 7) * 4 + ((row >> 3) & 3);
  row = (row & ~31) | lane;
#endif
  return scale_off(row, c, k);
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
#if NVTE_MOE_NN
    const int row_off = (r + i) * 128 + j;
    reinterpret_cast<U*>(a.data)[(base + c * m + (row_off ^ ((row_off >> 3) & 112))) / 8] =
        encode8(v, e);
#else
    reinterpret_cast<U*>(a.data)[(base + offset) / 8] = encode8(v, e);
#endif
    if (j % 32 == 0) reinterpret_cast<Byte*>(a.sa)[base / 32 + scale_off_b(r + i, c + j, n)] = e;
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
#if NVTE_MOE_NN
    const int col_off = (c + j) * 128 + (r % 128 + i);
    reinterpret_cast<U*>(
        a.out)[(base + r / 128 * 128 * n + (col_off ^ ((col_off >> 3) & 112))) / 8] = encode8(v, e);
#else
    reinterpret_cast<U*>(a.out)[(base + (c + j) * m + r + i) / 8] = encode8(v, e);
#endif
    if (i % 32 == 0) reinterpret_cast<Byte*>(a.sb)[base / 32 + scale_off_b(c + j, r + i, m)] = e;
  }
}

__device__ __forceinline__ void wait_ready(int* signal, int expected) {
  int v;
  do {
    asm volatile("ppu.ld.acquire.sys.b32 %0, [%1];" : "=r"(v) : "l"(signal) : "memory");
  } while (v < expected);
}

__device__ __forceinline__ void grid_sync(int* signal) {
  __threadfence_system();
  flush();
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(signal, 1);
    wait_ready(signal, int(gridDim.x));
  }
  __syncthreads();
}

__device__ __forceinline__ int warp_id() { return (blockIdx.x * blockDim.x + threadIdx.x) / 32; }
__device__ __forceinline__ int warp_count() { return gridDim.x * (blockDim.x / 32); }

// NN overlaps the pull of later batches with the first projection.
// The first pull batch reserves no low ready slot.
// In NN backward, slots 4, 5 and 6 hold the dH prefix completion
// count, middle activation tickets and early activation tickets. After
// grid_sync(+2), slot 1 no longer has any waiters. The dynamic suffix
// queue reuses it with an initial value of gridDim.x. The static dX
// helpers leave it untouched. Without a separate dX launch,
// slot 4 counts dH publishers followed by dX helper warps.
namespace moe_schedule {
constexpr bool overlap = NVTE_MOE_NN;
// Wider rows require more pull workers to keep FC1 fed.
// The backward split also has to leave CTAs for the shorter dH projection.
// Qwen forward leaves 96 compute CTAs for six groups of 16 gate/up tiles.
constexpr int fwd_pull_ctas = H == 3584 ? 24 : (H == 8192 ? 45 : 33);
// In backward, 40 K3 workers pull 15 panels in three 32-row rounds.
// On Qwen, 61 workers leave 80 CTAs to process five dH panels at once.
constexpr int bwd_pull_ctas = H == 3584 ? 40 : (H == 8192 ? 61 : 60);
constexpr int pull_ctas = NVTE_MOE_BACKWARD ? bwd_pull_ctas : fwd_pull_ctas;
// K3's longer fused reductions use four complete 40-CTA pull rounds.
constexpr bool long_k3 = H == 3584 && NVTE_MOE_DX_ONLY && !NVTE_MOE_SPLIT_BACKWARD;
// DeepSeek has 16 stripes per panel. A batch of 15 gives each of the
// 60 pull workers four stripes before handing off to all-K48 dH.
constexpr int ds_bwd_batch = NVTE_MOE_ALL_K48 ? 15 : 18;
// 15 Qwen panels give the 61 pull CTAs 480 stripes, at most eight each.
constexpr int qwen_bwd_batch = NVTE_MOE_ALL_K48 ? 15 : 20;
constexpr int bwd_batch =
    H == 3584 ? (long_k3 ? 20 : 15) : (H == 8192 ? qwen_bwd_batch : ds_bwd_batch);
// A smaller first pull shortens the wait before DeepSeek's FC1 can start.
// At 12 panels the initial Qwen pull needs three waves of 141 CTAs.
// Later batches contain two complete six-panel FC1 waves.
constexpr int qwen_fwd_batch = NVTE_MOE_ALL_K48 ? 12 : 20;
constexpr int fwd_batch = H == 5120 ? 12 : (H == 8192 ? qwen_fwd_batch : 33);
constexpr int batch_panels = NVTE_MOE_BACKWARD ? bwd_batch : fwd_batch;
// The pull CTAs join the first projection at its dynamic tail. With
// 512 threads in FC1, K3 and DeepSeek benefit from more static work.
constexpr int fwd_tail = H == 3584 ? 12 : (H == 5120 ? 8 : 17);
constexpr int tail_percent = NVTE_MOE_BACKWARD ? 16 : fwd_tail;
constexpr int ready_offset = 6;
// Keep each 32-row BF16 stripe within one CTA's shared workspace.
// Publish a panel only after all disjoint stripes have arrived.
constexpr int pull_parts = H == 8192 ? 4 : (H == 5120 ? 2 : 1);
constexpr int arrivals = 8 * pull_parts;
// Reserve the last batch_panels counters. Later batches use lower slots
// 1..(panels-1)/batch_panels, leaving slot 0 for the activation queue.
__device__ __forceinline__ bool publish_first(int rows) {
  return overlap && NVTE_MOE_BACKWARD && int(gridDim.x) > pull_ctas &&
         rows / 256 >= 2 * batch_panels;
}
constexpr int prefix_ready = 4, late_queue = 5, early_queue = ready_offset;
static_assert(batch_panels > 0 && pull_ctas > 0 && tail_percent >= 0 && tail_percent <= 100);

__device__ __forceinline__ int workers() {
  return overlap && int(gridDim.x) > pull_ctas ? pull_ctas : 0;
}

__device__ __forceinline__ int static_tiles(int count, int compute, int tail_pct) {
  return (count / compute * (100 - tail_pct) / 100) * compute;
}

// Share only whole panels with dH and dX. On Qwen, move more of the
// activation backward pass off the dW2 critical path when dX is split.
constexpr bool qwen_dx = H == 8192 && NVTE_MOE_DX_ONLY;
// With the 15-panel DeepSeek pull, let dW2 take four more percent
// of the activation tiles to keep the dH helpers off the critical path.
// In split all-K48 backward the dH and dX helpers can cover more
// activation panels while the standalone dW2 workers update gradients.
constexpr bool split_qwen = qwen_dx && NVTE_MOE_ALL_K48 && NVTE_MOE_SPLIT_BACKWARD;
constexpr int qwen_prefix = split_qwen ? 35 : 32;
constexpr int prefix_percent = qwen_dx ? qwen_prefix : (NVTE_MOE_ALL_K48 && H == 5120 ? 21 : 25);
// Leave more activation panels with dW2 when it shares the DeepSeek launch.
constexpr bool combined_ds =
    H == 5120 && NVTE_MOE_ALL_K48 && NVTE_MOE_DX_ONLY && !NVTE_MOE_SPLIT_BACKWARD;
constexpr int suffix_percent = split_qwen ? 56 : (qwen_dx ? 47 : (combined_ds ? 36 : 39));
static_assert(prefix_percent + suffix_percent <= 100);

// Publish whole 256-row panels only. Every compute CTA must have at
// least one tile in the prefix, and must reach it before the shared tail.
__device__ __forceinline__ int early_panels(int rows) {
  if constexpr (!overlap || !NVTE_MOE_BACKWARD) return 0;
  const int compute = int(gridDim.x) - workers();
  const int panels = rows / 256;
  constexpr int cols = I / 128;
  const int early = panels * prefix_percent / 100;
  return early * cols <= static_tiles(panels * cols, compute, tail_percent) ? early : 0;
}

// The saved activations outlive the forward launch. Match the tensor maps
// in _mega_moe_mx_rtc.py independently of the instruction mode.
constexpr bool pack_saved = NVTE_MOE_NN && !NVTE_MOE_KIMI;

// The two temporary row inputs are consumed once per N tile. Keep
// the K128 packets of a Qwen input panel contiguous through the sweep.
// FC1 reads M256 and wide FC2 reads M128. Saved columns do not change.
constexpr bool panel_major = NVTE_MOE_NN && NVTE_MOE_ALL_K48 && NVTE_MOE_QWEN &&
                             !NVTE_MOE_BACKWARD;

constexpr int late_helpers = 3, suffix_queue = 1;
// Fewer than three panels never defer any rows.
__device__ __forceinline__ int suffix_start(int rows) {
  return rows - (rows / 256 * suffix_percent / 100) * 256;
}
}  // namespace moe_schedule

#include <nvte/v900_moe_swiglu.hpp>

// Cooperative 32-row tiles. A warp reads consecutive chunks of one
// source row and writes them in the final expert order for both quantizers.
__device__ __forceinline__ void pull_rows(const Args& a, char* smem, int begin, int end,
                                          int workers) {
  constexpr int stripe = H == 3584 ? 1792 : (H == 8192 ? 2048 : 1280);
  constexpr int stride = moe_schedule::overlap ? H / moe_schedule::pull_parts : stripe;
  // Eight extra BF16s shift the bank index between successive rows.
  constexpr int pitch = stride + 8;
  constexpr int parts = H / stride;
  static_assert(H % stride == 0 && stride % 256 == 0);
  static_assert(!moe_schedule::overlap || stride % 512 == 0);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
  // encode() uses the first 32x9 words of each warp for its transpose.
  // NN transposes from the same 32-row tile. Both directions can use
  // the entire workspace until the first projection initializes its TMA ring.
  constexpr int scratch = moe_schedule::overlap ? 0 : 12 * 32 * 9 * sizeof(unsigned);
  static_assert(scratch + 32 * pitch * sizeof(B) <=
                (moe_schedule::overlap ? 231424 : PG::SharedStorageSize));
  auto* tile = reinterpret_cast<B*>(smem + scratch);
  // Rotate the extra stripes across Qwen pull workers. Batch zero still
  // uses the entire grid and has the original per-panel arrival mapping.
  const int start = begin / 32 * parts;
  int first_task = int(blockIdx.x);
  if constexpr (NVTE_MOE_NN && NVTE_MOE_QWEN) {
    first_task -= start % workers;
    if (first_task < 0) first_task += workers;
  }
  // During the drain, fetch the next stripe's first wave into private
  // registers. Keep it there until the column pass releases the tile.
  constexpr bool prefetch = moe_schedule::panel_major ||
                            (NVTE_MOE_NN && NVTE_MOE_BACKWARD && NVTE_MOE_ALL_K48 &&
                             !NVTE_MOE_KIMI);
  const int initial = start + first_task, stop = end / 32 * parts;
  uint4 packet[stride / 256];
  for (int task = initial; task < stop; task += workers) {
    int y = task / parts * 32;
    const int x = task % parts * stride;
    if constexpr (moe_schedule::overlap && !NVTE_MOE_BACKWARD) {
      // Rotate the 32-row groups within this batch by source rank.
      // Both halves of a row still use the same slot and destination.
      const int groups = (end - begin) / 32;
      y += (int(a.rank) * groups / 8) * 32;
      if (y >= end) y -= end - begin;
    }
    // One warp owns a row. Issue each read before quantizing the prior
    // row, except for wave zero if it was already fetched by the drain.
    constexpr int drain = moe_schedule::overlap ? 1 : 0;
    const int rounds = (32 + warps - 1) / warps;
#if NVTE_MOE_FC1_TAIL || NVTE_MOE_SHORT_DH
    // FC1 and dH each skip an empty upper M128, as do the respective
    // dW reductions. Still prefetch the next task, even across empty tasks.
    static_assert(prefetch && drain && H == 8192);
    const bool skip = a.experts == 96 && (y & 128) &&
                      reinterpret_cast<const int64_t*>(a.route)[y & ~127] < 0;
#else
    constexpr bool skip = false;
#endif
#pragma unroll 1
    for (int wave = skip ? rounds : 0; wave < rounds + drain; ++wave) {
      const int r = warp + wave * warps;
      uint4 local[stride / 256]{};
      auto* v = prefetch ? packet : local;
      int row = y + r, col = x;
      bool load = r < 32;
      if constexpr (prefetch) {
        if (wave == 0 && task != initial) load = false;
        if (wave == rounds) {
          const int next = task + workers;
          load = next < stop;
          row = next / parts * 32 + warp;
          if constexpr (moe_schedule::panel_major) {
            // Match the rotation above, even in the last partial batch.
            const int groups = (end - begin) / 32;
            row += (int(a.rank) * groups / 8) * 32;
            if (row >= end) row -= end - begin;
          }
          col = next % parts * stride;
        }
      }
      if (load) {
        const auto key = reinterpret_cast<const int64_t*>(a.route)[row];
        const int peer = key < 0 ? int(a.rank) : int(key >> 32);
        const int slot = key < 0 ? 0 : int(unsigned(key));
        const U base = a.peers[peer];
        if (col == 0 && lane == 0) {
          const int64_t dst = base + (a.cap + slot) * H * sizeof(B);
          reinterpret_cast<int64_t*>(a.dest)[row] =
              key < 0 ? 0 : (peer == int(a.rank) ? -dst : dst);
        }
        const auto* src = reinterpret_cast<const B*>(base) + U(slot / Top) * H + col;
        if (key >= 0 && peer != int(a.rank)) {
#pragma unroll
          for (int j = 0; j < stride / 256; ++j) v[j] = __ppu_remote_load_bulk_b32x4(src + j * 256);
        } else if (key >= 0) {
#pragma unroll
          for (int j = 0; j < stride / 256; ++j) v[j] = __ppu_global_ldcg_bulk_b32x4(src + j * 256);
        } else if constexpr (prefetch) {
#pragma unroll
          for (int j = 0; j < stride / 256; ++j) v[j] = make_uint4(0, 0, 0, 0);
        }
      }
#if NVTE_MOE_NN
      auto* bytes = reinterpret_cast<Byte*>(a.src);
      auto* scales = reinterpret_cast<Byte*>(a.src_sf);
      const int prev = r - warps;
      if (!skip && prev >= 0 && prev < 32) {
        const auto* current = tile + prev * pitch;
        const int out_row = y + prev;
        constexpr bool wide = NVTE_MOE_ALL_K48 && (!NVTE_MOE_BACKWARD || H == 8192);
        constexpr int width = wide ? 16 : 8;
        const auto first =
            moe_swiglu::input_offset<256, H>(out_row, x + lane * width, int(a.rows));
        const int first_scale = moe_swiglu::panel_scale_offset_a(out_row, x + lane * width, H);
        // On Qwen, both lanes know the K32 scale. Each lane writes
        // two of the four stripes after the data stores.
        constexpr bool paired_scale = wide && H == 8192;
        unsigned pending = 0;
#pragma unroll 1
        for (int pair = 0; pair < stride / 512; ++pair) {
          const auto* base = current + pair * 512 + lane * width;
          const uint4 left = *reinterpret_cast<const uint4*>(base);
          const uint4 right = *reinterpret_cast<const uint4*>(base + (wide ? 8 : 256));
          const auto data = moe_swiglu::quantize_pair<wide>(left, right);
          if constexpr (wide) {
            // A 16-byte vector never crosses a SW128 permutation unit.
            const auto dst = first + pair * 512 * (moe_schedule::panel_major ? 256 : int(a.rows));
            *reinterpret_cast<uint4*>(bytes + dst) =
                make_uint4(data.bytes[0].x, data.bytes[0].y, data.bytes[1].x, data.bytes[1].y);
            if constexpr (paired_scale) {
              static_assert(!paired_scale || stride == 2048);
              if (pair == (lane & 1)) pending = data.exponents & 0xffu;
              if (pair == (lane & 1) + 2) pending |= data.exponents << 8;
            } else if (!(lane & 1)) {
              scales[first_scale + pair * 4096] = data.exponents;
            }
          } else {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              const int index = pair * 2 + q;
              const int dst = first + index * 256 * int(a.rows);
              *reinterpret_cast<uint2*>(bytes + dst) = data.bytes[q];
              if (!(lane & 3)) scales[first_scale + index * 2048] = data.exponents >> (8 * q);
            }
          }
        }
        if constexpr (paired_scale) {
          auto* dst = scales + first_scale + (lane & 1) * 4096;
          dst[0] = pending;
          dst[8192] = pending >> 8;
        }
      }
#endif
      if (r < 32) {
#pragma unroll
        for (int j = 0; j < stride / 256; ++j) {
          auto* dst = reinterpret_cast<unsigned*>(tile + r * pitch + j * 256) + lane;
          dst[0] = v[j].x;
          dst[32] = v[j].y;
          dst[64] = v[j].z;
          dst[96] = v[j].w;
        }
      }
      if constexpr (moe_schedule::overlap) __syncwarp();
    }
    if (skip) {
#if NVTE_MOE_SHORT_DH
      // dX still scatters complete M256 panels. The preceding drain wrote
      // the first wave's destinations unless this task started the batch.
      if (!x && !warp && (task == initial || lane >= warps))
        reinterpret_cast<int64_t*>(a.dest)[y + lane] = 0;
#endif
      continue;
    }
    __syncthreads();
#if NVTE_MOE_NN
    // X or dY already resides in shared memory for all 32 rows, so both
    // orientations can read the BF16 tile directly. No FP8 transpose.
    const int expert = reinterpret_cast<const int*>(a.tiles)[y / 256];
    const auto* offsets = reinterpret_cast<const int*>(a.offsets);
    const int first = offsets[expert], height = offsets[expert + 1] - first;
    auto* col = reinterpret_cast<Byte*>(NVTE_MOE_BACKWARD ? a.cdy : a.cx);
    auto* sc = reinterpret_cast<Byte*>(NVTE_MOE_BACKWARD ? a.csdy : a.csx) + first * (H / 32);
    static_assert(pitch % 8 == 0);
    for (int j = warp * 32; j < stride; j += warps * 32) {
      moe_swiglu::encode_columns<H, pitch / 8>(reinterpret_cast<const uint4*>(tile + j), col, sc,
                                               x + j, y, int(a.rows), first, height);
    }
#else
    for (int j = warp * 32; j < stride; j += warps * 32) {
      uint4 in[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int off = (lane / 4 * 4 + i) * pitch + j + lane % 4 * 8;
        in[i] = *reinterpret_cast<const uint4*>(tile + off);
      }
      moe_swiglu::encode<H, true>(a, smem, x + j, y, in);
    }
#endif
    __syncthreads();
  }
}

__device__ __forceinline__ void pull_bf16(const Args& a, char* smem) {
  using namespace moe_schedule;
  const int comm = workers();
  const int rows = a.active_rows();
  constexpr int batch = batch_panels * 256;
  auto* sync = reinterpret_cast<int*>(a.sync);
  // Prime the first batch with the entire grid. Small grids and other
  // layouts pull all rows here and never use the extra counters.
  for (int begin = 0; begin < rows; begin += batch) {
    const int end = comm ? min(begin + batch, rows) : rows;
    pull_rows(a, smem, begin, end, begin ? comm : int(gridDim.x));
    if (begin == 0) {
      if (publish_first(rows)) {
        __threadfence_system();
        flush();
        __syncthreads();
        if (!threadIdx.x) {
          auto* counts = sync + ready_offset + rows / 256 - batch_panels;
          for (int task = blockIdx.x; task < arrivals * batch_panels; task += gridDim.x)
            atomicAdd(counts + task / arrivals, 1);
        }
        __syncthreads();
      } else {
        grid_sync(sync);
      }
      if (int(blockIdx.x) >= comm) break;
    } else {
      __threadfence_system();
      flush();
      __syncthreads();
      if (!threadIdx.x) atomicAdd(sync + ready_offset + begin / batch, 1);
    }
  }
}

#if NVTE_MOE_NN
#include <nvte/v900_moe_nn.hpp>
#else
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
      ProjectionGemm<Scatter>::template tma_tile<false, mode, true, int, Back, NVTE_MOE_KIMI>(
          e, m, n, smem, cursor, maps.map[map], maps.map[map + 1], 0, sf);
    }
  }
}

#endif

#if NVTE_MOE_BACKWARD
#if NVTE_MOE_NN
// dW2 only reads dY and the saved activation, so it can run alongside
// the activation gradient. dW1 consumes dZ and runs after dX.
// Each K128 panel owns its scales, including a single valid panel in
// the final pair. Mixed K changes only the instructions within a panel.
// The independent dW switch keeps FP32 dW2 on K32 for short reductions
// and K3. The all-projection mode also covers those reductions.
constexpr bool mixed_dw2 = NVTE_MOE_ALL_K48 || !NVTE_MOE_ACCUMULATE ||
                           (NVTE_MOE_DX_ONLY && !NVTE_MOE_SPLIT_BACKWARD && !NVTE_MOE_KIMI);
template <bool Second>
using WeightGemm = Gemm<false, true, 2, NVTE_MOE_ACCUMULATE, 256, 128, 4, false, true,
                        NVTE_MOE_WGRAD_K48 && (!Second || mixed_dw2)>;
template <bool Producer, bool Second>
__device__ __forceinline__ void wgrad_tiles(const Args& a, const Maps& maps, char* smem) {
  using WG = WeightGemm<Second>;
  // For short dW2 reductions skip an empty K128 half just as for dW1.
  // The paired scale pitch stays fixed for both weight gradients.
  constexpr bool split = NVTE_MOE_SPLIT_BACKWARD;
  constexpr bool trim = !Second || split;
  constexpr bool dense = WG::DenseDW1 && !Second;
  if constexpr (Producer) {
    // dP partials are visible after the barrier preceding dX.
    if (!Second && threadIdx.x >= 320) moe_swiglu::reduce_prob(a);
    if (threadIdx.x != 256) return;
  }
  unsigned cursor = 0;
  constexpr int M = Second ? H : 2 * I, N = Second ? I : H;
  constexpr int panels = (M / 256) * (N / 128);
  const int* offsets = reinterpret_cast<const int*>(a.offsets);
  for (int j = blockIdx.x; j < int(a.experts) * panels; j += gridDim.x) {
    const int g = j / panels, base = offsets[g];
    constexpr int cols = N / 128;
    const int id = j % panels;
    int m, n;
    // Reuse a single A tile across consecutive N panels for all-K48
    // Qwen dW2. Short FP32 reductions still benefit from pairing rows.
    constexpr bool pair_qwen = !NVTE_MOE_ALL_K48 || (NVTE_MOE_ACCUMULATE && split);
    constexpr bool pair_rows = (Second && moe_schedule::qwen_dx && pair_qwen) ||
                               (NVTE_MOE_KIMI && !NVTE_MOE_ALL_K48 && !NVTE_MOE_ACCUMULATE &&
                                (!Second || split));
    if constexpr (pair_rows) {
      static_assert(M % 512 == 0);
      m = (id / (2 * cols) * 2 + id % 2) * 256;
      n = id / 2 % cols * 128;
    } else {
      m = id / cols * 256;
      n = id % cols * 128;
    }
    NativeExpert e{};
    e.m = M;
    e.n = N;
    e.k = offsets[g + 1] - base;
    e.alpha = 1;
    e.d = a.weights[g + (Second ? a.experts : 0)];
    if (!e.k) {
      // An empty expert contributes nothing to main_grad.
      if constexpr (!NVTE_MOE_ACCUMULATE && !Producer) {
        auto* dst = reinterpret_cast<uint4*>(e.d) + (m + threadIdx.x) * N / 8 + n / 8;
        for (int i = 0; i < 16; i++) dst[i] = make_uint4(0, 0, 0, 0);
      }
      continue;
    }
    if constexpr (NVTE_MOE_ACCUMULATE) {
      e.c = e.d;
      e.beta = 1.f;
      if constexpr (!Second && !Producer && !(NVTE_MOE_BULK_DW & 1)) {
        // The A input comes from the pipeline, leaving e.a available for
        // the output descriptor. K3 can address the whole stack with one
        // map. For separate experts a.data points at a table of maps.
        if (NVTE_MOE_MAPPED_DW1 || a.data) {
          if constexpr (NVTE_MOE_KIMI) {
            e.a = reinterpret_cast<U>(maps.map[0]);
            m += g * M;
          } else {
            e.a = a.data + g * 128;
          }
        }
      }
    }
    // The valid routes of each expert form a dense prefix. Reuse the
    // padded stride for scale addresses even when the final half is empty.
    const int steps = e.k / 128;
    if constexpr (trim) {
      if (reinterpret_cast<const int64_t*>(a.route)[base + e.k - 128] < 0) e.k -= 128;
    }
    if constexpr (Producer) {
      const auto* sa =
          reinterpret_cast<const char*>(Second ? a.csdy : a.act_csf) + U(base) * M / 32;
      const auto* sb = reinterpret_cast<const char*>(Second ? a.csy : a.csx) + U(base) * N / 32;
      const auto* src = reinterpret_cast<const char*>(Second ? a.cdy : a.act_col);
      auto* full = reinterpret_cast<typename WG::Barrier*>(smem + WG::SharedStorageSize);
      auto* empty = full + 4;
#pragma unroll 2
      for (int q = 0; q < e.k / 128; ++q, ++cursor) {
        // Each expert is padded to 256 rows. The first stage of a pair
        // carries both sets of scales, even when the cursor wraps.
        const int s = cursor % 4;
        if (cursor >= 4) empty[s].wait(((cursor / 4) & 1) ^ 1);
        auto* stage = smem + s * WG::StageBytes;
        auto* bar = reinterpret_cast<uint64_t*>(full + s);
        full[s].arrive_and_expect_tx(WG::StageBytes + (q % 2 ? 0 : 3072));
        // K3 uses a strided map with hardware SW128. DeepSeek and Qwen
        // store contiguous SW128 panels when quantizing the columns.
        const int x = moe_schedule::pack_saved ? 0 : base + q * 128;
        const int y = moe_schedule::pack_saved ? (base / 128 + q) * N + n : n;
        moe_panel::load_b(maps.map[Second ? 7 : 5], bar, stage + 32768, x, y);
        if (q % 2 == 0) {
          auto* sc = smem + (dense ? WG::dw1_scale_offset(s)
                                   : 4 * WG::StageBytes + s * WG::ScaleBytes);
          cute::SM90_BULK_COPY_G2S::copy(sa + (U(m / 128) * steps + 2 * q) * 512, bar, sc, 2048);
          cute::SM90_BULK_COPY_G2S::copy(sb + (U(n / 128) * steps + q) * 512, bar, sc + 2048, 1024);
        }
        const U offset = (U(base / 128 + q) * M + m) * 128;
        cute::SM90_BULK_COPY_G2S::copy(src + offset, bar, stage, 32768);
      }
      if constexpr (trim && !dense) {
        // Advance the empty stage without reading either padded operand.
        // Every expert starts on an even stage with two scale panels.
        if (cursor & 1) {
          if (cursor >= 4) empty[cursor % 4].wait(((cursor / 4) & 1) ^ 1);
          full[cursor % 4].arrive_and_expect_tx(0);
          ++cursor;
        }
      }
    } else {
      // Qwen dW1 writes complete BF16 tiles in both schedules. The
      // combined dW2 stays on the shared-memory path with the helpers.
      constexpr bool direct = NVTE_MOE_WGRAD_K48 && !NVTE_MOE_ACCUMULATE &&
                              (split || (NVTE_MOE_ALL_K48 && NVTE_MOE_QWEN && !Second));
      constexpr int mode = direct ? WG::RegisterStore : 3;
      WG::template dual_consumer<mode, false, true, true, trim, Second>(e, m, n, smem, cursor);
    }
  }
}

template <bool Second>
__device__ __forceinline__ void wgrad_stage(const Args& a, const Maps& maps, char* smem) {
  if (threadIdx.x >= 256) {
    wgrad_tiles<true, Second>(a, maps, smem);
  } else {
    wgrad_tiles<false, Second>(a, maps, smem);
  }
}

__device__ __forceinline__ void wgrad2_and_swiglu(const Args& a, const Maps& maps, char* smem) {
  constexpr int warp_bytes = moe_swiglu::PanelVectors * sizeof(uint4);
  constexpr int scratch = WeightGemm<true>::SharedStorageSize + 4 * 16 + 8 * 8 * 68 * sizeof(unsigned);
  static_assert(scratch + 3 * warp_bytes <= 231424);
  WeightGemm<true>::start_tma(smem);
#if NVTE_MOE_ALL_K48 && NVTE_MOE_SPLIT_BACKWARD && NVTE_MOE_ACCUMULATE && \
    (NVTE_MOE_BULK_DW & 2)
  // Assign the entire third warpgroup its smaller quota before it
  // splits. Warp 8 fills the TMA ring and warps 9-11 drain the middle
  // activation queue from private scratch. The enclosing kernel joins
  // all roles before publishing the next stage.
  constexpr int regs = H == 3584 ? 184 : (H == 8192 ? 200 : 192);
  if (threadIdx.x >= 256) {
    __ppu_setmaxnreg_dec(3 * 168 - 2 * regs);
    if (threadIdx.x < 288) {
      wgrad_tiles<true, true>(a, maps, smem);
    } else {
      moe_swiglu::backward(a, smem + scratch - 9 * warp_bytes);
    }
  } else {
    __ppu_setmaxnreg_inc(regs);
    wgrad_tiles<false, true>(a, maps, smem);
  }
#else
  if (threadIdx.x < 288) {
    wgrad_stage<true>(a, maps, smem);
    // Only these nine warps reuse the GEMM stages for their transpose.
    asm volatile("ppu.barrier.sync 5, 288;" ::: "memory");
  } else {
    // backward() adds the physical warp index. Place warps 9 through 11
    // beyond the eight private epilogue tiles and all TMA barriers.
    smem += scratch - 9 * warp_bytes;
  }
  moe_swiglu::backward(a, smem);
#endif
}
#else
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
      WG::template tma_tile<false, 3, true, int, false, NVTE_MOE_KIMI>(
          e, m, n, smem, cursor, maps.map[map], maps.map[map + 1], base, sf);
    }
  }
}

#endif
extern "C" __global__ __launch_bounds__(384, 1) void nvte_mega_moe_bwd(
    const __grid_constant__ Args a, const __grid_constant__ Maps maps) {
  extern __shared__ __align__(1024) char smem[];
  auto* sync = reinterpret_cast<int*>(a.sync);
  pull_bf16(a, smem);
  project<I, H, false, true>(a, maps, smem);
#if NVTE_MOE_SPLIT_BACKWARD
  // A stream boundary replaces the grid barrier. Initialize the queue
  // to the same ticket that the last CTA would have published.
  if (!blockIdx.x && !threadIdx.x) sync[1] = int(gridDim.x);
  __syncthreads();
  flush();
}

extern "C" __global__ __launch_bounds__(384, 1) void nvte_mega_moe_bwd_dw2(
    const __grid_constant__ Args a, const __grid_constant__ Maps maps) {
  extern __shared__ __align__(1024) char smem[];
  auto* sync = reinterpret_cast<int*>(a.sync);
#else
  grid_sync(sync + 1);
#endif
#if NVTE_MOE_NN
  wgrad2_and_swiglu(a, maps, smem);
#else
  moe_swiglu::backward(a, smem);
#endif
#if NVTE_MOE_SPLIT_BACKWARD
  if (!blockIdx.x && !threadIdx.x) sync[2] = int(gridDim.x);
  __syncthreads();
  flush();
}

extern "C" __global__ __launch_bounds__(384, 1) void nvte_mega_moe_bwd_dx_prefix(
    const __grid_constant__ Args a, const __grid_constant__ Maps maps) {
  extern __shared__ __align__(1024) char smem[];
#else
  grid_sync(sync + 2);
#endif
  project<H, 2 * I, true, true>(a, maps, smem);
#if NVTE_MOE_NN
  __syncthreads();
  flush();
}

#if NVTE_MOE_DX_ONLY
// By this stream boundary all deferred activation tiles have been published.
// Only the two consumer groups and TMA warp are needed to finish dX.
extern "C" __global__ __launch_bounds__(288, 1) void nvte_mega_moe_bwd_dx(
    const __grid_constant__ Args a, const __grid_constant__ Maps maps) {
  extern __shared__ __align__(1024) char smem[];
  project<H, 2 * I, true, true, true>(a, maps, smem);
  __syncthreads();
  flush();
}
#endif

// The stream and peer barriers ensure that all source slots are readable.
// Warp 9 sums dX in slot order. Warps 10 and 11 return dP alongside dW1.
extern "C" __global__ __launch_bounds__(384, 1) void nvte_mega_moe_bwd_wgrad(
    const __grid_constant__ Args a, const __grid_constant__ Maps maps) {
  extern __shared__ __align__(1024) char smem[];
  WeightGemm<false>::start_tma(smem);
  // Reserve more consumer registers for split DeepSeek dW1 with
  // staggered main_grad reads. Keep the dW2 register split independent.
  constexpr bool wide = (NVTE_MOE_BULK_DW & 1) || (NVTE_MOE_KIMI && NVTE_MOE_BULK_DW);
  constexpr bool ds_prefetch = H == 5120 && NVTE_MOE_ALL_K48 && NVTE_MOE_SPLIT_BACKWARD &&
                               NVTE_MOE_ACCUMULATE && (NVTE_MOE_BULK_DW & 1) &&
                               !NVTE_MOE_DW_RELEASE;
  constexpr int bulk_regs = ds_prefetch ? 224 : 208;
  constexpr int consumer_regs = wide ? bulk_regs : (NVTE_MOE_ACCUMULATE && H == 8192 ? 176 : 192);
  if (threadIdx.x >= 256) {
    __ppu_setmaxnreg_dec(3 * 168 - 2 * consumer_regs);
    wgrad_tiles<true, false>(a, maps, smem);
  } else {
    __ppu_setmaxnreg_inc(consumer_regs);
    wgrad_tiles<false, false>(a, maps, smem);
  }
  if (threadIdx.x >= 288 && threadIdx.x < 320) {
#if NVTE_MOE_NN && NVTE_MOE_QWEN
    static_assert(H % 256 == 0 && sizeof(B) == 2);
    if (WeightGemm<false>::DenseDW1 && ((a.input | a.out) & 511u) == 0) {
      // Only warp 9 enters here. Give all lanes the same aligned
      // stripe base, matching the forward sum's planar bulk layout.
      constexpr int stripes = H / 256;
      constexpr int batch = 3;
      const auto* slots = reinterpret_cast<const B*>(a.input);
      auto* out = reinterpret_cast<B*>(a.out);
      for (U t = blockIdx.x; t < a.k * stripes; t += gridDim.x) {
        const U first = t / stripes * (Top * H) + t % stripes * 256;
        float acc[8] = {};
        auto consume = [&](uint4 words) {
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[j] += float(reinterpret_cast<const B*>(&words)[j]);
        };
        // Limit live input vectors without changing the source slot
        // addition order. Never issue a load past the last valid slot.
#pragma unroll 1
        for (int k = 0; k < Top / batch * batch; k += batch) {
          uint4 packet[batch];
#pragma unroll
          for (int q = 0; q < batch; ++q)
            packet[q] = __ppu_global_ldcg_bulk_b32x4(slots + first + (k + q) * H);
#pragma unroll
          for (int q = 0; q < batch; ++q) consume(packet[q]);
        }
#pragma unroll
        for (int k = Top / batch * batch; k < Top; ++k)
          consume(__ppu_global_ldcg_bulk_b32x4(slots + first + k * H));
        uint4 result;
#pragma unroll
        for (int j = 0; j < 8; ++j) reinterpret_cast<B*>(&result)[j] = B(acc[j]);
        __ppu_global_store_bulk_volatile_b32x4(out + t * 256, result);
      }
    } else
#endif
    {
      constexpr int width = 8, cols = H / width;
      const auto* slots = reinterpret_cast<const uint4*>(a.input);
      auto* dx = reinterpret_cast<uint4*>(a.out);
      const int start = blockIdx.x * 32 + threadIdx.x - 288;
      for (U i = start; i < a.k * cols; i += gridDim.x * 32) {
        float sum[width] = {};
        const U offset = i / cols * Top * cols + i % cols;
        // Expose the six or ten independent slot loads to the scheduler.
        // Keep the FP32 additions in slot order. Full unrolling on K3
        // would put pressure on the producer warpgroup's register budget.
#pragma unroll (Top == 16 ? 4 : Top)
        for (int k = 0; k < Top; ++k) {
          uint4 v = __ldcg(slots + offset + k * cols);
#pragma unroll
          for (int j = 0; j < width; ++j) sum[j] += float(reinterpret_cast<const B*>(&v)[j]);
        }
        uint4 output;
#pragma unroll
        for (int j = 0; j < width; ++j) reinterpret_cast<B*>(&output)[j] = B(sum[j]);
        dx[i] = output;
      }
    }
  }
#else
  grid_sync(sync + 3);
  moe_swiglu::reduce_prob(a);
  grid_sync(sync + 4);
  wgrad<2 * I, H, false>(a, maps, smem);
  grid_sync(sync + 5);
  wgrad<H, I, true>(a, maps, smem);
#endif
}
#else
extern "C" __global__ __launch_bounds__((NVTE_MOE_NN ? 512 : 384), 1) void nvte_mega_moe_fwd(
    const __grid_constant__ Args a, const __grid_constant__ Maps maps) {
  extern __shared__ __align__(1024) char smem[];
  if (a.active_rows() <= 0) return;
  auto* sync = reinterpret_cast<int*>(a.sync);
  pull_bf16(a, smem);
  project<2 * I, H, false, false>(a, maps, smem);
#if !NVTE_MOE_NN
  grid_sync(sync + 1);
  moe_swiglu::forward<I>(a, smem, 0, 0, warp_id(), int(a.rows) / 32 * (I / 32), warp_count());
  grid_sync(sync + 2);
#else
  // FC2's first dynamic ticket subtracts the former grid barrier count.
  if (!blockIdx.x && !threadIdx.x) sync[2] = int(gridDim.x);
  __syncthreads();
  flush();
}

extern "C" __global__ __launch_bounds__(384, 1) void nvte_mega_moe_fwd_fc2(
    const __grid_constant__ Args a, const __grid_constant__ Maps maps) {
  extern __shared__ __align__(1024) char smem[];
  if (a.active_rows() <= 0) return;
#endif
  project<H, I, true, false>(a, maps, smem);
  __syncthreads();
  flush();
}

#if NVTE_MOE_NN
// The peer barrier has made every source slot visible. One warp owns
// a complete 512-byte BF16 stripe. Keep the original slot order and
// round only once after summing into FP32.
extern "C" __global__ __launch_bounds__(256, 2)
void nvte_mega_moe_fwd_sum(const B* slots, B* out, U tokens) {
  static_assert(H % 256 == 0);
  constexpr int cols = H / 256;
  const U t = U(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (t >= tokens * cols) return;
  const U first = (t / cols) * (Top * H) + (t % cols) * 256;
  float sum[8] = {};
#pragma unroll 8
  for (int k = 0; k < Top; ++k) {
    const uint4 v = __ppu_global_ldcg_bulk_b32x4(slots + first + k * H);
#pragma unroll
    for (int j = 0; j < 8; ++j) sum[j] += float(reinterpret_cast<const B*>(&v)[j]);
  }
  uint4 result;
#pragma unroll
  for (int j = 0; j < 8; ++j) reinterpret_cast<B*>(&result)[j] = B(sum[j]);
  __ppu_global_store_bulk_volatile_b32x4(out + t * 256, result);
}
#endif
#endif

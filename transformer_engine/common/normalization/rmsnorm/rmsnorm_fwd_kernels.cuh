/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_RMSNORM_RMSNORM_FWD_KERNELS_CUH_
#define TRANSFORMER_ENGINE_COMMON_RMSNORM_RMSNORM_FWD_KERNELS_CUH_

#ifdef __CUDACC_RTC__
#include "kernel_params.h"
#include "utils.cuh"
#else
#include <cfloat>
#include <cstdio>

#include "../../utils.cuh"
#include "../common.h"
#endif

namespace transformer_engine {
namespace normalization {

// 16B async copy / group bookkeeping used by rmsnorm_fwd_pipe_kernel below.
__device__ __forceinline__ void cp_async_16B(void *smem_dst, const void *gmem_src) {
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit_group() {
  asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

template <typename Ktraits, bool MaskPartialStrip = false>
__global__ __launch_bounds__(Ktraits::THREADS_PER_CTA) void rmsnorm_fwd_tuned_kernel(
    ForwardKernelParams params) {
  enum { ROWS_PER_CTA = Ktraits::ROWS_PER_CTA };
  enum { WARPS_N = Ktraits::WARPS_N };
  enum { WARPS_M = Ktraits::WARPS_M };
  enum { THREADS_PER_ROW = Ktraits::THREADS_PER_ROW };
  enum { VEC_COLS_PER_LDG = Ktraits::VEC_COLS_PER_LDG };
  enum { BYTES_PER_ROW = Ktraits::BYTES_PER_ROW };
  enum { LDGS = Ktraits::LDGS };
  enum { NUM_ELTS = Ktraits::NUM_ELTS };
  enum { CTAS_PER_ROW = Ktraits::CTAS_PER_ROW };

  using output_t = typename Ktraits::output_t;
  using index_t = typename Ktraits::index_t;
  using compute_t = typename Ktraits::compute_t;
  using Ivec = typename Ktraits::Ivec;
  using Ovec = typename Ktraits::Ovec;
  using Wvec = typename Ktraits::Wvec;

  using Stats = typename Ktraits::Stats;
  using stats_t = typename Stats::stats_t;

  extern __shared__ char smem_[];

  const index_t tidx = threadIdx.x;
  const index_t bidn = blockIdx.x % CTAS_PER_ROW;
  const index_t bidm = blockIdx.x / CTAS_PER_ROW;
  const index_t lane = tidx % THREADS_PER_WARP;
  const index_t warp = tidx / THREADS_PER_WARP;
  const index_t warp_m = warp / WARPS_N;
  const index_t warp_n = warp % WARPS_N;

  const index_t r = bidm * ROWS_PER_CTA + warp_m;
  const index_t c = bidn * THREADS_PER_ROW + warp_n * THREADS_PER_WARP + lane;

  Stats stats(params, bidm, bidn, warp_m, warp_n, lane, smem_);

  compute_t *rs_ptr = static_cast<compute_t *>(params.rs);

  Wvec gamma[LDGS];
  index_t idx = c;
#pragma unroll
  for (int it = 0; it < LDGS; it++) {
    gamma[it].load_from(params.gamma, idx);
    idx += VEC_COLS_PER_LDG;
  }

  constexpr compute_t rn = 1.f / compute_t(Ktraits::COLS);

  constexpr bool fp8_out =
      detail::is_same_v<output_t, fp8e4m3> || detail::is_same_v<output_t, fp8e5m2>;
  compute_t scale;
  if constexpr (fp8_out) {
    scale = *reinterpret_cast<compute_t *>(params.scale);
  }
  compute_t amax = 0;
  const bool requires_amax = params.amax != nullptr;

  auto visit_row = [&](auto row, bool row_valid) {
    Ivec x[LDGS];
    index_t idx = row * Ktraits::VEC_COLS + c;
#pragma unroll
    for (int it = 0; it < LDGS; it++) {
      if (row_valid) {
        x[it].load_from(params.x, idx);
      } else {
        x[it].clear();
      }
      idx += VEC_COLS_PER_LDG;
    }

    // 保持基线的两趟统计和归约顺序，不能用代数等价替代逐字节一致。
    // 每趟从 packed x[] 精确转换，避免额外保留整行 FP32 中间数组。
    stats_t s = stats.template compute_from<LDGS, NUM_ELTS>(
        [&](int it, compute_t (&v)[NUM_ELTS]) {
#pragma unroll
          for (int jt = 0; jt < NUM_ELTS; jt++) {
            v[jt] = compute_t(x[it].data.elt[jt]);
          }
        },
        rn);
    if (!row_valid) return;

    compute_t mu = Get<0>::of<stats_t, compute_t>(s);
    compute_t m2 = Get<1>::of<stats_t, compute_t>(s);
    compute_t rs = rsqrtf(rn * m2 + mu * mu + params.epsilon);

    if (bidn == 0 && warp_n == 0 && lane == 0) {
      rs_ptr[row] = rs;
    }

    Ovec z[LDGS];
    idx = row * Ktraits::VEC_COLS + c;
#pragma unroll
    for (int it = 0; it < LDGS; it++) {
#pragma unroll
      for (int jt = 0; jt < NUM_ELTS; jt++) {
        compute_t y_ij = rs * compute_t(x[it].data.elt[jt]);
        compute_t g_ij = gamma[it].data.elt[jt];
        if (params.zero_centered_gamma) {
          g_ij += 1;
        }
        compute_t temp_output = g_ij * y_ij;

        if (requires_amax) {
          __builtin_assume(amax >= 0);
          if constexpr (fp8_out) {
            // For fp8_out, keep amax on pre-scale compute_t
            amax = fmaxf(amax, fabsf(temp_output));
          } else {
            // Otherwise compute amax on the value converted to output_t (e.g., bf16)
            output_t out_t_val = output_t(temp_output);
            amax = fmaxf(amax, fabsf(compute_t(out_t_val)));
          }
        }
        if constexpr (fp8_out) {
          temp_output = temp_output * scale;
        }

        z[it].data.elt[jt] = output_t(temp_output);
      }
      z[it].store_to(params.z, idx);
      idx += VEC_COLS_PER_LDG;
    }
  };
  if constexpr (MaskPartialStrip) {
    const index_t rows = params.rows;
    const index_t full_rows = rows - rows % ROWS_PER_CTA;
    index_t strip = bidm * ROWS_PER_CTA;
    for (; strip < full_rows; strip += params.ctas_per_col * ROWS_PER_CTA) {
      visit_row(strip + warp_m, true);
    }
    if (strip < rows) visit_row(strip + warp_m, strip + warp_m < rows);
  } else {
    for (int row = r; row < params.rows; row += params.ctas_per_col * ROWS_PER_CTA) {
      visit_row(row, true);
    }
  }

  // Reduce amax over block
  if (requires_amax) {
    amax = reduce_max<WARPS_M * WARPS_N>(amax, warp);
    if (threadIdx.x == 0) {
      static_assert(transformer_engine::detail::is_same<compute_t, float>::value);
      atomicMaxFloat(reinterpret_cast<compute_t *>(params.amax), amax);
    }
  }

  if constexpr (fp8_out) {
    // Update scale-inverse
    if (blockIdx.x == 0 && threadIdx.x == 0 && params.scale_inv != nullptr) {
      reciprocal<compute_t>(reinterpret_cast<compute_t *>(params.scale_inv), scale);
    }
  }
}

template <typename Ktraits>
__global__ __launch_bounds__(Ktraits::THREADS_PER_CTA) void rmsnorm_fwd_general_kernel(
    ForwardKernelParams params) {
  enum { LDGS = Ktraits::LDGS };
  enum { NUM_ELTS = Ktraits::NUM_ELTS };
  enum { WARPS_M = Ktraits::WARPS_M };
  enum { WARPS_N = Ktraits::WARPS_N };

  using input_t = typename Ktraits::input_t;
  using weight_t = typename Ktraits::weight_t;
  using output_t = typename Ktraits::output_t;
  using index_t = typename Ktraits::index_t;
  using compute_t = typename Ktraits::compute_t;
  using Ivec = typename Ktraits::Ivec;
  using Ovec = typename Ktraits::Ovec;
  using Wvec = typename Ktraits::Wvec;
  using Cvec = typename Ktraits::Cvec;

  const index_t tidx = threadIdx.x;
  const index_t lane = tidx % THREADS_PER_WARP;
  const index_t warp = tidx / THREADS_PER_WARP;
  const index_t warp_m = warp / WARPS_N;
  const index_t warp_n = warp % WARPS_N;

  const index_t bdimm = WARPS_M;
  const index_t bdimn = WARPS_N * THREADS_PER_WARP;
  const index_t bidm = blockIdx.x / params.ctas_per_row;
  const index_t bidn = blockIdx.x % params.ctas_per_row;

  const index_t gdimm = bdimm * params.ctas_per_col;
  const index_t gdimn = bdimn * params.ctas_per_row;
  const index_t gidm = bidm * bdimm + warp_m;
  const index_t gidn = (bidn * THREADS_PER_WARP + warp_n * params.ctas_per_row * THREADS_PER_WARP +
                        lane);  // Order threads by warp x cta x lane

  // Objects for stats reductions
  using Reducer = DynamicReducer<compute_t, WARPS_M, WARPS_N>;
  constexpr int SMEM_BYTES = Reducer::SMEM_BYTES > 0 ? Reducer::SMEM_BYTES : 1;
  __shared__ char smem_[SMEM_BYTES];
  Reducer reducer(params, bidm, bidn, warp_m, warp_n, lane, smem_);
  Sum<compute_t> sum;
  const compute_t rn = 1.f / static_cast<compute_t>(params.cols);

  // Load weights
  Cvec gamma[LDGS];

#pragma unroll
  for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && col < params.cols;
       it++, col += gdimn * NUM_ELTS) {
    Wvec gamma_in;
    gamma_in.load_from_elts(params.gamma, col, params.cols - col);
    gamma_in.to(gamma[it]);
  }

  // fp8 factors
  compute_t scale;
  if (params.fp8_out) {
    scale = *reinterpret_cast<compute_t *>(params.scale);
  }
  compute_t amax = 0;
  const bool requires_amax = params.amax != nullptr;

  for (int cta_row = bidm * bdimm; cta_row < params.rows; cta_row += gdimm) {
    const int row = cta_row + warp_m;

    // Load input
    Cvec x[LDGS];
#pragma unroll
    for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && row < params.rows && col < params.cols;
         it++, col += gdimn * NUM_ELTS) {
      Ivec x_in;
      x_in.load_from_elts(params.x, row * params.cols + col, params.cols - col);
      x_in.to(x[it]);
    }

    // Compute variance
    compute_t sqsigma = 0.f;
#pragma unroll
    for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && row < params.rows && col < params.cols;
         it++, col += gdimn * NUM_ELTS) {
#pragma unroll
      for (int jt = 0; jt < NUM_ELTS; jt++) {
        if (col + jt < params.cols) {
          compute_t diff = x[it].data.elt[jt];
          sqsigma += diff * diff;
        }
      }
    }
    sqsigma = reducer.allreduce(sqsigma, sum) * rn;
    compute_t rs = rsqrtf(sqsigma + params.epsilon);

    // Write statistics
    if (gidn == 0 && row < params.rows) {
      compute_t *rs_ptr = static_cast<compute_t *>(params.rs);
      rs_ptr[row] = rs;
    }

// Compute output
#pragma unroll
    for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && row < params.rows && col < params.cols;
         it++, col += gdimn * NUM_ELTS) {
      // Compute output values
      Cvec z;
#pragma unroll
      for (int jt = 0; jt < NUM_ELTS; jt++) {
        compute_t y_ij = rs * (x[it].data.elt[jt]);
        compute_t g_ij = gamma[it].data.elt[jt];
        if (params.zero_centered_gamma) {
          g_ij += 1;
        }
        z.data.elt[jt] = g_ij * y_ij;
      }

      // Apply fp8 factors
      if (params.fp8_out || requires_amax) {
#pragma unroll
        for (int jt = 0; jt < NUM_ELTS; jt++) {
          if (col + jt < params.cols) {
            compute_t z_ij = z.data.elt[jt];
            __builtin_assume(amax >= 0);
            if (params.fp8_out) {
              // For fp8_out, keep amax on pre-scale compute_t
              amax = fmaxf(amax, fabsf(z_ij));
            } else {
              // Otherwise compute amax on the value converted to output_t (e.g., bf16)
              output_t out_t_val = output_t(z_ij);
              amax = fmaxf(amax, fabsf(compute_t(out_t_val)));
            }
            if (params.fp8_out) {
              z.data.elt[jt] = z_ij * scale;
            }
          }
        }
      }

      // Store output
      Ovec z_out;
      z.to(z_out);
      z_out.store_to_elts(params.z, row * params.cols + col, params.cols - col);
    }
  }

  // Reduce amax over block
  if (requires_amax) {
    amax = reduce_max<WARPS_M * WARPS_N>(amax, warp);
    if (threadIdx.x == 0) {
      static_assert(transformer_engine::detail::is_same<compute_t, float>::value);
      atomicMaxFloat(reinterpret_cast<compute_t *>(params.amax), amax);
    }
  }

  if (params.fp8_out) {
    // Update scale-inverse
    if (blockIdx.x == 0 && threadIdx.x == 0 && params.scale_inv != nullptr) {
      reciprocal<compute_t>(reinterpret_cast<compute_t *>(params.scale_inv), scale);
    }
  }
}

// ---------------------------------------------------------------------------
// Pipelined forward: cp.async row prefetch into shared memory, optional gamma
// staged in shared memory. Arithmetic and reduction order are identical to
// rmsnorm_fwd_tuned_kernel, so for the same (WARPS_M, WARPS_N) the outputs are
// bit-identical; what changes is register pressure (hence occupancy) and the
// amount of memory traffic kept in flight per CTA.
//
//   STAGES == 1 : no pipeline; x stays packed in registers.
//   STAGES >= 2：cp.async 将行数据暂存到 smem，按基线顺序读取三次
//               （均值、中心化平方和、输出），无需跨归约保留整行寄存器。
//                 One commit_group is issued
//                 per row even when the row is out of range, which keeps the
//                 wait_group<STAGES-1> accounting aligned for every thread.
// ---------------------------------------------------------------------------
template <typename Ktraits, int STAGES, bool GAMMA_SMEM>
__global__ __launch_bounds__(Ktraits::THREADS_PER_CTA) void rmsnorm_fwd_pipe_kernel(
    ForwardKernelParams params) {
  enum { WARPS_M = Ktraits::WARPS_M };
  enum { WARPS_N = Ktraits::WARPS_N };
  enum { LDGS = Ktraits::LDGS };
  enum { NUM_ELTS = Ktraits::NUM_ELTS };
  enum { THREADS = Ktraits::THREADS_PER_CTA };
  enum { VCPL = Ktraits::VEC_COLS_PER_LDG };
  enum { COLS = Ktraits::COLS };

  static_assert(Ktraits::CTAS_PER_ROW == 1, "pipe kernel: single CTA per row group");
  static_assert(Ktraits::WARPS_M == 1 || Ktraits::WARPS_N == 1,
                "multi-row per CTA requires WARPS_N == 1 (one barrier per row)");

  using input_t = typename Ktraits::input_t;
  using weight_t = typename Ktraits::weight_t;
  using output_t = typename Ktraits::output_t;
  using compute_t = typename Ktraits::compute_t;
  using index_t = typename Ktraits::index_t;
  using Ivec = typename Ktraits::Ivec;
  using Ovec = typename Ktraits::Ovec;
  using Wvec = typename Ktraits::Wvec;
  using Stats = typename Ktraits::Stats;
  using stats_t = typename Stats::stats_t;

  extern __shared__ char smem_[];
  constexpr size_t ROWGROUP = size_t(WARPS_M) * COLS;  // elements per staged row group
  input_t *stage = reinterpret_cast<input_t *>(smem_);
  // S1 直接使用 packed 寄存器，不需要占用行暂存区。
  constexpr size_t STAGED_ELTS = STAGES > 1 ? size_t(STAGES) * ROWGROUP : 0;
  weight_t *gsmem = reinterpret_cast<weight_t *>(stage + STAGED_ELTS);
  char *stats_smem = reinterpret_cast<char *>(gsmem + (GAMMA_SMEM ? COLS : 0));

  const index_t tidx = threadIdx.x;
  const index_t lane = tidx % THREADS_PER_WARP;
  const index_t warp = tidx / THREADS_PER_WARP;
  const index_t warp_m = warp / WARPS_N;
  const index_t warp_n = warp % WARPS_N;

  const index_t r0 = blockIdx.x * WARPS_M + warp_m;
  const index_t c = warp_n * THREADS_PER_WARP + lane;
  const index_t stride = params.ctas_per_col * WARPS_M;

  Stats stats(params, blockIdx.x, 0, warp_m, warp_n, lane, stats_smem);

  if (GAMMA_SMEM) {
    for (index_t v = tidx; v < Ktraits::VEC_COLS; v += THREADS) {
      Wvec g;
      g.load_from(params.gamma, v);
      g.store_to(gsmem, v);
    }
    __syncthreads();
  }

  Wvec gamma[GAMMA_SMEM ? 1 : LDGS];
  if (!GAMMA_SMEM) {
    index_t idx = c;
#pragma unroll
    for (int it = 0; it < LDGS; it++) {
      gamma[it].load_from(params.gamma, idx);
      idx += VCPL;
    }
  }

  constexpr compute_t rn = 1.f / compute_t(COLS);
  compute_t amax = 0;
  const bool requires_amax = params.amax != nullptr;

  if (STAGES > 1) {
#pragma unroll
    for (int s = 0; s < STAGES; s++) {
      const index_t row = r0 + index_t(s) * stride;
      if (row < params.rows) {
        input_t *dst = stage + size_t(s) * ROWGROUP;
        index_t off = row * COLS + c * NUM_ELTS;
#pragma unroll
        for (int it = 0; it < LDGS; it++) {
          cp_async_16B(dst + (size_t(it) * THREADS + tidx) * NUM_ELTS,
                       static_cast<const input_t *>(params.x) + off);
          off += VCPL * NUM_ELTS;
        }
      }
      cp_async_commit_group();
    }
  }

  index_t i = 0;
  for (index_t row = r0; row < params.rows; row += stride, ++i) {
    Ivec x[STAGES > 1 ? 1 : LDGS];
    const input_t *src = stage + size_t(i % STAGES) * ROWGROUP;
    if (STAGES > 1) {
      cp_async_wait_group<STAGES - 1>();
    } else {
      index_t idx = row * Ktraits::VEC_COLS + c;
#pragma unroll
      for (int it = 0; it < LDGS; it++) {
        x[it].load_from(params.x, idx);
        idx += VCPL;
      }
    }

    stats_t s = stats.template compute_from<LDGS, NUM_ELTS>(
        [&](int it, compute_t (&v)[NUM_ELTS]) {
          Ivec xv;
          if (STAGES > 1) {
            xv.load_from(src, size_t(it) * THREADS + tidx);
          } else {
            xv = x[it];
          }
#pragma unroll
          for (int jt = 0; jt < NUM_ELTS; jt++) {
            v[jt] = compute_t(xv.data.elt[jt]);
          }
        },
        rn);
    compute_t mu = Get<0>::of<stats_t, compute_t>(s);
    compute_t m2 = Get<1>::of<stats_t, compute_t>(s);
    compute_t rs = rsqrtf(rn * m2 + mu * mu + params.epsilon);

    if (warp_n == 0 && lane == 0) {
      static_cast<compute_t *>(params.rs)[row] = rs;
    }

    index_t idx = row * Ktraits::VEC_COLS + c;
#pragma unroll
    for (int it = 0; it < LDGS; it++) {
      Ivec xv;
      if (STAGES > 1) {
        xv.load_from(src, size_t(it) * THREADS + tidx);
      } else {
        xv = x[it];
      }
      Ovec zv;
#pragma unroll
      for (int jt = 0; jt < NUM_ELTS; jt++) {
        compute_t y_ij = rs * compute_t(xv.data.elt[jt]);
        compute_t g_ij;
        if (GAMMA_SMEM) {
          Wvec g;
          g.load_from(gsmem, c + it * VCPL);
          g_ij = compute_t(g.data.elt[jt]);
        } else {
          g_ij = compute_t(gamma[it].data.elt[jt]);
        }
        if (params.zero_centered_gamma) {
          g_ij += 1;
        }
        compute_t temp_output = g_ij * y_ij;
        if (requires_amax) {
          __builtin_assume(amax >= 0);
          if (params.fp8_out) {
            amax = fmaxf(amax, fabsf(temp_output));
          } else {
            output_t out_t_val = output_t(temp_output);
            amax = fmaxf(amax, fabsf(compute_t(out_t_val)));
          }
        }
        zv.data.elt[jt] = output_t(temp_output);
      }
      zv.store_to(params.z, idx);
      idx += VCPL;
    }

    if (STAGES > 1) {
      const index_t next_row = r0 + (i + STAGES) * stride;
      if (next_row < params.rows) {
        input_t *dst = stage + size_t(i % STAGES) * ROWGROUP;
        index_t off = next_row * COLS + c * NUM_ELTS;
#pragma unroll
        for (int it = 0; it < LDGS; it++) {
          cp_async_16B(dst + (size_t(it) * THREADS + tidx) * NUM_ELTS,
                       static_cast<const input_t *>(params.x) + off);
          off += VCPL * NUM_ELTS;
        }
      }
      cp_async_commit_group();
    }
  }

  if (requires_amax) {
    amax = reduce_max<WARPS_M * WARPS_N>(amax, warp);
    if (threadIdx.x == 0) {
      static_assert(transformer_engine::detail::is_same<compute_t, float>::value);
      atomicMaxFloat(reinterpret_cast<compute_t *>(params.amax), amax);
    }
  }
}


// ---------------------------------------------------------------------------
// V900-specific RMSNorm forward kernels (dispatched only when
// cuda::sm_arch() == 90 && is_ppu_device()).
// Uses single-pass scalar sum-of-squares reduction, packed bf162/half2
// conversions, and optional static SMEM gamma staging.
// ---------------------------------------------------------------------------
template <typename Ktraits, bool MaskPartialStrip = false, bool GammaSmem = false>
__global__ __launch_bounds__(Ktraits::THREADS_PER_CTA) void rmsnorm_fwd_v900_tuned_kernel(
    ForwardKernelParams params) {
  enum { ROWS_PER_CTA = Ktraits::ROWS_PER_CTA };
  enum { WARPS_N = Ktraits::WARPS_N };
  enum { WARPS_M = Ktraits::WARPS_M };
  enum { THREADS_PER_ROW = Ktraits::THREADS_PER_ROW };
  enum { VEC_COLS_PER_LDG = Ktraits::VEC_COLS_PER_LDG };
  enum { BYTES_PER_ROW = Ktraits::BYTES_PER_ROW };
  enum { LDGS = Ktraits::LDGS };
  enum { NUM_ELTS = Ktraits::NUM_ELTS };
  enum { CTAS_PER_ROW = Ktraits::CTAS_PER_ROW };
  enum { COLS = Ktraits::COLS };

  using output_t = typename Ktraits::output_t;
  using index_t = typename Ktraits::index_t;
  using compute_t = typename Ktraits::compute_t;
  using weight_t = typename Ktraits::weight_t;
  using Ivec = typename Ktraits::Ivec;
  using Ovec = typename Ktraits::Ovec;
  using Wvec = typename Ktraits::Wvec;
  using SumReducer = transformer_engine::Reducer<compute_t, CTAS_PER_ROW, WARPS_M, WARPS_N>;

  static_assert(!GammaSmem || (CTAS_PER_ROW == 1 && COLS * sizeof(weight_t) <= 32 * 1024),
                "V900 forward gamma SMEM staging requires single-CTA row within 32 KiB");

  extern __shared__ char smem_[];
  __shared__ weight_t smem_gamma[GammaSmem ? COLS : 1];

  const index_t tidx = threadIdx.x;
  const index_t bidn = blockIdx.x % CTAS_PER_ROW;
  const index_t bidm = blockIdx.x / CTAS_PER_ROW;
  const index_t lane = tidx % THREADS_PER_WARP;
  const index_t warp = tidx / THREADS_PER_WARP;
  const index_t warp_m = warp / WARPS_N;
  const index_t warp_n = warp % WARPS_N;

  const index_t r = bidm * ROWS_PER_CTA + warp_m;
  const index_t c = bidn * THREADS_PER_ROW + warp_n * THREADS_PER_WARP + lane;

  SumReducer sum_reducer(params, bidm, bidn, warp_m, warp_n, lane, smem_);
  Sum<compute_t> sum_op;

  compute_t *rs_ptr = static_cast<compute_t *>(params.rs);

  Wvec gamma[GammaSmem ? 1 : LDGS];
  if constexpr (GammaSmem) {
    for (index_t v = tidx; v < Ktraits::VEC_COLS; v += Ktraits::THREADS_PER_CTA) {
      Wvec gtmp;
      gtmp.load_from(params.gamma, v);
      gtmp.store_to(smem_gamma, v);
    }
    __syncthreads();
  } else {
    index_t idx = c;
#pragma unroll
    for (int it = 0; it < LDGS; it++) {
      gamma[it].load_from(params.gamma, idx);
      idx += VEC_COLS_PER_LDG;
    }
  }

  constexpr compute_t rn = 1.f / compute_t(Ktraits::COLS);
  const compute_t g_shift = params.zero_centered_gamma ? compute_t(1.f) : compute_t(0.f);

  constexpr bool fp8_out =
      detail::is_same_v<output_t, fp8e4m3> || detail::is_same_v<output_t, fp8e5m2>;
  compute_t scale = compute_t(1.f);
  if constexpr (fp8_out) {
    if (params.scale != nullptr) {
      scale = *reinterpret_cast<compute_t *>(params.scale);
    }
  }
  compute_t amax = 0;
  const bool requires_amax = params.amax != nullptr;

  auto visit_row = [&](auto row, bool row_valid) {
    Ivec x[LDGS];
    size_t idx = static_cast<size_t>(row) * Ktraits::VEC_COLS + c;
#pragma unroll
    for (int it = 0; it < LDGS; it++) {
      if (row_valid) {
        x[it].load_from(params.x, idx);
      }
      idx += VEC_COLS_PER_LDG;
    }
    compute_t sum_sq = 0.f;
    if (row_valid) {
#pragma unroll
      for (int it = 0; it < LDGS; it++) {
        compute_t xf[NUM_ELTS];
        rmsnorm_detail::unpack_vec_to_compute(x[it], xf);
#pragma unroll
        for (int jt = 0; jt < NUM_ELTS; jt++) {
          sum_sq = fmaf(xf[jt], xf[jt], sum_sq);
        }
      }
    }

    sum_sq = sum_reducer.allreduce(sum_sq, sum_op);
    if (!row_valid) return;

    compute_t rs = rsqrtf(rn * sum_sq + params.epsilon);

    if (bidn == 0 && warp_n == 0 && lane == 0) {
      rs_ptr[row] = rs;
    }

    idx = static_cast<size_t>(row) * Ktraits::VEC_COLS + c;
#pragma unroll
    for (int it = 0; it < LDGS; it++) {
      Wvec g_vec;
      if constexpr (GammaSmem) {
        g_vec.load_from(smem_gamma, c + it * VEC_COLS_PER_LDG);
      } else {
        g_vec = gamma[it];
      }
      compute_t xf[NUM_ELTS], gf[NUM_ELTS], of[NUM_ELTS];
      rmsnorm_detail::unpack_vec_to_compute(x[it], xf);
      rmsnorm_detail::unpack_vec_to_compute(g_vec, gf);
      Ovec zv;
      if (!requires_amax && !fp8_out) {
#pragma unroll
        for (int jt = 0; jt < NUM_ELTS; jt++) {
          of[jt] = (rs * xf[jt]) * (gf[jt] + g_shift);
        }
        rmsnorm_detail::pack_compute_to_vec(of, zv);
      } else {
#pragma unroll
        for (int jt = 0; jt < NUM_ELTS; jt++) {
          compute_t temp_output = (gf[jt] + g_shift) * (rs * xf[jt]);
          if (requires_amax) {
            __builtin_assume(amax >= 0);
            if constexpr (fp8_out) {
              amax = fmaxf(amax, fabsf(temp_output));
            } else {
              output_t out_t_val = output_t(temp_output);
              amax = fmaxf(amax, fabsf(compute_t(out_t_val)));
            }
          }
          if constexpr (fp8_out) {
            temp_output = temp_output * scale;
          }
          of[jt] = temp_output;
        }
        rmsnorm_detail::pack_compute_to_vec(of, zv);
      }
      zv.store_to(params.z, idx);
      idx += VEC_COLS_PER_LDG;
    }
  };

  if constexpr (MaskPartialStrip) {
    const int strip_offset = static_cast<int>(warp_m);
    for (int row = r; row - strip_offset < params.rows; row += params.ctas_per_col * ROWS_PER_CTA) {
      visit_row(row, row < params.rows);
    }
  } else {
    for (int row = r; row < params.rows; row += params.ctas_per_col * ROWS_PER_CTA) {
      visit_row(row, true);
    }
  }

  if (requires_amax) {
    amax = reduce_max<WARPS_M * WARPS_N>(amax, warp);
    if (tidx == 0) {
      static_assert(transformer_engine::detail::is_same<compute_t, float>::value);
      atomicMaxFloat(reinterpret_cast<compute_t *>(params.amax), amax);
    }
  }
  if constexpr (fp8_out) {
    if (blockIdx.x == 0 && tidx == 0 && params.scale_inv != nullptr) {
      reciprocal<compute_t>(reinterpret_cast<compute_t *>(params.scale_inv), scale);
    }
  }
}

// Sub-warp forward kernel for small hidden sizes on V900 (e.g. N=128 BF16/FP16).
// 16 threads/row = 2 rows/warp with full 16B coalesced uint4 loads/stores,
// packed bf162/half2 conversions, and zero __syncthreads().
template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, uint32_t HIDDEN_SIZE, uint32_t THREADS_PER_ROW,
          uint32_t THREADS_PER_CTA, uint32_t BYTES_PER_LDG>
__global__ __launch_bounds__(THREADS_PER_CTA) void rmsnorm_fwd_v900_subwarp_kernel(
    ForwardKernelParams params) {
  enum { NUM_ELTS = BYTES_PER_LDG / sizeof(input_t) };
  enum { VEC_COLS = HIDDEN_SIZE / NUM_ELTS };
  enum { LDGS = VEC_COLS / THREADS_PER_ROW };
  enum { ROWS_PER_WARP = THREADS_PER_WARP / THREADS_PER_ROW };
  enum { WARPS_PER_CTA = THREADS_PER_CTA / THREADS_PER_WARP };
  enum { ROWS_PER_CTA = THREADS_PER_CTA / THREADS_PER_ROW };

  static_assert(THREADS_PER_ROW > 0 && (THREADS_PER_ROW & (THREADS_PER_ROW - 1)) == 0);
  static_assert(THREADS_PER_ROW <= THREADS_PER_WARP);
  static_assert(LDGS * THREADS_PER_ROW * NUM_ELTS == HIDDEN_SIZE);
  static_assert(THREADS_PER_CTA % THREADS_PER_WARP == 0);

  using Ivec = Vec<input_t, NUM_ELTS>;
  using Ovec = Vec<output_t, NUM_ELTS>;
  using Wvec = Vec<weight_t, NUM_ELTS>;

  const index_t tidx = threadIdx.x;
  const index_t warp = tidx / THREADS_PER_WARP;
  const index_t lane = tidx % THREADS_PER_WARP;
  const index_t row_in_warp = lane / THREADS_PER_ROW;
  const index_t col = lane % THREADS_PER_ROW;

  const index_t warp_row0 = blockIdx.x * ROWS_PER_CTA + warp * ROWS_PER_WARP;
  const index_t stride = params.ctas_per_col * ROWS_PER_CTA;

  const compute_t g_shift = params.zero_centered_gamma ? compute_t(1.f) : compute_t(0.f);
  compute_t g_f[LDGS][NUM_ELTS];
#pragma unroll
  for (int it = 0; it < LDGS; it++) {
    Wvec gv;
    gv.load_from(params.gamma, col + it * THREADS_PER_ROW);
    rmsnorm_detail::unpack_vec_to_compute(gv, g_f[it]);
#pragma unroll
    for (int jt = 0; jt < NUM_ELTS; jt++) {
      g_f[it][jt] += g_shift;
    }
  }

  constexpr compute_t rn = 1.f / compute_t(HIDDEN_SIZE);
  constexpr bool fp8_out =
      detail::is_same_v<output_t, fp8e4m3> || detail::is_same_v<output_t, fp8e5m2>;
  compute_t scale = compute_t(1.f);
  if constexpr (fp8_out) {
    if (params.scale != nullptr) {
      scale = *reinterpret_cast<compute_t *>(params.scale);
    }
  }
  compute_t amax = 0;
  const bool requires_amax = params.amax != nullptr;
  compute_t *rs_ptr = static_cast<compute_t *>(params.rs);

  for (index_t base = warp_row0; base < params.rows; base += stride) {
    const index_t row = base + row_in_warp;
    const bool row_valid = row < params.rows;

    Ivec xv[LDGS];
    compute_t sum_sq = 0.f;
    if (row_valid) {
      size_t idx = static_cast<size_t>(row) * VEC_COLS + col;
#pragma unroll
      for (int it = 0; it < LDGS; it++) {
        xv[it].load_from(params.x, idx);
        idx += THREADS_PER_ROW;
        compute_t xf[NUM_ELTS];
        rmsnorm_detail::unpack_vec_to_compute(xv[it], xf);
#pragma unroll
        for (int jt = 0; jt < NUM_ELTS; jt++) {
          sum_sq = fmaf(xf[jt], xf[jt], sum_sq);
        }
      }
    }

#pragma unroll
    for (int offset = THREADS_PER_ROW / 2; offset > 0; offset >>= 1) {
      sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset, THREADS_PER_ROW);
    }

    if (row_valid) {
      compute_t rs = rsqrtf(rn * sum_sq + params.epsilon);
      if (col == 0) {
        rs_ptr[row] = rs;
      }
      size_t idx = static_cast<size_t>(row) * VEC_COLS + col;
#pragma unroll
      for (int it = 0; it < LDGS; it++) {
        compute_t xf[NUM_ELTS], of[NUM_ELTS];
        rmsnorm_detail::unpack_vec_to_compute(xv[it], xf);
        Ovec zv;
        if (!requires_amax && !fp8_out) {
#pragma unroll
          for (int jt = 0; jt < NUM_ELTS; jt++) {
            of[jt] = (rs * xf[jt]) * g_f[it][jt];
          }
          rmsnorm_detail::pack_compute_to_vec(of, zv);
        } else {
#pragma unroll
          for (int jt = 0; jt < NUM_ELTS; jt++) {
            compute_t temp_output = (rs * xf[jt]) * g_f[it][jt];
            if (requires_amax) {
              __builtin_assume(amax >= 0);
              if constexpr (fp8_out) {
                amax = fmaxf(amax, fabsf(temp_output));
              } else {
                output_t out_t_val = output_t(temp_output);
                amax = fmaxf(amax, fabsf(compute_t(out_t_val)));
              }
            }
            if constexpr (fp8_out) {
              temp_output = temp_output * scale;
            }
            of[jt] = temp_output;
          }
          rmsnorm_detail::pack_compute_to_vec(of, zv);
        }
        zv.store_to(params.z, idx);
        idx += THREADS_PER_ROW;
      }
    }
  }

  if (requires_amax) {
    amax = reduce_max<WARPS_PER_CTA>(amax, warp);
    if (tidx == 0) {
      static_assert(transformer_engine::detail::is_same<compute_t, float>::value);
      atomicMaxFloat(reinterpret_cast<compute_t *>(params.amax), amax);
    }
  }
  if constexpr (fp8_out) {
    if (blockIdx.x == 0 && tidx == 0 && params.scale_inv != nullptr) {
      reciprocal<compute_t>(reinterpret_cast<compute_t *>(params.scale_inv), scale);
    }
  }
}

}  // namespace normalization
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_RMSNORM_RMSNORM_FWD_KERNELS_CUH_

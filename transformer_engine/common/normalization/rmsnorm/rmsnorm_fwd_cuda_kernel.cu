/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../common.h"
#include "../kernel_traits.h"
#include "../rtc_dispatch.h"
#include "rmsnorm_fwd_kernels.cuh"

using namespace transformer_engine::normalization;

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int CTAS_PER_ROW, int WARPS_M, int WARPS_N,
          int BYTES_PER_LDG>
void launch_rmsnorm_fwd_tuned_(LaunchParams<ForwardKernelParams> &launch_params,
                               const bool configure_params) {  // NOLINT(*)
  using Kernel_traits = Kernel_traits<weight_t, input_t, output_t, compute_t, index_t, HIDDEN_SIZE,
                                      CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG>;
  auto kernel = &rmsnorm_fwd_tuned_kernel<Kernel_traits>;
  if constexpr (WARPS_M > 1 && WARPS_N > 1) {
    if (launch_params.params.rows % WARPS_M != 0) {
      kernel = &rmsnorm_fwd_tuned_kernel<Kernel_traits, true>;
    }
  }

  if (configure_params) {
    int ctas_per_sm;
    NVTE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &ctas_per_sm, kernel, Kernel_traits::THREADS_PER_CTA, Kernel_traits::SMEM_BYTES_FWD));
    launch_params.params.ctas_per_row = CTAS_PER_ROW;
    launch_params.params.ctas_per_col =
        launch_params.multiprocessorCount * ctas_per_sm / launch_params.params.ctas_per_row;
    if (Kernel_traits::CTAS_PER_ROW > 1) {
      launch_params.barrier_bytes = 2 * launch_params.params.ctas_per_col * sizeof(index_t);
      launch_params.workspace_bytes = launch_params.params.ctas_per_col * Kernel_traits::WARPS_M *
                                      Kernel_traits::CTAS_PER_ROW *
                                      sizeof(typename Kernel_traits::Stats::stats_t) * 2;
    }
    return;
  }

  if (Kernel_traits::SMEM_BYTES_FWD >= 48 * 1024) {
    NVTE_CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         Kernel_traits::SMEM_BYTES_FWD));
  }
  auto stream = launch_params.stream;
  auto ctas_per_col = launch_params.params.ctas_per_col;
  auto ctas_per_row = launch_params.params.ctas_per_row;

  if (ctas_per_row == 1) {
    kernel<<<ctas_per_col, Kernel_traits::THREADS_PER_CTA, Kernel_traits::SMEM_BYTES_FWD, stream>>>(
        launch_params.params);
    NVTE_CHECK_CUDA(cudaGetLastError());
  } else {
    dim3 grid(ctas_per_row * ctas_per_col);
    dim3 block(Kernel_traits::THREADS_PER_CTA);
    void *params_ = reinterpret_cast<void *>(&launch_params.params);
    NVTE_CHECK_CUDA(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(kernel), grid, block,
                                                reinterpret_cast<void **>(&params_),
                                                Kernel_traits::SMEM_BYTES_FWD, stream));
  }
}

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int CTAS_PER_ROW, int WARPS_M, int WARPS_N,
          int BYTES_PER_LDG, int STAGES, bool GAMMA_SMEM>
void launch_rmsnorm_fwd_pipe_(LaunchParams<ForwardKernelParams> &launch_params,
                              const bool configure_params) {  // NOLINT(*)
  static_assert(CTAS_PER_ROW == 1, "rmsnorm_fwd_pipe_kernel is single-CTA per row group");
  using Kernel_traits = Kernel_traits<weight_t, input_t, output_t, compute_t, index_t, HIDDEN_SIZE,
                                      CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG>;
  // 与RTC路径采用同一分派，保留相同计算公式。
  constexpr bool fp16_h4096 = HIDDEN_SIZE == 4096 &&
      transformer_engine::detail::is_same<input_t, __half>::value;
  if constexpr (fp16_h4096 && STAGES == 1 && GAMMA_SMEM) {
    if (launch_params.params.rows <= 1024) {
      launch_rmsnorm_fwd_pipe_<weight_t, input_t, output_t, compute_t, index_t,
                              HIDDEN_SIZE, CTAS_PER_ROW, WARPS_M, WARPS_N,
                              BYTES_PER_LDG, 3, false>(launch_params, configure_params);
      return;
    }
  }
  if (!fp16_h4096 && launch_params.params.rows <= 128) {
    launch_rmsnorm_fwd_tuned_<weight_t, input_t, output_t, compute_t, index_t,
                             HIDDEN_SIZE, CTAS_PER_ROW, WARPS_M, WARPS_N,
                             BYTES_PER_LDG>(launch_params, configure_params);
    return;
  }
  using Smem = FwdPipeSmem<Kernel_traits, STAGES, GAMMA_SMEM>;
  auto kernel = &rmsnorm_fwd_pipe_kernel<Kernel_traits, STAGES, GAMMA_SMEM>;

  if (configure_params) {
    int ctas_per_sm;
    NVTE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &ctas_per_sm, kernel, Kernel_traits::THREADS_PER_CTA, Smem::BYTES));
    launch_params.params.ctas_per_row = CTAS_PER_ROW;
    launch_params.params.ctas_per_col =
        launch_params.multiprocessorCount * ctas_per_sm / CTAS_PER_ROW;
    return;
  }

  if (Smem::BYTES >= 48 * 1024) {
    NVTE_CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         Smem::BYTES));
  }
  kernel<<<launch_params.params.ctas_per_col, Kernel_traits::THREADS_PER_CTA, Smem::BYTES,
           launch_params.stream>>>(launch_params.params);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int WARPS_M, int WARPS_N, int BYTES_PER_LDG>
void launch_rmsnorm_fwd_general_(LaunchParams<ForwardKernelParams> &launch_params,
                                 const bool configure_params) {  // NOLINT(*)
  using Kernel_traits = Kernel_traits<weight_t, input_t, output_t, compute_t, index_t, HIDDEN_SIZE,
                                      1, WARPS_M, WARPS_N, BYTES_PER_LDG>;
  auto kernel = &rmsnorm_fwd_general_kernel<Kernel_traits>;
  auto ceil_div = [](int x, int y) -> int { return (x + y - 1) / y; };

  // Configure kernel params
  const int rows = launch_params.params.rows;
  const int cols = launch_params.params.cols;
  int ctas_per_col = launch_params.params.ctas_per_col;
  int ctas_per_row = launch_params.params.ctas_per_row;
  if (configure_params) {
    int ctas_per_sm;
    NVTE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &ctas_per_sm, kernel, Kernel_traits::THREADS_PER_CTA, 0));
    const int max_ctas = launch_params.multiprocessorCount * ctas_per_sm;
    ctas_per_row = ceil_div(cols, HIDDEN_SIZE);
    ctas_per_col = std::min(ceil_div(rows, WARPS_M), max_ctas / ctas_per_row);
    launch_params.params.ctas_per_row = ctas_per_row;
    launch_params.params.ctas_per_col = ctas_per_col;
    if (launch_params.params.ctas_per_row > 1) {
      launch_params.barrier_bytes = 2 * ctas_per_col * sizeof(index_t);
      launch_params.workspace_bytes =
          (ctas_per_col * WARPS_M * ctas_per_row * sizeof(compute_t) * 2);
    }
    return;
  }

  // Launch kernel
  auto stream = launch_params.stream;
  dim3 grid(ctas_per_row * ctas_per_col);
  dim3 block(Kernel_traits::THREADS_PER_CTA);
  if (ctas_per_row == 1) {
    kernel<<<grid, block, 0, stream>>>(launch_params.params);
    NVTE_CHECK_CUDA(cudaGetLastError());
  } else {
    void *params_ = reinterpret_cast<void *>(&launch_params.params);
    NVTE_CHECK_CUDA(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(kernel), grid, block,
                                                reinterpret_cast<void **>(&params_), 0, stream));
  }
}

#define REGISTER_NORM_LAUNCHER_RMSN_FWD_tuned(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE,                                                   \
                                              CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG,                                             \
                                              STATIC_FALLBACK)                                                                           \
  [[maybe_unused]] static const int                                                                                                      \
      _rmsn_fwd_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##CTAS_PER_ROW##_##WARPS_M##_##WARPS_N##_##BYTES_PER_LDG = \
          ([] {                                                                                                                          \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_fwd_tuned(                                                   \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,                                         \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, CTAS_PER_ROW, WARPS_M, WARPS_N,                                                  \
                BYTES_PER_LDG, STATIC_FALLBACK);                                                                                         \
            return 0;                                                                                                                    \
          })()
#define REGISTER_NORM_LAUNCHER_RMSN_FWD_general(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, WARPS_M,                         \
                                                WARPS_N, BYTES_PER_LDG, STATIC_FALLBACK)                                  \
  [[maybe_unused]] static const int                                                                                       \
      _rmsn_fwd_general_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##WARPS_M##_##WARPS_N##_##BYTES_PER_LDG = \
          ([] {                                                                                                           \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_fwd_general(                                  \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,                          \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, WARPS_M, WARPS_N, BYTES_PER_LDG,                                  \
                STATIC_FALLBACK);                                                                                         \
            return 0;                                                                                                     \
          })()

#define REGISTER_NORM_LAUNCHER_RMSN_FWD_pipe(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, CTAS_PER_ROW, \
                                             WARPS_M, WARPS_N, BYTES_PER_LDG, STAGES, GAMMA_SMEM,  \
                                             STATIC_FALLBACK)                                     \
  [[maybe_unused]] static const int _rmsn_fwd_pipe_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##CTAS_PER_ROW##_##WARPS_M##_##WARPS_N##_##BYTES_PER_LDG##_##STAGES##_##GAMMA_SMEM = \
      ([] {                                                                                           \
        ::transformer_engine::normalization::rtc_norm::register_rmsnorm_fwd_pipe(                     \
            TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,          \
            TypeToDType<CTYPE>::value, HIDDEN_SIZE, CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG,    \
            STAGES, GAMMA_SMEM, STATIC_FALLBACK);                                                     \
        return 0;                                                                                     \
      })()

#if NVTE_BUILD_LEGACY_STATIC_NORM
#define REGISTER_NORM_LAUNCHER(NORM_TYPE, NORM_STAGE, LAUNCH_TYPE, HIDDEN_SIZE, WTYPE, ITYPE,                   \
                               OTYPE, CTYPE, ...)                                                               \
  namespace {                                                                                                   \
  void                                                                                                          \
      norm_##NORM_TYPE##_##NORM_STAGE##_##LAUNCH_TYPE##_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE(  \
          LaunchParams<NORM_STAGE##KernelParams> &launch_params, const bool configure_params) {                 \
    launch_rmsnorm_fwd_##LAUNCH_TYPE##_<WTYPE, ITYPE, OTYPE, CTYPE, uint32_t, HIDDEN_SIZE,                      \
                                        __VA_ARGS__>(launch_params, configure_params);                          \
  }                                                                                                             \
  REGISTER_NORM_LAUNCHER_RMSN_FWD_##LAUNCH_TYPE(                                                                \
      HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, __VA_ARGS__,                                                     \
      norm_##NORM_TYPE##_##NORM_STAGE##_##LAUNCH_TYPE##_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE); \
  }  // namespace
#else
#define REGISTER_NORM_LAUNCHER(NORM_TYPE, NORM_STAGE, LAUNCH_TYPE, HIDDEN_SIZE, WTYPE, ITYPE, \
                               OTYPE, CTYPE, ...)                                             \
  REGISTER_NORM_LAUNCHER_RMSN_FWD_##LAUNCH_TYPE(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE,      \
                                                __VA_ARGS__, nullptr)
#endif  // NVTE_BUILD_LEGACY_STATIC_NORM

// Create rmsnorm tuned launch function and register. Macro signature:
//  HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG
// The `pipe` rows below use rmsnorm_fwd_pipe_kernel and append
//  STAGES, GAMMA_SMEM
// (cp.async row prefetch depth, gamma staged in smem instead of registers).
// They are only used for non-fp8 outputs; fp8 entries stay on the tuned kernel.

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 512, bf16, bf16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 512, fp16, fp16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 512, fp32, fp32, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 512, fp32, fp32, fp32, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 512, fp16, fp16, fp16, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 512, bf16, bf16, bf16, fp32, 1, 4, 1, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 768, bf16, bf16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 768, fp16, fp16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 768, fp32, fp32, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 768, fp32, fp32, fp32, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 768, fp16, fp16, fp16, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 768, bf16, bf16, bf16, fp32, 1, 4, 1, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 1024, bf16, bf16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 1024, fp16, fp16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 1024, fp32, fp32, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 1024, fp32, fp32, fp32, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 1024, fp16, fp16, fp16, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 1024, bf16, bf16, bf16, fp32, 1, 4, 1, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2048, bf16, bf16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2048, fp16, fp16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2048, fp32, fp32, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2048, fp32, fp32, fp32, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2048, fp16, fp16, fp16, fp32, 1, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2048, bf16, bf16, bf16, fp32, 1, 4, 1, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2560, bf16, bf16, fp8e4m3, fp32, 1, 1, 2, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2560, fp16, fp16, fp8e4m3, fp32, 1, 1, 2, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2560, fp32, fp32, fp8e4m3, fp32, 1, 1, 2, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2560, fp32, fp32, fp32, fp32, 1, 1, 2, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2560, fp16, fp16, fp16, fp32, 1, 1, 2, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 2560, bf16, bf16, bf16, fp32, 1, 1, 2, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 3072, bf16, bf16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 3072, fp16, fp16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 3072, fp32, fp32, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 3072, fp32, fp32, fp32, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 3072, fp16, fp16, fp16, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 3072, bf16, bf16, bf16, fp32, 1, 1, 4, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 4096, bf16, bf16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 4096, fp16, fp16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 4096, fp32, fp32, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 4096, fp32, fp32, fp32, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, pipe, 4096, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 1, 1);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, pipe, 4096, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 1, 1);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 5120, bf16, bf16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 5120, fp16, fp16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 5120, fp32, fp32, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 5120, fp32, fp32, fp32, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 5120, fp16, fp16, fp16, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 5120, bf16, bf16, bf16, fp32, 1, 1, 4, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 6144, bf16, bf16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 6144, fp16, fp16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 6144, fp32, fp32, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 6144, fp32, fp32, fp32, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 6144, fp16, fp16, fp16, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 6144, bf16, bf16, bf16, fp32, 1, 1, 4, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 8192, bf16, bf16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 8192, fp16, fp16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 8192, fp32, fp32, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, tuned, 8192, fp32, fp32, fp32, fp32, 1, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, pipe, 8192, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 1, 1);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, pipe, 8192, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 1, 1);

// Create rmsnorm general launch function and register. Macro signature:
//  HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, WARPS_M, WARPS_N, BYTES_PER_LDG

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 128, bf16, bf16, fp8e4m3, fp32, 4, 1, 8);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 512, bf16, bf16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 1024, bf16, bf16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2048, bf16, bf16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2560, bf16, bf16, fp8e4m3, fp32, 1, 2, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 3072, bf16, bf16, fp8e4m3, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 5120, bf16, bf16, fp8e4m3, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 6144, bf16, bf16, fp8e4m3, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 8192, bf16, bf16, fp8e4m3, fp32, 1, 4, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 128, fp16, fp16, fp8e4m3, fp32, 4, 1, 8);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 512, fp16, fp16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 1024, fp16, fp16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2048, fp16, fp16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2560, fp16, fp16, fp8e4m3, fp32, 1, 2, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 3072, fp16, fp16, fp8e4m3, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 5120, fp16, fp16, fp8e4m3, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 6144, fp16, fp16, fp8e4m3, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 8192, fp16, fp16, fp8e4m3, fp32, 1, 4, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 128, fp32, fp32, fp8e4m3, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 512, fp32, fp32, fp8e4m3, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 1024, fp32, fp32, fp8e4m3, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2048, fp32, fp32, fp8e4m3, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2560, fp32, fp32, fp8e4m3, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 3072, fp32, fp32, fp8e4m3, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 5120, fp32, fp32, fp8e4m3, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 6144, fp32, fp32, fp8e4m3, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 8192, fp32, fp32, fp8e4m3, fp32, 1, 4, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 128, fp32, fp32, fp32, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 128, fp16, fp16, fp16, fp32, 4, 1, 8);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 128, fp32, fp32, fp16, fp32, 4, 1, 8);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 128, bf16, bf16, bf16, fp32, 4, 1, 8);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 128, fp32, fp32, bf16, fp32, 4, 1, 8);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 512, fp32, fp32, fp32, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 512, fp16, fp16, fp16, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 512, fp32, fp32, fp16, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 512, bf16, bf16, bf16, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 512, fp32, fp32, bf16, fp32, 4, 1, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 1024, fp32, fp32, fp32, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 1024, fp16, fp16, fp16, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 1024, fp32, fp32, fp16, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 1024, bf16, bf16, bf16, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 1024, fp32, fp32, bf16, fp32, 4, 1, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2048, fp32, fp32, fp32, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2048, fp16, fp16, fp16, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2048, fp32, fp32, fp16, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2048, bf16, bf16, bf16, fp32, 4, 1, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2048, fp32, fp32, bf16, fp32, 4, 1, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2560, fp32, fp32, fp32, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2560, fp16, fp16, fp16, fp32, 1, 2, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2560, fp32, fp32, fp16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2560, bf16, bf16, bf16, fp32, 1, 2, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 2560, fp32, fp32, bf16, fp32, 1, 4, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 3072, fp32, fp32, fp32, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 3072, fp16, fp16, fp16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 3072, fp32, fp32, fp16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 3072, bf16, bf16, bf16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 3072, fp32, fp32, bf16, fp32, 1, 4, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 5120, fp32, fp32, fp32, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 5120, fp16, fp16, fp16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 5120, fp32, fp32, fp16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 5120, bf16, bf16, bf16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 5120, fp32, fp32, bf16, fp32, 1, 4, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 6144, fp32, fp32, fp32, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 6144, fp16, fp16, fp16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 6144, fp32, fp32, fp16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 6144, bf16, bf16, bf16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 6144, fp32, fp32, bf16, fp32, 1, 4, 16);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 8192, fp32, fp32, fp32, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 8192, fp16, fp16, fp16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 8192, fp32, fp32, fp16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 8192, bf16, bf16, bf16, fp32, 1, 4, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, general, 8192, fp32, fp32, bf16, fp32, 1, 4, 16);

// ---------------------------------------------------------------------------
// V900-specific RMSNorm forward launchers & registrations.
// Active only when cuda::sm_arch() == 90 && is_ppu_device().
// ---------------------------------------------------------------------------
template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int CTAS_PER_ROW, int WARPS_M, int WARPS_N,
          int BYTES_PER_LDG, bool GAMMA_SMEM>
void launch_rmsnorm_fwd_v900_tuned_(LaunchParams<ForwardKernelParams> &launch_params,
                                    const bool configure_params) {  // NOLINT(*)
  using Kernel_traits = Kernel_traits<weight_t, input_t, output_t, compute_t, index_t, HIDDEN_SIZE,
                                      CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG>;
  using SumReducer = transformer_engine::Reducer<compute_t, CTAS_PER_ROW, WARPS_M, WARPS_N>;
  auto kernel = &rmsnorm_fwd_v900_tuned_kernel<Kernel_traits, false, GAMMA_SMEM>;
  if constexpr (WARPS_M > 1 && WARPS_N > 1) {
    if (launch_params.params.rows % WARPS_M != 0) {
      kernel = &rmsnorm_fwd_v900_tuned_kernel<Kernel_traits, true, GAMMA_SMEM>;
    }
  }
  constexpr size_t smem_bytes = SumReducer::SMEM_BYTES;
  if (configure_params) {
    int ctas_per_sm = 0;
    NVTE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &ctas_per_sm, kernel, Kernel_traits::THREADS_PER_CTA, smem_bytes));
    launch_params.params.ctas_per_row = CTAS_PER_ROW;
    launch_params.params.ctas_per_col =
        launch_params.multiprocessorCount * ctas_per_sm / launch_params.params.ctas_per_row;
    if (Kernel_traits::CTAS_PER_ROW > 1) {
      launch_params.barrier_bytes = 2 * launch_params.params.ctas_per_col * sizeof(index_t);
      launch_params.workspace_bytes = static_cast<size_t>(launch_params.params.ctas_per_col) *
                                      Kernel_traits::WARPS_M * Kernel_traits::CTAS_PER_ROW *
                                      sizeof(compute_t) * 2;
    }
    return;
  }
  if (smem_bytes >= 48 * 1024) {
    NVTE_CHECK_CUDA(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  }
  auto stream = launch_params.stream;
  auto ctas_per_col = launch_params.params.ctas_per_col;
  auto ctas_per_row = launch_params.params.ctas_per_row;
  if (ctas_per_row == 1) {
    kernel<<<ctas_per_col, Kernel_traits::THREADS_PER_CTA, smem_bytes, stream>>>(
        launch_params.params);
    NVTE_CHECK_CUDA(cudaGetLastError());
  } else {
    dim3 grid(ctas_per_row * ctas_per_col);
    dim3 block(Kernel_traits::THREADS_PER_CTA);
    void *params_ = reinterpret_cast<void *>(&launch_params.params);
    NVTE_CHECK_CUDA(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(kernel), grid, block,
                                                reinterpret_cast<void **>(&params_), smem_bytes,
                                                stream));
  }
}

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int THREADS_PER_ROW, int THREADS_PER_CTA,
          int BYTES_PER_LDG>
void launch_rmsnorm_fwd_v900_subwarp_(LaunchParams<ForwardKernelParams> &launch_params,
                                      const bool configure_params) {  // NOLINT(*)
  auto ceil_div = [](int x, int y) -> int { return (x + y - 1) / y; };
  auto kernel = &rmsnorm_fwd_v900_subwarp_kernel<weight_t, input_t, output_t, compute_t, index_t,
                                                 HIDDEN_SIZE, THREADS_PER_ROW, THREADS_PER_CTA,
                                                 BYTES_PER_LDG>;
  constexpr int rows_per_cta = THREADS_PER_CTA / THREADS_PER_ROW;
  if (configure_params) {
    int ctas_per_sm = 0;
    NVTE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_per_sm, kernel,
                                                                  THREADS_PER_CTA, 0));
    launch_params.params.ctas_per_row = 1;
    launch_params.params.ctas_per_col =
        std::min(ceil_div(launch_params.params.rows, rows_per_cta),
                 launch_params.multiprocessorCount * ctas_per_sm);
    return;
  }
  if (launch_params.params.ctas_per_col == 0) {
    return;
  }
  kernel<<<launch_params.params.ctas_per_col, THREADS_PER_CTA, 0, launch_params.stream>>>(
      launch_params.params);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

#define REGISTER_NORM_LAUNCHER_RMSN_FWD_v900_tuned(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE,       \
                                                   CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG, \
                                                   GAMMA_SMEM, STATIC_FALLBACK)                   \
  [[maybe_unused]] static const int                                                               \
      _rmsn_fwd_v900_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##CTAS_PER_ROW##_##WARPS_M##_##WARPS_N##_##BYTES_PER_LDG##_##GAMMA_SMEM = \
          ([] {                                                                                   \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_fwd_v900_tuned(       \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,  \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, CTAS_PER_ROW, WARPS_M, WARPS_N,           \
                BYTES_PER_LDG, GAMMA_SMEM, STATIC_FALLBACK);                                      \
            return 0;                                                                             \
          })()

#define REGISTER_NORM_LAUNCHER_RMSN_FWD_v900_subwarp(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE,    \
                                                     TPR, TPC, BYTES_PER_LDG, STATIC_FALLBACK)   \
  [[maybe_unused]] static const int                                                              \
      _rmsn_fwd_v900_subwarp_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##TPR##_##TPC##_##BYTES_PER_LDG = \
          ([] {                                                                                  \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_fwd_v900_subwarp(    \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value, \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, TPR, TPC, BYTES_PER_LDG,                 \
                STATIC_FALLBACK);                                                                \
            return 0;                                                                            \
          })()

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_subwarp, 128, bf16, bf16, fp8e4m3, fp32, 16, 512, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_subwarp, 128, fp16, fp16, fp8e4m3, fp32, 16, 512, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_subwarp, 128, fp16, fp16, fp16, fp32, 16, 512, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_subwarp, 128, bf16, bf16, bf16, fp32, 16, 512, 16);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 128, fp32, fp32, fp8e4m3, fp32, 1, 4, 1, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 128, fp32, fp32, fp32, fp32, 1, 4, 1, 16,
                       false);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 512, bf16, bf16, fp8e4m3, fp32, 1, 4, 1, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 512, fp16, fp16, fp8e4m3, fp32, 1, 4, 1, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 512, fp32, fp32, fp8e4m3, fp32, 1, 4, 1, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 512, fp32, fp32, fp32, fp32, 1, 4, 1, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 512, fp16, fp16, fp16, fp32, 1, 4, 1, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 512, bf16, bf16, bf16, fp32, 1, 4, 1, 16,
                       false);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 1536, bf16, bf16, fp8e4m3, fp32, 1, 4, 1, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 1536, fp16, fp16, fp8e4m3, fp32, 1, 4, 1, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 1536, fp16, fp16, fp16, fp32, 1, 4, 1, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 1536, bf16, bf16, bf16, fp32, 1, 4, 1, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 1536, fp32, fp32, fp8e4m3, fp32, 1, 1, 6, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 1536, fp32, fp32, fp32, fp32, 1, 1, 6, 16,
                       false);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 3584, bf16, bf16, fp8e4m3, fp32, 1, 2, 2, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 3584, fp16, fp16, fp8e4m3, fp32, 1, 2, 2, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 3584, fp16, fp16, fp16, fp32, 1, 2, 2, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 3584, bf16, bf16, bf16, fp32, 1, 2, 2, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 3584, fp32, fp32, fp8e4m3, fp32, 1, 1, 14, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 3584, fp32, fp32, fp32, fp32, 1, 1, 14, 16,
                       false);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 4096, bf16, bf16, fp8e4m3, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 4096, fp16, fp16, fp8e4m3, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 4096, fp32, fp32, fp8e4m3, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 4096, fp32, fp32, fp32, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 4096, fp16, fp16, fp16, fp32, 1, 1, 4, 16,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 4096, bf16, bf16, bf16, fp32, 1, 1, 4, 16,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 7168, bf16, bf16, fp8e4m3, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 7168, fp16, fp16, fp8e4m3, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 7168, fp16, fp16, fp16, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 7168, bf16, bf16, bf16, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 7168, fp32, fp32, fp8e4m3, fp32, 1, 1, 14, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 7168, fp32, fp32, fp32, fp32, 1, 1, 14, 16,
                       false);

REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 8192, bf16, bf16, fp8e4m3, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 8192, fp16, fp16, fp8e4m3, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 8192, fp32, fp32, fp8e4m3, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 8192, fp32, fp32, fp32, fp32, 1, 1, 4, 16,
                       false);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 8192, fp16, fp16, fp16, fp32, 1, 1, 4, 16,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, Forward, v900_tuned, 8192, bf16, bf16, bf16, fp32, 1, 1, 4, 16,
                       true);

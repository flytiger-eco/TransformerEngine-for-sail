/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../common.h"
#include "../kernel_traits.h"
#include "../rtc_dispatch.h"
#include "rmsnorm_bwd_kernels.cuh"

using namespace transformer_engine::normalization;

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int CTAS_PER_ROW, int WARPS_M, int WARPS_N,
          int BYTES_PER_LDG_MAIN, int BYTES_PER_LDG_FINAL, bool FUSED_ADD = false>
void launch_rmsnorm_bwd_tuned_(LaunchParams<BackwardKernelParams> &launch_params,
                               const bool configure_params) {  // NOLINT(*)
  using Kernel_traits = Kernel_traits<weight_t, input_t, output_t, compute_t, index_t, HIDDEN_SIZE,
                                      CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG_MAIN>;
  auto kernel = &rmsnorm_bwd_tuned_kernel<Kernel_traits, FUSED_ADD>;
  if constexpr (WARPS_M > 1 && WARPS_N > 1) {
    if (launch_params.params.rows % WARPS_M != 0) {
      kernel = &rmsnorm_bwd_tuned_kernel<Kernel_traits, FUSED_ADD, true>;
    }
  }

  if (configure_params) {
    int ctas_per_sm = 0;
    NVTE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &ctas_per_sm, kernel, Kernel_traits::THREADS_PER_CTA, Kernel_traits::SMEM_BYTES));
    launch_params.params.ctas_per_row = CTAS_PER_ROW;
    launch_params.params.ctas_per_col =
        launch_params.multiprocessorCount * ctas_per_sm / launch_params.params.ctas_per_row;
    if (Kernel_traits::CTAS_PER_ROW > 1) {
      launch_params.barrier_bytes = 2 * launch_params.params.ctas_per_col * sizeof(index_t);
      launch_params.workspace_bytes = launch_params.params.ctas_per_col * Kernel_traits::WARPS_M *
                                      Kernel_traits::CTAS_PER_ROW *
                                      sizeof(typename Kernel_traits::reduce_t) * 2;
    }
    launch_params.dgamma_part_bytes =
        launch_params.params.ctas_per_col * launch_params.params.cols * sizeof(compute_t);
    return;
  }

  if (Kernel_traits::SMEM_BYTES >= 48 * 1024) {
    NVTE_CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         Kernel_traits::SMEM_BYTES));
  }
  auto stream = launch_params.stream;
  auto ctas_per_col = launch_params.params.ctas_per_col;
  auto ctas_per_row = launch_params.params.ctas_per_row;

  if (ctas_per_row == 1) {
    kernel<<<ctas_per_col, Kernel_traits::THREADS_PER_CTA, Kernel_traits::SMEM_BYTES, stream>>>(
        launch_params.params);
    NVTE_CHECK_CUDA(cudaGetLastError());
  } else {
    dim3 grid(ctas_per_row * ctas_per_col);
    dim3 block(Kernel_traits::THREADS_PER_CTA);
    void *params_ = reinterpret_cast<void *>(&launch_params.params);
    NVTE_CHECK_CUDA(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(kernel), grid, block,
                                                reinterpret_cast<void **>(&params_),
                                                Kernel_traits::SMEM_BYTES, stream));
  }

  using Kernel_traits_f =
      Kernel_traits_finalize<HIDDEN_SIZE, weight_t, input_t, output_t, compute_t, index_t,
                             32 * 32,  // THREADS_PER_CTA
                             BYTES_PER_LDG_FINAL>;

  auto kernel_f = &rmsnorm_bwd_finalize_tuned_kernel<Kernel_traits_f>;
  kernel_f<<<Kernel_traits_f::CTAS, Kernel_traits_f::THREADS_PER_CTA, 0, stream>>>(
      launch_params.params);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int WARPS_M, int WARPS_N, int BYTES_PER_LDG_MAIN,
          int BYTES_PER_LDG_FINAL, bool FUSED_ADD = false>
void launch_rmsnorm_bwd_general_(LaunchParams<BackwardKernelParams> &launch_params,
                                 const bool configure_params) {  // NOLINT(*)
  auto ceil_div = [](int x, int y) -> int { return (x + y - 1) / y; };

  // Instantiate kernel
  using Kernel_traits = Kernel_traits<weight_t, input_t, output_t, compute_t, index_t, HIDDEN_SIZE,
                                      1, WARPS_M, WARPS_N, BYTES_PER_LDG_MAIN>;
  auto kernel = &rmsnorm_bwd_general_kernel<Kernel_traits, FUSED_ADD>;

  // Configure kernel params
  const int rows = launch_params.params.rows;
  const int cols = launch_params.params.cols;
  int ctas_per_col = launch_params.params.ctas_per_col;
  int ctas_per_row = launch_params.params.ctas_per_row;
  if (configure_params) {
    int ctas_per_sm = 0;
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
          (ctas_per_col * WARPS_M * ctas_per_row * sizeof(typename Kernel_traits::reduce_t) * 2);
    }
    launch_params.dgamma_part_bytes =
        launch_params.params.ctas_per_col * launch_params.params.cols * sizeof(compute_t);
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

  // Launch finalization kernel
  constexpr uint32_t WARPS_M_FINAL = 4;
  constexpr uint32_t WARPS_N_FINAL = 1;
  constexpr uint32_t ELTS_N_PER_CTA_FINAL =
      (Kernel_traits::THREADS_PER_WARP * WARPS_N_FINAL * BYTES_PER_LDG_FINAL / sizeof(compute_t));
  auto kernel_final =
      &rmsnorm_bwd_finalize_general_kernel<weight_t, compute_t, WARPS_M_FINAL, WARPS_N_FINAL,
                                           BYTES_PER_LDG_FINAL, Kernel_traits::THREADS_PER_WARP>;
  dim3 block_final(Kernel_traits::THREADS_PER_WARP * WARPS_N_FINAL, WARPS_M_FINAL);
  dim3 grid_final(ceil_div(cols, ELTS_N_PER_CTA_FINAL), 1);
  kernel_final<<<grid_final, block_final, 0, stream>>>(launch_params.params);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

// Two-level dispatch: stage (Backward / BackwardAdd) and launch type
// (tuned / general). The optional static fallback is selected only when
// NVTE_DISABLE_NVRTC=1.
#define REGISTER_NORM_LAUNCHER_RMSN_BWD_tuned_Backward(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE,                                                 \
                                                       CTAS_PER_ROW, WARPS_M, WARPS_N, BL_MAIN,                                                 \
                                                       BL_FINAL, STATIC_FALLBACK)                                                               \
  [[maybe_unused]] static const int                                                                                                             \
      _rmsn_bwd_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##CTAS_PER_ROW##_##WARPS_M##_##WARPS_N##_##BL_MAIN##_##BL_FINAL = \
          ([] {                                                                                                                                 \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_bwd_tuned(                                                          \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,                                                \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, CTAS_PER_ROW, WARPS_M, WARPS_N, BL_MAIN,                                                \
                BL_FINAL, false, STATIC_FALLBACK);                                                                                              \
            return 0;                                                                                                                           \
          })()
#define REGISTER_NORM_LAUNCHER_RMSN_BWD_tuned_BackwardAdd(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE,                                                  \
                                                          CTAS_PER_ROW, WARPS_M, WARPS_N, BL_MAIN,                                                  \
                                                          BL_FINAL, ADD_FLAG, STATIC_FALLBACK)                                                      \
  static_assert(ADD_FLAG, "RMSNorm BackwardAdd registrations require ADD_FLAG=true");                                                               \
  [[maybe_unused]] static const int                                                                                                                 \
      _rmsn_bwd_tuned_add_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##CTAS_PER_ROW##_##WARPS_M##_##WARPS_N##_##BL_MAIN##_##BL_FINAL = \
          ([] {                                                                                                                                     \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_bwd_tuned(                                                              \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,                                                    \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, CTAS_PER_ROW, WARPS_M, WARPS_N, BL_MAIN,                                                    \
                BL_FINAL, ADD_FLAG, STATIC_FALLBACK);                                                                                               \
            return 0;                                                                                                                               \
          })()
#define REGISTER_NORM_LAUNCHER_RMSN_BWD_general_Backward(                                                                        \
    HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, WARPS_M, WARPS_N, BL_MAIN, BL_FINAL, STATIC_FALLBACK)                               \
  [[maybe_unused]] static const int                                                                                              \
      _rmsn_bwd_general_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##WARPS_M##_##WARPS_N##_##BL_MAIN##_##BL_FINAL = \
          ([] {                                                                                                                  \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_bwd_general(                                         \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,                                 \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, WARPS_M, WARPS_N, BL_MAIN, BL_FINAL,                                     \
                false, STATIC_FALLBACK);                                                                                         \
            return 0;                                                                                                            \
          })()
#define REGISTER_NORM_LAUNCHER_RMSN_BWD_general_BackwardAdd(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE,                                        \
                                                            CTYPE, WARPS_M, WARPS_N, BL_MAIN,                                        \
                                                            BL_FINAL, ADD_FLAG, STATIC_FALLBACK)                                     \
  static_assert(ADD_FLAG, "RMSNorm BackwardAdd registrations require ADD_FLAG=true");                                                \
  [[maybe_unused]] static const int                                                                                                  \
      _rmsn_bwd_general_add_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##WARPS_M##_##WARPS_N##_##BL_MAIN##_##BL_FINAL = \
          ([] {                                                                                                                      \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_bwd_general(                                             \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,                                     \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, WARPS_M, WARPS_N, BL_MAIN, BL_FINAL,                                         \
                ADD_FLAG, STATIC_FALLBACK);                                                                                          \
            return 0;                                                                                                                \
          })()

#if NVTE_BUILD_LEGACY_STATIC_NORM
#define REGISTER_NORM_LAUNCHER(NORM_TYPE, NORM_STAGE, LAUNCH_TYPE, HIDDEN_SIZE, WTYPE, ITYPE,                   \
                               OTYPE, CTYPE, ...)                                                               \
  namespace {                                                                                                   \
  void                                                                                                          \
      norm_##NORM_TYPE##_##NORM_STAGE##_##LAUNCH_TYPE##_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE(  \
          LaunchParams<NORM_STAGE##KernelParams> &launch_params, const bool configure_params) {                 \
    launch_rmsnorm_bwd_##LAUNCH_TYPE##_<WTYPE, ITYPE, OTYPE, CTYPE, uint32_t, HIDDEN_SIZE,                      \
                                        __VA_ARGS__>(launch_params, configure_params);                          \
  }                                                                                                             \
  REGISTER_NORM_LAUNCHER_RMSN_BWD_##LAUNCH_TYPE##_##NORM_STAGE(                                                 \
      HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, __VA_ARGS__,                                                     \
      norm_##NORM_TYPE##_##NORM_STAGE##_##LAUNCH_TYPE##_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE); \
  }  // namespace
#else
#define REGISTER_NORM_LAUNCHER(NORM_TYPE, NORM_STAGE, LAUNCH_TYPE, HIDDEN_SIZE, WTYPE, ITYPE,    \
                               OTYPE, CTYPE, ...)                                                \
  REGISTER_NORM_LAUNCHER_RMSN_BWD_##LAUNCH_TYPE##_##NORM_STAGE(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, \
                                                               CTYPE, __VA_ARGS__, nullptr)
#endif  // NVTE_BUILD_LEGACY_STATIC_NORM

// Create rmsnorm bwd tuned launch function and register. Macro signature:
//  HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, CTAS_PER_ROW, ...
//                             WARPS_M, WARPS_N, BYTES_PER_LDG, BYTES_PER_LDG_FINAL

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 512, fp32, fp32, fp32, fp32, 1, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 512, fp16, fp16, fp16, fp32, 1, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 512, bf16, bf16, bf16, fp32, 1, 4, 1, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 768, fp32, fp32, fp32, fp32, 1, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 768, fp16, fp16, fp16, fp32, 1, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 768, bf16, bf16, bf16, fp32, 1, 4, 1, 16, 4);

// FP32 累加项与计算公式不变，只改变 WARPS_N 的分组/归约顺序。
// 新验收允许累加顺序引起的舍入差异，不允许近似函数或低精度累加。
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 1024, fp32, fp32, fp32, fp32, 1, 4, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 1024, fp16, fp16, fp16, fp32, 1, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 1024, bf16, bf16, bf16, fp32, 1, 4, 1, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 2048, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 2048, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 2048, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 2560, fp32, fp32, fp32, fp32, 1, 1, 2, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 2560, fp16, fp16, fp16, fp32, 1, 1, 2, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 2560, bf16, bf16, bf16, fp32, 1, 1, 2, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 3072, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 3072, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 3072, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 4096, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 4096, fp16, fp16, fp16, fp32, 1, 1, 8, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 4096, bf16, bf16, bf16, fp32, 1, 1, 8, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 8192, fp32, fp32, fp32, fp32, 1, 1, 8, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 8192, fp16, fp16, fp16, fp32, 1, 1, 16, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 8192, bf16, bf16, bf16, fp32, 1, 1, 16, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 5120, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 5120, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, tuned, 5120, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 4);

// Create rmsnorm bwd general launch function and register. Macro signature:
//  HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, ...
//                             WARPS_M, WARPS_N, BYTES_PER_LDG, BYTES_PER_LDG_FINAL

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 128, fp32, fp32, fp32, fp32, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 128, fp16, fp16, fp16, fp32, 4, 1, 8, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 128, fp16, fp32, fp16, fp32, 4, 1, 8, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 128, bf16, bf16, bf16, fp32, 4, 1, 8, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 128, bf16, fp32, bf16, fp32, 4, 1, 8, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 512, fp32, fp32, fp32, fp32, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 512, fp16, fp16, fp16, fp32, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 512, fp16, fp32, fp16, fp32, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 512, bf16, bf16, bf16, fp32, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 512, bf16, fp32, bf16, fp32, 4, 1, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 1024, fp32, fp32, fp32, fp32, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 1024, fp16, fp16, fp16, fp32, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 1024, fp16, fp32, fp16, fp32, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 1024, bf16, bf16, bf16, fp32, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 1024, bf16, fp32, bf16, fp32, 4, 1, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 2048, fp32, fp32, fp32, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 2048, fp16, fp16, fp16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 2048, fp16, fp32, fp16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 2048, bf16, bf16, bf16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 2048, bf16, fp32, bf16, fp32, 1, 4, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 2560, fp32, fp32, fp32, fp32, 1, 2, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 2560, fp16, fp16, fp16, fp32, 1, 2, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 2560, fp16, fp32, fp16, fp32, 1, 2, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 2560, bf16, bf16, bf16, fp32, 1, 2, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 2560, bf16, fp32, bf16, fp32, 1, 2, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 3072, fp32, fp32, fp32, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 3072, fp16, fp16, fp16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 3072, fp16, fp32, fp16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 3072, bf16, bf16, bf16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 3072, bf16, fp32, bf16, fp32, 1, 4, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 4096, fp32, fp32, fp32, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 4096, fp16, fp16, fp16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 4096, fp16, fp32, fp16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 4096, bf16, bf16, bf16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 4096, bf16, fp32, bf16, fp32, 1, 4, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 5120, fp32, fp32, fp32, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 5120, fp16, fp16, fp16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 5120, fp16, fp32, fp16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 5120, bf16, bf16, bf16, fp32, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, general, 5120, bf16, fp32, bf16, fp32, 1, 4, 16, 4);

// Create fused rmsnorm bwd + add tuned launch function and register. Macro signature:
//  HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, CTAS_PER_ROW, ...
//                             WARPS_M, WARPS_N, BYTES_PER_LDG, BYTES_PER_LDG_FINAL

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 512, fp32, fp32, fp32, fp32, 1, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 512, fp16, fp16, fp16, fp32, 1, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 512, bf16, bf16, bf16, fp32, 1, 4, 1, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 768, fp32, fp32, fp32, fp32, 1, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 768, fp16, fp16, fp16, fp32, 1, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 768, bf16, bf16, bf16, fp32, 1, 4, 1, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 1024, fp32, fp32, fp32, fp32, 1, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 1024, fp16, fp16, fp16, fp32, 1, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 1024, bf16, bf16, bf16, fp32, 1, 4, 1, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 2048, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 2048, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 2048, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 2560, fp32, fp32, fp32, fp32, 1, 1, 2, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 2560, fp16, fp16, fp16, fp32, 1, 1, 2, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 2560, bf16, bf16, bf16, fp32, 1, 1, 2, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 3072, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 3072, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 3072, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 4096, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 4096, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 4096, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 5120, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 5120, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 5120, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 8192, fp32, fp32, fp32, fp32, 1, 1, 8, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 8192, fp16, fp16, fp16, fp32, 1, 1, 8, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, tuned, 8192, bf16, bf16, bf16, fp32, 1, 1, 8, 16, 4,
                       true);

// Create fused rmsnorm bwd + add general launch function and register. Macro signature:
//  HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, ...
//                             WARPS_M, WARPS_N, BYTES_PER_LDG, BYTES_PER_LDG_FINAL

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 128, fp32, fp32, fp32, fp32, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 128, fp16, fp16, fp16, fp32, 4, 1, 8, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 128, fp16, fp32, fp16, fp32, 4, 1, 8, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 128, bf16, bf16, bf16, fp32, 4, 1, 8, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 128, bf16, fp32, bf16, fp32, 4, 1, 8, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 512, fp32, fp32, fp32, fp32, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 512, fp16, fp16, fp16, fp32, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 512, fp16, fp32, fp16, fp32, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 512, bf16, bf16, bf16, fp32, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 512, bf16, fp32, bf16, fp32, 4, 1, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 1024, fp32, fp32, fp32, fp32, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 1024, fp16, fp16, fp16, fp32, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 1024, fp16, fp32, fp16, fp32, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 1024, bf16, bf16, bf16, fp32, 4, 1, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 1024, bf16, fp32, bf16, fp32, 4, 1, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 2048, fp32, fp32, fp32, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 2048, fp16, fp16, fp16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 2048, fp16, fp32, fp16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 2048, bf16, bf16, bf16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 2048, bf16, fp32, bf16, fp32, 1, 4, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 2560, fp32, fp32, fp32, fp32, 1, 2, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 2560, fp16, fp16, fp16, fp32, 1, 2, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 2560, fp16, fp32, fp16, fp32, 1, 2, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 2560, bf16, bf16, bf16, fp32, 1, 2, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 2560, bf16, fp32, bf16, fp32, 1, 2, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 3072, fp32, fp32, fp32, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 3072, fp16, fp16, fp16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 3072, fp16, fp32, fp16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 3072, bf16, bf16, bf16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 3072, bf16, fp32, bf16, fp32, 1, 4, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 4096, fp32, fp32, fp32, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 4096, fp16, fp16, fp16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 4096, fp16, fp32, fp16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 4096, bf16, bf16, bf16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 4096, bf16, fp32, bf16, fp32, 1, 4, 16, 4,
                       true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 5120, fp32, fp32, fp32, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 5120, fp16, fp16, fp16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 5120, fp16, fp32, fp16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 5120, bf16, bf16, bf16, fp32, 1, 4, 16, 4,
                       true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, general, 5120, bf16, fp32, bf16, fp32, 1, 4, 16, 4,
                       true);

// ---------------------------------------------------------------------------
// V900-specific RMSNorm backward launchers & registrations.
// Active only when cuda::sm_arch() == 90 && is_ppu_device().
// ---------------------------------------------------------------------------
template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int CTAS_PER_ROW, int WARPS_M, int WARPS_N,
          int BYTES_PER_LDG_MAIN, int BYTES_PER_LDG_FINAL, bool FUSED_ADD = false>
void launch_rmsnorm_bwd_v900_tuned_(LaunchParams<BackwardKernelParams> &launch_params,
                                    const bool configure_params) {  // NOLINT(*)
  using Kernel_traits = Kernel_traits<weight_t, input_t, output_t, compute_t, index_t, HIDDEN_SIZE,
                                      CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG_MAIN>;
  using ScalarReducer = transformer_engine::Reducer<compute_t, CTAS_PER_ROW, WARPS_M, WARPS_N>;
  auto kernel = &rmsnorm_bwd_v900_tuned_kernel<Kernel_traits, FUSED_ADD>;
  if constexpr (WARPS_M > 1 && WARPS_N > 1) {
    if (launch_params.params.rows % WARPS_M != 0) {
      kernel = &rmsnorm_bwd_v900_tuned_kernel<Kernel_traits, FUSED_ADD, true>;
    }
  }
  constexpr size_t smem_bytes =
      ScalarReducer::SMEM_BYTES +
      ((WARPS_M == 1 || CTAS_PER_ROW > 1) ? 0 : Kernel_traits::SMEM_BYTES_WGRAD);
  if (configure_params) {
    auto ceil_div = [](int x, int y) -> int { return (x + y - 1) / y; };
    int ctas_per_sm = 0;
    NVTE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &ctas_per_sm, kernel, Kernel_traits::THREADS_PER_CTA, smem_bytes));
    launch_params.params.ctas_per_row = CTAS_PER_ROW;
    launch_params.params.ctas_per_col =
        std::min(ceil_div(launch_params.params.rows, WARPS_M),
                 launch_params.multiprocessorCount * ctas_per_sm /
                     launch_params.params.ctas_per_row);
    if (Kernel_traits::CTAS_PER_ROW > 1) {
      launch_params.barrier_bytes = 2 * launch_params.params.ctas_per_col * sizeof(index_t);
      launch_params.workspace_bytes = static_cast<size_t>(launch_params.params.ctas_per_col) *
                                      Kernel_traits::WARPS_M * Kernel_traits::CTAS_PER_ROW *
                                      sizeof(compute_t) * 2;
    }
    launch_params.dgamma_part_bytes = static_cast<size_t>(launch_params.params.ctas_per_col) *
                                      launch_params.params.cols * sizeof(compute_t);
    return;
  }
  if (smem_bytes >= 48 * 1024) {
    NVTE_CHECK_CUDA(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  }
  auto stream = launch_params.stream;
  auto ctas_per_col = launch_params.params.ctas_per_col;
  auto ctas_per_row = launch_params.params.ctas_per_row;
  if (ctas_per_col > 0) {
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
  using Kernel_traits_f =
      Kernel_traits_finalize<HIDDEN_SIZE, weight_t, input_t, output_t, compute_t, index_t,
                             32 * 32, BYTES_PER_LDG_FINAL>;
  auto kernel_f = &rmsnorm_bwd_v900_finalize_kernel<Kernel_traits_f>;
  kernel_f<<<Kernel_traits_f::CTAS, Kernel_traits_f::THREADS_PER_CTA, 0, stream>>>(
      launch_params.params);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int THREADS_PER_ROW, int THREADS_PER_CTA,
          int BYTES_PER_LDG_MAIN, int BYTES_PER_LDG_FINAL, bool FUSED_ADD = false>
void launch_rmsnorm_bwd_v900_subwarp_(LaunchParams<BackwardKernelParams> &launch_params,
                                      const bool configure_params) {  // NOLINT(*)
  auto ceil_div = [](int x, int y) -> int { return (x + y - 1) / y; };
  auto kernel = &rmsnorm_bwd_v900_subwarp_kernel<weight_t, input_t, output_t, compute_t, index_t,
                                                 HIDDEN_SIZE, THREADS_PER_ROW, THREADS_PER_CTA,
                                                 BYTES_PER_LDG_MAIN, FUSED_ADD>;
  constexpr int rows_per_cta = THREADS_PER_CTA / THREADS_PER_ROW;
  if (configure_params) {
    int ctas_per_sm = 0;
    NVTE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_per_sm, kernel,
                                                                  THREADS_PER_CTA, 0));
    launch_params.params.ctas_per_row = 1;
    launch_params.params.ctas_per_col =
        std::min(ceil_div(launch_params.params.rows, rows_per_cta),
                 launch_params.multiprocessorCount * ctas_per_sm);
    launch_params.dgamma_part_bytes = static_cast<size_t>(launch_params.params.ctas_per_col) *
                                      launch_params.params.cols * sizeof(compute_t);
    return;
  }
  auto stream = launch_params.stream;
  if (launch_params.params.ctas_per_col > 0) {
    kernel<<<launch_params.params.ctas_per_col, THREADS_PER_CTA, 0, stream>>>(launch_params.params);
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
  using Kernel_traits_f =
      Kernel_traits_finalize<HIDDEN_SIZE, weight_t, input_t, output_t, compute_t, index_t,
                             32 * 32, BYTES_PER_LDG_FINAL>;
  auto kernel_f = &rmsnorm_bwd_v900_finalize_kernel<Kernel_traits_f>;
  kernel_f<<<Kernel_traits_f::CTAS, Kernel_traits_f::THREADS_PER_CTA, 0, stream>>>(
      launch_params.params);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

#define REGISTER_NORM_LAUNCHER_RMSN_BWD_v900_tuned_Backward(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE,     \
                                                            CTYPE, CR, WM, WN, BL_MAIN, BL_FINAL, \
                                                            STATIC_FALLBACK)                      \
  [[maybe_unused]] static const int                                                               \
      _rmsn_bwd_v900_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##CR##_##WM##_##WN##_##BL_MAIN##_##BL_FINAL = \
          ([] {                                                                                   \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_bwd_v900_tuned(       \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,  \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, CR, WM, WN, BL_MAIN, BL_FINAL, false,     \
                STATIC_FALLBACK);                                                                 \
            return 0;                                                                             \
          })()

#define REGISTER_NORM_LAUNCHER_RMSN_BWD_v900_tuned_BackwardAdd(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE,  \
                                                               CTYPE, CR, WM, WN, BL_MAIN,        \
                                                               BL_FINAL, ADD_FLAG,                \
                                                               STATIC_FALLBACK)                   \
  [[maybe_unused]] static const int                                                               \
      _rmsn_bwdadd_v900_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##CR##_##WM##_##WN##_##BL_MAIN##_##BL_FINAL = \
          ([] {                                                                                   \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_bwd_v900_tuned(       \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,  \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, CR, WM, WN, BL_MAIN, BL_FINAL, ADD_FLAG,  \
                STATIC_FALLBACK);                                                                 \
            return 0;                                                                             \
          })()

#define REGISTER_NORM_LAUNCHER_RMSN_BWD_v900_subwarp_Backward(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE,   \
                                                              CTYPE, TPR, TPC, BL_MAIN, BL_FINAL, \
                                                              STATIC_FALLBACK)                    \
  [[maybe_unused]] static const int                                                               \
      _rmsn_bwd_v900_subwarp_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##TPR##_##TPC##_##BL_MAIN##_##BL_FINAL = \
          ([] {                                                                                   \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_bwd_v900_subwarp(     \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,  \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, TPR, TPC, BL_MAIN, BL_FINAL, false,       \
                STATIC_FALLBACK);                                                                 \
            return 0;                                                                             \
          })()

#define REGISTER_NORM_LAUNCHER_RMSN_BWD_v900_subwarp_BackwardAdd(HIDDEN_SIZE, WTYPE, ITYPE,       \
                                                                 OTYPE, CTYPE, TPR, TPC, BL_MAIN, \
                                                                 BL_FINAL, ADD_FLAG,              \
                                                                 STATIC_FALLBACK)                 \
  [[maybe_unused]] static const int                                                               \
      _rmsn_bwdadd_v900_subwarp_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE##_##TPR##_##TPC##_##BL_MAIN##_##BL_FINAL = \
          ([] {                                                                                   \
            ::transformer_engine::normalization::rtc_norm::register_rmsnorm_bwd_v900_subwarp(     \
                TypeToDType<WTYPE>::value, TypeToDType<ITYPE>::value, TypeToDType<OTYPE>::value,  \
                TypeToDType<CTYPE>::value, HIDDEN_SIZE, TPR, TPC, BL_MAIN, BL_FINAL, ADD_FLAG,    \
                STATIC_FALLBACK);                                                                 \
            return 0;                                                                             \
          })()

// V900 Backward registrations
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 128, fp32, fp32, fp32, fp32, 1, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_subwarp, 128, fp16, fp16, fp16, fp32, 16, 512, 16,
                       4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_subwarp, 128, bf16, bf16, bf16, fp32, 16, 512, 16,
                       4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 512, fp32, fp32, fp32, fp32, 1, 4, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 512, fp16, fp16, fp16, fp32, 1, 16, 1, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 512, bf16, bf16, bf16, fp32, 1, 16, 1, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 1536, fp32, fp32, fp32, fp32, 1, 1, 6, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 1536, fp16, fp16, fp16, fp32, 1, 2, 6, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 1536, bf16, bf16, bf16, fp32, 1, 2, 6, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 3584, fp32, fp32, fp32, fp32, 1, 1, 14, 16,
                       4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 3584, fp16, fp16, fp16, fp32, 1, 1, 14, 16,
                       4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 3584, bf16, bf16, bf16, fp32, 1, 1, 14, 16,
                       4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 4096, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 4096, fp16, fp16, fp16, fp32, 1, 1, 16, 16,
                       4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 4096, bf16, bf16, bf16, fp32, 1, 1, 16, 16,
                       4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 7168, fp32, fp32, fp32, fp32, 1, 1, 14, 16,
                       4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 7168, fp16, fp16, fp16, fp32, 1, 1, 7, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 7168, bf16, bf16, bf16, fp32, 1, 1, 7, 16, 4);

REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 8192, fp32, fp32, fp32, fp32, 1, 1, 8, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 8192, fp16, fp16, fp16, fp32, 1, 1, 8, 16, 4);
REGISTER_NORM_LAUNCHER(RMSNorm, Backward, v900_tuned, 8192, bf16, bf16, bf16, fp32, 1, 1, 8, 16, 4);

// V900 BackwardAdd registrations
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 128, fp32, fp32, fp32, fp32, 1, 4, 1, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_subwarp, 128, fp16, fp16, fp16, fp32, 16, 512, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_subwarp, 128, bf16, bf16, bf16, fp32, 16, 512, 16,
                       4, true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 512, fp32, fp32, fp32, fp32, 1, 4, 1, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 512, fp16, fp16, fp16, fp32, 1, 16, 1, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 512, bf16, bf16, bf16, fp32, 1, 16, 1, 16,
                       4, true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 1536, fp32, fp32, fp32, fp32, 1, 1, 6, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 1536, fp16, fp16, fp16, fp32, 1, 2, 6, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 1536, bf16, bf16, bf16, fp32, 1, 2, 6, 16,
                       4, true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 3584, fp32, fp32, fp32, fp32, 1, 1, 14, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 3584, fp16, fp16, fp16, fp32, 1, 1, 14, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 3584, bf16, bf16, bf16, fp32, 1, 1, 14, 16,
                       4, true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 4096, fp32, fp32, fp32, fp32, 1, 1, 4, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 4096, fp16, fp16, fp16, fp32, 1, 1, 4, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 4096, bf16, bf16, bf16, fp32, 1, 1, 4, 16,
                       4, true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 7168, fp32, fp32, fp32, fp32, 1, 1, 14, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 7168, fp16, fp16, fp16, fp32, 1, 1, 7, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 7168, bf16, bf16, bf16, fp32, 1, 1, 7, 16,
                       4, true);

REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 8192, fp32, fp32, fp32, fp32, 1, 1, 8, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 8192, fp16, fp16, fp16, fp32, 1, 1, 8, 16,
                       4, true);
REGISTER_NORM_LAUNCHER(RMSNorm, BackwardAdd, v900_tuned, 8192, bf16, bf16, bf16, fp32, 1, 1, 8, 16,
                       4, true);

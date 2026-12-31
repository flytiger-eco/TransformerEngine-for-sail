/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime.h>
#include <transformer_engine/mhc.h>

#include "../util/rtc.h"
#include "string_code_mhc_bwd_cu.h"

namespace {
constexpr int kWidth = 20480;
constexpr int kTile = 64;
constexpr int kThreads = 128;
constexpr char kKernel[] = "mhc_bwd";
}  // namespace

extern "C" cudaError_t nvte_mhc_projection_backward_check_support(void) {
#if !defined(__HGGC__)
  return cudaErrorNotSupported;
#else
  if (!transformer_engine::rtc::is_enabled()) return cudaErrorNotSupported;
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
  if (n <= 0 || n % kTile || n > 2147483647 / kWidth) return cudaErrorInvalidValue;
  const cudaError_t status = nvte_mhc_projection_backward_check_support();
  if (status != cudaSuccess) return status;
  // Token count is a launch argument. All supported lengths share one binary per architecture.
  auto &manager = transformer_engine::rtc::KernelManager::instance();
  if (!manager.is_compiled(kKernel)) {
    manager.compile(kKernel, kKernel, string_code_mhc_bwd_cu, "mhc_bwd.cu",
                    {"-DNVTE_MHC_WIDTH=" + std::to_string(kWidth)});
  }
  const int blocks = (kWidth / kTile) * (1 + n / kTile);
  manager.launch(kKernel, blocks, kThreads, 0, stream, x, w, g, a, residual, aggregate, dx, dw, n);
  return cudaSuccess;
}

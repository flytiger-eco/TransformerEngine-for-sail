/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#pragma once
#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! Check support without compiling. Returns cudaErrorNotSupported if NVRTC is disabled. */
cudaError_t nvte_mhc_projection_backward_check_support(void);

/*! Four-stream mHC projection backward. Buffers must be contiguous and 16-byte aligned.
 * The first call compiles the kernel. Warm up before graph capture.
 * x, residual, aggregate and dx are BF16 [n,20480]. w and dw are FP32 [24,20480].
 * g is FP32 [n,24], a is FP32 [n]. n must be divisible by 64.
 * dx = bf16(bf16(residual + aggregate) + bf16(g @ w + a[:,None] * x)).
 * dw = g.T @ x, with BF16 splitting of the FP32 multiplicands.
 */
cudaError_t nvte_mhc_projection_backward(const void *x, const float *w, const float *g,
                                         const float *a, const void *residual,
                                         const void *aggregate, void *dx, float *dw, int n,
                                         cudaStream_t stream);
#ifdef __cplusplus
}
#endif

/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "transformer_engine/sail_ep.h"

extern "C" int nvte_sail_ep8_available() { return 0; }

extern "C" cudaError_t nvte_sail_ep8_move(void *const *, void *, const int64_t *, const float *,
                                          const int32_t *, int, int, int, int, cudaStream_t) {
  return cudaErrorNotSupported;
}

extern "C" cudaError_t nvte_sail_ep8_reduce(const void *, void *, int64_t, cudaStream_t) {
  return cudaErrorNotSupported;
}

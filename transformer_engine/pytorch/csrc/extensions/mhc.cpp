/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <transformer_engine/mhc.h>

#include <limits>

#include "../extensions.h"

namespace transformer_engine::pytorch {

std::tuple<at::Tensor, at::Tensor> mhc_projection_backward(const at::Tensor &x, const at::Tensor &w,
                                                           const at::Tensor &g, const at::Tensor &a,
                                                           const at::Tensor &residual,
                                                           const at::Tensor &aggregate) {
  for (const auto *t : {&x, &w, &g, &a, &residual, &aggregate}) {
    TORCH_CHECK(t->is_cuda() && t->device() == x.device() && t->is_contiguous(),
                "mHC requires contiguous tensors on the same GPU");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "mHC needs 16B alignment");
  }
  TORCH_CHECK(x.dim() >= 2 && x.size(-1) == 20480 && x.scalar_type() == at::kBFloat16,
              "mHC x must be BF16 [..., 20480]");
  const auto n = x.numel() / 20480;
  TORCH_CHECK(n > 0 && n % 64 == 0 && x.numel() <= std::numeric_limits<int>::max(),
              "mHC requires whole 64-token tiles and int32 element indices");
  TORCH_CHECK(
      w.dim() == 2 && w.size(0) == 24 && w.size(1) == 20480 && w.scalar_type() == at::kFloat,
      "mHC weight must be FP32 [24, 20480]");
  TORCH_CHECK(g.dim() == x.dim() &&
                  g.sizes().slice(0, g.dim() - 1) == x.sizes().slice(0, x.dim() - 1) &&
                  g.size(-1) == 24 && g.scalar_type() == at::kFloat && a.dim() == 1 &&
                  a.size(0) == n && a.scalar_type() == at::kFloat,
              "mHC needs FP32 projection gradients [...,24] and RMS factors [n]");
  for (const auto *t : {&residual, &aggregate}) {
    TORCH_CHECK(t->sizes() == x.sizes() && t->scalar_type() == at::kBFloat16,
                "mHC branch gradients must match x");
  }
  const c10::cuda::CUDAGuard guard(x.device());
  auto dx = at::empty_like(x);
  auto dw = at::empty_like(w);
  C10_CUDA_CHECK(nvte_mhc_projection_backward(
      x.data_ptr(), w.data_ptr<float>(), g.data_ptr<float>(), a.data_ptr<float>(),
      residual.data_ptr(), aggregate.data_ptr(), dx.data_ptr(), dw.data_ptr<float>(),
      static_cast<int>(n), c10::cuda::getCurrentCUDAStream()));
  return {dx, dw};
}
}  // namespace transformer_engine::pytorch

/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "transformer_engine/sail_ep.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <array>
#include <climits>
#include <cstdint>
#include <optional>
#include <vector>

namespace transformer_engine::pytorch {
namespace {
using at::Tensor;

// Only the private route planner constructs route and links. Never expose
// addresses to Python or copy the per-row metadata to the host.
void move(const Tensor &data, const Tensor &route, const std::vector<Tensor> &peers, int64_t rank,
          int64_t capacity, bool pull, const std::optional<Tensor> &links) {
  TORCH_CHECK(rank >= 0 && rank < 8 && peers.size() == 8 && capacity > 0 && capacity <= INT_MAX / 8,
              "Invalid SAIL EP8 peer layout");
  TORCH_CHECK(data.is_cuda() && !data.is_neg() && data.is_contiguous() &&
                  data.scalar_type() == at::kBFloat16 && data.dim() == 2 && data.size(1) == 2048 &&
                  data.size(0) <= INT_MAX &&
                  (data.size(0) == 0 ||
                   reinterpret_cast<uintptr_t>(data.data_ptr()) % NVTE_SAIL_EP8_ALIGNMENT == 0),
              "Expected aligned BF16 expert rows [R, 2048]");
  auto check_vector = [&](const Tensor &tensor, at::ScalarType type) {
    TORCH_CHECK(tensor.device() == data.device() && !tensor.is_neg() && tensor.is_contiguous() &&
                    tensor.dim() == 1 && tensor.size(0) == data.size(0) &&
                    tensor.scalar_type() == type,
                "Invalid SAIL EP8 routing vector");
  };
  check_vector(route, at::kLong);
  TORCH_CHECK(pull == links.has_value(), "Invalid SAIL EP8 transfer mode");
  if (links) check_vector(*links, at::kInt);

  std::array<void *, 8> addresses;
  for (size_t i = 0; i < addresses.size(); ++i) {
    const auto &peer = peers[i];
    TORCH_CHECK(peer.device() == data.device() && !peer.is_neg() && peer.is_contiguous() &&
                    peer.scalar_type() == at::kBFloat16 && peer.dim() == 2 &&
                    peer.size(0) >= 9 * capacity && peer.size(1) == 2048 &&
                    reinterpret_cast<uintptr_t>(peer.data_ptr()) % NVTE_SAIL_EP8_ALIGNMENT == 0,
                "Invalid SAIL EP8 symmetric buffer");
    addresses[i] = peer.data_ptr();
  }
  const c10::cuda::CUDAGuard guard(data.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  // Workspace events order peer operations. They do not keep per-call allocations
  // alive when another stream consumes the last reference to a dispatch handle.
  for (const auto *tensor : {&data, &route, links ? &*links : nullptr}) {
    if (tensor) c10::cuda::CUDACachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
  }
  C10_CUDA_CHECK(nvte_sail_ep8_move(addresses.data(), data.data_ptr(), route.data_ptr<int64_t>(),
                                    links ? links->data_ptr<int32_t>() : nullptr,
                                    static_cast<int>(data.size(0)), static_cast<int>(rank),
                                    static_cast<int>(capacity), pull, stream));
}

Tensor reduce(const Tensor &slots, Tensor out) {
  TORCH_CHECK(slots.is_cuda() && !slots.is_neg() && slots.is_contiguous() &&
                  slots.scalar_type() == at::kBFloat16 && slots.dim() == 3 && slots.size(1) == 8 &&
                  slots.size(2) == 2048,
              "Expected BF16 slots [T, 8, 2048]");
  const c10::cuda::CUDAGuard guard(slots.device());
  TORCH_CHECK(out.device() == slots.device() && !out.is_neg() &&
                  out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.dim() == 2 &&
                  out.size(0) == slots.size(0) && out.size(1) == 2048,
              "Expected BF16 reduction output [T, 2048]");
  C10_CUDA_CHECK(nvte_sail_ep8_reduce(slots.data_ptr(), out.data_ptr(), slots.size(0),
                                      at::cuda::getCurrentCUDAStream()));
  return out;
}
}  // namespace

void init_sail_ep_bindings(pybind11::module &m) {
  m.def("sail_ep8_available", [] { return nvte_sail_ep8_available() != 0; });
  m.def("sail_ep8_move", &move, pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("sail_ep8_reduce", &reduce, pybind11::call_guard<pybind11::gil_scoped_release>());
}

}  // namespace transformer_engine::pytorch

/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <assert.h>
#include <cuda_fp8.h>
// Stringstream is a big hammer, but I want to rely on operator<< for dtype.
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/transformer_engine.h>

#include <algorithm>
#include <iostream>
#include <sstream>

#include "../utils.cuh"
#include "multi_tensor_apply.cuh"

namespace transformer_engine {
namespace multi_tensor_scale {

#define BLOCK_SIZE 512
#define ILP 4

template <typename T>
__device__ __forceinline__ bool is_aligned(T *p) {
  return ((uint64_t)p) % (ILP * sizeof(T)) == 0;
}

template <typename T>
__device__ __forceinline__ void load_store(T *dst, T *src, int dst_offset, int src_offset) {
  typedef typename std::aligned_storage<ILP * sizeof(T), ILP * alignof(T)>::type LT;
  ((LT *)dst)[dst_offset] = ((LT *)src)[src_offset];  // NOLINT(*)
}

__device__ __forceinline__ float get_scale_value(float scale) { return scale; }

__device__ __forceinline__ float get_scale_value(const float *scale_ptr) { return *scale_ptr; }

template <typename in_t, typename out_t, typename scale_t>
__device__ __forceinline__ void scale_chunk(int64_t chunk_size, volatile int *is_infinite_gmem,
                                            TensorListMetadata<2> &tl, scale_t scale_arg) {
  // I'd like this kernel to propagate infs/nans.
  // if(*noop_gmem == 1)
  //   return;
  const float scale = get_scale_value(scale_arg);
  int tensor_loc = tl.block_to_tensor[blockIdx.x];
  int chunk_idx = tl.block_to_chunk[blockIdx.x];
  const int64_t offset = chunk_idx * chunk_size;
  const int64_t remaining = tl.sizes[tensor_loc] - offset;
  // The public chunk size is a positive int. Keep the tensor offset wide.
  const unsigned int count = remaining < chunk_size ? remaining : chunk_size;
  in_t *in = reinterpret_cast<in_t *>(tl.addresses[0][tensor_loc]) + offset;
  out_t *out = reinterpret_cast<out_t *>(tl.addresses[1][tensor_loc]) + offset;

  bool finite = true;
  alignas(ILP * alignof(in_t)) in_t r_in[ILP];
  alignas(ILP * alignof(out_t)) out_t r_out[ILP];

  if (is_aligned(in) && is_aligned(out)) {
    const unsigned int vectors = count / ILP;
    for (unsigned int i_start = threadIdx.x; i_start < vectors; i_start += blockDim.x) {
      // load
      load_store(r_in, in, 0, i_start);
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        r_out[ii] = static_cast<float>(r_in[ii]) * scale;
        finite = finite && isfinite(static_cast<float>(r_in[ii]));
      }
      // store
      load_store(out, r_out, i_start, 0);
    }
    // At most ILP-1 elements remain after the last complete vector.
    const unsigned int tail = vectors * ILP + threadIdx.x;
    if (tail < count) {
      const float value = static_cast<float>(in[tail]);
      out[tail] = value * scale;
      finite = finite && isfinite(value);
    }
  } else {
    for (unsigned int i_start = 0; i_start < count; i_start += blockDim.x * ILP) {
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        r_in[ii] = 0.f;
        unsigned int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < count) r_in[ii] = in[i];
      }
      // From a pure memory dependency perspective, there's likely no point unrolling
      // the write loop, since writes just fire off once their LDGs arrive.
      // Put another way, the STGs are dependent on the LDGs, but not on each other.
      // There is still compute ILP benefit from unrolling the loop though.
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        r_out[ii] = static_cast<float>(r_in[ii]) * scale;
        finite = finite && isfinite(static_cast<float>(r_in[ii]));
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        unsigned int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < count) out[i] = r_out[ii];
      }
    }
  }
  if (!finite) *is_infinite_gmem = 1;  // Blindly fire off a write.  These will race but that's ok.
}

template <typename in_t, typename out_t>
struct ScaleFunctor {
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *is_infinite_gmem,
                                             TensorListMetadata<2> &tl,  // NOLINT(*)
                                             float scale) {
    scale_chunk<in_t, out_t>(chunk_size, is_infinite_gmem, tl, scale);
  }
};

template <typename in_t, typename out_t>
struct ScalePtrFunctor {
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *is_infinite_gmem,
                                             TensorListMetadata<2> &tl,  // NOLINT(*)
                                             float *scale_ptr) {
    scale_chunk<in_t, out_t>(chunk_size, is_infinite_gmem, tl, scale_ptr);
  }
};

// Short lists can leave a large chunk on just one block. Size the tile so
// the entire list still fits in one launch, even if all tensors are as large
// as the longest. Reductions use their caller-provided chunk layout.
static int scale_chunk_size(int requested, const std::vector<Tensor *> &inputs) {
  constexpr size_t tile = BLOCK_SIZE * ILP;
  constexpr size_t target_blocks = depth_to_max_blocks[1] / 2;
  if (requested <= static_cast<int>(tile) || inputs.empty() ||
      inputs.size() >= depth_to_max_tensors[1]) {
    return requested;
  }
  const size_t blocks_per_tensor = target_blocks / inputs.size();
  size_t largest = 0;
  for (const auto *input : inputs) {
    largest = std::max(largest, input->numel());
    if (largest >= blocks_per_tensor * requested) return requested;
  }
  const size_t elements_per_tile_group = blocks_per_tensor * tile;
  const size_t tiles = (largest + elements_per_tile_group - 1) / elements_per_tile_group;
  return std::min<size_t>(requested, std::max<size_t>(1, tiles) * tile);
}

void multi_tensor_scale_cuda(int chunk_size, Tensor is_infinite,
                             std::vector<std::vector<Tensor *>> tensor_lists, float scale,
                             cudaStream_t stream) {
  chunk_size = scale_chunk_size(chunk_size, tensor_lists[0]);
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      tensor_lists[0][0]->dtype(), p_in_type,
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          tensor_lists[1][0]->dtype(), g_in_type,
          multi_tensor_apply<2>(BLOCK_SIZE, chunk_size, is_infinite, tensor_lists,
                                ScaleFunctor<p_in_type, g_in_type>(), stream, scale);))
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void multi_tensor_scale_tensor_cuda(int chunk_size, Tensor is_infinite,
                                    std::vector<std::vector<Tensor *>> tensor_lists, float *scale,
                                    cudaStream_t stream) {
  chunk_size = scale_chunk_size(chunk_size, tensor_lists[0]);
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      tensor_lists[0][0]->dtype(), p_in_type,
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          tensor_lists[1][0]->dtype(), g_in_type,
          multi_tensor_apply<2>(BLOCK_SIZE, chunk_size, is_infinite, tensor_lists,
                                ScalePtrFunctor<p_in_type, g_in_type>(), stream, scale);))
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace multi_tensor_scale
}  // namespace transformer_engine

void nvte_multi_tensor_scale_cuda(int chunk_size, NVTETensor is_infinite, NVTETensor **tensor_lists,
                                  const size_t num_tensor_lists, const size_t num_tensors_per_list,
                                  float scale, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_scale_cuda);
  using namespace transformer_engine;

  multi_tensor_scale::multi_tensor_scale_cuda(
      chunk_size, *convertNVTETensorCheck(is_infinite),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list), scale, stream);
}

void nvte_multi_tensor_scale_tensor_cuda(int chunk_size, NVTETensor is_infinite,
                                         NVTETensor **tensor_lists, const size_t num_tensor_lists,
                                         const size_t num_tensors_per_list, NVTETensor scale,
                                         cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_scale_tensor_cuda);
  using namespace transformer_engine;

  Tensor *scale_tensor = convertNVTETensorCheck(scale);
  multi_tensor_scale::multi_tensor_scale_tensor_cuda(
      chunk_size, *convertNVTETensorCheck(is_infinite),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      reinterpret_cast<float *>(scale_tensor->data.dptr), stream);
}

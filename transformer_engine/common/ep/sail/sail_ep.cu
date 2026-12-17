/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Copyright (c) 2026 Zhejiang Runhe Cloud Intelligence Technology Co., Ltd.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

#include "transformer_engine/sail_ep.h"

namespace {

struct Peers {
  uint16_t* buffers[8];
};

template <bool Pull>
__global__ void move_rows(Peers peers, uint16_t* data, const int64_t* route, const int* links,
                          int rows, int rank, int cap) {
  constexpr int width = 2048, kSegments = width / 256;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const int first_link = Pull && links ? links[row] : 0;
  if (first_link < 0) return;

  const int64_t key = route[row];
  const int owner = key >> 32;
  const unsigned slot = static_cast<unsigned>(key);
  uint16_t* packed = data + int64_t(row) * width;
  uint16_t* peer = peers.buffers[owner] + int64_t(Pull ? slot / 8 : cap + slot) * width;
  const uint16_t* source = Pull ? peer : packed;
  uint4 values[kSegments];
#pragma unroll
  for (int j = 0; j < kSegments; ++j) {
    if (Pull && owner != rank)
      values[j] = __ppu_remote_load_bulk_b32x4(source + j * 256);
    else
      values[j] = __ppu_global_ldcg_bulk_b32x4(source + j * 256);
  }
  if constexpr (Pull) {
    int target = row;
    int next = first_link;
    while (true) {
      auto* dest = data + int64_t(target) * width;
#pragma unroll
      for (int j = 0; j < kSegments; ++j)
        __ppu_global_store_bulk_volatile_b32x4(dest + j * 256, values[j]);
      if (!next) break;
      target = next - 1;
      next = ~links[target];
    }
  } else {
#pragma unroll
    for (int j = 0; j < kSegments; ++j) {
      if (owner == rank)
        __ppu_global_store_bulk_volatile_b32x4(peer + j * 256, values[j]);
      else
        __ppu_remote_store_bulk_volatile_b32x4(peer + j * 256, values[j]);
    }
  }
  __syncwarp();
  if ((threadIdx.x & 31) == 0) __ppu_threadfence_system_uncache();
}

constexpr int kTopK = 8;
constexpr int kHidden = 2048;
constexpr int kVector = 4;
constexpr int kColumns = kHidden / kVector;

struct alignas(8) Bf16x4 {
  __nv_bfloat16 lanes[kVector];
};

__global__ __launch_bounds__(128) void reduce_slots(const Bf16x4* slots, Bf16x4* output,
                                                    int64_t tokens) {
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < tokens * kColumns;
       index += stride) {
    const int64_t first = (index / kColumns) * kTopK * kColumns + index % kColumns;
    float sum[kVector] = {};
#pragma unroll
    for (int slot = 0; slot < kTopK; ++slot) {
      const auto values = slots[first + int64_t(slot) * kColumns];
#pragma unroll
      for (int lane = 0; lane < kVector; ++lane) sum[lane] += __bfloat162float(values.lanes[lane]);
    }
    Bf16x4 result;
#pragma unroll
    for (int lane = 0; lane < kVector; ++lane) result.lanes[lane] = __float2bfloat16_rn(sum[lane]);
    output[index] = result;
  }
}

}  // namespace

extern "C" int nvte_sail_ep8_available() { return 1; }

extern "C" cudaError_t nvte_sail_ep8_move(void* const* addresses, void* data, const int64_t* route,
                                          const int32_t* links, int rows, int rank, int cap,
                                          int pull, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  if (rows < 0 || rank < 0 || rank >= 8 || cap <= 0 || cap > INT_MAX / 8 ||
      (pull != 0 && pull != 1) || !addresses || !data || !route ||
      reinterpret_cast<uintptr_t>(data) % NVTE_SAIL_EP8_ALIGNMENT ||
      reinterpret_cast<uintptr_t>(route) % alignof(int64_t) ||
      (pull && reinterpret_cast<uintptr_t>(links) % alignof(int32_t)))
    return cudaErrorInvalidValue;
  Peers peers;
  for (int r = 0; r < 8; ++r) {
    if (!addresses[r] || reinterpret_cast<uintptr_t>(addresses[r]) % NVTE_SAIL_EP8_ALIGNMENT)
      return cudaErrorInvalidValue;
    peers.buffers[r] = static_cast<uint16_t*>(addresses[r]);
  }
  dim3 block(256), grid((static_cast<unsigned>(rows) + 7) / 8);
  if (pull) {
    move_rows<true><<<grid, block, 0, stream>>>(peers, static_cast<uint16_t*>(data), route, links,
                                                rows, rank, cap);
  } else {
    move_rows<false><<<grid, block, 0, stream>>>(peers, static_cast<uint16_t*>(data), route,
                                                 nullptr, rows, rank, cap);
  }
  return cudaGetLastError();
}

extern "C" cudaError_t nvte_sail_ep8_reduce(const void* slots, void* output, int64_t tokens,
                                            cudaStream_t stream) {
  if (tokens == 0) return cudaSuccess;
  if (tokens < 0 || tokens > INT64_MAX / (kTopK * kHidden * sizeof(uint16_t)) || !slots ||
      !output || slots == output ||
      ((reinterpret_cast<uintptr_t>(slots) | reinterpret_cast<uintptr_t>(output)) & 7))
    return cudaErrorInvalidValue;
  constexpr int threads = 128;
  const auto blocks = (tokens * kColumns + threads - 1) / threads;
  const int grid = static_cast<int>(blocks < 65535 ? blocks : 65535);
  reduce_slots<<<grid, threads, 0, stream>>>(static_cast<const Bf16x4*>(slots),
                                             static_cast<Bf16x4*>(output), tokens);
  return cudaGetLastError();
}

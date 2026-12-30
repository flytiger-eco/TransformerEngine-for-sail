/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_HADAMARD_TRANSFORM_SM100_CUH_
#define TRANSFORMER_ENGINE_HADAMARD_TRANSFORM_SM100_CUH_

#include <cuda.h>

#if CUDA_VERSION >= 12080
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

#include "hadamard_transform_utils.cuh"

namespace transformer_engine {
namespace {

// One CTA reads X[64,128] and writes four independent 16-point transforms of X.T.
// The output of every MMA occupies its own 16 columns of the 128 x 64 TMEM tile.
constexpr int kRhtRows = 64;
constexpr int kRhtCols = 128;
constexpr int kRhtBoxCols = 64;  // One 128-byte TMA swizzle of BF16 elements.

__global__ void HadamardTransformKernelSm100(const __grid_constant__ CUtensorMap input_map,
                                            bf16* __restrict__ output, uint16_t sign_mask,
                                            uint32_t rows, uint32_t cols) {
#if defined(CUTE_ARCH_TCGEN05_F16F32_MMA_ENABLED) && defined(CUTE_ARCH_TCGEN05_TMEM_ENABLED)
  using Element = cute::bfloat16_t;
  constexpr int kDim = 16;
  constexpr int kGroups = kRhtRows / kDim;
  using TileShape = cute::Shape<cute::Int<kRhtCols>, cute::Int<kRhtRows>>;
  __shared__ __align__(1024) uint16_t a_buffer[kRhtCols * kRhtRows];
  __shared__ __align__(256) uint16_t b_buffer[kDim * kDim];
  __shared__ uint64_t load_done, mma_done;
  __shared__ uint32_t tmem_base;

  const uint32_t row = blockIdx.y * kRhtRows;
  const uint32_t col = blockIdx.x * kRhtCols;
  const bool mma_warp = threadIdx.x < 32;
  if (threadIdx.x == 0) {
    ptx::mbarrier_init(&load_done, 1);
    ptx::mbarrier_init(&mma_done, 1);
    cutlass::arch::fence_barrier_init();
    ptx::mbarrier_arrive_expect_tx(&load_done, sizeof(a_buffer));
#pragma unroll
    for (int i = 0; i < kRhtCols / kRhtBoxCols; ++i) {
      ptx::cp_async_bulk_tensor_2d_global_to_shared(
          reinterpret_cast<uint64_t*>(a_buffer + i * kRhtBoxCols * kRhtRows),
          reinterpret_cast<const uint64_t*>(&input_map), col + i * kRhtBoxCols, row, &load_done);
    }
  }

  // Contiguous SMEM boxes cover all K before advancing M by 64. B is indexed
  // as (N,K) in CuTe, so the random sign acts on K, the input element.
  auto sA = cute::make_tensor(
      cute::make_smem_ptr(reinterpret_cast<Element*>(a_buffer)),
      cute::tile_to_shape(cute::UMMA::Layout_MN_SW128_Atom<Element>{}, TileShape{},
                          cute::Step<cute::_2, cute::_1>{}));
  auto sB = cute::make_tensor(
      cute::make_smem_ptr(reinterpret_cast<Element*>(b_buffer)),
      cute::tile_to_shape(cute::UMMA::Layout_MN_SW32_Atom<Element>{},
                          cute::Shape<cute::_16, cute::_16>{}));
#pragma unroll
  for (int i = 0; i < kDim * kDim; i += kRhtCols) {
    const int k = (i + threadIdx.x) / kDim;
    const int n = threadIdx.x % kDim;
    const bool negative = (__popc(k & n) ^ (sign_mask >> k)) & 1;
    sB(n, k) = Element(negative ? -k16x16HadamardScale : k16x16HadamardScale);
  }
  ptx::fence_proxy_async_shared_cta();
  cute::TMEM::Allocator1Sm allocator;
  if (mma_warp) {
    allocator.allocate(kRhtRows, &tmem_base);
    allocator.release_allocation_lock();
  }
  __syncthreads();

  if (mma_warp) {
    auto mma = cute::make_tiled_mma(cute::SM100_MMA_F16BF16_SS<
        Element, Element, float, kRhtCols, kDim, cute::UMMA::Major::MN, cute::UMMA::Major::MN>{});
    auto cta = mma.get_slice(0);
    auto a = cta.make_fragment_A(cta.partition_A(sA));
    auto b = cta.make_fragment_B(cta.partition_B(sB));
    auto acc = decltype(mma)::make_fragment_C(
        cute::partition_shape_C(mma, cute::Shape<cute::_128, cute::_16>{}));
    mma.accumulate_ = cute::UMMA::ScaleOut::Zero;
    ptx::mbarrier_wait_parity(&load_done, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
      acc.data() = tmem_base + i * kDim;
      cute::gemm(mma, a(cute::_, cute::_, i), b(cute::_, cute::_, 0), acc);
    }
    cutlass::arch::umma_arrive(&mma_done);
  }

  ptx::mbarrier_wait_parity(&mma_done, 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // Each warp reads its 32 TMEM lanes. One thread owns one complete output row.
  auto tile = cute::make_tensor(cute::make_tmem_ptr<float>(tmem_base), TileShape{},
                                cute::Stride<cute::TMEM::DP<float>, cute::_1>{});
  auto load = cute::make_tmem_copy(cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b64x{}, tile);
  auto thread_load = load.get_slice(threadIdx.x);
  auto coords = thread_load.partition_D(cute::make_identity_tensor(cute::shape(tile)));
  auto values = cute::make_tensor<float>(cute::shape(coords));
  cute::copy(load, thread_load.partition_S(tile), values);
  cutlass::arch::fence_view_async_tmem_load();
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (mma_warp) {
    allocator.free(tmem_base, kRhtRows);
  }

  // TMA zero-fills the last tile. The public API guarantees whole 16-element groups.
  const uint32_t out_row = col + threadIdx.x;
  if (out_row >= cols) return;
  auto* dst = reinterpret_cast<cute::uint256_t*>(
      output + static_cast<size_t>(out_row) * rows + row);
#pragma unroll
  for (int i = 0; i < kGroups; ++i) {
    if (row + i * kDim < rows) {
      uint32_t packed[kDim / 2];
#pragma unroll
      for (int p = 0; p < kDim / 2; ++p) {
        const int j = i * kDim + 2 * p;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
            : "=r"(packed[p])
            : "f"(values(j + 1)), "f"(values(j)));
      }
      cute::SM100_STORE_256bit_CACHE_NOALLOCATION::copy(
          packed[0], packed[1], packed[2], packed[3], packed[4], packed[5], packed[6], packed[7],
          dst[i]);
    }
  }
#else
  NVTE_DEVICE_ERROR("HadamardTransformKernelSm100 requires TCGEN05 support.");
#endif
}

}  // namespace
}  // namespace transformer_engine
#endif  // CUDA_VERSION >= 12080
#endif  // TRANSFORMER_ENGINE_HADAMARD_TRANSFORM_SM100_CUH_

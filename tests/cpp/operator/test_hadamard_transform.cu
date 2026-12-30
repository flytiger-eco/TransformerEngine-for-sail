/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <transformer_engine/hadamard_transform.h>

#include <bitset>
#include <vector>

#include "../test_common.h"

TEST(HadamardTransform, TransposedBfloat16) {
  if (test::getDeviceComputeCapability() < test::hopperComputeCapability) {
    GTEST_SKIP();
  }

  // Exercise both tails, a full tile, multiple CTAs and flattened leading dimensions.
  for (const auto& shape : std::vector<std::vector<size_t>>{
           {16, 16}, {64, 128}, {48, 256}, {128, 80}, {80, 144}, {3, 48, 272}}) {
    const size_t cols = shape.back();
    const size_t rows = test::product(shape) / cols;
    SCOPED_TRACE(::testing::PrintToString(shape));
    test::Tensor input("input", shape, transformer_engine::DType::kBFloat16);
    test::Tensor output("output", std::vector<size_t>{cols, rows},
                        transformer_engine::DType::kBFloat16);
    auto* x = input.rowwise_cpu_dptr<test::bf16>();
    // Exactly representable inputs and dot products, with BF16 rounding on output.
    for (size_t i = 0; i < rows * cols; ++i) {
      x[i] = __float2bfloat16_rn(static_cast<int>((i * 103 + i / 13) % 251) - 125);
    }
    input.from_cpu();

    for (int mask : {0, 0xffff, 0x8001, 0xd5f8}) {
      SCOPED_TRACE(mask);
      nvte_hadamard_transform(input.data(), output.data(), mask ^ 0x5a5a, mask, nullptr);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      output.to_cpu();
      const auto* y = output.rowwise_cpu_dptr<test::bf16>();
      for (size_t col = 0; col < cols; ++col) {
        for (size_t row = 0; row < rows; ++row) {
          float sum = 0;
          for (int k = 0; k < 16; ++k) {
            float val = __bfloat162float(x[(row / 16 * 16 + k) * cols + col]);
            if ((mask >> k) & 1) val = -val;
            sum += (std::bitset<4>(k & row).count() % 2) ? -val : val;
          }
          const float expected = __bfloat162float(__float2bfloat16_rn(sum * 0.25f));
          ASSERT_EQ(__bfloat162float(y[col * rows + row]), expected)
              << "col=" << col << ", row=" << row;
        }
      }
    }
  }
}

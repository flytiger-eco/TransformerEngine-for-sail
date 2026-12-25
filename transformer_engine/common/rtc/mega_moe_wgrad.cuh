/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#pragma once

#include "cutlass/gemm/kernel/nvte_grouped_gemm_traits.hpp"

namespace transformer_engine::rtc {

// Exchange one packed word between neighboring lanes to store each 8-byte span.
template <typename DefaultEpilogue, typename Element, int kTileM, bool Dense = false>
struct WgradRegisterEpilogue : DefaultEpilogue {
  template <class Shape, class Coord, class Acc, class Mma>
  CUTLASS_DEVICE static void store_full_tile(Element *dst, int m, int n, Shape shape, Coord coord,
                                             const Acc &acc, Mma mma, int tid) {
    using namespace cute;
    // The dense host admission verifies every expert destination and the full N tile.
    if (!Dense && (reinterpret_cast<uintptr_t>(dst) % 16 || n % 8)) {
      DefaultEpilogue::store_full_tile(dst, m, n, shape, coord, acc, mma, tid);
      return;
    }
    auto copy = make_tiled_copy_C(typename DefaultEpilogue::CopyAtomR2S{}, mma);
    // The C copy tile covers 32x64 elements for M128 and 64x64 for M256.
    // Both layouts give neighboring lanes the pairs needed for the same 8-byte store.
    using Copy = decltype(copy);
    using CopyM = Int<kTileM / 4>;
    using ThreadMap = Layout<cute::Shape<_4, _8, Int<kTileM / 64>, _4>,
                             Stride<Int<kTileM / 2>, _1, _16, Int<kTileM * 4>>>;
    using ValueMap = Layout<cute::Shape<_2, _2, _2>, Stride<CopyM, _8, Int<kTileM * 2>>>;
    constexpr auto tv = Copy::get_layoutD_TV();
    static_assert(Copy::AtomNumThr::value == 1 && Copy::AtomNumVal::value == 1 &&
                      is_same_v<typename Copy::Tiler_MN, cute::Shape<CopyM, _64>> &&
                      is_same_v<decltype(coalesce(get<0>(tv))), ThreadMap> &&
                      is_same_v<decltype(coalesce(get<1>(tv))), ValueMap>,
                  "Wgrad register exchange requires the native C-fragment layout");
    auto thread = copy.get_thread_slice(tid);
    auto regs = thread.retile_S(acc);
    auto index = thread.partition_D(make_identity_tensor(take<0, 2>(shape)));
    static_assert(decltype(size(regs))::value == 128 && decltype(size<0>(shape))::value == kTileM &&
                  decltype(size<1>(shape))::value == 256);
    auto *tile = dst + static_cast<int64_t>(get<0>(coord)) * kTileM * n +
                 static_cast<int64_t>(get<1>(coord)) * 256;
    // Visit the adjacent rows of each column stripe together on short
    // M128 gradients. The pairs and the per-lane conversion stay unchanged.
    constexpr bool striped = kTileM == 128;
    CUTLASS_PRAGMA_UNROLL
    for (int group = 0; group < size(regs) / 8; ++group) {
      CUTLASS_PRAGMA_UNROLL
      for (int part = 0; part < 2; ++part) {
        const int mrow = striped ? group % 2 : part;
        const int pos = group / 2 + part * 8;
        const int i = 8 * (striped ? pos % 4 * 4 + pos / 4 : group);
        uint32_t words[2];
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j != 2; ++j) {
          const int value = i + mrow * 2 + j * 4;
          cutlass::Array<float, 2> values;
          values[0] = regs(value);
          values[1] = regs(value + 1);
          auto pair = cutlass::NumericArrayConverter<Element, float, 2>{}(values);
          words[j] = __builtin_bit_cast(uint32_t, pair);
        }
        const bool odd = tid & 1;
        const uint32_t neighbor = __shfl_xor_sync(0xffffffffu, odd ? words[0] : words[1], 1);
        const auto addr = index(i + mrow * 2);
        const int row = get<0>(addr);
        const int col = get<1>(addr) + (tid & 1) * 6;
        *reinterpret_cast<uint2 *>(tile + static_cast<int64_t>(row) * n + col) =
            make_uint2(odd ? neighbor : words[0], odd ? words[1] : neighbor);
      }
    }
  }
};

}  // namespace transformer_engine::rtc

/*
 * K-grouped mainloop adapted from t-head/DeepGEMM-for-sail (MIT License).
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * Copyright (c) 2025 DeepSeek
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#pragma once

namespace transformer_engine::rtc {
// Full BF16 tiles. K == 0 denotes the device-sized TN reduction used for DW.
// Prefetch stages the next output tile during the last three K iterations.
// Device-sized reductions can end at any stage of the four-stage ring.
template <int M, int N, int K, bool ColB, bool Prefetch, int CStages = 0,
          bool StageOutput = false, class B, class Mma, class Acc, class LoadC = decltype(nullptr)>
__device__ __forceinline__ void bf16_mainloop(
    const B *x, const B *w, int mi, int ni, int k, Mma mma, Acc &acc, char *storage,
    bool first = true, const B *next_x = nullptr, const B *next_w = nullptr, int next_col = 0,
    int next_row = 0, int head = 0, LoadC load_c = nullptr) {
  constexpr bool DW = K == 0;
  static_assert(CStages == 0 || (DW && Prefetch && (CStages == 2 || CStages == 4)));
  constexpr int Stages = Prefetch ? 4 : 3;
  // For a staged epilogue, prefetch only A0 and B0. Rotate B0 to the last
  // slot so that six contiguous 32 KiB slots remain free between them.
  static_assert(!StageOutput || (!DW && Prefetch));
  auto b_slot = [](int i) { return StageOutput ? (i + 3) % 4 : i; };
  static_assert(DW || K % (64 * Stages) == 0);
  using namespace cute;
  using Arch = cutlass::arch::PPU0015;
  using BlockShape = Shape<Int<256>, Int<256>, Int<64>>;
  using OA = cutlass::gemm::config::DefaultGemm_AIU_Operand<Arch, B, DW, Int<256>, Int<64>, false>;
  using OB = cutlass::gemm::config::DefaultGemm_AIU_Operand<Arch, B, ColB, Int<256>, Int<64>, true>;
  using TA = typename OA::GmemTiledCopy::Tiler_MN;
  using TB = typename OB::GmemTiledCopy::Tiler_MN;
  using SA = decltype(tile_to_shape(typename OA::SmemLayoutAtom{}, Shape<Int<256>, Int<64>, Int<Stages>>{}));
  using SB = decltype(tile_to_shape(typename OB::SmemLayoutAtom{}, Shape<Int<256>, Int<64>, Int<Stages>>{}));
  static_assert(cosize_v<SA> * sizeof(B) + cosize_v<SB> * sizeof(B) <= Stages * 65536);
  const int tid = threadIdx.x;
  int warp = cutlass::canonical_warp_idx_sync();
  typename OA::GmemTiledCopy copy_a;
  typename OB::GmemTiledCopy copy_b;
  auto da = make_stride(Int<DW ? 1 : K>{}, Int<DW ? M : 1>{});
  auto db = make_stride(Int<ColB ? 1 : K>{}, Int<ColB ? N : 1>{});
  copy_a.desc_.template init<B, DW, get<0>(TA{}), get<1>(TA{})>(nullptr, M, k, da);
  copy_b.desc_.template init<B, ColB, get<0>(TB{}), get<1>(TB{})>(nullptr, N, k, db);
  auto sa = make_tensor(make_smem_ptr(reinterpret_cast<B *>(storage)), SA{});
  auto sb = make_tensor(make_smem_ptr(reinterpret_cast<B *>(storage) + cosize_v<SA>), SB{});
  auto ca = copy_a.get_slice(tid);
  auto cb = copy_b.get_slice(tid);
  auto dst_a = ca.partition_D(sa);
  auto dst_b = cb.partition_D(sb);
  auto a = make_tensor(make_gmem_ptr(x), make_shape(Int<M>{}, k), da);
  auto b = make_tensor(make_gmem_ptr(w), make_shape(Int<N>{}, k), db);
  auto coordinate = make_coord(mi, ni, _, 0);
  auto ga = local_tile(make_mix_tensor_like(a), BlockShape{}, take<0, 3>(coordinate),
                       Step<_1, Underscore, _1>{});
  auto gb = local_tile(make_mix_tensor_like(b), BlockShape{}, take<0, 3>(coordinate),
                       Step<Underscore, _1, _1>{});
  auto src_a = ca.partition_S(ga);
  auto src_b = cb.partition_S(gb);
  auto lane = mma.get_thread_slice(tid);
  auto ra = lane.partition_fragment_A(sa(_, _, 0));
  auto rb = lane.partition_fragment_B(sb(_, _, 0));
  auto load_a = make_tiled_copy_A(typename OA::SmemCopyAtom{}, mma);
  auto load_b = make_tiled_copy_B(typename OB::SmemCopyAtom{}, mma);
  auto la = load_a.get_thread_slice(warp * 32);
  auto lb = load_b.get_thread_slice(warp * 32);
  auto sra = la.partition_S(make_mix_tensor_like(sa));
  auto srb = lb.partition_S(make_mix_tensor_like(sb));
  auto rva = la.retile_D(ra);
  auto rvb = lb.retile_D(rb);
  constexpr int fragments = decltype(size<2>(rva))::value;
  constexpr int atoms = decltype(size<2>(ra))::value / fragments;
  CUTE_STATIC_ASSERT_V(size<2>(rva) == size<2>(rvb));
  int tile = 0, remaining = k / 64;
  CUTLASS_PRAGMA_UNROLL
  for (int stage = 0; stage < Stages - 1; ++stage) {
    // After loading C, BF16 retains one prefetched K tile, FP32 none.
    if (first || (StageOutput ? stage >= 1 : stage + CStages >= Stages - 1)) {
      const int slot = CStages ? (head + stage) % Stages : stage;
      copy_aiu<false>(copy_a, src_a(_, _, _, tile), dst_a(_, _, _, slot),
                       copy_b, src_b(_, _, _, tile), dst_b(_, _, _, b_slot(slot)), warp);
      cp_async_fence();
    }
    ++tile;
    --remaining;
  }
  clear(acc);
  int read = head, write = head ? head - 1 : Stages - 1;
  auto next_a = sra(_, _, _, read);
  auto next_b = srb(_, _, _, b_slot(read));
  cp_async_wait<Stages - 2>();
  __syncthreads();
  copy(load_a, next_a(_, _, Int<0>{}), rva(_, _, Int<0>{}));
  copy(load_b, next_b(_, _, Int<0>{}), rvb(_, _, Int<0>{}));
  auto compute_tile = [&](const auto &input_a, const auto &input_b, int phase = -1) {
    for_each(make_int_sequence<fragments>{}, [&](auto fragment) {
      if (fragment == fragments - 1) {
        next_a = sra(_, _, _, read);
        next_b = srb(_, _, _, b_slot(read));
        cp_async_wait<Stages - 2>();
        __syncthreads();
      }
      // DW reads both operands across the reduction dimension. Start the
      // next transfer after the first MMA to overlap it with the remaining fragments.
      constexpr bool late_refill = DW && Prefetch;
      auto refill = [&] {
        if constexpr (CStages != 0) {
          if (phase >= 0 && phase < CStages) load_c(phase);
        }
        if (StageOutput ? phase < 1 : (phase < 0 || phase >= CStages)) {
          if (Prefetch || remaining > 0)
            copy_aiu<false>(copy_a, input_a(_, _, _, tile), dst_a(_, _, _, write),
                             copy_b, input_b(_, _, _, tile), dst_b(_, _, _, b_slot(write)), warp);
          ++tile;
        }
        cp_async_fence();
        --remaining;
        write = read;
        ++read;
        read = read == Stages ? 0 : read;
      };
      if (fragment == 0 && !late_refill) refill();
      const auto next = (fragment + Int<1>{}) % Int<fragments>{};
      copy(load_a, next_a(_, _, next), rva(_, _, next));
      copy(load_b, next_b(_, _, next), rvb(_, _, next));
      CUTLASS_PRAGMA_UNROLL
      for (int atom = 0; atom < atoms; ++atom) {
        const auto index = fragment * atoms + atom;
        gemm(mma, acc, ra(_, _, index), rb(_, _, index), acc);
      }
      if (fragment == 0 && late_refill) refill();
    });
  };

  if constexpr (!Prefetch) {
    compute_tile(src_a, src_b);
    CUTLASS_PRAGMA_NO_UNROLL
    while (remaining > -2) compute_tile(src_a, src_b);
    cp_async_wait<0>();
    __syncthreads();
  } else {
    if constexpr (DW) {
      CUTLASS_PRAGMA_NO_UNROLL
      while (remaining > 0) compute_tile(src_a, src_b);
    } else {
      // The prologue fills three stages. Peel the odd prefix so the
      // steady loop can advance two stages at a time without a tail.
      constexpr int steps = K / 64 - (Stages - 1);
      constexpr int prefix = K <= 3584 ? 3 : 1;
      static_assert(steps >= prefix && (steps - prefix) % 2 == 0);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < prefix; ++i) compute_tile(src_a, src_b);
      CUTLASS_PRAGMA_NO_UNROLL
      for (int i = prefix; i < steps; i += 2) {
        compute_tile(src_a, src_b);
        compute_tile(src_a, src_b);
      }
    }
    auto a2 = make_tensor(make_gmem_ptr(next_x), make_shape(Int<M>{}, k), da);
    auto b2 = make_tensor(make_gmem_ptr(next_w), make_shape(Int<N>{}, k), db);
    auto c2 = make_coord(next_row, next_col, _, 0);
    auto ga2 = local_tile(make_mix_tensor_like(a2), BlockShape{}, take<0, 3>(c2),
                          Step<_1, Underscore, _1>{});
    auto gb2 = local_tile(make_mix_tensor_like(b2), BlockShape{}, take<0, 3>(c2),
                          Step<Underscore, _1, _1>{});
    auto src_a2 = ca.partition_S(ga2);
    auto src_b2 = cb.partition_S(gb2);
    tile = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int drain = 0; drain < Stages - 1; ++drain) compute_tile(src_a2, src_b2, drain);
  }
}
}  // namespace transformer_engine::rtc

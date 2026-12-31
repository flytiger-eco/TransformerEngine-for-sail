// ===========================================================================
// NVTE actlize overlay copy -- maintained in TransformerEngine, NOT in
// 3rdparty/actlize (which stays at pristine upstream v1.0.0, commit 664f5c19).
//
// This file carries the RTC grouped-GEMM mainloop optimizations maintained by
// TransformerEngine, already cudafy-converted to the CUDA form. It wins include
// resolution over the submodule copy because the overlay include dir precedes
// 3rdparty/actlize/include in every -I list (host nvcc build and runtime NVRTC
// alike).
//
// Maintenance: when actlize upstream changes these files, port the delta
// here by hand. Do NOT edit the submodule copy -- it will be overwritten.
// ===========================================================================
/***************************************************************************************************
 * Copyright (c) 2023 - 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

#include "cutlass/cutlass.h"
#include "cute/ppu_util.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"

#include "cute/algorithm/functional.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/tensor_predicate.hpp"
#include "cute/numeric/arithmetic_tuple.hpp"

#include "cutlass/gemm/collective/collective_mma.hpp"

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass::gemm::collective {
using namespace cute;


/////////////////////////////////////////////////////////////////////////////////////////////////

template <
  typename Arch,
  int Stages,
  class TileShape_,
  class ElementA_,
  class StrideA_,
  class ElementB_,
  class StrideB_,
  class TiledMma_,
  class GmemTiledCopyA_,
  class SmemLayoutAtomA_,
  class SmemCopyAtomA_,
  class TransformA_,
  class GmemTiledCopyB_,
  class SmemLayoutAtomB_,
  class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
    Arch,
    MainloopPPUAiuBatchArray<Stages>,
    TileShape_,
    ElementA_,
    StrideA_,
    ElementB_,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_>
{
  //
  // Type Aliases
  //
  using DispatchPolicy = MainloopPPUAiuBatchArray<Stages>;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using InternalStrideA = cute::remove_pointer_t<StrideA>;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using InternalStrideB = cute::remove_pointer_t<StrideB>;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = Arch;

  static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

  static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

  struct SharedStorage
  {
    cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_a;
    cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_b;
  };

  static constexpr bool IsGroupedGemmKernel = !cute::is_same_v<InternalStrideA, StrideA>;

  // Host side kernel arguments
  struct Arguments {
    ElementA const** ptr_A;
    StrideA dA;
    ElementB const** ptr_B;
    StrideB dB;
  };

  // Device side kernel params
  using Params = Arguments;

  // put gmem_tiled_copy here and copy desc in kernel to simplify rtc usage
  GmemTiledCopyA gmem_tiled_copy_A;
  GmemTiledCopyB gmem_tiled_copy_B;

  //
  // Methods
  //

  template <class ProblemShape>
  CUTLASS_DEVICE
  CollectiveMma(Params params, ProblemShape problem_shape_MNK, int32_t l_idx=0)
      : CollectiveMma(problem_shape_MNK, get_ab_stride<IsGroupedGemmKernel>()(params.dA, l_idx),
                      get_ab_stride<IsGroupedGemmKernel>()(params.dB, l_idx)) {}

  template <class ProblemShape>
  CUTLASS_DEVICE CollectiveMma(ProblemShape problem_shape_MNK,
                               InternalStrideA strideA, InternalStrideB strideB) {
    auto M = get<0>(problem_shape_MNK);
    auto N = get<1>(problem_shape_MNK);
    auto K = get<2>(problem_shape_MNK);
    static constexpr bool TransA = is_static<decltype(get<1>(strideA))>::value ? false : true;
    static constexpr bool TransB = is_static<decltype(get<1>(strideB))>::value ? false : true;

    using TilerA = typename GmemTiledCopyA::Tiler_MN;
    using TilerB = typename GmemTiledCopyB::Tiler_MN;

    gmem_tiled_copy_A.desc_.template init<ElementA, TransA, get<0>(TilerA{}), get<1>(TilerA{})>(nullptr, M, K, strideA);
    gmem_tiled_copy_B.desc_.template init<ElementB, TransB, get<0>(TilerB{}), get<1>(TilerB{})>(nullptr, N, K, strideB);
  };

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(ProblemShape const& _, Arguments const& args, void* workspace) {
    (void) workspace;
    return args;
  }

  template <class ProblemShape>
  static size_t
  get_workspace_size(ProblemShape const& problem_shape, Arguments const& args, int cu_count) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status
  initialize_workspace(ProblemShape const& problem_shape, Arguments const& args, void* workspace, cudaStream_t stream) {
    return cutlass::Status::kSuccess;
  }

  struct NoPrefetch {};

  /// Perform a collective-scoped matrix multiply-accumulate.
  // A split CTA may reserve some warps for the previous tile's epilogue.
  // A zero count retains the CTA-wide barriers of a regular collective.
  template <int MmaThreads = 0, bool IssueEarly = false, bool SingleIssuer = false,
            bool StageOutput = false,
            class FrgTensorD, class TensorA, class TensorB, class FrgTensorC, class KTileIterator,
            class ResidueMNK, class Next = NoPrefetch,
            class LoadC = decltype(nullptr), int CStages = 0>
  CUTLASS_DEVICE void operator()(FrgTensorD& accum, TensorA gA, TensorB gB,
                                 FrgTensorC const& src_accum, KTileIterator k_tile_iter,
                                 int k_tile_count, ResidueMNK residue_mnk, int thread_idx,
                                 char* smem_buf, Next successor = {}, int* ring = nullptr,
                                 bool preloaded = false, bool has_next = false,
                                 LoadC load_c = nullptr, cute::Int<CStages> = {}) {
    using namespace cute;

    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(rank(SmemLayoutA{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
    static_assert(rank(SmemLayoutB{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
    // A linked stream can request separate issuers even on square tiles.
    constexpr bool linked = !cute::is_same_v<Next, NoPrefetch>;
    static constexpr int WARP_NUM = cute::size(TiledMma{}) / 32;
    static constexpr bool square = size<0>(TileShape{}) == 256 && size<1>(TileShape{}) == 256;
    static constexpr bool nt =
        is_same_v<StrideA, cutlass::detail::TagToStrideA_t<layout::ColumnMajor>> &&
        is_same_v<StrideB, cutlass::detail::TagToStrideB_t<layout::RowMajor>>;
    static constexpr bool SplitAIU = WARP_NUM >= 2 && !SingleIssuer && (linked || !square || nt);

    auto sync_mma = []() {
      if constexpr (MmaThreads > 0) {
        static_assert(MmaThreads == WARP_NUM * 32);
        __barrier_sync_count(1, MmaThreads);
      } else {
        __syncthreads();
      }
    };
    int warp_idx = canonical_warp_idx_sync();

    // Construct shared memory tiles
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

    CUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                          // BLK_M
    CUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                          // BLK_N
    CUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));        // PIPE
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));        // PIPE

    // Partition the copying of A and B tiles across the threads
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

    Tensor tAgA = gmem_thr_copy_A.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = gmem_thr_copy_B.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

    // Integer k-tile index (DeepGemm-style): slicing the source tile with a
    // plain int keeps the per-k-tile gmem bookkeeping on the scalar pipe
    // instead of re-deriving per-lane addresses from the coord iterator.
    (void) k_tile_iter;
    (void) residue_mnk;
    int k_tile = 0;
    // With row-major A, reserve a slot to issue the next loads before the CTA
    // waits. Column-major A benefits from prefilling all three stages.
#if NVTE_GG_COMMON_K && NVTE_GG_N_EXPAND != 4 && NVTE_GG_ARCH == 89 && !NVTE_GG_TRANS_A
    constexpr bool early_issue =
        IssueEarly || (DispatchPolicy::Stages == 3 && size<2>(TileShape{}) == 64);
#else
    // A ragged reduction may explicitly opt in when a spare stage is available.
    constexpr bool early_issue = IssueEarly;
#endif
    constexpr int prefill = early_issue ? DispatchPolicy::Stages - 1 : DispatchPolicy::Stages;
    static_assert(!linked || (early_issue && (Stages == 3 || Stages == 4)));
    static_assert(!CStages || (linked && Stages == 4 && !StageOutput &&
                                (CStages == 2 || CStages == 4)));
    // A staged epilogue uses the middle of the ring. Keep just A0 and B0
    // at its two ends. An accumulating DW spends some drain slots loading C.
    constexpr int retained = StageOutput ? 1 : CStages < prefill ? prefill - CStages : 0;
    auto b_slot = [](int i) { return StageOutput ? (i + Stages - 1) % Stages : i; };
    const int base = linked ? *ring : 0;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < prefill; ++i) {
      if (!linked || !preloaded || i >= retained) {
        const int slot = CStages ? (base + i) % Stages : i;
        if (k_tile_count > 0) {
          copy_aiu<SplitAIU>(gmem_tiled_copy_A, tAgA(_, _, _, k_tile), tAsA(_, _, _, slot),
                             gmem_tiled_copy_B, tBgB(_, _, _, k_tile), tBsB(_, _, _, b_slot(slot)),
                             warp_idx);
        }
        cp_async_fence();
      }
      --k_tile_count;
      ++k_tile;
    }

    //
    // MMA Atom partitioning
    //

    // Tile MMA compute thread partitions and allocate accumulators
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));                     // (MMA,MMA_M,MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));                     // (MMA,MMA_N,MMA_K)

    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(src_accum));                 // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(src_accum));                 // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                      // MMA_K

    //
    // Copy Atom retiling
    //

    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
    Tensor tCsA            = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));                  // (CPY,CPY_M,CPY_K,PIPE)
    Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA);                   // (CPY,CPY_M,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // CPY_M
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));            // CPY_K

    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
    Tensor tCsB            = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));                  // (CPY,CPY_N,CPY_K,PIPE)
    Tensor tCrB_copy_view  = smem_thr_copy_B.retile_D(tCrB);                   // (CPY,CPY_N,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // CPY_N
    CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));            // CPY_K

    //
    // PIPELINED MAIN LOOP
    //

    // Current pipe index in smem to read from
    int smem_pipe_read = base;
    // Current pipe index in smem to write to
    int smem_pipe_write = early_issue ? (base == 0 ? prefill : base - 1) : base;

    Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
    Tensor tCsB_p = tCsB(_,_,_,b_slot(smem_pipe_read));

    // Size of the register pipeline
    auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
    auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);

    // Only the first tile must be ready for the initial register load.
    if (!linked || !preloaded || retained < prefill) {
      cp_async_wait<prefill - 1>();
      sync_mma();
    }

    // Prefetch the first rmem from the first k-tile
    copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
    copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));


    // All warps have fetched the last fragment of this stage at this K block.
    // With K_BLOCK_MAX == 1 the single k_block doubles as the issue point
    // (K_BLOCK_MAX - 2 would never match and the loop would never advance).
    constexpr int K_ISSUE_BLOCK = (K_BLOCK_MAX == 1) ? 0 : K_BLOCK_MAX - 2;

    auto issue_next = [&](auto steady) {
      if (steady || k_tile_count > 0) {
        copy_aiu<SplitAIU>(
          gmem_tiled_copy_A, tAgA(_,_,_,k_tile), tAsA(_,_,_,smem_pipe_write),
          gmem_tiled_copy_B, tBgB(_,_,_,k_tile), tBsB(_,_,_,b_slot(smem_pipe_write)),
          warp_idx
        );
      } else if constexpr (linked) {
        const int phase = -k_tile_count;
        if constexpr (CStages) {
          if (phase < CStages) load_c(phase);
        }
        if (has_next && phase >= CStages && phase < CStages + retained) {
          auto sa = gmem_thr_copy_A.partition_S(successor.a);
          auto sb = gmem_thr_copy_B.partition_S(successor.b);
          copy_aiu<SplitAIU>(successor.loop.gmem_tiled_copy_A, sa(_, _, _, phase - CStages),
                             tAsA(_, _, _, smem_pipe_write), successor.loop.gmem_tiled_copy_B,
                             sb(_, _, _, phase - CStages), tBsB(_, _, _, b_slot(smem_pipe_write)),
                             warp_idx);
        }
      }
      cp_async_fence();
    };

#if NVTE_MOE_STREAM_WGRAD || NVTE_MOE_DW_PREFETCH
    constexpr bool streaming = linked;
#else
    constexpr bool streaming = false;
#endif
    auto process_kblock_iterations = [&](auto k_block, auto steady) {
      if constexpr (early_issue && !streaming) {
        if (k_block == 0) issue_next(steady);
      }
      // At the last k_block of this tile the next register block (0) belongs to
      // the next smem tile: re-slice the read view before the next prefetch.
      if (k_block == K_BLOCK_MAX - 1) {
        // Slice the smem_pipe_read smem
        tCsA_p = tCsA(_,_,_,smem_pipe_read);
        tCsB_p = tCsB(_,_,_,b_slot(smem_pipe_read));
      }

      // Skip the smem->regs prefetch of the last k_block of the last k-tile:
      // no consumer is left for it.
      bool is_last_k_block = !steady && (k_block == K_BLOCK_MAX - 1) && (k_tile_count == -prefill);
      if (!is_last_k_block) {
        if constexpr (K_BLOCK_MAX == 1) {
          // Single k_block per tile: the tile about to be prefetched was
          // issued in the previous iteration, wait for it first.
          cp_async_wait<DispatchPolicy::Stages-2>();
          sync_mma();
        }
        // Load A, B shmem->regs for k_block+1
        auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;  // static
        copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
        copy(smem_tiled_copy_B, tCsB_p(_,_,k_block_next), tCrB_copy_view(_,_,k_block_next));
      }

      CUTLASS_PRAGMA_UNROLL
      for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
        auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
        // Transform before compute
        cute::transform(tCrA(_,_,atom_idx), TransformA{});
        cute::transform(tCrB(_,_,atom_idx), TransformB{});
        // gemm for one tiled_mma atom on K
        cute::gemm(tiled_mma, accum, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), src_accum);
      }

      // Make the next read stage visible before any warp fetches from it.
      // All warps have finished reading the old stage when this barrier retires.
      if constexpr (streaming) {
        if (k_block == 0) issue_next(steady);
      }
      if (k_block == K_ISSUE_BLOCK) {
        // Commit the smem for smem_pipe_read
        cp_async_wait<DispatchPolicy::Stages-2>();
        sync_mma();

        if constexpr (!early_issue) issue_next(steady);
        // Advance the tile
        --k_tile_count;
        ++k_tile;

        // Advance the pipes
        if constexpr (early_issue) smem_pipe_write = smem_pipe_read;
        ++smem_pipe_read;
        smem_pipe_read = (smem_pipe_read == DispatchPolicy::Stages) ? 0 : smem_pipe_read;
        if constexpr (!early_issue) smem_pipe_write = smem_pipe_read;
      }
    };

    auto run_tile = [&](auto steady) {
      for_each(make_int_sequence<K_BLOCK_MAX>{},
               [&](auto k_block) { process_kblock_iterations(k_block, steady); });
    };
    if constexpr (streaming) {
      // Four-stage reductions may have only the prefetched tiles.
      if constexpr (Stages == 3) run_tile(cute::true_type{});
      CUTLASS_PRAGMA_NO_UNROLL
      while (k_tile_count > 0) run_tile(cute::true_type{});
      // Drain while issuing transfers for the successor or the accumulator.
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < prefill; ++i) run_tile(cute::false_type{});
    } else {
      run_tile(cute::false_type{});
#if NVTE_GG_COMMON_K
#pragma unroll 3
#else
      CUTLASS_PRAGMA_NO_UNROLL
#endif
      while (k_tile_count > -prefill) run_tile(cute::false_type{});
    }

    if constexpr (linked) *ring = (smem_pipe_read + CStages) % Stages;
    // no need sync after remove useless AIU load
    // cp_async_wait<0>();
    // __syncthreads();
  }
  // Keep the K pipeline active across adjacent N tiles.
  template <bool ShortReduction = false, bool StageOutput = false, class Acc, class TensorA, class TensorB, class AfterNTile>
  CUTLASS_DEVICE void compute_nexpand(Acc& accum, TensorA gA, TensorB gB,
                                      int k_tiles_per_n, int thread_idx, char* smem_buf,
                                      AfterNTile&& after_n_tile, int n_tile_start, int columns = 4) {
    constexpr bool persistent_tile =
        (DispatchPolicy::Stages == 3 && size<0>(TileShape{}) == 256) ||
        (DispatchPolicy::Stages == 2 && size<0>(TileShape{}) == 128 && size<1>(TileShape{}) == 256);
    static_assert(persistent_tile && (size<1>(TileShape{}) == 128 || size<1>(TileShape{}) == 256) &&
                  size<2>(TileShape{}) == 64);
    static_assert(is_rmem<Acc>::value);
    int warp_idx = canonical_warp_idx_sync();
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{});
    auto gmem_thr_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto gmem_thr_B = gmem_tiled_copy_B.get_slice(thread_idx);
    Tensor tAgA = gmem_thr_A.partition_S(gA);
    Tensor tAsA = gmem_thr_A.partition_D(sA);
    Tensor tBgB = gmem_thr_B.partition_S(gB);
    Tensor tBsB = gmem_thr_B.partition_D(sB);
    int remaining = columns * k_tiles_per_n;
    int load_k = 0, load_n = 0;
    auto issue_stage = [&](int pipe, auto initial_full_tile) {
      auto issue_load = [&]() {
        if constexpr (ShortReduction) {
          static_assert(DispatchPolicy::Stages == 2);
          // A is invariant across columns. For one or two K tiles the prologue
          // populates every stage with the exact A tile needed on every reuse.
          if (warp_idx == 0) {
            if (decltype(initial_full_tile)::value || k_tiles_per_n > 2)
              copy(gmem_tiled_copy_A, tAgA(_,_,_,load_k), tAsA(_,_,_,pipe));
          } else if (warp_idx == 1) {
            copy(gmem_tiled_copy_B, tBgB(_,_,_,n_tile_start + load_n,load_k), tBsB(_,_,_,pipe));
          }
        } else {
          copy_aiu<true>(
              gmem_tiled_copy_A, tAgA(_,_,_,load_k), tAsA(_,_,_,pipe),
              gmem_tiled_copy_B, tBgB(_,_,_,n_tile_start + load_n,load_k),
              tBsB(_,_,_,pipe), warp_idx);
        }
        if (++load_k == k_tiles_per_n) { load_k = 0; ++load_n; }
      };
      if constexpr (decltype(initial_full_tile)::value) issue_load();
      else if (remaining > 0) issue_load();
      // Commit empty groups during the final drain to keep waits and fences paired.
      cp_async_fence();
      --remaining;
    };
    CUTLASS_PRAGMA_UNROLL
    for (int pipe = 0; pipe < DispatchPolicy::Stages; ++pipe) issue_stage(pipe, cute::true_type{});

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));
    auto smem_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto smem_thr_A = smem_copy_A.get_thread_slice(warp_idx * 32);
    auto smem_thr_B = smem_copy_B.get_thread_slice(warp_idx * 32);
    Tensor tCsA = smem_thr_A.partition_S(make_mix_tensor_like(sA));
    Tensor tCsB = smem_thr_B.partition_S(make_mix_tensor_like(sB));
    Tensor tCrA_view = smem_thr_A.retile_D(tCrA);
    Tensor tCrB_view = smem_thr_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<2>(tCrA_view) == size<2>(tCrB_view));
    auto K_BLOCK_MAX = size<2>(tCrA_view);
    auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_view);
    constexpr int K_ISSUE_BLOCK = K_BLOCK_MAX == 1 ? 0 : K_BLOCK_MAX - 2;
    int read_pipe = 0;
    Tensor tCsA_p = tCsA(_,_,_,read_pipe);
    Tensor tCsB_p = tCsB(_,_,_,read_pipe);
    cp_async_wait<DispatchPolicy::Stages-1>();
    __syncthreads();
    copy(smem_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_view(_,_,Int<0>{}));
    copy(smem_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_view(_,_,Int<0>{}));

    int consumed_k = 0, consumed_n = 0;
    int epilogue_stages[2] = {};
    // Keep the next B fragment ready across the MMA. Short FC2 gradients
    // with nine output tiles defer A until the current operand is consumed.
#if NVTE_MOE_WGRAD_M128 && NVTE_MOE_COMMON_N == 2304 && NVTE_MOE_WEIGHT_ROWS == 5120
    constexpr bool late_a = ShortReduction;
#else
    constexpr bool late_a = false;
#endif
    auto process_kblock = [&](auto k_block) {
      if (k_block == K_BLOCK_MAX - 1) {
        tCsA_p = tCsA(_,_,_,read_pipe);
        tCsB_p = tCsB(_,_,_,read_pipe);
      }
      bool last = k_block == K_BLOCK_MAX - 1 && remaining == -DispatchPolicy::Stages;
      auto load_next = [&]() {
        if (!last) {
          if constexpr (ShortReduction) {
            static_assert(K_BLOCK_MAX > 1 && !StageOutput);
            if (k_block == K_BLOCK_MAX - 1) {
              cp_async_wait<1>();
              __syncthreads();
            }
          } else if constexpr (K_BLOCK_MAX == 1) {
            cp_async_wait<DispatchPolicy::Stages - 2>();
            __syncthreads();
          }
          auto next = (k_block + Int<1>{}) % K_BLOCK_MAX;
          if constexpr (!late_a) copy(smem_copy_A, tCsA_p(_, _, next), tCrA_view(_, _, next));
          copy(smem_copy_B, tCsB_p(_, _, next), tCrB_view(_, _, next));
        }
      };
      if constexpr (!StageOutput || K_BLOCK_MAX == 1) load_next();
      CUTLASS_PRAGMA_UNROLL
      for (int atom = 0; atom < K_ATOM_PER_COPY; ++atom) {
        auto idx = k_block * K_ATOM_PER_COPY + atom;
        cute::transform(tCrA(_,_,idx), TransformA{});
        cute::transform(tCrB(_,_,idx), TransformB{});
        cute::gemm(tiled_mma, accum, tCrA(_,_,idx), tCrB(_,_,idx), accum);
      }
      if constexpr (late_a) {
        if (!last) {
          auto next = (k_block + Int<1>{}) % K_BLOCK_MAX;
          copy(smem_copy_A, tCsA_p(_, _, next), tCrA_view(_, _, next));
        }
      }
      if constexpr (StageOutput && K_BLOCK_MAX > 1) load_next();
      if (k_block == K_ISSUE_BLOCK) {
        if constexpr (!ShortReduction) cp_async_wait<DispatchPolicy::Stages-2>();
        __syncthreads();
        if constexpr (StageOutput) {
          if (consumed_k + 2 >= k_tiles_per_n) {
            const int half = consumed_k + 2 - k_tiles_per_n;
            epilogue_stages[half] = read_pipe;
            auto a = sA(_, _, read_pipe);
            auto b = sB(_, _, read_pipe);
            after_n_tile(consumed_n, half, raw_pointer_cast(a.data()), raw_pointer_cast(b.data()),
                         raw_pointer_cast(a.data()), raw_pointer_cast(b.data()));
            cp_async_fence();
          } else {
            issue_stage(read_pipe, cute::false_type{});
          }
        } else {
          issue_stage(read_pipe, cute::false_type{});
        }
        if (++read_pipe == DispatchPolicy::Stages) read_pipe = 0;
      }
    };
    auto finish_n_tile = [&]() {
      if (++consumed_k == k_tiles_per_n) {
        // 下一列已经在飞；回调写回/初始化策略不改变 A/B stage 指针。
        if constexpr (StageOutput) {
          // The two retired A/B stages hold four quarters of the old BF16 gradient.
          cp_async_wait<0>();
          __syncthreads();
          auto a0 = sA(_, _, epilogue_stages[0]);
          auto b0 = sB(_, _, epilogue_stages[0]);
          auto a1 = sA(_, _, epilogue_stages[1]);
          auto b1 = sB(_, _, epilogue_stages[1]);
          after_n_tile(consumed_n++, 2, raw_pointer_cast(a0.data()), raw_pointer_cast(b0.data()),
                       raw_pointer_cast(a1.data()), raw_pointer_cast(b1.data()));
          __syncthreads();
          issue_stage(epilogue_stages[0], cute::false_type{});
          issue_stage(epilogue_stages[1], cute::false_type{});
        } else {
          after_n_tile(consumed_n++);
        }
        consumed_k = 0;
      }
    };
    // Short reductions already have both operands in flight. Keep the first
    // iteration in the loop to reduce the instruction footprint of the epilogue.
    if constexpr (!ShortReduction) {
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) { process_kblock(k_block); });
      finish_n_tile();
    }
#if NVTE_GG_COMMON_K
    #pragma unroll 3
#else
    CUTLASS_PRAGMA_NO_UNROLL
#endif
    while (remaining > -DispatchPolicy::Stages) {
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
        process_kblock(k_block);
      });
      finish_n_tile();
    }
  }
};

// Specialization for stage=1
template <
  typename Arch,
  class TileShape_,
  class ElementA_,
  class StrideA_,
  class ElementB_,
  class StrideB_,
  class TiledMma_,
  class GmemTiledCopyA_,
  class SmemLayoutAtomA_,
  class SmemCopyAtomA_,
  class TransformA_,
  class GmemTiledCopyB_,
  class SmemLayoutAtomB_,
  class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
    Arch,
    MainloopPPUAiuBatchArray<1>,
    TileShape_,
    ElementA_,
    StrideA_,
    ElementB_,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_>
{
  //
  // Type Aliases
  //
  using DispatchPolicy = MainloopPPUAiuBatchArray<1>;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using InternalStrideA = cute::remove_pointer_t<StrideA>;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using InternalStrideB = cute::remove_pointer_t<StrideB>;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = Arch;

  static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

  static_assert(DispatchPolicy::Stages == 1, "CpAsync mainloop must be 1 stage in the pipeline.");

  struct SharedStorage
  {
    cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_a;
    cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_b;
  };

  static constexpr bool IsGroupedGemmKernel = !cute::is_same_v<InternalStrideA, StrideA>;

  // Host side kernel arguments
  struct Arguments {
    ElementA const** ptr_A;
    StrideA dA;
    ElementB const** ptr_B;
    StrideB dB;
  };

  // Device side kernel params
  using Params = Arguments;

  // put gmem_tiled_copy here and copy desc in kernel to simplify rtc usage
  GmemTiledCopyA gmem_tiled_copy_A;
  GmemTiledCopyB gmem_tiled_copy_B;

  //
  // Methods
  //

  template <class ProblemShape>
  CUTLASS_DEVICE
  CollectiveMma(Params params, ProblemShape problem_shape_MNK, int32_t l_idx=0) {
    auto M = get<0>(problem_shape_MNK);
    auto N = get<1>(problem_shape_MNK);
    auto K = get<2>(problem_shape_MNK);

    auto strideA = get_ab_stride<IsGroupedGemmKernel>()(params.dA, l_idx);
    auto strideB = get_ab_stride<IsGroupedGemmKernel>()(params.dB, l_idx);
    static constexpr bool TransA = is_static<decltype(get<1>(strideA))>::value ? false : true;
    static constexpr bool TransB = is_static<decltype(get<1>(strideB))>::value ? false : true;

    using TilerA = typename GmemTiledCopyA::Tiler_MN;
    using TilerB = typename GmemTiledCopyB::Tiler_MN;

    gmem_tiled_copy_A.desc_.template init<ElementA, TransA, get<0>(TilerA{}), get<1>(TilerA{})>(nullptr, M, K, strideA);
    gmem_tiled_copy_B.desc_.template init<ElementB, TransB, get<0>(TilerB{}), get<1>(TilerB{})>(nullptr, N, K, strideB);
  };

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(ProblemShape const& _, Arguments const& args, void* workspace) {
    (void) workspace;
    return args;
  }

  template <class ProblemShape>
  static size_t
  get_workspace_size(ProblemShape const& problem_shape, Arguments const& args, int cu_count) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status
  initialize_workspace(ProblemShape const& problem_shape, Arguments const& args, void* workspace, cudaStream_t stream) {
    return cutlass::Status::kSuccess;
  }

  /// Perform a collective-scoped matrix multiply-accumulate.
  template <
    class FrgTensorD,
    class TensorA,
    class TensorB,
    class FrgTensorC,
    class KTileIterator,
    class ResidueMNK
  >
  CUTLASS_DEVICE void
  operator() (
      FrgTensorD &accum,
      TensorA gA,
      TensorB gB,
      FrgTensorC const &src_accum,
      KTileIterator k_tile_iter, int k_tile_count,
      ResidueMNK residue_mnk,
      int thread_idx,
      char *smem_buf)
  {
    using namespace cute;

    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(rank(SmemLayoutA{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
    static_assert(rank(SmemLayoutB{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");

    // tile256x256 && !NT trans OR tile16x16, use sigle warp to issue AIU LOAD
    static constexpr int WARP_NUM = cute::size(TiledMma{}) / 32;
    static constexpr bool SplitAIU = !(size<0>(TileShape{}) == 256 && size<1>(TileShape{}) == 256 &&
                                     !(is_same_v<StrideA, cutlass::detail::TagToStrideA_t<layout::ColumnMajor>>
                                       && is_same_v<StrideB, cutlass::detail::TagToStrideB_t<layout::RowMajor>>)) &&
                                   WARP_NUM >= 2;

    int warp_idx = canonical_warp_idx_sync();

    // Construct shared memory tiles
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

    CUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                          // BLK_M
    CUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                          // BLK_N
    CUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));        // PIPE
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));        // PIPE

    // Partition the copying of A and B tiles across the threads
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

    Tensor tAgA = gmem_thr_copy_A.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = gmem_thr_copy_B.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

    // Start async loads for all pipes but the last
    CUTLASS_PRAGMA_UNROLL
    for (int k_pipe = 0; k_pipe < DispatchPolicy::Stages; ++k_pipe) {
      if (k_tile_count > 0) {
        copy_aiu<SplitAIU>(
          gmem_tiled_copy_A, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,k_pipe),
          gmem_tiled_copy_B, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,k_pipe),
          warp_idx
        );
      }
      cp_async_fence();
      --k_tile_count;
      if (k_tile_count > 0) { ++k_tile_iter; }
    }

    //
    // MMA Atom partitioning
    //

    // Tile MMA compute thread partitions and allocate accumulators
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));                     // (MMA,MMA_M,MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));                     // (MMA,MMA_N,MMA_K)

    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(src_accum));                 // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(src_accum));                 // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                      // MMA_K

    //
    // Copy Atom retiling
    //

    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
    Tensor tCsA            = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));                  // (CPY,CPY_M,CPY_K,PIPE)
    Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA);                   // (CPY,CPY_M,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // CPY_M
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));            // CPY_K

    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
    Tensor tCsB            = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));                  // (CPY,CPY_N,CPY_K,PIPE)
    Tensor tCrB_copy_view  = smem_thr_copy_B.retile_D(tCrB);                   // (CPY,CPY_N,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // CPY_N
    CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));            // CPY_K

    //
    // PIPELINED MAIN LOOP
    //

    constexpr int STAGE0 = 0;
    Tensor tCsA_p = tCsA(_,_,_,STAGE0);
    Tensor tCsB_p = tCsB(_,_,_,STAGE0);

    // Size of the register pipeline
    auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
    auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);

    // PREFETCH register pipeline
    // The first MMA always needs block 0 in registers, including when the
    // register pipeline contains a single k_block.
    cp_async_wait<0>();
    __syncthreads();

    // Prefetch the first rmem from the first k-tile
    copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
    copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));

    auto process_kblock_iterations = [&](auto k_block) {
      // Pipeline the outer products with a static for loop.
      //
      // Load A, B shmem->regs for k_block+1. With a single k_block, block 0
      // is prefetched before the first MMA and after each following tile load.
      if constexpr (K_BLOCK_MAX > 1) {
        auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;  // static
        if (k_block_next > 0) {
          copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
          copy(smem_tiled_copy_B, tCsB_p(_,_,k_block_next), tCrB_copy_view(_,_,k_block_next));
        }
      }

      CUTLASS_PRAGMA_UNROLL
      for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
        auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
        // Transform before compute
        cute::transform(tCrA(_,_,atom_idx), TransformA{});
        cute::transform(tCrB(_,_,atom_idx), TransformB{});
        // gemm for one tiled_mma atom on K
        cute::gemm(tiled_mma, accum, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), src_accum);
      }

      if (k_block == K_BLOCK_MAX - 1)
      {
        if (k_tile_count > 0) {
          __syncthreads();
          copy_aiu<SplitAIU>(
            gmem_tiled_copy_A, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,STAGE0),
            gmem_tiled_copy_B, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,STAGE0),
            warp_idx
          );
          cp_async_fence();
          cp_async_wait<0>();
          __syncthreads();

          ++k_tile_iter;

          // Prefetch the first rmem for the next block k-tile
          copy(smem_tiled_copy_A, tCsA_p(_,_,0), tCrA_copy_view(_,_,0));
          copy(smem_tiled_copy_B, tCsB_p(_,_,0), tCrB_copy_view(_,_,0));
        }
        --k_tile_count;
      }
    };

    // Split out the first loop iteration to facilitate the use of mm instructions
    for_each(make_int_sequence<K_BLOCK_MAX >{}, [&] (auto k_block) {
      process_kblock_iterations(k_block);
    }); // for_each

    CUTLASS_PRAGMA_NO_UNROLL
    while (k_tile_count > -(DispatchPolicy::Stages)) {
      // Pipeline the outer products with a static for loop.
      //
      // Note, the for_each() function is required here to ensure `k_block` is of type Int<x>.
      for_each(make_int_sequence<K_BLOCK_MAX >{}, [&] (auto k_block) {
        process_kblock_iterations(k_block);
      }); // for_each
    }

    // last inner-k loop missed syncthreads
    cp_async_wait<0>();
    __syncthreads();

  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace cutlass::gemm::collective

/////////////////////////////////////////////////////////////////////////////////////////////////

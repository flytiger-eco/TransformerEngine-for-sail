// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.
#pragma once
// The explicit named barrier joins both sides of a warp-specialized
// branch. Each role executes the same number of queue and handoff steps.
template <bool Split, bool Early = false>
__device__ __forceinline__ void project_barrier() {
  if constexpr (Early) {
    asm volatile("ppu.barrier.sync 7, 288;" ::: "memory");
  } else if constexpr (Split) {
    asm volatile("ppu.barrier.sync 6, 384;" ::: "memory");
  } else {
    __syncthreads();
  }
}

template <int N, int K, bool Scatter, bool Back, bool Producer = false, bool Finish = false>
__device__ __forceinline__ void project_tiles(const Args& a, const Maps& maps, char* smem) {
  using namespace moe_schedule;
  constexpr bool redistribute = NVTE_MOE_DX_ONLY && Back && Scatter;
  static_assert(!Finish || redistribute);
  // The 288-thread suffix has no helper warps to donate registers.
  if constexpr (redistribute && !Finish) {
    if constexpr (Producer) {
      __ppu_setmaxnreg_dec(152);
    } else {
      __ppu_setmaxnreg_inc(176);
    }
  }
  unsigned cursor = 0;
  NativeExpert e{};
  e.m = a.rows;
  e.n = N;
  e.k = K;
  e.alpha = 1;
  e.d = Scatter ? a.dest : (Back ? a.dh : a.z);
  constexpr int mode = Scatter ? PG::PeerMatrixStore : PG::LocalBulkStore;
  constexpr int steps = K / 128;
  auto* full = reinterpret_cast<PG::Barrier*>(smem + PG::SharedStorageSize);
  auto* empty = full + 4;

  constexpr bool paired = overlap && !Back && !Scatter;
  constexpr int group = paired ? 2 : 1;
  constexpr int cols = N / (group * 128);
  constexpr int handoff = 21;  // Seven 32x32 squares per helper warp.
  constexpr int epilogue = PG::SharedStorageSize + 4 * 16;
  constexpr int ticket_offset = 230400;
  static_assert(epilogue + 12 * moe_swiglu::ForwardWarpBytes <= ticket_offset);
  static_assert(ticket_offset + sizeof(int) <= 231424);
  auto* next = reinterpret_cast<int*>(smem + ticket_offset);
  // Pull workers join the shared tail after publishing the last batch.
  // The remaining CTAs stride over a static prefix. grid_sync already
  // added one ticket per CTA and late arrivals can observe that value.
  auto* counter = reinterpret_cast<int*>(a.sync) + (Finish ? 3 : Scatter ? 2 : 0);
  const int grid = int(gridDim.x);
  const int comm = Scatter ? 0 : workers();
  const int compute = grid - comm;
  // Preserve e.m for pitches and addresses. Only the ticket ranges split.
  const int mid = redistribute ? suffix_start(e.m) / 256 : a.active_rows() / 256;
  const int count = (Finish ? e.m / 256 - mid : mid) * cols;
  // Mixed-K dX has a wider spread in completion time across CTAs.
  constexpr int tail_pct = overlap && !Scatter ? tail_percent
                                               : (Finish ? 8
                                                  : Back ? (NVTE_MOE_DX_ONLY ? 24 : 16)
                                                         : 12);
  constexpr bool balance = overlap || !Back || Scatter;
  const int tail = balance ? static_tiles(count, compute, tail_pct) : count;
  int j = int(blockIdx.x) >= comm ? int(blockIdx.x) - comm : tail;
  int previous = -1, ready = 0;
  constexpr bool dh = overlap && Back && !Scatter;
  const int first_end = dh ? (early_panels(e.m) * cols + compute - 1) / compute * compute : 0;
  constexpr bool dx = overlap && Back && Scatter;
  const int late = dx ? suffix_start(e.m) : 0;
  if constexpr (dx && !Finish) {
    // Helpers may process the final portion of the activation from the
    // start of dX. The first 9 warps own the TMA descriptors and epilogue.
    if (threadIdx.x >= 288) {
      if (late < e.m) {
        constexpr int scratch = epilogue + 8 * moe_swiglu::ForwardWarpBytes;
        constexpr int warp_bytes = 32 * 32 * sizeof(B);
        static_assert(9 + late_helpers == 12);
        static_assert(scratch + late_helpers * warp_bytes <= ticket_offset);
        moe_swiglu::backward(a, smem + scratch - 9 * warp_bytes, moe_swiglu::Part::Suffix);
        if constexpr (!redistribute) {
          __threadfence_system();
          flush();
          __syncwarp();
          if (!(threadIdx.x % 32)) atomicAdd(reinterpret_cast<int*>(a.sync) + prefix_ready, 1);
        }
      }
      return;
    }
  }
  if constexpr (dh) {
    // The projection uses warps 0-8. Helpers use private transpose
    // scratch after the eight epilogue tiles, below the shared ticket.
    if (threadIdx.x >= 288) {
      if (first_end) {
        wait_ready(counter + prefix_ready, compute);
        constexpr int scratch = epilogue + 8 * moe_swiglu::ForwardWarpBytes;
        constexpr int warp_bytes = 32 * 32 * sizeof(B);
        static_assert(scratch + 3 * warp_bytes <= ticket_offset);
        moe_swiglu::backward(a, smem + scratch - 9 * warp_bytes, moe_swiglu::Part::Prefix);
      }
      return;
    }
  }
  while (true) {
    if constexpr (balance) {
      if (j >= tail) {
        if (!Producer && !threadIdx.x) {
          const int initial = Finish || (dh && publish_first(e.m)) ? 0 : grid;
          *next = tail + atomicAdd(counter, 1) - initial;
        }
        project_barrier<paired, dh || dx>();
        j = *next;
        project_barrier<paired, dh || dx>();
      }
    }
    if (!paired && j >= count) break;
    if (j < count &&
        ((paired || redistribute) ? !Producer || threadIdx.x == 256 : threadIdx.x <= 256)) {
      int panel = j / cols + (Finish ? mid : 0);
      if constexpr (overlap && Scatter && !Back) {
        // Spread simultaneous FC2 stores across destination ranks. Below
        // four panels per expert per peer, contiguous traversal is faster.
        constexpr int peers = 8;
        if (e.m >= 4 * 256 * peers * int(a.experts)) {
          const int g = reinterpret_cast<const int*>(a.tiles)[panel];
          const auto* offsets = reinterpret_cast<const int*>(a.offsets);
          const int lo = offsets[g] / 256, hi = offsets[g + 1] / 256;
          const int height = hi - lo;
          // Interleave eight stripes of the expert, putting each extra
          // panel in a different stripe, then rotate by the sender rank.
          const int stripe = (panel - lo) % peers;
          const int offset = (panel - lo) / peers;
          panel = lo + stripe * (height / peers) + min(stripe, height % peers) + offset;
          panel += ((int(a.rank) * 3) & 7) * height / peers;
          if (panel >= hi) panel -= height;
        }
        // Rotate the upper half of FC2 by half an expert. Each (row,
        // column) still has a unique writer, including odd expert heights.
        static_assert(cols % 2 == 0);
        if (j % cols >= cols / 2) {
          const int g = reinterpret_cast<const int*>(a.tiles)[panel];
          const auto* offsets = reinterpret_cast<const int*>(a.offsets);
          const int lo = offsets[g] / 256, hi = offsets[g + 1] / 256;
          panel += (hi - lo) / 2;
          if (panel >= hi) panel -= hi - lo;
        }
      }
      const int m = panel * 256;
#pragma unroll 1
      for (int i = 0; i < group; ++i) {
        // Keep gate and up on the same CTA so SwiGLU needs only a CTA barrier.
        const int n = (j % cols + i * cols) * 128;
        if ((paired || redistribute) ? Producer : threadIdx.x == 256) {
          if constexpr (overlap && !Scatter) {
            const int batch = j / (cols * batch_panels);
            if constexpr (dh) {
              if (!batch && publish_first(e.m)) {
                wait_ready(counter + ready_offset + e.m / 256 - batch_panels + panel, 8);
              }
            }
            if (i == 0 && batch != ready) {
              if (comm) wait_ready(counter + ready_offset + batch, comm);
              ready = batch;
            }
          }
          if constexpr (dx && !redistribute) {
            // Acquire before issuing any TMA load from a deferred panel.
            // Static and dynamic tiles use the same monotonically ordered rows.
            if (m >= late && !ready) {
              const int previous_count = early_panels(e.m) ? grid - workers() : 0;
              wait_ready(reinterpret_cast<int*>(a.sync) + prefix_ready,
                         previous_count + late_helpers * grid);
              ready = 1;
            }
          }
          int g = reinterpret_cast<const int*>(a.tiles)[m / 256];
          auto* sa = reinterpret_cast<const char*>(Scatter ? a.act_sf : a.src_sf);
          auto* sb = reinterpret_cast<const char*>(Scatter ? a.w2_sf : a.w1_sf);
          auto* weights = reinterpret_cast<const char*>(Scatter ? a.sb : a.sa) + U(g) * K * N;
#pragma unroll 2
          for (int q = 0; q < steps; ++q, ++cursor) {
            int s = q % 4;
            if (cursor >= 4) empty[s].wait(((cursor / 4) & 1) ^ 1);
            char* stage = smem + s * PG::StageBytes;
            auto* bar = reinterpret_cast<uint64_t*>(full + s);
            full[s].arrive_and_expect_tx(PG::StageBytes + (q % 2 ? 0 : 3072));
            cute::SM90_BULK_COPY_G2S::copy(weights + (q * N + n) * 128, bar, stage + 256 * 128,
                                           16384);
            auto load_a = [&] {
#if NVTE_MOE_KIMI
              const auto* src = reinterpret_cast<const char*>(Scatter ? a.act : a.src);
              cute::SM90_BULK_COPY_G2S::copy(src + (U(q) * e.m + m) * 128, bar, stage, 32768);
#else
              constexpr int map = Scatter ? 2 : 0;
              cute::SM90_TMA_LOAD_2D::copy(maps.map[map], bar, 0, stage, q * 128, m);
#endif
            };
            // FWD benefits from issuing both large panels before the scales.
            // Dgrad has a shorter MMA schedule and prefers Scale before A.
            if constexpr (!Back) {
              load_a();
            }
            if (q % 2 == 0) {
              auto* sc = smem + 4 * PG::StageBytes + s * PG::ScaleBytes;
#if NVTE_MOE_KIMI
              static_assert(K % 256 == 0);
              const auto* src = sa + (U(m / 128) * steps + 2 * q) * 512;
              cute::SM90_BULK_COPY_G2S::copy(src, bar, sc, 2048);
#else
              const auto* src = sa + (U(m / 128) * steps + q) * 512;
              cute::SM90_BULK_COPY_G2S::copy(src, bar, sc, 1024);
              cute::SM90_BULK_COPY_G2S::copy(src + steps * 512, bar, sc + 1024, 1024);
#endif
              cute::SM90_BULK_COPY_G2S::copy(sb + (U((g * N + n) / 128) * steps + q) * 512, bar,
                                             sc + 2048, 1024);
            }
            if constexpr (Back) {
              load_a();
            }
          }
        } else {
          ProjectionGemm<Scatter>::template dual_consumer<mode, false, true, NVTE_MOE_KIMI>(
              e, m, n, smem, cursor);
        }
      }
    }
    if constexpr (paired) {
      // Warps 9-11 finish the previous pair while warps 0-8 compute the
      // current pair. Drain the last deferred work on the first invalid
      // ticket. All eleven Z readers meet here. The TMA warp can move on
      // to the next pair, since the empty barriers protect its input ring.
      const int warp = threadIdx.x / 32;
#pragma unroll 1
      for (int phase = 0; phase < 2; ++phase) {
        if (phase && warp != 8) {
          asm volatile("ppu.barrier.sync 5, 352;" ::: "memory");
        }
        const int item = phase ? j : previous;
        if (item >= 0 && item < count && (phase ? warp != 8 : warp >= 9)) {
          const int begin = phase ? warp - (warp > 8) + handoff : warp - 9;
          moe_swiglu::forward<128>(a, smem + epilogue, (item / cols) * 256, (item % cols) * 128,
                                   begin, phase ? 32 : handoff, phase ? 11 : 3);
        }
      }
      // Each reader owns its scratch for both activation and epilogue.
      // No other warp will reuse it, even if the next pair starts early.
      if (j >= count) break;
      previous = j;
    }
    if constexpr (dh) {
      // Complete the last strided round covering the prefix. Only the
      // original compute CTAs enter here, each publishes exactly once.
      if (j < first_end && j + compute >= first_end) {
        __threadfence_system();
        flush();
        project_barrier<false, true>();
        if (!threadIdx.x) atomicAdd(counter + prefix_ready, 1);
      }
    }
    j += compute;
  }
}

template <int N, int K, bool Scatter, bool Back, bool Finish = false>
__device__ __forceinline__ void project(const Args& a, const Maps& maps, char* smem) {
  PG::start_tma(smem);
  if constexpr (moe_schedule::overlap &&
                ((!Back && !Scatter) || (NVTE_MOE_DX_ONLY && Back && Scatter))) {
    if (threadIdx.x >= 256) {
      project_tiles<N, K, Scatter, Back, true, Finish>(a, maps, smem);
    } else {
      project_tiles<N, K, Scatter, Back, false, Finish>(a, maps, smem);
    }
  } else {
    project_tiles<N, K, Scatter, Back>(a, maps, smem);
  }
}

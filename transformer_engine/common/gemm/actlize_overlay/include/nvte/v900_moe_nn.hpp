// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.
#pragma once

// Neighboring N tiles reuse A. Give the streaming B panel its own coherent
// cache policy through the V900 AIU intrinsic. The SDK ignores the generic
// cp.async L2 hint. All B maps describe a 128-by-128 byte copy.
namespace moe_panel {
using LoadArgs = int __attribute__((ext_vector_type(8)));
extern "C" __device__ void moe_load_2d(LoadArgs, unsigned long long, int, unsigned long long)
    asm("llvm.ppu.aiu.tensor.ld.v8i32.i64");

__device__ __forceinline__ void load_b(const void* map, const void* barrier, void* dst, int x,
                                      int y) {
  constexpr int rank2 = 2 << 9, policy = 2;
  constexpr unsigned address_mask = (1u << 18) - 1;
  LoadArgs args{int(__cvta_generic_to_shared(dst) & address_mask),
                int(__cvta_generic_to_shared(barrier)), 0, x, y, 0, 0, 0};
  moe_load_2d(__builtin_shufflevector(args, args, 0, 1, 2, 3, 4, -1, -1, -1),
              reinterpret_cast<unsigned long long>(map), rank2, policy);
}
}  // namespace moe_panel

// The explicit named barrier joins both sides of a warp-specialized
// branch. Each role executes the same number of queue and handoff steps.
template <bool Split, bool Early = false>
__device__ __forceinline__ void project_barrier() {
  if constexpr (Early) {
    asm volatile("ppu.barrier.sync 7, 288;" ::: "memory");
  } else if constexpr (Split) {
    asm volatile("ppu.barrier.sync 6, 512;" ::: "memory");
  } else {
    __syncthreads();
  }
}

// Wide Qwen FC2 reuses each A panel for two adjacent weight panels.
// Specialize at compile time so the narrow path does not add register pressure.
template <bool Scatter, bool Back>
constexpr bool wide_fc2 = Scatter && !Back && NVTE_MOE_ALL_K48 && NVTE_MOE_QWEN;

// Split the TMA and consumer roles only when a named barrier joins them.
template <bool Scatter, bool Back>
constexpr bool separate_roles =
    wide_fc2<Scatter, Back> ||
    (moe_schedule::overlap && (Scatter ? (Back && NVTE_MOE_DX_ONLY)
                                      : (!Back || H != 8192 || NVTE_MOE_SPLIT_BACKWARD)));

template <int N, int K, bool Scatter, bool Back, bool Producer = false, bool Finish = false>
__device__ __forceinline__ void project_tiles(const Args& a, const Maps& maps, char* smem) {
  using namespace moe_schedule;
  constexpr bool wide = wide_fc2<Scatter, Back>;
  constexpr bool pair_full = wide && NVTE_MOE_PAIR_FC2;
  constexpr bool separate = separate_roles<Scatter, Back>;
  // Wide FC2 assigns eight warps to the MMA and one to the TMA ring.
  // The other three warps rejoin at the final CTA barrier before flush.
  if constexpr (wide) {
    // All four producer warps must give up registers before helpers exit.
    constexpr int regs = 208;
    if constexpr (Producer) {
      __ppu_setmaxnreg_dec(3 * 168 - 2 * regs);
      if (threadIdx.x >= 288) return;
    } else {
      __ppu_setmaxnreg_inc(regs);
    }
  }
  // Only a standalone dH can keep the helper quota to the end of
  // the kernel. The combined launch goes on to compute dW2 and dX.
  if constexpr (Back && !Scatter && NVTE_MOE_SPLIT_BACKWARD && NVTE_MOE_ALL_K48 &&
                H == 5120) {
    constexpr int regs = 192;
    if constexpr (Producer) {
      __ppu_setmaxnreg_dec(3 * 168 - 2 * regs);
    } else {
      __ppu_setmaxnreg_inc(regs);
    }
  }
  constexpr bool redistribute = NVTE_MOE_DX_ONLY && Back && Scatter;
  static_assert(!Finish || redistribute);
  // The 288-thread suffix has no helper warps to donate registers.
  if constexpr (redistribute && !Finish) {
    constexpr int regs = long_k3 ? 184 : 176;
    if constexpr (Producer) {
      __ppu_setmaxnreg_dec(3 * 168 - 2 * regs);
    } else {
      __ppu_setmaxnreg_inc(regs);
    }
  }
  constexpr bool paired = overlap && !Back && !Scatter;
  if constexpr (paired) {
    if constexpr (Producer) {
      __ppu_setmaxnreg_dec(88);
    } else {
      __ppu_setmaxnreg_inc(168);
    }
  }
  unsigned cursor = 0;
  NativeExpert e{};
  e.m = a.rows;
  e.n = N;
  e.k = K;
  e.alpha = 1;
  e.d = Scatter ? a.dest : (Back ? a.dh : a.z);
  constexpr int mode = wide ? PG::WidePeerMatrixStore
                            : (Scatter ? PG::PeerMatrixStore : PG::LocalBulkStore);
  constexpr int steps = K / 128;
  static_assert(!pair_full || steps % 4 == 0);
  auto* full = reinterpret_cast<PG::Barrier*>(smem + PG::SharedStorageSize);
  auto* empty = full + 4;

  constexpr int group = paired ? 2 : 1;
  constexpr int cols = N / (group * 128);
  constexpr int epilogue = PG::SharedStorageSize + 4 * 16;
  constexpr bool prefetch = NVTE_MOE_ALL_K48 && Back && !Scatter && H == 8192;
  constexpr int ticket_offset = 230400;
  constexpr int extra_pair = prefetch ? ticket_offset - 2 * PG::ScaleBytes : 0;
  constexpr int activation = epilogue + 8 * moe_swiglu::ForwardWarpBytes;
  static_assert(activation + 7 * moe_swiglu::HalfPanelBytes <= ticket_offset);
  static_assert(ticket_offset + sizeof(int) <= 231424);
  static_assert(!prefetch || activation + 3 * 32 * 32 * sizeof(B) <= extra_pair);
  static_assert(!prefetch || (steps % 2 == 0 && extra_pair % 128 == 0));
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
  // Leave more dynamic dX tickets for K3. On the other two shapes
  // both dX launches can use the same small pool for load balancing.
  constexpr int dx_tail = !NVTE_MOE_DX_ONLY ? 16 : (H == 3584 ? (Finish ? 8 : 24) : 4);
  // Many small experts leave more entirely padded M128 halves. Hand
  // out more tickets dynamically to balance their uneven distribution.
  const int scatter_tail =
      Back ? dx_tail : (pair_full ? 8 : (wide && a.experts == 96 ? 48 : 12));
  const int projection_tail = !Back && H == 3584 && a.experts >= 56 ? 6 : tail_percent;
  const int tail_pct = Scatter ? scatter_tail : projection_tail;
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
        project_barrier<paired, dh || dx || wide>();
        j = *next;
        project_barrier<paired, dh || dx || wide>();
      }
    }
    if (!paired && j >= count) break;
#if NVTE_MOE_FC1_TAIL
    static_assert(!paired || (cols == 16 && batch_panels % 2 == 0));
    const bool compact = paired && a.experts == 96;
    // Six panels per static wave repeat the same panel parity. Swap
    // adjacent panels every two waves to distribute short tiles evenly.
    // The shared tail and the next queue position use the original order.
    const int next_ticket = j + compute;
    if (compact && compute == 6 * cols && j < tail && ((j / (6 * cols)) & 2)) j ^= cols;
#endif
    if (j < count && (separate ? !Producer || threadIdx.x == 256 : threadIdx.x <= 256)) {
      int panel = j / cols + (Finish ? mid : 0);
      if constexpr (overlap && Scatter && !Back) {
        // Spread simultaneous FC2 stores across destination ranks. K3
        // with all-K48 benefits from striping at two panels per peer.
        constexpr int peers = 8;
        // Use the active panel count on this path. A guarded launch
        // reserves more rows than the actual route may contain.
        constexpr bool k3 = NVTE_MOE_ALL_K48 && H == 3584;
        const int panels = k3 ? mid : e.m / 256;
        if (panels >= (k3 ? 2 : 4) * peers * int(a.experts)) {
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
      // One M256 panel has the same number of tickets in either layout.
      // Wide tickets select one M128 half and two adjacent N128 columns.
      static_assert(!wide || (N == 8192 && group == 1 && cols % 2 == 0));
      const int m = panel * 256 + (wide && j % cols >= cols / 2 ? 128 : 0);
#if NVTE_MOE_FC1_TAIL
      const bool pair_n = compact && reinterpret_cast<const int64_t*>(a.route)[m + 128] < 0;
      if (pair_n && !Producer) {
        // Both activation passes can still read all 256 rows of Z.
        auto* z = reinterpret_cast<B*>(a.z) + U(m + 128 + threadIdx.x / 32 * 16) * N +
                  (j % cols) * 128;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          __ppu_global_store_bulk_volatile_b32x2(z + r * N, make_uint2(0, 0));
          __ppu_global_store_bulk_volatile_b32x2(z + r * N + N / 2, make_uint2(0, 0));
        }
      }
#else
      constexpr bool pair_n = false;
#endif
#if NVTE_MOE_SHORT_DH
      // Keep every N128 ticket and the K128 ring phase. The upper half of
      // dH is dead only when the entire matching activation strip is skipped.
      const bool short_m = !Scatter && reinterpret_cast<const int64_t*>(a.route)[m + 128] < 0;
#else
      constexpr bool short_m = false;
#endif
#pragma unroll 1
      for (int i = 0; i < (pair_n ? 1 : group); ++i) {
        if constexpr (wide) {
          // Each expert is padded at the end. Both roles skip an empty
          // half without advancing the TMA cursor or issuing peer stores.
          if (reinterpret_cast<const int64_t*>(a.route)[m] < 0) continue;
        }
        // Keep gate and up on the same CTA so SwiGLU needs only a CTA barrier.
        const int n = wide ? (j % (cols / 2)) * 256 : (j % cols + i * cols) * 128;
        if (separate ? Producer : threadIdx.x == 256) {
          if constexpr (overlap && !Scatter) {
            const int batch = j / (cols * batch_panels);
            if constexpr (dh) {
              if (!batch && publish_first(e.m)) {
                wait_ready(counter + ready_offset + e.m / 256 - batch_panels + panel, arrivals);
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
          const auto* weights = maps.map[Scatter ? 3 : 1];
#pragma unroll 2
          for (int q = 0; q < steps; ++q, ++cursor) {
            // DeepSeek FC2 advances 18 stages per tile. Both sides of the
            // ring must keep their phase across tile boundaries.
            int s = steps % 4 == 0 ? q % 4 : cursor % 4;
            if (cursor >= 4) empty[s].wait(((cursor / 4) & 1) ^ 1);
            char* stage = smem + s * PG::StageBytes;
            auto* bar = reinterpret_cast<uint64_t*>(full + (pair_full ? (s & ~1) : s));
            // On odd Qwen dH steps, load the next scale pair one step
            // early. The wait for t-4 protects the slot used at t-5 and
            // t-4. Consumers wait on full[t] before using the pair at t+1.
            // Prime each tile at q=0 and never fetch past its last step.
            const int ahead = prefetch && (q & 1);
            const int p = q + ahead;
            const bool load_scales = prefetch ? (q == 0 || (ahead && p < steps)) : q % 2 == 0;
            if constexpr (pair_full) {
              // One even slot accounts for both panels and their shared
              // K256 scales. The odd slot still waits for its own release.
              static_assert(!pair_full || !prefetch);
              if (!(s & 1)) full[s].arrive_and_expect_tx(2 * PG::StageBytes + 3072);
            } else {
              const int bytes = short_m ? 32768 : PG::StageBytes;
              full[s].arrive_and_expect_tx(bytes + (load_scales ? (short_m ? 2048 : 3072) : 0));
            }
            // The pack already contains the SW128 permutation. Address a
            // flat sequence of 128-byte rows without a second swizzle.
            const int b = (g * steps + q) * N + n;
            moe_panel::load_b(weights, bar, stage + ((wide || pair_n) ? 16384 : 32768), 0, b);
            if (wide || pair_n) {
              moe_panel::load_b(weights, bar, stage + 32768, 0, b + (wide ? 128 : N / 2));
            }
            auto load_a = [&] {
              const auto* src = reinterpret_cast<const char*>(Scatter ? a.act : a.src);
              // A short FC1 ticket still starts on an M256 boundary.
              constexpr int height = wide ? 128 : 256;
              const U offset = panel_major ? U(m) * K + q * height * 128
                                           : (U(q) * e.m + m) * 128;
              cute::SM90_BULK_COPY_G2S::copy(src + offset, bar, stage,
                                             (wide || pair_n || short_m) ? 16384 : 32768);
            };
            // FWD benefits from issuing both large panels before the scales.
            // Dgrad has a shorter MMA schedule and prefers Scale before A.
            if constexpr (!Back) {
              load_a();
            }
            if (load_scales) {
              auto* sc = smem + 4 * PG::StageBytes + s * PG::ScaleBytes;
              if constexpr (prefetch) {
                sc = smem + PG::prefetched_scale_offset<extra_pair>(cursor + ahead);
              }
              static_assert(K % 256 == 0);
              if (wide || pair_n) {
                const auto* w = sb + (U((g * N + n) / 128) * steps + p) * 512;
                // Each A scale pair is packed as [M half][K step][128].
                const auto* src = sa + (U(m / 256) * 2 * steps + ((m / 128) & 1) * 2 + 2 * p) * 512;
                cute::SM90_BULK_COPY_G2S::copy(src, bar, sc, 1024);
                cute::SM90_BULK_COPY_G2S::copy(w, bar, sc + 1024, 1024);
                const auto* second = w + (wide ? 1 : N / 256) * steps * 512;
                cute::SM90_BULK_COPY_G2S::copy(second, bar, sc + 2048, 1024);
              } else {
                const auto* src = sa + (U(m / 128) * steps + 2 * p) * 512;
                cute::SM90_BULK_COPY_G2S::copy(src, bar, sc, short_m ? 1024 : 2048);
                cute::SM90_BULK_COPY_G2S::copy(sb + (U((g * N + n) / 128) * steps + p) * 512, bar,
                                               sc + 2048, 1024);
              }
            }
            if constexpr (Back) {
              load_a();
            }
          }
        } else {
#if NVTE_MOE_SHORT_DH
          if constexpr (!Scatter) {
            if (short_m) {
              ProjectionGemm<Scatter>::template dual_consumer<mode, false, true, true, false,
                                                              false, extra_pair, false, true>(
                  e, m, n, smem, cursor);
              continue;
            }
          }
#endif
          ProjectionGemm<Scatter>::template dual_consumer<mode, false, true, true, false, false,
                                                         extra_pair, pair_full>(
#if NVTE_MOE_FC1_TAIL
              e, m, n, smem, cursor, pair_n);
#else
              e, m, n, smem, cursor);
#endif
        }
      }
    }
    if constexpr (paired) {
      // Warps 9-15 finish the previous pair while 0-7 compute the next.
      // Drain the last activation on the first invalid ticket. Warp 8
      // may issue the next TMA loads as soon as the ring is available.
      const int warp = threadIdx.x / 32;
      if (warp >= 9 && previous >= 0 && previous < count) {
        moe_swiglu::forward<128>(a, smem + activation, (previous / cols) * 256,
                                 (previous % cols) * 128, warp - 9, 32, 7);
      }
      if (warp != 8) asm volatile("ppu.barrier.sync 5, 480;" ::: "memory");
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
#if NVTE_MOE_FC1_TAIL
    j = next_ticket;
#else
    j += compute;
#endif
  }
}

template <int N, int K, bool Scatter, bool Back, bool Finish = false>
__device__ __forceinline__ void project(const Args& a, const Maps& maps, char* smem) {
  PG::start_tma(smem);
  if constexpr (separate_roles<Scatter, Back>) {
    if (threadIdx.x >= 256) {
      project_tiles<N, K, Scatter, Back, true, Finish>(a, maps, smem);
    } else {
      project_tiles<N, K, Scatter, Back, false, Finish>(a, maps, smem);
    }
  } else {
    project_tiles<N, K, Scatter, Back>(a, maps, smem);
  }
}

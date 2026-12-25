/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#pragma once

namespace transformer_engine::rtc::fused_moe {

#if TRAIN_PANEL_COPY
// Owner rows within a tile are grouped by source. Interleave equal-sized
// stripes across tiles to distribute narrow EP16 transfers over the peers.
// Reverse alternate ranks on FC2. The permutation stays inside the panel,
// including when the final panel has fewer tiles than the steady-state one.
template <int Width, int Stripe, bool Alternate = false>
__device__ __forceinline__ int panel_row(const MegaMoETrainArgs &p, int first, int end, int task) {
  static_assert(Stripe > 0 && 256 % Stripe == 0);
  if constexpr (Width == 2048) {
    if (p.peer[15] && !p.peer[16]) {
      const int count = end - first;
      const int group = task / Stripe;
      const int offset = (group % count) * 256 + group / count * Stripe + task % Stripe;
      return (Alternate && (p.rank & 1)) ? end * 256 - 1 - offset : first * 256 + offset;
    }
  }
  return first * 256 + task;
}
#endif

// A warp-bulk read consumes one aligned 512-byte segment across all lanes.
__device__ __forceinline__ bool can_read_local_input(const MegaMoEFusedArgs &p) {
  return p.x_stride0 == p.hidden && p.x_stride1 == 1 &&
         reinterpret_cast<unsigned long long>(p.x) % 512 == 0;
}

// Poll a local mapping. Its sole producer can be a CTA on the peer PPU.
__device__ __forceinline__ void wait_epoch(const int *signal, int epoch) {
  int value;
  do {
    asm volatile("ppu.ld.acquire.sys.b32 %0, [%1];" : "=r"(value) : "l"(signal) : "memory");
  } while (value != epoch);
}

__device__ __forceinline__ void publish(int *signal, int epoch) {
  asm volatile("ppu.st.release.sys.b32 [%0], %1;" : : "l"(signal), "r"(epoch) : "memory");
}

// A PPU fence drains the calling warp's stores. The local retirement counter
// joins the releases from every writer warp before one CTA notifies the peer.
__device__ __forceinline__ void release_warp_writes() {
  __syncwarp();
  if ((threadIdx.x & 31) == 0) __ppu_threadfence_system_uncache();
}

}  // namespace transformer_engine::rtc::fused_moe

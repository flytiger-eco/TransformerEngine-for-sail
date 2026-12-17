/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#pragma once

namespace transformer_engine::rtc {

struct MegaMoETrainArgs {
  static constexpr int kMaxExperts = 48;
  static constexpr int kMaxPeers = 16;
  void *peer[kMaxPeers], *a, *d;
  const void *weight[kMaxExperts];
  const void *route;  // Device int64_t source rank and top-k slot, or -1 for padding.
  const int *expert;
  const int *links;
  int *ready;
  int tiles, k, n, rank, capacity, topk;
};

struct MegaMoEFP8TrainArgs {
  static constexpr int kMaxExperts = 128;
  static constexpr int kMaxPeers = 64;
  void *peer[kMaxPeers], *a, *d;
  const void *weight[kMaxExperts];
  const void *route;  // Device int64_t source rank and top-k slot, or -1 for padding.
  const int *expert;
  const int *links;
  int *ready;
  int tiles, k, n, rank, capacity, topk;
  // FP8 payloads are row-major; activation scales are [K/128, owner rows].
  const void *source;
  float *scale_a;
  const float *weight_scale[kMaxExperts];
  int source_rows;
  // Staged dispatch and projection share the same half-open interval. Keep
  // tiles unchanged because it also determines the physical scale stride.
  int first_tile, end_tile;
  int experts;
};

// Separate payload keeps the routed-only projection ABI unchanged.
struct MegaMoEFP8TrainSharedArgs {
  MegaMoEFP8TrainArgs routed;
  const void *a, *weight;
  void *d;
  int *next;
  int rows, n, k, transpose;
};
static_assert(sizeof(MegaMoEFP8TrainArgs) == 2664);
static_assert(sizeof(MegaMoEFP8TrainSharedArgs) == 2712);

// Each expert owns a contiguous matrix. Scales are shared by both
// orientations of the same 128x128 panel.
struct MegaMoEFP8WeightArgs {
  // Five pointers per expert must fit in the kernel argument area.
  static constexpr int kMaxExperts = 64;
  const void *input[kMaxExperts];
  unsigned char *output[kMaxExperts], *transpose[kMaxExperts];
  float *scale[kMaxExperts], *transpose_scale[kMaxExperts];
  int n, k;
};
static_assert(sizeof(MegaMoEFP8WeightArgs) == 2568);

struct MegaMoEActivationArgs {
  const void *z;
  const float *prob;
  void *q;
  float *scale;
  void *columns;
  float *column_scale;
  const int *offsets, *expert;
  int rows, width;
};
static_assert(sizeof(MegaMoEActivationArgs) == 72);

// FC2 gradient, FC1 gradient and FC1 input, packed together for the two FP8 DWs.
struct MegaMoEWgradPanelArgs {
  const unsigned char *input[3];
  const float *row_scale[3];
  unsigned char *output[3];
  float *column_scale[3];
  const int *expert, *offsets, *reduction_rows;
  int rows, experts, features[3];
};
static_assert(sizeof(MegaMoEWgradPanelArgs) == 144);

struct MegaMoEActivationGradArgs {
  const void *z, *grad;
  const float *prob;
  void *q;
  float *scale, *dp;
  int rows, width;
  const int *offsets{};
  void *columnwise{};
  float *columnwise_scale{};
};
static_assert(sizeof(MegaMoEActivationGradArgs) == 80);

// Passed by value to all three RTC kernels. Peer-visible arrays use group-rank order.
struct MegaMoEFusedArgs {
  static constexpr int kMaxExperts = 16;
  static constexpr int kMaxRanks = 8;
  static constexpr int kControlWords = 1024;
  enum Admission { kUnsupported, kReady, kNeedsCapacity, kOutputAllocationFailed };
  const void *x;
  const int *ids;
  const float *probs;
  void *output;
  const void *w1[kMaxExperts], *w2[kMaxExperts];
  int *control[kMaxRanks];  // Dedicated peer-visible protocol state, persists across resizes.
  int *counts[kMaxRanks];   // [world * experts], global expert ID
  unsigned long long *source_routes[kMaxRanks];  // [global expert, ordinal]
  void *source_x[kMaxRanks];                     // BF16 [capacity, hidden]
  void *return_slots[kMaxRanks];                 // BF16 padded owner rows
  void *packed_x;    // Aliases this rank's return buffer until FC1 finishes
  int *host_status;  // Mapped pinned [decision, max_tokens], written by pre-dispatch
  void *activation;  // BF16 [padded owner rows, intermediate]
  float *packed_probs;
  int *tile_ready;  // One int per owner tile, generation-tagged
  int *work_count;  // FC1 work queue cursor
  int *status;      // Device [decision, max_tokens] used by both speculative layers
  int tokens, hidden, intermediate, experts, rank, world, topk, capacity, epoch, eligible;
  long long x_stride0, x_stride1, id_stride0, id_stride1, prob_stride0, prob_stride1;
  int *slot_rows;  // Local source slot -> ordinal within the source expert list
};
}  // namespace transformer_engine::rtc

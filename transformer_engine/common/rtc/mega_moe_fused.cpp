/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>

#include "../gemm/cutlass_grouped_gemm_rtc_kernel.h"
#include "../util/cuda_runtime.h"
#include "../util/rtc.h"
#include "mega_moe.h"
#include "mega_moe_fused_args.h"
#include "mega_moe_grad_args.h"
#include "string_code_mega_moe_backward_cu.h"
#include "string_code_mega_moe_fused_args_h.h"
#include "string_code_mega_moe_fused_l1_cuh.h"
#include "string_code_mega_moe_fused_l2_cuh.h"
#include "string_code_mega_moe_fused_protocol_cuh.h"
#include "string_code_mega_moe_fused_route_cuh.h"
#include "string_code_mega_moe_grad_args_h.h"
#include "string_code_mega_moe_train_cuh.h"
#include "string_code_mega_moe_wgrad_cuh.h"

namespace transformer_engine::rtc {
namespace {
// A stream and a reusable dependency event per submitting thread and device.
// Each panel's event wait is enqueued before the next record reuses the event.
struct PanelStream {
  cudaStream_t stream = nullptr;
  cudaEvent_t ready = nullptr;

  PanelStream() {
    NVTE_CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto status = cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
    if (status != cudaSuccess) {
      cudaStreamDestroy(stream);
      NVTE_CHECK_CUDA(status);
    }
  }
  PanelStream(const PanelStream &) = delete;
  PanelStream &operator=(const PanelStream &) = delete;
  ~PanelStream() {
    cudaEventDestroy(ready);
    cudaStreamDestroy(stream);
  }

  void order(cudaStream_t from, cudaStream_t to) {
    NVTE_CHECK_CUDA(cudaEventRecord(ready, from));
    NVTE_CHECK_CUDA(cudaStreamWaitEvent(to, ready, 0));
  }
};

// Two hosts need more peer reads in flight to feed the narrow projection.
bool narrow_ep16(const MegaMoETrainArgs &p) {
  return p.peer[15] && !p.peer[16] && p.topk == 8 && p.tiles >= 128;
}

// The short route histogram fits in two warp ballots. Use a three-stage
// 128x512x64 projection for tiles whose upper half is entirely padding.
constexpr int kHalfRowBytes = 3 * (128 + 512) * 64 * sizeof(uint16_t);

// An integral number of waves for the 12, 14 and 24 column projections.
constexpr int kPanelTiles = 39;
constexpr int kPanelBytes = 256 * 1024;

// Size a panel from this owner's padded rows. The source capacity can be
// identical for ranks with very different expert loads.
bool medium_owner(const MegaMoETrainArgs &p) {
  return p.tiles >= 2 * kPanelTiles && p.tiles <= 5 * kPanelTiles;
}

bool narrow_owner(const MegaMoETrainArgs &p) {
  return p.tiles >= 3 * kPanelTiles && p.tiles <= 4 * kPanelTiles;
}

bool sparse_owner(const MegaMoETrainArgs &p) {
  // Use source capacity to estimate density. Two ballots check the actual
  // upper halves of up to 64 tiles before the kernel skips any rows.
  return p.tiles <= 64 && int64_t(p.capacity) * p.topk <= 128 * p.tiles;
}

// Each transfer drains the previous output panel concurrently with GEMM.
// Both panel buffers have capacity step, so prefix must not exceed step.
struct ReturnPanel {
  int prefix;
  int step;
  int warps;
};

ReturnPanel return_panel(const MegaMoETrainArgs &p) {
  if (narrow_ep16(p) && p.n == 2048) {
    // On short returns a half panel starts peer writes earlier and
    // keeps 152 of 156 CTA slots busy across four waves.
    const int step = p.tiles <= 4 * kPanelTiles ? kPanelTiles / 2 : kPanelTiles;
    return {step, step, p.k == 512 ? 8 : 7};
  }
  if (p.topk == 8 && !p.peer[8]) {
    if (p.n == 2048) return {29, 29, 6};
    if (p.n == 3072 && medium_owner(p)) return {p.k == 1024 ? 26 : 12, 26, 6};
    if (p.n == 3584 && p.tiles <= 3 * kPanelTiles) {
      return {22, 22, 6};
    }
  }
  const int step = p.n == 8192 && p.peer[8] ? 12 : kPanelTiles;
  return {step, step, p.peer[8] ? 2 : 4};
}

bool large_ep32(const MegaMoETrainArgs &p) {
  return p.topk == 16 && p.peer[31] && !p.peer[32] && p.tiles >= 256;
}

bool latent_ep16(const MegaMoETrainArgs &p) {
  return p.topk == 16 && p.peer[15] && !p.peer[16] && p.capacity >= 2048;
}

struct PullPanel {
  int prefix;
  int step;
  int first_copies;
  int copies;
  int threads = 256;
};

PullPanel fc1_panel(const MegaMoETrainArgs &p, bool short_ds) {
  if (narrow_ep16(p)) return {58, 58, 8, 6, 64};
  if (!p.peer[8] && p.k == 2048 && p.n == 1024) return {29, kPanelTiles, 3, 1};
  if (p.topk == 16) return {26, 4 * kPanelTiles, 8, 3};
  if (short_ds) return {13, 64, 8, 2};
  // With 24 output tiles per row, eight rows fill nearly five waves.
  const int prefix = p.k == 3584 && p.topk == 8 ? 8 : p.k == 3072 ? 16 : kPanelTiles;
  return {prefix, kPanelTiles, 8, 1};
}

PullPanel projection_panel(const MegaMoETrainArgs &p) {
  // dH writes the full saved tensor. Its first pull may be larger than
  // the steady-state panel, unlike a double-buffered return.
  if (narrow_ep16(p) && p.k == 2048 && p.n == 512) return {97, 49, 8, 18, 64};
  const bool local = p.peer[7] && !p.peer[8];
  if (local && p.k == 3072 && p.n == 1024 && p.topk == 8 && medium_owner(p) && p.grad_z)
    return {14, 19, 8, 6};
  if (!p.peer[8] && p.k == 5120 && p.n == 2304 && p.topk == 6 && sparse_owner(p))
    return {8, 26, 8, 4};
  if (!p.peer[8] && p.k == 3584 && p.n == 3072) {
    if (p.topk == 8 && p.tiles <= 3 * kPanelTiles) return {5, 13, 8, 5};
    if (p.topk == 16 && p.tiles >= 384) return {32, 2 * kPanelTiles, 2, 2};
  }
  // A short prefix starts compute early on small batches. Full input panels
  // thereafter keep the weight-reuse order and the 39-CTA grid intact.
  const bool latent = p.k == 3584 && p.topk == 16;
  const bool short_prefix = !latent && p.tiles < 256 &&
                            (p.k == 8192 || (p.k == 3072 && p.topk == 8) ||
                             (!p.peer[8] && (p.topk == 6 || (p.topk == 8 && p.k == 3584))));
  // Combine two waves of narrow EP8 tiles to reduce stream handoffs.
  // At I768 the copy stream instead needs more concurrent peer reads.
  const bool narrow_ep8 = local && p.topk == 8 && p.k == 2048;
  const bool i512 = narrow_ep8 && p.n == (p.grad_z ? 512 : 1024);
  const bool i768 = narrow_ep8 && (p.n == 768 || p.n == 1536);
  const bool two_waves =
      (i512 && p.tiles >= 3 * kPanelTiles) || (i768 && p.tiles >= 6 * kPanelTiles);
  const bool small_ep8 = local && p.tiles < 2 * kPanelTiles;
  // A single wave needs the shorter prefix to overlap the last peer reads.
  const bool medium = small_ep8 && p.tiles > kPanelTiles && p.k == 3072 && p.topk == 8;
  const bool wide = small_ep8 && p.k == 4096 && p.topk == 10;
  const bool latent_pull = latent && latent_ep16(p);
  const bool pair_panels = two_waves || medium || (latent_pull && p.capacity <= 4096);
  const int step = (pair_panels ? 2 : 1) * kPanelTiles;
  const int prefix = latent_pull ? kPanelTiles / 3
                     : wide      ? 27
                                 : (short_prefix || medium ? step / 3 : step);
  const bool two_copies = p.k == 8192 || wide || i768 || (i512 && small_ep8);
  return {prefix, step, latent ? 1 : 8, two_copies ? 2 : 1};
}

void launch_pull_panels(KernelManager &manager, const std::string &label, const MegaMoETrainArgs &p,
                        cudaStream_t stream, int smem, PullPanel panel, bool short_ds = false) {
  static thread_local std::map<int, PanelStream> streams;
  auto &copy = streams[cuda::current_device()];
  const int blocks = cuda::sm_count();
  const auto [prefix, step, initial, copies, threads] = panel;
  const auto transfer = label + "_copy";
  copy.order(stream, copy.stream);
  try {
    for (int first = 0; first < p.tiles;) {
      int end = std::min(p.tiles, first + (first ? step : prefix));
      // Fold a short final wave into the preceding four-column FC1 panel.
      if (!p.peer[8] && first && p.k == 2048 && p.n == 1024 && p.tiles - end <= blocks / 4)
        end = p.tiles;
      // Heads write only forward, so a later pull cannot overwrite the active panel.
      // A pair of warps per CTA spreads remote requests over the CUs.
      const int active = first ? copies : initial;
      manager.launch(transfer, active * blocks * (256 / threads), threads, 0, copy.stream, p, first,
                     end);
      copy.order(copy.stream, stream);
      if (short_ds) {
        manager.launch(label + "_half", blocks, 512, kHalfRowBytes, stream, p, first, end);
      }
      manager.launch(label, blocks, 512, smem, stream, p, first, end);
      first = end;
    }
  } catch (...) {
    cudaStreamSynchronize(copy.stream);
    throw;
  }
}

void launch_return_panels(KernelManager &manager, const std::string &label, MegaMoETrainArgs p,
                          cudaStream_t stream, void *workspace) {
  static thread_local std::map<int, PanelStream> streams;
  auto &copy = streams[cuda::current_device()];
  const int blocks = cuda::sm_count();
  const auto transfer = label + "_copy";
  const auto [prefix, step, warps] = return_panel(p);
  const int count = 1 + (std::max(0, p.tiles - prefix) + step - 1) / step;
  const int threads = p.peer[8] && (p.k == 3072 || p.k == 2048) ? 64 : 32;
  try {
    for (int i = 0; i < count; ++i) {
      // Wider groups rotate the return order to spread peer writes.
      const int panel = p.peer[8] ? (i + p.rank) % count : i;
      const int first = panel ? prefix + (panel - 1) * step : 0;
      const int end = std::min(prefix + panel * step, p.tiles);
      p.d = static_cast<uint16_t *>(workspace) + (i % 2) * step * 256 * p.n;
      manager.launch(label, blocks, 512, kPanelBytes, stream, p, first, end);
      // GEMM i can overlap send i-1. Wait before GEMM i+1 reuses that buffer.
      if (i) copy.order(copy.stream, stream);
      copy.order(stream, copy.stream);
      manager.launch(transfer, warps * blocks, threads, 0, copy.stream, p, first, end);
    }
    copy.order(copy.stream, stream);
  } catch (...) {
    cudaStreamSynchronize(copy.stream);
    throw;
  }
}

int partition_sms(const char *name, int fallback, int minimum, int maximum) {
  const char *raw = std::getenv(name);
  if (raw == nullptr) return fallback < maximum ? fallback : maximum;
  char *end = nullptr;
  const auto value = std::strtol(raw, &end, 10);
  NVTE_CHECK(end != raw && *end == '\0' && value >= minimum && value <= maximum, name,
             " must be an integer between ", minimum, " and ", maximum);
  return static_cast<int>(value);
}

std::vector<Header> headers() {
  return {{string_code_mega_moe_fused_args_h, "mega_moe_fused_args.h"},
          {string_code_mega_moe_fused_protocol_cuh, "mega_moe_fused_protocol.cuh"}};
}

void layer(const MegaMoEFusedArgs &p, bool first, cudaStream_t stream) {
  auto &manager = KernelManager::instance();
  const char *name = first ? "nvte_mega_moe_fused_l1" : "nvte_mega_moe_fused_l2";
  const int copy_sms = partition_sms("NVTE_MOE_FUSED_COPY_SMS", 8, 1, cuda::sm_count() - 1);
  const int combine_sms = partition_sms("NVTE_MOE_FUSED_COMBINE_SMS", 15, 0, cuda::sm_count() - 1);
  const int route_batch = partition_sms("NVTE_MOE_FUSED_ROUTE_BATCH", 1, 1, 4);
  const auto partition = first ? concat_strings("_copy", copy_sms)
                               : concat_strings("_combine", combine_sms, "_rb", route_batch);
  const auto label = concat_strings(name, "_h", p.hidden, "_i", p.intermediate, "_ep", p.world,
                                    "_topk", p.topk, partition);
  constexpr int threads = 512;
  const int smem = first ? 229376 : 196608;
  // The driver attribute belongs to a device function, even when identical
  // architectures share a compiled RTC image in KernelManager.
  static std::mutex mutex;
  static std::set<std::pair<int, std::string>> configured;
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(cuda::current_device(), label);
    if (!configured.count(key)) {
      auto opts = grouped_gemm_rtc::actlize_compiler_options();
      opts.insert(opts.end(),
                  {"-DNVTE_GG_ARCH=89", "-DNVTE_GG_TRANS_A=0", "-DNVTE_GG_TRANS_B=1",
                   first ? "-DNVTE_GG_COMMON_K=0" : "-DNVTE_GG_COMMON_K=1", "-DNVTE_GG_N_EXPAND=1",
                   concat_strings("-DNVTE_MOE_FUSED_HIDDEN=", p.hidden),
                   concat_strings("-DNVTE_MOE_FUSED_INTERMEDIATE=", p.intermediate),
                   concat_strings("-DNVTE_MOE_FUSED_WORLD=", p.world),
                   concat_strings("-DNVTE_MOE_FUSED_TOPK=", p.topk),
                   concat_strings("-DNVTE_MOE_FUSED_COPY_SMS=", copy_sms),
                   concat_strings("-DNVTE_MOE_FUSED_COMBINE_SMS=", combine_sms),
                   concat_strings("-DNVTE_MOE_FUSED_ROUTE_BATCH=", route_batch)});
      manager.compile(label, name,
                      first ? string_code_mega_moe_fused_l1_cuh : string_code_mega_moe_fused_l2_cuh,
                      first ? "mega_moe_fused_l1.cu" : "mega_moe_fused_l2.cu", opts, headers());
      manager.set_function_attribute(label, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem);
      configured.insert(key);
    }
  }
  // Producers, consumers and the final peer rendezvous must all be runnable.
  // The cooperative launch guarantees residency of this single wave of CTAs.
  manager.launch_cooperative(label, cuda::sm_count(), threads, smem, stream, p);
}
}  // namespace

void mega_moe_fused_pre_dispatch(const MegaMoEFusedArgs &p, cudaStream_t stream) {
  auto &manager = KernelManager::instance();
  constexpr auto name = "nvte_mega_moe_fused_pre_dispatch";
  if (!manager.is_compiled(name)) {
    manager.compile(name, name, string_code_mega_moe_fused_route_cuh, "mega_moe_fused_route.cu", {},
                    headers());
  }
  manager.launch(name, p.eligible == p.kReady ? 8 * cuda::sm_count() : 1, 256, 0, stream, p);
}

void mega_moe_fused_layers(const MegaMoEFusedArgs &p, cudaStream_t stream) {
  layer(p, true, stream);
  layer(p, false, stream);
}

void mega_moe_train_activation(const void *z, const float *prob, const void *dh, void *out,
                               float *dp, int rows, cudaStream_t stream, const float *table,
                               bool situ) {
  if (!rows) return;
  auto &manager = KernelManager::instance();
  if (table) {
    const char *name =
        situ ? "nvte_mega_moe_situ_lut_backward" : "nvte_mega_moe_swiglu_lut_backward";
    const int bytes = (situ ? 3 : 1) * 8192 * sizeof(float);
    if (!manager.is_compiled(name)) {
      auto opts = grouped_gemm_rtc::mega_moe_compiler_options();
      opts.insert(opts.end(),
                  {"-DTRAIN_LUT_GRAD=1", concat_strings("-DTRAIN_SITU=", static_cast<int>(situ)),
                   concat_strings("-DTRAIN_KERNEL=", name)});
      manager.compile(name, name, string_code_mega_moe_backward_cu, "mega_moe_backward.cu", opts);
    }
    manager.set_function_attribute(name, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes);
    manager.launch(name, (situ ? 2 : 8) * cuda::sm_count(), situ ? 1024 : 512, bytes, stream, z,
                   prob, dh, out, dp, rows, table);
    return;
  }
  const auto name = dh ? "nvte_mega_moe_situ_backward" : "nvte_mega_moe_situ_forward";
  if (!manager.is_compiled(name)) {
    auto opts = grouped_gemm_rtc::mega_moe_compiler_options();
    opts.insert(opts.end(), {"-DTRAIN_SITU_POINTWISE=1", concat_strings("-DTRAIN_KERNEL=", name),
                             concat_strings("-DTRAIN_SITU_BACKWARD=", int(dh != nullptr))});
    manager.compile(name, name, string_code_mega_moe_backward_cu, "mega_moe_backward.cu", opts);
  }
  // Bound element offsets to uint32_t even for heavily skewed routing.
  constexpr int width = 3072, chunk = 1 << 19;
  static_assert(2LL * width * chunk <= UINT32_MAX);
  for (int64_t first = 0; first < rows; first += chunk) {
    const auto *projection = static_cast<const uint16_t *>(z) + first * 2 * width;
    const auto *grad = dh ? static_cast<const uint16_t *>(dh) + first * width : nullptr;
    auto *dst = static_cast<uint16_t *>(out) + first * (dh ? 2 : 1) * width;
    manager.launch(name, 16 * cuda::sm_count(), dh ? 256 : 128, 0, stream, projection, prob + first,
                   grad, dst, dp ? dp + first * (width / 1024) : nullptr,
                   std::min(chunk, rows - int(first)));
  }
}

int64_t mega_moe_return_workspace(const MegaMoETrainArgs &p, bool transpose) {
  if (!p.tiles) return 0;
  // FC2 returns H from I. The dX input has both gate and up gradients.
  const bool local = p.peer[7] && !p.peer[8];
  const auto shape = [&](int h, int i, int topk) {
    return p.n == h && p.k == (transpose ? i : 2 * i) && p.topk == topk;
  };
  const bool latent =
      shape(3584, 3072, 16) &&
      (large_ep32(p) || (latent_ep16(p) && p.capacity >= 4096) || (local && p.tiles >= 384));
  const bool wide = shape(8192, 2048, 10) &&
                    ((p.tiles >= 256 && p.peer[31]) || (local && p.tiles >= 4 * kPanelTiles));
  const bool narrow =
      shape(2048, 512, 8) && (narrow_ep16(p) || (local && !transpose && narrow_owner(p)));
  const bool ep8 =
      local && ((shape(4096, 1024, 10) && p.tiles >= 6 * kPanelTiles) ||
                (shape(3072, 1024, 8) && p.tiles >= 2 * kPanelTiles) ||
                (shape(3584, 3072, 8) && p.tiles >= kPanelTiles && p.tiles <= 3 * kPanelTiles));
  if (!(narrow || latent || wide || ep8) || std::getenv("NVTE_MOE_TRAIN_RETURN") ||
      cuda::max_shared_memory_per_block_optin() < kPanelBytes)
    return 0;
  return 2LL * return_panel(p).step * 256 * p.n;
}

void mega_moe_train_linear(const MegaMoETrainArgs &p, bool pull, bool transpose,
                           cudaStream_t stream, const MegaMoEGradArgs *wgrad,
                           const MegaMoETrainSharedArgs *shared_args, bool situ_grad,
                           void *return_workspace) {
  const bool activation = p.y != nullptr;
  NVTE_CHECK((p.prob != nullptr) == (activation || p.grad_z),
             "FC1 activation needs prob and y together");
  NVTE_CHECK(!activation || (pull && transpose && p.d != nullptr && p.n % 512 == 0),
             "FC1 activation needs a pulled transposed projection with paired columns");
  if (!p.tiles && (!shared_args || !shared_args->rows)) return;
  auto &manager = KernelManager::instance();
  // Give the joint FC2 backward kernel its own symbol for replay attribution.
  const auto name = wgrad ? "nvte_mega_moe_dgrad_wgrad_pull"
                          : concat_strings("nvte_mega_moe_", transpose ? "fwd_" : "dgrad_",
                                           pull ? "pull" : "scatter");
  const bool scatter_only = !pull && p.d == nullptr;
  // The table indexes rounded BF16 gates, independent of FC1 dimensions and EP size.
  // Only the general epilogue also saves the unweighted FP32 activation.
  const bool fast_fc1 = activation && p.raw == nullptr;
  const bool narrow = narrow_ep16(p);
  const bool local = p.peer[7] && !p.peer[8];
  const int sm_limit = cuda::max_shared_memory_per_block_optin();
  const bool panel_supported = sm_limit >= kPanelBytes;
  // FC1 and dX have twice the intermediate width of FC2 and dH.
  const int hidden = pull ? p.k : p.n;
  const int columns = pull ? p.n : p.k;
  const auto shape = [&](int h, int i) {
    return hidden == h && columns == (pull == transpose ? 2 * i : i);
  };
  // The K3 SiTU epilogue uses 192 KiB of GEMM storage and 48 KiB of tables.
  // Keep the arithmetic path for smaller devices, raw saves and A/B tests.
  constexpr int situ_smem = 196608 + 12288 * sizeof(float);
  const bool situ_lut = fast_fc1 && p.situ && p.k == 3584 && p.n == 6144 && sm_limit >= situ_smem &&
                        partition_sms("NVTE_MOE_SITU_FC1_LUT", 1, 0, 1);
  const bool vector_fc1 =
      (fast_fc1 && !p.situ && ((p.k == 5120 && p.n == 4608) || (p.k == 2048 && p.n == 1024))) ||
      (situ_lut && partition_sms("NVTE_MOE_K3_VECTOR_FC1", 1, 0, 1));
  // The fused training backend requires 224 KiB of opt-in shared memory.
  const int sms = cuda::sm_count();
  // Unused peer slots are zero. Slot 8 distinguishes EP8 from EP16.
  const bool qwen_scatter = scatter_only && p.peer[8] == nullptr && p.topk == 8 && p.n == 2048 &&
                            p.k == (transpose ? 512 : 1024) && narrow_owner(p);
  // Keep joint FC2 gradients and the raw-activation epilogue on their existing paths.
  const bool qwen122 = shape(3072, 1024) && p.topk == 8 && p.links && medium_owner(p);
  const bool qwen35 = shape(2048, 512) && p.topk == 8 && p.links && (narrow_owner(p) || narrow);
  const bool wide = shape(3584, 3072) && ((p.topk == 16 && p.links && p.tiles >= 384) ||
                                          (p.topk == 8 && p.tiles <= 3 * kPanelTiles));
  const bool short_ds = shape(5120, 2304) && p.topk == 6 && sparse_owner(p) && fast_fc1 &&
                        p.mask_padding && !p.situ && sm_limit >= kHalfRowBytes;
  const bool fc1_panels = fast_fc1 && !wgrad && sms == 39 && p.peer[7] && p.tiles >= 32 &&
                          (local || (qwen35 && narrow)) && (qwen122 || qwen35 || wide || short_ds);
  const bool prefetch_fc1 =
      fc1_panels && panel_supported && !short_ds && (!qwen35 || narrow) && (!p.situ || vector_fc1);
  const bool register_fc1 =
      !prefetch_fc1 && fc1_panels && !p.situ && (short_ds || qwen122 || (wide && p.topk == 8));
  // Small FC2 tiles favor a warp-bulk return; dX and wider FC2 tiles avoid
  // staging. Both optimized paths specialize the known full-tile strides.
  const int default_return = p.n < 4096 ? 0 : (!transpose || p.n >= 8192 ? 1 : 2);
  const int return_mode =
      scatter_only ? partition_sms("NVTE_MOE_TRAIN_RETURN", default_return, 0, 2) : 0;
  const bool direct_return = return_mode == 1;
  // Small batches cannot amortize the extra transfer launches. Keep the
  // existing activation-gradient epilogue on dH, including partial N tiles.
  const bool bidirectional =
      p.tiles >= 32 && p.peer[7] &&
      ((p.topk == 8 && shape(3072, 1024) && !p.peer[32]) ||
       (local && p.topk == 8 && shape(3584, 3072)) || (local && p.topk == 6 && shape(5120, 2304)));
  const bool large_pull = p.tiles >= 64 && p.peer[7] &&
                          (shape(2048, 512) || shape(2560, 640) || shape(3072, 1024) ||
                           shape(4096, 1024) || shape(8192, 2048));
  const bool swiglu_pull =
      !situ_grad && (transpose != bool(p.grad_z)) && (bidirectional || large_pull);
  const bool dense_pull =
      shape(3584, 3072) && !p.grad_z &&
      (((large_ep32(p) || latent_ep16(p)) && p.links) || (local && p.topk == 8 && p.tiles >= 64));
  // The 768-wide dH projection keeps its separate activation gradient.
  const bool narrow_pull = local && p.topk == 8 && shape(2048, 768) && !p.grad_z && p.tiles >= 64;
  const bool panel_dh =
      !transpose && !p.grad_z &&
      ((narrow && shape(2048, 512) && p.links) ||
       (local && p.topk == 16 && p.links && shape(3584, 3072) && p.tiles >= 384) ||
       (local && p.topk == 6 && shape(5120, 2304) && sparse_owner(p)));
  const bool panels =
      fc1_panels ||
      (!activation && !wgrad && panel_supported &&
       (return_workspace ||
        (pull && !shared_args && (swiglu_pull || dense_pull || narrow_pull || panel_dh))));
  const bool wide_scatter = p.topk == 10 && p.tiles >= 64 && (p.n == 4096 || p.n == 8192) &&
                            p.k == p.n / (transpose ? 4 : 2);
  const bool panel_scatter = panel_supported && scatter_only && !shared_args && !panels &&
                             p.tiles < 256 && (bidirectional || wide_scatter) &&
                             !std::getenv("NVTE_MOE_TRAIN_RETURN");
  const bool full_suffix = wgrad && p.tiles - p.kDgradSuffix == sms;
  const bool split_scatter = qwen_scatter && !shared_args && !panels && !panel_scatter &&
                             !return_mode && sms == 39 && p.tiles <= 4 * sms;
  const bool half_scatter = split_scatter && transpose;
  const bool narrow_scatter = split_scatter && !transpose;
  // Dgrad uses 144 KiB of GEMM scratch alongside the previous 68 KiB result.
  const int smem = (prefetch_fc1 || (!activation && panels) || panel_scatter) ? kPanelBytes
                   : situ_lut                                                 ? situ_smem
                   : narrow_scatter                                           ? 217088
                                    : 196608 + (fast_fc1 ? 8192 * sizeof(float) : 0);
  auto label = concat_strings(
      name, "_k", p.k, "_n", p.n, "_topk", p.topk, scatter_only ? "_direct" : "",
      p.links ? "_fanout" : "", activation ? "_activation" : "", fast_fc1 ? "_fast_table" : "",
      fast_fc1 && p.mask_padding ? "_mask" : "", vector_fc1 ? "_vec8" : "", p.situ ? "_situ" : "",
      situ_lut ? "_lut" : "", half_scatter ? "_m128" : "", narrow_scatter ? "_n128" : "",
      full_suffix ? "_full_suffix" : "", panels ? "_panels" : "",
      prefetch_fc1   ? "_prefetch"
      : register_fc1 ? "_register"
                     : "");
  label += concat_strings("_return", return_mode, p.grad_z ? "_activation_grad" : "",
                          situ_grad ? "_situ_grad" : "");
  const bool compact = panel_scatter && local && p.topk == 6 && sparse_owner(p) && p.n == 5120 &&
                       p.k == (transpose ? 2304 : 4608);
  if (panel_scatter) label += compact ? "_compact_scatter" : "_panel_scatter";
  if (shared_args) {
    const int64_t tasks =
        (int64_t(shared_args->rows) / 256) * ((int64_t(shared_args->n) + 255) / 256);
    NVTE_CHECK(tasks <= INT_MAX - cuda::sm_count(), "Shared task cursor overflow");
    NVTE_CHECK(shared_args->transpose == transpose, "BF16 shared weight orientation mismatch");
    label += concat_strings("_shared_n", shared_args->n, "_k", shared_args->k);
  }
  static std::mutex mutex;
  static std::set<std::pair<int, std::string>> configured;
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(cuda::current_device(), label);
    if (!configured.count(key)) {
      auto includes = headers();
      auto opts = grouped_gemm_rtc::mega_moe_compiler_options();
      opts.insert(
          opts.end(),
          {"-DNVTE_GG_ARCH=89", "-DNVTE_GG_TRANS_A=0",
           concat_strings("-DNVTE_GG_TRANS_B=", static_cast<int>(transpose)),
           "-DNVTE_GG_COMMON_K=1", "-DNVTE_GG_N_EXPAND=1", concat_strings("-DTRAIN_KERNEL=", name),
           concat_strings("-DTRAIN_PULL=", static_cast<int>(pull)),
           concat_strings("-DTRAIN_FANOUT=", static_cast<int>(p.links != nullptr)),
           concat_strings("-DTRAIN_SCATTER_ONLY=", static_cast<int>(scatter_only)),
           concat_strings("-DTRAIN_TOPK=", p.topk), concat_strings("-DTRAIN_K=", p.k),
           concat_strings("-DTRAIN_N=", p.n)});
      const bool split_rows = compact || (panels && short_ds);
      if (split_rows) opts.emplace_back("-DTRAIN_COMPACT_ROWS=1");
      opts.insert(
          opts.end(),
          {concat_strings("-DTRAIN_ACTIVATION=", static_cast<int>(activation)),
           concat_strings("-DTRAIN_FAST_FC1=", static_cast<int>(fast_fc1)),
           concat_strings("-DTRAIN_SITU=", p.situ),
           concat_strings("-DTRAIN_SITU_LUT=", static_cast<int>(situ_lut)),
           concat_strings("-DTRAIN_VECTOR_FC1=", static_cast<int>(vector_fc1 || prefetch_fc1)),
           concat_strings("-DTRAIN_FC1_MASK=", static_cast<int>(fast_fc1 && p.mask_padding))});
      if (half_scatter) opts.emplace_back("-DTRAIN_HALF_SCATTER=1");
      if (narrow_scatter) opts.emplace_back("-DTRAIN_NARROW_SCATTER=1");
      if (wgrad) {
        opts.emplace_back("-DTRAIN_WGRAD=1");
        opts.emplace_back(concat_strings("-DTRAIN_FULL_SUFFIX=", static_cast<int>(full_suffix)));
        includes.push_back({string_code_mega_moe_grad_args_h, "mega_moe_grad_args.h"});
        includes.push_back({string_code_mega_moe_wgrad_cuh, "mega_moe_wgrad.cuh"});
      }
      if (p.grad_z) opts.emplace_back("-DTRAIN_ACTIVATION_GRAD=1");
      if (direct_return) opts.emplace_back("-DTRAIN_DIRECT_RETURN=1");
      if (situ_grad) opts.emplace_back("-DTRAIN_SITU_GRAD=1");
      if (shared_args) {
        opts.insert(
            opts.end(),
            {"-DNVTE_MOE_BF16_SHARED=1", concat_strings("-DTRAIN_SHARED_N=", shared_args->n),
             concat_strings("-DTRAIN_SHARED_K=", shared_args->k),
             concat_strings("-DTRAIN_SHARED_WORKERS=", pull && !transpose ? 8 : 0)});
      }
      if (panel_scatter) {
        opts.emplace_back("-DTRAIN_PANEL_PROJECT=1");
        opts.emplace_back("-DTRAIN_PANEL_SCATTER=1");
      }
      auto compile = [&](const std::string &suffix, int bytes) {
        const auto id = label + suffix;
        manager.compile(id, name, string_code_mega_moe_train_cuh, "mega_moe_train.cu", opts,
                        includes);
        if (bytes)
          manager.set_function_attribute(id, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                         bytes);
      };
      if (panels) {
        opts.emplace_back("-DTRAIN_PANEL_COPY=1");
        compile("_copy", 0);
        opts.back() = "-DTRAIN_PANEL_PROJECT=1";
      }
      if (prefetch_fc1 || register_fc1) {
        opts.emplace_back("-DTRAIN_PREFETCH_FC1=1");
        if (register_fc1) opts.emplace_back("-DTRAIN_REGISTER_FC1=1");
      }
      if (split_rows) {
        opts.emplace_back("-DTRAIN_HALF_ROWS=1");
        compile("_half", kHalfRowBytes);
        opts.pop_back();
      }
      compile("", smem);
      configured.insert(key);
    }
  }
  if (panels && pull) {
    const auto panel = fc1_panels ? fc1_panel(p, short_ds) : projection_panel(p);
    launch_pull_panels(manager, label, p, stream, smem, panel, short_ds);
  } else if (panels) {
    launch_return_panels(manager, label, p, stream, return_workspace);
  } else if (panel_scatter) {
    // Drain short dX tiles first and long FC2 tiles first to reduce the tail at the peer barrier.
    auto launch_half = [&] {
      manager.launch(label + "_half", sms, 512, kHalfRowBytes, stream, p, 0, p.tiles);
    };
    if (compact && !transpose) launch_half();
    manager.launch(label, sms, 512, smem, stream, p, 0, p.tiles);
    if (compact && transpose) launch_half();
  } else if (shared_args) {
    manager.launch_cooperative(label, sms, 512, 196608, stream, *shared_args);
  } else if (wgrad) {
    manager.launch_cooperative(label, sms, 512, smem, stream, p, *wgrad);
  } else if (split_scatter) {
    // One persistent CTA per SM, with eight projection and eight return warps.
    manager.launch(label, sms, 512, smem, stream, p);
  } else if (qwen_scatter && !return_mode) {
    manager.launch(label, 4 * sms, 512, smem, stream, p);
  } else {
    manager.launch_cooperative(label, sms, 512, smem, stream, p);
  }
}

}  // namespace transformer_engine::rtc

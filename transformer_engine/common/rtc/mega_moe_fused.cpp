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
#include "../util/rtc.h"
#include "mega_moe.h"
#include "mega_moe_fused_args.h"
#include "string_code_mega_moe_fused_args_h.h"
#include "string_code_mega_moe_fused_l1_cuh.h"
#include "string_code_mega_moe_fused_l2_cuh.h"
#include "string_code_mega_moe_fused_protocol_cuh.h"
#include "string_code_mega_moe_fused_route_cuh.h"
#include "string_code_mega_moe_grad_args_h.h"
#include "string_code_mega_moe_train_cuh.h"
#include "string_code_mega_moe_bf16_mainloop_cuh.h"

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
  ~PanelStream() {
    cudaEventDestroy(ready);
    cudaStreamDestroy(stream);
  }

  void order(cudaStream_t from, cudaStream_t to) {
    NVTE_CHECK_CUDA(cudaEventRecord(ready, from));
    NVTE_CHECK_CUDA(cudaStreamWaitEvent(to, ready, 0));
  }
};

// An integral number of waves for the 12, 14 and 24 column projections.
constexpr int kPanelTiles = 39;

// For wide FC2 and dX, a 12-tile panel already supplies nearly ten waves of
// work. Shorten the exposed final transfer and keep the two buffers at 96 MiB.
int return_panel_tiles(const MegaMoETrainArgs &p) { return p.n == 8192 ? 12 : kPanelTiles; }

bool large_ep32(const MegaMoETrainArgs &p) {
  return p.topk == 16 && p.peer[31] && !p.peer[32] && p.tiles >= 256;
}

void launch_panels(KernelManager &manager, const std::string &label, MegaMoETrainArgs p,
                   cudaStream_t stream, void *workspace) {
  static thread_local std::map<int, PanelStream> streams;
  auto &copy = streams[cuda::current_device()];
  const auto blocks = cuda::sm_count();
  const auto transfer = label + "_copy";
  // A short prefix starts compute early on small batches. Full input panels
  // thereafter keep the weight-reuse order and the 39-CTA grid intact.
  const bool latent = p.k == 3584 && p.topk == 16;
  const bool short_prefix =
      !workspace && !latent && p.tiles < 256 &&
      (p.k == 8192 || (p.k == 3072 && p.topk == 8) ||
       (!p.peer[8] && (p.topk == 6 || (p.topk == 8 && p.k == 3584))));
  const int step = workspace ? return_panel_tiles(p) : kPanelTiles;
  const int prefix = short_prefix ? step / 3 : step;
  const int count = 1 + (std::max(0, p.tiles - prefix) + step - 1) / step;
  if (!workspace) copy.order(stream, copy.stream);
  try {
    for (int i = 0; i < count; ++i) {
      // Rotate the return order to spread writes across the source ranks.
      const int panel = workspace ? (i + p.rank) % count : i;
      const int first = panel ? prefix + (panel - 1) * step : 0;
      const int end = std::min(prefix + panel * step, p.tiles);
      if (workspace) {
        p.d = static_cast<uint16_t *>(workspace) + (i % 2) * step * 256 * p.n;
        manager.launch(label, blocks, 512, 262144, stream, p, first, end);
        // GEMM i can overlap send i-1. Wait before GEMM i+1 reuses that buffer.
        if (i) copy.order(copy.stream, stream);
        copy.order(stream, copy.stream);
        const int threads = (p.k == 3072 || p.k == 2048) ? 64 : 32;
        manager.launch(transfer, 2 * blocks, threads, 0, copy.stream, p, first, end);
      } else {
        // Fanout links point strictly forward. Later pulls cannot overwrite a
        // projected prefix, so the next pull can run alongside its GEMM.
        // Fill the first panel at full bandwidth. Once projection starts,
        // leave room for the compute CTA and limit competing memory traffic.
        const int copies = latent ? 1 : (i == 0 ? 8 : (p.k == 8192 ? 2 : 1));
        manager.launch(transfer, copies * blocks, 256, 0, copy.stream, p, first, end);
        copy.order(copy.stream, stream);
        manager.launch(label, blocks, 512, 262144, stream, p, first, end);
      }
    }
    if (workspace) copy.order(copy.stream, stream);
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
          {string_code_mega_moe_fused_protocol_cuh, "mega_moe_fused_protocol.cuh"},
          {string_code_mega_moe_bf16_mainloop_cuh, "mega_moe_bf16_mainloop.cuh"}};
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
      auto opts = grouped_gemm_rtc::mega_moe_compiler_options();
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

void mega_moe_train_situ(const void *z, const float *prob, const void *dh, void *out,
                         float *dp, int rows, cudaStream_t stream) {
  if (!rows) return;
  auto &manager = KernelManager::instance();
  const auto name = dh ? "nvte_mega_moe_situ_backward" : "nvte_mega_moe_situ_forward";
  if (!manager.is_compiled(name)) {
    auto opts = grouped_gemm_rtc::mega_moe_compiler_options();
    opts.insert(opts.end(), {"-DTRAIN_SITU_POINTWISE=1", concat_strings("-DTRAIN_KERNEL=", name),
                             concat_strings("-DTRAIN_SITU_BACKWARD=", int(dh != nullptr))});
    manager.compile(name, name, string_code_mega_moe_train_cuh, "mega_moe_train.cu", opts);
  }
  // Bound element offsets to uint32_t even for heavily skewed routing.
  constexpr int width = 3072, chunk = 1 << 19;
  static_assert(2LL * width * chunk <= UINT32_MAX);
  for (int64_t first = 0; first < rows; first += chunk) {
    const auto *projection = static_cast<const uint16_t *>(z) + first * 2 * width;
    const auto *grad = dh ? static_cast<const uint16_t *>(dh) + first * width : nullptr;
    auto *dst = static_cast<uint16_t *>(out) + first * (dh ? 2 : 1) * width;
    manager.launch(name, 16 * cuda::sm_count(), dh ? 256 : 128, 0, stream, projection, prob + first, grad,
                   dst, dp ? dp + first * (width / 1024) : nullptr, std::min(chunk, rows - int(first)));
  }
}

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

void mega_moe_train_linear(const MegaMoETrainArgs &p, bool pull, bool transpose,
                           cudaStream_t stream, const MegaMoETrainSharedArgs *shared_args) {
  mega_moe_train_linear(p, pull, transpose, stream, shared_args, false);
}

void mega_moe_train_linear(const MegaMoETrainArgs &p, bool pull, bool transpose,
                           cudaStream_t stream, const MegaMoETrainSharedArgs *shared_args,
                           bool situ_grad) {
  mega_moe_train_linear(p, pull, transpose, stream, shared_args, situ_grad, nullptr);
}

int64_t mega_moe_return_workspace(const MegaMoETrainArgs &p, bool transpose) {
  const bool latent = large_ep32(p) && p.n == 3584 && p.k == (transpose ? 3072 : 6144);
  const bool wide = p.n == 8192 && p.k == (transpose ? 2048 : 4096) && p.tiles >= 256 &&
                    p.peer[31] && p.topk == 10;
  if ((!latent && !wide) || partition_sms("NVTE_MOE_TRAIN_RETURN", 0, 0, 2) != 0)
    return 0;
  return 2LL * return_panel_tiles(p) * 256 * p.n;
}

void mega_moe_train_linear(const MegaMoETrainArgs &p, bool pull, bool transpose,
                           cudaStream_t stream, const MegaMoETrainSharedArgs *shared_args,
                           bool situ_grad, void *return_workspace) {
  if (!p.tiles && (!shared_args || !shared_args->rows)) return;
  auto &manager = KernelManager::instance();
  const auto name =
      concat_strings("nvte_mega_moe_", transpose ? "fwd_" : "dgrad_", pull ? "pull" : "scatter");
  const bool scatter_only = !pull && p.d == nullptr;
  // Small FC2 tiles favor a warp-bulk return; dX and wider FC2 tiles avoid
  // staging. Both optimized paths specialize the known full-tile strides.
  const int default_return = p.n < 4096 ? 0 : (!transpose || p.n >= 8192 ? 1 : 2);
  const int return_mode =
      scatter_only ? partition_sms("NVTE_MOE_TRAIN_RETURN", default_return, 0, 2) : 0;
  const bool direct_return = return_mode == 1;
  // Small batches cannot amortize the extra transfer launches. Keep the
  // existing activation-gradient epilogue on dH, including partial N tiles.
  const bool local = p.peer[7] && !p.peer[8];
  // FC1 and dX have twice the intermediate width of FC2 and dH.
  const int hidden = pull ? p.k : p.n;
  const int columns = pull ? p.n : p.k;
  const int factor = pull == transpose ? 2 : 1;
  const bool bidirectional =
      p.tiles >= 32 && p.peer[7] &&
      ((p.topk == 8 && hidden == 3072 && columns == factor * 1024 && !p.peer[32]) ||
       (local && p.topk == 8 && hidden == 3584 && columns == factor * 3072) ||
       (local && p.topk == 6 && hidden == 5120 && columns == factor * 2304));
  const bool large_pull =
      p.tiles >= 64 && p.peer[7] &&
      ((hidden == 2048 && columns == factor * 512) ||
       (hidden == 2560 && columns == factor * 640) ||
       ((hidden == 3072 || hidden == 4096) && columns == factor * 1024) ||
       (hidden == 8192 && columns == factor * 2048));
  const bool swiglu_pull = !situ_grad && ((transpose && !p.grad_z) || (!transpose && p.grad_z)) &&
                           (bidirectional || large_pull);
  const bool dense_pull = ((large_ep32(p) && p.links) || (local && p.topk == 8 && p.tiles >= 64)) &&
                          !p.grad_z && p.k == 3584 && p.n == (transpose ? 6144 : 3072);
  const bool panels = return_workspace || (pull && !shared_args && (swiglu_pull || dense_pull));
  const bool wide_scatter = p.topk == 10 && p.tiles >= 64 && (p.n == 4096 || p.n == 8192) &&
                            p.k == p.n / (transpose ? 4 : 2);
  const bool panel_scatter = scatter_only && !shared_args && !panels && p.tiles < 256 &&
                             (bidirectional || wide_scatter) && !std::getenv("NVTE_MOE_TRAIN_RETURN");
  auto label = concat_strings(name, "_k", p.k, "_n", p.n, "_topk", p.topk, "_peers",
                              MegaMoETrainArgs::kMaxPeers, scatter_only ? "_direct" : "", "_return",
                              return_mode, p.links ? "_fanout" : "",
                              p.grad_z ? "_activation_grad" : "", situ_grad ? "_situ" : "");
  if (panels) label += "_panels";
  if (panel_scatter) label += "_panel_scatter";
  if (shared_args) {
    const int64_t tasks = (int64_t(shared_args->rows) / 256) *
                          ((int64_t(shared_args->n) + 255) / 256);
    NVTE_CHECK(tasks <= INT_MAX - cuda::sm_count(), "Shared task cursor overflow");
    NVTE_CHECK(shared_args->transpose == transpose, "BF16 shared weight orientation mismatch");
    label += concat_strings("_shared_n", shared_args->n, "_k", shared_args->k);
  }
  static std::mutex mutex;
  static std::set<std::pair<int, std::string>> configured;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!configured.count({cuda::current_device(), label})) {
      auto opts = grouped_gemm_rtc::mega_moe_compiler_options();
      opts.insert(
          opts.end(),
          {"-DNVTE_GG_ARCH=89", "-DNVTE_GG_TRANS_A=0",
           concat_strings("-DNVTE_GG_TRANS_B=", static_cast<int>(transpose)),
           "-DNVTE_GG_COMMON_K=1", "-DNVTE_GG_N_EXPAND=1", concat_strings("-DTRAIN_KERNEL=", name),
           concat_strings("-DTRAIN_PULL=", static_cast<int>(pull)),
           concat_strings("-DTRAIN_FANOUT=", static_cast<int>(p.links != nullptr)),
           concat_strings("-DTRAIN_ACTIVATION_GRAD=", static_cast<int>(p.grad_z != nullptr)),
           concat_strings("-DTRAIN_SCATTER_ONLY=", static_cast<int>(scatter_only)),
           concat_strings("-DTRAIN_DIRECT_RETURN=", static_cast<int>(direct_return)),
           concat_strings("-DTRAIN_STATIC_RETURN=", static_cast<int>(return_mode == 2)),
           concat_strings("-DTRAIN_TOPK=", p.topk), concat_strings("-DTRAIN_K=", p.k),
           concat_strings("-DTRAIN_N=", p.n)});
      if (situ_grad) opts.emplace_back("-DTRAIN_SITU_GRAD=1");
      if (shared_args) {
        opts.insert(opts.end(), {"-DNVTE_MOE_BF16_SHARED=1",
                    concat_strings("-DTRAIN_SHARED_N=", shared_args->n),
                    concat_strings("-DTRAIN_SHARED_K=", shared_args->k),
                    concat_strings("-DTRAIN_SHARED_WORKERS=", pull && !transpose ? 8 : 0)});
      }
      if (panels) {
        opts.emplace_back("-DTRAIN_PANEL_COPY=1");
        manager.compile(label + "_copy", name, string_code_mega_moe_train_cuh, "mega_moe_train.cu",
                        opts, headers());
        opts.back() = "-DTRAIN_PANEL_PROJECT=1";
      } else if (panel_scatter) {
        opts.emplace_back("-DTRAIN_PANEL_PROJECT=1");
        opts.emplace_back("-DTRAIN_PANEL_SCATTER=1");
      }
      manager.compile(label, name, string_code_mega_moe_train_cuh, "mega_moe_train.cu", opts,
                      headers());
      manager.set_function_attribute(label, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                     (panels || panel_scatter) ? 262144 : 196608);
      configured.insert({cuda::current_device(), label});
    }
  }
  if (panels)
    launch_panels(manager, label, p, stream, return_workspace);
  else if (panel_scatter)
    manager.launch(label, cuda::sm_count(), 512, 262144, stream, p, 0, p.tiles);
  else if (shared_args)
    manager.launch_cooperative(label, cuda::sm_count(), 512, 196608, stream, *shared_args);
  else if (scatter_only && p.peer[8] == nullptr && p.topk == 8 && p.n == 2048 &&
           p.k == (transpose ? 512 : 1024) && p.capacity == 4096 &&
           p.tiles >= 3 * cuda::sm_count())
    manager.launch(label, 4 * cuda::sm_count(), 512, 196608, stream, p);
  else
    manager.launch_cooperative(label, cuda::sm_count(), 512, 196608, stream, p);
}

}  // namespace transformer_engine::rtc

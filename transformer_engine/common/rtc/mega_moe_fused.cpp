/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <mutex>
#include <set>

#include "../gemm/cutlass_grouped_gemm_rtc_kernel.h"
#include "../util/rtc.h"
#include "mega_moe.h"
#include "mega_moe_fused_args.h"
#include "string_code_mega_moe_fp8_cuh.h"
#include "string_code_mega_moe_fused_args_h.h"
#include "string_code_mega_moe_fused_l1_cuh.h"
#include "string_code_mega_moe_fused_l2_cuh.h"
#include "string_code_mega_moe_fused_protocol_cuh.h"
#include "string_code_mega_moe_fused_route_cuh.h"
#include "string_code_mega_moe_grad_args_h.h"
#include "string_code_mega_moe_train_cuh.h"

namespace transformer_engine::rtc {
namespace {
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

void mega_moe_train_linear(const MegaMoETrainArgs &p, bool pull, bool transpose,
                           cudaStream_t stream) {
  if (!p.tiles) return;
  auto &manager = KernelManager::instance();
  const auto name =
      concat_strings("nvte_mega_moe_", transpose ? "fwd_" : "dgrad_", pull ? "pull" : "scatter");
  const bool scatter_only = !pull && p.d == nullptr;
  const auto label = concat_strings(name, "_k", p.k, "_n", p.n, "_topk", p.topk,
                                    scatter_only ? "_direct" : "", p.links ? "_fanout" : "");
  static std::mutex mutex;
  static std::set<std::pair<int, std::string>> configured;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!configured.count({cuda::current_device(), label})) {
      auto opts = grouped_gemm_rtc::actlize_compiler_options();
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
      manager.compile(label, name, string_code_mega_moe_train_cuh, "mega_moe_train.cu", opts,
                      headers());
      manager.set_function_attribute(label, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                     196608);
      configured.insert({cuda::current_device(), label});
    }
  }
  const int sms = cuda::sm_count();
  // The peer array is zero-initialized and contains either eight or sixteen nonempty buffers.
  // Direct scatter has no grid barrier. With at least three waves of row tiles, its eight
  // column tiles per row provide enough work for four waves of independently scheduled CTAs.
  if (scatter_only && p.peer[8] == nullptr && p.topk == 8 && p.n == 2048 &&
      p.k == (transpose ? 512 : 1024) && p.capacity == 4096 && p.tiles >= 3 * sms) {
    manager.launch(label, 4 * sms, 512, 196608, stream, p);
  } else {
    manager.launch_cooperative(label, sms, 512, 196608, stream, p);
  }
}
void mega_moe_fp8_train_linear(const MegaMoEFP8TrainArgs &p, bool pull, bool scatter, bool input_grad,
                               int reserve_sms, cudaStream_t stream,
                               const MegaMoEFP8TrainSharedArgs *shared_args,
                               const MegaMoEActivationGradArgs *activation_grad) {
  NVTE_CHECK(reserve_sms >= 0 && reserve_sms < cuda::sm_count(),
             "Invalid FP8 input-gradient SM reservation");
  NVTE_CHECK(!reserve_sms || (!pull && scatter && input_grad),
             "SM reservation requires an FP8 input-gradient scatter");
  // Empty owners still publish their source tokens to other ranks.
  if (!p.tiles && !pull && (!shared_args || !shared_args->rows)) return;
  auto &manager = KernelManager::instance();
  const std::string name = "nvte_mega_moe_fp8_train_linear";
  const bool padded_fc2 = p.n >= 8192 || (p.n >= 3072 && p.k >= 3072) ||
                          (p.n >= 2048 && int64_t(p.n) * p.k <= 4 * 1024 * 1024);
  const int default_return = input_grad ? 1 : padded_fc2 ? 2 : 0;
  const int return_mode =
      scatter ? partition_sms("NVTE_MOE_TRAIN_RETURN", default_return, 0, 2) : 1;
  // Keep sparse-layout tuning within the measured short-source workloads.
  // With longer inputs, a hot owner can also exceed this row threshold even
  // without much padding; it should retain the regular projection schedule.
  const bool sparse_owner = p.capacity <= 2048 &&
      int64_t(p.tiles) * 256 >= int64_t(p.capacity) * p.topk * 3 / 2;
  const int tile_m = pull && (p.k >= 4096 || p.n % 256 != 0) &&
                             !(sparse_owner && p.n % 256 == 0) ? 256 : 128;
  const int tile_n = 32768 / tile_m;
  const bool small_source =
      pull && ((p.k <= 3072 && p.n <= 2048) || (p.k >= 4096 && p.n <= 2048));
  const bool narrow = pull && p.k == 3072 && (p.n == 1024 || p.n == 2048);
  const int m_group = narrow && !shared_args && p.capacity >= 8192 ? 16 : 1;
  const int quant_ctas = sparse_owner ? std::min(16, static_cast<int>((int64_t(p.capacity) + 127) / 128))
                                      : small_source ? 16 : 28;
  const int copy_ctas = sparse_owner ? 16 : narrow ? 20 : small_source ? 16 : 8;
  NVTE_CHECK(!pull || quant_ctas + copy_ctas <= cuda::sm_count(),
             "FP8 producers must fit the cooperative grid");
  auto label =
      concat_strings(name, "_k", p.k, "_n", p.n, "_topk", p.topk, "_pull", static_cast<int>(pull),
                     "_scatter", static_cast<int>(scatter), "_return", return_mode, "_m", tile_m,
                     "_n", tile_n, "_q", quant_ctas, "c", copy_ctas, "_mg", m_group, "_empty",
                     static_cast<int>(sparse_owner), activation_grad ? "_activation_grad" : "");
  if (shared_args) {
    // A CTA makes at most one failed shared claim after all tasks are assigned.
    const int64_t tasks = (int64_t(shared_args->rows) / 256) *
                          ((int64_t(shared_args->n) + 255) / 256);
    NVTE_CHECK(tasks <= INT_MAX - cuda::sm_count(), "Shared task cursor overflow");
    label += concat_strings("_shared_n", shared_args->n, "_k", shared_args->k,
                            "_t", shared_args->transpose);
  }
  const int shared = (tile_m + tile_n) * 128 * 4 + (tile_m == 256 ? 8192 : 4096);
  static std::mutex mutex;
  static std::set<std::pair<int, std::string>> configured;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!configured.count({cuda::current_device(), label})) {
      auto opts = mega_moe_fp8_compiler_options();
      opts.insert(
          opts.end(),
          {"-DNVTE_MOE_FP8_LINEAR=1", "-DNVTE_MOE_FP8_DW=0",
           concat_strings("-DTRAIN_FP8_ACTIVATION_GRAD=",
                          static_cast<int>(activation_grad != nullptr)),
           concat_strings("-DTRAIN_FP8_M_GROUP=", m_group),
           concat_strings("-DTRAIN_FP8_SKIP_EMPTY=", static_cast<int>(sparse_owner)),
           concat_strings("-DTRAIN_FP8_QUANT_CTAS=", quant_ctas),
           concat_strings("-DTRAIN_FP8_COPY_CTAS=", copy_ctas),
           concat_strings("-DTRAIN_FP8_M=", tile_m), concat_strings("-DTRAIN_FP8_N=", tile_n),
           concat_strings("-DTRAIN_FP8_BULK_RETURN=", static_cast<int>(return_mode != 1)),
           concat_strings("-DTRAIN_FP8_PADDED_RETURN=", static_cast<int>(return_mode == 2)),
           concat_strings("-DTRAIN_KERNEL=", name),
           concat_strings("-DTRAIN_PULL=", static_cast<int>(pull)),
           concat_strings("-DTRAIN_SCATTER_ONLY=", static_cast<int>(scatter)),
           concat_strings("-DTRAIN_TOPK=", p.topk), concat_strings("-DTRAIN_K=", p.k),
           concat_strings("-DTRAIN_N=", p.n)});
      if (shared_args) {
        opts.insert(opts.end(), {"-DNVTE_MOE_FP8_SHARED=1",
                    concat_strings("-DTRAIN_SHARED_N=", shared_args->n),
                    concat_strings("-DTRAIN_SHARED_K=", shared_args->k),
                    concat_strings("-DTRAIN_SHARED_TRANSPOSE=", shared_args->transpose)});
      }
      auto extra = headers();
      extra.push_back({string_code_mega_moe_grad_args_h, "mega_moe_grad_args.h"});
      manager.compile(label, name, string_code_mega_moe_fp8_cuh, "mega_moe_fp8.cu", opts,
                      extra);
      manager.set_function_attribute(label, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                     shared);
      configured.insert({cuda::current_device(), label});
    }
  }
  auto launch = [&](const auto &args) {
    if (activation_grad) {
      manager.launch_cooperative(label, cuda::sm_count(), 512, shared, stream, args,
                                 *activation_grad);
    } else if (reserve_sms) {
      // Scatter has no cross-CTA readiness waits. Leave CUs for independent
      // DW operand packing while its native GEMM/peer stores proceed.
      manager.launch(label, cuda::sm_count() - reserve_sms, 512, shared, stream, args);
    } else {
      manager.launch_cooperative(label, cuda::sm_count(), 512, shared, stream, args);
    }
  };
  if (shared_args) {
    launch(*shared_args);
  } else {
    launch(p);
  }
}
void mega_moe_fp8_activation(const MegaMoEActivationArgs &p, cudaStream_t stream) {
  if (!p.rows) return;
  const int threads = p.rows >= 65536 ? 256 : 512;
  const auto name = "nvte_mega_moe_fp8_activation";
  const auto label = concat_strings(name, "_threads", threads);
  auto &manager = KernelManager::instance();
  if (!manager.is_compiled(label)) {
    auto opts = mega_moe_fp8_compiler_options();
    opts.insert(opts.end(), {"-DNVTE_MOE_FP8_ACTIVATION=1",
                            concat_strings("-DACTIVATION_THREADS=", threads)});
    auto extra = headers();
    extra.push_back({string_code_mega_moe_grad_args_h, "mega_moe_grad_args.h"});
    manager.compile(label, name, string_code_mega_moe_fp8_cuh, "mega_moe_fp8.cu", opts, extra);
  }
  manager.launch(label, (p.rows / 128) * (p.width / 128), threads, 33600, stream, p);
}

void mega_moe_fp8_wgrad_panels(const MegaMoEWgradPanelArgs &p, cudaStream_t stream) {
  if (!p.rows) return;
  constexpr auto name = "nvte_mega_moe_fp8_wgrad_panels";
  auto &manager = KernelManager::instance();
  if (!manager.is_compiled(name)) {
    auto opts = grouped_gemm_rtc::actlize_compiler_options();
    opts.push_back("-DNVTE_MOE_FP8_WGRAD_PANELS=1");
    auto extra = headers();
    extra.push_back({string_code_mega_moe_grad_args_h, "mega_moe_grad_args.h"});
    manager.compile(name, name, string_code_mega_moe_fp8_cuh, "mega_moe_fp8.cu", opts, extra);
  }
  const int groups = (p.features[0] + p.features[1]) / 64 + p.features[2] / 128;
  manager.launch(name, dim3(groups, p.rows / 128), 256, 128 * 33 * sizeof(unsigned), stream, p);
}

void mega_moe_fp8_activation_backward(const MegaMoEActivationGradArgs &p, cudaStream_t stream) {
  if (!p.rows) return;
  const int threads = p.width <= 3072 ? 64 : 128;
  const auto name = "nvte_mega_moe_fp8_activation_backward";
  const auto label = concat_strings(name, "_threads", threads);
  auto &manager = KernelManager::instance();
  if (!manager.is_compiled(label)) {
    auto opts = mega_moe_fp8_compiler_options();
    opts.insert(opts.end(), {"-DNVTE_MOE_FP8_ACTIVATION_BACKWARD=1",
                            concat_strings("-DACTIVATION_THREADS=", threads)});
    auto extra = headers();
    extra.push_back({string_code_mega_moe_grad_args_h, "mega_moe_grad_args.h"});
    manager.compile(label, name, string_code_mega_moe_fp8_cuh, "mega_moe_fp8.cu", opts, extra);
  }
  manager.launch(label, p.rows, threads, 0, stream, p);
}
}  // namespace transformer_engine::rtc

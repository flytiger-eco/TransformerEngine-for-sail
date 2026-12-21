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
void mega_moe_fp8_weight_layout(const MegaMoEFP8WeightArgs &p, int experts, bool transpose,
                                cudaStream_t stream, int pack) {
  constexpr auto name = "nvte_mega_moe_fp8_weight_layout";
  const auto label = concat_strings(name, transpose ? "_transpose" : "_quantize", "_pack", pack);
  auto &manager = KernelManager::instance();
  if (!manager.is_compiled(label)) {
    auto opts = grouped_gemm_rtc::actlize_compiler_options();
    opts.insert(opts.end(), {"-DNVTE_MOE_FP8_WEIGHT_LAYOUT=1",
                             concat_strings("-DTRAIN_WEIGHT_PACK=", pack),
                             concat_strings("-DTRANSPOSE_BYTES=", static_cast<int>(transpose))});
    auto extra = headers();
    extra.push_back({string_code_mega_moe_grad_args_h, "mega_moe_grad_args.h"});
    manager.compile(label, name, string_code_mega_moe_fp8_cuh, "mega_moe_fp8.cu", opts, extra);
  }
  manager.launch(label, dim3(p.k / 128, p.n / 128, experts), 256, 0, stream, p);
}

// Wider projections provide more compute per row of peer traffic.
static int dispatch_sms(const MegaMoEFP8TrainArgs &p) {
  const int k = p.k;
  if (p.peer[31] && !p.peer[32]) {
    if (k == 8192 && p.experts == 16) return p.n == 4096 ? 6 : 8;
    if (k <= 4096 && p.n <= 2048) return k == 3072 ? 10 : 12;
  }
  if (!p.peer[8] && p.capacity >= 4096 && p.experts == 64 && k == 4096 && p.n == 1024)
    return 9;
  // Size the trailing copy grid together with the prefix chosen in train_linear.
  if (k == 2048 && p.topk == 8 && p.capacity == 8192 && p.peer[7] && !p.peer[8] &&
      ((p.experts == 32 && p.n == 512) || (p.experts == 16 && p.n == 1536))) return 4;
  return k <= 2560 ? 8 : k >= 8192 ? 3 : 6;
}

void mega_moe_fp8_dispatch(const MegaMoEFP8TrainArgs &p, cudaStream_t stream) {
  if (!p.tiles) return;
  constexpr auto name = "nvte_mega_moe_fp8_dispatch";
  const auto label = concat_strings(name, "_k", p.k, "_topk", p.topk);
  auto &manager = KernelManager::instance();
  if (!manager.is_compiled(label)) {
    auto opts = mega_moe_fp8_compiler_options();
    opts.insert(opts.end(), {"-DNVTE_MOE_FP8_DISPATCH=1", concat_strings("-DTRAIN_K=", p.k),
                             concat_strings("-DTRAIN_TOPK=", p.topk)});
    auto extra = headers();
    extra.push_back({string_code_mega_moe_grad_args_h, "mega_moe_grad_args.h"});
    manager.compile(label, name, string_code_mega_moe_fp8_cuh, "mega_moe_fp8.cu", opts, extra);
  }
  // Only the second transfer shares CUs with the preceding projection.
  const int sms = p.first_tile ? dispatch_sms(p) : cuda::sm_count();
  // Queue more independent warps on staged peer reads with fanout.
  const int blocks = p.links && p.capacity >= 4096 ? 24 : 8;
  manager.launch(label, blocks * sms, 256, 0, stream, p);
}

void mega_moe_fp8_train_linear(const MegaMoEFP8TrainArgs &p, bool pull, bool scatter, bool input_grad,
                               int reserve_sms, cudaStream_t stream,
                               const MegaMoEFP8TrainSharedArgs *shared_args,
                               const MegaMoEActivationGradArgs *activation_grad, bool packed,
                               bool mixed) {
  NVTE_CHECK(reserve_sms >= 0 && reserve_sms < cuda::sm_count(),
             "Invalid FP8 input-gradient SM reservation");
  NVTE_CHECK(!reserve_sms || (!pull && ((scatter && input_grad) || (mixed && !scatter))),
             "SM reservation requires an FP8 input-gradient scatter or staged projection");
  // Empty owners still publish their source tokens to other ranks.
  if (!p.tiles && !pull && (!shared_args || !shared_args->rows)) return;
  auto &manager = KernelManager::instance();
  const std::string name = "nvte_mega_moe_fp8_train_linear";
  const bool padded_fc2 = p.n >= 8192 || (p.n >= 3072 && p.k >= 3072) ||
                          (p.n >= 2048 && int64_t(p.n) * p.k <= 4 * 1024 * 1024);
  const bool small_return = p.n <= 3072 && !shared_args && !p.peer[8];
  const int inner = p.experts == 32 ? 512 : p.experts == 16 ? 768 : 0;
  const bool narrow_projection = small_return && p.peer[7] && !packed && scatter && p.n == 2048 &&
                          inner && p.k == (input_grad ? 2 : 1) * inner &&
                        p.topk == 8;
  const bool narrow_ep8 = narrow_projection && p.capacity == 8192;
  const bool i512 = narrow_projection && inner == 512 &&
                    p.capacity >= 2048 && p.capacity <= 16384;
  const bool padded_return = !shared_args && p.capacity >= 2048 &&
      ((p.peer[31] && !p.peer[32] &&
        ((p.n == 3072 && p.experts == 8 && p.topk == 8 && (p.k == 1024 || p.k == 2048)) ||
         (p.experts == 16 && p.topk == 10 && (p.n == 2560 || p.n == 4096 || p.n == 8192) &&
          p.k == p.n / (input_grad ? 2 : 4)))) ||
       (!p.peer[8] && p.capacity >= 4096 && p.experts == 64 && p.n == 4096 && p.k == 2048));
  const int default_return = narrow_ep8 && !i512 && !input_grad ? 0 :
                             (small_return || padded_return) ? 2 : input_grad ? 1 : padded_fc2 ? 2 : 0;
  const int return_mode =
      scatter ? partition_sms("NVTE_MOE_TRAIN_RETURN", default_return, 0, 2) : 1;
  // Keep sparse-layout tuning within the measured short-source workloads.
  // With longer inputs, a hot owner can also exceed this row threshold even
  // without much padding; it should retain the regular projection schedule.
  const bool sparse_owner = p.capacity <= 2048 &&
      int64_t(p.tiles) * 128 >= int64_t(p.capacity) * p.topk * 3 / 2;
  // When an expert typically needs just over one 128-row panel, borrow
  // half of the next panel in the same expert and skip its empty tail.
  // Dispatch and DW keep their original 128-row metadata and scales.
  const int64_t routes = int64_t(p.capacity) * p.topk;
  const bool extended = sparse_owner && !pull && !shared_args && !activation_grad &&
                        !p.peer[8] && p.n % 256 == 0 && p.end_tile - p.first_tile >= 2 &&
                        routes > 128 * p.experts && routes <= 192 * p.experts;
  const bool wide_pull = pull && (p.k >= 4096 || p.n % 256 != 0) &&
                         !(sparse_owner && p.n % 256 == 0);
  // For short-K EP8 FC2, produce two 512-byte remote stores per warp.
  // Keep the 128-row dispatch layout and split each panel between two CTAs.
  const bool wide_fc2 = !input_grad && !mixed &&
                        ((narrow_ep8 && return_mode == 0) || (i512 && return_mode == 2));
  const int tile_m = wide_fc2 ? 64 : (mixed || extended) ? 192 : wide_pull ? 256 : 128;
  const bool staged = !pull && !scatter && !shared_args && !activation_grad;
  const bool split_mixed = mixed && (p.first_tile || p.end_tile < p.tiles);
  const bool small = staged && p.n % 256 != 0;
  const int tile_n = wide_fc2 ? 512 : small || wide_pull ? 128 : 256;
  // Trading a mainloop stage for a separate output tile lets the previous
  // BF16 return overlap the next projection. K1024 covers all eight sends.
  const bool pipe_shape = (i512 && input_grad) || (p.n == 2048 && (p.k == 768 || p.k == 1536)) ||
                          (p.n == 2560 && (p.k == 640 || p.k == 1280)) ||
                          ((p.n == 3072 || p.n == 4096) && (p.k == 1024 || p.k == 2048));
  const bool pipe_return = scatter && tile_m == 128 && !packed && !shared_args &&
                           !sparse_owner && return_mode == 2 && pipe_shape &&
                           ((p.peer[7] && !p.peer[8]) || (p.peer[31] && !p.peer[32])) &&
                           p.capacity >= 2048 && p.capacity <= 16384;
  const int stages = small || wide_fc2 || pipe_return ? 3 : 4;
  const bool small_source =
      pull && ((p.k <= 3072 && p.n <= 2048) || (p.k >= 4096 && p.n <= 2048));
  const bool narrow = pull && p.k == 3072 && (p.n == 1024 || p.n == 2048);
  // On short batches with at most one mean 128-row panel per expert,
  // adjacent column tiles reuse the same dispatch rows and scale factors.
  const bool short_batch = !pull && !shared_args && p.capacity <= 1024 && p.topk == 6 &&
                           routes <= 128 * p.experts;
  const int m_group = wide_fc2 ? 2
                             : (narrow_ep8 || (i512 && p.capacity < 8192)) ? 1
                             : mixed ? (staged && p.k >= 4096 ? 16 : 2)
                             : short_batch ? 1 : extended ? (scatter ? 1 : 2)
                             : staged ? (p.k >= 8192 || p.k == 3072 ? 16 : 32)
                             : scatter && input_grad && !shared_args ? 2
                             : narrow && !shared_args && p.capacity >= 8192 ? 16 : 1;
  const int quant_ctas = sparse_owner ? std::min(16, static_cast<int>((int64_t(p.capacity) + 127) / 128))
                                      : small_source ? 16 : 28;
  const int copy_ctas = sparse_owner ? 16 : narrow ? 20 : small_source ? 16 : 8;
  NVTE_CHECK(!pull || quant_ctas + copy_ctas <= cuda::sm_count(),
             "FP8 producers must fit the cooperative grid");
  auto label =
      concat_strings(name, "_k", p.k, "_n", p.n, "_topk", p.topk, "_pull", static_cast<int>(pull),
                     "_scatter", static_cast<int>(scatter), "_return", return_mode, "_m", tile_m,
                     "_n", tile_n, "_q", quant_ctas, "c", copy_ctas, "_mg", m_group, "_empty",
                     static_cast<int>(sparse_owner), activation_grad ? "_activation_grad" : "",
                     packed ? "_packed" : "", split_mixed ? "_split_mixed" : mixed ? "_mixed" : "");
  if (pipe_return) label += "_pipe_return";
  if (shared_args) {
    // A CTA makes at most one failed shared claim after all tasks are assigned.
    const int64_t tasks = (int64_t(shared_args->rows) / 256) *
                          ((int64_t(shared_args->n) + 255) / 256);
    NVTE_CHECK(tasks <= INT_MAX - cuda::sm_count(), "Shared task cursor overflow");
    label += concat_strings("_shared_n", shared_args->n, "_k", shared_args->k,
                            "_t", shared_args->transpose);
  }
  const int shared = (tile_m + tile_n) * 128 * stages + (tile_m == 128 ? 4096 : 8192) +
                     (pipe_return ? tile_m * (tile_n + 16) * 2 : 0);
  static std::mutex mutex;
  static std::set<std::pair<int, std::string>> configured;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!configured.count({cuda::current_device(), label})) {
      auto opts = mega_moe_fp8_compiler_options();
      opts.insert(
          opts.end(),
          {"-DNVTE_MOE_FP8_LINEAR=1", "-DNVTE_MOE_FP8_DW=0",
           concat_strings("-DTRAIN_PACKED=", static_cast<int>(packed)),
           concat_strings("-DTRAIN_FP8_ACTIVATION_GRAD=",
                          static_cast<int>(activation_grad != nullptr)),
           concat_strings("-DTRAIN_FP8_STAGES=", stages),
           concat_strings("-DTRAIN_FP8_M_GROUP=", m_group),
           concat_strings("-DTRAIN_FP8_MIXED=", static_cast<int>(mixed)),
           concat_strings("-DTRAIN_FP8_SPLIT_MIXED=", static_cast<int>(split_mixed)),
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
      if (pipe_return) opts.emplace_back("-DTRAIN_FP8_PIPE_RETURN=1");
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
  if (staged) {
    // No producer CTAs or peer waits remain. Keep both narrow tiles resident.
    const int sms = cuda::sm_count() - (p.end_tile < p.tiles ? dispatch_sms(p) : reserve_sms);
    const int blocks = sms * (small ? 2 : 1);
    manager.launch(label, blocks, small ? 256 : 512, shared, stream, p);
    return;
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
void mega_moe_fp8_activation(const MegaMoEActivationArgs &p, cudaStream_t stream, bool situ) {
  if (!p.rows) return;
  const int threads = p.columns ? 512 : 256;
  const auto name = "nvte_mega_moe_fp8_activation";
  const auto label = concat_strings(name, "_threads", threads, situ ? "_situ" : "");
  auto &manager = KernelManager::instance();
  if (!manager.is_compiled(label)) {
    auto opts = grouped_gemm_rtc::actlize_compiler_options();
    opts.insert(opts.end(), {"-DNVTE_MOE_FP8_ACTIVATION=1",
                            concat_strings("-DACTIVATION_THREADS=", threads)});
    if (situ) opts.push_back("-DNVTE_MOE_FP8_SITU=1");
    if (!p.columns) opts.push_back("-DNVTE_MOE_FP8_ROW_ONLY=1");
    auto extra = headers();
    extra.push_back({string_code_mega_moe_grad_args_h, "mega_moe_grad_args.h"});
    manager.compile(label, name, string_code_mega_moe_fp8_cuh, "mega_moe_fp8.cu", opts, extra);
  }
  const int smem = p.columns ? (128 * 36 + threads / 32) * sizeof(unsigned) : 0;
  manager.launch(label, (p.rows / 128) * (p.width / 128), threads, smem, stream, p);
}

void mega_moe_fp8_wgrad_panels(const MegaMoEWgradPanelArgs &p, cudaStream_t stream, bool staged_x) {
  if (!p.rows) return;
  constexpr auto name = "nvte_mega_moe_fp8_wgrad_panels";
  // Offsets advance in multiples of 128 bytes. A sliced operand may
  // start eight bytes into the allocation, so select the load width once.
  const bool aligned = ((reinterpret_cast<uintptr_t>(p.input[0]) |
                         reinterpret_cast<uintptr_t>(p.input[1]) |
                         reinterpret_cast<uintptr_t>(p.input[2])) & 15) == 0;
  const auto label = concat_strings(name, aligned ? "_16" : "_8", staged_x ? "_staged" : "");
  auto &manager = KernelManager::instance();
  if (!manager.is_compiled(label)) {
    auto opts = grouped_gemm_rtc::actlize_compiler_options();
    opts.push_back("-DNVTE_MOE_FP8_WGRAD_PANELS=1");
    opts.emplace_back(concat_strings("-DNVTE_MOE_FP8_STAGED_X=", static_cast<int>(staged_x)));
    auto extra = headers();
    extra.push_back({string_code_mega_moe_grad_args_h, "mega_moe_grad_args.h"});
    opts.emplace_back(concat_strings("-DNVTE_MOE_FP8_PANEL_ALIGNED=", static_cast<int>(aligned)));
    manager.compile(label, name, string_code_mega_moe_fp8_cuh, "mega_moe_fp8.cu", opts, extra);
  }
  const int groups = (p.features[0] + p.features[1]) / 64 + p.features[2] / 128;
  const dim3 grid = (staged_x || p.rows >= 196608) ? dim3(groups, p.rows / 128) : dim3(p.rows / 128, groups);
  manager.launch(label, grid, 128, (128 * 33 + 4) * sizeof(unsigned), stream, p);
}

void mega_moe_fp8_activation_backward(const MegaMoEActivationGradArgs &p, cudaStream_t stream, bool situ) {
  if (!p.rows) return;
  const int groups = p.width <= 3072 ? 2 : 4;
  const auto name = "nvte_mega_moe_fp8_activation_backward";
  const auto label = concat_strings(name, "_groups", groups, situ ? "_situ" : "");
  auto &manager = KernelManager::instance();
  if (!manager.is_compiled(label)) {
    auto opts = mega_moe_fp8_compiler_options();
    opts.insert(opts.end(), {"-DNVTE_MOE_FP8_ACTIVATION_BACKWARD=1",
                            concat_strings("-DACTIVATION_GROUPS=", groups)});
    if (situ) opts.push_back("-DNVTE_MOE_FP8_SITU=1");
    auto extra = headers();
    extra.push_back({string_code_mega_moe_grad_args_h, "mega_moe_grad_args.h"});
    manager.compile(label, name, string_code_mega_moe_fp8_cuh, "mega_moe_fp8.cu", opts, extra);
  }
  manager.launch(label, p.rows, 32, 0, stream, p);
}
}  // namespace transformer_engine::rtc

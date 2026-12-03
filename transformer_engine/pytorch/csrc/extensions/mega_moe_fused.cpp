/*************************************************************************
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/EmptyTensor.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>

#include "common/rtc/mega_moe.h"
#include "common/rtc/mega_moe_fused_args.h"
#include "pybind.h"

namespace transformer_engine::pytorch {
namespace {
using at::Tensor;
using Weights = std::vector<Tensor>;
using rtc::MegaMoEFusedArgs;

// Peers use identical byte offsets in their IPC-mapped storage. Local scratch
// covers the worst case where every valid slot on every source selects this rank.
struct FusedLayout {
  int64_t counts, routes, inputs, returns, peer_bytes;
  int64_t inverse, activated, weights, ready, work_count, local_bytes;

  FusedLayout(int64_t capacity, int64_t h, int64_t i, int64_t e, int64_t world, int64_t topk) {
    TORCH_CHECK(world > 0 && world <= MegaMoEFusedArgs::kMaxRanks && topk > 0 && topk <= 8,
                "Invalid fused MegaMoE EP/top-k");
    TORCH_CHECK(capacity > 0 && capacity <= (INT_MAX - 256 * e) / (world * topk) && h > 0 &&
                    h <= INT_MAX && i > 0 && i <= INT_MAX / 2 && e > 0 &&
                    e <= MegaMoEFusedArgs::kMaxExperts,
                "Invalid fused MegaMoE workspace shape");
    int64_t cursor = 0;
    auto reserve = [&](int64_t n, int64_t size) {
      const int64_t offset = cursor;
      TORCH_CHECK(n <= (INT64_MAX - cursor - 511) / size, "MegaMoE workspace size overflow");
      cursor = (cursor + n * size + 511) / 512 * 512;
      return offset;
    };
    const int64_t slots = topk * capacity;
    const int64_t rows = world * slots + e * 256;
    counts = reserve(world * e, 4);
    routes = reserve(world * e * slots, 8);
    inputs = reserve(capacity, 2 * h);
    returns = reserve(rows, 2 * h);
    peer_bytes = cursor;
    cursor = 0;
    inverse = reserve(slots, 4);
    activated = reserve(rows, 2 * i);
    weights = reserve(rows, 4);
    ready = reserve((rows + 255) / 256, 4);
    work_count = reserve(1, 4);
    local_bytes = cursor;
  }
};

bool fused_available() {
  if (!rtc::mega_moe_grouped_forward_supported()) return false;
  const auto *device = at::cuda::getCurrentDeviceProperties();
  return device->canMapHostMemory && device->cooperativeLaunch &&
         device->multiProcessorCount >= 2 && device->sharedMemPerBlockOptin >= 229376 + 256;
}

std::tuple<int64_t, int64_t, int64_t, int64_t> workspace_sizes(int capacity, int hidden,
                                                               int intermediate, int experts,
                                                               int world, int topk) {
  FusedLayout layout(capacity, hidden, intermediate, experts, world, topk);
  return {layout.peer_bytes, layout.local_bytes, layout.ready, layout.local_bytes - layout.ready};
}

// Keep the CPU mailbox and its completion event for the lifetime of a workspace.
struct FusedStatus {
  Tensor host;
  int *mapped;
  at::cuda::CUDAEvent ready;

  explicit FusedStatus(const Tensor &control)
      : host(at::empty({2},
                       at::TensorOptions().dtype(at::kInt).device(at::kCPU).pinned_memory(true))) {
    c10::cuda::CUDAGuard guard(control.device());
    void *address = nullptr;
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&address, host.data_ptr(), 0));
    mapped = static_cast<int *>(address);
  }
};

std::tuple<Tensor, int, int> fused_forward(const Tensor &x, const Tensor &ids, const Tensor &probs,
                                           const Weights &fc1, const Weights &fc2,
                                           const Weights &control, const Weights &payload,
                                           const std::optional<Tensor> &scratch,
                                           FusedStatus &mailbox, int rank, int capacity,
                                           int epoch) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && ids.dim() == 2 && ids.device() == x.device() &&
                  ids.scalar_type() == at::kInt && ids.size(0) == x.size(0) && ids.size(1) > 0 &&
                  ids.size(1) <= INT_MAX && probs.sizes() == ids.sizes() &&
                  probs.device() == x.device() && probs.scalar_type() == at::kFloat &&
                  !fc2.empty() && fc1.size() == fc2.size() && fc2[0].dim() == 2 &&
                  x.size(0) <= INT_MAX && x.size(1) <= INT_MAX && fc2[0].size(1) <= INT_MAX / 2 &&
                  fc1.size() <= INT_MAX / 2,
              "Invalid fused MegaMoE inputs");
  TORCH_CHECK(control.size() > 0 && control.size() <= MegaMoEFusedArgs::kMaxRanks && rank >= 0 &&
                  rank < control.size() && epoch > 0,
              "Invalid fused MegaMoE control workspace");
  TORCH_CHECK(control[rank].is_cuda(), "Expected a device control buffer");
  c10::cuda::CUDAGuard guard(control[rank].device());
  auto stream = at::cuda::getCurrentCUDAStream();
  MegaMoEFusedArgs p{};
  p.tokens = x.size(0);
  p.hidden = x.size(1);
  p.intermediate = fc2[0].size(1);
  p.experts = fc2.size();
  p.rank = rank;
  p.world = control.size();
  p.topk = ids.size(1);
  p.epoch = epoch;
  p.capacity = capacity;
  p.x = x.data_ptr();
  p.ids = ids.data_ptr<int>();
  p.probs = probs.data_ptr<float>();
  p.x_stride0 = x.stride(0);
  p.x_stride1 = x.stride(1);
  p.id_stride0 = ids.stride(0);
  p.id_stride1 = ids.stride(1);
  p.prob_stride0 = probs.stride(0);
  p.prob_stride1 = probs.stride(1);
  for (int r = 0; r < p.world; ++r) {
    TORCH_CHECK(control[r].device() == control[rank].device() &&
                    control[r].scalar_type() == at::kInt && control[r].is_contiguous() &&
                    control[r].numel() >= MegaMoEFusedArgs::kControlWords,
                "Invalid peer control buffer");
    p.control[r] = control[r].data_ptr<int>();
  }
  p.status = p.control[rank] + MegaMoEFusedArgs::kControlWords - 4;
  p.host_status = mailbox.mapped;

  bool eligible = x.device() == control[rank].device() && x.scalar_type() == at::kBFloat16 &&
                  p.topk <= 8 && p.hidden > 0 && p.intermediate > 0 && p.hidden % 256 == 0 &&
                  p.intermediate % 256 == 0 && p.experts <= p.kMaxExperts &&
                  p.tokens < (INT_MAX - 8192) / (p.world * p.topk);
  for (int e = 0; eligible && e < p.experts; ++e) {
    auto usable = [&](const Tensor &w, int rows, int cols) {
      return w.sizes() == at::IntArrayRef({rows, cols}) && w.device() == x.device() &&
             w.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
             reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0;
    };
    eligible =
        usable(fc1[e], 2 * p.intermediate, p.hidden) && usable(fc2[e], p.hidden, p.intermediate);
    p.w1[e] = fc1[e].data_ptr();
    p.w2[e] = fc2[e].data_ptr();
  }
  // An admissible rank with insufficient capacity still enters pre_dispatch. All
  // ranks see the same resize/fallback decision even when only one input changed.
  Tensor out;
  p.eligible = eligible ? p.kNeedsCapacity : p.kUnsupported;
  if (eligible && capacity > 0 && p.tokens <= capacity) {
    FusedLayout layout(capacity, p.hidden, p.intermediate, p.experts, p.world, p.topk);
    auto bytes = [&](const Tensor &t, int64_t n) {
      TORCH_CHECK(t.device() == x.device() && t.scalar_type() == at::kByte && t.is_contiguous() &&
                      t.numel() >= n,
                  "Invalid fused MegaMoE payload workspace");
      return t.data_ptr<uint8_t>();
    };
    TORCH_CHECK(payload.size() == p.world && scratch.has_value(),
                "Missing fused MegaMoE workspace");
    for (int r = 0; r < p.world; ++r) {
      auto base = bytes(payload[r], layout.peer_bytes);
      p.counts[r] = reinterpret_cast<int *>(base + layout.counts);
      p.source_routes[r] = reinterpret_cast<unsigned long long *>(base + layout.routes);
      p.source_x[r] = base + layout.inputs;
      p.return_slots[r] = base + layout.returns;
    }
    auto local = bytes(*scratch, layout.local_bytes);
    p.slot_rows = reinterpret_cast<int *>(local + layout.inverse);
    p.packed_x = p.return_slots[rank];
    p.activation = local + layout.activated;
    p.packed_probs = reinterpret_cast<float *>(local + layout.weights);
    p.tile_ready = reinterpret_cast<int *>(local + layout.ready);
    p.work_count = reinterpret_cast<int *>(local + layout.work_count);
    try {
      out = at::empty({p.tokens, p.hidden}, x.options());
      p.output = out.data_ptr();
      p.eligible = p.kReady;
    } catch (const c10::OutOfMemoryError &) {
      // Let the peer retire its speculative kernels without waiting for this rank.
      p.eligible = p.kOutputAllocationFailed;
    }
  }

  rtc::mega_moe_fused_pre_dispatch(p, stream);
  // The public operator reports invalid IDs on all ranks. Only two status words
  // cross to the host; expert counts, offsets and routing tables stay on device.
  mailbox.ready.record(stream);
  if (p.eligible == p.kReady) {
    // Enqueue both layers immediately. A failed collective admission makes both
    // kernels exit before touching payloads or entering their peer protocol.
    rtc::mega_moe_fused_layers(p, stream);
  }
  mailbox.ready.synchronize();
  auto status = mailbox.host.data_ptr<int>();
  return {out, status[0], status[1]};
}
}  // namespace

static rtc::MegaMoEFP8TrainSharedArgs shared_projection(
    const Tensor &a, const std::optional<Tensor> &shared_input,
    const std::optional<Tensor> &shared_weight, const std::optional<Tensor> &shared_output,
    bool shared_transpose) {
  const bool paired = shared_input.has_value();
  TORCH_CHECK(paired == shared_weight.has_value() && paired == shared_output.has_value(),
              "Shared projection requires input, weight and output");
  rtc::MegaMoEFP8TrainSharedArgs shared{};
  if (paired) {
    for (const auto *tensor : {&*shared_input, &*shared_weight, &*shared_output}) {
      TORCH_CHECK(tensor->device() == a.device() && tensor->scalar_type() == at::kBFloat16 &&
                      tensor->dim() == 2 && tensor->is_contiguous() &&
                      reinterpret_cast<uintptr_t>(tensor->data_ptr()) % 16 == 0,
                  "Shared projection requires aligned contiguous BF16 matrices on the routed device");
    }
    const auto m = shared_input->size(0), k = shared_input->size(1);
    const auto n = shared_output->size(1);
    TORCH_CHECK(m <= INT_MAX && k > 0 && k <= INT_MAX && n > 0 && n <= INT_MAX &&
                    m % 256 == 0 && k % 128 == 0 && n % 128 == 0 &&
                    (m / 256) * ((n + 255) / 256) <= INT_MAX &&
                    shared_output->size(0) == m &&
                    shared_weight->size(0) == (shared_transpose ? n : k) &&
                    shared_weight->size(1) == (shared_transpose ? k : n),
                "Invalid shared projection dimensions");
    shared.a = shared_input->data_ptr();
    shared.weight = shared_weight->data_ptr();
    shared.d = shared_output->data_ptr();
    shared.rows = m;
    shared.n = n;
    shared.k = k;
    shared.transpose = shared_transpose;
  }
  return shared;
}

// Internal entry point. route/expert come from the collectively validated router.
static Tensor train_linear(const Tensor &a, const Weights &w, const Tensor &route,
                           const Tensor &expert, const Weights &peers, int rank, int capacity,
                           bool pull, bool transpose, bool scatter_only, int topk,
                           const std::optional<Tensor> &links) {
  TORCH_CHECK(topk == 6 || topk == 8, "Unsupported MegaMoE training top-k");
  TORCH_CHECK(!scatter_only || !pull, "Scatter-only mode needs a return operation");
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && a.dim() == 2 &&
                  a.scalar_type() == at::kBFloat16 && !w.empty() &&
                  w.size() <= rtc::MegaMoETrainArgs::kMaxExperts && rank >= 0 &&
                  static_cast<size_t>(rank) < peers.size() &&
                  (peers.size() == 8 || peers.size() == rtc::MegaMoETrainArgs::kMaxPeers) &&
                  capacity > 0 && a.size(0) <= INT_MAX && a.size(1) > 0 && a.size(1) <= INT_MAX,
              "Invalid MegaMoE training operands");
  c10::cuda::CUDAGuard guard(a.device());
  TORCH_CHECK(route.device() == a.device() && route.is_contiguous() &&
                  route.scalar_type() == at::kLong && expert.device() == a.device() &&
                  expert.is_contiguous() && expert.scalar_type() == at::kInt &&
                  expert.numel() * 256 == a.size(0) && route.numel() == a.size(0),
              "Invalid owner tile plan");
  rtc::MegaMoETrainArgs p{};
  p.rank = rank;
  p.capacity = capacity;
  p.topk = topk;
  p.tiles = expert.numel();
  p.k = a.size(1);
  TORCH_CHECK(w.front().dim() == 2 && w.front().size(transpose ? 0 : 1) <= INT_MAX);
  p.n = w.front().size(transpose ? 0 : 1);
  TORCH_CHECK(
      p.n > 0 && p.n % 256 == 0 && p.k % 256 == 0 && int64_t(p.tiles) * (p.n / 256) < INT_MAX,
      "Unsupported training tile shape");
  for (size_t i = 0; i < w.size(); ++i) {
    TORCH_CHECK(w[i].device() == a.device() && w[i].is_contiguous() &&
                w[i].scalar_type() == a.scalar_type() && w[i].sizes() == w.front().sizes() &&
                w[i].size(transpose ? 1 : 0) == p.k);
    p.weight[i] = w[i].data_ptr();
  }
  for (size_t r = 0; r < peers.size(); ++r) {
    TORCH_CHECK(peers[r].device() == a.device() && peers[r].is_contiguous() &&
                peers[r].scalar_type() == a.scalar_type() && peers[r].dim() == 2 &&
                peers[r].size(0) == (1LL + topk) * capacity &&
                peers[r].size(1) == (pull ? p.k : p.n));
    p.peer[r] = peers[r].data_ptr();
  }
  auto d = scatter_only ? Tensor() : at::empty({a.size(0), p.n}, a.options());
  auto flags = at::zeros({pull ? 2 : 0}, expert.options());
  p.a = a.data_ptr();
  p.d = scatter_only ? nullptr : d.data_ptr();
  p.route = route.data_ptr<int64_t>();
  p.expert = expert.data_ptr<int>();
  if (links) {
    TORCH_CHECK(pull && links->device() == a.device() && links->is_contiguous() &&
                    links->scalar_type() == at::kInt && links->dim() == 1 &&
                    links->numel() == a.size(0),
                "Invalid source-token fanout");
    p.links = links->data_ptr<int>();
  }
  p.ready = flags.data_ptr<int>();
  rtc::mega_moe_train_linear(p, pull, transpose, at::cuda::getCurrentCUDAStream());
  return d;
}

// Older private callers supply one owner per 256 rows. The training router
// emits 128-row ownership directly, so its hot path needs no expansion.
static Tensor fp8_tiles(const Tensor &tiles, int64_t rows) {
  TORCH_CHECK(tiles.is_cuda() && tiles.is_contiguous() && tiles.scalar_type() == at::kInt &&
                  tiles.dim() == 1 && rows % 128 == 0,
              "Invalid FP8 expert tiles");
  if (tiles.numel() == rows / 128) return tiles;
  TORCH_CHECK(rows % 256 == 0 && tiles.numel() == rows / 256, "Invalid FP8 tile count");
  return tiles.repeat_interleave(2);
}

static void fp8_activation(const Tensor &z, const Tensor &prob, const Tensor &q,
                            const Tensor &scale, const Tensor &columns,
                            const Tensor &column_scale, const Tensor &offsets,
                            const Tensor &tiles, bool situ) {
  TORCH_CHECK(z.is_cuda() && z.dim() == 2 && z.is_contiguous() &&
                  z.scalar_type() == at::kBFloat16 && z.size(0) <= INT_MAX &&
                  z.size(0) % 128 == 0 && z.size(1) > 0 && z.size(1) <= INT_MAX &&
                  z.size(1) % 256 == 0 && reinterpret_cast<uintptr_t>(z.data_ptr()) % 8 == 0,
              "Invalid FP8 activation input");
  c10::cuda::CUDAGuard guard(z.device());
  const int rows = z.size(0), width = z.size(1) / 2;
  const auto expert = fp8_tiles(tiles, z.size(0));
  TORCH_CHECK(int64_t(rows / 128) * (width / 128) <= INT_MAX);
  const bool row_only = !columns.numel() && !column_scale.numel();
  for (const auto* value : {&prob, &q, &scale, &columns, &column_scale, &offsets, &expert})
    TORCH_CHECK(value->device() == z.device() && value->is_contiguous(),
                "FP8 activation operands must be contiguous on the input device");
  TORCH_CHECK(prob.scalar_type() == at::kFloat && prob.dim() == 1 && prob.numel() == rows &&
                  q.scalar_type() == at::kFloat8_e4m3fn && q.dim() == 2 &&
                  q.size(0) == rows && q.size(1) == width && (row_only || columns.sizes() == q.sizes()) &&
                  columns.scalar_type() == q.scalar_type() &&
                  scale.scalar_type() == at::kFloat && scale.dim() == 2 &&
                  scale.size(0) == width / 128 && scale.size(1) == rows &&
                  column_scale.scalar_type() == at::kFloat && column_scale.dim() == 1 &&
                  (row_only || column_scale.numel() == int64_t(rows / 128) * (width / 128)) &&
                  offsets.scalar_type() == at::kInt && offsets.dim() == 1 && offsets.numel() > 1 &&
                  expert.scalar_type() == at::kInt && expert.dim() == 1 && expert.numel() == rows / 128 &&
                  reinterpret_cast<uintptr_t>(q.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(columns.data_ptr()) % 4 == 0,
              "Invalid FP8 activation output or owner layout");
  rtc::MegaMoEActivationArgs p{z.data_ptr(), prob.data_ptr<float>(), q.data_ptr(),
                              scale.data_ptr<float>(), row_only ? nullptr : columns.data_ptr(),
                              row_only ? nullptr : column_scale.data_ptr<float>(),
                              offsets.data_ptr<int>(), expert.data_ptr<int>(), rows, width};
  rtc::mega_moe_fp8_activation(p, at::cuda::getCurrentCUDAStream(), situ);
}

static std::vector<Tensor> fp8_wgrad_panels(const Weights &inputs, const Weights &scales,
                                           const Tensor &tiles, const Tensor &offsets,
                                           const Tensor &reduction_rows,
                                           const Weights &workspace, bool staged_x, bool dense) {
  // Pack (dY, dZ, X) together, or X independently while dH is running.
  TORCH_CHECK(!inputs.empty() && inputs.size() <= 3 && scales.size() == inputs.size(),
              "Expected X, (dY, dZ) or (dY, dZ, X) for FP8 DW");
  const int count = static_cast<int>(inputs.size());
  const auto &dy = inputs[0];
  TORCH_CHECK(dy.is_cuda() && dy.dim() == 2 && dy.size(0) <= 65535 * 128 &&
                  dy.size(0) % 128 == 0, "Invalid FP8 DW owner rows");
  c10::cuda::CUDAGuard guard(dy.device());
  const int rows = dy.size(0);
  const auto expert = fp8_tiles(tiles, rows);
  const auto hidden = dy.size(1);
  const auto experts = reduction_rows.numel();
  TORCH_CHECK(hidden > 0 && hidden <= 32768 && hidden % 128 == 0 &&
                  experts > 0 &&
                  experts <= rtc::MegaMoEFP8TrainArgs::kMaxExperts,
              "Unsupported FP8 DW panel geometry");
  for (const Tensor *meta : {&expert, &offsets, &reduction_rows})
    TORCH_CHECK(meta->device() == dy.device() && meta->is_contiguous() &&
                    meta->scalar_type() == at::kInt && meta->dim() == 1,
                "Invalid FP8 DW route metadata");
  TORCH_CHECK(expert.numel() == rows / 128 && offsets.numel() == experts + 1, "Invalid FP8 DW owner plan");

  rtc::MegaMoEWgradPanelArgs p{};
  p.expert = expert.data_ptr<int>();
  p.offsets = offsets.data_ptr<int>();
  p.reduction_rows = reduction_rows.data_ptr<int>();
  p.rows = rows;
  p.experts = experts;
  TORCH_CHECK(workspace.empty() || workspace.size() == inputs.size(), "Invalid DW workspace count");
  std::vector<Tensor> result(2 * count);
  for (int j = 0; j < count; ++j) {
    const int i = count == 1 ? 2 : j;
    const auto &x = inputs[j], &sf = scales[j];
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) <= 32768 && x.size(1) % 128 == 0,
                "Invalid FP8 DW operand width");
    const auto cols = i == 1 ? x.size(1) : hidden;
    TORCH_CHECK(x.device() == dy.device() && x.scalar_type() == at::kFloat8_e4m3fn &&
                    x.is_contiguous() && x.size(0) == rows && x.size(1) == cols &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0 &&
                    sf.device() == dy.device() && sf.scalar_type() == at::kFloat &&
                    sf.is_contiguous() && sf.dim() == 2 && sf.size(0) == cols / 128 &&
                    sf.size(1) == rows && reinterpret_cast<uintptr_t>(sf.data_ptr()) % 16 == 0,
                "Invalid FP8 DW operand or row scales");
    if (workspace.empty()) {
      // With 128-row routing, every panel contains at least one live row.
      result[j] = dense ? Tensor(at::detail::empty_cuda(x.sizes(), x.scalar_type(), x.device(),
                                                        std::nullopt))
                        : at::empty_like(x);
    } else {
      const auto &panel = workspace[j];
      TORCH_CHECK(panel.device() == dy.device() && panel.scalar_type() == x.scalar_type() &&
                      panel.sizes() == x.sizes() && panel.is_contiguous() &&
                      reinterpret_cast<uintptr_t>(panel.data_ptr()) % 16 == 0,
                  "Invalid DW panel destination");
      for (int idx = 0; idx < count; ++idx) {
        TORCH_CHECK(!panel.is_alias_of(inputs[idx]) && !panel.is_alias_of(scales[idx]) &&
                        (idx == j || !panel.is_alias_of(workspace[idx])),
                    "DW panels must have independent storage");
      }
      TORCH_CHECK(!panel.is_alias_of(tiles) && !panel.is_alias_of(offsets) &&
                      !panel.is_alias_of(reduction_rows), "DW panel aliases routing metadata");
      result[j] = panel;
    }
    result[j + count] = i < 2 ? at::empty({rows / 128, cols / 64}, sf.options())
                          : at::empty({int64_t(rows / 128) * (cols / 128)}, sf.options());
    p.features[i] = cols;
    p.input[i] = static_cast<const unsigned char *>(x.data_ptr());
    p.row_scale[i] = sf.data_ptr<float>();
    p.output[i] = static_cast<unsigned char *>(result[j].data_ptr());
    p.column_scale[i] = result[j + count].data_ptr<float>();
  }
  // Only the final input of a complete triplet is a source X staged
  // with a positive 128-column scale, never a dY or dZ row.
  if (staged_x) {
    const int dz = p.features[1];
    const bool supported =
        (hidden == 2048 && ((experts == 32 && dz == 1024) || (experts == 16 && dz == 1536))) ||
        (hidden == 3072 && experts == 8 && dz == 2048) ||
        (experts == 16 && (hidden == 2560 || hidden == 4096 || hidden == 8192) && dz == hidden / 2);
    TORCH_CHECK(count == 3 && supported, "Unsupported staged X panel layout");
  }
  rtc::mega_moe_fp8_wgrad_panels(p, at::cuda::getCurrentCUDAStream(), staged_x);
  return result;
}

static void fp8_activation_backward(const Tensor &z, const Tensor &grad, const Tensor &prob,
                                    const Tensor &q, const Tensor &scale, const Tensor &dp, bool situ) {
  TORCH_CHECK(z.is_cuda() && z.dim() == 2 && z.is_contiguous() &&
                  z.scalar_type() == at::kBFloat16 && z.size(0) <= INT_MAX &&
                  z.size(1) > 0 && z.size(1) <= INT_MAX && z.size(1) % 256 == 0 &&
                  reinterpret_cast<uintptr_t>(z.data_ptr()) % 8 == 0,
              "Invalid FP8 activation gradient input");
  c10::cuda::CUDAGuard guard(z.device());
  const int rows = z.size(0), width = z.size(1) / 2;
  for (const auto *v : {&grad, &prob, &q, &scale, &dp})
    TORCH_CHECK(v->device() == z.device() && v->is_contiguous(),
                "FP8 activation gradient operands must be contiguous on the input device");
  TORCH_CHECK(grad.scalar_type() == at::kBFloat16 && grad.dim() == 2 &&
                  grad.size(0) == rows && grad.size(1) == width &&
                  reinterpret_cast<uintptr_t>(grad.data_ptr()) % 8 == 0 &&
                  prob.scalar_type() == at::kFloat && prob.dim() == 1 && prob.numel() == rows &&
                  q.scalar_type() == at::kFloat8_e4m3fn && q.sizes() == z.sizes() &&
                  reinterpret_cast<uintptr_t>(q.data_ptr()) % 4 == 0 &&
                  scale.scalar_type() == at::kFloat && scale.dim() == 2 &&
                  scale.size(0) == 2 * width / 128 && scale.size(1) == rows &&
                  dp.scalar_type() == at::kFloat && dp.dim() == 1 && dp.numel() == rows,
              "Invalid FP8 activation gradient outputs");
  rtc::MegaMoEActivationGradArgs p{z.data_ptr(), grad.data_ptr(), prob.data_ptr<float>(),
                                   q.data_ptr(), scale.data_ptr<float>(), dp.data_ptr<float>(),
                                   rows, width};
  rtc::mega_moe_fp8_activation_backward(p, at::cuda::getCurrentCUDAStream(), situ);
}

static Tensor fp8_train_linear_impl(
    const Tensor &a, const Tensor &sa, const Weights &w, const Weights &sw, const Tensor &route,
    const Tensor &tiles, const Weights &peers, int rank, int capacity,
    const std::optional<Tensor> &source, bool scatter, int topk, bool input_grad, int reserve_sms,
    const std::optional<Tensor> &shared_input, const std::optional<Tensor> &shared_weight,
    const std::optional<Tensor> &shared_output, bool shared_transpose,
    const rtc::MegaMoEActivationGradArgs *epilogue, bool staged = false,
    const std::optional<Tensor> &links = std::nullopt, bool packed = false) {
  TORCH_CHECK(
      a.is_cuda() && a.is_contiguous() && a.dim() == 2 && a.scalar_type() == at::kFloat8_e4m3fn &&
          a.size(0) <= INT_MAX && !w.empty() && w.size() <= rtc::MegaMoEFP8TrainArgs::kMaxExperts &&
          sw.size() == w.size() && rank >= 0 && size_t(rank) < peers.size() &&
          (peers.size() == 8 || peers.size() == 16 || peers.size() == 32 || peers.size() == 64) &&
          capacity > 0 && (topk == 6 || topk == 8 || topk == 10 || topk == 16),
      "Invalid FP8 training operands");
  c10::cuda::CUDAGuard guard(a.device());
  // A 2D plan stores the number of wide tiles followed by (base row, expert)
  // pairs. The physical row count and scale stride still use 128-row panels.
  const bool mixed = tiles.dim() == 2;
  const auto expert = mixed ? tiles : fp8_tiles(tiles, a.size(0));
  TORCH_CHECK(rtc::mega_moe_grouped_forward_supported(), "FP8 MegaMoE requires PPU0015");
  TORCH_CHECK(!source || !scatter, "Source dispatch cannot scatter results");
  TORCH_CHECK((staged && !shared_input) || a.size(0) % 256 == 0 || scatter,
              "Raw FP8 source kernels require complete 256-row expert tiles");
  TORCH_CHECK(!input_grad || scatter, "Input-gradient return requires scatter output");
  const bool staged_gradient = mixed && staged && source && !shared_input && !scatter;
  TORCH_CHECK(reserve_sms >= 0 && (!reserve_sms || (input_grad && scatter && !source) || staged_gradient),
              "SM reservation requires an FP8 input-gradient scatter or staged projection");
  const bool batch = w.size() == 1 && w.front().dim() == 3;
  TORCH_CHECK((batch || w.front().dim() == 2) && w.front().size(-2) <= INT_MAX &&
              a.size(1) <= INT_MAX);
  if (batch) {
    TORCH_CHECK(w.front().size(0) > 0 && w.front().size(0) <= rtc::MegaMoEFP8TrainArgs::kMaxExperts);
  }
  rtc::MegaMoEFP8TrainArgs p{};
  p.k = a.size(1);
  p.n = w.front().size(-2);
  p.tiles = a.size(0) / 128;
  p.end_tile = p.tiles;
  p.experts = batch ? w.front().size(0) : static_cast<int>(w.size());
  p.rank = rank;
  p.capacity = capacity;
  p.topk = topk;
  TORCH_CHECK(p.k >= 512 && p.k % 128 == 0 && p.n > 0 && p.n % 128 == 0 &&
                  (!source || p.k % 512 == 0) && (source || p.n % 256 == 0) &&
                  int64_t(p.tiles) * (p.n / 128) < INT_MAX,
              "Unsupported FP8 tile dimensions");
  TORCH_CHECK(route.device() == a.device() && route.is_contiguous() &&
                  route.scalar_type() == at::kLong && route.numel() == a.size(0) &&
                  expert.device() == a.device() && expert.is_contiguous() &&
                  expert.scalar_type() == at::kInt && a.size(0) % 128 == 0,
              "Invalid FP8 owner plan");
  TORCH_CHECK(sa.device() == a.device() && sa.scalar_type() == at::kFloat && sa.is_contiguous() &&
                  sa.dim() == 2 && sa.size(0) == p.k / 128 && sa.size(1) == a.size(0),
              "Expected [K/128,owner rows] FP8 scales");
  // A single batched allocation avoids constructing a Python tensor per expert.
  // Padded scale strides keep the first block of each expert aligned.
  if (batch) {
    const auto &data = w.front(), &scale = sw.front();
    TORCH_CHECK(data.device() == a.device() && data.scalar_type() == a.scalar_type() &&
                    data.is_contiguous() && data.size(2) == p.k &&
                    scale.device() == a.device() && scale.scalar_type() == at::kFloat &&
                    scale.dim() == 3 && scale.size(0) == p.experts &&
                    scale.size(1) == p.n / 128 && scale.size(2) == p.k / 128 &&
                    scale.stride(2) == 1 && scale.stride(1) == p.k / 128 &&
                    scale.stride(0) >= scale.size(1) * scale.size(2) && scale.stride(0) % 64 == 0,
                "Invalid batched FP8 layout");
    for (int i = 0; i < p.experts; ++i) {
      p.weight[i] = static_cast<unsigned char *>(data.data_ptr()) + i * data.stride(0);
      p.weight_scale[i] = scale.data_ptr<float>() + i * scale.stride(0);
    }
  } else {
    for (size_t i = 0; i < w.size(); ++i) {
      TORCH_CHECK(w[i].device() == a.device() && w[i].scalar_type() == a.scalar_type() &&
                      w[i].is_contiguous() && w[i].sizes() == w.front().sizes() &&
                      w[i].size(1) == p.k && sw[i].device() == a.device() &&
                      sw[i].scalar_type() == at::kFloat && sw[i].is_contiguous() &&
                      sw[i].dim() == 2 && sw[i].size(0) == p.n / 128 && sw[i].size(1) == p.k / 128,
                  "Invalid FP8 expert weights or block scales");
      p.weight[i] = w[i].data_ptr();
      p.weight_scale[i] = sw[i].data_ptr<float>();
    }
  }
  for (size_t r = 0; r < peers.size(); ++r) {
    TORCH_CHECK(peers[r].device() == a.device() && peers[r].scalar_type() == at::kBFloat16 &&
                    peers[r].is_contiguous() && peers[r].dim() == 2 &&
                    peers[r].size(0) == (1LL + topk) * capacity &&
                    peers[r].size(1) == (source ? p.k : p.n),
                "Invalid FP8 symmetric workspace");
    p.peer[r] = peers[r].data_ptr();
  }
  if (source) {
    TORCH_CHECK(source->device() == a.device() && source->scalar_type() == at::kBFloat16 &&
                    source->is_contiguous() && source->dim() == 2 && source->size(0) <= capacity &&
                    source->size(1) == p.k,
                "Invalid FP8 source tokens");
    p.source = source->data_ptr();
    p.source_rows = source->size(0);
  }
  const bool paired = shared_input.has_value();
  auto shared = shared_projection(a, shared_input, shared_weight, shared_output, shared_transpose);
  // Staged projections overwrite every output row, including padding.
  Tensor output;
  if (!scatter && !epilogue) {
    output = staged
                 ? Tensor(at::detail::empty_cuda({a.size(0), p.n}, at::kBFloat16, a.device(),
                                                 std::nullopt))
                 : at::empty({a.size(0), p.n}, a.options().dtype(at::kBFloat16));
  }
  // Keep the shared cursor 512 bytes from the route counter, independently of
  // the allocator's base alignment.
  TORCH_CHECK(!staged || (source && !paired && !epilogue),
              "Staged FP8 inputs require an unpaired source projection");
  if (links) {
    TORCH_CHECK(staged && links->device() == a.device() && links->is_contiguous() &&
                    links->scalar_type() == at::kInt && links->dim() == 1 &&
                    links->numel() == a.size(0),
                "Expected one contiguous int32 fanout link per staged FP8 row");
    p.links = links->data_ptr<int>();
  }
  const bool pull = source && !staged;
  if (mixed) {
    TORCH_CHECK(!pull && !paired && !epilogue && !packed && p.n % 256 == 0 &&
                    tiles.size(0) == p.tiles + 1 && tiles.size(1) == 2,
                "Invalid mixed FP8 projection plan");
  }
  const int64_t shared_cursor = int64_t(p.tiles) + 128;
  auto ready = at::zeros({paired ? shared_cursor + 1 : pull ? int64_t(p.tiles) + 1 : 0},
                         expert.options());
  p.a = a.data_ptr();
  p.scale_a = sa.data_ptr<float>();
  p.d = output.defined() ? output.data_ptr() : nullptr;
  p.ready = ready.data_ptr<int>();
  p.route = route.data_ptr();
  p.expert = expert.data_ptr<int>();
  if (paired) {
    shared.routed = p;
    shared.next = ready.data_ptr<int>() + shared_cursor;
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (staged) {
    // Fanout chains only point to later rows. The prefix fills all of its
    // inputs, including duplicates, before the tail reads any peer buffer.
    // Small batches cannot amortize the extra launch and stream handoff.
    // Only complete 192-row tiles can run before the second dispatch.
    const bool latent = (peers.size() == 16 || peers.size() == 32) && p.k == 3584 &&
                        (p.n == 6144 || p.n == 3072) && p.topk == 16;
    const bool split_shape = (peers.size() == 8 || peers.size() == 32) &&
                     ((p.topk == 8 && p.k == 2048 && p.n == 1536) ||
                      (p.topk == 10 && (p.k == 2560 || p.k == 4096 || p.k == 8192) && p.n == p.k / 2) ||
                      (p.topk == 8 && p.k == 3072 && (p.n == 2048 || p.n == 1024)));
    const bool split_mixed = mixed && (latent || split_shape);
    const bool fixed_prefix = !packed && p.capacity == 8192 && p.k == 2048 && p.topk == 8 &&
                              ((p.experts == 32 && (p.n == 512 || p.n == 1024)) ||
                               (p.experts == 16 && (p.n == 768 || p.n == 1536)));
    const int prefix = p.n == 512 ? 320 : p.n == 768 ? 224 : 192;
    const bool split_staged = !mixed && links && (peers.size() == 8 || peers.size() == 32);
    if (p.tiles >= 160 && (split_mixed || split_staged)) {
      if (split_mixed) {
        // Stage more rows when there is less computation per byte transferred.
        // Three 128-row panels supply two 192-row tiles.
        p.end_tile = p.tiles * (p.n == 6144 ? 2 : peers.size() == 32 && !latent ? 4 : 3) / 10;
        if (peers.size() != 32) p.end_tile -= p.end_tile % 3;
      } else if (peers.size() == 32) {
        // Fill enough rows to hide the longer tail transfer across hosts.
        if (p.k == 8192) {
          p.end_tile = p.tiles * (p.n == 4096 ? 11 : 15) / 50;
        } else {
          p.end_tile = p.tiles * (p.k == 3072 ? 7 : p.n <= p.k / 4 ? 9 : 8) / 20;
        }
      } else {
        p.end_tile = fixed_prefix ? std::min(prefix, p.tiles) : p.tiles / 24 * 8;
      }
      rtc::mega_moe_fp8_dispatch(p, stream);
      const auto copy = at::cuda::getStreamFromPool();
      at::cuda::CUDAEvent fence;
      fence.record(stream);
      fence.block(copy);
      rtc::mega_moe_fp8_train_linear(p, false, false, false, 0, stream, nullptr, nullptr, packed,
                                     mixed);
      p.first_tile = p.end_tile;
      p.end_tile = p.tiles;
      rtc::mega_moe_fp8_dispatch(p, copy);
      fence.record(copy);
      fence.block(stream);
    } else {
      rtc::mega_moe_fp8_dispatch(p, stream);
    }
  }
  rtc::mega_moe_fp8_train_linear(p, pull, scatter, input_grad, reserve_sms, stream,
                                 paired ? &shared : nullptr, epilogue, packed, mixed);
  return output;
}

static Tensor fp8_train_linear(const Tensor &a, const Tensor &sa, const Weights &w,
                               const Weights &sw, const Tensor &route, const Tensor &expert,
                               const Weights &peers, int rank, int capacity,
                               const std::optional<Tensor> &source, bool scatter, int topk,
                               bool input_grad, int reserve_sms,
                               const std::optional<Tensor> &shared_input,
                               const std::optional<Tensor> &shared_weight,
                               const std::optional<Tensor> &shared_output, bool shared_transpose,
                               bool staged, const std::optional<Tensor> &links, bool packed) {
  return fp8_train_linear_impl(a, sa, w, sw, route, expert, peers, rank, capacity, source, scatter,
                               topk, input_grad, reserve_sms, shared_input, shared_weight,
                               shared_output, shared_transpose, nullptr, staged, links, packed);
}

static std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> fp8_train_dh(
    const Tensor &a, const Tensor &sa, const Weights &w, const Weights &sw, const Tensor &route,
    const Tensor &expert, const Weights &peers, int rank, int capacity, const Tensor &source,
    int topk, const Tensor &z, const Tensor &prob, const Tensor &offsets,
    const std::optional<Tensor> &shared_input, const std::optional<Tensor> &shared_weight,
    const std::optional<Tensor> &shared_output, bool shared_transpose) {
  TORCH_CHECK(a.is_cuda() && a.dim() == 2 && a.size(0) <= INT_MAX && !w.empty() &&
                  w.front().dim() == 2 && w.front().size(0) <= INT_MAX / 2,
              "Invalid FP8 activation gradient projection");
  const int rows = a.size(0), width = w.front().size(0);
  TORCH_CHECK(width > 0 && width % 128 == 0 && z.device() == a.device() &&
                  z.scalar_type() == at::kBFloat16 && z.is_contiguous() && z.dim() == 2 &&
                  z.size(0) == rows && z.size(1) == 2LL * width &&
                  reinterpret_cast<uintptr_t>(z.data_ptr()) % 8 == 0 &&
                  prob.device() == a.device() && prob.scalar_type() == at::kFloat &&
                  prob.is_contiguous() && prob.dim() == 1 && prob.size(0) == rows,
              "Invalid saved activation or routing probabilities");
  auto q = at::empty({rows, 2LL * width}, a.options());
  auto scale = at::empty({2 * width / 128, rows}, sa.options());
  auto parts = at::empty({rows, width / 128}, prob.options());
  TORCH_CHECK(offsets.device() == a.device() && offsets.scalar_type() == at::kInt &&
                  offsets.is_contiguous() && offsets.dim() == 1 &&
                  offsets.numel() == static_cast<int64_t>(w.size()) + 1 && rows % 128 == 0,
              "Expected padded expert offsets for FP8 weight gradients");
  auto packed = at::empty_like(q);
  auto packed_scale = at::empty({rows / 128, 2 * width / 64}, sa.options());
  rtc::MegaMoEActivationGradArgs epilogue{z.data_ptr(),
                                          nullptr,
                                          prob.data_ptr<float>(),
                                          q.data_ptr(),
                                          scale.data_ptr<float>(),
                                          parts.data_ptr<float>(),
                                          rows,
                                          width,
                                          offsets.data_ptr<int>(),
                                          packed.data_ptr(),
                                          packed_scale.data_ptr<float>()};
  fp8_train_linear_impl(a, sa, w, sw, route, expert, peers, rank, capacity, source, false, topk,
                        false, 0, shared_input, shared_weight, shared_output, shared_transpose,
                        &epilogue);
  return {q, scale, parts, packed, packed_scale};
}

// Keep separate expert views while limiting individual allocations to 1 GiB
// whenever a single matrix fits. Each scale pointer must be 256-byte aligned.
static Weights weight_storage(const Tensor &like, size_t count, int64_t m, int64_t n,
                              at::ScalarType type, bool batched) {
  Weights result;
  result.reserve(batched ? 1 : count);
  const int64_t stride = ((m * n + 63) / 64) * 64;
  const size_t batch = std::max<int64_t>(1, (1LL << 30) / (stride * c10::elementSize(type)));
  TORCH_INTERNAL_ASSERT(!batched || count <= batch);
  for (size_t i = 0; i < count; i += batch) {
    const auto batch_size = static_cast<int64_t>(std::min(count - i, batch));
    // Each 128x128 panel fully overwrites both requested FP8 layouts. Allocate
    // those dense outputs directly to avoid a redundant deterministic fill.
    auto chunk = stride == m * n
                     ? Tensor(at::detail::empty_cuda({batch_size, m, n}, type, like.device(),
                                                      std::nullopt))
                     : at::empty_strided({batch_size, m, n}, {stride, n, 1}, like.options().dtype(type));
    if (batched) return {std::move(chunk)};
    for (auto &view : chunk.unbind(0)) result.emplace_back(std::move(view));
  }
  return result;
}

// Staged dispatch and native activation write every row, including padding.
// Skip deterministic fills on these fully overwritten FP8 buffers.
static auto fp8_row_storage(const Tensor &like, int64_t rows, int64_t cols) {
  TORCH_CHECK(like.is_cuda() && rows >= 0 && rows % 128 == 0 && cols > 0 && cols % 128 == 0,
              "Expected whole FP8 row panels");
  c10::cuda::CUDAGuard guard(like.device());
  return std::make_tuple(
      Tensor(at::detail::empty_cuda({rows, cols}, at::kFloat8_e4m3fn, like.device(), std::nullopt)),
      Tensor(at::detail::empty_cuda({cols / 128, rows}, at::kFloat, like.device(), std::nullopt)));
}

static auto fp8_saved_panels(const Tensor &x, int64_t rows, int64_t width) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) > 0 && x.size(1) % 512 == 0 &&
                  rows >= 0 && rows % 128 == 0 && width > 0 && width % 128 == 0,
              "Expected staged FP8 row and column panels");
  c10::cuda::CUDAGuard guard(x.device());
  auto [data, scales] = fp8_row_storage(x, rows, x.size(1));
  return std::make_tuple(data, scales,
      Tensor(at::detail::empty_cuda({rows, width}, at::kFloat8_e4m3fn, x.device(), std::nullopt)),
      Tensor(at::detail::empty_cuda({rows / 128 * (width / 128)}, at::kFloat, x.device(),
                                    std::nullopt)));
}

static auto fp8_weight_layouts(Weights weights, bool cache_transposes, int pack,
                               bool batched) {
  TORCH_CHECK(pack == 0 || (!cache_transposes && (pack == 1 || pack == 2)),
              "Packing requires a single FP8 weight orientation");
  using Args = rtc::MegaMoEFP8WeightArgs;
  TORCH_CHECK(!weights.empty() && weights.size() <= rtc::MegaMoEFP8TrainArgs::kMaxExperts,
              "Invalid number of FP8 experts");
  const auto &x = weights.front();
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "Expected PPU weight matrices");
  c10::cuda::CUDAGuard guard(x.device());
  const bool transpose = x.scalar_type() == at::kFloat8_e4m3fn;
  const int64_t n = x.size(0), k = x.size(1);
  TORCH_CHECK((x.scalar_type() == at::kBFloat16 || (transpose && cache_transposes)) &&
                  n > 0 && k > 0 && n % 128 == 0 && k % 128 == 0 && n <= INT_MAX / k &&
                  n / 128 <= 65535,
              "Expected BF16 or E4M3 weights with complete 128x128 panels");
  for (auto &w : weights) {
    TORCH_CHECK(w.device() == x.device() && w.scalar_type() == x.scalar_type() &&
                    w.sizes() == x.sizes() && w.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
                "Expected equal aligned contiguous expert matrices on one device");
    // The kernel reads raw storage. Keep materialized views alive through launch.
    if (w.is_neg()) w = w.resolve_neg();
  }
  const auto e = weights.size();
  // Keep the existing per-expert representation for split allocations,
  // one-orientation packed weights and the public prepared-weight API.
  batched = batched && !transpose && !pack && int64_t(e) <= (1LL << 30) / (n * k);
  Weights q, s, qt, st;
  if (!transpose) {
    q = weight_storage(x, e, n, k, at::kFloat8_e4m3fn, batched);
    s = weight_storage(x, e, n / 128, k / 128, at::kFloat, batched);
    st = weight_storage(x, e, k / 128, n / 128, at::kFloat, batched);
  }
  if (cache_transposes) qt = weight_storage(x, e, k, n, at::kFloat8_e4m3fn, batched);
  auto ptr = [batched](const Weights &values, size_t j) {
    const Tensor &owner = values[batched ? 0 : j];
    auto *base = static_cast<unsigned char *>(owner.data_ptr());
    return batched ? base + j * owner.stride(0) * owner.element_size() : base;
  };
  for (size_t start = 0; start < e; start += Args::kMaxExperts) {
    Args p{};
    p.n = n;
    p.k = k;
    const size_t count = std::min<size_t>(e - start, Args::kMaxExperts);
    for (size_t i = 0; i < count; ++i) {
      p.input[i] = weights[start + i].data_ptr();
      if (!transpose) {
        p.output[i] = ptr(q, start + i);
        p.scale[i] = reinterpret_cast<float *>(ptr(s, start + i));
        p.transpose_scale[i] = reinterpret_cast<float *>(ptr(st, start + i));
      }
      if (cache_transposes) p.transpose[i] = ptr(qt, start + i);
    }
    rtc::mega_moe_fp8_weight_layout(p, static_cast<int>(count), transpose,
                                    at::cuda::getCurrentCUDAStream(), pack);
  }
  return std::make_tuple(std::move(q), std::move(s), std::move(qt), std::move(st));
}

// Check each pair once, including alignment for the collective admission decision.
static bool fp8_check_weights(const Tensor &x, const Weights &fc1, const Weights &fc2,
                              int64_t hidden) {
  TORCH_CHECK(!fc1.empty() && fc1.size() == fc2.size() && fc2.front().dim() == 2);
  const int64_t width = fc2.front().size(1);
  bool aligned = true;
  for (size_t j = 0; j < fc1.size(); ++j) {
    const auto &a = fc1[j], &b = fc2[j];
    if (a.dim() != 2 || b.dim() != 2 || a.size(0) != 2 * width || a.size(1) != hidden ||
        b.size(0) != hidden || b.size(1) != width)
      throw pybind11::value_error("FC1 and FC2 weights must have shapes [2I,H] and [H,I]");
    if (a.device() != x.device() || b.device() != x.device() ||
        a.scalar_type() != x.scalar_type() || b.scalar_type() != x.scalar_type())
      throw pybind11::value_error("expert weights must have the same dtype and device as x");
    aligned = aligned && a.is_contiguous() && b.is_contiguous() &&
              reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0;
  }
  return aligned;
}

// Combine overwrites the full BF16 matrix.
static Tensor train_rows(const Tensor &like, int64_t rows, int64_t width) {
  TORCH_CHECK(like.is_cuda() && like.scalar_type() == at::kBFloat16 && rows >= 0 && width > 0);
  return Tensor(at::detail::empty_cuda({rows, width}, at::kBFloat16, like.device(), std::nullopt));
}

// Every overwrite DW kernel writes the whole matrix, including empty
// experts. Allocate independent targets without a separate fill per expert.
static Weights train_gradients(const Weights &weights) {
  Weights out;
  out.reserve(weights.size());
  for (const auto &weight : weights) {
    TORCH_CHECK(weight.is_cuda() && weight.dim() == 2 && weight.scalar_type() == at::kBFloat16,
                "Expected BF16 expert matrices on a PPU");
    out.emplace_back(at::detail::empty_cuda(weight.sizes(), at::kBFloat16, weight.device(),
                                            std::nullopt));
  }
  return out;
}

void init_mega_moe_fused_bindings(pybind11::module &m) {
  m.def("_mega_moe_train_rows", &train_rows);
  m.def("_mega_moe_train_gradients", &train_gradients);
  m.def("_mega_moe_fp8_row_storage", &fp8_row_storage);
  m.def("_mega_moe_fp8_check_weights", &fp8_check_weights);
  m.def("_mega_moe_fp8_saved_panels", &fp8_saved_panels);
  m.def("_mega_moe_fp8_weight_layouts", &fp8_weight_layouts, pybind11::arg("weights"),
        pybind11::arg("cache_transposes"), pybind11::arg("pack") = 0,
        pybind11::arg("batched") = false);
  m.def("_mega_moe_fp8_train_dh", &fp8_train_dh, pybind11::arg("a"), pybind11::arg("sa"),
        pybind11::arg("w"), pybind11::arg("sw"), pybind11::arg("route"), pybind11::arg("expert"),
        pybind11::arg("peers"), pybind11::arg("rank"), pybind11::arg("capacity"),
        pybind11::arg("source"), pybind11::arg("topk"), pybind11::arg("z"), pybind11::arg("prob"),
        pybind11::arg("offsets"), pybind11::arg("shared_input") = pybind11::none(),
        pybind11::arg("shared_weight") = pybind11::none(),
        pybind11::arg("shared_output") = pybind11::none(), pybind11::arg("shared_transpose") = true,
        pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("_mega_moe_fp8_train_linear", &fp8_train_linear, pybind11::arg("a"), pybind11::arg("sa"),
        pybind11::arg("w"), pybind11::arg("sw"), pybind11::arg("route"), pybind11::arg("expert"),
        pybind11::arg("peers"), pybind11::arg("rank"), pybind11::arg("capacity"),
        pybind11::arg("source") = pybind11::none(), pybind11::arg("scatter") = false,
        pybind11::arg("topk") = 8, pybind11::arg("input_grad") = false,
        pybind11::arg("reserve_sms") = 0,
        pybind11::arg("shared_input") = pybind11::none(),
        pybind11::arg("shared_weight") = pybind11::none(),
        pybind11::arg("shared_output") = pybind11::none(),
        pybind11::arg("shared_transpose") = true,
        pybind11::arg("staged") = false, pybind11::arg("links") = pybind11::none(),
        pybind11::arg("packed") = false,
        pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("_mega_moe_fp8_activation", &fp8_activation,
        pybind11::arg("z"), pybind11::arg("prob"), pybind11::arg("q"), pybind11::arg("scale"),
        pybind11::arg("columns"), pybind11::arg("column_scale"), pybind11::arg("offsets"),
        pybind11::arg("tiles"), pybind11::arg("situ") = false,
        pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("_mega_moe_fp8_wgrad_panels", &fp8_wgrad_panels,
        pybind11::arg("inputs"), pybind11::arg("scales"), pybind11::arg("tiles"),
        pybind11::arg("offsets"), pybind11::arg("reduction_rows"), pybind11::arg("workspace") = Weights{},
        pybind11::arg("staged_x") = false, pybind11::arg("dense") = false,
        pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("_mega_moe_fp8_activation_backward", &fp8_activation_backward,
        pybind11::arg("z"), pybind11::arg("grad"), pybind11::arg("prob"), pybind11::arg("q"),
        pybind11::arg("scale"), pybind11::arg("dp"), pybind11::arg("situ") = false,
        pybind11::call_guard<pybind11::gil_scoped_release>());
  m.def("_mega_moe_train_linear", &train_linear, pybind11::arg("a"), pybind11::arg("w"),
        pybind11::arg("route"), pybind11::arg("expert"), pybind11::arg("peers"),
        pybind11::arg("rank"), pybind11::arg("capacity"), pybind11::arg("pull"),
        pybind11::arg("transpose"), pybind11::arg("scatter_only") = false,
        pybind11::arg("topk") = 8, pybind11::arg("links") = pybind11::none(),
        pybind11::call_guard<pybind11::gil_scoped_release>());
  pybind11::class_<FusedStatus>(m, "MegaMoEFusedStatus").def(pybind11::init<const Tensor &>());
  m.def("mega_moe_fused_available", &fused_available);
  m.def("mega_moe_fused_workspace_sizes", &workspace_sizes, pybind11::arg("capacity"),
        pybind11::arg("hidden"), pybind11::arg("intermediate"), pybind11::arg("experts"),
        pybind11::arg("world") = 2, pybind11::arg("topk") = 2);
  m.def("mega_moe_fused_forward", &fused_forward,
        pybind11::call_guard<pybind11::gil_scoped_release>());
}
}  // namespace transformer_engine::pytorch

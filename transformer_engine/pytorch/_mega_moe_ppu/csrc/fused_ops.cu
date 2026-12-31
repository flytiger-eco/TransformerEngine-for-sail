#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <optional>

using BF = at::BFloat16;
struct alignas(16) Pack {
  BF v[8];
};

// Match TurboX vector width, FP32 operation order, and XOR probability reduction.
// Each warp handles one row. No output aliases the saved gate/up input.
__global__ void bwd_recompute(const BF* z, const BF* dh, const float* p, BF* dz, float* dp, BF* h,
                              int rows, int f) {
  int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (r >= rows) return;
  float ds = 0.f, sc = p[r];
  for (int c = lane * 8; c < f; c += 256) {
    Pack a = *reinterpret_cast<const Pack*>(z + (int64_t)r * 2 * f + c);
    Pack b = *reinterpret_cast<const Pack*>(z + (int64_t)r * 2 * f + f + c);
    Pack g = *reinterpret_cast<const Pack*>(dh + (int64_t)r * f + c);
    Pack ga, gb, hv;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float x = float(a.v[j]), u = float(b.v[j]), d = float(g.v[j]);
      float sig = 1.f / (1.f + __expf(-x)), silu = x * sig;
      float activation = silu * u;
      ds += activation * d;
      float grad = d * sc;
      ga.v[j] = BF(grad * u * sig * (1.f + x * (1.f - sig)));
      gb.v[j] = BF(grad * silu);
      hv.v[j] = BF(activation * sc);
    }
    *reinterpret_cast<Pack*>(dz + (int64_t)r * 2 * f + c) = ga;
    *reinterpret_cast<Pack*>(dz + (int64_t)r * 2 * f + f + c) = gb;
    *reinterpret_cast<Pack*>(h + (int64_t)r * f + c) = hv;
  }
  for (int off = 16; off > 0; off >>= 1) ds += __shfl_xor_sync(0xffffffffu, ds, off);
  if (lane == 0) dp[r] = ds;
}

std::vector<torch::Tensor> backward_recompute(torch::Tensor dh, torch::Tensor z, torch::Tensor p) {
  TORCH_CHECK(z.is_cuda() && z.is_contiguous() && z.scalar_type() == torch::kBFloat16 &&
                  z.dim() == 2 && z.size(1) > 0 && z.size(1) % 16 == 0 && z.size(1) <= 4096,
              "Expected contiguous CUDA BF16 [rows,2F], F divisible by 8 and <=2048");
  TORCH_CHECK(dh.device() == z.device() && dh.is_contiguous() &&
                  dh.scalar_type() == z.scalar_type() && dh.dim() == 2 && dh.size(0) == z.size(0) &&
                  dh.size(1) * 2 == z.size(1),
              "Invalid activation gradient");
  TORCH_CHECK(p.device() == z.device() && p.is_contiguous() && p.scalar_type() == torch::kFloat32 &&
                  p.dim() == 1 && p.numel() == z.size(0),
              "Invalid FP32 routing weights");
  const char* exact = getenv("SG_EXACT");
  TORCH_CHECK(!exact || exact[0] != '1', "Fused recomputation requires native SG_EXACT=0 math");
  c10::cuda::CUDAGuard guard(z.device());
  auto dz = torch::empty_like(z), dp = torch::empty_like(p), h = torch::empty_like(dh);
  if (z.size(0))
    bwd_recompute<<<(z.size(0) + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        z.data_ptr<BF>(), dh.data_ptr<BF>(), p.data_ptr<float>(), dz.data_ptr<BF>(),
        dp.data_ptr<float>(), h.data_ptr<BF>(), z.size(0), dh.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dz, dp, h};
}

__global__ void layout(const int* map, const float* p, const int* rows, int experts, int* inverse,
                       int* ok, uint8_t* wire, int capacity, int stride) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= capacity) return;
  int s = map[r], live = rows[experts];
  int* head = (int*)(wire + (int64_t)r * stride);
  bool valid = s >= 0 && s < live && live <= capacity;
  head[0] = valid ? 0 : -1;
  ((float*)head)[1] = valid ? p[s] : 0.f;
  head[2] = head[3] = 0;
  if (s != -1 && !valid) atomicExch(ok, 0);
  if (valid && atomicCAS(inverse + s, -1, r) != -1) atomicExch(ok, 0);
}
__global__ void validate(const int* inverse, const int* rows, int experts, int* ok, int capacity) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  int live = rows[experts];
  if (r == 0 && (live < 0 || live > capacity)) atomicExch(ok, 0);
  if (r < capacity && r < live && inverse[r] < 0) atomicExch(ok, 0);
}
void check(torch::Tensor x, torch::ScalarType dtype) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == dtype,
              "Invalid fused-return CUDA tensor");
}
__global__ void cached_header(const int* map, const float* p, uint8_t* wire, int n, int stride) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n) return;
  int s = map[r];
  int* head = (int*)(wire + (int64_t)r * stride);
  head[0] = s >= 0 ? 0 : -1;
  ((float*)head)[1] = s >= 0 ? p[s] : 0.f;
  head[2] = head[3] = 0;
}
// The forward prepare already validated the map. Write headers and the
// inverse directly in peer-major two-packet order for a single collective.
__global__ void coalesced_header(const int* map, const float* p, uint8_t* wire, int* inverse, int n,
                                 int stride, int part, int per_peer) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n) return;
  const int slot = (2 * (r / per_peer) + part) * per_peer + r % per_peer, s = map[r];
  auto* head = reinterpret_cast<int*>(wire + int64_t(slot) * stride);
  head[0] = s >= 0 ? 0 : -1;
  reinterpret_cast<float*>(head)[1] = s >= 0 ? p[s] : 0.f;
  head[2] = head[3] = 0;
  if (s >= 0) inverse[s] = slot;
}

torch::Tensor prepare_coalesced(torch::Tensor mapping, torch::Tensor probability,
                                torch::Tensor wire, int64_t part, int64_t per_peer) {
  check(mapping, torch::kInt32);
  check(probability, torch::kFloat32);
  check(wire, torch::kUInt8);
  const int n = mapping.numel(), stride = 4112;
  TORCH_CHECK(mapping.dim() == 1 && probability.dim() == 1 && probability.numel() == n &&
                  mapping.device() == probability.device() && wire.device() == mapping.device() &&
                  wire.dim() == 2 && wire.size(0) == int64_t{2} * n && wire.size(1) == stride &&
                  part >= 0 && part < 2 && per_peer > 0 && n % per_peer == 0,
              "Invalid coalesced return layout");
  c10::cuda::CUDAGuard guard(mapping.device());
  auto inverse = torch::empty_like(mapping);
  if (n)
    coalesced_header<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        mapping.data_ptr<int>(), probability.data_ptr<float>(), wire.data_ptr<uint8_t>(),
        inverse.data_ptr<int>(), n, stride, part, per_peer);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return inverse;
}
torch::Tensor return_buffer(torch::Tensor mapping, int64_t stride,
                            std::optional<torch::Tensor> output) {
  if (!output) {
    return torch::empty({mapping.numel(), stride}, mapping.options().dtype(torch::kUInt8));
  }
  auto wire = *output;
  check(wire, torch::kUInt8);
  TORCH_CHECK(wire.dim() == 2 && wire.size(0) == mapping.numel() && wire.size(1) == stride &&
                  wire.device() == mapping.device(),
              "Wrong registered return buffer");
  return wire;
}

torch::Tensor prepare_cached(torch::Tensor mapping, torch::Tensor probability,
                             std::optional<torch::Tensor> output) {
  check(mapping, torch::kInt32);
  check(probability, torch::kFloat32);
  TORCH_CHECK(mapping.dim() == 1 && probability.dim() == 1 &&
                  mapping.numel() == probability.numel() &&
                  mapping.device() == probability.device(),
              "Invalid cached return header");
  c10::cuda::CUDAGuard guard(mapping.device());
  int n = mapping.numel(), stride = 4112;
  auto wire = return_buffer(mapping, stride, output);
  if (n)
    cached_header<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        mapping.data_ptr<int>(), probability.data_ptr<float>(), wire.data_ptr<uint8_t>(), n,
        stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return wire;
}
std::vector<torch::Tensor> prepare(torch::Tensor mapping, torch::Tensor probability,
                                   torch::Tensor rows, int64_t hidden,
                                   std::optional<torch::Tensor> output) {
  check(mapping, torch::kInt32);
  check(probability, torch::kFloat32);
  check(rows, torch::kInt32);
  TORCH_CHECK(mapping.dim() == 1 && rows.numel() >= 2 && probability.numel() == mapping.numel() &&
                  hidden == 2048 && probability.device() == mapping.device() &&
                  rows.device() == mapping.device(),
              "Invalid scatter layout dimensions");
  c10::cuda::CUDAGuard guard(mapping.device());
  int n = mapping.numel(), stride = hidden * 2 + 16, e = rows.numel() - 1;
  auto wire = return_buffer(mapping, stride, output), inverse = torch::full_like(mapping, -1),
       ok = torch::ones({}, mapping.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (n) {
    layout<<<(n + 255) / 256, 256, 0, stream>>>(
        mapping.data_ptr<int>(), probability.data_ptr<float>(), rows.data_ptr<int>(), e,
        inverse.data_ptr<int>(), ok.data_ptr<int>(), wire.data_ptr<uint8_t>(), n, stride);
  }
  validate<<<std::max(1, (n + 255) / 256), 256, 0, stream>>>(
      inverse.data_ptr<int>(), rows.data_ptr<int>(), e, ok.data_ptr<int>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {wire, inverse, ok};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using pybind11::arg;
  m.def("backward_recompute", &backward_recompute);
  m.def("prepare", &prepare, arg("mapping"), arg("probability"), arg("rows"), arg("hidden"),
        arg("output") = std::nullopt);
  m.def("prepare_cached", &prepare_cached, arg("mapping"), arg("probability"),
        arg("output") = std::nullopt);
  m.def("prepare_coalesced", &prepare_coalesced);
}

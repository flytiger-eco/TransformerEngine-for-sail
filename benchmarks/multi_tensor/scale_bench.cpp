/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See LICENSE for license information.
 ************************************************************************/
#include <cuda_runtime.h>
#include <transformer_engine/multi_tensor.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using transformer_engine::DType;
using transformer_engine::TensorWrapper;

void check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

DType dtype(const std::string& name) {
  if (name == "fp32") return DType::kFloat32;
  if (name == "fp16") return DType::kFloat16;
  if (name == "bf16") return DType::kBFloat16;
  throw std::invalid_argument("expected fp32, fp16 or bf16");
}

// Each tensor has its own aligned allocation. Offset is measured in elements.
struct List {
  std::vector<void*> buffers;
  std::vector<TensorWrapper> wrappers;
  std::vector<NVTETensor> handles;

  List(int count, size_t n, DType type, size_t offset) : buffers(count) {
    const size_t width = type == DType::kFloat16 || type == DType::kBFloat16 ? 2 : 4;
    for (auto& p : buffers) {
      check(cudaMalloc(&p, (n + offset) * width));
      check(cudaMemset(p, 0, (n + offset) * width));
      wrappers.emplace_back(static_cast<char*>(p) + offset * width, std::vector<size_t>{n}, type);
      handles.push_back(wrappers.back().data());
    }
  }

  ~List() {
    for (auto p : buffers) cudaFree(p);
  }
};

int main(int argc, char** argv) {
  if (argc != 9) {
    std::fprintf(stderr, "usage: %s count numel chunk in_dtype out_dtype offset batches reps\n", argv[0]);
    return 2;
  }
  const int count = std::stoi(argv[1]), chunk = std::stoi(argv[3]);
  const size_t n = std::stoull(argv[2]), offset = std::stoull(argv[6]);
  const int batches = std::stoi(argv[7]), reps = std::stoi(argv[8]);
  if (count <= 0 || chunk <= 0 || !n || batches <= 0 || reps <= 0) return 2;
  List in(count, n, dtype(argv[4]), offset), out(count, n, dtype(argv[5]), offset);
  // Use finite values with varying mantissas through all three input formats.
  const size_t width = dtype(argv[4]) == DType::kFloat32 ? 4 : 2;
  std::vector<uint8_t> bytes(n * width);
  uint32_t state = 42;
  for (size_t i = 0; i < bytes.size(); ++i) {
    state = 1664525u * state + 1013904223u;
    bytes[i] = i % width == width - 1 ? 0x3f : state >> 24;
  }
  for (void* p : in.buffers) {
    check(cudaMemcpy(static_cast<char*>(p) + offset * width, bytes.data(), bytes.size(),
                     cudaMemcpyHostToDevice));
  }
  List flag(1, 1, DType::kInt32, 0);
  NVTETensor* lists[] = {in.handles.data(), out.handles.data()};
  auto launch = [&] {
    nvte_multi_tensor_scale_cuda(chunk, flag.handles[0], lists, 2, count, 0.75f, nullptr);
  };
  for (int i = 0; i < 5; ++i) launch();
  check(cudaDeviceSynchronize());
  using Clock = std::chrono::steady_clock;
  std::vector<double> submit, elapsed;
  for (int b = 0; b < batches; ++b) {
    const auto start = Clock::now();
    for (int i = 0; i < reps; ++i) launch();
    const auto submitted = Clock::now();
    check(cudaDeviceSynchronize());
    const auto done = Clock::now();
    auto per_call = [&](auto end) {
      return std::chrono::duration<double, std::micro>(end - start).count() / reps;
    };
    submit.push_back(per_call(submitted));
    elapsed.push_back(per_call(done));
  }
  std::sort(submit.begin(), submit.end());
  std::sort(elapsed.begin(), elapsed.end());
  std::printf("%d,%zu,%d,%s,%s,%zu,%d,%d,%.3f,%.3f\n", count, n, chunk, argv[4], argv[5],
              offset, batches, reps, submit[batches / 2], elapsed[batches / 2]);
}

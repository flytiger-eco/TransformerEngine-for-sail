// Sum routing chunks in FP32 before updating each expert gradient tile.
#include <zero_cta_bf16.cuh>

using Seg = moe_gemm::WgradKernel<NVTE_SEGMENT_M, NVTE_SEGMENT_N, 2>;

struct Inputs {
#if NVTE_INLINE_CHUNKS
  int64_t table[NVTE_INLINE_CHUNKS * 5];
#else
  const int64_t* table;
#endif
  void* const* d1;
  void* const* d2;
  int chunks, experts;
};

__global__ __launch_bounds__(Seg::kThreads, 1) void segmented_pair_kernel(Inputs in) {
  extern __shared__ char smem[];
  constexpr int BM = Seg::BM, BN = Seg::BN;
  const int atiles = (1024 / BM) * (2048 / BN), btiles = (2048 / BM) * (512 / BN);
  const int first = NVTE_FC2_ONLY ? 0 : in.experts * atiles;
  const int total = first + in.experts * btiles;
  const int chunks = NVTE_INLINE_CHUNKS ? NVTE_INLINE_CHUNKS : in.chunks;
  for (int task = blockIdx.x; task < total; task += gridDim.x) {
    const bool fc1 = task < first;
    const int t = fc1 ? task : task - first, tpe = fc1 ? atiles : btiles;
    const int e = t / tpe, tile = t - e * tpe;
    const int mo = fc1 ? 1024 : 2048, no = fc1 ? 2048 : 512;
    const int m0 = (tile / (no / BN)) * BM, n0 = (tile % (no / BN)) * BN;
    auto acc = Seg::fragment();
    bool any = false;
    for (int c = 0; c < chunks; ++c) {
      const int64_t* row = in.table + c * 5;
      const auto* offsets = reinterpret_cast<const int*>(row[4]);
      const int begin = offsets[e], count = offsets[e + 1] - begin;
      if (!count) continue;
      const auto* dy = reinterpret_cast<const moe_gemm::bf16*>(row[fc1 ? 0 : 2]);
      const auto* x = reinterpret_cast<const moe_gemm::bf16*>(row[fc1 ? 1 : 3]);
      Seg::reduce(acc, smem, dy + int64_t(begin) * mo, x + int64_t(begin) * no, mo, no, count,
                  m0 / BM, n0 / BN);
      any = true;
    }
    if (any) Seg::store(acc, (fc1 ? in.d1 : in.d2)[e], mo, no, m0 / BM, n0 / BN, smem);
  }
}

// Inline operands use the launch argument buffer instead of a device pointer table.
#if NVTE_INLINE_CHUNKS
#define CHUNK_ARGS(i) void *dz##i, void *x##i, void *dy##i, void *h##i, void *rows##i,
#define CHUNK_PTRS(i)                                                    \
  reinterpret_cast<int64_t>(dz##i), reinterpret_cast<int64_t>(x##i),     \
      reinterpret_cast<int64_t>(dy##i), reinterpret_cast<int64_t>(h##i), \
      reinterpret_cast<int64_t>(rows##i),
#if NVTE_INLINE_CHUNKS == 1
#define EACH_CHUNK(F) F(0)
#elif NVTE_INLINE_CHUNKS == 2
#define EACH_CHUNK(F) F(0) F(1)
#elif NVTE_INLINE_CHUNKS == 3
#define EACH_CHUNK(F) F(0) F(1) F(2)
#elif NVTE_INLINE_CHUNKS == 4
#define EACH_CHUNK(F) F(0) F(1) F(2) F(3)
#endif
#endif

extern "C" void launch(
#if NVTE_INLINE_CHUNKS
    EACH_CHUNK(CHUNK_ARGS)
#else
    void* table,
#endif
        void* d1,
    void* d2, int chunks, int experts, int grid, void* stream, int& return_code) {
  static bool configured = false;
  if (!configured) {
    return_code = hggcFuncSetAttribute(segmented_pair_kernel,
                                       hggcFuncAttributeMaxDynamicSharedMemorySize, Seg::kSmem);
    if (return_code) return;
    configured = true;
  }
  Inputs in{
#if NVTE_INLINE_CHUNKS
      {EACH_CHUNK(CHUNK_PTRS)},
#else
      static_cast<const int64_t*>(table),
#endif
      static_cast<void* const*>(d1),
      static_cast<void* const*>(d2),
      chunks,
      experts};
  segmented_pair_kernel<<<grid, Seg::kThreads, Seg::kSmem, static_cast<hggcStream_t>(stream)>>>(in);
  return_code = hggcGetLastError();
}

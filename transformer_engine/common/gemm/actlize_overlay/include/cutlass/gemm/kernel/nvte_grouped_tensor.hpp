// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.
#pragma once
#include "cute/tensor.hpp"
#include "cutlass/fast_math.h"

namespace cutlass::gemm::kernel {

struct NativeExpert {
  uint64_t a, b, c, d, end;
  int m, n, k, columns;
  float alpha, beta;
};
struct NativeControl {
  uint64_t work, per_group;
};
struct NativeParams {
  const NativeExpert* experts;
  const NativeControl* control;
  NativeExpert uniform;
  cutlass::FastDivmod tiles_per_group, tiles_per_row;
  const float *alpha, *beta;
  int scalar_stride;
};

// Each work item belongs to exactly one expert. A four-column item only
// drains its A/B pipeline after the fourth output tile has been written.
template <class Mainloop, class Epilogue, bool EnableNExpand, int CommonN = 0, int CommonK = 0>
struct NvteNativeGrouped {
  using Params = NativeParams;
  using TileShape = typename Mainloop::TileShape;
  using TiledMma = typename Mainloop::TiledMma;
  using ElementA = typename Mainloop::ElementA;
  using ElementB = typename Mainloop::ElementB;
  using ElementD = typename Epilogue::ElementD;
  static constexpr int BM = cute::size<0>(TileShape{});
  static constexpr int BN = cute::size<1>(TileShape{});
  static constexpr int BK = cute::size<2>(TileShape{});
  static constexpr int SharedStorageSize = sizeof(typename Mainloop::SharedStorage);
  static constexpr int MaxThreadsPerBlock = cute::size(TiledMma{});

  template <class Stride>
  CUTLASS_DEVICE static Stride packed_stride(int extent, int k) {
    Stride stride{};
    if constexpr (cute::is_static<decltype(cute::get<0>(stride))>::value)
      cute::get<1>(stride) = extent;
    else
      cute::get<0>(stride) = k;
    return stride;
  }

  template <bool ShortReduction = false>
  CUTLASS_DEVICE static void run_nexpand(NativeExpert e, int mi, int ni, char* smem,
                                         int columns = 4) {
    using namespace cute;
    static_assert(BN == 256 && BK == 64 &&
                  ((BM == 256 && Mainloop::DispatchPolicy::Stages == 3) ||
                   (BM == 128 && Mainloop::DispatchPolicy::Stages == 2)));
    if constexpr (CommonK != 0) {
      e.n = CommonN;
      e.k = CommonK;
    }
    int tid = int(threadIdx.x);
    auto* dst = reinterpret_cast<ElementD*>(e.d);
    TiledMma mma;
    auto acc = partition_fragment_C(mma, take<0, 2>(TileShape{}));
    clear(acc);
    auto da = packed_stride<typename Mainloop::InternalStrideA>(e.m, e.k);
    auto db = packed_stride<typename Mainloop::InternalStrideB>(e.n, e.k);
    Tensor a = make_tensor(make_gmem_ptr(reinterpret_cast<ElementA const*>(e.a)),
                           make_shape(e.m, e.k), da);
    Tensor b = make_tensor(make_gmem_ptr(reinterpret_cast<ElementB const*>(e.b)),
                           make_shape(e.n, e.k), db);
    Tensor ga = local_tile(make_mix_tensor_like(a), TileShape{}, make_coord(mi, _, _),
                           Step<_1, Underscore, _1>{});
    Tensor gb = local_tile(make_mix_tensor_like(b), take<1, 3>(TileShape{}),
                           make_coord(_, _));
    Mainloop mainloop(make_shape(e.m, e.n, e.k), da, db);
    // Consecutive columns share one ring. The last column drains it.
    mainloop.template compute_nexpand<ShortReduction>(
        acc, ga, gb, size<2>(ga), tid, smem,
        [&](int column) {
          auto coordinate = make_coord(mi, ni + column, _, 0);
          Epilogue::store_full_tile(
              dst, e.m, e.n, TileShape{}, coordinate, acc, mma, tid);
          clear(acc);
        }, ni, columns);
    cp_async_wait<0>();
    __syncthreads();
  }

  // Only dispatch the measured row-major A cases. For nonuniform M or
  // device scalars that require accumulation, keep the original scheduler.
  static constexpr bool StreamShape =
      CommonN == 2048 && (CommonK == 256 || CommonK == 512 || CommonK == 1024);

  // At a tile boundary the next job can belong to another expert. Keep
  // the full K descriptors so that its AIU bounds and strides remain valid.
  struct OutputTile {
    uint64_t a, b, d;
    int ni;
    int mi = 0;
    int k = CommonK;
    int valid_rows = BM;
  };

  template <int M, int N, class Fetch, class Store = decltype(nullptr)>
  CUTLASS_DEVICE static void run_stream(int id, int stride, int work, Fetch fetch, char* smem,
                                        Store store = nullptr) {
    constexpr bool PackedRows = !cute::is_same_v<Store, decltype(nullptr)>;
    using namespace cute;
    constexpr int stages = Mainloop::DispatchPolicy::Stages;
    static_assert(BM == 256 && BK == 64 &&
                  ((BN == 256 && stages == 3) || (BN == 128 && stages == 2)));
    static_assert(M % BM == 0 && N % BN == 0);
    if (id >= work) return;
    const int tid = static_cast<int>(threadIdx.x);
    auto operands = [&](OutputTile t) {
      const int k = CommonK ? CommonK : t.k;
      const int rows = PackedRows ? t.valid_rows : M;
      auto da = packed_stride<typename Mainloop::InternalStrideA>(rows, k);
      auto db = packed_stride<typename Mainloop::InternalStrideB>(N, k);
      auto a =
          make_tensor(make_gmem_ptr(reinterpret_cast<const ElementA*>(t.a)), make_shape(rows, k), da);
      auto b =
          make_tensor(make_gmem_ptr(reinterpret_cast<const ElementB*>(t.b)), make_shape(N, k), db);
      auto pos = make_coord(t.mi, t.ni, _);
      auto ga = local_tile(make_mix_tensor_like(a), TileShape{}, pos, Step<_1, Underscore, _1>{});
      auto gb = local_tile(make_mix_tensor_like(b), TileShape{}, pos, Step<Underscore, _1, _1>{});
      struct Inputs {
        Mainloop loop;
        decltype(ga) a;
        decltype(gb) b;
      };
      return Inputs{Mainloop(make_shape(rows, N, k), da, db), ga, gb};
    };
    auto can_prefetch = [](int k) { return k >= 3 * BK && k % BK == 0; };
    TiledMma mma;
    int read = 0;
    bool loaded = false;
    OutputTile cur = fetch(id);
    while (true) {
      id += stride;
      const bool more = id < work;
      OutputTile after = more ? fetch(id) : cur;
      const int k = CommonK ? CommonK : cur.k;
      if (can_prefetch(k)) {
        const bool link = more && can_prefetch(CommonK ? CommonK : after.k);
        auto data = operands(cur);
        auto next = operands(link ? after : cur);
        auto acc = partition_fragment_C(mma, take<0, 2>(TileShape{}));
        clear(acc);
        data.loop.template operator()<0, stages == 3, false, PackedRows && stages == 3>(
            acc, data.a, data.b, acc, make_coord_iterator(shape<2>(data.a)), k / BK,
            make_coord(BM, BN, 0), tid, smem, next, &read, loaded, link);
        // Only the register-to-global store can run over a live input ring.
        if constexpr (PackedRows) {
          store(cur, acc, mma, tid);
        } else {
          Epilogue::store_full_tile(reinterpret_cast<ElementD*>(cur.d), M, N, TileShape{},
                                    make_coord(cur.mi, cur.ni, _, 0), acc, mma, tid);
        }
        loaded = link;
        if (!link) {
          cp_async_wait<0>();
          __syncthreads();
          read = 0;
        }
      } else {
        // A short or empty reduction breaks the stream on both sides.
        NativeExpert e{};
        e.a = cur.a;
        e.b = cur.b;
        e.d = cur.d;
        e.m = M;
        e.n = N;
        e.k = k;
        e.alpha = 1.f;
        run_tile<true, true>(e, cur.mi, cur.ni, smem);
        loaded = false;
      }
      if (!more) break;
      cur = after;
    }
  }

  // Keep the register fragment live across disjoint K segments or a fused epilogue.
  template <bool IssueEarly = false, bool Segmented = false, class Fragment>
  CUTLASS_DEVICE static void accumulate_tile(const NativeExpert& e, int mi, int ni,
                                             char* smem, Fragment& acc) {
    using namespace cute;
    const int tid = int(threadIdx.x);
    const auto coordinate = make_coord(mi, ni, _, 0);
    const int rows = e.m - BM * mi, cols = e.n - BN * ni;
    if (e.k > 0) {
      auto da = packed_stride<typename Mainloop::InternalStrideA>(e.m, e.k);
      auto db = packed_stride<typename Mainloop::InternalStrideB>(e.n, e.k);
      auto a = make_tensor(make_gmem_ptr(reinterpret_cast<const ElementA*>(e.a)),
                           make_shape(e.m, e.k), da);
      auto b = make_tensor(make_gmem_ptr(reinterpret_cast<const ElementB*>(e.b)),
                           make_shape(e.n, e.k), db);
      auto ga = local_tile(make_mix_tensor_like(a), TileShape{}, take<0,3>(coordinate),
                           Step<_1, Underscore, _1>{});
      auto gb = local_tile(make_mix_tensor_like(b), TileShape{}, take<0,3>(coordinate),
                           Step<Underscore, _1, _1>{});
      Mainloop mainloop(make_shape(e.m, e.n, e.k), da, db);
      int k_tiles = size<2>(ga);
      auto residue = make_coord(rows, cols, e.k - int64_t(k_tiles) * BK);
      if constexpr (IssueEarly) {
        mainloop.template operator()<0, true>(acc, ga, gb, acc, make_coord_iterator(shape<2>(ga)),
                                              k_tiles, residue, tid, smem);
      } else if constexpr (Segmented) {
        mainloop.template operator()<0, false, true, true>(
            acc, ga, gb, acc, make_coord_iterator(shape<2>(ga)), k_tiles, residue, tid, smem);
      } else {
        mainloop(acc, ga, gb, acc, make_coord_iterator(shape<2>(ga)), k_tiles, residue, tid, smem);
      }
    }
    cp_async_wait<0>();
    __syncthreads();
  }

  template <bool FullOutput = false, bool IssueEarly = false>
  CUTLASS_DEVICE static void run_tile(const NativeExpert& expert, int mi, int ni, char* smem) {
    NativeExpert e = expert;
    if constexpr (CommonK != 0) {
      e.n = CommonN;
      e.k = CommonK;
      // Adjacent M tile rows traverse the expert's B tiles in opposite order.
      if constexpr (!EnableNExpand) {
        if (mi & 1) ni = CommonN / BN - 1 - ni;
      }
    }
    using namespace cute;
    if constexpr (EnableNExpand) {
      if (e.columns == 4) {
        run_nexpand(e, mi, ni, smem);
        return;
      }
    }
    const int tid = int(threadIdx.x);
    const auto coordinate = make_coord(mi, ni, _, 0);
    const int rows = e.m - BM * mi, cols = e.n - BN * ni;
    TiledMma mma;
    auto acc = partition_fragment_C(mma, take<0, 2>(TileShape{}));
    clear(acc);
    accumulate_tile<IssueEarly>(e, mi, ni, smem, acc);
    auto* dst = reinterpret_cast<ElementD*>(e.d);
    bool aligned = e.d % 16 == 0 && (uint64_t(e.n) * sizeof(ElementD)) % 16 == 0;
    if constexpr (FullOutput) {
      Epilogue::store_full_tile(dst, e.m, e.n, TileShape{}, coordinate, acc, mma, tid);
    } else if (aligned && e.alpha == 1 && e.beta == 0 && cols >= BN) {
      if (rows >= BM)
        Epilogue::store_full_tile(dst, e.m, e.n, TileShape{}, coordinate, acc, mma, tid);
      else
        Epilogue::compute_native_rows(dst, e.m, e.n, TileShape{}, coordinate, acc, mma, tid);
    } else {
      Epilogue::compute_native(reinterpret_cast<const ElementD*>(e.c), dst, e.m, e.n,
                               TileShape{}, coordinate, acc, mma, tid, e.alpha, e.beta, aligned,
                               smem, Int<SharedStorageSize>{});
    }
    __syncthreads();
  }

  CUTLASS_DEVICE void operator()(Params const& p, char* smem) {
    if (p.experts == nullptr) {
#if NVTE_GG_ARCH == 89 && !NVTE_GG_TRANS_A
      if constexpr (StreamShape) {
        constexpr int cols = CommonN / BN;
        const int m = p.uniform.m;
        const int tiles = (m / BM) * cols;
        // The host may have counted four-column tasks. Recover the full
        // output grid before distributing single tiles to the resident CTAs.
        const uint64_t work = p.uniform.end * (EnableNExpand ? 4 : 1);
        if (m >= BM && !(m & (m - 1)) && work >= 4 * gridDim.x && work + gridDim.x <= INT_MAX) {
          const int shift = __ffs(tiles) - 1;
          const int scalars = p.scalar_stride ? static_cast<int>(work) >> shift : 1;
          bool overwrite = true;
          for (int g = static_cast<int>(threadIdx.x) % 32; g < scalars; g += 32)
            overwrite &= p.alpha[g] == 1 && p.beta[g] == 0;
          if (__all_sync(0xffffffff, overwrite)) {
            run_stream<BM, CommonN>(
                static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), static_cast<int>(work),
                [&](int i) {
                  const uint64_t group = i >> shift;
                  const uint64_t row = static_cast<uint64_t>(i / cols) * BM;
                  const int ni = i % cols;
                  return OutputTile{p.uniform.a + row * CommonK * sizeof(ElementA),
                                    p.uniform.b + group * CommonN * CommonK * sizeof(ElementB),
                                    p.uniform.d + row * CommonN * sizeof(ElementD),
                                    ((i & (tiles - 1)) / cols) & 1 ? cols - 1 - ni : ni};
                },
                smem);
            return;
          }
        }
      }
#endif

      // Uniform packed storage has fixed strides and needs no setup kernel.
      for (uint64_t id = blockIdx.x; id < p.uniform.end; id += gridDim.x) {
        int group, local, mi, ni;
        p.tiles_per_group(group, local, int(id));
        if constexpr (CommonK != 0 && !EnableNExpand) {
          constexpr int ntiles = CommonN / BN;
          mi = local / ntiles;
          ni = local % ntiles;
        } else {
          p.tiles_per_row(mi, ni, local);
        }
        const uint64_t g = group;
        auto e = p.uniform;
        if constexpr (CommonK != 0) {
          e.n = CommonN;
          e.k = CommonK;
        }
        e.a += g * e.m * e.k * sizeof(ElementA);
        e.b += g * e.n * e.k * sizeof(ElementB);
        const uint64_t offset = g * e.m * e.n * sizeof(ElementD);
        e.c += offset;
        e.d += offset;
        e.alpha = p.alpha[g * p.scalar_stride];
        e.beta = p.beta[g * p.scalar_stride];
        if constexpr (EnableNExpand) {
          ni *= e.columns;
          if (e.alpha == 1 && e.beta == 0) {
            run_nexpand(e, mi, ni, smem);
          } else {
            // Device scalars may change between launches. Each column needs
            // the general epilogue when the caller requests accumulation.
            const int columns = e.columns;
            e.columns = 1;
            for (int col = 0; col < columns; ++col) run_tile(e, mi, ni + col, smem);
          }
        } else {
          run_tile(e, mi, ni, smem);
        }
      }
      return;
    }
    const uint64_t work = p.control->work;
    if constexpr (CommonK != 0 && !EnableNExpand) {
      // Process each expert's tile range before loading the next descriptor.
      // Empty experts have identical consecutive end offsets.
      static_assert(CommonN % BN == 0);
      constexpr int ntiles = CommonN / BN;
      uint64_t id = blockIdx.x, start = 0;
      for (unsigned group = 0; id < work; ++group) {
        const auto e = p.experts[group];
        for (; id < e.end; id += gridDim.x) {
          const uint64_t local = id - start;
          run_tile(e, int(local / ntiles), int(local % ntiles), smem);
        }
        start = e.end;
      }
      return;
    }
    const uint64_t per_group = p.control->per_group;
    uint64_t group = 0, start = 0;
    for (uint64_t id = blockIdx.x; id < work; id += gridDim.x) {
      if (per_group) {
        group = id / per_group;
        start = group * per_group;
      } else {
        while (p.experts[group].end <= id) {
          start = p.experts[group].end;
          ++group;
        }
      }
      const auto& e = p.experts[group];
      const int columns = EnableNExpand ? e.columns : 1;
      const int ntiles = ((e.n + BN - 1) / BN) / columns;
      const uint64_t local = id - start;
      // Keep large experts addressable, and use a 32-bit divide for ordinary tile counts.
      const int mi = local <= UINT32_MAX ? int(uint32_t(local) / uint32_t(ntiles))
                                         : int(local / ntiles);
      const int ni = int(local - uint64_t(mi) * ntiles);
      run_tile(e, mi, ni * columns, smem);
    }
  }
};

// The list API already stages per-expert shapes and pointers. Use its existing
// GemmUniversal ABI and workspace cache even when the allocations are disjoint.
template <class Ordinary, class Mainloop, class Epilogue, bool Expand, int CommonN, int CommonK>
struct NvteListGrouped {
  using Params = typename Ordinary::Params;
  CUTLASS_DEVICE void operator()(Params const& p, char* smem) {
    using namespace cute;
    uint64_t id = blockIdx.x + uint64_t(gridDim.x) * blockIdx.y;
    uint64_t stride = uint64_t(gridDim.x) * gridDim.y;
#if NVTE_GG_ARCH == 89 && !NVTE_GG_TRANS_A
    using Gemm = NvteNativeGrouped<Mainloop, Epilogue, Expand, CommonN, CommonK>;
    if constexpr (Gemm::StreamShape) {
      constexpr int cols = CommonN / 256;
      const int groups = p.problem_shape.num_groups;
      const int m = groups > 0 ? get<0>(p.problem_shape.get_problem_shape(0)) : 0;
      const int tiles = (m / 256) * cols;
      const uint64_t work = static_cast<uint64_t>(groups) * tiles;
      if (m >= 256 && !(m & (m - 1)) && work > stride && work + stride <= INT_MAX) {
        // A warp checks the entire list before it enters the fast path.
        // Every warp sees the same immutable descriptor table.
        bool uniform = true;
        for (int g = static_cast<int>(threadIdx.x) % 32; g < groups; g += 32) {
          uniform &= get<0>(p.problem_shape.get_problem_shape(g)) == m;
          if constexpr (!Expand) {
            uniform &= ((reinterpret_cast<uint64_t>(p.mainloop.ptr_A[g]) |
                         reinterpret_cast<uint64_t>(p.mainloop.ptr_B[g]) |
                         reinterpret_cast<uint64_t>(p.epilogue.ptr_D[g])) &
                        15) == 0;
          }
        }
        if (__all_sync(0xffffffff, uniform)) {
          const int shift = __ffs(tiles) - 1;
          int turn = 0;
          typename Gemm::OutputTile lane{};
          // Each lane resolves one task. Broadcast its pointers to the warp
          // when the CTA reaches it, then refill after 32 iterations.
          Gemm::template run_stream<256, CommonN>(
              static_cast<int>(id), static_cast<int>(stride), static_cast<int>(work),
              [&](int i) {
                const int lane_id = turn++ & 31;
                if (lane_id == 0) {
                  const uint64_t task = i + stride * (threadIdx.x % 32);
                  i = task < work ? static_cast<int>(task) : i;
                  const int group = i >> shift;
                  const int mi = (i & (tiles - 1)) / cols;
                  const int ni = i % cols;
                  const uint64_t row = static_cast<uint64_t>(mi) * 256;
                  lane = typename Gemm::OutputTile{
                      reinterpret_cast<uint64_t>(p.mainloop.ptr_A[group]) + row * CommonK * 2,
                      reinterpret_cast<uint64_t>(p.mainloop.ptr_B[group]),
                      reinterpret_cast<uint64_t>(p.epilogue.ptr_D[group]) + row * CommonN * 2,
                      mi & 1 ? cols - 1 - ni : ni};
                }
                return typename Gemm::OutputTile{__shfl_sync(0xffffffff, lane.a, lane_id),
                                                 __shfl_sync(0xffffffff, lane.b, lane_id),
                                                 __shfl_sync(0xffffffff, lane.d, lane_id),
                                                 __shfl_sync(0xffffffff, lane.ni, lane_id)};
              },
              smem);
          return;
        }
      }
    }
#endif

    for (int g = 0; g < p.problem_shape.num_groups; ++g) {
      auto shape = p.problem_shape.get_problem_shape(g);
      const int m = get<0>(shape);
      const int n = CommonK ? CommonN : get<1>(shape);
      const int k = CommonK ? CommonK : get<2>(shape);
      const int ntiles = n / (Expand ? 1024 : 256);
      const uint64_t mtiles = Expand ? uint64_t(m / 256) : (uint64_t(m) + 255) / 256;
      const uint64_t tiles = mtiles * ntiles;
      if (id < tiles) {
        NativeExpert e{};
        e.m = m; e.n = n; e.k = k;
        e.a = reinterpret_cast<uint64_t>(p.mainloop.ptr_A[g]);
        e.b = reinterpret_cast<uint64_t>(p.mainloop.ptr_B[g]);
        e.d = reinterpret_cast<uint64_t>(p.epilogue.ptr_D[g]);
        e.alpha = 1;
        for (; id < tiles; id += stride) {
          const int mi = int(id / ntiles), ni = int(id % ntiles);
          if constexpr (Expand)
            NvteNativeGrouped<Mainloop, Epilogue, true, CommonN, CommonK>::run_nexpand(
                e, mi, ni * 4, smem);
          else
            NvteNativeGrouped<Mainloop, Epilogue, false, CommonN, CommonK>::run_tile(
                e, mi, ni, smem);
        }
      }
      id -= tiles;
    }
  }
};

}  // namespace cutlass::gemm::kernel

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include "fp8_quantize.cuh"
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
#include <cute/tensor.hpp>
#include <cute/arch/copy_ppu0015_aiu.hpp>
#endif

namespace {
using BF = at::BFloat16;
constexpr int block = 128;
using fp8_blockscale::pack_pair;
using fp8_blockscale::store_four;
using fp8_blockscale::warp_max;

__device__ float block_scale(float value, float* maxima) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = warp_max(value);
    if (lane == 0) maxima[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = warp_max(lane < 8 ? maxima[lane] : 0.f);
        if (lane == 0) maxima[0] = __fdiv_rn(fmaxf(value, 1.e-10f), 448.f);
    }
    __syncthreads();
    return maxima[0];
}

__global__ void quantize_rows(const BF* x, const int* end, uint8_t* q,
                              float* scales, int m, int k, int scale_stride,
                              const float* probabilities) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int last = end ? *end : m;
    const int c = blockIdx.x * block + 4 * lane;
    for (int r = blockIdx.y * 32 + warp; r < min(last, int(blockIdx.y * 32 + 32)); r += 4) {
        const int64_t offset = int64_t(r) * k * (probabilities ? 2 : 1) + c;
        const uint2 gate = *reinterpret_cast<const uint2*>(x + offset);
        const BF* v = reinterpret_cast<const BF*>(&gate);
        float values[4] = {float(v[0]), float(v[1]), float(v[2]), float(v[3])};
        if (probabilities) {
            const uint2 up = *reinterpret_cast<const uint2*>(x + offset + k);
            const BF* u = reinterpret_cast<const BF*>(&up);
            const float p = probabilities[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float silu = values[j] * (1.f / (1.f + __expf(-values[j])));
                values[j] = float(BF(silu * float(u[j]) * p));
            }
        }
        const float a = values[0], b = values[1], c0 = values[2], d = values[3];
        const float peak = warp_max(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c0), fabsf(d))));
        const float scale = __fdiv_rn(fmaxf(peak, 1.e-10f), 448.f);
        store_four(q + int64_t(r) * k + c, a, b, c0, d, __fdiv_rn(1.f, scale));
        if (lane == 0) scales[int64_t(blockIdx.x) * scale_stride + r] = scale;
    }
}

// Each subwarp owns one 128-channel activation block.
template<int Lanes>
__global__ void quantize_swiglu_subwarp(const BF* x, const int* end, uint8_t* q,
    float* scales, int k, int scale_stride, const float* probabilities) {
    constexpr int elements = block / Lanes, groups = 128 / Lanes, rows_per_cta = 32;
    using Packed = std::conditional_t<elements == 16, uint4, uint2>;
    const int lane = threadIdx.x % Lanes, group = threadIdx.x / Lanes;
    const int last = *end;
    const int column = blockIdx.x * block + lane * elements;
    const int start = blockIdx.y * rows_per_cta;
    for (int row = start + group; row < min(last, start + rows_per_cta); row += groups) {
        const unsigned active = __activemask();
        const BF* input = x + int64_t(row) * k * 2 + column;
        const float probability = probabilities[row];
        float values[elements];
        float peak = 1.e-10f;
        #pragma unroll
        for (int v = 0; v < elements; v += 8) {
            const auto gate = *reinterpret_cast<const uint4*>(input + v);
            const auto up = *reinterpret_cast<const uint4*>(input + k + v);
            const auto* g = reinterpret_cast<const BF*>(&gate);
            const auto* u = reinterpret_cast<const BF*>(&up);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = float(g[j]);
                const float denominator = 1.f + __expf(-a);
                const float silu = a * (1.f / denominator);
                values[v + j] = float(BF(silu * float(u[j]) * probability));
                peak = fmaxf(peak, fabsf(values[v + j]));
            }
        }
        #pragma unroll
        for (int shift = Lanes / 2; shift > 0; shift /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(active, peak, shift, Lanes));
        const float scale = __fdiv_rn(peak, 448.f);
        const float inv = __fdiv_rn(1.f, scale);
        Packed packed;
        auto* bytes = reinterpret_cast<uint8_t*>(&packed);
        #pragma unroll
        for (int j = 0; j < elements; j += 4)
            store_four(bytes + j, values[j], values[j+1], values[j+2], values[j+3], inv);
        *reinterpret_cast<Packed*>(q + int64_t(row) * k + column) = packed;
        if (lane == 0) scales[int64_t(blockIdx.x) * scale_stride + row] = scale;
    }
}

// Share the exact weighted SwiGLU and row-scale math between schedules.
__device__ __forceinline__ float swiglu_quantize_panel(
    const BF* dh, const BF* z, const float* probabilities,
    BF* dz, BF* h, uint8_t* q, float* scales, int f, int stride,
    int row, int panel, int lane) {
    const int c = panel * block + lane * 4;
    const int64_t offset = int64_t(row) * (2 * f) + c;
    const uint2 gate = *reinterpret_cast<const uint2*>(z + offset);
    const uint2 up = *reinterpret_cast<const uint2*>(z + offset + f);
    const uint2 grad = *reinterpret_cast<const uint2*>(dh + int64_t(row) * f + c);
    const BF* g = reinterpret_cast<const BF*>(&gate);
    const BF* u = reinterpret_cast<const BF*>(&up);
    const BF* d = reinterpret_cast<const BF*>(&grad);
    alignas(8) BF ga[4], gb[4], hv[4];
    float pa[4], pb[4];
    float ds = 0.f, ma = 1.e-10f, mb = 1.e-10f;
    const float p = probabilities[row];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = float(g[j]), y = float(u[j]), dy = float(d[j]);
        const float sig = __fdividef(1.f, 1.f + __expf(-x)), silu = x * sig;
        const float activation = silu * y, grad_p = dy * p;
        ds += activation * dy;
        ga[j] = BF(grad_p * y * sig * (1.f + x * (1.f - sig)));
        gb[j] = BF(grad_p * silu);
        hv[j] = BF(activation * p);
        pa[j] = float(ga[j]);
        pb[j] = float(gb[j]);
        ma = fmaxf(ma, fabsf(pa[j]));
        mb = fmaxf(mb, fabsf(pb[j]));
    }
    *reinterpret_cast<uint2*>(dz + offset) = *reinterpret_cast<const uint2*>(ga);
    *reinterpret_cast<uint2*>(dz + offset + f) = *reinterpret_cast<const uint2*>(gb);
    if (h) *reinterpret_cast<uint2*>(h + int64_t(row) * f + c) = *reinterpret_cast<const uint2*>(hv);
    const float sa = __fdiv_rn(warp_max(ma), 448.f), sb = __fdiv_rn(warp_max(mb), 448.f);
    store_four(q + offset, pa[0], pa[1], pa[2], pa[3], __fdiv_rn(1.f, sa));
    store_four(q + offset + f, pb[0], pb[1], pb[2], pb[3], __fdiv_rn(1.f, sb));
    for (int sh = 16; sh > 0; sh /= 2) ds += __shfl_xor_sync(0xffffffff, ds, sh);
    if (lane == 0) {
        scales[int64_t(panel) * stride + row] = sa;
        scales[int64_t(panel + f / block) * stride + row] = sb;
    }
    return ds;
}

// Match the weighted SwiGLU backward operation order and quantize the rounded
// BF16 dZ in registers. dZ and H still feed the separate wgrad layout.
__global__ void swiglu_backward_quantize(
    const BF* dh, const BF* z, const float* probabilities, const int* end,
    BF* dz, float* dp, BF* h, uint8_t* q, float* scales, int f, int stride) {
    __shared__ float partials[2][8];
    const int warps_per_row = f / block;
    const int warp = (threadIdx.x / 32) % warps_per_row, lane = threadIdx.x % 32;
    const int in_block = threadIdx.x / (warps_per_row * 32);
    const int row = blockIdx.x * 2 + in_block;
    const bool live = row < *end;
    if (live) {
        const float ds = swiglu_quantize_panel(
            dh, z, probabilities, dz, h, q, scales, f, stride, row, warp, lane);
        if (lane == 0) partials[in_block][warp] = ds;
    }
    __syncthreads();
    if (live && warp == 0 && lane == 0) {
        float sum = 0.f;
        for (int w = 0; w < warps_per_row; ++w) sum += partials[in_block][w];
        dp[row] = sum;
    }
}

template<int Warps>
__global__ void swiglu_backward_warp_rows(
    const BF* dh, const BF* z, const float* probabilities, const int* end,
    BF* dz, float* dp, BF* h, uint8_t* q, float* scales, int f, int stride) {
    const int row = blockIdx.x * Warps + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= *end) return;
    float sum = 0.f;
    for (int panel = 0; panel < f / block; ++panel)
        sum += swiglu_quantize_panel(dh, z, probabilities, dz, h, q, scales, f, stride, row, panel, lane);
    if (lane == 0) dp[row] = sum;
}

// Cooperating subwarps process different 128-feature panels of one row.
template<int Warps, int Lanes>
__global__ void swiglu_backward_subwarp(const BF* dh, const BF* z, const float* probabilities,
    const int* end, BF* dz, float* dp, BF* h, uint8_t* q, float* scales, int f, int stride, uint8_t* return_packet, const int* inverse, int return_slots, float* compact_dp) {
    constexpr int elements = block / Lanes;
    constexpr int panels_per_warp = 32 / Lanes;
    using Encoded = std::conditional_t<elements == 16, uint4, uint2>;
    const int lane = threadIdx.x % 32, panel_lane = lane % Lanes;
    const int row = blockIdx.x * Warps + threadIdx.x / 32;
    if (row >= *end) return;
    const unsigned full = 0xffffffffu;
    const float probability = probabilities[row];
    float ds = 0.f;
    for (int panel = lane / Lanes; panel < f / block; panel += panels_per_warp) {
        const unsigned active = __activemask();
        const int c = panel * block + panel_lane * elements;
        const int64_t h_offset = int64_t(row) * f + c;
        const int64_t z_offset = int64_t(row) * 2 * f + c;
        float pa[elements], pb[elements];
        float ma = 1.e-10f, mb = 1.e-10f;
        #pragma unroll
        for (int i = 0; i < elements; i += 8) {
            const auto gate = *reinterpret_cast<const uint4*>(z + z_offset + i);
            const auto up = *reinterpret_cast<const uint4*>(z + z_offset + f + i);
            const auto grad = *reinterpret_cast<const uint4*>(dh + h_offset + i);
            const auto* g = reinterpret_cast<const BF*>(&gate);
            const auto* u = reinterpret_cast<const BF*>(&up);
            const auto* d = reinterpret_cast<const BF*>(&grad);
            alignas(16) BF ga[8], gb[8], activation_out[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float x = float(g[j]), y = float(u[j]), dy = float(d[j]);
                const float sig = __fdividef(1.f, 1.f + __expf(-x)), silu = x * sig;
                const float activation = silu * y, grad_p = dy * probability;
                ds += activation * dy;
                ga[j] = BF(grad_p * y * sig * (1.f + x * (1.f - sig)));
                gb[j] = BF(grad_p * silu);
                activation_out[j] = BF(activation * probability);
                pa[i + j] = float(ga[j]);
                pb[i + j] = float(gb[j]);
                ma = fmaxf(ma, fabsf(pa[i + j]));
                mb = fmaxf(mb, fabsf(pb[i + j]));
            }
            *reinterpret_cast<uint4*>(dz + z_offset + i) = *reinterpret_cast<const uint4*>(ga);
            *reinterpret_cast<uint4*>(dz + z_offset + f + i) = *reinterpret_cast<const uint4*>(gb);
            *reinterpret_cast<uint4*>(h + h_offset + i) = *reinterpret_cast<const uint4*>(activation_out);
        }
        #pragma unroll
        for (int offset = Lanes / 2; offset > 0; offset /= 2) {
            ma = fmaxf(ma, __shfl_xor_sync(active, ma, offset, Lanes));
            mb = fmaxf(mb, __shfl_xor_sync(active, mb, offset, Lanes));
        }
        const float sa = __fdiv_rn(ma, 448.f), sb = __fdiv_rn(mb, 448.f);
        const float ia = __fdiv_rn(1.f, sa), ib = __fdiv_rn(1.f, sb);
        Encoded qa, qb;
        #pragma unroll
        for (int i = 0; i < elements; i += 4) {
            store_four(reinterpret_cast<uint8_t*>(&qa) + i, pa[i], pa[i+1], pa[i+2], pa[i+3], ia);
            store_four(reinterpret_cast<uint8_t*>(&qb) + i, pb[i], pb[i+1], pb[i+2], pb[i+3], ib);
        }
        *reinterpret_cast<Encoded*>(q + z_offset) = qa;
        *reinterpret_cast<Encoded*>(q + z_offset + f) = qb;
        if (panel_lane == 0) {
            scales[int64_t(panel) * stride + row] = sa;
            scales[int64_t(panel + f / block) * stride + row] = sb;
        }
    }
    for (int sh = 16; sh > 0; sh /= 2) ds += __shfl_xor_sync(full, ds, sh);
    if (lane == 0) {
        dp[row] = ds;
        if (return_packet) {
            const int slot = inverse[row];
            if (slot >= 0 && slot < return_slots) {
                if (compact_dp) compact_dp[slot] = ds;
                else *reinterpret_cast<uint4*>(return_packet + int64_t(slot) * 4112) =
                    make_uint4(0, __float_as_uint(ds), 0, 0);
            }
        }
    }
}

__global__ void quantize_weights(const int64_t* pointers, uint8_t* q, float* scales, int n, int k) {
    __shared__ float maxima[8];
    const int expert = blockIdx.z, nr = blockIdx.y * block, kc = blockIdx.x * block;
    const BF* x = reinterpret_cast<const BF*>(pointers[expert]);
    float peak = 0.f;
    for (int i = 4 * threadIdx.x; i < block * block; i += 4 * blockDim.x) {
        const int64_t offset = int64_t(nr + i / block) * k + kc + i % block;
        const uint2 packed = *reinterpret_cast<const uint2*>(x + offset);
        const BF* v = reinterpret_cast<const BF*>(&packed);
        for (int j = 0; j < 4; ++j) peak = fmaxf(peak, fabsf(float(v[j])));
    }
    const float scale = block_scale(peak, maxima);
    const float inv = __fdiv_rn(1.f, scale);
    if (threadIdx.x == 0) scales[(expert * (n / block) + blockIdx.y) * (k / block) + blockIdx.x] = scale;
    for (int i = 4 * threadIdx.x; i < block * block; i += 4 * blockDim.x) {
        const int64_t offset = int64_t(nr + i / block) * k + kc + i % block;
        const uint2 packed = *reinterpret_cast<const uint2*>(x + offset);
        const BF* v = reinterpret_cast<const BF*>(&packed);
        store_four(q + int64_t(expert) * n * k + offset, float(v[0]), float(v[1]), float(v[2]), float(v[3]), inv);
    }
}

__global__ void wgrad_plan(const int* first, const int* second, int* offsets, int experts) {
    // The metadata is tiny. Compute the prefix in one CTA, including empty experts.
    for (int e = threadIdx.x; e <= experts; e += blockDim.x) {
        int tiles = 0;
        for (int i = 0; i < e; ++i) {
            const int count = first[i + 1] - first[i] + (second ? second[i + 1] - second[i] : 0);
            tiles += (count + block - 1) / block;
        }
        offsets[e] = tiles;
    }
}

struct WgradOperand {
    const BF* first;
    const BF* second;
    uint8_t* q;
    float* scales;
    int features;
};

struct CompressedRows {
    const uint8_t* data;
    const float* scales;
    int scale_stride;
    int height;
};

struct CompressedOperand {
    CompressedRows first;
    CompressedRows second;
};

__device__ __forceinline__ uint2 wgrad_decode(CompressedRows rows, int row, int feature, int width, int ft) {
    const auto word = *reinterpret_cast<const uint32_t*>(rows.data + int64_t(row) * width + feature);
    return fp8_blockscale::decode_four(word, rows.scales[int64_t(ft) * rows.scale_stride + row]);
}

struct WgradPack {
    WgradOperand operands[4];
    CompressedOperand compressed[2];
    const int* first_rows;
    const int* second_rows;
    const int* offsets;
    int experts;
};

__device__ uint4 transpose_fp8_quad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const uint32_t lo0 = __byte_perm(a, b, 0x5140), lo1 = __byte_perm(c, d, 0x5140);
    const uint32_t hi0 = __byte_perm(a, b, 0x7362), hi1 = __byte_perm(c, d, 0x7362);
    return make_uint4(__byte_perm(lo0, lo1, 0x5410), __byte_perm(lo0, lo1, 0x7632),
                      __byte_perm(hi0, hi1, 0x5410), __byte_perm(hi0, hi1, 0x7632));
}

template<int Bytes>
__device__ __forceinline__ void wgrad_issue_tile(
    uint8_t* destination, const uint8_t* source, int height, int row, int col, int features);

__device__ __forceinline__ void wgrad_wait_fp8_tile();

// Each CTA quantizes one square block and writes both expert-major layouts.
// Keep the BF16 input in registers across the scale reduction.
template<bool Aiu, bool VectorTranspose>
__global__ void quantize_weights_both(const int64_t* pointers, uint8_t* q, float* scales,
                                     uint8_t* qt, float* transposed_scales, int n, int k) {
    __shared__ float maxima[8];
    __shared__ uint32_t tile[block][block / 4];
    constexpr int rows_per_warp = 16;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int e = blockIdx.z, nr = blockIdx.y * block, kc = blockIdx.x * block;
    const int row = warp * rows_per_warp, col = 4 * lane;
    const int64_t expert_offset = int64_t(e) * n * k;
    const BF* x = reinterpret_cast<const BF*>(pointers[e]);
    __shared__ __align__(128) BF staged[Aiu ? block * block : 1];
    const bool aligned_aiu = Aiu && reinterpret_cast<uintptr_t>(x) % 128 == 0;
    if (aligned_aiu) {
        wgrad_issue_tile<2>(reinterpret_cast<uint8_t*>(staged), reinterpret_cast<const uint8_t*>(x), n, nr, kc, k);
        wgrad_wait_fp8_tile();
    }
    uint2 input[rows_per_warp];
    float peak = 0.f;
    #pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
        if (aligned_aiu)
            input[r] = *reinterpret_cast<const uint2*>(staged + (row + r) * block + col);
        else
            input[r] = *reinterpret_cast<const uint2*>(x + int64_t(nr + row + r) * k + kc + col);
        const auto* values = reinterpret_cast<const BF*>(&input[r]);
        #pragma unroll
        for (int c = 0; c < 4; ++c) peak = fmaxf(peak, fabsf(float(values[c])));
    }
    const float scale = block_scale(peak, maxima);
    const float inv = __fdiv_rn(1.f, scale);
    if (threadIdx.x == 0) {
        const int regular = (e * (n / block) + blockIdx.y) * (k / block) + blockIdx.x;
        const int transposed = (e * (k / block) + blockIdx.x) * (n / block) + blockIdx.y;
        scales[regular] = scale;
        transposed_scales[transposed] = scale;
    }
    #pragma unroll
    for (int r = 0; r < rows_per_warp; r += 4) {
        uint32_t words[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto* v = reinterpret_cast<const BF*>(&input[r + j]);
            words[j] = uint32_t(pack_pair(float(v[0]) * inv, float(v[1]) * inv))
                     | (uint32_t(pack_pair(float(v[2]) * inv, float(v[3]) * inv)) << 16);
            const int64_t offset = expert_offset + int64_t(nr + row + r + j) * k + kc + col;
            *reinterpret_cast<uint32_t*>(q + offset) = words[j];
        }
        const uint4 columns = transpose_fp8_quad(words[0], words[1], words[2], words[3]);
        const auto* packed = reinterpret_cast<const uint32_t*>(&columns);
        #pragma unroll
        for (int c = 0; c < 4; ++c) tile[col + c][((row + r) / 4) ^ lane] = packed[c];
    }
    __syncthreads();
    if constexpr (VectorTranspose) {
        constexpr int vectors_per_row = block / 16;
        #pragma unroll
        for (int i = threadIdx.x; i < block * vectors_per_row; i += 256) {
            const int c = i / vectors_per_row, word = (i % vectors_per_row) * 4;
            const int swizzle = c / 4;
            const auto value = make_uint4(tile[c][word ^ swizzle], tile[c][(word + 1) ^ swizzle],
                                          tile[c][(word + 2) ^ swizzle], tile[c][(word + 3) ^ swizzle]);
            const int64_t offset = expert_offset + int64_t(kc + c) * n + nr + 4 * word;
            *reinterpret_cast<uint4*>(qt + offset) = value;
        }
    } else {
        #pragma unroll
        for (int c = warp; c < block; c += 8) {
            const int64_t offset = expert_offset + int64_t(kc + c) * n + nr + 4 * lane;
            *reinterpret_cast<uint32_t*>(qt + offset) = tile[c][lane ^ (c / 4)];
        }
    }
}

__device__ __forceinline__ float2 wgrad_normalization(float peak) {
    const float scale = __fdiv_rn(peak, 448.f);
    return make_float2(scale, __fdiv_rn(1.f, scale));
}
// Only complete local tiles use the Actlize linear AIU copy.
template<int Bytes>
__device__ __forceinline__ void wgrad_issue_tile(
    uint8_t* destination, const uint8_t* source, int height, int row, int col, int features) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    if (threadIdx.x == 0) {
        cute::AiuDesc desc{source, height, features};
        desc.stride_w = features;
        using Load = cute::PPU0015_AIU_LOAD_IMPL<cute::Int<block * block * Bytes * 8>,
                                                Bytes * 8, block, block, false>;
        Load{}(destination, source, desc, col, row, 0);
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
#else
    constexpr int words_per_row = block * Bytes / 4;
    auto* words = reinterpret_cast<uint32_t*>(destination);
    for (int index = threadIdx.x; index < block * words_per_row; index += blockDim.x) {
        const int tile_row = index / words_per_row, tile_col = index % words_per_row * 4;
        words[index] = *reinterpret_cast<const uint32_t*>(
            source + (int64_t(row + tile_row) * features + col) * Bytes + tile_col);
    }
#endif
}

__device__ __forceinline__ void wgrad_wait_fp8_tile() {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

template<bool PerRow, int Warps, bool Decode = false, int StoreWords = 1,
         bool Aiu = false, bool PrefetchScales = false, bool ShareScratch = false>
__device__ __forceinline__ void quantize_wgrad_tile(WgradOperand operand, int first_start, int first_count,
                                     int second_start, int second_count, int base, int length,
                                     int kt, int ft, CompressedOperand compressed = {},
                                     int first_height = 0, int second_height = 0) {
    constexpr int warps = Warps, rows = block / warps;
    __shared__ float maxima[warps][block], inverse[block], groups[4];
    static_assert(!ShareScratch || Aiu);
    __shared__ uint32_t transpose_buffer[ShareScratch ? 1 : block][block / 4];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int feature = ft * block + lane * 4;
    const int features = operand.features;
    __shared__ __align__(128) uint8_t staged[Aiu ? block * block * (Decode ? 1 : 2) : 1];
    // The CTA reduction barrier ends the lifetime of the BF16 staging loads.
    uint32_t (*tile)[block / 4] = ShareScratch
        ? reinterpret_cast<uint32_t (*)[block / 4]>(staged) : transpose_buffer;
    bool full = false;
    CompressedRows local{};
    int start = 0;
    bool first_source = false;
    float input_scales[PrefetchScales ? rows : 1];
    if constexpr (Aiu) {
        const int begin = kt * block;
        if (begin + block <= first_count) {
            full = true;
            first_source = true;
            local = compressed.first;
            start = first_start + begin;
        } else if (begin >= first_count && begin + block <= first_count + second_count) {
            full = true;
            local = compressed.second;
            start = second_start + begin - first_count;
        }
        if (full) {
            if constexpr (Decode) {
                wgrad_issue_tile<1>(staged, local.data, local.height, start, ft * block, features);
            } else {
                const auto* input = reinterpret_cast<const uint8_t*>(first_source ? operand.first : operand.second);
                wgrad_issue_tile<2>(staged, input, first_source ? first_height : second_height,
                                   start, ft * block, features);
            }
            if constexpr (PrefetchScales) {
                const float* scale = local.scales + int64_t(ft) * local.scale_stride + start + warp * rows;
                #pragma unroll
                for (int r = 0; r < rows; ++r) input_scales[r] = scale[r];
            }
            wgrad_wait_fp8_tile();
        }
    }
    float inv[4];
    float values[rows][4];
    float peak[4] = {1.e-10f, 1.e-10f, 1.e-10f, 1.e-10f};
    #pragma unroll
    for (int r = 0; r < rows; ++r) {
        const int token = kt * block + warp * rows + r;
        uint2 payload{0, 0};
        if (full) {
            const int row = warp * rows + r;
            if constexpr (Decode) {
                const auto word = *reinterpret_cast<const uint32_t*>(staged + row * block + lane * 4);
                const float scale = PrefetchScales ? input_scales[r] :
                    local.scales[int64_t(ft) * local.scale_stride + start + row];
                payload = fp8_blockscale::decode_four(word, scale);
            } else {
                payload = *reinterpret_cast<const uint2*>(staged + (row * block + lane * 4) * sizeof(BF));
            }
        } else if (token < first_count) {
            const int row = first_start + token;
            if constexpr (Decode) payload = wgrad_decode(compressed.first, row, feature, features, ft);
            else payload = *reinterpret_cast<const uint2*>(operand.first + int64_t(row) * features + feature);
        } else if (token < first_count + second_count) {
            const int row = second_start + token - first_count;
            if constexpr (Decode) payload = wgrad_decode(compressed.second, row, feature, features, ft);
            else payload = *reinterpret_cast<const uint2*>(operand.second + int64_t(row) * features + feature);
        }
        const BF* bf = reinterpret_cast<const BF*>(&payload);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float v = float(bf[c]);
            values[r][c] = v;
            peak[c] = fmaxf(peak[c], fabsf(v));
        }
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) maxima[warp][lane * 4 + c] = peak[c];
    __syncthreads();
    if (threadIdx.x < block) {
        const int f = threadIdx.x;
        float all = 1.e-10f;
        #pragma unroll
        for (int w = 0; w < warps; ++w) all = fmaxf(all, maxima[w][f]);
        if constexpr (PerRow) {
            const float2 norm = wgrad_normalization(all);
            inverse[f] = norm.y;
            operand.scales[int64_t(base + kt) * features + ft * block + f] = norm.x;
        } else {
            all = warp_max(all);
            if (lane == 0) groups[warp] = all;
        }
    }
    __syncthreads();
    if constexpr (!PerRow) {
        if (threadIdx.x == 0) {
            const float peak = fmaxf(fmaxf(groups[0], groups[1]), fmaxf(groups[2], groups[3]));
            const float2 norm = wgrad_normalization(peak);
            inverse[0] = norm.y;
            operand.scales[int64_t(base) * (features / block) + ft * length + kt] = norm.x;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) inv[c] = inverse[PerRow ? lane * 4 + c : 0];
    #pragma unroll
    for (int r = 0; r < rows; r += 4) {
        uint32_t packed[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            packed[j] = uint32_t(pack_pair(values[r + j][0] * inv[0], values[r + j][1] * inv[1]))
                      | (uint32_t(pack_pair(values[r + j][2] * inv[2], values[r + j][3] * inv[3])) << 16);
        }
        const uint4 words = transpose_fp8_quad(packed[0], packed[1], packed[2], packed[3]);
        const auto* bytes = reinterpret_cast<const uint32_t*>(&words);
        const int word = (warp * rows + r) / 4;
        #pragma unroll
        for (int c = 0; c < 4; ++c) tile[lane * 4 + c][word ^ lane] = bytes[c];
    }
    __syncthreads();
    constexpr int threads = Warps * 32, words_per_column = block / 4;
    #pragma unroll
    for (int j = 0; j < rows / StoreWords; ++j) {
        const int idx = (j * threads + threadIdx.x) * StoreWords;
        const int f = idx / words_per_column, word = idx % words_per_column, swizzle = f / 4;
        const int64_t dest = int64_t(base) * features * block
                           + int64_t(ft * block + f) * length * block + kt * block + word * 4;
        if constexpr (StoreWords == 4) {
            const auto result = make_uint4(tile[f][word ^ swizzle], tile[f][(word + 1) ^ swizzle],
                                           tile[f][(word + 2) ^ swizzle], tile[f][(word + 3) ^ swizzle]);
            *reinterpret_cast<uint4*>(operand.q + dest) = result;
        } else if constexpr (StoreWords == 2) {
            const auto result = make_uint2(tile[f][word ^ swizzle], tile[f][(word + 1) ^ swizzle]);
            *reinterpret_cast<uint2*>(operand.q + dest) = result;
        } else {
            *reinterpret_cast<uint32_t*>(operand.q + dest) = tile[f][word ^ swizzle];
        }
    }
}

template<int Warps, bool Decode = false, int SingleMode = -1, int StoreWords = 1,
         bool Aiu = false, bool PrefetchScales = false, bool ShareScratch = false>
__global__ void quantize_wgrad(WgradPack p) {
    int lo = 0, hi = p.experts;
    const int tile = blockIdx.x;
    if (tile >= p.offsets[hi]) return;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (tile < p.offsets[mid]) hi = mid;
        else lo = mid;
    }
    int mode = SingleMode < 0 ? 0 : SingleMode, ft = blockIdx.y;
    if constexpr (SingleMode < 0) {
        while (ft >= p.operands[mode].features / block) {
            ft -= p.operands[mode].features / block;
            ++mode;
        }
    }
    const int first = p.first_rows[lo], first_count = p.first_rows[lo + 1] - first;
    const int second = p.second_rows ? p.second_rows[lo] : 0;
    const int second_count = p.second_rows ? p.second_rows[lo + 1] - second : 0;
    const int base = p.offsets[lo], length = p.offsets[lo + 1] - base;
    if constexpr (Decode) {
        if (mode == 1) {
            quantize_wgrad_tile<false, Warps, true, StoreWords, Aiu, PrefetchScales>(
                p.operands[mode], first, first_count, second, second_count,
                base, length, tile - base, ft, p.compressed[0]);
            return;
        }
        if (mode == 2) {
            quantize_wgrad_tile<true, Warps, true, StoreWords, Aiu, PrefetchScales>(
                p.operands[mode], first, first_count, second, second_count,
                base, length, tile - base, ft, p.compressed[1]);
            return;
        }
    }
    if constexpr (Aiu && !Decode) {
        quantize_wgrad_tile<SingleMode % 2 == 0, Warps, false, StoreWords, true, false, ShareScratch>(
            p.operands[mode], first, first_count, second, second_count, base, length,
            tile - base, ft, {}, p.first_rows[p.experts], p.second_rows[p.experts]);
        return;
    }
    if (mode % 2 == 0)
        quantize_wgrad_tile<true, Warps, false, StoreWords>(p.operands[mode], first, first_count, second, second_count,
                                  base, length, tile - base, ft);
    else
        quantize_wgrad_tile<false, Warps, false, StoreWords>(p.operands[mode], first, first_count, second, second_count,
                                   base, length, tile - base, ft);
}

__global__ void transpose_fp8(const uint8_t* source, uint8_t* output, int rows, int cols) {
    __shared__ uint8_t tile[32][33];
    const int x = threadIdx.x % 32, y = threadIdx.x / 32;
    const int64_t base = int64_t(blockIdx.z) * rows * cols;
    #pragma unroll
    for (int i = 0; i < 32; i += 4)
        tile[y + i][x] = source[base + int64_t(blockIdx.y * 32 + y + i) * cols + blockIdx.x * 32 + x];
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 32; i += 4)
        output[base + int64_t(blockIdx.x * 32 + y + i) * rows + blockIdx.y * 32 + x] = tile[x][y + i];
}

void check(const torch::Tensor& x, torch::ScalarType dtype) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == dtype,
                "expected a contiguous device tensor with the required dtype");
}

__global__ void encode_wire_tokens(const BF* x, uint8_t* wire, int m, int k, int stride) {
    const int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= m) return;
    const int c = blockIdx.y * block;
    auto* packet = wire + int64_t(row) * stride;
    const BF* source = x + int64_t(row) * k + c;
    auto* scale_out = reinterpret_cast<float*>(packet + k) + blockIdx.y;
    fp8_blockscale::copy_quantize(source, nullptr, packet + c, scale_out, lane);
}

// BF16 occupies the high half of its corresponding FP32 bit pattern.
__device__ __forceinline__ void expand_router_values(const BF* source, float* output) {
    const auto data = *reinterpret_cast<const uint4*>(source);
    auto* lanes = reinterpret_cast<uint4*>(output);
    lanes[0] = make_uint4(data.x << 16, data.x & 0xffff0000u,
                          data.y << 16, data.y & 0xffff0000u);
    lanes[1] = make_uint4(data.z << 16, data.z & 0xffff0000u,
                          data.w << 16, data.w & 0xffff0000u);
}

constexpr int router_cast_threads = 512;

__global__ void router_cast_kernel(const BF* source, float* output, int64_t size) {
    const int64_t offset = (int64_t(blockIdx.x) * router_cast_threads + threadIdx.x) * 8;
    if (offset < size) expand_router_values(source + offset, output + offset);
}

void router_cast_fp32(torch::Tensor x, torch::Tensor out) {
    check(x, torch::kBFloat16);
    check(out, torch::kFloat32);
    TORCH_CHECK(x.sizes() == out.sizes() && x.device() == out.device(),
                "FP32 cast must preserve the input shape and device");
    TORCH_CHECK(x.numel() % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % alignof(uint4) == 0 &&
                reinterpret_cast<uintptr_t>(out.data_ptr()) % alignof(uint4) == 0,
                "FP32 cast requires aligned vectors");
    if (!x.numel()) return;
    c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int values_per_cta = router_cast_threads * 8;
    router_cast_kernel<<<(x.numel() + values_per_cta - 1) / values_per_cta, router_cast_threads, 0, stream>>>(
        x.data_ptr<BF>(), out.data_ptr<float>(), x.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void remap_dy_offsets(const int* source, int* output, int size,
                                 int old_stride, int new_stride, int old_width, int new_width) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= size) return;
    const int value = source[row];
    if (value < 0) {
        output[row] = value;
        return;
    }
    output[row] = value / old_stride * new_stride + value % old_stride / old_width * new_width;
}

torch::Tensor encode_wire(torch::Tensor x) {
    check(x, torch::kBFloat16);
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) % block == 0, "invalid FP8 wire token input");
    c10::cuda::CUDAGuard guard(x.device());
    const int m = x.size(0), k = x.size(1), stride = k + k / block * sizeof(float);
    TORCH_CHECK(stride % 16 == 0, "FP8 wire token stride must be 16-byte aligned");
    auto result = torch::empty({m, stride / 2}, x.options());
    if (m)
        encode_wire_tokens<<<dim3((m + 3) / 4, k / block), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<BF>(), reinterpret_cast<uint8_t*>(result.data_ptr()), m, k, stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

void encode_wire_into_packets(torch::Tensor x, torch::Tensor offsets, torch::Tensor packets,
                              int lanes, int chunk) {
    check(x, torch::kBFloat16);
    check(offsets, torch::kInt32);
    check(packets, torch::kUInt8);
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) % 512 == 0
                && offsets.dim() == 2 && offsets.size(0) == x.size(0)
                && offsets.size(1) > 0 && offsets.size(1) <= 8 && packets.dim() == 3
                && packets.numel() % 32 == 0 && packets.numel() / 2 <= INT_MAX
                && x.device() == offsets.device() && x.device() == packets.device(),
                "invalid FP8 wire destinations");
    TORCH_CHECK(chunk == -1 || (packets.size(0) == 2 && (chunk == 0 || chunk == 1)),
                "individual FP8 wire packing requires two chunks");
    TORCH_CHECK(lanes == 8 || lanes == 16 || lanes == 32, "invalid FP8 wire lane count");
    const int format = fp8_blockscale::token_scale_format();
    TORCH_CHECK(!format || (x.size(1) % 2048 == 0),
                "Packed per-token scales require aligned rows with a scale for each token panel");
    const int last = packets.numel() / 2, half = last / 2;
    const int lower = chunk == 1 ? half : 0, upper = chunk == 0 ? half : last;
    const int64_t tiles = x.size(0) * (x.size(1) / block);
    if (tiles == 0) return;
    c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto select = [&](auto tag) {
        constexpr int lane_count = decltype(tag)::value;
        constexpr int groups = 128 / lane_count;
        fp8_blockscale::encode_and_scatter_wire<lane_count>
            <<<(tiles + groups - 1) / groups, 128, 0, stream>>>(
                x.data_ptr<BF>(), offsets.data_ptr<int>(), packets.data_ptr<uint8_t>(),
                x.size(0), x.size(1), offsets.size(1), lower, upper, format);
    };
    if (lanes == 8) select(std::integral_constant<int, 8>{});
    else if (lanes == 16) select(std::integral_constant<int, 16>{});
    else select(std::integral_constant<int, 32>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor reindex_dy(torch::Tensor offsets, int old_stride, int new_stride, int old_width, int new_width) {
    check(offsets, torch::kInt32);
    TORCH_CHECK(old_stride > 0 && new_stride > 0 && old_width > 0 && new_width > 0,
                "invalid dispatch and dY payload sizes");
    c10::cuda::CUDAGuard guard(offsets.device());
    auto result = torch::empty_like(offsets);
    if (offsets.numel())
        remap_dy_offsets<<<(offsets.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            offsets.data_ptr<int>(), result.data_ptr<int>(), offsets.numel(), old_stride, new_stride, old_width, new_width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

std::vector<torch::Tensor> rows(torch::Tensor x, torch::Tensor offsets,
                                std::optional<torch::Tensor> probabilities, int lanes) {
    check(x, torch::kBFloat16);
    TORCH_CHECK(lanes == 32 || ((lanes == 8 || lanes == 16) && probabilities),
                "subwarp quantization requires weighted SwiGLU");
    check(offsets, torch::kInt32);
    const int row_columns = probabilities ? 2 * block : block;
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) % row_columns == 0
                && offsets.numel() > 0 && offsets.device() == x.device(), "invalid FP8 row input");
    if (probabilities) {
        check(*probabilities, torch::kFloat32);
        TORCH_CHECK(probabilities->numel() == x.size(0) && probabilities->device() == x.device(),
                    "invalid SwiGLU routing probabilities");
    }
    c10::cuda::CUDAGuard guard(x.device());
    const int m = x.size(0), k = x.size(1) / (probabilities ? 2 : 1), stride = (m + 3) / 4 * 4;
    auto q = torch::empty({m, k}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto scales = torch::empty({k / block, stride}, x.options().dtype(torch::kFloat32));
    if (m > 0) {
        const dim3 grid(k / block, (m + 31) / 32);
        const auto stream = at::cuda::getCurrentCUDAStream();
        const auto* input = reinterpret_cast<const BF*>(x.data_ptr());
        const auto* last = offsets.data_ptr<int>() + offsets.numel() - 1;
        auto* packed = reinterpret_cast<uint8_t*>(q.data_ptr());
        auto* scale = scales.data_ptr<float>();
        const auto* probability = probabilities ? probabilities->data_ptr<float>() : nullptr;
        if (lanes == 8) {
            quantize_swiglu_subwarp<8><<<grid, 128, 0, stream>>>(input, last, packed, scale, k, stride, probability);
        } else if (lanes == 16) {
            quantize_swiglu_subwarp<16><<<grid, 128, 0, stream>>>(input, last, packed, scale, k, stride, probability);
        } else {
            quantize_rows<<<grid, 128, 0, stream>>>(input, last, packed, scale, m, k, stride, probability);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, scales.transpose(0, 1).narrow(0, 0, m)};
}

std::vector<torch::Tensor> weights(torch::Tensor pointers, int n, int k,
                                   bool both, bool aiu, bool vector_transpose) {
    check(pointers, torch::kInt64);
    TORCH_CHECK(both || (!aiu && !vector_transpose), "weight cast options require both FP8 layouts");
    TORCH_CHECK(pointers.numel() > 0 && n > 0 && k > 0 && n % block == 0 && k % block == 0,
                "invalid FP8 weight shape");
    c10::cuda::CUDAGuard guard(pointers.device());
    const int experts = pointers.numel();
    auto q = torch::empty({experts, n, k}, pointers.options().dtype(torch::kFloat8_e4m3fn));
    auto scales = torch::empty({experts, n / block, k / block}, pointers.options().dtype(torch::kFloat32));
    if (both) {
        auto qt = torch::empty({experts, k, n}, q.options());
        auto st = torch::empty({experts, k / block, n / block}, scales.options());
        const auto launch = [&](auto source, auto destination) {
            quantize_weights_both<decltype(source)::value, decltype(destination)::value>
                <<<dim3(k / block, n / block, experts), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
                    pointers.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(),
                    reinterpret_cast<uint8_t*>(qt.data_ptr()), st.data_ptr<float>(), n, k);
        };
        const auto select = [&](auto source) {
            if (vector_transpose) launch(source, std::true_type{});
            else launch(source, std::false_type{});
        };
        if (aiu) select(std::true_type{});
        else select(std::false_type{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {q, scales, qt, st};
    }
    quantize_weights<<<dim3(k / block, n / block, experts), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        pointers.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(), n, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, scales};
}

std::vector<torch::Tensor> prepack_token_wgrad(
    torch::Tensor q0, torch::Tensor scales0,
    torch::Tensor q1, torch::Tensor scales1,
    torch::Tensor rows0, torch::Tensor rows1, int threads) {
    check(q0, torch::kFloat8_e4m3fn);
    check(rows0, torch::kInt32);
    check(rows1, torch::kInt32);
    TORCH_CHECK(q0.dim() == 2 && q0.size(1) > 0 && q0.size(1) % block == 0 &&
                rows0.dim() == 1 && rows0.sizes() == rows1.sizes() && rows0.numel() > 1,
                "invalid per-token FP8 wgrad pack shape");
    TORCH_CHECK(rows0.device() == q0.device() && rows1.device() == q0.device(),
                "FP8 wgrad operands must be on one PPU");
    check(q1, torch::kFloat8_e4m3fn);
    TORCH_CHECK(q1.dim() == 2 && q1.size(1) == q0.size(1) && q1.device() == q0.device(),
                "FP8 wgrad segments must match");
    TORCH_CHECK(threads == 256 || threads == 512, "invalid per-token FP8 wgrad pack threads");
    const int experts = rows0.numel() - 1, features = q0.size(1);
    const auto source = [&](const torch::Tensor& q, const torch::Tensor& scales) {
        TORCH_CHECK(scales.device() == q.device() && scales.scalar_type() == torch::kFloat32 &&
                    scales.dim() == 2 && scales.size(0) == q.size(0) &&
                    scales.size(1) == features / block && scales.stride(0) == 1 &&
                    scales.stride(1) >= q.size(0), "invalid per-token FP8 scales");
        return CompressedRows{reinterpret_cast<const uint8_t*>(q.data_ptr()),
                              scales.data_ptr<float>(), int(scales.stride(1)), int(q.size(0))};
    };
    c10::cuda::CUDAGuard guard(q0.device());
    const int max_tiles = (q0.size(0) + q1.size(0) + block - 1) / block + experts - 1;
    auto offsets = torch::empty_like(rows0);
    constexpr int mode = 1;
    const int64_t data_size = int64_t(max_tiles) * block * features;
    const int64_t scale_size = int64_t(max_tiles) * (features / block);
    auto data = torch::empty({data_size}, q0.options());
    auto norms = torch::empty({scale_size}, scales0.options());
    WgradPack pack{};
    pack.first_rows = rows0.data_ptr<int>();
    pack.second_rows = rows1.data_ptr<int>();
    pack.offsets = offsets.data_ptr<int>();
    pack.experts = experts;
    pack.operands[mode] = {nullptr, nullptr, reinterpret_cast<uint8_t*>(data.data_ptr()),
                           norms.data_ptr<float>(), features};
    pack.compressed[0] = {source(q0, scales0), source(q1, scales1)};
    const auto stream = at::cuda::getCurrentCUDAStream();
    wgrad_plan<<<1, 32, 0, stream>>>(pack.first_rows, pack.second_rows, offsets.data_ptr<int>(), experts);
    if (max_tiles > 0) {
        const dim3 grid(max_tiles, features / block);
        if (threads == 256)
            quantize_wgrad<8, true, mode, 4, true, true><<<grid, 256, 0, stream>>>(pack);
        else
            quantize_wgrad<16, true, mode, 4, true, true><<<grid, 512, 0, stream>>>(pack);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {offsets, data, norms};
}

std::vector<torch::Tensor> wgrad_tiles(
    std::vector<torch::Tensor> first, std::vector<torch::Tensor> second,
    torch::Tensor first_rows, torch::Tensor second_rows, int threads,
    std::vector<torch::Tensor> compressed, int store_words, bool aiu, bool prefetch_scales,
    bool aiu_bf16, std::vector<torch::Tensor> packed_x, bool reuse_dz_staging,
    bool first_projection_only, bool dense_bf16_dy) {
    check(first_rows, torch::kInt32);
    const int experts = first_rows.numel() - 1;
    check(second_rows, torch::kInt32);
    TORCH_CHECK(experts > 0 && first.size() == 4 && second.size() == 4 &&
                second_rows.device() == first_rows.device() && second_rows.sizes() == first_rows.sizes(),
                "invalid FP8 wgrad segments");
    const bool decode = !compressed.empty();
    const bool reuse_x = !packed_x.empty();
    TORCH_CHECK(!decode || (compressed.size() == (reuse_x ? 4 : 8) && (threads == 256 || threads == 512)),
                "invalid compressed wgrad pack");
    TORCH_CHECK(store_words == 1 || ((store_words == 2 || store_words == 4) && decode),
                "vectorized stores require separate operand kernels");
    TORCH_CHECK(!aiu || decode, "AIU packing requires compressed operands");
    TORCH_CHECK(!(prefetch_scales || aiu_bf16) || aiu, "AIU packing required");
    TORCH_CHECK(!reuse_dz_staging || (aiu_bf16 && store_words == 4),
                "Reusing dZ staging requires vectorized AIU BF16 packing");
    TORCH_CHECK(!reuse_x || (packed_x.size() == 3 && aiu && prefetch_scales && store_words == 4),
                "cached X requires vectorized per-token FP8 packing");
    TORCH_CHECK(!dense_bf16_dy || (reuse_x && !first_projection_only),
                "Dense BF16 dY packing requires cached X and an unpacked FC2 gradient");
    TORCH_CHECK(!first_projection_only || reuse_x, "Single-projection FP8 packing requires prepacked X");
    c10::cuda::CUDAGuard guard(first_rows.device());
    const int first_height = first[0].size(0), second_height = second[0].size(0);
    const int capacity = first_height + second_height;
    const int max_tiles = std::max(0, (capacity + block - 1) / block + experts - 1);
    auto offsets = reuse_x ? packed_x[0] : torch::empty_like(first_rows);
    if (reuse_x) {
        check(offsets, torch::kInt32);
        check(packed_x[1], torch::kFloat8_e4m3fn);
        check(packed_x[2], torch::kFloat32);
        TORCH_CHECK(offsets.sizes() == first_rows.sizes() && offsets.device() == first_rows.device() &&
                    packed_x[1].device() == offsets.device() && packed_x[2].device() == offsets.device(),
                    "mismatched cached X wgrad layout");
    }
    std::vector<torch::Tensor> result{offsets};
    WgradPack pack{};
    pack.first_rows = first_rows.data_ptr<int>();
    pack.second_rows = second_rows.data_ptr<int>();
    pack.offsets = offsets.data_ptr<int>();
    pack.experts = experts;
    int feature_tiles = 0;
    for (int i = 0; i < (first_projection_only ? 2 : 4); ++i) {
        const auto a = first[i];
        check(a, torch::kBFloat16);
        const bool compact = decode && (i == 1 || (i == 2 && !dense_bf16_dy));
        TORCH_CHECK(a.dim() == 2 && a.size(0) == (compact ? 0 : first_height) && a.size(1) > 0
                    && a.size(1) % block == 0 && a.device() == first_rows.device(),
                    "invalid FP8 wgrad operand");
        const auto b = second[i];
        check(b, torch::kBFloat16);
        TORCH_CHECK(b.dim() == 2 && b.size(0) == (compact ? 0 : second_height) && b.size(1) == a.size(1)
                    && b.device() == a.device(), "mismatched FP8 wgrad operand");
        const int features = a.size(1);
        if (compact && !(i == 1 && reuse_x)) {
            const auto read = [&](int entry, int height) {
                const auto& q = compressed[entry];
                const auto& scales = compressed[entry + 1];
                check(q, torch::kFloat8_e4m3fn);
                TORCH_CHECK(q.dim() == 2 && q.size(0) == height && q.size(1) == features &&
                            scales.is_cuda() && scales.scalar_type() == torch::kFloat32 &&
                            scales.dim() == 2 && scales.size(0) == height && scales.size(1) == features / block &&
                            (scales.stride(0) == 1 && scales.stride(1) >= height) &&
                            scales.device() == a.device() && q.device() == a.device(),
                            "invalid FP8 packed source layout");
                return CompressedRows{reinterpret_cast<const uint8_t*>(q.data_ptr()),
                                      scales.data_ptr<float>(), int(scales.stride(1)), height};
            };
            const int entry = reuse_x ? 0 : 2 * (i - 1);
            const int stride = reuse_x ? 2 : 4;
            pack.compressed[i - 1] = {read(entry, first_height), read(entry + stride, second_height)};
        }
        const int64_t q_size = int64_t(max_tiles) * block * features;
        const int64_t s_size = int64_t(max_tiles) * (i % 2 ? features / block : features);
        auto q = reuse_x && i == 1 ? packed_x[1] : torch::empty({q_size}, a.options().dtype(torch::kFloat8_e4m3fn));
        auto scales = reuse_x && i == 1 ? packed_x[2] : torch::empty({s_size}, a.options().dtype(torch::kFloat32));
        TORCH_CHECK(q.numel() == q_size && scales.numel() == s_size, "mismatched FP8 wgrad tile workspace");
        pack.operands[i] = {a.data_ptr<BF>(), b.data_ptr<BF>(), reinterpret_cast<uint8_t*>(q.data_ptr()),
                            reinterpret_cast<float*>(scales.data_ptr()), features};
        result.push_back(q);
        result.push_back(scales);
        feature_tiles += features / block;
    }
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (!reuse_x)
        wgrad_plan<<<1, 32, 0, stream>>>(pack.first_rows, pack.second_rows, offsets.data_ptr<int>(), experts);
    if (max_tiles > 0 && decode) {
        const auto launch = [&](auto size, auto width) {
            constexpr int words = decltype(width)::value;
            constexpr int cta = decltype(size)::value;
            const auto launch_one = [&](auto value) {
                constexpr int mode = decltype(value)::value;
                if constexpr (mode >= 2) { if (first_projection_only) return; }
                if constexpr (mode == 1) { if (reuse_x) return; }
                const dim3 grid(max_tiles, pack.operands[mode].features / block);
                if constexpr (mode == 2) {
                    if (dense_bf16_dy) {
                        quantize_wgrad<cta / 32, false, mode, words, true>
                            <<<grid, cta, 0, stream>>>(pack);
                        return;
                    }
                }
                if constexpr (mode == 1 || mode == 2) {
                    if (prefetch_scales)
                        quantize_wgrad<cta / 32, true, mode, words, true, true>
                            <<<grid, cta, 0, stream>>>(pack);
                    else if (aiu)
                        quantize_wgrad<cta / 32, true, mode, words, true><<<grid, cta, 0, stream>>>(pack);
                    else
                        quantize_wgrad<cta / 32, true, mode, words><<<grid, cta, 0, stream>>>(pack);
                    return;
                }
                if constexpr (mode == 0 && words == 4) {
                    if (reuse_dz_staging) {
                        quantize_wgrad<cta / 32, false, mode, words, true, false, true>
                            <<<grid, cta, 0, stream>>>(pack);
                        return;
                    }
                }
                if constexpr (mode == 0 || mode == 3) {
                    if (aiu_bf16) {
                        quantize_wgrad<cta / 32, false, mode, words, true>
                            <<<grid, cta, 0, stream>>>(pack);
                        return;
                    }
                }
                quantize_wgrad<cta / 32, false, mode, words><<<grid, cta, 0, stream>>>(pack);
            };
            launch_one(std::integral_constant<int, 0>{});
            launch_one(std::integral_constant<int, 1>{});
            launch_one(std::integral_constant<int, 2>{});
            launch_one(std::integral_constant<int, 3>{});
        };
        const auto select_threads = [&](auto width) {
            if (threads == 256) launch(std::integral_constant<int, 256>{}, width);
            else launch(std::integral_constant<int, 512>{}, width);
        };
        switch (store_words) {
            case 4: select_threads(std::integral_constant<int, 4>{}); break;
            case 2: select_threads(std::integral_constant<int, 2>{}); break;
            default: select_threads(std::integral_constant<int, 1>{}); break;
        }
    } else if (max_tiles > 0) {
        const auto launch = [&](auto tag) {
            constexpr int cta = decltype(tag)::value;
            const dim3 grid(max_tiles, feature_tiles);
            quantize_wgrad<cta / 32><<<grid, cta, 0, stream>>>(pack);
        };
        switch (threads) {
            case 128: launch(std::integral_constant<int, 128>{}); break;
            case 256: launch(std::integral_constant<int, 256>{}); break;
            case 512: launch(std::integral_constant<int, 512>{}); break;
            case 1024: launch(std::integral_constant<int, 1024>{}); break;
            default: TORCH_CHECK(false, "unsupported FP8 wgrad pack thread count");
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

std::vector<torch::Tensor> routed_swiglu_backward(
    torch::Tensor dh, torch::Tensor z, torch::Tensor probabilities, torch::Tensor offsets, int warp_rows, int lanes,
    std::optional<torch::Tensor> return_packet, std::optional<torch::Tensor> inverse,
    std::optional<torch::Tensor> compact_dp) {
    check(dh, torch::kBFloat16);
    check(z, torch::kBFloat16);
    check(probabilities, torch::kFloat32);
    check(offsets, torch::kInt32);
    const int m = dh.size(0), f = dh.size(1), stride = (m + 3) / 4 * 4;
    TORCH_CHECK(dh.dim() == 2 && z.dim() == 2 && z.size(0) == m && z.size(1) == 2 * f
                && f > 0 && f <= 1024 && f % block == 0 && probabilities.numel() == m && offsets.numel() > 0
                && dh.device() == z.device() && probabilities.device() == z.device() && offsets.device() == z.device(),
                "invalid weighted SwiGLU backward operands");
    TORCH_CHECK(return_packet.has_value() == inverse.has_value(), "Supply both the dP packet and its inverse");
    if (return_packet) {
        check(*return_packet, torch::kUInt8);
        check(*inverse, torch::kInt32);
        TORCH_CHECK(return_packet->device() == z.device() && inverse->device() == z.device()
                    && return_packet->dim() == 2
                    && (return_packet->size(1) == 4112 || (compact_dp && return_packet->size(1) == 4096))
                    && return_packet->size(0) == m && inverse->numel() == m && lanes != 32
                    && reinterpret_cast<uintptr_t>(return_packet->data_ptr()) % 16 == 0,
                    "Invalid FP8 SwiGLU return buffer");
    }
    c10::cuda::CUDAGuard guard(z.device());
    if (compact_dp) {
        check(*compact_dp, torch::kFloat32);
        TORCH_CHECK(return_packet && compact_dp->dim() == 1 && compact_dp->numel() == m
                    && compact_dp->device() == z.device(), "Invalid compact dP send buffer");
    }
    auto dz = torch::empty_like(z);
    auto dp = torch::empty_like(probabilities);
    auto h = torch::empty_like(dh);
    auto* activation = h.data_ptr<BF>();
    auto q = torch::empty(z.sizes(), z.options().dtype(torch::kFloat8_e4m3fn));
    auto scales = torch::empty({2 * f / block, stride}, z.options().dtype(torch::kFloat32));
    TORCH_CHECK(warp_rows == 0 || warp_rows == 4 || warp_rows == 8, "invalid FP8 pointwise warp count");
    TORCH_CHECK(lanes == 32 || (warp_rows != 0 && (lanes == 8 || lanes == 16)),
                "invalid FP8 pointwise subwarp");
    if (m > 0 && lanes != 32) {
        const auto launch = [&](auto rows_tag, auto lane_tag) {
            constexpr int warps = decltype(rows_tag)::value;
            constexpr int width = decltype(lane_tag)::value;
            swiglu_backward_subwarp<warps, width><<<(m + warps - 1) / warps, warps * 32, 0,
                                                     at::cuda::getCurrentCUDAStream()>>>(
                dh.data_ptr<BF>(), z.data_ptr<BF>(), probabilities.data_ptr<float>(),
                offsets.data_ptr<int>() + offsets.numel() - 1, dz.data_ptr<BF>(),
                dp.data_ptr<float>(),
                activation, reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(), f, stride,
                return_packet ? return_packet->data_ptr<uint8_t>() : nullptr, inverse ? inverse->data_ptr<int>() : nullptr, m,
                compact_dp ? compact_dp->data_ptr<float>() : nullptr);
        };
        const auto select = [&](auto tag) {
            if (lanes == 8) launch(tag, std::integral_constant<int, 8>{});
            else launch(tag, std::integral_constant<int, 16>{});
        };
        if (warp_rows == 4) select(std::integral_constant<int, 4>{});
        else select(std::integral_constant<int, 8>{});
    } else if (m > 0 && warp_rows != 0) {
        const auto launch = [&](auto tag) {
            constexpr int warps = decltype(tag)::value;
            swiglu_backward_warp_rows<warps><<<(m + warps - 1) / warps, warps * 32, 0,
                                               at::cuda::getCurrentCUDAStream()>>>(
                dh.data_ptr<BF>(), z.data_ptr<BF>(), probabilities.data_ptr<float>(),
                offsets.data_ptr<int>() + offsets.numel() - 1, dz.data_ptr<BF>(), dp.data_ptr<float>(),
                activation, reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(), f, stride);
        };
        if (warp_rows == 4) launch(std::integral_constant<int, 4>{});
        else launch(std::integral_constant<int, 8>{});
    } else if (m > 0)
        swiglu_backward_quantize<<<(m + 1) / 2, 2 * (f / block) * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
            dh.data_ptr<BF>(), z.data_ptr<BF>(), probabilities.data_ptr<float>(),
            offsets.data_ptr<int>() + offsets.numel() - 1, dz.data_ptr<BF>(), dp.data_ptr<float>(),
            activation, reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(), f, stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dz, dp, h, q, scales.transpose(0, 1).narrow(0, 0, m)};
}

torch::Tensor transposed_weights(torch::Tensor q) {
    check(q, torch::kFloat8_e4m3fn);
    TORCH_CHECK(q.dim() == 3 && q.size(0) > 0 && q.size(1) > 0 && q.size(2) > 0
                && q.size(1) % 32 == 0 && q.size(2) % 32 == 0, "invalid FP8 weight layout");
    c10::cuda::CUDAGuard guard(q.device());
    auto out = torch::empty({q.size(0), q.size(2), q.size(1)}, q.options());
    transpose_fp8<<<dim3(q.size(2) / 32, q.size(1) / 32, q.size(0)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(out.data_ptr()),
        q.size(1), q.size(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rows", &rows, pybind11::arg("x"), pybind11::arg("offsets"),
          pybind11::arg("probabilities") = std::nullopt, pybind11::arg("lanes") = 32);
    m.def("router_cast_fp32", &router_cast_fp32);
    m.def("encode_wire", &encode_wire);
    m.def("encode_wire_into_packets", &encode_wire_into_packets, pybind11::arg("x"),
          pybind11::arg("offsets"), pybind11::arg("packets"), pybind11::arg("lanes"), pybind11::arg("chunk") = -1);
    m.def("reindex_dy", &reindex_dy);
    m.def("weights", &weights, pybind11::arg("pointers"), pybind11::arg("n"),
          pybind11::arg("k"), pybind11::arg("both") = false,
          pybind11::arg("aiu") = false, pybind11::arg("vector_transpose") = false);
    m.def("prepack_token_wgrad", &prepack_token_wgrad, pybind11::arg("q0"), pybind11::arg("scales0"),
          pybind11::arg("q1"), pybind11::arg("scales1"), pybind11::arg("rows0"), pybind11::arg("rows1"),
          pybind11::arg("threads") = 512);
    m.def("wgrad_tiles", &wgrad_tiles, pybind11::arg("first"), pybind11::arg("second"),
          pybind11::arg("first_rows"), pybind11::arg("second_rows"),
          pybind11::arg("threads"), pybind11::arg("compressed"), pybind11::arg("store_words"),
          pybind11::arg("aiu"), pybind11::arg("prefetch_scales"), pybind11::arg("aiu_bf16"),
          pybind11::arg("packed_x"), pybind11::arg("reuse_dz_staging"),
          pybind11::arg("first_projection_only"), pybind11::arg("dense_bf16_dy"));
    m.def("swiglu_backward", &routed_swiglu_backward, pybind11::arg("dh"), pybind11::arg("z"),
          pybind11::arg("probabilities"), pybind11::arg("offsets"), pybind11::arg("warp_rows") = 0, pybind11::arg("lanes") = 32,
          pybind11::arg("return_packet") = std::nullopt, pybind11::arg("inverse") = std::nullopt,
          pybind11::arg("compact_dp") = std::nullopt);
    m.def("transposed_weights", &transposed_weights);
}

#pragma once

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdlib>
#include <cstring>

namespace fp8_blockscale {

// 0 keeps the legacy FP32 wire ABI. The packed formats carry one value
// per row and 128-channel panel.
inline int token_scale_format() {
    const char* format = std::getenv("MEGA_MOE_FP8_TOKEN_SCALE_FORMAT");
    if (format && std::strcmp(format, "ue8m0") == 0) return 1;
    if (format && std::strcmp(format, "bf16") == 0) return 2;
    return 0;
}

__host__ __device__ inline int scale_bytes(int format) {
    return format ? format : 4;
}

__device__ __forceinline__ float round_token_scale(float scale, int format) {
    const unsigned bits = __float_as_uint(scale);
    if (format == 1) return __uint_as_float(min(254u, (bits + 0x007fffffu) >> 23) << 23);
    if (format == 2) return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    return scale;
}

__device__ __forceinline__ float decode_wire_scale(
    const uint8_t* source, int width, int panel, int format) {
    const auto* scales = source + width;
    if (format == 1) return __uint_as_float(unsigned(scales[panel]) << 23);
    if (format == 2) return __uint_as_float(unsigned(reinterpret_cast<const uint16_t*>(scales)[panel]) << 16);
    return reinterpret_cast<const float*>(scales)[panel];
}
__device__ __forceinline__ uint16_t pack_pair(float a, float b) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    uint16_t packed;
    asm("ppu.cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(a), "f"(b));
    return packed;
#else
    __nv_fp8x2_e4m3 packed(make_float2(a,b));
    return *reinterpret_cast<uint16_t*>(&packed);
#endif
}

__device__ __forceinline__ float warp_max(float value) {
    for (int lane = 16; lane > 0; lane /= 2)
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, lane));
    return value;
}

__device__ __forceinline__ void store_four(uint8_t* out, float a, float b, float c, float d, float inv) {
    *reinterpret_cast<uint32_t*>(out) = uint32_t(pack_pair(a * inv, b * inv))
        | (uint32_t(pack_pair(c * inv, d * inv)) << 16);
}

// Every warp converts one 128-element slice while retaining its BF16 copy.
__device__ __forceinline__ void copy_quantize(const at::BFloat16* source, at::BFloat16* destination,
                                               uint8_t* q, float* scale, int lane, int format = 0) {
    const uint2 packed = *reinterpret_cast<const uint2*>(source + lane * 4);
    if (destination) *reinterpret_cast<uint2*>(destination + lane * 4) = packed;
    const auto* v = reinterpret_cast<const at::BFloat16*>(&packed);
    const float a = float(v[0]), b = float(v[1]), c = float(v[2]), d = float(v[3]);
    const float peak = warp_max(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))));
    const float s = round_token_scale(__fdiv_rn(fmaxf(peak, 1.e-10f), 448.f), format);
    store_four(q + lane * 4, a, b, c, d, __fdiv_rn(1.f, s));
    if (lane == 0) *scale = s;
}
// Match the native packed conversion used by the PR128 peer consumer.
__device__ __forceinline__ float2 decode_pair(uint16_t value) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    uint32_t packed;
    asm("{ppu.cvt.rn.f16x2.e4m3x2 %0, %1;}" : "=r"(packed) : "h"(value));
    __half2 result;
    *reinterpret_cast<uint32_t*>(&result) = packed;
    return __half22float2(result);
#else
    __nv_fp8x2_e4m3 result;
    result.__x = value;
    return static_cast<float2>(result);
#endif
}

template<bool Paired = false>
__device__ __forceinline__ uint2 decode_four(uint32_t data, float scale) {
    const float2 a = decode_pair(uint16_t(data)), b = decode_pair(uint16_t(data >> 16));
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
#if defined(MEGA_MOE_PAIRED_FP8_DECODE)
    constexpr bool use_pair = true;
#else
    constexpr bool use_pair = Paired;
#endif
    if constexpr (use_pair) {
        const auto lo = __floats2bfloat162_rn(a.x * scale, a.y * scale);
        const auto hi = __floats2bfloat162_rn(b.x * scale, b.y * scale);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
#endif
    alignas(8) at::BFloat16 values[4] = {at::BFloat16(a.x * scale), at::BFloat16(a.y * scale),
                                        at::BFloat16(b.x * scale), at::BFloat16(b.y * scale)};
    return *reinterpret_cast<const uint2*>(values);
}

template<int Lanes, bool StoreFP8 = true>
__device__ __forceinline__ void decode_packed_wire_row(
    const uint8_t* source, at::BFloat16* dest, uint8_t* q, float* scales, int stride,
    int width, int lane, int format) {
    static_assert(Lanes == 8 || Lanes == 16);
    using Packed = std::conditional_t<Lanes == 8, uint4, uint2>;
    constexpr int values = 128 / Lanes;
    const int panel_lane = lane % Lanes;
    for (int panel = lane / Lanes; panel < width / 128; panel += 32 / Lanes) {
        const int column = panel * 128 + panel_lane * values;
        const auto data = *reinterpret_cast<const Packed*>(source + column);
        if constexpr (StoreFP8) *reinterpret_cast<Packed*>(q + column) = data;
        const float scale = decode_wire_scale(source, width, panel, format);
        const auto* words = reinterpret_cast<const uint32_t*>(&data);
        #pragma unroll
        for (int group = 0; group < values / 8; ++group) {
            const auto a = decode_four<true>(words[2 * group], scale);
            const auto b = decode_four<true>(words[2 * group + 1], scale);
            *reinterpret_cast<uint4*>(dest + column + 8 * group) = make_uint4(a.x, a.y, b.x, b.y);
        }
        if constexpr (StoreFP8) {
            if (panel_lane == 0) scales[int64_t(panel) * stride] = scale;
        }
    }
}

__device__ __forceinline__ void copy_wire_row(
    const uint8_t* source, uint8_t* q, float* scales, int stride, int width, int lane, int format = 0) {
    if (reinterpret_cast<uintptr_t>(source) % alignof(uint4) == 0) {
        for (int c = lane * 16; c < width; c += 32 * 16)
            *reinterpret_cast<uint4*>(q + c) = *reinterpret_cast<const uint4*>(source + c);
    } else {
        for (int c = lane * 4; c < width; c += 32 * 4)
            *reinterpret_cast<uint32_t*>(q + c) = *reinterpret_cast<const uint32_t*>(source + c);
    }
    if (scales) {
        for (int tile = lane; tile < width / 128; tile += 32)
            scales[int64_t(tile) * stride] = decode_wire_scale(source, width, tile, format);
    }
}

template<bool StoreFP8 = true>
__device__ __forceinline__ void decode_wire_tile(
    const uint8_t* source, at::BFloat16* dest, uint8_t* q, float* scale_out,
    int width, int tile, int lane, int format = 0) {
    const int c = tile * 128 + lane * 4;
    const uint32_t data = *reinterpret_cast<const uint32_t*>(source + c);
    if constexpr (StoreFP8) *reinterpret_cast<uint32_t*>(q + c) = data;
    const float scale = decode_wire_scale(source, width, tile, format);
    const float2 a = decode_pair(uint16_t(data)), b = decode_pair(uint16_t(data >> 16));
    alignas(8) at::BFloat16 values[4] = {at::BFloat16(a.x * scale), at::BFloat16(a.y * scale),
                                        at::BFloat16(b.x * scale), at::BFloat16(b.y * scale)};
    *reinterpret_cast<uint2*>(dest + c) = *reinterpret_cast<const uint2*>(values);
    if constexpr (StoreFP8) {
        if (lane == 0) *scale_out = scale;
    }
}
// Quantize once per token and 128-feature panel, then fan out the packed
// words and the scale to every live destination.
template<int Lanes>
__global__ void encode_and_scatter_wire(const at::BFloat16* input, const int* offsets, uint8_t* output,
    int tokens, int hidden, int topk, int lower, int upper, int format) {
    constexpr int block = 128, elements = block / Lanes, groups = 128 / Lanes;
    using Packed = std::conditional_t<elements == 16, uint4,
        std::conditional_t<elements == 8, uint2, uint32_t>>;
    const int lane = threadIdx.x % Lanes;
    const int index = blockIdx.x * groups + threadIdx.x / Lanes;
    const int panels = hidden / block;
    const int token = index / panels, panel = index % panels;
    if (token >= tokens) return;

    const unsigned active = __activemask();
    const unsigned group_mask = ((1ull << Lanes) - 1) << ((threadIdx.x % 32) / Lanes * Lanes);
    const int offset = lane < topk ? offsets[int64_t(token) * topk + lane] : -1;
    unsigned destinations = (__ballot_sync(active, offset >= lower && offset < upper) & group_mask)
        >> ((threadIdx.x % 32) / Lanes * Lanes);
    if (!destinations) return;
    const unsigned participants = active & group_mask;
    const int column = panel * block + lane * elements;
    const at::BFloat16* source = input + int64_t(token) * hidden + column;
    float values[elements], peak = 1.e-10f;
    #pragma unroll
    for (int i = 0; i < elements; i += 4) {
        const auto packed = *reinterpret_cast<const uint2*>(source + i);
        const auto* values_bf16 = reinterpret_cast<const at::BFloat16*>(&packed);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[i + j] = float(values_bf16[j]);
            peak = fmaxf(peak, fabsf(values[i + j]));
        }
    }
    #pragma unroll
    for (int shift = Lanes / 2; shift > 0; shift /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(participants, peak, shift, Lanes));
    const float scale = round_token_scale(__fdiv_rn(peak, 448.f), format);
    const float inverse = __fdiv_rn(1.f, scale);
    Packed packed;
    auto* bytes = reinterpret_cast<uint8_t*>(&packed);
    #pragma unroll
    for (int i = 0; i < elements; i += 4)
        store_four(bytes + i, values[i], values[i+1], values[i+2], values[i+3], inverse);

    while (destinations) {
        const int target = __shfl_sync(participants, offset, __ffs(destinations) - 1, Lanes);
        uint8_t* row = output + int64_t(target) * sizeof(at::BFloat16);
        *reinterpret_cast<Packed*>(row + column) = packed;
        if (lane == 0) {
            auto* scales = row + hidden;
            const unsigned bits = __float_as_uint(scale);
            if (format == 1) scales[panel] = uint8_t(bits >> 23);
            else if (format == 2) reinterpret_cast<uint16_t*>(scales)[panel] = uint16_t(bits >> 16);
            else reinterpret_cast<float*>(scales)[panel] = scale;
        }
        destinations &= destinations - 1;
    }
}

}  // namespace fp8_blockscale

#include "fp8_quantize.cuh"
#pragma once

// Right-align the header before the first token. The leading padding
// aligns token rows and the backward packet stride without transmitting it.
constexpr int kContiguousPacketAlignment = 512;
constexpr int kContiguousHeaderBytes = 16;
constexpr int kContiguousHeaderOffset = kContiguousPacketAlignment - kContiguousHeaderBytes;

// Each peer packet has a BF16 token pool followed by the per-route metadata.
// Returns retain the original per-route slots. Compact dY reuses token offsets.
struct alignas(16) CompactRoute {
    int expert;
    int token;
    float probability;
    int reserved;
};

__global__ void init_compact_routes(
    uint8_t* wire, int route_rows, int routes_per_peer, int peer_bytes,
    int token_bytes) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= route_rows) return;
    auto* metadata = reinterpret_cast<CompactRoute*>(
        wire + int64_t(row / routes_per_peer) * peer_bytes + token_bytes);
    metadata[row % routes_per_peer].expert = -1;
}

static_assert(sizeof(CompactRoute) == kContiguousHeaderBytes);

template<bool PlanOnly>
__global__ void pack_compact_tokens(
    const BF* x, const int64_t* ids, const float* probabilities, int* positions, int* dy_offsets,
    int* token_counts, int* route_counts, int* ok, uint8_t* wire, int* pack_offsets,
    int tokens, int topk, int hidden, int experts, int peers, int routes_per_peer,
    int tokens_per_peer, int peer_bytes, int chunks, bool coalesced_dy, CompactRoute* staged_routes) {
    constexpr unsigned warp = 0xffffffffu;
    int token = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (token >= tokens) return;
    int route = token * topk + lane;
    int peer = -1, expert = -1;
    if (lane < topk) {
        auto id = ids[route];
        positions[route] = -1;
        if constexpr (PlanOnly) pack_offsets[route] = -1;
        if (dy_offsets) dy_offsets[route] = -1;
        if (id >= 0 && id < int64_t(experts) * peers) {
            peer = id / experts;
            expert = id % experts;
        } else {
            atomicExch(ok, 0);
        }
    }
    unsigned pending = __ballot_sync(warp, peer >= 0);
    while (pending) {
        int leader = __ffs(pending) - 1;
        int dest = __shfl_sync(warp, peer, leader);
        unsigned members = __ballot_sync(warp, peer == dest);
        int packet = -1, token_row = -1, slot_base = -1;
        if (lane == leader) {
            int ticket = atomicAdd(token_counts + dest, 1);
            int chunk = chunks == 2 ? ticket & 1 : 0;
            token_row = chunks == 2 ? ticket / 2 : ticket;
            packet = chunk * peers + dest;
            slot_base = atomicAdd(route_counts + packet, __popc(members));
            if (token_row >= tokens_per_peer ||
                slot_base + __popc(members) > routes_per_peer) {
                atomicExch(ok, 0);
                packet = -1;
            }
        }
        packet = __shfl_sync(warp, packet, leader);
        token_row = __shfl_sync(warp, token_row, leader);
        slot_base = __shfl_sync(warp, slot_base, leader);
        if (packet >= 0) {
            auto* payload = wire + int64_t(packet) * peer_bytes;
            if (dy_offsets && lane == leader) {
                const int dy_packet = coalesced_dy ? dest * chunks + packet / peers : packet;
                dy_offsets[route] = dy_packet * (peer_bytes / 2) + token_row * hidden;
            }
            if (peer == dest) {
                int slot = slot_base + __popc(members & ((1u << lane) - 1));
                positions[route] = packet * routes_per_peer + slot;
                auto* metadata = reinterpret_cast<CompactRoute*>(
                    payload + int64_t(tokens_per_peer) * hidden * 2);
                if (staged_routes) metadata = staged_routes + int64_t(packet) * routes_per_peer;
                metadata[slot] = {expert, token_row, probabilities[route], 0};
            }
            if constexpr (PlanOnly) {
                if (lane == leader)
                    pack_offsets[route] = packet * (peer_bytes / 2) + token_row * hidden +
                        (staged_routes ? kContiguousPacketAlignment / 2 : 0);
            } else {
                auto* dest_row = reinterpret_cast<BF*>(payload + (staged_routes ? kContiguousPacketAlignment : 0)) + int64_t(token_row) * hidden;
                const BF* source = x + int64_t(token) * hidden;
                for (int col = lane * 8; col < hidden; col += 256) {
                    *reinterpret_cast<uint4*>(dest_row + col) =
                        *reinterpret_cast<const uint4*>(source + col);
                }
            }
        }
        pending &= ~members;
    }
}

__global__ void publish_live_route_counts(
    uint8_t* wire, const int* token_counts, const int* route_counts, int* readback,
    int peers, int packets, int token_bytes, int peer_bytes) {
    const int packet = blockIdx.x * blockDim.x + threadIdx.x;
    if (packet >= packets) return;
    auto* metadata = reinterpret_cast<CompactRoute*>(wire + int64_t(packet) * peer_bytes + token_bytes);
    const int routes = route_counts[packet];
    metadata[0].reserved = routes;
    readback[peers + packet] = routes;
    if (packet < peers) readback[packet] = token_counts[packet];
}

// Reserve a range per CTA for each destination, then assign its routes locally.
constexpr int kLivePlanWarps = 8;
__global__ void plan_contiguous_blocks(
    const int64_t* ids, const float* probabilities, int* positions, int* dy_offsets,
    int* token_counts, int* route_counts, int* ok, CompactRoute* staged_routes,
    int* pack_offsets, int tokens, int topk, int hidden, int experts, int peers,
    int routes_per_peer, int tokens_per_peer, int peer_bytes, int chunks, bool coalesced_dy) {
    constexpr unsigned warp = 0xffffffffu;
    const int token = blockIdx.x * kLivePlanWarps + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int route = token * topk + lane;
    const int packets = chunks * peers;

    extern __shared__ int counts[];
    auto* token_local = counts;
    auto* token_base = token_local + peers;
    auto* route_local = token_base + peers;
    auto* route_base = route_local + packets;
    for (int peer = threadIdx.x; peer < peers; peer += blockDim.x) token_local[peer] = 0;
    for (int packet = threadIdx.x; packet < packets; packet += blockDim.x) route_local[packet] = 0;

    int peer = -1;
    int expert = -1;
    if (token < tokens && lane < topk) {
        const auto id = ids[route];
        positions[route] = -1;
        pack_offsets[route] = -1;
        if (dy_offsets) dy_offsets[route] = -1;
        if (id >= 0 && id < int64_t(experts) * peers) {
            peer = id / experts;
            expert = id % experts;
        } else {
            atomicExch(ok, 0);
        }
    }
    unsigned same_peer = 0;
    for (unsigned pending = __ballot_sync(warp, peer >= 0); pending;) {
        const int dest = __shfl_sync(warp, peer, __ffs(pending) - 1);
        const unsigned members = __ballot_sync(warp, peer == dest);
        if (peer == dest) same_peer = members;
        pending &= ~members;
    }
    const int leader = same_peer ? __ffs(same_peer) - 1 : 0;
    __syncthreads();
    int local_token = 0;
    if (peer >= 0 && lane == leader) local_token = atomicAdd(token_local + peer, 1);
    __syncthreads();
    for (int dest = threadIdx.x; dest < peers; dest += blockDim.x) {
        const int count = token_local[dest];
        token_base[dest] = count ? atomicAdd(token_counts + dest, count) : 0;
    }
    __syncthreads();
    const int token_in_block = __shfl_sync(warp, local_token, leader);
    const int ticket = peer >= 0 ? token_base[peer] + token_in_block : 0;
    const int chunk = chunks == 2 ? ticket & 1 : 0;
    const int token_row = chunks == 2 ? ticket / 2 : ticket;
    const int packet = chunk * peers + peer;

    int local_route = 0;
    if (peer >= 0 && lane == leader) local_route = atomicAdd(route_local + packet, __popc(same_peer));
    __syncthreads();
    for (int entry = threadIdx.x; entry < packets; entry += blockDim.x) {
        const int count = route_local[entry];
        route_base[entry] = count ? atomicAdd(route_counts + entry, count) : 0;
    }
    __syncthreads();
    const int route_in_block = __shfl_sync(warp, local_route, leader);
    if (peer < 0) return;
    const int slot_base = route_base[packet] + route_in_block;
    if (token_row >= tokens_per_peer || slot_base + __popc(same_peer) > routes_per_peer) {
        if (lane == leader) atomicExch(ok, 0);
        return;
    }

    const int slot = slot_base + __popc(same_peer & ((1u << lane) - 1));
    positions[route] = packet * routes_per_peer + slot;
    staged_routes[int64_t(packet) * routes_per_peer + slot] = {expert, token_row, probabilities[route], 0};
    if (lane == leader) {
        pack_offsets[route] = packet * (peer_bytes / 2) + token_row * hidden + kContiguousPacketAlignment / 2;
        if (dy_offsets) {
            const int dy_packet = coalesced_dy ? peer * chunks + chunk : packet;
            dy_offsets[route] = dy_packet * (peer_bytes / 2) + token_row * hidden;
        }
    }
}

constexpr int kRoutesPerFinalizeBlock = 512;

// The route count is final after packing. Move only the live route records.
__global__ void finalize_contiguous_packets(
    uint8_t* wire, const CompactRoute* staged_routes, const int* token_counts,
    const int* route_counts, int* readback, int peers, int chunks,
    int tokens_per_peer, int routes_per_peer, int row_bytes, int peer_bytes) {
    const int packet = blockIdx.x;
    const int peer = packet % peers;
    const int chunk = packet / peers;
    const int tokens = token_counts[peer];
    const int live_tokens = min(tokens_per_peer, (tokens + chunks - 1 - chunk) / chunks);
    const int live_routes = min(routes_per_peer, route_counts[packet]);
    auto* payload = wire + int64_t(packet) * peer_bytes + kContiguousHeaderOffset;
    if (blockIdx.y == 0 && threadIdx.x == 0) {
        *reinterpret_cast<int4*>(payload) = make_int4(live_tokens, live_routes, 0, 0);
        if (readback) {
            readback[peers + packet] = route_counts[packet];
            if (chunk == 0) readback[peer] = tokens;
        }
    }
    auto* metadata = reinterpret_cast<uint4*>(payload + kContiguousHeaderBytes + int64_t(live_tokens) * row_bytes);
    const auto* source = reinterpret_cast<const uint4*>(staged_routes + int64_t(packet) * routes_per_peer);
    const int begin = blockIdx.y * kRoutesPerFinalizeBlock;
    const int end = min(live_routes, begin + kRoutesPerFinalizeBlock);
    for (int route = begin + threadIdx.x; route < end; route += blockDim.x)
        metadata[route] = source[route];
}

template <bool Contiguous>
__global__ void materialize_live_tokens(
    const BF* x, const int* offsets, BF* wire, const int* counts,
    int tokens, int topk, int hidden, int packets, int peer_bytes, int token_bytes) {
    constexpr unsigned warp_mask = 0xffffffffu;
    if (blockIdx.x == 0) {
        if constexpr (Contiguous) return;
        for (int packet = threadIdx.x; packet < packets; packet += blockDim.x) {
            auto* metadata = reinterpret_cast<CompactRoute*>(
                reinterpret_cast<uint8_t*>(wire) + int64_t(packet) * peer_bytes + token_bytes);
            metadata[0].reserved = counts[packet];
        }
        return;
    }
    const int token = (blockIdx.x - 1) * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (token >= tokens) return;
    const int offset = lane < topk ? offsets[token * topk + lane] : -1;
    const unsigned leaders = __ballot_sync(warp_mask, offset >= 0);
    if (leaders == 0) return;
    const auto* source = x + int64_t(token) * hidden;
    if constexpr (Contiguous) {
        // Reuse the same destination offsets across all columns of this token.
        int destinations[8];
        unsigned pending = leaders;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int dst = __shfl_sync(warp_mask, offset, pending ? __ffs(pending) - 1 : 0);
            destinations[i] = pending ? dst : -1;
            pending &= pending - 1;
        }
        for (int col = lane * 8; col < hidden; col += 256) {
            const auto value = *reinterpret_cast<const uint4*>(source + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (destinations[i] >= 0)
                    *reinterpret_cast<uint4*>(wire + destinations[i] + col) = value;
            }
        }
    } else {
        for (int col = lane * 8; col < hidden; col += 256) {
            const auto value = *reinterpret_cast<const uint4*>(source + col);
            for (unsigned pending = leaders; pending; pending &= pending - 1) {
                const int dst_offset = __shfl_sync(warp_mask, offset, __ffs(pending) - 1);
                *reinterpret_cast<uint4*>(wire + dst_offset + col) = value;
            }
        }
    }
}

template <bool Contiguous>
__global__ void count_compact_routes(
    const uint8_t* wire, int* count, int* mapping, int* ok, int route_rows,
    int routes_per_peer, int tokens_per_peer, int token_bytes, int peer_bytes,
    int experts, bool live_only, int peer_buckets) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= route_rows) return;
    const auto* packet = wire + int64_t(row / routes_per_peer) * peer_bytes;
    const int slot = row % routes_per_peer;
    mapping[row] = -1;
    int live_tokens = tokens_per_peer;
    const auto* metadata = reinterpret_cast<const CompactRoute*>(packet + token_bytes);
    if constexpr (Contiguous) {
        const auto header = *reinterpret_cast<const int4*>(packet + kContiguousHeaderOffset);
        if (header.x < 0 || header.x > tokens_per_peer || header.y < 0 || header.y > routes_per_peer) {
            if (slot == 0) atomicExch(ok, 0);
            return;
        }
        if (slot >= header.y) return;
        live_tokens = header.x;
        metadata = reinterpret_cast<const CompactRoute*>(
            packet + kContiguousPacketAlignment + int64_t(live_tokens) * (token_bytes / tokens_per_peer));
    } else if (live_only && slot >= metadata[0].reserved) {
        return;
    }
    CompactRoute route = metadata[slot];
    if (route.expert == -1) return;
    if (route.expert < 0 || route.expert >= experts ||
        route.token < 0 || route.token >= live_tokens) {
        atomicExch(ok, 0);
        return;
    }
    const int bucket = peer_buckets ? route.expert * peer_buckets + row / routes_per_peer : route.expert;
    mapping[row] = atomicAdd(count + bucket, 1);
}

__global__ void compact_peer_prefix(int* counts, int* rows, int* tiles, int experts, int peers) {
    extern __shared__ int totals[];
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        int prefix = 0;
        for (int peer = 0; peer < peers; ++peer) {
            const int offset = e * peers + peer;
            const int count = counts[offset];
            counts[offset] = prefix;
            prefix += count;
        }
        totals[e] = prefix;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int row = 0, tile = 0;
        rows[0] = tiles[0] = 0;
        for (int e = 0; e < experts; ++e) {
            row += totals[e];
            tile += (totals[e] + 255) / 256;
            rows[e + 1] = row;
            tiles[e + 1] = tile;
        }
    }
}

template <bool Contiguous, bool Fp8, bool WireFp8 = false, bool Materialize = true>
__global__ void expand_compact_tokens(
    const uint8_t* wire, int* mapping, const int* rows, BF* x, float* p,
    int route_rows, int routes_per_peer, int hidden, int token_bytes, int peer_bytes,
    int* dy_offsets, int dy_chunk, int* final_map, uint8_t* q, float* scales, int scale_stride, int dy_peer_stride, const int* peer_starts, int peer_buckets, int* return_inverse, uint8_t* forward_return, int format) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (row >= route_rows) return;
    if (mapping[row] < 0) {
        if (forward_return && lane == 0 && blockIdx.y == 0)
            *reinterpret_cast<uint4*>(forward_return + int64_t(row) * 4112) = make_uint4(~0u, 0, 0, 0);
        return;
    }
    const auto* packet = wire + int64_t(row / routes_per_peer) * peer_bytes;
    const auto* payload = packet;
    const int row_bytes = WireFp8 ? hidden + (hidden / 128 * fp8_blockscale::scale_bytes(format)) : hidden * 2;
    int metadata_offset = token_bytes;
    if constexpr (Contiguous) {
        payload += kContiguousPacketAlignment;
        metadata_offset = *reinterpret_cast<const int*>(packet + kContiguousHeaderOffset) * row_bytes;
    }
    const auto* metadata = reinterpret_cast<const CompactRoute*>(payload + metadata_offset);
    CompactRoute route = metadata[row % routes_per_peer];
    int dst = rows[route.expert] + mapping[row];
    if (peer_starts) dst += peer_starts[route.expert * peer_buckets + row / routes_per_peer];
    if (lane == 0 && blockIdx.y == 0) {
        p[dst] = route.probability;
        if (forward_return) {
            return_inverse[dst] = row;
            *reinterpret_cast<uint4*>(forward_return + int64_t(row) * 4112) =
                make_uint4(0, __float_as_uint(route.probability), 0, 0);
        }
        if (dy_offsets) {
            const int peer = row / routes_per_peer;
            const int packet = dy_chunk >= 0 ? peer * 2 + dy_chunk : peer;
            const int width = WireFp8 && dy_peer_stride == peer_bytes / 2 ? row_bytes / 2 : hidden;
            dy_offsets[row] = packet * dy_peer_stride + route.token * width;
        }
    }
    if constexpr (WireFp8) {
        const auto* source = payload + int64_t(route.token) * row_bytes;
        if constexpr (!Materialize) {
            fp8_blockscale::copy_wire_row(source, q + int64_t(dst) * hidden,
                                         scales ? scales + dst : nullptr, scale_stride, hidden, lane, format);
        } else {
            BF* dest = x + int64_t(dst) * hidden;
            for (int tile = 0; tile < hidden / 128; ++tile)
                fp8_blockscale::decode_wire_tile(
                    source, dest, q + int64_t(dst) * hidden,
                    scales + int64_t(tile) * scale_stride + dst, hidden, tile, lane, format);
        }
        if (lane == 0) final_map[row] = dst;
    } else if constexpr (Fp8) {
        BF* dest = x + int64_t(dst) * hidden;
        const auto* source = reinterpret_cast<const BF*>(payload) + int64_t(route.token) * hidden;
        const int c = blockIdx.y * 128;
        fp8_blockscale::copy_quantize(source + c, dest + c, q + int64_t(dst) * hidden + c,
                                     scales + int64_t(blockIdx.y) * scale_stride + dst, lane);
        if (lane == 0 && blockIdx.y == 0) final_map[row] = dst;
    } else {
        BF* dest = x + int64_t(dst) * hidden;
        const auto* source = reinterpret_cast<const BF*>(payload) + int64_t(route.token) * hidden;
        for (int col = lane * 8; col < hidden; col += 256)
            *reinterpret_cast<uint4*>(dest + col) = *reinterpret_cast<const uint4*>(source + col);
        __syncwarp();
        if (lane == 0) mapping[row] = dst;
    }
}

void pack_live_tokens(torch::Tensor x, torch::Tensor offsets, torch::Tensor counts,
    torch::Tensor wire, int64_t tokens_per_peer, std::optional<torch::Tensor> staged_routes, int64_t fp8_lanes = 0);

std::vector<torch::Tensor> pack_compact(
    torch::Tensor x, torch::Tensor ids, torch::Tensor p, int64_t experts,
    int64_t peers, int64_t routes_per_peer, int64_t tokens_per_peer,
    std::optional<torch::Tensor> output, bool save_dy_offsets, int64_t chunks, bool coalesced_dy, bool live_only, bool plan_only, bool fused_host, bool contiguous, bool block_plan, std::optional<torch::Tensor> host_counts,
    int64_t count_stream, int64_t plan_ready, int64_t count_ready, int64_t fp8_lanes) {
    tensor(x, torch::kBFloat16);
    tensor(ids, torch::kInt64);
    tensor(p, torch::kFloat32);
    TORCH_CHECK(
        x.dim() == 2 && x.size(1) > 0 && x.size(1) % 8 == 0 &&
        ids.dim() == 2 && ids.size(0) == x.size(0) && ids.sizes() == p.sizes() &&
        ids.size(1) > 0 && ids.size(1) <= 8 && ids.device() == x.device() &&
        p.device() == x.device() && experts > 0 && peers > 0 &&
        routes_per_peer > 0 && tokens_per_peer > 0 && (chunks == 1 || chunks == 2), "Invalid compact routing shape");
    c10::cuda::CUDAGuard guard(x.device());
    auto io = x.options().dtype(torch::kInt32);
    auto positions = torch::empty(ids.sizes(), io);
    torch::Tensor dy_offsets;
    if (save_dy_offsets) dy_offsets = torch::empty_like(positions);
    TORCH_CHECK(!(plan_only && fused_host) && (!(plan_only || fused_host) || live_only),
                "Host dispatch requires exactly one live packet packing mode");
    TORCH_CHECK(!contiguous || fused_host || plan_only, "Contiguous packets require host packing");
    TORCH_CHECK(!block_plan || (contiguous && plan_only), "Block planning requires contiguous planned packets");
    if (host_counts) {
        TORCH_CHECK(contiguous && plan_only && count_stream && plan_ready && count_ready &&
                    host_counts->device().is_cpu() && host_counts->is_pinned() &&
                    host_counts->is_contiguous() && host_counts->scalar_type() == torch::kInt32 &&
                    host_counts->dim() == 2 && host_counts->size(0) == chunks + 1 && host_counts->size(1) == peers,
                    "Invalid native planned count readback");
    }
    TORCH_CHECK(!fp8_lanes || (fp8_lanes == 8 && host_counts && x.size(1) % 512 == 0),
                "Fused forward FP8 packing requires eight lanes and native count readback");
    const int format = fp8_lanes ? fp8_blockscale::token_scale_format() : 0;
    TORCH_CHECK(!format || (x.size(1) % 2048 == 0),
                "Packed per-token scales require aligned rows");
    const int scale_bytes = fp8_blockscale::scale_bytes(format);
    const int wire_width = fp8_lanes ? (x.size(1) + (x.size(1) / 128 * scale_bytes)) / 2 : x.size(1);
    const bool contiguous_counts = plan_only || fused_host;
    torch::Tensor all_counts, offsets;
    if (plan_only) {
        all_counts = torch::zeros({chunks + 1, peers}, io);
        offsets = torch::empty_like(positions);
    } else if (fused_host) {
        all_counts = torch::empty({chunks + 1, peers}, io);
    }
    // Keep hot token and route atomics in separate allocations. Combining
    // the tables during packing made EP8 counters share one cache line.
    auto token_counts = plan_only ? all_counts[0] : torch::zeros({peers}, io);
    auto route_counts = plan_only ? all_counts.narrow(0, 1, chunks) : torch::zeros({chunks, peers}, io);
    auto ok = torch::ones({}, io);
    int token_bytes = tokens_per_peer * wire_width * 2;
    int peer_bytes = token_bytes + routes_per_peer * sizeof(CompactRoute) + (contiguous ? kContiguousPacketAlignment : 0);
    torch::Tensor staged_routes;
    if (contiguous) staged_routes = torch::empty({chunks, peers, routes_per_peer * 4}, io);
    auto wire = output ? *output : torch::empty({chunks, peers, peer_bytes}, x.options().dtype(torch::kUInt8));
    TORCH_CHECK(wire.device() == x.device() && wire.is_contiguous() &&
                wire.scalar_type() == torch::kUInt8 && wire.dim() == 3 &&
                wire.size(0) == chunks && wire.size(1) == peers && wire.size(2) == peer_bytes,
                "Wrong compact dispatch buffer");
    int route_rows = chunks * peers * routes_per_peer;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (!live_only) init_compact_routes<<<(route_rows + 255) / 256, 256, 0, stream>>>(
        wire.data_ptr<uint8_t>(), route_rows, routes_per_peer, peer_bytes, token_bytes);
    if (x.size(0)) {
        auto launch = [&](auto plan) {
            pack_compact_tokens<decltype(plan)::value><<<(x.size(0) + 3) / 4, 128, 0, stream>>>(
                x.data_ptr<BF>(), ids.data_ptr<int64_t>(), p.data_ptr<float>(),
                positions.data_ptr<int>(), save_dy_offsets ? dy_offsets.data_ptr<int>() : nullptr,
                token_counts.data_ptr<int>(), route_counts.data_ptr<int>(),
                ok.data_ptr<int>(), wire.data_ptr<uint8_t>(), plan_only ? offsets.data_ptr<int>() : nullptr,
                x.size(0), ids.size(1), wire_width, experts, peers, routes_per_peer, tokens_per_peer,
                peer_bytes, chunks, coalesced_dy, contiguous ? reinterpret_cast<CompactRoute*>(staged_routes.data_ptr<int>()) : nullptr);
        };
        if (block_plan) {
            const int scratch_bytes = 2 * peers * (1 + chunks) * sizeof(int);
            plan_contiguous_blocks<<<(x.size(0) + kLivePlanWarps - 1) / kLivePlanWarps,
                                     kLivePlanWarps * 32, scratch_bytes, stream>>>(
                ids.data_ptr<int64_t>(), p.data_ptr<float>(), positions.data_ptr<int>(),
                save_dy_offsets ? dy_offsets.data_ptr<int>() : nullptr, token_counts.data_ptr<int>(),
                route_counts.data_ptr<int>(), ok.data_ptr<int>(),
                reinterpret_cast<CompactRoute*>(staged_routes.data_ptr<int>()), offsets.data_ptr<int>(),
                x.size(0), ids.size(1), wire_width, experts, peers, routes_per_peer, tokens_per_peer,
                peer_bytes, chunks, coalesced_dy);
        } else if (plan_only) {
            launch(std::true_type{});
        } else {
            launch(std::false_type{});
        }
    }
    if (host_counts) {
        const auto read_stream = c10::cuda::getStreamFromExternal(
            reinterpret_cast<cudaStream_t>(count_stream), x.get_device());
        const auto planned = reinterpret_cast<cudaEvent_t>(plan_ready);
        const auto ready = reinterpret_cast<cudaEvent_t>(count_ready);
        C10_CUDA_CHECK(cudaEventRecord(planned, stream));
        C10_CUDA_CHECK(cudaStreamWaitEvent(read_stream, planned, 0));
        c10::cuda::CUDACachingAllocator::recordStream(all_counts.storage().data_ptr(), read_stream);
        C10_CUDA_CHECK(cudaMemcpyAsync(host_counts->data_ptr<int>(), all_counts.data_ptr<int>(),
                                      all_counts.nbytes(), cudaMemcpyDeviceToHost, read_stream));
        C10_CUDA_CHECK(cudaEventRecord(ready, read_stream));
        pack_live_tokens(x, offsets, all_counts, wire, tokens_per_peer, staged_routes, fp8_lanes);
    } else if (contiguous && fused_host) {
        const dim3 packet_tiles(chunks * peers, (routes_per_peer + kRoutesPerFinalizeBlock - 1) / kRoutesPerFinalizeBlock);
        finalize_contiguous_packets<<<packet_tiles, 128, 0, stream>>>(
            wire.data_ptr<uint8_t>(), reinterpret_cast<const CompactRoute*>(staged_routes.data_ptr<int>()),
            token_counts.data_ptr<int>(), route_counts.data_ptr<int>(), all_counts.data_ptr<int>(),
            peers, chunks, tokens_per_peer, routes_per_peer, wire_width * 2, peer_bytes);
    } else if (fused_host) {
        const int packets = chunks * peers;
        publish_live_route_counts<<<(packets + 127) / 128, 128, 0, stream>>>(
            wire.data_ptr<uint8_t>(), token_counts.data_ptr<int>(), route_counts.data_ptr<int>(),
            all_counts.data_ptr<int>(), peers, packets, token_bytes, peer_bytes);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    std::vector<torch::Tensor> result{wire, positions, ok, route_counts, token_counts};
    if (save_dy_offsets) result.push_back(dy_offsets);
    if (contiguous_counts) result.push_back(all_counts);
    if (plan_only) {
        result.push_back(offsets);
        if (contiguous) result.push_back(staged_routes);
    }
    return result;
}

void pack_live_tokens(torch::Tensor x, torch::Tensor offsets, torch::Tensor counts,
    torch::Tensor wire, int64_t tokens_per_peer, std::optional<torch::Tensor> staged_routes, int64_t fp8_lanes) {
    tensor(x, torch::kBFloat16);
    tensor(offsets, torch::kInt32);
    tensor(counts, torch::kInt32);
    tensor(wire, torch::kUInt8);
    TORCH_CHECK(x.dim() == 2 && x.size(1) % 8 == 0 && offsets.dim() == 2 &&
                offsets.size(0) == x.size(0) && offsets.size(1) > 0 && offsets.size(1) <= 8 &&
                wire.dim() == 3 && counts.dim() == 2 && counts.size(0) == wire.size(0) + 1 &&
                counts.size(1) == wire.size(1) && offsets.device() == x.device() &&
                counts.device() == x.device() && wire.device() == x.device(),
                "Invalid live compact payload");
    c10::cuda::CUDAGuard guard(x.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const bool contiguous = staged_routes.has_value();
    TORCH_CHECK(!fp8_lanes || (contiguous && fp8_lanes == 8 && x.size(1) % 512 == 0
                && wire.numel() / 2 <= INT_MAX), "Invalid fused FP8 forward payload");
    const int format = fp8_lanes ? fp8_blockscale::token_scale_format() : 0;
    TORCH_CHECK(!format || (x.size(1) % 2048 == 0),
                "Packed per-token scales require aligned rows");
    const int scale_bytes = fp8_blockscale::scale_bytes(format);
    const int wire_width = fp8_lanes ? (x.size(1) + (x.size(1) / 128 * scale_bytes)) / 2 : x.size(1);
    if (contiguous) {
        tensor(*staged_routes, torch::kInt32);
        const auto& staged = *staged_routes;
        const int route_capacity = staged.dim() == 3 ? staged.size(2) / 4 : 0;
        TORCH_CHECK(route_capacity > 0 && staged.size(2) == route_capacity * 4 &&
                    staged.size(0) == wire.size(0) && staged.size(1) == wire.size(1) &&
                    staged.device() == wire.device() && wire.size(2) ==
                    kContiguousPacketAlignment + tokens_per_peer * wire_width * 2 + route_capacity * sizeof(CompactRoute),
                    "Wrong contiguous dispatch route staging");
        const dim3 packet_tiles(wire.size(0) * wire.size(1),
                                (route_capacity + kRoutesPerFinalizeBlock - 1) / kRoutesPerFinalizeBlock);
        finalize_contiguous_packets<<<packet_tiles, 128, 0, stream>>>(
            wire.data_ptr<uint8_t>(), reinterpret_cast<const CompactRoute*>(staged.data_ptr<int>()),
            counts.data_ptr<int>(), counts.data_ptr<int>() + wire.size(1), nullptr,
            wire.size(1), wire.size(0), tokens_per_peer, route_capacity, wire_width * 2, wire.size(2));
    }
    auto launch_materialize = [&](auto layout) {
        materialize_live_tokens<decltype(layout)::value><<<1 + (x.size(0) + 3) / 4, 128, 0, stream>>>(
            x.data_ptr<BF>(), offsets.data_ptr<int>(), reinterpret_cast<BF*>(wire.data_ptr<uint8_t>()),
            counts.data_ptr<int>() + wire.size(1), x.size(0), offsets.size(1), x.size(1),
            wire.size(0) * wire.size(1), wire.size(2), tokens_per_peer * wire_width * 2);
    };
    if (fp8_lanes) {
        const int64_t groups = x.size(0) * (x.size(1) / 128);
        if (groups > 0) {
            fp8_blockscale::encode_and_scatter_wire<8>
                <<<(groups + 15) / 16, 128, 0, stream>>>(
                x.data_ptr<BF>(), offsets.data_ptr<int>(), wire.data_ptr<uint8_t>(),
                x.size(0), x.size(1), offsets.size(1), 0, wire.numel() / 2, format);
        }
    } else if (contiguous) launch_materialize(std::true_type{});
    else launch_materialize(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> unpack_compact(
    torch::Tensor wire, int64_t hidden, int64_t experts,
    int64_t routes_per_peer, int64_t tokens_per_peer, bool save_dy_offsets, int64_t dy_chunk, bool live_only, bool contiguous, bool fp8, bool wire_fp8, int dy_peer_stride, bool materialize_bf16, bool group_source_peer, std::optional<torch::Tensor> forward_return) {
    tensor(wire, torch::kUInt8);
    TORCH_CHECK(wire.dim() == 2 && wire.size(0) > 0 && hidden > 0 && hidden % 8 == 0 &&
                experts > 0 && routes_per_peer > 0 && tokens_per_peer > 0,
                "Invalid compact receive shape");
    TORCH_CHECK(!fp8 || hidden % 128 == 0, "FP8 compact receive requires 128-column blocks");
    TORCH_CHECK(!wire_fp8 || (fp8 && contiguous && dy_peer_stride > 0), "FP8 wire requires contiguous FP8 routing");
    TORCH_CHECK(materialize_bf16 || wire_fp8, "skipping BF16 materialization requires FP8 wire");
    const int format = fp8 ? fp8_blockscale::token_scale_format() : 0;
    const int token_width = wire_fp8 ? hidden + (hidden / 128 * fp8_blockscale::scale_bytes(format)) : hidden * 2;
    int token_bytes = tokens_per_peer * token_width;
    int peer_bytes = token_bytes + routes_per_peer * sizeof(CompactRoute) + (contiguous ? kContiguousPacketAlignment : 0);
    TORCH_CHECK(wire.size(1) == peer_bytes, "Wrong compact packet size");
    c10::cuda::CUDAGuard guard(wire.device());
    int route_rows = wire.size(0) * routes_per_peer;
    auto io = wire.options().dtype(torch::kInt32);
    if (forward_return) {
        tensor(*forward_return, torch::kUInt8);
        TORCH_CHECK(hidden == 2048 && forward_return->device() == wire.device() && forward_return->dim() == 2
                    && forward_return->size(0) == route_rows && forward_return->size(1) == 4112
                    && reinterpret_cast<uintptr_t>(forward_return->data_ptr()) % 16 == 0,
                    "Invalid forward return buffer");
    }
    const int peer_buckets = group_source_peer ? wire.size(0) : 0;
    auto count = torch::zeros({experts * std::max(1, peer_buckets)}, io);
    auto map = torch::empty({route_rows}, io);
    torch::Tensor dy_offsets;
    if (save_dy_offsets) dy_offsets = torch::empty_like(map);
    auto rows = torch::empty({experts + 1}, io);
    auto inverse = forward_return ? torch::empty_like(map) : torch::Tensor();
    auto tiles = torch::empty_like(rows);
    auto ok = torch::ones({}, io);
    auto x = torch::empty({materialize_bf16 ? route_rows : 0, hidden}, wire.options().dtype(torch::kBFloat16));
    torch::Tensor q, scales;
    auto final_map = map;
    const int scale_stride = (route_rows + 3) / 4 * 4;
    if (fp8) {
        q = torch::empty({route_rows, hidden}, wire.options().dtype(torch::kFloat8_e4m3fn));
        scales = torch::empty({hidden / 128, scale_stride}, wire.options().dtype(torch::kFloat32));
        final_map = torch::full_like(map, -1);
    }
    auto p = torch::zeros({route_rows}, wire.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto layout) {
        count_compact_routes<decltype(layout)::value><<<(route_rows + 255) / 256, 256, 0, stream>>>(
            wire.data_ptr<uint8_t>(), count.data_ptr<int>(), map.data_ptr<int>(), ok.data_ptr<int>(),
            route_rows, routes_per_peer, tokens_per_peer, token_bytes, peer_bytes, experts, live_only, peer_buckets);
        if (peer_buckets) {
            compact_peer_prefix<<<1, 32, experts * sizeof(int), stream>>>(
                count.data_ptr<int>(), rows.data_ptr<int>(), tiles.data_ptr<int>(), experts, peer_buckets);
        } else {
            recv_prefix<<<1, 32, 0, stream>>>(
                count.data_ptr<int>(), rows.data_ptr<int>(), tiles.data_ptr<int>(), experts);
        }
        const auto* peer_starts = peer_buckets ? count.data_ptr<int>() : nullptr;
        const int block_x = (route_rows + 3) / 4;
        int* offsets = save_dy_offsets ? dy_offsets.data_ptr<int>() : nullptr;
        auto expand_fp8 = [&](auto compressed, auto materialize) {
            expand_compact_tokens<decltype(layout)::value, true, decltype(compressed)::value, decltype(materialize)::value>
                <<<dim3(block_x, wire_fp8 ? 1 : hidden / 128), 128, 0, stream>>>(
                wire.data_ptr<uint8_t>(), map.data_ptr<int>(), rows.data_ptr<int>(),
                materialize_bf16 ? x.data_ptr<BF>() : nullptr,
                p.data_ptr<float>(), route_rows, routes_per_peer, hidden, token_bytes, peer_bytes,
                offsets, dy_chunk, final_map.data_ptr<int>(), reinterpret_cast<uint8_t*>(q.data_ptr()),
                scales.data_ptr<float>(), scale_stride, wire_fp8 ? dy_peer_stride : peer_bytes / 2,
                peer_starts, peer_buckets,
                forward_return ? inverse.data_ptr<int>() : nullptr,
                forward_return ? forward_return->data_ptr<uint8_t>() : nullptr, format);
        };
        if (fp8) {
            if (wire_fp8 && !materialize_bf16) expand_fp8(std::true_type{}, std::false_type{});
            else if (wire_fp8) expand_fp8(std::true_type{}, std::true_type{});
            else expand_fp8(std::false_type{}, std::true_type{});
        }
        else
            expand_compact_tokens<decltype(layout)::value, false><<<block_x, 128, 0, stream>>>(
                wire.data_ptr<uint8_t>(), map.data_ptr<int>(), rows.data_ptr<int>(), x.data_ptr<BF>(),
                p.data_ptr<float>(), route_rows, routes_per_peer, hidden, token_bytes, peer_bytes,
                offsets, dy_chunk, nullptr, nullptr, nullptr, 0, peer_bytes / 2, peer_starts, peer_buckets,
                forward_return ? inverse.data_ptr<int>() : nullptr,
                forward_return ? forward_return->data_ptr<uint8_t>() : nullptr, format);
    };
    if (contiguous) launch(std::true_type{});
    else launch(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    std::vector<torch::Tensor> result{x, p, final_map, rows, tiles, ok};
    if (save_dy_offsets) result.push_back(dy_offsets);
    if (forward_return) result.push_back(inverse);
    if (fp8) {
        result.push_back(q);
        result.push_back(scales.transpose(0, 1).narrow(0, 0, route_rows));
    }
    return result;
}


template <bool CastInput, int Warps = 4>
__global__ void pack_destination_gradients(
    const BF* dy, const int* offsets, BF* wire, int routes, int topk, int hidden,
    const BF* activation, float* converted, int lower, int upper) {
    int route = blockIdx.x * Warps + threadIdx.x / 32;
    if (route >= routes) return;
    int lane = threadIdx.x % 32;
    if constexpr (CastInput) {
        // One warp per token also prepares the FP32 input for router dW.
        if (route % 8 == 7) {
            const int64_t row = int64_t(route / 8) * 2048;
            for (int col = lane * 8; col < 2048; col += 256) {
                const uint4 input = *reinterpret_cast<const uint4*>(activation + row + col);
                const auto* values = reinterpret_cast<const BF*>(&input);
                #pragma unroll
                for (int j = 0; j < 8; j += 4)
                    *reinterpret_cast<float4*>(converted + row + col + j) =
                        make_float4(float(values[j]), float(values[j+1]), float(values[j+2]), float(values[j+3]));
            }
        }
    }
    int offset = offsets[route];
    if (offset < lower || offset >= upper) return;
    const BF* source = dy + int64_t(route / topk) * hidden;
    for (int col = lane * 8; col < hidden; col += 256) {
        *reinterpret_cast<uint4*>(wire + offset + col) =
            *reinterpret_cast<const uint4*>(source + col);
    }
}

template <bool Fp8, bool WireFp8 = false, bool Materialize = true, int Panels = 1, int WireLanes = 32, bool StoreFP8 = true>
__global__ void expand_destination_gradients(
    const BF* wire, const int* offsets, const int* mapping, BF* dy, int routes, int hidden, uint8_t* q, float* scales, int scale_stride, int format) {
    int route = blockIdx.x * 4 + threadIdx.x / 32;
    if (route >= routes) return;
    int row = mapping[route];
    if (row < 0) return;
    int lane = threadIdx.x % 32;
    int offset = offsets[route];
    if constexpr (WireFp8) {
        const auto* source = reinterpret_cast<const uint8_t*>(wire + offset);
        if constexpr (!Materialize) {
            fp8_blockscale::copy_wire_row(source, q + int64_t(row) * hidden,
                                         scales ? scales + row : nullptr, scale_stride, hidden, lane, format);
        } else {
            const auto output_offset = int64_t(row) * hidden;
            auto* q_row = StoreFP8 ? q + output_offset : nullptr;
            auto* scale_row = StoreFP8 ? scales + row : nullptr;
            auto* dest = dy + output_offset;
            if constexpr (WireLanes != 32) {
                if (reinterpret_cast<uintptr_t>(source) % alignof(uint4) == 0) {
                    fp8_blockscale::decode_packed_wire_row<WireLanes, StoreFP8>(
                        source, dest, q_row, scale_row, scale_stride, hidden, lane, format);
                    return;
                }
            }
            for (int tile = 0; tile < hidden / 128; ++tile) {
                auto* scale = StoreFP8 ? scale_row + int64_t(tile) * scale_stride : nullptr;
                fp8_blockscale::decode_wire_tile<StoreFP8>(
                    source, dest, q_row, scale, hidden, tile, lane, format);
            }
        }
    } else if constexpr (Fp8) {
        BF* dest = dy + int64_t(row) * hidden;
        const int first_panel = blockIdx.y * Panels;
        #pragma unroll
        for (int i = 0; i < Panels; ++i) {
            const int panel = first_panel + i;
            if (panel < hidden / 128) {
                const int c = panel * 128;
                fp8_blockscale::copy_quantize(wire + offset + c, dest + c, q + int64_t(row) * hidden + c,
                                             scales + int64_t(panel) * scale_stride + row, lane, format);
            }
        }
    } else {
        BF* dest = dy + int64_t(row) * hidden;
        for (int col = lane * 8; col < hidden; col += 256)
            *reinterpret_cast<uint4*>(dest + col) =
                *reinterpret_cast<const uint4*>(wire + offset + col);
    }
}

void pack_compact_dy(torch::Tensor dy, torch::Tensor offsets, torch::Tensor wire,
    std::optional<torch::Tensor> activation, std::optional<torch::Tensor> converted, int chunk) {
    tensor(dy, torch::kBFloat16);
    tensor(offsets, torch::kInt32);
    tensor(wire, torch::kUInt8);
    TORCH_CHECK(dy.dim() == 2 && dy.size(1) % 8 == 0 && offsets.dim() == 2 &&
                offsets.size(0) == dy.size(0) && offsets.size(1) > 0 && wire.dim() == 3 &&
                offsets.device() == dy.device() && wire.device() == dy.device(),
                "Invalid compact dY source");
    c10::cuda::CUDAGuard guard(dy.device());
    int routes = offsets.numel();
    TORCH_CHECK(bool(activation) == bool(converted), "Both FP32 cast operands are required");
    TORCH_CHECK(chunk == -1 || (wire.size(0) == 2 && (chunk == 0 || chunk == 1)),
        "Individual gradient packing requires exactly two chunks");
    const int half = wire.numel() / 4;
    const int lower = chunk == 1 ? half : 0;
    const int upper = chunk == 0 ? half : wire.numel() / 2;
    if (activation) {
        tensor(*activation, torch::kBFloat16);
        tensor(*converted, torch::kFloat32);
        TORCH_CHECK(dy.size(1) == 2048 && offsets.size(1) == 8 && activation->sizes() == dy.sizes()
                    && converted->sizes() == dy.sizes() && activation->device() == dy.device()
                    && converted->device() == dy.device(), "Invalid fused gradient-pack FP32 cast");
    }
    if (routes) {
        auto stream = at::cuda::getCurrentCUDAStream();
        auto* output = reinterpret_cast<BF*>(wire.data_ptr<uint8_t>());
        if (activation) {
            auto launch = [&](auto warp_count) {
                constexpr int warps = decltype(warp_count)::value;
                pack_destination_gradients<true, warps><<<(routes + warps - 1) / warps, warps * 32, 0, stream>>>(
                    dy.data_ptr<BF>(), offsets.data_ptr<int>(), output, routes, 8, 2048,
                    activation->data_ptr<BF>(), converted->data_ptr<float>(), lower, upper);
            };
            const char* option = std::getenv("MEGA_MOE_DY_PACK_THREADS");
            int threads = option ? std::atoi(option) : 128;
            if (threads == 128) launch(std::integral_constant<int, 4>{});
            else if (threads == 256) launch(std::integral_constant<int, 8>{});
            else if (threads == 512) launch(std::integral_constant<int, 16>{});
            else TORCH_CHECK(false, "Fused router packing supports 128, 256 or 512 threads");
        } else
            pack_destination_gradients<false><<<(routes + 3) / 4, 128, 0, stream>>>(
                dy.data_ptr<BF>(), offsets.data_ptr<int>(), output, routes, offsets.size(1), dy.size(1),
                nullptr, nullptr, lower, upper);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

std::vector<torch::Tensor> unpack_compact_dy_impl(
    torch::Tensor wire, torch::Tensor offsets, torch::Tensor mapping, int64_t hidden, bool fp8, bool wire_fp8, bool materialize_bf16) {
    tensor(wire, torch::kUInt8);
    tensor(offsets, torch::kInt32);
    tensor(mapping, torch::kInt32);
    TORCH_CHECK(wire.dim() == 2 && offsets.dim() == 1 && offsets.sizes() == mapping.sizes() &&
                hidden > 0 && hidden % 8 == 0 && offsets.device() == wire.device() &&
                mapping.device() == wire.device(), "Invalid compact dY receive");
    c10::cuda::CUDAGuard guard(wire.device());
    int routes = offsets.numel();
    const int format = (fp8 || wire_fp8) ? fp8_blockscale::token_scale_format() : 0;
    TORCH_CHECK(materialize_bf16 || (fp8 && wire_fp8), "skipping BF16 dY materialization requires FP8 wire");
    auto dy = torch::empty({materialize_bf16 ? routes : 0, hidden}, wire.options().dtype(torch::kBFloat16));
    std::vector<torch::Tensor> result{dy};
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto* input = reinterpret_cast<const BF*>(wire.data_ptr<uint8_t>());
    if (fp8) {
        TORCH_CHECK(hidden % 128 == 0, "FP8 dY receive requires 128-column blocks");
        const int stride = (routes + 3) / 4 * 4;
        auto q = torch::empty({routes, hidden}, wire.options().dtype(torch::kFloat8_e4m3fn));
        auto scales = torch::empty({hidden / 128, stride}, wire.options().dtype(torch::kFloat32));
        if (routes) {
            const auto expand_fp8 = [&](auto compressed, auto materialize, auto panel_count, auto wire_lanes) {
                constexpr int panels = decltype(panel_count)::value;
                const int panel_groups = wire_fp8 ? 1 : (hidden / 128 + panels - 1) / panels;
                expand_destination_gradients<true, decltype(compressed)::value, decltype(materialize)::value, panels, decltype(wire_lanes)::value>
                    <<<dim3((routes + 3) / 4, panel_groups), 128, 0, stream>>>(
                    input, offsets.data_ptr<int>(), mapping.data_ptr<int>(),
                    materialize_bf16 ? dy.data_ptr<BF>() : nullptr, routes, hidden,
                    reinterpret_cast<uint8_t*>(q.data_ptr()), scales.data_ptr<float>(), stride,
                    format);
            };
            using DefaultLanes = std::integral_constant<int, 32>;
            if (wire_fp8 && !materialize_bf16) {
                expand_fp8(std::true_type{}, std::false_type{}, std::integral_constant<int, 1>{}, DefaultLanes{});
            } else if (wire_fp8) {
                const char* option = std::getenv("MEGA_MOE_FP8_DY_DECODE_LANES");
                const int default_lanes = format && hidden == 2048 ? 8 : 32;
                const int lanes = option ? std::atoi(option) : default_lanes;
                TORCH_CHECK(lanes == 8 || lanes == 16 || lanes == 32, "Invalid FP8 dY decode lane count");
                // Compact packets with this width align every token payload to 16 bytes.
                if (hidden % 2048 == 0 && wire.size(1) % 16 == 0 && lanes == 8)
                    expand_fp8(std::true_type{}, std::true_type{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});
                else if (hidden % 2048 == 0 && wire.size(1) % 16 == 0 && lanes == 16)
                    expand_fp8(std::true_type{}, std::true_type{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 16>{});
                else
                    expand_fp8(std::true_type{}, std::true_type{}, std::integral_constant<int, 1>{}, DefaultLanes{});
            } else {
                const char* option = std::getenv("MEGA_MOE_FP8_BF16_DY_PANELS");
                const int panels = option ? std::atoi(option) : 1;
                if (panels == 1) expand_fp8(std::false_type{}, std::true_type{}, std::integral_constant<int, 1>{}, DefaultLanes{});
                else if (panels == 4) expand_fp8(std::false_type{}, std::true_type{}, std::integral_constant<int, 4>{}, DefaultLanes{});
                else if (panels == 16) expand_fp8(std::false_type{}, std::true_type{}, std::integral_constant<int, 16>{}, DefaultLanes{});
                else TORCH_CHECK(false, "BF16 dY receive supports 1, 4 or 16 panels per route warp");
            }
        }
        result.push_back(q);
        result.push_back(scales.transpose(0, 1).narrow(0, 0, routes));
    } else if (routes && wire_fp8) {
        TORCH_CHECK(hidden % 128 == 0, "Packed dY requires 128-column blocks");
        const auto decode = [&](auto wire_lanes) {
            expand_destination_gradients<true, true, true, 1, decltype(wire_lanes)::value, false>
                <<<(routes + 3) / 4, 128, 0, stream>>>(
                    input, offsets.data_ptr<int>(), mapping.data_ptr<int>(), dy.data_ptr<BF>(), routes, hidden,
                    nullptr, nullptr, 0, format);
        };
        if (hidden % 2048 == 0 && wire.size(1) % 16 == 0)
            decode(std::integral_constant<int, 8>{});
        else
            decode(std::integral_constant<int, 32>{});
    } else if (routes) {
        expand_destination_gradients<false><<<(routes + 3) / 4, 128, 0, stream>>>(
            input, offsets.data_ptr<int>(), mapping.data_ptr<int>(), dy.data_ptr<BF>(), routes, hidden,
            nullptr, nullptr, 0, 0);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

torch::Tensor unpack_compact_dy(torch::Tensor wire, torch::Tensor offsets, torch::Tensor mapping, int64_t hidden) {
    return unpack_compact_dy_impl(wire, offsets, mapping, hidden, false, false, true)[0];
}

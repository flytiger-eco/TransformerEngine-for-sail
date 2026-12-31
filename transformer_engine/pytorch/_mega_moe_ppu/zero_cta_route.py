"""Compact token routing for registered PCCL workspaces."""
from functools import lru_cache
from pathlib import Path
import torch

CONTIGUOUS_PACKET_ALIGNMENT = 512

@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    ppu=torch.cuda.get_device_name().startswith(('ZW-M890','PPU-ZW'))
    return load(name='mega_moe_zero_cta_route_fp8_fused_input_compact_dp_cuda',sources=[str(Path(__file__).parent/'csrc/zero_cta_route.cu')],
                extra_cuda_cflags=['-O3']+(['-no-simt'] if ppu else []),verbose=False)


def pack_compact(x, ids, p, experts, peers, routes_per_peer, tokens_per_peer, output=None, save_dy_offsets=False, chunks=2, coalesced_dy=False, live_only=False, plan_only=False, fused_host=False, contiguous=False, native_counts=(), block_plan=False, fp8_lanes=0):
    payload, positions, ok, routes, tokens, *offsets = extension().pack_compact(
        x.contiguous(), ids.contiguous(), p.contiguous(), experts, peers,
        routes_per_peer, tokens_per_peer, output, save_dy_offsets, chunks, coalesced_dy, live_only, plan_only, fused_host, contiguous, block_plan, *native_counts, fp8_lanes=fp8_lanes,
    )
    torch._assert_async(ok.bool(), "Compact-envelope overflow or invalid expert")
    if plan_only:
        if contiguous:
            *dy_offsets, counts, pack_offsets, staged_routes = offsets
            return payload, positions, (counts, pack_offsets, staged_routes), *dy_offsets
        *dy_offsets, counts, pack_offsets = offsets
        return payload, positions, (counts, pack_offsets), *dy_offsets
    if fused_host:
        return payload, positions, offsets[-1], *offsets[:-1]
    if live_only:
        return payload, positions, (tokens, routes), *offsets
    return payload, positions, tokens, *offsets


def unpack_compact(payload, hidden, experts, routes_per_peer, tokens_per_peer, save_dy_offsets=False, dy_chunk=-1, live_only=False, contiguous=False, fp8=False, wire_fp8=False, dy_peer_stride=0, materialize_bf16=True, group_source_peer=False, forward_return=None):
    x, p, mapping, rows, tiles, ok, *offsets = extension().unpack_compact(
        payload, hidden, experts, routes_per_peer, tokens_per_peer, save_dy_offsets, dy_chunk, live_only, contiguous, fp8, wire_fp8, dy_peer_stride, materialize_bf16, group_source_peer, forward_return,
    )
    torch._assert_async(ok.bool(), "Invalid route in compact-envelope payload")
    return x, p, mapping, rows, tiles, *offsets

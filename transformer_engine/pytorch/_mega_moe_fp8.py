# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""PPU blockwise FP8 operands for native MegaMoE training."""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl
import transformer_engine_torch as tex

from ._mega_moe_train import _combine_output, _gated


# Routing changes owner-row counts every microbatch. Keep row bounds and scale
# strides at runtime so those changes reuse compiled activation and DW kernels.
@triton.jit
def _pad_offsets(offsets, padded, ROWS, E: tl.constexpr, NE: tl.constexpr):
    expert = tl.arange(0, NE)
    begin = tl.minimum(tl.maximum(tl.load(offsets + expert, expert < E, 0), 0), ROWS)
    end = tl.minimum(tl.maximum(tl.load(offsets + expert + 1, expert < E, 0), begin), ROWS)
    count = tl.where(expert < E, tl.cdiv(end - begin, 128) * 128, 0)
    prefix = tl.cumsum(count)
    tl.store(padded + expert, prefix - count, expert < E)
    tl.store(padded + E, tl.sum(count, 0))


@triton.jit
def _quantize_panels(
    source,
    offsets,
    padded,
    output,
    scales,
    ROWS,
    F: tl.constexpr,
    E: tl.constexpr,
    NE: tl.constexpr,
    BLOCK_F: tl.constexpr,
    SCALE_A: tl.constexpr,
    row_scales,
    FROM_FP8: tl.constexpr,
):
    if FROM_FP8:
        feature_tile, tile = tl.program_id(0), tl.program_id(1)
    else:
        tile, feature_tile = tl.program_id(0), tl.program_id(1)
    boundaries = tl.load(padded + 1 + tl.arange(0, NE), tl.arange(0, NE) < E, 2147483520)
    expert = tl.sum((tile >= boundaries // 128).to(tl.int32), 0)
    if expert < E:
        start = tl.load(padded + expert)
        count = tl.load(padded + expert + 1) - start
        original = tl.minimum(tl.maximum(tl.load(offsets + expert), 0), ROWS)
        end = tl.minimum(tl.maximum(tl.load(offsets + expert + 1), original), ROWS)
        token = tile * 128 - start + tl.arange(0, 128)
        feature = feature_tile * BLOCK_F + tl.arange(0, BLOCK_F)
        if FROM_FP8:
            # Retain packed16-feature chunks until their scale is known, then
            # decode one chunk at a time. This avoids a second source read and
            # keeps the full panel out of FP32 registers.
            group_width: tl.constexpr = 64 if SCALE_A else BLOCK_F
            for group in tl.static_range(BLOCK_F // group_width):
                first = feature_tile * BLOCK_F + group * group_width
                sf = tl.load(
                    row_scales + (first // 128).to(tl.int64) * ROWS + original + token,
                    token < end - original, 1.0,
                )
                cached = ()
                maximum_code = tl.full((128,), 0, tl.uint32)
                for chunk in tl.static_range(group_width // 16):
                    word = (first + chunk * 16) // 4 + tl.arange(0, 4)
                    packed = tl.load(
                        source.to(tl.pointer_type(tl.uint32))
                        + (original + token[None, :]).to(tl.int64) * (F // 4) + word[:, None],
                        (token[None, :] < end - original) & (word[:, None] < F // 4), 0,
                    )
                    cached = cached + (packed,)
                    code = tl.maximum(packed & 127, (packed >> 8) & 127)
                    code = tl.maximum(code, tl.maximum((packed >> 16) & 127, (packed >> 24) & 127))
                    maximum_code = tl.maximum(maximum_code, tl.max(code, 0))
                maximum_halves = tl.inline_asm_elementwise(
                    "ppu.cvt.rtte.f16x2.e4m3x2 $0, $1;", constraints="=r,h",
                    args=[maximum_code.to(tl.uint16)], dtype=tl.uint32, is_pure=True, pack=1,
                )
                maximum = maximum_halves.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                scale = tl.maximum(tl.max(tl.abs(maximum * sf), 0), 1.0e-4) / 448.0
                if SCALE_A:
                    index = tile * (F // 64) + feature_tile * (BLOCK_F // 64) + group
                else:
                    index = start // 128 * (F // BLOCK_F) + feature_tile * (count // 128) + tile - start // 128
                tl.store(scales + index, scale)
                for chunk in tl.static_range(group_width // 16):
                    packed = cached[chunk]
                    lo = tl.inline_asm_elementwise(
                        "ppu.cvt.rtte.f16x2.e4m3x2 $0, $1;", constraints="=r,h",
                        args=[packed.to(tl.uint16)], dtype=tl.uint32, is_pure=True, pack=1,
                    )
                    hi = tl.inline_asm_elementwise(
                        "ppu.cvt.rtte.f16x2.e4m3x2 $0, $1;", constraints="=r,h",
                        args=[(packed >> 16).to(tl.uint16)],
                        dtype=tl.uint32, is_pure=True, pack=1,
                    )
                    a = lo.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    b = (lo >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    c = hi.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    d = (hi >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    value = tl.join(tl.join(a, b), tl.join(c, d)).permute(0, 3, 2, 1).reshape(16, 128) * sf[None, :]
                    chunk_feature = first + chunk * 16 + tl.arange(0, 16)
                    tl.store(
                        output + start.to(tl.int64) * F + chunk_feature[:, None].to(tl.int64) * count + token[None, :],
                        (value / scale).to(tl.float8e4nv), chunk_feature[:, None] < F,
                    )
        else:
            value = tl.load(
                source + (original + token[None, :]).to(tl.int64) * F + feature[:, None],
                (token[None, :] < end - original) & (feature[:, None] < F), 0.0,
            ).to(tl.float32)
            if SCALE_A:
                panels = value.reshape(BLOCK_F // 64, 64, 128)
                maximum = tl.max(tl.max(tl.abs(panels), 2), 1)
                scale = tl.maximum(maximum, 1.0e-4) / 448.0
                quantized = (panels / scale[:, None, None]).reshape(BLOCK_F, 128).to(tl.float8e4nv)
            else:
                maximum = tl.max(tl.max(tl.abs(value), 1), 0)
                scale = tl.maximum(maximum, 1.0e-4) / 448.0
                quantized = (value / scale).to(tl.float8e4nv)
            tl.store(
                output + start.to(tl.int64) * F + feature[:, None].to(tl.int64) * count + token[None, :],
                quantized, feature[:, None] < F,
            )
            if SCALE_A:
                index = tile * (F // 64) + feature_tile * (BLOCK_F // 64) + tl.arange(0, BLOCK_F // 64)
            else:
                index = start // 128 * (F // BLOCK_F) + feature_tile * (count // 128) + tile - start // 128
            tl.store(scales + index, scale)


def _wgrad_operand(source, offsets, padded, capacity, scale_a, row_scales=None):
    rows, features = source.shape
    block = 64 if scale_a and (features % 128 or row_scales is not None) else 128
    experts = offsets.numel() - 1
    output = torch.empty((capacity, features), device=source.device, dtype=torch.float8_e4m3fn)
    shape = (capacity // 128, features // 64) if scale_a else (capacity // 128 * (features // 128),)
    scales = torch.empty(shape, device=source.device, dtype=torch.float32)
    if capacity:
        grid = (features // block, capacity // 128) if row_scales is not None else (capacity // 128, features // block)
        _quantize_panels[grid](
            source,
            offsets,
            padded,
            output,
            scales,
            rows,
            features,
            experts,
            triton.next_power_of_2(experts),
            block,
            scale_a,
            row_scales=source if row_scales is None else row_scales,
            FROM_FP8=row_scales is not None,
            num_warps=4 if row_scales is not None else 8,
        )
    return output, scales


def _wgrad_operands(left, right, offsets, *, padded_rows=False, row_scales=None):
    """Quantize/transpose both CSR operands directly to native FP8 DW panels.

    Each expert owns contiguous [feature,K] storage. A uses 64x128 scales;
    B uses 128x128 scales. Padding K with zeros preserves ragged reductions.
    ``padded_rows`` is only for offsets produced by the native training router.
    """
    rows, m = left.shape
    n = right.shape[1]
    experts = offsets.numel() - 1
    if m % 64 or n % 128:
        raise ValueError("Native FP8 DW requires M divisible by64 and N divisible by128")
    if padded_rows:
        padded, capacity = offsets, rows
    else:
        padded = torch.empty_like(offsets)
        _pad_offsets[(1,)](offsets, padded, rows, experts, triton.next_power_of_2(experts))
        capacity = triton.cdiv(rows + 127 * experts, 128) * 128
    left_scales, right_scales = row_scales if row_scales is not None else (None, None)
    a, sa = _wgrad_operand(left, offsets, padded, capacity, True, left_scales)
    b, sb = _wgrad_operand(right, offsets, padded, capacity, False, right_scales)
    return a, b, sa, sb, padded


def wgrad(left, right, offsets, gradients, *, padded_rows=False, accumulate=False,
          row_scales=None, reduction_rows=None):
    """FP8 multiply with FP32 reduction and native independent gradient outputs.

    Optional device reduction lengths skip complete 128-row zero-padding tiles.
    Any tail within the final retained tile must remain zero padded.
    """
    a, b, sa, sb, padded = _wgrad_operands(
        left, right, offsets, padded_rows=padded_rows, row_scales=row_scales,
    )
    tex._mega_moe_fp8_wgrad(a, b, sa, sb, padded, gradients, accumulate, reduction_rows)


@triton.jit
def _expert_pointer(pointers, expert):
    selected = pointers[0]
    for index in tl.static_range(1, len(pointers)):
        selected = tl.where(expert == index, pointers[index], selected)
    return selected


@triton.jit
def _quantize_weights(sources, outputs, transposes, scales, transpose_scales,
                      N: tl.constexpr, K: tl.constexpr, BATCHED: tl.constexpr = False,
                      BN: tl.constexpr = 128, BK: tl.constexpr = 128,
                      WRITE_TRANSPOSE: tl.constexpr = True):
    expert = tl.program_id(2)
    source = _expert_pointer(sources, expert)
    if BATCHED:
        q = outputs + expert.to(tl.int64) * N * K
        qt = transposes + expert.to(tl.int64) * N * K
        stride: tl.constexpr = triton.cdiv((N // 128) * (K // 128), 64) * 64
        s = scales + expert.to(tl.int64) * stride
        st = transpose_scales + expert.to(tl.int64) * stride
    else:
        q = _expert_pointer(outputs, expert)
        qt = _expert_pointer(transposes, expert)
        s = _expert_pointer(scales, expert)
        st = _expert_pointer(transpose_scales, expert)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    valid = (n[:, None] < N) & (k[None, :] < K)
    value = tl.load(source + n[:, None].to(tl.int64) * K + k[None, :], valid, 0)
    # Sharing a CTA does not merge the independent 128x128 calibration panels.
    panels = value.reshape(BN // 128, 128, BK // 128, 128)
    if value.dtype == tl.bfloat16:
        # Positive BF16 bit patterns have the same ordering as their FP32 values.
        magnitude = panels.to(tl.uint16, bitcast=True) & 32767
        maximum = tl.max(tl.max(magnitude, 3), 1).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    else:
        maximum = tl.max(tl.max(tl.abs(panels.to(tl.float32)), 3), 1)
    scale = tl.maximum(maximum, 1.0e-4) / 448.0
    quantized = (panels.to(tl.float32) / scale[:, None, :, None]).reshape(BN, BK).to(tl.float8e4nv)
    tl.store(q + n[:, None].to(tl.int64) * K + k[None, :], quantized, valid)
    if WRITE_TRANSPOSE:
        tl.store(qt + k[None, :].to(tl.int64) * N + n[:, None], quantized, valid)
    ns = tl.program_id(0) * (BN // 128) + tl.arange(0, BN // 128)
    ks = tl.program_id(1) * (BK // 128) + tl.arange(0, BK // 128)
    sf_valid = (ns[:, None] < N // 128) & (ks[None, :] < K // 128)
    tl.store(s + ns[:, None] * (K // 128) + ks[None, :], scale, sf_valid)
    tl.store(st + ks[None, :] * (N // 128) + ns[:, None], scale, sf_valid)


def _native_weight_layout(weights):
    n, k = weights[0].shape
    return (len(weights) <= 128 and n * k < 2**31 and n // 128 <= 65535
            and all(w.data_ptr() % 16 == 0 for w in weights))


def _compact_layout(h, i, experts, tokens=0):
    # Keep one copy when a short reduction cannot amortize a separate
    # backward transpose. Both load directions retain the original scales.
    return h >= 4096 and i % 256 == 0 and 48 <= experts <= 64 and tokens <= 1024


def _weights(weights, *, cache_transposes=True, aligned=False, pack=0):
    if aligned or _native_weight_layout(weights):
        # Internal prevalidated calls consume whole expert batches. Keep the
        # public prepared-weight handle in its original per-expert layout.
        q, s, qt, st = tex._mega_moe_fp8_weight_layouts(
            weights, cache_transposes and not pack, pack, aligned
        )
        transposes = tuple(qt) if cache_transposes and not pack else (None,) * len(q)
        return tuple(q), tuple(s), transposes, tuple(st)
    # Triton also reads raw pointers, including for unaligned weight views.
    weights = tuple(w.resolve_neg() for w in weights)
    n, k = weights[0].shape
    bn, bk = ((256, 128) if n < k else (128, 256)) if k >= 1024 else (128, 128)
    grid = (triton.cdiv(n, bn), triton.cdiv(k, bk), len(weights))
    warps = 16 if bn * bk > 128 * 128 else 8
    if n * k <= 8 * 1024 * 1024 or n * k * len(weights) <= 1024 * 1024 * 1024:
        # Batch allocations without requiring a contiguous buffer above 1 GiB.
        parts = []
        for part, (shape, dtype) in enumerate((((n, k), torch.float8_e4m3fn),
                             ((n // 128, k // 128), torch.float32),
                             ((k, n), torch.float8_e4m3fn),
                             ((k // 128, n // 128), torch.float32))):
            if part == 2 and not cache_transposes:
                parts.append((None,) * len(weights))
                continue
            if dtype == torch.float32:
                # Preserve each expert's 256-byte scale-pointer alignment.
                stride = (shape[0] * shape[1] + 63) // 64 * 64
                storage = torch.empty((len(weights), stride), device=weights[0].device, dtype=dtype)
                storage = storage.as_strided((len(weights), *shape), (stride, shape[1], 1))
            else:
                storage = torch.empty((len(weights), *shape), device=weights[0].device, dtype=dtype)
            parts.append(tuple(storage.unbind()))
        result = tuple(parts)
        _quantize_weights[grid](
            tuple(weights), result[0][0], result[2][0] if cache_transposes else result[0][0],
            result[1][0], result[3][0], n, k, BATCHED=True, BN=bn, BK=bk,
            WRITE_TRANSPOSE=cache_transposes, num_warps=warps
        )
        return result
    result = ([], [], [], [])
    for weight in weights:
        n, k = weight.shape
        q = torch.empty((n, k), device=weight.device, dtype=torch.float8_e4m3fn)
        qt = (torch.empty((k, n), device=weight.device, dtype=torch.float8_e4m3fn)
              if cache_transposes else None)
        s = torch.empty((n // 128, k // 128), device=weight.device, dtype=torch.float32)
        st = torch.empty((k // 128, n // 128), device=weight.device, dtype=torch.float32)
        for output, value in zip(result, (q, s, qt, st)):
            output.append(value)
    result = tuple(tuple(part) for part in result)
    n, k = weights[0].shape
    _quantize_weights[grid](
        tuple(weights), result[0], result[2] if cache_transposes else result[0],
        result[1], result[3], n, k, BN=bn, BK=bk,
        WRITE_TRANSPOSE=cache_transposes, num_warps=warps
    )
    return result


@triton.jit
def _transpose_weight_bytes(sources, outputs, N: tl.constexpr, K: tl.constexpr,
                            BATCHED: tl.constexpr):
    expert = tl.program_id(2)
    source = _expert_pointer(sources, expert).to(tl.pointer_type(tl.uint8))
    output = outputs + expert.to(tl.int64) * N * K if BATCHED else _expert_pointer(outputs, expert)
    output = output.to(tl.pointer_type(tl.uint8))
    n = tl.program_id(0) * 128 + tl.arange(0, 128)
    k = tl.program_id(1) * 128 + tl.arange(0, 128)
    valid = (n[:, None] < N) & (k[None, :] < K)
    value = tl.load(source + n[:, None].to(tl.int64) * K + k[None, :], valid, 0)
    tl.store(output + k[None, :].to(tl.int64) * N + n[:, None], value, valid)


def _backward_layout(data, packed, forward_layout):
    if packed:
        return tuple(w.view(w.size(1), w.size(0)) for w in data)
    return _transposed_weights(data) if forward_layout else data


def _transposed_weights(weights):
    """Transpose already quantized bytes; keep calibration and values unchanged."""
    n, k = weights[0].shape
    if _native_weight_layout(weights):
        return tuple(tex._mega_moe_fp8_weight_layouts(weights, True)[2])
    batched = n * k * len(weights) <= 1024 * 1024 * 1024
    if batched:
        storage = torch.empty((len(weights), k, n), device=weights[0].device, dtype=weights[0].dtype)
        outputs = tuple(storage.unbind())
    else:
        outputs = tuple(torch.empty((k, n), device=w.device, dtype=w.dtype) for w in weights)
    _transpose_weight_bytes[(triton.cdiv(n, 128), triton.cdiv(k, 128), len(weights))](
        tuple(weights), outputs[0] if batched else outputs, n, k, BATCHED=batched, num_warps=4,
    )
    return outputs


class _PreparedWeights:
    """Explicit, version-checked FP8 weights shared by unchanged-weight forwards."""

    def __init__(self, fc1, fc2, *, cache_transposes=True):
        from torch._subclasses.fake_tensor import is_fake

        if not isinstance(cache_transposes, bool):
            raise ValueError("cache_transposes must be a bool")
        fc1, fc2 = tuple(fc1), tuple(fc2)
        if not fc1 or len(fc1) != len(fc2):
            raise ValueError("Expected one FC1/FC2 weight pair per local expert")
        if torch.compiler.is_compiling() or any(is_fake(w) for w in (*fc1, *fc2)):
            raise NotImplementedError("FP8 weight preparation requires eager tensors")
        if fc2[0].ndim != 2:
            raise ValueError("FC2 weight must have shape [H,I]")
        h, i = fc2[0].shape
        device = fc2[0].device
        if h <= 0 or h % 512 or i < 512 or i % 128:
            raise ValueError("FP8 weights require H divisible by 512 and I divisible by 128, I >= 512")
        for w1, w2 in zip(fc1, fc2):
            if w1.shape != (2 * i, h) or w2.shape != (h, i):
                raise ValueError("FC1 and FC2 weights must have shapes [2I,H] and [H,I]")
            for w in (w1, w2):
                if not w.is_cuda or w.dtype != torch.bfloat16 or w.device != device or not w.is_contiguous():
                    raise ValueError("FP8 weight preparation requires contiguous BF16 PPU parameters on one device")
                if w.is_inference():
                    raise ValueError("FP8 weight preparation requires parameters with version counters")
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            if torch.cuda.is_current_stream_capturing():
                raise NotImplementedError("FP8 weight preparation does not support graph capture")
            packed = (not cache_transposes and _compact_layout(h, i, len(fc1))
                      and _native_weight_layout(fc1) and _native_weight_layout(fc2))
            self._prepare(fc1, fc2, cache_transposes, packed)

    @classmethod
    def from_checkpoint(cls, fc1, fc2):
        """Weights have passed native validation on the active EP8 stream."""
        prepared = cls.__new__(cls)
        prepared._prepare(fc1, fc2, True, False, aligned=True)
        return prepared

    def _prepare(self, fc1, fc2, cache_transposes, packed, *, aligned=False):
        self.stream = torch.cuda.current_stream(fc1[0].device)
        self.packed = packed
        self.sources = (*fc1, *fc2)
        self.versions = tuple(w._version for w in self.sources)
        for weight in self.sources:
            weight.record_stream(self.stream)
        self.fc1 = _weights(fc1, cache_transposes=cache_transposes, pack=1 if packed else 0,
                            aligned=aligned)
        self.fc2 = _weights(fc2, cache_transposes=cache_transposes, pack=2 if packed else 0,
                            aligned=aligned)
        self.ready = self.stream.record_event()

    def matches(self, fc1, fc2):
        """Check parameter identity, exact views and update versions."""
        weights = (*fc1, *fc2)
        def same_view(weight, source):
            # Autograd bridges may wrap a parameter without moving its storage.
            # Require the same versioned root and exact view, rather than merely
            # accepting an address that an unrelated allocation could reuse.
            root = source._base if source._base is not None else source
            return (weight._base is root and weight.shape == source.shape
                    and weight.stride() == source.stride()
                    and weight.storage_offset() == source.storage_offset()
                    and weight.is_neg() == source.is_neg()
                    and weight.dtype == source.dtype and weight.device == source.device)
        return len(weights) == len(self.sources) and all(
            (w is source or same_view(w, source)) and not w.is_inference() and w._version == version
            for w, source, version in zip(weights, self.sources, self.versions)
        )

    def operands(self):
        """Wait for prepared layouts and preserve their cross-stream lifetime."""
        stream = torch.cuda.current_stream(self.sources[0].device)
        if stream != self.stream:
            stream.wait_event(self.ready)
            for family in (self.fc1, self.fc2):
                for part in family:
                    for tensor in part:
                        if tensor is not None:
                            tensor.record_stream(stream)
        return self.fc1, self.fc2


def _wgrad_stream(state, device):
    if not hasattr(state, "fp8_wgrad_stream"):
        state.fp8_wgrad_stream = torch.cuda.Stream(device=device)
    return state.fp8_wgrad_stream


def _row_storage(rows, width, like):
    return (
        torch.empty((rows, width), device=like.device, dtype=torch.float8_e4m3fn),
        torch.empty((width // 128, rows), device=like.device, dtype=torch.float32),
    )


@triton.jit
def _activation_grad(
    dh, z, prob, q, s, dp, I: tl.constexpr, R, B: tl.constexpr, RB: tl.constexpr,
    SITU: tl.constexpr = False, BETA: tl.constexpr = 4.0,
    LINEAR_BETA: tl.constexpr = 25.0,
):
    row = tl.program_id(0) * RB + tl.arange(0, RB)
    block = tl.arange(0, B // 128)
    lane = tl.arange(0, 128)
    j = block[None, :, None] * 128 + lane[None, None, :]
    base = row[:, None, None].to(tl.int64) * I
    mask = (row[:, None, None] < R) & (j < I)
    gate = tl.load(z + 2 * base + j, mask, 0.0).to(tl.float32)
    up = tl.load(z + 2 * base + I + j, mask, 0.0).to(tl.float32)
    grad = tl.load(dh + base + j, mask, 0.0).to(tl.float32)
    scaled = grad * tl.load(prob + row, row < R, 0.0)[:, None, None]
    value, gate_grad, up_grad = _gated(gate, up, SITU, BETA, LINEAR_BETA)
    if SITU:
        dg = (scaled * gate_grad).to(tl.bfloat16).to(tl.float32)
        du = (scaled * up_grad).to(tl.bfloat16).to(tl.float32)
    else:
        sigmoid = tl.sigmoid(gate)
        dg = (scaled * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))).to(tl.bfloat16).to(tl.float32)
        du = (scaled * (gate * sigmoid)).to(tl.bfloat16).to(tl.float32)
    sg = tl.maximum(tl.max(tl.abs(dg), 2), 1.0e-4) / 448.0
    su = tl.maximum(tl.max(tl.abs(du), 2), 1.0e-4) / 448.0
    tl.store(q + 2 * base + j, (dg / sg[:, :, None]).to(tl.float8e4nv), mask)
    tl.store(q + 2 * base + I + j, (du / su[:, :, None]).to(tl.float8e4nv), mask)
    sf_offset = block[None, :].to(tl.int64) * R + row[:, None]
    sf_mask = (row[:, None] < R) & (block[None, :] < I // 128)
    tl.store(s + sf_offset, sg, sf_mask)
    tl.store(s + sf_offset + (I // 128) * R, su, sf_mask)
    product = grad * value
    tl.store(dp + row, tl.sum(tl.sum(product, 2), 1), row < R)


@triton.jit
def _activation_dual(
    z, prob, q, s, col, cs, offsets, experts, I: tl.constexpr, R,
    SITU: tl.constexpr = False, BETA: tl.constexpr = 4.0,
    LINEAR_BETA: tl.constexpr = 25.0,
):
    tile, feature_tile = tl.program_id(0), tl.program_id(1)
    row = tile * 128 + tl.arange(0, 128)
    j = feature_tile * 128 + tl.arange(0, 128)
    base = row[:, None].to(tl.int64) * I
    gate = tl.load(z + 2 * base + j[None, :]).to(tl.float32)
    up = tl.load(z + 2 * base + I + j[None, :]).to(tl.float32)
    value, _, _ = _gated(gate, up, SITU, BETA, LINEAR_BETA)
    weighted = (value * tl.load(prob + row)[:, None]).to(tl.bfloat16).to(tl.float32)
    row_max = tl.max(tl.abs(weighted), 1)
    row_scale = tl.maximum(row_max, 1.0e-4) / 448.0
    col_scale = tl.maximum(tl.max(row_max, 0), 1.0e-4) / 448.0
    tl.store(q + base + j[None, :], (weighted / row_scale[:, None]).to(tl.float8e4nv))
    tl.store(s + feature_tile.to(tl.int64) * R + row, row_scale)
    expert = tl.load(experts + tile)
    begin = tl.load(offsets + expert)
    count = tl.load(offsets + expert + 1) - begin
    destination = begin.to(tl.int64) * I + j[None, :].to(tl.int64) * count + row[:, None] - begin
    tl.store(col + destination, (weighted / col_scale).to(tl.float8e4nv))
    tl.store(
        cs + begin // 128 * (I // 128) + feature_tile * (count // 128) + tile - begin // 128,
        col_scale,
    )


def _stage(state, group, source, plan, staged):
    from ._mega_moe_train_route import stage_source

    peers = state.buffers(group, ((1 + plan.topk) * plan.cap, source.size(1)), source)
    # A replayed FP8 route never drops tokens or clears output slots. As
    # in restore(), only this rank's retired source region is overwritten.
    if not plan.replayed:
        state.handle.barrier(channel=0)
    slots = stage_source(
        peers[group.rank()], source, plan.cap, plan.topk, plan.dropped, fp8=True, staged=staged,
    )
    state.handle.barrier(channel=1)
    return peers, slots


class _SharedMLP:
    """Source-local BF16 work paired with, or scheduled alongside, routed projections."""

    def __init__(self, inputs, activation, independent=False):
        self.independent = independent
        self.x, self.w1, self.w2, self.gate, self.overlap = inputs
        self.activation = activation

    def projection(self, source, weight, transpose=True):
        """Prepare aligned source-local tiles for a paired routed projection."""
        rows = source.size(0)
        if rows % 256:
            source = torch.nn.functional.pad(source, (0, 0, 0, (-rows) % 256))
        source, weight = source.contiguous(), weight.contiguous()
        # A contiguous storage view can still begin between AIU vector boundaries.
        if source.data_ptr() % 16:
            source = source.clone()
        if weight.data_ptr() % 16:
            weight = weight.clone()
        n = weight.size(0 if transpose else 1)
        output = source.new_empty((source.size(0), n))
        return {"shared_input": source, "shared_weight": weight,
                "shared_output": output, "shared_transpose": transpose}, output[:rows]

    def activate(self, z):
        """Save the shared projection and compute its gated activation."""
        from ._mega_moe_train import _GatedActivation

        self.z = z
        self.y = _GatedActivation.apply(z, self.activation)

    def finish_forward(self, output, residual):
        """Save shared output and optional gate for residual combination."""
        self.output = output
        self.logits = torch.nn.functional.linear(self.x, self.gate) if self.gate is not None else None
        if residual is not None:
            residual[:] = [output, None, self.logits]

    def separate_output(self):
        """Return the optional sigmoid-gated shared result."""
        if self.logits is None:
            return self.output
        return self.output * torch.sigmoid(self.logits)

    def saved_tensors(self):
        """Expose shared tensors whose lifetime spans backward."""
        return self.x, self.w1, self.w2, self.gate, self.z, self.y, self.output, self.logits

    @classmethod
    def restore(cls, tensors, activation, overlap, independent=False):
        """Reconstruct shared backward state from saved tensors."""
        # Unpack hooks may restore the same values with arbitrary strides.
        # Shared kernels index the restored inputs and gradients as flat rows.
        x, w1, w2, gate, z, y, output, logits = (
            t.resolve_neg().contiguous() if t is not None else None for t in tensors
        )
        result = cls((x, w1, w2, gate, overlap), activation, independent)
        result.z, result.y, result.output, result.logits = z, y, output, logits
        return result

    def start_backward(self, dy):
        """Prepare shared output gradients and select the overlap stream."""
        from ._mega_moe_train import _shared_gate_grad
        from .mega_moe import _shared_expert_stream

        self.main = torch.cuda.current_stream(dy.device)
        self.stream = _shared_expert_stream(dy.device) if self.overlap else self.main
        self.ds, self.dg = dy, None
        if self.gate is not None:
            self.ds, self.dg = torch.empty_like(self.output), torch.empty_like(self.logits)
            if self.x.size(0):
                _shared_gate_grad[(self.x.size(0),)](
                    dy, self.output, self.logits, self.ds, self.dg, self.x.size(1),
                    triton.next_power_of_2(self.x.size(1)),
                    num_warps=8 if self.independent and self.x.size(1) >= 4096 else 4,
                )

    def __enter__(self):
        try:
            if self.independent:
                self.stream.wait_stream(self.main)
                for tensor in (*self.saved_tensors(), self.ds, self.dg):
                    if tensor is not None:
                        tensor.record_stream(self.stream)
            else:
                self.dw2 = self.weight_gradient(self.ds, self.y)
        except Exception:
            self.main.wait_stream(self.stream)
            raise
        return self

    def __exit__(self, *_):
        # Join outstanding parameter reads even when a routed launch fails.
        self.main.wait_stream(self.stream)

    def weight_gradient(self, gradient, source):
        """Schedule shared DW with its input lifetime and stream dependencies."""
        self.stream.wait_stream(self.main)
        for tensor in (gradient, source):
            tensor.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            return torch.mm(gradient.T, source)

    def activation_backward(self, dh):
        """Differentiate the shared activation and prepare its first DW."""
        from ._mega_moe_train import _activation_grad

        rows, width = self.y.shape
        self.dz = torch.empty_like(self.z)
        if rows:
            _activation_grad[(rows,)](
                dh, self.z, None, None, self.dz, None, width,
                triton.next_power_of_2(width), WEIGHTED=False,
                SITU=self.activation[0], BETA=self.activation[1],
                LINEAR_BETA=self.activation[2],
                num_warps=8 if self.activation[0] and width >= 4096 else 4,
            )
        if not self.independent:
            self.dw1 = self.weight_gradient(self.dz, self.x)

    def launch_backward(self):
        """Overlap shared dH, dX and the first DW with routed dispatch and GEMMs."""
        with torch.cuda.stream(self.stream):
            self.activation_backward(torch.mm(self.ds, self.w2))
            self.dx = torch.mm(self.dz, self.w1)
            self.dw1 = torch.mm(self.dz.T, self.x)

    def gradients(self, dx, *, merged=False):
        """Join shared gradients and add the optional gate contribution to dX."""
        from ._mega_moe_train import _shared_gate_dgrad

        if self.independent:
            self.dw2 = torch.mm(self.ds.T, self.y)
            if not merged:
                dx = self.dx
                dx.record_stream(self.main)
        self.dw1.record_stream(self.main)
        self.dw2.record_stream(self.main)
        dgate = None
        if self.gate is not None:
            dgate = torch.mm(self.dg.T, self.x)
            if self.independent:
                dgate.record_stream(self.main)
            if not merged:
                dx_gate = torch.empty_like(self.x)
                if dx_gate.numel():
                    _shared_gate_dgrad[(triton.cdiv(dx_gate.numel(), 4096),)](
                        self.dg, self.gate, dx_gate, dx_gate.numel(), self.x.size(1),
                        self.dg.stride(0), self.gate.stride(1), 4096, num_warps=4,
                    )
                dx.add_(dx_gate)
        return dx, self.dw1, self.dw2, dgate, None


@triton.jit
def _projection_tasks(offsets, lengths, tasks, E: tl.constexpr, NE: tl.constexpr):
    # Keep dispatch and DW on their original 128-row boundaries. For GEMM,
    # project three panels as two 192-row tiles. Two final panels also fit
    # one wide tile if the last 64 rows are exclusively padding.
    expert = tl.program_id(0)
    ids = tl.arange(0, NE)
    begin = tl.load(offsets + ids, ids < E, 0)
    end = tl.load(offsets + ids + 1, ids < E, 0)
    panels = (end - begin) // 128
    triples = panels // 3
    wide = 2 * triples
    tails = panels % 3
    if lengths is not None:
        live = tl.load(lengths + ids, ids < E, 0)
        merge = ((tails == 2) & (live + 64 == end - begin)).to(tl.int32)
        wide += merge
        tails -= 2 * merge

    # List wide tiles first, in source order, for split dispatch.
    first = tl.sum(tl.where(ids == expert, begin, 0), 0)
    count = tl.sum(tl.where(ids == expert, wide, 0), 0)
    size = count + tl.sum(tl.where(ids == expert, tails, 0), 0)
    total = tl.sum(wide, 0)
    prefix = tl.sum(tl.where(ids < expert, wide, 0), 0)
    suffix = total + tl.sum(tl.where(ids < expert, tails, 0), 0)
    if expert == 0:
        tl.store(tasks, total)
        tl.store(tasks + 1, total + tl.sum(tails, 0))
    for start in range(0, size, 32):
        idx = start + tl.arange(0, 32)
        slot = tl.where(idx < count, prefix + idx, suffix + idx - count)
        row = first + idx * 128 + tl.minimum(idx, count) * 64
        # Only the final tile of an odd wide count skips 64 padded rows.
        tag = tl.where(((count & 1) != 0) & (idx == count - 1), -expert - 1, expert)
        tl.store(tasks + 2 + 2 * slot, row, idx < size)
        tl.store(tasks + 3 + 2 * slot, tag, idx < size)


def _projection_plan(tiles, offsets, lengths=None):
    tasks = tiles.new_empty((tiles.numel() + 1, 2))
    experts = offsets.numel() - 1
    _projection_tasks[(experts,)](
        offsets, lengths, tasks, experts, triton.next_power_of_2(experts), num_warps=1
    )
    return tasks


def _restore_operand(tensor):
    """Restore the raw layout expected by FP8 kernels after saved-tensor hooks."""
    if tensor is None:
        return None
    if tensor.is_neg() and tensor.dtype == torch.float8_e4m3fn:
        # FP8 negation is not available on all backends. Flip the E4M3 sign bit.
        raw = torch._neg_view(tensor).view(torch.uint8)
        return (raw ^ 0x80).contiguous().view(tensor.dtype)
    if tensor.ndim == 3 and tensor.dtype == torch.float32:
        # Batched weight scales have a 256-byte boundary per expert. A plain
        # contiguous copy drops the padding when the block count is not a multiple of 64.
        _, m, n = tensor.shape
        stride = ((m * n + 63) // 64 * 64, n, 1)
        if tensor.stride() != stride or tensor.is_neg() or tensor.data_ptr() % 256:
            return tensor.new_empty_strided(tensor.shape, stride).copy_(tensor)
        return tensor
    tensor = tensor.resolve_neg().contiguous()
    # A contiguous slice may still start at a misaligned storage offset.
    return tensor.clone() if tensor.data_ptr() % 16 else tensor


class _Train(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, probs, plan, route, tiles, offsets, prob, staged, reduction_rows, links,
                activation, residual, weight_grad_buffers,
                shared_x, shared_w1, shared_w2, shared_gate, shared_overlap, shared_separate,
                fp8_weights, *weights):
        """Save owner-local routed activations and optional paired shared state."""
        from ._mega_moe_peer import _workspace

        group, e = plan.group, len(weights) // 2
        state = _workspace(group)
        rows, width = route.numel(), weights[e].size(1)
        # Explicit prepared operands can be reused until the parameters change.
        if fp8_weights is not None:
            w1, w2, ctx.packed = fp8_weights
        else:
            ctx.packed = (group.size() == 8 and _compact_layout(x.size(1), width, e, plan.cap)
                          and _native_weight_layout(weights[:e]) and _native_weight_layout(weights[e:]))
            # Only the gradient-enabled pass reads the transposed weight bytes.
            w1 = _weights(weights[:e], cache_transposes=plan.needs_backward,
                          pack=1 if ctx.packed else 0)
            w2 = _weights(weights[e:], cache_transposes=plan.needs_backward,
                          pack=2 if ctx.packed else 0)
        deferred_fc2 = w2 is None
        if deferred_fc2:
            # The validated replay has already queued FC1 weights and staged X.
            # Reuse the DW packing stream, which is idle during this forward.
            main = torch.cuda.current_stream(x.device)
            worker = _wgrad_stream(state, x.device)
            worker.wait_stream(main)
            with torch.cuda.stream(worker):
                for weight in weights[e:]:
                    weight.record_stream(worker)
                w2 = _weights(weights[e:], aligned=True)
        from ._mega_moe_train_route import _ep8_shape, _ep32_shape

        ctx.native_activation = not activation[0] or activation == (True, 4.0, 25.0)
        narrow = (shared_x is None and group.size() == 8 and ctx.native_activation
                  and _ep8_shape(x.size(1), width, e, plan.topk))
        latent = (shared_x is None and ctx.native_activation and x.size(1) == 3584
                  and width == 3072 and plan.topk == 16 and group.size() == 16)
        saved_panels = ((narrow or latent) and plan.needs_backward
                        and hasattr(tex, "_mega_moe_fp8_saved_panels"))
        if saved_panels:
            qx, sx, qy_col, sy_col = tex._mega_moe_fp8_saved_panels(x, rows, width)
        elif (narrow or latent) and not plan.needs_backward:
            qx, sx = tex._mega_moe_fp8_row_storage(x, rows, x.size(1))
        else:
            qx, sx = _row_storage(rows, x.size(1), x)
        shared = None if shared_x is None else _SharedMLP(
            (shared_x, shared_w1, shared_w2, shared_gate, shared_overlap), activation
        )
        ctx.independent = shared is not None and residual is not None
        # Only a single autograd input may receive the combined derivative.
        ctx.merge_dx = ctx.independent and shared_x is x
        branch = shared
        if ctx.independent:
            shared.output, _, shared.logits, shared.z, shared.y = residual
            residual = residual[:3]
            shared = None
        elif shared and not shared_separate:
            residual = [None, None, None]
        with state.lock:
            peers, slots = staged
            # Two 192-row tiles load weights fewer times than three 128-row
            # panels. Keep the dispatch and DW layouts at 128 rows.
            hidden = x.size(1)
            mixed_latent = (
                (hidden, width, plan.topk) == (3584, 3072, 16)
                and plan.cap >= 2048 and rows >= 384 * e
            )
            geometry = (hidden, width, e, plan.topk)
            # Use wider FC1 and dX tiles when weight reuse offsets the
            # larger tail. FC2 keeps 128-row tiles for short reductions.
            ep8 = group.size() == 8 and 2048 <= plan.cap <= 16384
            i512 = ep8 and geometry == (2048, 512, 32, 8) and plan.cap <= 8192
            mixed_ep8 = ep8 and geometry in (
                (2048, 768, 16, 8), (2560, 640, 64, 10), (3072, 1024, 32, 8),
                (4096, 1024, 64, 10), (8192, 2048, 64, 10),
            )
            ep32 = group.size() == 32 and 2048 <= plan.cap <= 16384 and _ep32_shape(*geometry)
            projection = None
            if shared is None and not ctx.packed and (mixed_latent or mixed_ep8 or i512 or ep32):
                lengths = reduction_rows if ep32 or (mixed_ep8 and width >= 1024) else None
                projection = _projection_plan(tiles, offsets, lengths)
            # Wide EP32 projections reuse the mixed plan for FC2 and dX only.
            uniform_fc1 = (i512 and plan.cap > 2560) or (ep32 and hidden == 8192)
            fc1_tiles = tiles if projection is None or uniform_fc1 else projection
            args = (route, fc1_tiles, peers, group.rank(), plan.cap)
            shared_args, shared_z = shared.projection(shared.x, shared.w1) if shared else ({}, None)
            z = tex._mega_moe_fp8_train_linear(
                qx, sx, w1[0], w1[1], *args, source=x, topk=plan.topk,
                staged=shared is None, links=links, packed=ctx.packed, **shared_args
            )
            if shared:
                shared.activate(shared_z)
            if narrow or latent:
                qy, sy = tex._mega_moe_fp8_row_storage(x, rows, width)
            else:
                qy, sy = _row_storage(rows, width, x)
            # During a checkpoint's first pass no backward will consume DW2 panels.
            row_only = ctx.native_activation and not plan.needs_backward
            if not saved_panels:
                qy_col = qy.new_empty(0) if row_only else torch.empty_like(qy)
                sy_col = sy.new_empty(0) if row_only else torch.empty(
                    (rows // 128 * (width // 128),), device=x.device, dtype=torch.float32
                )
            if rows and ctx.native_activation:
                tex._mega_moe_fp8_activation(z, prob, qy, sy, qy_col, sy_col, offsets, tiles, activation[0])
            elif rows:
                _activation_dual[(rows // 128, width // 128)](
                    z, prob, qy, sy, qy_col, sy_col, offsets, tiles, width, rows,
                    num_warps=32,
                    SITU=activation[0], BETA=activation[1], LINEAR_BETA=activation[2]
                )
            if deferred_fc2:
                main.wait_stream(worker)
                for part in w2:
                    for tensor in part:
                        tensor.record_stream(main)
            # Short-K FC2 benefits from the extra parallelism of 128-row tiles.
            if projection is not None:
                args = (route, tiles if width <= 1024 else projection, peers, group.rank(), plan.cap)
                if width == 640:
                    projection = None
            # For narrow FC2 the X transpose otherwise outlasts dX. Pack it
            # alongside FC2 and retain the DW layout instead of the row layout.
            ctx.x_panel = (
                ep8 and geometry == (2048, 512, 32, 8) and plan.cap >= 4096
                and plan.needs_backward and shared is None
                and weight_grad_buffers is not None and weight_grad_buffers[2]
                and 8192 <= rows <= 65535 * 128
            )
            if ctx.x_panel:
                main = torch.cuda.current_stream(x.device)
                worker = _wgrad_stream(state, x.device)
                worker.wait_stream(main)
            shared_args, shared_output = shared.projection(shared.y, shared.w2) if shared else ({}, None)
            tex._mega_moe_fp8_train_linear(
                qy, sy, w2[0], w2[1], *args, scatter=True, topk=plan.topk, packed=ctx.packed, **shared_args
            )
            if ctx.x_panel:
                for tensor in (qx, sx, tiles, offsets, reduction_rows):
                    tensor.record_stream(worker)
                with torch.cuda.stream(worker):
                    qx, sx = tex._mega_moe_fp8_wgrad_panels(
                        (qx,), (sx,), tiles, offsets, reduction_rows
                    )
                qx.record_stream(main)
                sx.record_stream(main)
            if shared:
                shared.finish_forward(shared_output, residual)
            state.handle.barrier(channel=2)
            output = _combine_output(slots, residual)
            if ctx.x_panel:
                main.wait_stream(worker)
        if shared_separate:
            output = (output, shared.separate_output())
        if not plan.needs_backward:
            return output
        # Retain just the bytes required for dH/dX and the transposed scales.
        # A one-orientation handle may still need a transpose at backward time.
        # FC1 and FC2 can fall on opposite sides of the 1 GiB allocation limit.
        ctx.weight_parts = len(w1[0]), len(w2[0])
        ctx.forward_layout = w1[2][0] is None
        layout = 0 if ctx.forward_layout else 2
        saved_weights = (*w1[layout], *w1[3], *w2[layout], *w2[3])
        ctx.save_for_backward(
            qx, sx, z, qy_col, sy_col, prob, route, tiles, offsets, reduction_rows, links, projection,
            *saved_weights, *weights,
            *(branch.saved_tensors() if branch else ()),
        )
        ctx.plan, ctx.experts = plan, e
        ctx.latent_workspace = latent
        ctx.activation = activation
        ctx.shared, ctx.shared_overlap = branch is not None, shared_overlap
        ctx.shared_separate = shared_separate
        ctx.round_bf16 = weight_grad_buffers is not None and len(weight_grad_buffers) == 4
        ctx.weight_grad_buffers = weight_grad_buffers[:3] if ctx.round_bf16 else weight_grad_buffers
        # The route collective checks the external gradient mode across ranks.
        # A direct overwrite has the same workspace lifetime with or without
        # BF16 rounding. Neither per-rank token counts nor target dtype decide
        # whether the group shares the dX barrier.
        ctx.direct_dw = narrow and weight_grad_buffers is not None and not weight_grad_buffers[2]
        return output

    @staticmethod
    def backward(ctx, dy, shared_dy=None):
        """Return routed and shared gradients with their stream dependencies."""
        shared = None
        tensors = ctx.saved_tensors
        if ctx.shared:
            shared = _SharedMLP.restore(
                tensors[-8:], ctx.activation, ctx.shared_overlap, ctx.independent
            )
            tensors = tensors[:-8]
        with torch.autocast("cuda", enabled=False):
            if shared:
                grad = shared_dy if ctx.shared_separate else dy
                shared.start_backward(grad.resolve_neg().contiguous())
            with shared if shared else nullcontext():
                return _Train._backward(ctx, dy, shared, tensors)

    @staticmethod
    def _backward(ctx, dy, shared, tensors):
        from ._mega_moe_peer import _workspace
        from ._mega_moe_train_route import _ep32_shape, _push_grad, _scratch, return_grad
        from ._mega_moe_train import _weight_grad_targets

        dy = dy.resolve_neg().contiguous()
        side = shared if ctx.independent else None
        if side:
            shared = None
        plan, e = ctx.plan, ctx.experts
        # Original BF16 weights only supply shapes and devices for DW allocation.
        original = tensors[-2 * e:]
        qx, sx, z, qy, sy, prob, route, tiles, offsets, reduction_rows, links, projection, *saved = (
            _restore_operand(t) for t in tensors[:-2 * e]
        )
        first, second = ctx.weight_parts
        base = 2 * first
        w1, st1 = saved[:first], saved[first:base]
        w2, st2 = saved[base : base + second], saved[base + second : base + 2 * second]
        group, state = plan.group, _workspace(plan.group)
        rows, width = qy.shape
        # All 128-row panels on these staged paths contain live rows.
        # Allocate per call. The tensors can outlive a concurrent dX return.
        dense_panels = ctx.direct_dw or ctx.round_bf16 or ctx.latent_workspace
        if dense_panels:
            qdy, sdy = tex._mega_moe_fp8_row_storage(dy, rows, qx.size(1))
        else:
            qdy, sdy = _row_storage(rows, qx.size(1), dy)
        # The paired kernel still consumes raw BF16 sources and produces DW1 tiles.
        fuse_grad = (
            shared is not None and not ctx.activation[0]
            and (qx.size(1), width, e, plan.topk, group.size()) == (2560, 640, 64, 10, 8)
            and 2048 <= plan.cap <= 8192
        )
        # Native packing reads the physical stride and the live reduction length
        # independently. The grid has one y block per 128 owner rows.
        pack_dw = (not fuse_grad and rows <= 65535 * 128 and qx.size(1) <= 32768
                   and 2 * width <= 32768)
        if fuse_grad:
            # The fused dH kernel produces these three outputs after staging dY.
            qdz = sdz = dp = None
        else:
            if dense_panels:
                qdz, sdz = tex._mega_moe_fp8_row_storage(dy, rows, z.size(1))
            else:
                qdz, sdz = _row_storage(rows, z.size(1), dy)
            dp = torch.empty_like(prob)

        # The owner counts may differ between ranks. Select the return
        # protocol from the group-wide geometry and accumulation policy.
        network_return = (
            group.size() == 32 and _ep32_shape(qx.size(1), width, e, plan.topk)
            and ctx.independent and ctx.weight_grad_buffers is not None and ctx.weight_grad_buffers[2]
        )

        def pack_wgrad_panels(inputs, scales):
            dense = dense_panels and shared is None
            staged_x = (
                pipeline and len(inputs) == 3
                and (network_return or (dense and qx.size(1) == 2048 and rows <= 131072))
            )
            return tex._mega_moe_fp8_wgrad_panels(
                inputs, scales, tiles, offsets, reduction_rows, staged_x=staged_x, dense=dense
            )

        main = torch.cuda.current_stream(dy.device)
        # Pack the two DW inputs concurrently with the routed dX scatter.
        # Narrow projections need more packing capacity per unit of dX work.
        pipeline = pack_dw and rows >= 8192
        pack_x_early = (
            pipeline and shared is None and projection is not None and plan.cap >= 16384
            and qx.size(1) == 3584 and width == 3072 and group.size() in (8, 32)
        )
        merge_dx = ctx.merge_dx and pipeline
        # Finish the return before DW2 when launching both together would
        # starve the peer barrier and the shared dX combine of CUs.
        short_return = (
            group.size() == 8 and ctx.independent and ctx.weight_grad_buffers is not None
            and ctx.weight_grad_buffers[2] and width == 1024 and qx.size(1) in (3072, 4096)
            and 2048 <= plan.cap < 8192
        )
        # On long, wide EP8 returns a full DW2 grid blocks the dX combine.
        wide_return = (
            group.size() == 8 and qx.size(1) == 8192 and width == 2048 and plan.cap >= 16384
        )
        # The I768 owner can publish router gradients with dX and overlap
        # DW2 with combine even when there is no shared expert. Select the
        # barrier from group-wide geometry, before testing local occupancy.
        narrow_return = (
            (group.size(), qx.size(1), width, e, plan.topk) == (8, 2048, 768, 16, 8)
            and 2048 <= plan.cap <= 16384 and ctx.weight_grad_buffers is not None
            and ctx.weight_grad_buffers[2]
        )
        overlap_dw2 = pipeline and ctx.weight_grad_buffers is not None and (
            narrow_return or (merge_dx and not short_return and not wide_return)
            or (ctx.direct_dw and qx.size(1) == 2048)
        )
        reserve = 0
        if pipeline:
            hidden = qx.size(1)
            if network_return:
                # With an EP32 return, size the packing grid to allow the
                # next DW2 wave to overlap the combine on the main stream.
                reserve = {2560: 11, 3072: 8, 4096: 10, 8192: 5}[hidden]
            elif ctx.x_panel:
                reserve = 7 if plan.cap >= 16384 else 8
            elif narrow_return:
                reserve = 11
            elif hidden <= 3072:
                reserve = 4 if hidden == 2560 else 6
                if (hidden == 2048 and (width, e) in ((512, 32), (768, 16))
                        and (plan.topk, group.size()) == (8, 8)):
                    if ctx.round_bf16 and 4096 <= plan.cap <= 8192:
                        reserve = 12
                    elif plan.cap == 8192:
                        reserve = 3
            elif hidden == 3584:
                reserve = 3 if pack_x_early else 4 if projection is not None else 2
            else:
                reserve = 3 if hidden >= 5120 else 5
                if group.size() == 8 and hidden == 4096 and width == 1024:
                    reserve = 4 if plan.cap >= 4096 else 3
                if group.size() == 8 and hidden == 8192 and width == 2048:
                    reserve = 4
        with state.lock:
            # The barrier protocol must not depend on the local routed row count.
            joint = dense_panels or short_return or network_return or narrow_return
            if joint:
                scratch = _scratch(group, dy.device, (plan.cap * plan.topk + 1) // 2)
                values = scratch.grad_peers[group.rank()][: plan.tokens * plan.topk]
                values = values.view(plan.tokens, plan.topk)
            peers, slots = _stage(state, group, dy, plan, shared is None)
            if joint and plan.any_dropped:
                if plan.dropped:
                    values.zero_()
                scratch.handle.barrier(channel=1)
            if side:
                side.launch_backward()
            # Narrow dH cannot hide the trailing dispatch on wide-input EP8.
            # At H3072/I1024 and above, more concurrent dH tiles help the
            # dispatch reads. Latent SiTU retains its mixed projection.
            mixed_dh = projection is not None and (
                qx.size(1) < 3072 or qx.size(1) == 3584 or (group.size() == 32 and qx.size(1) == 3072)
            )
            dh_tiles = projection if mixed_dh else tiles
            args = (route, dh_tiles, peers, group.rank(), plan.cap)
            shared_args, shared_dh = (
                shared.projection(shared.ds, shared.w2, False) if shared else ({}, None)
            )
            w2t = _backward_layout(w2, ctx.packed, ctx.forward_layout)
            if pipeline:
                background = _wgrad_stream(state, dy.device)
                if pack_x_early:
                    background.wait_stream(main)
            if fuse_grad:
                qdz, sdz, parts, a1, sa1 = tex._mega_moe_fp8_train_dh(
                    qdy, sdy, w2t, st2, *args, dy, plan.topk, z, prob, offsets, **shared_args
                )
                dp = parts.sum(dim=1)
                dh = None
            else:
                dh = tex._mega_moe_fp8_train_linear(
                    qdy, sdy, w2t, st2, *args, source=dy, topk=plan.topk,
                    staged=shared is None, links=links, packed=ctx.packed,
                    reserve_sms=int(pack_x_early), **shared_args,
                )
            del w2t
            if pack_x_early:
                # X was saved during forward. Its DW panels need neither dH nor dZ.
                for tensor in (qx, sx, tiles, offsets, reduction_rows):
                    tensor.record_stream(background)
                with torch.cuda.stream(background):
                    b1, sb1 = pack_wgrad_panels((qx,), (sx,))
            if shared:
                shared.activation_backward(shared_dh)
            if rows and not fuse_grad and ctx.native_activation:
                tex._mega_moe_fp8_activation_backward(z, dh, prob, qdz, sdz, dp, ctx.activation[0])
            elif rows and not fuse_grad:
                # Two B4096 rows need 240 registers; one row keeps this at 120.
                row_block = 2 if width <= 2048 else 1
                _activation_grad[(triton.cdiv(rows, row_block),)](
                    dh,
                    z,
                    prob,
                    qdz,
                    sdz,
                    dp,
                    width,
                    rows,
                    triton.next_power_of_2(width),
                    row_block,
                    SITU=ctx.activation[0], BETA=ctx.activation[1], LINEAR_BETA=ctx.activation[2],
                    num_warps=8,
                )
            if pipeline:
                background.wait_stream(main)
            shared_args, shared_dx = (
                shared.projection(shared.dz, shared.w1, False) if shared else ({}, None)
            )
            # A uniform tile can retire the previous dX during its K loop.
            # Keep mixed tiles for the latent and wide schedules.
            pipeline_dx = not ctx.packed and (qx.size(1), width) in (
                (2048, 512), (2048, 768), (3072, 1024), (4096, 1024)
            )
            dx_tiles = tiles if projection is None or pipeline_dx else projection
            args = (route, dx_tiles, peers, group.rank(), plan.cap)
            w1t = _backward_layout(w1, ctx.packed, ctx.forward_layout)
            tex._mega_moe_fp8_train_linear(
                qdz, sdz, w1t, st1, *args, scatter=True, topk=plan.topk, input_grad=True,
                reserve_sms=reserve, packed=ctx.packed,
                **shared_args,
            )
            del w1t
            if pipeline:
                for tensor in (qdy, sdy, qdz, sdz, qx, sx, tiles, offsets, reduction_rows):
                    tensor.record_stream(background)
                with torch.cuda.stream(background):
                    if ctx.x_panel:
                        b1, sb1 = qx, sx
                    if pack_x_early or ctx.x_panel:
                        a2, a1, sa2, sa1 = pack_wgrad_panels((qdy, qdz), (sdy, sdz))
                    else:
                        a2, a1, b1, sa2, sa1, sb1 = pack_wgrad_panels(
                            (qdy, qdz, qx), (sdy, sdz, sx)
                        )
            if joint and route.numel():
                _push_grad[(triton.cdiv(route.numel(), 256),)](
                    route, dp, tuple(scratch.grad_peers), route.numel(), 256
                )
            state.handle.barrier(channel=2)
            if joint:
                score_grad = values.clone()
                scratch.done.record(main)
            if overlap_dw2:
                # DW2 consumes panels from the packing stream and is independent
                # of peer writes. Its destinations are caller-owned buffers.
                _, second, add = ctx.weight_grad_buffers
                with torch.cuda.stream(background):
                    for tensor in (qy, sy, *second):
                        tensor.record_stream(background)
                    tex._mega_moe_fp8_wgrad(
                        a2, qy, sa2, sy, offsets, second, add, reduction_rows, ctx.round_bf16
                    )
            if merge_dx:
                residual = (side.dx, side.stream.record_event(), side.dg)
                dx = _combine_output(slots, residual, gate_weight=side.gate)
            else:
                dx = _combine_output(slots, None)
            state.done.record(main)
        dw1, dw2, accumulate = _weight_grad_targets(original, ctx.weight_grad_buffers)
        if pack_dw:
            if pipeline:
                main.wait_stream(background)
                for tensor in (a2, sa2, a1, b1, sa1, sb1):
                    tensor.record_stream(main)
            else:
                a2, a1, b1, sa2, sa1, sb1 = pack_wgrad_panels((qdy, qdz, qx), (sdy, sdz, sx))
            if not overlap_dw2:
                tex._mega_moe_fp8_wgrad(a2, qy, sa2, sy, offsets, dw2, accumulate, reduction_rows, ctx.round_bf16)
            tex._mega_moe_fp8_wgrad(a1, b1, sa1, sb1, offsets, dw1, accumulate, reduction_rows, ctx.round_bf16)
        else:
            a, sa = _wgrad_operand(qdy, offsets, offsets, rows, True, sdy)
            tex._mega_moe_fp8_wgrad(a, qy, sa, sy, offsets, dw2, accumulate, reduction_rows)
            if fuse_grad:
                b1, sb1 = _wgrad_operand(qx, offsets, offsets, rows, False, sx)
                tex._mega_moe_fp8_wgrad(a1, b1, sa1, sb1, offsets, dw1, accumulate, reduction_rows)
            else:
                wgrad(qdz, qx, offsets, dw1, padded_rows=True, row_scales=(sdz, sx),
                      accumulate=accumulate, reduction_rows=reduction_rows)
        if side:
            with torch.cuda.stream(side.stream):
                shared_grads = (*side.gradients(None, merged=merge_dx), None)
        else:
            shared_grads = (*shared.gradients(shared_dx), None) if shared else (None,) * 6
        routed_grads = (None,) * (2 * e) if ctx.weight_grad_buffers is not None else (*dw1, *dw2)
        if not joint:
            score_grad = return_grad(dp, route, plan)
        return (dx, score_grad, *((None,) * 11), *shared_grads, None, *routed_grads)

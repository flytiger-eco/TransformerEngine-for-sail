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


def _weights(weights, *, cache_transposes=True):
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


def _transposed_weights(weights):
    """Transpose already quantized bytes; keep calibration and values unchanged."""
    n, k = weights[0].shape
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
            self.sources = (*fc1, *fc2)
            self.versions = tuple(w._version for w in self.sources)
            self.stream = torch.cuda.current_stream(device)
            for weight in self.sources:
                weight.record_stream(self.stream)
            self.fc1 = _weights(fc1, cache_transposes=cache_transposes)
            self.fc2 = _weights(fc2, cache_transposes=cache_transposes)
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


def _row_storage(rows, width, like):
    return (
        torch.empty((rows, width), device=like.device, dtype=torch.float8_e4m3fn),
        torch.empty((width // 128, rows), device=like.device, dtype=torch.float32),
    )


@triton.jit
def _activation_grad(
    dh, z, prob, raw, q, s, dp, I: tl.constexpr, R, B: tl.constexpr, RB: tl.constexpr,
    USE_RAW: tl.constexpr = True,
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
    if USE_RAW:
        activation = tl.load(raw + base + j, mask, 0.0)
    else:
        activation = value
    product = grad * activation
    tl.store(dp + row, tl.sum(tl.sum(product, 2), 1), row < R)


@triton.jit
def _activation_dual(
    z, prob, raw, q, s, col, cs, offsets, experts, I: tl.constexpr, R,
    SAVE_RAW: tl.constexpr = True,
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
    if SAVE_RAW:
        tl.store(raw + base + j[None, :], value)
    weighted = (value * tl.load(prob + row)[:, None]).to(tl.bfloat16).to(tl.float32)
    row_max = tl.max(tl.abs(weighted), 1)
    row_scale = tl.maximum(row_max, 1.0e-4) / 448.0
    col_scale = tl.maximum(tl.max(row_max, 0), 1.0e-4) / 448.0
    tl.store(q + base + j[None, :], (weighted / row_scale[:, None]).to(tl.float8e4nv))
    tl.store(s + feature_tile.to(tl.int64) * R + row, row_scale)
    expert = tl.load(experts + tile // 2)
    begin = tl.load(offsets + expert)
    count = tl.load(offsets + expert + 1) - begin
    destination = begin.to(tl.int64) * I + j[None, :].to(tl.int64) * count + row[:, None] - begin
    tl.store(col + destination, (weighted / col_scale).to(tl.float8e4nv))
    tl.store(
        cs + begin // 128 * (I // 128) + feature_tile * (count // 128) + tile - begin // 128,
        col_scale,
    )


def _stage(state, group, source, plan):
    from ._mega_moe_train_route import stage_source

    peers = state.buffers(group, ((1 + plan.topk) * plan.cap, source.size(1)), source)
    state.handle.barrier(channel=0)
    slots = stage_source(peers[group.rank()], source, plan.cap, plan.topk, plan.dropped, fp8=True)
    state.handle.barrier(channel=1)
    return peers, slots


class _SharedMLP:
    """Source-local BF16 work paired with the four routed projections."""

    def __init__(self, inputs, activation, defer_wgrad=False):
        self.defer_wgrad = defer_wgrad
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
    def restore(cls, tensors, activation, overlap, defer_wgrad=False):
        """Reconstruct shared backward state from saved tensors."""
        x, w1, w2, gate, z, y, output, logits = tensors
        result = cls((x, w1, w2, gate, overlap), activation, defer_wgrad)
        result.z, result.y, result.output, result.logits = z, y, output, logits
        return result

    def start_backward(self, dy):
        """Prepare shared output gradients and select the overlap stream."""
        from ._mega_moe_train import _shared_gate_grad
        from .mega_moe import _shared_expert_stream

        self.main = torch.cuda.current_stream(dy.device)
        self.side = _shared_expert_stream(dy.device) if self.overlap else self.main
        self.ds, self.dg = dy, None
        if self.gate is not None:
            self.ds, self.dg = torch.empty_like(self.output), torch.empty_like(self.logits)
            if self.x.size(0):
                _shared_gate_grad[(self.x.size(0),)](
                    dy, self.output, self.logits, self.ds, self.dg, self.x.size(1),
                    triton.next_power_of_2(self.x.size(1)), num_warps=4,
                )

    def __enter__(self):
        try:
            self.dw2 = self.weight_gradient(self.ds, self.y)
        except Exception:
            self.main.wait_stream(self.side)
            raise
        return self

    def __exit__(self, *_):
        # Join outstanding parameter reads even when a routed launch fails.
        self.main.wait_stream(self.side)

    def weight_gradient(self, gradient, source):
        """Schedule shared DW with its input lifetime and stream dependencies."""
        if self.defer_wgrad and not self.overlap:
            return None
        self.side.wait_stream(self.main)
        for tensor in (gradient, source):
            tensor.record_stream(self.side)
        with torch.cuda.stream(self.side):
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
        self.dw1 = self.weight_gradient(self.dz, self.x)

    def gradients(self, dx):
        """Join shared gradients and add the optional gate contribution to dX."""
        from ._mega_moe_train import _shared_gate_dgrad

        if self.dw1 is None:
            self.dw1 = torch.mm(self.dz.T, self.x)
            self.dw2 = torch.mm(self.ds.T, self.y)
        self.dw1.record_stream(self.main)
        self.dw2.record_stream(self.main)
        dgate = None
        if self.gate is not None:
            dgate = torch.mm(self.dg.T, self.x)
            dx_gate = torch.empty_like(self.x)
            if dx_gate.numel():
                _shared_gate_dgrad[(triton.cdiv(dx_gate.numel(), 4096),)](
                    self.dg, self.gate, dx_gate, dx_gate.numel(), self.x.size(1),
                    self.dg.stride(0), self.gate.stride(1), 4096, num_warps=4,
                )
            dx.add_(dx_gate)
        return dx, self.dw1, self.dw2, dgate, None


class _Train(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, probs, plan, route, tiles, offsets, prob, staged, reduction_rows, links,  # pylint: disable=unused-argument
                activation, residual, weight_grad_buffers,
                shared_x, shared_w1, shared_w2, shared_gate, shared_overlap, shared_separate,
                fp8_weights, *weights):
        """Save owner-local routed activations and optional paired shared state."""
        from ._mega_moe_peer import _workspace

        group, e = plan.group, len(weights) // 2
        state = _workspace(group)
        rows, width = route.numel(), weights[e].size(1)
        # Explicit prepared operands can be reused until the parameters change.
        w1, w2 = (fp8_weights.operands() if fp8_weights is not None else
                  (_weights(weights[:e]), _weights(weights[e:])))
        qx, sx = _row_storage(rows, x.size(1), x)
        shared = None if shared_x is None else _SharedMLP(
            (shared_x, shared_w1, shared_w2, shared_gate, shared_overlap), activation
        )
        with state.lock:
            peers, slots = staged
            args = (route, tiles, peers, group.rank(), plan.cap)
            shared_args, shared_z = shared.projection(shared.x, shared.w1) if shared else ({}, None)
            z = tex._mega_moe_fp8_train_linear(
                qx, sx, w1[0], w1[1], *args, source=x, topk=plan.topk, **shared_args
            )
            if shared:
                shared.activate(shared_z)
            qy, sy = _row_storage(rows, width, x)
            qy_col = torch.empty_like(qy)
            sy_col = torch.empty(
                (rows // 128 * (width // 128),), device=x.device, dtype=torch.float32
            )
            raw = None
            if rows and not activation[0]:
                tex._mega_moe_fp8_activation(z, prob, qy, sy, qy_col, sy_col, offsets, tiles)
            elif rows:
                _activation_dual[(rows // 128, width // 128)](
                    z, prob, raw, qy, sy, qy_col, sy_col, offsets, tiles, width, rows,
                    SAVE_RAW=False, num_warps=32,
                    SITU=activation[0], BETA=activation[1], LINEAR_BETA=activation[2]
                )
            shared_args, shared_output = shared.projection(shared.y, shared.w2) if shared else ({}, None)
            tex._mega_moe_fp8_train_linear(
                qy, sy, w2[0], w2[1], *args, scatter=True, topk=plan.topk, **shared_args
            )
            if shared:
                shared.finish_forward(shared_output, residual)
            state.handle.barrier(channel=2)
            output = _combine_output(slots, residual)
        saved_weights = tuple(v for family in (w1, w2) for part in family for v in part)
        ctx.save_for_backward(
            qx, sx, z, raw, qy_col, sy_col, prob, route, tiles, offsets, reduction_rows,
            *saved_weights, *weights,
            *(shared.saved_tensors() if shared else ()),
        )
        ctx.plan, ctx.experts = plan, e
        ctx.activation = activation
        ctx.shared, ctx.shared_overlap = shared is not None, shared_overlap
        ctx.shared_separate = shared_separate
        ctx.weight_grad_buffers = weight_grad_buffers
        return (output, shared.separate_output()) if shared_separate else output

    @staticmethod
    def backward(ctx, dy, shared_dy=None):
        """Return routed and shared gradients with their stream dependencies."""
        shared = None
        if ctx.shared:
            shared = _SharedMLP.restore(ctx.saved_tensors[-8:], ctx.activation, ctx.shared_overlap)
        with torch.autocast("cuda", enabled=False):
            if shared:
                shared.start_backward((shared_dy if ctx.shared_separate else dy).contiguous())
            with shared if shared else nullcontext():
                return _Train._backward(ctx, dy, shared)

    @staticmethod
    def _backward(ctx, dy, shared):
        from ._mega_moe_peer import _workspace
        from ._mega_moe_train_route import return_grad
        from ._mega_moe_train import _weight_grad_targets

        dy = dy.contiguous()
        tensors = ctx.saved_tensors[:-8] if shared else ctx.saved_tensors
        qx, sx, z, raw, qy, sy, prob, route, tiles, offsets, reduction_rows, *saved = tensors
        plan, e = ctx.plan, ctx.experts
        w1 = tuple(tuple(saved[j * e : (j + 1) * e]) for j in range(4))
        w2 = tuple(tuple(saved[(4 + j) * e : (5 + j) * e]) for j in range(4))
        original = saved[8 * e :]
        group, state = plan.group, _workspace(plan.group)
        rows, width = qy.shape
        qdy, sdy = _row_storage(rows, qx.size(1), dy)
        # This epilogue pays off for the narrow Flash SwiGLU projection on EP8.
        fuse_grad = (
            not ctx.activation[0]
            and (qx.size(1), width, e, plan.topk, group.size()) == (2560, 640, 64, 10, 8)
            and 2048 <= plan.cap <= 8192
        )
        # Use native row-to-column FP8 panels for measured EP8 configurations.
        pack_dw = not ctx.activation[0] and group.size() == 8 and (
            ((qx.size(1), width, e, plan.topk) == (3072, 1024, 32, 8)
             and plan.cap in (1024, 2048, 4096))
            or ((qx.size(1), width, e, plan.topk) == (4096, 1024, 64, 10)
                and plan.cap in (2048, 4096))
            or ((qx.size(1), width, e, plan.topk) == (8192, 2048, 64, 10)
                and plan.cap == 2048)
        )
        if fuse_grad:
            # The fused dH kernel produces these three outputs after staging dY.
            qdz = sdz = dp = None
        else:
            qdz, sdz = _row_storage(rows, z.size(1), dy)
            dp = torch.empty_like(prob)

        def pack_wgrad_panels():
            return tex._mega_moe_fp8_wgrad_panels(
                (qdy, qdz, qx), (sdy, sdz, sx), tiles, offsets, reduction_rows
            )

        main = torch.cuda.current_stream(dy.device)
        # Narrow projections need fewer reserved CUs to hide DW panel packing.
        narrow_pipeline = rows >= 32768 and qx.size(1) <= 3072 and width <= 1024
        short_pipeline = (
            # Keep the independent row and feature windows readable.
            8192 <= rows <= 512 * e and 4096 <= qx.size(1) < 8192 and width >= 2048  # pylint: disable=chained-comparison
        )
        pipeline = rows >= 8192 and (
            narrow_pipeline or short_pipeline or qx.size(1) >= 8192
            or (rows >= 65536 and qx.size(1) >= 3072 and width >= 3072)
        )
        with state.lock:
            peers, slots = _stage(state, group, dy, plan)
            args = (route, tiles, peers, group.rank(), plan.cap)
            shared_args, shared_dh = (
                shared.projection(shared.ds, shared.w2, False) if shared else ({}, None)
            )
            w2t = _transposed_weights(w2[0]) if w2[2][0] is None else w2[2]
            if fuse_grad:
                qdz, sdz, parts, a1, sa1 = tex._mega_moe_fp8_train_dh(
                    qdy, sdy, w2t, w2[3], *args, dy, plan.topk, z, prob, offsets, **shared_args
                )
                dp = parts.sum(dim=1)
                dh = None
            else:
                dh = tex._mega_moe_fp8_train_linear(
                    qdy, sdy, w2t, w2[3], *args, source=dy, topk=plan.topk, **shared_args
                )
            del w2t
            if shared:
                shared.activation_backward(shared_dh)
            if rows and not fuse_grad and not ctx.activation[0]:
                tex._mega_moe_fp8_activation_backward(z, dh, prob, qdz, sdz, dp)
            elif rows and not fuse_grad:
                # Two B4096 rows need 240 registers; one row keeps this at 120.
                row_block = 2 if width <= 2048 else 1
                _activation_grad[(triton.cdiv(rows, row_block),)](
                    dh,
                    z,
                    prob,
                    raw,
                    qdz,
                    sdz,
                    dp,
                    width,
                    rows,
                    triton.next_power_of_2(width),
                    row_block,
                    USE_RAW=False,
                    SITU=ctx.activation[0], BETA=ctx.activation[1], LINEAR_BETA=ctx.activation[2],
                    num_warps=8,
                )
            if pipeline:
                if not hasattr(state, "fp8_wgrad_stream"):
                    state.fp8_wgrad_stream = torch.cuda.Stream(device=dy.device)
                background = state.fp8_wgrad_stream
                background.wait_stream(main)
            shared_args, shared_dx = (
                shared.projection(shared.dz, shared.w1, False) if shared else ({}, None)
            )
            w1t = _transposed_weights(w1[0]) if w1[2][0] is None else w1[2]
            tex._mega_moe_fp8_train_linear(
                qdz, sdz, w1t, w1[3], *args, scatter=True, topk=plan.topk, input_grad=True,
                reserve_sms=(4 if narrow_pipeline else 3 if short_pipeline else
                             7 if pipeline and qx.size(1) >= 8192 else 0),
                **shared_args,
            )
            del w1t
            if pipeline:
                for tensor in (qdy, sdy, qdz, sdz, qx, sx, tiles, offsets, reduction_rows):
                    tensor.record_stream(background)
                with torch.cuda.stream(background):
                    if pack_dw:
                        a2, a1, b1, sa2, sa1, sb1 = pack_wgrad_panels()
                    else:
                        a2, sa2 = _wgrad_operand(qdy, offsets, offsets, rows, True, sdy)
                        if fuse_grad:
                            b1, sb1 = _wgrad_operand(qx, offsets, offsets, rows, False, sx)
                        else:
                            a1, b1, sa1, sb1, _ = _wgrad_operands(
                                qdz, qx, offsets, padded_rows=True, row_scales=(sdz, sx),
                            )
            state.handle.barrier(channel=2)
            dx = _combine_output(slots, None)
            state.done.record(main)
        dw1, dw2, accumulate = _weight_grad_targets(original, ctx.weight_grad_buffers)
        if pipeline or pack_dw:
            if pipeline:
                main.wait_stream(background)
                for tensor in (a2, sa2, a1, b1, sa1, sb1):
                    tensor.record_stream(main)
            else:
                a2, a1, b1, sa2, sa1, sb1 = pack_wgrad_panels()
            tex._mega_moe_fp8_wgrad(a2, qy, sa2, sy, offsets, dw2, accumulate, reduction_rows)
            tex._mega_moe_fp8_wgrad(a1, b1, sa1, sb1, offsets, dw1, accumulate, reduction_rows)
        else:
            a, sa = _wgrad_operand(qdy, offsets, offsets, rows, True, sdy)
            tex._mega_moe_fp8_wgrad(a, qy, sa, sy, offsets, dw2, accumulate, reduction_rows)
            if fuse_grad:
                b1, sb1 = _wgrad_operand(qx, offsets, offsets, rows, False, sx)
                tex._mega_moe_fp8_wgrad(a1, b1, sa1, sb1, offsets, dw1, accumulate, reduction_rows)
            else:
                wgrad(qdz, qx, offsets, dw1, padded_rows=True, row_scales=(sdz, sx),
                      accumulate=accumulate, reduction_rows=reduction_rows)
        shared_grads = (*shared.gradients(shared_dx), None) if shared else (None,) * 6
        routed_grads = (None,) * (2 * e) if ctx.weight_grad_buffers is not None else (*dw1, *dw2)
        return (dx, return_grad(dp, route, plan), *((None,) * 11), *shared_grads, None, *routed_grads)

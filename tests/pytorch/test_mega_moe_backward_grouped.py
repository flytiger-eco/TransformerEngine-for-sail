# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Exercise routed gradient GEMMs, including beta=1 and empty expert segments."""

import pytest
import torch
from torch.nn import functional as F

import transformer_engine.pytorch as te
import transformer_engine_torch as tex


@pytest.fixture(autouse=True)
def _sm89():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires an SM89 PPU")


def _assert_gradient(actual, expected, tolerance):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if not expected.numel() or torch.count_nonzero(expected) == 0:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        return
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error < tolerance, error.item()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_expert_gradient_segments_and_accumulation(dtype):
    torch.manual_seed(149)
    in_features, out_features = 512, 256
    # 33 experts crosses the pointer-table window. The last window has real
    # work and several consecutive experts in the first window are empty.
    counts = [0, 3, 513] + [0] * 28 + [61, 577]
    rows = sum(counts)
    offsets = torch.tensor([0, *counts], device="cuda", dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    x = torch.randn(rows, in_features, device="cuda", dtype=dtype)
    dy = torch.randn(rows, out_features, device="cuda", dtype=dtype)
    weights = [torch.randn(out_features, in_features, device="cuda", dtype=dtype) for _ in counts]
    dx = tex.mega_moe_dgrad(dy, offsets, weights)
    reference = torch.cat(
        [(g.float() @ w.float()).to(dtype) for g, w in zip(dy.split(counts), weights)]
    )
    tolerance = 0.006 if dtype == torch.bfloat16 else 0.001
    _assert_gradient(dx, reference, tolerance)

    for target_dtype in (dtype, torch.float32):
        targets = [torch.randn(w.shape, device="cuda", dtype=target_dtype) for w in weights]
        products = [g.float().T @ a.float() for g, a in zip(dy.split(counts), x.split(counts))]
        for accumulate in (True, False, True):
            expected = [
                (t.float() + prod if accumulate else prod).to(target_dtype)
                for t, prod in zip(targets, products)
            ]
            tex.mega_moe_wgrad(dy, x, offsets, targets, accumulate)
            for actual, want in zip(targets, expected):
                _assert_gradient(
                    actual, want, tolerance if target_dtype != torch.float32 else 0.0001
                )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_routed_training_backward_against_independent_autograd(dtype):
    torch.manual_seed(271)
    tokens, hidden, intermediate, experts = 1213, 512, 256, 4
    ids = torch.randint(experts - 1, (tokens, 2), dtype=torch.int32, device="cuda")
    ids[::13, :] = -1
    ids[1::7, 1] = ids[1::7, 0]
    x = torch.randn(tokens, hidden, device="cuda", dtype=dtype).requires_grad_()
    probs = torch.rand(tokens, 2, device="cuda")
    probs[2::9, 0] = 0
    probs.requires_grad_()
    w1 = [
        (torch.randn(2 * intermediate, hidden, device="cuda") / hidden**0.5)
        .to(dtype)
        .requires_grad_()
        for _ in range(experts)
    ]
    w2 = [
        (torch.randn(hidden, intermediate, device="cuda") / intermediate**0.5)
        .to(dtype)
        .requires_grad_()
        for _ in range(experts)
    ]
    params = (x, probs, *w1, *w2)
    dy = torch.randn(hidden, tokens, dtype=dtype, device="cuda").T
    fn = te.bf16_mega_moe if dtype == torch.bfloat16 else te.fp16_mega_moe
    actual = torch.autograd.grad(fn(x, ids, probs, w1, w2), params, dy)

    # Duplicate the token-to-slot view before differentiating so dX sums
    # rounded route gradients in FP32, just as the public operator specifies.
    route_x = x.detach().float()[:, None].expand(-1, 2, -1).contiguous().requires_grad_()
    result = torch.zeros(tokens, hidden, device=x.device)
    for e, (f1, f2) in enumerate(zip(w1, w2)):
        row, slot = torch.where(ids == e)
        z = (route_x[row, slot].to(dtype).float() @ f1.float().T).to(dtype).float()
        gate, up = z.chunk(2, dim=1)
        act = (F.silu(gate) * up * probs[row, slot, None]).to(dtype)
        result = result.index_add(0, row, (act.float() @ f2.float().T).to(dtype).float())
    ref = torch.autograd.grad(result.to(dtype), (route_x, *params[1:]), dy)
    for value, want in zip(actual, (ref[0].sum(1).to(dtype), *ref[1:])):
        _assert_gradient(value, want, 0.010 if dtype == torch.bfloat16 else 0.003)
    assert not torch.count_nonzero(actual[1][ids == -1])
    assert torch.count_nonzero(actual[1][(ids >= 0) & (probs == 0)])


def test_accumulating_an_empty_batch_preserves_existing_main_grad():
    x = torch.empty(0, 256, device="cuda", dtype=torch.bfloat16)
    dy = x[:, :128].contiguous()
    offsets = torch.zeros(3, device="cuda", dtype=torch.int32)
    targets = [torch.randn(128, 256, device="cuda") for _ in range(2)]
    targets[0][0, 0] = float("nan")
    before = [t.clone() for t in targets]
    tex.mega_moe_wgrad(dy, x, offsets, targets, True)
    for actual, expected in zip(targets, before):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    tex.mega_moe_wgrad(dy, x, offsets, targets, False)
    assert all(torch.count_nonzero(t) == 0 for t in targets)


def test_wgrad_checks_each_experts_reduction_length():
    torch.manual_seed(299)
    # Both partitions give the launcher a candidate K of 512. Only the
    # experts with exactly 512 rows can use its four-column pipeline.
    counts = [0, 509, 515, 1024, 512, 512, 512, 512]
    rows, out_features, in_features = sum(counts), 1024, 3072
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(rows, out_features, device="cuda", dtype=x.dtype)
    grads = [x.new_empty((out_features, in_features)) for _ in counts]
    # Check both sides of every N-tile boundary, including the boundary
    # between two four-column work items.
    n = torch.arange(0, in_features, 256, device="cuda")
    n = torch.cat((n, n + 255))
    m = torch.tensor([0, 255, 256, 511, 512, 767, 768, 1023], device="cuda")
    for splits in ([512] * len(counts), counts):
        offsets = torch.tensor([0, *splits], device="cuda", dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        tex.mega_moe_wgrad(dy, x, offsets, grads)
        for grad, g, a in zip(grads, dy.split(splits), x.split(splits)):
            ref = (g[:, m].float().T @ a[:, n].float()).to(x.dtype)
            _assert_gradient(grad[m[:, None], n], ref, 0.006)


@pytest.mark.parametrize("m,n", [(1024, 2048), (2048, 512), (6144, 3584), (3584, 3072)])
def test_indexed_wgrad_uses_each_experts_reduction_length(m, n, monkeypatch):
    torch.manual_seed(613)
    stride = 1216
    counts = [0, 512, 959, 960, 1024, 1088, 1152, 1153] * 4
    # W1 crosses expert boundaries in a single CTA. Exercise all ring rotations,
    # then interrupt prefetch with short, empty and unaligned reductions.
    counts[8:16] = [192, 256, 320, 64, 128, 0, 1025, 512]
    if n in (3584, 3072):
        monkeypatch.delenv("NVTE_MOE_K3_STREAM_WGRAD", raising=False)
        # K3 ends with a partial pointer window. Live lengths vary inside both windows.
        stride = 1280
        counts.extend([0, 192, 576, 640, 704, 1088, 1216, 1280] * 2)
    lengths = torch.tensor(counts, dtype=torch.int32, device="cuda")
    offsets = torch.arange(len(counts) + 1, dtype=torch.int32, device="cuda") * stride
    x = torch.full((len(counts) * stride, n), 7, dtype=torch.bfloat16, device="cuda")
    dy = x.new_full((len(counts) * stride, m), -5)
    grads = [x.new_full((m, n), float("nan")) for _ in counts]
    for expert, count in enumerate(counts):
        active = slice(expert * stride, expert * stride + count)
        x[active].random_(-1, 2)
        dy[active].random_(-1, 2)
    tex.mega_moe_wgrad(dy, x, offsets, grads, False, lengths)
    # Check both sides of every output tile, including expert transitions.
    rows = torch.arange(0, m, 256, device=x.device)
    rows = torch.cat((rows, rows + 255))
    cols = torch.arange(0, n, 256, device=x.device)
    cols = torch.cat((cols, cols + 255))
    for expert, (grad, count) in enumerate(zip(grads, counts)):
        active = slice(expert * stride, expert * stride + count)
        expected = dy[active, rows].float().T @ x[active, cols].float()
        torch.testing.assert_close(grad[rows[:, None], cols], expected.to(x.dtype), atol=0, rtol=0)


@pytest.mark.parametrize("tiles", [129, 130, 140, 146, 149, 150])
def test_fc2_dgrad_wgrad_handoff(tiles):
    """Cover both tail schedules and their fallbacks with local source rows."""
    if torch.cuda.get_device_properties("cuda").multi_processor_count != 39:
        pytest.skip("Requires the 39-CTA training schedule")
    torch.manual_seed(163)
    # One empty expert, ties in the sort and nonzero padding outside each reduction.
    blocks = [0] + [tiles // 31 + int(j < tiles % 31) for j in range(31)]
    counts = [256 * b for b in blocks]
    lengths = [max(0, n - 64 * (i % 4)) for i, n in enumerate(counts)]
    offsets = torch.tensor([0, *counts], device="cuda", dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    rows = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    experts = torch.tensor(
        [i for i, b in enumerate(blocks) for _ in range(b)], device="cuda", dtype=torch.int32
    )
    source = torch.empty((4096 * 9, 2048), device="cuda", dtype=torch.bfloat16)
    source[:4096].random_(-1, 2)
    tokens = torch.arange(tiles * 256, device="cuda") % 4096
    links = torch.zeros_like(tokens, dtype=torch.int32)
    # One source fans out across the prefix and suffix.
    tokens[-1] = tokens[0]
    links[0], links[-1] = len(tokens), -1
    packed = source.new_empty((len(tokens), 2048))
    y = source.new_empty((len(tokens), 512)).random_(-1, 2)
    w = [source.new_empty((2048, 512)).random_(-1, 2) for _ in counts]
    dh, dw = tex._mega_moe_train_dgrad(
        packed, w, tokens * 8, experts, [source] * 8, 0, 4096, 8, links, y, offsets, rows
    )
    assert len(dw) == (32 if 130 <= tiles <= 149 else 0)
    torch.testing.assert_close(packed, source[tokens], atol=0, rtol=0)
    # Small integer products are exactly representable throughout the FP32 reduction.
    for g, (a, x, d) in enumerate(zip(packed.split(counts), y.split(counts), dh.split(counts))):
        if a.numel():
            ref = a.float() @ w[g].float()
            torch.testing.assert_close(d, ref.to(d.dtype), atol=0, rtol=0)
        if dw:
            k = lengths[g]
            ref = a[:k].float().T @ x[:k].float() if k else torch.zeros_like(w[g])
            torch.testing.assert_close(dw[g], ref.to(dw[g].dtype), atol=0, rtol=0)


def test_dense_wgrad_overwrites_empty_and_partial_reductions():
    torch.manual_seed(361)
    stride, n = 1536, 2048
    counts = (0, 129, stride, 64)
    # The dense launcher needs (m // 256) * (n // 1024) * groups >= 2 * CUs.
    cus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    tiles_per_m = (n // 1024) * len(counts)
    m = 256 * ((2 * cus + tiles_per_m - 1) // tiles_per_m)
    rows = len(counts) * stride
    x = torch.full((rows, n), 7, dtype=torch.bfloat16, device="cuda")
    dy = x.new_full((rows, m), -5)
    lengths = torch.tensor(counts, dtype=torch.int32, device=x.device)
    offsets = torch.arange(len(counts) + 1, dtype=torch.int32, device=x.device) * stride
    grads = [x.new_full((m, n), float("nan")) for _ in counts]

    # Small integers accumulate exactly in FP32. Keep every padded element nonzero.
    for expert, count in enumerate(counts):
        live = slice(expert * stride, expert * stride + count)
        x[live].random_(-1, 2)
        dy[live].random_(-1, 2)
    tex.mega_moe_wgrad(dy, x, offsets, grads, False, lengths)
    for expert, (count, grad) in enumerate(zip(counts, grads)):
        live = slice(expert * stride, expert * stride + count)
        reference = dy[live].float().T @ x[live].float()
        torch.testing.assert_close(grad, reference.to(grad.dtype), atol=0, rtol=0)


@pytest.mark.parametrize("m,n", [(1024, 2304), (2048, 2304), (5120, 2304), (4608, 5120)])
def test_wgrad_uses_live_rows_with_padded_offsets(m, n):
    torch.manual_seed(303)
    # The 33rd expert uses a second pointer window.
    counts = [0, 64, 128, 192, 256] * 6 + [64, 192, 129]
    counts[2] = 129  # Exercise a partial K tile in both pointer windows.
    device = "cuda"
    # Both the 4+4+1 and 8+8+4 schedules rotate their tail across three tile rows.
    stride = 256
    lengths = torch.tensor(counts, device=device, dtype=torch.int32)
    offsets = torch.arange(len(counts) + 1, device=device, dtype=torch.int32) * stride
    x = torch.randn(len(counts) * stride, n, device=device, dtype=torch.bfloat16)
    dy = torch.randn(len(counts) * stride, m, device=device, dtype=x.dtype)
    grads = [x.new_full((m, n), 1) for _ in counts]
    # Nonzero padding makes accidental reductions beyond the live rows observable.
    rows = torch.tensor([0, 127, 128, 255, 256, m - 1], device=device)
    columns = torch.arange(0, n, 256, device=device)
    columns = torch.cat((columns, columns + 255))
    for accumulate in (True, False):
        tex.mega_moe_wgrad(dy, x, offsets, grads, accumulate, lengths)
        for i, count in enumerate(counts):
            start = i * stride
            active = slice(start, start + count)
            ref = dy[active, rows].float().T @ x[active, columns].float()
            if accumulate:
                ref = ref + 1
            _assert_gradient(grads[i][rows[:, None], columns], ref.to(x.dtype), 0.006)


def test_backward_rejects_overlapping_outputs_with_separate_storage():
    rows, hidden, intermediate = 5, 256, 128
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
    storage = torch.randn(rows + 1, hidden, dtype=x.dtype, device=x.device)
    dy = storage[:rows]
    probs = torch.rand(rows, device=x.device)
    offsets = torch.tensor([0, rows], dtype=torch.int32, device=x.device)
    w1 = [x.new_empty((2 * intermediate, hidden))]
    w2 = [x.new_empty((hidden, intermediate))]
    saved_dy, saved_probs = dy.clone(), probs.clone()

    # A DLPack rewrap has its own StorageImpl even for the identical pointer.
    for target in (dy, storage[1:]):
        out = torch.from_dlpack(target)
        assert out.data_ptr() == target.data_ptr()
        with pytest.raises(RuntimeError, match="overlaps"):
            tex.mega_moe_local_backward(dy, x, probs, offsets, w1, w2, out_dx=out)
    with pytest.raises(RuntimeError, match="overlaps"):
        tex.mega_moe_local_backward(dy, x, probs, offsets, w1, w2, out_dp=torch.from_dlpack(probs))
    ids = torch.zeros(rows, 2, dtype=torch.int32, device=x.device)
    with pytest.raises(RuntimeError, match="overlaps"):
        tex.mega_moe_bulk_pull(ids, ids, dy, x, 1, 0, out=torch.from_dlpack(dy))
    torch.testing.assert_close(dy, saved_dy, atol=0, rtol=0)
    torch.testing.assert_close(probs, saved_probs, atol=0, rtol=0)


def test_routed_activation_skips_padded_rows():
    from transformer_engine.pytorch._mega_moe_train import _activation_grad, _save_activation

    # At width 2304 a 2048-element flat block crosses live/padded rows in both
    # directions. The adjacent padding rows also contain a fully padded block.
    width = 2304
    route = torch.tensor([0, -1, -1, 1 << 32], dtype=torch.int64, device="cuda")
    live = route >= 0
    prob = torch.tensor([0.0, float("nan"), float("nan"), 0.75], device=route.device)
    torch.manual_seed(733)
    z = torch.randn(route.numel(), 2 * width, dtype=torch.bfloat16, device=route.device)
    dy = torch.randn(route.numel(), width, dtype=z.dtype, device=route.device)
    z[0] = dy[0] = 1
    z[~live] = dy[~live] = float("nan")

    def run(routes):
        y = torch.full_like(dy, float("nan"))
        dz = torch.full_like(z, float("nan"))
        dp = torch.full_like(prob, float("nan"))
        _save_activation(z, prob, None, y, routes)
        _activation_grad[(route.numel(),)](dy, z, prob, None, dz, dp, width, 4096, routes)
        return y, dz, dp

    expected = run(None)
    y, dz, dp = run(route)
    for value, reference in zip((y, dz, dp), expected):
        torch.testing.assert_close(value[live], reference[live], atol=0, rtol=0)
        torch.testing.assert_close(value[~live], torch.zeros_like(value[~live]), atol=0, rtol=0)
    # A valid zero-probability route still has a derivative with respect to its weight.
    assert dp[0] > 0


def test_k3_paired_store_and_top16_pull(monkeypatch):
    """Compare lookup stores and a full fanout chain across the two pull phases."""
    if torch.cuda.get_device_properties("cuda").shared_memory_per_block_optin < 240 * 1024:
        pytest.skip("Requires the SiTU lookup path")
    torch.manual_seed(73)
    tokens, hidden, width, topk = 256, 3584, 3072, 16
    source = torch.empty(((1 + topk) * tokens, hidden), device="cuda", dtype=torch.bfloat16)
    source[:tokens].normal_()
    experts = torch.arange(topk, device="cuda", dtype=torch.int32)
    rows = torch.arange(topk * tokens, device="cuda")
    route = rows % tokens * topk + rows // tokens
    # The last token is padding. All other chains start in tile zero.
    padding = rows % tokens == tokens - 1
    route[padding] = -1
    links = (rows + tokens + 1).int()
    links[-tokens:] = 0
    links[tokens:] = ~links[tokens:]
    links[padding] = 0
    probs = torch.rand(len(rows), device="cuda")
    probs[::11] = 0
    probs[padding] = 0
    args = (route, experts, [source] * 8, 0, tokens)
    w1 = [source.new_empty((2 * width, hidden)).normal_(std=hidden**-0.5)] * 112
    w2 = [source.new_empty((hidden, width)).normal_(std=width**-0.5)] * 112
    monkeypatch.setenv("NVTE_MOE_SITU_FC1_LUT", "1")

    def project(vector, chain):
        monkeypatch.setenv("NVTE_MOE_K3_VECTOR_FC1", str(vector))
        packed = source.new_full((len(rows), hidden), float("nan"))
        z, _, y = tex._mega_moe_train_fc1(
            packed, w1, *args, probs, topk=topk, links=chain, mask_padding=False, situ=True
        )
        return packed, z, y

    expected = project(0, None)
    for vector, chain in ((1, None), (0, links), (1, links)):
        for actual, ref in zip(project(vector, chain), expected):
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    dy = torch.full_like(expected[0], float("nan"))
    tex._mega_moe_train_linear(dy, w2, *args, True, False, topk=topk, links=links)
    torch.testing.assert_close(dy, expected[0], atol=0, rtol=0)

    # Make the first row of projections equal to the first weight column.
    # Include vectors inside the direct table interval and mixed vectors with
    # one outlier that require the scalar path for the entire group.
    source[0].zero_()
    source[0, 0] = 1
    probs[0] = 0.75
    edges = torch.tensor(
        [0, 1, 0x02FF, 0x0300, 0x32BF, 0x32C0, 0x36FF, 0x3700, 0x42BF, 0x42C0, 0x43FF, 0x4400],
        dtype=torch.int16,
        device="cuda",
    ).view(torch.bfloat16)
    values = torch.cat((edges, -edges))
    for half in w1[0][:, 0].chunk(2):
        half.fill_(1)
        half[: values.numel() * 8 : 8] = values
        half[-values.numel() * 8 :] = values.repeat_interleave(8)
    expected_y = project(0, links)[2]
    actual_y = project(1, links)[2]
    assert torch.equal(actual_y.view(torch.int16), expected_y.view(torch.int16))


@pytest.mark.parametrize("tokens", [4096, 8192])
def test_k3_staged_dgrad2_pull(tokens):
    """Check packed dy and GEMM when fanout crosses both publication boundaries."""
    if torch.cuda.get_device_properties("cuda").multi_processor_count != 39:
        pytest.skip("Requires the 39-CU K3 pull schedule")
    torch.manual_seed(73)
    hidden, width, topk, tiles = 3584, 3072, 16, 112
    source = torch.empty(((1 + topk) * tokens, hidden), device="cuda", dtype=torch.bfloat16)
    source[:tokens].normal_()
    weights = [source.new_empty((hidden, width)).normal_(std=width**-0.5)] * tiles
    experts = torch.arange(tiles, device="cuda", dtype=torch.int32)
    rows = torch.arange(tiles * 256, device="cuda")
    route = (rows % tokens) * topk + rows // tokens
    links = torch.zeros_like(rows, dtype=torch.int32)
    # Leave independent heads in every batch and link alternating rows to
    # the same token in the next group of experts. Store row indices plus one.
    links[:-tokens:2] = (rows[tokens::2] + 1).int()
    links[tokens::2] = ~links[tokens::2]
    route[255::256] = -1

    def project(chain):
        packed = source.new_full((len(rows), hidden), float("nan"))
        out = tex._mega_moe_train_linear(
            packed,
            weights,
            route,
            experts,
            [source] * 8,
            0,
            tokens,
            True,
            False,
            topk=topk,
            links=chain,
        )
        return packed, out

    expected = project(None)
    for actual, ref in zip(project(links), expected):
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)


@pytest.mark.parametrize("world,topk", [(16, 4), (32, 8), (16, 16), (32, 16)])
def test_k3_multinode_last_peer(world, topk):
    """Read only the last peer and scatter back to its last slot on a single device."""
    from transformer_engine.pytorch._mega_moe_train import _combine

    torch.manual_seed(73)
    tokens, hidden, width = 256, 3584, 3072
    remote = torch.zeros(((1 + topk) * tokens, hidden), device="cuda", dtype=torch.bfloat16)
    remote[:tokens].normal_()
    peers = [torch.zeros_like(remote)] * (world - 1) + [remote]
    route = torch.arange(tokens, device="cuda") * topk + topk - 1 + ((world - 1) << 32)
    experts = torch.tensor([13], dtype=torch.int32, device="cuda")
    weights = [remote.new_empty((hidden, width)).normal_(std=width**-0.5)] * 14
    args = (route, experts, peers, world - 1, tokens)
    packed = torch.empty_like(remote[:tokens])
    dh = tex._mega_moe_train_linear(packed, weights, *args, True, False, topk=topk)
    torch.testing.assert_close(packed, remote[:tokens], atol=0, rtol=0)
    out = tex._mega_moe_train_linear(dh, weights, *args, False, True, topk=topk)
    slots = remote[tokens:].view(tokens, topk, hidden)
    torch.testing.assert_close(slots[:, -1], out, atol=0, rtol=0)
    assert not slots[:, :-1].count_nonzero()
    assert not peers[0].count_nonzero()
    if topk in (4, 8):
        slots.normal_()
        expected = sum(s.float() for s in slots.unbind(1)).bfloat16()
        torch.testing.assert_close(_combine(slots, True), expected, atol=0, rtol=0)
        assert _combine(slots[:0], True).shape == (0, hidden)


@pytest.mark.parametrize("world", [16, 32])
def test_k3_multinode_collective_flags(world):
    """Distinguish activation, clamp and backward schedule mismatches on the last rank."""
    from transformer_engine.pytorch._mega_moe_train_route import (
        _bases,
        _clamp_bits,
        _expert_capacity,
    )

    bins = 1 << (world * _expert_capacity(world) - 1).bit_length()
    reports = torch.zeros((world, bins + 9), dtype=torch.int32, device="cuda")
    reports[:, : world * 14] = 1
    reports[:, bins + 2 : -1] = reports.new_tensor(
        [14, 3584, 3072, 8192 * 64 // world, world // 4, 63]
    )
    bases = reports.new_empty(world * 14)
    offsets = reports.new_empty(15)
    sizes = reports.new_empty(28)
    summary = reports.new_empty(world + 4)
    for flag, status in ((0, 0), (16, 7), (32, 9), (8, 6), (4, 4), (2, 5), (1, 1)):
        reports[-1, -2] = 63 ^ flag
        _bases[(world,)](reports, bases, offsets, sizes, summary, world - 1, 14, 16, world, bins)
        assert summary[world].item() == status
        assert sizes[:14].tolist() == [world] * 14
        assert offsets[-1].item() == 14 * 256

    # A plain SwiGLU call uses the last header word for the FP32 clamp.
    reports[:, -2] = 7
    reports[-1, -1] = _clamp_bits(1.0)
    _bases[(world,)](reports, bases, offsets, sizes, summary, world - 1, 14, 16, world, bins)
    assert summary[world].item() == 8


@pytest.mark.parametrize("block,tuned", [(1024, False), (4096, False), (1024, True)])
def test_k3_situ_activation_and_gradients(block, tuned):
    """Check both the fused and DeepEP reductions, including saturated and zero-weight rows."""
    from transformer_engine.pytorch._mega_moe_train import _activation_grad, _save_activation

    torch.manual_seed(73)
    rows, width = 32, 3072
    z = torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16)
    z[:, :width] *= 8
    z[:, width:] *= 50
    prob = torch.rand(rows, device=z.device)
    prob[::4] = 0
    dy = torch.randn_like(z[:, :width])
    y = torch.empty_like(dy)
    raw = torch.empty_like(y, dtype=torch.float32)
    dz, dp = torch.empty_like(z), torch.empty_like(prob)
    _save_activation(z, prob, raw, y, situ=True)
    _activation_grad[(rows,)](
        dy,
        z,
        prob,
        raw if block == 4096 else None,
        dz,
        dp,
        width,
        block,
        SITU=True,
        TUNED_K3=tuned,
        num_warps=8 if tuned else 4,
    )

    g, u = z.requires_grad_().float().chunk(2, dim=-1)
    h = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
    expected = (h * prob.requires_grad_()[:, None]).bfloat16()
    ref_dz, ref_dp = torch.autograd.grad(expected, (z, prob), dy)
    _assert_gradient(y, expected, 0.001)
    _assert_gradient(dz, ref_dz, 0.001)
    _assert_gradient(dp, ref_dp, 0.0001)
    _assert_gradient(dp[::4], ref_dp[::4], 0.0001)


def test_qwen_swiglu_backward_reduction_order():
    from transformer_engine.pytorch._mega_moe_train import _activation_grad

    torch.manual_seed(113)
    rows, width = 4096, 512
    z = torch.randn((rows, 2 * width), dtype=torch.bfloat16, device="cuda")
    dy = torch.randn((rows, width), dtype=z.dtype, device=z.device)
    prob = torch.randn(rows, device=z.device)
    prob[::11] = 0
    reference_dz, reference_dp = torch.empty_like(z), torch.empty_like(prob)
    dz, dp = torch.empty_like(z), torch.empty_like(prob)
    _activation_grad[(rows,)](dy, z, prob, None, reference_dz, reference_dp, width, width)
    _activation_grad[(rows,)](dy, z, prob, None, dz, dp, width, width, TWO_WARPS=True, num_warps=2)
    assert torch.equal(dz.view(torch.int16), reference_dz.view(torch.int16))
    assert torch.equal(dp.view(torch.int32), reference_dp.view(torch.int32))


@pytest.mark.parametrize("width", [2304, 3072])
@pytest.mark.parametrize("save_raw", [False, True])
def test_wide_swiglu_backward_reduction_order(width, save_raw):
    from transformer_engine.pytorch._mega_moe_train import _activation_grad

    torch.manual_seed(149)
    rows = 512
    z = torch.randn((rows, 2 * width), dtype=torch.bfloat16, device="cuda")
    dy = torch.randn((rows, width), dtype=z.dtype, device=z.device)
    prob = torch.randn(rows, device=z.device)
    prob[::11] = 0
    raw = torch.randn((rows, width), device=z.device) if save_raw else None
    route = None
    if width == 2304:
        route = torch.arange(rows, device=z.device)
        route[::3] = -1
        z[::3] = dy[::3] = prob[::3] = float("nan")
        if raw is not None:
            raw[::3] = float("nan")
    reference_dz, reference_dp = torch.empty_like(z), torch.empty_like(prob)
    dz, dp = torch.empty_like(z), torch.empty_like(prob)
    _activation_grad[(rows,)](dy, z, prob, raw, reference_dz, reference_dp, width, 4096, route)
    _activation_grad[(rows,)](dy, z, prob, raw, dz, dp, width, 1024, route)
    assert torch.equal(dz.view(torch.int16), reference_dz.view(torch.int16))
    assert torch.equal(dp.view(torch.int32), reference_dp.view(torch.int32))

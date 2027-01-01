# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Validate V900 MegaMoE independently of grouped GEMMs and swizzled scales."""

import os
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

import transformer_engine.pytorch as te
from transformer_engine.pytorch.utils import is_ppu_device


pytestmark = pytest.mark.skipif(
    not is_ppu_device() or torch.cuda.get_device_capability() != (9, 0), reason="requires V900"
)


def _decode(x, column=False):
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=not column, columnwise=column)
    q.optimize_for_gemm = False
    t = q(x.contiguous())
    m, n = x.shape
    if column:
        data = t._columnwise_data
        scales = t._columnwise_scale_inv[: m // 32, :n].repeat_interleave(32, 0)
    else:
        data = t._rowwise_data
        scales = t._rowwise_scale_inv[:m, : n // 32].repeat_interleave(32, 1)
    return data.view(torch.float8_e4m3fn).float() * torch.exp2(scales.float() - 127)


@torch.no_grad()
def _reference(x, ids, probs, w1, w2, dy, limit=None, *, kimi=False):
    def mm(left, right):
        # Independent FP32 oracle. Avoid TF32 and the device GEMM backend under test.
        return (left.cpu() @ right.cpu()).to(left.device)

    # Keep independent FP32 slot buffers. In wgrad, the reduction axis changes
    # and both operands have to be requantized down the token dimension.
    out = x.new_zeros((*ids.shape, x.size(1)), dtype=torch.float32)
    dx = torch.zeros_like(out)
    dp = torch.zeros_like(probs)
    dw1, dw2 = ([torch.zeros_like(w) for w in weights] for weights in (w1, w2))
    for expert, (a, b) in enumerate(zip(w1, w2)):
        rows, slots = torch.where(ids == expert)
        count = rows.numel()
        if not count:
            continue
        pad = (-count) % 128
        src = F.pad(x[rows], (0, 0, 0, pad))
        score = F.pad(probs[rows, slots], (0, pad))[:, None]
        grad = F.pad(dy[rows], (0, 0, 0, pad))
        z = mm(_decode(src), _decode(a).T).bfloat16()
        g, u = z.float().chunk(2, dim=1)
        if limit is not None:
            live = torch.cat((g <= limit, u.abs() <= limit), 1)
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        s = g.sigmoid()
        if kimi:
            tg, tu = (g / 4).tanh(), (u / 25).tanh()
            gate, u = 4 * tg * s, 25 * tu
            act = gate * u
        else:
            act = g * s * u
        y = (act * score).bfloat16()
        fwd = mm(_decode(y), _decode(b).T).bfloat16()
        out[rows, slots] = fwd[:count].float()
        dh = mm(_decode(grad), _decode(b, True)).bfloat16().float()
        dp[rows, slots] = (dh * act).sum(1)[:count]
        da = dh * score
        if kimi:
            dz = torch.cat(
                (da * u * (s * (1 - tg.square()) + gate * (1 - s)), da * gate * (1 - tu.square())),
                1,
            ).bfloat16()
        else:
            dz = torch.cat((da * u * s * (1 + g * (1 - s)), da * (g * s)), 1).bfloat16()
        if limit is not None:
            dz.masked_fill_(~live, 0)
        ds = mm(_decode(dz), _decode(a, True)).bfloat16()
        dx[rows, slots] = ds[:count].float()
        dw2[expert] = mm(_decode(grad, True).T, _decode(y, True)).bfloat16()
        dw1[expert] = mm(_decode(dz, True).T, _decode(src, True)).bfloat16()
    return (out.sum(1).bfloat16(), dx.sum(1).bfloat16(), dp, *dw1, *dw2)


@pytest.mark.parametrize("tokens,hidden,width", [(513, 512, 256), (97, 256, 512), (1, 128, 128)])
@pytest.mark.parametrize("limit", [None, 0.5])
def test_v900_mxfp8_mega_moe(tokens, hidden, width, limit):
    rng = torch.Generator(device="cuda").manual_seed(422)

    def sample(m, n, scale=1.0):
        return (torch.randn(m, n, device="cuda", generator=rng) * scale).bfloat16().requires_grad_()

    x = sample(tokens, hidden)
    dy = sample(tokens, hidden)
    # Repeated routes, zero scores, dropped slots and an empty last expert.
    ids = torch.randint(-1, 3, (tokens, 3), device="cuda", dtype=torch.int32, generator=rng)
    ids[0, :].fill_(-1 if tokens == 1 else 1)
    prob = torch.rand(tokens, 3, device="cuda", generator=rng)
    prob[0, 0] = 0
    prob.requires_grad_()
    w1 = [sample(2 * width, hidden, hidden**-0.5) for _ in range(4)]
    w2 = [sample(hidden, width, width**-0.5) for _ in range(4)]
    ref = _reference(x, ids, prob, w1, w2, dy, limit)
    out = te.mxfp8_mega_moe(x, ids, prob, w1, w2, clamp_value=limit)
    grads = torch.autograd.grad(out, (x, prob, *w1, *w2), dy)
    for i, (got, expected) in enumerate(zip((out, *grads), ref)):
        assert got.dtype == expected.dtype and got.shape == expected.shape
        if not torch.count_nonzero(expected):
            assert not torch.count_nonzero(got)
        else:
            error = (got.float() - expected.float()).norm() / expected.float().norm()
            assert error < 0.012, (i, error.item())
    with torch.no_grad():
        torch.testing.assert_close(
            te.mxfp8_mega_moe(x, ids, prob, w1, w2, clamp_value=limit), out, atol=0, rtol=0
        )


@pytest.fixture(scope="module")
def ep8_group():
    """Share one rendezvous and communicator across the two torchrun cases."""
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    try:
        yield rank, device
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "heights,cols",
    [
        ([128], 128),
        ([0, 128, 0, 384, 256, 0], 512),
        ([128, 0] * 16, 256),
        # Exercise the dispatch boundaries at 5 and 20 Mi elements.
        ([128, 0, 896], 5120),
        ([384, 0, 3712], 5120),
        ([0, 128, 0, 384, 1536, 2048, 4096, 0], 3584),
        # New tile cutoff and both sides of the expert scan boundary.
        ([128, 0, 32640], 512),
        ([128, 0] * 16 + [128], 128),
        ([0] * 31 + [128, 384] + [0] * 22 + [512], 512),
        ([0] * 63 + [128], 128),
    ],
)
def test_expert_quantize_transpose(heights, cols, monkeypatch):
    """Compare every output byte, including per-expert scale-panel order."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import _mega_moe_mx as mx

    splits = torch.tensor(heights, device="cuda", dtype=torch.int64)
    x = torch.randn(sum(heights), cols, device="cuda", dtype=torch.bfloat16)
    x[:32, :32] = 0
    x[32, :8] = torch.tensor(
        [-0.0, -448.0, 448.0, 450.0, 224.0, 0.002, float("nan"), float("inf")],
        device=x.device,
    )
    x[64:96, 64:96] = 2.0**-125
    # Isolate the E4M3 maximum and the next BF16 value in separate 32x32 blocks.
    x[96:128, :32] = 448.0
    x[96:128, 32:64] = 450.0
    monkeypatch.setenv("NVTE_V900_MX_GROUP_QUANTIZE", "0")
    ref = mx._quantize(x, splits, columnwise=True)
    row, col, sr, sc = tex._v900_mxfp8_quantize_transpose(x, splits)
    expected = torch.cat(
        [part.T.contiguous().flatten() for part in ref.columnwise_data.view_as(x).split(heights)]
    )
    assert torch.equal(row, ref.rowwise_data)
    assert torch.equal(sr, ref.scale_inv)
    assert torch.equal(col, expected)
    assert torch.equal(sc, ref.columnwise_scale_inv)


@pytest.mark.parametrize("groups", [1, 4, 32, 33, 56, 64])
def test_expert_quantize_transpose_replay(groups, monkeypatch):
    """Re-read the device splits after capture and transpose within each expert."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import _mega_moe_mx as mx

    monkeypatch.setenv("NVTE_V900_MX_GROUP_QUANTIZE", "0")
    monkeypatch.setenv("NVTE_MOE_MX_QUANT_TRANSPOSE", "1")
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(32768, 512, dtype=torch.bfloat16, device="cuda")
        x[:128, :128].zero_()
        splits = torch.zeros(groups, device=x.device, dtype=torch.int64)
        splits[0] = x.size(0)
        assert mx._use_fused_mx(x, 256, splits)
        tex._v900_mxfp8_quantize_transpose(x, splits)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            row, col, sr, sc = tex._v900_mxfp8_quantize_transpose(x, splits)
        for start, stop in [(0, groups - 1), (min(31, groups - 1), min(32, groups - 1))]:
            sizes = [0] * groups
            sizes[start] += 384
            sizes[stop] += x.size(0) - 384
            splits.copy_(torch.tensor(sizes, dtype=torch.int64, device=x.device))
            x.neg_()
            graph.replay()
            ref = mx._quantize(x, splits, columnwise=True)
            assert torch.equal(row, ref.rowwise_data)
            assert torch.equal(sr, ref.scale_inv)
            assert torch.equal(sc, ref.columnwise_scale_inv)
            expected = torch.cat(
                [p.T.contiguous().flatten() for p in ref.columnwise_data.view_as(x).split(sizes)]
            )
            assert torch.equal(col, expected)


def test_expert_quantize_transpose_group_limit():
    """Reject split lists beyond the two per-lane values accepted by the launcher."""
    import transformer_engine_torch as tex

    x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    splits = torch.zeros(65, device=x.device, dtype=torch.int64)
    splits[0] = 128
    with pytest.raises(RuntimeError, match="1..64"):
        tex._v900_mxfp8_quantize_transpose(x, splits)


def test_mx_training_quantize_transpose_toggle(monkeypatch):
    """The same inputs must give identical fprop, dgrad, dP and expert wgrad."""
    from transformer_engine.pytorch import _mega_moe_mx as mx

    torch.manual_seed(107)
    tokens, hidden, width = 777, 512, 256

    def sample(m, n):
        return (torch.randn(m, n, device="cuda") * 0.05).bfloat16().requires_grad_()

    x, grad = sample(tokens, hidden), sample(tokens, hidden)
    ids = torch.randint(-1, 3, (tokens, 2), device="cuda", dtype=torch.int32)
    probs = torch.rand(tokens, 2, device="cuda", requires_grad=True)
    w1 = [sample(2 * width, hidden) for _ in range(4)]
    w2 = [sample(hidden, width) for _ in range(4)]

    def run(enabled):
        monkeypatch.setenv("NVTE_MOE_MX_QUANT_TRANSPOSE", str(int(enabled)))
        shape = torch.full((4,), 128, dtype=torch.int64, device="cuda")
        assert mx._use_fused_mx(x[:512], width, shape) == enabled
        out = te.mxfp8_mega_moe(x, ids, probs, w1, w2)
        return (out, *torch.autograd.grad(out, (x, probs, *w1, *w2), grad))

    monkeypatch.setenv("NVTE_V900_MX_GROUP_QUANTIZE", "0")
    reference = run(False)
    monkeypatch.setenv("NVTE_V900_MX_GROUP_QUANTIZE", "1")
    for result in (run(False), run(True)):
        for actual, expected in zip(result, reference):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("groups,m,n", [(2, 128, 512), (6, 512, 256), (32, 128, 128)])
def test_v900_mx_weight_list(groups, m, n):
    """Discrete, non-adjacent input tensors must keep their individual scale boundaries."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import _mega_moe_mx as mx

    weights = [torch.randn(m, n, dtype=torch.bfloat16, device="cuda") for _ in range(groups)]
    weights.reverse()
    weights[0][0, :5] = torch.tensor([0.0, -0.0, 448, -450, float("inf")], device="cuda")
    row, col, sr, sc = tex._v900_mxfp8_multi_quantize(weights)
    ref = mx._weights(weights, True)
    for i, w in enumerate(ref):
        assert torch.equal(row.view(groups, m, n)[i], w._rowwise_data)
        assert torch.equal(col.view(groups, n, m)[i], w._columnwise_data.T)
        assert torch.equal(sr.view(groups, -1)[i], w._rowwise_scale_inv.flatten())
        assert torch.equal(sc.view(groups, -1)[i], w._columnwise_scale_inv.flatten())


def test_v900_mx_weight_list_guards():
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import _mega_moe_mx as mx

    x = torch.empty((128, 256), dtype=torch.bfloat16, device="cuda")
    for invalid in ([x, x.T], [x, x.float()], [x] * 33, [x, x[:, :128]]):
        assert not mx._use_weight_list(invalid)
        with pytest.raises(RuntimeError):
            tex._v900_mxfp8_multi_quantize(invalid)


@pytest.mark.parametrize("stacked", [False, True])
def test_v900_mx_nn_weight_pack(stacked):
    """Unswizzle each physical NN panel and compare both K32 quantizations with NT."""
    from transformer_engine.pytorch import _mega_moe_mx_single as stage

    torch.manual_seed(217)
    e, m, k = 14, 256, 384
    w = torch.randn(e, m, k, dtype=torch.bfloat16, device="cuda")
    w[0, :32, :32] = 0
    w[-1, ::32, ::8] *= 512
    weights = [w] if stacked else list(reversed(w.unbind()))
    cache = {}
    nt = stage._pack(weights, cache, "fc1", True)
    nn = stage._pack(weights, cache, "fc1", True, nn=True)
    assert nn is stage._pack(weights, cache, "fc1", True, nn=True)

    def unpack(packed, rows, cols):
        # Each 128-column slab stores SW128 rows. The sector number within
        # each 128-byte row is XORed with the low three bits of the row.
        physical = packed.view(e, cols // 128, rows, 128)
        sector = torch.arange(rows, device=packed.device)[:, None] % 8
        offsets = torch.arange(128, device=packed.device) ^ (sector * 16)
        logical = physical.gather(-1, offsets.expand_as(physical))
        return logical.transpose(1, 2).reshape(e, rows, cols)

    def lane_order(scales):
        # Convert each set of 32 scale vectors from logical B rows
        # to consumer lanes. Each 16-byte vector stays intact.
        return scales.view(-1, 4, 8, 16).transpose(1, 2).reshape(-1)

    def check_layout(ref, result):
        row, col, sr, sc = result
        assert torch.equal(unpack(row, m, k), ref[0].view(e, m, k))
        assert torch.equal(unpack(col, k, m), ref[1].view(e, k, m))
        assert torch.equal(sr, lane_order(ref[2]))
        assert torch.equal(sc, lane_order(ref[3]))

    check_layout(nt, nn)
    # Both models consume lane-ordered scales. Keep the model in the cache key.
    plain = stage._pack(weights, cache, "fc1", False, nn=True)
    assert plain is not nn
    check_layout(nt, plain)
    check_layout(nt, stage._pack(weights, cache, "fc1", True, nn=True))
    assert stage._pack(weights, cache, "fc1", True) is not nn
    if stacked:
        w.grad = torch.randn_like(w)
        updated = stage._pack(weights, cache, "fc1", True, sgd_lr=0.125, nn=True)
        assert updated is stage._pack(weights, cache, "fc1", True, nn=True)
        check_layout(stage._pack(weights, None, "fc1", True), updated)
        assert not torch.equal(nn[0], updated[0])


@pytest.mark.skipif(os.getenv("WORLD_SIZE") != "8", reason="launch with torchrun on one V900 node")
@pytest.mark.parametrize(
    "tokens,nn",
    [(n, False) for n in (2048, 4096, 8192, 16384, 24576, 32768)] + [(4096, True), (8192, True)],
)
def test_v900_mx_bf16_pull_ep8(monkeypatch, ep8_group, tokens, nn):
    """Check both cooperative kernels against the generic TE path on the original BF16 inputs."""
    from transformer_engine.pytorch import _mega_moe_mx_single as stage, _mega_moe_mx as mx

    rank, device = ep8_group
    monkeypatch.setenv("NVTE_V900_MAIN_GRAD", "1")
    monkeypatch.setenv("NVTE_V900_MX_DW_K48", "1")
    monkeypatch.setenv("NVTE_MOE_EP8_FUSED", "1")
    monkeypatch.setenv("NVTE_V900_MOE_NN", str(int(nn)))
    monkeypatch.setenv("NVTE_V900_MOE_EARLY_ROUTE", "1")
    torch.manual_seed(410 + rank)

    def sample(m, n):
        return torch.randn(m, n, dtype=torch.bfloat16, device=device)

    x = sample(tokens, 5120).requires_grad_()
    dy = sample(tokens, 5120)
    ids = torch.rand(tokens, 48, device=device).topk(6).indices.int()
    ids[1, 0] = ids[1, 1]
    ids[0, :] = -1
    probs = torch.rand(tokens, 6, device=device).softmax(-1).requires_grad_()
    weights = [
        torch.nn.Parameter(0.012 * sample(n, k))
        for n, k in [(4608, 5120), (5120, 2304)]
        for _ in range(6)
    ]

    def step(inp, grad, cache=None):
        for w in weights:
            w.main_grad = torch.zeros_like(w, dtype=torch.float32)
            w.grad_added_to_main_grad = False
            w.grad = None
        inp.grad = probs.grad = None
        y = te.mxfp8_mega_moe(
            inp,
            ids,
            probs,
            weights[:6],
            weights[6:],
            ep_group=dist.group.WORLD,
            clamp_value=10.0,
            weight_cache=cache,
        )
        y.backward(grad)
        assert all(w.grad_added_to_main_grad for w in weights)
        return y.detach(), inp.grad, probs.grad, *(w.main_grad for w in weights)

    cache = {}
    with patch.object(stage, "launch", wraps=stage.launch) as dispatch:
        got = step(x, dy, cache)
    names = [c.args[0] for c in dispatch.call_args_list]
    assert names == ["mx_weight_nt", "mx_weight_nt", "nvte_mega_moe_fwd", "nvte_mega_moe_bwd"]
    assert all(c.kwargs["nn"] == nn for c in dispatch.call_args_list)
    del dispatch
    assert all(torch.isfinite(v.norm()) for v in got)
    assert all(torch.count_nonzero(v[0]) == 0 for v in got[:3])
    if tokens in (4096, 8192, 16384):
        # The generic path independently quantizes row and column blocks from BF16.
        prepare = mx.prepare

        def regular(*args, **kwargs):
            kwargs["fused_mx"] = False
            return prepare(*args, **kwargs)

        with patch.object(mx, "prepare", regular):
            # Only the generic RTC path uses the two K48 grouped dW schedules.
            monkeypatch.setenv("NVTE_V900_MOE_DW_EARLY_B", "1")
            ref = step(x, dy)
            if tokens == 16384:
                monkeypatch.setenv("NVTE_V900_MOE_DW_EARLY_B", "0")
                other = step(x, dy)
                assert all(torch.equal(a, b) for a, b in zip(ref, other, strict=True))
                del other
        for a, b in zip(got, ref, strict=True):
            assert (a.float() - b.float()).norm() < 1e-3 * b.float().norm()
        del ref
        if tokens == 16384:
            return
        with patch.object(stage, "launch", wraps=stage.launch) as dispatch:
            repeat = step(x, dy, cache)
        calls = list(dispatch.call_args_list)
        if nn:
            # Dropped slots cancel the queued launch on the device. Only the
            # ordinary launch may consume the new routes, using cached packs.
            queued = calls.pop(0)
            assert queued.args[0] == "nvte_mega_moe_fwd"
            assert queued.kwargs["data"].item() == -1
        assert [c.args[0] for c in calls] == ["nvte_mega_moe_fwd", "nvte_mega_moe_bwd"]
        assert calls[0].kwargs["data"] == 0
        del calls
        assert all(torch.equal(a, b) for a, b in zip(got, repeat, strict=True))
        del repeat, dispatch
        before = cache.copy()
        with torch.no_grad():
            weights[0].mul_(0.5)
        edited = step(x, dy, cache)
        assert cache["fc1"] is not before["fc1"] and cache["fc2"] is before["fc2"]
        fresh = step(x, dy)
        assert all(torch.equal(a, b) for a, b in zip(edited, fresh, strict=True))


@pytest.mark.skipif(os.getenv("WORLD_SIZE") != "8", reason="launch with torchrun on one V900 node")
@pytest.mark.parametrize(
    "e,enable_nn",
    [(1, True), (6, True), (12, False), (12, True), (14, False), (14, True), (112, True)],
)
def test_v900_mx_bf16_pull_remote_expert(monkeypatch, ep8_group, e, enable_nn):
    """One remote expert per rank. Identical seeds allow a local FP32 oracle."""
    from transformer_engine.pytorch import _mega_moe_mx_single as stage

    rank, device = ep8_group
    torch.manual_seed(65)
    kimi = e in (14, 112)
    h, i, top = (3584, 3072, 16) if kimi else ((8192, 2048, 10) if e == 12 else (5120, 2304, 6))
    limit = 10.0 if h == 5120 else None
    n = 4096

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    x = rand(n, h).requires_grad_()
    dy = rand(n, h) * 0.125
    ids = torch.full((n, top), -1, device=device, dtype=torch.int32)
    # The last K3 expert tests byte offsets beyond 2 GiB.
    ids[:256, 0] = ((rank + 1) % 8) * e + e - 1
    p = torch.rand(n, top, device=device, requires_grad=True)
    a = rand(2 * i, h) * (h**-0.5)
    b = rand(h, i) * (i**-0.5)

    def stacked(w):
        v = w.new_zeros((e, *w.shape))
        v[-1].copy_(w)
        return v.requires_grad_()

    w1, w2 = stacked(a), stacked(b)
    args = (w1, w2) if kimi else (list(w1.unbind()), list(w2.unbind()))
    opts = dict(activation="k3") if kimi else dict(clamp_value=limit)
    monkeypatch.setenv("NVTE_V900_MOE_NN", str(int(enable_nn)))
    with patch.object(stage, "launch", wraps=stage.launch) as dispatch:
        y = te.mxfp8_mega_moe(x, ids, p, *args, ep_group=dist.group.WORLD, **opts)
        monkeypatch.setenv("NVTE_V900_MOE_NN", str(int(not enable_nn)))
        y.backward(dy)
    assert [c.args[0] for c in dispatch.call_args_list] == [
        "mx_weight_nt",
        "mx_weight_nt",
        "nvte_mega_moe_fwd",
        "nvte_mega_moe_bwd",
    ]
    for call in dispatch.call_args_list:
        assert call.kwargs["nn"] == (e > 1 and enable_nn)
    fwd, bwd = dispatch.call_args_list[-2:]
    assert fwd.kwargs["grid"] == (140 if e == 14 or (e == 112 and enable_nn) else 141)
    assert bwd.kwargs["grid"] == (140 if e == 14 else 141)
    del dispatch
    if kimi:
        # Reduce in slices to bound the int64 temporary for 112 stacked experts.
        for w in (w1, w2):
            counts = [torch.count_nonzero(t) for t in w.grad[:-1].split(4)]
            assert not torch.stack(counts).sum()
    local = ids.clone()
    local[:256, 0] = 0
    with torch.no_grad():
        ref = _reference(
            x,
            local,
            p,
            [a],
            [b],
            dy,
            limit,
            kimi=kimi,
        )
        for got, expected in zip((y, x.grad, p.grad, w1.grad[-1], w2.grad[-1]), ref, strict=True):
            error = (got.float() - expected.float()).norm() / expected.float().norm()
            assert error < 0.012, error.item()
        if not kimi:
            ids.fill_(-1)
            empty = te.mxfp8_mega_moe(x, ids, p, *args, ep_group=dist.group.WORLD, **opts)
            assert not torch.count_nonzero(empty)


@pytest.mark.skipif(os.getenv("WORLD_SIZE") != "8", reason="launch with torchrun on one V900 node")
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize(
    "case",
    ["random", "pull", "scatter", "split", "padding", "dx_only", "direct", "dx_short",
     "prefix", "joint"],
)
def test_v900_mx_nn_tail(monkeypatch, ep8_group, accumulate, case):
    """Exercise both static and dynamic panels with an empty rank and dropped slots."""
    from transformer_engine.pytorch import _mega_moe_mx_single as stage

    rank, device = ep8_group
    torch.manual_seed(807 + rank)
    monkeypatch.delenv("NVTE_V900_MOE_ALL_K48", raising=False)
    monkeypatch.setenv("NVTE_MOE_EP8_FUSED", "1")
    monkeypatch.setenv("NVTE_V900_MAIN_GRAD", "1")
    monkeypatch.setenv("NVTE_V900_MOE_FWD_K48", "1")
    monkeypatch.setenv("NVTE_V900_MOE_FWD_DX_K48", str(int(case == "joint")))
    monkeypatch.setenv("NVTE_V900_MOE_DX_K48", str(int(case in ("dx_only", "dx_short"))))
    monkeypatch.setenv("NVTE_V900_MOE_DW_K48", "0")

    def rand(*shape, std=1.0):
        return torch.empty(shape, dtype=torch.bfloat16, device=device).normal_(std=std)

    tokens = 8192 if case == "scatter" else 4096
    x = rand(tokens, 3584).requires_grad_()
    dy = rand(tokens, 3584, std=0.125)
    weights = [
        torch.nn.Parameter(rand(14, m, n, std=n**-0.5)) for m, n in [(6144, 3584), (3584, 3072)]
    ]
    # Cover the old 18/21/27 and current 15/33 pull boundaries. Even CTAs
    # without a row must publish the last one-panel batch. For 14 local
    # experts, K3 FC2 starts interleaving at 448 panels by default and
    # 224 with all-K48. K3 first publishes a dH prefix at nine
    # panels with 100 compute CTAs and 24 columns per panel.
    if case not in ("random", "direct"):
        panels = {
            "scatter": (447, 448, 449, 223, 224, 225, 7, 0),
            "pull": (20, 21, 22, 26, 27, 28, 1, 0),
            "split": (17, 18, 19, 32, 33, 34, 8, 0),
            "padding": (29, 30, 31, 44, 45, 46, 13, 0),
            "dx_only": (39, 40, 41, 59, 60, 61, 13, 0),
            "dx_short": (1, 2, 3, 5, 8, 14, 15, 0),
            "prefix": (7, 8, 9, 10, 14, 15, 16, 0),
            "joint": (7, 8, 9, 15, 16, 29, 30, 0),
        }[case]
        target = (rank + 1) % 8
        ids = torch.full((tokens, 16), -1, dtype=torch.int32, device=device)
        if case in ("padding", "dx_only"):
            # The first dH batch uses per-panel arrivals starting at
            # 30 panels for the joint schedule and 40 in dX-only mode.
            # Alternate full and half-empty final pairs across experts.
            # The 128th row is still in the first half, 129 needs both.
            if panels[target]:
                tail = (1, 127, 128, 129, 255, 256, 128, 129, 1, 127, 128, 129, 255)
                assigned = 0
                for expert, last in enumerate(tail):
                    count = (panels[target] + 12 - expert) // 13
                    valid = (count - 1) * 256 + last
                    ids.view(-1)[assigned : assigned + valid] = 14 * target + expert
                    assigned += valid
                assert assigned <= ids.numel()
        elif case in ("scatter", "split"):
            # Keep expert 13 empty and vary the stripe remainder by expert.
            count = panels[target]
            experts = torch.arange(count, dtype=torch.int32, device=device) % 13
            ids.view(-1, 256)[:count] = 14 * target + experts[:, None]
        else:
            rows = panels[target] * 256
            ids[: min(rows, tokens), 0] = 14 * target
            ids[: max(rows - tokens, 0), 1] = 14 * target + 1
    else:
        # Rank 7 owns no rows. One expert on each other rank is also empty.
        ids = torch.rand(4096, 7 * 13, device=device).topk(16).indices.int()
        ids += ids // 13
        if case == "random":
            ids[0] = -1
        ids[1, 0] = ids[1, 1]
    p = torch.rand(ids.shape, device=device).softmax(-1).requires_grad_()
    cache = {}

    def step(nn, *, guarded=False):
        monkeypatch.setenv("NVTE_V900_MOE_NN", str(int(nn)))
        x.grad = p.grad = None
        for w in weights:
            w.grad = None
            if accumulate:
                w.main_grad = torch.full_like(w, 0.125, dtype=torch.float32)
                w.grad_added_to_main_grad = False
        with patch.object(stage, "launch", wraps=stage.launch) as dispatch:
            y = te.mxfp8_mega_moe(
                x, ids, p, *weights, ep_group=dist.group.WORLD, weight_cache=cache, activation="k3"
            )
            y.backward(dy)
        main = [c for c in dispatch.call_args_list if c.args[0].startswith("nvte_mega_moe_")]
        if guarded:
            # A cache hit queues a bounded launch on every rank. Dropped
            # routes and the empty owner force it to retire without work.
            early = main.pop(0)
            assert early.args[0] == "nvte_mega_moe_fwd" and early.kwargs["nn"]
            assert isinstance(early.kwargs["data"], torch.Tensor)
            assert not any(c.args[0] == "mx_weight_nt" for c in dispatch.call_args_list)
        assert len(main) == (0 if rank == 7 else 2)
        assert all(c.kwargs["nn"] == nn for c in main)
        if main:
            fields = main[-1].kwargs
            rows = fields["rows"]
            if case not in ("random", "direct"):
                assert rows == panels[rank] * 256
            assert isinstance(fields["dp"], int) == (nn and case == "direct")
            for call in main:
                assert call.kwargs["sync"].numel() == 6 + (rows // 256 if nn else 0)
            keys = ("act_csf", "csx", "csdy", "csy")
            for spec, key in zip(fields["maps"][4:], keys, strict=True):
                data, channels, stride, _ = spec
                assert stride == rows + (128 if nn else 0)
                assert data.shape == (channels, stride)
                assert fields[key].numel() == channels * rows // 32
        if accumulate:
            assert all(w.grad_added_to_main_grad for w in weights)
        dw = [w.main_grad if accumulate else w.grad for w in weights]
        for grad in dw:
            untouched = grad if rank == 7 else grad[-1]
            assert torch.all(untouched == (0.125 if accumulate else 0))
        return y.detach(), x.grad, p.grad, *dw

    if case in ("padding", "dx_only"):
        # A cold, sparse route needs less space than the queued launch.
        # Reserve that launch's full capacity even when running this test alone.
        from transformer_engine.pytorch._mega_moe_train_route import _scratch

        _scratch(dist.group.WORLD, device, 2 * (ids.numel() + weights[0].size(0) * 256))

    ref = step(False)
    result = step(True)
    for got, expected in zip(result, ref, strict=True):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    if case in ("padding", "dx_only"):
        # Change the RTC key without repacking W. K48 may change the
        # reduction order in the weight gradients only.
        del ref
        monkeypatch.setenv("NVTE_V900_MOE_DW_K48", "1")
        monkeypatch.setenv("NVTE_V900_MOE_EARLY_ROUTE", "1")
        mixed = step(True, guarded=True)
        for got, expected in zip(mixed[:3], result[:3], strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        if accumulate:
            torch.testing.assert_close(mixed[-1], result[-1], rtol=0, atol=0)
        for got, expected in zip(mixed[3:], result[3:], strict=True):
            denom = torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
            assert torch.linalg.vector_norm(got.float() - expected.float()) <= 1e-3 * denom

    if case == "scatter":
        # The new stripe order must write the same local and peer slots.
        # FWD already uses K48, so every output bit must match.
        del ref
        monkeypatch.setenv("NVTE_V900_MOE_ALL_K48", "1")
        monkeypatch.setenv("NVTE_V900_MOE_EARLY_ROUTE", "0")
        torch.testing.assert_close(step(True)[0], result[0], rtol=0, atol=0)

    if case == "dx_only":
        # Reuse both W packs and switch dH and FP32 dW2 without changing
        # the dX schedule. Disable the independent dX and dW switches.
        monkeypatch.setenv("NVTE_V900_MOE_ALL_K48", "1")
        monkeypatch.setenv("NVTE_V900_MOE_DX_K48", "0")
        monkeypatch.setenv("NVTE_V900_MOE_DW_K48", "0")
        all_k48 = step(True, guarded=True)
        for got, expected in zip(all_k48, result, strict=True):
            denom = torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
            assert torch.linalg.vector_norm(got.float() - expected.float()) <= 0.01 * denom


@pytest.mark.skipif(os.getenv("WORLD_SIZE") != "8", reason="launch with torchrun on one V900 node")
@pytest.mark.parametrize("stacked,e", [(True, 56), (True, 112), (False, 24), (False, 48)])
def test_v900_dw1_grad_maps(monkeypatch, ep8_group, stacked, e):
    """Replace main_grad without repacking W. A stale map writes the old buffer."""
    rank, device = ep8_group
    torch.manual_seed(148 + rank)
    for key in ("NVTE_MOE_EP8_FUSED", "NVTE_V900_MAIN_GRAD", "NVTE_V900_MOE_NN"):
        monkeypatch.setenv(key, "1")
    h, i, top = (3584, 3072, 16) if stacked else (5120, 2304, 6)
    monkeypatch.setenv("NVTE_V900_MOE_FWD_DX_K48", "0")
    monkeypatch.setenv("NVTE_V900_MOE_DX_K48", "1")

    def sample(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16)

    a = torch.nn.Parameter(sample(e, 2 * i, h) * h**-0.5)
    b = torch.nn.Parameter(sample(e, h, i) * i**-0.5)
    x = sample(2048, h).requires_grad_()
    dy = sample(2048, h) * 0.125
    ids = torch.full((2048, top), -1, dtype=torch.int32, device=device)
    ids[:129, 0] = ((rank + 1) % 8) * e + e - 1
    p = torch.rand(ids.shape, device=device, requires_grad=True)
    if stacked:
        groups = (a, b)
        masters = groups
        opts = dict(activation="k3")
    else:
        groups = tuple(tuple(torch.nn.Parameter(w) for w in v.unbind()) for v in (a, b))
        masters = (*groups[0], *groups[1])
        opts = dict(clamp_value=10.0)
    cache = {}

    def run(initial):
        for w in masters:
            w.main_grad = torch.full_like(w, initial, dtype=torch.float32)
            w.grad_added_to_main_grad = False
        y = te.mxfp8_mega_moe(
            x, ids, p, *groups, ep_group=dist.group.WORLD, weight_cache=cache, **opts
        )
        y.backward(dy)
        assert all(w.grad_added_to_main_grad for w in masters)
        if stacked:
            return [(w.main_grad[0], w.main_grad[-1]) for w in masters]
        return [(group[0].main_grad, group[-1].main_grad) for group in groups]

    # Populate the reference through the mapped/atomic path. The next
    # call must honor the replacement pointers and the regular policy.
    from transformer_engine.pytorch import _mega_moe_mx_rtc as rtc

    with patch.object(rtc, "_bulk_dw_mask", return_value=0):
        first = run(0)
    originals = [old.clone() for _, old in first]
    second = run(0.125)
    for (empty, old), original, (untouched, new) in zip(first, originals, second):
        assert torch.count_nonzero(original) and not torch.count_nonzero(empty)
        assert torch.all(untouched == 0.125)
        torch.testing.assert_close(old, original, rtol=0, atol=0)
        torch.testing.assert_close(new, original + 0.125, rtol=0, atol=0)


@pytest.mark.skipif(os.getenv("WORLD_SIZE") != "8", reason="launch with torchrun on one V900 node")
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize(
    "h,i,top,e",
    [
        (8192, 2048, 10, 12),
        (8192, 2048, 10, 24),
        (8192, 2048, 10, 48),
        (8192, 2048, 10, 96),
        (5120, 2304, 6, 24),
        (5120, 2304, 6, 48),
        (3584, 3072, 16, 56),
        (3584, 3072, 16, 112),
    ],
)
def test_v900_split_dw2_tail(monkeypatch, ep8_group, h, i, top, e, accumulate):
    """Check peer output and split gradients across sparse 128-row tails."""
    from transformer_engine.pytorch import _mega_moe_mx_rtc as rtc

    rank, device = ep8_group
    torch.manual_seed(185 + rank)
    monkeypatch.delenv("NVTE_V900_MOE_ALL_K48", raising=False)
    for key in ("NVTE_MOE_EP8_FUSED", "NVTE_V900_MAIN_GRAD", "NVTE_V900_MOE_NN"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("NVTE_V900_MOE_FWD_K48", "1")
    monkeypatch.setenv("NVTE_V900_MOE_FWD_DX_K48", "0")
    monkeypatch.setenv("NVTE_V900_MOE_DW_K48", "1")
    combined_qwen = h == 8192 and e in (12, 24)
    qwen48 = h == 8192 and e == 48
    kimi56 = h == 3584 and e == 56
    opts = {}
    if h == 3584:
        opts["activation"] = "k3"
    elif h == 5120:
        opts["clamp_value"] = 10.0

    def sample(*shape, std=1.0):
        return torch.empty(shape, device=device, dtype=torch.bfloat16).normal_(std=std)

    a = tuple(torch.nn.Parameter(sample(2 * i, h, std=h**-0.5)) for _ in range(e))
    b = tuple(torch.nn.Parameter(sample(h, i, std=i**-0.5)) for _ in range(e))
    x = sample(2048, h).requires_grad_()
    dy = sample(2048, h, std=0.125)
    ids = torch.full((2048, top), -1, dtype=torch.int32, device=device)
    counts = (1, 31, 32, 33, 47, 48, 49, 96, 97, 127, 128, 129, 255, 256, 257, 384)
    if h == 8192 and e == 12:
        # Exercise empty experts and both odd and even K128 reductions.
        counts = (1, 32, 33, 127, 128, 129, 255, 256, 257, 384)
    if h == 8192 and e == 96:
        # Reach 24 panels so the third static wave swaps adjacent panels.
        counts += (1, 2, 3, 4, 5, 6)
    assert sum(counts) <= ids.shape[0] and len(counts) < e
    start = 0
    for expert, count in enumerate(counts):
        # Retain the same nonempty experts per owner and exercise both
        # local and remote FC2 writes on either side of the M128 boundary.
        owner = (rank + (expert % 2 if h == 8192 else 1)) % 8
        ids[start : start + count, 0] = owner * e + expert
        start += count
    if h == 8192 and e == 96 and accumulate:
        # Exercise all three batches of three and the last slot in dX.
        # The first 32 tokens use experts 0 and 1 in slot zero. Adding 32
        # rows to experts 2-10 keeps their original 256-row panel counts.
        for slot in range(1, top):
            expert = slot + 1
            ids[:32, slot] = (rank + expert % 2) % 8 * e + expert
    p = torch.rand(ids.shape, device=device, requires_grad=True)
    cache = {}

    saved_columns = []
    saved_gate_up = None

    def run(separate_dx, mask=None):
        nonlocal saved_gate_up
        # Qwen with 12 or 24 local experts keeps dH, dW2 and the dX prefix fused.
        split = separate_dx and not combined_qwen
        monkeypatch.setenv("NVTE_V900_MOE_DX_K48", str(int(separate_dx)))
        x.grad = p.grad = None
        for index, w in enumerate((*a, *b)):
            w.grad = None
            if accumulate:
                w.main_grad = torch.full_like(w, 0.125, dtype=torch.float32)
                if index % e < len(counts):
                    # Expose a preload from the wrong warp, row or expert.
                    rows = torch.arange(w.size(0), device=device, dtype=torch.float32)
                    w.main_grad.add_((rows[:, None] + index * h) / (1 << 21))
                    if index >= e:
                        # Distinguish dW2 half-rows and the two 32-column planes.
                        cols = torch.arange(w.size(1), device=device, dtype=torch.float32)
                        w.main_grad.add_(cols / (1 << 18))
                w.grad_added_to_main_grad = False
        with patch.object(rtc, "_kernel", wraps=rtc._kernel) as calls:
            y = te.mxfp8_mega_moe(
                x, ids, p, a, b, ep_group=dist.group.WORLD, weight_cache=cache, **opts
            )
            if h == 8192 and e == 96:
                # Legacy K48 computes both halves even on a short panel.
                # Compare gate and up before activation, including padding
                # that can be invisible in the combined output.
                route, _, _, _, z, *_ = y.grad_fn.saved_tensors
                if saved_gate_up is None:
                    assert torch.any(route[128::256] < 0)
                    assert torch.any(route[128::256] >= 0)
                    saved_gate_up = z.clone()
                else:
                    torch.testing.assert_close(z, saved_gate_up, rtol=0, atol=0)
            if h == 3584:
                # Compare the actual dW2 inputs. The pitch has 128 unused
                # columns, and early routing can reserve extra rows.
                route, _, _, _, _, _, _, col, sf, *_ = y.grad_fn.saved_tensors
                rows = route.numel()
                saved = (col[:, :rows], sf[: rows * i // 32])
                if not saved_columns:
                    saved_columns.extend(t.clone() for t in saved)
                else:
                    for got, expected in zip(saved, saved_columns, strict=True):
                        torch.testing.assert_close(got, expected, rtol=0, atol=0)
            y.backward(dy)
        kernels = {c.args[1]: c.args for c in calls.call_args_list}
        assert kernels["nvte_mega_moe_fwd_sum"][0] == kernels["nvte_mega_moe_fwd"][0]
        for call in calls.call_args_list:
            if call.args[1].startswith("nvte_mega_moe_fwd"):
                assert call.kwargs["local_experts"] == e
        bwd = kernels["nvte_mega_moe_bwd"]
        assert bwd[6] and bwd[8] == split
        # Verify the kernel actually selected the expected bulk and early-release paths.
        assert bwd[9] == (accumulate and qwen48 and not split)
        bulk = (1 if qwen48 else 2 if kimi56 else 3) if accumulate and separate_dx else 0
        if mask is not None:
            bulk = mask
        assert bwd[10:] == (bulk, accumulate and (combined_qwen or qwen48 or kimi56))
        result = []
        for group in (a, b):
            grads = [w.main_grad if accumulate else w.grad for w in group]
            assert torch.all(grads[-1] == (0.125 if accumulate else 0))
            result.extend(g.clone() for g in grads[: len(counts)])
        return result, y.detach()

    with patch.object(rtc, "_bulk_dw_mask", return_value=0):
        # Keep mixed-K dW2 in the fused reference so only its traversal changes.
        full, expected_y = run(combined_qwen, 0)
    trimmed, _ = run(True)
    for got, expected in zip(trimmed, full, strict=True):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    del trimmed, got
    if e == 96 and accumulate:
        for mask in (1, 2):
            with patch.object(rtc, "_bulk_dw_mask", return_value=mask):
                isolated, _ = run(True, mask)
            for got, expected in zip(isolated, full, strict=True):
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
            del isolated, got

    # Replay every sparse route after checking the legacy masks. dW1 sees
    # the new dH rounding. Only FP32 dW2 changes its reduction from K32.
    monkeypatch.setenv("NVTE_V900_MOE_ALL_K48", "1")
    all_k48, actual_y = run(True)
    if h == 8192 and e == 96:
        # Use the same sparse routes and K48 rounding for both schedules.
        # Drop only the backward launch hint, keeping the actual expert
        # count, split, gradients and forward weight cache unchanged.
        resolve = rtc._kernel
        ref_dx, ref_dp = x.grad, p.grad

        def full_dh(device, name, *args, **kwargs):
            if name.startswith("nvte_mega_moe_bwd"):
                assert kwargs.pop("local_experts") == 96
            return resolve(device, name, *args, **kwargs)

        with patch.object(rtc, "_kernel", full_dh):
            untrimmed, _ = run(True)
        torch.testing.assert_close(x.grad, ref_dx, rtol=0, atol=0)
        torch.testing.assert_close(p.grad, ref_dp, rtol=0, atol=0)
        for got, expected in zip(all_k48, untrimmed, strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        del untrimmed, got
    if accumulate and not (combined_qwen or qwen48):
        # Only dW2 is eligible on K3 with 56 local experts. Hold K48 rounding
        # fixed and check the activation work shared with dW2 as well.
        ref_dx, ref_dp = x.grad, p.grad
        for mask in ((0,) if kimi56 else (1, 2)):
            with patch.object(rtc, "_bulk_dw_mask", return_value=mask):
                isolated, _ = run(True, mask)
            torch.testing.assert_close(x.grad, ref_dx, rtol=0, atol=0)
            torch.testing.assert_close(p.grad, ref_dp, rtol=0, atol=0)
            for got, expected in zip(all_k48, isolated, strict=True):
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
            del isolated, got
    if h in (3584, 8192):
        # K3 row-pair transposition and Qwen wide stores preserve BF16 output slots.
        torch.testing.assert_close(actual_y, expected_y, rtol=0, atol=0)
    for index, (got, expected) in enumerate(zip(all_k48, full, strict=True)):
        dw2 = index >= len(counts)
        if dw2 and (not accumulate or combined_qwen):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        else:
            denom = torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
            tolerance = 1e-4 if dw2 else 0.01
            assert torch.linalg.vector_norm(got.float() - expected.float()) <= tolerance * denom


def test_v900_all_k48_rtc_key(monkeypatch):
    """All six NN projections can use K48 without dropping the separate dX launch."""
    from transformer_engine.pytorch import _mega_moe_mx_rtc as rtc

    monkeypatch.setenv("NVTE_V900_MOE_DX_K48", "0")
    monkeypatch.setenv("NVTE_V900_MOE_DW_K48", "0")
    rtc._kernel.cache_clear()
    try:
        with patch.object(rtc, "_module") as module, patch.object(
            rtc.cu, "cuModuleGetFunction", return_value=(0, 1)
        ):
            def source(phase, nn, joint, enable):
                monkeypatch.setenv("NVTE_V900_MOE_ALL_K48", str(int(enable)))
                rtc._kernel(0, "nvte_mega_moe_" + phase, 0, False, True, joint, nn)
                return module.call_args.args[-1].decode()

            legacy = source("bwd", True, True, False)
            assert "NVTE_MOE_DX_ONLY 0" in legacy and "NVTE_MOE_WGRAD_K48 0" in legacy
            both = source("bwd", True, True, True)
            assert "NVTE_MOE_DX_ONLY 1" in both and "NVTE_MOE_WGRAD_K48 1" in both
            assert "NVTE_MOE_ALL_K48 1" in both
            assert "NVTE_GG_FWD_DX_K48 1" in source("fwd", True, False, True)

            def paired(phase, experts, qwen=True):
                rtc._kernel(
                    0, "nvte_mega_moe_" + phase, 0, False, False, True, True, qwen,
                    local_experts=experts,
                )
                return b"NVTE_MOE_PAIR_FC2 1" in module.call_args.args[-1]

            assert not paired("fwd", 49)
            assert paired("fwd", 48)
            calls = module.call_count
            assert paired("fwd", 12) and module.call_count == calls
            assert paired("fwd_fc2", 48)
            assert paired("fwd_sum", 48)
            assert not paired("fwd_fc2", 96)
            assert not paired("bwd", 48)
            assert not paired("fwd", 48, qwen=False)

            def release(phase, experts, accumulate=False, split=False):
                rtc._kernel(
                    0, "nvte_mega_moe_" + phase, 0, False, accumulate, True, True, True,
                    split=split, local_experts=experts,
                )
                return b"NVTE_MOE_DW_RELEASE 1" in module.call_args.args[-1]

            assert release("bwd_wgrad", 12)
            assert not release("bwd_wgrad", 24)
            assert release("bwd", 12)
            assert not release("bwd", 12, accumulate=True)
            assert not release("bwd", 12, split=True)
            assert not release("fwd", 12)

            def short_dh(phase, experts, split=True, qwen=True, accumulate=False):
                rtc._kernel(
                    0, "nvte_mega_moe_" + phase, 0, False, accumulate, False, True, qwen,
                    split=split, local_experts=experts,
                )
                return b"NVTE_MOE_SHORT_DH 1" in module.call_args.args[-1]

            assert not short_dh("bwd", 48)
            assert short_dh("bwd", 96)
            assert short_dh("bwd_dw2", 96, accumulate=True)
            assert short_dh("bwd_dx_prefix", 96)
            assert not short_dh("bwd", 96, split=False)
            assert not short_dh("bwd", 96, qwen=False)
            assert not short_dh("fwd", 96)
            monkeypatch.setenv("NVTE_V900_MOE_ALL_K48", "0")
            assert not short_dh("bwd", 96)
            assert not paired("fwd_fc2", 48)
            assert not release("bwd_wgrad", 12)
            other = source("bwd", False, False, True)
            assert "NVTE_MOE_ALL_K48 0" in other and "NVTE_MOE_WGRAD_K48 0" in other
    finally:
        rtc._kernel.cache_clear()


@pytest.mark.parametrize("hidden,top", [(3584, 16), (8192, 10), (5120, 6)])
def test_v900_nn_slot_order(hidden, top):
    """Compare every BF16 result, including the partial final CTA and a cancellation."""
    from transformer_engine.pytorch import _mega_moe_mx_rtc as rtc
    from transformer_engine.pytorch import _mega_moe_mx_single as stage

    slots = torch.randn(13, top, hidden, device="cuda", dtype=torch.bfloat16)
    slots[1::3, 1::2] = 0
    slots[0, :, 0] = 0
    slots[0, 0, 0] = 2**24
    slots[0, 1, 0] = 1
    slots[0, 2, 0] = -(2**24)
    ref = stage.tex.mega_moe_combine(slots)
    assert ref[0, 0].item() == 0
    result = rtc.combine_nn(slots)
    assert result is not None
    torch.testing.assert_close(result, ref, rtol=0, atol=0)

    # A contiguous view can start at an address unsuitable for warp-wide I/O.
    offset = slots.new_empty(slots.numel() + 1)[1:].view_as(slots)
    offset.copy_(slots)
    assert rtc.combine_nn(offset) is None
    torch.testing.assert_close(stage._combine(offset, True), ref, rtol=0, atol=0)
    assert rtc.combine_nn(slots[:0]) is None
    assert rtc.combine_nn(slots[:, :2].contiguous()) is None
    assert rtc.combine_nn(slots[..., ::2]) is None
    assert rtc.combine_nn(slots.half()) is None


def test_v900_dw2_independent_rows():
    from transformer_engine.pytorch._mega_moe_mx_rtc import _independent_rows

    assert _independent_rows([8192, 4096, 12288], 4096)
    assert not _independent_rows([4096, 4096], 4096)
    assert not _independent_rows([4096, 7680], 4096)
    assert not _independent_rows([4096, 8208], 4096)


@pytest.mark.parametrize("bad", ["misaligned", "overlap", "alias"])
def test_v900_bulk_dw_fallback(bad):
    """A bad pointer disables whole-row updates for that projection only."""
    from transformer_engine.pytorch._mega_moe_mx_rtc import _bulk_dw_mask

    count = 96
    groups = [torch.empty(n, dtype=torch.float32) for n in (2048, 1024)]
    weights = [w for w in groups for _ in range(count)]
    addresses = [16384 * (i + 1) for i in range(2 * count)]

    def mask():
        return _bulk_dw_mask(False, True, count, addresses, weights)

    assert mask() == 3
    for start, expected in ((count, 1), (0, 0)):
        delta = {"misaligned": 16400, "overlap": weights[start].nbytes - 512, "alias": 0}[bad]
        addresses[start + 1] = addresses[start] + delta
        assert mask() == expected
    addresses[count + 1] = addresses[count] + 16384
    assert mask() == 2


@pytest.mark.skipif(os.getenv("WORLD_SIZE") != "8", reason="launch with torchrun on one V900 node")
@torch.no_grad()
def test_nn_8k_route_selection(ep8_group):
    """Exercise the launch policy as well as the permutation of complete groups."""
    from transformer_engine.pytorch._mega_moe_peer import _workspace
    from transformer_engine.pytorch._mega_moe_train_route import prepare

    rank, device = ep8_group
    group = dist.group.WORLD
    state = _workspace(group)
    tokens = torch.arange(8192, device=device, dtype=torch.int64)
    # One remote expert receives all 256 complete groups from its predecessor.
    shuffled = tokens.reshape(8, 32, 32).roll(-rank, 0).transpose(0, 1).reshape(-1)
    for h, width, top, experts, interleave in (
        (8192, 2048, 10, 96, True),
        (8192, 2048, 10, 48, True),
        (5120, 2304, 6, 24, True),
        (5120, 2304, 6, 48, False),
        (3584, 3072, 16, 112, False),
    ):
        x = torch.zeros(8192, h, device=device, dtype=torch.bfloat16)
        ids = torch.full((8192, top), -1, device=device, dtype=torch.int32)
        ids[:, 0] = ((rank + 1) % 8) * experts
        p = torch.zeros_like(ids, dtype=torch.float32)
        p[:, 0] = tokens.float() / 8192
        with state.lock:
            peer = prepare(
                x, ids, p, experts, width, True, group, fused_mx=True, kimi=top == 16, nn=True
            )
            state.done.record(torch.cuda.current_stream(device))
        assert peer is not None and peer[0].nn and peer[0].fused_mx
        want = shuffled if interleave else tokens
        assert torch.equal(peer[1], (((rank - 1) % 8) << 32) + want * top)
        assert torch.equal(peer[4], want.float() / 8192)
        del peer


def test_nn_interleaved_reduction_groups():
    """Move whole groups without moving the partial tail or crossing expert boundaries."""
    from transformer_engine.pytorch._mega_moe_train_route import _unpack

    counts = [0, 1, 31, 32, 33, 255, 256, 0, 257, 853, 1707, 2048, 3423, 6827, 0]
    sizes = torch.tensor(counts, dtype=torch.int32, device="cuda")
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + (count + 255) // 256 * 256)
    offsets = sizes.new_tensor(starts)
    rows = starts[-1]
    ids = torch.arange(rows, dtype=torch.int64, device="cuda")
    probs = (ids + 1).float()
    buf = torch.stack([ids, probs.view(torch.int32).long()], dim=1)
    route, packed, tiles = (
        torch.empty_like(ids),
        torch.empty_like(probs),
        sizes.new_empty(rows // 256),
    )
    for rank in range(8):
        _unpack[(rows // 256,)](
            buf, offsets, sizes, route, packed, None, tiles, len(counts), 16, owner=rank
        )
        want = []
        for start, size in zip(starts, counts):
            n = size // 32
            for group in range(n):
                q, stripe = divmod(group, 8)
                src = (q + stripe * (n // 8) + min(stripe, n % 8) + rank * n // 8) % n
                want.extend(range(start + 32 * src, start + 32 * (src + 1)))
            want.extend(range(start + n * 32, start + size))
            want.extend([-1] * (-size % 256))
        assert torch.equal(route, ids.new_tensor(want))
        assert torch.equal(packed, (route + 1).float())


@pytest.mark.skipif(os.getenv("WORLD_SIZE") != "8", reason="launch with torchrun on one V900 node")
@pytest.mark.parametrize(
    "e,top,h,width,full_rows,partial_rows",
    [
        (14, 16, 3584, 3072, 68096, 66560),
        (28, 16, 3584, 3072, 71680, 69120),
        (6, 6, 5120, 2304, 24576, 25600),
        (12, 6, 5120, 2304, 24576, 25344),
        (12, 10, 8192, 2048, 43008, 42240),
    ],
)
def test_v900_mx_nn_early_route(monkeypatch, ep8_group, e, top, h, width, full_rows, partial_rows):
    """Change the active rows between launches and reject unsafe work on every rank."""
    from transformer_engine.pytorch import _mega_moe_mx_single as stage

    rank, device = ep8_group
    torch.manual_seed(2801 + rank)
    monkeypatch.setenv("NVTE_MOE_EP8_FUSED", "1")
    monkeypatch.setenv("NVTE_V900_MOE_NN", "1")
    monkeypatch.setenv("NVTE_V900_MOE_FWD_DX_K48", "0")
    monkeypatch.setenv("NVTE_V900_MOE_FWD_K48", "1")
    monkeypatch.setenv("NVTE_V900_MOE_DX_K48", "1")
    tokens = 4096
    kimi = h == 3584
    options = {3584: dict(activation="k3"), 5120: dict(clamp_value=10.0), 8192: {}}[h]
    x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x) * 0.125
    weights = [
        torch.nn.Parameter(torch.randn(e, n, k, device=device, dtype=x.dtype) * k**-0.5)
        for n, k in ((2 * width, h), (h, width))
    ]
    args = weights if kimi else [list(w.unbind()) for w in weights]
    cache = {}
    slot = torch.arange(tokens * top, dtype=torch.int32, device=device).view(tokens, top)

    def route(experts):
        return e * ((slot + rank) % 8) + (slot // 8 + rank) % experts

    def step(ids, p, early, expected_rows=None):
        monkeypatch.setenv("NVTE_V900_MOE_EARLY_ROUTE", str(int(early)))
        for w in weights:
            w.grad = None
        x.grad = p.grad = None
        with patch.object(stage, "_trim", wraps=stage._trim) as trim:
            y = te.mxfp8_mega_moe(
                x, ids, p, *args, ep_group=dist.group.WORLD, weight_cache=cache, **options
            )
            if expected_rows is None:
                trim.assert_not_called()
            else:
                trim.assert_called_once()
                assert trim.call_args.args[1] == expected_rows
            y.backward(dy)
        return y.detach(), x.grad, p.grad, *(w.grad for w in weights)

    def check(ids, expected_rows=None, invalidate=False):
        p = torch.rand(ids.shape, device=device).softmax(-1).requires_grad_()
        ref = step(ids, p, False)
        if invalidate and rank == 0:
            cache.clear()
        actual = step(ids, p, True, expected_rows)
        for got, want in zip(actual, ref, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    check(route(e), full_rows)
    check(route(e - 1), partial_rows)
    check(route(e - 1), invalidate=True)
    ids = route(e)
    if rank == 0:
        ids[1, 0] = -1
    check(ids)
    # A rank with more padded rows than the capacity must force all peers
    # back to the ordinary setup, including the empty owner.
    ids = route(e - 1)
    ids[ids >= 7 * e] -= e
    check(ids)
    p = torch.rand(ids.shape, device=device).softmax(-1).requires_grad_()
    ids = route(e)
    if rank == 3:
        ids[0, 0] = 8 * e
    with pytest.raises(ValueError, match="expert IDs"):
        step(ids, p, True)
    monkeypatch.setenv("NVTE_V900_MOE_NN", str(int(rank != 3)))
    with pytest.raises(ValueError, match="NN mode"):
        step(route(e), p, True)
    monkeypatch.setenv("NVTE_V900_MOE_NN", "1")
    check(route(e), full_rows)

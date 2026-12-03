# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare the routed RTC operator and its gradients against an independent CPU graph."""

import os
import subprocess
import sys
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

import transformer_engine.pytorch as te
from transformer_engine.pytorch.mega_moe import _activation_options


DTYPES = (torch.bfloat16, torch.float16)


def _run(dtype):
    return te.bf16_mega_moe if dtype == torch.bfloat16 else te.fp16_mega_moe


def _inputs(ids, dtype, experts, hidden=37, intermediate=19):
    """Keep the same full, deterministic reference inputs on all ranks."""
    rng = torch.Generator().manual_seed(314159)

    def sample(shape, scale=1):
        return (torch.randn(shape, generator=rng) * scale).to(dtype)

    tokens = ids.size(0)
    x = sample((tokens, hidden))
    w1 = [sample((2 * intermediate, hidden), max(1, hidden) ** -0.5) for _ in range(experts)]
    w2 = [sample((hidden, intermediate), max(1, intermediate) ** -0.5) for _ in range(experts)]
    probs = torch.randn(ids.shape, generator=rng)
    if probs.numel():
        probs[0, 0] = 0  # A selected route with zero score still has a score gradient.
    dy = sample((tokens, hidden))
    return x, probs, w1, w2, dy


def _reference(ids, x, probs, w1, w2, dy):
    """FP32 CPU GEMMs with rounding at the routed operator's storage boundaries."""
    dtype = x.dtype
    x, probs, *weights = [t.float().detach().requires_grad_() for t in (x, probs, *w1, *w2)]
    result = torch.zeros_like(x)
    for expert, (fc1, fc2) in enumerate(zip(weights[: len(w1)], weights[len(w1) :])):
        rows, slots = torch.where(ids == expert)
        routed_x = x[rows].to(dtype).float()  # Each route returns its dX in the input dtype.
        gate, up = (routed_x @ fc1.T).to(dtype).float().chunk(2, dim=1)
        hidden = (F.silu(gate) * up * probs[rows, slots, None]).to(dtype).float()
        routed = (hidden @ fc2.T).to(dtype).float()
        result = result.index_add(0, rows, routed)
    result = result.to(dtype)
    grads = torch.autograd.grad(result, (x, probs, *weights), dy)
    return result.detach(), [g if i == 1 else g.to(dtype) for i, g in enumerate(grads)]


def _device(tensor, *, grad=False):
    # Noncontiguous x, router tensors, original expert parameters and dY exercise
    # the layout contract without changing the logical shape or values.
    value = tensor.T.contiguous().to("cuda").T
    return value.requires_grad_(grad)


def _check(
    ids,
    dtype,
    experts,
    *,
    token_slice=slice(None),
    expert_slice=slice(None),
    group=None,
    hidden=37,
    intermediate=19
):
    x, probs, w1, w2, dy = _inputs(ids, dtype, experts, hidden, intermediate)
    y_ref, (dx, dp, *dw) = _reference(ids, x, probs, w1, w2, dy)
    local_dx = dx[token_slice]
    local_dp = dp[token_slice]
    local_dw = dw[:experts][expert_slice] + dw[experts:][expert_slice]
    local_x = _device(x[token_slice], grad=True)
    local_p = _device(probs[token_slice], grad=True)
    local_w1 = [_device(w, grad=True) for w in w1[expert_slice]]
    local_w2 = [_device(w, grad=True) for w in w2[expert_slice]]
    y = _run(dtype)(local_x, _device(ids[token_slice]), local_p, local_w1, local_w2, ep_group=group)
    grads = torch.autograd.grad(
        y, (local_x, local_p, *local_w1, *local_w2), _device(dy[token_slice])
    )
    # Derivatives of SwiGLU and GEMMs may round one intermediate differently in
    # a fused backward. Compare each value (including every unused parameter).
    tol = dict(rtol=0.035, atol=0.025) if dtype == torch.bfloat16 else dict(rtol=0.005, atol=0.004)
    torch.testing.assert_close(y.cpu(), y_ref[token_slice], **tol)
    for actual, expected in zip(grads, (local_dx, local_dp, *local_dw), strict=True):
        torch.testing.assert_close(actual.cpu(), expected, **tol)
    # Check dropped and zero-weight routes exactly even for small score gradients.
    if ids[token_slice].numel():
        unused = ids[token_slice] == -1
        assert torch.count_nonzero(grads[1].cpu()[unused]) == 0
        assert torch.count_nonzero(y.cpu()[unused.all(dim=1)]) == 0
        assert torch.count_nonzero(grads[0].cpu()[unused.all(dim=1)]) == 0
        valid_zero = (probs[token_slice] == 0) & ~unused & (local_dp.abs() > 1e-4)
        assert torch.all(grads[1].cpu()[valid_zero] != 0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tokens", [0, 3])
@pytest.mark.parametrize("fake", [False, True], ids=["meta", "fake"])
def test_training_shapes(dtype, tokens, fake):
    with FakeTensorMode() if fake else nullcontext():
        device = "cpu" if fake else "meta"

        def param(*shape):
            return torch.empty(*shape, dtype=dtype, device=device, requires_grad=True)

        x = param(tokens, 16)
        ids = torch.empty(tokens, 2, device=device, dtype=torch.int32)
        p = torch.empty_like(ids, dtype=torch.float32, requires_grad=True)
        fc1 = [param(24, 16) for _ in range(2)]
        fc2 = [param(16, 12) for _ in range(2)]
        y = _run(dtype)(x, ids, p, fc1, fc2)
        assert y.shape == x.shape and y.dtype == dtype
        tensors = (x, p, *fc1, *fc2)
        for tensor, grad in zip(tensors, torch.autograd.grad(y.sum(), tensors), strict=True):
            assert grad.shape == tensor.shape and grad.dtype == tensor.dtype


def test_rejects_mismatched_weights():
    x = torch.empty(2, 16, dtype=torch.bfloat16, device="meta")
    ids = torch.zeros(2, 1, dtype=torch.int32, device="meta")
    with pytest.raises(ValueError, match="weight"):
        w1 = torch.empty(4, 16, device="meta", dtype=torch.float32)
        te.bf16_mega_moe(x, ids, ids.float(), [w1], [x.T])


@pytest.mark.parametrize("value", [1e-50, 2.0**-150])
def test_situ_rejects_parameters_that_round_to_fp32_zero(value):
    with pytest.raises(ValueError, match=r"SiTU beta .* FP32"):
        _activation_options("situ", value, 25.0)
    with pytest.raises(ValueError, match=r"SiTU linear_beta .* FP32"):
        _activation_options("situ", 4.0, value)


def test_situ_uses_peer_precision_for_native_activation_selection():
    native = _activation_options("situ", 4.0, 25.0)
    assert _activation_options("situ", 4.00000001, 25.0000001) == native
    assert _activation_options("situ", 4.0 + 2**-21, 25.0) != native
    assert _activation_options("situ", 4.0, 25.0 + 2**-19) != native


def test_situ_preserves_disabled_linear_cap():
    assert _activation_options("situ", 4.0, None) == (True, 4.0, 0.0)


def _require_sm89():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("RTC MegaMoE requires a SM89 PPU")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scenario", ["mixed", "multiple_tiles", "all_dropped", "no_tokens"])
def test_rtc_training(dtype, scenario):
    _require_sm89()
    ids = torch.tensor([[1, 1, -1], [2, -1, 1], [-1, -1, -1], [0, 2, 0]], dtype=torch.int32)
    if scenario == "multiple_tiles":
        ids = ids.repeat(9, 1)
    elif scenario == "all_dropped":
        ids.fill_(-1)
    elif scenario == "no_tokens":
        ids = ids[:0]
    _check(ids, dtype, 4)


def test_large_bf16_packed_forward_with_empty_expert():
    _require_sm89()
    import transformer_engine_torch as tex

    # Ragged expert boundaries also exercise the final partial CUTLASS tile.
    counts = [257, 0, 511, 256]
    ids = torch.arange(4, dtype=torch.int32).repeat_interleave(torch.tensor(counts))[:, None]
    x, probs, w1, w2, dy = _inputs(ids, torch.bfloat16, 4, hidden=512, intermediate=256)
    expected, _ = _reference(ids, x, probs, w1, w2, dy)
    x = x.cuda()
    offsets = torch.tensor([0, 257, 257, 768, 1024], dtype=torch.int32, device="cuda")
    weights = ([_device(w) for w in w1], [_device(w) for w in w2])
    args = (probs.flatten().cuda(), offsets, *weights)
    out = tex.mega_moe_local_forward(x, *args)
    torch.testing.assert_close(out.cpu(), expected, rtol=0.02, atol=0.02)

    # The peer path can replace a packed input with its FC2 result after FC1.
    tex.mega_moe_local_forward(x, *args, out=x)
    torch.testing.assert_close(x, out, rtol=0, atol=0)
    storage = x.new_empty((x.size(0) + 1, x.size(1)))
    with pytest.raises(RuntimeError, match="overlaps"):
        tex.mega_moe_local_forward(storage[:-1], *args, out=storage[1:])


@pytest.mark.parametrize("hidden,intermediate", [(0, 7), (5, 0)])
def test_empty_feature_dimension(hidden, intermediate):
    _require_sm89()
    ids = torch.tensor([[0, 1], [-1, 1]], dtype=torch.int32)
    _check(ids, torch.bfloat16, 2, hidden=hidden, intermediate=intermediate)


@pytest.mark.parametrize("dtype,expected", [(torch.bfloat16, 0.375), (torch.float16, -0.015625)])
def test_route_weight_is_rounded_before_fc2(dtype, expected):
    _require_sm89()
    # Without routing, 32*33 - 33*32 cancels exactly. Multiplying the two
    # activations by 0.23 and rounding before FC2 gives a nonzero result.
    x = torch.ones(1, 1, dtype=dtype, device="cuda")
    fc1 = torch.tensor([[32], [32], [1], [1.03125]], dtype=dtype, device="cuda")
    fc2 = torch.tensor([[33, -32]], dtype=dtype, device="cuda")
    ids = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    probs = torch.full((1, 1), 0.23, dtype=torch.float32, device="cuda")
    output = _run(dtype)(x, ids, probs, [fc1], [fc2])
    assert output.item() == expected


@pytest.mark.parametrize("dtype", DTYPES)
def test_combines_routes_in_fp32(dtype):
    _require_sm89()
    # These three expert outputs sum to exactly one. Summing in the storage
    # dtype loses the unit term for at least one of the route permutations.
    x = torch.ones((3, 1), device="cuda", dtype=dtype)
    fc1 = [torch.tensor([[32], [1]], device="cuda", dtype=dtype) for _ in range(3)]
    fc2 = [torch.full((1, 1), v / 32, device="cuda", dtype=dtype) for v in (8192, 1, -8192)]
    ids = torch.tensor([[0, 1, 2], [2, 0, 1], [1, 2, 0]], dtype=torch.int32, device="cuda")
    y = _run(dtype)(x, ids, torch.ones_like(ids, dtype=torch.float32), fc1, fc2)
    torch.testing.assert_close(y, x, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_uses_rtc_kernels(dtype):
    _require_sm89()
    ids = torch.tensor([[1], [0]], dtype=torch.int32)
    x, probs, w1, w2, dy = _inputs(ids, dtype, 2)
    x, probs, *weights = [_device(t, grad=True) for t in (x, probs, *w1, *w2)]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        y = _run(dtype)(x, _device(ids), probs, weights[:2], weights[2:])
        torch.autograd.grad(y, (x, probs, *weights), _device(dy))
        torch.cuda.synchronize()
    _assert_rtc_symbols(prof, "fc1", "fc2", "combine", "dgrad", "wgrad", "swiglu_backward")


def _assert_rtc_symbols(prof, *names):
    kernels = {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}
    for name in names:
        symbol = "nvte_mega_moe_" + name
        assert any(symbol in kernel for kernel in kernels), (symbol, kernels)


def _check_peer_streams(ep, rank):
    # Reuse the same workspace shape with different probabilities on two streams.
    # Deferred reads of peer activations or writes into recycled output slots can
    # otherwise overwrite a previous call whose kernels are still executing.
    ids = torch.tensor([[2, 0], [1, 3], [1, 1], [3, -1]], dtype=torch.int32).repeat(17, 1)
    x, probs, w1, w2, dy = _inputs(ids, torch.float16, 4)
    reference, _ = _reference(ids, x, probs, w1, w2, dy)
    rows, experts = slice(34 * rank, 34 * (rank + 1)), slice(2 * rank, 2 * rank + 2)
    x, ids, probs = [_device(t[rows]) for t in (x, ids, probs)]
    w1, w2 = [[_device(w) for w in group[experts]] for group in (w1, w2)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    results = []
    for i, scale in enumerate((1, -1, 2, -2)):
        with torch.cuda.stream(streams[i % 2]):
            results.append(te.fp16_mega_moe(x, ids, probs * scale, w1, w2, ep_group=ep))
    torch.cuda.synchronize()
    for actual, scale in zip(results, (1, -1, 2, -2), strict=True):
        torch.testing.assert_close(actual.cpu(), reference[rows] * scale, rtol=0.005, atol=0.004)


def _ep_worker():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        from transformer_engine.pytorch import _mega_moe_peer as peer

        ep = dist.new_group([0, 1])
        supports_peer = peer._peer_supported(ep, torch.device("cuda", rank))
        token_slice = (slice(0, 3), slice(3, 5))[rank]
        expert_slice = slice(2 * rank, 2 * rank + 2)
        for dtype in DTYPES:
            # Uneven source token counts, duplicate and dropped slots, and routes
            # in both directions. Expert 3 receives no work.
            ids = torch.tensor([[2, 2], [1, -1], [-1, 2], [0, -1], [1, 0]], dtype=torch.int32)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                _check(ids, dtype, 4, token_slice=token_slice, expert_slice=expert_slice, group=ep)
                torch.cuda.synchronize()
            if supports_peer:
                _assert_rtc_symbols(prof, "peer_fc1", "peer_fc2", "combine")
            else:
                _assert_rtc_symbols(prof, "fc1", "fc2")
            with patch.object(peer, "_peer_supported", return_value=False):
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof:
                    _check(
                        ids, dtype, 4, token_slice=token_slice, expert_slice=expert_slice, group=ep
                    )
                    torch.cuda.synchronize()
                _assert_rtc_symbols(prof, "fc1", "fc2")
            # Rank 0 owns the only active expert and has zero source tokens;
            # rank 1 owns both source tokens and has zero local expert work.
            ids = torch.tensor([[0, -1], [0, 0]], dtype=torch.int32)
            _check(
                ids,
                dtype,
                4,
                token_slice=(slice(0, 0), slice(None))[rank],
                expert_slice=slice(2 * rank, 2 * rank + 2),
                group=ep,
            )
        if supports_peer:
            _check_peer_streams(ep, rank)
        # Every rank has only dropped routes, so all NCCL payloads are empty.
        _check(
            ids.fill_(-1),
            torch.float16,
            4,
            token_slice=slice(rank, rank + 1),
            expert_slice=slice(2 * rank, 2 * rank + 2),
            group=ep,
        )
        # Both ranks execute private EP groups. Rank 1's local expert 0 must
        # resolve within its group even though its global process rank is 1.
        singletons = [dist.new_group([r]) for r in range(2)]
        ids = torch.tensor([[0, -1]] * (rank + 1), dtype=torch.int32)
        _check(ids, torch.bfloat16, 1, group=singletons[rank])
    finally:
        dist.destroy_process_group()


def test_two_rank_expert_parallel():
    _require_sm89()
    if torch.cuda.device_count() < 2:
        pytest.skip("Expert parallel test requires two PPUs")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(Path(__file__).resolve()),
        ],
        check=True,
        timeout=300,
    )


@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_wgrad_device_lengths(accumulate, output_dtype):
    """Keep ragged/empty expert reductions and independent gradient destinations."""
    _require_sm89()
    import transformer_engine_torch as tex

    torch.manual_seed(4051)
    lengths = [0, 128, 2049]
    offsets = torch.tensor([0, 0, 128, sum(lengths)], device="cuda", dtype=torch.int32)
    left = torch.randn(sum(lengths), 512, device="cuda").bfloat16()
    right = torch.randn(sum(lengths), 256, device="cuda").bfloat16()
    initial = [torch.randn(512, 256, device="cuda").to(output_dtype) for _ in lengths]
    grads = [
        v.clone() if accumulate else torch.full_like(v, float("nan"))
        for v in initial
    ]
    tex.mega_moe_wgrad(left, right, offsets, grads, accumulate)
    begin = 0
    for count, actual, old in zip(lengths, grads, initial):
        expected = (
            left[begin : begin + count].float().T
            @ right[begin : begin + count].float()
        )
        if accumulate:
            expected += old.float()
        assert actual.dtype == output_dtype and torch.isfinite(actual).all()
        error = (actual.float() - expected).norm() / expected.norm().clamp_min(
            1e-12
        )
        assert error < (0.004 if output_dtype == torch.bfloat16 else 2e-5), error
        if not count:
            torch.testing.assert_close(
                actual, old if accumulate else torch.zeros_like(old), rtol=0, atol=0
            )
        begin += count

    if not accumulate and output_dtype == torch.bfloat16:
        # Captured kernels must read current device-side expert boundaries.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tex.mega_moe_wgrad(left, right, offsets, grads, False)
        offsets.copy_(offsets.new_tensor([0, 0, 256, sum(lengths)]))
        left.add_(0.25)
        graph.replay()
        begin = 0
        for count, actual in zip([0, 256, sum(lengths) - 256], grads):
            expected = left[begin : begin + count].float().T @ right[begin : begin + count].float()
            error = (actual.float() - expected).norm() / expected.norm().clamp_min(1e-12)
            assert torch.isfinite(actual).all() and error < 0.004
            if not count:
                assert not torch.count_nonzero(actual)
            begin += count


def _gather_rows(value, group, counts=None):
    if counts is None:
        local = value.new_tensor([value.size(0)], dtype=torch.int64)
        sizes = [torch.empty_like(local) for _ in range(group.size())]
        dist.all_gather(sizes, local, group=group)
        counts = [int(n.item()) for n in sizes]
    padded = value.new_zeros((max(counts), *value.shape[1:]))
    padded[:value.size(0)].copy_(value)
    parts = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(parts, padded, group=group)
    return torch.cat([part[:n] for part, n in zip(parts, counts)]), counts


def _gated_reference(z, situ):
    gate, up = z.float().chunk(2, dim=-1)
    if situ:
        return 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * (25.0 * torch.tanh(up / 25.0))
    return F.silu(gate) * up


class _ReferenceRouted(torch.autograd.Function):
    """Independent gathered-input PyTorch experts; no native routing/GEMM kernel."""

    @staticmethod
    def forward(ctx, x, ids, probs, group, situ, *weights):
        gathered_x, counts = _gather_rows(x, group)
        gathered_ids, _ = _gather_rows(ids, group, counts)
        gathered_p, _ = _gather_rows(probs, group, counts)
        e = len(weights) // 2
        with torch.enable_grad():
            gx = gathered_x.float().detach().requires_grad_()
            gp = gathered_p.detach().requires_grad_()
            copied = [w.detach().requires_grad_() for w in weights]
            # Every unused input/empty expert receives an explicit zero gradient.
            seed = (gx[:1, :1].sum() + gp[:1, :1].sum()) * 0
            seed = seed + sum(w.flatten()[:1].sum() * 0 for w in copied)
            local = torch.zeros_like(gx) + seed
            for expert, (w1, w2) in enumerate(zip(copied[:e], copied[e:])):
                rows, slots = torch.where(gathered_ids == group.rank() * e + expert)
                z = F.linear(gx[rows].to(x.dtype), w1)
                activation = (_gated_reference(z, situ) * gp[rows, slots, None]).to(x.dtype)
                local = local.index_add(0, rows, F.linear(activation, w2).float())
        ctx.graph = (local, gx, gp, *copied)
        ctx.group, ctx.counts, ctx.dtype = group, counts, x.dtype
        result = local.detach().clone()
        dist.all_reduce(result, group=group)
        first = sum(counts[:group.rank()])
        return result[first:first + x.size(0)].to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        global_dy, _ = _gather_rows(dy, ctx.group, ctx.counts)
        local, *params = ctx.graph
        gradients = torch.autograd.grad(local, params, global_dy.float())
        dx, dp, *dw = gradients
        dist.all_reduce(dx, group=ctx.group)
        dist.all_reduce(dp, group=ctx.group)
        first = sum(ctx.counts[:ctx.group.rank()])
        last = first + ctx.counts[ctx.group.rank()]
        ctx.graph = None
        return dx[first:last].to(ctx.dtype), None, dp[first:last], None, None, *dw


def _training_block_worker(model="qwen35", fp8=False, paired=False):
    """Actual expert/latent/shared widths, including replicated local gradients."""
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=600))
    try:
        group = dist.group.WORLD
        h, latent, width, shared_width, topk = {
            "tiny": (512, None, 512, 512, 10),
            "tiny64": (512, None, 512, 512, 10),
            "qwen35": (4096, None, 1024, 1024, 10),
            "qwen122": (3072, None, 1024, 1024, 8),
            "qwen38": (8192, None, 2048, 2048, 10),
            "flash": (2560, None, 640, 640, 10),
            "kimi": (7168, 3584, 3072, 6144, 16),
        }[model]
        experts = {"tiny64": 64, "qwen122": 32}.get(model, 2)
        flash_fp8 = model == "flash" and fp8
        if flash_fp8:
            experts = 64
        base_tokens = 512 if model == "qwen122" else 2048
        tokens = 0 if group.rank() == group.size() - 1 else base_tokens + group.rank()
        device = torch.device("cuda", torch.cuda.current_device())

        def weight(rows, cols, *, unaligned=False):
            value = (torch.randn(rows, cols, device=device) / cols**0.5).bfloat16()
            if unaligned:
                storage = value.new_empty(value.numel() + 1)
                value = storage[1:].view_as(value).copy_(value)
                assert value.is_contiguous() and value.data_ptr() % 16 == 2
            return value.requires_grad_()

        # Identical replicated parameters on every EP rank; experts are local.
        torch.manual_seed(7901)
        down, up, norm = (None, None, None)
        if latent is not None:
            down, up = weight(latent, h), weight(h, latent)
            norm = torch.ones(latent, device=device, dtype=torch.bfloat16).requires_grad_()
        shared1 = weight(2 * shared_width, h, unaligned=paired)
        shared2 = weight(h, shared_width, unaligned=paired)
        shared_gate = None if latent is not None else weight(1, h)
        torch.manual_seed(7919 + group.rank())
        x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16).requires_grad_()
        ids = ((torch.arange(tokens * topk, device=device) + group.rank()) % (experts * group.size())).reshape(tokens, topk).int()
        probs = torch.randn(tokens, topk, device=device).softmax(-1).requires_grad_()
        inner = h if latent is None else latent
        w1 = [weight(2 * width, inner) for _ in range(experts)]
        w2 = [weight(inner, width) for _ in range(experts)]
        replicated = [t for t in (down, up, norm, shared1, shared2, shared_gate) if t is not None]
        params = (x, probs, *w1, *w2, *replicated)
        dy = torch.randn_like(x)
        probe = F.linear(x, down) if latent else x
        with pytest.raises(ValueError, match="activation must match"):
            te.fp8_mega_moe(probe, ids, probs, w1, w2, ep_group=group,
                            activation="situ" if group.rank() else "silu")
        with pytest.raises(ValueError, match="SiTU parameters must match"):
            te.fp8_mega_moe(probe, ids, probs, w1, w2, ep_group=group,
                            activation="situ", activation_beta=4.0 if group.rank() else 5.0)
        if paired:
            with pytest.raises(ValueError, match="shared GEMM policy must match"):
                te.mega_moe_training(
                    x, ids, probs, w1, w2, ep_group=group, compute="fp8" if fp8 else "bf16",
                    latent_down_weight=down, latent_up_weight=up, latent_norm_weight=norm,
                    shared_fc1_weight=shared1, shared_fc2_weight=shared2,
                    shared_gate_weight=shared_gate, fuse_shared_gemm=bool(group.rank()),
                )
            if model == "tiny64":
                with torch.no_grad(), pytest.raises(ValueError, match="shared residual policy must match"):
                    te.mega_moe_training(
                        x[:1], ids[:1], probs[:1], w1, w2, ep_group=group, compute="fp8",
                        shared_fc1_weight=shared1, shared_fc2_weight=shared2,
                        shared_gate_weight=shared_gate, fuse_shared=bool(group.rank()),
                    )
        if latent and not fp8:
            with pytest.raises(ValueError, match="FP8 for latent experts"):
                te.mega_moe_training(
                    x, ids, probs, w1, w2, ep_group=group, compute="bf16",
                    latent_down_weight=down, latent_up_weight=up, latent_norm_weight=norm,
                    shared_fc1_weight=shared1, shared_fc2_weight=shared2,
                    fuse_shared_gemm=True,
                )
        for step in range(2):
            if step:
                # Leave a nonempty source rank without owned routes as well as
                # the zero-token last rank; both must still serve their peers.
                ids[ids >= (group.size() - 2) * experts] = -1
                ids[:, 1] = ids[:, 0]  # Repeated routes retain their own p gradient.
                with torch.no_grad():
                    shared1.add_(0.0001)
                    w1[0].mul_(0.999)
            options = dict(ep_group=group,
                compute="fp8" if fp8 else "bf16", activation="situ" if latent else "silu",
                latent_down_weight=down, latent_up_weight=up, latent_norm_weight=norm,
                shared_fc1_weight=shared1, shared_fc2_weight=shared2,
                shared_gate_weight=shared_gate, overlap_shared=bool(step),
                fuse_shared_gemm=paired,
            )
            with torch.autocast("cuda", dtype=torch.float16, enabled=paired and bool(step)):
                out = te.mega_moe_training(x, ids, probs, w1, w2, **options)
            if flash_fp8 and paired:
                from transformer_engine.pytorch import _mega_moe_fp8 as fp8_impl

                with patch.object(fp8_impl.tex, "_mega_moe_fp8_train_dh",
                                  wraps=fp8_impl.tex._mega_moe_fp8_train_dh) as fused_dh:
                    actual = (out.detach(), *torch.autograd.grad(out, params, dy))
                fused_dh.assert_called_once()
            else:
                actual = (out.detach(), *torch.autograd.grad(out, params, dy))
            if fp8:
                from transformer_engine.pytorch import _mega_moe_fp8 as fp8_impl

                prepared = te.quantize_mega_moe_weights(w1, w2)
                with patch.object(fp8_impl, "_weights", side_effect=AssertionError("Repeated weight quantization")):
                    cached = te.mega_moe_training(x, ids, probs, w1, w2, fp8_weights=prepared, **options)
                    cached = (cached.detach(), *torch.autograd.grad(cached, params, dy))
                for value, want in zip(cached, actual, strict=True):
                    torch.testing.assert_close(value, want, atol=0, rtol=0)
            if not step:
                with torch.no_grad():
                    evaluation = te.mega_moe_training(x, ids, probs, w1, w2, **options)
                assert not evaluation.requires_grad
                torch.testing.assert_close(evaluation, actual[0], atol=0, rtol=0)
            routed_input = F.linear(x, down) if latent else x
            routed = _ReferenceRouted.apply(routed_input, ids, probs, group, latent is not None, *w1, *w2)
            if latent:
                value = routed.float()
                routed = (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5) * norm.float()).bfloat16()
                routed = F.linear(routed, up)
            shared = F.linear(_gated_reference(F.linear(x, shared1), latent is not None).bfloat16(), shared2)
            if shared_gate is not None:
                shared = shared * torch.sigmoid(F.linear(x, shared_gate))
            reference = routed + shared
            expected = (reference.detach(), *torch.autograd.grad(reference, params, dy))
            errors = []
            for value, want in zip(actual, expected, strict=True):
                assert value.shape == want.shape and value.dtype == want.dtype
                error = (value.float() - want.float()).norm() / want.float().norm().clamp_min(1e-12)
                dist.all_reduce(error, op=dist.ReduceOp.MAX)
                assert torch.isfinite(error) and error.item() < (0.08 if fp8 else 0.012), (model, step, len(errors), error)
                errors.append(error.item())
            print("BLOCK_REL_L2", model, fp8, step, errors, flush=True)
            if step and (flash_fp8 or model in ("tiny", "tiny64", "qwen35", "qwen122", "kimi")):
                _check_external_weight_grads(x, ids, probs, w1, w2, dy, group,
                                             "fp8" if fp8 else "bf16", actual,
                                             options=options, extra_params=replicated)
        if flash_fp8:
            # The shape is eligible even on ranks with no local input. Mixing
            # residual schedules would split the backward return barriers.
            buffers = ([torch.empty_like(w) for w in w1], [torch.empty_like(w) for w in w2])
            for fuse, overlap in ((bool(group.rank()), True), (True, bool(group.rank()))):
                with pytest.raises(ValueError, match="shared residual policy must match"):
                    te.mega_moe_training(
                        x, ids, probs, w1, w2, ep_group=group, weight_grad_buffers=buffers,
                        shared_fc1_weight=shared1, shared_fc2_weight=shared2,
                        fuse_shared=fuse, overlap_shared=overlap,
                    )
            _check_checkpoint_routes(group, w1, w2)
        if model == "tiny" and paired:
            # Switch between saved training, inference, and shared training on
            # independent streams without a caller-provided serialization edge.
            routed = lambda: te.bf16_mega_moe(x, ids, probs, w1, w2, ep_group=group)
            training_reference = routed().detach()
            with torch.no_grad():
                inference_reference = routed()
                shared_reference = te.mega_moe_training(x, ids, probs, w1, w2, **options)
            a, b = torch.cuda.Stream(), torch.cuda.Stream()
            for stream in (a, b):
                stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(a):
                training_output = routed().detach()
            with torch.cuda.stream(b), torch.no_grad():
                inference_output = routed()
            with torch.cuda.stream(a):
                shared_output = te.mega_moe_training(x, ids, probs, w1, w2, **options).detach()
            with torch.cuda.stream(b), torch.no_grad():
                evaluation_output = te.mega_moe_training(x, ids, probs, w1, w2, **options)
            torch.cuda.synchronize()
            for actual, expected in ((training_output, training_reference),
                                     (inference_output, inference_reference),
                                     (shared_output, shared_reference),
                                     (evaluation_output, shared_reference)):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if paired:
            pending = te.mega_moe_training(x, ids, probs, w1, w2, **options)
            with torch.no_grad():
                shared1.add_(0.0001)
            with pytest.raises(RuntimeError, match="modified by an inplace"):
                torch.autograd.grad(pending, params, dy)
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


def _check_checkpoint_routes(group, w1, w2):
    """Replay expert positions with fresh probabilities and BF16-rounded DW."""
    routes = te.create_mega_moe_checkpoint_routes(group)
    tokens = 2048 + group.rank()
    x = w1[0].new_empty((tokens, w1[0].size(1))).normal_().requires_grad_()
    ids = torch.randn(tokens, len(w1) * group.size(), device=x.device).topk(10).indices.int()
    scores = torch.rand(ids.shape, device=x.device, requires_grad=True)
    dy = torch.randn_like(x)
    buffers = tuple(
        [torch.full_like(w, float("nan"), dtype=torch.float32) for w in family]
        for family in (w1, w2)
    )

    def forward(p, **kwargs):
        return te.mega_moe_training(x, ids, p, w1, w2, ep_group=group, **kwargs)

    def recompute():
        return forward(scores, checkpoint_routes=routes, weight_grad_buffers=buffers,
                       round_wgrad_to_bf16=True)

    with torch.no_grad():
        forward(scores * 0.5, checkpoint_routes=routes)
    reference = forward(scores)
    dx, dp, *dw = torch.autograd.grad(reference, (x, scores, *w1, *w2), dy)
    actual = recompute()
    u, v = torch.autograd.grad(actual, (x, scores), dy)
    routes.verify()
    for got, want in zip((actual, u, v), (reference, dx, dp), strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    for got, want in zip(buffers[0] + buffers[1], dw, strict=True):
        torch.testing.assert_close(got, want.float(), rtol=0, atol=0)

    # One invalid rank must not strand the others in restore(). A rejected
    # replay leaves the plan available for a corrected call on every rank.
    with torch.no_grad():
        forward(scores, checkpoint_routes=routes)
    invalid = (buffers[0][1:], buffers[1]) if group.rank() == 0 else buffers
    with pytest.raises(ValueError, match="Replay requires"):
        forward(scores, checkpoint_routes=routes, weight_grad_buffers=invalid,
                round_wgrad_to_bf16=True)
    with pytest.raises(ValueError, match="checkpoint route reuse"):
        forward(scores, checkpoint_routes=None if group.rank() == 0 else routes,
                weight_grad_buffers=buffers, round_wgrad_to_bf16=True)
    missing = te.create_mega_moe_checkpoint_routes(group) if group.rank() == 0 else routes
    with pytest.raises(ValueError, match="matching no-grad forward"):
        forward(scores, checkpoint_routes=missing, weight_grad_buffers=buffers,
                round_wgrad_to_bf16=True)
    torch.testing.assert_close(recompute(), reference, rtol=0, atol=0)
    routes.verify()

    # The payload budget is per checkpoint object. A miss must still
    # recompute correctly, and a hit must release its entry on consumption.
    for budget in (1, 1 << 30):
        routes = te.create_mega_moe_checkpoint_routes(group, weight_cache_bytes=budget)
        with torch.no_grad():
            forward(scores, checkpoint_routes=routes)
        assert bool(routes._used) == (budget > 1)
        cached = recompute()
        u, v = torch.autograd.grad(cached, (x, scores), dy)
        assert routes._used == 0
        routes.verify()
        for got, want in zip((cached, u, v), (reference, dx, dp), strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        for got, want in zip(buffers[0] + buffers[1], dw, strict=True):
            torch.testing.assert_close(got, want.float(), rtol=0, atol=0)

    # A version change on one rank must fail verification on all ranks.
    with torch.no_grad():
        forward(scores, checkpoint_routes=routes)
        if group.rank() == 0:
            w2[-1].copy_(w2[-1])
    recompute()
    with pytest.raises(RuntimeError, match="weights became stale"):
        routes.verify()

    # A single rank changing its expert order invalidates the entire update.
    with torch.no_grad():
        forward(scores, checkpoint_routes=routes)
        if group.rank() == 0:
            ids[0] = ids[0].roll(1)
    recompute()
    with pytest.raises(RuntimeError, match="Checkpoint routes changed"):
        routes.verify()


def _check_external_weight_grads(x, ids, probs, w1, w2, dy, group, compute, expected,
                                *, options=None, extra_params=()):
    """Exercise real distributed backward into caller-owned BF16 and F32 storage."""
    params = (x, probs, *w1, *w2, *extra_params)
    options = dict(options or {}, ep_group=group, compute=compute)
    if compute == "fp8":
        options["fp8_weights"] = te.quantize_mega_moe_weights(w1, w2)
    for dtype in (torch.bfloat16, torch.float32):
        preparation = torch.cuda.Stream()
        preparation.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(preparation):
            buffers = ([torch.full_like(w, float("nan"), dtype=dtype) for w in w1],
                       [torch.full_like(w, float("nan"), dtype=dtype) for w in w2])
        torch.cuda.current_stream().wait_stream(preparation)
        # Two live forward graphs share destinations. They must not save the
        # destination's version counter and reject the second backward.
        outputs = [te.mega_moe_training(
            x, ids, probs, w1, w2, **options, weight_grad_buffers=buffers,
            accumulate=bool(microbatch),
        ) for microbatch in range(2)]
        for microbatch, output in enumerate(outputs):
            grads = torch.autograd.grad(output, params, dy, allow_unused=True)
            count = len(w1) + len(w2)
            assert all(g is None for g in grads[2:2 + count])
            for value, want in zip((output, *grads[:2], *grads[2 + count:]),
                                   (*expected[:3], *expected[3 + count:]), strict=True):
                torch.testing.assert_close(value, want, atol=0, rtol=0)
            for value, want in zip((*buffers[0], *buffers[1]), expected[3:3 + count], strict=True):
                error = (value.float() - (microbatch + 1) * want.float()).norm()
                error /= ((microbatch + 1) * want.float()).norm().clamp_min(1e-12)
                assert torch.isfinite(error) and error < 0.006, error
                if not torch.count_nonzero(want):
                    assert not torch.count_nonzero(value)

    # Only one rank supplies a bad target or policy. Every participant must
    # fail before any route payload is published, and remain usable afterwards.
    valid = ([torch.empty_like(w) for w in w1], [torch.empty_like(w) for w in w2])
    for bad in ("alias", "overlap", "unaligned", "strided", "negative", "dtype", "requires_grad",
                "missing", "no_grad", "mode", "accumulate"):
        buffers, add = valid, False
        context = nullcontext()
        if group.rank() == 0:
            if bad == "alias":
                buffers = ([w.detach() for w in w1], valid[1])
            elif bad == "overlap":
                buffers = ([valid[0][0]] * len(w1), valid[1])
            elif bad == "unaligned":
                buffers = ([w.new_empty(w.numel() + 1)[1:].view_as(w) for w in w1], valid[1])
            elif bad == "strided":
                buffers = ([w.T.contiguous().T for w in valid[0]], valid[1])
            elif bad == "negative":
                buffers = ([torch._neg_view(w) for w in valid[0]], valid[1])
            elif bad == "dtype":
                buffers = (valid[0], [w.float() for w in valid[1]])
            elif bad == "requires_grad":
                buffers = ([w.detach().requires_grad_() for w in valid[0]], valid[1])
            elif bad == "missing":
                buffers, add = None, True
            elif bad == "no_grad":
                context = torch.no_grad()
            elif bad == "mode":
                buffers = None
            else:
                add = True
        with context, pytest.raises(ValueError, match="weight_grad_buffers|gradient and accumulation policy"):
            te.mega_moe_training(x, ids, probs, w1, w2, **options,
                                 weight_grad_buffers=buffers, accumulate=add)



def _check_training_subgroups(x, ids, p, w1, w2, dy, group):
    # Alternate two process groups and streams. Neither the current header nor
    # the accumulated router gradient may be observed from an earlier call.
    other = dist.new_group(list(range(group.size())))
    main, side = torch.cuda.current_stream(), torch.cuda.Stream()
    side.wait_stream(main)
    try:
        for step, current in enumerate((group, other, group, other, group, other)):
            with torch.cuda.stream(side if step % 2 else main):
                n = x.size(0) - (step % 3)
                xx, pp = x[:n], p[:n]
                route = ids[:n].roll(step, dims=1)
                if group.rank() == step:
                    route[:1] = -1
                actual = te.bf16_mega_moe(xx, route, pp, w1, w2, ep_group=current)
                want = _ReferenceRouted.apply(xx, route, pp, current, False, *w1, *w2)
                dp, = torch.autograd.grad(actual, pp, dy[:n])
                ref, = torch.autograd.grad(want, pp, dy[:n])
                drift = (dp - ref).norm() / ref.norm().clamp_min(1e-12)
                assert drift.item() < 0.012
                assert not torch.count_nonzero(dp[route < 0])
    finally:
        side.synchronize()
        main.synchronize()
        dist.destroy_process_group(other)


def _fused_ep_worker(fp8=False, *, shape=None, topk=10):
    """Exercise peer indices, ragged inputs and zero-work owners at the given shape."""
    from transformer_engine.pytorch import _mega_moe_peer as peer
    from transformer_engine.pytorch.mega_moe import _bf16_forward

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=300))
    try:
        group = dist.group.WORLD
        torch.manual_seed(3917 + group.rank())
        tokens, hidden, width, experts = 2048 + group.rank(), 512, 512 if fp8 else 256, 2
        if shape is not None:
            hidden, width = shape
        x = (torch.randn(tokens, hidden, device="cuda") * 0.1).bfloat16().requires_grad_()
        p = torch.randn(tokens, topk, device="cuda").softmax(1).requires_grad_()
        ids = (
            (
                (torch.arange(tokens * topk, device="cuda") + group.rank() * 17)
                % (experts * group.size())
            )
            .reshape(tokens, topk)
            .int()
        )
        w1 = [
            (torch.randn(2 * width, hidden, device="cuda") * 0.02).bfloat16().requires_grad_()
            for _ in range(experts)
        ]
        w2 = [
            (torch.randn(hidden, width, device="cuda") * 0.02).bfloat16().requires_grad_()
            for _ in range(experts)
        ]
        dy = torch.randn_like(x)
        params = (x, p, *w1, *w2)
        if shape is None and not fp8:
            _check_training_subgroups(x, ids, p, w1, w2, dy, group)
        # Different local expert counts must fail collectively before selecting
        # a smaller routing histogram and its collective buffer dimensions.
        with pytest.raises(ValueError, match="expert count"):
            count_w1 = w1 * 5 if group.rank() == 0 else w1
            count_w2 = w2 * 5 if group.rank() == 0 else w2
            te.bf16_mega_moe(x, ids, p, count_w1, count_w2, ep_group=group)
        # Reject mixed precision policies collectively before any peer transport.
        with pytest.raises(ValueError, match="FP8 compute policy"):
            mixed = te.fp8_mega_moe if group.rank() % 2 else te.bf16_mega_moe
            mixed(x, ids, p, w1, w2, ep_group=group)
        # Grow the common histogram beyond its initial capacity, then return
        # to the smaller expert list without dropping or reordering any routes.
        large_w1 = [w.detach().clone().requires_grad_() for w in w1 * 5]
        large_w2 = [w.detach().clone().requires_grad_() for w in w2 * 5]
        large_params = (x, p, *large_w1, *large_w2)
        method = te.fp8_mega_moe if fp8 else te.bf16_mega_moe
        large = method(x, ids, p, large_w1, large_w2, ep_group=group)
        large_actual = (large.detach(), *torch.autograd.grad(large, large_params, dy))
        with patch.object(peer, "_peer_supported", return_value=False):
            ref = _bf16_forward(x, ids, p, large_w1, large_w2, group.group_name)
            large_expected = (ref.detach(), *torch.autograd.grad(ref, large_params, dy))
        for value, reference in zip(large_actual, large_expected, strict=True):
            drift = (value.float() - reference.float()).norm()
            drift /= reference.float().norm().clamp_min(1e-12)
            dist.all_reduce(drift, op=dist.ReduceOp.MAX)
            assert torch.isfinite(drift) and drift.item() < (0.08 if fp8 else 0.012), drift
        del large, large_actual, large_expected, large_params, large_w1, large_w2
        for step in range(2):
            if step:
                # Duplicate routes, masked slots and only one active global expert.
                # All other owners have zero GEMM work but must join the barriers.
                ids[:, :5] = 0
                ids[:, 5:] = -1
                with torch.no_grad():
                    w1[0].add_(0.01)
            method = te.fp8_mega_moe if fp8 else te.bf16_mega_moe
            y = method(x, ids, p, w1, w2, ep_group=group)
            assert type(y.grad_fn).__name__ == "_TrainBackward"
            actual = (y.detach(), *torch.autograd.grad(y, params, dy))
            if fp8:
                from transformer_engine.pytorch import _mega_moe_fp8 as fp8_impl

                if not step and shape is None:
                    # Same logical inputs and upstream gradient, opposite storage signs.
                    view = torch._neg_view(-x.detach()).requires_grad_()

                    def unpack(t):
                        if t.dtype == torch.float8_e4m3fn:
                            raw = t.view(torch.uint8)
                            return torch.stack((raw, raw), dim=-1)[..., 0].view(t.dtype)
                        if t.is_floating_point():
                            return torch._neg_view(torch.stack((-t, -t), dim=-1)[..., 0])
                        return torch.stack((t, t), dim=-1)[..., 0]

                    for entry in (method, te.mega_moe_training):
                        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), unpack):
                            out = entry(view, torch._neg_view(-ids), torch._neg_view(-p),
                                        w1, w2, ep_group=group)
                        grads = torch.autograd.grad(out, (view, *params[1:]), torch._neg_view(-dy))
                        for value, want in zip((out, *grads), actual, strict=True):
                            torch.testing.assert_close(value, want, atol=0, rtol=0)

                # Prepare on another stream, then reuse across independent
                # microbatches without running a weight quantizer in the call.
                preparation = torch.cuda.Stream()
                preparation.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(preparation):
                    prepared = te.quantize_mega_moe_weights(w1, w2)
                with patch.object(fp8_impl, "_weights", side_effect=AssertionError("Repeated weight quantization")):
                    for _ in range(2):
                        cached = method(x, ids, p, w1, w2, ep_group=group, fp8_weights=prepared)
                        cached = (cached.detach(), *torch.autograd.grad(cached, params, dy))
                        for value, want in zip(cached, actual, strict=True):
                            torch.testing.assert_close(value, want, atol=0, rtol=0)
            with patch.object(peer, "_peer_supported", return_value=False):
                ref = _bf16_forward(x, ids, p, w1, w2, group.group_name)
                expected = (ref.detach(), *torch.autograd.grad(ref, params, dy))
            for value, reference in zip(actual, expected, strict=True):
                assert value.dtype == reference.dtype and torch.isfinite(value).all()
                drift = (value.float() - reference.float()).norm()
                drift /= reference.float().norm().clamp_min(1e-12)
                dist.all_reduce(drift, op=dist.ReduceOp.MAX)
                assert drift.item() < (0.08 if fp8 else 0.012), (step, drift)
            if step:
                assert not torch.count_nonzero(actual[2][:, 5:])
                if group.rank():
                    assert not torch.count_nonzero(actual[3])
            if shape is None:
                _check_external_weight_grads(x, ids, p, w1, w2, dy, group,
                                             "fp8" if fp8 else "bf16", actual)
            if fp8 and not step:
                # A stale or replaced parameter on one rank must reject on all
                # ranks before any of them enters the peer protocol.
                replaced = [*w1]
                if group.rank() == 0:
                    replaced[0] = w1[0].detach().clone().requires_grad_()
                with pytest.raises(ValueError, match="stale or do not match"):
                    method(x, ids, p, replaced, w2, ep_group=group, fp8_weights=prepared)
                with torch.no_grad():
                    if group.rank() == 0:
                        w1[0].add_(0.001)
                with pytest.raises(ValueError, match="stale or do not match"):
                    method(x, ids, p, w1, w2, ep_group=group, fp8_weights=prepared)
        if shape is None:
            # No owner receives any token. Overwrite must clear NaNs in all DW
            # destinations; accumulation must preserve the resulting zeros.
            ids.fill_(-1)
            y = method(x, ids, p, w1, w2, ep_group=group)
            empty = (y.detach(), *torch.autograd.grad(y, params, dy))
            assert all(not torch.count_nonzero(t) for t in empty)
            _check_external_weight_grads(x, ids, p, w1, w2, dy, group,
                                         "fp8" if fp8 else "bf16", empty)
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "fp8,shape,topk",
    [
        (fp8, shape, topk)
        for fp8 in (True,)
        for shape, topk in ((None, 10), ((2560, 640), 10), ((3584, 3072), 16))
    ],
)
def test_eight_rank_fused_training(fp8, shape, topk):
    _require_sm89()
    if torch.cuda.device_count() < 8:
        pytest.skip("Fused training test requires eight PPUs")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=8",
            str(Path(__file__).resolve()),
            "--fused-training",
            *(["--fp8"] if fp8 else []),
            *(["--shape", *map(str, shape)] if shape is not None else []),
            "--topk", str(topk),
        ],
        check=True,
        timeout=600,
    )


@pytest.mark.parametrize("model,fp8,paired", [
    ("qwen35", True, False),
    ("qwen122", True, False),
    ("qwen122", True, True),
    ("kimi", True, False),
    ("tiny64", True, False),
    ("tiny64", True, True),
    ("qwen35", True, True),
    ("flash", True, True),
    ("qwen38", True, True),
    ("kimi", True, True),
])
def test_eight_rank_latent_shared_training(model, fp8, paired):
    _require_sm89()
    if torch.cuda.device_count() < 8:
        pytest.skip("Shared training test requires eight PPUs")
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
         str(Path(__file__).resolve()), "--moe-training-block", "--model", model,
         *(["--fp8"] if fp8 else []), *(["--paired-shared"] if paired else [])],
        env={**os.environ, "NVTE_MOE_FUSED_TRAINING": "1"}, check=True, timeout=900,
    )


if __name__ == "__main__":
    if "--moe-training-block" in sys.argv:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--moe-training-block", action="store_true")
        parser.add_argument("--fp8", action="store_true")
        parser.add_argument("--paired-shared", action="store_true")
        parser.add_argument("--model", choices=("tiny", "tiny64", "qwen35", "qwen122", "qwen38", "flash", "kimi"), default="qwen35")
        args = parser.parse_args()
        _training_block_worker(args.model, args.fp8, args.paired_shared)
    elif "--fused-training" in sys.argv:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--fused-training", action="store_true")
        parser.add_argument("--fp8", action="store_true")
        parser.add_argument("--shape", type=int, nargs=2)
        parser.add_argument("--topk", type=int, default=10)
        args = parser.parse_args()
        _fused_ep_worker(fp8=args.fp8, shape=args.shape, topk=args.topk)
    else:
        _ep_worker()

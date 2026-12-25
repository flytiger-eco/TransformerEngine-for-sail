# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare the routed RTC operator and its gradients against an independent CPU graph."""

import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from functools import partial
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


def _reference(ids, x, probs, w1, w2, dy, clamp_value=None):
    """FP32 CPU GEMMs with rounding at the routed operator's storage boundaries."""
    dtype = x.dtype
    x, probs, *weights = [t.float().detach().requires_grad_() for t in (x, probs, *w1, *w2)]
    result = torch.zeros_like(x)
    for expert, (fc1, fc2) in enumerate(zip(weights[: len(w1)], weights[len(w1) :])):
        rows, slots = torch.where(ids == expert)
        routed_x = x[rows].to(dtype).float()  # Each route returns its dX in the input dtype.
        gate, up = (routed_x @ fc1.T).to(dtype).float().chunk(2, dim=1)
        if clamp_value is not None:
            gate = gate.clamp(max=clamp_value)
            up = up.clamp(-clamp_value, clamp_value)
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
    intermediate=19,
    clamp_value=None,
):
    x, probs, w1, w2, dy = _inputs(ids, dtype, experts, hidden, intermediate)
    y_ref, (dx, dp, *dw) = _reference(ids, x, probs, w1, w2, dy, clamp_value)
    local_dx = dx[token_slice]
    local_dp = dp[token_slice]
    local_dw = dw[:experts][expert_slice] + dw[experts:][expert_slice]
    local_x = _device(x[token_slice], grad=True)
    local_p = _device(probs[token_slice], grad=True)
    local_w1 = [_device(w, grad=True) for w in w1[expert_slice]]
    local_w2 = [_device(w, grad=True) for w in w2[expert_slice]]
    args = local_x, _device(ids[token_slice]), local_p, local_w1, local_w2
    options = {} if clamp_value is None else {"clamp_value": clamp_value}
    with torch.autocast("cuda", dtype=torch.float16) if clamp_value is not None else nullcontext():
        y = _run(dtype)(*args, ep_group=group, **options)
    if clamp_value is not None:
        assert y.dtype == torch.bfloat16
        with torch.no_grad():
            assert torch.equal(y, _run(dtype)(*args, ep_group=group, **options))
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


def test_bf16_activation_selection():
    x = torch.empty(2, 16, dtype=torch.bfloat16, device="meta")
    ids = torch.zeros(2, 1, dtype=torch.int32, device=x.device)
    weights = [x.new_empty((8, 16))], [x.new_empty((16, 4))]
    args = x, ids, ids.float(), *weights
    assert te.bf16_mega_moe(*args, activation="swiglu").shape == x.shape
    with pytest.raises(ValueError, match="swiglu or situglu"):
        te.bf16_mega_moe(*args, activation="unknown")
    with pytest.raises(NotImplementedError, match="EP8 training"):
        te.bf16_mega_moe(*args, activation="situglu")
    with pytest.raises(ValueError, match="only supports"):
        te.bf16_mega_moe(*args, activation="situglu", clamp_value=10)
    for limit in (0, -1, 1e-50, 1e50, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="FP32"):
            te.bf16_mega_moe(*args, clamp_value=limit)


@pytest.mark.parametrize("training", [False, True])
def test_no_grad_capture_replay(tmp_path, monkeypatch, training):
    from transformer_engine.pytorch._mega_moe_capture import capture

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks/gemm"))
    import replay_mega_moe

    ids = torch.tensor([[0]], dtype=torch.int32)
    x, probs, fc1, fc2, _ = _inputs(ids, torch.bfloat16, 1)
    x.requires_grad_()
    path = tmp_path / "call.tags"
    with torch.no_grad():
        path.write_text(capture("routes", x, ids, probs, fc1, fc2, None, training=training))

    def forward(x, *args, ep_group, **options):
        assert not torch.is_grad_enabled()
        # Ordinary forward tags must remain usable with older wheels.
        assert options == ({"training": True} if training else {})
        return x

    def gather(out, value):
        out[0] = value

    monkeypatch.setattr(te, "bf16_mega_moe", forward)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(replay_mega_moe, "measure_steps", lambda *args: [[1, 0, 1]])
    replay_mega_moe.replay(replay_mega_moe.parse_args([str(path)]), torch.device("cpu"))


def test_clamped_grouped_offsets():
    from transformer_engine.pytorch.mega_moe import _GroupedExperts

    experts = _GroupedExperts(torch.tensor([0, 2, 2, 5]))
    for width in (37, 19, 37):
        rows = torch.arange(5 * width, dtype=torch.bfloat16).view(5, width)
        parts = experts.storage(rows).split_into_quantized_tensors()
        for actual, expected in zip(parts, rows.split([2, 0, 3]), strict=True):
            assert torch.equal(actual, expected)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("hidden,width", [(37, 19), (256, 512), (256, 2304)])
def test_clamped_fallback(empty, hidden, width):
    _require_sm89()
    import transformer_engine.pytorch.cpp_extensions.gemm as gemm

    ids = torch.tensor([[0, -1], [1, 1], [-1, -1], [1, 0]], dtype=torch.int32)
    if empty:
        ids.fill_(-1)
    with patch.object(
        gemm,
        "general_grouped_gemm_for_grouped_tensor",
        wraps=gemm.general_grouped_gemm_for_grouped_tensor,
    ) as calls:
        _check(ids, torch.bfloat16, 3, hidden=hidden, intermediate=width, clamp_value=0.375)
    # Two forwards (autocast, then no_grad) plus two dgrads and two wgrads.
    expected = [] if empty else ["TN"] * 4 + ["NN"] * 2 + ["NT"] * 2
    assert [c.kwargs["layout"] for c in calls.call_args_list] == expected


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


@pytest.mark.parametrize("situ", [False, True])
def test_activation_backward_table_matches_routed_grad(situ):
    """Check both BF16 derivatives and the exact FP32 router reduction, including a tail."""
    from transformer_engine.pytorch._mega_moe_train import (
        _activation_derivative_table,
        _routed_grad,
        tex,
    )

    _require_sm89()
    rows = 4099
    z = torch.randn(rows, 6144, device="cuda", dtype=torch.bfloat16)
    z[::3] *= 512
    z[1::3] *= 2**-26
    z[2::3, :16] = 0
    dh = torch.randn(rows, 3072, device=z.device, dtype=z.dtype)
    prob = torch.rand(rows, device=z.device)
    expected, scores = torch.empty_like(z), torch.empty_like(prob)
    _routed_grad[(rows,)](
        dh, z, prob, None, expected, scores, 3072, 1024, None, SITU=situ, num_warps=4
    )
    table = prob.new_empty((3 if situ else 1) * (8192 + 65536))
    _activation_derivative_table[(128,)](table, 512, SITU=situ)
    dz, dp = tex._mega_moe_train_activation(z, prob, dh, table, situ)
    torch.testing.assert_close(dz, expected, rtol=0, atol=0)
    torch.testing.assert_close(dp, scores, rtol=0, atol=0)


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
@pytest.mark.parametrize("clamp", [None, 1.0])
def test_empty_feature_dimension(hidden, intermediate, clamp):
    _require_sm89()
    ids = torch.tensor([[0, 1], [-1, 1]], dtype=torch.int32)
    _check(ids, torch.bfloat16, 2, hidden=hidden, intermediate=intermediate, clamp_value=clamp)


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
        # An empty owner must still return the remote source's outputs and gradients.
        for routes, rows in (
            ([[2, 2], [1, -1], [-1, 2], [0, -1], [1, 0]], token_slice),
            ([[0, -1], [0, 0]], (slice(0, 0), slice(0, 2))[rank]),
        ):
            _check(
                torch.tensor(routes, dtype=torch.int32),
                torch.bfloat16,
                4,
                token_slice=rows,
                expert_slice=expert_slice,
                group=ep,
                hidden=128,
                intermediate=256,
                clamp_value=0.375,
            )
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


def _launch_ep(size, *args, timeout, env=None):
    _require_sm89()
    if torch.cuda.device_count() < size:
        pytest.skip(f"Expert parallel test requires {size} PPUs")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={size}",
            str(Path(__file__).resolve()),
            *args,
        ],
        env=env,
        check=True,
        timeout=timeout,
    )


def test_two_rank_expert_parallel():
    _launch_ep(2, timeout=300)


def _relative_l2(actual, expected):
    expected = expected.float()
    return (actual.float() - expected).norm() / expected.norm().clamp_min(1e-12)


def _check_wgrad(left, right, grads, starts, counts, initial, accumulate):
    for begin, count, grad, old in zip(starts, counts, grads, initial, strict=True):
        assert grad.dtype == old.dtype and torch.isfinite(grad).all()
        if not count:
            expected = old if accumulate else torch.zeros_like(old)
            torch.testing.assert_close(grad, expected, rtol=0, atol=0)
            continue
        rows = slice(begin, begin + count)
        expected = left[rows].float().T @ right[rows].float()
        if accumulate:
            expected += old.float()
        error = _relative_l2(grad, expected)
        assert error < (0.004 if grad.dtype == torch.bfloat16 else 2e-5), error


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
    grads = [v.clone() if accumulate else torch.full_like(v, float("nan")) for v in initial]
    tex.mega_moe_wgrad(left, right, offsets, grads, accumulate)
    _check_wgrad(left, right, grads, [0, 0, 128], lengths, initial, accumulate)

    if not accumulate and output_dtype == torch.bfloat16:
        # Captured kernels must read current device-side expert boundaries.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tex.mega_moe_wgrad(left, right, offsets, grads, False)
        offsets.copy_(offsets.new_tensor([0, 0, 256, sum(lengths)]))
        left.add_(0.25)
        graph.replay()
        lengths = [0, 256, sum(lengths) - 256]
        _check_wgrad(left, right, grads, [0, 0, 256], lengths, initial, False)


@pytest.mark.parametrize("dims", [(1024, 2048), (2048, 512)])
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("experts", [16, 32])
def test_expert_wgrad_ragged_reduction(dims, accumulate, experts):
    """Keep live expert reductions across short and long packed row counts."""
    _require_sm89()
    import transformer_engine_torch as tex

    torch.manual_seed(2048)
    m, n = dims
    for typical in (901, 2741):
        counts = [0, 65, 8191, 193] + [typical + 11 * i for i in range(experts - 4)]
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + (count + 255) // 256 * 256)
        reductions = [(count + 63) // 64 * 64 for count in counts]
        reductions[3] = counts[3]  # A non-aligned reduction must not read the suffix.
        left = torch.randn(offsets[-1], m, device="cuda", dtype=torch.bfloat16)
        right = torch.randn(offsets[-1], n, device="cuda", dtype=torch.bfloat16)
        for begin, count, reduction in zip(offsets[:-1], counts, reductions, strict=True):
            left[begin + count : begin + reduction].zero_()
            right[begin + count : begin + reduction].zero_()
        initial = left.new_ones(()).expand(m, n)
        actual = [left.new_full((m, n), 1 if accumulate else float("nan")) for _ in counts]
        offsets_device = torch.tensor(offsets, device="cuda", dtype=torch.int32)
        reductions_device = torch.tensor(reductions, device="cuda", dtype=torch.int32)
        tex.mega_moe_wgrad(left, right, offsets_device, actual, accumulate, reductions_device)
        _check_wgrad(left, right, actual, offsets[:-1], counts, [initial] * experts, accumulate)


def _gather_rows(value, group, counts=None):
    if counts is None:
        local = value.new_tensor([value.size(0)], dtype=torch.int64)
        sizes = [torch.empty_like(local) for _ in range(group.size())]
        dist.all_gather(sizes, local, group=group)
        counts = [int(n.item()) for n in sizes]
    padded = value.new_zeros((max(counts), *value.shape[1:]))
    padded[: value.size(0)].copy_(value)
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
        first = sum(counts[: group.rank()])
        return result[first : first + x.size(0)].to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        global_dy, _ = _gather_rows(dy, ctx.group, ctx.counts)
        local, *params = ctx.graph
        gradients = torch.autograd.grad(local, params, global_dy.float())
        dx, dp, *dw = gradients
        dist.all_reduce(dx, group=ctx.group)
        dist.all_reduce(dp, group=ctx.group)
        first = sum(ctx.counts[: ctx.group.rank()])
        last = first + ctx.counts[ctx.group.rank()]
        ctx.graph = None
        return dx[first:last].to(ctx.dtype), None, dp[first:last], None, None, *dw


_BLOCK_SHAPES = {
    "tiny": (512, None, 512, 512, 10),
    "tiny64": (512, None, 512, 512, 10),
    "qwen35": (4096, None, 1024, 1024, 10),
    "qwen122": (3072, None, 1024, 1024, 8),
    "qwen38": (8192, None, 2048, 2048, 10),
    "flash": (2560, None, 640, 640, 10),
    "kimi": (7168, 3584, 3072, 6144, 16),
}


def _cyclic_routes(tokens, topk, offset, experts):
    slots = torch.arange(tokens * topk, device="cuda").reshape(tokens, topk)
    return ((slots + offset) % experts).int()


def _check_distributed(actual, expected):
    errors = []
    for value, want in zip(actual, expected, strict=True):
        assert value.shape == want.shape and value.dtype == want.dtype
        error = _relative_l2(value, want)
        errors.append(torch.where(torch.isfinite(error), error, torch.inf))
    worst = torch.stack(errors)
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    assert torch.isfinite(worst).all() and worst.max() < 0.012, worst
    return worst.tolist()


@contextmanager
def _ep_world(timeout):
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=timeout))
    try:
        yield dist.group.WORLD
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


def _output_and_grads(y, params, dy):
    return y.detach(), *torch.autograd.grad(y, params, dy)


def _training_block_worker(model="qwen35", paired=False):
    """Actual expert/latent/shared widths, including replicated local gradients."""
    with _ep_world(600) as group:
        h, latent, width, shared_width, topk = _BLOCK_SHAPES[model]
        experts = {"tiny64": 64, "qwen122": 32}.get(model, 2)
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
        ids = _cyclic_routes(tokens, topk, group.rank(), experts * group.size())
        probs = torch.randn(tokens, topk, device=device).softmax(-1).requires_grad_()
        inner = h if latent is None else latent
        w1 = [weight(2 * width, inner) for _ in range(experts)]
        w2 = [weight(inner, width) for _ in range(experts)]
        inputs = (x, ids, probs, w1, w2)
        dense = dict(
            latent_down_weight=down,
            latent_up_weight=up,
            latent_norm_weight=norm,
            shared_fc1_weight=shared1,
            shared_fc2_weight=shared2,
            shared_gate_weight=shared_gate,
        )
        replicated = [t for t in dense.values() if t is not None]
        params = (x, probs, *w1, *w2, *replicated)
        dy = torch.randn_like(x)
        dense["ep_group"] = group
        probe = F.linear(x, down) if latent else x
        routed_call = partial(te.bf16_mega_moe, probe, ids, probs, w1, w2, ep_group=group)
        with pytest.raises(ValueError, match="activation must match"):
            routed_call(activation="situ" if group.rank() else "silu")
        with pytest.raises(ValueError, match="SiTU parameters must match"):
            routed_call(activation="situ", activation_beta=4.0 if group.rank() else 5.0)
        if paired:
            with pytest.raises(ValueError, match="shared GEMM policy must match"):
                te.mega_moe_training(*inputs, **dense, fuse_shared_gemm=bool(group.rank()))
            if model == "tiny64":
                # Include a sub-threshold batch that would fall back to inference collectives.
                for rows in (tokens, 1):
                    with torch.no_grad(), pytest.raises(
                        ValueError, match="shared residual policy must match"
                    ):
                        batch = x[:rows], ids[:rows], probs[:rows], w1, w2
                        te.mega_moe_training(*batch, **dense, fuse_shared=bool(group.rank()))
        if latent:
            with pytest.raises(ValueError, match="requires non-latent shared experts"):
                te.mega_moe_training(*inputs, **dense, fuse_shared_gemm=True)
        for step in range(2):
            if step:
                # Leave a nonempty source rank without owned routes as well as
                # the zero-token last rank; both must still serve their peers.
                ids[ids >= (group.size() - 2) * experts] = -1
                ids[:, 1] = ids[:, 0]  # Repeated routes retain their own p gradient.
                with torch.no_grad():
                    shared1.add_(0.0001)
                    w1[0].mul_(0.999)
            options = dict(
                dense,
                activation="situ" if latent else "silu",
                overlap_shared=bool(step),
                fuse_shared_gemm=paired,
            )
            run_block = partial(te.mega_moe_training, *inputs, **options)
            with torch.autocast("cuda", dtype=torch.float16, enabled=paired and bool(step)):
                out = run_block()
            actual = _output_and_grads(out, params, dy)
            if not step:
                _check_no_grad(run_block, actual[0])
            routed_input = F.linear(x, down) if latent else x
            routed = _ReferenceRouted.apply(
                routed_input, ids, probs, group, latent is not None, *w1, *w2
            )
            if latent:
                value = routed.float()
                routed = (
                    value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5) * norm.float()
                ).bfloat16()
                routed = F.linear(routed, up)
            shared = F.linear(
                _gated_reference(F.linear(x, shared1), latent is not None).bfloat16(), shared2
            )
            if shared_gate is not None:
                shared = shared * torch.sigmoid(F.linear(x, shared_gate))
            reference = routed + shared
            expected = _output_and_grads(reference, params, dy)
            errors = _check_distributed(actual, expected)
            print("BLOCK_REL_L2", model, step, errors, flush=True)
            if step and (model in ("tiny", "tiny64", "qwen35", "qwen122", "kimi")):
                _check_external_weight_grads(inputs, dy, group, actual, options, replicated)
        if model == "tiny" and paired:
            # Switch between saved training, inference, and shared training on
            # independent streams without a caller-provided serialization edge.
            def run_modes(training_stream, eval_stream):
                results = []
                for entry in (routed_call, run_block):
                    with torch.cuda.stream(training_stream):
                        results.append(entry().detach())
                    with torch.cuda.stream(eval_stream), torch.no_grad():
                        results.append(entry())
                return results

            main = torch.cuda.current_stream()
            expected = run_modes(main, main)
            torch.testing.assert_close(expected[2], expected[3], atol=0, rtol=0)
            train, evaluate = torch.cuda.Stream(), torch.cuda.Stream()
            train.wait_stream(main)
            evaluate.wait_stream(main)
            actual = run_modes(train, evaluate)
            torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if paired:
            pending = run_block()
            with torch.no_grad():
                shared1.add_(0.0001)
            with pytest.raises(RuntimeError, match="modified by an inplace"):
                torch.autograd.grad(pending, params, dy)


@torch.no_grad()
def _check_no_grad(run, expected):
    result = run()
    assert not result.requires_grad
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def _check_external_weight_grads(inputs, dy, group, expected, options=None, extra_params=()):
    """Exercise real distributed backward into caller-owned BF16 and F32 storage."""
    x, _, probs, w1, w2 = inputs
    params = (x, probs, *w1, *w2, *extra_params)
    options = dict(options or {}, ep_group=group, compute="bf16")
    run = partial(te.mega_moe_training, *inputs, **options)
    count = len(w1) + len(w2)
    for dtype in (torch.bfloat16, torch.float32):
        preparation = torch.cuda.Stream()
        preparation.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(preparation):
            buffers = tuple(
                [torch.full_like(w, float("nan"), dtype=dtype) for w in ws] for ws in (w1, w2)
            )
        torch.cuda.current_stream().wait_stream(preparation)
        # Two live forward graphs share destinations. They must not save the
        # destination's version counter and reject the second backward.
        outputs = [run(weight_grad_buffers=buffers, accumulate=acc) for acc in (False, True)]
        for microbatch, output in enumerate(outputs):
            grads = torch.autograd.grad(output, params, dy, allow_unused=True)
            assert all(g is None for g in grads[2 : 2 + count])
            torch.testing.assert_close(
                (output, *grads[:2], *grads[2 + count :]),
                (*expected[:3], *expected[3 + count :]),
                atol=0,
                rtol=0,
            )
            for value, want in zip(
                (*buffers[0], *buffers[1]), expected[3 : 3 + count], strict=True
            ):
                error = _relative_l2(value, (microbatch + 1) * want.float())
                assert torch.isfinite(error) and error < 0.006, error
                if not torch.count_nonzero(want):
                    assert not torch.count_nonzero(value)

    # Only one rank supplies a bad target or policy. Every participant must
    # fail before any route payload is published, and remain usable afterwards.
    first = [torch.empty_like(w) for w in w1]
    second = [torch.empty_like(w) for w in w2]
    valid = (first, second)

    def reject(make_buffers, *, accumulate=False, no_grad=False):
        root = group.rank() == 0
        buffers = make_buffers() if root else valid
        with torch.set_grad_enabled(not (root and no_grad)):
            with pytest.raises(
                ValueError, match="weight_grad_buffers|gradient and accumulation policy"
            ):
                run(weight_grad_buffers=buffers, accumulate=root and accumulate)

    reject(lambda: ([w.detach() for w in w1], second))
    reject(lambda: ([first[0]] * len(w1), second))
    reject(lambda: ([w.new_empty(w.numel() + 1)[1:].view_as(w) for w in w1], second))
    reject(lambda: ([w.T.contiguous().T for w in first], second))
    reject(lambda: ([torch._neg_view(w) for w in first], second))
    reject(lambda: (first, [w.float() for w in second]))
    reject(lambda: ([w.detach().requires_grad_() for w in first], second))
    reject(lambda: None, accumulate=True)
    reject(lambda: valid, no_grad=True)
    reject(lambda: None)
    reject(lambda: valid, accumulate=True)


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
                (dp,) = torch.autograd.grad(actual, pp, dy[:n])
                (ref,) = torch.autograd.grad(want, pp, dy[:n])
                drift = _relative_l2(dp, ref)
                assert drift.item() < 0.012
                assert not torch.count_nonzero(dp[route < 0])
    finally:
        side.synchronize()
        main.synchronize()
        dist.destroy_process_group(other)


def _check_te_training_reductions(x, ids, p, w1, w2, dy, group):
    """Check the checkpoint path, canonical route order and gradient slot mapping."""
    run = partial(te.mega_moe_training, x, ids, p, w1, w2, ep_group=group)
    output = run()
    assert type(output.grad_fn).__name__ == "_TrainBackward"
    _check_no_grad(run, output)

    reordered = te.bf16_mega_moe(x, ids.flip(1), p.flip(1), w1, w2, ep_group=group)
    torch.testing.assert_close(reordered, output, rtol=0, atol=0)
    (dp,) = torch.autograd.grad(output, p, dy)
    (reordered_dp,) = torch.autograd.grad(reordered, p, dy)
    torch.testing.assert_close(reordered_dp, dp, rtol=0, atol=0)


def test_training_bf16_reduction():
    _require_sm89()
    from transformer_engine.pytorch._mega_moe_train import _combine_output

    slots = torch.tensor([1, 2**-8, -1, 0, 0, 0], device="cuda", dtype=torch.bfloat16)
    slots = slots.view(1, -1, 1).expand(3, -1, 256).contiguous()
    expected = torch.zeros_like(slots[:, 0])
    for values in slots.unbind(dim=1):
        expected.add_(values)
    aligned = _combine_output(slots, None)
    torch.testing.assert_close(aligned, expected, rtol=0, atol=0)
    assert not torch.equal(slots.float().sum(dim=1).bfloat16(), expected)


def _check_routed_experts(x, ids, p, w1, w2, group, dy, *, expanded=False):
    from transformer_engine.pytorch import _mega_moe_peer as peer
    from transformer_engine.pytorch.mega_moe import _bf16_forward

    params = (x, p, *w1, *w2)
    y = te.bf16_mega_moe(x, ids, p, w1, w2, ep_group=group)
    assert type(y.grad_fn).__name__ == "_TrainBackward"
    actual = _output_and_grads(y, params, dy)
    with patch.object(peer, "_peer_supported", return_value=False):
        if expanded:
            ref = te.mega_moe_training(x, ids, p, w1, w2, ep_group=group)
        else:
            ref = _bf16_forward(x, ids, p, w1, w2, group.group_name, 0)
        expected = _output_and_grads(ref, params, dy)
    _check_distributed(actual, expected)
    return actual


def _fused_ep_worker(*, shape=None, topk=10, ep_size=8):
    """Exercise peer indices, ragged inputs and zero-work owners at the given shape."""
    with _ep_world(300) as group:
        assert group.size() == ep_size
        extended_checks = shape is None and ep_size == 8
        active_owner = group.size() - 1 if ep_size == 64 else 0
        active_slots = 2 if ep_size == 64 else 5
        torch.manual_seed(3917 + group.rank())
        tokens, hidden, width, experts = 2048 + group.rank(), 512, 256, 2
        if shape is not None:
            hidden, width = shape
        x = (torch.randn(tokens, hidden, device="cuda") * 0.1).bfloat16().requires_grad_()
        p = torch.randn(tokens, topk, device="cuda").softmax(1).requires_grad_()
        ids = _cyclic_routes(tokens, topk, group.rank() * 17, experts * group.size())
        w1, w2 = [
            [
                (torch.randn(shape, device="cuda") * 0.02).bfloat16().requires_grad_()
                for _ in range(experts)
            ]
            for shape in ((2 * width, hidden), (hidden, width))
        ]
        dy = torch.randn_like(x)
        inputs = (x, ids, p, w1, w2)
        params = (x, p, *w1, *w2)
        if extended_checks:
            _check_te_training_reductions(*inputs, dy, group)
            _check_training_subgroups(*inputs, dy, group)
        # Compact local histograms share a fixed report layout, including when
        # a rank provides a different expert count.
        with pytest.raises(ValueError, match="expert count"):
            count_w1 = w1 * 5 if group.rank() == 0 else w1
            count_w2 = w2 * 5 if group.rank() == 0 else w2
            te.bf16_mega_moe(x, ids, p, count_w1, count_w2, ep_group=group)
        # Cross the 256-bin boundary with small weights, then return to the
        # original shape without dropping or reordering any routes.
        copies = 17 if shape is None and ep_size <= 16 else 5
        large_w1 = [w.detach().clone().requires_grad_() for w in w1 * copies]
        large_w2 = [w.detach().clone().requires_grad_() for w in w2 * copies]
        _check_routed_experts(x, ids, p, large_w1, large_w2, group, dy, expanded=True)
        del large_w1, large_w2
        for step in range(2):
            if step:
                # Duplicate routes, masked slots and only one active global expert.
                # All other owners have zero GEMM work but must join the barriers.
                ids[:, :active_slots] = active_owner * experts
                ids[:, active_slots:] = -1
                if ep_size == 64:
                    # Exercise a high peer as the only active owner and keep
                    # some source tokens entirely masked.
                    ids[::17] = -1
                with torch.no_grad():
                    w1[0].add_(0.01)
            actual = _check_routed_experts(*inputs, group, dy)
            if not step and (extended_checks or shape == [2560, 640]):
                # Both entry points must preserve the weight edges. Also exercise
                # fused dH with non-dense, logically negated saved activations.
                def unpack(t):
                    if not t.is_floating_point():
                        return t
                    return torch._neg_view(torch.stack((-t, -t), dim=-1)[..., 0])

                first = [torch._neg_view(-w) for w in w1]
                second = [torch._neg_view(-w) for w in w2]
                for entry in (te.bf16_mega_moe, te.mega_moe_training):
                    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), unpack):
                        result = entry(x, ids, p, first, second, ep_group=group)
                    torch.testing.assert_close(
                        _output_and_grads(result, params, dy), actual, rtol=0, atol=0
                    )
            if step:
                assert not torch.count_nonzero(actual[2][ids < 0])
                dropped = (ids < 0).all(dim=1)
                assert not torch.count_nonzero(actual[0][dropped])
                assert not torch.count_nonzero(actual[1][dropped])
                if group.rank() != active_owner:
                    assert all(not torch.count_nonzero(dw) for dw in actual[3:])
            if extended_checks:
                _check_external_weight_grads(inputs, dy, group, actual)
        if extended_checks:
            # No owner receives any token. Overwrite must clear NaNs in all DW
            # destinations; accumulation must preserve the resulting zeros.
            ids.fill_(-1)
            y = te.bf16_mega_moe(x, ids, p, w1, w2, ep_group=group)
            empty = _output_and_grads(y, params, dy)
            assert all(not torch.count_nonzero(t) for t in empty)
            _check_external_weight_grads(inputs, dy, group, empty)


@pytest.mark.parametrize(
    "shape,topk",
    [(None, 10), ((2560, 640), 10), ((3584, 3072), 16), ((5120, 2304), 6), ((3584, 3072), 8)],
)
def test_eight_rank_fused_training(shape, topk):
    shape_args = ["--shape", *map(str, shape)] if shape is not None else []
    _launch_ep(8, "--fused-training", *shape_args, "--topk", str(topk), timeout=600)


@pytest.mark.parametrize(
    "model,paired",
    [
        ("qwen35", False),
        ("qwen122", False),
        ("qwen122", True),
        ("kimi", False),
        ("tiny64", False),
        ("tiny64", True),
        ("tiny", True),
        ("qwen35", True),
        ("flash", True),
        ("qwen38", True),
    ],
)
def test_eight_rank_latent_shared_training(model, paired):
    _launch_ep(
        8,
        "--moe-training-block",
        "--model",
        model,
        *(["--paired-shared"] if paired else []),
        env={**os.environ, "NVTE_MOE_FUSED_TRAINING": "1"},
        timeout=900,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--moe-training-block", action="store_true")
    modes.add_argument("--fused-training", action="store_true")
    parser.add_argument("--paired-shared", action="store_true")
    parser.add_argument("--model", choices=_BLOCK_SHAPES, default="qwen35")
    parser.add_argument("--shape", type=int, nargs=2)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--ep-size", type=int, choices=(8, 16, 32, 64), default=8)
    args = parser.parse_args()
    if args.moe_training_block:
        _training_block_worker(args.model, args.paired_shared)
    elif args.fused_training:
        _fused_ep_worker(shape=args.shape, topk=args.topk, ep_size=args.ep_size)
    else:
        _ep_worker()

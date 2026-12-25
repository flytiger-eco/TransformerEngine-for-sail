# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Exercise routed gradient GEMMs, including beta=1 and empty expert segments."""

import os
import subprocess
import sys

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


def test_gradient_rtc_process_teardown(tmp_path):
    # Exercise normal interpreter exit after compiling/launching RTC kernels.
    # KernelManager outlives the lazily initialized CUDA driver symbol cache.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import torch
import transformer_engine.pytorch
import transformer_engine_torch as tex
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
x = torch.ones((256, 512), device="cuda", dtype=torch.bfloat16)
dy = torch.ones((256, 256), device="cuda", dtype=torch.bfloat16)
offsets = torch.tensor([0, 256], device="cuda", dtype=torch.int32)
out = torch.empty((256, 512), device="cuda", dtype=torch.bfloat16)
tex.mega_moe_wgrad(dy, x, offsets, [out], False)
torch.cuda.synchronize()
torch.testing.assert_close(out, torch.full_like(out, 256), atol=0, rtol=0)
""",
        ],
        check=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        timeout=120,
    )


@pytest.mark.parametrize("topk", [6, 8, 10, 16])
@pytest.mark.parametrize("tokens", [1, 43, 2048])
@pytest.mark.parametrize("fanout", [False, True])
def test_training_route_order(tokens, topk, fanout):
    """Check tie order and dP slot recovery in the actual route-publishing kernel."""
    from transformer_engine.pytorch._mega_moe_train import _restore_probs
    from transformer_engine.pytorch._mega_moe_train_route import _push

    # One owner suffices to test the packed peer buffer without a collective.
    # Rows with top-k 6 or 10 can span two consecutive 256-slot blocks.
    experts, block = 4, 256
    slots = tokens * topk
    blocks = (slots + block - 1) // block
    ids = torch.randint(-1, experts, (topk, tokens), dtype=torch.int32, device="cuda").T
    ids[0, :4] = ids.new_tensor([2, -1, 2, 1])
    if tokens > 1:
        ids[-1, -4:] = ids.new_tensor([3, -1, 3, 0])
    scores = torch.randn(topk, tokens, device="cuda").T
    keys = ids.masked_fill(ids < 0, experts)
    one_hot = F.one_hot(keys.long(), experts + 1).flatten(0, 1)[:, :experts]
    counts = F.pad(one_hot, (0, 0, 0, blocks * block - slots)).view(blocks, block, experts).sum(1)
    prefix = torch.zeros((blocks, block), device=ids.device, dtype=torch.int32)
    prefix[:, :experts] = counts.cumsum(0) - counts
    totals = counts.sum(0)
    bases = (totals.cumsum(0) - totals).int()
    inverse = ids.new_empty(ids.shape, dtype=torch.long)
    packed = ids.new_full((slots, 2), -1, dtype=torch.long)
    buffers = (ids, scores, inverse, prefix, bases, (packed,))
    strides = (*ids.stride(), *scores.stride())
    _push[(blocks,)](*buffers, slots, *strides, 0, experts, topk, block, block, fanout)

    # The owner stores all live scores grouped by expert. The return slot is
    # relative to the token, with masked slots following the live scores.
    order = keys.argsort(dim=1, stable=True)
    expected = order.argsort(1)
    assert torch.equal(inverse, expected)
    live = ids.flatten() >= 0
    row = keys.flatten().argsort(stable=True)[: int(live.sum())]
    flat_slots = row // topk * topk + expected.flatten()[row]
    assert torch.equal(packed[: row.numel(), 0], flat_slots)
    assert torch.equal(packed[: row.numel(), 1].int().view(torch.float32), scores.flatten()[row])
    assert (packed[row.numel() :] == -1).all()

    dp = torch.arange(slots, device=ids.device, dtype=scores.dtype).view(tokens, topk)
    dp.masked_fill_(ids.gather(1, order) < 0, 0)
    restored = torch.empty_like(dp)
    _restore_probs[(blocks,)](dp, inverse, restored, slots, topk, block)
    assert torch.equal(restored, dp.gather(1, expected))


def _strided_unpack(tensor):
    # Restore the same values at non-unit strides, including one-column logits.
    return torch.stack((tensor, tensor), dim=-1)[..., 0]


def test_shared_backward_restores_strided_state():
    from transformer_engine.pytorch import _mega_moe_train as train

    x, z, shared, gate = (_trainable(width) for width in (512, 1024, 512, 1))
    dy = torch.randn_like(x)
    activation = (False, 4.0, 25.0)

    def gradients(unpack):
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), unpack):
            y = train._GatedActivation.apply(z, activation)
            result = train._SharedResidual.apply(y, shared, gate)
        return torch.autograd.grad(result, (z, shared, gate), dy)

    torch.testing.assert_close(gradients(_strided_unpack), gradients(lambda t: t), atol=0, rtol=0)

    state = (x, None, None, gate.T, z, x, shared, gate)
    unpacked = tuple(_strided_unpack(t) if t is not None else None for t in state)
    restored = train._SharedMLP.restore(unpacked, activation, False)
    actual = restored.saved_tensors()
    assert all(t.is_contiguous() for t in actual if t is not None)
    torch.testing.assert_close(actual, state, atol=0, rtol=0)


@pytest.mark.parametrize("width", [640, 3072, 6144])
@pytest.mark.parametrize("activation,linear_beta", [("silu", None), ("situ", None), ("situ", 25.0)])
def test_gated_activation_and_gradient(width, activation, linear_beta):
    from transformer_engine.pytorch._mega_moe_train import _GatedActivation
    from transformer_engine.pytorch.mega_moe import _activation_options

    # Include both softcap saturation regions, zero and unsaturated values.
    z = (torch.randn(7, 2 * width, device="cuda") * 12).bfloat16().requires_grad_()
    with torch.no_grad():
        z[0, :5] = z.new_tensor([-80, -4, 0, 4, 80])
        z[0, width : width + 5] = z.new_tensor([-80, -25, 0, 25, 80])
    dy = torch.randn(7, width, device="cuda", dtype=torch.bfloat16)
    g, u = z.float().chunk(2, dim=1)
    if activation == "situ":
        gate = 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)
        up = 25.0 * torch.tanh(u / 25.0) if linear_beta is not None else u
        expected = (gate * up).bfloat16()
    else:
        expected = (F.silu(g) * u).bfloat16()
    (expected_grad,) = torch.autograd.grad(expected, z, dy)
    actual = _GatedActivation.apply(z, _activation_options(activation, 4.0, linear_beta))
    (actual_grad,) = torch.autograd.grad(actual, z, dy)
    _assert_gradient(actual, expected, 0.004)
    _assert_gradient(actual_grad, expected_grad, 0.004)


def _trainable(width):
    return torch.randn(7, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)


def _training_inputs(rows=2):
    x = torch.ones(rows, 512, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros((rows, 8), device=x.device, dtype=torch.int32)
    return x, ids, torch.ones_like(ids, dtype=torch.float32)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"latent_down_weight": torch.empty(1)},
        {"shared_fc1_weight": torch.empty(1)},
        {"shared_gate_weight": torch.empty(1)},
        {"latent_norm_weight": torch.empty(1)},
        {"activation": "gelu"},
        {"activation_beta": float("nan")},
        {"activation_linear_beta": 0.0},
        {"norm_eps": -1},
        {"compute": "fp16"},
        {"fuse_shared_gemm": True},
    ],
)
def test_latent_shared_training_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        te.mega_moe_training(*_training_inputs(), [], [], **kwargs)


def _shared_inputs(*, routed_hidden=512):
    x, ids, p = _training_inputs()
    fc1, fc2 = x.new_ones((256, 512)), x.new_ones((512, 128))
    args = (x, ids, p, [x.new_ones((256, routed_hidden))], [torch.ones_like(fc2)])
    return args, dict(shared_fc1_weight=fc1, shared_fc2_weight=fc2)


def test_latent_shared_training_validates_before_dense_launch(monkeypatch):
    args, shared = _shared_inputs(routed_hidden=256)

    def unexpected(*args, **kwargs):
        pytest.fail("Dense work launched before routed shape validation")

    monkeypatch.setattr(F, "linear", unexpected)
    with pytest.raises(ValueError, match="FC1 and FC2 weights"):
        te.mega_moe_training(*args, **shared)


@pytest.mark.parametrize("latent", [False, True])
@pytest.mark.parametrize("compute", ["bf16"])
def test_latent_shared_training_preserves_bf16_under_autocast(monkeypatch, latent, compute):
    import transformer_engine.pytorch.mega_moe as moe
    from transformer_engine.pytorch import _mega_moe_train as train

    # Isolate the dense precision policy; distributed expert math is checked by
    # the independent full-block EP tests. The opaque residual has one gradient
    # edge, matching the routed Function's contract.
    def routed(x, *args, residual=None, **kwargs):
        assert x.dtype == torch.bfloat16
        value = x.clone()
        if residual is None:
            return value
        assert residual[0].dtype == residual[2].dtype == torch.bfloat16
        # Preserve exactly one identity gradient edge to x.
        with torch.no_grad():
            value.copy_(train._combine_output(x.unsqueeze(1), residual))
        return train._SharedResidual.apply(value, residual[0], residual[2])

    monkeypatch.setattr(moe, "_run_mega_moe", routed)
    torch.manual_seed(876)
    x, ids, p = _training_inputs(9)
    x.normal_().requires_grad_()
    h = 256 if latent else 512
    weight = lambda *shape: (
        torch.randn(*shape, device=x.device, dtype=x.dtype) / 32
    ).requires_grad_()
    dense = dict(
        shared_fc1_weight=weight(256, 512),
        shared_fc2_weight=weight(512, 128),
        shared_gate_weight=weight(1, 512),
    )
    if latent:
        dense.update(
            latent_down_weight=weight(h, 512),
            latent_up_weight=weight(512, h),
            latent_norm_weight=torch.ones(h, device=x.device, dtype=x.dtype, requires_grad=True),
        )
    params = (x, *dense.values())
    args = (x, ids, p, [x.new_empty(256, h)], [x.new_empty(h, 128)])
    dy = torch.randn_like(x)

    def run():
        return te.mega_moe_training(*args, compute=compute, overlap_shared=True, **dense)

    expected = run()
    expected_grads = torch.autograd.grad(expected, params, dy)
    with torch.autocast("cuda", dtype=torch.float16):
        actual = run()
    assert actual.dtype == torch.bfloat16
    actual_grads = torch.autograd.grad(actual, params, dy)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)


def test_latent_shared_training_joins_stream_on_error(monkeypatch):
    inputs, shared = _shared_inputs()
    a = inputs[0].new_ones((8192, 8192))
    b = torch.empty_like(a)
    torch.mm(a, a, out=b)
    torch.cuda.synchronize()
    linear = F.linear
    calls = 0
    pending = torch.cuda.Event()

    def delayed(*args, **kwargs):
        nonlocal calls
        result = linear(*args, **kwargs)
        calls += 1
        if calls == 2:
            for _ in range(16):
                torch.mm(a, a, out=b)
            pending.record()
        return result

    monkeypatch.setattr(F, "linear", delayed)
    with pytest.raises(NotImplementedError, match="supported eager"):
        te.mega_moe_training(*inputs, **shared, overlap_shared=True)
    end = torch.cuda.current_stream().record_event()
    end.synchronize()
    assert calls == 2 and pending.query()


@pytest.mark.parametrize(
    "rows,hidden,strided,need_x,need_w",
    [
        (0, 512, False, True, True),
        (129, 640, True, True, True),
        (7, 2560, False, True, True),
        (7, 4096, False, True, True),
        (7, 8192, False, True, True),
        (25, 512, False, True, False),
        (25, 512, False, False, True),
    ],
)
def test_shared_gate_linear_gradient(rows, hidden, strided, need_x, need_w):
    from transformer_engine.pytorch._mega_moe_train import _SharedGateLinear

    torch.manual_seed(28181)
    stride = 2 if strided else 1
    x = torch.randn(rows, hidden * stride, device="cuda", dtype=torch.bfloat16)[:, ::stride]
    weight = torch.randn(1, hidden * stride, device=x.device, dtype=x.dtype)[:, ::stride]
    grad = torch.randn(rows, stride, device=x.device, dtype=x.dtype)[:, ::stride]
    weight[:, :3] = weight.new_tensor([0.0, -0.0, 1.0])
    if rows:
        grad[:3, 0] = grad.new_tensor([0.0, -0.0, 1.0])
    x.requires_grad_(need_x)
    if not strided and need_x:
        weight = torch._neg_view(weight)
    weight.requires_grad_(need_w)
    params = [value for value in (x, weight) if value.requires_grad]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            with torch.autocast("cuda", enabled=False):
                expected = F.linear(x, weight)
                actual = _SharedGateLinear.apply(x, weight)
            want = torch.autograd.grad(expected, params, grad)
            got = torch.autograd.grad(actual, params, grad)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            with torch.no_grad():
                weight.add_(0.03125)
    torch.cuda.current_stream().wait_stream(stream)


def _training_combine_reference(slots):
    # Deterministic TE unpermutation rounds after every expert, unlike
    # the FP32 accumulator of the inference and fallback combine kernel.
    out = torch.zeros_like(slots[:, 0])
    for row in slots.unbind(dim=1):
        out.add_(row)
    return out


@pytest.mark.parametrize(
    "tokens,topk,hidden", [(0, 10, 641), (7, 3, 641), (17, 10, 512), (9, 16, 2048)]
)
def test_training_combine_matches_ordered_bf16(tokens, topk, hidden):
    from transformer_engine.pytorch._mega_moe_train import _combine_output

    slots = torch.randn(tokens, topk, hidden, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        _combine_output(slots, None), _training_combine_reference(slots), atol=0, rtol=0
    )


@pytest.mark.parametrize(
    "topk,hidden,gated",
    [
        (6, 640, False),
        (10, 640, False),
        (16, 640, False),
        (10, 2560, True),
        (10, 4096, True),
        (10, 8192, True),
    ],
)
def test_shared_combine_preserves_rounding_and_gradient(topk, hidden, gated):
    from transformer_engine.pytorch import _mega_moe_train as train

    slots = torch.randn(7, topk, hidden, device="cuda", dtype=torch.bfloat16)
    shared = _trainable(hidden)
    gate = _trainable(1) if gated else None
    if gated:
        with torch.no_grad():
            gate[:3, 0] = gate.new_tensor([-80, 0, 80])
    routed = _training_combine_reference(slots).requires_grad_()
    expected = routed + (shared * torch.sigmoid(gate) if gated else shared)
    combined = train._combine_output(slots, (shared, None, gate))
    if gated:
        _assert_gradient(combined, expected, 0.004)
    else:
        torch.testing.assert_close(combined, expected, atol=0, rtol=0)
    # Routed derivative comes from its existing autograd Function; the bridge
    # supplies the second, shared edge without another numerical output add.
    source = combined.detach().requires_grad_()
    output = train._SharedResidual.apply(source, shared, gate)
    output.add_(1.0)  # Typical residual update must retain both gradient edges.
    grad = torch.randn_like(output)
    extra = (gate,) if gated else ()
    got = torch.autograd.grad(output, (source, shared, *extra), grad)
    want = torch.autograd.grad(expected, (routed, shared, *extra), grad)
    for value, reference in zip(got, want, strict=True):
        _assert_gradient(value, reference, 0.004)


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


def _check_live_wgrad(x, dy, grads, stride, counts, *, initial=0, atol=0, rtol=0):
    for i, (grad, count) in enumerate(zip(grads, counts, strict=True)):
        if not count:
            assert torch.all(grad == initial)
            continue
        live = slice(i * stride, i * stride + count)
        ref = dy[live].float().T @ x[live].float()
        if initial:
            ref += initial
        torch.testing.assert_close(grad, ref.to(grad.dtype), atol=atol, rtol=rtol)


@pytest.mark.parametrize("m,n", [(3072, 1024), (1024, 2048)])
def test_training_fp32_wgrad_prefetch(m, n):
    # Mix empty, short and multistage reductions. Fill the padding with
    # nonzero data so a kernel consuming the padded stride cannot pass.
    groups, stride = 16, 512
    rows = [0, 64, 128, 192, 256, 320, 448, 512] * 2
    offsets = torch.arange(groups + 1, device="cuda", dtype=torch.int32) * stride
    live = torch.tensor(rows, device="cuda", dtype=torch.int32)
    x = torch.randn(groups * stride, n, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(groups * stride, m, device="cuda", dtype=torch.bfloat16)
    targets = torch.full((groups, m, n), float("nan"), device="cuda", dtype=torch.float32)
    tex.mega_moe_wgrad(dy, x, offsets, list(targets.unbind()), False, live)
    _check_live_wgrad(x, dy, targets, stride, rows, atol=2e-4, rtol=1e-5)


def test_training_gradient_targets_overwrite_empty_experts():
    from transformer_engine.pytorch._mega_moe_train import _weight_grad_targets

    weights = [torch.zeros(128, 128, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    first, second, add = _weight_grad_targets(weights, None)
    assert not add and len(first) == len(second) == 2
    assert len({w.data_ptr() for w in (*first, *second, *weights)}) == 8
    offsets = torch.tensor([0, 0, 128], device="cuda", dtype=torch.int32)
    x = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    for targets in (first, second):
        for target in targets:
            target.fill_(float("nan"))
        tex.mega_moe_wgrad(x, x, offsets, targets, add)
        torch.testing.assert_close(targets[0], weights[0], atol=0, rtol=0)
        torch.testing.assert_close(targets[1], x, atol=0, rtol=0)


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
    _check_indexed_wgrad(m, n, stride, counts, accumulate=False)


def _check_indexed_wgrad(m, n, stride, counts, *, accumulate):
    x, dy, lengths, offsets = _padded_wgrad_inputs(m, n, stride, counts)
    starts = [3 + i % 5 if accumulate else 0 for i in range(len(counts))]
    grads = [x.new_full((m, n), start if accumulate else float("nan")) for start in starts]
    tex.mega_moe_wgrad(dy, x, offsets, grads, accumulate, lengths)

    # Both sides of every output tile, including the partial Flash FC2 tile.
    def edges(size):
        left = torch.arange(0, size, 256, device=x.device)
        return torch.cat((left, (left + 255).clamp_max(size - 1)))

    rows, cols = edges(m), edges(n)
    for expert, (grad, count, start) in enumerate(zip(grads, counts, starts, strict=True)):
        if not count:
            assert torch.all(grad == start)
            continue
        active = slice(expert * stride, expert * stride + count)
        expected = dy[active, rows].float().T @ x[active, cols].float() + start
        torch.testing.assert_close(grad[rows[:, None], cols], expected.to(x.dtype), atol=0, rtol=0)


def _padded_wgrad_inputs(m, n, stride, counts, scale=1):
    # Exact FP32 products and nonzero padding detect reads beyond each live K.
    lengths = torch.tensor(counts, dtype=torch.int32, device="cuda")
    offsets = torch.arange(len(counts) + 1, dtype=torch.int32, device="cuda") * stride
    x = torch.full((len(counts) * stride, n), 7, dtype=torch.bfloat16, device="cuda")
    dy = x.new_full((len(counts) * stride, m), -5)
    for expert, count in enumerate(counts):
        active = slice(expert * stride, expert * stride + count)
        x[active].random_(-1, 2)
        dy[active].random_(-1, 2).mul_(scale)
    return x, dy, lengths, offsets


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
    # The owner tile count selects the schedule, independently of the source stride.
    capacity = 3971 if tiles == 140 else 4096
    source = torch.empty((capacity * 9, 2048), device="cuda", dtype=torch.bfloat16)
    source[:capacity].random_(-1, 2)
    tokens = torch.arange(tiles * 256, device="cuda") % capacity
    links = torch.zeros_like(tokens, dtype=torch.int32)
    # One source fans out across the prefix and suffix.
    tokens[-1] = tokens[0]
    links[0], links[-1] = len(tokens), -1
    packed = source.new_empty((len(tokens), 2048))
    y = source.new_empty((len(tokens), 512)).random_(-1, 2)
    w = [source.new_empty((2048, 512)).random_(-1, 2) for _ in counts]
    dh, dw = tex._mega_moe_train_dgrad(
        packed, w, tokens * 8, experts, [source] * 8, 0, capacity, 8, links, y, offsets, rows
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


@pytest.mark.parametrize(
    "m,n,dtype",
    [(None, 2048, torch.bfloat16)]
    + [
        (m, n, dtype)
        for m, n in ((6144, 3584), (3584, 3072))
        for dtype in (torch.bfloat16, torch.float32)
    ],
)
def test_dense_wgrad_empty_and_partial_reductions(m, n, dtype):
    torch.manual_seed(361)
    stride = 1536
    # Cover all four ring positions and transitions to short and ragged K.
    counts = (0, 129, stride, 64)
    latent = m is not None
    if not latent:
        # The dense launcher needs (m // 256) * (n // 1024) * groups >= 2 * CUs.
        cus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        tiles_per_m = (n // 1024) * len(counts)
        m = 256 * ((2 * cus + tiles_per_m - 1) // tiles_per_m)
    else:
        counts += (256, 320, 384, 448)
        # Kimi EP32 uses 28 local experts, including empty and partial reductions.
        counts += (0,) * (28 - len(counts))
    x, dy, lengths, offsets = _padded_wgrad_inputs(m, n, stride, counts, scale=5)
    # A fractional initial value detects rounding to BF16 before accumulation.
    grads = [x.new_full((m, n), float("nan"), dtype=dtype) for _ in counts]
    for initial in (0, 0.125) if latent else (0,):
        if initial:
            for grad in grads:
                grad.fill_(initial)
        tex.mega_moe_wgrad(dy, x, offsets, grads, bool(initial), lengths)
        _check_live_wgrad(x, dy, grads, stride, counts, initial=initial)


@pytest.mark.parametrize("m,n", [(1024, 2304), (2048, 2304), (5120, 2304), (4608, 5120)])
def test_wgrad_uses_live_rows_with_padded_offsets(m, n):
    torch.manual_seed(303)
    # The 33rd expert uses a second pointer window.
    counts = [0, 64, 128, 192, 256] * 6 + [64, 192, 129]
    counts[2] = 129  # Exercise a partial K tile in both pointer windows.
    device = "cuda"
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


@pytest.mark.parametrize(
    "m,n,groups",
    [
        (1280, 2560, 32),
        (2560, 640, 32),
        (2048, 3072, 8),
        (4096, 1024, 16),
        (4096, 8192, 16),
        (8192, 2048, 16),
        (4096, 8192, 8),
        (8192, 2048, 8),
    ],
)
def test_wgrad_accumulates_live_rows(m, n, groups):
    torch.manual_seed(641)
    # Cover the fixed 1,024-row pipeline, ragged and short reductions, and empty experts.
    stride = 8192 if groups == 8 and max(m, n) == 8192 else 1280
    counts = [0, 63, 191, 192, 513, 960, 1024, 1153] * (groups // 8)
    if stride == 8192:
        counts[-3:] = [7936, 8128, 8192]
    _check_indexed_wgrad(m, n, stride, counts, accumulate=True)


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


@pytest.mark.parametrize("m,n", [(512, 1024), (1024, 512)])
def test_long_wgrad_preserves_explicit_live_bounds(m, n):
    offsets = torch.arange(4, device="cuda", dtype=torch.int32) * 4096
    lengths = torch.tensor([0, 128, 256], device="cuda", dtype=torch.int32)
    left = torch.full((12288, m), float("nan"), device="cuda", dtype=torch.bfloat16)
    right = torch.full((12288, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    for expert, count in enumerate((0, 128, 256)):
        left[expert * 4096 : expert * 4096 + count] = 1
        right[expert * 4096 : expert * 4096 + count] = 1
    outputs = [torch.empty((m, n), device="cuda", dtype=left.dtype) for _ in range(3)]
    # Explicit lengths must exclude poisoned suffixes. Full CSR needs zero padding.
    for live in (lengths, None):
        if live is None:
            left.nan_to_num_(nan=0)
            right.nan_to_num_(nan=0)
        tex.mega_moe_wgrad(left, right, offsets, outputs, False, live)
        for value, count in zip(outputs, (0, 128, 256), strict=True):
            torch.testing.assert_close(value, torch.full_like(value, count), atol=0, rtol=0)


def test_routed_situ_matches_separate_bf16_activation():
    from transformer_engine.pytorch._mega_moe_train import _activation_grad, _save_activation

    # Exercise every finite BF16 value in either operand, including the
    # subnormal sigmoid at -88.5, and a partial final grid iteration.
    rows, width = 385, 3072
    torch.manual_seed(176)
    prob = torch.rand(rows, device="cuda")
    z = torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16)
    dh = torch.randn(rows, width, device="cuda", dtype=z.dtype)
    values = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(z.dtype)
    values[~torch.isfinite(values)] = 0
    z[:128, :width] = values.repeat(6).view(128, width)
    z[128:256, width:] = z[:128, :width]
    z[256:, :width] = -88.5

    ref = torch.empty_like(dh)
    dz_ref = torch.empty_like(z)
    dp_ref = prob.new_empty((rows, 3))
    _save_activation(z, prob, None, ref, activation=(True, 4.0, 25.0))
    _activation_grad[(rows, 3)](
        dh, z, prob, None, dz_ref, dp_ref, width, 1024, SITU=True, SPLIT=True, num_warps=4
    )
    y, _ = tex._mega_moe_train_activation(z, prob, None)
    dz, dp = tex._mega_moe_train_activation(z, prob, dh)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    torch.testing.assert_close(dz, dz_ref, rtol=0, atol=0)
    _assert_gradient(dp.sum(1), dp_ref.sum(1), 1e-6)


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


def test_short_projection_tiles(monkeypatch):
    """Compare the two EP8 tile shapes with full tiles and local, aliased peers."""
    if torch.cuda.get_device_properties("cuda").shared_memory_per_block_optin < 256 * 1024:
        pytest.skip("Requires the panel kernels")
    monkeypatch.delenv("NVTE_MOE_TRAIN_RETURN", raising=False)
    torch.manual_seed(207)
    tokens, hidden, width, topk = 997, 5120, 2304, 6
    src = torch.empty(((1 + topk) * tokens, hidden), device="cuda", dtype=torch.bfloat16)
    src[:tokens].normal_()
    w1 = [src.new_empty((2 * width, hidden)).normal_(std=hidden**-0.5)]
    w2 = [src.new_empty((hidden, width)).normal_(std=width**-0.5)]
    tiles = torch.zeros(64, device="cuda", dtype=torch.int32)
    rows = torch.arange(tiles.numel() * 256, device="cuda")
    prob = torch.rand(len(rows), device="cuda")
    prob[::7] = 0
    # Include the upper ballot, empty blocks, both sides of the 128-row
    # boundary, and a live last row behind a hole in the second half.
    counts = torch.tensor([0, 1, 127, 128, 129, 2, 3, 4], device="cuda")
    mixed = (rows % 256 < counts[(rows // 256) % 8]) | (rows % 2048 == 2047)

    def run(ep, route):
        packed = src.new_full((len(rows), hidden), float("nan"))
        args = (route, tiles, [src] * ep, 0, tokens)
        z, _, y = tex._mega_moe_train_fc1(
            packed, w1, *args, prob, topk=topk, mask_padding=True, save_raw=False
        )
        src[tokens:].fill_(1)
        tex._mega_moe_train_linear(y, w2, *args, False, True, True, topk=topk)
        fc2 = src[tokens:].clone()
        src[tokens:].fill_(2)
        tex._mega_moe_train_linear(z, w1, *args, False, False, True, topk=topk)
        return packed, z, y, fc2, src[tokens:].clone()

    for live in (mixed, rows % 256 == 0, rows % 256 == 128):
        route = torch.where(live, live.long().cumsum(0) - 1, -1)
        torch.testing.assert_close(run(8, route), run(16, route), atol=0, rtol=0)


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


@pytest.mark.parametrize("block", [1024, 4096])
def test_k3_situ_activation_and_gradients(block):
    """Check both the fused and DeepEP reductions, including saturated and zero-weight rows."""
    from transformer_engine.pytorch._mega_moe_train import (
        _routed_grad as _activation_grad,
        _save_activation,
    )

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
    _save_activation(z, prob, raw, y, activation=(True, 4.0, 25.0))
    _activation_grad[(rows,)](
        dy, z, prob, raw if block == 4096 else None, dz, dp, width, block, SITU=True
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
    from transformer_engine.pytorch._mega_moe_train import (
        _routed_grad as _activation_grad,
    )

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
    from transformer_engine.pytorch._mega_moe_train import (
        _routed_grad as _activation_grad,
    )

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


def _pull_training_rows(peer, weights, route, experts, topk, *, transpose=False, **kwargs):
    """Pull from a local EP8 peer and poison the packed rows before each launch."""
    packed = peer.new_full((len(route), peer.size(1)), float("nan"))
    capacity = peer.size(0) // (topk + 1)
    args = weights, route, experts, [peer] * 8, 0, capacity
    out = tex._mega_moe_train_linear(packed, *args, True, transpose, topk=topk, **kwargs)
    return packed, out


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("fanout", [False, True])
@pytest.mark.parametrize("rows", [256, 2048])
def test_bf16_training_pull_preserves_fanout_across_pipeline_prefix(transpose, fanout, rows):
    torch.manual_seed(1093)
    k, capacity, topk = 3072, 256, 8
    n = 2048 if transpose else 1024
    peer = torch.randn((capacity * (1 + topk), k), device="cuda", dtype=torch.bfloat16)
    row = torch.arange(rows, device="cuda", dtype=torch.int64)
    live = (row % 256 < 113) & (row < 7 * 256)
    route = torch.where(live, row % 256 * topk + row // 256, -1)
    experts = (torch.arange(rows // 256, device="cuda", dtype=torch.int32) // 4).contiguous()
    links = None
    if fanout:
        # The first tile supplies duplicates on both sides of the prefix. Its
        # writes must complete before a consumer uses any of those later rows.
        successor = torch.where(row < 6 * 256, row + 257, 0).to(torch.int32)
        links = torch.where(live, torch.where(row < 256, successor, ~successor), 0)
    weights = [
        (torch.randn((n, k) if transpose else (k, n), device="cuda") / k**0.5).bfloat16()
        for _ in range(2)
    ]
    for _ in range(3):
        peer.normal_()
        packed, actual = _pull_training_rows(
            peer, weights, route, experts, topk, transpose=transpose, links=links
        )
        expected_input = torch.zeros_like(packed)
        expected_input[live] = peer[(route[live] % 2**32) // topk]
        torch.testing.assert_close(packed, expected_input, atol=0, rtol=0)
        expected = torch.cat(
            [
                expected_input[first : first + 1024].float()
                @ (weight.float().T if transpose else weight.float())
                for first, weight in zip((0, 1024), weights, strict=True)
            ]
        ).bfloat16()
        assert torch.isfinite(actual).all()
        _assert_gradient(actual, expected, 0.004)


def test_bf16_training_panel_activation_gradient_matches_single_panel():
    # A partial final N tile and a short last panel both contribute to dP.
    torch.manual_seed(2031)
    topk, hidden, width = 10, 2560, 640
    capacity = 2048
    rows = 65 * 256
    peer = torch.randn((capacity + capacity * topk, hidden), device="cuda", dtype=torch.bfloat16)
    weight = peer.new_empty((hidden, width)).normal_(std=hidden**-0.5)
    z = peer.new_empty((rows, 2 * width)).normal_()
    prob = torch.rand(rows, device="cuda")
    route = torch.arange(rows, device="cuda", dtype=torch.int64)
    route[::17] = -1

    def project(begin, end):
        parts = prob.new_full((end - begin, 3), float("nan"))
        tiles = torch.zeros((end - begin) // 256, device="cuda", dtype=torch.int32)
        grad = dict(grad_z=z[begin:end], prob=prob[begin:end], partial_dp=parts)
        packed, dz = _pull_training_rows(peer, [weight], route[begin:end], tiles, topk, **grad)
        return packed, dz, parts

    split = 32 * 256
    actual = project(0, rows)
    for full, left, right in zip(actual, project(0, split), project(split, rows), strict=True):
        torch.testing.assert_close(full, torch.cat((left, right)), atol=0, rtol=0)


@pytest.mark.parametrize(
    "ep,topk,hidden,projection",
    [
        (64, 10, 8192, 4096),
        (32, 16, 3584, 6144),
        (8, 8, 2048, 1536),
        (8, 8, 2048, 1024),
        (16, 8, 2048, 1024),
        (16, 8, 2048, 512),
    ],
)
def test_bf16_training_panel_fanout_and_return_on_local_peer(
    ep, topk, hidden, projection, monkeypatch
):
    # Model an EP descriptor with only local traffic. Each source row
    # fans out across multiple panels, including the partial final panel.
    torch.manual_seed(2027)
    capacity, rank = 4096, ep - 1 if ep == 64 else 3
    rows = capacity * topk
    peer = torch.empty((capacity + rows, hidden), device="cuda", dtype=torch.bfloat16)
    peer[:capacity].normal_()
    peer[capacity:].fill_(float("nan"))
    row = torch.arange(rows, device="cuda", dtype=torch.int64)
    route = (rank << 32) + row % capacity * topk + row // capacity
    successor = torch.where(row + capacity < rows, row + capacity + 1, 0).int()
    links = torch.where(row < capacity, successor, ~successor)
    experts = torch.zeros(rows // 256, dtype=torch.int32, device="cuda")
    weight = torch.randn((projection, hidden), dtype=peer.dtype, device="cuda")
    packed = torch.full_like(peer[capacity:], float("nan"))
    # EP16 covers both the dX return and the striped FC2 return on an
    # odd rank. The latter also pulls the input gradient for dH.
    fc2 = projection == 512
    w = weight.T.contiguous() if fc2 else weight
    args = ([w], route, experts, [peer] * ep, rank, capacity)
    projected = tex._mega_moe_train_linear(packed, *args, True, not fc2, topk=topk, links=links)
    monkeypatch.delenv("NVTE_MOE_TRAIN_RETURN", raising=False)
    tex._mega_moe_train_linear(projected, *args, False, fc2, True, topk=topk)

    ref = peer[:capacity] @ weight.T
    returned = ref @ weight
    slots = peer[capacity:].view(capacity, topk, hidden)
    for slot in range(topk):
        block = slice(slot * capacity, (slot + 1) * capacity)
        assert torch.equal(packed[block], peer[:capacity])
        assert torch.equal(projected[block], ref)
        assert torch.equal(slots[:, slot], returned)

    if ep == 32:
        # Explicit mode 0 must bypass the two-panel staging allocation.
        monkeypatch.setenv("NVTE_MOE_TRAIN_RETURN", "0")
        slots.fill_(float("nan"))
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        tex._mega_moe_train_linear(projected, *args, False, False, True, topk=topk)
        assert torch.cuda.max_memory_allocated() - before < capacity * hidden * peer.element_size()
        for slot in range(topk):
            assert torch.equal(slots[:, slot], returned)


@pytest.mark.parametrize("fc2", [True, False], ids=["fc2", "dx"])
def test_empty_owner_skips_return_workspace(monkeypatch, fc2):
    """An empty Qwen3.5-122B owner needs neither return panel."""
    monkeypatch.delenv("NVTE_MOE_TRAIN_RETURN", raising=False)
    capacity, hidden, width, topk = 4096, 3072, 1024, 8
    peer = torch.empty(((1 + topk) * capacity, hidden), device="cuda", dtype=torch.bfloat16)
    x = peer.new_empty((0, width if fc2 else 2 * width))
    weight = peer.new_empty((hidden, width) if fc2 else (2 * width, hidden))
    route = peer.new_empty(0, dtype=torch.int64)
    tiles = peer.new_empty(0, dtype=torch.int32)

    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    tex._mega_moe_train_linear(
        x, [weight], route, tiles, [peer] * 8, 0, capacity, False, fc2, True, topk=topk
    )
    assert torch.cuda.max_memory_allocated() == before


@pytest.mark.parametrize("experts,topk", [(128, 8), (256, 8), (512, 10), (256, 6), (512, 16)])
@pytest.mark.parametrize("tokens", [0, 7, 2048])
def test_pack_mega_moe_routes(experts, topk, tokens):
    """Include dropped, oversubscribed and selected zero-probability slots."""
    probs = torch.randn(experts, tokens, device="cuda").T
    if tokens == 7:
        probs = probs.contiguous()._neg_view()
    probs.requires_grad_()
    mask = torch.rand_like(probs) < float(topk) / experts
    if tokens:
        mask[0] = False
        mask[1] = True
        with torch.no_grad():
            probs[1, 0] = 0
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), _strided_unpack):
        ids, values = te.pack_mega_moe_routes(probs, mask, topk)
    columns = torch.arange(experts, device=probs.device)
    expected = torch.where(mask, columns, experts).sort(dim=1).values[:, :topk]
    missing = expected == experts
    selected = expected.masked_fill(missing, 0)
    want = probs.gather(1, selected).masked_fill(missing, 0)
    torch.testing.assert_close(ids, expected.masked_fill(missing, -1).int(), atol=0, rtol=0)
    torch.testing.assert_close(values, want, atol=0, rtol=0)
    dy = torch.randn(topk, tokens, device="cuda").T
    (actual,) = torch.autograd.grad(values, probs, dy)
    (reference,) = torch.autograd.grad(want, probs, dy)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)

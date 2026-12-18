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


def _strided_unpack(tensor):
    # Restore the same values at non-unit strides, including one-column logits.
    return torch.stack((tensor, tensor), dim=-1)[..., 0]


def test_shared_backward_restores_strided_state():
    from transformer_engine.pytorch._mega_moe_train import _GatedActivation, _SharedResidual
    from transformer_engine.pytorch._mega_moe_train import _SharedMLP

    def rand(width):
        return torch.randn(7, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    x, z, shared, gate = rand(512), rand(1024), rand(512), rand(1)
    dy = torch.randn_like(x)
    activation = (False, 4.0, 25.0)

    def gradients(unpack):
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), unpack):
            y = _GatedActivation.apply(z, activation)
            result = _SharedResidual.apply(y, shared, gate)
        return torch.autograd.grad(result, (z, shared, gate), dy)

    for got, expected in zip(gradients(_strided_unpack), gradients(lambda t: t), strict=True):
        torch.testing.assert_close(got, expected, atol=0, rtol=0)

    state = (x, None, None, gate.T, z, x, shared, gate)
    unpacked = tuple(_strided_unpack(t) if t is not None else None for t in state)
    restored = _SharedMLP.restore(unpacked, activation, False)
    for actual, expected in zip(restored.saved_tensors(), state, strict=True):
        if expected is not None:
            assert actual.is_contiguous()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("width", [640, 3072, 6144])
@pytest.mark.parametrize("activation,linear_beta", [("silu", None), ("situ", None), ("situ", 25.0)])
def test_gated_activation_and_gradient(width, activation, linear_beta):
    from transformer_engine.pytorch._mega_moe_train import _GatedActivation
    from transformer_engine.pytorch.mega_moe import _activation_options

    # Include both softcap saturation regions, zero and unsaturated values.
    z = (torch.randn(7, 2 * width, device="cuda") * 12).bfloat16().requires_grad_()
    with torch.no_grad():
        z[0, :5] = z.new_tensor([-80, -4, 0, 4, 80])
        z[0, width:width + 5] = z.new_tensor([-80, -25, 0, 25, 80])
    dy = torch.randn(7, width, device="cuda", dtype=torch.bfloat16)
    g, u = z.float().chunk(2, dim=1)
    if activation == "situ":
        gate = 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)
        up = 25.0 * torch.tanh(u / 25.0) if linear_beta is not None else u
        expected = (gate * up).bfloat16()
    else:
        expected = (F.silu(g) * u).bfloat16()
    expected_grad, = torch.autograd.grad(expected, z, dy)
    actual = _GatedActivation.apply(z, _activation_options(activation, 4.0, linear_beta))
    actual_grad, = torch.autograd.grad(actual, z, dy)
    _assert_gradient(actual, expected, 0.004)
    _assert_gradient(actual_grad, expected_grad, 0.004)


@pytest.mark.parametrize("kwargs", [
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
])
def test_latent_shared_training_rejects_invalid_options(kwargs):
    x = torch.empty(2, 512, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros((2, 8), device="cuda", dtype=torch.int32)
    p = torch.ones((2, 8), device="cuda")
    with pytest.raises(ValueError):
        te.mega_moe_training(x, ids, p, [], [], **kwargs)


def test_latent_shared_training_validates_before_dense_launch(monkeypatch):
    x = torch.empty(2, 512, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros((2, 8), device=x.device, dtype=torch.int32)
    p = torch.ones((2, 8), device=x.device)

    def unexpected(*args, **kwargs):
        pytest.fail("Dense work launched before routed shape validation")

    monkeypatch.setattr(F, "linear", unexpected)
    with pytest.raises(ValueError, match="FC1 and FC2 weights"):
        te.mega_moe_training(
            x, ids, p, [x.new_empty(256, 256)], [x.new_empty(512, 128)],
            shared_fc1_weight=x.new_empty(256, 512),
            shared_fc2_weight=x.new_empty(512, 128),
        )


@pytest.mark.parametrize("latent", [False, True])
@pytest.mark.parametrize("compute", ["bf16"])
def test_latent_shared_training_preserves_bf16_under_autocast(monkeypatch, latent, compute):
    import transformer_engine.pytorch.mega_moe as moe
    from transformer_engine.pytorch._mega_moe_train import _SharedResidual, _combine_output

    # Isolate the dense precision policy; distributed expert math is checked by
    # the independent full-block EP tests. The opaque residual has one gradient
    # edge, matching the routed Function's contract.
    class Routed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, residual):
            return _combine_output(x.unsqueeze(1), residual)

        @staticmethod
        def backward(ctx, dy):
            return dy, None

    def routed(x, *args, residual=None, **kwargs):
        assert x.dtype == torch.bfloat16
        if residual is None:
            return x.clone()
        assert residual[0].dtype == residual[2].dtype == torch.bfloat16
        return _SharedResidual.apply(Routed.apply(x, residual), residual[0], residual[2])

    monkeypatch.setattr(moe, "_run_mega_moe", routed)
    torch.manual_seed(876)
    x = torch.randn(9, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h = 256 if latent else 512
    ids = torch.zeros((9, 8), device=x.device, dtype=torch.int32)
    p = torch.ones((9, 8), device=x.device)
    weight = lambda *shape: (torch.randn(*shape, device=x.device, dtype=x.dtype) / 32).requires_grad_()
    dense = dict(shared_fc1_weight=weight(256, 512), shared_fc2_weight=weight(512, 128),
                 shared_gate_weight=weight(1, 512))
    if latent:
        dense.update(latent_down_weight=weight(h, 512), latent_up_weight=weight(512, h),
                     latent_norm_weight=torch.ones(h, device=x.device, dtype=x.dtype, requires_grad=True))
    params = (x, *dense.values())
    args = (x, ids, p, [x.new_empty(256, h)], [x.new_empty(h, 128)])
    dy = torch.randn_like(x)
    expected = te.mega_moe_training(*args, compute=compute, overlap_shared=True, **dense)
    expected_grads = torch.autograd.grad(expected, params, dy)
    with torch.autocast("cuda", dtype=torch.float16):
        actual = te.mega_moe_training(*args, compute=compute, overlap_shared=True, **dense)
    assert actual.dtype == torch.bfloat16
    actual_grads = torch.autograd.grad(actual, params, dy)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_latent_shared_training_joins_stream_on_error(monkeypatch):
    x = torch.ones(2, 512, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros((2, 8), device=x.device, dtype=torch.int32)
    p = torch.ones((2, 8), device=x.device)
    a = torch.ones(8192, 8192, device=x.device, dtype=x.dtype)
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
        te.mega_moe_training(
            x, ids, p, [x.new_ones(256, 512)], [x.new_ones(512, 128)],
            shared_fc1_weight=x.new_ones(256, 512),
            shared_fc2_weight=x.new_ones(512, 128), overlap_shared=True,
        )
    end = torch.cuda.current_stream().record_event()
    end.synchronize()
    assert calls == 2 and pending.query()


@pytest.mark.parametrize("rows,hidden,strided,need_x,need_w", [
    (0, 512, False, True, True), (129, 640, True, True, True),
    (7, 2560, False, True, True), (7, 4096, False, True, True),
    (7, 8192, False, True, True), (25, 512, False, True, False),
    (25, 512, False, False, True),
])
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
            for value, reference in zip(got, want, strict=True):
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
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


@pytest.mark.parametrize("tokens,topk,hidden", [(0, 10, 641), (7, 3, 641), (17, 10, 512), (9, 16, 2048)])
def test_training_combine_matches_ordered_bf16(tokens, topk, hidden):
    from transformer_engine.pytorch._mega_moe_train import _combine_output

    slots = torch.randn(tokens, topk, hidden, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(_combine_output(slots, None), _training_combine_reference(slots),
                               atol=0, rtol=0)


@pytest.mark.parametrize("topk,hidden,gated", [
    (6, 640, False), (10, 640, False), (16, 640, False),
    (10, 2560, True), (10, 4096, True), (10, 8192, True),
])
def test_shared_combine_preserves_rounding_and_gradient(topk, hidden, gated):
    from transformer_engine.pytorch._mega_moe_train import _combine_output, _SharedResidual

    slots = torch.randn(7, topk, hidden, device="cuda", dtype=torch.bfloat16)
    shared = torch.randn(7, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(7, 1, device="cuda", dtype=torch.bfloat16, requires_grad=True) if gated else None
    if gated:
        with torch.no_grad():
            gate[:3, 0] = gate.new_tensor([-80, 0, 80])
    routed = _training_combine_reference(slots).requires_grad_()
    expected = routed + (shared * torch.sigmoid(gate) if gated else shared)
    combined = _combine_output(slots, (shared, None, gate))
    if gated:
        _assert_gradient(combined, expected, 0.004)
    else:
        torch.testing.assert_close(combined, expected, atol=0, rtol=0)
    # Routed derivative comes from its existing autograd Function; the bridge
    # supplies the second, shared edge without another numerical output add.
    source = combined.detach().requires_grad_()
    output = _SharedResidual.apply(source, shared, gate)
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


@pytest.mark.parametrize("m,n", [(1024, 2048), (2048, 512)])
def test_indexed_wgrad_uses_each_experts_reduction_length(m, n):
    torch.manual_seed(613)
    stride = 1216
    counts = [0, 512, 959, 960, 1024, 1088, 1152, 1153] * 4
    counts[8] = 1025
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
    # Check both sides of every output tile, including the two four-column W1 groups.
    rows = torch.arange(0, m, 256, device=x.device)
    rows = torch.cat((rows, rows + 255))
    cols = torch.arange(0, n, 256, device=x.device)
    cols = torch.cat((cols, cols + 255))
    for expert, (grad, count) in enumerate(zip(grads, counts)):
        active = slice(expert * stride, expert * stride + count)
        expected = dy[active, rows].float().T @ x[active, cols].float()
        torch.testing.assert_close(grad[rows[:, None], cols], expected.to(x.dtype), atol=0, rtol=0)


@pytest.mark.parametrize(
    "m,n,dtype",
    [(None, 2048, torch.bfloat16)] + [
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
    rows = len(counts) * stride
    x = torch.full((rows, n), 7, dtype=torch.bfloat16, device="cuda")
    dy = x.new_full((rows, m), -5)
    lengths = torch.tensor(counts, dtype=torch.int32, device=x.device)
    offsets = torch.arange(len(counts) + 1, dtype=torch.int32, device=x.device) * stride
    grads = [x.new_full((m, n), float("nan"), dtype=dtype) for _ in counts]

    # Small integers accumulate exactly in FP32. Keep every padded element nonzero.
    for expert, count in enumerate(counts):
        live = slice(expert * stride, expert * stride + count)
        x[live].random_(-1, 2)
        dy[live].random_(-1, 2).mul_(5)
    tex.mega_moe_wgrad(dy, x, offsets, grads, False, lengths)
    for expert, (count, grad) in enumerate(zip(counts, grads)):
        live = slice(expert * stride, expert * stride + count)
        reference = dy[live].float().T @ x[live].float()
        torch.testing.assert_close(grad, reference.to(grad.dtype), atol=0, rtol=0)

    if latent:
        # A fractional initial value distinguishes FP32 accumulation from
        # rounding the new weight gradient to BF16 before adding it.
        for grad in grads:
            grad.fill_(0.125)
        tex.mega_moe_wgrad(dy, x, offsets, grads, True, lengths)
        for expert, (count, grad) in enumerate(zip(counts, grads)):
            live = slice(expert * stride, expert * stride + count)
            reference = dy[live].float().T @ x[live].float()
            torch.testing.assert_close(grad, (reference + 0.125).to(dtype), atol=0, rtol=0)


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
    [(1280, 2560, 32), (2560, 640, 32), (2048, 3072, 8), (4096, 1024, 16),
     (4096, 8192, 16), (8192, 2048, 16), (4096, 8192, 8), (8192, 2048, 8)],
)
def test_wgrad_accumulates_live_rows(m, n, groups):
    torch.manual_seed(641)
    # Cover the fixed 1,024-row pipeline, ragged and short reductions, and empty experts.
    stride = 8192 if groups == 8 and max(m, n) == 8192 else 1280
    counts = [0, 63, 191, 192, 513, 960, 1024, 1153] * (groups // 8)
    if stride == 8192:
        counts[-3:] = [7936, 8128, 8192]
    x = torch.full((len(counts) * stride, n), 7, device="cuda", dtype=torch.bfloat16)
    dy = x.new_full((len(counts) * stride, m), -5)
    offsets = torch.arange(len(counts) + 1, device=x.device, dtype=torch.int32) * stride
    lengths = torch.tensor(counts, device=x.device, dtype=torch.int32)
    starts = [3 + expert % 5 for expert in range(len(counts))]
    grads = [x.new_full((m, n), initial) for initial in starts]

    # Keep padding nonzero and use small integer operands for an exact FP32 dot product.
    for expert, count in enumerate(counts):
        active = slice(expert * stride, expert * stride + count)
        x[active].random_(-1, 2)
        dy[active].random_(-1, 2)
    tex.mega_moe_wgrad(dy, x, offsets, grads, True, lengths)

    # Sample both ends of every tile, including the partial Flash FC2 tile.
    rows = torch.arange(0, m, 256, device=x.device)
    rows = torch.cat((rows, rows + 255))
    cols = torch.arange(0, n, 256, device=x.device)
    cols = torch.cat((cols, (cols + 255).clamp_max(n - 1)))
    for expert, (grad, count, initial) in enumerate(zip(grads, counts, starts, strict=True)):
        if count == 0:
            assert torch.all(grad == initial)
            continue
        active = slice(expert * stride, expert * stride + count)
        expected = dy[active, rows].float().T @ x[active, cols].float() + initial
        torch.testing.assert_close(grad[rows[:, None], cols], expected.to(x.dtype), atol=0, rtol=0)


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
    # Explicit live lengths must exclude poisoned padding even for expert
    # intervals long enough to qualify for the static-stride schedule.
    tex.mega_moe_wgrad(left, right, offsets, outputs, False, lengths)
    for value, count in zip(outputs, (0, 128, 256), strict=True):
        torch.testing.assert_close(value, torch.full_like(value, count), atol=0, rtol=0)
    # Training's zero-filled padding permits the full-CSR variant without
    # changing either the wide gradient or the tall pipelined gradient.
    left.nan_to_num_(nan=0)
    right.nan_to_num_(nan=0)
    tex.mega_moe_wgrad(left, right, offsets, outputs, False)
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
        dh, z, prob, None, dz_ref, dp_ref, width, 1024, SITU=True, SPLIT=True, num_warps=4,
    )
    y, _ = tex._mega_moe_train_situ(z, prob, None)
    dz, dp = tex._mega_moe_train_situ(z, prob, dh)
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
        packed = torch.full((rows, k), float("nan"), device="cuda", dtype=torch.bfloat16)
        actual = tex._mega_moe_train_linear(
            packed, weights, route, experts, [peer] * 8, 0, capacity, True, transpose,
            topk=topk, links=links,
        )
        expected_input = torch.zeros_like(packed)
        expected_input[live] = peer[(route[live] % 2**32) // topk]
        torch.testing.assert_close(packed, expected_input, atol=0, rtol=0)
        expected = torch.cat([
            expected_input[first:first + 1024].float()
            @ (weight.float().T if transpose else weight.float())
            for first, weight in zip((0, 1024), weights, strict=True)
        ]).bfloat16()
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
        packed = peer.new_full((end - begin, hidden), float("nan"))
        parts = prob.new_full((end - begin, 3), float("nan"))
        tiles = torch.zeros((end - begin) // 256, device="cuda", dtype=torch.int32)
        dz = tex._mega_moe_train_linear(
            packed, [weight], route[begin:end], tiles, [peer] * 8, 0, capacity, True, False,
            topk=topk, grad_z=z[begin:end], prob=prob[begin:end], partial_dp=parts,
        )
        return packed, dz, parts

    split = 32 * 256
    actual = project(0, rows)
    for full, left, right in zip(actual, project(0, split), project(split, rows), strict=True):
        torch.testing.assert_close(full, torch.cat((left, right)), atol=0, rtol=0)


def test_bf16_training_panel_fanout_and_return_on_local_peer():
    # Model a 32-rank descriptor with only local traffic. Each source row
    # fans out across multiple panels, including the partial final panel.
    torch.manual_seed(2027)
    capacity, topk, hidden, rank = 4096, 16, 3584, 3
    rows = capacity * topk
    peer = torch.empty((capacity + rows, hidden), device="cuda", dtype=torch.bfloat16)
    peer[:capacity].normal_()
    peer[capacity:].fill_(float("nan"))
    row = torch.arange(rows, device="cuda", dtype=torch.int64)
    route = (rank << 32) + row % capacity * topk + row // capacity
    successor = torch.where(row + capacity < rows, row + capacity + 1, 0).int()
    links = torch.where(row < capacity, successor, ~successor)
    experts = torch.zeros(rows // 256, dtype=torch.int32, device="cuda")
    weight = torch.randn((6144, hidden), dtype=peer.dtype, device="cuda")
    packed = torch.full_like(peer[capacity:], float("nan"))
    args = ([weight], route, experts, [peer] * 32, rank, capacity)
    projected = tex._mega_moe_train_linear(packed, *args, True, True, topk=topk, links=links)
    tex._mega_moe_train_linear(projected, *args, False, False, True, topk=topk)

    ref = peer[:capacity] @ weight.T
    returned = ref @ weight
    slots = peer[capacity:].view(capacity, topk, hidden)
    for slot in range(topk):
        block = slice(slot * capacity, (slot + 1) * capacity)
        assert torch.equal(packed[block], peer[:capacity])
        assert torch.equal(projected[block], ref)
        assert torch.equal(slots[:, slot], returned)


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
    actual, = torch.autograd.grad(values, probs, dy)
    reference, = torch.autograd.grad(want, probs, dy)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)

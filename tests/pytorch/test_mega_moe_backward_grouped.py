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


def test_fp8_restore_batched_weight_scales():
    from transformer_engine.pytorch._mega_moe_fp8 import _restore_operand

    scales = torch.empty_strided((3, 16, 6), (128, 6, 1), device="cuda").uniform_()
    assert _restore_operand(scales) is scales
    for t in (scales.contiguous(), _strided_unpack(scales), torch._neg_view(-scales)):
        restored = _restore_operand(t)
        assert restored.stride() == scales.stride()
        torch.testing.assert_close(restored, scales, rtol=0, atol=0)

    raw = torch.arange(256, device="cuda", dtype=torch.uint8)
    neg = torch._neg_view((raw ^ 0x80).view(torch.float8_e4m3fn))
    restored = _restore_operand(neg)
    torch.testing.assert_close(restored.view(torch.uint8), raw, rtol=0, atol=0)


def test_shared_backward_restores_strided_state():
    from transformer_engine.pytorch._mega_moe_train import _GatedActivation, _SharedResidual
    from transformer_engine.pytorch._mega_moe_fp8 import _SharedMLP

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


@pytest.mark.parametrize("tokens,topk,hidden", [(0, 10, 641), (7, 3, 641), (17, 10, 512), (9, 16, 2048)])
def test_training_combine_matches_native(tokens, topk, hidden):
    from transformer_engine.pytorch._mega_moe_train import _combine_output

    slots = torch.randn(tokens, topk, hidden, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(_combine_output(slots, None), tex.mega_moe_combine(slots),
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
    routed = tex.mega_moe_combine(slots).requires_grad_()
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


@pytest.mark.parametrize("tokens,topk,hidden", [(0, 10, 640), (7, 6, 640), (9, 10, 4096), (12, 16, 8192)])
def test_fp8_combine_shared_input_gradients(tokens, topk, hidden):
    """Both input branches must round at the original BF16 boundaries."""
    from transformer_engine.pytorch._mega_moe_train import _combine_output

    slots = torch.randn(tokens, topk, hidden, device="cuda", dtype=torch.bfloat16)
    dx = torch.randn_like(slots[:, 0].contiguous())
    dg = dx.new_empty((tokens, 1)).normal_()
    gate = dx.new_empty((1, 2 * hidden)).normal_()[:, ::2]
    expected = _combine_output(slots, None) + (dx + dg * gate)
    actual = _combine_output(slots, (dx, None, dg), gate_weight=gate)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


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


def test_training_gradient_targets_overwrite_empty_experts():
    from transformer_engine.pytorch._mega_moe_fp8 import _wgrad_operands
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
        tex._mega_moe_fp8_wgrad(*_wgrad_operands(x, x, offsets), targets, add)
        torch.testing.assert_close(targets[0], weights[0], atol=0, rtol=0)
        torch.testing.assert_close(targets[1], x, atol=0, rtol=0.01)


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


@pytest.mark.parametrize("topk", [10, 16])
def test_fp8_input_gradient_reservation_validation(topk):
    # Empty owners exercise admission without launching a peer kernel. A
    # reservation must never reduce the resident grid of a source producer.
    q = torch.empty((0, 512), device="cuda", dtype=torch.float8_e4m3fn)
    sf = torch.empty((4, 0), device="cuda", dtype=torch.float32)
    weight = torch.empty((512, 512), device="cuda", dtype=q.dtype)
    weight_sf = torch.empty((4, 4), device="cuda", dtype=torch.float32)
    route = torch.empty(0, device="cuda", dtype=torch.int64)
    expert = torch.empty(0, device="cuda", dtype=torch.int32)
    peer = torch.empty((4 * (1 + topk), 512), device="cuda", dtype=torch.bfloat16)
    args = (q, sf, [weight], [weight_sf], route, expert, [peer] * 8, 0, 4)
    for reserve in (0, 1):
        tex._mega_moe_fp8_train_linear(
            *args, scatter=True, input_grad=True, topk=topk, reserve_sms=reserve
        )
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    for reserve in (-1, sm_count):
        with pytest.raises(RuntimeError, match="reservation"):
            tex._mega_moe_fp8_train_linear(
                *args, scatter=True, input_grad=True, topk=topk, reserve_sms=reserve
            )
    with pytest.raises(RuntimeError, match="reservation"):
        tex._mega_moe_fp8_train_linear(*args, scatter=True, topk=topk, reserve_sms=1)
    with pytest.raises(RuntimeError, match="reservation"):
        tex._mega_moe_fp8_train_linear(
            *args, source=peer[:4], topk=topk, reserve_sms=1
        )


@pytest.mark.parametrize("hidden,width", [(512, 512), (5120, 2304)])
@pytest.mark.parametrize("scatter,capacity", [(False, 1), (True, 1), (True, 40)])
@pytest.mark.parametrize("empty", [False, True])
def test_fp8_projection_preserves_padding_and_nonleading_live_rows(hidden, width, scatter, capacity, empty):
    """Empty 128-row tiles must retain zero padding without skipping live holes."""
    from transformer_engine.pytorch import quantize_mega_moe_weights

    torch.manual_seed(1273)
    rows, topk = 512, 8
    w1 = [(torch.randn(2 * width, hidden, device="cuda") / hidden**0.5).bfloat16()
          for _ in range(2)]
    w2 = [(torch.randn(hidden, width, device="cuda") / width**0.5).bfloat16()
          for _ in range(2)]
    first, _ = quantize_mega_moe_weights(w1, w2).operands()
    weights, scales = (first[2], first[3]) if scatter else (first[0], first[1])
    k, n = (2 * width, hidden) if scatter else (hidden, 2 * width)
    source = (torch.randn(1, k, device="cuda") / k**0.5).bfloat16()
    q = (torch.randn(rows, k, device="cuda") * 0.1).to(torch.float8_e4m3fn)
    sf = torch.full((k // 128, rows), 0.25, device="cuda")
    route = torch.full((rows,), -1, device="cuda", dtype=torch.int64)
    # At 160 routes per expert, test both sides of the shifted boundary.
    live = torch.tensor([191, 192, 511] if capacity > 1 else [1, 257, 260], device="cuda")
    if not empty:
        route[live] = torch.arange(3, device="cuda")
    expert = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    peer = torch.zeros(((1 + topk) * capacity, n if scatter else k), device="cuda", dtype=torch.bfloat16)
    output = tex._mega_moe_fp8_train_linear(
        q, sf, weights, scales, route, expert, [peer] * 8, 0, capacity,
        source=None if scatter else source, scatter=scatter, input_grad=scatter, topk=topk,
    )
    actual = peer[capacity:] if scatter else output
    assert torch.isfinite(actual).all()
    assert not torch.count_nonzero(actual if empty else actual[3:] if scatter else actual[route < 0])
    if not empty:
        for slot, row in enumerate(live.tolist()):
            owner = row // 256
            weight = (weights[owner].float().reshape(n // 128, 128, k // 128, 128)
                      * scales[owner][:, None, :, None]).reshape(n, k)
            operand = q[row].float() * sf[:, row].repeat_interleave(128)
            reference = torch.nn.functional.linear(operand, weight)
            value = actual[slot] if scatter else actual[row]
            drift = (value.float() - reference).norm() / reference.norm().clamp_min(1e-12)
            assert drift < 0.004


@pytest.mark.parametrize("world,cap,topk,widths", [
    (8, 512, 8, (512, 1024)),
    (8, 4096, 8, (2048, 1536)),
    (8, 4096, 10, (2560, 1280)),
    (16, 2048, 16, (3584, 6144)),
    (16, 2048, 16, (3584, 3072)),
])
def test_fp8_projection_tiles_preserve_expert_boundaries(world, cap, topk, widths):
    """Mix 192- and 128-row projections, including empty owners and internal holes."""
    from transformer_engine.pytorch._mega_moe_fp8 import _projection_plan
    from transformer_engine.pytorch._mega_moe_train_route import stage_source

    torch.manual_seed(310)
    sizes = [0, 128, 384, 640, 0, 768]
    if cap >= 2048:
        # Trigger split dispatch with an uneven prefix before the hot expert.
        sizes = [0, 128, 384, 157 * 128]
    opts = {"device": "cuda", "dtype": torch.int32}
    # Add an expert whose final two panels have 64 trailing padding rows.
    sizes.append(640)
    offsets = torch.tensor([0, *sizes], **opts).cumsum(0, dtype=torch.int32)
    tiles = torch.tensor([i for i, size in enumerate(sizes) for _ in range(size // 128)], **opts)
    lengths = torch.tensor(sizes, **opts)
    lengths[-1] -= 64
    tasks = _projection_plan(tiles, offsets, lengths)
    triples = sum(size // 384 for size in sizes)
    assert tasks[0].tolist() == [2 * triples + 1, tiles.numel() - triples - 1]
    rows = sum(sizes)
    source = torch.randn(cap, widths[0], dtype=torch.bfloat16, device="cuda")
    route = torch.arange(rows, device="cuda")
    route[::7] = -1
    route[-64:] = -1
    w1 = [source.new_empty((widths[1], widths[0])).normal_() for _ in sizes]
    w2 = [source.new_empty((widths[0], widths[1] // 2)).normal_() for _ in sizes]
    first, _ = te.quantize_mega_moe_weights(w1, w2).operands()
    q = torch.empty(rows, widths[0], dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.empty(widths[0] // 128, rows, device="cuda")
    for scatter in (False, True):
        outputs = []
        for plan in (tiles, tasks):
            peer = source.new_zeros(((1 + topk) * cap, widths[int(scatter)]))
            if not scatter:
                stage_source(peer, source, cap, topk, False, fp8=True, staged=True)
            out = tex._mega_moe_fp8_train_linear(
                q, sf, *first[:2], route, plan, [peer] * world, 0, cap,
                source=None if scatter else source, staged=not scatter, scatter=scatter, topk=topk,
            )
            outputs.append(peer[cap:] if scatter else out)
        torch.testing.assert_close(*outputs, rtol=0, atol=0)


@pytest.mark.parametrize("world,tiles,width", [
    (8, 3, 640), (8, 161, 640), (8, 161, 1024),
    (32, 159, 640), (32, 160, 640), (32, 161, 1024),
])
def test_fp8_staged_dispatch_uses_128_row_owners(world, tiles, width):
    """Check narrow and extended dH projections across the split dispatch boundary."""
    from transformer_engine.pytorch._mega_moe_train_route import stage_source

    torch.manual_seed(340)
    rows, hidden, cap, topk = tiles * 128, 2560, 32, 10
    w1 = [torch.randn(2 * width, hidden, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    w2 = [torch.randn(hidden, width, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    _, second = te.quantize_mega_moe_weights(w1, w2).operands()
    weights, scales = second[2:]
    source = torch.randn(3, hidden, device="cuda", dtype=torch.bfloat16)
    peer = torch.full(((1 + topk) * cap, hidden), 5, device="cuda", dtype=source.dtype)
    slots = stage_source(peer, source, cap, topk, False, fp8=True, staged=True)
    route = torch.full((rows,), -1, device="cuda", dtype=torch.int64)
    live = torch.tensor([1, 128, 130], device="cuda")
    route[live] = torch.tensor([29, 0, 12], device="cuda")
    expert = torch.ones(tiles, dtype=torch.int32, device="cuda")
    expert[0] = 0
    q, sf, columns, column_scales = tex._mega_moe_fp8_saved_panels(source, rows, width)
    assert columns.shape == (rows, width) and columns.dtype == q.dtype
    assert column_scales.shape == (rows // 128 * (width // 128),)
    # Poison the destinations to catch incomplete writes in the padded tail.
    q.view(torch.uint8).fill_(255)
    sf.fill_(float("nan"))
    out = tex._mega_moe_fp8_train_linear(
        q, sf, weights, scales, route, expert, [peer] * world, 0, cap, source=source,
        topk=topk, staged=True,
    )
    assert torch.all(slots == 5)
    assert not torch.count_nonzero(out[route < 0])
    assert not torch.count_nonzero(q.view(torch.uint8)[route < 0])
    assert torch.all(sf[:, route < 0] == 1)
    blocks = source.float().reshape(3, -1, 128)
    expected = blocks.abs().amax(2).clamp_min(1.e-4) / 448
    torch.testing.assert_close(sf[:, live].T, expected[[2, 0, 1]], rtol=1.e-6, atol=0)
    for row, token, owner in ((1, 2, 0), (128, 0, 1), (130, 1, 1)):
        act = q[row].float() * sf[:, row].repeat_interleave(128)
        assert (act - source[token]).norm() < 0.04 * source[token].float().norm()
        weight = (weights[owner].float().reshape(width // 128, 128, hidden // 128, 128)
                  * scales[owner][:, None, :, None]).reshape(width, hidden)
        ref = F.linear(act, weight)
        assert (out[row].float() - ref).norm() < 0.004 * ref.norm()

    # The same source token can fan out to several experts, including a
    # nonconsecutive chain from the first tile into the last. The last
    # tile also contains its own independent source in the split launch.
    last = rows - 114
    route[129], route[last], route[-1] = 22, 24, 1
    args = (q, sf, weights, scales, route, expert, [peer] * world, 0, cap)
    control = tex._mega_moe_fp8_train_linear(*args, source=source, topk=topk, staged=True)
    previous = q.view(torch.uint8).clone(), sf.clone()
    links = torch.zeros(rows, dtype=torch.int32, device="cuda")
    links[1], links[129], links[last] = 130, ~(last + 1), ~0
    q.view(torch.uint8).fill_(127)
    sf.fill_(float("nan"))
    actual = tex._mega_moe_fp8_train_linear(
        *args, source=source, topk=topk, staged=True, links=links,
    )
    # The 192-row schedule must visit the last dispatch panel, even when
    # both the control and fanout variants use that same schedule.
    torch.testing.assert_close(actual[-1], actual[128], rtol=0, atol=0)
    torch.testing.assert_close(actual[last], actual[129], rtol=0, atol=0)
    torch.testing.assert_close(actual, control, rtol=0, atol=0)
    torch.testing.assert_close(q.view(torch.uint8), previous[0], rtol=0, atol=0)
    torch.testing.assert_close(sf, previous[1], rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="fanout link"):
        tex._mega_moe_fp8_train_linear(*args, source=source, topk=topk, staged=True, links=links[1:])


@pytest.mark.parametrize("n,k,input_grad", [
    (8192, 2048, False), (8192, 4096, True), (4096, 1024, False),
    (2048, 768, False), (2560, 1280, True), (2048, 512, False), (2048, 1024, True),
])
def test_fp8_return_positive_accumulation(n, k, input_grad):
    # Keeping the entire K reduction in the MMA accumulator loses precision
    # even with constant scales. Each K128 partial needs FP32 promotion.
    # Force multiple tiles per CTA. Alternate scales to detect a late return
    # reading a subsequent tile, and leave holes in every warp's output.
    rows, capacity, topk = (512, 256, 10) if n == 8192 else (2048, 2048, 10)
    narrow = n == 2048 and k in (512, 1024)
    experts = 32 if narrow else 1
    if narrow:
        rows, topk = 4096, 8
    q = torch.full((rows, k), 448.0, device="cuda").to(torch.float8_e4m3fn)
    weight = torch.full((n, k), 448.0, device="cuda").to(q.dtype)
    sf = torch.full((k // 128, rows), 1.0 / 448.0, device="cuda")
    weight_sf = torch.full((n // 128, k // 128), 1.0 / 448.0, device="cuda")
    route = torch.arange(rows, device="cuda", dtype=torch.int64)
    sf.view(k // 128, -1, 128)[:, 1::2].mul_(2)
    route[::17] = -1
    expert = torch.zeros(rows // 256, device="cuda", dtype=torch.int32)
    peer = torch.zeros(((1 + topk) * capacity, n), device="cuda", dtype=torch.bfloat16)
    tex._mega_moe_fp8_train_linear(
        q, sf, [weight] * experts, [weight_sf] * experts,
        route, expert, [peer] * 8, 0, capacity,
        scatter=True, input_grad=input_grad, topk=topk,
    )
    actual = peer[capacity:capacity + rows]
    expected = torch.full_like(actual, k)
    expected.view(-1, 128, n)[1::2].mul_(2)
    expected[::17] = 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("hidden, experts, block", [
    (2048, 32, 256), (2560, 64, 256), (3072, 32, 256), (3072, 8, 256),
    (4096, 16, 256), (8192, 16, 256), (2048, 32, 128), (8192, 64, 128),
    (2560, 16, 128), (3072, 8, 128), (4096, 16, 128), (8192, 16, 128),
])
def test_fp8_wgrad_panels_match_used_expert_tiles(hidden, experts, block):
    """Both A layouts and the B layout retain their FP8 bytes and K128 scales."""
    from transformer_engine.pytorch._mega_moe_fp8 import _wgrad_operand

    # Include empty experts and a one-row tail.
    counts = [0] * experts
    counts[0], counts[experts // 2], counts[-1] = 129, 257, 1
    sizes = [(n + block - 1) // block * block for n in counts]
    rows = sum(sizes)
    boundaries, owners = [0], []
    for expert, size in enumerate(sizes):
        boundaries.append(boundaries[-1] + size)
        owners.extend([expert] * (size // block))
    device = {"device": "cuda", "dtype": torch.int32}
    offsets = torch.tensor(boundaries, **device)
    tiles = torch.tensor(owners, **device)
    lengths = torch.tensor([(n + 63) // 64 * 64 for n in counts], **device)
    values, scales = [], []
    projection = {2048: 1024, 2560: 1280, 8192: 4096}.get(hidden, 2048)
    for width in (hidden, projection, hidden):
        # Both signed zeros, every finite E4M3 magnitude and nontrivial FP32 scales.
        bits = (torch.arange(rows * width, device="cuda") % 254).int()
        bits += bits >= 127
        values.append(bits.byte().view(torch.float8_e4m3fn).view(rows, width))
        scale = torch.arange(rows * (width // 128), device="cuda").reshape(-1, rows)
        scales.append(((scale % 17 - 8).float() / 7).contiguous())

    panels = tex._mega_moe_fp8_wgrad_panels
    staged = block == 128 and experts in (8, 16)
    if staged:
        # Staged X has a peak E4M3 code in each non-tiny 128-wide group.
        # Trailing padding has unit scale and must not set the panel maximum.
        x = values[2].view(torch.uint8)
        x[:, ::128] = 0x7E
        scales[2].abs_().add_(0.125).mul_(0.001)
        for start, count, size in zip(boundaries[:-1], counts, sizes, strict=True):
            x[start + count : start + size].zero_()
            scales[2][:, start + count : start + size].fill_(1.0)
    packed = panels(values, scales, tiles, offsets, lengths, staged_x=staged, dense=block == 128)
    grads = panels(values[:2], scales[:2], tiles, offsets, lengths)
    source = panels(values[2:], scales[2:], tiles, offsets, lengths)
    split = (*grads[:2], source[0], *grads[2:], source[1])
    for i, (value, row_scale) in enumerate(zip(values, scales)):
        width = value.size(1)
        expected, expected_scales = _wgrad_operand(value, offsets, offsets, rows, i < 2, row_scale)
        for e, n in enumerate(counts):
            if not n:
                continue
            lo, hi = boundaries[e:e + 2]
            used = ((n + 127) // 128) * 128
            a = packed[i][lo:hi].view(torch.uint8).view(width, -1)
            partial = split[i][lo:hi].view(torch.uint8).view(width, -1)
            torch.testing.assert_close(partial[:, :used], a[:, :used], rtol=0, atol=0)
            b = expected[lo:hi].view(torch.uint8).view(width, -1)
            torch.testing.assert_close(a[:, :used], b[:, :used], rtol=0, atol=0)
            if i < 2:
                scale_slice = slice(lo // 128, (lo + used) // 128)
                a, b = packed[3 + i][scale_slice], expected_scales[scale_slice]
                torch.testing.assert_close(split[3 + i][scale_slice], a, rtol=0, atol=0)
            else:
                scale_slice = slice(lo // 128 * (width // 128), hi // 128 * (width // 128))
                a = packed[3 + i][scale_slice].view(width // 128, -1)[:, :used // 128]
                partial = split[3 + i][scale_slice].view(width // 128, -1)[:, :used // 128]
                torch.testing.assert_close(partial, a, rtol=0, atol=0)
                b = expected_scales[scale_slice].view(width // 128, -1)[:, :used // 128]
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("rows", [1025, 1281])
def test_fp8_row_panels_match_decoded_ragged_rows(left, rows):
    """Row-cache conversion preserves decoded values, CSR updates and scale layout."""
    import triton
    from transformer_engine.pytorch._mega_moe_fp8 import _quantize_panels, _wgrad_operand

    features = 256
    q = ((torch.arange(rows * features, device="cuda") % 7) - 3).reshape(rows, features)
    q = q.float().to(torch.float8_e4m3fn)
    sf = torch.exp2((torch.arange(2 * rows, device="cuda") % 6 - 3).float()).reshape(2, rows)
    sf[:, ::11].neg_()
    sf[:, ::17].zero_()
    decoded = q.float() * sf.T.repeat_interleave(128, dim=1)
    offsets = torch.empty(6, device="cuda", dtype=torch.int32)
    padded = torch.empty_like(offsets)
    for counts in ([0, 129, 128, 512, rows - 769], [129, 0, 383, 257, rows - 769]):
        begins, aligned = [0], [0]
        for count in counts:
            begins.append(begins[-1] + count)
            aligned.append(aligned[-1] + triton.cdiv(count, 128) * 128)
        offsets.copy_(torch.tensor(begins, device="cuda", dtype=torch.int32))
        padded.copy_(torch.tensor(aligned, device="cuda", dtype=torch.int32))
        capacity = aligned[-1]
        # The established dense FP32 path does not decode FP8 or read row scales.
        expected = _wgrad_operand(decoded, offsets, padded, capacity, left)
        actual = _wgrad_operand(q, offsets, padded, capacity, left, sf)
        for value, want in zip(actual, expected):
            torch.testing.assert_close(value.float(), want.float(), rtol=0, atol=0)
        if left:
            _quantize_panels[(features // 128, capacity // 128)](
                q, offsets, padded, *actual, rows, features, 5, 8, 128, True,
                row_scales=sf, FROM_FP8=True, num_warps=4,
            )
            for value, want in zip(actual, expected):
                torch.testing.assert_close(value.float(), want.float(), rtol=0, atol=0)


def test_fp8_activation_gradient_with_variable_owner_rows():
    from transformer_engine.pytorch._mega_moe_fp8 import _activation_grad

    width = 256
    for rows in (512, 768, 1024):
        z = torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16)
        dh = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        prob = torch.rand(rows, device="cuda")
        prob[::11] = 0
        q = torch.empty_like(z, dtype=torch.float8_e4m3fn)
        sf = torch.empty((2 * width // 128, rows), device="cuda")
        dp = torch.empty_like(prob)
        _activation_grad[(rows // 2,)](
            dh, z, prob, q, sf, dp, width, rows, width, 2, num_warps=8,
        )
        gate, up = z.float().chunk(2, -1)
        sigmoid = gate.sigmoid()
        scaled = dh.float() * prob[:, None]
        dg = (scaled * up * sigmoid * (1 + gate * (1 - sigmoid))).bfloat16()
        du = (scaled * gate * sigmoid).bfloat16()
        gradients = torch.cat((dg, du), -1).float().reshape(rows, -1, 128)
        expected_sf = gradients.abs().amax(-1).clamp_min(1.e-4) / 448
        expected_q = (gradients / expected_sf[:, :, None]).reshape_as(q).to(q.dtype)
        _assert_gradient(q, expected_q, 0.004)
        _assert_gradient(sf, expected_sf.T.contiguous(), 0.004)
        _assert_gradient(dp, (dh.float() * (gate * sigmoid * up)).sum(-1), 0.004)


@pytest.mark.parametrize("dtype, m, n", [
    (torch.bfloat16, 512, 256), (torch.float32, 512, 256),
    (torch.bfloat16, 512, 384), (torch.float32, 512, 384),
    (torch.bfloat16, 6144, 3584), (torch.bfloat16, 3584, 3072),
    (torch.float32, 6144, 3584), (torch.float32, 3584, 3072),
    (torch.float32, 2560, 640),
    (torch.bfloat16, 4096, 8192),
])
def test_fp8_weight_gradients_against_independent_block_products(dtype, m, n):
    """Check ragged/empty CSR, M/N tails, overwrite and accumulation.

    Native FP8 MMA has its own accumulation rounding. Independent library FP8
    products with explicit block scaling are the oracle; CPU FP64 multiplication
    of dequantized operands would impose a different arithmetic contract.
    """
    from transformer_engine.pytorch._mega_moe_fp8 import _wgrad_operands

    torch.manual_seed(617)
    # Exercise AIU gradient loads for a long reduction and the partial M tile.
    rows = 129 + 1024 if (m, n) == (4096, 8192) else 386
    left = torch.randn(rows, m, device="cuda", dtype=torch.bfloat16)
    right = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    offsets = torch.tensor([0, 0, 129, rows], device="cuda", dtype=torch.int32)
    qa, qb, sa, sb, padded = _wgrad_operands(left, right, offsets)
    expected = []
    unit = torch.ones(1, device="cuda")
    for start, end in zip(padded[:-1].tolist(), padded[1:].tolist()):
        k = end - start
        a = qa.flatten()[start * m : end * m].reshape(m, k)
        b = qb.flatten()[start * n : end * n].reshape(n, k)
        product = torch.zeros((m, n), device="cuda")
        s_b = sb[start // 128 * (n // 128) : end // 128 * (n // 128)].reshape(n // 128, k // 128)
        for block in range(k // 128):
            part = torch._scaled_mm(
                a[:, block * 128 : (block + 1) * 128].contiguous(),
                b[:, block * 128 : (block + 1) * 128].contiguous().T,
                scale_a=unit,
                scale_b=unit,
                out_dtype=torch.float32,
                use_fast_accum=False,
            )
            s_a = sa[start // 128 + block].repeat_interleave(64)
            product.add_(part * s_a[:, None] * s_b[:, block].repeat_interleave(128)[None, :])
        expected.append(product)
    outputs = [torch.full((m, n), 17, device="cuda", dtype=dtype) for _ in expected]
    for add in (False, True):
        previous = [v.clone() for v in outputs]
        tex._mega_moe_fp8_wgrad(qa, qb, sa, sb, padded, outputs, add)
        for actual, ref, old in zip(outputs, expected, previous, strict=True):
            want = (ref + old.float() if add else ref).to(dtype)
            torch.testing.assert_close(
                actual,
                want,
                rtol=0.008 if dtype == torch.bfloat16 else 0.0001,
                atol=0.004,
            )


@pytest.mark.parametrize("dtype, m, n", [
    (torch.bfloat16, 128, 384), (torch.float32, 128, 384),
    (torch.bfloat16, 5120, 2304), (torch.bfloat16, 1024, 768),
    (torch.bfloat16, 4608, 5120), (torch.bfloat16, 6656, 1280),
    (torch.bfloat16, 2048, 3072), (torch.bfloat16, 3072, 1024),
    (torch.bfloat16, 2560, 640),
    (torch.bfloat16, 2048, 4096), (torch.bfloat16, 4096, 1024),
    (torch.bfloat16, 6144, 3584), (torch.bfloat16, 3584, 3072),
    (torch.float32, 6144, 3584), (torch.float32, 3584, 3072),
    (torch.float32, 2560, 640),
])
def test_fp8_weight_gradients_preserve_live_k_and_physical_strides(dtype, m, n):
    """Trim zero K tiles without changing per-expert data/scale strides.

    A partial final 128-row block keeps zero padding. Complete skipped blocks
    may contain NaNs and must not contribute to the result. Include a second
    native expert window and check overwrite/accumulation independently.
    """
    from transformer_engine.pytorch._mega_moe_fp8 import _wgrad_operands

    torch.manual_seed(967)
    lengths = [0, 1, 64, 127, 128, 129, 191, 192, 193, 255, 256, 257] * 3
    stride = 512
    if (m, n) in ((2048, 3072), (3072, 1024), (2048, 4096), (4096, 1024)):
        # Short strips for accumulation, with distinct nonuniform reduction lengths.
        lengths = [129, 512, 191, 192, 193, 256, 257, 384, 128, 0] * 4
    elif (m, n) in ((6144, 3584), (3584, 3072)):
        # FP32 uses vector stores for long reductions with live lengths.
        # The full-K reference keeps the independent pair-store path.
        stride = 2432 if dtype == torch.float32 else (384 if m == 6144 else 896)
        lengths = [0, 1, 129, 191, 192, 257, 320, 321, stride - 1, stride]
    elif (m, n) == (5120, 2304):
        # One, two and many K panels in both 32-expert launch windows.
        lengths = [0, 1, 128, 129, 192, 193, 255, 256, 257, 512] * 4
    elif (m, n) in ((1024, 768), (2560, 640)) and dtype == torch.bfloat16:
        # Exercise each rotation of the three- and four-stage prefetch.
        stride = 1536
        lengths = [0, 128, 129, 256, 257, 384, 512, 640, 768, 896, 1024, 1152, 1536]
    e = len(lengths)
    a = torch.zeros((e * stride, m), device="cuda", dtype=torch.bfloat16)
    b = torch.zeros((e * stride, n), device="cuda", dtype=torch.bfloat16)
    for expert, length in enumerate(lengths):
        a[expert * stride : expert * stride + length].normal_()
        b[expert * stride : expert * stride + length].normal_()
    offsets = torch.arange(e + 1, device="cuda", dtype=torch.int32) * stride
    counts = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    qa, qb, sa, sb, padded = _wgrad_operands(a, b, offsets, padded_rows=True)
    expected = [torch.randn((m, n), device="cuda", dtype=dtype) for _ in lengths]
    actual = [v.clone() for v in expected]
    # First retain an independent full-K result before poisoning skipped panels.
    for add in (True, False, True):
        tex._mega_moe_fp8_wgrad(qa, qb, sa, sb, padded, expected, add)
        tex._mega_moe_fp8_wgrad(qa, qb, sa, sb, padded, actual, add, counts)
        for value, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, want, rtol=0, atol=0)
        if not add:
            overwrite = [value.clone() for value in expected]
    for expert, length in enumerate(lengths):
        blocks = (length + 127) // 128
        start, end = expert * stride, (expert + 1) * stride
        qa.flatten()[start * m : end * m].view(m, stride)[:, blocks * 128 :].fill_(float("nan"))
        qb.flatten()[start * n : end * n].view(n, stride)[:, blocks * 128 :].fill_(float("nan"))
        sa[start // 128 + blocks : end // 128].fill_(float("nan"))
        sb[start // 128 * (n // 128) : end // 128 * (n // 128)].view(n // 128, stride // 128)[:, blocks:].fill_(float("nan"))
    # The second pass compares the same accumulation result without allowing
    # discarded K tiles or their scales to leak NaNs into the gradient.
    tex._mega_moe_fp8_wgrad(qa, qb, sa, sb, padded, actual, False, counts)
    for value, want in zip(actual, overwrite, strict=True):
        torch.testing.assert_close(value, want, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="reduction length"):
        tex._mega_moe_fp8_wgrad(qa, qb, sa, sb, padded, actual, False, counts.long())


@pytest.mark.parametrize(
    "m,n,round_bf16",
    [(m, n, rounded) for m, n in [(2048, 4096), (4096, 1024), (1280, 2560), (2560, 640)]
     for rounded in (False, True)]
    + [(1024, 2048, True), (2048, 512, True), (4096, 8192, False), (8192, 2048, False),
       (4096, 8192, True), (8192, 2048, True)],
)
def test_fp8_short_wgrad(m, n, round_bf16):
    """Compare full and BF16-rounded FP32 stores with the general ragged DW kernel."""
    from transformer_engine.pytorch._mega_moe_fp8 import _wgrad_operands

    torch.manual_seed(734)
    experts = 32 if max(m, n) == 2048 else 64
    lengths = [0, 1, 64, 65, 127, 128, 129, 192, 193, 255, 256, 257, 320, 384, 385, 1290]
    lengths *= experts // len(lengths)
    counts = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    left = torch.randn(sum(lengths), m, device="cuda", dtype=torch.bfloat16)
    right = torch.randn(sum(lengths), n, device="cuda", dtype=torch.bfloat16)
    inputs = _wgrad_operands(left, right, offsets)
    expected = [torch.empty(m, n, device="cuda", dtype=torch.float32) for _ in lengths]
    actual = [torch.full_like(w, float("nan")) for w in expected]
    tex._mega_moe_fp8_wgrad(*inputs, expected, round_bf16=round_bf16)
    tex._mega_moe_fp8_wgrad(*inputs, actual, reduction_rows=counts, round_bf16=round_bf16)
    if not round_bf16:
        assert (actual[15] != actual[15].bfloat16().float()).any()
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_fp8_row_storage():
    """Native temporaries are independent even when the two passes use the same shape."""
    alloc = tex._mega_moe_fp8_row_storage
    ref = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    data, scale = alloc(ref, 384, 768)
    other, other_scale = alloc(ref, 384, 768)
    assert data.shape == (384, 768) and data.dtype == torch.float8_e4m3fn
    assert scale.shape == (6, 384) and scale.dtype == torch.float32
    assert all(x.is_contiguous() and x.device == ref.device for x in (data, scale))
    assert data.data_ptr() != other.data_ptr() and scale.data_ptr() != other_scale.data_ptr()
    assert alloc(ref, 0, 768)[0].numel() == 0
    with pytest.raises(RuntimeError, match="whole FP8 row panels"):
        alloc(ref, 129, 768)


def test_fp8_weight_gradient_panel_rounding_boundary():
    """Keep F32 dequantization before division at a positive FP8 midpoint.

    Reassociating q * row_scale / panel_scale into q * (row_scale /
    panel_scale) changes 1.875 to 2.0 for these finite inputs. Removing the
    maximum rows from the other operand exposes the resulting coherent DW bias.
    """
    from transformer_engine.pytorch._mega_moe_fp8 import _wgrad_operands

    rows, width = 4096, 128
    left = torch.full((rows, width), 6, device="cuda", dtype=torch.float8_e4m3fn)
    left[::128] = 448
    row_scale = torch.full((1, rows), 0.00010726862819865346, device="cuda")
    row_scale[:, ::128] = 0.00033218669705092907
    right = torch.ones_like(left)
    right[::128] = 0
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    a, b, sa, sb, padded = _wgrad_operands(
        left, right, offsets, padded_rows=True,
        row_scales=(row_scale, torch.ones_like(row_scale)),
    )
    panel = a.view(width, rows)
    torch.testing.assert_close(panel[:, 1::128].float(),
                               torch.full_like(panel[:, 1::128].float(), 1.875),
                               rtol=0, atol=0)
    output = torch.empty((width, width), device="cuda", dtype=torch.bfloat16)
    tex._mega_moe_fp8_wgrad(a, b, sa, sb, padded, [output], False)
    expected = torch.full_like(output, 32 * 127 * 1.875 * 0.00033218669705092907)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_fp8_weight_gradients_replay_mutable_csr():
    from transformer_engine.pytorch._mega_moe_fp8 import wgrad

    left = torch.randn(386, 512, device="cuda", dtype=torch.bfloat16)
    right = torch.randn(386, 256, device="cuda", dtype=torch.bfloat16)
    offsets = torch.tensor([0, 0, 129, 386], device="cuda", dtype=torch.int32)
    outputs = [torch.empty((512, 256), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    wgrad(left, right, offsets, outputs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wgrad(left, right, offsets, outputs)
    offsets.copy_(torch.tensor([0, 128, 128, 386], device="cuda", dtype=torch.int32))
    graph.replay()
    expected = [torch.empty_like(v) for v in outputs]
    wgrad(left, right, offsets, expected)
    for actual, ref in zip(outputs, expected, strict=True):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)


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


@pytest.mark.parametrize("experts,n,k", [(3, 2560, 640), (65, 512, 512), (16, 1536, 2048)])
@pytest.mark.parametrize("transpose", [False, True])
def test_fp8_batched_weight_layout(experts, n, k, transpose):
    """Match separate expert bytes and padded scales across the 64-pointer launch limit."""
    from transformer_engine.pytorch._mega_moe_fp8 import _weights

    inputs = torch.randn(experts, n, k, device="cuda", dtype=torch.bfloat16).unbind()
    expected = _weights(inputs, cache_transposes=transpose)
    batched = _weights(inputs, cache_transposes=transpose, aligned=True)
    for part, reference in zip(batched, expected, strict=True):
        if reference[0] is None:
            assert part[0] is None
            continue
        assert len(part) == 1 and part[0].size(0) == experts
        for got, want in zip(part[0].unbind(), reference, strict=True):
            assert got.data_ptr() % 256 == 0
            torch.testing.assert_close(got.view(torch.uint8), want.view(torch.uint8), rtol=0, atol=0)


@pytest.mark.parametrize("n,k", [
    (1280, 2560), (2560, 640), (2048, 4096), (4096, 1024),
    (4096, 8192), (8192, 2048), (6144, 3584), (3584, 3072),
    (640, 2560),
])
def test_fp8_weight_refresh_preserves_expert_scales_and_transposes(n, k):
    """Cover all model weights, independent panel scales, tails and transposes."""
    import triton
    from transformer_engine.pytorch._mega_moe_fp8 import _quantize_weights, _weights

    torch.manual_seed(8081)
    weights, expected = [], []
    for expert in range(3):
        exponents = (torch.arange(n // 128, device="cuda")[:, None]
                     + torch.arange(k // 128, device="cuda")[None, :] + expert) % 11 - 5
        scales = torch.exp2(exponents.float())
        blocks = torch.randn(n // 128, k // 128, 128, 128, device="cuda") * scales[:, :, None, None]
        # Power-of-two scales keep the independent reference exact even at FP8 ties.
        blocks[:, :, 0, 0] = 448 * scales
        blocks[:, :, 1, 1] = -448 * scales
        if expert == 2:
            blocks[0, 0].zero_()
            scales[0, 0] = 1e-4 / 448
        weight = blocks.permute(0, 2, 1, 3).reshape(n, k).bfloat16()
        expanded = scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
        quantized = (weight.float() / expanded).to(torch.float8_e4m3fn)
        weights.append(weight)
        expected.append((quantized, scales))
    q, s, qt, st = _weights(weights)
    for separate in (False, True):
        if separate:
            # Exercise independent expert pointers without allocating a >1 GiB
            # matrix. The fixed alternate tile also covers K=640 panel tails.
            for output in (*q, *qt):
                output.view(torch.uint8).fill_(255)
            for scale in (*s, *st):
                scale.fill_(float("nan"))
            _quantize_weights[(n // 128, triton.cdiv(k, 256), len(weights))](
                tuple(weights), q, qt, s, st, n, k, BN=128, BK=256, num_warps=16
            )
        for index, (quantized, scales) in enumerate(expected):
            assert all(family[index].data_ptr() % 256 == 0 for family in (q, s, qt, st))
            torch.testing.assert_close(q[index].view(torch.uint8), quantized.view(torch.uint8), atol=0, rtol=0)
            torch.testing.assert_close(qt[index].view(torch.uint8), quantized.T.contiguous().view(torch.uint8), atol=0, rtol=0)
            torch.testing.assert_close(s[index], scales, atol=0, rtol=2e-7)
            torch.testing.assert_close(st[index], scales.T.contiguous(), atol=0, rtol=2e-7)


def _fp8_activation_reference(z, situ):
    gate, up = z.chunk(2, -1)
    if situ:
        return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(up / 25.0))
    return F.silu(gate) * up


@pytest.mark.parametrize("rows", [512, 8192])
@pytest.mark.parametrize("magnitude", [1.0, 12.0])
@pytest.mark.parametrize("width", [640, 1024, 1536, 2048, 3072, 4096, 8192])
@pytest.mark.parametrize("situ", [False, True])
def test_fp8_native_activation_preserves_weighted_quantization_and_empty_experts(rows, magnitude, width, situ):
    torch.manual_seed(1118)
    z = (torch.randn(rows, 2 * width, device="cuda") * magnitude).bfloat16()
    z[-128:] = 0
    prob = torch.rand(rows, device="cuda")
    prob[::17] = 0
    offsets = torch.tensor([0, 256, 256, rows], device="cuda", dtype=torch.int32)
    experts = torch.full((rows // 256,), 2, device="cuda", dtype=torch.int32)
    experts[0] = 0
    q = torch.empty((rows, width), device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.empty((width // 128, rows), device="cuda")
    # The native interface accepts contiguous views with four-byte alignment.
    offset = 4 if rows == 512 else 0
    columns = torch.empty(q.numel() + offset, dtype=q.dtype, device=q.device)[offset:].view_as(q)
    column_scale = torch.empty(rows // 128 * (width // 128), device="cuda")
    tex._mega_moe_fp8_activation(z, prob, q, scale, columns, column_scale, offsets, experts, situ)
    weighted = (_fp8_activation_reference(z.float(), situ) * prob[:, None]).bfloat16().float()
    values = weighted.reshape(rows, width // 128, 128)
    expected_scale = values.abs().amax(-1).clamp_min(1.e-4) / 448.0
    expected_q = (values / expected_scale[:, :, None]).reshape(rows, width).to(q.dtype)
    _assert_gradient(q, expected_q, 0.004)
    _assert_gradient(scale, expected_scale.T.contiguous(), 0.004)
    expected_columns, expected_column_scales = [], []
    for begin, end in [(0, 256), (256, rows)]:
        value = weighted[begin:end].reshape(-1, 128, width // 128, 128)
        sf = value.abs().amax((1, 3)).clamp_min(1.e-4) / 448.0
        quantized = (value / sf[:, None, :, None]).reshape(end - begin, width).to(q.dtype)
        expected_columns.append(quantized.T.contiguous().flatten())
        expected_column_scales.append(sf.T.contiguous().flatten())
    _assert_gradient(columns.flatten(), torch.cat(expected_columns), 0.004)
    _assert_gradient(column_scale, torch.cat(expected_column_scales), 0.004)
    assert not q[-128:].float().count_nonzero()
    with pytest.raises(RuntimeError, match="activation"):
        tex._mega_moe_fp8_activation(z, prob.bfloat16(), q, scale, columns, column_scale, offsets, experts, situ)


@pytest.mark.parametrize("rows,width", [(0, 512), (17, 640), (257, 1024), (257, 2048), (257, 3072), (257, 8192)])
@pytest.mark.parametrize("magnitude", [1.0, 12.0])
@pytest.mark.parametrize("situ", [False, True])
def test_fp8_native_activation_backward_matches_autograd_and_quantization(rows, width, magnitude, situ):
    import triton
    from transformer_engine.pytorch._mega_moe_fp8 import _activation_grad

    torch.manual_seed(1244)
    z = (torch.randn(rows, 2 * width, device="cuda") * magnitude).bfloat16()
    dh = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    prob = torch.rand(rows, device="cuda")
    prob[::17] = 0
    q = torch.empty_like(z, dtype=torch.float8_e4m3fn)
    scale = torch.empty((2 * width // 128, rows), device="cuda")
    dp = torch.empty_like(prob)
    tex._mega_moe_fp8_activation_backward(z, dh, prob, q, scale, dp, situ)
    if not rows:
        assert q.numel() == scale.numel() == dp.numel() == 0
        return
    zz, pp = z.float().requires_grad_(), prob.clone().requires_grad_()
    value = _fp8_activation_reference(zz, situ)
    dz, expected_dp = torch.autograd.grad((value * pp[:, None] * dh.float()).sum(), (zz, pp))
    expected = dz.bfloat16().float()
    expected_scale = expected.reshape(rows, 2 * width // 128, 128).abs().amax(-1).clamp_min(1.e-4) / 448.
    decoded = (q.float().reshape(rows, 2 * width // 128, 128) * scale.T[:, :, None]).reshape_as(expected)
    _assert_gradient(decoded, expected, 0.06)
    _assert_gradient(scale, expected_scale.T.contiguous(), 2.e-4)
    _assert_gradient(dp, expected_dp, 2.e-5)
    assert not q.float()[::17].count_nonzero()
    prior_q, prior_scale, prior_dp = torch.empty_like(q), torch.empty_like(scale), torch.empty_like(dp)
    rb = 2 if width <= 2048 else 1
    _activation_grad[(triton.cdiv(rows, rb),)](
        dh, z, prob, prior_q, prior_scale, prior_dp, width, rows,
        triton.next_power_of_2(width), rb, SITU=situ, num_warps=8,
    )
    prior = (prior_q.float().reshape(rows, 2 * width // 128, 128)
             * prior_scale.T[:, :, None]).reshape_as(expected)
    _assert_gradient(decoded, prior, 0.005)
    first = (q.view(torch.uint8).clone(), scale.clone(), dp.clone())
    tex._mega_moe_fp8_activation_backward(z, dh, prob, q, scale, dp, situ)
    for actual, reference in zip((q.view(torch.uint8), scale, dp), first, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="activation gradient"):
        tex._mega_moe_fp8_activation_backward(z, dh, prob.bfloat16(), q, scale, dp, situ)


def test_prepared_fp8_weights_accept_exact_autograd_aliases_and_reject_stale_views():
    w1 = torch.nn.Parameter(torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16))
    w2 = torch.nn.Parameter(torch.randn(512, 512, device="cuda", dtype=torch.bfloat16))
    prepared = te.quantize_mega_moe_weights([w1], [w2])
    aliases = (w1.view_as(w1), w2.view_as(w2))
    assert prepared.matches([aliases[0]], [aliases[1]])
    assert not prepared.matches([torch._neg_view(w1)], [w2])
    assert not prepared.matches([w1], [torch._neg_view(w2)])
    assert not prepared.matches([w1.detach()], [w2])
    assert not prepared.matches([w1.clone()], [w2])
    assert not prepared.matches([w1], [w2.T])
    original = w1.detach().clone()
    with torch.no_grad():
        w1.add_(0.25)
    assert not prepared.matches([aliases[0]], [aliases[1]])
    with torch.no_grad():
        w1.copy_(original)
    # Restoring the payload cannot make an older version valid again.
    assert not prepared.matches([aliases[0]], [aliases[1]])
    refreshed = te.quantize_mega_moe_weights([w1], [w2])
    assert refreshed.matches([aliases[0]], [aliases[1]])


def test_fp8_packed_weight_projections_match_both_cached_directions():
    """The single storage must reproduce the same logical products in both directions."""
    torch.manual_seed(374)
    rows, cap, topk = 256, 32, 8
    weight = torch.randn((512, 1024), device="cuda", dtype=torch.bfloat16)
    route = torch.arange(rows, device="cuda", dtype=torch.int64)
    expert = torch.zeros(rows // 128, device="cuda", dtype=torch.int32)
    q, sf, qt, st = tex._mega_moe_fp8_weight_layouts([weight], True)
    fc1 = tex._mega_moe_fp8_weight_layouts([weight], False, 1)
    fc2 = tex._mega_moe_fp8_weight_layouts([weight.T.contiguous()], False, 2)
    with pytest.raises(RuntimeError, match="single FP8"):
        tex._mega_moe_fp8_weight_layouts([weight], True, 1)
    for scatter, n, k, reference, scale in (
        (False, 512, 1024, q, sf), (True, 1024, 512, qt, st)
    ):
        a = torch.randn(rows, k, device="cuda").to(q[0].dtype)
        sa = torch.rand(k // 128, rows, device="cuda")
        peer = torch.empty(((1 + topk) * cap, n), device="cuda", dtype=torch.bfloat16)

        def project(w, sw, packed):
            peer.fill_(float("nan"))
            y = tex._mega_moe_fp8_train_linear(
                a, sa, w, sw, route, expert, [peer] * 8, 0, cap, scatter=scatter,
                topk=topk, packed=packed,
            )
            return peer[cap:].clone() if scatter else y

        expected = project(reference, scale, False)
        for family, sw in ((fc1, fc1[3 if scatter else 1]), (fc2, fc2[1 if scatter else 3])):
            assert not family[2]
            actual = project([family[0][0].view(n, k)], sw, True)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("offset", [0, 1])
def test_fp8_weight_layout_resolves_negative_views(offset):
    """Check raw FP8 bytes and scales on the native and unaligned Triton paths."""
    from transformer_engine.pytorch._mega_moe_fp8 import _weights

    base = torch.randn(512 * 512 + offset, device="cuda", dtype=torch.bfloat16)
    weight = base[offset:].view(512, 512)
    actual = _weights([torch._neg_view(weight)])
    expected = _weights([-weight])
    for values, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            values[0].view(torch.uint8), reference[0].view(torch.uint8), atol=0, rtol=0
        )


def test_fp8_weight_layout_matches_triton_for_independent_experts():
    """Exercise non-power-of-two scales, zero panels and the unaligned fallback."""
    from transformer_engine.pytorch._mega_moe_fp8 import _weights

    torch.manual_seed(2017)
    n, k = 512, 640
    weights = [torch.randn(n, k, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    weights[1][:128, :128] = 0
    unaligned = []
    for weight in weights:
        view = weight.new_empty(n * k + 1)[1:].view_as(weight)
        view.copy_(weight)
        unaligned.append(view)
    expected = _weights(unaligned)
    for cache in (True, False):
        actual = _weights(weights, cache_transposes=cache)
        for i, (family, reference) in enumerate(zip(actual, expected, strict=True)):
            if i == 2 and not cache:
                assert family == (None,) * len(weights)
                continue
            for value, target in zip(family, reference, strict=True):
                torch.testing.assert_close(value.view(torch.uint8), target.view(torch.uint8),
                                           atol=0, rtol=0)
    # Exercise both sides of the 64-expert native launch boundary.
    many = _weights([weights[j % 3] for j in range(112)])
    for family, reference in zip(many, expected, strict=True):
        assert len(family) == 112
        for j in (0, 63, 64, 111):
            torch.testing.assert_close(family[j].view(torch.uint8),
                                       reference[j % 3].view(torch.uint8), atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="aligned"):
        tex._mega_moe_fp8_weight_layouts(unaligned, True)
    with pytest.raises(RuntimeError, match="128x128"):
        tex._mega_moe_fp8_weight_layouts([weights[0][:-1]], True)


@pytest.mark.parametrize("h,i", [(512, 512), (2560, 640), (3072, 1024)])
def test_prepared_fp8_weights_defer_only_transposed_bytes(h, i):
    from transformer_engine.pytorch._mega_moe_fp8 import _transposed_weights

    w1 = [torch.randn((2 * i, h), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    w2 = [torch.randn((h, i), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    cached = te.quantize_mega_moe_weights(w1, w2)
    deferred = te.quantize_mega_moe_weights(w1, w2, cache_transposes=False)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        families = deferred.operands()
        transposes = [_transposed_weights(family[0]) for family in families]
    torch.cuda.current_stream().wait_stream(stream)
    for original, family, transposed in zip(cached.operands(), families, transposes, strict=True):
        assert family[2] == (None, None)
        for part in (0, 1, 3):
            for got, want in zip(family[part], original[part], strict=True):
                torch.testing.assert_close(got.view(torch.uint8), want.view(torch.uint8), rtol=0, atol=0)
        for got, want in zip(transposed, original[2], strict=True):
            assert got.is_contiguous() and got.data_ptr() % 256 == 0
            torch.testing.assert_close(got.view(torch.uint8), want.view(torch.uint8), rtol=0, atol=0)
    def resident(handle):
        return sum(t.nbytes for family in handle.operands() for part in family for t in part if t is not None)
    assert resident(cached) - resident(deferred) == sum(w.numel() for w in (*w1, *w2))
    assert deferred.matches(w1, w2)
    with pytest.raises(ValueError, match="cache_transposes"):
        te.quantize_mega_moe_weights(w1, w2, cache_transposes="false")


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

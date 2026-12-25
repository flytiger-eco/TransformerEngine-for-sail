# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""EP8 forward and saved-activation backward regressions for public MegaMoE on eight ranks.

Includes empty/ragged source ranks, skipped/duplicate/zero-weight slots, empty
expert owners, and workspace growth/reuse across independently scheduled streams.
This is correctness-only and performs no timing or profiling.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from weakref import ref
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/gemm"))
from benchmark_mega_moe_deepep import error, make_weights, reference


def make_case(
    tokens, rank, seed, device, special=False, empty_owners=False, total_experts=16, topk=8
):
    gen = torch.Generator(device=device).manual_seed(seed + rank)
    x = torch.randn(tokens, 512, device=device, generator=gen).bfloat16()
    order = torch.rand(tokens, total_experts, device=device, generator=gen).argsort(1)
    ids = order[:, :topk].int()
    probs = torch.randn(tokens, topk, device=device, generator=gen).softmax(1)
    if empty_owners:
        # Use only the first topk global experts so some owner ranks stay empty.
        ids = torch.rand(tokens, topk, device=device, generator=gen).argsort(1).int()
    if special:
        ids[::11, 1] = ids[::11, 0]
        ids[::13, 3] = -1
        # An expert is valid even if its route probability is zero.
        probs[::7, 4] = 0
    return x, ids, probs


def independent_reference(case, weights1, weights2, duplicates=False):
    x, ids, probs = case
    if not duplicates:
        return reference(x, ids, probs, weights1, weights2)
    # The upstream helper uses advanced-index +=, which assumes no repeated
    # source row within one expert. Evaluate each slot separately so duplicate
    # expert slots remain independent; then accumulate once in FP32.
    result = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(ids.size(1)):
        result += reference(
            x, ids[:, slot : slot + 1], probs[:, slot : slot + 1], weights1, weights2
        ).float()
    return result.bfloat16()


def check_collectively(label, actual, expected, device):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        values = [float("inf"), float("inf"), 1.0]
    elif not actual.numel():
        values = [0.0, 0.0, 0.0]
    else:
        metrics = error(actual, expected)
        values = [
            metrics["relative_l2"],
            metrics["max_abs"],
            float(not torch.isfinite(actual).all().item()),
        ]
    worst = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    rel, maximum, nonfinite = worst.tolist()
    passed = rel < 0.012 and maximum < 0.15 and nonfinite == 0
    record = {
        "case": label,
        "relative_l2_max_rank": rel,
        "max_abs_max_rank": maximum,
        "passed": passed,
    }
    if dist.get_rank() == 0:
        print(json.dumps(record), flush=True)
    # All ranks execute the same reduction and reach this assertion together.
    assert passed, record
    return record


@torch.no_grad()
def training_reference(x, ids, probs, dy, all1, all2):
    # Compute each route on its source, independently of MegaMoE's owner layout.
    out = torch.zeros_like(x, dtype=torch.float32)
    dx = torch.zeros_like(out)
    dp = torch.zeros_like(probs)
    dw1 = torch.empty((len(all1), *all1[0].shape), dtype=torch.float32, device=x.device)
    dw2 = torch.empty((len(all2), *all2[0].shape), dtype=torch.float32, device=x.device)
    for expert, (w1, w2) in enumerate(zip(all1, all2)):
        row, slot = (ids == expert).nonzero(as_tuple=True)
        inp, grad = x[row], dy[row]
        gate, up = (inp @ w1.T).float().chunk(2, dim=1)
        sigmoid = torch.sigmoid(gate)
        raw = gate * sigmoid * up
        prob = probs[row, slot, None]
        y = (raw * prob).to(x.dtype)
        out.index_add_(0, row, (y @ w2.T).float())
        dh = (grad @ w2).float()
        dp[row, slot] = (dh * raw).sum(dim=1)
        scaled = dh * prob
        dz = torch.cat(
            (scaled * up * sigmoid * (1 + gate * (1 - sigmoid)), scaled * (gate * sigmoid)), dim=1
        ).to(x.dtype)
        dx.index_add_(0, row, (dz @ w1).float())
        dw1[expert] = dz.float().T @ inp.float()
        dw2[expert] = grad.float().T @ y.float()
    dist.all_reduce(dw1)
    dist.all_reduce(dw2)
    local = len(all1) // dist.get_world_size()
    owner = slice(local * dist.get_rank(), local * (dist.get_rank() + 1))
    return (out.to(x.dtype), dx.to(x.dtype), dp, *dw1[owner].to(x.dtype), *dw2[owner].to(x.dtype))


@torch.enable_grad()
def check_admission(rank, device):
    from torch._subclasses.fake_tensor import FakeTensorMode
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch import _mega_moe_peer as peer
    from transformer_engine.pytorch._mega_moe_train_route import prepare

    group = dist.group.WORLD

    def fail_allocation():
        injected = torch.OutOfMemoryError("injected") if rank == 1 else None
        return patch.object(peer.symm, "empty", wraps=peer.symm.empty, side_effect=injected)

    # The link encoding is part of the cross-rank route payload.
    with patch.dict(os.environ, NVTE_MOE_K3_FANOUT=str(rank % 2)):
        inputs = torch.empty((2048, 3584), dtype=torch.bfloat16, device=device)
        routes = torch.zeros((2048, 16), dtype=torch.int32, device=device)
        # Fail one rank's first header allocation. All ranks must retry on the same page.
        args = (inputs, routes, routes.float(), 112, 3072, True, group)
        with fail_allocation(), pytest.raises(torch.OutOfMemoryError):
            prepare(*args)
        for situ in (False, True):
            with pytest.raises(ValueError, match="NVTE_MOE_K3_FANOUT"):
                prepare(*args, activation=(situ, 4.0, 25.0))
    x, ids, probs = make_case(8, rank, 71, device)
    w1, w2 = make_weights(512, 256, 2, device, 73)
    # Compact histograms and full fallback reports must agree on the status offsets.
    with pytest.raises(ValueError, match="expert count must match"):
        prepare(x, ids, probs, 32 if rank else 48, 256, True, group)
    assert prepare(x, ids, probs, 32, 256, rank != 0, group) is None
    # Only rank zero supplies tokens. All owners must agree even for a single token.
    state = peer._workspace(group)
    with state.lock, torch.no_grad():
        for hidden, width, experts, topk in (
            (3072, 1536, 24, 8),
            (5120, 2304, 48, 6),
            (3584, 3072, 112, 16),
            (3072, 1024, 32, 8),
            (4096, 1024, 64, 10),
            (8192, 2048, 64, 10),
            (2560, 640, 64, 10),
        ):
            source = torch.zeros(512, hidden, dtype=x.dtype, device=device)
            routes = torch.arange(512 * topk, device=device, dtype=torch.int32).view(512, topk)
            routes %= group.size() * experts
            scores = torch.ones_like(routes, dtype=torch.float32)
            for cap in (0, 1, 127, 511):
                n = cap if rank == 0 else 0
                result = prepare(source[:n], routes[:n], scores[:n], experts, width, True, group)
                if not cap:
                    assert result is None
                else:
                    assert result[0].cap == cap
                    state.done.record()
    # Invalid later experts must still raise even if the first one would fall back.
    with pytest.raises(ValueError, match="weights must have shapes"):
        te.bf16_mega_moe(x, ids, probs, [w1[0].T, w1[1][:-1]], w2, ep_group=group)
    with pytest.raises(ValueError, match="same dtype and device"):
        te.bf16_mega_moe(x, ids, probs, w1, [w2[0], w2[1].float()], ep_group=group)
    fp16 = rank == 0
    dtype = torch.float16 if fp16 else torch.bfloat16
    fn = te.fp16_mega_moe if fp16 else te.bf16_mega_moe
    with pytest.raises(ValueError, match="dtype must match"):
        fn(
            x.to(dtype),
            ids,
            probs,
            [w.to(dtype) for w in w1],
            [w.to(dtype) for w in w2],
            ep_group=group,
        )
    with torch.set_grad_enabled(rank != 0), pytest.raises(ValueError, match="grad mode"):
        te.bf16_mega_moe(x, ids, probs, w1, w2, ep_group=group)
    for grad in (False, True):
        with torch.set_grad_enabled(grad), pytest.raises(ValueError, match="training mode"):
            te.bf16_mega_moe(x, ids, probs, w1, w2, ep_group=group, training=rank != 0)
        with torch.set_grad_enabled(grad), pytest.raises(ValueError, match="activation must match"):
            te.bf16_mega_moe(
                x, ids, probs, w1, w2, ep_group=group, activation="situglu" if rank else "swiglu"
            )
    with pytest.raises(NotImplementedError, match="EP8 training"):
        te.bf16_mega_moe(x, ids[:, :4], probs[:, :4], w1, w2, ep_group=group, activation="situglu")
    with FakeTensorMode() as mode:
        out = te.bf16_mega_moe(
            mode.from_tensor(x),
            mode.from_tensor(ids),
            mode.from_tensor(probs),
            [mode.from_tensor(w) for w in w1],
            [mode.from_tensor(w) for w in w2],
            ep_group=group,
        )
        assert out.shape == x.shape and out.fake_mode is mode

    subgroup = dist.new_group()
    with patch.dict(os.environ, NVTE_MOE_EP8_FUSED="0" if rank == 0 else "1"):
        assert peer._peer_supported(subgroup, device)
        state = peer._workspace(subgroup)
        assert not state.fused_supported and not state.training_supported
        with pytest.raises(ValueError, match="clamp must match"):
            te.bf16_mega_moe(
                x, ids, probs, w1, w2, ep_group=subgroup, clamp_value=10.0 if rank else None
            )
        for size in (8, 16):
            with fail_allocation(), pytest.raises(torch.OutOfMemoryError):
                state.buffers(subgroup, (size, 512), x)
            state.buffers(subgroup, (size, 512), x)
            state.done.record()
    dist.destroy_process_group(subgroup)


@torch.enable_grad()
def check_training_order(rank, device):
    import transformer_engine.pytorch as te
    from torch.utils.checkpoint import checkpoint
    from transformer_engine.pytorch._mega_moe_train import _combine_output

    # At 1.0 a half-ULP addition rounds to even. An FP32 combine would leave 2**-8.
    values = torch.tensor([1, 2**-8, -1, 0, 0, 0], device=device, dtype=torch.bfloat16)
    slots = values.view(1, 6, 1).expand(3, 6, 256).contiguous()
    assert not _combine_output(slots).count_nonzero().item()

    x, ids, p = make_case(2048, rank, 87055, device)
    w1, w2 = make_weights(512, 256, 2, device, 87056 + rank)
    x.requires_grad_()
    p.requires_grad_()
    dy = torch.randn_like(x)
    y = te.bf16_mega_moe(x, ids, p, w1, w2, ep_group=dist.group.WORLD)
    dx, dp = torch.autograd.grad(y, (x, p), dy)

    def run(inputs, scores):
        return te.bf16_mega_moe(
            inputs, ids.flip(1), scores.flip(1), w1, w2, ep_group=dist.group.WORLD, training=True
        )

    # Unique expert IDs make reversing all slots an exact permutation of the same routes.
    actual = checkpoint(run, x, p, use_reentrant=True)
    actual.backward(dy)
    for got, expected in ((actual, y), (x.grad, dx), (p.grad, dp)):
        torch.testing.assert_close(got, expected, atol=0, rtol=0)


@torch.enable_grad()
def check_training(rank, device, local_experts=2, topk=8, tokens_per_rank=2048):
    import transformer_engine.pytorch as te

    group = dist.group.WORLD
    total = local_experts * dist.get_world_size()
    all1, all2 = make_weights(512, 256, total, device, 87001)
    owner = slice(rank * local_experts, (rank + 1) * local_experts)
    w1 = [w.requires_grad_() for w in all1[owner]]
    w2 = [w.requires_grad_() for w in all2[owner]]
    cases = []
    ragged_tokens = 0 if rank == 0 else tokens_per_rank + 3 + rank
    for step, tokens in enumerate((tokens_per_rank, ragged_tokens)):
        x, ids, p = make_case(
            tokens,
            rank,
            87035 + step,
            device,
            special=True,
            empty_owners=bool(step),
            total_experts=total,
            topk=topk,
        )
        # At top-6 this token spans two 256-slot router blocks. Its last
        # two slots repeat experts from the first block on the same owner.
        if topk == 6 and tokens > 256 // topk:
            destination = 0 if step else (rank + 1) % dist.get_world_size()
            experts = torch.tensor([5, 0, 4, 1, 0, 5], dtype=ids.dtype, device=device)
            ids[256 // topk] = destination * local_experts + experts % local_experts
        x.requires_grad_()
        p.requires_grad_()
        dy = torch.randn((x.size(1), tokens), device=device, dtype=x.dtype).T
        expected = training_reference(x, ids, p, dy, all1, all2)
        cases.append((x, ids, p, dy, expected))

    # Both streams depend only on input preparation. The second admission must
    # wait for peer work from the first forward before submitting its collective.
    current = torch.cuda.current_stream(device)
    streams = [torch.cuda.Stream(device=device) for _ in cases]
    outputs = []
    for stream, (x, ids, p, _, _) in zip(streams, cases):
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            out = te.bf16_mega_moe(x, ids, p, w1, w2, ep_group=group)
        assert "TrainBackward" in type(out.grad_fn).__name__
        outputs.append(out)
    for stream in streams:
        current.wait_stream(stream)
    for (x, _, p, dy, expected), out in zip(reversed(cases), reversed(outputs)):
        actual = torch.autograd.grad(out, (x, p, *w1, *w2), dy)
        drift = torch.stack(
            [
                (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-10)
                for a, b in zip((out, *actual), expected)
            ]
        )
        dist.all_reduce(drift, op=dist.ReduceOp.MAX)
        if not rank:
            print("EP8 training relative L2", drift.tolist(), flush=True)
        assert drift.max().item() < 0.01, drift
    if not rank:
        print("EP8 saved-activation gradient checks passed", flush=True)


@torch.enable_grad()
def check_saved_route_hooks(rank, device, width):
    """Offload row bounds and restore optional fanout links with a noncontiguous layout."""
    import transformer_engine.pytorch as te

    class SavedRows:
        def __init__(self, tensor, strided=False):
            self.cpu = tensor.detach().cpu()
            self.strided = strided

    local_experts = 2
    packed, restored, link_strides = [], [], []

    def pack(tensor):
        if tensor.dtype == torch.int32 and tensor.shape == (local_experts,):
            saved = SavedRows(tensor)
            packed.append(ref(saved))
            return saved
        if tensor.dtype == torch.int32 and tensor.shape == (owner_rows,):
            return SavedRows(tensor, strided=True)
        return tensor.detach()

    def unpack(value):
        if isinstance(value, SavedRows):
            tensor = value.cpu.to(device)
            if value.strided:
                links = torch.stack((tensor, tensor), dim=1)[:, 0]
                link_strides.append(links.stride(0))
                return links
            restored.append(True)
            return tensor
        if width == 768 and value.is_floating_point():
            # Restore both a non-contiguous stride and the lazy negative bit.
            return torch._neg_view(torch.stack((-value, -value), dim=-1)[..., 0])
        return value

    x, ids, probs = make_case(2048, rank, 87074, device, special=True)
    total_experts = local_experts * dist.get_world_size()
    all1, all2 = make_weights(512, width, total_experts, device, 87075)
    owner = slice(rank * local_experts, (rank + 1) * local_experts)
    counts = torch.stack([(ids == expert).sum() for expert in range(total_experts)])
    dist.all_reduce(counts)
    owner_rows = int((((counts[owner] + 255) // 256) * 256).sum().item())
    assert owner_rows > local_experts + 1
    w1, w2 = all1[owner], all2[owner]
    inputs = (x, probs, *w1, *w2)
    for t in inputs:
        t.requires_grad_()
    dy = torch.randn_like(x)
    expected = training_reference(x, ids, probs, dy, all1, all2)
    current = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(current)
    with torch.cuda.stream(side), torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        if width == 768:
            w1 = [torch._neg_view(-w) for w in w1]
            w2 = [torch._neg_view(-w) for w in w2]
        out = te.bf16_mega_moe(x, ids, probs, w1, w2, ep_group=dist.group.WORLD)
    current.wait_stream(side)
    assert "TrainBackward" in type(out.grad_fn).__name__
    assert len(packed) == 1 and packed[0]() is not None
    assert not any(torch.is_tensor(value) for value in vars(out.grad_fn.plan).values())

    actual = (out.detach(), *torch.autograd.grad(out, inputs, dy))
    current.wait_stream(side)
    assert restored == [True] and packed[0]() is None
    assert link_strides == ([2] if width <= 512 else [])
    assert len(actual) == len(expected)
    errors = torch.stack(
        [
            (v.float() - w.float()).norm() / w.float().norm().clamp_min(1e-10)
            for v, w in zip(actual, expected)
        ]
    )
    dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    assert errors.max().item() < 0.01, errors
    if rank == 0:
        print(
            f"EP8 saved route hooks and cross-stream backward passed at width {width}", flush=True
        )


@torch.enable_grad()
def check_training_tile_tails(rank, device):
    """Exercise the tuned widths with uneven owner tile counts and skipped source slots."""
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch import _mega_moe_peer

    group = dist.group.WORLD
    gen = torch.Generator(device=device).manual_seed(87063 + rank)
    h, i = 3584, 3072
    tokens = 0 if rank == 2 else 2048 + rank
    x = torch.randn((tokens, h), device=device, generator=gen, dtype=torch.bfloat16)
    ids = torch.randint(14, (tokens, 8), device=device, generator=gen, dtype=torch.int32)
    ids[::3, 1:] = -1
    probs = torch.rand((tokens, 8), device=device, generator=gen)
    probs[::5, 0] = 0
    w1 = [
        (torch.randn(2 * i, h, device=device, generator=gen) / h**0.5).bfloat16() for _ in range(2)
    ]
    w2 = [(torch.randn(h, i, device=device, generator=gen) / i**0.5).bfloat16() for _ in range(2)]
    params = (x, probs, *w1, *w2)
    for param in params:
        param.requires_grad_()
    dy = torch.randn(x.shape, device=device, generator=gen, dtype=x.dtype)
    with patch.object(_mega_moe_peer, "_peer_supported", return_value=False):
        reference = te.bf16_mega_moe(x, ids, probs, w1, w2, ep_group=group)
        expected = (reference.detach(), *torch.autograd.grad(reference, params, dy))
    output = te.bf16_mega_moe(x, ids, probs, w1, w2, ep_group=group)
    assert "TrainBackward" in type(output.grad_fn).__name__
    result = (output.detach(), *torch.autograd.grad(output, params, dy))
    drift = torch.stack(
        [
            (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-10)
            for a, b in zip(result, expected)
        ]
    )
    dist.all_reduce(drift, op=dist.ReduceOp.MAX)
    assert drift.max().item() < 0.012, drift
    if rank == 0:
        print("EP8 tuned-width tile tails relative L2", drift.tolist(), flush=True)


@torch.enable_grad()
def check_clamped_swiglu(rank, device):
    """Check clamp semantics on unsupported and fused training routes."""
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch import _mega_moe_train as train
    from torch.utils.checkpoint import checkpoint

    group = dist.group.WORLD
    w1 = torch.zeros((512, 512), device=device, dtype=torch.bfloat16)
    w2 = torch.zeros((512, 256), device=device, dtype=torch.bfloat16)
    w1[0, 0], w1[256, 0], w2[0, 0] = 2, 1, 1
    w1.requires_grad_()
    w2.requires_grad_()
    # Top-4 forces fallback at the same length as the short fused top-6 case.
    for tokens, topk in ((127, 4), (127, 6), (1024, 6)):
        x = torch.ones((tokens, 512), dtype=w1.dtype, device=device, requires_grad=True)
        ids = ((torch.arange(topk, device=device) + rank + 1) % 8).int().expand(tokens, -1)
        probs = torch.zeros((tokens, topk), device=device)
        probs[:, 0] = 1
        probs.requires_grad_()

        def run(x, p, a, b, limit=1.006):
            return te.bf16_mega_moe(x, ids, p, [a], [b], ep_group=group, clamp_value=limit)

        args = (x, probs, w1, w2)
        for enabled in (True, False):
            with torch.set_grad_enabled(enabled):
                for other in (None, 2.0):
                    with pytest.raises(ValueError, match="clamp must match"):
                        run(*args, limit=1.0 if rank else other)
        fc1 = train.tex._mega_moe_train_fc1
        with patch.object(train.tex, "_mega_moe_train_fc1", wraps=fc1) as dispatch:
            with torch.no_grad():
                inference = run(*args)
            assert not inference.requires_grad
            assert dispatch.call_count == int(topk == 6)
            y = run(*args)
            assert dispatch.call_count == 2 * int(topk == 6)
        assert (y[:, 0] == 0.73828125).all() and not y[:, 1:].any()
        assert torch.equal(inference, y)
        y[:, 0].sum().backward()
        expected = [v.grad.detach().clone() for v in args]
        assert expected[2][0].count_nonzero() == 0
        assert expected[2][256, 0] > 0 and expected[1][:, 0].min() > 0
        for v in args:
            v.grad = None
        replay = checkpoint(run, *args, use_reentrant=True)
        replay[:, 0].sum().backward()
        assert torch.equal(replay, y)
        for value, ref_grad in zip(args, expected):
            torch.testing.assert_close(value.grad, ref_grad)
            value.grad = None


@torch.enable_grad()
def check_fc1_epilogue(rank, device, hidden, intermediate, topk):
    """Real old-linear/Triton versus fused RTC, including saved hooks and EP8 backward."""
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch import _mega_moe_train as train

    group = dist.group.WORLD
    gen = torch.Generator(device=device).manual_seed(87141 + rank)
    w1 = [
        (torch.randn((2 * intermediate, hidden), device=device, generator=gen) / hidden**0.5)
        .bfloat16()
        .requires_grad_()
        for _ in range(2)
    ]
    w2 = [
        (torch.randn((hidden, intermediate), device=device, generator=gen) / intermediate**0.5)
        .bfloat16()
        .requires_grad_()
        for _ in range(2)
    ]
    real_fc1, reference_activation = train.tex._mega_moe_train_fc1, train._save_activation

    def old_fc1(
        a,
        w,
        route,
        expert,
        peers,
        rank,
        capacity,
        prob,
        topk=8,
        links=None,
        mask_padding=False,
        situ=False,
        clamp_value=0.0,
    ):
        assert not situ
        assert clamp_value == 0.0, "The legacy reference only implements unclamped SwiGLU"
        z = train.tex._mega_moe_train_linear(
            a, w, route, expert, peers, rank, capacity, True, True, topk=topk, links=links
        )
        y = a.new_empty((a.size(0), w[0].size(0) // 2))
        raw = prob.new_empty((0,))
        reference_activation(z, prob, None, y, route if mask_padding else None)
        return z, raw, y

    streams = [torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)]
    cases = []
    for step in range(2):
        base_tokens = 1024 if topk == 6 else 2048
        tokens = 0 if step and rank == 2 else base_tokens + 3 + rank
        x = torch.randn((tokens, hidden), device=device, generator=gen).bfloat16().requires_grad_()
        ids = torch.randint(
            topk if step else 16, (tokens, topk), device=device, generator=gen, dtype=torch.int32
        )
        ids[::11, 1] = ids[::11, 0]
        ids[::13, 3] = -1
        probs = torch.rand((tokens, topk), device=device, generator=gen)
        probs[::7, 4] = 0
        probs.requires_grad_()
        dy = torch.randn((hidden, tokens), device=device, generator=gen).bfloat16().T
        params = (x, probs, *w1, *w2)
        outputs, saved = [], []
        for arm, stream in enumerate(streams):
            stream.wait_stream(torch.cuda.current_stream(device))
            tensors = []

            def pack(tensor):
                # Actually exercise saved_tensors_hooks, with storage independent
                # of the reusable peer buffers and the other forward's graph.
                value = tensor.detach().clone()
                tensors.append(value)
                return value

            with torch.cuda.stream(stream), torch.autograd.graph.saved_tensors_hooks(
                pack, lambda tensor: tensor
            ), patch.object(
                train.tex, "_mega_moe_train_fc1", side_effect=old_fc1 if arm == 0 else real_fc1
            ) as dispatch:
                if arm == 0:
                    output = te.bf16_mega_moe(x, ids, probs, w1, w2, ep_group=group)
                else:
                    # A candidate that silently invokes the independent activation
                    # or generic fallback must fail this check, not report success.
                    with patch.object(
                        train,
                        "_save_activation",
                        side_effect=AssertionError("Unfused activation executed"),
                    ):
                        output = te.bf16_mega_moe(x, ids, probs, w1, w2, ep_group=group)
                assert output.requires_grad and output.grad_fn is not None
                assert dispatch.call_count == 1
                assert len(tensors) == 10 + len(w1) + len(w2)
                assert tensors[9].shape == ids.shape and tensors[9].dtype == torch.long
                outputs.append(output)
                saved.append(tensors[:3])  # packed, z, BF16 y
        cases.append((params, ids, dy, outputs, saved))

    # All forwards finish before checking values. The two original graphs stay
    # live across the second routing generation and backward runs in reverse order.
    torch.cuda.synchronize(device)
    failed = torch.zeros((), device=device, dtype=torch.int32)

    def exact(actual, expected, bits=False):
        if bits:
            dtype = torch.int32 if actual.dtype == torch.float32 else torch.int16
            actual, expected = actual.view(dtype), expected.view(dtype)
        if not torch.equal(actual, expected):
            failed.fill_(1)

    for params, ids, dy, outputs, saved in reversed(cases):
        exact(outputs[1], outputs[0], bits=True)
        for actual, expected in zip(saved[1], saved[0]):
            exact(actual, expected, bits=True)
        gradients = []
        for output, stream in zip(outputs, streams):
            with torch.cuda.stream(stream):
                gradients.append(torch.autograd.grad(output, params, dy))
        torch.cuda.synchronize(device)
        for actual, expected in zip(gradients[1], gradients[0]):
            exact(actual, expected)
        dp = gradients[1][1]
        if torch.count_nonzero(dp[ids == -1]):
            failed.fill_(1)
        valid_zero = (ids >= 0) & (params[1] == 0)
        if valid_zero.any() and not torch.count_nonzero(dp[valid_zero]):
            failed.fill_(1)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    assert not failed.item(), (hidden, intermediate, topk, "FC1/saved/backward mismatch")
    if not rank:
        print(
            f"EP8 FC1 epilogue H={hidden} I={intermediate} topk={topk}: "
            "z/raw/y, dx/dp/dw1/dw2, hooks/streams/reverse backward exact",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-fused", action="store_true")
    parser.add_argument("--training", action="store_true")
    parser.add_argument("--fc1-epilogue", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() == 8
    if args.fc1_epilogue:
        # Wider shapes (2304/3072) take the public fallback in this test layout and
        # are covered by the upstream masked/full-size checks.
        for hidden, intermediate in ((512, 256), (2048, 512)):
            for topk in (6, 8):
                check_fc1_epilogue(rank, device, hidden, intermediate, topk)
        dist.destroy_process_group()
        if not rank:
            print("EP8 FC1 activation epilogue checks passed", flush=True)
        return
    if args.training:
        check_admission(rank, device)
        check_training_order(rank, device)
        check_clamped_swiglu(rank, device)
        for width in (256, 768):
            check_saved_route_hooks(rank, device, width)
        check_training(rank, device)
        check_training(rank, device, local_experts=32)
        check_training(rank, device, local_experts=24, tokens_per_rank=129)
        check_training(rank, device, local_experts=48, topk=6, tokens_per_rank=1024)
        check_training_tile_tails(rank, device)
        dist.destroy_process_group()
        return
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch._mega_moe_peer import _workspace

    w1, w2 = make_weights(512, 256, 16, device, 87001)
    local1, local2 = w1[rank * 2 : (rank + 1) * 2], w2[rank * 2 : (rank + 1) * 2]
    baseline = make_case(2048, rank, 87011, device)
    ragged = make_case(0 if rank == 0 else 2048 + 97 * rank, rank, 87021, device, special=True)
    growth = make_case(4096 - 31 * rank, rank, 87031, device)
    empty_owners = make_case(2048 + 13 * rank, rank, 87041, device, empty_owners=True)
    cases = {
        "baseline": baseline,
        "ragged_skipped_duplicate_zero": ragged,
        "growth": growth,
        "empty_expert_owners": empty_owners,
    }
    expected = {
        name: independent_reference(case, w1, w2, duplicates=name.startswith("ragged"))
        for name, case in cases.items()
    }
    torch.cuda.synchronize()
    dist.barrier()

    def forward(case):
        return te.bf16_mega_moe(*case, local1, local2, ep_group=dist.group.WORLD)

    records = []
    for name in ("baseline", "ragged_skipped_duplicate_zero", "empty_expert_owners"):
        if rank == 0:
            print(f"Running {name}", flush=True)
        actual = forward(cases[name])
        torch.cuda.synchronize()
        records.append(check_collectively(name, actual, expected[name], device))

    # Both streams wait only for input/reference preparation. They deliberately
    # do not wait for each other: the public operator must serialize its reusable
    # peer storage. Growth occurs between the first two calls, and later calls
    # shrink input geometry while retaining a larger allocated capacity.
    a, b = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    a.wait_stream(torch.cuda.current_stream())
    b.wait_stream(torch.cuda.current_stream())
    outputs = []
    for stream, name in (
        (a, "baseline"),
        (b, "growth"),
        (a, "baseline"),
        (b, "ragged_skipped_duplicate_zero"),
    ):
        with torch.cuda.stream(stream):
            outputs.append((name, forward(cases[name])))
    torch.cuda.synchronize()
    for iteration, (name, actual) in enumerate(outputs):
        records.append(
            check_collectively(f"cross_stream_{iteration}_{name}", actual, expected[name], device)
        )

    state = _workspace(dist.group.WORLD)
    path = {
        "peer_supported": state.supported,
        "bulk_supported": state.bulk_supported,
        "fused_supported": state.fused_supported,
        "fused_capacity": getattr(state.fused, "capacity", 0),
    }
    paths = [None] * 8
    dist.all_gather_object(paths, path)
    if args.require_fused:
        assert all(p["fused_supported"] and p["fused_capacity"] >= 4096 for p in paths), paths
    if rank == 0:
        report = {
            "configuration": {
                "world": 8,
                "topk": 8,
                "hidden": 512,
                "intermediate": 256,
                "local_experts": 2,
            },
            "checks": records,
            "paths": paths,
        }
        print(json.dumps(report, indent=2), flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    dist.destroy_process_group()
    if rank == 0:
        print("EP8 fused edge checks passed (7 cases)", flush=True)


def run_eight_ranks(training, fc1_epilogue=False):
    if training:
        pytest.importorskip("triton")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 8:
        pytest.skip("Eight PPUs required")
    if any(torch.cuda.get_device_capability(rank) != (8, 9) for rank in range(8)):
        pytest.skip("Eight SM89 PPUs required")
    if not hasattr(torch.cuda, "can_device_access_peer") or not all(
        src == dst or torch.cuda.can_device_access_peer(src, dst)
        for src in range(8)
        for dst in range(8)
    ):
        pytest.skip("Eight mutually addressable PPUs required")

    from transformer_engine.pytorch import _mega_moe_peer as peer

    for rank in range(8):
        with torch.cuda.device(rank):
            if not peer.tex.mega_moe_fused_available():
                pytest.skip("Fused MegaMoE device capabilities unavailable")

    # Exercise route batching and source-boundary handling together. Existing
    # EP2 tests retain coverage of the original 8/15/1 partition defaults.
    env = os.environ | {
        "NVTE_MOE_EP8_FUSED": "1",
        "NVTE_MOE_FUSED_COPY_SMS": "8",
        "NVTE_MOE_FUSED_COMBINE_SMS": "4",
        "NVTE_MOE_FUSED_ROUTE_BATCH": "4",
        "OMP_NUM_THREADS": "1",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=8",
            str(Path(__file__).resolve()),
            "--require-fused",
            *(["--training"] if training else []),
            *(["--fc1-epilogue"] if fc1_epilogue else []),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=650 if training else (3600 if fc1_epilogue else 420),
    )
    assert result.returncode == 0, result.stdout
    message = (
        "EP8 FC1 activation epilogue checks passed"
        if fc1_epilogue
        else (
            "EP8 saved-activation gradient checks passed"
            if training
            else "EP8 fused edge checks passed (7 cases)"
        )
    )
    assert message in result.stdout, result.stdout


@pytest.mark.parametrize(
    "tokens,experts,topk", [(3, 8, 8), (5, 10, 6), (128, 64, 8), (17, 512, 10), (131, 512, 16)]
)
def test_balanced_routes(tokens, experts, topk):
    from benchmark_mega_moe_ep8 import routes

    ids, _ = routes(tokens, experts, topk, 73, 0, "cpu")
    assert (ids.sort(dim=1).values.diff(dim=1) > 0).all()
    counts = torch.bincount(ids.flatten().long(), minlength=experts)
    per_expert, extra = divmod(tokens * topk, experts)
    assert counts.min() == per_expert
    assert counts.max() == per_expert + int(extra != 0)
    assert (counts > per_expert).sum() == extra


def test_fused_ep8_top8_forward():
    run_eight_ranks(training=False)


def test_fused_ep8_top8_training():
    run_eight_ranks(training=True)


def test_fused_ep8_fc1_activation_epilogue():
    run_eight_ranks(training=False, fc1_epilogue=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Bitwise forward, backward and collective rejection tests for a SAIL TE wheel.

torchrun --standalone --nproc-per-node=8 tests/pytorch/distributed/run_sail_ep8.py
"""

import os
from unittest.mock import patch

import torch
import torch.distributed as dist

from transformer_engine.pytorch.ep import FusedMoETransport, TransportFallback


def check_bits(name, actual, expected):
    """Compare storage bits, including the sign of zero."""
    if (actual.shape, actual.dtype, actual.device) != (
        expected.shape,
        expected.dtype,
        expected.device,
    ):
        raise AssertionError(f"{name} has the wrong shape, dtype or device")
    a = actual.detach().contiguous().view(torch.uint8)
    b = expected.contiguous().view(torch.uint8)
    if not torch.equal(a, b):
        raise AssertionError(f"{name} differs on rank {dist.get_rank()}")


def slot_sum(values):
    """Accumulate in descending global expert order, rounding only once to BF16."""
    total = torch.zeros_like(values[:, 0], dtype=torch.float32)
    for slot in range(8):
        total.add_(values[:, slot].float())
    return total.bfloat16()


def check_case(t, group, device, sizes, single_owner):
    # Reconstruct the complete group on each rank. No test inputs come from the plan.
    rank = group.rank()
    offset = sum(sizes[:rank])
    local = slice(offset, offset + sizes[rank])
    n = sum(sizes)
    row = torch.arange(n)[:, None]
    slot = torch.arange(8)[None, :]
    owner = torch.zeros_like(row) if single_owner else (row + slot // 2) % 8
    ids = (32 * owner + (5 * row + slot) % 32).sort(descending=True).values
    counts = torch.bincount(ids.flatten(), minlength=256).view(8, 32)[rank]
    # Stable expert-major packing preserves source rank and source token order.
    src, pos = torch.where(ids // 32 == rank)
    order = ids[src, pos].argsort(stable=True)
    src, pos = src[order].to(device), pos[order].to(device)

    weights = ((row * 17 + slot * 29) % 7919 + 1).float()
    weights[::2, 6] = 0.0
    weights[1::2, 7] = -0.0
    weights /= weights.sum(dim=1, keepdim=True)
    mask = torch.zeros((sizes[rank], 256), dtype=torch.bool).scatter_(1, ids[local], True)
    scores = torch.zeros_like(mask, dtype=torch.float32).scatter_(1, ids[local], weights[local])
    # A unique upstream gradient for every selected route, including zero weights.
    dp = torch.arange(1, 8 * n + 1, dtype=torch.float32).view(n, 8)
    ds = torch.zeros_like(scores).scatter_(1, ids[local], dp[local])
    scores = scores.to(device).requires_grad_()
    expected_pp = weights.to(device)[src, pos]

    gen = torch.Generator(device=device).manual_seed(42)

    def sample(*shape):
        return torch.randn(*shape, 2048, dtype=torch.bfloat16, device=device, generator=gen)

    inputs, dy = sample(n), sample(n)
    outputs, gradients = sample(n, 8), sample(n, 8)
    # The first column distinguishes reversed slot order. The second detects BF16 sums.
    for values in (outputs, gradients):
        values[:, :, :2] = 0
        values[:, :3, :2] = values.new_tensor([[2**24, 256], [1, 1], [-(2**24), -256]])
    # The caller applies the expert weight, including any selected zero.
    outputs.masked_fill_((weights.to(device) == 0).unsqueeze(-1), 0)
    dpp = dp.to(device)[src, pos]

    x = inputs[local].clone().requires_grad_()
    packed, actual_counts, pp, plan = t.try_dispatch(x, probs=scores, routing_map=mask.to(device))
    y = outputs[src, pos].requires_grad_()
    combined = t.combine(y, handle=plan)
    (dy_owner,) = torch.autograd.grad(combined, y, dy[local].clone())
    dx, dprobs = torch.autograd.grad((packed, pp), (x, scores), (gradients[src, pos], dpp))

    check_bits("counts", actual_counts, counts)
    check_bits("packed", packed, inputs[src])
    check_bits("probabilities", pp, expected_pp)
    check_bits("combine", combined, slot_sum(outputs[local]))
    check_bits("combine backward", dy_owner, dy[src])
    check_bits("dispatch backward", dx, slot_sum(gradients[local]))
    check_bits("score backward", dprobs, ds.to(device))
    dist.barrier(group)
    if rank == 0:
        print(f"PASS on all ranks, bitwise match for all seven checks, sizes={sizes}", flush=True)


def check_score_grad(device):
    from transformer_engine.pytorch._sail_ep import _score_grad

    # Include both signs of zero and the two smallest signed subnormal values.
    bits = torch.tensor(
        [0, -2147483648, 1, -2147483647, 0x7F7FFFFF, -8388609, 1 << 30, -1 << 30],
        dtype=torch.int32,
        device=device,
    )
    for n in (1, 17, 2048, 8192):
        scores = torch.ones((n, 256), dtype=torch.float32, device=device, requires_grad=True)
        ids = torch.arange(8, device=device).flip(0).expand(n, -1)
        slots = bits.view(torch.float32).expand(n, -1)
        (expected,) = torch.autograd.grad(scores.gather(1, ids), scores, slots)
        check_bits("score VJP", _score_grad(ids, slots), expected)
    if _score_grad(ids[:0], slots[:0]).shape != (0, 256):
        raise AssertionError("Incorrect empty score gradient")


def check_weighted_identity(t, group, device):
    """Differentiate through actual weighting, including signed zero and a dropped slot."""
    x = torch.full((2048, 2048), 2, dtype=torch.bfloat16, device=device, requires_grad=True)
    mask = torch.zeros((len(x), 256), device=device, dtype=torch.bool)
    # The zero and nonzero routes share an owner, exercising the fanout chain.
    first = 32 * ((group.rank() + 1) % 8)
    mask[:, first : first + 3] = True
    probs = torch.zeros_like(mask, dtype=torch.float32)
    probs[:, first + 1] = -0.0
    probs[:, first + 2] = 1.0
    probs.requires_grad_()
    batch = t.try_dispatch(x, routing_map=mask, probs=probs)
    weighted = (batch.tokens.float() * batch.probs[:, None]).bfloat16()
    output = t.combine(weighted, handle=batch.handle)
    dx, dp = torch.autograd.grad(output, (x, probs), torch.ones_like(output))
    check_bits("weighted identity", output, x)
    check_bits("weighted input gradient", dx, torch.ones_like(x))
    check_bits("selected score gradient", dp, mask.float() * 4096)
    if group.rank() == 0:
        print("PASS weighted identity and signed zero gradients", flush=True)


def check_streams(t, group, device):
    """Alternate two layouts without waiting for the previous dispatch on the host."""
    rank = group.rank()
    x = torch.arange(2048, device=device).remainder(127).bfloat16()[:, None].repeat(1, 2048)
    x[:, 0] = rank
    expected = x.repeat(3, 1)
    expected[:, 0] = (rank - 1) % 8
    scores = torch.arange(256, dtype=torch.float32, device=device).expand(len(x), -1)
    masks = []
    first = 32 * ((rank + 1) % 8)
    # Expert 1 moves between offsets 2048 and 0 while the peer buffers stay the same size.
    for start in (0, 1):
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask[:, first + start : first + start + 2] = True
        mask[:, first + 3] = True
        masks.append(mask)

    caller = torch.cuda.current_stream(device)
    streams = [torch.cuda.Stream(device=device) for _ in masks]
    for stream in streams:
        stream.wait_stream(caller)
    pending = []
    for _ in range(4):
        for stream, mask in zip(streams, masks):
            with torch.cuda.stream(stream):
                pending.append(t.try_dispatch(x, routing_map=mask, probs=scores))
    for stream in streams:
        caller.wait_stream(stream)
    for i, batch in enumerate(pending):
        counts = torch.zeros(32, dtype=torch.long)
        counts[i % 2 : i % 2 + 2] = len(x)
        counts[3] = len(x)
        pp = (32 * rank + torch.arange(32)).repeat_interleave(counts).float()
        check_bits("stream counts", batch.tokens_per_expert, counts)
        check_bits("stream tokens", batch.tokens, expected)
        check_bits("stream scores", batch.probs, pp.to(device))
    if rank == 0:
        print("PASS alternating dispatch streams and routes", flush=True)


@torch.no_grad()
def check_cross_stream_combine(t, group, device):
    """Release the last token and route references while the peer push is in flight."""
    rank = group.rank()
    source, consumer = (torch.cuda.Stream(device=device) for _ in range(2))
    x = torch.arange(2048, device=device).remainder(127).bfloat16()[:, None].repeat(1, 2048)
    x[:, 0] = rank
    mask = torch.zeros((len(x), 256), dtype=torch.bool, device=device)
    mask[:, 32 * ((rank + 1) % 8)] = True
    scores = mask.float()
    caller = torch.cuda.current_stream(device)
    source.wait_stream(caller)
    with torch.cuda.stream(source):
        batch = t.try_dispatch(x, routing_map=mask, probs=scores)
        allocations = [(v.nbytes, v.data_ptr()) for v in (batch.handle.context[0], batch.tokens)]
    # Keep the push pending long enough to try recycling storage on source.
    scratch = torch.empty((8192, 2048), dtype=x.dtype, device=device)
    transfer = t._backend.transfer

    def delayed_push(*args):
        for _ in range(64):
            scratch.zero_()
        return transfer(*args)

    consumer.wait_stream(source)
    consumer.wait_stream(caller)
    with torch.cuda.stream(consumer), patch.object(t._backend, "transfer", delayed_push):
        result = t.combine(batch.tokens, handle=batch.handle)
    del batch
    if consumer.query():
        raise AssertionError("Cross-stream lifetime test did not exercise a pending push")
    # Raw allocation applies pressure without overwriting a live routing key,
    # even when deterministic mode initializes empty tensor storage.
    blocks = []
    try:
        for size, ptr in allocations * 4:
            block = torch.cuda.caching_allocator_alloc(size, device=device, stream=source)
            blocks.append(block)
            if block == ptr and not consumer.query():
                raise AssertionError("Storage reused before cross-stream combine completed")
    finally:
        for block in blocks:
            torch.cuda.caching_allocator_delete(block)
    caller.wait_stream(consumer)
    check_bits("cross-stream combine", result, x)
    if rank == 0:
        print("PASS cross-stream combine lifetime", flush=True)


def offset_rows(x, offset):
    """Make a contiguous BF16 view with a specified byte offset modulo 512."""
    storage = x.new_empty(x.numel() + 256)
    start = (offset - storage.data_ptr()) % 512 // x.element_size()
    return storage[start : start + x.numel()].view_as(x).copy_(x.detach())


def check_bulk_alignment(t, group, device):
    """Exercise both bulk push inputs and verify the aligned path needs no copy."""
    rank = group.rank()
    x = torch.full((2048, 2048), rank + 1, dtype=torch.bfloat16, device=device, requires_grad=True)
    mask = torch.zeros((len(x), 256), dtype=torch.bool, device=device)
    mask[:, 32 * ((rank + 1) % 8)] = True
    expected = torch.full_like(x, (rank + 1) % 8 + 1)
    move = t._backend.tex.sail_ep8_move
    pushes = []

    def observe(data, route, peers, owner, cap, pull, links):
        if any(v.data_ptr() % 512 for v in (data, *peers)):
            raise AssertionError("Unaligned bulk transfer")
        if not pull:
            pushes.append(data.data_ptr())
        return move(data, route, peers, owner, cap, pull, links)

    with patch.object(t._backend.tex, "sail_ep8_move", observe):
        for offset in (0, 16, 256, 2):
            batch = t.try_dispatch(x, routing_map=mask, probs=mask.float())
            rows = offset_rows(x, offset).requires_grad_()
            pushes.clear()
            result = t.combine(rows, handle=batch.handle)
            (grad,) = torch.autograd.grad(result, rows, x.detach())
            (dx,) = torch.autograd.grad(batch.tokens, x, rows.detach())
            if len(pushes) != 2 or (not offset and pushes != [rows.data_ptr()] * 2):
                raise AssertionError("Expected two pushes and no copy for aligned inputs")
            check_bits("offset combine", result, expected)
            check_bits("combine backward", grad, torch.full_like(x, (rank - 1) % 8 + 1))
            check_bits("offset dispatch backward", dx, expected)
    if rank == 0:
        print("PASS aligned and offset bulk transfers", flush=True)


def check_missing_grads(t, group, device):
    """A missing gradient must clear its slots, even on ranks with a frozen router."""
    rank = group.rank()
    owner = (rank + 1) % 8
    # Rank 0 has no input tokens. Rank 1 receives no rows.
    x = torch.ones((2048 if rank else 0, 2048), dtype=torch.bfloat16, device=device)
    x.requires_grad_()
    mask = torch.zeros((len(x), 256), dtype=torch.bool, device=device)
    mask[:, 32 * owner] = True
    for mode in ("probs", "tokens", "mixed"):
        # In mixed mode odd ranks must return score gradients to even sources.
        frozen = mode == "mixed" and rank % 2 == 1
        scores = mask.float().requires_grad_(not frozen)
        batch = t.try_dispatch(x, routing_map=mask, probs=scores)
        use_tokens = mode == "tokens" or (mode == "mixed" and rank % 2 == 0)
        loss = (batch.tokens if use_tokens else batch.probs).sum()
        dx, *ds = torch.autograd.grad(loss, (x,) if frozen else (x, scores))
        owner_used_tokens = mode == "tokens" or (mode == "mixed" and owner % 2 == 0)
        check_bits("partial token gradient", dx, torch.full_like(x, int(owner_used_tokens)))
        if not frozen:
            expected = torch.zeros_like(scores) if owner_used_tokens else mask.float()
            check_bits("partial score gradient", ds[0], expected)
    if rank == 0:
        print("PASS partial gradients, frozen routers and empty ranks", flush=True)


def check_inplace(t, group, device):
    """Compare in-place activation and score reshaping with out-of-place autograd."""
    x = torch.ones((2048, 2048), dtype=torch.bfloat16, device=device)
    x[:, 1::2] = -1
    x.requires_grad_()
    mask = torch.zeros((len(x), 256), device=device, dtype=torch.bool)
    mask[:, 32 * ((group.rank() + 1) % 8)] = True
    scores = mask.float().requires_grad_()

    def run(inplace):
        batch = t.try_dispatch(x, routing_map=mask, probs=scores)
        a, b = batch.tokens, batch.probs
        before = (a._version, b._version)
        tokens = a.relu_() if inplace else a.relu()
        weights = b.unsqueeze_(1) if inplace else b.unsqueeze(1)
        if (a._version, b._version) != tuple(v + int(inplace) for v in before):
            raise AssertionError("Incorrect dispatch output version counters")
        y = t.combine((tokens.float() * weights).bfloat16(), handle=batch.handle)
        return y, *torch.autograd.grad(y, (x, scores), torch.ones_like(y))

    reference = run(False)
    check_bits("ReLU output", reference[0], x.relu())
    check_bits("ReLU backward", reference[1], x.relu())
    check_bits("weight backward", reference[2], mask.float() * 1024)
    actual = run(True)
    for name, value, expected in zip(("output", "dx", "ds"), actual, reference):
        check_bits(f"in-place {name}", value, expected)
    if group.rank() == 0:
        print("PASS in-place dispatch outputs, versions and gradients", flush=True)


def check_bootstrap_failure(args, error_type):
    """A failed topology query must reach the host vote before any CUDA collective."""
    from transformer_engine.pytorch import _fused_moe_transport as transport

    rank = args["ep_group"].rank()
    injected = error_type("injected topology failure")

    def fail(device):
        raise injected

    with patch.object(transport, "_local_peer", fail if rank == 3 else transport._local_peer):
        try:
            FusedMoETransport.try_create(**args)
        except RuntimeError as exc:
            if exc.__class__ is not error_type or (rank == 3 and exc is not injected):
                raise
            return
    raise AssertionError("Expected all ranks to reject the topology")


def check_initial_failure(args, error_type):
    """Fail the first status allocation and require the same error type on all ranks."""
    empty = torch.empty
    injected = None
    rank = args["ep_group"].rank()

    def fail(*shape, **kwargs):
        nonlocal injected
        if kwargs.get("device") == args["device"]:
            if injected is not None:
                raise AssertionError("Allocated another CUDA tensor to report the failure")
            if shape == (1,) and kwargs.get("dtype") == torch.int32:
                injected = error_type("injected status buffer failure")
                raise injected
        return empty(*shape, **kwargs)

    try:
        with patch.object(torch, "empty", fail if rank == 3 else empty):
            FusedMoETransport.try_create(**args)
    except RuntimeError as exc:
        # OutOfMemoryError is a RuntimeError, so require an exact match.
        if exc.__class__ is not error_type or "status buffer" not in str(exc):
            raise
        if rank == 3 and exc is not injected:
            raise AssertionError("Lost the original allocation error") from exc
        return
    raise AssertionError("Expected all ranks to reject the first initialization")


def check_allocation_failures(t, group, device):
    """Inject local failures and require recovery on every rank."""
    x = torch.ones((2048, 2048), device=device, dtype=torch.bfloat16, requires_grad=True)
    mask = torch.zeros((len(x), 256), device=device, dtype=torch.bool)
    mask[:, ::32] = True
    kwargs = dict(routing_map=mask, probs=mask.float().requires_grad_())

    def reject(owner, method, fn, dtype=None, error_type=torch.OutOfMemoryError):
        original = getattr(owner, method)
        injected = None

        def fail(*args, **kwargs):
            nonlocal injected
            if method == "new_empty" and args[0].dtype != torch.bfloat16:
                return original(*args, **kwargs)
            actual_dtype = args[0].dtype if method in ("copy_", "cpu") else kwargs.get("dtype")
            if dtype is not None and actual_dtype != dtype:
                return original(*args, **kwargs)
            injected = error_type("injected on rank 3")
            raise injected

        replacement = fail if group.rank() == 3 else original
        try:
            with patch.object(owner, method, replacement):
                fn()
        except RuntimeError as exc:
            if exc.__class__ is not error_type or (group.rank() == 3 and exc is not injected):
                raise
            dist.barrier(group)
            return
        raise AssertionError(f"Expected a collective failure from {method}")

    def dispatch():
        return t.try_dispatch(x, **kwargs)

    reject(t._backend, "_local_routes", dispatch)
    reject(t._backend, "_local_routes", dispatch, error_type=RuntimeError)
    reject(torch.Tensor, "cpu", dispatch, torch.int32, RuntimeError)
    reject(torch.Tensor, "copy_", dispatch, torch.bfloat16, RuntimeError)
    reject(torch.Tensor, "new_empty", dispatch)
    batch = dispatch()

    def combine():
        return t.combine(batch.tokens, handle=batch.handle)

    reject(torch.Tensor, "new_empty", combine)
    reject(torch.Tensor, "copy_", combine)
    reject(torch, "tensor", combine, torch.int64, RuntimeError)
    reject(torch.Tensor, "copy_", combine, torch.int64, RuntimeError)
    reject(torch.Tensor, "new_empty", combine, error_type=RuntimeError)
    shifted = offset_rows(batch.tokens, 16)
    reject(
        torch.Tensor,
        "copy_",
        lambda: t.combine(shifted, handle=batch.handle),
        torch.bfloat16,
        RuntimeError,
    )
    output = combine()
    reject(torch.Tensor, "new_empty", lambda: torch.autograd.grad(output.sum(), batch.tokens))
    batch = dispatch()
    output = combine()
    reject(
        torch.Tensor,
        "copy_",
        lambda: torch.autograd.grad(output.sum(), batch.tokens),
        torch.bfloat16,
        RuntimeError,
    )
    batch = dispatch()
    reject(torch.Tensor, "new_empty", lambda: torch.autograd.grad(batch.tokens.sum(), x))
    batch = dispatch()
    reject(
        torch.Tensor,
        "new_empty",
        lambda: torch.autograd.grad(batch.tokens.sum(), x),
        error_type=RuntimeError,
    )
    batch = dispatch()
    reject(torch, "zeros", lambda: torch.autograd.grad(batch.probs.sum(), x), torch.bfloat16)
    batch = dispatch()
    reject(torch, "zeros", lambda: torch.autograd.grad(batch.tokens.sum(), x), torch.float32)
    batch = dispatch()
    shifted = offset_rows(batch.tokens, 16)
    reject(torch.Tensor, "copy_", lambda: t.combine(shifted, handle=batch.handle), torch.bfloat16)
    reject(
        torch.Tensor, "copy_", lambda: torch.autograd.grad(batch.tokens, x, shifted), torch.bfloat16
    )
    check_bits("recovery", t.combine(shifted, handle=batch.handle), 8 * x)
    if group.rank() == 0:
        print("PASS collective OOM and recovery", flush=True)


def check_rejections(t, group, device):
    """A defect on one rank must not leave the other seven in a peer barrier."""
    x = torch.ones((2048, 2048), device=device, dtype=torch.bfloat16, requires_grad=True)
    scores = torch.ones((2048, 256), device=device, dtype=torch.float32)
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[:, ::32] = True
    bad = group.rank() == 3

    def rejected(exception, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except exception:
            dist.barrier(group)
            return
        raise AssertionError(f"Expected all ranks to raise {exception.__name__}")

    short = {"probs": scores[:-1], "routing_map": mask[:-1]}
    rejected(RuntimeError, t.try_dispatch, x[:-1], **short)
    batch = {"probs": scores, "routing_map": mask}
    with torch.set_grad_enabled(not bad):
        rejected(RuntimeError, t.try_dispatch, x, **batch)
    rejected(RuntimeError, t.try_dispatch, x.float() if bad else x, **batch)
    nested = (
        torch.nested.nested_tensor([[1.0], [1.0, 2.0]], dtype=x.dtype, device=device)
        if bad
        else None
    )
    rejected(RuntimeError, t.try_dispatch, x, routing_map=mask, probs=nested if bad else scores)
    if bad:
        mask[0, 1] = True
    rejected(ValueError, t.try_dispatch, x, **batch)
    mask[0, 1] = False
    first = t.try_dispatch(x, **batch)
    second = t.try_dispatch(x, **batch)
    packed, plan = first.tokens, first.handle
    rejected(ValueError, t.combine, nested if bad else packed, handle=plan)
    rejected(ValueError, t.combine, packed.float() if bad else packed, handle=plan)
    rejected(ValueError, t.combine, packed.detach() if bad else packed, handle=plan)
    rejected(ValueError, t.combine, packed, handle=second.handle if bad else plan)
    t.combine(packed, handle=plan)
    rejected(ValueError, t.combine, packed, handle=plan)
    t.combine(second.tokens, handle=second.handle)
    # Reuse a previously full workspace with only one route per token.
    mask[:, 1:] = False
    with torch.no_grad():
        sparse = t.try_dispatch(x, **batch)
        check_bits("dropped slots", t.combine(sparse.tokens, handle=sparse.handle), x)
    if group.rank() == 0:
        print("PASS collective rejections, handle lifetime and dropped slots", flush=True)


def main():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=False)
    dist.init_process_group("nccl")
    try:
        group = dist.group.WORLD
        args = {
            "ep_group": group,
            "device": device,
            "num_experts": 256,
            "top_k": 8,
            "hidden_size": 2048,
            "dtype": torch.bfloat16,
        }
        with patch.dict(os.environ, NVTE_MOE_FUSED_TRANSPORT="1"):
            if FusedMoETransport.try_create(**args, mode="0") is not TransportFallback.DISABLED:
                raise AssertionError("Explicit disable must override the environment")
            try:
                FusedMoETransport.try_create(
                    **{**args, "device": "cuda:invalid" if group.rank() == 3 else device}
                )
            except RuntimeError as exc:
                if "intra-node" not in str(exc):
                    raise
            else:
                raise AssertionError("Expected collective rejection of an invalid device")
            with patch.object(
                dist, "all_gather_object", side_effect=AssertionError("CUDA bootstrap")
            ):
                check_bootstrap_failure(args, torch.OutOfMemoryError)
                check_bootstrap_failure(args, RuntimeError)
                check_initial_failure(args, torch.OutOfMemoryError)
                check_initial_failure(args, RuntimeError)
                with torch.inference_mode():
                    t = FusedMoETransport.try_create(**args)
            if group.rank() == 0:
                print("PASS status buffer OOM, RuntimeError and retry", flush=True)
        check_case(t, group, device, [2049] * 8, single_owner=True)
        check_case(t, group, device, [0, 65, 257, 513, 1025, 1537, 2047, 2048], single_owner=False)
        check_case(t, group, device, [8192] * 8, single_owner=False)
        restored = set()

        def unpack(value):
            if value.dtype in (torch.int32, torch.int64):
                restored.add((value.ndim, value.dtype))
                if group.rank() == 3:
                    return torch._neg_view(-value)
                return torch.stack((value, value), dim=-1)[..., 0]
            return value

        with torch.autograd.graph.saved_tensors_hooks(lambda x: x.detach(), unpack):
            check_weighted_identity(t, group, device)
        if restored != {(1, torch.int32), (1, torch.int64), (2, torch.int32)}:
            raise AssertionError("Expected restored routes, links and expert IDs")
        check_score_grad(device)
        check_rejections(t, group, device)
        check_allocation_failures(t, group, device)
        check_streams(t, group, device)
        check_cross_stream_combine(t, group, device)
        check_bulk_alignment(t, group, device)
        check_missing_grads(t, group, device)
        check_inplace(t, group, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

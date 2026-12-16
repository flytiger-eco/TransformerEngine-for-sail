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


def check_allocation_failures(t, group, device):
    """Inject one local OOM per phase and require recovery on every rank."""
    x = torch.ones((2048, 2048), device=device, dtype=torch.bfloat16, requires_grad=True)
    mask = torch.zeros((len(x), 256), device=device, dtype=torch.bool)
    mask[:, ::32] = True
    kwargs = dict(routing_map=mask, probs=mask.float().requires_grad_())

    def reject(owner, method, fn):
        original = getattr(owner, method)

        def fail(*args, **kwargs):
            if method == "new_empty" and args[0].dtype != torch.bfloat16:
                return original(*args, **kwargs)
            raise torch.OutOfMemoryError("injected on rank 3")

        replacement = fail if group.rank() == 3 else original
        with patch.object(owner, method, replacement):
            try:
                fn()
            except torch.OutOfMemoryError:
                dist.barrier(group)
                return
        raise AssertionError(f"Expected a collective OOM from {method}")

    def dispatch():
        return t.try_dispatch(x, **kwargs)

    reject(t._backend, "_local_routes", dispatch)
    reject(torch.Tensor, "new_empty", dispatch)
    batch = dispatch()

    def combine():
        return t.combine(batch.tokens, handle=batch.handle)

    reject(torch.Tensor, "new_empty", combine)
    output = combine()
    reject(torch.Tensor, "new_empty", lambda: torch.autograd.grad(output.sum(), batch.tokens))
    batch = dispatch()
    reject(torch.Tensor, "new_empty", lambda: torch.autograd.grad(batch.tokens.sum(), x))
    check_bits("recovery", combine(), 8 * x)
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
    if bad:
        mask[0, 1] = True
    rejected(ValueError, t.try_dispatch, x, **batch)
    mask[0, 1] = False
    first = t.try_dispatch(x, **batch)
    second = t.try_dispatch(x, **batch)
    packed, plan = first.tokens, first.handle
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
            t = FusedMoETransport.try_create(**args)
        check_case(t, group, device, [2049] * 8, single_owner=True)
        check_case(t, group, device, [0, 65, 257, 513, 1025, 1537, 2047, 2048], single_owner=False)
        check_case(t, group, device, [8192] * 8, single_owner=False)
        restored = set()

        def unpack(value):
            if value.ndim == 1 and value.dtype in (torch.int32, torch.int64):
                restored.add(value.dtype)
                return torch.stack((value, value), dim=-1)[:, 0]
            return value

        with torch.autograd.graph.saved_tensors_hooks(lambda x: x.detach(), unpack):
            check_weighted_identity(t, group, device)
        if restored != {torch.int32, torch.int64}:
            raise AssertionError("Expected strided route and link metadata")
        check_score_grad(device)
        check_rejections(t, group, device)
        check_allocation_failures(t, group, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

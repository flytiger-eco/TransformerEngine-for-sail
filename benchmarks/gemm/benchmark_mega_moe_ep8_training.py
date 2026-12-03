# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Time one balanced EP8 training step at H=3584, I=3072 and 2048 rows per expert.

Each SAMPLES row gives forward, backward and total milliseconds, taking the
maximum across ranks for each interval. The router network and optimizer are
outside the measured region.
"""

import json
import argparse
import os
import statistics

from benchmark_mega_moe_ep8 import Baseline, routes
from benchmark_mega_moe_deepep import DeepEPLegacyForward, profile_kernels

import torch
import torch.distributed as dist
import triton
import triton.language as tl
import transformer_engine.pytorch as te
from transformer_engine.pytorch.cpp_extensions.gemm import general_grouped_gemm
from transformer_engine.pytorch.module.base import _2X_ACC_DGRAD, _2X_ACC_WGRAD
from transformer_engine.pytorch._mega_moe_train import _activation_grad, _save_activation
from transformer_engine.pytorch.mega_moe import _bf16_forward


@triton.jit
def _merge(part, reverse, dst, H: tl.constexpr, B: tl.constexpr, K: tl.constexpr = 8):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.float32)
    for k in tl.static_range(K):
        src = tl.load(reverse + row * K + k)
        acc += tl.load(part + src.to(tl.int64) * H + col, (src >= 0) & (col < H), 0).to(tl.float32)
    tl.store(dst + row.to(tl.int64) * H + col, acc, col < H)


def _linear_backward(dy, x, weights, counts):
    """Run the BF16 GroupedLinear backward for one expert projection."""
    grad_outputs = dy.split(counts)
    dx = dy.new_empty(x.shape)
    dw = [torch.empty_like(w) for w in weights]
    quantizers = [None] * len(weights)
    general_grouped_gemm(
        weights,
        grad_outputs,
        [dx],
        quantizers,
        dy.dtype,
        layout="NN",
        m_splits=counts,
        grad=True,
        single_output=True,
        use_split_accumulator=_2X_ACC_DGRAD,
    )
    general_grouped_gemm(
        x.split(counts),
        grad_outputs,
        dw,
        quantizers,
        dy.dtype,
        layout="NT",
        m_splits=counts,
        grad=True,
        use_split_accumulator=_2X_ACC_WGRAD,
    )
    return dx, dw


class DeepTraining(torch.autograd.Function):
    """DeepEP dispatch with cached backward routing and expert-local grouped GEMMs."""

    @staticmethod
    def forward(ctx, x, ids, probs, base, *weights):
        from deep_ep import topk_idx_t

        e, k = base.experts, ids.size(1)
        w1, w2 = weights[:e], weights[e:]
        idx = ids.to(topk_idx_t)
        experts = dist.get_world_size() * e
        legacy = isinstance(base, DeepEPLegacyForward)
        if legacy:
            per_rank, per_rdma, per_expert, in_rank, _ = base.buffer.get_dispatch_layout(
                idx, experts
            )
            rx, ri, rp, counts, handle, _ = base.buffer.dispatch(
                x,
                topk_idx=idx,
                topk_weights=probs,
                num_tokens_per_rank=per_rank,
                num_tokens_per_rdma_rank=per_rdma,
                num_tokens_per_expert=per_expert,
                is_token_in_rank=in_rank,
            )
        else:
            rx, ri, rp, handle, _ = base.buffer.dispatch(
                x,
                topk_idx=idx,
                topk_weights=probs,
                num_experts=experts,
                num_sms=base.num_sms,
                expert_alignment=1,
                do_cpu_sync=True,
                do_expand=False,
                do_handle_copy=False,
            )
            counts = handle.num_recv_tokens_per_expert_list
        # Full training uses the deduplicated receive layout so the cached handle
        # can return both input gradients and FP32 router-weight gradients.
        flat = ri.flatten()
        slot = (flat >= 0).nonzero(as_tuple=True)[0]
        slot = slot[flat[slot].argsort(stable=True)]
        rows = slot // k
        reverse = torch.full_like(flat, -1, dtype=torch.int32)
        reverse[slot] = torch.arange(slot.numel(), device=x.device, dtype=torch.int32)
        owner_x = rx[rows]
        p = rp.flatten()[slot]
        z = base.linear(owner_x, w1, counts)
        y = x.new_empty((len(rows), w2[0].size(1)))
        raw = p.new_empty(y.shape)
        _save_activation(z, p, raw, y)
        partial = base.linear(y, w2, counts)
        reduced = torch.empty_like(rx)
        if len(rx):
            _merge[(len(rx), triton.cdiv(x.size(1), 256))](
                partial, reverse, reduced, x.size(1), 256, k
            )
        out, _, _ = base.buffer.combine(reduced, handle)
        ctx.save_for_backward(owner_x, z, raw, y, p, rows, slot, reverse, *weights)
        ctx.base, ctx.handle = base, handle
        ctx.k, ctx.counts = k, counts
        return out

    @staticmethod
    def backward(ctx, dy):
        x, z, raw, y, p, rows, slot, reverse, *weights = ctx.saved_tensors
        base, handle = ctx.base, ctx.handle
        w1, w2 = weights[: base.experts], weights[base.experts :]
        if isinstance(base, DeepEPLegacyForward):
            recv, *_ = base.buffer.dispatch(dy.contiguous(), handle=handle)
        else:
            recv, *_ = base.buffer.dispatch(dy.contiguous(), handle=handle, num_sms=base.num_sms)
        owner_dy = recv[rows]
        dh, dw2 = _linear_backward(owner_dy, y, w2, ctx.counts)
        dz, dp = torch.empty_like(z), torch.empty_like(p)
        if len(rows):
            _activation_grad[(len(rows),)](
                dh, z, p, raw, dz, dp, y.size(1), triton.next_power_of_2(y.size(1))
            )
        partial, dw1 = _linear_backward(dz, x, w1, ctx.counts)
        reduced = torch.empty_like(recv)
        if len(recv):
            _merge[(len(recv), triton.cdiv(dy.size(1), 256))](
                partial, reverse, reduced, dy.size(1), 256, ctx.k
            )
        rdp = dp.new_zeros((len(recv), ctx.k))
        rdp.flatten()[slot] = dp
        dx, dp_src, _ = base.buffer.combine(reduced, handle, topk_weights=rdp)
        return dx, None, dp_src, None, *dw1, *dw2


@triton.jit
def _locate_dy(metadata, source_to_recv, rows, STRIDE: tl.constexpr, B: tl.constexpr):
    recv = tl.program_id(0) * B + tl.arange(0, B)
    source = tl.load(metadata + recv * STRIDE, recv < rows, 0)
    tl.store(source_to_recv + source, recv, recv < rows)


@triton.jit
def _map_slots(meta, source_to_recv, reverse, gather, rows, K: tl.constexpr, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    recv_forward, k = idx // K, idx % K
    valid = recv_forward < rows
    source = tl.load(meta + recv_forward * (2 + K), valid, 0)
    owner = tl.load(meta + recv_forward * (2 + K) + 2 + k, valid, -1)
    recv_backward = tl.load(source_to_recv + source, valid, 0)
    tl.store(reverse + recv_backward * K + k, owner, valid)
    tl.store(gather + owner, recv_backward, valid & (owner >= 0))


@triton.jit
def _pack_dp(dp, reverse, rdp, size, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    owner = tl.load(reverse + idx, idx < size, -1)
    value = tl.load(dp + owner, (idx < size) & (owner >= 0), 0)
    tl.store(rdp + idx, value, idx < size)


class DeepExpandedTraining(torch.autograd.Function):
    """Direct expert-major dispatch and combine with saved activations for backward."""

    @staticmethod
    def forward(ctx, x, ids, probs, base, *weights):
        from deep_ep import topk_idx_t

        e = base.experts
        w1, w2 = weights[:e], weights[e:]
        owner_x, _, p, handle, _ = base.buffer.dispatch(
            x,
            topk_idx=ids.to(topk_idx_t),
            topk_weights=probs,
            num_experts=base.buffer.num_ranks * e,
            num_sms=base.num_sms,
            expert_alignment=1,
            do_cpu_sync=True,
            do_expand=True,
            do_handle_copy=False,
        )
        counts = handle.num_recv_tokens_per_expert_list
        z = base.linear(owner_x, w1, counts)
        rows, width = owner_x.size(0), w2[0].size(1)
        y = x.new_empty((rows, width))
        raw = p.new_empty(y.shape)
        _save_activation(z, p, raw, y)
        partial = base.linear(y, w2, counts)
        out, _, _ = base.buffer.combine(partial, handle)
        ctx.save_for_backward(owner_x, z, raw, y, p, *weights)
        ctx.base, ctx.handle, ctx.counts = base, handle, counts
        return out

    @staticmethod
    def backward(ctx, dy):
        x, z, raw, y, p, *weights = ctx.saved_tensors
        base, forward = ctx.base, ctx.handle
        e = base.experts
        w1, w2 = weights[:e], weights[e:]
        # Expanded combine accepts BF16 expert outputs only. A fresh deduplicated
        # handle can return dx and the separate FP32 gradient for every top-k slot.
        meta = forward.recv_src_metadata
        k = forward.topk_idx.size(1)
        gather = meta.new_empty(x.size(0))
        recv, _, _, handle, _ = base.buffer.dispatch(
            dy.contiguous(),
            topk_idx=forward.topk_idx,
            num_experts=forward.num_experts,
            num_sms=base.num_sms,
            expert_alignment=1,
            do_cpu_sync=True,
            do_expand=False,
            do_handle_copy=False,
        )
        recv_count = recv.size(0)
        source_to_recv = meta.new_empty(base.buffer.num_ranks * handle.num_max_tokens_per_rank)
        reverse = meta.new_empty((recv_count, k))
        if recv_count:
            _locate_dy[(triton.cdiv(recv_count, 256),)](
                handle.recv_src_metadata, source_to_recv, recv_count, 2 + k, 256
            )
            _map_slots[(triton.cdiv(meta.size(0) * k, 256),)](
                meta, source_to_recv, reverse, gather, meta.size(0), k, 256
            )
        owner_dy = torch.index_select(recv, 0, gather)
        dh, dw2 = _linear_backward(owner_dy, y, w2, ctx.counts)
        dz, dp = torch.empty_like(z), torch.empty_like(p)
        if x.size(0):
            width = y.size(1)
            _activation_grad[(x.size(0),)](
                dh, z, p, raw, dz, dp, width, triton.next_power_of_2(width)
            )
        partial, dw1 = _linear_backward(dz, x, w1, ctx.counts)
        reduced = torch.empty_like(recv)
        rdp = dp.new_empty((recv_count, k))
        if recv_count:
            _merge[(recv_count, triton.cdiv(dy.size(1), 256))](
                partial, reverse, reduced, dy.size(1), 256, k
            )
            _pack_dp[(triton.cdiv(reverse.numel(), 256),)](dp, reverse, rdp, reverse.numel(), 256)
        dx, dp_src, _ = base.buffer.combine(reduced, handle, topk_weights=rdp)
        return dx, None, dp_src, None, *dw1, *dw2


def _require_saved_block(out, name):
    """Check for the routed node below the shared and latent output operators."""
    pending = [out.grad_fn]
    seen = set()
    saved = False
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        if type(node).__name__ == "_TrainBackward":
            saved = True
            break
        seen.add(node)
        pending.extend(parent for parent, _ in node.next_functions)
    all_saved = torch.tensor(saved, dtype=torch.int32, device=out.device)
    dist.all_reduce(all_saved, op=dist.ReduceOp.MIN)
    if not all_saved.item():
        raise RuntimeError(
            f"{name} requires routed saved activations with --reference saved. "
            "Use --reference rtc to allow a supported fallback."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-recompute",
        action="store_true",
        help="Also time the previous MegaMoE training path",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Collect backward kernel counts outside the timed loop",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=3584)
    parser.add_argument("--intermediate", type=int, default=3072)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--local-experts", type=int, default=8)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--shared-intermediate", type=int, default=0)
    parser.add_argument("--shared-gate", action="store_true")
    parser.add_argument("--fuse-shared-gemm", action="store_true",
                        help="Also compare shared/routed projections in the same FP8 kernel")
    parser.add_argument("--latent-hidden", type=int, default=0)
    parser.add_argument("--activation", choices=("silu", "situ"), default="silu")
    parser.add_argument("--compute", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument(
        "--prequantize-weights", action="store_true",
        help="Prepare native FP8 weights once outside F+B timing; report refresh separately",
    )
    parser.add_argument(
        "--native-fp8",
        action="store_true",
        help="Compare native saved-activation BF16 and FP8 without an external backend",
    )
    parser.add_argument(
        "--reference",
        choices=("saved", "rtc"),
        default="saved",
        help="Require routed saved activations, or allow the public RTC fallback",
    )
    parser.add_argument(
        "--relative-l2-tolerance",
        type=float,
        default=0.012,
        help="Report and enforce this output/gradient bound; FP8 is a precision tradeoff",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[1073],
        help="Cycle these balanced routes between rounds",
    )
    args = parser.parse_args()
    if args.prequantize_weights and not (args.native_fp8 or args.compute == "fp8"):
        parser.error("--prequantize-weights requires native FP8")
    block = (args.shared_intermediate > 0 or args.latent_hidden > 0
             or args.activation != "silu" or args.compute != "bf16")
    if block and args.compute != "fp8":
        parser.error("Shared/latent FP8 training requires --compute fp8")
    if block and (args.native_fp8 or args.include_recompute):
        parser.error("Shared/latent block comparison uses --compute and native serial/fused controls")
    if args.shared_intermediate < 0 or args.latent_hidden < 0 or (args.shared_gate and not args.shared_intermediate):
        parser.error("Expected nonnegative shared/latent widths; shared gate needs a shared expert")
    if args.fuse_shared_gemm and (not args.shared_intermediate
                                  or args.compute != "fp8"):
        parser.error("--fuse-shared-gemm requires shared experts and FP8 for latent experts")
    if args.warmup < 0 or args.iters < 1 or args.repeats < 1:
        parser.error("expected nonnegative warmup and positive iteration count")
    if not 0 < args.relative_l2_tolerance <= 0.1:
        parser.error("relative L2 tolerance must be in (0,0.1]")
    rank = int(os.environ["RANK"])
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.group.WORLD
    if not args.native_fp8 and not block:
        assert group.size() == 8 and args.topk == 8, "DeepEP comparison expects EP8/top-k8"
    torch.manual_seed(1500 + rank)
    h, i, t, e = args.hidden, args.intermediate, args.tokens, args.local_experts
    expert_h = args.latent_hidden or h
    w1 = [
        (torch.randn(2 * i, expert_h, device=dev) / expert_h**0.5).bfloat16().requires_grad_() for _ in range(e)
    ]
    w2 = [(torch.randn(expert_h, i, device=dev) / i**0.5).bfloat16().requires_grad_() for _ in range(e)]
    x = torch.randn(t, h, device=dev).bfloat16().requires_grad_()
    dy = torch.randn_like(x)
    batches = [routes(t, group.size() * e, args.topk, seed, rank, dev) for seed in args.seeds]
    for _, p in batches:
        p.requires_grad_()
    ids, p = batches[0]
    params = (x, p, *w1, *w2)

    def weight(rows, cols):
        return (torch.randn(rows, cols, device=dev) / cols**0.5).bfloat16().requires_grad_()

    dense = {}
    if block:
        # These parameters are replicated across EP token shards.
        with torch.random.fork_rng(devices=[dev.index]):
            torch.manual_seed(1500)
            if args.latent_hidden:
                dense.update(latent_down_weight=weight(expert_h, h), latent_up_weight=weight(h, expert_h),
                             latent_norm_weight=torch.ones(expert_h, device=dev, dtype=torch.bfloat16).requires_grad_())
            if args.shared_intermediate:
                j = args.shared_intermediate
                dense.update(shared_fc1_weight=weight(2 * j, h), shared_fc2_weight=weight(h, j))
                if args.shared_gate:
                    dense["shared_gate_weight"] = weight(1, h)
    params = (*params, *dense.values())
    fp8_weights = None
    if args.prequantize_weights:
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        # Warm the quantizer before measuring its per-weight-version refresh.
        prepared = te.quantize_mega_moe_weights(w1, w2)
        torch.cuda.synchronize()
        del prepared
        start.record()
        fp8_weights = te.quantize_mega_moe_weights(w1, w2)
        end.record()
        end.synchronize()
        elapsed = torch.tensor(start.elapsed_time(end), device=dev)
        dist.all_reduce(elapsed, dist.ReduceOp.MAX)
        if not rank:
            print("WEIGHT_PREPARATION", json.dumps(dict(
                max_rank_ms=elapsed.item(), included_in_forward_backward=False,
                refresh="after each optimizer update; reused for unchanged-weight microbatches",
            )), flush=True)

    def saved():
        out = te.bf16_mega_moe(x, ids, p, w1, w2, ep_group=group)
        if args.reference == "saved":
            assert "TrainBackward" in type(out.grad_fn).__name__
        return out

    base = None
    if block:
        def run_block(compute, overlap, fused, paired=False):
            return te.mega_moe_training(
                x, ids, p, w1, w2, ep_group=group, compute=compute, activation=args.activation,
                fp8_weights=fp8_weights if compute == "fp8" else None,
                overlap_shared=overlap, fuse_shared=fused, fuse_shared_gemm=paired, **dense,
            )
        methods = {
            "serial_" + args.compute: lambda: run_block(args.compute, False, False),
            "fused_" + args.compute: lambda: run_block(args.compute, False, True),
            "overlap_" + args.compute: lambda: run_block(args.compute, True, True),
        }
        if args.fuse_shared_gemm:
            methods.update({
                "paired_" + args.compute: lambda: run_block(args.compute, False, True, True),
                "paired_overlap_" + args.compute: lambda: run_block(args.compute, True, True, True),
            })
        if not rank:
            print("CONFIG", json.dumps(dict(ep=group.size(), hidden=h, expert_hidden=expert_h,
                intermediate=i, tokens=t, local_experts=e, topk=args.topk,
                shared_intermediate=args.shared_intermediate, shared_gate=args.shared_gate,
                activation=args.activation, compute=args.compute,
                prequantize_weights=args.prequantize_weights,
                scope="Complete native latent/shared/routed eager F+B; local replicated gradients; parameter reductions excluded")), flush=True)
    elif args.native_fp8:
        methods = {
            "native_bf16": saved,
            "native_fp8": lambda: te.fp8_mega_moe(
                x, ids, p, w1, w2, ep_group=group, fp8_weights=fp8_weights
            ),
        }
        if not rank:
            print(
                "CONFIG",
                json.dumps(
                    dict(
                        ep=group.size(),
                        hidden=h,
                        intermediate=i,
                        tokens=t,
                        local_experts=e,
                        topk=args.topk,
                        relative_l2_tolerance=args.relative_l2_tolerance,
                        scope=(
                            "public native F+B; source quantization, DW preparation and BF16 gradients included; "
                            + ("weight quantization and layouts prepared outside timing" if args.prequantize_weights
                               else "weight quantization and both layouts included")
                        ),
                    )
                ),
                flush=True,
            )
    else:
        base = Baseline(group, t, h, e, None, w1, w2, 39)
        methods = {
            "saved": saved,
            "deepep": lambda: DeepTraining.apply(x, ids, p, base, *w1, *w2),
            "deepep_expanded": lambda: DeepExpandedTraining.apply(x, ids, p, base, *w1, *w2),
        }
    if args.include_recompute:
        methods["recompute"] = lambda: _bf16_forward(x, ids, p, w1, w2, group.group_name)
    # Cross-check every implementation before accepting its samples.
    ref, paired_ref = None, None
    for name in methods:
        if not rank:
            print("CHECK", name, flush=True)
        out = methods[name]()
        torch.cuda.synchronize()
        if block and args.reference == "saved":
            _require_saved_block(out, name)
        if not rank:
            print("CHECK_BWD", name, flush=True)
        tensors = (out.detach(), *torch.autograd.grad(out, params, dy))
        torch.cuda.synchronize()
        if args.fuse_shared_gemm and name == "overlap_" + args.compute:
            paired_ref = tensors
        if name in ("paired_" + args.compute, "paired_overlap_" + args.compute):
            drift = torch.stack([(a.float() - b.float()).norm()
                                 / b.float().norm().clamp_min(1e-12)
                                 for a, b in zip(tensors, paired_ref, strict=True)])
            dist.all_reduce(drift, dist.ReduceOp.MAX)
            if not rank:
                print(f"MATCHED_{args.compute.upper()}_REL_L2", name, drift.tolist(), flush=True)
            assert torch.isfinite(drift).all() and drift.max().item() < 0.004
        if not rank:
            print("CHECK_COMPLETE", name, flush=True)
        if ref is None:
            ref = tensors
        else:
            drift = torch.stack(
                [
                    (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)
                    for a, b in zip(tensors, ref)
                ]
            )
            dist.all_reduce(drift, dist.ReduceOp.MAX)
            if not rank:
                print("REL_L2", name, drift.tolist(), flush=True)
            assert torch.isfinite(drift).all() and drift.max().item() < args.relative_l2_tolerance
    del ref, paired_ref, tensors
    if args.profile:
        out = methods[next(iter(methods))]()
        kernels, _ = profile_kernels(lambda: torch.autograd.grad(out, params, dy))
        if not rank:
            print("BWD_KERNELS", json.dumps(dict(kernels)), flush=True)
    data = {name: [] for name in methods}
    repeated = []
    a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for round_idx in range(args.repeats * (args.warmup + args.iters)):
        step = round_idx % (args.warmup + args.iters)
        ids, p = batches[round_idx % len(batches)]
        params = (x, p, *w1, *w2, *dense.values())
        order = list(methods)
        order = order[round_idx % len(methods) :] + order[: round_idx % len(methods)]
        for name in order:
            dist.barrier()
            torch.cuda.synchronize()
            a.record()
            out = methods[name]()
            b.record()
            grad = torch.autograd.grad(out, params, dy)
            c.record()
            c.synchronize()
            elapsed = torch.tensor(
                [a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c)], device=dev
            )
            dist.all_reduce(elapsed, dist.ReduceOp.MAX)
            sample = elapsed.tolist()
            if step >= args.warmup:
                data[name].append(sample)
            del grad, out
        if not rank:
            print("ROUND", round_idx, flush=True)
        if step == args.warmup + args.iters - 1:
            medians = {
                name: list(map(statistics.median, zip(*values[-args.iters :])))
                for name, values in data.items()
            }
            repeated.append(medians)
            if not rank:
                print("REPEAT_MEDIAN", json.dumps(medians), flush=True)
    if not rank:
        print(
            "MEDIAN",
            json.dumps(
                {
                    name: [statistics.median(run[name][j] for run in repeated) for j in range(3)]
                    for name in methods
                }
            ),
            flush=True,
        )
        print("SAMPLES", json.dumps(data), flush=True)
    if base is not None:
        base.buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Create a deterministic distributed CI case through the public capture entry point."""

import argparse
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import transformer_engine.pytorch as te


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/gemm"))
from mega_moe_tags import PREFIX, decode_rank, unpack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    models = {
        "qwen35-122b-a10b": (3072, 1024, 256, 8),
        "qwen35-397b-a17b": (4096, 1024, 512, 10),
        "qwen38-2.4t-a95b": (8192, 2048, 512, 10),
    }
    parser.add_argument("--model", choices=models)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--output", type=Path, help="write one complete multi-rank tag capture")
    parser.add_argument("--qwen122-tokens", type=int, choices=(1024, 4096))
    args = parser.parse_args()
    if args.qwen122_tokens:
        args.model, args.tokens = "qwen35-122b-a10b", args.qwen122_tokens
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    world, rank = dist.get_world_size(), dist.get_rank()
    h, i, experts, k = models[args.model] if args.model else (512, 256, world * 2, world)
    if not args.model and world < 2:
        raise ValueError("the distributed capture test needs at least two ranks")
    if experts % world:
        raise ValueError("the model expert count must be divisible by EP size")
    local_experts = experts // world
    t = args.tokens if args.model else (0 if rank == 0 else 2048 + rank)
    torch.manual_seed(713 + rank)
    x = torch.randn(t, h, dtype=torch.bfloat16, device=device, requires_grad=True)
    if args.model:
        # Match the benchmark's balanced, duplicate-free routing recipe.
        from benchmark_mega_moe_ep8 import routes

        ids, probs = routes(t, experts, k, 713, rank, device)
    else:
        ids = torch.randint(experts, (k, t), dtype=torch.int32, device=device).T
        probs = torch.rand(k, t, device=device).T
        ids[::7, 1] = ids[::7, 0]
        ids[::11, 0] = -1
        probs[::13, 1] = 0
    w1, w2 = [
        [
            torch.randn(shape, device=device, dtype=x.dtype).requires_grad_()
            for _ in range(local_experts)
        ]
        for shape in ((2 * i, h), (h, i))
    ]
    with patch.object(torch.cuda.nvtx, "range", wraps=torch.cuda.nvtx.range) as nvtx:
        te.bf16_mega_moe(x, ids, probs.requires_grad_(), w1, w2, ep_group=dist.group.WORLD)
    tag = nvtx.call_args.args[0]
    fields = dict(item.split(":", 1) for item in tag.removeprefix(PREFIX).split(","))
    shard = decode_rank(fields, json.loads(unpack(fields["meta"])))
    assert torch.equal(shard["ids"], ids.cpu())
    assert torch.equal(shard["probs"] == 0, probs.cpu() == 0)
    if "exact" in fields:
        assert torch.equal(shard["probs"], probs.cpu())
    if args.output:
        tags = [None] * world
        dist.all_gather_object(tags, tag)
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text("\n".join(tags) + "\n")
        dist.barrier()
    # One bad source must reach the same collective validation as its peers.
    if rank == 1:
        ids[0, 0] = world * len(w1)
    with redirect_stdout(io.StringIO()) as captured:
        try:
            te.bf16_mega_moe(x, ids, probs, w1, w2, ep_group=dist.group.WORLD)
        except ValueError as exc:
            assert "expert IDs in range or -1" in str(exc), str(exc)
        else:
            raise AssertionError(f"rank {rank} accepted an invalid distributed route")
    if rank == 1:
        assert PREFIX not in captured.getvalue()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

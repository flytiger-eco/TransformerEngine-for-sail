# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Check the two-node Qwen training capture against the kernel evidence from every rank."""

import json
import sys
from collections import defaultdict
from math import ceil
from pathlib import Path


def _panel_launches(rows):
    # The Qwen EP16 capture pads each expert independently to 256 rows.
    tiles = sum(ceil(n / 256) for n in rows)
    # Match fc1_panel, projection_panel and return_panel in mega_moe_fused.cpp.
    # The profiler records both the copy and the GEMM under the same kernel name.
    fc1 = ceil(tiles / 58)
    dh = 1 + ceil(max(0, tiles - 97) / 49)
    returns = ceil(tiles / 39)
    return 2 * fc1, 2 * returns, 2 * dh, 2 * returns


def verify(report):
    paths = report["rank_paths"]
    rows = report["rows_per_global_expert"]
    if (
        report["world"] != 16
        or report["backend"] != "megamoe"
        or not report["backward"]
        or report["autograd_node"] != "_TrainBackward"
        or sorted(p["rank"] for p in paths) != list(range(16))
        or len(rows) != 256
        or sum(rows) != 952664
    ):
        raise ValueError("expected the complete Qwen EP16 training capture")
    nodes = defaultdict(list)
    local_experts = len(rows) // report["world"]
    for path in paths:
        rank = path["rank"]
        nodes[path["node"]].append(path["local_rank"])
        fwd, bwd = path["forward"], path["backward"]
        start = rank * local_experts
        panels = _panel_launches(rows[start : start + local_experts])
        launches = (
            fwd["kernels"].get("nvte_mega_moe_fwd_pull"),
            fwd["kernels"].get("nvte_mega_moe_fwd_scatter"),
            bwd["kernels"].get("nvte_mega_moe_dgrad_pull"),
            bwd["kernels"].get("nvte_mega_moe_dgrad_scatter"),
        )
        if (
            fwd["collectives"]
            or bwd["collectives"]
            or launches not in ((1, 1, 1, 1), panels)
            or bwd["kernels"].get("nvte_mega_moe_tensor_wgrad") != 2
        ):
            raise ValueError(f"rank {rank}: unexpected forward/backward path: {path}")
    if len(nodes) != 2 or any(sorted(ranks) != list(range(8)) for ranks in nodes.values()):
        raise ValueError(
            f"expected two physical nodes with local devices 0..7 on each: {dict(nodes)}"
        )


if __name__ == "__main__":
    verify(json.loads(Path(sys.argv[1]).read_text()))
    print("Verified fused Qwen EP16 forward and backward on 2 x 8 PPUs.")

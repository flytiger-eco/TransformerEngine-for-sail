# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Replay BF16, fresh/prepared FP8 and DeepEP in forward and reverse order."""

from copy import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/gemm"))
from replay_mega_moe import parse_args, run_replays


def main():
    out, name = Path(sys.argv[1]), sys.argv[2]
    common = parse_args(sys.argv[3:])
    cases = []
    arms = ("head", "fp8", "fp8-prepared", "deepep")
    for sweep, order in enumerate((arms, arms[::-1])):
        for arm in order:
            args = copy(common)
            args.backend = "deepep" if arm == "deepep" else "megamoe"
            args.compute = "fp8" if arm.startswith("fp8") else "bf16"
            args.prequantize_weights = arm == "fp8-prepared"
            args.expect_ep8_training = common.expect_ep8_training and arm.startswith("fp8")
            args.profile_stages = sweep == 0 and args.compute == "bf16"
            args.output = out / arm / f"{name}-{sweep}.json"
            cases.append(args)
    run_replays(cases)


if __name__ == "__main__":
    main()

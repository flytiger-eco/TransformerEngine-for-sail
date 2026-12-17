# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run the SAIL transport checks on a single eight-device host."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch


def test_sail_ep8():
    """Skip unsupported builds and fail if any eligible worker fails or hangs."""
    if torch.cuda.device_count() < 8:
        pytest.skip("SAIL EP8 requires eight visible devices")

    from transformer_engine.pytorch.ep import FusedMoETransport

    if not FusedMoETransport.is_supported(
        device="cuda", num_experts=256, top_k=8, hidden_size=2048, dtype=torch.bfloat16, ep_size=8
    ):
        pytest.skip("SAIL EP8 is unavailable on this build or device")
    if not all(
        torch.cuda.get_device_capability(i) == (8, 9)
        and torch.cuda.get_device_name(i).startswith("ZW-")
        for i in range(8)
    ):
        pytest.skip("SAIL EP8 requires eight supported PPUs")
    if not all(
        torch.cuda.can_device_access_peer(i, j) for i in range(8) for j in range(8) if i != j
    ):
        pytest.skip("SAIL EP8 requires full peer access")

    worker = Path(__file__).with_name("run_sail_ep8.py")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=8",
            str(worker),
        ],
        check=True,
        timeout=300,
    )

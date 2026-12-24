# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""CPU checks for the EP32 communication calibration in the K3 replay."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/gemm"))
from k3_routes import LOCAL, route_metrics, route_signature, routes


@pytest.mark.parametrize("rank", [0, 11, 20, 31])
def test_fixed_preserves_virtual_tokens(rank):
    # Cross a generation block boundary and exercise all four source hosts.
    virtual, probs = routes(64, rank, 513, fixed=True)
    ids, weights = routes(32, rank, 513, fixed=True, calibrated=True)
    assert ids.shape == weights.shape == (513, 16)
    assert ids.dtype == np.int32 and weights.dtype == np.float32
    assert ids.min() >= 0 and ids.max() < 448
    np.testing.assert_array_equal(weights, probs)
    np.testing.assert_array_equal(ids % LOCAL, virtual % LOCAL)
    src, dst = virtual // LOCAL, ids // LOCAL
    local = src // 8 == rank // 8
    np.testing.assert_array_equal(src[local], dst[local])
    assert np.all(dst[~local] // 8 != rank // 8)
    # Two slots share a physical owner iff they shared a virtual owner.
    np.testing.assert_array_equal(
        src[:, :, None] == src[:, None, :], dst[:, :, None] == dst[:, None, :]
    )


def test_scaled_control_preserves_traffic():
    rank = 13
    fixed, p = routes(32, rank, 512, fixed=True, calibrated=True)
    scaled, q = routes(32, rank, 512, fixed=False, calibrated=True)
    assert scaled.shape == q.shape == (1024, 8)
    assert scaled.min() >= 0 and scaled.max() < 448
    np.testing.assert_allclose(q.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(
        np.sort(scaled.reshape(-1, 16) % LOCAL, axis=1), np.sort(fixed % LOCAL, axis=1)
    )
    assert route_signature(fixed, p, rank)[1] == route_signature(scaled, q, rank)[1]


def test_traffic_counts_remote_and_cross_host_separately():
    # Source 0 has one same-host peer and two slots for rank 8 on another host.
    ids = np.array([[0, 14, 112, 113], [112, 14, 15, 16]], dtype=np.int32)
    signature = route_signature(ids, np.full(ids.shape, 0.25, dtype=np.float32), 0)
    metrics = route_metrics([signature], ids.size, hidden=3584)
    assert (metrics["cross_slots"], metrics["unique_cross"]) == (3, 2)
    assert metrics["cross_node_pct"] == 100 * 3 / 8
    assert metrics["repeat_remote_pct"] == pytest.approx(100 * (1 - 4 / 7))
    assert metrics["cross_payload_gib_per_rank"] == (2 + 3) * 4 * 3584 / 2**30


def test_calibration_rejects_ep16():
    with pytest.raises(ValueError, match="EP32"):
        routes(16, 0, 512, fixed=True, calibrated=True)

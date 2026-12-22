# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""CPU tests for the EP64 routing model."""

import numpy as np
import pytest

from ep64_routes import LOCAL, TOP, _ep8, _ep32, audit, counts, routes


@pytest.mark.parametrize("rank", [0, 9, 18, 31])
def test_same_destinations_per_token(rank):
    physical, prob, virtual = routes(32, rank, 515)
    native, expected, _ = routes(64, rank, 515)
    np.testing.assert_array_equal(virtual, native)
    np.testing.assert_array_equal(prob, expected)
    np.testing.assert_allclose(prob.sum(1), 1, rtol=1e-6)
    np.testing.assert_array_equal(counts(physical, rank), counts(virtual, rank))
    np.testing.assert_array_equal(physical % LOCAL, virtual % LOCAL)
    home = virtual // (8 * LOCAL) == rank // 8
    np.testing.assert_array_equal(physical[home], virtual[home])
    for group in (physical, virtual):
        assert np.diff(np.sort(group, axis=1)).min() > 0
    actual, original = physical // LOCAL, virtual // LOCAL
    np.testing.assert_array_equal(
        actual[:, :, None] == actual[:, None, :],
        original[:, :, None] == original[:, None, :],
    )


def test_all_remote_and_repeated_remote():
    owners = np.array([list(range(32, 48)), [32, 42] * 8])
    mapped = _ep32(owners, 2, np.random.default_rng(0))
    assert (mapped < 32).all() and (mapped // 8 != 2).all()
    assert len(np.unique(mapped[0])) == TOP
    assert len(np.unique(mapped[1])) == 2
    np.testing.assert_array_equal(mapped[1, :2], mapped[1, -2:])


def test_one_card_per_host_preserves_slots():
    ids, _, virtual = routes(8, 7, 513)
    np.testing.assert_array_equal(ids // LOCAL, virtual // (8 * LOCAL))
    assert np.diff(np.sort(ids, axis=1)).min() > 0
    with pytest.raises(ValueError, match="More than 14"):
        _ep8(np.arange(TOP).reshape(1, TOP))


@pytest.mark.parametrize("world", [8, 32])
@pytest.mark.parametrize("calibrated", [True, False])
def test_load_and_repeatability(world, calibrated):
    result = audit(world, 101, 73, calibrated)
    assert result == audit(world, 101, 73, calibrated)
    assert sum(result["rank_rows"]) == world * TOP * 101
    assert result["mpe"] == TOP * 101 / LOCAL
    assert all(v % 256 == 0 for v in result["padded_rows"])
    if world == 8:
        assert not result["physical"]["cross"]
    elif calibrated:
        assert result["physical"] == result["before"]

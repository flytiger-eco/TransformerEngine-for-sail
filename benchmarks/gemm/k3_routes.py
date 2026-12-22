# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Seeded K3 routes and traffic accounting for the multi-node replay."""

import hashlib

import numpy as np


LOCAL, SEED = 14, 73
PER_HOST = 8


def _pack_top8(top):
    """Split each top-16 row into two rows, keeping repeated owners together when possible."""
    owners = top // LOCAL
    size = (owners[:, :, None] == owners[:, None, :]).sum(axis=2)
    # Pack largest groups first, breaking ties by virtual rank and then slot.
    order = np.argsort(64 * (16 - size) + owners, axis=1, kind="stable")
    owners = np.take_along_axis(owners, order, axis=1)
    size = np.take_along_axis(size, order, axis=1)
    packed = np.empty_like(top)
    rows = np.arange(len(top))
    free = np.full((len(top), 2), 8)
    group = np.zeros(len(top), dtype=int)
    for i in range(16):
        fits = free >= size[:, i, None]
        # If neither row fits the full group, start in the row with more space.
        dest = np.where(fits.any(axis=1), fits.argmax(axis=1), free.argmax(axis=1))
        if i:
            keep = (owners[:, i] == owners[:, i - 1]) & (free[rows, group] > 0)
            dest = np.where(keep, group, dest)
        group = dest
        packed[rows, (group + 1) * 8 - free[rows, group]] = top[rows, order[:, i]]
        free[rows, group] -= 1
    return packed


def _map_ep32(top, rank, rng):
    """Map each distinct off-host owner in a token to a distinct one of 24 peers."""
    # Top-8 is already grouped by owner. Sort top-16 temporarily to enumerate
    # owners, then undo the sort so each slot keeps its original probability.
    fixed = top.shape[1] == 16
    if fixed:
        order = np.argsort(top // LOCAL, axis=1, kind="stable")
        top = np.take_along_axis(top, order, axis=1)
    owners = top // LOCAL
    host = rank // PER_HOST
    cross = owners // PER_HOST != host
    first = cross.copy()
    first[:, 1:] &= owners[:, 1:] != owners[:, :-1]
    index = np.maximum(first.cumsum(axis=1) - 1, 0)
    peers = np.argsort(rng.random((len(top), 32 - PER_HOST)), axis=1)
    peers += PER_HOST * (peers >= host * PER_HOST)
    mapped = np.where(cross, np.take_along_axis(peers, index, axis=1), owners)
    ids = mapped * LOCAL + top % LOCAL
    if fixed:
        restored = np.empty_like(ids)
        np.put_along_axis(restored, order, ids, axis=1)
        return restored
    return ids


def routes(world, rank, target, fixed, calibrated=False):
    """Preserve 16 * target slots per source, optionally starting from EP64 logits."""
    if calibrated and world != 32:
        raise ValueError("Calibrated routing requires EP32 with eight ranks per host")
    topk = 16 if fixed else world // 4
    tokens = 16 * target // topk
    experts = (64 if calibrated else world) * LOCAL
    k = 16 if calibrated else topk
    n = target if calibrated else tokens
    rng = np.random.default_rng([SEED + n, rank, experts, k])
    if calibrated:
        fold = np.random.default_rng([SEED + target, rank, world, 441])
    ids = np.empty((n, k), dtype=np.int32)
    scores = np.empty_like(ids, dtype=np.float32)
    for start in range(0, n, 512):
        rows = slice(start, start + 512)
        logits = rng.standard_normal((min(512, n - start), experts), dtype=np.float32)
        top = np.argpartition(-logits, k - 1, axis=1)[:, :k]
        if calibrated and not fixed:
            top = _pack_top8(top)
        scores[rows] = np.take_along_axis(logits, top, axis=1)
        if calibrated:
            top = _map_ep32(top.reshape(-1, topk), rank, fold).reshape(-1, k)
        ids[rows] = top
    weights = 1.0 / (1.0 + np.exp(-scores.reshape(tokens, topk)))
    return ids.reshape(tokens, topk), weights / weights.sum(axis=1, keepdims=True)


def route_signature(ids, weights, rank):
    """Count remote slots and unique (source token, destination rank) pairs."""
    owners = np.sort(ids // LOCAL, axis=1)
    first = np.ones_like(owners, dtype=bool)
    first[:, 1:] = owners[:, 1:] != owners[:, :-1]
    remote = owners != rank
    cross = owners // PER_HOST != rank // PER_HOST
    digest = hashlib.sha256(ids)
    digest.update(weights)
    return digest.digest(), (
        remote.sum(),
        cross.sum(),
        (remote & first).sum(),
        (cross & first).sum(),
    )


def route_metrics(signatures, slots_per_rank, hidden):
    """Summarize counts across sources before taking ratios or estimating BF16 bytes."""
    digests, counts = zip(*signatures)
    remote, cross, unique_remote, unique_cross = np.sum(counts, axis=0).tolist()
    world = len(signatures)
    slots = world * slots_per_rank
    return {
        "route_sha": hashlib.sha256(b"".join(digests)).hexdigest(),
        "cross_slots": cross,
        "unique_cross": unique_cross,
        "cross_node_pct": 100 * cross / slots,
        "repeat_remote_pct": 100 * (1 - unique_remote / remote) if remote else 0.0,
        # X and dY are pulled once per owner. Y and dX return once per slot.
        "cross_payload_gib_per_rank": (unique_cross + cross) * 2 * hidden * 2 / world / 2**30,
    }

# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Fixed-T, fixed-K synthetic EP64 workloads. No accelerator dependency."""

import argparse
import hashlib
import json

import numpy as np


LOCAL = 14
TOP = 16


def _ep32(owners, host, rng):
    # A fresh injective map per token. Repeated virtual owners keep one destination.
    order = np.argsort(owners, axis=1, kind="stable")
    sorted_ids = np.take_along_axis(owners, order, axis=1)
    far = sorted_ids // 8 != host
    new = far.copy()
    new[:, 1:] &= sorted_ids[:, 1:] != sorted_ids[:, :-1]
    index = np.maximum(new.cumsum(1) - 1, 0)
    peers = np.argsort(rng.random((len(owners), 24)), axis=1)[:, :TOP]
    peers += (peers >= 8 * host) * 8
    mapped = np.where(far, np.take_along_axis(peers, index, axis=1), sorted_ids)
    result = np.empty_like(owners)
    np.put_along_axis(result, order, mapped, axis=1)
    if not np.array_equal(
        owners[:, :, None] == owners[:, None, :], result[:, :, None] == result[:, None, :]
    ):
        raise AssertionError("A virtual owner was split or merged")
    return result


def _ep8(ids):
    # Each physical card represents a host. Reserve the first occurrence of
    # every local ID, then resolve collisions within that host without drops.
    owner = ids // (8 * LOCAL)
    slot = ids % LOCAL
    physical = owner * LOCAL + slot
    duplicate = np.tril(physical[:, :, None] == physical[:, None, :], -1).any(2)
    for row, col in zip(*np.nonzero(duplicate)):
        home = owner[row, col]
        used = set(slot[row, owner[row] == home])
        if len(used) == LOCAL:
            raise ValueError("More than 14 distinct experts on one virtual host for a token")
        while slot[row, col] in used:
            slot[row, col] = (slot[row, col] + 1) % LOCAL
    return owner * LOCAL + slot


def routes(world, rank, tokens, seed=73, calibrated=True):
    """Return physical expert IDs, unchanged probabilities and pre-fold IDs."""
    if world not in (8, 32, 64) or not 0 <= rank < world or tokens <= 0:
        raise ValueError("Expected EP8, EP32 or EP64 and a valid rank and token count")
    count = 896 if calibrated else world * LOCAL
    virtual_rank = rank * 8 if world == 8 and calibrated else rank
    scores = np.random.default_rng([seed + tokens, virtual_rank, count, TOP])
    mapping = np.random.default_rng([seed + tokens, rank, world, 441])
    ids = np.empty((tokens, TOP), dtype=np.int32)
    prob = np.empty_like(ids, dtype=np.float32)
    original = np.empty_like(ids)
    for start in range(0, tokens, 512):
        block = slice(start, start + 512)
        values = scores.standard_normal((len(ids[block]), count), dtype=np.float32)
        top = np.argpartition(-values, TOP - 1, axis=1)[:, :TOP]
        original[block] = top
        prob[block] = np.take_along_axis(values, top, axis=1)
        if calibrated and world == 32:
            owner = _ep32(top // LOCAL, rank // 8, mapping)
            ids[block] = owner * LOCAL + top % LOCAL
        elif calibrated and world == 8:
            ids[block] = _ep8(top)
        else:
            ids[block] = top
    if ids.min() < 0 or ids.max() >= world * LOCAL or not np.diff(np.sort(ids, axis=1)).all():
        raise AssertionError("Invalid or repeated physical expert")
    if calibrated:
        far = original // (8 * LOCAL) != virtual_rank // 8
        actual = ids // LOCAL != rank if world == 8 else ids // (8 * LOCAL) != rank // 8
        if not np.array_equal(actual, far):
            raise AssertionError("Changed destination locality")
        if world != 8 and (
            not np.array_equal(ids % LOCAL, original % LOCAL)
            or not np.array_equal(ids // LOCAL == rank, original // LOCAL == rank)
        ):
            raise AssertionError("Changed local expert or self assignment")
    prob = 1.0 / (1.0 + np.exp(-prob))
    prob /= prob.sum(1, keepdims=True)
    return ids, prob, original


def counts(ids, rank):
    owners = np.sort(ids // LOCAL, axis=1)
    unique = np.ones_like(owners, dtype=bool)
    unique[:, 1:] = owners[:, 1:] != owners[:, :-1]
    remote, cross = owners != rank, owners // 8 != rank // 8
    return np.array([remote.sum(), (unique & remote).sum(), cross.sum(), (unique & cross).sum()])


def audit(world, tokens, seed, calibrated):
    total = world * tokens * TOP
    hist = np.zeros(world * LOCAL, dtype=np.int64)
    stats = np.zeros((2, 4), dtype=np.int64)
    digest = hashlib.sha256()
    for rank in range(world):
        ids, prob, original = routes(world, rank, tokens, seed, calibrated)
        hist += np.bincount(ids.ravel(), minlength=len(hist))
        stats[0] += counts(ids, rank)
        stats[1] += counts(original, 8 * rank if world == 8 and calibrated else rank)
        src = hashlib.sha256(ids)
        src.update(prob)
        digest.update(src.digest())

    def describe(row):
        remote, unique, cross, distinct = map(int, row)
        return dict(
            remote=remote,
            unique_remote=unique,
            cross=cross,
            unique_cross=distinct,
            remote_pct=100 * remote / total,
            cross_pct=100 * cross / total,
            repeat_pct=100 * (remote - unique) / max(remote, 1),
        )

    return dict(
        world=world,
        tokens=tokens,
        seed=seed,
        calibrated=calibrated,
        topk=TOP,
        physical=describe(stats[0]),
        before=describe(stats[1]),
        mpe=float(hist.mean()),
        rank_rows=hist.reshape(world, LOCAL).sum(1).tolist(),
        padded_rows=(((hist + 255) // 256 * 256).reshape(world, LOCAL).sum(1)).tolist(),
        expert_rows=hist.tolist(),
        route_sha=digest.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 8192])
    parser.add_argument("--world", type=int, nargs="+", default=[8, 32])
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    for ep in args.world:
        for length in args.tokens:
            for calibrated in [False, True]:
                print(json.dumps(audit(ep, length, args.seed, calibrated)), flush=True)

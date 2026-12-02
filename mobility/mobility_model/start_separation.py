# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimum spacing between the start positions of the actors of a batch.

Every engine that places procedural actors draws their starts from a pool of
candidate points (RRT clear points, SUMO departure positions). Two actors that
start on top of each other are one position to the radio simulation, so the
pools are subsampled with a minimum distance between the kept starts, and the
generated users are checked once more after all engines have run.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# Minimum distance (metres) between the start positions of two actors of a batch.
MIN_START_SEPARATION_M = 2.0

# Greedy passes tried, each in a fresh random order, before accepting starts
# closer than the minimum: one pass can keep a candidate that blocks a
# separated set (the middle of three points in a row rejects both ends).
_SELECTION_ATTEMPTS = 8


def select_separated_starts(
    starts: NDArray[np.float64],
    k: int,
    min_separation: float,
    rng: np.random.Generator,
    occupied: NDArray[np.float64] | None = None,
) -> NDArray[np.intp]:
    """Return indices of up to ``k`` candidates whose starts are ``min_separation`` apart.

    Distances are taken over all columns of ``starts`` (2 for a plane, 3 for
    space), in the units of ``starts``. Candidates are visited in random order
    and kept when they clear every start kept so far and every position in
    ``occupied`` (same columns and units: the starts of actors placed before
    this selection, such as manual users). Rows with NaN cannot be checked and
    are used last. When fewer than ``k`` candidates clear the spacing, the
    remaining slots are filled farthest-first from the rest, so the requested
    count is still delivered with the best separation the candidates allow.
    """
    n = len(starts)
    k = min(k, n)
    if k <= 0:
        return np.empty(0, dtype=np.intp)
    valid = np.all(np.isfinite(starts), axis=1)
    taken_pts = _finite_rows(occupied, starts.shape[1])
    # candidates that clear every occupied position; the others are left to
    # the farthest-first fill
    clear = valid.copy()
    if len(taken_pts) and valid.any():
        d_taken = np.linalg.norm(starts[valid][:, None, :] - taken_pts[None, :, :], axis=-1)
        clear[valid] = d_taken.min(axis=1) >= min_separation

    kept: list[int] = []
    order = rng.permutation(n)
    attempt_order = order
    for _ in range(_SELECTION_ATTEMPTS):
        attempt = _greedy_pass(starts, attempt_order[clear[attempt_order]], k, min_separation)
        if len(attempt) == k:
            return np.asarray(attempt, dtype=np.intp)
        if len(attempt) > len(kept):
            kept, order = attempt, attempt_order
        attempt_order = rng.permutation(n)

    taken = np.zeros(n, dtype=bool)
    taken[kept] = True
    rest = order[valid[order] & ~taken[order]]
    anchors = np.concatenate([starts[kept], taken_pts])
    if len(anchors) and len(rest):
        min_d = np.linalg.norm(starts[rest][:, None, :] - anchors[None, :, :], axis=-1).min(axis=1)
    else:
        min_d = np.full(len(rest), np.inf)
    while len(kept) < k and len(rest):
        j = int(np.argmax(min_d))
        idx = int(rest[j])
        kept.append(idx)
        rest = np.delete(rest, j)
        min_d = np.delete(min_d, j)
        if len(rest):
            min_d = np.minimum(min_d, np.linalg.norm(starts[rest] - starts[idx], axis=1))

    unknown = order[~valid[order]]
    kept.extend(int(i) for i in unknown[: k - len(kept)])
    return np.asarray(kept, dtype=np.intp)


def _finite_rows(points: NDArray[np.float64] | None, dim: int) -> NDArray[np.float64]:
    """Return ``points`` as a (m, dim) array without NaN rows; empty when None."""
    if points is None:
        return np.empty((0, dim))
    pts = np.asarray(points, dtype=np.float64).reshape(-1, dim)
    return pts[np.all(np.isfinite(pts), axis=1)]


def _greedy_pass(
    starts: NDArray[np.float64],
    order: NDArray[np.intp],
    k: int,
    min_separation: float,
) -> list[int]:
    """Visit ``order`` and keep each candidate that clears every kept start, up to ``k``."""
    kept: list[int] = []
    for idx in order:
        if kept and np.linalg.norm(starts[kept] - starts[idx], axis=1).min() < min_separation:
            continue
        kept.append(int(idx))
        if len(kept) == k:
            break
    return kept


def close_pairs(points: NDArray[np.float64], min_separation: float) -> NDArray[np.intp]:
    """Return the index pairs (i < j) of points closer than ``min_separation``.

    Rows with NaN never pair. The result has shape (m, 2), ordered by i then j.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return np.empty((0, 2), dtype=np.intp)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    i, j = np.triu_indices(len(pts), 1)
    close = d[i, j] < min_separation
    return np.column_stack((i[close], j[close])).astype(np.intp)


def count_close_pairs(points: NDArray[np.float64], min_separation: float) -> int:
    """Count the point pairs closer than ``min_separation`` (NaN rows never count)."""
    return int(len(close_pairs(points, min_separation)))

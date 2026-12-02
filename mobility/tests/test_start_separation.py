# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start spacing shared by the engines and the pipeline-wide check (numpy only, no GPU)."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from mobility_model.config import MobilityParams
from mobility_model.engines.rrt.rrt_engine import (
    _occupied_per_batch,
    _placed_starts,
    _select_starts,
    _start_pool,
    _with_trajectory_starts,
)
from mobility_model.manager import MobilityManager, _batch_starts
from mobility_model.model import SMP, WP, Batch, MobilityUser
from mobility_model.start_separation import (
    MIN_START_SEPARATION_M,
    close_pairs,
    count_close_pairs,
    select_separated_starts,
)

SCALE = 100.0  # centimetre map


def _pairwise_min(points: np.ndarray) -> float:
    """Smallest distance between two distinct rows of ``points``."""
    d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    return float(d[np.triu_indices(len(points), 1)].min())


def _pool(rng: np.random.Generator, zone_m: float, n: int = 2048) -> np.ndarray:
    """Clear points of a flat square zone, in stage units (centimetres)."""
    xy = rng.uniform(-zone_m / 2, zone_m / 2, size=(n, 2)) * SCALE
    return np.column_stack((xy, np.zeros(n)))


def test_close_pairs_lists_each_close_pair_once() -> None:
    """Pairs are reported once as (i, j) with i < j; NaN rows never pair."""
    points = np.array(
        [[0.0, 0.0], [0.5, 0.0], [10.0, 0.0], [10.0, 1.5], [30.0, 0.0], [np.nan, 0.0]]
    )
    pairs = close_pairs(points, MIN_START_SEPARATION_M)
    assert pairs.tolist() == [[0, 1], [2, 3]]
    assert count_close_pairs(points, MIN_START_SEPARATION_M) == 2
    assert count_close_pairs(points[:1], MIN_START_SEPARATION_M) == 0


@pytest.mark.parametrize("seed", range(12))
def test_select_retries_when_one_greedy_pass_blocks_a_separated_set(seed: int) -> None:
    """Keeping the middle of three points in a row rejects both ends; a retry finds them."""
    starts = np.array([[0.0, 0.0], [1.5, 0.0], [3.0, 0.0]])
    keep = select_separated_starts(starts, 2, MIN_START_SEPARATION_M, np.random.default_rng(seed))
    assert sorted(keep.tolist()) == [0, 2]


def test_select_keeps_clear_of_occupied_positions() -> None:
    """Candidates next to an actor placed earlier are not kept while separated ones remain."""
    starts = np.column_stack((np.arange(21, dtype=float), np.zeros(21)))  # 1 m line
    occupied = np.array([[5.0, 0.0], [np.nan, 0.0]])
    keep = select_separated_starts(
        starts, 6, MIN_START_SEPARATION_M, np.random.default_rng(0), occupied
    )
    assert len(keep) == 6
    assert _pairwise_min(starts[keep]) >= MIN_START_SEPARATION_M
    assert np.abs(starts[keep, 0] - 5.0).min() >= MIN_START_SEPARATION_M


def test_select_still_delivers_the_count_when_occupied_blocks_the_pool() -> None:
    """Every candidate next to an occupied position: the count is still delivered."""
    starts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    keep = select_separated_starts(
        starts, 3, MIN_START_SEPARATION_M, np.random.default_rng(0), np.array([[1.0, 0.0]])
    )
    assert sorted(keep.tolist()) == [0, 1, 2]


def test_select_ignores_an_empty_occupied_set() -> None:
    """No occupied positions, as None or as an empty array, gives the same selection."""
    starts = _pool(np.random.default_rng(2), 100.0)[:, :2]
    a = select_separated_starts(starts, 40, 200.0, np.random.default_rng(1))
    b = select_separated_starts(starts, 40, 200.0, np.random.default_rng(1), np.empty((0, 2)))
    assert a.tolist() == b.tolist()


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("zone_m, num_actors", [(200.0, 100), (300.0, 200)])
def test_rrt_starts_are_separated_when_the_pool_allows(
    seed: int, zone_m: float, num_actors: int
) -> None:
    """Small zones with many actors: every pair of starts is still 2 m apart."""
    rng = np.random.default_rng(seed)
    pool = _pool(rng, zone_m)
    keep = _select_starts(pool, num_actors, SCALE, rng)
    assert len(keep) == num_actors
    assert len(set(keep.tolist())) == num_actors
    assert _pairwise_min(pool[keep]) >= MIN_START_SEPARATION_M * SCALE


def test_rrt_starts_fall_back_and_warn_when_the_pool_is_too_small(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Too few separable points: the count is delivered, with a warning; surplus actors share."""
    rng = np.random.default_rng(0)
    pool = np.column_stack((np.arange(10) * 100.0, np.zeros(10), np.zeros(10)))  # 1 m grid
    with caplog.at_level(logging.WARNING):
        keep = _select_starts(pool, 10, SCALE, rng)
    assert sorted(keep.tolist()) == list(range(10))
    assert any("separated starts" in r.message for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        keep = _select_starts(pool, 15, SCALE, rng)
    assert len(keep) == 15
    assert set(keep.tolist()) == set(range(10))
    assert any("share start points" in r.message for r in caplog.records)

    # the surplus is spread over the points: no point is reused twice
    # while another has not been reused at all
    counts = np.bincount(_select_starts(pool, 27, SCALE, rng), minlength=10)
    assert counts.sum() == 27 and counts.min() == 2 and counts.max() == 3


def test_rrt_start_pool_is_topped_up_when_short() -> None:
    """Few distinct clear points: the sampler is run again until there are two per actor."""
    rng = np.random.default_rng(0)
    five = np.column_stack((np.arange(5) * 1000.0, np.zeros(5), np.zeros(5)))
    clear_points = five[rng.choice(5, 2048)]  # resampled with replacement, as the samplers do
    calls: list[int] = []

    def sample_more(n: int) -> np.ndarray:
        """Fresh uniform points, recording the requested count."""
        calls.append(n)
        return _pool(rng, 300.0, n)

    pool = _start_pool(clear_points, 100, sample_more)
    assert calls == [4096]
    assert len(pool) >= 200
    assert len(_start_pool(clear_points, 100, None)) == 5
    assert len(_start_pool(_pool(rng, 300.0), 100, sample_more)) == 2048
    assert calls == [4096]


def test_rrt_procedural_starts_keep_clear_of_placed_actors() -> None:
    """Starts stay 2 m away from the starts of the manual users placed before them."""
    rng = np.random.default_rng(5)
    pool = _pool(rng, 200.0)
    placed = pool[:20] + np.array([30.0, 0.0, 0.0])  # 0.3 m from twenty pool points
    keep = _select_starts(pool, 100, SCALE, rng, placed)
    assert len(keep) == 100
    d = np.linalg.norm(pool[keep][:, None, :] - placed[None, :, :], axis=-1)
    assert d.min() >= MIN_START_SEPARATION_M * SCALE
    assert _pairwise_min(pool[keep]) >= MIN_START_SEPARATION_M * SCALE


def test_placed_starts_take_routed_rows_and_authored_waypoints() -> None:
    """Routed manual actors contribute their first route row, others their first waypoint."""
    path = np.zeros((3, WP.WIDTH))
    path[0, WP.XYZ] = (1.0, 2.0, 3.0)
    wps = np.zeros((2, WP.WIDTH))
    wps[0, WP.XYZ] = (4.0, 5.0, 6.0)
    user = MobilityUser(user_id=9, batches=[Batch(samples=np.zeros((0, 10)), waypoints=wps)])
    assert _placed_starts([(0, 1, path)], [user]).tolist() == [[1, 2, 3], [4, 5, 6]]
    assert _placed_starts([], []).shape == (0, 3)


def test_with_trajectory_starts_adds_each_route_start_to_its_batch() -> None:
    """The first row of every routed trajectory joins the occupied set of its batch."""
    path = np.zeros((2, WP.WIDTH))
    path[0, WP.XYZ] = (7.0, 8.0, 9.0)
    occupied = [np.empty((0, 3)), np.array([[1.0, 1.0, 0.0]])]
    taken = _with_trajectory_starts(occupied, [(1, 5, path), (3, 6, path)])
    assert taken[0].shape == (0, 3)
    assert taken[1].tolist() == [[1.0, 1.0, 0.0], [7.0, 8.0, 9.0]]
    assert occupied[1].shape == (1, 3)  # the input is left alone


def test_occupied_per_batch_joins_manual_and_earlier_engine_starts() -> None:
    """Each batch gets the manual starts plus its earlier starts; a missing batch, manual only."""
    manual = np.array([[1.0, 1.0, 0.0]])
    placed = [np.array([[5.0, 5.0, 0.0]])]
    occupied = _occupied_per_batch(manual, placed, 2)
    assert occupied[0].tolist() == [[1.0, 1.0, 0.0], [5.0, 5.0, 0.0]]
    assert occupied[1].tolist() == [[1.0, 1.0, 0.0]]
    assert [o.shape for o in _occupied_per_batch(np.empty((0, 3)), [], 2)] == [(0, 3), (0, 3)]


def test_batch_starts_collects_the_first_sample_of_every_user_per_batch() -> None:
    """One (m, 3) array per batch, in stage units; users without that batch are left out."""
    users = [_user(1, (0.0, 0.0, 0.0), batches=2), _user(2, (3.0, 0.0, 0.0))]
    starts = _batch_starts(users, 2)
    assert [s.shape for s in starts] == [(2, 3), (1, 3)]
    assert starts[0].tolist() == [[0.0, 0.0, 0.0], [300.0, 0.0, 0.0]]
    assert _batch_starts([], 1)[0].shape == (0, 3)


def test_rrt_start_selection_is_deterministic_for_a_seed() -> None:
    """The same seed gives the same starts."""
    pool = _pool(np.random.default_rng(7), 300.0)
    a = _select_starts(pool, 100, SCALE, np.random.default_rng(11))
    b = _select_starts(pool, 100, SCALE, np.random.default_rng(11))
    assert a.tolist() == b.tolist()


def _user(user_id: int, xyz_m: tuple[float, float, float], batches: int = 1) -> MobilityUser:
    """User with ``batches`` batches whose samples all sit at ``xyz_m`` (metres)."""
    samples = np.zeros((3, len(SMP.COLUMNS)))
    samples[:, SMP.XYZ] = np.asarray(xyz_m) * SCALE
    return MobilityUser(
        user_id=user_id, batches=[Batch(samples=samples.copy()) for _ in range(batches)]
    )


def test_manager_warns_about_users_that_start_together(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The check covers all users of a batch and names the pairs, in metres."""
    manager = MobilityManager(MobilityParams(scale=SCALE))
    users = [_user(1, (0.0, 0.0, 0.0)), _user(2, (0.5, 0.0, 0.0)), _user(3, (50.0, 0.0, 0.0))]
    with caplog.at_level(logging.WARNING):
        manager._warn_close_starts(users)
    messages = [r.message for r in caplog.records]
    assert len(messages) == 1
    assert "1 pair(s) of users" in messages[0]
    assert "1-2" in messages[0]

    caplog.clear()
    users[1] = _user(2, (3.0, 0.0, 0.0))
    with caplog.at_level(logging.WARNING):
        manager._warn_close_starts(users)
    assert not caplog.records


def test_manager_checks_every_batch_separately(caplog: pytest.LogCaptureFixture) -> None:
    """Users close in the second batch only are reported for that batch."""
    manager = MobilityManager(MobilityParams(scale=SCALE))
    users = [_user(1, (0.0, 0.0, 0.0), batches=2), _user(2, (20.0, 0.0, 0.0), batches=2)]
    users[1].batches[1].samples[:, SMP.XYZ] = np.array([1.0, 0.0, 0.0]) * SCALE
    with caplog.at_level(logging.WARNING):
        manager._warn_close_starts(users)
    assert [("batch 1" in r.message) for r in caplog.records] == [True]

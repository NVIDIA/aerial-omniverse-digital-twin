# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A routed leg is walked within the UE speed bounds, however far it detours.

``_assemble_path`` times each leg by its straight line at the waypoint's speed
and spreads that time over the routed sub-path, so a detour raises the leg's
speed. With speed bounds the leg's speed is kept within them, the leg takes
longer instead, and legs of speed 0 stay standing. Holding the waypoint
speeds, as manual users do, walks each leg at exactly its authored speed.
CPU only.
"""

from __future__ import annotations

import numpy as np
import pytest

from mobility_model.engines.rrt.rrt_warp import _assemble_path
from mobility_model.model import WP
from mobility_model.utils import sample_trajectory

BOUNDS = (1.5, 2.5)


def _waypoints(rows: list[tuple[float, float, float]]) -> np.ndarray:
    """Waypoints at (x, y) with the given leg speed, no stops."""
    wps = np.zeros((len(rows), WP.WIDTH), dtype=np.float64)
    for i, (x, y, speed) in enumerate(rows):
        wps[i, WP.ID] = i
        wps[i, WP.X] = x
        wps[i, WP.Y] = y
        wps[i, WP.SPEED] = speed
    return wps


def _p(x: float, y: float) -> np.ndarray:
    return np.array([x, y, 0.0])


# one leg from (0, 0) to (10, 0), routed around an obstacle through (5, 5):
# the route is 2 * sqrt(50) ~= 14.14 long, a detour factor of ~1.41
DETOUR = [[_p(0, 0), _p(5, 5), _p(10, 0)]]


def test_detour_without_bounds_exceeds_the_waypoint_speed() -> None:
    path = _assemble_path(_waypoints([(0, 0, 2.05), (10, 0, 0.0)]), DETOUR)
    assert path[0, WP.SPEED] == pytest.approx(2.05 * np.sqrt(2.0))
    assert path[0, WP.SPEED] > BOUNDS[1]


def test_detour_is_capped_at_the_max_speed() -> None:
    path = _assemble_path(_waypoints([(0, 0, 2.05), (10, 0, 0.0)]), DETOUR, BOUNDS)
    assert path[0, WP.SPEED] == pytest.approx(BOUNDS[1])
    assert path[1, WP.SPEED] == pytest.approx(BOUNDS[1])
    assert path[-1, WP.SPEED] == 0.0


def test_short_detour_keeps_its_speed_within_the_bounds() -> None:
    # (5, 1) bends the leg slightly: 1.6 * ~1.04 stays under the max
    sub_paths = [[_p(0, 0), _p(5, 1), _p(10, 0)]]
    path = _assemble_path(_waypoints([(0, 0, 1.6), (10, 0, 0.0)]), sub_paths, BOUNDS)
    routed = 2.0 * np.hypot(5.0, 1.0)
    assert path[0, WP.SPEED] == pytest.approx(1.6 * routed / 10.0)
    assert BOUNDS[0] <= path[0, WP.SPEED] <= BOUNDS[1]


def test_standing_leg_stays_at_zero() -> None:
    wps = _waypoints([(0, 0, 2.0), (10, 0, 0.0), (10, 0, 0.0)])
    sub_paths = [DETOUR[0], [_p(10, 0), _p(10, 0)]]
    path = _assemble_path(wps, sub_paths, BOUNDS)
    assert path[0, WP.SPEED] == pytest.approx(BOUNDS[1])
    assert path[2, WP.SPEED] == 0.0
    assert path[-1, WP.SPEED] == 0.0


def test_authored_speed_outside_the_bounds_is_kept() -> None:
    # a manual leg authored at 4 m/s on a straight line is not cut to the max,
    # and one authored at 1 m/s is not raised to the min
    straight = [[_p(0, 0), _p(10, 0)]]
    fast = _assemble_path(_waypoints([(0, 0, 4.0), (10, 0, 0.0)]), straight, BOUNDS)
    slow = _assemble_path(_waypoints([(0, 0, 1.0), (10, 0, 0.0)]), straight, BOUNDS)
    assert fast[0, WP.SPEED] == pytest.approx(4.0)
    assert slow[0, WP.SPEED] == pytest.approx(1.0)
    # the same 4 m/s leg on the detour is capped at its own speed
    capped = _assemble_path(_waypoints([(0, 0, 4.0), (10, 0, 0.0)]), DETOUR, BOUNDS)
    assert capped[0, WP.SPEED] == pytest.approx(4.0)


def test_sampled_speed_stays_within_the_bounds() -> None:
    path = _assemble_path(_waypoints([(0, 0, 2.05), (10, 0, 0.0)]), DETOUR, BOUNDS)
    interval = 0.1
    ts, pos, *_ = sample_trajectory(
        positions=path[:, WP.XYZ],
        speeds=path[:, WP.SPEED],
        stops=path[:, WP.STOP],
        azimuth_offsets=path[:, WP.AZI_OFFSET],
        duration=10.0,
        interval=interval,
    )
    step_speeds = np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.diff(ts)
    assert step_speeds.max() <= BOUNDS[1] + 1e-9
    # the leg takes routed length / max speed, later than the straight-line 10 / 2.05
    arrival = ts[np.argmax(np.all(np.isclose(pos, [10.0, 0.0, 0.0]), axis=1))]
    assert arrival == pytest.approx(2.0 * np.sqrt(50.0) / BOUNDS[1], abs=interval)


def test_held_speed_walks_a_detour_at_the_waypoint_speed() -> None:
    # 2.05 m/s on the detour stays 2.05, not 2.05 * ~1.41 nor the 2.5 max
    path = _assemble_path(
        _waypoints([(0, 0, 2.05), (10, 0, 0.0)]), DETOUR, BOUNDS, hold_waypoint_speeds=True
    )
    assert path[:-1, WP.SPEED] == pytest.approx([2.05, 2.05])
    assert path[-1, WP.SPEED] == 0.0


def test_held_speed_keeps_speeds_outside_the_bounds_and_standing_legs() -> None:
    wps = _waypoints([(0, 0, 4.0), (10, 0, 0.0), (10, 0, 1.0), (20, 0, 0.0)])
    sub_paths = [DETOUR[0], [_p(10, 0), _p(10, 0)], [_p(10, 0), _p(15, 5), _p(20, 0)]]
    path = _assemble_path(wps, sub_paths, BOUNDS, hold_waypoint_speeds=True)
    assert path[:, WP.SPEED] == pytest.approx([4.0, 4.0, 0.0, 1.0, 1.0, 0.0])


def test_held_speed_arrives_later_on_a_detour() -> None:
    path = _assemble_path(
        _waypoints([(0, 0, 2.05), (10, 0, 0.0)]), DETOUR, BOUNDS, hold_waypoint_speeds=True
    )
    interval = 0.1
    ts, pos, *_ = sample_trajectory(
        positions=path[:, WP.XYZ],
        speeds=path[:, WP.SPEED],
        stops=path[:, WP.STOP],
        azimuth_offsets=path[:, WP.AZI_OFFSET],
        duration=10.0,
        interval=interval,
    )
    step_speeds = np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.diff(ts)
    assert step_speeds.max() <= 2.05 + 1e-9
    arrival = ts[np.argmax(np.all(np.isclose(pos, [10.0, 0.0, 0.0]), axis=1))]
    assert arrival == pytest.approx(2.0 * np.sqrt(50.0) / 2.05, abs=interval)

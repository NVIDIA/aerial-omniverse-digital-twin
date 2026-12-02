# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A stop in a sampled track keeps its length, and is sampled at speed 0.

``add_pause_and_cull_stationary`` folds a run of identical positions into one
waypoint with a pause, and ``sample_trajectory`` plays the waypoints back. A
track that went through both must put the actor where the original track had
it at every sample time, and report it standing still while it waits.
"""

from __future__ import annotations

import numpy as np
import pytest

from mobility_model.utils import (
    add_pause_and_cull_stationary,
    calculate_speeds,
    sample_trajectory,
)

INTERVAL = 0.5  # exactly representable, so sample times match waypoint times


def _track(xs: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """A straight track along x sampled every INTERVAL seconds."""
    t = np.arange(len(xs)) * INTERVAL
    pos = np.column_stack((np.array(xs, dtype=np.float64), np.zeros(len(xs)), np.zeros(len(xs))))
    return t, pos


def _cull(xs: list[float]):
    """The track along with its speeds, folded by ``add_pause_and_cull_stationary``."""
    t, pos = _track(xs)
    speeds = calculate_speeds(positions=pos, timestamps=t)
    return t, pos, add_pause_and_cull_stationary(t, pos, np.zeros_like(pos), speeds)


def _resample(c_pos, c_spd, c_pauses, duration: float):
    """Positions and speeds ``sample_trajectory`` plays back from the culled waypoints."""
    _, s_pos, _, s_spd, _, _ = sample_trajectory(
        positions=c_pos,
        speeds=c_spd,
        stops=c_pauses,
        azimuth_offsets=np.zeros(len(c_pos)),
        duration=duration,
        interval=INTERVAL,
    )
    return s_pos, s_spd


# 1 m/s for three steps, standing at x=1.5 from t=1.5 to t=3.0, then 2 m/s.
STOP_MID = [0.0, 0.5, 1.0, 1.5, 1.5, 1.5, 1.5, 2.5, 3.5, 4.5]


def test_stop_becomes_a_pause_of_its_own_length_with_the_departure_speed() -> None:
    """The waypoint of a stop pauses exactly as long as the actor stood, and
    carries the speed it left with, so the next waypoint is reached on time."""
    _, _, (c_pos, _, c_spd, c_pauses) = _cull(STOP_MID)
    assert c_pos[:, 0].tolist() == [0.0, 0.5, 1.0, 1.5, 2.5, 3.5, 4.5]
    assert c_pauses.tolist() == [0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0]
    assert c_spd.tolist() == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]


def test_resampled_track_matches_the_original_and_stands_at_speed_zero() -> None:
    """Played back, the culled track is where the original was at every sample,
    and the samples taken during the stop report speed 0."""
    t, pos, (c_pos, _, c_spd, c_pauses) = _cull(STOP_MID)
    s_pos, s_spd = _resample(c_pos, c_spd, c_pauses, duration=t[-1])
    assert s_pos[:, 0] == pytest.approx(pos[:, 0])
    assert s_spd.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0]


def test_a_track_that_ends_standing_still_stays_there_at_speed_zero() -> None:
    """The final stop keeps the actor at its last position with speed 0."""
    t, pos, (c_pos, _, c_spd, c_pauses) = _cull([0.0, 0.5, 1.0, 1.0, 1.0])
    assert c_pos[:, 0].tolist() == [0.0, 0.5, 1.0]
    assert c_pauses.tolist() == [0.0, 0.0, 1.0]
    assert c_spd.tolist() == [1.0, 1.0, 0.0]
    s_pos, s_spd = _resample(c_pos, c_spd, c_pauses, duration=t[-1])
    assert s_pos[:, 0] == pytest.approx(pos[:, 0])
    assert s_spd.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]


def test_two_stops_do_not_accumulate_delay() -> None:
    """Each stop lasts what it lasted; a second one does not push the track later."""
    xs = [0.0, 0.5, 0.5, 0.5, 1.0, 1.5, 1.5, 1.5, 1.5, 2.0, 2.5]
    t, pos, (c_pos, _, c_spd, c_pauses) = _cull(xs)
    assert c_pauses.sum() == pytest.approx(1.0 + 1.5)
    s_pos, _ = _resample(c_pos, c_spd, c_pauses, duration=t[-1])
    assert s_pos[:, 0] == pytest.approx(pos[:, 0])

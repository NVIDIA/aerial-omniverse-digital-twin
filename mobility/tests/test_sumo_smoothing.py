# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SUMO pedestrian repositioning-jump smoothing (numpy only, no GPU)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from mobility_model.engines.sumo.sumo_smoothing import (
    find_repositioning_jumps,
    smooth_repositioning_jumps,
)

Track = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]

SCALE = 100.0  # centimetre stage
DT = 0.1
SPEED = 1.3  # m/s, SUMO-reported walking speed


def _straight_walk(n: int = 80) -> Track:
    """Return a pedestrian walking east at SPEED for n samples."""
    t = np.arange(n, dtype=np.float64) * DT
    pos = np.column_stack((SPEED * t * SCALE, np.zeros(n))).astype(np.float64)
    return pos, np.full(n, SPEED, dtype=np.float64), t


def _with_lateral_jump(j: int, jump_m: float = 0.66) -> Track:
    """Return a straight walk whose points after step j are shifted sideways by jump_m."""
    pos, spd, t = _straight_walk()
    pos[j + 1 :, 1] += jump_m * SCALE
    return pos, spd, t


def test_straight_walk_has_no_jumps_and_is_unchanged() -> None:
    """A straight walk has no jump and comes back unchanged."""
    pos, spd, t = _straight_walk()
    assert len(find_repositioning_jumps(pos, spd, t, SCALE)) == 0
    out, n = smooth_repositioning_jumps(pos, spd, t, SCALE)
    assert n == 0
    np.testing.assert_array_equal(out, pos)


def test_lateral_stripe_change_within_tolerance_is_not_a_jump() -> None:
    """A slow sideways drift within the walking tolerance is not a jump."""
    # 0.06 m/step sideways drift (a stripe change spread over a second) is walking, not a jump
    pos, spd, t = _straight_walk()
    pos[:, 1] += np.arange(len(pos)) * 0.06 * SCALE
    assert len(find_repositioning_jumps(pos, spd, t, SCALE)) == 0


def test_frame_switch_jump_is_detected_and_spread_over_preceding_steps() -> None:
    """A frame-switch jump is found and spread over the steps before it."""
    j = 40
    pos, spd, t = _with_lateral_jump(j)
    assert list(find_repositioning_jumps(pos, spd, t, SCALE)) == [j]

    out, n = smooth_repositioning_jumps(pos, spd, t, SCALE)
    assert n == 1
    assert out.shape == pos.shape
    # points after the jump and the very first point are untouched
    np.testing.assert_array_equal(out[j + 1 :], pos[j + 1 :])
    np.testing.assert_array_equal(out[0], pos[0])
    # no step implies more than ~1.3x the reported walking speed any more
    step_m = np.linalg.norm(np.diff(out[:, :2], axis=0), axis=1) / SCALE
    assert step_m.max() <= 1.3 * SPEED * DT
    assert len(find_repositioning_jumps(out, spd, t, SCALE)) == 0
    # the ramp is monotonic: lateral coordinate never overshoots the new frame
    assert np.all(np.diff(out[:, 1]) >= -1e-9)
    assert out[j, 1] <= pos[j + 1, 1] + 1e-9


def test_jump_while_reported_speed_is_zero_uses_absolute_floor() -> None:
    """A jump at a reported speed of zero is sized by the absolute floor."""
    # a waiting pedestrian (speed 0) that gets re-placed 0.5 m away
    pos, spd, t = _straight_walk(30)
    pos[:] = pos[0]
    spd[:] = 0.0
    pos[16:, 1] += 0.5 * SCALE
    assert list(find_repositioning_jumps(pos, spd, t, SCALE)) == [15]
    out, n = smooth_repositioning_jumps(pos, spd, t, SCALE)
    assert n == 1
    step_m = np.linalg.norm(np.diff(out[:, :2], axis=0), axis=1) / SCALE
    # ramp sized from the 0.5 m/s speed floor: at most 0.025 m per step of extra motion
    assert step_m.max() <= 0.05 + 1e-9


def test_jump_near_track_start_spills_the_ramp_forward() -> None:
    """A jump near the start of the track spills its ramp forward."""
    # only 2 points before the jump: the rest of the ramp has to go after it
    j = 2
    pos, spd, t = _with_lateral_jump(j, jump_m=1.5)
    out, n = smooth_repositioning_jumps(pos, spd, t, SCALE)
    assert n == 1
    np.testing.assert_array_equal(out[0], pos[0])
    np.testing.assert_array_equal(out[-1], pos[-1])
    step_m = np.linalg.norm(np.diff(out[:, :2], axis=0), axis=1) / SCALE
    assert step_m.max() <= 1.3 * SPEED * DT
    assert len(find_repositioning_jumps(out, spd, t, SCALE)) == 0


def test_jump_on_first_step_ramps_forward_without_error() -> None:
    """A jump on the first step ramps forward and raises nothing."""
    pos, spd, t = _with_lateral_jump(0)
    out, n = smooth_repositioning_jumps(pos, spd, t, SCALE)
    assert n == 1
    assert out.shape == pos.shape
    np.testing.assert_array_equal(out[0], pos[0])
    step_m = np.linalg.norm(np.diff(out[:, :2], axis=0), axis=1) / SCALE
    assert step_m.max() <= 1.3 * SPEED * DT


def test_three_column_positions_keep_their_third_column() -> None:
    """Three-column positions keep their third column untouched."""
    pos2, spd, t = _with_lateral_jump(20)
    pos3 = np.column_stack((pos2, np.full(len(pos2), 123.0)))
    out, n = smooth_repositioning_jumps(pos3, spd, t, SCALE)
    assert n == 1
    np.testing.assert_array_equal(out[:, 2], pos3[:, 2])


@pytest.mark.parametrize("n_points", [0, 1])
def test_degenerate_tracks_are_passed_through(n_points: int) -> None:
    """Tracks of zero or one point pass through unchanged."""
    pos = np.zeros((n_points, 2))
    spd = np.zeros(n_points)
    t = np.arange(n_points, dtype=np.float64) * DT
    out, n = smooth_repositioning_jumps(pos, spd, t, SCALE)
    assert n == 0
    assert out.shape == pos.shape

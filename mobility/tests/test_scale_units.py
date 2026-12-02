# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The engines' distances and speeds mean the same metres on every map.

``scale`` is the stage units per metre (100 on a centimetre map, 1 on a
metre map). CPU only.
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from mobility_model import MobilityParams, SpawnZone
from mobility_model.engines.gpx.gpx_engine import GPXEngine
from mobility_model.engines.rrt.rrt_warp import RRTConfig

# a flat ring 5 units above the origin, 4 m x 3 m on a centimetre map
RING = np.array(
    [[0.0, 0.0, 5.0], [400.0, 0.0, 5.0], [400.0, 300.0, 5.0], [0.0, 300.0, 5.0]],
    dtype=np.float64,
)
DISTANCES = (
    "path_clearance",
    "point_clearance",
    "z_offset",
    "raycast_dist",
    "raycast_overshoot",
    "terrain_tolerance_height",
    "ground_offset",
    "goal_reach_tolerance",
    "step_size",
)


@pytest.mark.parametrize("scale", [100.0, 1.0, 1000.0])
def test_ring_zone_opens_ten_metres_and_a_centimetre_hull(scale: float) -> None:
    """The z range reaches 10 m above the ring; the flat hull is 1 cm thick."""
    zone = SpawnZone.from_ring(RING * scale / 100.0, np.random.default_rng(0), scale=scale)
    # pylint: disable=protected-access
    z_min, z_max = zone._z_bounds
    assert z_min == pytest.approx(5.0 * scale / 100.0)
    assert z_max == pytest.approx((5.0 + 1000.0) * scale / 100.0)
    hull_z = zone._mesh.vertices[:, 2]
    assert hull_z.max() - hull_z.min() == pytest.approx(1.0 * scale / 100.0)


def test_ring_zone_default_is_the_centimetre_map() -> None:
    """Without a scale the old centimetre numbers apply: +1000 and 1 unit."""
    zone = SpawnZone.from_ring(RING, np.random.default_rng(0))
    # pylint: disable=protected-access
    assert zone._z_bounds == (5.0, 1005.0)


def test_rrt_config_scales_every_distance() -> None:
    """for_scale(100) is the defaults; for_scale(1) divides every distance by 100."""
    base = RRTConfig()
    assert base.for_scale(100.0) == base
    small = base.for_scale(1.0)
    for name in DISTANCES:
        assert getattr(small, name) == pytest.approx(getattr(base, name) / 100.0), name
    others = {f.name for f in fields(RRTConfig)} - set(DISTANCES)
    for name in others:
        assert getattr(small, name) == getattr(base, name), name


@pytest.mark.parametrize("scale", [100.0, 1.0])
def test_gpx_default_speed_is_scaled(scale: float) -> None:
    """The GPX engine's default speed is m/s times the scale, like the RRT speeds."""
    engine = GPXEngine(MobilityParams(min_speed=1.0, max_speed=3.0, scale=scale))
    # pylint: disable=protected-access
    assert engine._default_speed == pytest.approx(2.0 * scale)
    # the zero-time-step divisor of calculate_speeds keeps its old number
    assert engine._zero_time_step_divisor == pytest.approx(2.0)

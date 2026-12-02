# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The slab heights interior generation cuts a building at."""

import numpy as np
import pytest

from aodt_py.generators.interiors import FLOOR_HEIGHT, TOP_FLOOR_HEADROOM, floor_levels


def test_top_floor_keeps_twice_the_headroom_of_the_others():
    """The last slab always has at least two floor heights of building above it."""
    assert TOP_FLOOR_HEADROOM == 2.0 * FLOOR_HEIGHT
    for height in np.arange(0.5, 40.0, 0.25):
        levels = floor_levels(10.0, 10.0 + height)
        if levels.size == 0:
            continue
        assert 10.0 + height - levels[-1] >= TOP_FLOOR_HEADROOM - 1e-6
        np.testing.assert_allclose(np.diff(levels), FLOOR_HEIGHT)
        assert levels[0] == pytest.approx(10.1)


@pytest.mark.parametrize(
    "height, count",
    [
        (3.0, 0),   # one storey: too low to hold a slab under the headroom rule
        (6.0, 0),
        (6.1, 1),   # the ground slab, exactly the headroom bound under the roof
        (6.2, 1),
        (9.05, 1),  # a second slab at 3.1 m would leave less than 6 m
        (9.1, 2),   # exactly 6 m: the bound is inclusive
        (9.2, 2),
        (30.2, 9),
    ],
)
def test_slab_count_per_building_height(height, count):
    """The slab count grows one per floor height once the ground slab fits."""
    assert floor_levels(0.0, height).size == count

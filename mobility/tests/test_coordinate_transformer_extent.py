# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geographic extent of a map box via CoordinateTransformer."""

import math

from mobility_model.utils import CoordinateTransformer


def _ct() -> CoordinateTransformer:
    return CoordinateTransformer(
        center_lat=35.65, center_lon=139.74, crs="EPSG:3857", meters_per_unit=0.01
    )


def test_extent_is_ordered_west_south_east_north():
    ct = _ct()
    extent = ct.ov_box_to_geo_extent(-100_000.0, -100_000.0, 100_000.0, 100_000.0)
    assert extent is not None
    west, south, east, north = extent
    assert west < 139.74 < east
    assert south < 35.65 < north
    # swapped corners give the same box
    assert ct.ov_box_to_geo_extent(100_000.0, 100_000.0, -100_000.0, -100_000.0) == extent


def test_non_finite_input_gives_none():
    ct = _ct()
    assert ct.ov_box_to_geo_extent(math.nan, 0.0, 1.0, 1.0) is None
    assert ct.ov_box_to_geo_extent(0.0, 0.0, math.inf, 1.0) is None


def test_transform_failure_gives_none(monkeypatch):
    ct = _ct()

    def boom(x, y):
        raise RuntimeError("no transform")

    monkeypatch.setattr(ct, "ov2geo", boom)
    assert ct.ov_box_to_geo_extent(0.0, 0.0, 1.0, 1.0) is None

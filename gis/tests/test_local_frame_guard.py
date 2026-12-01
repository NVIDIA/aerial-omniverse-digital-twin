# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for utils.assert_local_frame — the magnitude guard that catches
positions still in an absolute projected frame before float32 casts."""

import os
import sys
import pathlib

import numpy as np
import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.utils import assert_local_frame


def test_local_frame_passes_small_offsets():
    arr = np.array([[5e4, -5e4, 123.0], [0.0, 0.0, 0.0]])
    assert_local_frame(arr, what="unit test")


def test_local_frame_raises_absolute_frame():
    arr = np.array([[4.0e6, 6.3e6, 550.0]])
    with pytest.raises(ValueError, match="unit test"):
        assert_local_frame(arr, what="unit test")


def test_local_frame_raises_nan():
    arr = np.array([[np.nan, 0.0, 0.0]])
    with pytest.raises(ValueError, match="unit test"):
        assert_local_frame(arr, what="unit test")


def test_local_frame_scales_by_meters_per_unit():
    # cm-stage values converted by meters_per_unit: 2e7 cm = 200 km -> raises;
    # 5e5 cm = 5 km -> passes.
    with pytest.raises(ValueError, match="unit test"):
        assert_local_frame(
            np.array([[2.0e7, 0.0, 0.0]]), what="unit test", meters_per_unit=0.01,
        )
    assert_local_frame(
        np.array([[5.0e5, 0.0, 0.0]]), what="unit test", meters_per_unit=0.01,
    )


def test_export_to_gltf_rejects_absolute_frame(tmp_path):
    """Lowest-level conversion entry point: export_to_gltf on a BakedMesh
    whose verts are still absolute projected coordinates must raise."""
    from aodt_py.cesium3dtiles.usd_to_gltf import BakedMesh, export_to_gltf

    mesh = BakedMesh(
        verts=np.array(
            [[4.0e6, 6.3e6, 550.0], [4.0e6 + 1, 6.3e6, 550.0],
             [4.0e6, 6.3e6 + 1, 550.0]],
            dtype=np.float64,
        ),
        indices=np.array([0, 1, 2], dtype=np.uint32),
        path="/World/buildings/exterior/b0",
        name="b0",
        centroid_x=4.0e6,
        centroid_y=6.3e6,
        gsh=[],
    )
    with pytest.raises(ValueError, match="gltf verts"):
        export_to_gltf([mesh], tmp_path / "out.gltf")


def test_expand_bounds_m_antimeridian():
    """Bounds centred just west of 180° must get a ~0.009° pad, not ~360°."""
    from aodt_py.utils import expand_bounds_m

    bounds = (179.999, 35.0, 180.0, 35.001)  # 0.001° wide at the antimeridian
    min_lon, min_lat, max_lon, max_lat = expand_bounds_m(bounds, 1000.0)
    pad_lon = bounds[0] - min_lon
    # ~1000 m at lat 35 -> ~0.011 deg of longitude (not ~360 deg).
    assert 0.005 < pad_lon < 0.05
    # The east edge is wrapped back across the antimeridian: both edges
    # are valid longitudes and the box crosses 180 (west > east).
    assert -180.0 <= min_lon <= 180.0
    assert -180.0 <= max_lon <= 180.0
    assert max_lon < min_lon
    assert max_lon == pytest.approx(-180.0 + pad_lon)
    span = (max_lon + 360.0) - min_lon
    assert span == pytest.approx((bounds[2] - bounds[0]) + 2 * pad_lon)


def test_expand_bounds_m_antimeridian_west_side():
    """Bounds just east of -180 wrap their west edge to just below 180."""
    from aodt_py.utils import expand_bounds_m

    bounds = (-180.0, -16.001, -179.999, -16.0)
    min_lon, _, max_lon, _ = expand_bounds_m(bounds, 1000.0)
    pad_lon = max_lon - bounds[2]
    assert 0.005 < pad_lon < 0.05
    assert min_lon == pytest.approx(180.0 - pad_lon)
    assert max_lon < min_lon


def test_expand_bounds_m_away_from_antimeridian_unchanged():
    """Ordinary bounds keep west < east with a symmetric pad."""
    from aodt_py.utils import expand_bounds_m

    bounds = (10.0, 45.0, 10.1, 45.1)
    min_lon, min_lat, max_lon, max_lat = expand_bounds_m(bounds, 500.0)
    assert min_lon < bounds[0] and max_lon > bounds[2]
    assert bounds[0] - min_lon == pytest.approx(max_lon - bounds[2])
    assert min_lat < bounds[1] and max_lat > bounds[3]

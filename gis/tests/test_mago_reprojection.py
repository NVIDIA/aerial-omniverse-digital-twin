# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vertex reprojection into the anchor-centred tmerc for mago (replaces
the old _centered_proj4 approach — PROJ does all geodesy on our side)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import numpy as np
import pytest

pytest.importorskip("pyproj")

import pyproj

from aodt_py.cesium3dtiles.helpers import _local_tmerc_proj
from aodt_py.cesium3dtiles.usd_to_gltf import reproject_to_anchor_tmerc
from aodt_py.crs import get_transformer, horizontal_crs

CASES = [
    ("EPSG:2056", 7.44, 46.95, 1e-9),      # Swiss LV95 (CH1903+ datum shift)
    ("EPSG:32654", 139.7671, 35.6812, 1e-9),  # UTM 54N, Tokyo
    ("EPSG:27700", -0.1276, 51.5074, 1e-7),   # OSGB (Helmert datum), London
]


@pytest.mark.parametrize("crs,lon,lat,tol", CASES)
def test_reproject_matches_direct_transform(crs, lon, lat, tol):
    """Anchor-local points reprojected to the anchor tmerc must invert back
    to the same lon/lat as a direct scene-CRS -> EPSG:4326 transform —
    proving the datum shift is applied (proj4-only centering was ~164 m off
    for EPSG:2056)."""
    anchor_x, anchor_y = get_transformer(
        "EPSG:4326", horizontal_crs(crs),
    ).transform(lon, lat)
    local_xy = np.array([[0.0, 0.0], [1000.0, 0.0], [0.0, -500.0]])

    out = reproject_to_anchor_tmerc(local_xy, crs, anchor_x, anchor_y, lon, lat)
    assert out.shape == (3, 2)

    back = pyproj.Transformer.from_crs(
        _local_tmerc_proj(lon, lat), "EPSG:4326", always_xy=True,
    )
    got_lon, got_lat = back.transform(out[:, 0], out[:, 1])

    direct = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    exp_lon, exp_lat = direct.transform(
        anchor_x + local_xy[:, 0], anchor_y + local_xy[:, 1],
    )
    np.testing.assert_allclose(got_lon, exp_lon, atol=tol)
    np.testing.assert_allclose(got_lat, exp_lat, atol=tol)


def test_chunked_path_equals_single_call():
    """The chunked/threaded path must produce identical results."""
    rng = np.random.default_rng(42)
    crs, lon, lat = "EPSG:32654", 139.7671, 35.6812
    anchor_x, anchor_y = get_transformer(
        "EPSG:4326", horizontal_crs(crs),
    ).transform(lon, lat)
    xy = rng.uniform(-5000.0, 5000.0, size=(600_000, 2))

    single = reproject_to_anchor_tmerc(xy, crs, anchor_x, anchor_y, lon, lat)
    chunked = reproject_to_anchor_tmerc(
        xy, crs, anchor_x, anchor_y, lon, lat,
        chunk=100_000, workers=4,
    )
    assert np.array_equal(single, chunked)


def test_local_tmerc_proj_uses_wgs84_datum():
    p4 = _local_tmerc_proj(7.44, 46.95)
    assert "+datum=WGS84" in p4
    tx = get_transformer("EPSG:2056", p4)
    assert "ballpark" not in (tx.description or "").lower()

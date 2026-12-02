# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terrarium tiles are stored as EPSG:3857 with exact Mercator bounds."""

from __future__ import annotations

import numpy as np
import pyproj
import pytest

from aodt_py.importers.terrarium_geotiff_source import (
    create_geotiff,
    merge_geotiffs,
    tile_bounds,
    tile_bounds_3857,
)

rasterio = pytest.importorskip("rasterio")


_Z, _X, _Y = 12, 654, 1582


def test_tile_bounds_3857_matches_pyproj() -> None:
    """tile_bounds_3857 must equal the 4326->3857 projection of tile_bounds."""
    w, s, e, n = tile_bounds(_Z, _X, _Y)
    tx = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    exp_w, exp_s = tx.transform(w, s)
    exp_e, exp_n = tx.transform(e, n)

    west, south, east, north = tile_bounds_3857(_Z, _X, _Y)
    assert west == pytest.approx(exp_w, abs=1e-6)
    assert south == pytest.approx(exp_s, abs=1e-6)
    assert east == pytest.approx(exp_e, abs=1e-6)
    assert north == pytest.approx(exp_n, abs=1e-6)


def test_mercator_mosaic_normalizes_to_pixel_centres(tmp_path) -> None:
    """A synthetic 2x2-tile EPSG:3857 mosaic through GeoTiffTerrainImporter
    must produce vertex lon/lat equal to exact Mercator pixel centres."""
    from aodt_py.importers.geotiff_terrain import GeoTiffTerrainImporter
    from aodt_py.normalizer import normalize_scene
    from aodt_py.scene_builder import SceneBuilder
    from aodt_py.scene_data import SceneFrame

    # Build a small raster covering exactly tiles (x, y) and (x+1, y):
    # 8 pixels wide, 4 high, spanning two tile widths in EPSG:3857.
    w0, s0, e0, n0 = tile_bounds_3857(_Z, _X, _Y)
    w1, _, e1, _ = tile_bounds_3857(_Z, _X + 1, _Y)
    west, east, south, north = w0, e1, s0, n0

    cols, rows = 8, 4
    elevation = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
    tif = tmp_path / "mosaic.tif"
    create_geotiff(elevation, (west, south, east, north), tif, epsg=3857)

    importer = GeoTiffTerrainImporter()
    mesh = importer.run(files=[str(tif)])

    assert mesh.source_crs == "EPSG:3857"

    scene = SceneBuilder()
    scene.frame = SceneFrame(scene_crs="EPSG:32654")
    scene.terrain = mesh
    normalize_scene(scene, skip_clip=True)

    # Round-trip: local -> scene -> lon/lat must equal the 3857 pixel
    # centres projected to WGS-84.
    res_x = (east - west) / cols
    res_y = (north - south) / rows
    px = np.array([west + (c + 0.5) * res_x for c in range(cols)])
    py_ = np.array([north - (r + 0.5) * res_y for r in range(rows)])
    xx, yy = np.meshgrid(px, py_)
    tx = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    exp_lon, exp_lat = tx.transform(xx.ravel(), yy.ravel())

    got_lon, got_lat = scene.frame.to_geo(
        scene.terrain.vertices[:, 0], scene.terrain.vertices[:, 1],
    )
    np.testing.assert_allclose(got_lon, exp_lon, atol=1e-8)
    np.testing.assert_allclose(got_lat, exp_lat, atol=1e-8)

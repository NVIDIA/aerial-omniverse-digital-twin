# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import pathlib
import tempfile

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds, from_origin

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.importers.geotiff_terrain import (
    GeoTiffTerrainImporter,
    _pixel_size_meters,
)


def _write_geotiff(
    path: pathlib.Path,
    *,
    crs: CRS,
    transform,
    width: int,
    height: int,
) -> None:
    elev = np.linspace(0.0, 100.0, width * height, dtype=np.float32).reshape(height, width)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=rasterio.float32,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(elev, 1)


def test_pixel_size_meters_converts_geographic_degrees():
    lon_w, lat_s, lon_e, lat_n = -122.36, 47.61, -122.34, 47.63
    width, height = 512, 256
    transform = from_bounds(lon_w, lat_s, lon_e, lat_n, width, height)
    res_x = abs(transform.a)
    res_y = abs(transform.e)

    res_m_x, res_m_y = _pixel_size_meters(
        CRS.from_epsg(4326), transform, width, height, res_x, res_y,
    )

    assert res_m_x > 1.0
    assert res_m_y > 1.0
    assert res_m_x < 50.0
    assert res_m_y < 50.0


def test_pixel_size_meters_projected_metre_crs():
    transform = from_origin(500000.0, 5500000.0, 10.0, 10.0)
    res_m_x, res_m_y = _pixel_size_meters(
        CRS.from_epsg(32610), transform, 100, 100, 10.0, 10.0,
    )
    assert res_m_x == pytest.approx(10.0, rel=1e-3)
    assert res_m_y == pytest.approx(10.0, rel=1e-3)


def test_pixel_size_meters_converts_us_survey_feet():
    # EPSG:2263 NAD83 / New York Long Island (ftUS)
    transform = from_origin(970000.0, 150000.0, 10.0, 10.0)
    res_m_x, res_m_y = _pixel_size_meters(
        CRS.from_epsg(2263), transform, 100, 100, 10.0, 10.0,
    )
    assert res_m_x == pytest.approx(3.048, rel=0.01)
    assert res_m_y == pytest.approx(3.048, rel=0.01)


def test_pixel_size_meters_us_survey_feet_arbitrary_point():
    # Same ftUS conversion must hold at any point — the pixel size is
    # intrinsic to the projection and must not depend on whether a
    # NAD83->WGS84 grid-based datum op covers the raster centre.
    transform = from_origin(970000.0, 150000.0, 10.0, 10.0)
    res_m_x, res_m_y = _pixel_size_meters(
        CRS.from_epsg(2263), transform, 100, 100, 10.0, 10.0,
    )
    assert np.isfinite(res_m_x) and np.isfinite(res_m_y)
    assert res_m_x == pytest.approx(3.048, rel=0.01)
    assert res_m_y == pytest.approx(3.048, rel=0.01)


def test_pixel_size_meters_web_mercator_shrinks_with_latitude():
    # EPSG:3857 units are not ground metres: at lat 60 a 10 m pixel is
    # ~10*cos(60 deg) = 5 m on the ground.
    import math as _math

    y60 = 6378137.0 * _math.log(_math.tan(_math.pi / 4.0 + _math.radians(60.0) / 2.0))
    transform = from_origin(0.0, y60, 10.0, 10.0)
    res_m_x, res_m_y = _pixel_size_meters(
        CRS.from_epsg(3857), transform, 100, 100, 10.0, 10.0,
    )
    assert res_m_x == pytest.approx(5.0, rel=0.05)


def test_geographic_geotiff_max_resolution_produces_valid_mesh():
    lon_w, lat_s, lon_e, lat_n = -122.36, 47.61, -122.34, 47.63
    width, height = 512, 256
    transform = from_bounds(lon_w, lat_s, lon_e, lat_n, width, height)

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "wgs84.tif"
        _write_geotiff(
            path,
            crs=CRS.from_epsg(4326),
            transform=transform,
            width=width,
            height=height,
        )

        mesh = GeoTiffTerrainImporter().run(files=[str(path)], max_resolution=30.0)

    assert not mesh.is_empty
    assert mesh.vertex_count >= 4
    assert mesh.triangle_count >= 2
    assert mesh.vertex_count < width * height


def test_projected_geotiff_max_resolution_still_downsamples():
    transform = from_origin(500000.0, 5500000.0, 10.0, 10.0)

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "utm.tif"
        _write_geotiff(
            path,
            crs=CRS.from_epsg(32610),
            transform=transform,
            width=100,
            height=100,
        )

        native = GeoTiffTerrainImporter().run(files=[str(path)], max_resolution=None)
        downsampled = GeoTiffTerrainImporter().run(files=[str(path)], max_resolution=30.0)

    assert not downsampled.is_empty
    assert downsampled.vertex_count < native.vertex_count


def test_feet_projected_geotiff_max_resolution_still_downsamples():
    transform = from_origin(970000.0, 150000.0, 10.0, 10.0)

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "ftus.tif"
        _write_geotiff(
            path,
            crs=CRS.from_epsg(2263),
            transform=transform,
            width=100,
            height=100,
        )

        native = GeoTiffTerrainImporter().run(files=[str(path)], max_resolution=None)
        downsampled = GeoTiffTerrainImporter().run(files=[str(path)], max_resolution=5.0)

    assert not downsampled.is_empty
    assert downsampled.vertex_count < native.vertex_count


def test_geographic_geotiff_skips_downsample_when_native_is_coarser():
    lon_w, lat_s, lon_e, lat_n = -122.36, 47.61, -122.34, 47.63
    width, height = 32, 32
    transform = from_bounds(lon_w, lat_s, lon_e, lat_n, width, height)
    res_m_x, res_m_y = _pixel_size_meters(
        CRS.from_epsg(4326), transform, width, height,
        abs(transform.a), abs(transform.e),
    )
    assert max(res_m_x, res_m_y) > 30.0

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "coarse_wgs84.tif"
        _write_geotiff(
            path,
            crs=CRS.from_epsg(4326),
            transform=transform,
            width=width,
            height=height,
        )

        native = GeoTiffTerrainImporter().run(files=[str(path)], max_resolution=None)
        unchanged = GeoTiffTerrainImporter().run(files=[str(path)], max_resolution=30.0)

    assert unchanged.vertex_count == native.vertex_count
    assert unchanged.triangle_count == native.triangle_count


def test_source_crs_override_used_for_pixel_size(tmp_path):
    """A raster whose declared CRS is geographic but whose transform is in
    projected metres must measure pixel size with the source_crs override:
    max_resolution then downsamples by a metre factor, not degrees."""
    # Declared EPSG:4326 but coordinates are UTM metres — the override wins.
    transform = from_origin(500000.0, 5500000.0, 10.0, 10.0)
    path = tmp_path / "wrong_crs.tif"
    _write_geotiff(
        path,
        crs=CRS.from_epsg(4326),
        transform=transform,
        width=100,
        height=100,
    )

    mesh = GeoTiffTerrainImporter().run(
        files=[str(path)], max_resolution=30.0, source_crs="EPSG:32654",
    )

    # 10 m pixels at a 30 m target -> ceil(100/3) = 34 px per side.
    import math as _math

    expected = _math.ceil(100 / 3.0) ** 2
    assert mesh.vertex_count == expected


def test_untagged_geotiff_without_source_crs_is_an_error(tmp_path):
    """A GeoTIFF with no CRS tag and no override cannot be placed: the
    importer refuses it and names the file and the flag that fixes it."""
    path = tmp_path / "untagged.tif"
    _write_geotiff(
        path,
        crs=None,
        transform=from_origin(500000.0, 5500000.0, 10.0, 10.0),
        width=8,
        height=8,
    )

    with pytest.raises(ValueError) as excinfo:
        GeoTiffTerrainImporter().run(files=[str(path)])
    message = str(excinfo.value)
    assert str(path) in message
    assert "terrain_epsg" in message


def test_untagged_geotiff_with_source_crs_is_source_frame(tmp_path):
    """The same raster with terrain_epsg given imports in the SOURCE frame."""
    from aodt_py.scene_data import LayerFrame

    path = tmp_path / "untagged.tif"
    _write_geotiff(
        path,
        crs=None,
        transform=from_origin(500000.0, 5500000.0, 10.0, 10.0),
        width=8,
        height=8,
    )

    mesh = GeoTiffTerrainImporter().run(
        files=[str(path)], source_crs="EPSG:32654",
    )
    assert mesh.frame == LayerFrame.SOURCE
    assert mesh.source_crs == "EPSG:32654"

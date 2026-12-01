# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for CSV vegetation importer and scene-bounds clipping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aodt_py.importers.csv_vegetation import CsvVegetationImporter
from aodt_py.scene_builder import SceneBuilder
from aodt_py.scene_data import InstanceLayer
from aodt_py.vegetation_bounds import filter_vegetation_to_bounds, normalize_bounds_wgs84


def _write_csv(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


def _assert_utm32n_origin(layer: InstanceLayer) -> None:
    """EPSG:32632 (700000, 5340000) must arrive as WGS-84 lon/lat."""
    import pyproj

    lon, lat = pyproj.Transformer.from_crs(
        "EPSG:32632", "EPSG:4326", always_xy=True,
    ).transform(700000.0, 5340000.0)
    np.testing.assert_allclose(layer.positions_geo, [[lon, lat]], rtol=1e-9)


class TestCsvVegetationImporter:

    def test_standard_lon_lat_header(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
lon,lat
11.0001,48.0002
11.0003,48.0004
""")
        layer = CsvVegetationImporter().run(file=csv_path)

        assert layer.count == 2
        np.testing.assert_allclose(
            layer.positions_geo,
            [[11.0001, 48.0002], [11.0003, 48.0004]],
        )
        assert layer.source_crs == "EPSG:4326"
        assert layer.scales is not None
        assert np.all(layer.scales == 1.0)

    def test_longitude_latitude_aliases(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
longitude,latitude
11.0,48.0
""")
        layer = CsvVegetationImporter().run(file=csv_path)
        assert layer.count == 1
        np.testing.assert_allclose(layer.positions_geo, [[11.0, 48.0]])

    def test_mixed_case_headers(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
Lon,LAT,Scale,Heading
11.0,48.0,1.2,30.0
11.1,48.1,0.8,60.0
""")
        layer = CsvVegetationImporter().run(file=csv_path)

        assert layer.count == 2
        np.testing.assert_allclose(layer.positions_geo, [[11.0, 48.0], [11.1, 48.1]])
        assert layer.scales is not None
        np.testing.assert_allclose(layer.scales[:, 0], [1.2, 0.8])
        assert layer.orientations is not None
        np.testing.assert_allclose(layer.orientations, [30.0, 60.0])

    def test_explicit_column_names_case_insensitive(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
Tree_X,Tree_Y
700000.0,5340000.0
""")
        layer = CsvVegetationImporter().run(
            file=csv_path,
            lon_col="tree_x",
            lat_col="TREE_Y",
            source_crs="EPSG:32632",
        )
        _assert_utm32n_origin(layer)

    def test_per_row_scale(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
lon,lat,scale
11.0,48.0,1.0
11.1,48.1,0.5
""")
        layer = CsvVegetationImporter().run(file=csv_path)

        assert layer.scales is not None
        np.testing.assert_allclose(layer.scales[:, 0], [1.0, 0.5])

    def test_explicit_column_names(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
tree_x,tree_y
700000.0,5340000.0
""")
        layer = CsvVegetationImporter().run(
            file=csv_path,
            lon_col="tree_x",
            lat_col="tree_y",
            source_crs="EPSG:32632",
        )

        assert layer.source_crs == "EPSG:32632"
        _assert_utm32n_origin(layer)

    def test_projected_xy_columns(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
x,y
700000.0,5340000.0
""")
        layer = CsvVegetationImporter().run(
            file=csv_path,
            source_crs="EPSG:32632",
        )
        _assert_utm32n_origin(layer)

    def test_orientation_column(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
lon,lat,heading
11.0,48.0,45.0
11.1,48.1,90.0
""")
        layer = CsvVegetationImporter().run(file=csv_path)

        assert layer.orientations is not None
        np.testing.assert_allclose(layer.orientations, [45.0, 90.0])

    def test_skips_invalid_rows(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
lon,lat
11.0,48.0
,bad
11.1,48.1
""")
        layer = CsvVegetationImporter().run(file=csv_path)
        assert layer.count == 2

    def test_empty_file_returns_empty_layer(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
lon,lat
bad,data
,,
""")
        layer = CsvVegetationImporter().run(file=csv_path)
        assert layer.is_empty

    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            CsvVegetationImporter().run(file=str(tmp_path / "missing.csv"))

    def test_missing_columns_raises(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", "name,type\nOak,tree\n")
        with pytest.raises(ValueError, match="Could not detect coordinate columns"):
            CsvVegetationImporter().run(file=csv_path)

    def test_default_scale(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", "lon,lat\n11.0,48.0\n")
        layer = CsvVegetationImporter().run(file=csv_path, default_scale=2.5)
        assert layer.scales is not None
        assert np.all(layer.scales == 2.5)

    def test_semicolon_delimiter(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", "lon;lat\n11.0;48.0\n")
        layer = CsvVegetationImporter().run(file=csv_path)
        assert layer.count == 1
        np.testing.assert_allclose(layer.positions_geo, [[11.0, 48.0]])

    def test_utf8_bom_header(self, tmp_path: Path):
        csv_path = tmp_path / "trees.csv"
        csv_path.write_text("\ufefflon,lat\n11.0,48.0\n", encoding="utf-8")
        layer = CsvVegetationImporter().run(file=str(csv_path))
        assert layer.count == 1


class TestVegetationBoundsFilter:

    def test_filters_outside_wgs84_bounds(self):
        layer = InstanceLayer(
            positions_geo=np.array([
                [11.0, 48.0],
                [12.0, 49.0],
                [11.5, 48.5],
            ]),
            usd_path="/World/vegetation",
            scales=np.ones((3, 3)),
        )
        bounds = (10.0, 47.0, 11.2, 48.2)

        removed = filter_vegetation_to_bounds(layer, bounds)

        assert removed == 2
        assert layer.count == 1
        np.testing.assert_allclose(layer.positions_geo, [[11.0, 48.0]])

    def test_boundary_points_are_kept(self):
        layer = InstanceLayer(
            positions_geo=np.array([[10.0, 47.0], [11.0, 48.0]]),
            usd_path="/World/vegetation",
        )
        bounds = (10.0, 47.0, 11.0, 48.0)

        removed = filter_vegetation_to_bounds(layer, bounds)

        assert removed == 0
        assert layer.count == 2

    def test_inverted_bounds_are_normalized(self):
        layer = InstanceLayer(
            positions_geo=np.array([[11.0, 48.0], [12.0, 49.0]]),
            usd_path="/World/vegetation",
        )
        bounds = (11.2, 48.2, 10.0, 47.0)

        removed = filter_vegetation_to_bounds(layer, bounds)

        assert removed == 1
        assert layer.count == 1
        np.testing.assert_allclose(layer.positions_geo, [[11.0, 48.0]])

    def test_normalize_bounds_wgs84_swaps_axes(self):
        assert normalize_bounds_wgs84((11.0, 48.0, 10.0, 47.0)) == (10.0, 47.0, 11.0, 48.0)

    def test_import_vegetation_csv_clips_to_download_extent(self, tmp_path: Path):
        csv_path = _write_csv(tmp_path / "trees.csv", """\
lon,lat
11.0,48.0
11.5,48.5
12.0,49.0
""")
        scene = SceneBuilder()
        scene.set_download_extent(10.9, 47.9, 11.2, 48.2)
        scene.import_vegetation("csv", file=csv_path)

        assert scene.vegetation is not None
        assert scene.vegetation.count == 1
        np.testing.assert_allclose(scene.vegetation.positions_geo, [[11.0, 48.0]])

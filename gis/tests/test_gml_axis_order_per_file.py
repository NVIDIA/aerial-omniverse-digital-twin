# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CityGML axis order is decided once per file and shared by the building
and terrain importers, so the two layers of one file never disagree."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import aodt_py.importers.gml_buildings as gml_buildings
import aodt_py.importers.gml_cache as gml_cache
import aodt_py.importers.gml_terrain as gml_terrain
from aodt_py.crs import detect_axis_swap

CRS = "EPSG:32632"  # easting first; area of use lon 6-12 E, lat 0-84 N


def _structure(kind, xy):
    xy = np.asarray(xy, dtype=np.float64)
    return {
        "kind": kind,
        "srs": CRS,
        "polygon_vertices": np.column_stack([xy, np.zeros(len(xy))]),
        "polygon_rings": np.array([0, len(xy)], dtype=np.uint32),
        "polygon_indices": np.array([0, 1], dtype=np.uint32),
        "polygon_SurfaceTag": np.array([0], dtype=np.int32),
    }


# Terrain first and ambiguous: easting ~ northing ~ 500 km, both orders
# fall in the area of use. Buildings are written northing first
# (5000 km, 500 km): only the swapped order is valid.
TERRAIN_XY = [[500000.0, 500010.0], [500020.0, 500000.0], [500020.0, 500020.0]]
BUILDING_XY = [[5000000.0, 500000.0], [5000000.0, 500010.0],
               [5000010.0, 500010.0]]


@pytest.fixture()
def gml_file(tmp_path, monkeypatch):
    path = tmp_path / "mixed.gml"
    path.write_text("<CityModel/>")
    data = {
        "relief": _structure("TIN", TERRAIN_XY),
        "bldg": _structure("BLDG", BUILDING_XY),
    }
    for mod in (gml_cache, gml_buildings, gml_terrain):
        monkeypatch.setattr(mod, "load_citygml", lambda p, _d=data: _d)
    for mod in (gml_buildings, gml_terrain):
        monkeypatch.setattr(mod, "_terrain_kinds", lambda: ("TIN",))
    fake = types.ModuleType("triangulation_tools")
    fake.triangulateMulti = lambda v, i, r, p: (
        np.array([0, 1, 2], dtype=np.uint32), np.array([0], dtype=np.int64),
    )
    monkeypatch.setitem(sys.modules, "triangulation_tools", fake)
    return str(path)


def test_first_terrain_structure_alone_would_not_swap() -> None:
    """Precondition: per-structure detection disagrees for this file."""
    assert detect_axis_swap(np.asarray(TERRAIN_XY), CRS) is False
    assert detect_axis_swap(np.asarray(BUILDING_XY), CRS) is True


def test_buildings_and_terrain_share_the_file_axis_order(gml_file) -> None:
    assert gml_cache.gml_axis_swap(gml_file, CRS) is True
    bld = gml_buildings.GmlBuildingImporter().run(files=[gml_file])
    ter = gml_terrain.GmlTerrainImporter().run(files=[gml_file])
    # both layers come out easting first (x ~ 500 km, y ~ 5000 km / 500 km)
    np.testing.assert_allclose(
        bld["bldg"].vertices[:, :2], np.asarray(BUILDING_XY)[:, ::-1],
    )
    np.testing.assert_allclose(
        ter.vertices[:, :2], np.asarray(TERRAIN_XY)[:, ::-1],
    )


def test_axis_order_sample_is_bounded_per_structure():
    """The axis-order sample takes two vertices per structure, never the whole file."""
    import numpy as np
    from aodt_py.importers.gml_cache import _axis_order_sample

    big = np.column_stack([np.arange(10000.0), np.arange(10000.0) + 1.0, np.zeros(10000)])
    data = {
        "a": {"polygon_vertices": big},
        "b": {"polygon_vertices": big[:1]},
        "c": {"polygon_vertices": np.empty((0, 3))},
        "d": {"kind": "no-vertices"},
    }
    pts, count = _axis_order_sample(data)
    assert count == 2
    assert pts.shape == (3, 2)
    assert pts[0].tolist() == [0.0, 1.0] and pts[1].tolist() == [9999.0, 10000.0]
    assert pts[2].tolist() == [0.0, 1.0]

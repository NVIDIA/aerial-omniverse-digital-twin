# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the osm3d pybind module (Phase 1: ways + multipolygons)."""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

osm3d = pytest.importorskip("osm3d")

OSM_FIXTURE_DIR = SCRIPT_DIR / "osm_src"
SAMPLE_TINY = OSM_FIXTURE_DIR / "sample_tiny.osm"
SAMPLE_TINY_PBF = OSM_FIXTURE_DIR / "sample_tiny.pbf"
SAMPLE_MULTIPOLY_OPEN = OSM_FIXTURE_DIR / "sample_multipolygon_open.osm"
SAMPLE_MULTIPOLY_MULTI_OUTER = OSM_FIXTURE_DIR / "sample_multipolygon_multi_outer.osm"
MONACO_PBF = OSM_FIXTURE_DIR / "monaco.osm.pbf"


def _assert_prism_structure(structure: dict) -> np.ndarray:
    verts = np.asarray(structure["polygon_vertices"])
    rings = np.asarray(structure["polygon_rings"])
    indices = np.asarray(structure["polygon_indices"])
    assert verts.ndim == 2 and verts.shape[1] == 3
    assert rings.ndim == 1 and rings.size >= 1
    assert indices.ndim == 1 and indices.size >= 1
    # Simple closed rectangle → floor + roof + 4 walls = 6 polygons.
    assert indices.size >= 6
    return verts


def test_load_sample_tiny_way_building():
    """Synthetic in-repo fixture: one closed-way building (id 3001)."""
    assert SAMPLE_TINY.exists(), f"missing fixture: {SAMPLE_TINY}"
    data = osm3d.load_osm(SAMPLE_TINY)

    assert list(data.keys()) == ["bldg_3001"]
    verts = _assert_prism_structure(data["bldg_3001"])

    # No height / levels tags → area bins (sample_tiny is large → 3×3 m).
    assert float(verts[:, 2].max()) == pytest.approx(9.0)
    assert float(verts[:, 2].min()) == pytest.approx(0.0)

    # lon/lat order (always_xy); sample_tiny is around NYC.
    assert float(verts[:, 0].mean()) == pytest.approx(-74.003, abs=0.01)
    assert float(verts[:, 1].mean()) == pytest.approx(40.705, abs=0.01)


def test_load_sample_tiny_pbf_matches_osm():
    """PBF path should yield the same building key as the XML twin."""
    assert SAMPLE_TINY_PBF.exists(), f"missing fixture: {SAMPLE_TINY_PBF}"
    osm_data = osm3d.load_osm(SAMPLE_TINY)
    pbf_data = osm3d.load_osm(SAMPLE_TINY_PBF)
    assert set(pbf_data.keys()) == set(osm_data.keys()) == {"bldg_3001"}


def test_load_multipolygon_open_member_stitch():
    """Outer ring split across two open ways must stitch."""
    assert SAMPLE_MULTIPOLY_OPEN.exists(), f"missing fixture: {SAMPLE_MULTIPOLY_OPEN}"
    data = osm3d.load_osm(SAMPLE_MULTIPOLY_OPEN)

    assert "poly_30" in data
    assert "bldg_20" not in data
    assert "bldg_21" not in data
    assert "bldg_22" not in data

    poly = data["poly_30"]
    verts = _assert_prism_structure(poly)
    assert float(verts[:, 2].max()) == pytest.approx(15.0)

    # Floor + roof are multi-ring (outer + hole); then 4+4 wall quads → 10 polys.
    indices = np.asarray(poly["polygon_indices"])
    assert indices.size == 10
    rings = np.asarray(poly["polygon_rings"])
    assert rings.size > 2


def test_load_multipolygon_multi_outer_keeps_holes():
    """Each outer keeps its containing inners (not discarded)."""
    assert SAMPLE_MULTIPOLY_MULTI_OUTER.exists()
    data = osm3d.load_osm(SAMPLE_MULTIPOLY_MULTI_OUTER)

    keys = sorted(k for k in data if k.startswith("poly_200"))
    assert len(keys) == 2
    # polygon_rings: floor/roof ring starts + one per wall quad.
    # Solid rect → 6; outer+hole (2+2 ring starts, 8 walls) → 12.
    ring_counts = sorted(
        int(np.asarray(data[k]["polygon_rings"]).size) for k in keys
    )
    assert ring_counts == [6, 12]


@pytest.mark.skipif(not MONACO_PBF.exists(), reason="monaco.osm.pbf not present")
def test_load_monaco_has_buildings_and_multipolygons():
    """Real Geofabrik extract: expect way buildings and some multipolygons."""
    data = osm3d.load_osm(MONACO_PBF)

    way_keys = [k for k in data if k.startswith("bldg_")]
    poly_keys = [k for k in data if k.startswith("poly_")]

    assert len(way_keys) >= 100, f"expected many way buildings, got {len(way_keys)}"
    assert len(poly_keys) >= 1, f"expected ≥1 multipolygon building, got {len(poly_keys)}"

    sample = data[way_keys[0]]
    verts = _assert_prism_structure(sample)
    # Monaco lon/lat ballpark
    assert 7.0 < float(verts[:, 0].mean()) < 8.0
    assert 43.0 < float(verts[:, 1].mean()) < 44.0
    assert float(verts[:, 2].max()) > 0.0

    poly = data[poly_keys[0]]
    poly_verts = _assert_prism_structure(poly)
    rings = np.asarray(poly["polygon_rings"])
    assert rings.size >= 2
    assert float(poly_verts[:, 2].max()) > 0.0


def test_load_osm_missing_file_raises():
    with pytest.raises(Exception):
        osm3d.load_osm(OSM_FIXTURE_DIR / "does_not_exist.osm")


def _box_building(name: str, cx: float, cy: float, half: float = 5.0):
    from aodt_py.scene_data import BuildingMesh

    verts = np.array([
        [cx - half, cy - half, 0.0], [cx + half, cy - half, 0.0],
        [cx + half, cy + half, 0.0], [cx - half, cy + half, 0.0],
        [cx - half, cy - half, 10.0], [cx + half, cy - half, 10.0],
        [cx + half, cy + half, 10.0], [cx - half, cy + half, 10.0],
    ], dtype=np.float64)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return BuildingMesh(name=name, vertices=verts, indices=idx)


def test_filter_to_bounds_drops_leaked_geometry():
    import pyproj

    from aodt_py.importers.osm3d_buildings import _filter_to_bounds, _wgs84_tmerc_crs
    from aodt_py.scene_data import BuildingCollection

    # ~1 km bbox centered on (35.65, 139.75); local frame at its center.
    bounds = (139.7445, 35.6455, 139.7555, 35.6545)
    crs = _wgs84_tmerc_crs(35.65, 139.75)
    to_local = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    collection = BuildingCollection()
    collection.add(_box_building("inside", 0.0, 0.0))
    collection.add(_box_building("straddles_east_edge", 498.0, 0.0))
    collection.add(_box_building("leaked_far_away", 40_000.0, 15_000.0))

    kept = _filter_to_bounds(collection, bounds, to_local)
    assert set(kept.names) == {"inside", "straddles_east_edge"}


def test_filter_to_bounds_keeps_everything_in_bounds():
    import pyproj

    from aodt_py.importers.osm3d_buildings import _filter_to_bounds, _wgs84_tmerc_crs
    from aodt_py.scene_data import BuildingCollection

    bounds = (139.7445, 35.6455, 139.7555, 35.6545)
    crs = _wgs84_tmerc_crs(35.65, 139.75)
    to_local = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    collection = BuildingCollection()
    for i in range(5):
        collection.add(_box_building(f"b{i}", i * 50.0 - 100.0, 0.0))
    kept = _filter_to_bounds(collection, bounds, to_local)
    assert len(kept) == 5

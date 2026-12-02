# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Footprint sanitization + building-shell cleanup invariants."""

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

import osm3d
import geometry_tools  # noqa: F401
import triangulation_tools  # noqa: F401
import pyproj  # noqa: F401

from aodt_py.importers.osm3d_buildings import Osm3dBuildingImporter
from aodt_py.mesh_utils import (
    BUILDING_WELD_TOL_M,
    cleanup_buildings,
    cleanup_simple,
    count_degenerate_tris,
    count_near_duplicate_vertex_pairs,
    has_bottom_cap,
    is_closed_manifold,
    validate_building_shell,
)

COLLINEAR = SCRIPT_DIR / "osm_src" / "sample_collinear.osm"
TINY = SCRIPT_DIR / "osm_src" / "sample_tiny.osm"
TINY_BOUNDS = (-74.005, 40.702, -74.001, 40.708)


def _box_shell():
    """Closed unit box (manifold, bottom, no near-dups)."""
    verts = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.float64,
    )
    # outward-ish tris for each face (2 per face)
    tris = np.array(
        [
            0, 2, 1, 0, 3, 2,  # bottom
            4, 5, 6, 4, 6, 7,  # top
            0, 1, 5, 0, 5, 4,  # y=0
            2, 3, 7, 2, 7, 6,  # y=1
            1, 2, 6, 1, 6, 5,  # x=1
            0, 4, 7, 0, 7, 3,  # x=0
        ],
        dtype=np.uint32,
    )
    return verts, tris


def test_collinear_and_dup_nodes_sanitized_to_rectangle():
    """Mid-edge + consecutive dup nodes → 4-corner LOD1 prism (24 verts)."""
    assert COLLINEAR.exists()
    data = osm3d.load_osm(COLLINEAR)
    assert "bldg_400" in data
    verts = np.asarray(data["bldg_400"]["polygon_vertices"])
    assert verts.shape[0] == 24
    base = verts[np.isclose(verts[:, 2], verts[:, 2].min())]
    xy = np.unique(np.round(base[:, :2], decimals=8), axis=0)
    assert xy.shape[0] == 4


def test_cleanup_buildings_welds_at_5cm():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.04, 0.0, 0.0],
            [1.04, 0.0, 0.0],
            [1.04, 1.0, 0.0],
            [0.04, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    tris = np.array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7], dtype=np.uint32)
    out_v, out_i = cleanup_buildings(verts, tris)
    assert out_v.shape[0] == 4
    assert count_near_duplicate_vertex_pairs(out_v) == 0
    assert BUILDING_WELD_TOL_M == pytest.approx(0.05)

    loose_v, _ = cleanup_simple(verts, tris)
    assert loose_v.shape[0] == verts.shape[0]


def test_validate_building_shell_accepts_closed_box():
    verts, tris = _box_shell()
    ok, reasons = validate_building_shell(verts, tris)
    assert ok and reasons == []
    assert is_closed_manifold(tris)
    assert has_bottom_cap(verts, tris)
    assert count_degenerate_tris(verts, tris) == 0
    assert count_near_duplicate_vertex_pairs(verts) == 0


def test_validate_building_shell_rejects_open_and_degen():
    verts, tris = _box_shell()
    # Drop bottom → open shell (boundary edges).
    open_tris = tris[6:].copy()
    ok, reasons = validate_building_shell(verts, open_tris)
    assert not ok
    assert "non_manifold_or_open" in reasons or "missing_bottom" in reasons

    # Degenerate: repeated indices.
    bad = np.array([0, 0, 1, 4, 5, 6, 4, 6, 7], dtype=np.uint32)
    ok2, reasons2 = validate_building_shell(verts, bad)
    assert not ok2
    assert "degenerate_triangles" in reasons2 or "non_manifold_or_open" in reasons2


def test_validate_building_shell_rejects_near_dups():
    verts, tris = _box_shell()
    verts = verts.copy()
    verts[1] = verts[0] + np.array([0.01, 0.0, 0.0])  # 1 cm apart
    ok, reasons = validate_building_shell(verts, tris)
    assert not ok
    assert "near_duplicate_vertices" in reasons


def test_importer_emits_only_conforming_shells():
    pytest.importorskip("building_compose")
    assert TINY.exists()
    collection = Osm3dBuildingImporter().run(
        bounds=TINY_BOUNDS, osm_file=str(TINY)
    )
    assert len(collection) == 1
    bldg = next(iter(collection.buildings.values()))
    ok, reasons = validate_building_shell(bldg.vertices, bldg.indices)
    assert ok, reasons

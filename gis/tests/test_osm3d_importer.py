# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Osm3dBuildingImporter (Phase 2 wiring)."""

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

import osm3d  # noqa: F401
import triangulation_tools  # noqa: F401
import building_compose  # noqa: F401
import pyproj  # noqa: F401

from aodt_py.importers.osm3d_buildings import Osm3dBuildingImporter
from aodt_py.mesh_utils import validate_building_shell, validate_watertight_shell
from aodt_py.scene_builder import SceneBuilder

SAMPLE_TINY = SCRIPT_DIR / "osm_src" / "sample_tiny.osm"
SAMPLE_BOUNDS = (-74.005, 40.702, -74.001, 40.708)


def test_osm3d_importer_sample_tiny():
    assert SAMPLE_TINY.exists()
    importer = Osm3dBuildingImporter()
    collection = importer.run(bounds=SAMPLE_BOUNDS, osm_file=str(SAMPLE_TINY))

    # Composed default: one part -> one watertight shell (deterministic name).
    assert len(collection) == 1
    bldg = next(iter(collection.buildings.values()))
    assert bldg.name == "osm3d_bldg_000000"
    assert bldg.vertices.ndim == 2 and bldg.vertices.shape[1] == 3
    assert bldg.indices.size >= 3 and bldg.indices.size % 3 == 0
    # Projected meters, not lon/lat
    assert abs(float(bldg.vertices[:, 0].mean())) < 500.0
    assert float(bldg.vertices[:, 2].max()) == pytest.approx(9.0)

    ok, reasons = validate_watertight_shell(bldg.vertices, bldg.indices)
    assert ok, reasons

    georef = importer._georef
    assert georef["center_lat"] == pytest.approx(0.5 * (SAMPLE_BOUNDS[1] + SAMPLE_BOUNDS[3]))
    assert georef["center_lon"] == pytest.approx(0.5 * (SAMPLE_BOUNDS[0] + SAMPLE_BOUNDS[2]))
    assert "+datum=WGS84" in georef["crs"]
    assert "+proj=tmerc" in georef["crs"]


def test_scene_builder_registers_osm3d():
    scene = SceneBuilder()
    scene.osm_file = str(SAMPLE_TINY)
    scene.import_buildings("osm3d", bounds=SAMPLE_BOUNDS)
    assert scene.buildings is not None
    assert len(scene.buildings) == 1
    assert scene.frame is not None
    assert scene.frame.anchor_lat is not None


def test_scene_builder_osm_alias_uses_osm3d():
    """Default building source key 'osm' must route to osm3d."""
    scene = SceneBuilder()
    scene.osm_file = str(SAMPLE_TINY)
    scene.import_buildings("osm", bounds=SAMPLE_BOUNDS)
    assert scene.buildings is not None
    assert len(scene.buildings) == 1

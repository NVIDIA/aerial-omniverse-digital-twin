# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end: osm3d parts -> watertight merged shells via compose."""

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
import building_compose  # noqa: F401
import geometry_tools  # noqa: F401
import pyproj  # noqa: F401

from aodt_py.importers.osm3d_buildings import Osm3dBuildingImporter
from aodt_py.mesh_utils import validate_watertight_shell

FIXTURE = SCRIPT_DIR / "osm_src" / "sample_building_parts.osm"
# Matches <bounds> in the fixture.
BOUNDS = (-74.010, 40.700, -74.000, 40.710)


def _shells():
    assert FIXTURE.exists()
    collection = Osm3dBuildingImporter().run(bounds=BOUNDS, osm_file=str(FIXTURE))
    return list(collection.buildings.values())


def test_compose_yields_four_watertight_shells():
    """Two stacked-part groups + two standalone buildings -> 4 merged shells."""
    shells = _shells()
    assert len(shells) == 4
    for b in shells:
        ok, reasons = validate_watertight_shell(b.vertices, b.indices)
        assert ok, (b.name, reasons)


def test_compose_preserves_part_heights():
    """Each cluster keeps its true stepped z extent; grand max is 40 m."""
    shells = _shells()
    extents = sorted(
        (round(float(b.vertices[:, 2].min()), 3), round(float(b.vertices[:, 2].max()), 3))
        for b in shells
    )
    # (110)=0..6, (120)=0..9, (130 parts)=0..25, (100 parts)=0..40
    assert extents == [(0.0, 6.0), (0.0, 9.0), (0.0, 25.0), (0.0, 40.0)]


def test_compose_stacked_tower_is_single_shell():
    """The 0-12 + 12-40 stacked parts merge into one 0..40 stepped shell."""
    shells = _shells()
    tower = [b for b in shells if float(b.vertices[:, 2].max()) == pytest.approx(40.0)]
    assert len(tower) == 1
    b = tower[0]
    # Stepped: a mid-height breakpoint plane exists at z=12.
    zvals = np.unique(np.round(b.vertices[:, 2], 3))
    assert 12.0 in zvals

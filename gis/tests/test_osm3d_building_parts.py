# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""building:part composition: outline rule + orphan matching."""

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

FIXTURE = SCRIPT_DIR / "osm_src" / "sample_building_parts.osm"


def test_type_building_parts_under_outline_id():
    assert FIXTURE.exists()
    data = osm3d.load_osm(FIXTURE)

    assert "bldg_100" not in data
    assert "bldg_100_part_101" in data
    assert "bldg_100_part_102" in data
    assert "bldg_110" in data

    z_lo = np.asarray(data["bldg_100_part_101"]["polygon_vertices"])[:, 2]
    z_hi = np.asarray(data["bldg_100_part_102"]["polygon_vertices"])[:, 2]
    assert float(z_lo.min()) == pytest.approx(0.0)
    assert float(z_lo.max()) == pytest.approx(12.0)
    assert float(z_hi.min()) == pytest.approx(12.0)
    assert float(z_hi.max()) == pytest.approx(40.0)
    assert max(float(z_lo.max()), float(z_hi.max())) == pytest.approx(40.0)


def test_part_no_outline_without_parts_still_emitted():
    data = osm3d.load_osm(FIXTURE)
    assert "bldg_120" in data
    z = np.asarray(data["bldg_120"]["polygon_vertices"])[:, 2]
    assert float(z.min()) == pytest.approx(0.0)
    assert float(z.max()) == pytest.approx(9.0)


def test_orphan_parts_matched_without_type_building():
    """Shared nodes + point-in-polygon (no type=building relation)."""
    data = osm3d.load_osm(FIXTURE)

    assert "bldg_130" not in data
    assert "bldg_130_part_131" in data
    assert "bldg_130_part_132" in data
    assert "part_131" not in data
    assert "part_132" not in data

    z_lo = np.asarray(data["bldg_130_part_131"]["polygon_vertices"])[:, 2]
    z_hi = np.asarray(data["bldg_130_part_132"]["polygon_vertices"])[:, 2]
    assert float(z_lo.min()) == pytest.approx(0.0)
    assert float(z_lo.max()) == pytest.approx(10.0)
    assert float(z_hi.min()) == pytest.approx(10.0)
    assert float(z_hi.max()) == pytest.approx(25.0)

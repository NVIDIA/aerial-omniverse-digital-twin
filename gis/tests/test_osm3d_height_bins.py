# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Untagged height defaults from footprint-area bins."""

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

FIXTURE = SCRIPT_DIR / "osm_src" / "sample_height_bins.osm"


def _zmax(data: dict, key: str) -> float:
    return float(np.asarray(data[key]["polygon_vertices"])[:, 2].max())


def test_height_bins_by_footprint_area():
    assert FIXTURE.exists()
    data = osm3d.load_osm(FIXTURE)

    # ≤20 m² → 1×3 m; ≤200 m² → 2×3 m; else 3×3 m
    assert _zmax(data, "bldg_501") == pytest.approx(3.0)
    assert _zmax(data, "bldg_502") == pytest.approx(6.0)
    assert _zmax(data, "bldg_503") == pytest.approx(9.0)
    # Explicit height tag wins over bins.
    assert _zmax(data, "bldg_504") == pytest.approx(15.0)

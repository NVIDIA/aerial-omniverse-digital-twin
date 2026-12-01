# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import pytest

from aodt_py.crs import normalize_crs


def test_normalize_crs_epsg_forms():
    assert normalize_crs(6697) == "EPSG:6697"
    assert normalize_crs("6697") == "EPSG:6697"
    assert normalize_crs("EPSG:6697") == "EPSG:6697"
    assert normalize_crs("epsg:6697") == "EPSG:6697"
    assert normalize_crs("EPSG:EPSG:6697") == "EPSG:6697"
    assert normalize_crs(" EPSG:6697 ") == "EPSG:6697"


def test_normalize_crs_proj_and_wkt():
    proj = "+proj=utm +zone=54 +datum=WGS84 +units=m +no_defs +type=crs"
    assert normalize_crs(proj) == proj
    wkt = (
        'GEOGCS["WGS 84",DATUM["WGS_1984",'
        'SPHEROID["WGS 84",6378137,298.257223563]],'
        'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],'
        'AUTHORITY["EPSG","4326"]]'
    )
    assert normalize_crs(wkt) == wkt


def test_normalize_crs_rejects_invalid():
    with pytest.raises(ValueError, match="crs"):
        normalize_crs("not-a-crs")
    with pytest.raises(ValueError, match="positive"):
        normalize_crs(0)
    with pytest.raises(ValueError, match="empty"):
        normalize_crs("")
    with pytest.raises(TypeError):
        normalize_crs(6697.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        normalize_crs(True)  # type: ignore[arg-type]

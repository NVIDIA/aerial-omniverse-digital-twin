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

from aodt_py.cesium3dtiles.helpers import _build_mago_cmd, _local_tmerc_proj


def test_build_mago_cmd_always_uses_anchor_tmerc():
    # With lat/lon available, -p is always the anchor-centred WGS-84 tmerc —
    # vertices are reprojected on our side before mago sees them.
    import pyproj

    for crs in (
        "+proj=tmerc +lat_0=47.6 +lon_0=-122.3 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
        "EPSG:32654",
        "EPSG:6697",
    ):
        cmd = _build_mago_cmd(
            pathlib.Path("/tmp/in"),
            pathlib.Path("/tmp/out"),
            "/opt/mago.jar",
            crs=crs,
            lat=47.6,
            lon=-122.3,
        )
        assert "-p" in cmd
        assert "-c" not in cmd
        proj = cmd[cmd.index("-p") + 1]
        # proj4j cannot parse +type=crs; the -p string is the tmerc minus it.
        expected = _local_tmerc_proj(-122.3, 47.6).replace("+type=crs", "")
        assert proj == " ".join(expected.split())
        assert "+datum=WGS84" in proj

        # (0,0) in the tmerc maps back to the anchor lat/lon.
        centered_crs = pyproj.CRS.from_proj4(proj)
        to_geo = pyproj.Transformer.from_crs(centered_crs, "EPSG:4326", always_xy=True)
        rt_lon, rt_lat = to_geo.transform(0.0, 0.0)
        assert abs(rt_lat - 47.6) < 1e-6
        assert abs(rt_lon - (-122.3)) < 1e-6


def test_build_mago_cmd_raises_when_no_lat_lon():
    import pytest

    with pytest.raises(ValueError, match="no anchor"):
        _build_mago_cmd(
            pathlib.Path("/tmp/in"),
            pathlib.Path("/tmp/out"),
            "/opt/mago.jar",
            crs="EPSG:32610",
            lat=None,
            lon=None,
        )


def test_build_mago_cmd_ignores_proj_string_crs():
    # An explicit proj4 CRS no longer reaches mago: the command still emits
    # the anchor tmerc only.
    crs_str = "+proj=tmerc +lat_0=47.6 +lon_0=-122.3 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
    cmd = _build_mago_cmd(
        pathlib.Path("/tmp/in"),
        pathlib.Path("/tmp/out"),
        "/opt/mago.jar",
        crs=crs_str,
        lat=47.6,
        lon=-122.3,
    )
    proj = cmd[cmd.index("-p") + 1]
    assert proj != crs_str
    expected = _local_tmerc_proj(-122.3, 47.6).replace("+type=crs", "")
    assert proj == " ".join(expected.split())

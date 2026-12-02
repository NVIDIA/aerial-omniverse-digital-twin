# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for metadata packing helpers and mago command building."""

import os
import pathlib
import struct
import sys

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.cesium3dtiles.glb_metadata import (
    _pack_string_property,
    _pack_uint64_varlen_array,
)


# ---------------------------------------------------------------------------
# Unit tests for packing helpers
# ---------------------------------------------------------------------------

class TestPackStringProperty:
    def test_basic(self):
        vals, offs = _pack_string_property(["abc", "de"])
        assert vals == b"abcde"
        assert struct.unpack("<3I", offs) == (0, 3, 5)

    def test_empty_list(self):
        vals, offs = _pack_string_property([])
        assert vals == b""
        assert struct.unpack("<I", offs) == (0,)

    def test_unicode(self):
        vals, offs = _pack_string_property(["café"])
        assert vals == "café".encode("utf-8")


class TestPackUint64VarlenArray:
    def test_basic(self):
        vals, offs = _pack_uint64_varlen_array([[1, 2], [3]])
        arr = np.frombuffer(vals, dtype=np.uint64)
        np.testing.assert_array_equal(arr, [1, 2, 3])
        assert struct.unpack("<3I", offs) == (0, 2, 3)

    def test_empty_arrays(self):
        vals, offs = _pack_uint64_varlen_array([[], []])
        assert len(vals) == 0
        assert struct.unpack("<3I", offs) == (0, 0, 0)

    def test_large_values(self):
        big = 2**63 + 42
        vals, offs = _pack_uint64_varlen_array([[big]])
        arr = np.frombuffer(vals, dtype=np.uint64)
        assert int(arr[0]) == big


# ---------------------------------------------------------------------------
# Vertical datum / _build_mago_cmd tests
# ---------------------------------------------------------------------------

class TestBuildMagoCmdGeoid:
    def test_no_geoid_by_default(self):
        from aodt_py.cesium3dtiles.helpers import _build_mago_cmd

        cmd = _build_mago_cmd(
            pathlib.Path("/tmp/in"),
            pathlib.Path("/tmp/out"),
            "/opt/mago.jar",
            crs="EPSG:32654",
            lat=35.0,
            lon=139.0,
        )
        assert "-ge" not in cmd

    def test_egm96_geoid(self):
        from aodt_py.cesium3dtiles.helpers import _build_mago_cmd

        cmd = _build_mago_cmd(
            pathlib.Path("/tmp/in"),
            pathlib.Path("/tmp/out"),
            "/opt/mago.jar",
            crs="EPSG:32654",
            lat=35.0,
            lon=139.0,
            vertical_datum="egm96",
        )
        idx = cmd.index("-ge")
        assert cmd[idx + 1] == "EGM96"

    def test_custom_geoid_path(self):
        from aodt_py.cesium3dtiles.helpers import _build_mago_cmd

        cmd = _build_mago_cmd(
            pathlib.Path("/tmp/in"),
            pathlib.Path("/tmp/out"),
            "/opt/mago.jar",
            crs="EPSG:32654",
            lat=35.0,
            lon=139.0,
            vertical_datum="/data/geoids/egm2008.tif",
        )
        idx = cmd.index("-ge")
        assert cmd[idx + 1] == "/data/geoids/egm2008.tif"

    def test_ellipsoid_no_flag(self):
        from aodt_py.cesium3dtiles.helpers import _build_mago_cmd

        cmd = _build_mago_cmd(
            pathlib.Path("/tmp/in"),
            pathlib.Path("/tmp/out"),
            "/opt/mago.jar",
            crs="EPSG:32654",
            lat=35.0,
            lon=139.0,
            vertical_datum="ellipsoid",
        )
        assert "-ge" not in cmd

    def test_unknown_datum_no_flag(self):
        """An export tied to no datum gets no geoid, as one without the tag."""
        from aodt_py.cesium3dtiles.helpers import _build_mago_cmd

        cmd = _build_mago_cmd(
            pathlib.Path("/tmp/in"),
            pathlib.Path("/tmp/out"),
            "/opt/mago.jar",
            crs="EPSG:32654",
            lat=35.0,
            lon=139.0,
            vertical_datum="unknown",
        )
        assert "-ge" not in cmd

    def test_tiles_version_11(self):
        from aodt_py.cesium3dtiles.helpers import _build_mago_cmd

        cmd = _build_mago_cmd(
            pathlib.Path("/tmp/in"),
            pathlib.Path("/tmp/out"),
            "/opt/mago.jar",
            crs="EPSG:32654",
            lat=35.0,
            lon=139.0,
        )
        idx = cmd.index("-tv")
        assert cmd[idx + 1] == "1.1"

    def test_p_arg_is_anchor_tmerc_without_type_crs(self):
        """proj4j (mago) rejects the pyproj-only ``+type=crs`` token."""
        from aodt_py.cesium3dtiles.helpers import _build_mago_cmd

        cmd = _build_mago_cmd(
            pathlib.Path("/tmp/in"),
            pathlib.Path("/tmp/out"),
            "/opt/mago.jar",
            crs="EPSG:32654",
            lat=35.0,
            lon=139.0,
        )
        proj = cmd[cmd.index("-p") + 1]
        assert "+datum=WGS84" in proj
        assert "+type" not in proj
        assert "+proj=tmerc" in proj


class TestGeorefCrsValidation:
    def test_geographic_asim_crs_rejected(self, tmp_path):
        """A geographic asim:crs is illegal — fail with a clear error."""
        import pytest
        from pxr import Sdf, Usd, UsdGeom

        stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usd"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.LinearUnits.meters)
        world = UsdGeom.Xform.Define(stage, "/World")
        wp = world.GetPrim()
        wp.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set("EPSG:4326")
        wp.CreateAttribute("asim:center_lat", Sdf.ValueTypeNames.Float).Set(47.62)
        wp.CreateAttribute("asim:center_lon", Sdf.ValueTypeNames.Float).Set(-122.35)
        stage.GetRootLayer().Save()

        from aodt_py.cesium3dtiles.helpers import export_usd_to_cesium3dtiles
        with pytest.raises(ValueError, match="projected"):
            export_usd_to_cesium3dtiles(
                tmp_path / "scene.usd", tmp_path / "tiles",
            )


# ---------------------------------------------------------------------------
# SceneFrame vertical datum
# ---------------------------------------------------------------------------

class TestSceneFrameVerticalDatum:
    def test_default_none(self):
        from aodt_py.scene_data import SceneFrame
        f = SceneFrame()
        assert f.vertical_datum is None

    def test_set_via_scene_builder(self):
        from aodt_py.scene_builder import SceneBuilder
        sb = SceneBuilder()
        sb.set_vertical_datum("egm96")
        assert sb.default_vertical_crs == "EPSG:5773"

    def test_set_via_scene_builder_fills_layer(self):
        from types import SimpleNamespace

        from aodt_py.scene_builder import SceneBuilder
        sb = SceneBuilder()
        layer = SimpleNamespace(vertical_crs=None)
        sb.terrain = layer
        sb.set_vertical_datum("ellipsoid")
        assert layer.vertical_crs == "ellipsoid"
        assert sb.default_vertical_crs == "ellipsoid"
        assert sb.frame is None

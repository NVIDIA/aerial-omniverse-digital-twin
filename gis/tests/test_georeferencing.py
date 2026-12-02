# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import pytest
from pxr import Sdf, Usd, UsdGeom

from aodt_py.scene_builder import SceneBuilder
from aodt_py.scene_data import SceneFrame
from aodt_py.utils import find_citygml_bounds_geographic


def _write_usd_georef(path: pathlib.Path, frame: SceneFrame) -> None:
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    ground = stage.DefinePrim("/World/ground_plane", "Xform")
    if frame.scene_crs:
        ground.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set(str(frame.scene_crs))
    if frame.anchor_lat is not None and frame.anchor_lon is not None:
        ground.CreateAttribute("asim:center_lat", Sdf.ValueTypeNames.Double).Set(float(frame.anchor_lat))
        ground.CreateAttribute("asim:center_lon", Sdf.ValueTypeNames.Double).Set(float(frame.anchor_lon))
    stage.GetRootLayer().Save()


def test_scene_builder_frame_setters():
    s = SceneBuilder()
    s.set_scene_crs("EPSG:32633")
    s.set_scene_anchor(60.1699, 24.9384)
    assert s.frame is not None
    assert s.frame.scene_crs == "EPSG:32633"
    assert s.frame.anchor_lat == pytest.approx(60.1699)
    assert s.frame.anchor_lon == pytest.approx(24.9384)


def test_scene_builder_set_scene_crs_normalizes_epsg_prefix():
    s = SceneBuilder()
    s.set_scene_crs("EPSG:EPSG:32633")
    assert s.frame.scene_crs == "EPSG:32633"
    s.set_scene_crs("32633")
    assert s.frame.scene_crs == "EPSG:32633"


def test_scene_builder_set_crs_sets_scene_frame():
    s = SceneBuilder()
    s.set_crs(6697, 32654)
    assert s.frame is not None
    assert s.frame.scene_crs == "EPSG:32654"
    assert s.default_source_crs == "EPSG:6697"


@pytest.mark.parametrize(
    "epsg_in,epsg_out,import_crs,scene_crs",
    [
        ("6697", "32654", "EPSG:6697", "EPSG:32654"),
        ("EPSG:6697", "EPSG:32654", "EPSG:6697", "EPSG:32654"),
        ("epsg:6697", "epsg:32654", "EPSG:6697", "EPSG:32654"),
        ("EPSG:EPSG:6697", "EPSG:EPSG:32654", "EPSG:6697", "EPSG:32654"),
        (" 6697 ", " 32654 ", "EPSG:6697", "EPSG:32654"),
    ],
)
def test_scene_builder_set_crs_normalizes_epsg_forms(
    epsg_in, epsg_out, import_crs, scene_crs
):
    s = SceneBuilder()
    s.set_crs(epsg_in, epsg_out)
    assert s.default_source_crs == import_crs
    assert s.frame.scene_crs == scene_crs


def test_scene_builder_set_crs_accepts_proj_string():
    proj = "+proj=utm +zone=54 +datum=WGS84 +units=m +no_defs +type=crs"
    s = SceneBuilder()
    s.set_crs(proj)
    assert s.default_source_crs == proj
    assert s.frame.scene_crs == proj


def test_scene_builder_set_crs_rejects_invalid():
    s = SceneBuilder()
    with pytest.raises(ValueError, match="epsg_in"):
        s.set_crs("not-a-crs")
    with pytest.raises(ValueError, match="epsg_out"):
        s.set_crs(6697, "not-a-crs")


def test_scene_frame_fields():
    f = SceneFrame(scene_crs="EPSG:4326", anchor_lat=10.5, anchor_lon=20.5)
    assert f.scene_crs == "EPSG:4326"
    assert f.anchor_lat == pytest.approx(10.5)
    assert f.anchor_lon == pytest.approx(20.5)


def test_write_and_read_usd_georef(tmp_path):
    out = tmp_path / "scene.usd"
    frame = SceneFrame(scene_crs="EPSG:4326", anchor_lat=47.6205, anchor_lon=-122.3493)
    _write_usd_georef(out, frame)
    stage = Usd.Stage.Open(str(out))
    ground = stage.GetPrimAtPath("/World/ground_plane")
    assert ground.IsValid()
    assert ground.GetAttribute("asim:crs").Get() == "EPSG:4326"
    assert ground.GetAttribute("asim:center_lat").Get() == pytest.approx(47.6205, abs=1e-9)
    assert ground.GetAttribute("asim:center_lon").Get() == pytest.approx(-122.3493, abs=1e-9)


def test_helsinki_gml_center_epsg3879():
    gml_path = SCRIPT_DIR / "gml_src" / "hel.gml"
    expected_lat = 60.16941
    expected_lon = 24.93515
    bounds = find_citygml_bounds_geographic([gml_path], crs=3879)
    center_lon = (bounds[0] + bounds[2]) / 2.0
    center_lat = (bounds[1] + bounds[3]) / 2.0
    bounds_p = find_citygml_bounds_geographic([gml_path], crs="EPSG:3879")
    prefixed_lon = (bounds_p[0] + bounds_p[2]) / 2.0
    prefixed_lat = (bounds_p[1] + bounds_p[3]) / 2.0
    assert center_lat is not None
    assert center_lon is not None
    assert prefixed_lat == pytest.approx(center_lat)
    assert prefixed_lon == pytest.approx(center_lon)
    assert -90 <= center_lat <= 90
    assert -180 <= center_lon <= 180
    assert abs(center_lat - expected_lat) < 0.01
    assert abs(center_lon - expected_lon) < 0.01

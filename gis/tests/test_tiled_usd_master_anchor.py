# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiled-USD master: one centre per export (the scene anchor) on the
master stage and in its metadata sidecar, with consistent tile placement."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPT_DIR = Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("pxr")
pytest.importorskip("pyproj")

import pyproj  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

from aodt_py.exporters.tiled_usd_exporter import TiledUsdExporter  # noqa: E402
from aodt_py.scene_data import (  # noqa: E402
    BuildingCollection,
    BuildingMesh,
    LayerFrame,
    SceneFrame,
)

CRS = "EPSG:32654"
ANCHOR_LON, ANCHOR_LAT = 139.5, 35.5


def _box(name, cx, cy, size=10.0, h=20.0):
    s = size / 2
    verts = np.array([
        [cx - s, cy - s, 0], [cx + s, cy - s, 0], [cx + s, cy + s, 0],
        [cx - s, cy + s, 0], [cx - s, cy - s, h], [cx + s, cy - s, h],
        [cx + s, cy + s, h], [cx - s, cy + s, h],
    ], dtype=np.float64)
    idx = np.array([
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
        2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
    ], dtype=np.uint32)
    return BuildingMesh(name=name, vertices=verts, indices=idx)


def _scene():
    ax, ay = pyproj.Transformer.from_crs(
        "EPSG:4326", CRS, always_xy=True,
    ).transform(ANCHOR_LON, ANCHOR_LAT)
    frame = SceneFrame(
        scene_crs=CRS, anchor_lat=ANCHOR_LAT, anchor_lon=ANCHOR_LON,
        anchor_x=float(ax), anchor_y=float(ay), vertical_datum="ellipsoid",
    )
    # Both buildings east and north of the anchor: the bounds midpoint
    # (about 600 m, 300 m from the anchor) is not the anchor.
    return SimpleNamespace(
        buildings=BuildingCollection(
            buildings={
                "b_near": _box("b_near", 100.0, 50.0),
                "b_far": _box("b_far", 1100.0, 550.0),
            },
            frame=LayerFrame.LOCAL,
        ),
        terrain=None, interiors=None, mobility=None, vegetation=None,
        frame=frame,
    )


def test_master_and_sidecar_carry_the_scene_anchor(tmp_path) -> None:
    scene = _scene()
    master = tmp_path / "scene.usd"
    TiledUsdExporter().export(
        scene, str(master), units="cm", mode="num_tiles", num_tiles=2,
    )

    stage = Usd.Stage.Open(str(master))
    world = stage.GetPrimAtPath("/World")
    lat = world.GetAttribute("asim:center_lat").Get()
    lon = world.GetAttribute("asim:center_lon").Get()
    assert lat == pytest.approx(ANCHOR_LAT, abs=1e-12)
    assert lon == pytest.approx(ANCHOR_LON, abs=1e-12)

    meta = json.loads((tmp_path / "scene_metadata.json").read_text())
    assert meta["center_lat"] == pytest.approx(ANCHOR_LAT, abs=1e-12)
    assert meta["center_lon"] == pytest.approx(ANCHOR_LON, abs=1e-12)
    assert meta["anchor_x"] == pytest.approx(scene.frame.anchor_x)
    assert meta["anchor_y"] == pytest.approx(scene.frame.anchor_y)

    # A tile vertex re-projected through the master georef lands on its
    # original lat/lon within 1 cm.
    crs = world.GetAttribute("asim:crs").Get()
    to_crs = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    to_geo = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    x0, y0 = to_crs.transform(lon, lat)
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    geod = pyproj.Geod(ellps="WGS84")
    checked = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.GetName() not in ("b_near", "b_far"):
            continue
        if not str(prim.GetPath()).startswith("/World/"):
            continue
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default())
        p = xf.Transform(UsdGeom.Mesh(prim).GetPointsAttr().Get()[0])
        got_lon, got_lat = to_geo.transform(x0 + p[0] * mpu, y0 + p[1] * mpu)
        src = scene.buildings[prim.GetName()].vertices
        # the exported first point is one of the source footprint corners
        exp = min(
            (to_geo.transform(scene.frame.anchor_x + v[0],
                              scene.frame.anchor_y + v[1]) for v in src),
            key=lambda ll: geod.inv(ll[0], ll[1], got_lon, got_lat)[2],
        )
        assert geod.inv(exp[0], exp[1], got_lon, got_lat)[2] < 0.01
        checked += 1
    assert checked == 2

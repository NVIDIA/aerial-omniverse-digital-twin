# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression: tiled-USD master must place /World and /visual tiles together."""

from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import pytest

pytest.importorskip("pxr")
pytest.importorskip("pyproj")

from pxr import Usd, UsdGeom


def _write_tile_with_visual(path: Path, *, local_xy=(10.0, 20.0, 5.0)) -> None:
    """Minimal tile: RF mesh under /World, display mesh under /visual (same local pts)."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    world = UsdGeom.Xform.Define(stage, "/World")
    world.AddTranslateOp().Set((0.0, 0.0, 0.0))
    world.AddRotateXYZOp().Set((0.0, 0.0, 0.0))
    world.AddScaleOp().Set((1.0, 1.0, 1.0))
    UsdGeom.Xform.Define(stage, "/World/buildings")
    UsdGeom.Xform.Define(stage, "/World/buildings/exterior")
    wmesh = UsdGeom.Mesh.Define(stage, "/World/buildings/exterior/b0")
    wmesh.CreatePointsAttr([local_xy, (local_xy[0] + 1, local_xy[1], local_xy[2]),
                            (local_xy[0], local_xy[1] + 1, local_xy[2])])
    wmesh.CreateFaceVertexCountsAttr([3])
    wmesh.CreateFaceVertexIndicesAttr([0, 1, 2])

    UsdGeom.Xform.Define(stage, "/visual")
    vmesh = UsdGeom.Mesh.Define(stage, "/visual/b0")
    vmesh.CreatePointsAttr([local_xy, (local_xy[0] + 1, local_xy[1], local_xy[2]),
                            (local_xy[0], local_xy[1] + 1, local_xy[2])])
    vmesh.CreateFaceVertexCountsAttr([3])
    vmesh.CreateFaceVertexIndicesAttr([0, 1, 2])

    stage.SetDefaultPrim(world.GetPrim())
    stage.GetRootLayer().Save()


def _tile_translate(stage: Usd.Stage, path: str):
    prim = stage.GetPrimAtPath(path)
    assert prim and prim.IsValid(), path
    xform = UsdGeom.Xformable(prim)
    for op in xform.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            return tuple(op.Get())
    return tuple(xform.GetLocalTransformation().ExtractTranslation())


def test_master_applies_same_translate_to_world_and_visual_tiles(tmp_path):
    from aodt_py.exporters.tiled_usd_exporter import _TileGeo, _create_master

    tile_a = tmp_path / "tile_a.usd"
    tile_b = tmp_path / "tile_b.usd"
    _write_tile_with_visual(tile_a)
    _write_tile_with_visual(tile_b)

    # Distinct centers force a non-zero master translate for at least one tile.
    tiles = [
        _TileGeo(
            path=tile_a,
            anchor_m=(0.0, 0.0),
            bounds_m=(-50.0, -50.0, 0.0, 50.0, 50.0, 10.0),
            meters_per_unit=0.01,
            crs="EPSG:32654",
            center_lat=35.0,
            center_lon=139.0,
            center_z=0.0,
            vertical_datum=None,
            has_visual=True,
            prim_name="tile_a",
        ),
        _TileGeo(
            path=tile_b,
            anchor_m=(200.0, 100.0),
            bounds_m=(-50.0, -50.0, 0.0, 50.0, 50.0, 10.0),
            meters_per_unit=0.01,
            crs="EPSG:32654",
            center_lat=35.0,
            center_lon=139.0,
            center_z=0.0,
            vertical_datum=None,
            has_visual=True,
            prim_name="tile_b",
        ),
    ]
    master_path = tmp_path / "master.usd"
    _create_master(master_path, tiles)

    stage = Usd.Stage.Open(str(master_path))
    assert stage is not None

    tw = _tile_translate(stage, "/World/tile_b")
    tv = _tile_translate(stage, "/visual/tile_b")
    assert tv == tw, (
        f"/visual tile translate {tv} != /World tile translate {tw} "
        "(visual buildings would drift from RF exteriors in master.usd)"
    )
    # Non-trivial placement (guard against both accidentally staying at origin).
    assert abs(tw[0]) > 1.0 or abs(tw[1]) > 1.0

    # World-space mesh positions must coincide for the same building.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    w_prim = stage.GetPrimAtPath("/World/tile_b/buildings/exterior/b0")
    v_prim = stage.GetPrimAtPath("/visual/tile_b/b0")
    assert w_prim and w_prim.IsValid()
    assert v_prim and v_prim.IsValid()
    wb = cache.ComputeWorldBound(w_prim).GetRange()
    vb = cache.ComputeWorldBound(v_prim).GetRange()
    assert not wb.IsEmpty() and not vb.IsEmpty()
    for i in range(3):
        assert abs(float(wb.GetMin()[i]) - float(vb.GetMin()[i])) < 1e-3
        assert abs(float(wb.GetMax()[i]) - float(vb.GetMax()[i])) < 1e-3

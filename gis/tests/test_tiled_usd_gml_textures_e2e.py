# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-suite e2e: Plateau GML textures through tiled-USD master placement.

Opens real CityGML appearance JPGs, exports tiled-USD, and asserts /World and
/visual tile translates (and sample building world bounds) stay aligned.
"""

from __future__ import annotations

import os
import pathlib
import sys

import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

pytest.importorskip("pxr")
pytest.importorskip("pyproj")

from pxr import Usd, UsdGeom

GML = SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml"
APPEARANCE = SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_appearance"


def _tile_translate_op(stage: Usd.Stage, path: str):
    """Return (translate_xyz) from an explicit translate xform op, or None."""
    prim = stage.GetPrimAtPath(path)
    assert prim and prim.IsValid(), path
    xform = UsdGeom.Xformable(prim)
    for op in xform.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            return tuple(op.Get())
    return None


def test_gml_tiled_usd_world_visual_placement_with_textures(tmp_path):
    if not GML.is_file():
        pytest.skip(f"Missing Plateau GML fixture: {GML}")
    if not APPEARANCE.is_dir() or not any(APPEARANCE.glob("*.jpg")):
        pytest.skip(f"Missing Plateau appearance textures: {APPEARANCE}")

    import aodt_py.jobs.gml as gml_job

    out_usd = tmp_path / "tokyo.usd"
    out_master = tmp_path / "tokyo_master.usd"

    gml_job.run(
        {
            "job": "gml",
            "publish_map_osm": False,
            "output": str(out_usd),
            "input_files": [str(GML)],
            "epsg_in": 6697,
            "epsg_out": 32654,
            "include_elevation": False,
            "disable_interiors": True,
            "export_formats": ["usd", "tiled-usd"],
            "tiledusd_output": str(out_master),
            "tiledusd_mode": "num_tiles",
            "tiledusd_num_tiles": 2,
        }
    )

    stage_name = out_usd.stem
    textures_usdz = out_usd.parent / f"{stage_name}_assets" / f"{stage_name}.textures.usdz"
    assert textures_usdz.is_file(), f"Expected textured USDZ at {textures_usdz}"

    assert out_master.is_file()
    tile_dir = out_master.parent / f"{out_master.stem}_tiles"
    tiles = sorted(tile_dir.glob("tile_*.usd"))
    assert len(tiles) >= 2, f"Expected >= 2 tiles, found {[t.name for t in tiles]}"

    textured_tiles = 0
    for tile in tiles:
        tstage = Usd.Stage.Open(str(tile))
        assert tstage is not None
        if tstage.GetPrimAtPath("/visual").IsValid():
            textured_tiles += 1
            assets = tile.parent / f"{tile.stem}_assets" / f"{tile.stem}.textures.usdz"
            assert assets.is_file(), f"Tile with /visual missing textures USDZ: {assets}"
    assert textured_tiles >= 1, "Expected at least one tile to carry Plateau /visual textures"

    master = Usd.Stage.Open(str(out_master))
    assert master is not None

    visual_root = master.GetPrimAtPath("/visual")
    assert visual_root and visual_root.IsValid()
    visual_tiles = [c for c in visual_root.GetChildren() if c.IsValid()]
    assert visual_tiles, "master.usd /visual should reference textured tiles"

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    compared_buildings = 0

    for vtile in visual_tiles:
        name = vtile.GetName()
        # Shared scene georef often yields ~0 master translates for this mesh;
        # still require an explicit translate op on both sides (the original bug
        # left /visual without one while /World had it).
        tw = _tile_translate_op(master, f"/World/{name}")
        tv = _tile_translate_op(master, f"/visual/{name}")
        assert tw is not None, f"/World/{name} missing translate xform op"
        assert tv is not None, (
            f"/visual/{name} missing translate xform op "
            "(visual would not follow World tile placement on master)"
        )
        assert tv == tw, (
            f"/visual/{name} translate {tv} != /World/{name} translate {tw}"
        )

        exterior = master.GetPrimAtPath(f"/World/{name}/buildings/exterior")
        if not exterior or not exterior.IsValid():
            continue
        for w_child in exterior.GetChildren():
            if not w_child or not w_child.IsA(UsdGeom.Mesh):
                continue
            v_child = master.GetPrimAtPath(f"/visual/{name}/{w_child.GetName()}")
            if not v_child or not v_child.IsValid():
                continue
            wb = cache.ComputeWorldBound(w_child).GetRange()
            vb = cache.ComputeWorldBound(v_child).GetRange()
            if wb.IsEmpty() or vb.IsEmpty():
                continue
            for i in range(3):
                assert abs(float(wb.GetMin()[i]) - float(vb.GetMin()[i])) < 1.0
                assert abs(float(wb.GetMax()[i]) - float(vb.GetMax()[i])) < 1.0
            compared_buildings += 1
            if compared_buildings >= 3:
                break
        if compared_buildings >= 3:
            break

    assert compared_buildings >= 1, (
        "Expected to compare at least one World exterior mesh with matching /visual mesh"
    )

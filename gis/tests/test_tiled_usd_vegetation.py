# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiled-USD export carries vegetation: per-tile instancers (P2.4/P2.5)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPT_DIR = Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import numpy as np
import pytest

pytest.importorskip("pxr")
pytest.importorskip("pyproj")

import pyproj
from pxr import Usd, UsdGeom

from aodt_py.exporters.tiled_usd_exporter import TiledUsdExporter
from aodt_py.scene_data import (
    BuildingCollection,
    BuildingMesh,
    InstanceLayer,
    LayerFrame,
    Prototype,
    SceneFrame,
)


def _box(name, cx, cy, size=10.0, h=20.0):
    s = size / 2
    verts = np.array([
        [cx - s, cy - s, 0], [cx + s, cy - s, 0], [cx + s, cy + s, 0], [cx - s, cy + s, 0],
        [cx - s, cy - s, h], [cx + s, cy - s, h], [cx + s, cy + s, h], [cx - s, cy + s, h],
    ])
    idx = np.array([
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
        2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
    ], dtype=np.uint32)
    return BuildingMesh(name=name, vertices=verts, indices=idx)


def _scene() -> SimpleNamespace:
    anchor_lon, anchor_lat = 139.7671, 35.6812
    anchor_x, anchor_y = pyproj.Transformer.from_crs(
        "EPSG:4326", "EPSG:32654", always_xy=True,
    ).transform(anchor_lon, anchor_lat)
    frame = SceneFrame(
        scene_crs="EPSG:32654",
        anchor_lat=anchor_lat, anchor_lon=anchor_lon,
        anchor_x=float(anchor_x), anchor_y=float(anchor_y),
        vertical_datum="ellipsoid",
    )

    proto_path = (
        SCRIPT_DIR.parent / "src" / "python" / "aodt_py" / "assets" / "street_tree.usda"
    )
    veg_xy = np.array([
        [-900.0, 0.0], [-950.0, 5.0], [-1000.0, -5.0],
        [900.0, 0.0], [950.0, 5.0], [1000.0, -5.0],
    ])
    veg = InstanceLayer(
        positions_geo=np.zeros((6, 2), dtype=np.float64),
        usd_path="/World/vegetation",
        positions_local=np.column_stack([veg_xy, np.zeros(6)]),
        prototype=Prototype(
            name="street_tree", path=str(proto_path),
            total_height_m=10.0, total_width_m=5.0,
            ground_offset_m=0.0, object_type="tree",
        ),
        frame=LayerFrame.LOCAL,
    )
    return SimpleNamespace(
        buildings=BuildingCollection(
            buildings={
                "b_left": _box("b_left", -1000.0, 0.0),
                "b_right": _box("b_right", 1000.0, 0.0),
            },
            frame=LayerFrame.LOCAL,
        ),
        terrain=None,
        interiors=None,
        mobility=None,
        vegetation=veg,
        frame=frame,
    )


def _instancer_positions(stage: Usd.Stage) -> list[np.ndarray]:
    out = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.PointInstancer):
            pos = UsdGeom.PointInstancer(prim).GetPositionsAttr().Get()
            out.append(np.asarray([[p[0], p[1], p[2]] for p in pos], dtype=np.float64))
    return out


def test_tiled_usd_splits_vegetation(tmp_path):
    master = tmp_path / "scene.usd"
    TiledUsdExporter().export(
        _scene(), str(master), units="m", mode="num_tiles", num_tiles=2,
    )

    tile_dir = tmp_path / "scene_tiles"
    tile_files = sorted(tile_dir.glob("tile_*.usd"))
    assert len(tile_files) == 2

    total = 0
    for tf in tile_files:
        stage = Usd.Stage.Open(str(tf))
        positions = _instancer_positions(stage)
        assert positions, f"no instancer in {tf.name}"
        for p in positions:
            total += p.shape[0]
            # tile_0_x holds the left (x<0) half, tile_1_x the right half.
            if "tile_0" in tf.name:
                assert np.all(p[:, 0] < 0.0), f"{tf.name}: instance in wrong half"
            else:
                assert np.all(p[:, 0] > 0.0), f"{tf.name}: instance in wrong half"
    assert total == 6

    mstage = Usd.Stage.Open(str(master))
    master_total = sum(p.shape[0] for p in _instancer_positions(mstage))
    assert master_total == 6


def test_scene_xy_extent_includes_vegetation():
    """A vegetation-only scene must take its extent from positions_local."""
    from aodt_py.exporters.tiled_usd_exporter import _scene_xy_extent

    veg = InstanceLayer(
        positions_geo=np.zeros((2, 2), dtype=np.float64),
        usd_path="/World/vegetation",
        positions_local=np.array(
            [[100.0, 200.0, 0.0], [300.0, 600.0, 0.0]], dtype=np.float64
        ),
        frame=LayerFrame.LOCAL,
    )
    scene = SimpleNamespace(
        terrain=None, buildings=None, vegetation=veg,
    )
    assert _scene_xy_extent(scene) == (100.0, 200.0, 200.0, 400.0)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The accuracy grounding check applies the harmonizer's grounding rule.

A correctly grounded building on sloped terrain (base at the lowest
terrain under its base footprint, roof overhang included in the mesh)
must pass ``check_grounding_elev``; with the former box-centre sample it
failed by half the footprint relief.
"""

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
_scripts = str(SCRIPT_DIR.parent / "scripts")
if _scripts not in sys.path:
    sys.path.insert(1, _scripts)

pytest.importorskip("pxr")
pytest.importorskip("pyproj")

import accuracy_checks as acc  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

from aodt_py.harmonizers.terrain_buildings import (  # noqa: E402
    TerrainBuildingHarmonizer,
)
from aodt_py.scene_builder import SceneBuilder  # noqa: E402
from aodt_py.scene_data import (  # noqa: E402
    BuildingCollection,
    BuildingMesh,
    LayerFrame,
    TerrainMesh,
)


def _terrain():
    """Planar terrain z = 0.1 * x on a 10 m grid over [-100, 100]^2."""
    xs = np.arange(-100.0, 100.0 + 1e-9, 10.0)
    gx, gy = np.meshgrid(xs, xs)
    verts = np.column_stack([gx.ravel(), gy.ravel(), 0.1 * gx.ravel()])
    n = xs.size
    tris = []
    for r in range(n - 1):
        for c in range(n - 1):
            i = r * n + c
            tris += [[i, i + 1, i + n + 1], [i, i + n + 1, i + n]]
    return verts, np.asarray(tris, dtype=np.int64).ravel()


# Box faces as quads (bottom first); the USD mesh keeps them as quads.
_QUADS = [
    [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
    [2, 3, 7, 6], [0, 4, 7, 3], [1, 2, 6, 5],
]


def _overhang_building():
    """Base [10, 30] x [-5, 5] at z=50, roof 1 m wider on every side."""
    base = [[10, -5], [30, -5], [30, 5], [10, 5]]
    roof = [[9, -6], [31, -6], [31, 6], [9, 6]]
    return np.array(
        [[x, y, 50.0] for x, y in base] + [[x, y, 60.0] for x, y in roof],
        dtype=np.float64,
    )


def _grounded_stage():
    verts, tris = _terrain()
    scene = SceneBuilder()
    scene.terrain = TerrainMesh(
        vertices=verts, indices=tris.astype(np.uint32),
        frame=LayerFrame.LOCAL,
    )
    bv = _overhang_building()
    btris = [[q[0], q[1], q[2]] for q in _QUADS] + [
        [q[0], q[2], q[3]] for q in _QUADS
    ]
    coll = BuildingCollection(frame=LayerFrame.LOCAL, heights_absolute=True)
    coll.add(BuildingMesh(
        name="b", vertices=bv,
        indices=np.asarray(btris, dtype=np.uint32).ravel(),
    ))
    scene.buildings = coll
    TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    grounded = scene.buildings["b"].vertices

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    ground = UsdGeom.Mesh.Define(stage, "/World/ground_plane")
    ground.CreatePointsAttr([tuple(p) for p in verts])
    ground.CreateFaceVertexIndicesAttr([int(i) for i in tris])
    ground.CreateFaceVertexCountsAttr([3] * (len(tris) // 3))
    UsdGeom.Xform.Define(stage, "/World/buildings/exterior")
    mesh = UsdGeom.Mesh.Define(stage, "/World/buildings/exterior/b")
    mesh.CreatePointsAttr([tuple(p) for p in grounded])
    mesh.CreateFaceVertexIndicesAttr([i for q in _QUADS for i in q])
    mesh.CreateFaceVertexCountsAttr([4] * len(_QUADS))
    return stage, grounded


def test_grounding_check_passes_a_correct_export_on_a_slope(
    monkeypatch, tmp_path,
) -> None:
    stage, grounded = _grounded_stage()
    # harmonizer: lowest terrain under the base footprint (x=10 -> 1.0)
    assert grounded[:, 2].min() == pytest.approx(1.0)
    monkeypatch.setattr(acc, "run_gml", lambda *a, **k: tmp_path / "x.usd")
    monkeypatch.setattr(acc, "read_georef", lambda _p: {"stage": stage})
    monkeypatch.setattr(acc, "RESULTS", [])
    acc.check_grounding_elev(tmp_path)
    (name, ok, detail), = acc.RESULTS
    assert name == "grounding.elev_bases_on_terrain"
    assert ok, detail
    assert "p50=+0.000 m" in detail

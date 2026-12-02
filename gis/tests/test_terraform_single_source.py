# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terraform runs on terrain_unclipped; scene.terrain is re-derived by
clipping with the normalizer-recorded clip box (P2.6)."""

from __future__ import annotations

import dataclasses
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

import aodt_py.footprints as footprints_mod
import aodt_py.normalizer as normalizer_mod
from aodt_py.harmonizers.terrain_buildings import TerrainBuildingHarmonizer
from aodt_py.scene_data import BuildingCollection, BuildingMesh, LayerFrame, TerrainMesh


def _grid(lo, hi, n, z=0.0):
    xs = np.linspace(lo, hi, n)
    verts = np.array([[x, y, z] for y in xs for x in xs], dtype=np.float64)
    idx = []
    for r in range(n - 1):
        for c in range(n - 1):
            a = r * n + c
            idx += [a, a + 1, a + n, a + 1, a + n + 1, a + n]
    return verts, np.array(idx, dtype=np.uint32)


def _fake_footprint_triangles(vertices, indices=None, *, tol=0.1):
    lo = vertices[:, :2].min(axis=0)
    hi = vertices[:, :2].max(axis=0)
    tris = np.array([
        [[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0]],
        [[lo[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]],
    ])
    return tris, False


def _fake_terraform_module():
    mod = SimpleNamespace()

    def apply_terraforming(tv, ti, regions, **kw):
        out = tv.copy()
        out[:, 2] += 1.0
        return out, ti

    mod.apply_terraforming = apply_terraforming
    mod.smooth_building_base_heights = lambda regions, **kw: regions
    mod.laplacian_smooth_z = lambda tv, ti, prot, **kw: tv.copy()
    mod.compute_protected_mask = lambda tv, regions, **kw: np.zeros(tv.shape[0], dtype=bool)
    mod.compute_within_radius_mask = lambda tv, regions, **kw: np.ones(tv.shape[0], dtype=bool)
    return mod


def _clip_to_box(mesh: TerrainMesh, box) -> TerrainMesh:
    lo_x, lo_y, hi_x, hi_y = box
    v = mesh.vertices.copy()
    v[:, 0] = np.clip(v[:, 0], lo_x, hi_x)
    v[:, 1] = np.clip(v[:, 1], lo_y, hi_y)
    return dataclasses.replace(mesh, vertices=v)


def _scene() -> SimpleNamespace:
    verts_u, idx_u = _grid(-50.0, 150.0, 9)
    verts_c, idx_c = _grid(0.0, 100.0, 5)
    bverts = np.array([
        [40.0, 40.0, 0.0], [60.0, 40.0, 0.0], [60.0, 60.0, 0.0],
        [40.0, 60.0, 0.0], [40.0, 40.0, 20.0], [60.0, 60.0, 20.0],
    ])
    bidx = np.array([0, 1, 2, 0, 2, 3, 4, 1, 5, 4, 5, 2], dtype=np.uint32)
    return SimpleNamespace(
        buildings=BuildingCollection(
            buildings={"b0": BuildingMesh(name="b0", vertices=bverts, indices=bidx)},
            frame=LayerFrame.LOCAL,
        ),
        terrain=TerrainMesh(vertices=verts_c, indices=idx_c, frame=LayerFrame.LOCAL),
        terrain_unclipped=TerrainMesh(vertices=verts_u, indices=idx_u, frame=LayerFrame.LOCAL),
        terrain_clip_box=(0.0, 0.0, 100.0, 100.0),
        interiors=None,
        mobility=None,
    )


def test_terraform_on_unclipped_then_reclip(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "aodt_py.terraform_terrain", _fake_terraform_module(),
    )
    monkeypatch.setattr(
        footprints_mod, "footprint_triangles", _fake_footprint_triangles,
    )
    monkeypatch.setattr(normalizer_mod, "clip_terrain_to_box", _clip_to_box)

    scene = _scene()
    TerrainBuildingHarmonizer().run(
        scene, terraform=True, ground_buildings="never",
    )

    # terrain_unclipped carries the terraformed (+1 m) heights everywhere.
    np.testing.assert_allclose(scene.terrain_unclipped.vertices[:, 2], 1.0)

    # scene.terrain is the clipped view of the same mesh.
    tv = scene.terrain.vertices
    assert np.all(tv[:, 0] >= 0.0) and np.all(tv[:, 0] <= 100.0)
    assert np.all(tv[:, 1] >= 0.0) and np.all(tv[:, 1] <= 100.0)

    # Same Z at common XY.
    src = {(round(x, 6), round(y, 6)): z for x, y, z in scene.terrain_unclipped.vertices}
    for x, y, z in scene.terrain.vertices:
        key = (round(x, 6), round(y, 6))
        assert key in src
        assert src[key] == pytest.approx(z)

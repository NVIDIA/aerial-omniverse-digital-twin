# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""USD scene importer: prim classification."""
import logging

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from aodt_py.importers.usd_scene import _extract_meshes


def _write_mesh(stage, path, size):
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = np.array([[0, 0, 0], [size, 0, 0], [size, size, 0], [0, size, 0]], dtype=float)
    mesh.GetPointsAttr().Set([tuple(p) for p in pts])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
    mesh.GetFaceVertexCountsAttr().Set([3, 3])


def test_visual_render_copy_does_not_replace_simulation_exterior(tmp_path):
    """A textured export carries each building twice: the gated exterior
    under /World/buildings/exterior and its raw render copy under /visual
    with the same prim name. Only the exterior is simulation geometry."""
    path = str(tmp_path / "scene.usd")
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    _write_mesh(stage, "/World/buildings/exterior/bldg_a", 10.0)
    _write_mesh(stage, "/visual/bldg_a", 7.0)          # traversed after /World
    stage.GetRootLayer().Save()

    buildings, _terrain, _vertical_crs = _extract_meshes([path], terrain_included=False, cleanup="never")
    assert list(buildings) == ["bldg_a"]
    assert buildings["bldg_a"]["vertices"][:, 0].max() == pytest.approx(10.0)


def test_visual_scope_skips_are_counted_at_warning(tmp_path, caplog):
    """Prims under any scope named 'visual' are dropped; that must be visible
    in the log as one WARNING with the count, not only at DEBUG."""
    path = str(tmp_path / "scene.usd")
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    _write_mesh(stage, "/World/buildings/exterior/bldg_a", 10.0)
    _write_mesh(stage, "/visual/bldg_a", 7.0)
    _write_mesh(stage, "/World/Visual/bldg_b", 5.0)
    stage.GetRootLayer().Save()

    with caplog.at_level(logging.WARNING, logger="aodt_py.importers.usd_scene"):
        buildings, _terrain, _vertical_crs = _extract_meshes([path], terrain_included=False, cleanup="never")
    assert list(buildings) == ["bldg_a"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "Skipped 2 mesh prim(s)" in warnings[0]

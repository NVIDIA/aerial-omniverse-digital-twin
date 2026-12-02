# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``aodt-usd`` CLI runs the same building-shell gate as the job runner."""

import os
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import aodt_py.cli_aodt_usd as cli_usd


class _ResolvedFrame:
    scene_crs = "EPSG:32633"
    anchor_x = 0.0
    anchor_y = 0.0


class _RecordingScene:
    """Stands in for SceneBuilder and records the pipeline stages called."""

    def __init__(self):
        self.calls = []
        self.buildings = []
        self.interiors = {}
        self.mobility = None
        self.frame = _ResolvedFrame()

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append(name)
            return {}
        return record


def _run(monkeypatch, tmp_path, *extra):
    scene = _RecordingScene()
    monkeypatch.setattr(cli_usd, "SceneBuilder", lambda: scene)
    argv = ["aodt-usd", str(tmp_path / "in.usd"), "-o", str(tmp_path / "out.usd"), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    cli_usd.main()
    return scene.calls


def test_cli_runs_shell_gate_after_harmonize_before_interiors(monkeypatch, tmp_path):
    calls = _run(monkeypatch, tmp_path)
    assert calls.count("clean_building_shells") == 1
    assert calls.index("harmonize") < calls.index("clean_building_shells")
    assert calls.index("clean_building_shells") < calls.index("build_interiors")
    assert calls.index("clean_building_shells") < calls.index("export")


def test_cli_runs_shell_gate_without_interiors(monkeypatch, tmp_path):
    calls = _run(monkeypatch, tmp_path, "--disable-interiors")
    assert "build_interiors" not in calls
    assert calls.count("clean_building_shells") == 1


def test_cli_hashes_after_last_geometry_change_before_export(monkeypatch, tmp_path):
    calls = _run(monkeypatch, tmp_path, "--enable-mobility")
    assert calls.count("compute_global_hashes") == 1
    for stage in ("clean_building_shells", "build_interiors", "generate_mobility"):
        assert calls.index(stage) < calls.index("compute_global_hashes")
    assert calls.index("compute_global_hashes") < calls.index("export")


def _write_box(stage, path, x0, size, height):
    """Closed, outward-wound box mesh of one building."""
    from pxr import UsdGeom

    x1 = x0 + size
    pts = [(x0, 0, 0), (x1, 0, 0), (x1, size, 0), (x0, size, 0),
           (x0, 0, height), (x1, 0, height), (x1, size, height), (x0, size, height)]
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    tris = []
    for a, b, c, d in quads:
        tris += [a, b, c, a, c, d]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(pts)
    mesh.GetFaceVertexIndicesAttr().Set(tris)
    mesh.GetFaceVertexCountsAttr().Set([3] * (len(tris) // 3))


def _write_scene(tmp_path):
    from pxr import Usd, UsdGeom

    src = tmp_path / "in.usd"
    stage = Usd.Stage.CreateNew(str(src))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    _write_box(stage, "/World/buildings/exterior/bldg_a", 0.0, 10.0, 12.0)
    _write_box(stage, "/World/buildings/exterior/bldg_b", 30.0, 8.0, 9.0)
    stage.GetRootLayer().Save()
    return src


def _exported_hashes(out):
    import numpy as np
    from pxr import Usd, UsdGeom

    exported = Usd.Stage.Open(str(out))
    result = {}
    for prim in exported.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or "/exterior/" not in str(prim.GetPath()):
            continue
        faces = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
        attr = prim.GetAttribute("primvars:GlobalSurfaceHash")
        assert attr.IsValid(), f"{prim.GetPath()} has no GlobalSurfaceHash"
        hashes = np.asarray(attr.Get(), dtype=np.uint64)
        assert len(hashes) == len(faces)
        result[str(prim.GetPath())] = hashes
    return result


def test_cli_exports_nonzero_global_surface_hash(monkeypatch, tmp_path):
    """End to end through the real SceneBuilder on a georeferenced scene:
    every exterior triangle carries a non-zero GlobalSurfaceHash."""
    import numpy as np

    from aodt_py.scene_builder import SceneBuilder

    def georeferenced():
        scene = SceneBuilder()
        scene.set_scene_crs("EPSG:32633")
        scene.set_scene_anchor(45.0, 15.0)
        return scene

    monkeypatch.setattr(cli_usd, "SceneBuilder", georeferenced)
    src = _write_scene(tmp_path)
    out = tmp_path / "out.usd"
    argv = ["aodt-usd", str(src), "-o", str(out), "--disable-interiors"]
    monkeypatch.setattr(sys, "argv", argv)
    cli_usd.main()

    hashes = _exported_hashes(out)
    assert len(hashes) == 2
    for path, h in hashes.items():
        assert np.all(h != 0), f"{path} has zero hashes"


def test_cli_without_georeference_exports_zero_hash(monkeypatch, tmp_path, caplog):
    """A USD-only input has no scene frame: the CLI still exports, with
    zero hashes and one warning, instead of failing in the hash step."""
    import logging

    import numpy as np

    src = _write_scene(tmp_path)
    out = tmp_path / "out.usd"
    argv = ["aodt-usd", str(src), "-o", str(out), "--disable-interiors"]
    monkeypatch.setattr(sys, "argv", argv)
    with caplog.at_level(logging.WARNING, logger="aodt-usd"):
        cli_usd.main()

    hashes = _exported_hashes(out)
    assert len(hashes) == 2
    for h in hashes.values():
        assert np.all(h == 0)
    assert any("GlobalSurfaceHash" in r.getMessage() for r in caplog.records)

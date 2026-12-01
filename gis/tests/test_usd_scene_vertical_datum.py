# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""USD import: merged input files must declare one vertical datum."""

from __future__ import annotations

import pytest

pytest.importorskip("pxr")

from pxr import Sdf, Usd, UsdGeom  # noqa: E402

from aodt_py.importers.usd_scene import _extract_meshes  # noqa: E402


def _stage(path, datum, name):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    if datum is not None:
        world.CreateAttribute(
            "asim:vertical_datum", Sdf.ValueTypeNames.String,
        ).Set(datum)
    mesh = UsdGeom.Mesh.Define(stage, f"/World/buildings/{name}")
    mesh.CreatePointsAttr([(0, 0, 0), (10, 0, 0), (10, 10, 5)])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.CreateFaceVertexCountsAttr([3])
    stage.Save()
    return str(path)


def test_different_vertical_datums_raise_naming_the_files(tmp_path) -> None:
    a = _stage(tmp_path / "a.usda", "egm96", "a")
    b = _stage(tmp_path / "b.usda", "ellipsoid", "b")
    with pytest.raises(ValueError, match="vertical_datum") as exc:
        _extract_meshes([a, b], terrain_included=False, cleanup="never")
    assert a in str(exc.value) and b in str(exc.value)


def test_unrecognised_and_recognised_datum_raise(tmp_path) -> None:
    a = _stage(tmp_path / "a.usda", "egm96", "a")
    b = _stage(tmp_path / "b.usda", "local-height", "b")
    with pytest.raises(ValueError, match="vertical_datum"):
        _extract_meshes([a, b], terrain_included=False, cleanup="never")


@pytest.mark.parametrize("second", ["EPSG:5773", "EGM96"])
def test_one_datum_spelled_twice_merges(tmp_path, second) -> None:
    a = _stage(tmp_path / "a.usda", "egm96", "a")
    b = _stage(tmp_path / "b.usda", second, "b")
    buildings, _, vcrs = _extract_meshes(
        [a, b], terrain_included=False, cleanup="never",
    )
    assert set(buildings) == {"a", "b"}
    assert vcrs == "EPSG:5773"


def test_declared_and_missing_datum_raise_naming_the_file(tmp_path) -> None:
    """A file without the attribute must not take the other file's datum."""
    a = _stage(tmp_path / "a.usda", "egm96", "a")
    b = _stage(tmp_path / "b.usda", None, "b")
    with pytest.raises(ValueError, match="without asim:vertical_datum") as exc:
        _extract_meshes([a, b], terrain_included=False, cleanup="never")
    assert f"{b}=(not declared)" in str(exc.value)
    assert a in str(exc.value)


def test_files_without_a_datum_merge_without_one(tmp_path) -> None:
    """No file declares a datum: the merge carries none (the job's applies)."""
    a = _stage(tmp_path / "a.usda", None, "a")
    b = _stage(tmp_path / "b.usda", None, "b")
    buildings, _, vcrs = _extract_meshes(
        [a, b], terrain_included=False, cleanup="never",
    )
    assert set(buildings) == {"a", "b"}
    assert vcrs is None


def test_unknown_datum_reads_as_no_datum(tmp_path) -> None:
    """An export that states "unknown" merges like a file without the attribute."""
    a = _stage(tmp_path / "a.usda", "unknown", "a")
    b = _stage(tmp_path / "b.usda", None, "b")
    buildings, _, vcrs = _extract_meshes([a, b], terrain_included=False, cleanup="never")
    assert set(buildings) == {"a", "b"}
    assert vcrs is None


def test_usd_job_does_not_set_an_unknown_datum(tmp_path, monkeypatch) -> None:
    """The USD job hands only a real datum to SceneBuilder.set_vertical_datum."""
    from aodt_py.jobs import usd as usd_job

    calls = []

    class _Scene:
        def __init__(self):
            self.sources = type("S", (), {"add": lambda *a, **k: None})()

        def import_buildings(self, *a, **k):
            pass

        def import_terrain(self, *a, **k):
            pass

        def set_scene_crs(self, crs):
            pass

        def set_scene_anchor(self, lat, lon):
            pass

        def set_vertical_datum(self, datum):
            calls.append(datum)

    monkeypatch.setattr(usd_job, "SceneBuilder", _Scene)
    monkeypatch.setattr(usd_job, "run_pipeline", lambda *a, **k: None)
    for datum in ("unknown", "ellipsoid"):
        monkeypatch.setattr(usd_job, "_extract_georef_from_usd",
                            lambda path, d=datum: ("EPSG:32654", 35.66, 139.74, d, 0.0))
        usd_job.run({"job": "usd", "output": str(tmp_path / "x.usd"),
                     "files": [str(tmp_path / "in.usd")], "terrain_included": False})
    assert calls == ["ellipsoid"]

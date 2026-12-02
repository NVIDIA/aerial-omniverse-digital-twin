# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-consumer georeferencing contract test (P3.4).

Mirrors the consumer formula in ``mobility/mobility_model/utils.py``
(``CoordinateTransformer``) and ``sim/src_py/aodt/stage/world_reader.py``:
both read ``asim:crs``, ``asim:center_lat`` and ``asim:center_lon`` from
``/World/ground_plane`` plus ``metersPerUnit`` and reconstruct world
coordinates as::

    to_proj = Transformer.from_crs(CRS.from_epsg(4326), CRS(asim_crs), always_xy=True)
    xc, yc = to_proj.transform(center_lon, center_lat)
    x_usd = (x_proj - xc) / metersPerUnit ; y_usd likewise

Neither consumer can be imported here (warp); this file is the contract.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import numpy as np
import pytest

pytest.importorskip("pxr")
pytest.importorskip("pyproj")

from pxr import Usd, UsdGeom
from pyproj import CRS, Transformer

from aodt_py.crs import detect_axis_swap
from aodt_py.exporters.aodt_usd_exporter import AodtUsdExporter
from aodt_py.scene_builder import SceneBuilder
from aodt_py.scene_data import BuildingCollection, BuildingMesh, LayerFrame

# Consumer formula (see module docstring).
def _consumer_anchor(asim_crs: str, center_lon: float, center_lat: float):
    to_proj = Transformer.from_crs(
        CRS.from_epsg(4326), CRS(asim_crs), always_xy=True,
    )
    return to_proj.transform(center_lon, center_lat)


def _box_verts(x0: float, y0: float, s: float = 10.0, h: float = 20.0):
    return np.array([
        [x0, y0, 0], [x0 + s, y0, 0], [x0 + s, y0 + s, 0], [x0, y0 + s, 0],
        [x0, y0, h], [x0 + s, y0, h], [x0 + s, y0 + s, h], [x0, y0 + s, h],
    ], dtype=np.float64)


_BOX_IDX = np.array([
    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
    2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
], dtype=np.uint32)


def _scene_with_building(verts: np.ndarray, **coll_kw) -> SceneBuilder:
    scene = SceneBuilder()
    coll = BuildingCollection(**coll_kw)
    coll.add(BuildingMesh(name="b0", vertices=verts.copy(), indices=_BOX_IDX))
    scene.buildings = coll
    return scene


def _assert_contract(usd_path: Path, orig_proj: np.ndarray, units: str) -> None:
    """Assert every original projected vertex lands where the consumer
    formula reconstructs it, plus the shared georef attrs."""
    stage = Usd.Stage.Open(str(usd_path))
    assert stage is not None
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    if units == "m":
        assert mpu == 1.0

    gp = stage.GetPrimAtPath("/World/ground_plane")
    asim_crs = gp.GetAttribute("asim:crs").Get()
    center_lat = gp.GetAttribute("asim:center_lat").Get()
    center_lon = gp.GetAttribute("asim:center_lon").Get()
    assert gp.GetAttribute("asim:center_z").Get() == 0.0

    world = stage.GetPrimAtPath("/World")
    assert world.GetAttribute("asim:crs").Get() == asim_crs
    assert world.GetAttribute("asim:center_lat").Get() == center_lat
    assert world.GetAttribute("asim:center_lon").Get() == center_lon
    assert world.GetAttribute("asim:center_z").Get() == 0.0

    xc, yc = _consumer_anchor(asim_crs, center_lon, center_lat)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/buildings/exterior/b0"))
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)

    expected_xy = (orig_proj[:, :2] - np.array([xc, yc])) / mpu
    np.testing.assert_allclose(pts[:, :2], expected_xy, atol=1e-3)


@pytest.mark.parametrize("units", ["m", "cm"])
def test_contract_scene_crs_building_centroid_anchor(tmp_path, units):
    """EPSG:32654 scene; anchor resolves to the building AABB centroid."""
    verts = _box_verts(390000.0, 3950000.0)
    scene = _scene_with_building(verts, frame=LayerFrame.SCENE)
    scene.set_scene_crs("EPSG:32654")
    scene.normalize()

    out = tmp_path / f"scene_{units}.usd"
    AodtUsdExporter().export(scene, str(out), units=units)
    _assert_contract(out, verts, units)


@pytest.mark.parametrize("units", ["m", "cm"])
def test_contract_explicit_anchor(tmp_path, units):
    """Explicit ``set_scene_anchor`` 500 m from the building centroid —
    buildings are localised too."""
    verts = _box_verts(390000.0, 3950000.0)
    scene = _scene_with_building(verts, frame=LayerFrame.SCENE)
    scene.set_scene_crs("EPSG:32654")

    cx = 0.5 * (verts[:, 0].min() + verts[:, 0].max())
    cy = 0.5 * (verts[:, 1].min() + verts[:, 1].max())
    to_geo = Transformer.from_crs("EPSG:32654", "EPSG:4326", always_xy=True)
    anchor_lon, anchor_lat = to_geo.transform(cx + 500.0, cy)
    scene.set_scene_anchor(anchor_lat, anchor_lon)

    scene.normalize()
    out = tmp_path / f"scene_anchor_{units}.usd"
    AodtUsdExporter().export(scene, str(out), units=units)
    _assert_contract(out, verts, units)


def test_contract_northing_first_source_crs(tmp_path):
    """Buildings SOURCE in EPSG:6677 (authority order N,E) fed in authority
    order through the GML-style ``detect_axis_swap`` swap; scene CRS EPSG:6691.
    Proves axis handling end-to-end."""
    to_src = Transformer.from_crs("EPSG:4326", "EPSG:6677", always_xy=True)
    e0, n0 = to_src.transform(139.85, 36.5)

    # Vertex coordinates arrive in authority order (northing, easting).
    box_ne = _box_verts(0.0, 0.0)
    box_ne[:, 0] += n0
    box_ne[:, 1] += e0
    verts_xy = box_ne.copy()
    if detect_axis_swap(box_ne, "EPSG:6677"):
        verts_xy[:, [0, 1]] = box_ne[:, [1, 0]]

    scene = _scene_with_building(
        verts_xy, frame=LayerFrame.SOURCE, source_crs="EPSG:6677",
    )
    scene.set_scene_crs("EPSG:6691")
    scene.normalize()

    to_scene = Transformer.from_crs("EPSG:6677", "EPSG:6691", always_xy=True)
    ex, ey = to_scene.transform(verts_xy[:, 0], verts_xy[:, 1])
    orig_proj = np.column_stack([ex, ey])

    out = tmp_path / "scene_6677.usd"
    AodtUsdExporter().export(scene, str(out), units="m")
    _assert_contract(out, orig_proj, "m")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Instanced vegetation: exact per-instance ECEF placement (P2.7)."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import numpy as np
import pytest

pytest.importorskip("pyproj")

import pyproj

from aodt_py.cesium3dtiles.helpers import _instance_translations_enu

TOKYO_LON, TOKYO_LAT = 139.7671, 35.6812


def _enu_basis(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat_r, lon_r = math.radians(lat_deg), math.radians(lon_deg)
    e = np.array([-math.sin(lon_r), math.cos(lon_r), 0.0])
    n = np.array([
        -math.sin(lat_r) * math.cos(lon_r),
        -math.sin(lat_r) * math.sin(lon_r),
        math.cos(lat_r),
    ])
    u = np.array([
        math.cos(lat_r) * math.cos(lon_r),
        math.cos(lat_r) * math.sin(lon_r),
        math.sin(lat_r),
    ])
    return np.column_stack([e, n, u])


def test_instance_translations_reconstruct_exact_ecef():
    """transform @ [E,N,U,1] must reproduce the per-instance ECEF to 1e-6 m."""
    crs = "EPSG:32654"
    anchor_x, anchor_y = pyproj.Transformer.from_crs(
        "EPSG:4326", crs, always_xy=True,
    ).transform(TOKYO_LON, TOKYO_LAT)

    xy = np.array([[0.0, 0.0], [300.0, 0.0]])
    z = np.array([10.0, 10.0])

    translations, transform, lon, lat = _instance_translations_enu(
        xy, z, anchor_x, anchor_y, crs,
    )
    assert translations.shape == (2, 3)
    assert len(transform) == 16
    assert lon.shape == lat.shape == (2,)

    to_ecef = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    m = np.asarray(transform, dtype=np.float64).reshape(4, 4).T
    for i in range(2):
        # glTF Y-up translation (E, U, -N) -> ENU vector
        enu = np.array([
            translations[i, 0], -translations[i, 2], translations[i, 1], 1.0,
        ])
        ecef = m @ enu
        expected = np.asarray(to_ecef.transform(lon[i], lat[i], z[i]))
        np.testing.assert_allclose(ecef[:3], expected, atol=1e-6)


def test_naive_grid_offset_differs_from_exact():
    """The old ENU-at-chunk-centre + grid-offset approach must differ by
    > 0.5 m for instances 300 m apart in EPSG:32654 at Tokyo (meridian
    convergence ~0.7 deg) — demonstrating the bug this fixes."""
    crs = "EPSG:32654"
    anchor_x, anchor_y = pyproj.Transformer.from_crs(
        "EPSG:4326", crs, always_xy=True,
    ).transform(TOKYO_LON, TOKYO_LAT)

    xy = np.array([[0.0, 0.0], [300.0, 0.0]])
    z = np.array([10.0, 10.0])

    to_geo = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    to_ecef = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)

    # Naive: single ENU frame at the chunk centre + axis-aligned grid offsets.
    cx, cy = xy.mean(axis=0)
    c_lon, c_lat = to_geo.transform(anchor_x + cx, anchor_y + cy)
    c_z = float(z.mean())
    origin = np.asarray(to_ecef.transform(c_lon, c_lat, c_z))
    basis = _enu_basis(c_lat, c_lon)
    naive = origin + (np.column_stack([xy - [cx, cy], z - c_z]) @ basis.T)

    # Exact: per-instance lon/lat -> ECEF.
    lon_i, lat_i = to_geo.transform(anchor_x + xy[:, 0], anchor_y + xy[:, 1])
    exact = np.column_stack(to_ecef.transform(lon_i, lat_i, z))

    err = np.linalg.norm(naive - exact, axis=1)
    assert err.max() > 0.5


def _veg_stage(up_axis_token, position):
    """Minimal stage: one PointInstancer with one instance and a tiny
    triangle prototype mesh."""
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, up_axis_token)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    stage.DefinePrim("/World/vegetation/proto")
    mesh = UsdGeom.Mesh.Define(stage, "/World/vegetation/proto/mesh")
    mesh.GetPointsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    mesh.GetFaceVertexCountsAttr().Set([3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])

    instancer = UsdGeom.PointInstancer.Define(stage, "/World/vegetation/instancer")
    instancer.GetPrototypesRel().AddTarget("/World/vegetation/proto")
    instancer.GetPositionsAttr().Set([Gf.Vec3f(*position)])
    return stage


@pytest.mark.parametrize("up_axis,stored", [
    ("z", (10.0, 20.0, 5.0)),     # Z-up: stored as scene coords directly
    ("y", (10.0, 5.0, -20.0)),    # Y-up: (x, up, -north)
])
def test_export_instanced_veg_normalizes_up_axis(
    tmp_path, monkeypatch, up_axis, stored,
):
    """Z-up and Y-up stages must hand identical (xy, z) to
    _instance_translations_enu — Y-up positions are remapped first."""
    pxr = pytest.importorskip("pxr")
    import aodt_py.cesium3dtiles.helpers as helpers

    captured = {}

    def fake_translations(xy, z, anchor_x, anchor_y, crs):
        captured["xy"] = np.asarray(xy, dtype=np.float64).copy()
        captured["z"] = np.asarray(z, dtype=np.float64).copy()
        n = len(captured["z"])
        return (
            np.zeros((n, 3)),
            [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0],
            np.full(n, TOKYO_LON), np.full(n, TOKYO_LAT),
        )

    monkeypatch.setattr(helpers, "_instance_translations_enu", fake_translations)
    monkeypatch.setattr(helpers, "_write_instanced_glb", lambda *a, **k: None)

    stage = _veg_stage(getattr(pxr.UsdGeom.Tokens, up_axis), stored)
    ok = helpers._export_instanced_vegetation(
        stage, "/World/vegetation/instancer", "veg",
        tmp_path / "tmp", tmp_path / "out",
        crs="EPSG:32654", lat=TOKYO_LAT, lon=TOKYO_LON, center_z=2.0,
    )
    assert ok
    np.testing.assert_allclose(captured["xy"], [[10.0, 20.0]])
    np.testing.assert_allclose(captured["z"], [7.0])  # 5 + center_z


def test_export_instanced_veg_rejects_x_up(tmp_path, monkeypatch):
    pxr = pytest.importorskip("pxr")
    import aodt_py.cesium3dtiles.helpers as helpers

    # USD only allows Y/Z up axes, so fake the getter to reach the guard.
    stage = _veg_stage(pxr.UsdGeom.Tokens.z, (10.0, 20.0, 5.0))
    monkeypatch.setattr(
        helpers.UsdGeom, "GetStageUpAxis", lambda s: pxr.UsdGeom.Tokens.x,
    )
    with pytest.raises(ValueError, match="up axis"):
        helpers._export_instanced_vegetation(
            stage, "/World/vegetation/instancer", "veg",
            tmp_path / "tmp", tmp_path / "out",
            crs="EPSG:32654", lat=TOKYO_LAT, lon=TOKYO_LON,
        )

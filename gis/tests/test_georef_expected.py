# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expected georeferencing outputs: run flat GML jobs and compare the exported
USD georeferencing + sampled world-space building vertices against committed
expected outputs in ``tests/expected/georef_<name>.json``.

Set ``AODT_UPDATE_EXPECTED=1`` to (re)generate the expected files instead of asserting.
"""

import json
import os
import sys
import pathlib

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

pytest.importorskip("pycitygml")
pytest.importorskip("pxr")
pytest.importorskip("pyproj")

import accuracy_checks as acc  # noqa: E402

EXPECTED_DIR = SCRIPT_DIR / "expected"
UPDATE_EXPECTED = os.environ.get("AODT_UPDATE_EXPECTED") == "1"

CASES = {
    "tokyo": acc.TOKYO,
    "helsinki": acc.HELSINKI,
    "utm19s": [str(acc.GML_SRC / "synthetic_utm19s.gml")],
}


def _building_meshes_world(stage, root="/World/buildings/exterior"):
    """(prim_path -> world-space metre vertices) sorted by prim path."""
    from pxr import Usd, UsdGeom
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    prims = [
        p for p in Usd.PrimRange(stage.GetPrimAtPath(root))
        if p.IsA(UsdGeom.Mesh)
    ]
    prims.sort(key=lambda p: p.GetPath().pathString)
    out = []
    for prim in prims:
        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if not pts:
            continue
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        out.append(np.array([xf.Transform(p) for p in pts],
                            dtype=np.float64) * mpu)
    return mpu, out


def _build_record(usd_path):
    g = acc.read_georef(usd_path)
    mpu, meshes = _building_meshes_world(g["stage"])
    n = len(meshes)
    picks = sorted({0, n // 4, n // 2, 3 * n // 4, n - 1})
    anchor = np.array([g["anchor_x"], g["anchor_y"], 0.0])
    verts = [(meshes[i][0] + anchor).tolist() for i in picks]
    return {
        "asim_crs": g["asim:crs"],
        "center_lat": g["asim:center_lat"],
        "center_lon": g["asim:center_lon"],
        "anchor_x": g["anchor_x"],
        "anchor_y": g["anchor_y"],
        "meters_per_unit": mpu,
        "vertices": verts,
    }, g


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("georef_expected")


@pytest.mark.parametrize("name", list(CASES))
def test_georef_expected(out_dir, name):
    usd = acc.run_gml(out_dir, f"expected_{name}", CASES[name])
    record, g = _build_record(usd)

    expected_path = EXPECTED_DIR / f"georef_{name}.json"
    if UPDATE_EXPECTED:
        expected_path.parent.mkdir(parents=True, exist_ok=True)
        expected_path.write_text(json.dumps(record, indent=2))
        pytest.skip(f"wrote {expected_path}")

    want = json.loads(expected_path.read_text())
    assert record["asim_crs"] == want["asim_crs"]
    assert record["center_lat"] == pytest.approx(want["center_lat"], abs=1e-8)
    assert record["center_lon"] == pytest.approx(want["center_lon"], abs=1e-8)
    assert record["anchor_x"] == pytest.approx(want["anchor_x"], abs=1e-6)
    assert record["anchor_y"] == pytest.approx(want["anchor_y"], abs=1e-6)
    assert record["meters_per_unit"] == pytest.approx(want["meters_per_unit"], abs=1e-6)
    np.testing.assert_allclose(
        record["vertices"], want["vertices"], atol=0.01,
        err_msg=f"sampled world vertices drifted from {expected_path}",
    )

    if name == "utm19s":
        assert record["asim_crs"] == "EPSG:32719"
        assert record["center_lat"] < 0
        assert record["center_lon"] < 0
        # Independent: USD exterior vertices (+anchor) in EPSG:32719 land on
        # the posList E,N written into the GML (cm level). Compared in XY
        # only: with no terrain the flat job grounds every base to z=0
        # (surveyed ~550 m in the fixture), so z is asserted separately.
        from scipy.spatial import cKDTree
        # lonlat_order=True keeps the file's own (E, N, h) column order.
        src = acc.gml_points(CASES[name], lonlat_order=True)
        _, meshes = _building_meshes_world(g["stage"])
        got = np.vstack(meshes) + np.array(
            [g["anchor_x"], g["anchor_y"], 0.0]
        )
        d, _ = cKDTree(src[:, :2]).query(got[:, :2], k=1)
        assert d.max() < 0.01, (
            f"max XY NN distance to a GML vertex: {d.max() * 100:.1f} cm"
        )
        assert abs(got[:, 2].min()) < 0.01, "flat job must ground bases to z=0"
        assert g["asim:vertical_datum"] == "unknown"

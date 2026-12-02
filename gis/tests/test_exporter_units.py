# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression: vegetation ground offset is applied in scene units (P2.1)."""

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

from pxr import Usd, UsdGeom

from aodt_py.exporters.aodt_usd_exporter import AodtUsdExporter
from aodt_py.scene_data import InstanceLayer, LayerFrame, Prototype, SceneFrame


PROTO_USDA = """#usda 1.0
(
    defaultPrim = "TreeProto"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "TreeProto"
{
    def Mesh "canopy"
    {
        float3[] points = [(-1, -1, -2), (1, -1, -2), (0, 1, 8)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }
}
"""


def _scene(tmp_path: Path) -> SimpleNamespace:
    proto_path = tmp_path / "tree_proto.usda"
    proto_path.write_text(PROTO_USDA)
    proto = Prototype(
        name="tree_proto",
        path=str(proto_path),
        total_height_m=10.0,
        total_width_m=2.0,
        ground_offset_m=2.0,
        object_type="tree",
    )
    veg = InstanceLayer(
        positions_geo=np.array([[139.0, 35.0], [139.001, 35.0]], dtype=np.float64),
        usd_path="/World/vegetation",
        positions_local=np.array([[10.0, 20.0, 5.0], [30.0, 40.0, 6.0]], dtype=np.float64),
        scales=np.ones((2, 3), dtype=np.float64),
        prototype=proto,
        frame=LayerFrame.LOCAL,
    )
    return SimpleNamespace(
        buildings=None, terrain=None, interiors=None,
        mobility=None, vegetation=veg, frame=None,
    )


def _instancer_z_m(path: Path) -> np.ndarray:
    stage = Usd.Stage.Open(str(path))
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    z = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.PointInstancer):
            pos = UsdGeom.PointInstancer(prim).GetPositionsAttr().Get()
            z.extend(float(p[2]) * mpu for p in pos)
    return np.asarray(z)


def test_vegetation_ground_offset_same_in_m_and_cm(tmp_path):
    out_m = tmp_path / "scene_m.usd"
    out_cm = tmp_path / "scene_cm.usd"
    AodtUsdExporter().export(_scene(tmp_path), str(out_m), units="m")
    AodtUsdExporter().export(_scene(tmp_path), str(out_cm), units="cm")

    z_m = _instancer_z_m(out_m)
    z_cm = _instancer_z_m(out_cm)
    assert z_m.size == 2 and z_cm.size == 2
    np.testing.assert_allclose(z_m, z_cm, atol=1e-6)
    # local z + ground_offset_m * scale_z
    np.testing.assert_allclose(z_m, [7.0, 8.0], atol=1e-6)


@pytest.mark.parametrize("frame_datum, written", [("ellipsoid", "ellipsoid"), (None, "unknown")])
def test_export_always_writes_the_vertical_datum(tmp_path, frame_datum, written):
    """/World and the metadata file state the datum; "unknown" when the frame has none.

    The frame has none when a layer's datum is unknown or the buildings were
    grounded on a synthetic plane (the CityGML job without terrain).
    """
    import json

    frame = SceneFrame(scene_crs="EPSG:32654", anchor_lat=35.66, anchor_lon=139.74,
                       anchor_x=386000.0, anchor_y=3947000.0, vertical_datum=frame_datum)
    scene = SimpleNamespace(buildings=None, terrain=None, interiors=None,
                            mobility=None, vegetation=None, frame=frame)
    out = tmp_path / "scene.usd"
    AodtUsdExporter().export(scene, str(out), units="m")
    stage = Usd.Stage.Open(str(out))
    assert stage.GetPrimAtPath("/World").GetAttribute("asim:vertical_datum").Get() == written
    meta = json.loads((tmp_path / "scene_metadata.json").read_text())
    assert meta["vertical_datum"] == written

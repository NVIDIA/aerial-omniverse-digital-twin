# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-format read helpers."""

from __future__ import annotations

import gzip
import json
import pathlib

import numpy as np
from pxr import Usd, UsdGeom


def load_json_maybe_gzip(path: pathlib.Path) -> dict:
    """Load JSON; decompress if gzip magic present."""
    raw = path.read_bytes()
    if len(raw) >= 2 and raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def usd_z_range(usd_path: pathlib.Path) -> tuple[float, float]:
    stage = Usd.Stage.Open(str(usd_path))
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    z_min, z_max = float("inf"), float("-inf")
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if pts:
                arr = np.array(pts)
                z_min = min(z_min, float(arr[:, 2].min()) * mpu)
                z_max = max(z_max, float(arr[:, 2].max()) * mpu)
    return z_min, z_max


def usd_terrain_z_range(usd_path: pathlib.Path) -> tuple[float, float] | None:
    stage = Usd.Stage.Open(str(usd_path))
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    prim = stage.GetPrimAtPath("/World/ground_plane")
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
        return None
    pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
    if not pts:
        return None
    arr = np.array(pts)
    return float(arr[:, 2].min()) * mpu, float(arr[:, 2].max()) * mpu


def usd_building_verts(usd_path: pathlib.Path) -> dict[str, np.ndarray]:
    stage = Usd.Stage.Open(str(usd_path))
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    result = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        if "/buildings/exterior/" not in path:
            continue
        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if pts:
            result[prim.GetName()] = np.array(pts, dtype=np.float64) * mpu
    return result


def usd_vegetation_count(usd_path: pathlib.Path) -> int:
    stage = Usd.Stage.Open(str(usd_path))
    total = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.PointInstancer):
            positions = UsdGeom.PointInstancer(prim).GetPositionsAttr().Get()
            if positions:
                total += len(positions)
    return total


def geojson_veg_count(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    data = json.loads(path.read_text())
    return len(data.get("features", []))


def tileset_bounding_heights(tileset_dir: pathlib.Path) -> tuple[float, float] | None:
    ts_path = tileset_dir / "tileset.json"
    if not ts_path.exists():
        return None
    ts = load_json_maybe_gzip(ts_path)
    bv = ts.get("root", {}).get("boundingVolume", {})
    region = bv.get("region")
    if region and len(region) >= 6:
        return float(region[4]), float(region[5])
    box = bv.get("box")
    if box and len(box) >= 12:
        cz = box[2]
        hz = box[11]
        return cz - hz, cz + hz
    return None


def geotiff_z_range(tif_path: pathlib.Path) -> tuple[float, float]:
    import rasterio

    with rasterio.open(str(tif_path)) as ds:
        data = ds.read(1)
        nd = ds.nodata
        if nd is not None:
            valid = data[data != nd]
        else:
            valid = data[np.isfinite(data)]
        return float(valid.min()), float(valid.max())

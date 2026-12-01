# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Building / vegetation / ground contact checks."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Usd, UsdGeom


def _mpu(stage: Usd.Stage) -> float:
    return float(UsdGeom.GetStageMetersPerUnit(stage))


def _mesh_points_world_meters(
    prim: Usd.Prim,
    mpu: float,
    xf_cache: UsdGeom.XformCache,
) -> np.ndarray | None:
    """Mesh points transformed to stage world space, then scaled to meters."""
    pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
    if not pts:
        return None
    xform = xf_cache.GetLocalToWorldTransform(prim)
    local = np.asarray(pts, dtype=np.float64)
    world = np.empty_like(local)
    for i, p in enumerate(local):
        wp = xform.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        world[i, 0] = wp[0]
        world[i, 1] = wp[1]
        world[i, 2] = wp[2]
    return world * mpu


def mesh_bbox_meters(stage: Usd.Stage, path: str) -> tuple[np.ndarray, np.ndarray] | None:
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
        return None
    xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    arr = _mesh_points_world_meters(prim, _mpu(stage), xf_cache)
    if arr is None:
        return None
    return arr.min(axis=0), arr.max(axis=0)


def _layer_bbox(stage: Usd.Stage, root_path: str) -> tuple[np.ndarray, np.ndarray] | None:
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return None
    mpu = _mpu(stage)
    xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    lo = np.array([np.inf, np.inf, np.inf])
    hi = np.array([-np.inf, -np.inf, -np.inf])
    found = False
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        arr = _mesh_points_world_meters(prim, mpu, xf_cache)
        if arr is None:
            continue
        lo = np.minimum(lo, arr.min(axis=0))
        hi = np.maximum(hi, arr.max(axis=0))
        found = True
    if not found:
        return None
    return lo, hi


def _ground_xy_z(stage: Usd.Stage) -> tuple[np.ndarray, np.ndarray] | None:
    prim = stage.GetPrimAtPath("/World/ground_plane")
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
        return None
    xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    arr = _mesh_points_world_meters(prim, _mpu(stage), xf_cache)
    if arr is None:
        return None
    return arr[:, :2], arr[:, 2]


def _sample_ground_z(ground_xy: np.ndarray, ground_z: np.ndarray, xy: np.ndarray) -> float:
    d2 = np.sum((ground_xy - xy) ** 2, axis=1)
    return float(ground_z[int(np.argmin(d2))])


def assert_buildings_touch_ground(
    stage: Usd.Stage,
    *,
    max_gap_m: float | None = None,
    sample_buildings: int = 25,
) -> None:
    """Building Z-min vs nearest ground vertex; default tol max(DEM range, 10 m)."""
    ground = _ground_xy_z(stage)
    assert ground is not None, "No ground_plane mesh"
    ground_xy, ground_z = ground
    ground_range = float(ground_z.max() - ground_z.min())
    tol = max_gap_m if max_gap_m is not None else max(ground_range, 10.0)

    exterior = stage.GetPrimAtPath("/World/buildings/exterior")
    assert exterior.IsValid(), "Missing exterior buildings"
    buildings = [c for c in exterior.GetAllChildren() if c.IsA(UsdGeom.Mesh)]
    assert buildings, "No exterior building meshes"

    mpu = _mpu(stage)
    xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    checked = 0
    for prim in buildings[:sample_buildings]:
        arr = _mesh_points_world_meters(prim, mpu, xf_cache)
        if arr is None:
            continue
        centroid_xy = arr[:, :2].mean(axis=0)
        base_z = float(arr[:, 2].min())
        gz = _sample_ground_z(ground_xy, ground_z, centroid_xy)
        gap = abs(base_z - gz)
        checked += 1
        assert gap <= tol, (
            f"{prim.GetPath()} base Z={base_z:.2f} vs ground Z={gz:.2f} "
            f"(gap={gap:.2f} m > tol={tol:.2f} m)"
        )
    assert checked > 0, "No building meshes with points to check"


def assert_vegetation_touches_ground(
    stage: Usd.Stage,
    *,
    max_gap_m: float = 2.0,
    sample_count: int = 50,
) -> None:
    """Trunk base = instancer Z + proto_z_min * scale_z (origin is not at ground)."""
    ground = _ground_xy_z(stage)
    assert ground is not None, "No ground_plane mesh"
    ground_xy, ground_z = ground

    instancer_prim = None
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.PointInstancer):
            instancer_prim = prim
            break
    if instancer_prim is None:
        return

    instancer = UsdGeom.PointInstancer(instancer_prim)
    positions = instancer.GetPositionsAttr().Get()
    if not positions:
        return

    proto_z_min_m = _prototype_z_min_meters(stage, instancer_prim)
    scales_attr = instancer.GetScalesAttr().Get()
    scales = (
        np.asarray(scales_attr, dtype=np.float64)
        if scales_attr is not None
        else None
    )
    mpu = _mpu(stage)
    arr = np.asarray(positions, dtype=np.float64) * mpu
    n = min(len(arr), sample_count)
    idxs = np.linspace(0, len(arr) - 1, n, dtype=int)
    for i in idxs:
        i = int(i)
        xy = arr[i, :2]
        scale_z = float(scales[i, 2]) if scales is not None else 1.0
        base_z = float(arr[i, 2]) + proto_z_min_m * scale_z
        gz = _sample_ground_z(ground_xy, ground_z, xy)
        gap = abs(base_z - gz)
        assert gap <= max_gap_m, (
            f"Vegetation instance {i} base Z={base_z:.2f} vs ground Z={gz:.2f} "
            f"(gap={gap:.2f} m > {max_gap_m} m; "
            f"instancer Z={arr[i, 2]:.2f}, proto_z_min={proto_z_min_m:.2f})"
        )


def _prototype_z_min_meters(stage: Usd.Stage, instancer_prim: Usd.Prim) -> float:
    targets = UsdGeom.PointInstancer(instancer_prim).GetPrototypesRel().GetTargets()
    mpu = _mpu(stage)
    xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    z_min_m = 0.0
    found = False
    for target in targets:
        proto = stage.GetPrimAtPath(target)
        if not proto or not proto.IsValid():
            continue
        for prim in Usd.PrimRange(proto):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            arr = _mesh_points_world_meters(prim, mpu, xf_cache)
            if arr is None:
                continue
            z = float(arr[:, 2].min())
            z_min_m = min(z_min_m, z) if found else z
            found = True
    return z_min_m if found else 0.0


def assert_interior_within_exterior(stage: Usd.Stage, *, slack_m: float = 1.0) -> None:
    ext = _layer_bbox(stage, "/World/buildings/exterior")
    intr = _layer_bbox(stage, "/World/buildings/interior")
    if ext is None or intr is None:
        return
    ext_lo, ext_hi = ext
    int_lo, int_hi = intr
    for axis, name in enumerate("XYZ"):
        assert int_lo[axis] >= ext_lo[axis] - slack_m, (
            f"Interior {name} min {int_lo[axis]:.2f} below exterior {ext_lo[axis]:.2f}"
        )
        assert int_hi[axis] <= ext_hi[axis] + slack_m, (
            f"Interior {name} max {int_hi[axis]:.2f} above exterior {ext_hi[axis]:.2f}"
        )

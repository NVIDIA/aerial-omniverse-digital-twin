# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""USD prim / attribute contract checks."""

from __future__ import annotations

from typing import Optional

from pxr import Sdf, Usd, UsdGeom

EXTERIOR_BUILDING_ATTRS = [
    ("AerialRFMesh", Sdf.ValueTypeNames.Bool, True),
    ("AerialRFDiffuse", Sdf.ValueTypeNames.Bool, True),
    ("AerialRFDiffraction", Sdf.ValueTypeNames.Bool, True),
    ("ObjectType", Sdf.ValueTypeNames.String, "building"),
    ("AerialRFTransmission", Sdf.ValueTypeNames.Bool, False),
    ("AerialRFdS", Sdf.ValueTypeNames.Float, 1),
]

INTERIOR_BUILDING_ATTRS = [
    ("AerialRFMesh", Sdf.ValueTypeNames.Bool, False),
    ("AerialRFDiffuse", Sdf.ValueTypeNames.Bool, False),
    ("AerialRFDiffraction", Sdf.ValueTypeNames.Bool, False),
    ("ObjectType", Sdf.ValueTypeNames.String, "buildingInterior"),
    ("AerialRFTransmission", Sdf.ValueTypeNames.Bool, True),
]

GROUND_PLANE_ATTRS = [
    ("AerialRFMesh", Sdf.ValueTypeNames.Bool, True),
    ("AerialRFDiffuse", Sdf.ValueTypeNames.Bool, False),
    ("AerialRFDiffraction", Sdf.ValueTypeNames.Bool, False),
    ("ObjectType", Sdf.ValueTypeNames.String, "terrain"),
    ("AerialRFTransmission", Sdf.ValueTypeNames.Bool, False),
]

_SCOPES = ("/UEs", "/DUs", "/RUs", "/Panels", "/Materials")


def open_stage(usd_path: str) -> Usd.Stage:
    stage = Usd.Stage.Open(str(usd_path))
    assert stage is not None, f"Cannot open USD: {usd_path}"
    return stage


def _children(stage: Usd.Stage, path: str) -> list[Usd.Prim]:
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return []
    return list(prim.GetAllChildren())


def read_georef(usd_path) -> dict:
    """Georef from /World, else /World/ground_plane."""
    stage = open_stage(str(usd_path))
    prim = stage.GetPrimAtPath("/World")
    if not prim or not prim.IsValid() or not prim.HasAttribute("asim:crs"):
        fallback = stage.GetPrimAtPath("/World/ground_plane")
        if fallback and fallback.IsValid():
            prim = fallback
    assert prim and prim.IsValid(), f"No georef prim in {usd_path}"

    def _get(name):
        return prim.GetAttribute(name).Get() if prim.HasAttribute(name) else None

    return {
        "crs": _get("asim:crs"),
        "lat": _get("asim:center_lat"),
        "lon": _get("asim:center_lon"),
        "center_z": float(_get("asim:center_z") or 0.0),
        "vertical_datum": _get("asim:vertical_datum"),
    }


def assert_core_prims(
    stage: Usd.Stage,
    *,
    expect_mobility: bool = False,
    expect_interiors: bool = True,
    expect_buildings: bool = True,
) -> None:
    assert stage.GetPrimAtPath("/World").IsValid()
    assert stage.GetPrimAtPath("/World/ground_plane").IsValid(), "Missing /World/ground_plane"
    assert stage.GetPrimAtPath("/Scenario").IsValid(), "Missing /Scenario"

    if expect_buildings:
        assert stage.GetPrimAtPath("/World/buildings").IsValid(), "Missing /World/buildings"
        ext = stage.GetPrimAtPath("/World/buildings/exterior")
        assert ext.IsValid(), "Missing /World/buildings/exterior"
        assert len(list(ext.GetAllChildren())) > 0, "No exterior buildings"
        if expect_interiors:
            interior = stage.GetPrimAtPath("/World/buildings/interior")
            assert interior.IsValid(), "Missing /World/buildings/interior"
            assert len(list(interior.GetAllChildren())) > 0, "No interiors"

    if expect_mobility:
        assert stage.GetPrimAtPath("/World/mobility_domain").IsValid(), (
            "Missing /World/mobility_domain"
        )


def assert_scopes(stage: Usd.Stage) -> None:
    for path in _SCOPES:
        prim = stage.GetPrimAtPath(path)
        assert prim.IsValid(), f"Missing scope {path}"
        assert prim.IsA(UsdGeom.Scope), f"{path} is not a Scope"


def assert_rf_building_attrs(stage: Usd.Stage, *, expect_interiors: bool = True) -> None:
    for prim in _children(stage, "/World/buildings/exterior"):
        for name, typ, val in EXTERIOR_BUILDING_ATTRS:
            attr = prim.GetAttribute(name)
            assert attr.IsValid(), f"{prim.GetPath()} missing {name}"
            assert attr.Get() == val, f"{prim.GetPath()}.{name}={attr.Get()!r}, want {val!r}"
            assert attr.GetTypeName() == typ

    if expect_interiors:
        for prim in _children(stage, "/World/buildings/interior"):
            for name, typ, val in INTERIOR_BUILDING_ATTRS:
                attr = prim.GetAttribute(name)
                assert attr.IsValid(), f"{prim.GetPath()} missing {name}"
                assert attr.Get() == val
                assert attr.GetTypeName() == typ
            _assert_interior_floor_hash(prim)


def _assert_interior_floor_hash(prim: Usd.Prim) -> None:
    """An interior slab carries the one reserved floor key, constant over the prim."""
    from aodt_py.surface_hash import INTERIOR_FLOOR_HASH

    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("GlobalSurfaceHash")
    assert pv and pv.IsDefined(), f"{prim.GetPath()} missing primvars:GlobalSurfaceHash"
    assert pv.GetInterpolation() == UsdGeom.Tokens.constant, (
        f"{prim.GetPath()} GlobalSurfaceHash interpolation {pv.GetInterpolation()!r}"
    )
    assert list(pv.Get()) == [INTERIOR_FLOOR_HASH], (
        f"{prim.GetPath()} GlobalSurfaceHash {list(pv.Get())} != [INTERIOR_FLOOR_HASH]"
    )


def assert_ground_plane_attrs(stage: Usd.Stage) -> None:
    gp = stage.GetPrimAtPath("/World/ground_plane")
    assert gp.IsValid()
    for name, typ, val in GROUND_PLANE_ATTRS:
        attr = gp.GetAttribute(name)
        assert attr.IsValid(), f"ground_plane missing {name}"
        assert attr.Get() == val
        assert attr.GetTypeName() == typ


def assert_surface_material_tags(stage: Usd.Stage, *, expect_interiors: bool = True) -> None:
    from aodt_py.material_defaults import default_material_map

    valid_st = {m[0] for m in default_material_map}
    valid_mt = {m[2] for m in default_material_map}

    def _check(prim: Usd.Prim) -> None:
        st = prim.GetAttribute("primvars:SurfaceTag").Get()
        mt = prim.GetAttribute("primvars:MaterialTag").Get()
        assert st is not None and mt is not None, f"{prim.GetPath()} missing Surface/Material tags"
        assert len(st) == len(mt), f"{prim.GetPath()} SurfaceTag/MaterialTag length mismatch"
        assert all(v in valid_st for v in st), f"{prim.GetPath()} bad SurfaceTag values"
        assert all(v in valid_mt for v in mt), f"{prim.GetPath()} bad MaterialTag values"

    ground = stage.GetPrimAtPath("/World/ground_plane")
    _check(ground)
    gsh = ground.GetAttribute("primvars:GlobalSurfaceHash")
    assert gsh and gsh.IsValid() and gsh.Get() is not None, (
        "ground_plane missing primvars:GlobalSurfaceHash"
    )
    counts = UsdGeom.Mesh(ground).GetFaceVertexCountsAttr().Get()
    assert len(gsh.Get()) == len(counts), (
        f"ground_plane GSH length {len(gsh.Get())} != faces {len(counts)}"
    )
    for prim in _children(stage, "/World/buildings/exterior"):
        _check(prim)
        gsh = prim.GetAttribute("primvars:GlobalSurfaceHash")
        assert gsh and gsh.IsValid() and gsh.Get() is not None, (
            f"{prim.GetPath()} missing primvars:GlobalSurfaceHash"
        )
        counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
        assert len(gsh.Get()) == len(counts), (
            f"{prim.GetPath()} GSH length {len(gsh.Get())} != faces {len(counts)}"
        )
        assert any(v != 0 for v in gsh.Get()), f"{prim.GetPath()} GSH all zeros"

    if expect_interiors:
        # Interior slabs: FloorSurface (32) on every face, mapped to the
        # floor material (15), and the one reserved floor key as a constant
        # primvar (no per-face array).
        for prim in _children(stage, "/World/buildings/interior"):
            _check(prim)
            st = prim.GetAttribute("primvars:SurfaceTag").Get()
            mt = prim.GetAttribute("primvars:MaterialTag").Get()
            counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
            assert len(st) == len(counts), f"{prim.GetPath()} SurfaceTag length != faces"
            assert all(v == 32 for v in st), f"{prim.GetPath()} SurfaceTag not all 32"
            assert all(v == 15 for v in mt), f"{prim.GetPath()} MaterialTag not all 15"
            _assert_interior_floor_hash(prim)


def assert_georef(
    usd_path: str,
    *,
    expected_lat: Optional[float] = None,
    expected_lon: Optional[float] = None,
    tolerance: float = 0.01,
) -> dict:
    geo = read_georef(usd_path)
    assert geo["crs"] is not None, f"Missing asim:crs in {usd_path}"
    assert geo["lat"] is not None and geo["lon"] is not None
    assert -90 <= float(geo["lat"]) <= 90
    assert -180 <= float(geo["lon"]) <= 180
    if expected_lat is not None:
        assert abs(float(geo["lat"]) - expected_lat) <= tolerance, (
            f"lat {geo['lat']} vs expected {expected_lat}"
        )
    if expected_lon is not None:
        assert abs(float(geo["lon"]) - expected_lon) <= tolerance, (
            f"lon {geo['lon']} vs expected {expected_lon}"
        )
    return geo


def assert_time_codes(stage: Usd.Stage) -> None:
    assert stage.GetTimeCodesPerSecond() == 1.0


def assert_usd_schema(
    usd_path: str,
    *,
    expect_mobility: bool = False,
    expect_interiors: bool = True,
    expect_buildings: bool = True,
    expected_lat: Optional[float] = None,
    expected_lon: Optional[float] = None,
    georef_tolerance: float = 0.01,
) -> Usd.Stage:
    stage = open_stage(usd_path)
    assert_core_prims(
        stage,
        expect_mobility=expect_mobility,
        expect_interiors=expect_interiors,
        expect_buildings=expect_buildings,
    )
    assert_scopes(stage)
    assert_ground_plane_attrs(stage)
    if expect_buildings:
        assert_rf_building_attrs(stage, expect_interiors=expect_interiors)
        assert_surface_material_tags(stage, expect_interiors=expect_interiors)
    assert_georef(
        usd_path,
        expected_lat=expected_lat,
        expected_lon=expected_lon,
        tolerance=georef_tolerance,
    )
    assert_time_codes(stage)
    return stage

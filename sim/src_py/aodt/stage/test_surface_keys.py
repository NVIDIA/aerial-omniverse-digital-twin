# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reserved surface keys of the map pipeline as the mesh reader sees them."""

from pxr import Gf, Sdf, Usd, UsdGeom

from aodt.emsolver import EMMaterial  # type: ignore[attr-defined]
from aodt.stage.material_reader import (
    BUILDING_GROUND_HASH,
    INTERIOR_FLOOR_HASH,
    RESERVED_CLASS_BASE,
    TILE_ID_MASK,
    build_meshes_from_prims,
    ground_patch_prims,
    is_reserved_class_hash,
    read_building_and_terrain_meshes,
)


def _slab_with_constant_hash(
    stage: Usd.Stage, path: str, num_triangles: int
) -> Usd.Prim:
    """Build a slab of ``num_triangles`` triangles whose hash primvar holds the floor key."""
    prim = stage.DefinePrim(path)
    prim.CreateAttribute("points", Sdf.ValueTypeNames.Vector3fArray).Set(
        [Gf.Vec3f(float(i), float(i % 2), 0.0) for i in range(num_triangles + 2)]
    )
    prim.CreateAttribute("faceVertexIndices", Sdf.ValueTypeNames.IntArray).Set(
        [v for i in range(num_triangles) for v in (i, i + 1, i + 2)]
    )
    prim.CreateAttribute("faceVertexCounts", Sdf.ValueTypeNames.IntArray).Set(
        [3] * num_triangles
    )
    prim.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(True)
    prim.CreateAttribute("ObjectType", Sdf.ValueTypeNames.String).Set(
        "buildingInterior"
    )
    primvar = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "GlobalSurfaceHash", Sdf.ValueTypeNames.UInt64Array, UsdGeom.Tokens.constant
    )
    primvar.Set([INTERIOR_FLOOR_HASH])
    return prim


def test_reserved_key_layout() -> None:
    """The floor key sits in the reserved class tile; ordinary keys do not."""
    assert INTERIOR_FLOOR_HASH == 0xFFFFE00000000001
    got = is_reserved_class_hash([0, 7, INTERIOR_FLOOR_HASH, RESERVED_CLASS_BASE - 1])
    assert got.tolist() == [False, False, True, False]


def test_constant_hash_is_broadcast_over_the_prim() -> None:
    """A one-value hash primvar applies to every triangle, with and without an entry."""
    stage = Usd.Stage.CreateInMemory()
    prim = _slab_with_constant_hash(stage, "/W/buildings/interior/b1", 3)
    material_id_map = {i: EMMaterial() for i in range(16)}

    res = build_meshes_from_prims(
        [prim], material_id_map, UsdGeom.XformCache(), {}, interior_default_id=15
    )
    assert res.is_success
    assert list(res.mesh_vec[0].triangle_material_ids) == [15, 15, 15]
    assert res.hashed_triangles == {"buildingInterior": 3}
    assert res.fallback_triangles == {"buildingInterior": 3}

    res = build_meshes_from_prims(
        [prim],
        material_id_map,
        UsdGeom.XformCache(),
        {INTERIOR_FLOOR_HASH: 3},
        interior_default_id=15,
    )
    assert res.is_success
    assert list(res.mesh_vec[0].triangle_material_ids) == [3, 3, 3]
    assert res.fallback_triangles == {"buildingInterior": 0}


def test_one_value_uniform_hash_fails_the_triangle_count_check() -> None:
    """Only a constant primvar is broadcast, a one-value uniform array is rejected."""
    stage = Usd.Stage.CreateInMemory()
    prim = _slab_with_constant_hash(stage, "/W/buildings/interior/b1", 3)
    primvar = UsdGeom.Primvar(prim.GetAttribute("primvars:GlobalSurfaceHash"))
    material_id_map = {i: EMMaterial() for i in range(16)}

    primvar.SetInterpolation(UsdGeom.Tokens.uniform)
    res = build_meshes_from_prims(
        [prim], material_id_map, UsdGeom.XformCache(), {}, interior_default_id=15
    )
    assert not res.is_success

    primvar.SetInterpolation(UsdGeom.Tokens.constant)
    res = build_meshes_from_prims(
        [prim], material_id_map, UsdGeom.XformCache(), {}, interior_default_id=15
    )
    assert res.is_success


def test_building_ground_key_layout() -> None:
    """The ground key is class 2 of the reserved tile, the floors' sister."""
    assert BUILDING_GROUND_HASH == 0xFFFFE00000000002
    assert BUILDING_GROUND_HASH & TILE_ID_MASK == INTERIOR_FLOOR_HASH & TILE_ID_MASK
    assert is_reserved_class_hash([BUILDING_GROUND_HASH]).tolist() == [True]


def _keyed_mesh(  # pylint: disable=too-many-arguments
    stage: Usd.Stage,
    path: str,
    object_type: str,
    key: int,
    num_triangles: int,
    rf_mesh: bool = True,
) -> Usd.Prim:
    """Define a mesh whose hash primvar holds one constant key."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(
        [Gf.Vec3f(float(i), float(i % 2), 0.0) for i in range(num_triangles + 2)]
    )
    mesh.GetFaceVertexIndicesAttr().Set(
        [v for i in range(num_triangles) for v in (i, i + 1, i + 2)]
    )
    mesh.GetFaceVertexCountsAttr().Set([3] * num_triangles)
    prim = mesh.GetPrim()
    prim.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(rf_mesh)
    prim.CreateAttribute("AerialRFDiffuse", Sdf.ValueTypeNames.Bool).Set(False)
    prim.CreateAttribute("AerialRFDiffraction", Sdf.ValueTypeNames.Bool).Set(False)
    prim.CreateAttribute("AerialRFTransmission", Sdf.ValueTypeNames.Bool).Set(False)
    prim.CreateAttribute("ObjectType", Sdf.ValueTypeNames.String).Set(object_type)
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "GlobalSurfaceHash", Sdf.ValueTypeNames.UInt64Array, UsdGeom.Tokens.constant
    ).Set([key])
    return prim


def test_ground_patch_is_read_with_the_terrain() -> None:
    """A single-file map: the patch follows the ground plane, as terrain, keyed."""
    stage = Usd.Stage.CreateInMemory()
    _keyed_mesh(stage, "/World/buildings/exterior/b1", "building", 7, 2)
    _keyed_mesh(
        stage,
        "/World/buildings/interior/b1",
        "buildingInterior",
        INTERIOR_FLOOR_HASH,
        3,
        rf_mesh=False,
    )
    _keyed_mesh(stage, "/World/ground_plane", "terrain", 0, 4)
    patch = _keyed_mesh(
        stage, "/World/ground_patches/b1", "terrain", BUILDING_GROUND_HASH, 5
    )
    # a flag set on the patch prim does not survive the terrain override
    patch.GetAttribute("AerialRFTransmission").Set(True)
    patch.GetAttribute("AerialRFDiffraction").Set(True)
    assert ground_patch_prims(stage.GetPrimAtPath("/World")) == [patch]
    materials = {"concrete": (0, EMMaterial()), "brick": (1, EMMaterial())}

    res = read_building_and_terrain_meshes(stage, materials)
    assert res.is_success
    assert [len(m.triangle_material_ids) for m in res.bldg_meshes] == [2]
    assert [len(m.triangle_material_ids) for m in res.terrain_meshes] == [4, 5]
    ground = res.terrain_meshes[1]
    assert not ground.is_transmission
    assert not ground.is_diffraction
    assert not ground.is_diffusion
    assert list(ground.triangle_material_ids) == [0] * 5


def test_ground_key_takes_its_assignment_entry() -> None:
    """The constant ground key is spread over the patch and mapped by its own entry."""
    stage = Usd.Stage.CreateInMemory()
    patch = _keyed_mesh(
        stage, "/World/ground_patches/b1", "terrain", BUILDING_GROUND_HASH, 3
    )
    material_id_map = {i: EMMaterial() for i in range(4)}
    res = build_meshes_from_prims(
        [patch],
        material_id_map,
        UsdGeom.XformCache(),
        {INTERIOR_FLOOR_HASH: 1, BUILDING_GROUND_HASH: 2},
        interior_default_id=3,
    )
    assert res.is_success
    assert list(res.mesh_vec[0].triangle_material_ids) == [2, 2, 2]
    assert res.hashed_triangles == {"terrain": 3}
    assert res.fallback_triangles == {"terrain": 0}


def test_map_without_patches_reads_as_before() -> None:
    """No ground_patches scope: the terrain is the ground plane alone."""
    stage = Usd.Stage.CreateInMemory()
    _keyed_mesh(stage, "/World/buildings/exterior/b1", "building", 7, 2)
    _keyed_mesh(stage, "/World/ground_plane", "terrain", 0, 4)
    assert not ground_patch_prims(stage.GetPrimAtPath("/World"))
    res = read_building_and_terrain_meshes(stage, {"concrete": (0, EMMaterial())})
    assert res.is_success
    assert [len(m.triangle_material_ids) for m in res.terrain_meshes] == [4]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The per-tile mesh reader splits the terrain (ground and floors) from the ground alone."""

from typing import List

from pxr import Gf, Usd, UsdGeom

from aodt.ctx_builder import mobility_builder as mb
from aodt.utils.return_wrapper import Success


def _add_quad(stage: Usd.Stage, path: str, z: float) -> None:
    """Add a horizontal unit square at height z."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(
        [
            Gf.Vec3f(0.0, 0.0, z),
            Gf.Vec3f(1.0, 0.0, z),
            Gf.Vec3f(1.0, 1.0, z),
            Gf.Vec3f(0.0, 1.0, z),
        ]
    )
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
    mesh.GetFaceVertexCountsAttr().Set([3, 3])


def _tile(stage: Usd.Stage, name: str, floors: List[float]) -> Usd.Prim:
    """Add a tile: its ground plane, one building exterior and a floor slab per height."""
    tile = f"/World/{name}"
    _add_quad(stage, f"{tile}/ground_plane", 0.0)
    UsdGeom.Scope.Define(stage, f"{tile}/buildings/exterior")
    UsdGeom.Scope.Define(stage, f"{tile}/buildings/interior")
    _add_quad(stage, f"{tile}/buildings/exterior/b0", 6.0)
    for i, z in enumerate(floors):
        _add_quad(stage, f"{tile}/buildings/interior/f{i}", z)
    return stage.GetPrimAtPath(tile)


def test_tile_with_floors_keeps_the_ground_plane_apart_from_the_terrain() -> None:
    """The terrain holds the ground plane and the floors; the ground is the ground plane alone."""
    stage = Usd.Stage.CreateInMemory()
    tile = _tile(stage, "tile_0", floors=[3.0, 6.0])

    result = mb._read_trimesh_per_tile(tile)  # pylint: disable=protected-access

    assert isinstance(result, Success)
    meshes = result.value
    assert len(meshes.terrain_meshes) == 3
    assert len(meshes.ground_meshes) == 1
    assert meshes.ground_meshes[0] is meshes.terrain_meshes[0]
    assert meshes.ground_meshes[0].vertices[:, 2].tolist() == [0.0] * 4
    assert sorted(m.vertices[0, 2] for m in meshes.terrain_meshes[1:]) == [3.0, 6.0]
    assert len(meshes.building_meshes) == 1


def test_tile_without_floors_has_the_ground_plane_as_its_whole_terrain() -> None:
    """Without interiors the terrain and the ground are the same single mesh object."""
    stage = Usd.Stage.CreateInMemory()
    tile = _tile(stage, "tile_1", floors=[])

    result = mb._read_trimesh_per_tile(tile)  # pylint: disable=protected-access

    assert isinstance(result, Success)
    meshes = result.value
    assert meshes.terrain_meshes == meshes.ground_meshes
    assert len(meshes.terrain_meshes) == 1

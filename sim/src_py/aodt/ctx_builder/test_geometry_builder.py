# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test the material fallback line of the geometry builder."""

import logging
from typing import Dict, List, Tuple
from unittest.mock import MagicMock, patch

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

from aodt.ctx_builder.geometry_builder import (
    BldgAndTerrainPrims,
    _build_bldg_terrain_meshes,
    _fallback_material_name,
    _get_bldg_and_terrain_prims_per_window,
    _log_material_fallback,
)
from aodt.emsolver import (  # type: ignore[attr-defined]
    EMMaterial,
    EMVegetationMaterial_ITUR,
    MaterialMap,
    MeshVec,
    VegetationMaterialITURMap,
)
from aodt.stage.material_reader import BUILDING_GROUND_HASH, BldgTerrainMeshResult
from aodt.utils.return_wrapper import Success

FALLBACK_MARKERS = ("Material fallback", "Material assignment")


def _add_mesh(
    stage: Usd.Stage,
    path: str,
    object_type: str,
    hashes: List[int] | None,
    tag: int = 1,
) -> Usd.Prim:
    """Add a mesh of one triangle per hash, or one tagged triangle without hash."""
    num = len(hashes) if hashes is not None else 1
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(
        [Gf.Vec3f(0.0, float(i), float(i % 3)) for i in range(3 * num)]
    )
    mesh.GetFaceVertexIndicesAttr().Set(list(range(3 * num)))
    mesh.GetFaceVertexCountsAttr().Set([3] * num)
    prim = mesh.GetPrim()
    prim.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(True)
    prim.CreateAttribute("ObjectType", Sdf.ValueTypeNames.String).Set(object_type)
    if hashes is None:
        tags = prim.CreateAttribute("primvars:MaterialTag", Sdf.ValueTypeNames.IntArray)
        tags.Set([tag] * num)
    else:
        hash_attr = prim.CreateAttribute(
            "primvars:GlobalSurfaceHash", Sdf.ValueTypeNames.UInt64Array
        )
        hash_attr.Set(hashes)
    return prim


def _pipeline_map(
    with_hashes: bool = True,
    tag: int = 1,
) -> Tuple[Usd.Stage, BldgAndTerrainPrims]:
    """Two buildings, one interior and a terrain, as the map pipeline writes them.

    Hashes: building triangles 11, 12, 13 and 14, 15; interior and terrain 0.
    Without hashes every mesh carries MaterialTag ``tag``. The stage is
    returned with the prims so that it outlives them.
    """
    stage = Usd.Stage.CreateInMemory()
    bldg_prims = [
        _add_mesh(
            stage,
            "/World/tile/buildings/exterior/b1",
            "building",
            [11, 12, 13] if with_hashes else None,
            tag,
        ),
        _add_mesh(
            stage,
            "/World/tile/buildings/exterior/b2",
            "building",
            [14, 15] if with_hashes else None,
            tag,
        ),
        _add_mesh(
            stage,
            "/World/tile/buildings/interior/b1",
            "buildingInterior",
            [0, 0, 0, 0] if with_hashes else None,
            tag,
        ),
    ]
    terrain_prims = [
        _add_mesh(
            stage,
            "/World/tile/ground_plane",
            "terrain",
            [0, 0] if with_hashes else None,
            tag,
        )
    ]
    return stage, BldgAndTerrainPrims(
        bldg_prims=bldg_prims, terrain_prims=terrain_prims
    )


MATERIALS = {
    "concrete": (0, EMMaterial()),
    "brick": (1, EMMaterial()),
    "glass": (2, EMMaterial()),
}
MATERIALS_WITH_FLOOR = {**MATERIALS, "concrete_floor": (3, EMMaterial())}


def _fallback_records(
    caplog: pytest.LogCaptureFixture,
) -> List[Tuple[int, str]]:
    """Level and text of every material fallback or assignment summary line."""
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.getMessage().startswith(FALLBACK_MARKERS)
    ]


def _build_with(
    stage_and_prims: Tuple[Usd.Stage, BldgAndTerrainPrims],
    assignment: Dict[int, int],
    caplog: pytest.LogCaptureFixture,
    materials: Dict[str, Tuple[int, EMMaterial]],
) -> Tuple[BldgTerrainMeshResult, List[Tuple[int, str]]]:
    """Build building and terrain meshes; return them and the summary lines."""
    _stage, prims = stage_and_prims
    caplog.set_level(logging.INFO)
    with patch(
        "aodt.ctx_builder.geometry_builder._get_bldg_and_terrain_prims_per_window",
        return_value=Success(prims),
    ):
        result = _build_bldg_terrain_meshes(
            MagicMock(), materials, assignment, require_si=False
        )
    assert isinstance(result, Success)
    return result.value, _fallback_records(caplog)


def _build(
    stage_and_prims: Tuple[Usd.Stage, BldgAndTerrainPrims],
    assignment: Dict[int, int],
    caplog: pytest.LogCaptureFixture,
) -> List[Tuple[int, str]]:
    """Build building and terrain meshes from the given prims; return the lines."""
    return _build_with(stage_and_prims, assignment, caplog, MATERIALS)[1]


def _ids(meshes: MeshVec) -> List[List[int]]:
    """Per-mesh triangle material ids."""
    return [list(mesh.triangle_material_ids) for mesh in meshes]


def test_fallback_warning_counts_per_mesh_type(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One WARNING names the fallback material and the counts per mesh type."""
    lines = _build(_pipeline_map(), {11: 1, 14: 2}, caplog)

    assert lines == [
        (
            logging.WARNING,
            "Material fallback: 9 of 11 triangles with a GlobalSurfaceHash have "
            "no entry in the sim.Materials assignment files and use 'concrete', "
            "the first entry of sim.Materials.default "
            "(building 3 of 5, interior 4 of 4, terrain 2 of 2).",
        )
    ]


def test_fallback_warning_without_assignment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no assignment file every hashed triangle falls back."""
    lines = _build(_pipeline_map(), {}, caplog)

    assert len(lines) == 1
    assert lines[0][0] == logging.WARNING
    assert "11 of 11 triangles" in lines[0][1]
    assert "(building 5 of 5, interior 4 of 4, terrain 2 of 2)" in lines[0][1]


def test_every_triangle_assigned_is_info(caplog: pytest.LogCaptureFixture) -> None:
    """Hash 0 (interior and terrain) and every building hash assigned: INFO."""
    assignment = {0: 1, 11: 1, 12: 1, 13: 2, 14: 0, 15: 1}
    lines = _build(_pipeline_map(), assignment, caplog)

    assert lines == [
        (
            logging.INFO,
            "Material assignment: every triangle assigned in sim.Materials "
            "(11 triangles with a GlobalSurfaceHash: "
            "building 5, interior 4, terrain 2).",
        )
    ]


def test_map_without_hashes_logs_no_line(caplog: pytest.LogCaptureFixture) -> None:
    """Meshes without primvars:GlobalSurfaceHash are not counted, no line."""
    lines = _build(_pipeline_map(with_hashes=False), {11: 1}, caplog)

    assert not lines


def test_interior_fallback_uses_floor_material(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With concrete_floor in the set, zero-hash interiors take it and say so."""
    meshes, lines = _build_with(
        _pipeline_map(), {11: 1, 14: 2}, caplog, MATERIALS_WITH_FLOOR
    )

    assert _ids(meshes.bldg_meshes) == [[1, 0, 0], [2, 0], [3, 3, 3, 3]]
    assert _ids(meshes.terrain_meshes) == [[0, 0]]
    assert lines == [
        (
            logging.WARNING,
            "Material fallback: 9 of 11 triangles with a GlobalSurfaceHash have "
            "no entry in the sim.Materials assignment files and use 'concrete', "
            "the first entry of sim.Materials.default "
            "(building 3 of 5, interior 4 of 4, terrain 2 of 2); "
            "interior triangles use 'concrete_floor' instead.",
        )
    ]


def test_interior_fallback_without_floor_material(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without concrete_floor interiors take the first entry, named in the line."""
    meshes, lines = _build_with(_pipeline_map(), {11: 1, 14: 2}, caplog, MATERIALS)

    assert _ids(meshes.bldg_meshes) == [[1, 0, 0], [2, 0], [0, 0, 0, 0]]
    assert len(lines) == 1
    assert "use 'concrete', the first entry" in lines[0][1]
    assert "concrete_floor" not in lines[0][1]


@pytest.mark.parametrize("with_floor", [False, True], ids=["without", "with_floor"])
def test_unknown_tags_fall_back_with_summary(
    caplog: pytest.LogCaptureFixture, with_floor: bool
) -> None:
    """Tags not in the set load with the scope default and one summary line."""
    materials = MATERIALS_WITH_FLOOR if with_floor else MATERIALS
    interior_id = 3 if with_floor else 0
    interior_clause = (
        "; interior triangles use 'concrete_floor' instead" if with_floor else ""
    )
    meshes, lines = _build_with(
        _pipeline_map(with_hashes=False, tag=9), {}, caplog, materials
    )

    assert _ids(meshes.bldg_meshes) == [[0], [0], [interior_id]]
    assert _ids(meshes.terrain_meshes) == [[0]]
    assert lines == [
        (
            logging.WARNING,
            "Material fallback: 4 triangles carry a MaterialTag with no entry in "
            "sim.Materials and use 'concrete', the first entry of "
            "sim.Materials.default (building 2, interior 1, terrain 1)"
            f"{interior_clause}.",
        )
    ]


def test_vegetation_fallback_line(caplog: pytest.LogCaptureFixture) -> None:
    """The vegetation line counts instances, without a per-type breakdown."""
    caplog.set_level(logging.INFO)
    _log_material_fallback(
        "sim.VegetationMaterials", "tree_a", "vegetation instance", {"": (5, 2)}
    )
    _log_material_fallback(
        "sim.VegetationMaterials", "tree_a", "vegetation instance", {"": (5, 0)}
    )
    _log_material_fallback(
        "sim.VegetationMaterials", "tree_a", "vegetation instance", {"": (0, 0)}
    )

    assert _fallback_records(caplog) == [
        (
            logging.WARNING,
            "Material fallback: 2 of 5 vegetation instances have no entry in the "
            "sim.VegetationMaterials assignment files and use 'tree_a', the first "
            "entry of sim.VegetationMaterials.default.",
        ),
        (
            logging.INFO,
            "Material assignment: every vegetation instance assigned in "
            "sim.VegetationMaterials (5 vegetation instances).",
        ),
    ]


def test_fallback_material_name_is_id_zero() -> None:
    """The fallback is the material with id 0, whatever its position in the map."""
    materials = {"brick": (1, EMMaterial()), "concrete": (0, EMMaterial())}
    assert _fallback_material_name(materials) == "concrete"


def test_fallback_material_name_on_solver_maps() -> None:
    """The name lookup works on the solver's own map types."""
    materials = MaterialMap()
    materials["glass"] = (2, EMMaterial())
    materials["concrete"] = (0, EMMaterial())
    vegetation = VegetationMaterialITURMap()
    vegetation["tree_b"] = (1, EMVegetationMaterial_ITUR())
    vegetation["tree_a"] = (0, EMVegetationMaterial_ITUR())

    assert _fallback_material_name(materials) == "concrete"
    assert _fallback_material_name(vegetation) == "tree_a"
    assert _fallback_material_name(MaterialMap()) == "<no material with id 0>"


def _two_tile_map_with_patches() -> Usd.Stage:
    """Two tiles, each with a building, an RF-inactive interior, a ground plane and a patch."""
    stage = Usd.Stage.CreateInMemory()
    for tile, first in (("tile_a", 20), ("tile_b", 30)):
        _add_mesh(stage, f"/World/{tile}/buildings/exterior/b", "building", [first])
        interior = _add_mesh(
            stage, f"/World/{tile}/buildings/interior/b", "buildingInterior", [0, 0]
        )
        interior.GetAttribute("AerialRFMesh").Set(False)
        _add_mesh(stage, f"/World/{tile}/ground_plane", "terrain", [0, 0, 0])
        ground = _add_mesh(
            stage,
            f"/World/{tile}/ground_patches/b",
            "terrain",
            [BUILDING_GROUND_HASH] * 4,
        )
        ground.CreateAttribute("AerialRFTransmission", Sdf.ValueTypeNames.Bool).Set(
            True
        )
    return stage


def _window(stage: Usd.Stage, tiles: List[str]) -> MagicMock:
    """World prim mock: the stage and a window over the given tiles."""
    world = MagicMock()
    world.stage = stage
    world.bbox_window.tiles = tiles
    return world


def test_window_reads_ground_patches_after_every_ground_plane() -> None:
    """Patches join the terrain after the ground planes; none is a building prim."""
    stage = _two_tile_map_with_patches()
    result = _get_bldg_and_terrain_prims_per_window(
        _window(stage, ["tile_a", "tile_b"])
    )
    assert isinstance(result, Success)
    terrain = [p.GetPath().pathString for p in result.value.terrain_prims]
    assert terrain == [
        "/World/tile_a/ground_plane",
        "/World/tile_b/ground_plane",
        "/World/tile_a/ground_patches/b",
        "/World/tile_b/ground_patches/b",
    ]
    bldgs = [p.GetPath().pathString for p in result.value.bldg_prims]
    assert all("ground_patches" not in path for path in bldgs)

    one = _get_bldg_and_terrain_prims_per_window(_window(stage, ["tile_b"]))
    assert isinstance(one, Success)
    assert [p.GetPath().pathString for p in one.value.terrain_prims] == [
        "/World/tile_b/ground_plane",
        "/World/tile_b/ground_patches/b",
    ]


def test_ground_patch_is_terrain_and_always_active() -> None:
    """Patches are built as terrain meshes while the inactive interiors are not read."""
    stage = _two_tile_map_with_patches()
    result = _build_bldg_terrain_meshes(
        _window(stage, ["tile_a", "tile_b"]),
        MATERIALS,
        {BUILDING_GROUND_HASH: 2},
        require_si=False,
    )
    assert isinstance(result, Success)
    meshes = result.value
    assert _ids(meshes.bldg_meshes) == [[0], [0]]
    assert _ids(meshes.terrain_meshes) == [[0] * 3, [0] * 3, [2] * 4, [2] * 4]
    for mesh in list(meshes.terrain_meshes)[2:]:
        assert not mesh.is_transmission
        assert not mesh.is_diffraction

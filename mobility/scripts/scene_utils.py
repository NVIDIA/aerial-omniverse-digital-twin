# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load an AODT tiled USD map into the inputs mobility_model consumes.

This mirrors how the simulator reads a map in production, so callers using it
feed the library exactly the data a real simulation would:

- meshes are read as triangulated ``points``/``faceVertexIndices`` with the
  local-to-world transform baked in (``process=False``),
- each ``/World/tile_*`` contributes its ``ground_plane`` and its
  ``buildings/interior/*`` (indoor floors) as TERRAIN, its ``ground_plane``
  alone as GROUND (what outdoor actors stand on), and its
  ``buildings/exterior/*`` as BUILDINGS,
- the spawn ring is a CCW rectangle around the union of the ground planes, at
  their lowest z,
- georeferencing comes from ``/World``'s ``asim:crs`` / ``asim:center_lat`` /
  ``asim:center_lon`` and the stage's ``metersPerUnit``.

Reading USD requires the ``pxr`` (OpenUSD) bindings, available in the AODT
devel container; ``scripts/convert_map.py`` uses that path once to convert a
map into a self-contained ``.npz`` of plain arrays, which ``load_scene_npz``
then loads anywhere without USD tooling. Import of this module itself is safe
without ``pxr``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import trimesh

from mobility_model import MobilityParams, SpawnZone
from mobility_model.utils import CoordinateTransformer


@dataclass
class TiledScene:  # pylint: disable=too-many-instance-attributes
    """Everything mobility_model needs from a tiled AODT map."""

    crs: str
    center_lat: float
    center_lon: float
    meters_per_unit: float
    terrain_mesh: list[trimesh.Trimesh]
    building_meshes: list[trimesh.Trimesh]
    spawn_ring: NDArray[np.float64]
    # the ground planes alone; empty for a scene file saved without them, the
    # engines then take the terrain as the ground
    ground_mesh: list[trimesh.Trimesh] = field(default_factory=list)

    @property
    def scale(self) -> float:
        """Stage units per meter (100 for a centimetre-unit map)."""
        return 1.0 / self.meters_per_unit


def make_scene_params(
    scene: TiledScene, rng: np.random.Generator, **overrides: object
) -> MobilityParams:
    """Build ``MobilityParams`` wired to a loaded scene, as the simulator wires production runs.

    Fills in everything derived from the map -- meshes, georeference, spawn
    ring and zone, scale -- so callers only state what is specific to their
    scenario.
    """
    kwargs: dict[str, object] = dict(
        terrain_mesh=scene.terrain_mesh,
        ground_mesh=scene.ground_mesh,
        building_meshes=scene.building_meshes,
        coordinate_transformer=CoordinateTransformer(
            crs=scene.crs,
            center_lat=scene.center_lat,
            center_lon=scene.center_lon,
            meters_per_unit=scene.meters_per_unit,
        ),
        spawn_ring=scene.spawn_ring,
        global_spawn_zone=SpawnZone.from_ring(scene.spawn_ring, rng),
        scale=scene.scale,  # 100: the map's units are centimetres
        rng=rng,
    )
    kwargs.update(overrides)
    return MobilityParams(**kwargs)


def _merge_meshes(
    meshes: list[trimesh.Trimesh],
) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    """Concatenate meshes into one (vertices, faces) pair, offsetting face indices."""
    if not meshes:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    verts, faces, offset = [], [], 0
    for mesh in meshes:
        verts.append(np.asarray(mesh.vertices, dtype=np.float32))
        faces.append(np.asarray(mesh.faces, dtype=np.int32) + offset)
        offset += len(mesh.vertices)
    return np.vstack(verts), np.vstack(faces)


def save_scene_npz(scene: TiledScene, path: Path) -> None:
    """Save a scene as one compressed ``.npz`` of plain numpy arrays.

    The terrain, ground and building mesh lists are each merged into a single
    vertices/faces pair (the engines merge them the same way before building
    their BVH). The spawn ring is stored as computed from the ground planes --
    it cannot be re-derived after the merge -- and the georeference rides
    along, so the file is self-contained and loads without any USD tooling.
    """
    terrain_v, terrain_f = _merge_meshes(scene.terrain_mesh)
    ground_v, ground_f = _merge_meshes(scene.ground_mesh)
    buildings_v, buildings_f = _merge_meshes(scene.building_meshes)
    np.savez_compressed(
        path,
        terrain_vertices=terrain_v,
        terrain_faces=terrain_f,
        ground_vertices=ground_v,
        ground_faces=ground_f,
        buildings_vertices=buildings_v,
        buildings_faces=buildings_f,
        spawn_ring=scene.spawn_ring,
        crs=np.str_(scene.crs),
        center_lat=scene.center_lat,
        center_lon=scene.center_lon,
        meters_per_unit=scene.meters_per_unit,
    )


def load_scene_npz(path: Path) -> TiledScene:
    """Load a scene converted by ``scripts/convert_map.py`` (see save_scene_npz).

    A file saved without the ground arrays loads with an empty ground mesh.
    Ground arrays equal to the terrain's (a map without interior floors) load
    as the terrain mesh object itself, so the manager builds one Warp mesh.
    """
    data = np.load(path)
    # each array is decompressed once: NpzFile reads a member on every access
    terrain_vertices, terrain_faces = data["terrain_vertices"], data["terrain_faces"]
    terrain = trimesh.Trimesh(terrain_vertices, terrain_faces, process=False)
    ground_mesh = []
    if "ground_vertices" in data:
        ground_vertices, ground_faces = data["ground_vertices"], data["ground_faces"]
        if len(ground_faces) > 0:
            same_as_terrain = np.array_equal(ground_vertices, terrain_vertices) and np.array_equal(
                ground_faces, terrain_faces
            )
            ground_mesh = [
                (
                    terrain
                    if same_as_terrain
                    else trimesh.Trimesh(ground_vertices, ground_faces, process=False)
                )
            ]
    return TiledScene(
        crs=str(data["crs"]),
        center_lat=float(data["center_lat"]),
        center_lon=float(data["center_lon"]),
        meters_per_unit=float(data["meters_per_unit"]),
        terrain_mesh=[terrain],
        building_meshes=[
            trimesh.Trimesh(data["buildings_vertices"], data["buildings_faces"], process=False)
        ],
        spawn_ring=data["spawn_ring"],
        ground_mesh=ground_mesh,
    )


def _read_trimesh_from_prim(prim, xform_cache) -> trimesh.Trimesh:
    """USD Mesh prim -> trimesh, with the local-to-world transform baked in."""
    from pxr import Gf, UsdGeom  # pylint: disable=import-outside-toplevel

    mesh = UsdGeom.Mesh(prim)
    vertices = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)

    local_to_world = xform_cache.GetLocalToWorldTransform(prim)
    if local_to_world != Gf.Matrix4d(1.0) and len(vertices) > 0:
        homo = np.column_stack([vertices, np.ones(len(vertices))])
        vertices = (homo @ np.array(local_to_world))[:, :3]

    return trimesh.Trimesh(vertices, faces, process=False)


def load_tiled_scene(master_usd: Path) -> TiledScene:
    """Load a tiled AODT map (``.../sim/master.usd``) into a TiledScene."""
    from pxr import Usd, UsdGeom  # pylint: disable=import-outside-toplevel

    stage = Usd.Stage.Open(str(master_usd))
    world = stage.GetPrimAtPath("/World")

    terrain_mesh: list[trimesh.Trimesh] = []
    building_meshes: list[trimesh.Trimesh] = []
    ground_planes: list[trimesh.Trimesh] = []

    for tile in world.GetChildren():
        if not tile.GetName().startswith("tile_"):
            continue
        xform_cache = UsdGeom.XformCache()

        ground_plane = _read_trimesh_from_prim(tile.GetChild("ground_plane"), xform_cache)
        ground_planes.append(ground_plane)
        terrain_mesh.append(ground_plane)

        buildings = tile.GetChild("buildings")
        for bldg in buildings.GetChild("exterior").GetChildren():
            building_meshes.append(_read_trimesh_from_prim(bldg, xform_cache))
        for bldg in buildings.GetChild("interior").GetChildren():
            terrain_mesh.append(_read_trimesh_from_prim(bldg, xform_cache))

    verts = np.vstack([gp.vertices for gp in ground_planes])
    (min_x, min_y, _), (max_x, max_y, _) = verts.min(axis=0), verts.max(axis=0)
    z = float(verts[:, 2].min())
    spawn_ring = np.array(
        [[min_x, min_y, z], [max_x, min_y, z], [max_x, max_y, z], [min_x, max_y, z]],
        dtype=np.float64,
    )

    return TiledScene(
        crs=world.GetAttribute("asim:crs").Get(),
        center_lat=world.GetAttribute("asim:center_lat").Get(),
        center_lon=world.GetAttribute("asim:center_lon").Get(),
        meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
        terrain_mesh=terrain_mesh,
        building_meshes=building_meshes,
        spawn_ring=spawn_ring,
        ground_mesh=ground_planes,
    )

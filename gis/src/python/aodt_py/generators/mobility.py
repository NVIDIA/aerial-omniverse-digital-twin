# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate mobility domain mesh.

Tessellates terrain, cuts building footprints out of it, then combines the
exterior terrain with interior meshes. Each face is tagged as exterior (0)
or interior (1).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import geometry_tools
import numpy as np
import tessellation_tools

from ..mesh_utils import cleanup_simple
from ..scene_data import MobilityMesh

if TYPE_CHECKING:
    from ..scene_builder import SceneBuilder

logger = logging.getLogger(__name__)

DEFAULT_TESSELLATION_THRESHOLD = 20.0


def _filter_narrow_triangles(
    vertices: np.ndarray,
    indices: np.ndarray,
    min_area: float = 0.01,
    max_aspect_ratio: float = 100.0,
) -> np.ndarray:
    """Drop triangles below *min_area* or above *max_aspect_ratio*."""
    if indices.size == 0:
        return indices

    good: list[int] = []
    for i in range(0, len(indices), 3):
        idx0, idx1, idx2 = indices[i], indices[i + 1], indices[i + 2]
        v0, v1, v2 = vertices[idx0], vertices[idx1], vertices[idx2]

        edge1 = v1 - v0
        edge2 = v2 - v0
        area = 0.5 * np.linalg.norm(np.cross(edge1, edge2))

        edge_lengths = np.array([
            np.linalg.norm(v1 - v0),
            np.linalg.norm(v2 - v1),
            np.linalg.norm(v0 - v2),
        ])
        longest = edge_lengths.max()
        if longest <= 1e-10:
            continue

        shortest_alt = 2.0 * area / longest
        if shortest_alt <= 1e-10:
            continue

        aspect = longest / shortest_alt
        if area >= min_area and aspect <= max_aspect_ratio:
            good.extend([idx0, idx1, idx2])

    if not good:
        return np.empty(0, dtype=indices.dtype)
    return np.array(good, dtype=indices.dtype)


# Unit-normal z below which a triangle is a wall (steeper than 60 degrees).
_FOOTPRINT_MIN_NORMAL_Z = 0.5


def _is_wall(tri: np.ndarray) -> bool:
    """True for a triangle steeper than 60 degrees from horizontal.

    The floor slicing cuts every wall at the first level, 0.1 m above the
    base, so the strip of wall below it lies inside the footprint band. On a
    wall that leans a little the strip projects to a sliver, which can match
    a sliver of the base with opposite winding once the footprint vertices
    are merged at 1 mm, putting three faces on one edge. A zero-area
    triangle has no direction and is not called a wall.
    """
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    size = float(np.linalg.norm(normal))
    return size > 0.0 and abs(float(normal[2])) < _FOOTPRINT_MIN_NORMAL_Z * size


def _extract_footprints(scene: "SceneBuilder") -> tuple[np.ndarray, np.ndarray]:
    """Extract and merge bottom-face footprints from all buildings.

    A footprint triangle has every vertex within 0.1 m of the building's
    base and is not a wall (see :func:`_is_wall`).
    """
    from ..footprints import bottom_cap_triangles

    footprints: list[np.ndarray] = []
    if scene.buildings is None:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.uint32)

    for b in scene.buildings:
        tris = bottom_cap_triangles(b.vertices, b.indices, tol=0.1)
        if tris.shape[0] > 0:
            keep = np.array([not _is_wall(tri) for tri in tris], dtype=bool)
            tris = tris[keep]
        if tris.shape[0] > 0:
            footprints.append(tris.reshape(-1, 3))

    if not footprints:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.uint32)

    fp_verts = np.concatenate(footprints)
    fp_indices = np.arange(fp_verts.shape[0], dtype=np.uint32)
    fp_verts[:, 2] = 0.0
    fp_verts, fp_indices = cleanup_simple(fp_verts, fp_indices)
    return fp_verts, fp_indices


def _compact(vertices: np.ndarray, indices: np.ndarray):
    """Drop unused vertices and remap *indices* onto the compacted array."""
    lut = geometry_tools.compactIndices(indices)
    return vertices[lut], indices


def generate_mobility(
    scene: "SceneBuilder",
    tessellation_threshold: float = DEFAULT_TESSELLATION_THRESHOLD,
    rough: bool = False,
    reverse_cut: bool = False,
    remove_narrow_tri: bool = False,
) -> MobilityMesh:
    """Build a mobility mesh from terrain (exterior) and interiors."""
    all_verts: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []
    all_types: list[np.ndarray] = []
    offset = 0

    # --- Terrain with footprint cutting ---
    if scene.terrain is not None and not scene.terrain.is_empty:
        fp_verts, fp_indices = _extract_footprints(scene)
        logger.debug("Footprints: %d verts, %d tris",
                      fp_verts.shape[0], fp_indices.shape[0] // 3)

        nav_verts, nav_indices = tessellation_tools.tessellateMesh(
            scene.terrain.vertices, scene.terrain.indices,
            tessellation_threshold,
        )
        logger.debug("Tessellated terrain: %d verts, %d tris",
                      nav_verts.shape[0], nav_indices.shape[0] // 3)

        if fp_verts.size > 0:
            if rough:
                logger.debug("Cutting footprints (rough mode)...")
                nav_outside = tessellation_tools.cutFootprints(
                    nav_verts, nav_indices, fp_verts, fp_indices,
                )
                outside_verts, outside_indices = _compact(nav_verts, nav_outside)
            else:
                logger.debug("Cutting footprints (precise mode)...")
                cuts = fp_indices + nav_verts.shape[0]
                nav_verts = np.concatenate((nav_verts, fp_verts))
                cuts = tessellation_tools.extractEdges(cuts)
                if reverse_cut:
                    nav_verts, _nav_inside, nav_outside = tessellation_tools.cutLines(
                        nav_verts, nav_indices, np.flip(cuts),
                    )
                else:
                    nav_verts, nav_outside, _nav_inside = tessellation_tools.cutLines(
                        nav_verts, nav_indices, cuts,
                    )
                if remove_narrow_tri:
                    nav_outside = _filter_narrow_triangles(nav_verts, nav_outside)
                outside_verts, outside_indices = _compact(nav_verts, nav_outside)
            logger.debug("Mobility exterior: %d verts, %d tris",
                          outside_verts.shape[0], outside_indices.shape[0] // 3)
        else:
            outside_verts = nav_verts
            outside_indices = nav_indices
            if remove_narrow_tri:
                outside_indices = _filter_narrow_triangles(outside_verts, outside_indices)

        all_verts.append(outside_verts)
        all_indices.append(outside_indices + offset)
        all_types.append(np.zeros(outside_indices.shape[0] // 3, dtype=np.int32))
        offset += outside_verts.shape[0]

    # --- Interior meshes ---
    if scene.interiors:
        for interior in scene.interiors.values():
            if interior.is_empty:
                continue
            all_verts.append(interior.vertices)
            all_indices.append(interior.indices + offset)
            all_types.append(np.ones(interior.triangle_count, dtype=np.int32))
            offset += interior.vertex_count

    if not all_verts:
        return MobilityMesh(
            vertices=np.empty((0, 3), dtype=np.float64),
            indices=np.empty(0, dtype=np.uint32),
            mobility_type=np.empty(0, dtype=np.int32),
        )

    mesh = MobilityMesh(
        vertices=np.concatenate(all_verts),
        indices=np.concatenate(all_indices),
        mobility_type=np.concatenate(all_types),
    )
    logger.info("Mobility mesh: %d verts, %d tris (%d interior)",
                mesh.vertices.shape[0],
                mesh.indices.shape[0] // 3,
                int((mesh.mobility_type == 1).sum()))
    return mesh

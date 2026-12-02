# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate interior meshes for buildings.

Z-slices each building at floor intervals, then generates grid-based
interior volumes cut to the building shell. Also updates the building's
exterior mesh with the sliced geometry (adds cut edges at each floor).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import geometry_tools
import numpy as np
import tessellation_tools

from ..mesh_coplanar import slice_coplanar_faces
from ..mesh_utils import cleanup_simple
from ..scene_data import InteriorMesh
from ..shell_gate import face_attributes, snapshot_textures

if TYPE_CHECKING:
    from ..scene_builder import SceneBuilder

logger = logging.getLogger(__name__)

FLOOR_HEIGHT = 3.0
# No slab is cut unless at least this much of the building remains above it:
# two floor heights, so the top floor always has at least twice the headroom
# of the floors below it rather than a shallow space just under the roof.
TOP_FLOOR_HEADROOM = 2.0 * FLOOR_HEIGHT
_GROUND_SLAB_OFFSET_M = 0.1   # the lowest slab sits this far above the building base
_LEVEL_TOL_M = 1e-6           # a slab this close to the headroom bound still counts as within it


def floor_levels(lo_z: float, hi_z: float) -> np.ndarray:
    """Slab heights of a building spanning ``lo_z``..``hi_z``, lowest first.

    The ground slab is ``_GROUND_SLAB_OFFSET_M`` above the base and the slabs
    repeat every ``FLOOR_HEIGHT``; a slab is cut only where at least
    ``TOP_FLOOR_HEADROOM`` of building remains above it, the bound itself
    included (to ``_LEVEL_TOL_M``). A building too low to hold one slab
    under that rule gets none.
    """
    span = hi_z - lo_z - _GROUND_SLAB_OFFSET_M - TOP_FLOOR_HEADROOM
    if span < -_LEVEL_TOL_M:
        return np.empty(0, dtype=np.float64)
    count = int(np.floor((span + _LEVEL_TOL_M) / FLOOR_HEIGHT)) + 1
    return lo_z + _GROUND_SLAB_OFFSET_M + FLOOR_HEIGHT * np.arange(count, dtype=np.float64)


_CONTOUR_SNAP_M = 1e-3   # a shell vertex this close to a level is put on it for the contour


_RING_REUSE_M = 1e-2          # an existing floor ring this close to a level is reused as the level
_RING_MIN_VERTICES = 3


def _reuse_existing_rings(levels: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Move each floor level onto an existing vertex ring within 1 cm.

    A shell that was floor-sliced before (a map re-imported from USD) keeps
    its rings; its base may since have moved by a few mm (weld, grounding),
    which would put the recomputed levels next to the old rings and cut a
    second set of strips. Reusing the ring height makes re-slicing a no-op.
    """
    out = np.array(levels, dtype=np.float64)
    zs = np.sort(z)
    for k, level in enumerate(out):
        near = zs[(zs > level - _RING_REUSE_M) & (zs < level + _RING_REUSE_M)]
        if len(near) < _RING_MIN_VERTICES:
            continue
        # the densest cluster of heights (within storage noise) is the ring
        vals, counts = np.unique(np.round(near, 4), return_counts=True)
        if counts.max() >= _RING_MIN_VERTICES:
            ring = near[np.abs(near - vals[counts.argmax()]) < 1e-4]
            out[k] = float(np.median(ring))
    return out


def _snap_vertices_to_levels(vertices: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Copy of *vertices* with every z within 1 mm of a level set to it.

    A shell that was already floor-sliced (a map re-imported from float32
    USD) has vertex rings at the slice heights up to storage noise; a
    contour taken through that noise degenerates into fragments that do
    not close. The contour extractor handles a vertex exactly on the plane
    (it is used as the contour point), so the copy puts such vertices on
    the level and the contour stays on the slab plane itself. Moving the
    plane instead would shift the outline on a sloped face by
    dz / tan(pitch). Only the contour input is changed, not the shell.
    """
    out = np.array(vertices, dtype=np.float64, copy=True)
    z = out[:, 2]
    for level in levels:
        z[np.abs(z - level) <= _CONTOUR_SNAP_M] = level
    return out


def generate_interiors(scene: "SceneBuilder") -> dict[str, InteriorMesh]:
    """Z-slice buildings at floor intervals and generate interior volumes cut to the shell.

    The slab heights of each building are those of ``floor_levels``.
    """
    if scene.buildings is None or len(scene.buildings) == 0:
        return {}

    interiors: dict[str, InteriorMesh] = {}
    total = len(scene.buildings)
    unsliced = 0
    unrepaired = 0
    failed = 0

    for i, b in enumerate(scene.buildings):
        lo_z = float(b.lower[2])
        hi_z = float(b.upper[2])
        height = hi_z - lo_z

        slices = _reuse_existing_rings(floor_levels(lo_z, hi_z), b.vertices[:, 2])
        if slices.size == 0:
            continue

        logger.debug(
            "  [%d/%d] %s: %d verts, %d tris, %.1fm tall, %d floors",
            i + 1, total, b.name,
            b.vertices.shape[0], b.indices.shape[0] // 3,
            height, slices.size,
        )

        # Snapshot pre-z-slice geometry for texture export
        snapshot_textures(b)

        try:
            attributes, groups = face_attributes(b)
            face_count = b.indices.size // 3
            contour_input = _snap_vertices_to_levels(b.vertices, slices)
            vertices, rings = tessellation_tools.extract_z_contours(contour_input, b.indices, slices)
            rings = geometry_tools.collapseVertices(vertices, 0.0)[rings]
        except Exception as exc:  # one malformed building must not abort the export
            failed += 1
            logger.warning("Floor contour extraction failed for %s; building left unsliced "
                           "without interior (%s: %s)", b.name, type(exc).__name__, exc)
            continue

        # Slicing the exterior at floor levels is a refinement; a shell the slicer
        # rejects keeps its unsliced (still watertight) exterior and still gets an interior.
        try:
            exterior_v, exterior_i, parent = slice_coplanar_faces(
                b.vertices, b.indices, slices, face_groups=groups,
            )
        except (ValueError, RuntimeError) as exc:
            unsliced += 1
            logger.warning("Exterior of %s kept unsliced (%d tris): %s", b.name, face_count, exc)
        else:
            for name, values in attributes.items():
                setattr(b, name, values[parent])
            b.vertices = exterior_v
            b.indices = exterior_i
            b.global_surface_hash = None

        try:
            p, e1, e2 = tessellation_tools.building_orientation(vertices, rings)
            grid_verts, grid_idx = tessellation_tools.generate_grid_stack(slices, p, e1, e2)

            cuts = rings + grid_verts.shape[0]
            grid_verts = np.concatenate((grid_verts, vertices))

            grid_verts, _outside, inside = tessellation_tools.cutLines(
                grid_verts, grid_idx, cuts,
            )

            inside_verts, inside_idx = cleanup_simple(grid_verts, inside)

            blo = b.lower
            bup = b.upper
            in_lower = (inside_verts[:, :2] > blo[:2] - 0.5).all()
            in_upper = (inside_verts[:, :2] < bup[:2] + 0.5).all()
            if not in_lower or not in_upper:
                logger.debug("Interior bounds check failed for %s, skipping", b.name)
                continue

            inside_idx = tessellation_tools.add_staircase(inside_verts, inside_idx, slices)
            inside_verts, inside_idx, repaired = _repair_interior(inside_verts, inside_idx)
            unrepaired += not repaired

            interiors[b.name] = InteriorMesh(
                name=b.name,
                vertices=inside_verts,
                indices=inside_idx,
            )
        except Exception as e:
            logger.warning("Interior generation failed for %s: %s", b.name, e)
            continue

    if failed:
        logger.warning("Floor contour extraction failed for %d building(s); "
                       "exported without slicing or interior", failed)
    logger.info("Generated interiors for %d / %d buildings (%d exteriors kept unsliced, "
                "%d interiors kept unrepaired, %d skipped after contour errors)",
                len(interiors), total, unsliced, unrepaired, failed)
    return interiors


# Interior surfaces are open (grid slabs cut to the shell), so the contract
# applies without the closedness requirement.
_INTERIOR_KEYS = ('overfull_edges', 'winding_conflicts', 'zero_area_tris',
                  'duplicate_faces', 'near_duplicate_vertex_pairs', 't_junctions')


def _repair_interior(vertices, indices):
    """Weld seams, remove slivers and T-junctions left by the grid cut.

    The grid cut meets footprint edges at grazing angles and leaves needles,
    1-3 mm seams and T-junctions along the contour. The same repair as for
    exterior shells is applied (weld at the near-duplicate tolerance, drop
    thin faces, split T-junctions); the result is kept only if no contract
    class got worse. Returns ``(vertices, indices, repaired)``.
    """
    from ..mesh_validate import NEAR_TOL_M, WELD_TOL_M, _contract_counts, _sliver_mask, repair_shell

    # Only the counts in _INTERIOR_KEYS decide here; the sharp-edge
    # junction analysis of shell_defects is not needed for them.
    before, _ = _contract_counts(vertices, indices)
    if all(before[k] == 0 for k in _INTERIOR_KEYS):
        return vertices, indices, True
    v, f, _ = repair_shell(vertices, indices, NEAR_TOL_M)
    # An open surface may simply lose the needles the last split round left
    # (a gap thinner than the weld tolerance along an edge, not a hole).
    f = f[~_sliver_mask(v, f, WELD_TOL_M)]
    after, _ = _contract_counts(v, f)
    # Never introduce non-manifold geometry; otherwise accept a net reduction
    # (trading e.g. fifty seams for one leftover T-junction is a repair).
    if (f.size == 0
            or any(after[k] > before[k] for k in ('overfull_edges', 'winding_conflicts'))
            or sum(after[k] for k in _INTERIOR_KEYS) >= sum(before[k] for k in _INTERIOR_KEYS)):
        return vertices, indices, False
    return np.ascontiguousarray(v), f.reshape(-1).astype(np.uint32), True

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a keyed ground patch under every building.

The patch is a copy. The terrain mesh is never modified, cut or
re-triangulated: the terrain triangles that fall inside a building's
footprint are intersected with the footprint polygon in 2-D, which makes
new triangles; that new set is lifted ``GROUND_PATCH_LIFT_M`` straight up
and kept as the building's own mesh. The terrain keeps every triangle it
has, and the building keeps its bottom cap. The exporter writes each patch
as a terrain-class prim carrying ``BUILDING_GROUND_HASH``, so a bounce on
the ground inside a footprint names one surface with one key whether the
ray comes from inside or from outside the building.

Footprint of a building:

* CityGML LoD2: the xy union of its GroundSurface triangles (tag 30).
* OSM shells (no surface tags): the xy union of the downward triangles
  whose three vertices lie within ``FOOTPRINT_Z_TOL_M`` (1 mm) of the
  building's lowest z. A raised part's bottom is not footprint.
* CityGML LoD1 (surface tags, none of them GroundSurface): the same rule
  with ``LOD1_BASE_TOL_M`` (0.1 m), because surveyed LoD1 bases are
  uneven by millimetres; 0.1 m is the band the mobility footprint step
  uses for the bottom cap.

Each piece (one terrain triangle intersected with the footprint) is a
polygon that may be non-convex and may have holes; it is triangulated by
ear clipping with holes (``triangulation_tools.triangulateMulti``) and its
area is checked. Every new vertex takes its height from the plane of the
terrain triangle it came from, plus the lift, and every new triangle keeps
that terrain triangle's winding. Zero-area triangles are dropped.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import numpy as np
import shapely

from ..scene_data import GroundPatchMesh

if TYPE_CHECKING:
    from ..scene_builder import SceneBuilder

logger = logging.getLogger(__name__)

#: CityGML GroundSurface semantic tag (``SurfaceSemanticType`` in citygml.cpp).
GROUND_SURFACE_TAG = 30

#: A downward triangle belongs to the footprint when its three vertices lie
#: within this distance above the building's lowest z (m).
FOOTPRINT_Z_TOL_M = 0.001

#: The same distance for a tagged mesh without GroundSurface triangles
#: (CityGML LoD1), whose surveyed base is not exactly flat (m).
LOD1_BASE_TOL_M = 0.1

#: Vertical lift of the patch above the terrain (m): twice the tracer's
#: 1 mm surface advance, far below its 1 cm minimum trace distance.
GROUND_PATCH_LIFT_M = 0.002

# Twice the area (m^2) at or below which a triangle counts as zero-area.
_ZERO_AREA2 = 1e-12

# Relative tolerance of the per-piece area check after triangulation.
_PIECE_AREA_RTOL = 1e-9


def _signed_area2(tris: np.ndarray) -> np.ndarray:
    """Twice the signed xy area of each ``(T, 3, >=2)`` triangle (> 0 = CCW from above)."""
    d1 = tris[:, 1, :2] - tris[:, 0, :2]
    d2 = tris[:, 2, :2] - tris[:, 0, :2]
    return d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]


def footprint_triangles_of(
    vertices: np.ndarray,
    indices: np.ndarray,
    surface_tags: Optional[np.ndarray] = None,
    *,
    tol: Optional[float] = None,
) -> np.ndarray:
    """Return the ``(T, 3, 3)`` triangles whose xy union is the building's footprint.

    With GroundSurface tags (CityGML LoD2) these are the tag-30 triangles;
    otherwise the downward triangles with every vertex within *tol* of the
    lowest z of the mesh. *tol* defaults to ``FOOTPRINT_Z_TOL_M`` for an
    untagged mesh and to ``LOD1_BASE_TOL_M`` for a tagged one.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if vertices.size == 0 or idx.size < 3:
        return np.empty((0, 3, 3), dtype=np.float64)
    tris = vertices[idx.reshape(-1, 3)]
    tagged = False
    if surface_tags is not None:
        tags = np.asarray(surface_tags).reshape(-1)
        if tags.shape[0] == tris.shape[0]:
            tagged = True
            ground = tags == GROUND_SURFACE_TAG
            if ground.any():
                return tris[ground]
    if tol is None:
        tol = LOD1_BASE_TOL_M if tagged else FOOTPRINT_Z_TOL_M
    z_min = float(tris[:, :, 2].min())
    low = np.all(tris[:, :, 2] <= z_min + tol, axis=1)
    downward = _signed_area2(tris) < -_ZERO_AREA2
    return tris[low & downward]


def _polygon_parts(geom) -> list:
    """Return the non-empty polygons of a shapely geometry (any type)."""
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        parts: list = []
        for g in geom.geoms:
            parts.extend(_polygon_parts(g))
        return parts
    return []


def footprint_polygon_of(
    vertices: np.ndarray,
    indices: np.ndarray,
    surface_tags: Optional[np.ndarray] = None,
    *,
    tol: Optional[float] = None,
):
    """Return the building's footprint as a 2-D shapely (Multi)Polygon, or ``None``."""
    tris = footprint_triangles_of(vertices, indices, surface_tags, tol=tol)
    if tris.shape[0] == 0:
        return None
    tris = tris[np.abs(_signed_area2(tris)) > _ZERO_AREA2]
    if tris.shape[0] == 0:
        return None
    merged = shapely.union_all(shapely.polygons(tris[:, :, :2]))
    if not merged.is_valid:
        merged = shapely.make_valid(merged)
    parts = _polygon_parts(merged)
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)


def _triangulate_with_holes(poly) -> np.ndarray:
    """Triangulate one polygon with holes by ear clipping; ``(T, 3, 2)``."""
    import triangulation_tools

    rings = [np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]]
    rings += [np.asarray(r.coords, dtype=np.float64)[:-1] for r in poly.interiors]
    rings = [r for r in rings if r.shape[0] >= 3]
    if not rings:
        return np.empty((0, 3, 2), dtype=np.float64)
    xy = np.concatenate(rings)
    verts = np.column_stack([xy, np.zeros(xy.shape[0])])
    ring_idx = np.arange(xy.shape[0], dtype=np.uint32)
    starts = np.cumsum([0] + [r.shape[0] for r in rings[:-1]]).astype(np.uint32)
    out, _ = triangulation_tools.triangulateMulti(
        verts, ring_idx, starts, np.zeros(1, dtype=np.uint32),
    )
    out = np.asarray(out, dtype=np.int64)
    if out.size == 0:
        return np.empty((0, 3, 2), dtype=np.float64)
    return xy[out.reshape(-1, 3)]


def _triangulate_piece(poly) -> np.ndarray:
    """Triangulate a piece; check that the triangles cover its area.

    Ear clipping first. If its triangles miss the piece's area, the
    constrained Delaunay triangulation of shapely (when available) is
    used instead.
    """
    tris = _triangulate_with_holes(poly)
    area = float(poly.area)
    got = 0.5 * float(np.abs(_signed_area2(tris)).sum()) if tris.size else 0.0
    if abs(got - area) <= _PIECE_AREA_RTOL * area:
        return tris
    cdt = getattr(shapely, "constrained_delaunay_triangles", None)
    if cdt is not None:
        parts = _polygon_parts(cdt(poly))
        if parts:
            alt = np.array([np.asarray(p.exterior.coords)[:3] for p in parts], dtype=np.float64)
            alt_area = 0.5 * float(np.abs(_signed_area2(alt)).sum())
            if abs(alt_area - area) <= _PIECE_AREA_RTOL * area:
                return alt
    logger.warning(
        "Ground patch piece of area %.6f m2 triangulated to %.6f m2", area, got,
    )
    return tris


class TerrainClipper:
    """Copies the terrain inside a 2-D footprint as new, lifted triangles.

    The terrain arrays are read, never written: every output triangle is
    new.
    """

    def __init__(self, vertices: np.ndarray, indices: np.ndarray) -> None:
        """Index the terrain triangles in 2-D; the arrays are only read."""
        verts = np.asarray(vertices, dtype=np.float64)
        tris = verts[np.asarray(indices, dtype=np.int64).reshape(-1, 3)]
        area2 = _signed_area2(tris)
        # Terrain triangles seen edge-on from above have no height plane.
        keep = np.abs(area2) > _ZERO_AREA2
        self._tris = tris[keep]
        self._area2 = area2[keep]
        self._polys = shapely.polygons(self._tris[:, :, :2])
        self._tree = shapely.STRtree(self._polys)

    def _plane_z(self, t: int, xy: np.ndarray) -> np.ndarray:
        """Return the height of terrain triangle *t* (local index) at the ``(N, 2)`` points."""
        p0, p1, p2 = self._tris[t]
        n = np.cross(p1 - p0, p2 - p0)
        return p0[2] - (n[0] * (xy[:, 0] - p0[0]) + n[1] * (xy[:, 1] - p0[1])) / n[2]

    def clip(self, footprint, lift: float = GROUND_PATCH_LIFT_M) -> tuple[np.ndarray, np.ndarray]:
        """Return new triangles of the terrain inside *footprint*, lifted by *lift*.

        Returns ``(vertices (N, 3) float64, indices (3M,) uint32)``.
        """
        cand = np.sort(self._tree.query(footprint, predicate="intersects"))
        if cand.size == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.uint32)
        pieces = shapely.intersection(self._polys[cand], footprint)
        out: list[np.ndarray] = []
        for t, piece in zip(cand.tolist(), pieces):
            for poly in _polygon_parts(piece):
                if poly.area * 2.0 <= _ZERO_AREA2:
                    continue
                tri2 = _triangulate_piece(poly)
                if tri2.shape[0] == 0:
                    continue
                a2 = _signed_area2(tri2)
                tri2 = tri2[np.abs(a2) > _ZERO_AREA2]
                a2 = a2[np.abs(a2) > _ZERO_AREA2]
                # Keep the winding of the source terrain triangle.
                flip = np.sign(a2) != np.sign(self._area2[t])
                tri2[flip] = tri2[flip][:, [0, 2, 1], :]
                xy = tri2.reshape(-1, 2)
                z = self._plane_z(t, xy) + lift
                out.append(np.column_stack([xy, z]))
        if not out:
            return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.uint32)
        corners = np.concatenate(out)
        verts, inverse = np.unique(corners, axis=0, return_inverse=True)
        return verts, np.asarray(inverse, dtype=np.uint32).reshape(-1)


def patch_xy_area(vertices: np.ndarray, indices: np.ndarray) -> float:
    """Return the total xy area of a triangle set (m^2)."""
    if indices.size == 0:
        return 0.0
    tris = np.asarray(vertices)[np.asarray(indices, dtype=np.int64).reshape(-1, 3)]
    return 0.5 * float(np.abs(_signed_area2(tris)).sum())


def generate_ground_patches(scene: "SceneBuilder") -> dict[str, GroundPatchMesh]:
    """Build the ground patch of every building over the scene's terrain.

    Neither ``scene.terrain`` nor any building is changed. A building
    without footprint triangles, or whose footprint misses the terrain,
    gets no patch.
    """
    if scene.buildings is None or len(scene.buildings) == 0:
        return {}
    terrain = scene.terrain
    if terrain is None or terrain.is_empty:
        return {}

    clipper = TerrainClipper(terrain.vertices, terrain.indices)
    patches: dict[str, GroundPatchMesh] = {}
    no_footprint = 0
    partial = 0
    triangles = 0
    for b in scene.buildings:
        footprint = footprint_polygon_of(b.vertices, b.indices, b.surface_tags)
        if footprint is None:
            no_footprint += 1
            continue
        verts, idx = clipper.clip(footprint)
        if idx.size == 0:
            continue
        if patch_xy_area(verts, idx) < (1.0 - 1e-6) * footprint.area:
            partial += 1
        patches[b.name] = GroundPatchMesh(name=b.name, vertices=verts, indices=idx)
        triangles += idx.size // 3

    logger.info(
        "Ground patches: %d of %d buildings, %d triangles, lifted %.3f m "
        "(%d without footprint triangles, %d not fully over the terrain)",
        len(patches), len(scene.buildings), triangles, GROUND_PATCH_LIFT_M,
        no_footprint, partial,
    )
    return patches

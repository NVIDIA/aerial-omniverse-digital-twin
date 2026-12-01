# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Building footprint extraction: bottom-cap triangles with hull fallback."""

from __future__ import annotations

import numpy as np
import shapely


def bottom_cap_triangles(
    vertices: np.ndarray,
    indices: np.ndarray | None,
    *,
    tol: float = 0.1,
) -> np.ndarray:
    """Return ``(T, 3, 3)`` triangles with all Z <= ``z_min + tol``."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.size == 0 or indices is None:
        return np.empty((0, 3, 3), dtype=np.float64)
    # Count elements, not rows: a (T, 3) array with T = 1 or 2 is valid.
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size < 3:
        return np.empty((0, 3, 3), dtype=np.float64)
    idx = idx.reshape(-1, 3)
    tris = vertices[idx]
    z_min = float(vertices[:, 2].min())
    keep = np.all(tris[:, :, 2] <= z_min + tol, axis=1)
    d1 = tris[:, 1, :2] - tris[:, 0, :2]
    d2 = tris[:, 2, :2] - tris[:, 0, :2]
    area2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    keep &= area2 >= 2e-6
    return tris[keep]


def footprint_triangles(
    vertices: np.ndarray,
    indices: np.ndarray | None = None,
    *,
    tol: float = 0.1,
) -> tuple[np.ndarray, bool]:
    """Return ``(tris (T,3,3) at z_min, used_fallback)`` for a building.

    The footprint is the mesh's bottom cap; with no cap (or no indices)
    the convex hull of the XY projection is triangulated instead.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    cap = bottom_cap_triangles(vertices, indices, tol=tol)
    if cap.shape[0] >= 1:
        tris = cap.copy()
        tris[:, :, 2] = float(vertices[:, 2].min())
        return tris, False
    return _convex_hull_fan(vertices), True


def footprint_polygon(
    vertices: np.ndarray,
    indices: np.ndarray | None,
    *,
    tol: float = 0.1,
) -> shapely.Polygon | shapely.MultiPolygon | None:
    """Union of the bottom-cap triangles as a 2-D polygon; ``None`` if none."""
    tris = bottom_cap_triangles(vertices, indices, tol=tol)
    if tris.shape[0] == 0:
        return None
    merged = shapely.union_all(shapely.polygons(tris[:, :, :2])).buffer(0)
    if merged.is_empty or merged.geom_type not in ("Polygon", "MultiPolygon"):
        return None
    return merged


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """2-D convex hull via Andrew's monotone chain; ``(M, 2)`` CCW hull."""
    points = np.asarray(points)
    n = len(points)
    if n < 3:
        return points

    indices = np.lexsort((points[:, 1], points[:, 0]))
    sorted_points = points[indices]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in sorted_points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(sorted_points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return np.array(lower[:-1] + upper[:-1])


def _convex_hull_fan(vertices: np.ndarray) -> np.ndarray:
    """Fan-triangulated convex hull of the XY projection at ``z_min``."""
    empty = np.empty((0, 3, 3), dtype=np.float64)
    if len(vertices) < 3:
        return empty
    unique_xy = np.unique(vertices[:, :2], axis=0)
    if len(unique_xy) < 3:
        return empty
    hull = _convex_hull_2d(unique_xy)
    if len(hull) < 3:
        return empty
    z_min = float(vertices[:, 2].min())
    tris = np.empty((len(hull) - 2, 3, 3), dtype=np.float64)
    for i in range(1, len(hull) - 1):
        tris[i - 1, :, :2] = (hull[0], hull[i], hull[i + 1])
        tris[i - 1, :, 2] = z_min
    return tris

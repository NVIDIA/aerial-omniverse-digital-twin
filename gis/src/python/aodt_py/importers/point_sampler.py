# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic point sampler over arbitrary Shapely geometries.

Supports uniform sampling, Thomas-cluster natural distribution, and
minimum-spacing enforcement.  All heavy paths are vectorised with NumPy.
"""

from __future__ import annotations

import logging

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import triangulate

logger = logging.getLogger(__name__)


def sample_points(
    geometry: shapely.Geometry,
    n: int,
    *,
    cluster_size: int = 1,
    cluster_sigma: float = 15.0,
    min_spacing: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample *n* points inside *geometry*.

    Parameters
    ----------
    geometry:
        Any Shapely geometry (Polygon, MultiPolygon, …).
    n:
        Target number of points.
    cluster_size:
        Points per cluster parent.  ``1`` gives pure uniform sampling;
        ``>1`` enables Thomas-cluster natural grouping.
    cluster_sigma:
        Standard deviation (in geometry units) of Gaussian scatter
        around each cluster parent.
    min_spacing:
        Minimum distance between returned points.  ``0`` disables.
    rng:
        NumPy random generator (for reproducibility).

    Returns
    -------
    np.ndarray
        ``(K, 2)`` coordinate array.  ``K <= n`` when spacing or
        boundary filtering reduces the count.
    """
    if rng is None:
        rng = np.random.default_rng()

    if n <= 0 or geometry.is_empty:
        return np.empty((0, 2), dtype=np.float64)

    tri_coords, areas = _triangulate_geometry(geometry)
    if len(tri_coords) == 0:
        return np.empty((0, 2), dtype=np.float64)

    if cluster_size <= 1:
        points = _sample_uniform(tri_coords, areas, n, rng)
    else:
        points = _sample_thomas(
            tri_coords, areas, n, cluster_size, cluster_sigma,
            geometry, rng,
        )

    if min_spacing > 0 and len(points) > 0:
        points = _enforce_spacing(points, min_spacing)

    if len(points) > n:
        points = points[rng.choice(len(points), size=n, replace=False)]

    return points


def sample_points_per_hectare(
    geometry: shapely.Geometry,
    density: float,
    *,
    area_m2: float | None = None,
    **kwargs,
) -> np.ndarray:
    """Convenience wrapper: compute *n* from density and area.

    Parameters
    ----------
    geometry:
        Target geometry.
    density:
        Points per hectare.
    area_m2:
        Pre-computed area in square metres.  When *None*, uses
        ``geometry.area`` directly (in geometry-native units — callers
        must pass projected geometry).
    **kwargs:
        Forwarded to :func:`sample_points`.
    """
    if area_m2 is not None:
        area_ha = area_m2 / 10_000.0
    else:
        area_ha = geometry.area / 10_000.0

    n = max(1, int(round(density * area_ha)))
    logger.info(
        "sample_points_per_hectare: area=%.1f ha, density=%.1f/ha, target n=%d",
        area_ha, density, n,
    )
    return sample_points(geometry, n, **kwargs)


# ---------------------------------------------------------------------------
# Triangulation
# ---------------------------------------------------------------------------

def _triangulate_geometry(
    geometry: shapely.Geometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Delaunay-triangulate *geometry* and keep only interior triangles.

    Returns ``(tri_coords, areas)`` where ``tri_coords`` is ``(M, 3, 2)``
    and ``areas`` is ``(M,)``.
    """
    polys = _to_polygons(geometry)
    if not polys:
        return np.empty((0, 3, 2)), np.empty((0,))

    merged = shapely.union_all(polys) if len(polys) > 1 else polys[0]

    raw_tris = triangulate(merged)

    kept: list[np.ndarray] = []
    for t in raw_tris:
        centroid = t.centroid
        if merged.contains(centroid):
            kept.append(np.array(t.exterior.coords[:3]))

    if not kept:
        return np.empty((0, 3, 2)), np.empty((0,))

    tri_coords = np.array(kept, dtype=np.float64)  # (M, 3, 2)
    v1 = tri_coords[:, 1] - tri_coords[:, 0]
    v2 = tri_coords[:, 2] - tri_coords[:, 0]
    areas = 0.5 * np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])

    return tri_coords, areas


def _to_polygons(geometry: shapely.Geometry) -> list[Polygon]:
    """Flatten *geometry* into a list of non-empty polygons."""
    if isinstance(geometry, Polygon):
        return [geometry] if not geometry.is_empty else []
    if isinstance(geometry, MultiPolygon):
        return [p for p in geometry.geoms if not p.is_empty]
    if hasattr(geometry, "geoms"):
        out: list[Polygon] = []
        for g in geometry.geoms:
            out.extend(_to_polygons(g))
        return out
    return []


# ---------------------------------------------------------------------------
# Sampling strategies
# ---------------------------------------------------------------------------

def _sample_uniform(
    tri_coords: np.ndarray,
    areas: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Uniform sampling via area-weighted triangle selection + barycentric."""
    return _barycentric_sample(tri_coords, areas, n, rng)


def _sample_thomas(
    tri_coords: np.ndarray,
    areas: np.ndarray,
    n: int,
    cluster_size: int,
    sigma: float,
    geometry: shapely.Geometry,
    rng: np.random.Generator,
) -> np.ndarray:
    """Thomas cluster process: uniform parents, Gaussian children."""
    n_parents = max(1, n // cluster_size)
    oversample = int(n_parents * 1.3) + 1

    parents = _barycentric_sample(tri_coords, areas, oversample, rng)

    offsets = rng.normal(0, sigma, size=(len(parents), cluster_size, 2))
    children = parents[:, np.newaxis, :] + offsets
    children = children.reshape(-1, 2)

    mask = shapely.contains(geometry, shapely.points(children))
    children = children[mask]

    return children


def _barycentric_sample(
    tri_coords: np.ndarray,
    areas: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Area-weighted triangle selection + barycentric point generation."""
    probs = areas / areas.sum()
    chosen = rng.choice(len(tri_coords), size=n, p=probs)

    r1 = rng.random(n)
    r2 = rng.random(n)
    sqrt_r1 = np.sqrt(r1)

    A = tri_coords[chosen, 0]
    B = tri_coords[chosen, 1]
    C = tri_coords[chosen, 2]

    points = (
        A * (1 - sqrt_r1)[:, np.newaxis]
        + B * (sqrt_r1 * (1 - r2))[:, np.newaxis]
        + C * (sqrt_r1 * r2)[:, np.newaxis]
    )
    return points


# ---------------------------------------------------------------------------
# Spacing enforcement
# ---------------------------------------------------------------------------

def _enforce_spacing(
    points: np.ndarray,
    min_dist: float,
) -> np.ndarray:
    """Greedy KDTree-based thinning: drop later points that are too close."""
    from scipy.spatial import KDTree

    tree = KDTree(points)
    pairs = tree.query_pairs(min_dist)

    if not pairs:
        return points

    remove: set[int] = set()
    for i, j in sorted(pairs):
        if i not in remove and j not in remove:
            remove.add(j)

    keep = np.array(sorted(set(range(len(points))) - remove))
    return points[keep]

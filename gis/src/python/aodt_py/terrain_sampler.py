# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vectorised terrain Z sampling over a triangle mesh."""

from __future__ import annotations

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.strtree import STRtree


class TerrainSampler:
    """Sample Z at XY points: barycentric on the containing triangle, or the
    nearest vertex's Z for points outside the mesh hull."""

    def __init__(self, vertices: np.ndarray, indices: np.ndarray) -> None:
        self._vertices = np.asarray(vertices, dtype=np.float64)
        tris = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
        self._tris = tris
        tv = self._vertices[tris]  # (M, 3, 3)

        d00 = tv[:, 1, 0] - tv[:, 0, 0]
        d01 = tv[:, 1, 1] - tv[:, 0, 1]
        d10 = tv[:, 2, 0] - tv[:, 0, 0]
        d11 = tv[:, 2, 1] - tv[:, 0, 1]
        denom = d00 * d11 - d10 * d01
        self._tree_tris = np.nonzero(np.abs(denom) > 1e-12)[0]
        self._tree = STRtree(shapely.polygons(tv[self._tree_tris, :, :2]))
        self._kdtree = cKDTree(self._vertices[:, :2])

    def sample(self, xy: np.ndarray) -> np.ndarray:
        """Return sampled Z for each ``(x, y)`` row of *xy* (N, 2)."""
        xy = np.asarray(xy, dtype=np.float64)
        out = np.full(xy.shape[0], np.nan, dtype=np.float64)

        pairs = self._tree.query(shapely.points(xy), predicate="intersects")
        if pairs.size:
            # First intersecting triangle per point; on shared edges both
            # candidates yield the same barycentric Z.
            _, keep = np.unique(pairs[0], return_index=True)
            point_idx = pairs[0][keep]
            tri_idx = self._tree_tris[pairs[1][keep]]
            out[point_idx] = self._barycentric_z(xy[point_idx], tri_idx)

        missing = np.isnan(out)
        if missing.any():
            _, nearest = self._kdtree.query(xy[missing])
            out[missing] = self._vertices[nearest, 2]
        return out

    def _barycentric_z(self, pts: np.ndarray, tri_idx: np.ndarray) -> np.ndarray:
        tri = self._tris[tri_idx]
        v0 = self._vertices[tri[:, 0]]
        v1 = self._vertices[tri[:, 1]]
        v2 = self._vertices[tri[:, 2]]

        d00 = v1[:, 0] - v0[:, 0]
        d01 = v1[:, 1] - v0[:, 1]
        d10 = v2[:, 0] - v0[:, 0]
        d11 = v2[:, 1] - v0[:, 1]
        dp0 = pts[:, 0] - v0[:, 0]
        dp1 = pts[:, 1] - v0[:, 1]

        denom = d00 * d11 - d10 * d01
        safe = np.where(np.abs(denom) > 1e-12, denom, 1.0)
        u = (dp0 * d11 - d10 * dp1) / safe
        v = (d00 * dp1 - dp0 * d01) / safe
        return (1.0 - u - v) * v0[:, 2] + u * v1[:, 2] + v * v2[:, 2]

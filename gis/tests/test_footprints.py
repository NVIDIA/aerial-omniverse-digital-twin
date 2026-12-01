# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for aodt_py.footprints: bottom-cap extraction, hull fallback,
and the TerrainSampler base-height fallback in _extract_footprints."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPT_DIR = Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPoint, Point

from aodt_py.footprints import (
    bottom_cap_triangles,
    footprint_polygon,
    footprint_triangles,
)
from aodt_py.harmonizers.terrain_buildings import _extract_footprints
from aodt_py.scene_data import BuildingCollection, BuildingMesh, LayerFrame


def _box(sx: float = 10.0, sy: float = 20.0, h: float = 15.0):
    """Closed box mesh with a bottom cap: 8 verts, 12 tris."""
    v = np.array([
        [0, 0, 0], [sx, 0, 0], [sx, sy, 0], [0, sy, 0],
        [0, 0, h], [sx, 0, h], [sx, sy, h], [0, sy, h],
    ], dtype=np.float64)
    idx = np.array([
        0, 2, 1, 0, 3, 2,          # bottom
        4, 5, 6, 4, 6, 7,          # top
        0, 1, 5, 0, 5, 4,          # -y wall
        1, 2, 6, 1, 6, 5,          # +x wall
        2, 3, 7, 2, 7, 6,          # +y wall
        3, 0, 4, 3, 4, 7,          # -x wall
    ], dtype=np.uint32)
    return v, idx


def _l_prism(h: float = 10.0):
    """L-shaped prism: footprint (0,0)-(3,0)-(3,1)-(1,1)-(1,3)-(0,3)."""
    fp = np.array([
        [0, 0], [3, 0], [3, 1], [1, 1], [1, 3], [0, 3],
    ], dtype=np.float64)
    v = np.vstack([
        np.column_stack([fp, np.zeros(6)]),
        np.column_stack([fp, np.full(6, h)]),
    ])
    cap = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]]
    tris = list(cap)
    tris += [[a + 6, c + 6, b + 6] for a, b, c in cap]
    for k in range(6):
        a, b = k, (k + 1) % 6
        tris += [[a, b, b + 6], [a, b + 6, a + 6]]
    return v, np.array(tris, dtype=np.uint32)


class TestFootprintTriangles:

    def test_box_bottom_cap(self):
        v, idx = _box()
        tris, used_fallback = footprint_triangles(v, idx)
        assert not used_fallback
        assert tris.shape == (2, 3, 3)
        np.testing.assert_allclose(tris[:, :, 2], 0.0)
        poly = footprint_polygon(v, idx)
        assert poly is not None
        assert poly.area == pytest.approx(200.0)

    def test_l_shaped_polygon_excludes_notch(self):
        v, idx = _l_prism()
        tris, used_fallback = footprint_triangles(v, idx)
        assert not used_fallback
        poly = footprint_polygon(v, idx)
        assert poly is not None
        assert poly.area == pytest.approx(5.0)  # 9 - 2x2 notch
        notch = Point(1.5, 1.5)
        assert not poly.contains(notch)
        hull = MultiPoint(v[:, :2].tolist()).convex_hull
        assert hull.contains(notch)

    def test_open_shell_falls_back_to_hull(self):
        v, idx = _box()
        walls = idx.reshape(-1, 3)[4:]  # drop bottom + top caps
        tris, used_fallback = footprint_triangles(v, walls.reshape(-1))
        assert used_fallback
        assert tris.shape[0] >= 1
        union = shapely.union_all(shapely.polygons(tris[:, :, :2]))
        assert union.area == pytest.approx(200.0)  # hull covers the AABB

    def test_no_indices_uses_hull(self):
        v, _ = _box()
        tris, used_fallback = footprint_triangles(v, None)
        assert used_fallback
        assert bottom_cap_triangles(v, None).shape == (0, 3, 3)


def _grid(lo, hi, n, z_fn):
    xs = np.linspace(lo, hi, n)
    verts = np.array(
        [[x, y, z_fn(x)] for y in xs for x in xs], dtype=np.float64,
    )
    idx = []
    for r in range(n - 1):
        for c in range(n - 1):
            a = r * n + c
            idx += [a, a + 1, a + n, a + 1, a + n + 1, a + n]
    return verts, np.array(idx, dtype=np.uint32)


class TestExtractFootprintsSamplerFallback:

    def test_base_z_sampled_when_no_terrain_vertex_in_aabb(self):
        """5 m building between 100 m-spaced terrain nodes on plane
        z = 0.01 x: base_z comes from the TerrainSampler, not min_z."""
        tv, ti = _grid(0.0, 200.0, 3, lambda x: 0.01 * x)

        bverts = np.array([
            [47.5, 47.5, 0.0], [52.5, 47.5, 0.0],
            [52.5, 52.5, 0.0], [47.5, 52.5, 0.0],
            [47.5, 47.5, 10.0], [52.5, 52.5, 10.0],
        ], dtype=np.float64)
        bidx = np.array([0, 2, 1, 0, 3, 2], dtype=np.uint32)  # bottom cap only
        scene = SimpleNamespace(
            buildings=BuildingCollection(
                buildings={"b": BuildingMesh(name="b", vertices=bverts, indices=bidx)},
                frame=LayerFrame.LOCAL,
            ),
        )

        regions = _extract_footprints(scene, tv, ti, method="max")
        assert len(regions) == 1
        # fp verts at x = 47.5/52.5 plus centroid x = 50 -> max 0.525
        assert regions[0]["base_z"] == pytest.approx(0.525)
        assert regions[0]["original_min_z"] == pytest.approx(0.0)


class TestDegenerateTriangles:
    def test_bottom_cap_drops_collinear_triangle(self):
        verts = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, 0.0, 5.0],
        ], dtype=np.float64)
        idx = np.array([0, 1, 2, 0, 1, 1], dtype=np.uint32)
        tris = bottom_cap_triangles(verts, idx)
        assert tris.shape == (1, 3, 3)

    def test_points_in_triangle_degenerate_no_warning(self):
        """denom == 0 and small-negative denom must not divide by zero."""
        import warnings

        from aodt_py.terraform_terrain import _points_in_triangle

        pts = np.array([[0.5, 0.5], [0.25, 0.0]])
        for tri in (
            np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]),
            np.array([[0.0, 0.0], [1.0, 0.0], [0.5, -1e-12]]),
        ):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                with np.errstate(all="raise"):
                    _points_in_triangle(pts, tri)
            assert not [
                w for w in rec if issubclass(w.category, RuntimeWarning)
            ]


@pytest.mark.parametrize("shape", [(-1,), (-1, 3)])
def test_bottom_cap_counts_index_elements_not_rows(shape):
    """A one- or two-triangle cap given as a (T, 3) array is found: the
    early return tests the element count, not len() of the rows."""
    v = np.array(
        [[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]], dtype=np.float64,
    )
    one = np.array([0, 1, 2], dtype=np.uint32).reshape(shape)
    two = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32).reshape(shape)
    assert bottom_cap_triangles(v, one).shape == (1, 3, 3)
    assert bottom_cap_triangles(v, two).shape == (2, 3, 3)
    tris, used_fallback = footprint_triangles(v, two)
    assert tris.shape == (2, 3, 3) and not used_fallback
    assert bottom_cap_triangles(v, np.array([0, 1], dtype=np.uint32)).size == 0

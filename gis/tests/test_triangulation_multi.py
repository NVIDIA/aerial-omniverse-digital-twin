# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for triangulation_tools.triangulateMulti.

Run with:
    pytest tests/test_triangulation_multi.py -q
"""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

tri = pytest.importorskip("triangulation_tools")


def _assert_valid_tris(verts: np.ndarray, indices: np.ndarray) -> None:
    assert indices.size % 3 == 0
    if indices.size:
        assert int(indices.min()) >= 0
        assert int(indices.max()) < len(verts)


def test_triangulate_unit_square():
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        dtype=np.float64,
    )
    # One polygon, one ring: vertices 0..3
    ring_indices = np.array([0, 1, 2, 3], dtype=np.uint32)
    rings = np.array([0], dtype=np.uint32)       # ring 0 starts at index 0
    polygons = np.array([0], dtype=np.uint32)    # polygon 0 starts at ring 0

    out_i, out_polys = tri.triangulateMulti(verts, ring_indices, rings, polygons)

    _assert_valid_tris(verts, out_i)
    assert out_i.size == 6  # two triangles
    assert out_polys.size == out_i.size // 3
    assert set(out_polys.tolist()) == {0}


def test_triangulate_square_with_hole():
    # Outer unit square, inner hole inset by 0.25
    verts = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0.25, 0.25, 0], [0.75, 0.25, 0], [0.75, 0.75, 0], [0.25, 0.75, 0],
        ],
        dtype=np.float64,
    )
    # Outer CCW, inner CW (or both same — triangulator orients)
    ring_indices = np.array(
        [0, 1, 2, 3, 4, 5, 6, 7],
        dtype=np.uint32,
    )
    rings = np.array([0, 4], dtype=np.uint32)  # outer at 0, hole at 4
    polygons = np.array([0], dtype=np.uint32)

    out_i, out_polys = tri.triangulateMulti(verts, ring_indices, rings, polygons)

    _assert_valid_tris(verts, out_i)
    assert out_i.size >= 6
    assert out_polys.size == out_i.size // 3
    # All produced triangles belong to polygon 0
    assert set(out_polys.tolist()) == {0}


def test_triangulate_two_polygons():
    verts = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [3, 0, 0], [4, 0, 0], [4, 1, 0], [3, 1, 0],
        ],
        dtype=np.float64,
    )
    ring_indices = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint32)
    rings = np.array([0, 4], dtype=np.uint32)
    polygons = np.array([0, 1], dtype=np.uint32)  # each ring is its own polygon

    out_i, out_polys = tri.triangulateMulti(verts, ring_indices, rings, polygons)

    _assert_valid_tris(verts, out_i)
    assert out_i.size == 12  # two squares → 4 tris
    assert set(out_polys.tolist()) == {0, 1}
    assert np.count_nonzero(out_polys == 0) == 2
    assert np.count_nonzero(out_polys == 1) == 2


def test_triangulate_closed_ring_duplicate_endpoint():
    """Closed rings that repeat the first vertex are accepted and cleaned."""
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        dtype=np.float64,
    )
    ring_indices = np.array([0, 1, 2, 3, 0], dtype=np.uint32)
    rings = np.array([0], dtype=np.uint32)
    polygons = np.array([0], dtype=np.uint32)

    out_i, out_polys = tri.triangulateMulti(verts, ring_indices, rings, polygons)

    _assert_valid_tris(verts, out_i)
    assert out_i.size == 6


def test_triangulate_empty_outer_ring_produces_no_tris():
    """Degenerate empty outer after unique/erase must not crash or emit tris."""
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    # All-duplicate indices collapse to empty after unique
    ring_indices = np.array([0, 0, 0], dtype=np.uint32)
    rings = np.array([0], dtype=np.uint32)
    polygons = np.array([0], dtype=np.uint32)

    out_i, out_polys = tri.triangulateMulti(verts, ring_indices, rings, polygons)

    assert out_i.size == 0
    assert out_polys.size == 0


def test_triangulate_vertical_wall_polygon():
    """Non-horizontal polygon (YZ plane) still triangulates via orientation."""
    verts = np.array(
        [[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]],
        dtype=np.float64,
    )
    ring_indices = np.array([0, 1, 2, 3], dtype=np.uint32)
    rings = np.array([0], dtype=np.uint32)
    polygons = np.array([0], dtype=np.uint32)

    out_i, out_polys = tri.triangulateMulti(verts, ring_indices, rings, polygons)

    _assert_valid_tris(verts, out_i)
    assert out_i.size == 6

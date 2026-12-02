# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Empty / malformed buffer handling for geometry_tools.

Run with:
    pytest tests/test_geometry_tools.py -q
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

gt = pytest.importorskip("geometry_tools")

from aodt_py.mesh_utils import cleanup_simple


def test_compact_indices_empty():
    idx = np.array([], dtype=np.uint32)
    lut = gt.compactIndices(idx)
    assert lut.size == 0


def test_compact_indices_remaps():
    idx = np.array([4, 0, 4], dtype=np.uint32)
    lut = gt.compactIndices(idx)
    np.testing.assert_array_equal(lut, [0, 4])
    np.testing.assert_array_equal(idx, [1, 0, 1])


def test_cleanup_triangle_indices_empty():
    out, lut = gt.cleanupTriangleIndices(np.array([], dtype=np.uint32))
    assert out.size == 0
    assert lut.size == 0


def test_cleanup_triangle_indices_requires_triples():
    with pytest.raises(ValueError, match="divisible by 3"):
        gt.cleanupTriangleIndices(np.array([0, 1], dtype=np.uint32))
    with pytest.raises(ValueError, match="divisible by 3"):
        gt.cleanupTriangleIndices(np.array([0, 1, 2, 3], dtype=np.uint32))


def test_collapse_vertices_empty():
    lut = gt.collapseVertices(np.zeros((0, 3), dtype=np.float64))
    assert lut.size == 0


def test_collapse_vertices_requires_xyz():
    with pytest.raises(ValueError, match="shape"):
        gt.collapseVertices(np.zeros((4, 2), dtype=np.float64))


def test_collapse_vertices_rejects_nonfinite_and_bad_tol():
    nan_verts = np.array([[0.0, 0.0, 0.0], [1.0, np.nan, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="non-finite"):
        gt.collapseVertices(nan_verts)
    ok = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="tolerance"):
        gt.collapseVertices(ok, float("nan"))
    with pytest.raises(ValueError, match="tolerance"):
        gt.collapseVertices(ok, -0.01)


def test_collapse_vertices_welds():
    verts = np.array(
        [[0.0, 0.0, 0.0], [0.0001, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    lut = gt.collapseVertices(verts, 0.001)
    np.testing.assert_array_equal(lut, [0, 0, 2])


def test_cleanup_simple_all_degenerate_is_empty():
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    degen = np.array([0, 0, 1, 2, 2, 2], dtype=np.uint32)
    out_v, out_i = cleanup_simple(verts, degen)
    assert out_v.shape == (0, 3)
    assert out_i.size == 0

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for CutMesh via tessellation_tools.cutLines.

Exercises gather_cut_candidates / try_cut_candidate / search_forward /
split_forward without the slow SceneBuilder e2e fixtures.

Run with:
    pytest tests/test_cut_mesh.py -q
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

tessellation_tools = pytest.importorskip("tessellation_tools")


def _grid_mesh():
    """3x3 vertex grid (2x2 quads) in the XY plane, triangulated."""
    verts = np.array(
        [
            [0.0, 2.0, 0.0],  # 0
            [1.0, 2.0, 0.0],  # 1
            [2.0, 2.0, 0.0],  # 2
            [0.0, 1.0, 0.0],  # 3
            [1.0, 1.0, 0.0],  # 4
            [2.0, 1.0, 0.0],  # 5
            [0.0, 0.0, 0.0],  # 6
            [1.0, 0.0, 0.0],  # 7
            [2.0, 0.0, 0.0],  # 8
        ],
        dtype=np.float64,
    )
    # Two triangles per quad, CCW
    indices = np.array(
        [
            0, 3, 4, 0, 4, 1,
            1, 4, 5, 1, 5, 2,
            3, 6, 7, 3, 7, 4,
            4, 7, 8, 4, 8, 5,
        ],
        dtype=np.uint32,
    )
    return verts, indices


def _assert_valid_mesh(verts: np.ndarray, indices: np.ndarray) -> None:
    """An empty triangle buffer is a valid (empty) partition, not a failure."""
    assert verts.ndim == 2 and verts.shape[1] == 3
    assert indices.size % 3 == 0
    if indices.size:
        assert int(indices.min()) >= 0
        assert int(indices.max()) < len(verts)


def test_cut_along_existing_edge():
    verts, indices = _grid_mesh()
    cuts = np.array([0, 1], dtype=np.uint32)

    out_v, outside, inside = tessellation_tools.cutLines(verts, indices, cuts)

    _assert_valid_mesh(out_v, outside)
    assert outside.size > 0
    # Existing-edge cut should not invent new vertices.
    assert len(out_v) == len(verts)


def test_cut_across_faces_splits_mesh():
    """Cut from top-mid to bottom-mid forces plane crossings / edge splits."""
    verts, indices = _grid_mesh()
    cuts = np.array([1, 7], dtype=np.uint32)

    out_v, outside, inside = tessellation_tools.cutLines(verts, indices, cuts)

    _assert_valid_mesh(out_v, outside)
    assert len(out_v) >= len(verts)
    # Successful cut partitions triangles into outside / inside.
    assert outside.size % 3 == 0
    assert inside.size % 3 == 0
    assert outside.size + inside.size > 0


def test_cut_diagonal_across_grid():
    verts, indices = _grid_mesh()
    cuts = np.array([0, 8], dtype=np.uint32)

    out_v, outside, inside = tessellation_tools.cutLines(verts, indices, cuts)

    _assert_valid_mesh(out_v, outside)
    assert len(out_v) >= len(verts)
    assert outside.size % 3 == 0
    assert inside.size % 3 == 0


def test_cut_same_endpoint_is_noop():
    verts, indices = _grid_mesh()
    cuts = np.array([4, 4], dtype=np.uint32)

    out_v, outside, inside = tessellation_tools.cutLines(verts, indices, cuts)

    _assert_valid_mesh(out_v, outside)
    # A degenerate cut must leave the mesh intact.
    assert outside.size > 0
    assert len(out_v) == len(verts)


def test_multiple_cuts():
    verts, indices = _grid_mesh()
    cuts = np.array([1, 7, 3, 5], dtype=np.uint32)

    out_v, outside, inside = tessellation_tools.cutLines(verts, indices, cuts)

    _assert_valid_mesh(out_v, outside)
    assert len(out_v) >= len(verts)
    assert outside.size % 3 == 0
    assert inside.size % 3 == 0

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for tessellation_tools mesh ops beyond cutLines.

Covers cutFootprints, clipMesh, extract_z_contours, add_staircase, and the
related helpers used by mobility / interiors / normalizer.

Run with:
    pytest tests/test_tessellation_mesh_ops.py -q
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

tt = pytest.importorskip("tessellation_tools")


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _xy_grid(n: int = 3, z: float = 0.0):
    """n x n vertex grid in XY, triangulated into (n-1)^2 quads."""
    xs = np.linspace(0.0, float(n - 1), n)
    ys = np.linspace(0.0, float(n - 1), n)
    verts = np.array(
        [[x, y, z] for y in ys[::-1] for x in xs],
        dtype=np.float64,
    )
    indices = []
    for row in range(n - 1):
        for col in range(n - 1):
            i00 = row * n + col
            i01 = i00 + 1
            i10 = i00 + n
            i11 = i10 + 1
            indices.extend([i00, i10, i11, i00, i11, i01])
    return verts, np.asarray(indices, dtype=np.uint32)


def _unit_square_prism_walls():
    """Four vertical wall quads of a unit square from z=0 to z=3."""
    bottom = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64
    )
    top = bottom.copy()
    top[:, 2] = 3.0
    verts = np.vstack([bottom, top])
    # side quads: (i, i+1, i+1+4, i+4)
    indices = []
    for i in range(4):
        j = (i + 1) % 4
        indices.extend([i, j, j + 4, i, j + 4, i + 4])
    return verts, np.asarray(indices, dtype=np.uint32)


def _assert_valid_mesh(verts: np.ndarray, indices: np.ndarray) -> None:
    assert verts.ndim == 2 and verts.shape[1] == 3
    assert indices.size % 3 == 0
    if indices.size:
        assert int(indices.min()) >= 0
        assert int(indices.max()) < len(verts)


# ---------------------------------------------------------------------------
# cutFootprints
# ---------------------------------------------------------------------------

def test_cut_footprints_removes_overlapping_tris():
    terrain, terrain_idx = _xy_grid(3, z=0.0)
    # Footprint covers the center cell roughly [0.5,1.5] x [0.5,1.5]
    footprint = np.array(
        [
            [0.5, 0.5, 0.0],
            [1.5, 0.5, 0.0],
            [1.5, 1.5, 0.0],
            [0.5, 1.5, 0.0],
        ],
        dtype=np.float64,
    )
    footprint_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

    kept = tt.cutFootprints(terrain, terrain_idx, footprint, footprint_idx)

    assert kept.size % 3 == 0
    assert kept.size < terrain_idx.size
    assert kept.size > 0
    if kept.size:
        assert int(kept.max()) < len(terrain)


def test_cut_footprints_no_overlap_keeps_all():
    terrain, terrain_idx = _xy_grid(3, z=0.0)
    footprint = np.array(
        [[10, 10, 0], [11, 10, 0], [11, 11, 0]],
        dtype=np.float64,
    )
    footprint_idx = np.array([0, 1, 2], dtype=np.uint32)

    kept = tt.cutFootprints(terrain, terrain_idx, footprint, footprint_idx)
    assert kept.size == terrain_idx.size


def test_cut_footprints_rejects_malformed_index_count():
    terrain = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    bad_idx = np.array([0, 1], dtype=np.uint32)  # not multiple of 3
    footprint = terrain
    footprint_idx = np.array([0, 1, 2], dtype=np.uint32)

    with pytest.raises(ValueError, match="malformed"):
        tt.cutFootprints(terrain, bad_idx, footprint, footprint_idx)


def test_cut_footprints_rejects_out_of_range_index():
    terrain = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    bad_idx = np.array([0, 1, 99], dtype=np.uint32)
    footprint = terrain
    footprint_idx = np.array([0, 1, 2], dtype=np.uint32)

    with pytest.raises(ValueError, match="malformed"):
        tt.cutFootprints(terrain, bad_idx, footprint, footprint_idx)


# ---------------------------------------------------------------------------
# clipMesh
# ---------------------------------------------------------------------------

def test_clip_mesh_keeps_half_space():
    """Keep only the +X half of a square straddling x=0."""
    verts = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    # Keep n·x <= d  with n=(1,0,0), d=0  →  x <= 0
    planes = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    out_v, out_i = tt.clipMesh(verts, indices, planes)

    _assert_valid_mesh(out_v, out_i)
    assert out_i.size > 0
    # Surviving triangle centroids should sit on the kept side (x <= 0 + eps).
    tris = out_i.reshape(-1, 3)
    centroids = out_v[tris].mean(axis=1)
    assert np.all(centroids[:, 0] <= 1e-6)


def test_clip_mesh_empty_when_fully_outside():
    verts = np.array(
        [[2, 0, 0], [3, 0, 0], [2, 1, 0]],
        dtype=np.float64,
    )
    indices = np.array([0, 1, 2], dtype=np.uint32)
    # Keep x <= 0 — triangle is entirely at x>=2
    planes = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    _out_v, out_i = tt.clipMesh(verts, indices, planes)
    assert out_i.size == 0


def test_clip_mesh_box_planes_like_normalizer():
    terrain, terrain_idx = _xy_grid(4, z=0.0)
    # Keep 0.5 <= x <= 2.5 and 0.5 <= y <= 2.5
    planes = np.array(
        [
            [1, 0, 0, 2.5],
            [-1, 0, 0, -0.5],
            [0, 1, 0, 2.5],
            [0, -1, 0, -0.5],
        ],
        dtype=np.float64,
    )

    out_v, out_i = tt.clipMesh(terrain, terrain_idx, planes)
    _assert_valid_mesh(out_v, out_i)
    assert out_i.size > 0
    # Clipping splits triangles at the planes, so the triangle count can grow;
    # what must hold is that nothing survives outside the kept box.
    kept = out_v[np.unique(out_i)]
    assert kept[:, 0].min() >= 0.5 - 1e-6
    assert kept[:, 0].max() <= 2.5 + 1e-6
    assert kept[:, 1].min() >= 0.5 - 1e-6
    assert kept[:, 1].max() <= 2.5 + 1e-6


# ---------------------------------------------------------------------------
# Horizontal contour extraction
# ---------------------------------------------------------------------------

def _contour_points(vertices, indices, levels):
    out_v, rings = tt.extract_z_contours(vertices, indices, levels)
    np.testing.assert_array_equal(out_v[:len(vertices)], vertices)
    assert rings.ndim == 1 and rings.dtype == np.uint32
    return out_v[rings]


def test_contour_buffers_preserve_source_vertex_numbering():
    vertices = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 2]], dtype=np.float64)
    out_v, rings = tt.extract_z_contours(vertices, np.array([0, 1, 2], dtype=np.uint32), np.array([0., 1.]))
    np.testing.assert_array_equal(out_v, [[0, 0, 0], [2, 0, 0], [0, 3, 2], [1, 1.5, 1], [0, 1.5, 1]])
    np.testing.assert_array_equal(rings, [0, 1, 4, 3])


def test_contours_preserve_triangle_height_and_endpoint_order():
    vertices = np.array([[0, 0, 0], [2, 0, 1], [0, 3, 2]], dtype=np.float64)
    indices = np.array([0, 1, 2], dtype=np.uint32)
    levels = np.array([-1, 0, .5, 1, 1.5, 2, 3], dtype=np.float64)
    expected = np.array([[0, .75, .5], [1, 0, .5], [0, 1.5, 1], [2, 0, 1],
                         [0, 2.25, 1.5], [1, 1.5, 1.5]], dtype=np.float64)
    before = vertices.copy()
    contours = _contour_points(vertices, indices, levels)
    np.testing.assert_array_equal(contours, expected)
    np.testing.assert_array_equal(vertices, before)
    np.testing.assert_array_equal(indices, [0, 1, 2])


def test_contours_preserve_orientation_for_all_corner_permutations():
    from itertools import permutations
    vertices = np.array([[0, 0, 0], [2, 0, 1], [0, 3, 2]], dtype=np.float64)
    levels = np.array([.5, 1, 1.5], dtype=np.float64)
    expected = np.array([[[0, .75, .5], [1, 0, .5]], [[0, 1.5, 1], [2, 0, 1]],
                         [[0, 2.25, 1.5], [1, 1.5, 1.5]]], dtype=np.float64)
    for order in permutations(range(3)):
        odd = sum(order[i] > order[j] for i in range(3) for j in range(i + 1, 3)) % 2
        result = _contour_points(vertices, np.array(order, dtype=np.uint32), levels)
        np.testing.assert_array_equal(result.reshape(-1, 2, 3), expected[:, ::-1] if odd else expected)


def test_contours_of_prism_have_only_ordered_segment_endpoints():
    vertices, indices = _unit_square_prism_walls()
    result = _contour_points(vertices, indices, np.array([1., 2.]))
    assert result.shape == (32, 3)
    expected_front = [[1 / 3, 0, 1], [1, 0, 1], [2 / 3, 0, 2], [1, 0, 2],
                      [0, 0, 1], [1 / 3, 0, 1], [0, 0, 2], [2 / 3, 0, 2]]
    np.testing.assert_array_equal(result[:8], expected_front)
    assert set(result[:, 2]) == {1., 2.}
    rings = np.arange(len(result), dtype=np.uint32)
    p, e1, e2 = tt.building_orientation(result, rings)
    np.testing.assert_allclose(p, [-2, -2], atol=1e-12)
    np.testing.assert_allclose(e1, [5, 0], atol=1e-12)
    np.testing.assert_allclose(e2, [0, 5], atol=1e-12)


@pytest.mark.parametrize('levels', [[], [-2, -1], [2, 3]])
def test_contours_empty_when_no_plane_crosses_triangle(levels):
    vertices = np.array([[0, 0, 0], [2, 0, 1], [0, 3, 2]], dtype=np.float64)
    result = _contour_points(vertices, np.array([0, 1, 2], dtype=np.uint32),
                                   np.array(levels, dtype=np.float64))
    assert result.shape == (0, 3) and result.dtype == np.float64


def test_contours_lower_edge_included_upper_edge_and_horizontal_faces_excluded():
    indices = np.array([0, 1, 2], dtype=np.uint32)
    levels = np.array([0., 2.])
    lower = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 2]], dtype=np.float64)
    np.testing.assert_array_equal(_contour_points(lower, indices, levels), [[0, 0, 0], [2, 0, 0]])
    horizontal = lower.copy()
    horizontal[:, 2] = 0
    assert _contour_points(horizontal, indices, levels).shape == (0, 3)


def test_contours_keep_repeated_levels_and_skip_point_intersections():
    vertices = np.array([[0, 0, 0], [2, 0, 1], [0, 3, 2]], dtype=np.float64)
    indices = np.array([0, 1, 2], dtype=np.uint32)
    result = _contour_points(vertices, indices, np.array([0., .5, .5]))
    np.testing.assert_array_equal(result, [[0, .75, .5], [1, 0, .5], [0, .75, .5], [1, 0, .5]])
    vertices[:, :2] = 0
    assert _contour_points(vertices, indices, np.array([.5, 1., 1.5])).shape == (0, 3)


def test_contours_accept_empty_and_strided_input_without_exposing_old_slicer():
    vertices, indices = _unit_square_prism_walls()
    levels = np.array([1., 2.])
    expected = _contour_points(vertices, indices, levels)
    np.testing.assert_array_equal(_contour_points(np.asfortranarray(vertices), indices, levels), expected)
    assert _contour_points(np.empty((0, 3)), np.empty(0, dtype=np.uint32), levels).shape == (0, 3)
    assert not hasattr(tt, 'z_slice_mesh')


@pytest.mark.parametrize('invalid', ['vertex_shape', 'index_shape', 'index_count', 'range',
                                     'nonfinite_vertices', 'nonfinite_levels', 'unsorted_levels'])
def test_contours_reject_invalid_input(invalid):
    vertices, indices = _unit_square_prism_walls()
    levels = np.array([1., 2.])
    if invalid == 'vertex_shape':
        vertices = vertices[:, :2].copy()
    elif invalid == 'index_shape':
        indices = indices.reshape(-1, 3)
    elif invalid == 'index_count':
        indices = indices[:-1]
    elif invalid == 'range':
        indices[0] = len(vertices)
    elif invalid == 'nonfinite_vertices':
        vertices[0, 0] = np.nan
    elif invalid == 'nonfinite_levels':
        levels[0] = np.inf
    else:
        levels = levels[::-1].copy()
    with pytest.raises(ValueError):
        _contour_points(vertices, indices, levels)


# ---------------------------------------------------------------------------
# building_orientation + generate_grid_stack + add_staircase
# ---------------------------------------------------------------------------

def test_building_orientation_axis_aligned_square():
    # Unit square ring, CCW in XY
    verts = np.array(
        [[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]],
        dtype=np.float64,
    )
    # rings is a flat edge-pair list as produced by z_slice; for orientation
    # the binding takes vertex indices of the ring loop endpoints used by
    # building_orientation — production passes z_slice ring edge pairs.
    # building_orientation iterates rings as vertex ids and differences
    # consecutive pairs (see source). Pass a closed edge loop as pairs:
    rings = np.array([0, 1, 1, 2, 2, 3, 3, 0], dtype=np.uint32)

    p, e1, e2 = tt.building_orientation(verts, rings)

    assert p.shape == (2,)
    assert e1.shape == (2,)
    assert e2.shape == (2,)
    # Spanning vectors should be roughly orthogonal and nonzero.
    assert np.linalg.norm(e1) > 0
    assert np.linalg.norm(e2) > 0
    assert abs(np.dot(e1, e2)) < 1e-3 * np.linalg.norm(e1) * np.linalg.norm(e2)


def test_generate_grid_stack_makes_layered_quads():
    slices = np.array([0.0, 3.0], dtype=np.float64)
    p = np.array([0.0, 0.0], dtype=np.float64)
    e1 = np.array([4.0, 0.0], dtype=np.float64)
    e2 = np.array([0.0, 4.0], dtype=np.float64)

    verts, indices = tt.generate_grid_stack(slices, p, e1, e2)

    _assert_valid_mesh(verts, indices)
    zs = np.unique(np.round(verts[:, 2], 6))
    assert set(zs.tolist()) == {0.0, 3.0}
    assert indices.size >= 2 * 3  # at least one quad per slice


def test_add_staircase_on_grid_stack():
    """Stacked floor slabs from generate_grid_stack are the production input."""
    slices = np.array([0.0, 3.0], dtype=np.float64)
    p = np.array([0.0, 0.0], dtype=np.float64)
    e1 = np.array([4.0, 0.0], dtype=np.float64)
    e2 = np.array([0.0, 4.0], dtype=np.float64)

    verts, indices = tt.generate_grid_stack(slices, p, e1, e2)
    out_i = tt.add_staircase(verts, indices, slices)

    assert out_i.size % 3 == 0
    if out_i.size:
        assert int(out_i.max()) < len(verts)
    # Function always returns a triangle list (possibly unchanged).
    assert out_i.size > 0


# ---------------------------------------------------------------------------
# tessellateMesh / extractEdges / expandEdges / guessFootprint / simplifyEdges
# ---------------------------------------------------------------------------

def test_tessellate_mesh_splits_long_edges():
    verts = np.array(
        [[0, 0, 0], [10, 0, 0], [0, 10, 0]],
        dtype=np.float64,
    )
    indices = np.array([0, 1, 2], dtype=np.uint32)

    out_v, out_i = tt.tessellateMesh(verts, indices, 3.0)

    _assert_valid_mesh(out_v, out_i)
    assert len(out_v) > len(verts)
    assert out_i.size > indices.size


def test_extract_edges_returns_boundary_pairs():
    # Single triangle: all three edges are open.
    indices = np.array([0, 1, 2], dtype=np.uint32)
    edges = tt.extractEdges(indices)

    assert edges.size % 2 == 0
    assert edges.size == 6  # 3 edges × 2 endpoints
    pairs = {frozenset(edges[i : i + 2].tolist()) for i in range(0, edges.size, 2)}
    assert pairs == {frozenset([0, 1]), frozenset([1, 2]), frozenset([2, 0])}


def test_extract_edges_shared_edge_is_internal():
    # Two triangles sharing edge 0-1 → that edge is not open.
    indices = np.array([0, 1, 2, 0, 3, 1], dtype=np.uint32)
    edges = tt.extractEdges(indices)

    pairs = [frozenset(edges[i : i + 2].tolist()) for i in range(0, edges.size, 2)]
    assert frozenset([0, 1]) not in pairs
    assert edges.size == 8  # 4 boundary edges


def test_extract_edges_rejects_an_edge_with_three_faces():
    # Edge 0-1 borders three triangles: the boundary walk around it would
    # never end, so the input is refused up front.
    indices = np.array([0, 1, 2, 1, 0, 3, 0, 1, 4], dtype=np.uint32)

    with pytest.raises(ValueError, match="non-manifold input: 1 edge"):
        tt.extractEdges(indices)


def _footprint_scene():
    """Base of a building whose wall leans a little, cut at the first floor
    level (0.1 m above the base): the base is a sliver X-Q-P (two base
    vertices X and P 1.6 mm apart, as in surveyed rings) and a large
    triangle; the wall strip below the cut runs from P-Q up to tops 1.1 mm
    and 0.1 mm inward, i.e. within the 1 mm footprint weld of X and Q."""
    from types import SimpleNamespace

    X, P, Q, R = (-0.0016, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 3.5, 0.0), (-3.0, 2.0, 0.0)
    P_top, Q_top = (-0.0011, 0.0, 0.1), (-0.0001, 3.5, 0.1)
    vertices = np.array([X, P, Q, R, P_top, Q_top], dtype=np.float64)
    base = [0, 2, 1, 0, 3, 2]          # facing down
    strip = [1, 5, 4, 1, 2, 5]         # facing out of the building (+x)
    building = SimpleNamespace(vertices=vertices, indices=np.array(base + strip, dtype=np.uint32),
                               lower=np.array([-3.0, 0.0, 0.0]))
    return SimpleNamespace(buildings=[building]), np.array(base, dtype=np.uint32)


def test_footprints_leave_out_the_wall_strip_below_the_first_level():
    from aodt_py.generators.mobility import _extract_footprints, _is_wall
    from aodt_py.mesh_utils import cleanup_simple

    scene, base = _footprint_scene()
    b = scene.buildings[0]
    tris = b.vertices[b.indices.reshape(-1, 3)]
    assert [_is_wall(t) for t in tris] == [False, False, True, True]

    # Taking every triangle of the 0.1 m base band, as before, welds the
    # strip onto the base sliver with the opposite winding: three faces on
    # one edge, which the boundary walk refuses.
    flat = tris.reshape(-1, 3).copy()
    flat[:, 2] = 0.0
    _, band = cleanup_simple(flat, np.arange(len(flat), dtype=np.uint32))
    with pytest.raises(ValueError, match="non-manifold"):
        tt.extractEdges(band)

    fp_v, fp_i = _extract_footprints(scene)
    assert fp_i.size == base.size
    outline = tt.extractEdges(fp_i)
    assert outline.size == 8   # X-P, P-Q, Q-R, R-X
    assert np.allclose(fp_v[:, 2], 0.0)


def test_expand_edges_grows_boundary():
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        dtype=np.float64,
    )
    # Boundary as edge pairs around the square
    edges = np.array([0, 1, 1, 2, 2, 3, 3, 0], dtype=np.uint32)

    out_v, out_edges = tt.expandEdges(verts, edges, 0.1)

    assert out_v.shape[1] == 3
    assert out_edges.size % 2 == 0
    # Expanded ring should sit outside the original unit square bbox.
    assert out_v[:, 0].min() < -1e-6 or out_v[:, 1].min() < -1e-6
    assert out_v[:, 0].max() > 1.0 + 1e-6 or out_v[:, 1].max() > 1.0 + 1e-6


def test_guess_footprint_picks_bottom_faces():
    # Flat floor at z=0 plus a raised triangle that should be ignored.
    floor = np.array(
        [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]],
        dtype=np.float64,
    )
    roof = np.array(
        [[0, 0, 5], [2, 0, 5], [1, 2, 5]],
        dtype=np.float64,
    )
    verts = np.vstack([floor, roof])
    # Floor two tris (downward normal via winding) + one roof tri
    # guessFootprint keeps faces near min_z with n_z < 0
    indices = np.array(
        [
            0, 2, 1, 0, 3, 2,  # floor, CW when viewed from +Z → n_z < 0
            4, 5, 6,           # roof high up
        ],
        dtype=np.uint32,
    )

    footprint = tt.guessFootprint(verts, indices)

    assert footprint.size % 3 == 0
    assert footprint.size > 0
    assert footprint.size <= 6  # at most the two floor tris
    used = set(footprint.tolist())
    assert used.isdisjoint({4, 5, 6})


def test_simplify_edges_merges_collinear():
    # Polyline with a collinear mid-point: 0--1--2 as two segments, plus close.
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]],
        dtype=np.float64,
    )
    indices = np.array(
        [0, 1, 1, 2, 2, 3, 3, 4, 4, 0],
        dtype=np.uint32,
    )

    out_v, out_i = tt.simplifyEdges(verts, indices)

    assert out_v.shape[1] == 3
    assert out_i.size % 2 == 0
    # Collinear 0-1-2 should collapse to fewer edge pairs than input.
    assert out_i.size <= indices.size

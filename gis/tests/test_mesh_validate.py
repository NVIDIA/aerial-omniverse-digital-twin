# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the geometric export-contract check (mesh_validate)."""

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

pytest.importorskip("triangulation_tools")

from aodt_py.mesh_coplanar import slice_coplanar_faces
from aodt_py.mesh_validate import (
    index_components,
    repair_shell,
    shell_defects,
    split_components,
    weld_vertices,
)


_CORNERS = np.array(
    [
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ],
    dtype=np.float64,
)
_FACES = [
    [0, 3, 2, 1],  # bottom (-z)
    [4, 5, 6, 7],  # top (+z)
    [0, 1, 5, 4],  # front (-y)
    [2, 3, 7, 6],  # back (+y)
    [0, 4, 7, 3],  # left (-x)
    [1, 2, 6, 5],  # right (+x)
]


def _box_mesh():
    vertices = _CORNERS * [20.0, 10.0, 9.0]
    faces = np.asarray([[q[0], q[1], q[2]] for q in _FACES] +
                       [[q[0], q[2], q[3]] for q in _FACES], dtype=np.int64)
    return vertices.copy(), faces


def _extrude(ring_xy, base, top):
    """Hand-rolled prism from an (N,2) footprint ring (allows repeated nodes)."""
    ring = np.asarray(ring_xy, dtype=np.float64)
    n = len(ring)
    verts = np.vstack([
        np.column_stack([ring, np.full(n, base)]),
        np.column_stack([ring, np.full(n, top)]),
    ])
    tris = []
    for k in range(1, n - 1):  # bottom cap fan (-z)
        tris.append([0, k + 1, k])
    for k in range(1, n - 1):  # top cap fan (+z)
        tris.append([n, n + k, n + k + 1])
    for k in range(n):  # walls
        a, b = k, (k + 1) % n
        tris.append([a, b, n + b])
        tris.append([a, n + b, n + a])
    return verts, np.asarray(tris, dtype=np.int64)


def _concat(meshes):
    verts, faces, off = [], [], 0
    for v, f in meshes:
        verts.append(v)
        faces.append(f + off)
        off += len(v)
    return np.vstack(verts), np.vstack(faces)


def test_clean_box_ok():
    v, f = _box_mesh()
    d = shell_defects(v, f)
    assert d['ok'], d
    assert d['components'] == 1
    assert d['junctions'] == 0


def test_sliced_box_junctions_zero_normal_change():
    v, f = _box_mesh()
    sv, si, _ = slice_coplanar_faces(v, f.ravel(), np.asarray([1.5]))
    d = shell_defects(sv, si)
    assert d['ok'], d
    assert d['junctions'] == 4  # one per vertical corner
    assert d['bad_junctions'] == 0
    assert d['max_junction_deg'] == pytest.approx(0.0, abs=1e-9)


def test_perturbed_slice_vertex_flags_bad_junction():
    v, f = _box_mesh()
    sv, si, _ = slice_coplanar_faces(v, f.ravel(), np.asarray([1.5]))
    # A slice vertex on the front wall (y == 0); push it 5 mm outward (-y).
    cand = np.flatnonzero((np.abs(sv[:, 2] - 1.5) < 1e-9) & (np.abs(sv[:, 1]) < 1e-9))
    assert len(cand)
    sv[cand[0], 1] -= 5e-2
    d = shell_defects(sv, si)
    assert d['bad_junctions'] > 0, d
    assert not d['ok']


def test_rotated_stacked_box_legit_junction():
    # Lower box [0,10]^2 x [0,5]; upper box rotated 90 deg about the shared
    # corner (0,0) so it spans x[-10,0], y[-10,0], z[5,10]. They meet only at
    # the corner vertex (0,0,5): a colinear vertical junction whose face
    # normals change 90 deg -- a legitimate edge change, not drift.
    va, fa = _box_mesh()
    va = va * [0.5, 1.0, 5.0 / 9.0]
    vb, fb = _box_mesh()
    vb = vb * [0.5, 1.0, 5.0 / 9.0] + [-10.0, -10.0, 5.0]
    v, f = _concat([(va, fa), (vb, fb)])
    d = shell_defects(v, f)
    assert d['ok'], d
    assert d['bad_junctions'] == 0, d
    assert d['legit_junction_changes'] >= 1, d
    assert d['max_junction_deg'] == pytest.approx(90.0, abs=1e-6)
    assert d['max_drift_deg'] == pytest.approx(0.0, abs=1e-9)


def test_shared_vertical_edge_overfull():
    va, fa = _box_mesh()
    vb, fb = _box_mesh()
    vb = vb + [20.0, 10.0, 0.0]
    v, f = _concat([(va, fa), (vb, fb)])
    d = shell_defects(v, f)
    assert d['overfull_edges'] == 1, d
    assert d['components'] == 1  # connected through the shared edge
    parts = split_components(v, f)
    assert len(parts) == 1


def test_split_components_apart_boxes():
    va, fa = _box_mesh()
    vb, fb = _box_mesh()
    vb = vb + [21.0, 0.0, 0.0]
    v, f = _concat([(va, fa), (vb, fb)])
    parts = split_components(v, f)
    assert len(parts) == 2
    for pv, pf in parts:
        assert shell_defects(pv, pf)['ok']


def test_near_duplicate_vertex_pair():
    v, f = _box_mesh()
    dup = np.vstack([v, v[0] + [0.002, 0.0, 0.0]])
    f = f.copy()
    # Re-point the first triangle that uses vertex 0 to the duplicate.
    t = int(np.flatnonzero(f == 0)[0] // 3)
    f[t][int(np.flatnonzero(f[t] == 0)[0])] = len(v)
    d = shell_defects(dup, f)
    assert d['near_duplicate_vertex_pairs'] == 1, d
    assert d['open_edges'] > 0, d
    assert not d['ok']


def test_zero_width_wall_zero_area_tris():
    ring = [[0, 0], [10, 0], [10, 0], [10, 10], [0, 10]]  # repeated consecutive node
    v, f = _extrude(ring, 0.0, 5.0)
    d = shell_defects(v, f)
    assert d['zero_area_tris'] >= 1, d
    assert not d['ok']


def test_duplicate_face():
    v, f = _box_mesh()
    f = np.vstack([f, f[0]])
    d = shell_defects(v, f)
    assert d['duplicate_faces'] == 1, d
    assert not d['ok']


def test_backwards_triangle_winding_conflicts():
    v, f = _box_mesh()
    f = f.copy()
    f[0] = f[0][::-1]
    d = shell_defects(v, f)
    assert d['winding_conflicts'] == 3, d
    assert not d['ok']


def test_weld_straddles_grid_boundary():
    # 9e-5 apart across a 1e-4 rounding boundary: grid rounding would put them
    # in different cells; KD-tree pairs still weld them.
    v = np.array([[0.99995, 0.0, 0.0], [1.00004, 0.0, 0.0]])
    f = np.zeros((0, 3), dtype=np.int64)
    wv, wf = weld_vertices(v, f, 1e-4)
    assert len(wv) == 1


def _signed_volume(vertices, indices):
    f = np.asarray(indices).reshape(-1, 3)
    p = np.asarray(vertices, dtype=np.float64)[f]
    return float(
        np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0
    )


def test_repair_t_junction():
    v, f = _box_mesh()
    f = f.copy()
    m = len(v)
    v2 = np.vstack([v, [0.5 * (v[1] + v[5])]])
    # Rebuild the right face (quad 1,2,6,5) as a fan from the midpoint of
    # edge (1,5); the front face still uses the whole edge -> T-junction.
    keep = [t for t, tri in enumerate(f)
            if set(map(int, tri)) not in ({1, 2, 6}, {1, 5, 6})]
    f2 = np.vstack([f[keep], [[1, 2, m], [2, 6, m], [6, 5, m]]])
    assert shell_defects(v2, f2)['open_edges'] > 0
    vr, fr, rep = repair_shell(v2, f2)
    assert rep['tjunction_splits'] >= 1
    d = shell_defects(vr, fr)
    assert d['ok'], d
    assert d['components'] == 1


def test_repair_unpinch_shared_edge():
    va, fa = _box_mesh()
    vb, fb = _box_mesh()
    vb = vb + [20.0, 10.0, 0.0]
    v, f = _concat([(va, fa), (vb, fb)])
    assert shell_defects(v, f)['overfull_edges'] == 1
    vr, fr, rep = repair_shell(v, f)
    assert rep['pinched_edges'] >= 1
    # The un-pinched copies are coincident: a welded split would merge them
    # back, so components are counted on the raw index topology.
    parts = index_components(vr, fr)
    assert len(parts) == 2
    for pv, pf in parts:
        d = shell_defects(pv, pf)
        assert d['ok'] and d['components'] == 1
        assert _signed_volume(pv, pf) > 0


def test_repair_pinch_column_different_heights():
    # The shorter box's top column vertex lies on the interior of the
    # taller box's corner edge (colinear overlap, no shared endpoints).
    va, fa = _box_mesh()
    vb, fb = _box_mesh()
    vb = vb * [1.0, 1.0, 6.0 / 9.0] + [20.0, 10.0, 0.0]
    v, f = _concat([(va, fa), (vb, fb)])
    vr, fr, rep = repair_shell(v, f)
    assert rep['tjunction_splits'] >= 1
    assert rep['pinched_edges'] >= 1
    parts = index_components(vr, fr)
    assert len(parts) == 2
    for pv, pf in parts:
        d = shell_defects(pv, pf)
        assert d['ok'], d
        sv, si, _ = slice_coplanar_faces(pv, pf.ravel(), np.asarray([3.1]))
        assert shell_defects(sv, si)['overfull_edges'] == 0


def test_repair_coincident_faces_majority_winding():
    # Three coincident triangles, two wound one way and one the other: the
    # odd-one-out cancels against one of the majority and exactly one
    # majority-wound face survives.
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    f = np.array([[0, 1, 2], [0, 1, 2], [0, 2, 1]])
    vr, fr, rep = repair_shell(v, f)
    assert len(fr) == 1
    assert rep['faces_cancelled'] == 2
    assert sorted(fr[0]) == [0, 1, 2]
    # Surviving face has the majority winding (positive z normal).
    n = np.cross(vr[fr[0, 1]] - vr[fr[0, 0]], vr[fr[0, 2]] - vr[fr[0, 0]])
    assert n[2] > 0


def test_repair_unpinch_pairing_outward_normals():
    # Boxes sharing an edge from adjacent quadrants: the wrong cyclic
    # pairing would bind faces from different boxes into inverted wedges.
    va, fa = _box_mesh()
    vb, fb = _box_mesh()
    vb = vb + [20.0, -10.0, 0.0]
    v, f = _concat([(va, fa), (vb, fb)])
    vr, fr, rep = repair_shell(v, f)
    assert rep['pinched_edges'] >= 1
    parts = index_components(vr, fr)
    assert len(parts) == 2
    for pv, pf in parts:
        assert shell_defects(pv, pf)['ok']
        assert _signed_volume(pv, pf) > 0


def test_repair_colinear_sliver_is_absorbed():
    """A wall split by a needle triangle (apex on its own base, 1 mm off):
    the needle is dropped and the neighbour across the base is split at
    the apex, giving a closed shell with no zero-area faces."""
    v, f = _box_mesh()
    m = len(v)
    apex = 0.5 * (v[1] + v[5]) + [1e-3, 0.0, 0.0]   # on edge (1,5), 1 mm out
    v2 = np.vstack([v, [apex]])
    keep = [t for t, tri in enumerate(f)
            if set(map(int, tri)) not in ({1, 2, 6}, {1, 5, 6})]
    # Right face rebuilt as fan from the apex plus the needle (1, apex, 5).
    f2 = np.vstack([f[keep], [[1, 2, m], [2, 6, m], [6, 5, m], [1, m, 5]]])
    d0 = shell_defects(v2, f2, weld_tol_m=5e-3)
    assert d0['zero_area_tris'] == 1, d0
    vr, fr, rep = repair_shell(v2, f2, 5e-3)
    assert rep['dropped_zero_area'] == 1
    d = shell_defects(vr, fr)
    assert d['ok'], d
    assert abs(_signed_volume(vr, fr) - _signed_volume(v, f)) < 1e-2 * _signed_volume(v, f)


def test_repair_collapses_pinhole_rim():
    """Three vertices ~7 mm apart around a pin-hole: no single weld merges
    them, the short open edges are collapsed instead."""
    v, f = _box_mesh()
    m = len(v)
    c = v[5].copy()
    extra = np.array([c + [0.0, 0.007, 0.0], c + [0.0, 0.0, -0.007]])
    v2 = np.vstack([v, extra])
    # Corner 5 is shared by front (0,1,5,4), top (4,5,6,7), right (1,2,6,5):
    # give the top face its own copy and the right face another -> rim of
    # sub-cm open edges around the corner.
    f2 = f.copy()
    for t, tri in enumerate(f2):
        s = set(map(int, tri))
        if 5 in s and s <= {4, 5, 6, 7}:
            f2[t][tri == 5] = m
        elif 5 in s and s <= {1, 2, 6, 5}:
            f2[t][tri == 5] = m + 1
    assert shell_defects(v2, f2, weld_tol_m=5e-3)['open_edges'] > 0
    vr, fr, rep = repair_shell(v2, f2, 5e-3)
    assert rep['rim_vertices_merged'] >= 2, rep
    d = shell_defects(vr, fr)
    assert d['ok'], d


def test_repair_rim_merge_moves_no_vertex_more_than_two_weld_tolerances():
    """A rim cluster whose far vertex would move 12 mm to the cluster mean stays open.

    The three rim vertices around the corner are 6 and 18 mm from it (no
    weld at 5 mm joins them, and the cluster spans 19 mm, inside the 20 mm
    search), but collapsing them to their mean would move the far one by
    12 mm, more than twice the weld tolerance: the repair leaves them where
    they are.
    """
    v, f = _box_mesh()
    m = len(v)
    c = v[5].copy()
    extra = np.array([c + [0.0, 0.006, 0.0], c + [0.0, 0.0, -0.018]])
    v2 = np.vstack([v, extra])
    f2 = f.copy()
    for t, tri in enumerate(f2):
        s = set(map(int, tri))
        if 5 in s and s <= {4, 5, 6, 7}:
            f2[t][tri == 5] = m
        elif 5 in s and s <= {1, 2, 6, 5}:
            f2[t][tri == 5] = m + 1
    vr, fr, rep = repair_shell(v2, f2, 5e-3)
    assert rep['rim_vertices_merged'] == 0, rep
    gap = np.min(np.linalg.norm(v2[:, None, :] - vr[None, :, :], axis=2), axis=1)
    assert gap.max() <= 2 * 5e-3, gap.max()


def test_repair_dissolves_doubled_surface():
    """The top face present twice with different diagonals: no identical
    triple, but overlapping coplanar faces -> unioned and triangulated once."""
    v, f = _box_mesh()
    dup = np.asarray([[4, 5, 7], [5, 6, 7]], dtype=np.int64)  # other diagonal
    f2 = np.vstack([f, dup])
    d0 = shell_defects(v, f2)
    assert d0['overfull_edges'] > 0 and d0['duplicate_faces'] == 0, d0
    vr, fr, rep = repair_shell(v, f2, 5e-3)
    assert rep['overlap_clusters_dissolved'] == 1, rep
    d = shell_defects(vr, fr)
    assert d['ok'], d
    assert abs(_signed_volume(vr, fr) - _signed_volume(v, f)) < 1e-9 * _signed_volume(v, f)


def _midpoint_ball_hits(Pw, F, tol_m):
    """The T-junction search as it was first written (a ball of half the edge
    length around each edge midpoint), kept as the reference for the hits
    and their order."""
    from scipy.spatial import cKDTree

    Fa = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    edges = np.concatenate([Fa[:, [0, 1]], Fa[:, [1, 2]], Fa[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    pa, pb = Pw[edges[:, 0]], Pw[edges[:, 1]]
    ab = pb - pa
    l2 = np.einsum("ij,ij->i", ab, ab)
    nonzero = l2 > 0.0
    edges, pa, ab, l2 = edges[nonzero], pa[nonzero], ab[nonzero], l2[nonzero]
    length = np.sqrt(l2)
    tol_t = tol_m / length
    mids = pa + 0.5 * ab
    tree = cKDTree(Pw)
    bucket = np.floor(np.log2(np.maximum(length, 1e-6))).astype(np.int64)
    eidx_parts, vs_parts = [], []
    for bk in np.unique(bucket):
        sel = np.flatnonzero(bucket == bk)
        r = 0.5 * float(length[sel].max()) + tol_m
        m = cKDTree(mids[sel]).sparse_distance_matrix(tree, r, output_type='coo_matrix')
        if m.nnz:
            eidx_parts.append(sel[m.row])
            vs_parts.append(m.col.astype(np.int64))
    by_edge = {}
    if not eidx_parts:
        return by_edge
    eidx, vs = np.concatenate(eidx_parts), np.concatenate(vs_parts)
    keep = (vs != edges[eidx, 0]) & (vs != edges[eidx, 1])
    eidx, vs = eidx[keep], vs[keep]
    t = np.einsum("ij,ij->i", Pw[vs] - pa[eidx], ab[eidx]) / l2[eidx]
    interior = (t > tol_t[eidx]) & (t < 1.0 - tol_t[eidx])
    eidx, vs, t = eidx[interior], vs[interior], t[interior]
    dist = np.linalg.norm(Pw[vs] - (pa[eidx] + t[:, None] * ab[eidx]), axis=1)
    hit = dist < tol_m
    for k, v, ti in zip(eidx[hit], vs[hit], t[hit]):
        by_edge.setdefault((int(edges[k, 0]), int(edges[k, 1])), []).append((float(ti), int(v)))
    return by_edge


def _grid_with_t_junctions(n=12, seed=3):
    """A planar grid of right triangles plus vertices dropped onto, near and
    beside its edges (within and outside a 5 mm tolerance), long diagonals
    across the whole grid included."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 30.0, n)
    X, Y = np.meshgrid(xs, xs)
    V = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n * n)])
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j
            faces += [(a, b, c), (a, c, d)]
    faces.append((0, (n - 1) * n + n - 1, n - 1))   # a 42 m diagonal over the grid
    F = np.asarray(faces, dtype=np.int64)
    extra = []
    for k in rng.choice(len(F), 60, replace=False):
        p, q = V[F[k, 0]], V[F[k, 1]]
        t = rng.uniform(0.05, 0.95)
        off = rng.choice([0.0, 0.002, 0.004, 0.006, 0.02])
        extra.append(p + t * (q - p) + np.array([0.0, 0.0, off]))
    return np.vstack([V, np.asarray(extra)]), F


def test_t_junction_hits_match_the_midpoint_ball_search():
    from aodt_py.mesh_validate import _t_junction_hits

    for seed in range(4):
        V, F = _grid_with_t_junctions(seed=seed)
        for tol in (1e-4, 5e-3):
            expected = _midpoint_ball_hits(V, F, tol)
            got = _t_junction_hits(V, F, tol)
            assert list(got.items()) == list(expected.items())
            assert any(len(v) for v in got.values()) or tol < 1e-3


def test_midpoint_query_order_matches_sparse_distance_matrix():
    from scipy.spatial import cKDTree

    from aodt_py.mesh_validate import _midpoint_query_order

    rng = np.random.default_rng(7)
    P = rng.uniform(0.0, 20.0, (3000, 3))
    pa = rng.uniform(0.0, 20.0, (300, 3))
    ab = rng.normal(0.0, 3.0, (300, 3))
    length = np.linalg.norm(ab, axis=1)
    bucket = np.floor(np.log2(np.maximum(length, 1e-6))).astype(np.int64)
    rows, cols = [], []
    for bk in np.unique(bucket):
        sel = np.flatnonzero(bucket == bk)
        m = cKDTree(pa[sel] + 0.5 * ab[sel]).sparse_distance_matrix(
            cKDTree(P), 3.0, output_type='coo_matrix')
        rows.append(sel[m.row])
        cols.append(m.col.astype(np.int64))
    eidx, vs = np.concatenate(rows), np.concatenate(cols)
    assert len(eidx) > 5000
    shuffled = rng.permutation(len(eidx))
    order = _midpoint_query_order(P, pa, ab, length, eidx[shuffled], vs[shuffled])
    assert np.array_equal(shuffled[order], np.arange(len(eidx)))


def test_edge_tube_pairs_find_every_vertex_near_a_segment():
    from aodt_py.mesh_validate import _edge_tube_pairs

    rng = np.random.default_rng(11)
    P = rng.uniform(0.0, 10.0, (3000, 3))
    pa = rng.uniform(0.0, 10.0, (200, 3))
    ab = rng.normal(0.0, 2.0, (200, 3)) * rng.choice([0.01, 1.0, 5.0], (200, 1))
    length = np.linalg.norm(ab, axis=1)
    tol = 0.3
    t = np.clip(np.einsum('kij,ij->ki', P[:, None, :] - pa[None], ab) / length ** 2, 0.0, 1.0)
    d = np.linalg.norm(P[:, None, :] - (pa[None] + t[:, :, None] * ab[None]), axis=2)
    expected = {(int(e), int(v)) for v, e in zip(*np.nonzero(d < tol))}
    eidx, vs = _edge_tube_pairs(P, pa, ab, length, tol)
    assert len(expected) > 100
    assert expected <= set(zip(eidx.tolist(), vs.tolist()))

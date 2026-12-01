# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geometric export-contract check for exterior building shells.

The EM solver needs shells that are manifold *geometrically*, not just by
index: coincident vertices welded, no open or overfull edges, no duplicate
or zero-area triangles, no near-duplicate seam vertices, and no sharp-edge
junctions whose face normals change mid-edge.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

WELD_TOL_M = 1e-4        # ~EM float32 resolution at km scale
NEAR_TOL_M = 5e-3
# Drift allowed along one edge chain. Triangulation of an exact plane gives
# ~1e-5 deg; float32 storage in cm gives ~0.01 deg on a 10 cm strip; surveyed
# (GML) quads are non-planar at the mm level and give ~0.01-0.02 deg. The observed
# defect was 1-16 deg.
JUNCTION_DEG = 0.05
# Planes are merged for re-triangulation within ~1.8 deg (mesh_coplanar._COS_TOL),
# so a normal change above that along a colinear edge is a distinct facet,
# not triangulation drift.
CREASE_DEG = 2.0
COLINEAR_DEG = 0.01


class _UnionFind:
    def __init__(self, n: int):
        self._p = list(range(n))

    def find(self, x: int) -> int:
        p = self._p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._p[ra] = rb


def _pair_clusters(n, pairs):
    """Connected components of the points ``0..n-1`` joined by *pairs*.

    Returns ``(labels, multi)``: clusters are numbered by their smallest
    member, and *multi* lists the members (ascending) of every cluster with
    two or more points, in label order.
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if not len(pairs):
        return np.arange(n, dtype=np.int64), []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, raw = connected_components(graph, directed=False)
    first = np.full(int(raw.max()) + 1, n, dtype=np.int64)
    np.minimum.at(first, raw, np.arange(n, dtype=np.int64))
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first), dtype=np.int64)
    labels = rank[raw]
    sizes = np.bincount(labels)
    order = np.argsort(labels, kind="stable")
    starts = np.cumsum(sizes) - sizes
    multi = [order[starts[c]:starts[c] + sizes[c]] for c in np.flatnonzero(sizes > 1)]
    return labels, multi


def weld_vertices(vertices, indices, tol_m):
    """Return (welded_vertices, remapped_faces(N,3) int64).

    Vertices closer than *tol_m* are merged as connected components over
    cKDTree pairs (NOT grid rounding, so pairs straddling a grid cell
    boundary are still welded); each cluster is replaced by the mean of its
    members and clusters are numbered by their smallest member.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    n = len(V)
    if n == 0:
        return V.copy(), F

    labels, multi = _pair_clusters(n, cKDTree(V).query_pairs(tol_m, output_type='ndarray'))
    welded = np.empty((int(labels.max()) + 1, 3), dtype=np.float64)
    welded[labels] = V
    for members in multi:
        welded[labels[members[0]]] = V[members].mean(axis=0)
    return welded, labels[F]


def _edge_tables(Fw):
    """Undirected/directed edge -> face lists over a welded face array."""
    E = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    f = np.tile(np.arange(len(Fw)), 3)
    return (_group_edge_faces(np.sort(E, axis=1), f),
            _group_edge_faces(E, f))


def _edge_summary(Fw):
    """Vectorised undirected-edge table: ``(edges, counts, faces_of_two_face_edges, edges_two, n_winding_conflicts)``.

    *edges* are the unique undirected edges with their face *counts*;
    *edges_two*/*faces_two* list the edges shared by exactly two faces and
    those faces. Winding conflicts are directed edges used more than once.
    """
    Fw = np.asarray(Fw, dtype=np.int64).reshape(-1, 3)
    D = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    f = np.tile(np.arange(len(Fw)), 3)
    E = np.sort(D, axis=1)
    order = np.lexsort((E[:, 1], E[:, 0]))
    E, f = E[order], f[order]
    if not len(E):
        z = np.zeros((0, 2), dtype=np.int64)
        return z, np.zeros(0, dtype=np.int64), z, z, 0
    new = np.r_[True, np.any(E[1:] != E[:-1], axis=1)]
    starts = np.flatnonzero(new)
    counts = np.diff(np.r_[starts, len(E)])
    edges = E[starts]
    two = counts == 2
    faces_two = np.column_stack([f[starts[two]], f[starts[two] + 1]])
    n = int(Fw.max()) + 1
    _, dcounts = np.unique(D[:, 0] * n + D[:, 1], return_counts=True)
    return edges, counts, faces_two, edges[two], int((dcounts > 1).sum())


def _group_edge_faces(keys, f):
    uk, inv, counts = np.unique(keys, axis=0, return_inverse=True,
                              return_counts=True)
    fs = f[np.argsort(inv.reshape(-1), kind="stable")]
    bounds = np.cumsum(counts)
    chunks = np.split(fs, bounds[:-1])
    return {(int(e[0]), int(e[1])): c.tolist() for e, c in zip(uk, chunks)}


def _component_labels(Fw, undirected=None):
    """Edge-connected component label per face."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(Fw)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    E = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), axis=1)
    f = np.tile(np.arange(n), 3)
    order = np.lexsort((E[:, 1], E[:, 0]))
    E, f = E[order], f[order]
    same = np.all(E[1:] == E[:-1], axis=1)   # consecutive rows share an edge
    rows, cols = f[:-1][same], f[1:][same]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels.astype(np.int64)


def _sliver_mask(P, F, tol_m):
    """Triangles whose height (2*area / longest edge) is below *tol_m*.

    Covers exact zero-area faces and near-colinear slivers whose apex sits
    within the weld tolerance of the opposite edge -- the EM sees both as
    a degenerate face, and the T-junction split cannot repair the latter.
    """
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    longest = np.max(np.stack([np.linalg.norm(b - a, axis=1),
                               np.linalg.norm(c - b, axis=1),
                               np.linalg.norm(a - c, axis=1)]), axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        height = np.where(longest > 0, area2 / np.where(longest > 0, longest, 1), 0.0)
    return height < tol_m


def _angle_deg(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def _junction_normal_changes(P, F, n, area, e2t, crease_deg=CREASE_DEG, colinear_deg=COLINEAR_DEG):
    """Max face-normal change (deg) at each vertex where two colinear sharp edges meet.

    A diffraction edge is expressed as a chain of segments; at each interior
    vertex of the chain the two hinged faces of one segment are matched to the
    two of the next and the larger normal difference is reported. Zero means
    the EM solver sees one straight edge with constant wedge geometry.
    """
    if isinstance(e2t, dict):
        two = [(e, ts) for e, ts in e2t.items() if len(ts) == 2]
        if not two:
            return []
        edges = np.asarray([e for e, _ in two], dtype=np.int64)
        faces = np.asarray([ts for _, ts in two], dtype=np.int64)
    else:
        edges, faces = e2t  # (edges_two, faces_two) arrays from _edge_summary
        if not len(edges):
            return []
    ok = (area[faces[:, 0]] > 0) & (area[faces[:, 1]] > 0)
    ok &= _angle_deg(n[faces[:, 0]], n[faces[:, 1]]) > crease_deg
    edges, faces = edges[ok], faces[ok]
    if not len(edges):
        return []
    # Incidence (vertex, edge) for both endpoints, grouped by vertex.
    vert = np.concatenate([edges[:, 0], edges[:, 1]])
    other = np.concatenate([edges[:, 1], edges[:, 0]])
    eid = np.tile(np.arange(len(edges)), 2)
    order = np.argsort(vert, kind="stable")
    vert, other, eid = vert[order], other[order], eid[order]
    _, starts, counts = np.unique(vert, return_index=True, return_counts=True)
    st, c = starts[counts > 1], counts[counts > 1]
    if not len(st):
        return []
    # Every pair (i < j) of the incidences at one vertex, vertex by vertex in
    # ascending order and, per vertex, in np.triu_indices order.
    row_st, row_c = np.repeat(st, c - 1), np.repeat(c, c - 1)
    row_i = np.arange(len(row_st)) - np.repeat(np.cumsum(c - 1) - (c - 1), c - 1)
    per_row = row_c - 1 - row_i
    first = np.repeat(row_st + row_i, per_row)
    second = (np.repeat(row_st + row_i + 1, per_row)
              + np.arange(int(per_row.sum())) - np.repeat(np.cumsum(per_row) - per_row, per_row))
    va = vert[np.repeat(row_st, per_row)]
    oa, ob = other[first], other[second]
    ea, eb = eid[first], eid[second]
    u, w = P[oa] - P[va], P[ob] - P[va]
    lu, lw = np.linalg.norm(u, axis=1), np.linalg.norm(w, axis=1)
    den = lu * lw
    cos_lim = -np.cos(np.radians(colinear_deg))
    with np.errstate(invalid='ignore', divide='ignore'):
        colinear = (den > 0) & (np.einsum('ij,ij->i', u, w) / np.where(den > 0, den, 1) <= cos_lim)
    if not colinear.any():
        return []
    u, lu, ea, eb = u[colinear], lu[colinear], ea[colinear], eb[colinear]
    ta, tb = faces[ea], faces[eb]
    straight = np.maximum(_angle_deg(n[ta[:, 0]], n[tb[:, 0]]), _angle_deg(n[ta[:, 1]], n[tb[:, 1]]))
    crossed = np.maximum(_angle_deg(n[ta[:, 0]], n[tb[:, 1]]), _angle_deg(n[ta[:, 1]], n[tb[:, 0]]))
    change = np.minimum(straight, crossed)
    vertical = np.abs(u[:, 2]) > 0.999 * lu
    return [(float(c), bool(v)) for c, v in zip(change, vertical)]


def shell_defects(vertices, indices, *, weld_tol_m=WELD_TOL_M, near_tol_m=NEAR_TOL_M,
                  junction_deg=JUNCTION_DEG) -> dict:
    """Geometric export-contract check for one exterior shell.

    Vertices are first welded within weld_tol_m. Returns counts:
      open_edges, overfull_edges, winding_conflicts, zero_area_tris,
      duplicate_faces, near_duplicate_vertex_pairs (weld_tol_m < d < near_tol_m,
      after weld), junctions (colinear sharp-edge junctions), bad_junctions
      (normal change > junction_deg), max_junction_deg (float),
      t_junctions (vertices on the interior of a non-incident edge —
      coincident geometry without shared topology, e.g. a pinch column),
      components (edge-connected components after weld), ok.
    """
    out, mesh = _contract_counts(vertices, indices, weld_tol_m, near_tol_m)
    if mesh is None:
        return out
    Pw, Fw, n, area, edges_two, faces_two = mesh

    junctions = _junction_normal_changes(Pw, Fw, n, area, (edges_two, faces_two))
    out['junctions'] = len(junctions)
    out['max_junction_deg'] = float(max((j for j, _ in junctions), default=0.0))
    # Only near-coplanar drift is a defect: a change >= CREASE_DEG is a
    # legitimate edge change (e.g. a setback where two distinct edges happen
    # to be colinear), not drift on one continuous edge.
    drift = [j for j, _ in junctions if j < CREASE_DEG]
    out['bad_junctions'] = int(sum(junction_deg < j for j in drift))
    out['legit_junction_changes'] = int(len(junctions) - len(drift))
    out['max_drift_deg'] = float(max(drift, default=0.0))

    out['components'] = int(len(np.unique(_component_labels(Fw))))

    out['ok'] = all(out[k] == 0 for k in (
        'open_edges', 'overfull_edges', 'winding_conflicts', 'zero_area_tris',
        'duplicate_faces', 'near_duplicate_vertex_pairs', 'bad_junctions',
        't_junctions'))
    return out


def _contract_counts(vertices, indices, weld_tol_m=WELD_TOL_M, near_tol_m=NEAR_TOL_M):
    """The counts of :func:`shell_defects` that need no sharp-edge analysis.

    Returns ``(out, mesh)``: *out* has every key of :func:`shell_defects`
    with open_edges, overfull_edges, winding_conflicts, zero_area_tris,
    duplicate_faces, near_duplicate_vertex_pairs and t_junctions filled
    in (the junction and component counts stay 0, ok stays False); *mesh*
    is ``(Pw, Fw, normals, areas, edges_two, faces_two)`` of the welded
    mesh, or None for an empty input.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    out = {
        'open_edges': 0, 'overfull_edges': 0, 'winding_conflicts': 0,
        'zero_area_tris': 0, 'duplicate_faces': 0,
        'near_duplicate_vertex_pairs': 0,
        'junctions': 0, 'bad_junctions': 0, 'legit_junction_changes': 0,
        'max_junction_deg': 0.0, 'max_drift_deg': 0.0,
        't_junctions': 0,
        'components': 0, 'ok': False,
    }
    if V.size == 0 or F.size == 0:
        return out, None

    Pw, Fw = weld_vertices(V, F, weld_tol_m)
    _edges, counts, faces_two, edges_two, winding = _edge_summary(Fw)

    out['open_edges'] = int((counts == 1).sum())
    out['overfull_edges'] = int((counts > 2).sum())
    out['winding_conflicts'] = winding

    cross = np.cross(Pw[Fw[:, 1]] - Pw[Fw[:, 0]], Pw[Fw[:, 2]] - Pw[Fw[:, 0]])
    area2 = np.linalg.norm(cross, axis=1)
    out['zero_area_tris'] = int(_sliver_mask(Pw, Fw, weld_tol_m).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        n = cross / np.where(area2 > 0, area2, 1)[:, None]
    area = area2 * 0.5

    _, dcount = np.unique(np.sort(Fw, axis=1), axis=0, return_counts=True)
    out['duplicate_faces'] = int((dcount - 1).sum())

    trees: dict = {}
    if len(Pw) > 1:
        pairs = _vertex_tree(Pw, trees).query_pairs(near_tol_m, output_type='ndarray')
        if len(pairs):
            d = np.linalg.norm(Pw[pairs[:, 0]] - Pw[pairs[:, 1]], axis=1)
            out['near_duplicate_vertex_pairs'] = int((d > weld_tol_m).sum())

    out['t_junctions'] = int(len(_t_junction_table(Pw, Fw, weld_tol_m, vertex_tree=trees)[5]))
    return out, (Pw, Fw, n, area, edges_two, faces_two)


def _edge_tube_pairs(P, pa, ab, length, tol_m, tree_p=None):
    """``(edge, vertex)`` index pairs with the vertex near the segment.

    Every pair whose vertex lies within *tol_m* of segment ``pa + t * ab``
    (t in [0, 1]) is returned, plus some farther ones, some more than once.
    Each edge is cut into pieces no longer than a step of about the median
    edge length; a point within *tol_m* of the segment lies within half a
    piece plus *tol_m* of the centre of the piece its projection falls on,
    so one fixed-radius kd-tree query over the piece centres finds it. The
    work follows the tube around each edge, not the ball of half its length
    around its midpoint, which on a long edge holds most of the mesh.
    *tree_p* is ``cKDTree(P)`` when the caller has it.
    """
    n_edges = len(length)
    step = max(float(np.median(length)), float(length.sum()) / (4 * n_edges), 4.0 * tol_m)
    pieces = np.maximum(np.ceil(length / step), 1).astype(np.int64)
    piece_edge = np.repeat(np.arange(n_edges), pieces)
    first = np.repeat(np.cumsum(pieces) - pieces, pieces)
    frac = (np.arange(len(piece_edge)) - first + 0.5) / pieces[piece_edge]
    centres = pa[piece_edge] + frac[:, None] * ab[piece_edge]
    radius = 0.5 * float((length / pieces).max()) + 2.0 * tol_m
    tree_p = cKDTree(P) if tree_p is None else tree_p
    near = cKDTree(centres).sparse_distance_matrix(tree_p, radius, output_type='coo_matrix')
    return piece_edge[near.row], near.col.astype(np.int64)


def _vertex_tree(Pw, cache):
    """``cKDTree(Pw)``, built once per *cache* dict (calls on the same vertices)."""
    if cache is None:
        return cKDTree(Pw)
    if 'tree' not in cache:
        cache['tree'] = cKDTree(Pw)
    return cache['tree']


def _t_junction_table(Pw, F, tol_m, skip_keys=None, vertex_tree=None):
    """Unique edges of *F* and their T-junction hits.

    Returns ``(edges, keys, pa, ab, length, eidx, vertex, t)``: the
    non-degenerate edges in ascending ``(a, b)`` order with their keys
    ``a * len(Pw) + b``, start point, direction and length, and one entry
    per hit (vertex on the interior of edge ``eidx`` at parameter *t*,
    within *tol_m* of it), in no defined order. Edges whose key is in the
    sorted array *skip_keys* are known to have no hit and are not searched.
    *vertex_tree* is a dict caching the kd-tree of *Pw* between calls.
    """
    Fa = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    E = np.sort(np.concatenate([Fa[:, [0, 1]], Fa[:, [1, 2]], Fa[:, [2, 0]]]), axis=1)
    n = len(Pw)
    keys = np.unique(E[:, 0] * n + E[:, 1])
    edges = np.stack([keys // n, keys % n], axis=1)
    pa, pb = Pw[edges[:, 0]], Pw[edges[:, 1]]
    ab = pb - pa
    l2 = np.einsum("ij,ij->i", ab, ab)
    nonzero = l2 > 0.0
    edges, keys, pa, ab, l2 = edges[nonzero], keys[nonzero], pa[nonzero], ab[nonzero], l2[nonzero]
    length = np.sqrt(l2)
    searched = np.arange(len(edges))
    if skip_keys is not None and len(skip_keys) and len(edges):
        at = np.minimum(np.searchsorted(skip_keys, keys), len(skip_keys) - 1)
        searched = np.flatnonzero(skip_keys[at] != keys)
    if not len(searched):
        none = np.zeros(0, dtype=np.int64)
        return edges, keys, pa, ab, length, none, none, np.zeros(0)
    tol_t = tol_m / length
    local, vs = _edge_tube_pairs(Pw, pa[searched], ab[searched], length[searched], tol_m,
                                 _vertex_tree(Pw, vertex_tree))
    eidx = searched[local]
    keep = (vs != edges[eidx, 0]) & (vs != edges[eidx, 1])
    eidx, vs = eidx[keep], vs[keep]
    t = np.einsum("ij,ij->i", Pw[vs] - pa[eidx], ab[eidx]) / l2[eidx]
    interior = (t > tol_t[eidx]) & (t < 1.0 - tol_t[eidx])
    eidx, vs, t = eidx[interior], vs[interior], t[interior]
    dist = np.linalg.norm(Pw[vs] - (pa[eidx] + t[:, None] * ab[eidx]), axis=1)
    hit = dist < tol_m
    eidx, vs, t = eidx[hit], vs[hit], t[hit]
    _, once = np.unique(eidx * n + vs, return_index=True)
    return edges, keys, pa, ab, length, eidx[once], vs[once], t[once]


def _kdtree_positions(tree):
    """Position of every data point in the tree's leaf order."""
    pos = np.empty(tree.n, dtype=np.int64)
    pos[tree.indices] = np.arange(tree.n, dtype=np.int64)
    return pos


def _kdtree_leaf_path(root, position, memo):
    """Branch bits (0 lesser, 1 greater) from *root* to the leaf at *position*."""
    path = memo.get(position)
    if path is None:
        bits = []
        node = root
        while node.split_dim != -1:
            lesser = node.lesser
            if position < lesser.end_idx:
                bits.append(0)
                node = lesser
            else:
                bits.append(1)
                node = node.greater
        path = memo[position] = tuple(bits)
    return path


def _midpoint_query_order(Pw, pa, ab, length, eidx, vs, vertex_tree=None):
    """Order of the hits ``(eidx, vs)`` in the former candidate query.

    That query bucketed the edges by ``floor(log2(length))`` and, bucket by
    bucket in ascending order, asked ``cKDTree(midpoints of the bucket)
    .sparse_distance_matrix(cKDTree(Pw), radius)``, which reports pairs in
    its dual-tree traversal order: both trees descend together (lesser
    before greater, the midpoint tree's branch first), a tree that reached
    a leaf waits while the other descends, and a pair of leaves is scanned
    point by point in leaf order. The split processes edges in the order
    their first hit appears, and that order decides how a face on two hit
    edges is cut, so it is kept: the sort key below rebuilds it from the
    same two trees, for the hits only. *vertex_tree* caches the tree of
    *Pw* between calls on the same vertices.
    """
    if vertex_tree is None:
        vertex_tree = {}
    if 'root' not in vertex_tree:
        tree_v = _vertex_tree(Pw, vertex_tree)
        vertex_tree.update(root=tree_v.tree, pos=_kdtree_positions(tree_v), memo={})
    root_v, pos_v, memo_v = vertex_tree['root'], vertex_tree['pos'], vertex_tree['memo']
    bucket = np.floor(np.log2(np.maximum(length, 1e-6))).astype(np.int64)
    keys: list = [None] * len(eidx)
    for bk in np.unique(bucket[eidx]):
        mine = np.flatnonzero(bucket[eidx] == bk)
        if len(np.unique(eidx[mine])) == 1:
            # One edge: its leaf path is common to all its pairs, so the
            # traversal meets them in the vertex tree's leaf order.
            for h in mine.tolist():
                keys[h] = (int(bk), int(pos_v[vs[h]]))
            continue
        sel = np.flatnonzero(bucket == bk)
        tree_e = cKDTree(pa[sel] + 0.5 * ab[sel])
        root_e, pos_e, memo_e = tree_e.tree, _kdtree_positions(tree_e), {}
        local = np.searchsorted(sel, eidx[mine])
        for h, li in zip(mine.tolist(), local.tolist()):
            pe, pv = int(pos_e[li]), int(pos_v[vs[h]])
            path_e = _kdtree_leaf_path(root_e, pe, memo_e)
            path_v = _kdtree_leaf_path(root_v, pv, memo_v)
            m = min(len(path_e), len(path_v))
            both = tuple(x for pair in zip(path_e[:m], path_v[:m]) for x in pair)
            keys[h] = (int(bk), both + path_e[m:] + path_v[m:], pe, pv)
    return sorted(range(len(eidx)), key=keys.__getitem__)


def _ordered_hits(Pw, table, vertex_tree=None):
    """``{edge: [(t, vertex)]}`` from a :func:`_t_junction_table` result.

    Edges and hits are listed in the order of :func:`_midpoint_query_order`.
    """
    edges, _keys, pa, ab, length, eidx, vs, t = table
    by_edge: dict[tuple[int, int], list[tuple[float, int]]] = {}
    if not len(eidx):
        return by_edge
    for h in _midpoint_query_order(Pw, pa, ab, length, eidx, vs, vertex_tree):
        k = eidx[h]
        a, b = int(edges[k, 0]), int(edges[k, 1])
        by_edge.setdefault((a, b), []).append((float(t[h]), int(vs[h])))
    return by_edge


def _t_junction_hits(Pw, F, tol_m):
    """``{edge: [(t, vertex)]}`` for vertices on the interior of a non-incident edge."""
    return _ordered_hits(Pw, _t_junction_table(Pw, F, tol_m))


def _split_t_junctions(Pw, F, tol_m, max_iter=10, parents=None):
    """Split edges that have a vertex lying on their interior (T-junctions).

    Also resolves colinear overlapping edges: the endpoint of one lies on
    the interior of the other, so after splitting both share segments.
    Returns ``(faces (N, 3) int64, n_splits, parents_list)``; *parents*
    maps each input face to an id that every face split from it inherits.
    """
    faces = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    par = list(range(len(faces))) if parents is None else np.asarray(parents, dtype=np.int64).tolist()
    n_splits = 0
    seen_hits: list[frozenset] = []
    vertex_tree: dict = {}
    # The vertices do not change here, so an edge without a hit in one pass
    # has none in the next: only new edges and edges hit before are searched.
    skip_keys = None

    def _split_face(tri, a, b, vs):
        c = next(x for x in tri if x != a and x != b)
        if c in vs:
            # The face's own apex lies on its edge: a sliver.
            # Re-emitting it would fire the same hit forever.
            return []
        chain_vs = [v for v in vs if v != c]
        if tri.index(b) == (tri.index(a) + 1) % 3:
            chain = [a] + chain_vs + [b]
        else:
            chain = [b] + chain_vs[::-1] + [a]
        return [(chain[k], chain[k + 1], c) for k in range(len(chain) - 1)]

    for _ in range(max_iter):
        table = _t_junction_table(Pw, faces, tol_m, skip_keys, vertex_tree)
        by_edge = _ordered_hits(Pw, table, vertex_tree)
        if not by_edge:
            break
        hits = frozenset((e, tuple(v for _, v in tvs)) for e, tvs in by_edge.items())
        if hits in seen_hits:
            break  # a hit set seen before: a configuration the split cannot resolve
        seen_hits.append(hits)
        keys, hit_keys = table[1], np.unique(table[1][table[5]])
        skip_keys = keys[np.isin(keys, hit_keys, assume_unique=True, invert=True)]
        # The faces of a hit edge are looked up in a sorted edge-key table
        # over the faces of this pass. Pieces split off earlier in the pass
        # are indexed by edge too, so a face on two hit edges is split by
        # both; a piece split again is replaced in place, which keeps the
        # face order of one ordered rescan of the piece list.
        n_keys = len(Pw)
        corner = np.sort(np.stack([faces, np.roll(faces, -1, axis=1)], axis=2), axis=2)
        corner_keys = (corner[:, :, 0] * n_keys + corner[:, :, 1]).ravel()
        by_key_order = np.argsort(corner_keys, kind="stable")
        sorted_keys = corner_keys[by_key_order]
        key_face = by_key_order // 3
        rows = faces.tolist()
        dead = np.zeros(len(faces), dtype=bool)
        piece_tri: list[tuple[int, int, int]] = []
        piece_par: list[int] = []
        piece_kids: list[list[int] | None] = []
        roots: list[int] = []
        piece_edges: dict[tuple[int, int], list[int]] = defaultdict(list)
        changed = False

        def _add_piece(tri, p):
            i = len(piece_tri)
            piece_tri.append(tri)
            piece_par.append(p)
            piece_kids.append(None)
            x, y, z = tri
            for u, w in ((x, y), (y, z), (z, x)):
                piece_edges[(u, w) if u < w else (w, u)].append(i)
            return i

        for (a, b), tvs in by_edge.items():
            tvs.sort()
            vs = [v for _, v in tvs]
            n_splits += len(vs)
            key = a * n_keys + b
            lo = int(np.searchsorted(sorted_keys, key, side="left"))
            hi = int(np.searchsorted(sorted_keys, key, side="right"))
            for t in np.unique(key_face[lo:hi]).tolist():
                if dead[t]:
                    continue
                dead[t] = True
                changed = True
                for piece in _split_face(rows[t], a, b, vs):
                    roots.append(_add_piece(piece, par[t]))
            for i in piece_edges.pop((a, b), []):
                if piece_kids[i] is not None:
                    continue
                changed = True
                piece_kids[i] = [_add_piece(piece, piece_par[i])
                                 for piece in _split_face(piece_tri[i], a, b, vs)]
        if not changed:
            break
        alive = np.flatnonzero(~dead)
        pieces_out, pieces_par = [], []
        stack = roots[::-1]
        while stack:
            i = stack.pop()
            if piece_kids[i] is None:
                pieces_out.append(piece_tri[i])
                pieces_par.append(piece_par[i])
            else:
                stack.extend(piece_kids[i][::-1])
        faces = np.concatenate([faces[alive], np.asarray(pieces_out, dtype=np.int64).reshape(-1, 3)])
        par = [par[t] for t in alive.tolist()] + pieces_par
    return faces, n_splits, par


def _merge_boundary_clusters(Pw, F, parents, tol_m, factor=4.0):
    """Merge hole-rim vertices that lie within ``factor * tol_m`` of each other.

    Dropping a sliver whose corners were 1-2 weld tolerances apart leaves a
    hole whose rim has vertices too far apart for the weld but far too close
    to be a real feature; no T-junction split can close it. Merging those
    rim clusters (and discarding the faces that degenerate) turns the rim
    into edges the split can pair up. Only vertices on open edges are
    touched, so close vertices inside a closed surface are left alone. A
    cluster is left as it is when merging it would move a vertex more than
    two weld tolerances (the most the weld and the flatten move a vertex,
    one tolerance each), so the repair never shifts a surface further.
    Returns ``(faces, parents, n_merged)``.
    """
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    parents = np.asarray(parents, dtype=np.int64)
    edges, counts, _, _, _ = _edge_summary(F)
    limit = factor * tol_m
    verts = np.unique(edges[counts == 1].ravel())
    if len(verts) < 2:
        return F, parents, 0
    pairs = cKDTree(Pw[verts]).query_pairs(limit, output_type='ndarray')
    if not len(pairs):
        return F, parents, 0
    remap = np.arange(len(Pw))
    n_collapsed = 0
    for local in _pair_clusters(len(verts), pairs)[1]:
        members = verts[local]
        pts = Pw[members]
        if np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)) >= limit:
            continue
        mean = pts.mean(axis=0)
        if np.linalg.norm(pts - mean, axis=1).max() > 2.0 * tol_m:
            continue
        Pw[members[0]] = mean
        remap[members] = members[0]
        n_collapsed += len(members) - 1
    if not n_collapsed:
        return F, parents, 0
    F = remap[F]
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
    return F[keep], parents[keep], n_collapsed


def _unpinch(Pw, F):
    """Separate solid wedges meeting along pinched edges by vertex duplication.

    An edge with 2k > 2 faces is cut: its faces are sorted by the in-plane
    direction from the edge into each face around the edge axis; consecutive
    faces (i, j) bound a solid sector iff n_i · d_j < 0 (face i's outward
    normal points away from face j's side). If neither cyclic pairing is
    consistent the edge is left alone for the gate to report. Every vertex
    is then split into one copy per face fan (fans are adjacent through
    normal 2-face edges or paired wedge edges); the fan holding the vertex's
    first face keeps it, the others get new vertices in order of first use.
    Returns ``(verts, faces, n_pinched_edges, n_duplicated)``.
    """
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    n_faces = len(F)
    if not n_faces:
        return np.asarray([p.copy() for p in Pw], dtype=np.float64), F.copy(), 0, 0
    n_verts = len(Pw)
    # Corner c of face t is node 3t + c; its edge runs to corner (c + 1) % 3.
    nxt = np.roll(F, -1, axis=1)
    lo, hi = np.minimum(F, nxt).ravel(), np.maximum(F, nxt).ravel()
    keys = lo * n_verts + hi
    order = np.argsort(keys, kind="stable")   # ascending face order per edge
    sk = keys[order]
    starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
    sizes = np.diff(np.r_[starts, len(sk)])

    cross = np.cross(Pw[F[:, 1]] - Pw[F[:, 0]], Pw[F[:, 2]] - Pw[F[:, 0]])
    norm = np.linalg.norm(cross, axis=1)
    n = cross / np.where(norm > 0, norm, 1)[:, None]

    paired: set[frozenset[int]] = set()
    n_pinched = 0
    for st, size in zip(starts[sizes > 2], sizes[sizes > 2]):
        if size % 2:
            continue
        ts = (order[st:st + size] // 3).tolist()
        a, b = int(lo[order[st]]), int(hi[order[st]])
        axis = Pw[b] - Pw[a]
        alen = np.linalg.norm(axis)
        if alen == 0.0:
            continue
        axis = axis / alen
        ds = []
        degenerate = False
        for t in ts:
            c = next(x for x in F[t] if x != a and x != b)
            d = Pw[c] - Pw[a]
            d = d - axis * float(d @ axis)
            dl = np.linalg.norm(d)
            if dl == 0.0:
                degenerate = True
                break
            ds.append(d / dl)
        if degenerate:
            continue
        ref = ds[0]
        ang = [0.0] + [
            float(np.arctan2(axis @ np.cross(ref, d), ref @ d)) for d in ds[1:]
        ]
        order_ang = list(np.argsort(ang))
        pairings = [
            [(order_ang[k], order_ang[k + 1]) for k in range(0, len(ts) - 1, 2)],
            [(order_ang[k], order_ang[k + 1]) for k in range(1, len(ts) - 1, 2)]
            + [(order_ang[-1], order_ang[0])],
        ]
        chosen = None
        for cand in pairings:
            if all(float(n[ts[i]] @ ds[j]) < 0.0
                   and float(n[ts[j]] @ ds[i]) < 0.0 for i, j in cand):
                chosen = cand
                break
        if chosen is None:
            continue
        n_pinched += 1
        for i, j in chosen:
            paired.add(frozenset((ts[i], ts[j])))

    # Links between the two corners of one vertex in two faces: across every
    # 2-face edge (at both of its ends), and across a paired wedge edge.
    def _corner(edge_node, vertex):
        t, c = edge_node // 3, edge_node % 3
        return np.where(F[t, c] == vertex, 3 * t + c, 3 * t + (c + 1) % 3)

    two = starts[sizes == 2]
    e1, e2 = order[two], order[two + 1]
    link_a = [_corner(e1, lo[e1]), _corner(e1, hi[e1])]
    link_b = [_corner(e2, lo[e1]), _corner(e2, hi[e1])]
    if paired:
        extra_a, extra_b = [], []
        for st, size in zip(starts[sizes > 2], sizes[sizes > 2]):
            nodes = order[st:st + size]
            for x in range(size):
                for y in range(x + 1, size):
                    if frozenset((int(nodes[x] // 3), int(nodes[y] // 3))) in paired:
                        for vertex in (lo[nodes[x]], hi[nodes[x]]):
                            extra_a.append(int(_corner(nodes[x], vertex)))
                            extra_b.append(int(_corner(nodes[y], vertex)))
        link_a.append(np.asarray(extra_a, dtype=np.int64))
        link_b.append(np.asarray(extra_b, dtype=np.int64))
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    na, nb = np.concatenate(link_a), np.concatenate(link_b)
    n_nodes = 3 * n_faces
    graph = coo_matrix((np.ones(len(na), dtype=np.int8), (na, nb)), shape=(n_nodes, n_nodes))
    _, fan = connected_components(graph, directed=False)

    # One entry per (vertex, fan): its first face; fans of a vertex in face order.
    node_v = F.ravel()
    node_t = np.arange(n_nodes) // 3
    fan_key = node_v * n_nodes + fan
    by_fan = np.lexsort((node_t, fan_key))
    head = np.r_[True, fan_key[by_fan][1:] != fan_key[by_fan][:-1]]
    fan_of_node = np.empty(n_nodes, dtype=np.int64)
    fan_of_node[by_fan] = np.cumsum(head) - 1
    fan_v, fan_t = node_v[by_fan][head], node_t[by_fan][head]
    by_vertex = np.lexsort((fan_t, fan_v))
    later = np.ones(len(fan_v), dtype=bool)
    later[by_vertex[np.r_[True, fan_v[by_vertex][1:] != fan_v[by_vertex][:-1]]]] = False
    # New vertices in order of the vertex's first use, then of the fan's first face.
    first_use = np.full(n_verts, n_nodes, dtype=np.int64)
    np.minimum.at(first_use, node_v, np.arange(n_nodes, dtype=np.int64))
    dup = np.flatnonzero(later)
    dup = dup[np.lexsort((fan_t[dup], first_use[fan_v[dup]]))]
    vid = fan_v.copy()
    vid[dup] = n_verts + np.arange(len(dup), dtype=np.int64)
    F2 = vid[fan_of_node].reshape(-1, 3)
    out_verts = np.concatenate([np.asarray(Pw, dtype=np.float64).reshape(-1, 3), Pw[fan_v[dup]]])
    return out_verts, F2, n_pinched, int(len(dup))


def _cancel_coincident_faces(Fw, parent):
    """Drop coincident faces: opposite windings cancel pairwise, the majority
    parity keeps one survivor; same-winding copies keep one.
    Returns ``(faces, parent, n_cancelled, n_deduped)``."""
    Fw = np.asarray(Fw, dtype=np.int64).reshape(-1, 3)
    parent = np.asarray(parent, dtype=np.int64)
    if len(Fw) < 2:
        return Fw, parent, 0, 0
    key = np.sort(Fw, axis=1)
    order = np.lexsort(key.T[::-1])   # stable: ascending face order inside a group
    sk = key[order]
    starts = np.flatnonzero(np.r_[True, np.any(sk[1:] != sk[:-1], axis=1)])
    sizes = np.diff(np.r_[starts, len(order)])
    drop = set()
    cancelled = 0
    deduped = 0
    for st, size in zip(starts[sizes > 1], sizes[sizes > 1]):
        ts = order[st:st + size].tolist()
        i, j, k = (int(x) for x in sk[st])
        pos = {i: 0, j: 1, k: 2}
        # Winding parity of each member relative to the sorted triple.
        parity = []
        for t in ts:
            seq = [pos[int(x)] for x in Fw[t]]
            inv = (seq[0] > seq[1]) + (seq[0] > seq[2]) + (seq[1] > seq[2])
            parity.append(inv % 2)
        n_odd = sum(parity)
        n_even = len(ts) - n_odd
        if n_odd and n_even:
            survivors = abs(n_even - n_odd)
            majority_parity = 0 if n_even > n_odd else 1
            keep_idx = [t for t, p in zip(ts, parity)
                        if p == majority_parity][:survivors]
            drop.update(t for t in ts if t not in keep_idx)
            cancelled += len(ts) - survivors
        else:
            drop.update(ts[1:])
            deduped += len(ts) - 1
    if drop:
        kept = np.ones(len(Fw), dtype=bool)
        kept[list(drop)] = False
        Fw = Fw[kept]
        parent = parent[kept]
    return Fw, parent, cancelled, deduped


def repair_shell(vertices, indices, tol_m=WELD_TOL_M, *, return_parent=False, face_groups=None):
    """Best-effort make-manifold repair.

    Weld at *tol_m*; drop slivers thinner than *tol_m*; cancel coincident face pairs
    (opposite winding removes both, same winding keeps one); split
    T-junctions (vertices on edge interiors, covering colinear overlapping
    edges); unpinch edges shared by 2k > 2 faces into solid wedges via
    vertex duplication; compact. Returns ``(vertices, faces, report)``
    (plus ``parent``, the input face each output face descends from, when
    *return_parent*); the result is NOT guaranteed manifold — re-check with
    :func:`shell_defects`. *face_groups* (one row per input face) is handed
    to the overlap dissolve, which then leaves a cluster of overlapping
    faces of different groups as it is unless one group covers all of it.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    Pw, Fw = weld_vertices(V, F, tol_m)

    # Slivers (apex within tol of the opposite edge) are dropped; the hole
    # they leave is closed by the T-junction split below, which inserts the
    # apex into the neighbouring face's edge.
    keep = ~_sliver_mask(Pw, Fw, tol_m)
    dropped_zero = int((~keep).sum())
    Fw = Fw[keep]
    parent = np.flatnonzero(keep)

    Fw, parent, cancelled, deduped = _cancel_coincident_faces(Fw, parent)

    # Doubled surfaces (same polygon twice, triangulated differently) are
    # unioned per plane and triangulated once.
    from .mesh_coplanar import dissolve_overlapping_coplanar
    groups = None if face_groups is None else np.asarray(face_groups).reshape(len(F), -1)[parent]
    Pw, Fw, parent, n_dissolved = dissolve_overlapping_coplanar(Pw, Fw, parent, tol_m, face_groups=groups)
    if n_dissolved:
        Fw, parent, c2, d2 = _cancel_coincident_faces(Fw, parent)
        cancelled += c2
        deduped += d2

    Pw = Pw.copy()
    n_collapsed = 0
    n_splits = 0
    # Splitting a T-junction next to a near-colinear corner creates a new
    # needle, whose removal exposes a new T-junction: iterate to a fixpoint.
    for it in range(4):
        if it:
            # Needles created by the previous split round; dropping them
            # exposes T-junctions that the next round heals.
            thin = _sliver_mask(Pw, Fw, tol_m)
            if not thin.any():
                break
            dropped_zero += int(thin.sum())
            Fw, parent = Fw[~thin], np.asarray(parent)[~thin]
        Fw, parent, merged = _merge_boundary_clusters(Pw, Fw, parent, tol_m)
        n_collapsed += merged
        if merged:
            # Merged rims moved vertices; re-weld so nothing sits within tol
            # of a neighbour, and drop faces the weld degenerates.
            Pw, Fw = weld_vertices(Pw, Fw, tol_m)
            keep = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 2] != Fw[:, 0])
            Fw, parent = Fw[keep], np.asarray(parent)[keep]
        faces, splits, parent = _split_t_junctions(Pw, Fw, tol_m, parents=parent)
        n_splits += splits
        # Splitting a face along an edge that a coplanar neighbour already
        # spans (a fan sharing the sliver's apex) reproduces that neighbour.
        Fw, parent, c2, d2 = _cancel_coincident_faces(np.asarray(faces, dtype=np.int64), parent)
        cancelled += c2
        deduped += d2
    Pw2, F2, n_pinched, n_dup = _unpinch(Pw, Fw)

    used, inv = np.unique(F2.ravel(), return_inverse=True)
    report = {
        'welded_vertices': int(len(V) - len(Pw)),
        'dropped_zero_area': dropped_zero,
        'faces_cancelled': int(cancelled),
        'faces_deduped': int(deduped),
        'overlap_clusters_dissolved': int(n_dissolved),
        'rim_vertices_merged': int(n_collapsed),
        'tjunction_splits': int(n_splits),
        'pinched_edges': int(n_pinched),
        'vertices_duplicated': int(n_dup),
    }
    out = (Pw2[used], inv.reshape(-1, 3), report)
    return (*out, np.asarray(parent, dtype=np.int64)) if return_parent else out


def signed_volume(vertices, indices) -> float:
    """Signed enclosed volume (divergence theorem); positive for outward winding."""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if F.size == 0:
        return 0.0
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.0)


def _components(V, F, labels, return_parent):
    out = []
    if not len(labels):
        return out
    order = np.argsort(labels, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(labels[order]) != 0])
    for sel in np.split(order, starts[1:]):   # ascending label, then face
        faces = F[sel]
        used, inv = np.unique(faces.ravel(), return_inverse=True)
        piece = (np.ascontiguousarray(V[used]), inv.reshape(-1, 3))
        out.append((*piece, sel) if return_parent else piece)
    return out


def split_components(vertices, indices, tol_m=WELD_TOL_M, *, return_parent=False):
    """Edge-connected components of the welded mesh, each compacted.

    Component membership is computed on welded topology; original (unwelded)
    vertex positions are preserved in the output. With *return_parent* each
    piece is ``(vertices, faces, parent)``.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if F.size == 0:
        return []
    _, Fw = weld_vertices(V, F, tol_m)
    undirected, _ = _edge_tables(Fw)
    return _components(V, F, _component_labels(Fw, undirected), return_parent)


def index_components(vertices, indices, *, return_parent=False):
    """Edge-connected components of the raw (unwelded) index topology.

    Unlike :func:`split_components` this does not weld: coincident vertex
    copies produced by :func:`repair_shell`'s unpinch step stay separate,
    which is what lets a cut pinch column become two clean shells.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if F.size == 0:
        return []
    undirected, _ = _edge_tables(F)
    return _components(V, F, _component_labels(F, undirected), return_parent)

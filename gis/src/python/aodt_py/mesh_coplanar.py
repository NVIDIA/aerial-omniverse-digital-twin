# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ~1.8 deg between two coplanar face normals; buildings are crisply flat so the
# real spread is ~0, this only guards floating-point noise.
_COS_TOL = 0.9995
# Plane-offset agreement (m). Adjacent roof steps differ by centimetres, so 1 mm
# never fuses distinct heights.
_DIST_TOL_M = 1e-3
# Squared (2*area) below which a triangle is treated as a colinear sliver.
_AREA_EPS = 1e-14

# In-plane axis pair (i, j) for each dominant normal axis k, chosen so that
# e_i x e_j == e_k (right-handed): CCW in (i, j) <=> normal points +e_k.
_INPLANE = {0: (1, 2), 1: (2, 0), 2: (0, 1)}


class _UnionFind:
    """Disjoint-set with path compression for grouping coplanar triangles."""

    def __init__(self, n: int):
        self._p = list(range(n))

    def find(self, x: int) -> int:
        """Return the root of *x*, compressing the path along the way."""
        p = self._p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        """Merge the sets containing *a* and *b*."""
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._p[ra] = rb


def _faces_by_label(labels: np.ndarray) -> dict[int, np.ndarray]:
    """``{label: faces with that label, ascending}``, from one sort."""
    if not len(labels):
        return {}
    order = np.argsort(labels, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(labels[order]) != 0])
    return {int(labels[order[st]]): group
            for st, group in zip(starts, np.split(order, starts[1:]))}


class _Regions:
    """Coplanar regions with shared-edge adjacency and source vertex identities."""

    def __init__(
        self,
        V: np.ndarray,
        F: np.ndarray,
        labels: np.ndarray,
        normals: dict[int, np.ndarray],
        edge_tris: dict[tuple[int, int], list[int]],
    ):
        self.V = V
        self.F = F
        self.labels = labels
        self.normals = normals
        self.edge_tris = edge_tris
        self._members: Optional[dict[int, np.ndarray]] = None

    def members(self, root: int) -> np.ndarray:
        """Faces of region *root*, ascending."""
        if self._members is None:
            self._members = _faces_by_label(self.labels)
        return self._members[int(root)]

    def boundary_halfedges(self, root: int) -> list[tuple[int, int]]:
        """Directed edges on the mesh boundary or between different regions."""
        F, labels, edge_tris = self.F, self.labels, self.edge_tris
        out: list[tuple[int, int]] = []
        members = self.members(root)
        for t in members:
            a, b, c = int(F[t, 0]), int(F[t, 1]), int(F[t, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                adjacent = edge_tris[(u, v) if u < v else (v, u)]
                if len(adjacent) == 1 or any(int(labels[twin]) != root for twin in adjacent):
                    out.append((u, v))
        return out


def _coplanar_regions(
    V: np.ndarray, F: np.ndarray, cos_tol: float, dist_tol_m: float,
    *, face_groups: Optional[np.ndarray] = None, closed: bool = True, strict: bool = False,
) -> Optional[_Regions]:
    """Decompose edge-connected coplanar regions, requiring closed edges by default.

    Return ``None`` for unsupported topology. Strict grouping bounds every
    merged region against a representative plane, not just adjacent triangles.
    """
    m = F.shape[0]
    if m == 0 or V.shape[0] == 0:
        return None

    p0 = V[F[:, 0]]
    fn = np.cross(V[F[:, 1]] - p0, V[F[:, 2]] - p0)
    fa2 = np.einsum("ij,ij->i", fn, fn)
    degen = fa2 <= (0.0 if strict else _AREA_EPS)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = fn / np.sqrt(fa2)[:, None]
    unit[degen] = 0.0
    offset = np.einsum("ij,ij->i", unit, p0)

    edge_tris: dict[tuple[int, int], list[int]] = {}
    for t in range(m):
        a, b, c = int(F[t, 0]), int(F[t, 1]), int(F[t, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            edge_tris.setdefault((u, v) if u < v else (v, u), []).append(t)
    if any(len(ts) > 2 or (closed and len(ts) != 2) for ts in edge_tris.values()):
        return None

    uf = _UnionFind(m)
    members = {t: [t] for t in range(m)} if strict else {}
    representatives = np.arange(m)
    for adjacent in edge_tris.values():
        if len(adjacent) != 2:
            continue
        t1, t2 = adjacent
        if degen[t1] or degen[t2]:
            continue
        if face_groups is not None and not np.array_equal(face_groups[t1], face_groups[t2]):
            continue
        if float(unit[t1] @ unit[t2]) < cos_tol or abs(offset[t1] - offset[t2]) > dist_tol_m:
            continue
        r1, r2 = uf.find(t1), uf.find(t2)
        if r1 == r2:
            continue
        if strict:
            merged = members[r1] + members[r2]
            rep = max(representatives[r1], representatives[r2], key=lambda t: fa2[t])
            points = V[np.unique(F[merged])]
            if (np.max(np.abs((points - p0[rep]) @ unit[rep])) > dist_tol_m
                    or np.min(unit[merged] @ unit[rep]) < cos_tol):
                continue
            members[r2] = merged
            representatives[r2] = rep
            del members[r1]
        uf.union(r1, r2)
    # Absorb each sliver into the neighbour it lies flush against (longest edge).
    for t in np.nonzero(degen)[0]:
        t = int(t)
        a, b, c = int(F[t, 0]), int(F[t, 1]), int(F[t, 2])
        best_key: Optional[tuple[int, int]] = None
        best_len = -1.0
        for u, v in ((a, b), (b, c), (c, a)):
            d = V[u] - V[v]
            length = float(d @ d)
            if length > best_len:
                best_len = length
                best_key = (u, v) if u < v else (v, u)
        adjacent = edge_tris[best_key]  # type: ignore[index]
        if len(adjacent) != 2:
            # Longest edge on an open boundary: no flush neighbour.
            return None
        t1, t2 = adjacent
        uf.union(t, t1 if t1 != t else t2)

    labels = np.fromiter((uf.find(t) for t in range(m)), dtype=np.int64, count=m)

    normals: dict[int, np.ndarray] = {}
    weight = np.sqrt(np.maximum(fa2, 0.0))
    for root, group in _faces_by_label(labels).items():
        sel = group[~degen[group]]
        if not len(sel):
            return None
        nsum = (unit[sel] * weight[sel, None]).sum(axis=0)
        norm = float(np.linalg.norm(nsum))
        if norm <= 1e-12:
            return None
        normals[int(root)] = nsum / norm

    return _Regions(V, F, labels, normals, edge_tris)


def _trace_loops(
    halfedges: list[tuple[int, int]], P2: np.ndarray
) -> Optional[list[list[int]]]:
    """Chain directed boundary half-edges into closed loops.

    At a vertex with several outgoing boundary edges (a face that pinches at that
    vertex) the next edge is chosen by rotational order — the smallest clockwise
    turn from the reversed incoming direction — which keeps the face interior on a
    consistent side and separates the boundary into proper loops. ``P2`` is a
    global (N,2) array of the in-plane projection. Returns ``None`` if the
    half-edges don't decompose into closed loops.
    """
    n = len(halfedges)
    if n == 0:
        return None

    out: dict[int, list[int]] = defaultdict(list)
    ang = np.empty(n, dtype=np.float64)
    for idx, (u, v) in enumerate(halfedges):
        out[u].append(idx)
        d = P2[v] - P2[u]
        ang[idx] = math.atan2(d[1], d[0])

    used = [False] * n
    loops: list[list[int]] = []
    for seed in range(n):
        if used[seed]:
            continue
        loop: list[int] = []
        cur = seed
        start_vertex = halfedges[seed][0]
        closed = False
        steps = 0
        while True:
            used[cur] = True
            u, v = halfedges[cur]
            loop.append(u)
            if v == start_vertex:
                closed = True
                break
            cands = [j for j in out[v] if not used[j]]
            if not cands:
                break
            a_back = ang[cur] + math.pi  # direction from v back to u
            best = -1
            best_turn = 0.0
            for j in cands:
                turn = (a_back - ang[j]) % (2.0 * math.pi)
                if turn <= 1e-9:  # don't immediately backtrack unless forced
                    turn += 2.0 * math.pi
                if best < 0 or turn < best_turn:
                    best_turn = turn
                    best = j
            cur = best
            steps += 1
            if steps > n + 4:
                return None
        if not closed:
            return None
        loops.append(loop)
    return loops


def _region_polygon(
    reg: _Regions, root: int
) -> Optional[list[list[int]]]:
    """Ordered rings for a region: ``[outer_ccw, hole_cw, ...]`` in the (i,j) frame.

    Returns ``None`` if the region's boundary can't be traced into loops.
    """
    halfedges = reg.boundary_halfedges(root)
    normal = reg.normals[root]
    k = int(np.argmax(np.abs(normal)))
    i, j = _INPLANE[k]
    P2 = np.stack([reg.V[:, i], reg.V[:, j]], axis=1)

    loops = _trace_loops(halfedges, P2)
    if not loops:
        return None

    areas = [_signed_area_2d(P2[np.asarray(loop)]) for loop in loops]
    outer = int(np.argmax(np.abs(areas)))

    ordered: list[list[int]] = []
    for li, loop in enumerate(loops):
        area = areas[li]
        # Outer CCW, holes CW in (i, j) (triangulator convention); output winding
        # is corrected to the outward normal afterwards.
        if (li == outer and area < 0.0) or (li != outer and area > 0.0):
            loop = loop[::-1]
        if li == outer:
            ordered.insert(0, loop)
        else:
            ordered.append(loop)
    return ordered


def _signed_area_2d(coords: np.ndarray) -> float:
    """Shoelace signed area of an (N,2) loop (positive == CCW)."""
    x = coords[:, 0]
    y = coords[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _triangulate_polygons(vertices, polygons, normals):
    import triangulation_tools

    ring_indices, ring_starts, poly_starts = [], [], []
    for polygon in polygons:
        poly_starts.append(len(ring_starts))
        for ring in polygon:
            ring_starts.append(len(ring_indices))
            ring_indices.extend(ring)
    out, labels = triangulation_tools.triangulateMulti(
        np.ascontiguousarray(vertices.ravel(), dtype=np.float64),
        np.asarray(ring_indices, dtype=np.uint32),
        np.asarray(ring_starts, dtype=np.uint32),
        np.asarray(poly_starts, dtype=np.uint32),
    )
    tris = np.asarray(out, dtype=np.int64).reshape(-1, 3)
    labels = np.asarray(labels, dtype=np.int64)
    if len(tris):
        want = np.asarray(normals)[labels]
        n = np.cross(vertices[tris[:, 1]] - vertices[tris[:, 0]],
                     vertices[tris[:, 2]] - vertices[tris[:, 0]])
        flip = np.einsum('ij,ij->i', n, want) < 0.0
        tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris, labels


def _compact_mesh(vertices, triangles):
    used, inv = np.unique(triangles.ravel(), return_inverse=True)
    return np.ascontiguousarray(vertices[used], dtype=np.float64), inv.astype(np.uint32)


_FLATTEN_COS = np.cos(np.radians(0.5))
_FLATTEN_TOL_M = 5e-3


def flatten_regions(
    vertices: np.ndarray,
    indices: np.ndarray,
    *,
    max_move_m: float = _FLATTEN_TOL_M,
    cos_tol: float = _FLATTEN_COS,
    dist_tol_m: float = _FLATTEN_TOL_M,
) -> tuple[np.ndarray, dict[str, int]]:
    """Move vertices onto the planes of the faces they belong to, within tolerance.

    Faces are grouped like :func:`retriangulate_coplanar` but with the source
    precision (0.5 deg / *dist_tol_m*): a wall the survey meant to be flat but
    recorded with mm noise becomes one region. Each vertex is then placed at
    the point closest to its original position that lies on every region
    plane it touches (one plane: projection; two: the intersection line;
    three or more: the intersection point). A vertex that would have to move
    more than *max_move_m* is left where it is -- a slanted or curved surface
    whose facets differ by more than the grouping tolerance is never touched,
    since those facets are separate regions to begin with.
    Returns ``(vertices, stats)``.
    """
    V = np.asarray(vertices, dtype=np.float64).copy()
    F = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    stats = {"regions": 0, "vertices_moved": 0, "vertices_kept": 0, "max_move_mm": 0.0}
    reg = _coplanar_regions(V, F, cos_tol, dist_tol_m, closed=False, strict=True)
    if reg is None:
        return V, stats
    roots = np.unique(reg.labels)
    stats["regions"] = int(len(roots))
    # Plane per region: area-weighted normal (from _coplanar_regions) and
    # the mean offset of the region's vertices.
    plane_n, plane_d = {}, {}
    vert_regions: dict[int, list[int]] = defaultdict(list)
    for root in roots:
        members = reg.members(root)
        vids = np.unique(F[members])
        n = reg.normals[int(root)]
        plane_n[int(root)] = n
        plane_d[int(root)] = float((V[vids] @ n).mean())
        for v in vids:
            vert_regions[int(v)].append(int(root))
    weight = 1e3  # plane constraints dominate; the position term only picks among solutions
    for v, rs in vert_regions.items():
        N = np.asarray([plane_n[r] for r in rs])
        d = np.asarray([plane_d[r] for r in rs])
        resid = N @ V[v] - d
        if np.all(np.abs(resid) < 1e-9):
            continue
        A = np.vstack([weight * N, np.eye(3)])
        b = np.concatenate([weight * d, V[v]])
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        move = float(np.linalg.norm(x - V[v]))
        if move > max_move_m:
            stats["vertices_kept"] += 1
            continue
        V[v] = x
        stats["vertices_moved"] += 1
        stats["max_move_mm"] = max(stats["max_move_mm"], move * 1e3)
    return V, stats


def retriangulate_coplanar(
    vertices: np.ndarray,
    indices: np.ndarray,
    *,
    cos_tol: float = _COS_TOL,
    dist_tol_m: float = _DIST_TOL_M,
    face_groups: Optional[np.ndarray] = None,
    return_parent: bool = False,
) -> Optional[tuple]:
    """Re-triangulate each flat face of a watertight shell from its outline.

    *face_groups* (one row per input triangle) keeps metadata seams as
    region boundaries. With *return_parent* a fourth element maps each
    output triangle to an input triangle of the same region (so per-face
    attributes can be carried over).
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if face_groups is not None:
        face_groups = np.asarray(face_groups).reshape(len(F), -1)
    reg = _coplanar_regions(V, F, cos_tol, dist_tol_m, face_groups=face_groups)
    if reg is None:
        return None

    polygons: list[list[list[int]]] = []
    poly_root: list[int] = []
    raw_rows: list[np.ndarray] = []
    raw_parents: list[np.ndarray] = []

    def _raw(root):
        members = reg.members(root)
        raw_rows.append(F[members])
        raw_parents.append(members)

    roots = list(reg.normals.keys())
    for root in roots:
        rings = _region_polygon(reg, root)
        if rings is None:
            _raw(root)
            continue
        polygons.append(rings)
        poly_root.append(root)

    cleaned_rows: list[np.ndarray] = []
    cleaned_parents: list[np.ndarray] = []
    faces_clean = 0
    if polygons:
        out_tris, out_polys = _triangulate_polygons(V, polygons, [reg.normals[r] for r in poly_root])
        counts = np.bincount(out_polys, minlength=len(poly_root))

        # Faces whose polygon produced triangles are cleaned; empties fall back.
        for pi, root in enumerate(poly_root):
            if counts[pi] > 0:
                rows = out_tris[out_polys == pi]
                cleaned_rows.append(rows)
                rep = int(reg.members(root)[0])
                cleaned_parents.append(np.full(len(rows), rep, dtype=np.int64))
                faces_clean += 1
            else:
                _raw(root)

    all_rows = cleaned_rows + raw_rows
    if not all_rows:
        return None
    out_tris = np.concatenate(all_rows, axis=0)
    parent = np.concatenate(cleaned_parents + raw_parents)

    new_vertices, new_indices = _compact_mesh(V, out_tris)
    stats = {
        "faces": len(roots),
        "faces_clean": faces_clean,
        "faces_raw": len(roots) - faces_clean,
    }
    out = (new_vertices, new_indices, stats)
    return (*out, parent) if return_parent else out


_SLICE_PLANE_TOL_M = 1e-7
_SLICE_HEIGHT_TOL_M = 1e-10
_SLICE_RING_SNAP_M = 5e-5   # half the weld tolerance; above float32 ulp at 1 km (6e-5 is the ulp at 1024 m)


def _mesh_boundary_edges(faces):
    directed = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError('Mesh has non-manifold edges')
    if len(np.unique(directed, axis=0)) != len(directed):
        raise ValueError('Mesh has inconsistent triangle winding')
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError('Mesh has duplicate triangles')
    return {tuple(map(int, edge)) for edge in edges[counts == 1]}


def _strip_ring_indices(coords, ids, tree, uv, boundaries):
    points = np.asarray(coords, dtype=np.float64)[:-1]
    mapped = []
    if len(points):
        distance, nearest = tree.query(points)
        far = distance > _SLICE_PLANE_TOL_M
        ambiguous = tree.query_ball_point(points, 1e-10, return_length=True) > 1
        bad = np.flatnonzero(far | ambiguous)
        if len(bad):
            if far[bad[0]]:
                raise RuntimeError('Strip intersection does not match a source boundary vertex')
            raise RuntimeError('Ambiguous coincident vertices on a planar boundary')
        mapped = ids[nearest].tolist()
    out = []
    for a, b in zip(mapped, mapped[1:] + mapped[:1]):
        if a == b:
            continue
        out.append(a)
        delta = uv[b] - uv[a]
        length2 = float(delta @ delta)
        # Every ring both lie on (more than one where loops touch at a and b);
        # the first on which they are neighbours or joined by a straight run
        # of ring vertices is theirs.
        for ring, i, j in [(ring, i, j) for ring, i in boundaries[a]
                           for other, j in boundaries[b] if ring is other]:
            # The ring vertices strictly between a and b, either way round;
            # the shorter run is tried first (forward on a tie) and only built
            # when needed, so a pair of neighbours on the ring costs nothing.
            n = len(ring)
            sizes = ((j - i) % n - 1, (i - j) % n - 1)
            if not min(sizes):
                break
            path = None
            for way in sorted((0, 1), key=sizes.__getitem__):
                sign = 1 if way == 0 else -1
                run = [ring[(i + sign * step) % n] for step in range(1, sizes[way] + 1)]
                points = np.asarray([uv[index] for index in run])
                ts = (points - uv[a]) @ delta / length2
                distances = np.linalg.norm(points - (uv[a] + ts[:, None] * delta), axis=1)
                if (np.all(ts > 0) and np.all(ts < 1) and np.all(np.diff(ts) >= 0)
                        and np.all(distances < 1e-8)):
                    path = run
                    break
            if path is not None:
                out.extend(path)
                break
    if len(out) < 3:
        raise RuntimeError('Planar strip has fewer than three distinct boundary vertices')
    return out


def _snap_to_level(point, z, face_normals):
    """*point* moved to height *z* without leaving the planes of its faces.

    A vertex on walls only moves straight up or down, which keeps it on
    them. A vertex inside one sloped plane moves up or down the slope, and
    a vertex on the line where two planes meet moves along that line, so
    its faces stay in their planes; the move is at most ten times the
    height change (a slope of at least about 6 degrees). Where no such
    direction exists (three or more planes, or a flatter plane or line)
    the vertex moves straight up or down, by less than _SLICE_RING_SNAP_M.
    """
    out = np.array(point, dtype=np.float64)
    n = face_normals / np.linalg.norm(face_normals, axis=1)[:, None]
    if not len(n) or np.all(np.abs(n[:, 2]) * _SLICE_RING_SNAP_M <= _SLICE_PLANE_TOL_M):
        out[2] = z
        return out
    _, sv, vt = np.linalg.svd(n)
    rank = int(np.sum(sv > 1e-9 * sv[0]))
    if rank == 1:
        direction = np.array([0.0, 0.0, 1.0]) - vt[0][2] * vt[0]   # up the slope
    elif rank == 2:
        direction = vt[2]                                         # along the shared line
    else:
        direction = np.zeros(3)
    length = float(np.linalg.norm(direction))
    if length == 0.0 or abs(direction[2]) < 0.1 * length:
        out[2] = z
        return out
    out += (z - out[2]) / direction[2] * direction
    out[2] = z
    return out


def slice_coplanar_faces(
    vertices: np.ndarray,
    indices: np.ndarray,
    z_slices: np.ndarray,
    *,
    face_groups: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice planar regions in metres; return a mesh and representative source-face indices.

    Equal face_groups permit merging; metadata seams remain boundaries. Open
    boundaries are preserved. Invalid or ambiguous geometry raises, without fallback.
    """
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon, box

    if np.iscomplexobj(vertices):
        raise ValueError('Mesh coordinates must be real')
    world = np.asarray(vertices, dtype=np.float64)
    indices = np.asarray(indices)
    levels = np.asarray(z_slices, dtype=np.float64)
    if world.ndim != 2 or world.shape[1] != 3 or not np.isfinite(world).all():
        raise ValueError('Mesh vertices must be a finite (N, 3) array')
    if indices.ndim != 1 or indices.size % 3 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError('Triangle indices must be a flat integer array with a multiple of three entries')
    if indices.size and (indices.min() < 0 or indices.max() >= len(world)):
        raise ValueError('Triangle index is outside the vertex array')
    if levels.ndim != 1 or not np.isfinite(levels).all():
        raise ValueError('Slice heights must be a finite one-dimensional array')
    faces = indices.astype(np.int64, copy=False).reshape(-1, 3)
    if face_groups is not None:
        face_groups = np.asarray(face_groups)
        if face_groups.ndim not in (1, 2) or len(face_groups) != len(faces):
            raise ValueError('face_groups must have one entry per source triangle')
    if not len(faces):
        return world.copy(), indices.copy(), np.empty(0, dtype=np.uint32)
    boundary = _mesh_boundary_edges(faces)
    # A shell may be index-wise islands (raw GML) yet closed once welded;
    # the export contract applies to it all the same.
    closed = not boundary
    if boundary:
        from .mesh_validate import WELD_TOL_M, _edge_summary, weld_vertices
        _, Fw = weld_vertices(world, faces, WELD_TOL_M)
        _, counts, _, _, _ = _edge_summary(Fw)
        closed = not (counts == 1).any()
    center = world.min(axis=0) * .5 + world.max(axis=0) * .5
    v = world - center
    normals = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    areas = np.linalg.norm(normals, axis=1)
    if not np.isfinite(areas).all():
        raise ValueError('Mesh has non-finite triangles')
    if np.any(areas == 0):
        bad = np.flatnonzero(areas == 0)
        raise ValueError(f'Mesh has {len(bad)} zero-area triangle(s), first at vertices '
                         f'{np.round(world[faces[bad[0]]], 4).tolist()}')
    levels = np.unique(levels - center[2])
    levels = levels[(levels > v[:, 2].min() + _SLICE_HEIGHT_TOL_M)
                    & (levels < v[:, 2].max() - _SLICE_HEIGHT_TOL_M)]
    if not len(levels):
        return world.copy(), indices.copy(), np.arange(len(faces), dtype=np.uint32)
    # Vertices within float32 storage noise of a level (an earlier slice of
    # the same shell read back from USD) are put exactly on it, so the level
    # reuses that ring instead of cutting a hairline strip next to it.
    for z in levels:
        on_level = np.abs(v[:, 2] - z) < _SLICE_RING_SNAP_M
        if on_level.any():
            v = v.copy()
            for p in np.flatnonzero(on_level):
                v[p] = _snap_to_level(v[p], z, normals[(faces == p).any(axis=1)])
    regions = _coplanar_regions(
        v, faces, 1.0 - 1e-12, _SLICE_PLANE_TOL_M,
        face_groups=face_groups, closed=False, strict=True,
    )
    if regions is None:
        raise ValueError('Could not decompose the mesh into planar regions')
    points = [p.copy() for p in v]
    cuts = {}
    polygons, polygon_normals, polygon_sources = [], [], []
    face_batches, source_batches = [], []

    def edge_cut(a, b, level):
        key = (min(a, b), max(a, b), int(level))
        if key not in cuts:
            p, q = v[key[0]], v[key[1]]
            if tuple(p) > tuple(q):
                p, q = q, p
            z = levels[level]
            point = p + (z - p[2]) / (q[2] - p[2]) * (q - p)
            point[2] = z
            cuts[key] = len(points)
            points.append(point)
        return cuts[key]

    for root, normal in regions.normals.items():
        members = regions.members(root)
        region_v = v[np.unique(faces[members])]
        low, high = region_v[:, 2].min(), region_v[:, 2].max()
        active = np.flatnonzero((levels > low + _SLICE_HEIGHT_TOL_M)
                               & (levels < high - _SLICE_HEIGHT_TOL_M))
        if not len(active):
            face_batches.append(faces[members])
            source_batches.append(members)
            continue
        rings = _region_polygon(regions, root)
        if not rings:
            raise ValueError(f'Could not trace planar region {root}')
        horizontal = float(np.linalg.norm(normal[:2]))
        if horizontal == 0:
            raise ValueError(f'Planar region {root} has inconsistent elevation')
        tangent = np.array([-normal[1], normal[0], 0.0]) / horizontal
        origin = v[rings[0][0]]
        split_rings = []
        for ring in rings:
            split = []
            for a, b in zip(ring, ring[1:] + ring[:1]):
                split.append(a)
                z0, z1 = sorted((v[a, 2], v[b, 2]))
                cut_levels = np.flatnonzero((levels > z0 + _SLICE_HEIGHT_TOL_M)
                                           & (levels < z1 - _SLICE_HEIGHT_TOL_M))
                if v[a, 2] > v[b, 2]:
                    cut_levels = cut_levels[::-1]
                split.extend(edge_cut(a, b, level) for level in cut_levels)
            split_rings.append(split)
        ids = np.asarray(sorted({i for ring in split_rings for i in ring}), dtype=np.int64)
        xyz = np.asarray([points[i] for i in ids])
        uv = np.column_stack(((xyz - origin) @ tangent, (xyz[:, 2] - origin[2]) / horizontal))
        lookup = {int(i): uv[k] for k, i in enumerate(ids)}
        # A vertex where loops touch is on several rings: keep every place.
        boundaries: dict[int, list[tuple[list[int], int]]] = defaultdict(list)
        for ring in split_rings:
            for i, index in enumerate(ring):
                boundaries[index].append((ring, i))
        poly = Polygon([lookup[i] for i in split_rings[0]],
                       [[lookup[i] for i in ring] for ring in split_rings[1:]])
        if not poly.is_valid or poly.area == 0:
            raise ValueError(f'Invalid polygon for planar region {root}')
        tree = cKDTree(uv)
        heights = np.r_[poly.bounds[1], (levels[active] - origin[2]) / horizontal, poly.bounds[3]]
        covered_area = 0.0
        for z0, z1 in zip(heights, heights[1:]):
            pieces = [poly.intersection(box(poly.bounds[0] - 1, z0, poly.bounds[2] + 1, z1))]
            while pieces:
                piece = pieces.pop()
                if piece.is_empty:
                    continue
                if piece.geom_type != 'Polygon':
                    pieces.extend(getattr(piece, 'geoms', ()))
                    continue
                covered_area += piece.area
                polygons.append([_strip_ring_indices(piece.exterior.coords, ids, tree, lookup, boundaries)] +
                                [_strip_ring_indices(r.coords, ids, tree, lookup, boundaries) for r in piece.interiors])
                polygon_normals.append(normal)
                polygon_sources.append(members[0])
        if not np.isclose(covered_area, poly.area, rtol=1e-10, atol=1e-12):
            raise RuntimeError(f'Slicing did not cover planar region {root}')
    points = np.asarray(points, dtype=np.float64)
    if polygons:
        triangles, labels = _triangulate_polygons(points, polygons, polygon_normals)
        if len(np.unique(labels)) != len(polygons):
            raise RuntimeError('Triangulation did not produce every planar strip')
        face_batches.insert(0, triangles)
        source_batches.insert(0, np.asarray(polygon_sources, dtype=np.int64)[labels])
    triangles = np.concatenate(face_batches)
    parents = np.concatenate(source_batches).astype(np.uint32)
    if closed and cuts:
        # Cut vertices are artefacts of the slice, so they obey the export
        # contract's own rule: points closer than the near-duplicate
        # tolerance are one point. A cut within it of a source vertex snaps
        # onto that vertex (source geometry never moves); cuts within it of
        # each other (floor cuts on two edges a few mm apart) merge to their
        # mean; triangles collapsed by the merge are dropped. Exactly
        # coincident points (within the weld tolerance) on *different*
        # edges are left alone: they mirror source vertices the input keeps
        # deliberately distinct (a pinch column). (Closed inputs only: open
        # slices keep exact boundary bookkeeping.)
        from .mesh_validate import NEAR_TOL_M, WELD_TOL_M
        cut_ids = np.asarray(sorted(cuts.values()), dtype=np.int64)
        endpoints = {idx: (a, b) for (a, b, _), idx in cuts.items()}
        remap = np.arange(len(points))
        src_tree = cKDTree(v)
        dist, near = src_tree.query(points[cut_ids])
        snapped = np.zeros(len(cut_ids), dtype=bool)
        for k, idx in enumerate(cut_ids):
            if dist[k] >= NEAR_TOL_M:
                continue
            if dist[k] > WELD_TOL_M or int(near[k]) in endpoints[int(idx)]:
                remap[idx] = near[k]
                snapped[k] = True
        free = cut_ids[~snapped]
        if len(free) > 1:
            uf = _UnionFind(len(free))
            for a, b in cKDTree(points[free]).query_pairs(NEAR_TOL_M):
                if np.linalg.norm(points[free[a]] - points[free[b]]) > WELD_TOL_M:
                    uf.union(int(a), int(b))
            clusters: dict[int, list[int]] = defaultdict(list)
            for k in range(len(free)):
                clusters[uf.find(k)].append(k)
            for members_k in clusters.values():
                if len(members_k) > 1:
                    idxs = free[members_k]
                    points[idxs[0]] = points[idxs].mean(axis=0)
                    remap[idxs] = idxs[0]
        if np.any(remap != np.arange(len(points))):
            triangles = remap[triangles]
            valid = ((triangles[:, 0] != triangles[:, 1])
                     & (triangles[:, 1] != triangles[:, 2])
                     & (triangles[:, 2] != triangles[:, 0]))
            triangles = triangles[valid]
            parents = parents[valid]
    expected_boundary = set()
    for a, b in boundary:
        chain = [a] + [cuts[a, b, level] for level in range(len(levels)) if (a, b, level) in cuts] + [b]
        if v[a, 2] > v[b, 2]:
            chain[1:-1] = chain[1:-1][::-1]
        expected_boundary.update(tuple(sorted(edge)) for edge in zip(chain, chain[1:]))
    if not closed and _mesh_boundary_edges(triangles) != expected_boundary:
        raise RuntimeError('Planar slicing changed the source boundary topology')
    cross = np.cross(points[triangles[:, 1]] - points[triangles[:, 0]],
                     points[triangles[:, 2]] - points[triangles[:, 0]])
    if np.any(np.linalg.norm(cross, axis=1) == 0):
        raise RuntimeError('Planar triangulation produced a degenerate triangle')
    out_v, out_i = _compact_mesh(points, triangles)
    # The slicer must never add a defect class the input didn't have. The
    # export contract applies to closed shells; open inputs (boundary
    # surfaces) keep their boundary-preservation check only.
    if closed:
        from .mesh_validate import shell_defects
        keys = ('open_edges', 'overfull_edges', 'winding_conflicts',
                'zero_area_tris', 'duplicate_faces',
                'near_duplicate_vertex_pairs', 'bad_junctions', 't_junctions')
        out_defects = shell_defects(out_v + center, out_i)
        if any(out_defects[k] for k in keys):
            in_defects = shell_defects(world, faces)
            new_defects = {
                k: int(out_defects[k])
                for k in keys
                if out_defects[k] and not in_defects[k]
            }
            if new_defects:
                raise RuntimeError(f'Planar slicing produced defects: {new_defects}')
    return out_v + center, out_i, parents


_OVERLAP_AREA_EPS = 1e-6  # m^2


def _covering_face(ts, rows, rep, a2, polys, union, tol_m) -> Optional[int]:
    """Face of cluster *ts* whose group covers *union*, or ``None``.

    *rows* holds the group row of each face of *ts* and *polys* its in-plane
    polygon. *rep* is returned when its group covers the union to within
    *tol_m* of the outline, else the largest face of another group that does.
    """
    from shapely.ops import unary_union

    _, label = np.unique(rows.reshape(len(ts), -1), axis=0, return_inverse=True)
    label = label.reshape(-1)
    if (label == label[0]).all():
        return rep
    slack = tol_m * union.length
    order = [int(np.flatnonzero(ts == rep)[0])]
    order += [int(k) for k in np.argsort(-a2[ts], kind="stable") if ts[k] != rep]
    tried: set[int] = set()
    for k in order:
        g = int(label[k])
        if g in tried:
            continue
        tried.add(g)
        cover = unary_union([polys[m] for m in np.flatnonzero(label == g)]).buffer(0)
        if union.difference(cover).area <= slack:
            return int(ts[k])
    return None


def _corners_overlap(P2, fa, fb, a_in_b):
    """For triangle pairs sharing exactly one vertex: do their corners there overlap?

    *P2* holds 2-D vertex positions, *fa*/*fb* the two triangles of each pair
    and *a_in_b* marks the corner of *fa* that *fb* also has. Each corner is
    a wedge narrower than a half-turn; two such wedges with one apex have
    disjoint interiors exactly when a line along one of their four sides
    keeps them apart, and then the triangles meet only at the vertex (or
    along a side), with no common area. Degenerate (flat) corners report
    an overlap so that the caller measures them.
    """
    apex = fa[a_in_b]
    a_rest = fa[~a_in_b].reshape(-1, 2)
    b_in_a = (fb[:, :, None] == apex[:, None, None]).any(axis=2)
    b_rest = fb[~b_in_a].reshape(-1, 2)
    o = P2[apex]
    u1, u2 = P2[a_rest[:, 0]] - o, P2[a_rest[:, 1]] - o
    w1, w2 = P2[b_rest[:, 0]] - o, P2[b_rest[:, 1]] - o

    def cross(p, q):
        return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]

    sa, sb = cross(u1, u2), cross(w1, w2)
    apart = ((cross(u1, w1) * sa <= 0) & (cross(u1, w2) * sa <= 0)
             | (cross(u2, w1) * sa >= 0) & (cross(u2, w2) * sa >= 0)
             | (cross(w1, u1) * sb <= 0) & (cross(w1, u2) * sb <= 0)
             | (cross(w2, u1) * sb >= 0) & (cross(w2, u2) * sb >= 0))
    return ~apart | (sa == 0) | (sb == 0)


def dissolve_overlapping_coplanar(
    vertices: np.ndarray,
    faces: np.ndarray,
    parent: np.ndarray,
    tol_m: float,
    *,
    face_groups: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Union coplanar faces whose 2-D projections overlap and re-triangulate them.

    Surveyed models often carry a surface twice (e.g. a roof polygon and an
    identical ceiling polygon) with different triangulations; identical
    triples are caught by duplicate-face removal but the rest overlap without
    sharing a triangle. Each cluster of mutually overlapping coplanar faces is
    replaced by one triangulation of its union outline; boundary vertices snap
    back to existing mesh vertices within *tol_m*. With *face_groups* (one row
    per face) a cluster whose faces carry different rows is dissolved only
    when the faces of one group cover its whole outline, and every new face
    takes that group; otherwise the new faces could not each carry the right
    group, so the cluster is left as it is (counted in one log line). Returns
    ``(vertices, faces, parent, n_clusters)``.
    """
    import shapely
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    parent = np.asarray(parent, dtype=np.int64)
    if len(F) < 2:
        return V, F, parent, 0

    p0 = V[F[:, 0]]
    fn = np.cross(V[F[:, 1]] - p0, V[F[:, 2]] - p0)
    a2 = np.linalg.norm(fn, axis=1)
    ok = a2 > 0
    unit = np.zeros_like(fn)
    unit[ok] = fn[ok] / a2[ok, None]
    # Unsigned plane key so a folded (opposite-winding) copy joins its twin.
    dom = np.argmax(np.abs(unit), axis=1)
    sign = np.where(unit[np.arange(len(F)), dom] < 0, -1.0, 1.0)
    un = unit * sign[:, None]
    off = np.einsum("ij,ij->i", un, p0)
    key = np.column_stack([np.round(un / 2e-3).astype(np.int64), np.round(off / tol_m).astype(np.int64)])
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)

    uf = _UnionFind(len(F))
    n_overlap = 0
    # One sort groups the faces by plane key (ascending key, then face).
    grouped = np.argsort(inv, kind="stable")
    for members in np.split(grouped, np.flatnonzero(np.diff(inv[grouped])) + 1):
        members = members[ok[members]]
        if len(members) < 2:
            continue
        k = int(np.argmax(np.abs(un[members[0]])))
        i, j = _INPLANE[k]
        polys = shapely.polygons(V[F[members]][:, :, [i, j]])
        # Pairs whose bounding boxes meet; the exact intersects test is run
        # below only for faces without a common vertex, which always meet.
        a_idx, b_idx = STRtree(polys).query(polys)
        upper = a_idx < b_idx
        a_idx, b_idx = a_idx[upper], b_idx[upper]
        if len(a_idx):
            Fa, Fb = F[members[a_idx]], F[members[b_idx]]
            apart = ~(Fa[:, :, None] == Fb[:, None, :]).any(axis=(1, 2))
            if apart.any():
                meet = np.ones(len(a_idx), dtype=bool)
                meet[apart] = shapely.intersects(polys[a_idx[apart]], polys[b_idx[apart]])
                a_idx, b_idx = a_idx[meet], b_idx[meet]
        if not len(a_idx):
            continue
        # Faces sharing an edge overlap only when their apexes lie on the
        # same side of it (a fold or a doubled quad with the other diagonal);
        # the usual neighbour across an edge is skipped, which removes most
        # of the candidate pairs on large planar regions.
        Fa, Fb = F[members[a_idx]], F[members[b_idx]]
        in_b = (Fa[:, :, None] == Fb[:, None, :]).any(axis=2)   # (n,3): vertex of a in b
        shared = in_b.sum(axis=1)
        cand = shared < 2
        edge_pairs = np.flatnonzero(shared == 2)
        if len(edge_pairs):
            P2 = V[:, [i, j]]
            fa, fb, ib = Fa[edge_pairs], Fb[edge_pairs], in_b[edge_pairs]
            ia = (fb[:, :, None] == fa[:, None, :]).any(axis=2)
            e = fa[ib].reshape(-1, 2)
            ca, cb = fa[~ib], fb[~ia]
            d = P2[e[:, 1]] - P2[e[:, 0]]
            ra, rb = P2[ca] - P2[e[:, 0]], P2[cb] - P2[e[:, 0]]
            sa = d[:, 0] * ra[:, 1] - d[:, 1] * ra[:, 0]
            sb = d[:, 0] * rb[:, 1] - d[:, 1] * rb[:, 0]
            cand[edge_pairs] = sa * sb > 0
        # Faces sharing one vertex overlap only when their corners at that
        # vertex overlap; most neighbours around a vertex do not.
        vertex_pairs = np.flatnonzero(shared == 1)
        if len(vertex_pairs):
            cand[vertex_pairs] = _corners_overlap(
                V[:, [i, j]], Fa[vertex_pairs], Fb[vertex_pairs], in_b[vertex_pairs])
        a_idx, b_idx = a_idx[cand], b_idx[cand]
        if not len(a_idx):
            continue
        inter = shapely.area(shapely.intersection(polys[a_idx], polys[b_idx]))
        for a, b in zip(a_idx[inter > _OVERLAP_AREA_EPS], b_idx[inter > _OVERLAP_AREA_EPS]):
            uf.union(int(members[a]), int(members[b]))
            n_overlap += 1
    if not n_overlap:
        return V, F, parent, 0

    clusters: dict[int, list[int]] = defaultdict(list)
    for t in range(len(F)):
        clusters[uf.find(t)].append(t)
    clusters = {r: ts for r, ts in clusters.items() if len(ts) > 1}

    keep = np.ones(len(F), dtype=bool)
    new_V = [V]
    n_vertices = len(V)
    new_faces: list[np.ndarray] = []
    new_parent: list[np.ndarray] = []
    tree3 = cKDTree(V)
    n_mixed = 0
    for ts in clusters.values():
        ts = np.asarray(ts)
        rep = int(ts[np.argmax(a2[ts])])
        normal = unit[ts] * np.sign(np.einsum("ij,j->i", unit[ts], unit[rep]))[:, None]
        normal = (normal * a2[ts, None]).sum(axis=0)
        normal /= np.linalg.norm(normal)
        k = int(np.argmax(np.abs(normal)))
        i, j = _INPLANE[k]
        origin = p0[rep]
        polys = [Polygon(V[F[t]][:, [i, j]]) for t in ts]
        union = unary_union(polys).buffer(0)
        src = rep
        if face_groups is not None:
            src = _covering_face(ts, face_groups[ts], rep, a2, polys, union, tol_m)
            if src is None:
                n_mixed += 1
                continue
        geoms = list(union.geoms) if union.geom_type == "MultiPolygon" else [union]
        polygons: list[list[list[int]]] = []
        for geom in geoms:
            if geom.is_empty or geom.area <= _OVERLAP_AREA_EPS:
                continue
            rings = []
            for ring in (geom.exterior, *geom.interiors):
                coords = np.asarray(ring.coords)[:-1]
                ids = []
                for c in coords:
                    # Lift the 2-D point back onto the cluster plane.
                    pt = np.zeros(3)
                    pt[i], pt[j] = c
                    pt[k] = origin[k] - ((pt[i] - origin[i]) * normal[i] + (pt[j] - origin[j]) * normal[j]) / normal[k]
                    d, vid = tree3.query(pt)
                    if d > tol_m:
                        vid = n_vertices
                        new_V.append(pt[None, :])
                        n_vertices += 1
                    if not ids or ids[-1] != vid:
                        ids.append(int(vid))
                if len(ids) > 1 and ids[0] == ids[-1]:
                    ids.pop()
                if len(ids) >= 3:
                    rings.append(ids)
            if rings:
                polygons.append(rings)
        if not polygons:
            continue
        Vall = np.vstack(new_V)
        tris, _ = _triangulate_polygons(Vall, polygons, [normal] * len(polygons))
        if not len(tris):
            continue
        keep[ts] = False
        new_faces.append(tris)
        new_parent.append(np.full(len(tris), parent[src], dtype=np.int64))

    if n_mixed:
        logger.info(
            "dissolve: kept %d overlapping coplanar cluster(s) as they are: their "
            "faces carry different face groups and no one group covers the cluster",
            n_mixed,
        )
    Vall = np.vstack(new_V)
    F_out = np.vstack([F[keep], *new_faces]) if new_faces else F
    P_out = np.concatenate([parent[keep], *new_parent]) if new_faces else parent
    return Vall, F_out, P_out, len(new_faces)


def face_cleanliness_stats(
    vertices: np.ndarray,
    indices: np.ndarray,
    *,
    cos_tol: float = _COS_TOL,
    dist_tol_m: float = _DIST_TOL_M,
) -> dict[str, int]:
    """Measure triangulation cleanliness of a (closed-manifold) shell.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    actual = int(F.shape[0])
    reg = _coplanar_regions(V, F, cos_tol, dist_tol_m)
    if reg is None:
        return {
            "faces": 0,
            "steiner_faces": 0,
            "interior_verts": 0,
            "excess_tris": 0,
            "actual_tris": actual,
            "ok": 0,
        }

    faces = steiner_faces = interior_verts = 0
    for root in reg.normals:
        members = reg.labels == root
        region_verts = set(int(v) for v in F[members].reshape(-1))
        boundary_verts = set()
        for u, v in reg.boundary_halfedges(root):
            boundary_verts.add(u)
            boundary_verts.add(v)
        interior = len(region_verts - boundary_verts)
        faces += 1
        if interior > 0:
            steiner_faces += 1
            interior_verts += interior
    return {
        "faces": faces,
        "steiner_faces": steiner_faces,
        "interior_verts": interior_verts,
        "excess_tris": 2 * interior_verts,
        "actual_tris": actual,
        "ok": 1,
    }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter

import numpy as np

# Weld vertices closer than 5 cm.
BUILDING_WELD_TOL_M = 0.05


def cleanup_simple(
    vertices: np.ndarray,
    indices: np.ndarray,
    *,
    tol: float = 0.001,
):
    """Collapse nearby vertices, remove degenerate/duplicate triangles, compact."""
    import geometry_tools

    lut = geometry_tools.collapseVertices(vertices, tol)
    indices = lut[indices]
    indices, _ = geometry_tools.cleanupTriangleIndices(indices)
    lut = geometry_tools.compactIndices(indices)
    return vertices[lut], indices


def combine_meshes(vertices_list, indices_list):
    """Combine multiple meshes into one."""
    if not vertices_list:
        return np.array([], dtype=np.float64).reshape(0, 3), np.array([], dtype=np.uint32)

    out_indices = []
    offset = 0
    for v, i in zip(vertices_list, indices_list):
        out_indices.append(i + offset)
        offset += v.shape[0]

    return np.concatenate(vertices_list), np.concatenate(out_indices)


def cleanup_buildings(vertices: np.ndarray, indices: np.ndarray):
    """Building-shell cleanup: 5 cm weld + degen/duplicate triangle removal."""
    return cleanup_simple(vertices, indices, tol=BUILDING_WELD_TOL_M)


def manifold_defect_summary(indices: np.ndarray) -> dict[str, int]:
    """Classify why a shell isn't a closed 2-manifold.

    - ``open_edges``: edges used by exactly 1 face (gaps / unrepaired T-junctions).
    - ``over_edges``: edges used by >2 faces (surface interpenetration — a genuine
      construction defect that vertex-on-edge repair cannot fix).
    - ``dup_faces``: coincident (interior) faces still present.
    """
    flat = indices.astype(np.int64, copy=False).ravel()
    edges: Counter[frozenset[int]] = Counter()
    for i in range(0, flat.size, 3):
        a, b, c = int(flat[i]), int(flat[i + 1]), int(flat[i + 2])
        if a == b or b == c or c == a:
            continue
        edges[frozenset((a, b))] += 1
        edges[frozenset((b, c))] += 1
        edges[frozenset((c, a))] += 1
    open_edges = sum(1 for v in edges.values() if v == 1)
    over_edges = sum(1 for v in edges.values() if v > 2)
    return {
        "open_edges": open_edges,
        "over_edges": over_edges,
        "dup_faces": count_duplicate_faces(indices),
    }


def is_closed_manifold(indices: np.ndarray) -> bool:
    """True if every edge is shared by exactly two triangles (closed manifold)."""
    if indices.size < 3 or indices.size % 3 != 0:
        return False
    edges: Counter[frozenset[int]] = Counter()
    flat = indices.astype(np.int64, copy=False).ravel()
    for i in range(0, flat.size, 3):
        a, b, c = int(flat[i]), int(flat[i + 1]), int(flat[i + 2])
        if a == b or b == c or c == a:
            return False
        edges[frozenset((a, b))] += 1
        edges[frozenset((b, c))] += 1
        edges[frozenset((c, a))] += 1
    return bool(edges) and all(count == 2 for count in edges.values())


def has_bottom_cap(
    vertices: np.ndarray, indices: np.ndarray, *, atol: float = 1e-6
) -> bool:
    """True if at least one triangle lies on the mesh minimum-Z plane."""
    if vertices.size == 0 or indices.size < 3:
        return False
    z_min = float(vertices[:, 2].min())
    flat = indices.astype(np.int64, copy=False).ravel()
    for i in range(0, flat.size, 3):
        tri = flat[i : i + 3]
        if np.all(np.abs(vertices[tri, 2] - z_min) <= atol):
            return True
    return False


def count_degenerate_tris(vertices: np.ndarray, indices: np.ndarray) -> int:
    """Count tris with repeated indices or near-zero area."""
    if indices.size < 3 or indices.size % 3 != 0:
        return 0
    flat = indices.astype(np.int64, copy=False).ravel()
    bad = 0
    for i in range(0, flat.size, 3):
        a, b, c = int(flat[i]), int(flat[i + 1]), int(flat[i + 2])
        if a == b or b == c or c == a:
            bad += 1
            continue
        ab = vertices[b] - vertices[a]
        ac = vertices[c] - vertices[a]
        cross = np.cross(ab, ac)
        if float(np.dot(cross, cross)) <= 1e-18:
            bad += 1
    return bad


def count_duplicate_faces(indices: np.ndarray) -> int:
    """Count triangles that share the same vertex set as an earlier triangle.

    Coincident faces (including opposite-wound interior faces) collapse
    to the same unordered vertex triple. A watertight shell with no
    interior faces must report zero.
    """
    if indices.size < 3 or indices.size % 3 != 0:
        return 0
    flat = indices.astype(np.int64, copy=False).ravel()
    seen: set[frozenset[int]] = set()
    dup = 0
    for i in range(0, flat.size, 3):
        key = frozenset((int(flat[i]), int(flat[i + 1]), int(flat[i + 2])))
        if len(key) < 3:
            continue
        if key in seen:
            dup += 1
        else:
            seen.add(key)
    return dup


def count_near_duplicate_vertex_pairs(
    vertices: np.ndarray, *, tol_m: float = BUILDING_WELD_TOL_M
) -> int:
    """Count unordered vertex pairs closer than *tol_m* (exclusive of self)."""
    n = int(vertices.shape[0])
    if n < 2:
        return 0
    tol2 = tol_m * tol_m
    count = 0
    for i in range(n):
        d = vertices[i + 1 :] - vertices[i]
        if d.size == 0:
            break
        dist2 = np.einsum("ij,ij->i", d, d)
        # Strictly inside weld ball; welded meshes should have none.
        count += int(np.count_nonzero(dist2 < tol2))
    return count


def _indices_in_vertex_range(vertices: np.ndarray, indices: np.ndarray) -> bool:
    """True if *indices* are non-empty and all lie in ``[0, n)`` for *n* vertices."""
    n = int(vertices.shape[0])
    flat = indices.astype(np.int64, copy=False).ravel()
    return bool(flat.size) and int(flat.min()) >= 0 and int(flat.max()) < n


def validate_building_shell(
    vertices: np.ndarray,
    indices: np.ndarray,
    *,
    weld_tol_m: float = BUILDING_WELD_TOL_M,
) -> tuple[bool, list[str]]:
    """Return (ok, reasons) for LOD1 building-shell invariants after cleanup."""
    reasons: list[str] = []
    if vertices.size == 0 or indices.size < 3 or indices.size % 3 != 0:
        return False, ["empty_or_malformed"]
    if not _indices_in_vertex_range(vertices, indices):
        return False, ["empty_or_malformed"]

    if not is_closed_manifold(indices):
        reasons.append("non_manifold_or_open")
    if count_near_duplicate_vertex_pairs(vertices, tol_m=weld_tol_m) > 0:
        reasons.append("near_duplicate_vertices")
    if count_degenerate_tris(vertices, indices) > 0:
        reasons.append("degenerate_triangles")
    if not has_bottom_cap(vertices, indices):
        reasons.append("missing_bottom")

    return (len(reasons) == 0), reasons


def validate_watertight_shell(
    vertices: np.ndarray,
    indices: np.ndarray,
) -> tuple[bool, list[str]]:
    """Invariants for a composed (merged) building shell.

    Stricter than :func:`validate_building_shell`: additionally forbids
    coincident/interior faces, which the composed pipeline must never produce.

    Near-duplicate vertices and degenerate triangles are *not* rejected here.
    The 3D boolean keeps coincident-but-distinct vertices at pinch points
    (welding them would create a non-manifold edge); a truly unwelded mesh
    still shows up as open edges in :func:`is_closed_manifold`. Zero-area
    slivers do not break watertightness (every edge still bounds two faces)
    and rejecting them would force a worse per-part fallback.
    """
    reasons: list[str] = []
    if vertices.size == 0 or indices.size < 3 or indices.size % 3 != 0:
        return False, ["empty_or_malformed"]
    if not _indices_in_vertex_range(vertices, indices):
        return False, ["empty_or_malformed"]

    if not is_closed_manifold(indices):
        reasons.append("non_manifold_or_open")
    if count_duplicate_faces(indices) > 0:
        reasons.append("interior_or_duplicate_faces")
    if not has_bottom_cap(vertices, indices):
        reasons.append("missing_bottom")

    return (len(reasons) == 0), reasons

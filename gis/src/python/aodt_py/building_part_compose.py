# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np

from .mesh_utils import BUILDING_WELD_TOL_M, manifold_defect_summary
from .scene_data import BuildingCollection, BuildingMesh
from .shell_gate import GATE_KEYS

logger = logging.getLogger(__name__)

# Per-triangle roles emitted by building_compose.compose_buildings.
ROLE_WALL = 0
ROLE_ROOF = 1
ROLE_FLOOR = 2

# Post-union Manifold::Simplify tolerance (meters)
COMPOSE_SIMPLIFY_TOL_M = 0.0

# Re-triangulate each flat face of the merged shell from its own outline
COMPOSE_CLEAN_FACES = True

# Cross-part footprint snap (m). OSM footprint accuracy is decimetres and
# 5 cm is the project-wide building weld; unsnapped seams become fins and
# slivers in the boolean union.
SNAP_TOL_M = BUILDING_WELD_TOL_M

def recover_footprint(
    structure: dict,
) -> Optional[tuple[np.ndarray, list[np.ndarray], float, float]]:
    """Recover ``(outer_xy, holes_xy, base_z, top_z)`` from an osm3d prism.
    """
    verts = np.asarray(structure["polygon_vertices"], dtype=np.float64)
    rings = np.asarray(structure["polygon_rings"], dtype=np.int64).ravel()
    polys = np.asarray(structure["polygon_indices"], dtype=np.int64).ravel()

    if verts.ndim != 2 or verts.shape[0] < 3 or polys.size < 2:
        return None

    n_rings = int(polys[1])  # polys[0] == 0; bottom cap spans rings[0:n_rings]
    if n_rings < 1 or rings.size < n_rings + 1:
        return None

    base = float(verts[:, 2].min())
    top = float(verts[:, 2].max())
    if not (top > base):
        return None

    outer: Optional[np.ndarray] = None
    holes: list[np.ndarray] = []
    for i in range(n_rings):
        start = int(rings[i])
        end = int(rings[i + 1])
        ring = verts[start:end, :2]
        if ring.shape[0] < 3:
            if i == 0:
                return None  # unusable outer
            continue
        if i == 0:
            outer = ring
        else:
            holes.append(ring)

    if outer is None:
        return None
    return outer, holes, base, top


def _project(ring: np.ndarray, to_local: Callable) -> np.ndarray:
    """Project an (N,2) lon/lat ring to local meters as a fresh (N,2) array."""
    x, y = to_local.transform(ring[:, 0], ring[:, 1])
    return np.ascontiguousarray(np.stack([x, y], axis=1), dtype=np.float64)


def _outline_group_key(name: str) -> str:
    """``bldg_100_part_101`` → ``bldg_100``; standalone names unchanged."""
    marker = "_part_"
    if marker in name:
        return name.split(marker, 1)[0]
    return name


def _dedupe_ring(ring: np.ndarray) -> np.ndarray:
    """Drop consecutive duplicate vertices (including the last==first wrap)."""
    if len(ring) < 2:
        return ring
    keep = np.ones(len(ring), dtype=bool)
    keep[1:] = np.any(ring[1:] != ring[:-1], axis=1)
    ring = ring[keep]
    if len(ring) > 1 and np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
    return ring


def _ring_polygon_valid(outer: np.ndarray, holes: list[np.ndarray]) -> bool:
    """True when the ring set is a valid polygon with non-zero area."""
    from shapely.geometry import Polygon

    if len(outer) < 3:
        return False
    try:
        poly = Polygon(outer, [h for h in holes if len(h) >= 3])
    except (ValueError, TypeError):
        return False
    return bool(poly.is_valid) and poly.area > 0.0


def _snap_group_rings(
    g_outer: list[np.ndarray],
    g_holes: list[list[np.ndarray]],
) -> tuple[
    list[np.ndarray], list[list[np.ndarray]], list[int], int, int, int, bool
]:
    """Weld ring XY vertices across all parts of one outline group.

    Only points of different parts are welded: two vertices of one part
    (a thin wall between a courtyard and the street, a narrow notch) stay
    where they are, since there is no seam between them to close.
    Returns ``(outer, holes, keep, snapped, edge_snapped, removed,
    reverted)``: ``keep`` lists the local part indices whose outer ring
    survived; ``snapped`` counts vertices absorbed into a cluster;
    ``edge_snapped`` counts vertices moved onto another part's segment (the
    point is also inserted into that ring so the boolean sees exact
    coincidence rather than a sliver); ``removed`` counts consecutive
    duplicates dropped. The moved rings are re-validated: when a part whose
    rings were valid before the snap is invalid, degenerate or lost after
    it (a part narrower than the tolerance collapses onto its neighbour),
    the whole group is returned unsnapped, deduplicated only, with
    ``reverted`` True and the counts at zero.
    """
    from scipy.spatial import cKDTree

    from .mesh_validate import _UnionFind

    rings: list[np.ndarray] = []
    owners: list[tuple[int, int]] = []  # (part pos, hole idx; -1 = outer)
    for p, outer in enumerate(g_outer):
        rings.append(outer)
        owners.append((p, -1))
        for h, hole in enumerate(g_holes[p]):
            rings.append(hole)
            owners.append((p, h))

    allpts = np.vstack(rings) if rings else np.zeros((0, 2))
    point_part = np.repeat(
        np.asarray([p for p, _ in owners], dtype=np.int64),
        [len(ring) for ring in rings],
    )
    uf = _UnionFind(len(allpts))
    for a, b in cKDTree(allpts).query_pairs(SNAP_TOL_M):
        if point_part[a] != point_part[b]:
            uf.union(int(a), int(b))
    clusters: dict[int, list[int]] = {}
    for i in range(len(allpts)):
        clusters.setdefault(uf.find(i), []).append(i)
    snapped_pts = allpts.copy()
    n_snapped = 0
    for members in clusters.values():
        if len(members) > 1:
            snapped_pts[members] = allpts[members].mean(axis=0)
            n_snapped += len(members) - 1

    offset = 0
    snapped_rings: list[np.ndarray] = []
    for ring in rings:
        snapped_rings.append(snapped_pts[offset:offset + len(ring)].copy())
        offset += len(ring)

    # Vertex-to-edge pass: a vertex of one part closer than SNAP_TOL_M to
    # the interior of another part's segment is moved onto its projection,
    # and the projection is inserted into the other ring (sorted by t).
    insertions: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    n_edge = 0
    for ri, (p_owner, _) in enumerate(owners):
        ring = snapped_rings[ri]
        for vi in range(len(ring)):
            pt = ring[vi]
            best = None
            for rj, (q_owner, _) in enumerate(owners):
                if q_owner == p_owner:
                    continue
                other = snapped_rings[rj]
                for s in range(len(other)):
                    a = other[s]
                    b = other[(s + 1) % len(other)]
                    ab = b - a
                    l2 = float(ab @ ab)
                    if l2 == 0.0:
                        continue
                    t = float((pt - a) @ ab) / l2
                    if not (0.0 < t < 1.0):
                        continue
                    proj = a + t * ab
                    if (np.linalg.norm(pt - a) <= SNAP_TOL_M
                            or np.linalg.norm(pt - b) <= SNAP_TOL_M):
                        continue
                    d = float(np.linalg.norm(pt - proj))
                    if d >= SNAP_TOL_M:
                        continue
                    if best is None or d < best[0]:
                        best = (d, rj, s, t, proj)
            if best is not None:
                _, rj, s, t, proj = best
                ring[vi] = proj
                insertions.setdefault(rj, []).append((s, t, proj.copy()))
                n_edge += 1
    for rj, ins in insertions.items():
        per_seg: dict[int, list[tuple[float, np.ndarray]]] = {}
        for s, t, proj in ins:
            per_seg.setdefault(s, []).append((t, proj))
        ring = snapped_rings[rj]
        out: list[np.ndarray] = []
        for s in range(len(ring)):
            out.append(ring[s])
            for _, proj in sorted(per_seg.get(s, []), key=lambda x: x[0]):
                out.append(proj)
        snapped_rings[rj] = np.asarray(out, dtype=np.float64)

    out_outer: list[Optional[np.ndarray]] = [None] * len(g_outer)
    out_holes: list[list[np.ndarray]] = [[] for _ in g_outer]
    n_removed = 0
    for ring, (p, h) in zip(snapped_rings, owners):
        n = len(ring)
        deduped = _dedupe_ring(ring)
        n_removed += n - len(deduped)
        if len(deduped) < 3:
            continue
        if h == -1:
            out_outer[p] = deduped
        else:
            out_holes[p].append(deduped)

    keep = [p for p in range(len(g_outer)) if out_outer[p] is not None]

    # Re-validate what the snap moved: a part that was a valid polygon
    # before and is not one after (or vanished) means the move produced a
    # self-intersection or a collapse, so the group keeps its original rings.
    if n_snapped or n_edge:
        for p, outer in enumerate(g_outer):
            if not _ring_polygon_valid(outer, g_holes[p]):
                continue
            moved = out_outer[p]
            if moved is None or not _ring_polygon_valid(moved, out_holes[p]):
                orig_outer = [_dedupe_ring(o) for o in g_outer]
                orig_keep = [
                    q for q, o in enumerate(orig_outer) if len(o) >= 3
                ]
                return (
                    [orig_outer[q] for q in orig_keep],
                    [
                        [_dedupe_ring(h) for h in g_holes[q]
                         if len(_dedupe_ring(h)) >= 3]
                        for q in orig_keep
                    ],
                    orig_keep,
                    0,
                    0,
                    0,
                    True,
                )
    return (
        [out_outer[p] for p in keep],
        [out_holes[p] for p in keep],
        keep,
        n_snapped,
        n_edge,
        n_removed,
        False,
    )


def compose_osm_buildings(
    raw: dict,
    to_local,
    *,
    weld_tol_m: float = BUILDING_WELD_TOL_M,
    name_prefix: str = "osm3d_bldg",
) -> BuildingCollection:
    """Compose ``osm3d.load_osm`` output into watertight shells per OSM outline.

    ``to_local`` maps EPSG:4326 → local meters (``pyproj.Transformer``-compatible).
    """
    import building_compose  # lazy: pure-Python helpers stay importable

    part_names: list[str] = []
    part_outer: list[np.ndarray] = []
    part_holes: list[list[np.ndarray]] = []
    part_base: list[float] = []
    part_top: list[float] = []

    skipped_parts = 0
    for name, structure in raw.items():
        recovered = recover_footprint(structure)
        if recovered is None:
            skipped_parts += 1
            logger.debug("compose: skipping unusable part %s", name)
            continue
        outer, holes, base, top = recovered
        part_names.append(name)
        part_outer.append(_project(outer, to_local))
        part_holes.append([_project(h, to_local) for h in holes])
        part_base.append(base)
        part_top.append(top)

    collection = BuildingCollection()
    if not part_outer:
        logger.warning("compose: no usable building parts")
        return collection

    base_arr = np.asarray(part_base, dtype=np.float64)
    top_arr = np.asarray(part_top, dtype=np.float64)

    groups: dict[str, list[int]] = {}
    group_order: list[str] = []
    for idx, name in enumerate(part_names):
        key = _outline_group_key(name)
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append(idx)

    fallback_shells = 0
    fallback_clusters = 0
    split_shells = 0
    repaired_shells = 0
    residual_shells = 0
    residual_reasons: dict[str, int] = {}
    gate_rejections = 0
    gate_reasons: dict[str, int] = {}
    full_clean_shells = 0
    partial_shells = 0
    faces_clean = 0
    faces_raw = 0
    shell_i = 0

    for gkey in group_order:
        idxs = groups[gkey]
        g_outer = [part_outer[i] for i in idxs]
        g_holes = [part_holes[i] for i in idxs]
        g_base = base_arr[idxs]
        g_top = top_arr[idxs]

        (g_outer, g_holes, keep, n_snapped, n_edge, n_removed, reverted) = (
            _snap_group_rings(g_outer, g_holes)
        )
        if reverted:
            logger.warning(
                "compose: group %s kept its original rings: snapping a vertex "
                "within %.3f m onto a neighbouring part made a part invalid",
                gkey, SNAP_TOL_M,
            )
        if n_snapped or n_edge or n_removed:
            logger.debug(
                "compose: group %s welded %d ring vertices, snapped %d to "
                "edges, removed %d consecutive duplicates",
                gkey, n_snapped, n_edge, n_removed,
            )
        dropped = len(idxs) - len(keep)
        if dropped:
            skipped_parts += dropped
            logger.debug(
                "compose: group %s dropped %d part(s) with degenerate outer ring",
                gkey, dropped,
            )
        if not keep:
            continue
        idxs = [idxs[p] for p in keep]
        g_base = g_base[keep]
        g_top = g_top[keep]

        clusters = building_compose.compose_buildings(
            g_outer,
            g_holes,
            g_base,
            g_top,
            weld_tol_m,
            simplify_tol_m=COMPOSE_SIMPLIFY_TOL_M,
        )

        for cluster in clusters:
            shells, reasons, stats, info = _finalize_shell(cluster)
            if shells is not None:
                if info.get("repaired"):
                    repaired_shells += 1
                if stats is not None:
                    faces_clean += stats["faces_clean"]
                    faces_raw += stats["faces_raw"]
                    if stats["faces_raw"] == 0:
                        full_clean_shells += 1
                    else:
                        partial_shells += 1
                split_shells += len(shells) - 1
                for vertices, indices in shells:
                    collection.add(
                        BuildingMesh(
                            name=f"{name_prefix}_{shell_i:06d}",
                            vertices=vertices,
                            indices=indices,
                            contract=dict(info["contract"]),
                        )
                    )
                    shell_i += 1
                continue

            best_d = info.get("best_defects")
            has_hole = info.get("empty") or (
                best_d is not None and best_d["open_edges"] > 0
            )
            if not has_hole:
                # Never explode a merged building into overlapping prisms:
                # accept the best candidate and log its residual defects.
                bv, bi, bstats = info["best"]
                residual = {
                    k: int(best_d[k])
                    for k in (*GATE_KEYS, "components")
                    if best_d[k]
                }
                residual_shells += 1
                for k, v in residual.items():
                    residual_reasons[k] = residual_reasons.get(k, 0) + v
                local_ids = np.asarray(cluster.get("part_ids", []), dtype=np.int64)
                logger.warning(
                    "compose: group %s cluster (%d parts) accepted with "
                    "residual defects (%s)",
                    gkey,
                    local_ids.size,
                    ", ".join(f"{k}={v}" for k, v in sorted(residual.items())),
                )
                if bstats is not None:
                    faces_clean += bstats["faces_clean"]
                    faces_raw += bstats["faces_raw"]
                    if bstats["faces_raw"] == 0:
                        full_clean_shells += 1
                    else:
                        partial_shells += 1
                collection.add(
                    BuildingMesh(
                        name=f"{name_prefix}_{shell_i:06d}",
                        vertices=bv,
                        indices=bi,
                        contract=dict(info["contract"]),
                    )
                )
                shell_i += 1
                continue

            gate_rejections += 1
            for r in reasons:
                gate_reasons[r] = gate_reasons.get(r, 0) + 1
            local_ids = np.asarray(cluster.get("part_ids", []), dtype=np.int64)
            fallback_clusters += 1
            logger.warning(
                "compose: group %s cluster (%d parts) not watertight (%s); "
                "emitting parts individually",
                gkey,
                local_ids.size,
                ", ".join(reasons) or "unknown",
            )
            for lid in local_ids:
                single = building_compose.compose_buildings(
                    [g_outer[int(lid)]],
                    [g_holes[int(lid)]],
                    g_base[int(lid) : int(lid) + 1],
                    g_top[int(lid) : int(lid) + 1],
                    weld_tol_m,
                    simplify_tol_m=COMPOSE_SIMPLIFY_TOL_M,
                )
                for j, sub in enumerate(single):
                    sub_shells, sub_reasons, sub_stats, sub_info = (
                        _finalize_shell(sub)
                    )
                    if sub_shells is None:
                        best_d = sub_info.get("best_defects")
                        has_hole = (
                            sub_info.get("empty")
                            or best_d is None
                            or best_d["open_edges"] > 0
                        )
                        if has_hole:
                            logger.warning(
                                "compose: group %s part %d failed export gate "
                                "(%s); skipping",
                                gkey,
                                int(lid),
                                ", ".join(sub_reasons) or "unknown",
                            )
                            continue
                        bv, bi, bstats = sub_info["best"]
                        sub_shells = [(bv, bi)]
                        sub_stats = bstats
                        residual_shells += 1
                        residual = {
                            k: int(best_d[k])
                            for k in (*GATE_KEYS, "components")
                            if best_d[k]
                        }
                        for k, v in residual.items():
                            residual_reasons[k] = residual_reasons.get(k, 0) + v
                        logger.warning(
                            "compose: group %s part %d accepted with residual "
                            "defects (%s)",
                            gkey,
                            int(lid),
                            ", ".join(
                                f"{k}={v}" for k, v in sorted(residual.items())
                            ),
                        )
                    if sub_info.get("repaired"):
                        repaired_shells += 1
                    if sub_stats is not None:
                        faces_clean += sub_stats["faces_clean"]
                        faces_raw += sub_stats["faces_raw"]
                    global_pid = idxs[int(lid)]
                    for vertices, indices in sub_shells:
                        collection.add(
                            BuildingMesh(
                                name=(
                                    f"{name_prefix}_{shell_i:06d}"
                                    f"_p{global_pid:04d}_{j}"
                                ),
                                vertices=vertices,
                                indices=indices,
                                contract=dict(sub_info["contract"]),
                            )
                        )
                        fallback_shells += 1
                        shell_i += 1

    top_reasons = sorted(gate_reasons.items(), key=lambda kv: -kv[1])[:5]
    top_residual = sorted(residual_reasons.items(), key=lambda kv: -kv[1])[:5]
    logger.info(
        "compose: %d shells from %d parts in %d outline groups "
        "(%d parts skipped, %d clusters un-merged -> %d fallback prisms, "
        "%d split shells, %d via repair, %d accepted with residual "
        "defects%s, %d gate rejections%s)",
        len(collection),
        len(part_outer),
        len(group_order),
        skipped_parts,
        fallback_clusters,
        fallback_shells,
        split_shells,
        repaired_shells,
        residual_shells,
        " residual: " + ", ".join(f"{k}x{v}" for k, v in top_residual)
        if top_residual else "",
        gate_rejections,
        " top: " + ", ".join(f"{k}x{v}" for k, v in top_reasons)
        if top_reasons else "",
    )
    total_faces = faces_clean + faces_raw
    clean_pct = (100.0 * faces_clean / total_faces) if total_faces else 0.0
    logger.info(
        "compose: clean-faces %s -- %d/%d shells fully clean (%d partial); "
        "faces %d/%d clean (%.1f%%), %d kept raw",
        "on" if COMPOSE_CLEAN_FACES else "off",
        full_clean_shells,
        full_clean_shells + partial_shells,
        partial_shells,
        faces_clean,
        total_faces,
        clean_pct,
        faces_raw,
    )
    return collection


def _finalize_shell(cluster: dict):
    """Gate one composed cluster to the export contract; clean its faces.

    Thin wrapper over :func:`aodt_py.shell_gate.gate_shell`. Returns
    ``(shells, reasons, stats, info)``. ``shells`` is a list of
    ``(vertices, indices)`` (more than one when a merged cluster splits
    into disjoint shells) or ``None`` when no candidate passes the gate;
    ``info`` then carries ``empty``, the ``best`` candidate and its
    ``defects`` for the caller's accept-with-residual/fallback decision.
    ``info["contract"]`` is the record to store on the emitted buildings.
    """
    from .shell_gate import gate_shell

    triangles = np.asarray(cluster["triangles"], dtype=np.uint32)
    if triangles.size == 0:
        return None, ["empty"], None, {"empty": True}
    vertices = np.asarray(cluster["vertices"], dtype=np.float64)
    indices = triangles.reshape(-1).astype(np.uint32)

    res = gate_shell(vertices, indices, retriangulate=COMPOSE_CLEAN_FACES)
    info = {"repaired": res.repaired, "contract": res.contract()}
    if res.status in ("clean", "repaired", "split"):
        return [(v, i) for v, i, _ in res.shells], [], res.stats, info
    summary = manifold_defect_summary(indices)
    reasons = [
        *res.reasons,
        "defects[open={open_edges},over={over_edges},dup={dup_faces}]".format(**summary),
    ]
    bv, bi, _ = res.shells[0]
    info.update(best=(bv, bi, res.stats), best_defects=res.defects, best_repaired=res.repaired)
    return None, reasons, res.stats, info

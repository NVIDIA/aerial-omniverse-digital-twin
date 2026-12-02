# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit building meshes in an AODT USD for near-duplicate skins and overlapping triangles.

Per building (exterior and interior scopes):
  distinct vertices, vertex pairs closer than 1 mm and at 1-3 mm, open and
  overfull edges after welding coincident points, shell count, exact duplicate
  triangles, and coplanar triangle pairs that overlap in area.

Across meshes:
  exterior triangles of different buildings on the same plane with overlapping
  footprint (shared walls), parallel planes offset by less than 3 mm with
  overlapping footprint (shifted skins), exterior versus interior overlap of the
  same building, and exterior faces coplanar with the ground plane.

Usage
-----
    python audit_mesh_geometry.py scene.usd --out audit.json
    python audit_mesh_geometry.py scene.usd --out audit.json --limit 200
    python audit_mesh_geometry.py scene.usd --probe osm3d_bldg_000002
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.strtree import STRtree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "python"))
from aodt_py import mesh_validate

# Overlap area (m^2) below which two coplanar triangles are considered merely touching.
AREA_EPS = 1e-8
# Vertices are welded after rounding to this many decimals (metres).
WELD_DECIMALS = 6
INPLANE = {0: (1, 2), 1: (2, 0), 2: (0, 1)}


def load(prim, cache, unit):
    mesh = UsdGeom.Mesh(prim)
    P = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    T = np.asarray(cache.GetLocalToWorldTransform(prim))
    P = (np.column_stack([P, np.ones(len(P))]) @ T)[:, :3] * unit
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if np.all(counts == 3):
        return P, idx.reshape(-1, 3)
    F, o = [], 0
    for c in counts:
        f = idx[o:o + c]
        o += c
        F.extend((f[0], f[k], f[k + 1]) for k in range(1, c - 1))
    return P, np.asarray(F)


def weld(P, F):
    used = np.unique(F)
    distinct, inv = np.unique(np.round(P[used], WELD_DECIMALS), axis=0, return_inverse=True)
    remap = np.empty(len(P), dtype=np.int64)
    remap[used] = inv.reshape(-1)
    return distinct, remap[F]


def plane_keys(P, F):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    n = n / np.where(a > 0, a, 1)[:, None]
    s = np.where(n[:, 2] != 0, np.sign(n[:, 2]), np.where(n[:, 1] != 0, np.sign(n[:, 1]), np.sign(n[:, 0])))
    nn = n * s[:, None]
    off = np.einsum('ij,ij->i', nn, P[F[:, 0]])
    return n, a * 0.5, nn, off


def plane_group_key(nn, off):
    return (tuple(np.round(nn, 5)), round(float(off), 4))


def tri2d(P, F, nn):
    i, j = INPLANE[int(np.argmax(np.abs(nn)))]
    return [Polygon(P[f][:, [i, j]]) for f in F]


def overlap_pairs(polys_a, polys_b=None, skip=None):
    """Return (pairs, area) of polygons overlapping by more than AREA_EPS."""
    same = polys_b is None
    other = polys_a if same else polys_b
    # degenerate (zero-area / self-touching) triangles make GEOS intersection raise;
    # they are reported by the sliver check, not here
    usable = np.fromiter((not p.is_empty and p.is_valid for p in other), dtype=bool, count=len(other))
    tree = STRtree(other)
    pairs, area = [], 0.0
    for a, pa in enumerate(polys_a):
        if pa.is_empty or not pa.is_valid:
            continue
        for b in tree.query(pa):
            b = int(b)
            if not usable[b] or (same and b <= a):
                continue
            if skip is not None and skip(a, b):
                continue
            inter = pa.intersection(other[b]).area
            if inter > AREA_EPS:
                pairs.append((a, b))
                area += inter
    return pairs, area


def shell_count(Fw):
    parent = np.arange(len(Fw))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    e2t = defaultdict(list)
    for t, tri in enumerate(Fw):
        for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e2t[(min(u, v), max(u, v))].append(t)
    for ts in e2t.values():
        for t in ts[1:]:
            ra, rb = find(ts[0]), find(t)
            if ra != rb:
                parent[ra] = rb
    return len({find(t) for t in range(len(Fw))}), e2t


SLIVER_AREA_M2 = 1e-4        # 1 cm^2
SLIVER_MIN_ANGLE_DEG = 1.0
SLIVER_ASPECT = 100.0        # longest edge / height
COPLANAR_TOL_M = 5e-3        # source precision within which a face should be flat
COPLANAR_COS = np.cos(np.radians(0.5))


def _lumpy_faces(Pw, Fw, unit, a2):
    """Faces (coplanar within COPLANAR_TOL_M / 0.5 deg) whose plane residual
    exceeds the weld tolerance: flat in the source's eyes, lumpy in the EM's."""
    from aodt_py.mesh_coplanar import _coplanar_regions
    reg = _coplanar_regions(Pw, Fw, COPLANAR_COS, COPLANAR_TOL_M, closed=False)
    if reg is None:
        return -1, -1.0, -1
    lumpy, worst = 0, 0.0
    for root, normal in reg.normals.items():
        members = np.flatnonzero(reg.labels == root)
        pts = Pw[np.unique(Fw[members])]
        d = (pts - pts.mean(axis=0)) @ normal
        resid = float(d.max() - d.min())
        worst = max(worst, resid)
        if resid > mesh_validate.WELD_TOL_M:
            lumpy += 1
    return lumpy, worst * 1000.0, len(reg.normals)


def _skins_within(P, F, nn, off):
    """Triangle pairs of one mesh on parallel planes 0 < d < 3 mm apart with overlapping footprint."""
    by_normal = defaultdict(list)
    for t in range(len(F)):
        by_normal[tuple(np.round(nn[t], 5))].append(t)
    pairs = 0
    for key, ts in by_normal.items():
        if len(ts) < 2:
            continue
        ts = sorted(ts, key=lambda t: off[t])
        offs = np.array([off[t] for t in ts])
        i, j = INPLANE[int(np.argmax(np.abs(np.array(key))))]
        start = 0
        for end in range(1, len(ts) + 1):
            if end < len(ts) and offs[end] - offs[end - 1] <= 3e-3:
                continue
            chunk = ts[start:end]
            start = end
            if len(chunk) < 2 or offs[chunk and end - 1] - off[chunk[0]] < 1e-6:
                continue
            polys = [Polygon(P[F[t]][:, [i, j]]) for t in chunk]
            found, _ = overlap_pairs(polys, skip=lambda a, b, c=chunk: abs(off[c[a]] - off[c[b]]) < 1e-6)
            pairs += len(found)
    return pairs


def audit_mesh(P, F):
    distinct, Fw = weld(P, F)
    tree = cKDTree(distinct)
    lt1 = tree.query_pairs(1e-3)
    lt3 = tree.query_pairs(3e-3) - lt1
    defects = mesh_validate.shell_defects(P, F)
    n, area, nn, off = plane_keys(P, F)
    groups = defaultdict(list)
    for t in range(len(F)):
        groups[plane_group_key(nn[t], off[t])].append(t)
    tri_sets = [frozenset(f) for f in Fw]
    ov_pairs, ov_area = 0, 0.0
    for ts in groups.values():
        if len(ts) < 2:
            continue
        ts = np.asarray(ts)
        pairs, a = overlap_pairs(tri2d(P, F[ts], nn[ts[0]]),
                                 skip=lambda i, j, ts=ts: tri_sets[ts[i]] == tri_sets[ts[j]])
        ov_pairs += len(pairs)
        ov_area += a
    # Vertical-junction count on the same welded topology shell_defects used.
    Pw, Fw2 = mesh_validate.weld_vertices(P, F, mesh_validate.WELD_TOL_M)
    undirected, _ = mesh_validate._edge_tables(Fw2)
    cross = np.cross(Pw[Fw2[:, 1]] - Pw[Fw2[:, 0]], Pw[Fw2[:, 2]] - Pw[Fw2[:, 0]])
    a2 = np.linalg.norm(cross, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        unit = cross / np.where(a2 > 0, a2, 1)[:, None]
    junctions = mesh_validate._junction_normal_changes(Pw, Fw2, unit, a2 * 0.5, undirected)
    # Slivers: tiny area, tiny angle, or extreme aspect (longest edge / height).
    Pt = P[F]
    e = np.stack([np.linalg.norm(Pt[:, 1] - Pt[:, 0], axis=1),
                  np.linalg.norm(Pt[:, 2] - Pt[:, 1], axis=1),
                  np.linalg.norm(Pt[:, 0] - Pt[:, 2], axis=1)], axis=1)
    longest = e.max(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        height = np.where(longest > 0, 2 * area / np.where(longest > 0, longest, 1), 0.0)
        aspect = np.where(height > 0, longest / np.where(height > 0, height, 1), np.inf)
        cosines = np.stack([
            np.einsum('ij,ij->i', Pt[:, 1] - Pt[:, 0], Pt[:, 2] - Pt[:, 0]) / (e[:, 0] * e[:, 2]),
            np.einsum('ij,ij->i', Pt[:, 0] - Pt[:, 1], Pt[:, 2] - Pt[:, 1]) / (e[:, 0] * e[:, 1]),
            np.einsum('ij,ij->i', Pt[:, 0] - Pt[:, 2], Pt[:, 1] - Pt[:, 2]) / (e[:, 2] * e[:, 1])], axis=1)
    min_angle = np.degrees(np.arccos(np.clip(np.nan_to_num(cosines, nan=1.0), -1, 1))).min(axis=1)
    nonzero = area > 0
    sliver_area = int(((area < SLIVER_AREA_M2) & nonzero).sum())
    sliver_angle = int(((min_angle < SLIVER_MIN_ANGLE_DEG) & nonzero).sum())
    sliver_aspect = int(((aspect > SLIVER_ASPECT) & nonzero).sum())
    sliver_any = int((((area < SLIVER_AREA_M2) | (min_angle < SLIVER_MIN_ANGLE_DEG)
                       | (aspect > SLIVER_ASPECT)) & nonzero).sum())

    # Lumpy faces: faces that are coplanar within the source tolerance but not
    # exactly (plane residual between the weld and the coplanarity tolerance).
    lumpy_faces, lumpy_max_mm, n_faces = _lumpy_faces(Pw, Fw2, unit, a2)

    # Skins within one mesh: parallel planes < 3 mm apart with overlapping footprint.
    skin_pairs = _skins_within(P, F, nn, off)

    # Drift split by edge direction (vertical vs horizontal/other), contract threshold.
    drift = [(j, v) for j, v in junctions if j < mesh_validate.CREASE_DEG]
    drift_v = int(sum(1 for j, v in drift if v and j > mesh_validate.JUNCTION_DEG))
    drift_h = int(sum(1 for j, v in drift if not v and j > mesh_validate.JUNCTION_DEG))

    row = {
        'junctions': defects['junctions'],
        'junctions_vertical': int(sum(v for _, v in junctions)),
        'junction_max_normal_deg': defects['max_junction_deg'],
        'junctions_gt_0p01deg': defects['bad_junctions'],
        'drift_gt_0p05deg_vertical': drift_v, 'drift_gt_0p05deg_horizontal': drift_h,
        'max_drift_deg': defects['max_drift_deg'],
        'sliver_area': sliver_area, 'sliver_angle': sliver_angle, 'sliver_aspect': sliver_aspect,
        'sliver_any': sliver_any,
        'faces': n_faces, 'lumpy_faces': lumpy_faces, 'lumpy_max_mm': lumpy_max_mm,
        'skin_pairs_within': skin_pairs,
        'tris': int(len(F)), 'points': int(len(P)), 'distinct_vertices': int(len(distinct)),
        'pairs_lt_1mm': len(lt1), 'pairs_1_3mm': len(lt3),
        'open_edges': defects['open_edges'], 'overfull_edges': defects['overfull_edges'],
        't_junctions': defects['t_junctions'],
        'shells': defects['components'], 'exact_dup_tris': defects['duplicate_faces'],
        'zero_area_tris': defects['zero_area_tris'],
        'coplanar_overlap_pairs': ov_pairs, 'coplanar_overlap_area_m2': ov_area,
    }
    return row, (n, area, nn, off)


def probe(P, F, label):
    """Print the offending vertices/edges of one mesh in detail."""
    distinct, Fw = weld(P, F)
    print(f'== {label}: {len(P)} pts ({len(distinct)} distinct), {len(F)} tris, '
          f'z {P[:, 2].min():.3f}..{P[:, 2].max():.3f}')
    tree = cKDTree(distinct)
    n, _, _, _ = plane_keys(P, F)
    v2t = defaultdict(list)
    for t, tri in enumerate(Fw):
        for v in tri:
            v2t[int(v)].append(t)
    for a, b in sorted(tree.query_pairs(3e-3))[:15]:
        print('  near pair', np.round(distinct[a], 4), np.round(distinct[b], 4),
              f'dist {np.linalg.norm(distinct[a] - distinct[b]) * 1000:.3f} mm')
        for v in (a, b):
            normals = sorted({tuple(np.round(n[t], 3)) for t in v2t[v]})
            print(f'     vertex {v}: {len(v2t[v])} tris, face normals {normals}')
    _, e2t = shell_count(Fw)
    _, area, _, _ = plane_keys(P, F)
    for t in np.flatnonzero(area == 0):
        tri = Fw[t]
        print('  zero-area tri', t, np.round(P[F[t]], 4).tolist())
        for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            others = [o for o in e2t[(min(u, v), max(u, v))] if o != t]
            print('     edge', (int(u), int(v)), 'shared with', others,
                  [np.round(n[o], 3).tolist() for o in others])
    for e, ts in e2t.items():
        if len(ts) > 2:
            print('  overfull edge', np.round(distinct[e[0]], 3), np.round(distinct[e[1]], 3), 'tris', ts)
            for t in ts:
                n = np.cross(P[F[t, 1]] - P[F[t, 0]], P[F[t, 2]] - P[F[t, 0]])
                n /= np.linalg.norm(n)
                print('     tri', t, np.round(P[F[t]], 3).tolist(), 'n', np.round(n, 3))


def summarize(rows):
    R = list(rows.values())
    if not R:
        return {}
    keys = ['pairs_lt_1mm', 'pairs_1_3mm', 'open_edges', 'overfull_edges',
            'exact_dup_tris', 'zero_area_tris', 'coplanar_overlap_pairs',
            't_junctions', 'sliver_area', 'sliver_angle', 'sliver_aspect', 'sliver_any',
            'lumpy_faces', 'skin_pairs_within',
            'drift_gt_0p05deg_vertical', 'drift_gt_0p05deg_horizontal']
    s = {k: {'total': int(sum(max(r[k], 0) for r in R)), 'buildings_affected': int(sum(r[k] > 0 for r in R))}
         for k in keys}
    s['lumpy_unmeasured'] = int(sum(r['lumpy_faces'] < 0 for r in R))
    s['coplanar_overlap_area_m2'] = float(sum(r['coplanar_overlap_area_m2'] for r in R))
    s['shells_gt_1'] = int(sum(r['shells'] > 1 for r in R))
    s['buildings'] = len(R)
    s['tris'] = int(sum(r['tris'] for r in R))
    s['unused_points'] = int(sum(r['points'] - r['distinct_vertices'] for r in R))
    s['junctions'] = int(sum(r['junctions'] for r in R))
    s['junctions_vertical'] = int(sum(r['junctions_vertical'] for r in R))
    s['junctions_gt_0p01deg'] = {'total': int(sum(r['junctions_gt_0p01deg'] for r in R)),
                                 'buildings_affected': int(sum(r['junctions_gt_0p01deg'] > 0 for r in R))}
    s['junction_max_normal_deg'] = float(max(r['junction_max_normal_deg'] for r in R))
    s['max_drift_deg'] = float(max(r['max_drift_deg'] for r in R))
    s['lumpy_max_mm'] = float(max(r['lumpy_max_mm'] for r in R))
    s['faces'] = int(sum(max(r['faces'], 0) for r in R))
    for k in ('pairs_lt_1mm', 'pairs_1_3mm', 'coplanar_overlap_pairs', 'overfull_edges', 'junction_max_normal_deg'):
        s['worst_' + k] = [x for x in sorted(((r[k], nm) for nm, r in rows.items()), reverse=True)[:5] if x[0] > 0]
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('usd')
    ap.add_argument('--out', help='JSON report path (per-building rows included)')
    ap.add_argument('--limit', type=int, help='Only audit the first N buildings (sorted by name)')
    ap.add_argument('--probe', help='Print details for one building name and exit')
    args = ap.parse_args()

    t0 = time.time()
    stage = Usd.Stage.Open(args.usd)
    unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    cache = UsdGeom.XformCache()
    prims = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    scopes = {'exterior': {}, 'interior': {}}
    for p in prims:
        s = str(p.GetPath())
        for sc in scopes:
            if f'/buildings/{sc}/' in s:
                scopes[sc][p.GetName()] = p

    if args.probe:
        for sc in scopes:
            prim = scopes[sc].get(args.probe)
            if prim is not None:
                probe(*load(prim, cache, unit), f'{sc}/{args.probe}')
        return

    ground_z = None
    ground_mesh = None
    ground = [p for p in prims if p.GetName() == 'ground_plane']
    if ground:
        ground_mesh = load(ground[0], cache, unit)
        zs = np.unique(np.round(ground_mesh[0][:, 2], 6))
        ground_z = float(zs[0]) if len(zs) == 1 else None

    names = sorted(scopes['exterior'])[:args.limit]
    rows = {sc: {} for sc in scopes}
    ext_vertical = []
    ext_geo = {}
    ground_faces = {'tris': 0, 'area_m2': 0.0, 'buildings': 0}
    ext_int = {'buildings': 0, 'pairs': 0, 'area_m2': 0.0, 'examples': []}
    footprint_polys = []
    for i, name in enumerate(names):
        geo = {}
        for sc in scopes:
            prim = scopes[sc].get(name)
            if prim is None:
                continue
            P, F = load(prim, cache, unit)
            row, (n, area, nn, off) = audit_mesh(P, F)
            rows[sc][name] = row
            geo[sc] = (P, F, n, area, nn, off)
        P, F, n, area, nn, off = geo['exterior']
        ext_geo[name] = (P, F)
        if ground_z is not None:
            g = (np.abs(np.abs(n[:, 2]) - 1) < 1e-9) & (np.abs(P[F[:, 0], 2] - ground_z) < 1e-3)
            if g.any():
                ground_faces['tris'] += int(g.sum())
                ground_faces['area_m2'] += float(area[g].sum())
                ground_faces['buildings'] += 1
        if ground_mesh is not None:
            lo_z = P[:, 2].min()
            bottom = (P[F][:, :, 2] <= lo_z + 0.1).all(axis=1) & (n[:, 2] < 0)
            footprint_polys.extend(Polygon(t[:, :2]) for t in P[F[bottom]] if area[bottom].size)
        for t in np.flatnonzero(np.abs(n[:, 2]) < 1e-9):
            ext_vertical.append((float(off[t]), tuple(np.round(nn[t], 5)), name, int(t)))
        if 'interior' in geo:
            Pi, Fi, _, _, nni, offi = geo['interior']
            ge, gi = defaultdict(list), defaultdict(list)
            for t in range(len(F)):
                ge[plane_group_key(nn[t], off[t])].append(t)
            for t in range(len(Fi)):
                gi[plane_group_key(nni[t], offi[t])].append(t)
            pairs_n, a_sum = 0, 0.0
            for key in set(ge) & set(gi):
                te, ti = ge[key], gi[key]
                pairs, a = overlap_pairs(tri2d(P, F[te], nn[te[0]]), tri2d(Pi, Fi[ti], nni[ti[0]]))
                pairs_n += len(pairs)
                a_sum += a
            if pairs_n:
                ext_int['buildings'] += 1
                ext_int['pairs'] += pairs_n
                ext_int['area_m2'] += a_sum
                if len(ext_int['examples']) < 10:
                    ext_int['examples'].append(name)
        if (i + 1) % 1000 == 0:
            print('progress', i + 1, round(time.time() - t0), flush=True)

    # Cross-building: group vertical triangles by normal, cluster offsets within 3 mm.
    by_normal = defaultdict(list)
    for off_v, key, name, t in ext_vertical:
        by_normal[key].append((off_v, name, t))
    shared = {'pairs': 0, 'area_m2': 0.0, 'building_pairs': set()}
    skins = {'pairs': 0, 'area_m2': 0.0, 'building_pairs': set(), 'offsets_mm': []}
    for key, items in by_normal.items():
        items.sort()
        offs = np.array([x[0] for x in items])
        start = 0
        for end in range(1, len(items) + 1):
            if end < len(items) and offs[end] - offs[end - 1] <= 3e-3:
                continue
            chunk, start = items[start:end], end
            if len({x[1] for x in chunk}) < 2:
                continue
            i, j = INPLANE[int(np.argmax(np.abs(np.array(key))))]
            polys, meta = [], []
            for o, name, t in chunk:
                P, F = ext_geo[name]
                polys.append(Polygon(P[F[t]][:, [i, j]]))
                meta.append((o, name))
            pairs, _ = overlap_pairs(polys, skip=lambda a, b: meta[a][1] == meta[b][1])
            for a, b in pairs:
                ar = polys[a].intersection(polys[b]).area
                d = abs(meta[a][0] - meta[b][0])
                tgt = shared if d < 1e-6 else skins
                tgt['pairs'] += 1
                tgt['area_m2'] += ar
                tgt['building_pairs'].add(tuple(sorted((meta[a][1], meta[b][1]))))
                if tgt is skins:
                    tgt['offsets_mm'].append(d * 1000)
    for d in (shared, skins):
        bp = sorted(d['building_pairs'])
        d['building_pair_count'] = len(bp)
        d['building_pairs'] = bp[:20]
    om = skins.pop('offsets_mm')
    skins['offsets_mm'] = {'count': len(om), 'min': min(om) if om else None, 'max': max(om) if om else None}

    # Terrain surface lying under building footprints (flat ground or DEM):
    # coincident ground under every building unless the terrain was cut.
    terrain_under = {'footprint_area_m2': 0.0, 'terrain_area_under_m2': 0.0, 'terrain_tris': 0}
    if ground_mesh is not None and footprint_polys:
        from shapely.ops import unary_union
        from shapely.strtree import STRtree
        fp = unary_union([p for p in footprint_polys if p.area > 1e-9])
        gP, gF = ground_mesh
        tris = [Polygon(t[:, :2]) for t in gP[gF]]
        tree = STRtree(tris)
        hit = {int(k) for k in tree.query(fp)}
        under = sum(fp.intersection(tris[k]).area for k in hit)
        terrain_under = {'footprint_area_m2': float(fp.area), 'terrain_area_under_m2': float(under),
                         'terrain_tris': len(gF)}

    result = {
        'path': args.usd, 'ground_z': ground_z, 'seconds': time.time() - t0,
        'exterior': summarize(rows['exterior']), 'interior': summarize(rows['interior']),
        'exterior_faces_coplanar_with_ground': ground_faces,
        'terrain_under_footprints': terrain_under,
        'exterior_vs_interior_overlap_same_building': ext_int,
        'cross_building_shared_wall_exact_plane': shared,
        'cross_building_parallel_planes_lt_3mm': skins,
    }
    print(json.dumps(result, indent=1, default=str))
    if args.out:
        result['per_building'] = rows
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=1, default=str)


if __name__ == '__main__':
    main()

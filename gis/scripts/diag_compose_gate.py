# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explain why merged compose clusters of an OSM file are rejected by the export gate.

Usage (inside the GIS container):
    python3 diag_compose_gate.py map.osm minLon minLat maxLon maxLat
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyproj

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src' / 'python'))
import building_compose  # noqa: E402
import osm3d  # noqa: E402
from aodt_py import building_part_compose as bpc  # noqa: E402
from aodt_py.mesh_coplanar import retriangulate_coplanar  # noqa: E402
from aodt_py.mesh_validate import (  # noqa: E402
    _edge_tables, _junction_normal_changes, shell_defects, weld_vertices,
)

KEYS = bpc.GATE_KEYS + ('components', 'max_junction_deg')


def main():
    osm_file = sys.argv[1]
    bounds = tuple(float(x) for x in sys.argv[2:6])
    simplify = float(sys.argv[6]) if len(sys.argv) > 6 else bpc.COMPOSE_SIMPLIFY_TOL_M
    lat, lon = 0.5 * (bounds[1] + bounds[3]), 0.5 * (bounds[0] + bounds[2])
    crs = f'+proj=tmerc +lat_0={lat} +lon_0={lon} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs'
    to_local = pyproj.Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    raw = osm3d.load_osm(osm_file)

    names, outer, holes, base, top = [], [], [], [], []
    for name, structure in raw.items():
        r = bpc.recover_footprint(structure)
        if r is None:
            continue
        o, h, b, t = r
        names.append(name)
        outer.append(bpc._project(o, to_local))
        holes.append([bpc._project(x, to_local) for x in h])
        base.append(b)
        top.append(t)
    base, top = np.asarray(base), np.asarray(top)
    groups: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        groups.setdefault(bpc._outline_group_key(n), []).append(i)

    for gkey, idxs in groups.items():
        if len(idxs) < 2:
            continue
        g_outer, g_holes, keep, _, _, _, _ = bpc._snap_group_rings(
            [outer[i] for i in idxs], [holes[i] for i in idxs])
        idxs = [idxs[p] for p in keep]
        clusters = building_compose.compose_buildings(
            g_outer, g_holes, base[idxs], top[idxs], 0.05, simplify_tol_m=simplify)
        for cluster in clusters:
            V = np.asarray(cluster['vertices'], float)
            I = np.asarray(cluster['triangles'], np.uint32).reshape(-1)
            if I.size == 0:
                continue
            d_raw = shell_defects(V, I)
            cleaned = retriangulate_coplanar(V, I)
            d_clean = shell_defects(*cleaned[:2]) if cleaned else None
            ok_raw = d_raw['ok'] and d_raw['components'] == 1
            ok_clean = d_clean is not None and d_clean['ok'] and d_clean['components'] == 1
            if ok_raw or ok_clean:
                continue
            parts = [names[i] for i in idxs]
            print(f'\n=== group {gkey}: {len(cluster["part_ids"])}/{len(parts)} parts, '
                  f'{len(I) // 3} tris, {len(V)} verts, z {V[:, 2].min():.2f}..{V[:, 2].max():.2f}')
            print('  raw  :', {k: round(d_raw[k], 3) if isinstance(d_raw[k], float) else d_raw[k] for k in KEYS})
            if d_clean:
                print('  clean:', {k: round(d_clean[k], 3) if isinstance(d_clean[k], float) else d_clean[k] for k in KEYS},
                      'stats', cleaned[2])
            V2, I2 = cleaned[:2] if cleaned else (V, I)
            Vw, Fw = weld_vertices(V2, I2, 1e-4)
            n = np.cross(Vw[Fw[:, 1]] - Vw[Fw[:, 0]], Vw[Fw[:, 2]] - Vw[Fw[:, 0]])
            area = np.linalg.norm(n, axis=1)
            n = n / np.where(area > 0, area, 1)[:, None]
            e2t, _ = _edge_tables(Fw)
            js = sorted(_junction_normal_changes(Vw, Fw, n, area, e2t), key=lambda j: -j[0])
            print('  worst junction normal changes (deg):', [round(j[0], 3) for j in js[:8]])
            # Locate the worst junctions: vertex with two colinear sharp edges.
            sharp = {}
            for (u, v), ts in e2t.items():
                if len(ts) == 2 and np.degrees(np.arccos(np.clip(n[ts[0]] @ n[ts[1]], -1, 1))) > 5:
                    sharp.setdefault(u, []).append((v, ts))
                    sharp.setdefault(v, []).append((u, ts))
            shown = 0
            for v, inc in sharp.items():
                for i in range(len(inc)):
                    for j in range(i + 1, len(inc)):
                        (a, ta), (b, tb) = inc[i], inc[j]
                        du, dw = Vw[a] - Vw[v], Vw[b] - Vw[v]
                        if (du @ dw) / (np.linalg.norm(du) * np.linalg.norm(dw)) > -np.cos(np.radians(0.01)):
                            continue
                        na = [np.round(n[t], 2).tolist() for t in ta]
                        nb = [np.round(n[t], 2).tolist() for t in tb]
                        if na != nb and sorted(map(str, na)) != sorted(map(str, nb)) and shown < 4:
                            print('  junction at', np.round(Vw[v], 3), 'toward', np.round(Vw[a], 2), 'faces', na,
                                  '| toward', np.round(Vw[b], 2), 'faces', nb)
                            shown += 1
            for e, ts in [(e, ts) for e, ts in e2t.items() if len(ts) > 2][:4]:
                print('  overfull edge', np.round(Vw[e[0]], 3), np.round(Vw[e[1]], 3), 'faces', len(ts),
                      'normals', [np.round(n[t], 2).tolist() for t in ts])
            directed = Fw[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
            u, c = np.unique(directed, axis=0, return_counts=True)
            for e in u[c > 1][:4]:
                print('  winding conflict edge', np.round(Vw[e[0]], 3), np.round(Vw[e[1]], 3))
            _, dc = np.unique(np.sort(Fw, axis=1), axis=0, return_counts=True)
            print('  duplicate faces after weld:', int((dc - 1).sum()), ' zero-area:', int((area == 0).sum()))


if __name__ == '__main__':
    main()

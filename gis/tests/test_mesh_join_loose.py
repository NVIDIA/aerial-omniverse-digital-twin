# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connectivity clustering ("join loose") + watertight extrusion.

Exercises building_compose.compose_buildings directly on synthetic metric
footprints (no OSM / projection), mirroring join -> weld -> delete-interior-faces
-> separate-loose mesh cleanup.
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

building_compose = pytest.importorskip("building_compose")
pytest.importorskip("geometry_tools")
pytest.importorskip("triangulation_tools")

from aodt_py.mesh_coplanar import retriangulate_coplanar
from aodt_py.mesh_utils import (
    count_duplicate_faces,
    validate_watertight_shell,
)


def _sq(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _compose(outers, holes, bases, tops, tol=0.05):
    clusters = building_compose.compose_buildings(
        outers,
        holes,
        np.asarray(bases, dtype=np.float64),
        np.asarray(tops, dtype=np.float64),
        tol,
    )
    shells = []
    for c in clusters:
        v = np.asarray(c["vertices"], dtype=np.float64)
        i = np.asarray(c["triangles"], dtype=np.uint32).reshape(-1)
        # Mirrors building_part_compose._finalize_shell: re-triangulate each flat
        # face from its outline, keeping the cleaned mesh only if it validates.
        cleaned = retriangulate_coplanar(v, i)
        if cleaned is not None:
            clean_v, clean_i, _stats = cleaned
            if validate_watertight_shell(clean_v, clean_i)[0]:
                v, i = clean_v, clean_i
        shells.append((v, i))
    return shells


def test_edge_touching_parts_merge_into_one_shell():
    a = _sq(0, 0, 10, 10)
    b = _sq(10, 0, 20, 10)  # shares the x=10 edge with `a`
    shells = _compose([a, b], [[], []], [0.0, 0.0], [5.0, 5.0])

    assert len(shells) == 1
    v, i = shells[0]
    ok, reasons = validate_watertight_shell(v, i)
    assert ok, reasons
    # The shared interior wall must be dissolved (no coincident faces).
    assert count_duplicate_faces(i) == 0
    # Union spans the full merged footprint.
    assert float(v[:, 0].min()) == pytest.approx(0.0)
    assert float(v[:, 0].max()) == pytest.approx(20.0)


def test_overlapping_parts_merge_into_one_shell():
    a = _sq(0, 0, 10, 10)
    b = _sq(8, 0, 18, 10)  # overlaps `a`
    shells = _compose([a, b], [[], []], [0.0, 0.0], [4.0, 4.0])
    assert len(shells) == 1
    ok, reasons = validate_watertight_shell(*shells[0])
    assert ok, reasons


def test_disjoint_parts_stay_separate():
    a = _sq(0, 0, 10, 10)
    c = _sq(100, 0, 110, 10)  # far away
    shells = _compose([a, c], [[], []], [0.0, 0.0], [5.0, 5.0])
    assert len(shells) == 2
    for v, i in shells:
        ok, reasons = validate_watertight_shell(v, i)
        assert ok, reasons


def test_partial_overlap_different_heights_is_repaired_watertight():
    # Lateral overlap at different heights: the 3D manifold union resolves the
    # crossing (where a naive per-part weld would leave a T-junction) into a
    # single watertight, 2-manifold stepped shell.
    a = _sq(0, 0, 10, 10)  # taller
    b = _sq(8, 0, 18, 10)  # shorter, overlaps a in x[8,10]
    shells = _compose([a, b], [[], []], [0.0, 0.0], [20.0, 10.0])

    assert len(shells) == 1
    v, i = shells[0]
    ok, reasons = validate_watertight_shell(v, i)
    assert ok, reasons
    assert count_duplicate_faces(i) == 0
    assert float(v[:, 2].max()) == pytest.approx(20.0)


def _triangle_connected_components(vertices: np.ndarray, indices: np.ndarray):
    """(z_min, z_max, tri_count) per edge-connected component."""
    from collections import defaultdict

    t = indices.reshape(-1, 3).astype(np.int64, copy=False)
    edge_to_tris: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ti, (a, b, c) in enumerate(t):
        for e in (
            tuple(sorted((int(a), int(b)))),
            tuple(sorted((int(b), int(c)))),
            tuple(sorted((int(c), int(a)))),
        ):
            edge_to_tris[e].append(ti)
    adj: dict[int, set[int]] = defaultdict(set)
    for tris in edge_to_tris.values():
        for i in tris:
            for j in tris:
                if i != j:
                    adj[i].add(j)

    seen: set[int] = set()
    comps = []
    for i in range(len(t)):
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        verts = vertices[np.unique(t[comp].ravel())]
        comps.append(
            (float(verts[:, 2].min()), float(verts[:, 2].max()), len(comp))
        )
    return comps


def test_stacked_parts_form_single_stepped_shell():
    big = _sq(0, 0, 20, 20)
    small = _sq(5, 5, 15, 15)  # inside `big`, stacked above it
    shells = _compose([big, small], [[], []], [0.0, 12.0], [12.0, 40.0])

    assert len(shells) == 1
    v, i = shells[0]
    ok, reasons = validate_watertight_shell(v, i)
    assert ok, reasons
    assert float(v[:, 2].min()) == pytest.approx(0.0)
    assert float(v[:, 2].max()) == pytest.approx(40.0)
    comps = _triangle_connected_components(v, i)
    assert len(comps) == 1, f"expected 1 component, got {comps}"
    assert comps[0][0] == pytest.approx(0.0)
    zs = np.unique(np.round(v[:, 2], 2))
    assert any(abs(z - 12.0) < 0.1 for z in zs)


def test_face_touching_roof_crown_does_not_float():
    tower = _sq(0, 0, 30, 20)
    crown = _sq(5, 5, 25, 15)
    shells = _compose([tower, crown], [[], []], [0.0, 110.0], [110.0, 115.0])

    assert len(shells) == 1
    v, i = shells[0]
    ok, reasons = validate_watertight_shell(v, i)
    assert ok, reasons
    comps = _triangle_connected_components(v, i)
    assert len(comps) == 1, f"floating crown component(s): {comps}"
    assert comps[0][0] == pytest.approx(0.0)
    assert comps[0][1] == pytest.approx(115.0)


def test_unsupported_elevated_part_collapses_to_ground():
    neighbor = _sq(0, 0, 10, 10)
    crown = _sq(2, 2, 8, 8)
    shells = _compose([neighbor, crown], [[], []], [0.0, 110.0], [9.0, 115.0])

    assert len(shells) == 1
    v, i = shells[0]
    ok, reasons = validate_watertight_shell(v, i)
    assert ok, reasons
    comps = _triangle_connected_components(v, i)
    assert len(comps) == 1, f"expected collapsed single component, got {comps}"
    assert comps[0][0] == pytest.approx(0.0)
    assert comps[0][1] == pytest.approx(115.0)
    assert not any(z0 > 1.0 for z0, _z1, _n in comps)


def test_bowtie_outer_ring_keeps_both_lobes():
    """A self-intersecting outline resolves via Union to two triangular lobes
    that meet at (5, 5); every lobe must be extruded, not just the largest.
    The roof cap must cover 25 m2 on each side of the crossing (y < 5 and
    y > 5), so one lobe extruded twice cannot pass."""
    bowtie = np.array(
        [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]],
        dtype=np.float64,
    )
    shells = _compose([bowtie], [[]], [0.0], [3.0])
    assert shells
    below = above = 0.0
    for v, i in shells:
        tris = v[i.reshape(-1, 3)]
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        nn = np.linalg.norm(n, axis=1)
        flat = nn > 0
        horizontal = flat & (np.abs(n[:, 2]) > 0.99 * nn)
        at_top = np.abs(tris[:, :, 2] - 3.0).max(axis=1) < 1e-9
        cap = horizontal & at_top
        cy = tris[:, :, 1].mean(axis=1)
        below += 0.5 * nn[cap & (cy < 5.0)].sum()
        above += 0.5 * nn[cap & (cy > 5.0)].sum()
    assert below == pytest.approx(25.0, rel=1e-3)
    assert above == pytest.approx(25.0, rel=1e-3)


# Bowtie whose two lobes differ in size: the outline edges cross near
# (7.14, 5.71). The large lobe spans x 0..7.14, the small one x 7.14..10.
_BOWTIE_SMALL_RIGHT_LOBE = np.array(
    [[0.0, 0.0], [10.0, 8.0], [10.0, 4.0], [0.0, 10.0]], dtype=np.float64
)


def test_part_touching_only_the_second_bowtie_lobe_is_clustered():
    """Clustering inflates every lobe, not only the largest: a part that
    shares an edge with the small lobe alone joins the bowtie's shell."""
    neighbour = _sq(10.0, 3.0, 14.0, 9.0)  # x=10 edge meets the small lobe
    shells = _compose(
        [_BOWTIE_SMALL_RIGHT_LOBE, neighbour], [[], []], [0.0, 0.0], [5.0, 4.0]
    )
    assert len(shells) == 1
    v, _i = shells[0]
    assert float(v[:, 0].max()) == pytest.approx(14.0)


def test_part_resting_on_the_second_bowtie_lobe_keeps_its_base():
    """Vertical support checks every lobe: an elevated part that rests on
    the small lobe only keeps its base (minus the 5 cm overlap) instead of
    being dropped to the ground. A low bridge part ties all three into one
    cluster through the large lobe, so only the support test decides."""
    bridge = np.array(
        [[0.0, -3.0], [13.0, -3.0], [13.0, 6.5], [12.0, 6.5], [12.0, 0.5],
         [0.0, 0.5]],
        dtype=np.float64,
    )
    elevated = _sq(9.0, 5.0, 12.5, 6.5)  # overhangs the bowtie past x=10
    shells = _compose(
        [_BOWTIE_SMALL_RIGHT_LOBE, bridge, elevated],
        [[], [], []],
        [0.0, 0.0, 5.0],
        [5.0, 3.0, 8.0],
    )
    assert len(shells) == 1
    v, i = shells[0]
    tris = v[i.reshape(-1, 3)]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nn = np.linalg.norm(n, axis=1)
    facing_down = (nn > 0) & (n[:, 2] < -0.99 * nn)
    cz = tris[:, :, 2].mean(axis=1)
    cx = tris[:, :, 0].mean(axis=1)
    raised_floor = facing_down & (np.abs(cz - 4.95) < 1e-6) & (cx > 10.0)
    assert raised_floor.any(), "elevated part was dropped to the ground"

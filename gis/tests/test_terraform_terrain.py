# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vectorised ``laplacian_smooth_z`` must match the straightforward
per-vertex reference implementation (P3.3).  The module must also import
without the C++ extension modules."""

from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import numpy as np
import pytest

from aodt_py.terraform_terrain import laplacian_smooth_z


def _reference_smooth(vertices, indices, protected_mask, iterations, lam, active_mask):
    vertices = vertices.copy()
    neighbors = [set() for _ in range(vertices.shape[0])]
    for f in range(0, indices.shape[0], 3):
        a, b, c = int(indices[f]), int(indices[f + 1]), int(indices[f + 2])
        neighbors[a] |= {b, c}
        neighbors[b] |= {a, c}
        neighbors[c] |= {a, b}
    z = vertices[:, 2].copy()
    if active_mask is None:
        movable = ~protected_mask
    else:
        movable = (~protected_mask) & active_mask
    for _ in range(iterations):
        new_z = z.copy()
        for v in np.where(movable)[0]:
            nbs = list(neighbors[v])
            if not nbs:
                continue
            new_z[v] = (1.0 - lam) * z[v] + lam * np.mean(z[nbs])
        z = new_z
    vertices[:, 2] = z
    return vertices


def _grid(n: int = 10, seed: int = 7):
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 1.0, n)
    verts = np.array(
        [[x, y, rng.uniform(-1.0, 1.0)] for y in xs for x in xs],
        dtype=np.float64,
    )
    idx = []
    for r in range(n - 1):
        for c in range(n - 1):
            a = r * n + c
            idx += [a, a + 1, a + n, a + 1, a + n + 1, a + n]
    return verts, np.array(idx, dtype=np.uint32)


def test_laplian_smooth_matches_reference():
    verts, idx = _grid()
    protected = np.zeros(len(verts), dtype=bool)
    protected[verts[:, 0] == 0.0] = True
    active = verts[:, 1] > 0.2

    got = laplacian_smooth_z(
        verts, idx, protected, iterations=3, lam=0.6, active_mask=active,
    )
    want = _reference_smooth(
        verts, idx, protected, 3, 0.6, active,
    )
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_laplian_smooth_no_active_mask():
    verts, idx = _grid()
    protected = np.zeros(len(verts), dtype=bool)
    protected[verts[:, 0] == 0.0] = True

    got = laplacian_smooth_z(verts, idx, protected, iterations=3, lam=0.5)
    want = _reference_smooth(verts, idx, protected, 3, 0.5, None)
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_laplian_smooth_zero_iterations_is_identity():
    verts, idx = _grid()
    protected = np.zeros(len(verts), dtype=bool)
    out = laplacian_smooth_z(verts, idx, protected, iterations=0)
    np.testing.assert_array_equal(out, verts)


# ---------------------------------------------------------------------------
# Vectorisation equivalence (D1/D2): results must match the straightforward
# per-loop reference implementations on a ~200-region random fixture.
# ---------------------------------------------------------------------------

from aodt_py.terraform_terrain import (  # noqa: E402
    apply_terraforming,
    compute_protected_mask,
    compute_within_radius_mask,
    compute_within_radius_mask_for_footprints,
    smooth_building_base_heights,
)


def _ref_points_in_triangle(points_xy, tri_xy, eps=1e-9):
    a, b, c = tri_xy[0], tri_xy[1], tri_xy[2]
    v0 = (b - a)[None, :]
    v1 = (c - a)[None, :]
    v2 = points_xy - a[None, :]
    denom = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    denom = np.where(np.abs(denom) < eps, np.where(denom < 0, -eps, eps), denom)
    u = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / denom
    v = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / denom
    return (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)


def _ref_dist_seg(points_xy, a_xy, b_xy):
    ab = b_xy - a_xy
    ab2 = ab[0] * ab[0] + ab[1] * ab[1]
    if ab2 <= 1e-12:
        diff = points_xy - a_xy[None, :]
        return np.sqrt(np.sum(diff * diff, axis=1))
    ap = points_xy - a_xy[None, :]
    t = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / ab2, 0.0, 1.0)
    proj = a_xy[None, :] + t[:, None] * ab[None, :]
    d = points_xy - proj
    return np.sqrt(np.sum(d * d, axis=1))


def _ref_radius_mask_footprints(vertices, regions, radius):
    within = np.zeros(vertices.shape[0], dtype=bool)
    Vxy = vertices[:, :2]
    for region in regions:
        tris = region.get("triangles")
        if tris is None or len(tris) == 0:
            continue
        tri_xy = tris.reshape(-1, 3, 3)[:, :, :2]
        for t in tri_xy:
            min_xy = t.min(axis=0) - radius
            max_xy = t.max(axis=0) + radius
            cand = np.where(
                (Vxy[:, 0] >= min_xy[0]) & (Vxy[:, 0] <= max_xy[0])
                & (Vxy[:, 1] >= min_xy[1]) & (Vxy[:, 1] <= max_xy[1])
            )[0]
            if cand.size == 0:
                continue
            P = Vxy[cand]
            inside = _ref_points_in_triangle(P, t)
            near = np.minimum.reduce([
                _ref_dist_seg(P, t[0], t[1]),
                _ref_dist_seg(P, t[1], t[2]),
                _ref_dist_seg(P, t[2], t[0]),
            ]) <= radius
            within[cand[inside | near]] = True
    return within


def _ref_near_mask(vertices, regions, expand, inside_too):
    """Shared reference for compute_protected_mask / apply_terraforming
    candidate selection (inside or within *expand* of an edge)."""
    mask = np.zeros(vertices.shape[0], dtype=bool)
    Vxy = vertices[:, :2]
    for region in regions:
        tris = region.get("triangles")
        if tris is None or len(tris) == 0:
            continue
        tri_xy = tris.reshape(-1, 3, 3)[:, :, :2]
        min_xy = tri_xy.reshape(-1, 2).min(axis=0) - expand
        max_xy = tri_xy.reshape(-1, 2).max(axis=0) + expand
        cand = np.where(
            (Vxy[:, 0] >= min_xy[0]) & (Vxy[:, 0] <= max_xy[0])
            & (Vxy[:, 1] >= min_xy[1]) & (Vxy[:, 1] <= max_xy[1])
        )[0]
        if cand.size == 0:
            continue
        P = Vxy[cand]
        hit = np.zeros(P.shape[0], dtype=bool)
        for t in tri_xy:
            inside = _ref_points_in_triangle(P, t)
            if expand > 0.0:
                near = np.minimum.reduce([
                    _ref_dist_seg(P, t[0], t[1]),
                    _ref_dist_seg(P, t[1], t[2]),
                    _ref_dist_seg(P, t[2], t[0]),
                ]) <= expand
                hit |= inside | near
            else:
                hit |= inside
        mask[cand[hit]] = True
    return mask


def _ref_within_radius(vertices, regions, radius):
    within = np.zeros(vertices.shape[0], dtype=bool)
    Vxy = vertices[:, :2]
    for region in regions:
        tris = region.get("triangles")
        if tris is None or len(tris) == 0:
            continue
        tri_xy = tris.reshape(-1, 3, 3)[:, :, :2]
        min_xy = tri_xy.reshape(-1, 2).min(axis=0) - radius
        max_xy = tri_xy.reshape(-1, 2).max(axis=0) + radius
        cand = np.where(
            (Vxy[:, 0] >= min_xy[0]) & (Vxy[:, 0] <= max_xy[0])
            & (Vxy[:, 1] >= min_xy[1]) & (Vxy[:, 1] <= max_xy[1])
        )[0]
        if cand.size == 0:
            continue
        P = Vxy[cand]
        hit = np.zeros(P.shape[0], dtype=bool)
        for t in tri_xy:
            hit |= np.minimum.reduce([
                _ref_dist_seg(P, t[0], t[1]),
                _ref_dist_seg(P, t[1], t[2]),
                _ref_dist_seg(P, t[2], t[0]),
            ]) <= radius
        within[cand[hit]] = True
    return within


def _ref_smooth_base_heights(regions, merge_distance, influence_radius, sigma,
                             iterations):
    centroids = []
    base_z_values = []
    for region in regions:
        tris = region.get("triangles")
        if tris is None or len(tris) == 0:
            centroids.append(None)
            base_z_values.append(region.get("base_z", 0.0))
            continue
        centroids.append(tris.reshape(-1, 3)[:, :2].mean(axis=0))
        base_z_values.append(region["base_z"])
    base_z_values = np.array(base_z_values, dtype=np.float64)
    n = len(regions)
    sigma_sq_2 = 2.0 * sigma * sigma
    for _ in range(iterations):
        new_base_z = base_z_values.copy()
        for i in range(n):
            if centroids[i] is None:
                continue
            nbr, dist = [], []
            for j in range(n):
                if i == j or centroids[j] is None:
                    continue
                d = np.sqrt(np.sum((centroids[i] - centroids[j]) ** 2))
                if d <= influence_radius:
                    nbr.append(j)
                    dist.append(d)
            if not nbr:
                continue
            nbr = np.array(nbr)
            dist = np.array(dist)
            merge_mask = dist <= merge_distance
            if merge_mask.any():
                group = np.append(nbr[merge_mask], i)
                new_base_z[i] = np.mean(base_z_values[group])
            else:
                w = np.exp(-dist * dist / sigma_sq_2)
                if w.sum() > 1e-10:
                    wavg = np.sum(w * base_z_values[nbr]) / w.sum()
                    new_base_z[i] = 0.5 * base_z_values[i] + 0.5 * wavg
        base_z_values = new_base_z
    return base_z_values


@pytest.fixture()
def terraform_fixture():
    """~200 regions over a 2000x1000 m area + a jittered terrain grid."""
    rng = np.random.default_rng(11)
    regions = []
    for i in range(200):
        cx = rng.uniform(0.0, 2000.0)
        cy = rng.uniform(0.0, 1000.0)
        sx = rng.uniform(5.0, 15.0)
        sy = rng.uniform(5.0, 15.0)
        z = rng.uniform(0.0, 40.0)
        if i % 17 == 0:  # some regions without triangles
            regions.append({"triangles": np.empty((0, 3, 3)), "base_z": z})
            continue
        tris = np.array([
            [[cx - sx, cy - sy, z], [cx + sx, cy - sy, z], [cx + sx, cy + sy, z]],
            [[cx - sx, cy - sy, z], [cx + sx, cy + sy, z], [cx - sx, cy + sy, z]],
        ])
        regions.append({"triangles": tris, "base_z": z})

    g = 80
    xs = np.linspace(-50.0, 2050.0, g)
    ys = np.linspace(-50.0, 1050.0, g)
    verts = np.array(
        [[x + rng.uniform(-2, 2), y + rng.uniform(-2, 2), rng.uniform(-3, 3)]
         for y in ys for x in xs],
        dtype=np.float64,
    )
    idx = []
    for r in range(g - 1):
        for c in range(g - 1):
            a = r * g + c
            idx += [a, a + 1, a + g, a + 1, a + g + 1, a + g]
    return verts, np.array(idx, dtype=np.uint32), regions


def test_within_radius_mask_for_footprints_matches(terraform_fixture):
    verts, _, regions = terraform_fixture
    got = compute_within_radius_mask_for_footprints(verts, regions, 25.0)
    want = _ref_radius_mask_footprints(verts, regions, 25.0)
    np.testing.assert_array_equal(got, want)


def test_protected_mask_matches(terraform_fixture):
    verts, _, regions = terraform_fixture
    got = compute_protected_mask(verts, regions, pad_radius=8.0)
    want = _ref_near_mask(verts, regions, 8.0, inside_too=True)
    np.testing.assert_array_equal(got, want)


def test_within_radius_mask_matches(terraform_fixture):
    verts, _, regions = terraform_fixture
    got = compute_within_radius_mask(verts, regions, 30.0)
    want = _ref_within_radius(verts, regions, 30.0)
    np.testing.assert_array_equal(got, want)


def test_apply_terraforming_matches(terraform_fixture):
    verts, idx, regions = terraform_fixture
    got_v, got_i = apply_terraforming(
        verts, idx, regions, pad_radius=8.0, pre_tessellate_length=0.0,
    )
    want_v = verts.copy()
    for region in regions:
        tris = region.get("triangles")
        if tris is None or len(tris) == 0:
            continue
        tri_xy = tris.reshape(-1, 3, 3)[:, :, :2]
        min_xy = tri_xy.reshape(-1, 2).min(axis=0) - 8.0
        max_xy = tri_xy.reshape(-1, 2).max(axis=0) + 8.0
        cand = np.where(
            (verts[:, 0] >= min_xy[0]) & (verts[:, 0] <= max_xy[0])
            & (verts[:, 1] >= min_xy[1]) & (verts[:, 1] <= max_xy[1])
        )[0]
        P = verts[cand, :2]
        hit = np.zeros(P.shape[0], dtype=bool)
        for t in tri_xy:
            hit |= _ref_points_in_triangle(P, t) | (
                np.minimum.reduce([
                    _ref_dist_seg(P, t[0], t[1]),
                    _ref_dist_seg(P, t[1], t[2]),
                    _ref_dist_seg(P, t[2], t[0]),
                ]) <= 8.0
            )
        want_v[cand[hit], 2] = region["base_z"]
    np.testing.assert_array_equal(got_v, want_v)
    np.testing.assert_array_equal(got_i, idx)


def test_smooth_base_heights_matches(terraform_fixture):
    _, _, regions = terraform_fixture
    got = smooth_building_base_heights(
        regions, merge_distance=30.0, influence_radius=200.0,
        sigma=60.0, iterations=4,
    )
    want_z = _ref_smooth_base_heights(
        regions, 30.0, 200.0, 60.0, 4,
    )
    np.testing.assert_allclose(
        [r["base_z"] for r in got], want_z, atol=1e-9,
    )


def test_smooth_base_heights_uses_planar_distance():
    """Neighbouring footprints 50 m apart in XY but 100 m apart in base_z
    must still influence each other — influence_radius measures planar XY
    distance, not the 6-D centroid distance."""
    def _region(cx, z):
        tris = np.array([
            [[cx - 5.0, -5.0, z], [cx + 5.0, -5.0, z], [cx + 5.0, 5.0, z]],
            [[cx - 5.0, -5.0, z], [cx + 5.0, 5.0, z], [cx - 5.0, 5.0, z]],
        ])
        return {"triangles": tris, "base_z": z}

    regions = [_region(0.0, 0.0), _region(50.0, 100.0)]
    got = smooth_building_base_heights(
        regions, merge_distance=0.0, influence_radius=60.0,
        sigma=40.0, iterations=1,
    )
    # With planar distance 50 <= 60 the two regions see each other:
    # each moves halfway toward the sigma-weighted average of the other.
    assert got[0]["base_z"] > 0.0
    assert got[1]["base_z"] < 100.0
    # Sanity: symmetric pull keeps the midpoint fixed.
    assert got[0]["base_z"] + got[1]["base_z"] == pytest.approx(100.0)


def _interior_open_edges(vertices, indices):
    """Edges used by one triangle that do not lie on the outer XY box."""
    faces = indices.reshape(-1, 3)
    edges = np.sort(np.stack([faces, np.roll(faces, -1, axis=1)], axis=2)
                    .reshape(-1, 2), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    open_edges = uniq[counts == 1]
    lo = vertices[:, :2].min(axis=0)
    hi = vertices[:, :2].max(axis=0)
    xy = vertices[open_edges][:, :, :2]
    on_box = (np.isclose(xy, lo) | np.isclose(xy, hi)).any(axis=2).all(axis=1)
    return open_edges[~on_box]


def test_adaptive_bands_leave_no_crack_on_the_near_far_boundary():
    """Refining the near region also splits the far faces on its boundary."""
    pytest.importorskip("tessellation_tools")
    pytest.importorskip("geometry_tools")
    n, step = 5, 100.0
    xs = np.arange(n) * step
    verts = np.array(
        [[x, y, 0.01 * x + 0.02 * y] for y in xs for x in xs], dtype=np.float64,
    )
    idx = []
    for r in range(n - 1):
        for c in range(n - 1):
            a = r * n + c
            idx += [a, a + 1, a + n, a + 1, a + n + 1, a + n]
    idx = np.array(idx, dtype=np.uint32)
    fp = np.array([
        [[195, 195, 4.0], [205, 195, 4.0], [205, 205, 4.0]],
        [[195, 195, 4.0], [205, 205, 4.0], [195, 205, 4.0]],
    ])
    out_v, out_i = apply_terraforming(
        verts, idx, [{"triangles": fp, "base_z": 4.0}], pad_radius=0.0,
        adaptive_bands=True, near_radius=1.5,
        near_tessellation_threshold=5.0, far_tessellation_threshold=100.0,
    )
    assert _interior_open_edges(out_v, out_i).shape[0] == 0
    tri = out_v[out_i.reshape(-1, 3)]
    u = tri[:, 1, :2] - tri[:, 0, :2]
    w = tri[:, 2, :2] - tri[:, 0, :2]
    area = 0.5 * np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]).sum()
    assert area == pytest.approx(400.0 * 400.0)
    # Away from the footprint the far region stays coarse and on its plane.
    far = np.hypot(out_v[:, 0] - 200.0, out_v[:, 1] - 200.0) > 10.0
    np.testing.assert_allclose(
        out_v[far, 2], 0.01 * out_v[far, 0] + 0.02 * out_v[far, 1], atol=1e-9,
    )
    edge_len = np.linalg.norm(tri - np.roll(tri, -1, axis=1), axis=2)
    assert edge_len.max() > 50.0

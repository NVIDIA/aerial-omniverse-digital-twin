# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the source-agnostic export gate (shell_gate)."""

from __future__ import annotations

import logging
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

from aodt_py.mesh_validate import shell_defects, signed_volume
from aodt_py.scene_data import BuildingCollection, BuildingMesh
from aodt_py.shell_gate import (
    _check_invariants,
    clean_building_collection,
    face_attributes,
    gate_shell,
    snapshot_textures,
)

_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float64,
)
_FACES = [
    [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
    [2, 3, 7, 6], [0, 4, 7, 3], [1, 2, 6, 5],
]


def _box(size=(20.0, 10.0, 9.0), origin=(0.0, 0.0, 0.0)):
    v = _CORNERS * size + origin
    f = np.asarray([[q[0], q[1], q[2]] for q in _FACES] +
                   [[q[0], q[2], q[3]] for q in _FACES], dtype=np.int64)
    return v, f


def _islands(v, f, jitter_m=0.0, seed=0):
    """GML-style mesh: every triangle owns its own vertex copies (no shared topology)."""
    rng = np.random.default_rng(seed)
    pts = v[f.reshape(-1)]
    if jitter_m:
        pts = pts + rng.uniform(-jitter_m, jitter_m, pts.shape)
    return pts, np.arange(len(pts)).reshape(-1, 3)


def test_clean_box_passes_and_keeps_volume():
    v, f = _box()
    res = gate_shell(v, f)
    assert res.status == "clean", res.reasons
    assert len(res.shells) == 1
    sv, si, parent = res.shells[0]
    assert shell_defects(sv, si)["ok"]
    assert np.isclose(signed_volume(sv, si), signed_volume(v, f), rtol=1e-9)
    assert len(parent) == len(si) // 3 and parent.max() < len(f)


def test_island_box_with_mm_jitter_is_welded_clean():
    """The GML failure mode: polygons agree only to ~mm along shared edges."""
    v, f = _box()
    pv, pf = _islands(v, f, jitter_m=1.5e-3)
    d0 = shell_defects(pv, pf)
    assert d0["open_edges"] > 0 or d0["near_duplicate_vertex_pairs"] > 0
    res = gate_shell(pv, pf, weld_tol_m=5e-3)
    assert res.accepted and res.status in ("clean", "repaired"), res.reasons
    sv, si, _ = res.shells[0]
    d = shell_defects(sv, si)
    assert d["ok"], d
    assert d["components"] == 1
    assert np.isclose(abs(signed_volume(sv, si)), 20 * 10 * 9, rtol=2e-3)


def test_per_face_tags_survive_and_seams_are_kept():
    """Tags are remapped through parent; a tag seam inside one plane stays a boundary."""
    v, f = _box()
    tags = np.zeros(len(f), dtype=np.int32)
    tags[[0, 6]] = 7           # bottom quad -> tag 7
    tags[[1, 7]] = 3           # top quad -> tag 3
    tags[2] = 5                # one of the two front-wall triangles differs
    res = gate_shell(v, f, face_groups=tags[:, None])
    assert res.accepted, res.reasons
    sv, si, parent = res.shells[0]
    out_tags = tags[parent]
    tri = si.reshape(-1, 3)
    n = np.cross(sv[tri[:, 1]] - sv[tri[:, 0]], sv[tri[:, 2]] - sv[tri[:, 0]])
    assert set(out_tags[n[:, 2] < 0]) == {7}
    assert set(out_tags[n[:, 2] > 0]) == {3}
    front = n[:, 1] < 0
    assert set(out_tags[front]) == {0, 5}
    assert shell_defects(sv, si)["ok"]


def test_invariants_reject_candidate_that_loses_volume():
    """A shell whose only passing candidate drops geometry must not be replaced."""
    from aodt_py import shell_gate

    v, f = _box()
    half = _box(size=(20.0, 10.0, 4.5))
    original = shell_gate._gate_candidate

    def lossy(cv, cf, parent):
        shells, d = original(cv, cf, parent)
        if shells is None:
            return shells, d
        hv, hf = half
        return [(hv, hf.reshape(-1).astype(np.uint32), parent[:len(hf)])], d

    shell_gate._gate_candidate = lossy
    try:
        res = gate_shell(v, f)
    finally:
        shell_gate._gate_candidate = original
    assert res.status == "residual"
    assert "invariant:volume" in res.reasons


def test_open_shell_is_rejected_not_replaced():
    v, f = _box()
    res = gate_shell(v, f[2:])  # missing bottom
    assert res.status == "rejected"
    assert "open_edges" in res.reasons


def test_disjoint_boxes_split_into_two_shells():
    v1, f1 = _box()
    v2, f2 = _box(origin=(0.0, 30.0, 0.0))
    v = np.vstack([v1, v2])
    f = np.vstack([f1, f2 + len(v1)])
    res = gate_shell(v, f)
    assert res.status == "split"
    assert len(res.shells) == 2
    for sv, si, parent in res.shells:
        assert shell_defects(sv, si)["ok"]
    parents = np.concatenate([p for _, _, p in res.shells])
    assert set(parents) <= set(range(len(f)))


def _textured_island_building(name="b"):
    v, f = _box()
    pv, pf = _islands(v, f, jitter_m=1e-3)
    n = len(pv)
    return BuildingMesh(
        name=name, vertices=pv, indices=pf.reshape(-1).astype(np.uint32),
        surface_tags=np.repeat(np.arange(6, dtype=np.int32), 2)[np.r_[np.arange(0, 12, 2), np.arange(1, 12, 2)]],
        polygon_uv=np.zeros((n, 2)), texture_index=np.zeros(n, dtype=np.int32),
        textures=["dummy.png"],
    )


def test_collection_cleanup_updates_geometry_tags_and_texture_snapshot(caplog):
    b = _textured_island_building()
    raw_v, raw_i = b.vertices.copy(), b.indices.copy()
    col = BuildingCollection()
    col.add(b)
    counts = clean_building_collection(col, weld_tol_m=5e-3)
    assert counts.get("clean", 0) + counts.get("repaired", 0) == 1
    out = col["b"]
    assert out.contract["status"] in ("clean", "repaired")
    assert shell_defects(out.vertices, out.indices)["ok"]
    assert len(out.surface_tags) == out.indices.size // 3
    assert set(out.surface_tags) == set(range(6))
    # Per-vertex texture data moved to the export snapshot of the raw mesh.
    assert out.polygon_uv is None and out.texture_index is None
    assert np.array_equal(out._tex_vertices, raw_v)
    assert np.array_equal(out._tex_indices, raw_i)
    assert out._tex_uv.shape == (len(raw_v), 2)
    assert out.textures == ["dummy.png"]
    assert out.global_surface_hash is None


def _two_textured_boxes():
    v1, f1 = _box()
    v2, f2 = _box(origin=(0.0, 30.0, 0.0))
    v = np.vstack([v1, v2])
    f = np.vstack([f1, f2 + len(v1)])
    return BuildingMesh(
        name="b", vertices=v, indices=f.reshape(-1).astype(np.uint32),
        polygon_uv=v[:, :2] / 100.0,
        texture_index=np.zeros(len(v), dtype=np.int32),
        textures=["a.png"],
    )


def _triangles(vertices, indices):
    return sorted(tuple(sorted(map(tuple, vertices[t]))) for t in np.asarray(indices).reshape(-1, 3))


def test_collection_cleanup_split_pieces_keep_their_own_textures():
    """Each piece of a split textured mesh keeps the textured faces of its own part.

    Every source triangle is in exactly one piece's snapshot, with its UVs.
    """
    b = _two_textured_boxes()
    raw = _triangles(b.vertices, b.indices)
    col = BuildingCollection()
    col.add(b)
    clean_building_collection(col, weld_tol_m=5e-3)
    c0, c1 = col["b_c0"], col["b_c1"]
    for child, side in ((c0, 1.0), (c1, -1.0)):
        assert child.textures == ["a.png"]
        assert child._tex_indices.size == 36 and child._tex_indices.dtype == np.uint32
        assert np.all(side * (15.0 - child._tex_vertices[:, 1]) > 0)
        assert np.allclose(child._tex_uv, child._tex_vertices[:, :2] / 100.0)
        assert child._tex_texture_index.shape == (len(child._tex_vertices),)
    pieces = _triangles(c0._tex_vertices, c0._tex_indices) + _triangles(c1._tex_vertices, c1._tex_indices)
    assert sorted(pieces) == raw


def test_collection_cleanup_split_drops_a_snapshot_of_other_geometry(caplog):
    """A snapshot that is not the gated mesh cannot be divided: no piece keeps it."""
    b = _two_textured_boxes()
    snapshot_textures(b)
    b.vertices = b.vertices + np.array([0.5, 0.0, 0.0])
    col = BuildingCollection()
    col.add(b)
    with caplog.at_level(logging.WARNING, logger="aodt_py.shell_gate"):
        clean_building_collection(col, weld_tol_m=5e-3)
    for name in ("b_c0", "b_c1"):
        assert col[name].textures is None and col[name]._tex_vertices is None
    assert any("texture snapshot" in r.getMessage() for r in caplog.records)


def test_split_children_never_replace_another_building():
    """A split piece whose usual name is taken gets a free suffix instead."""
    v1, f1 = _box()
    v2, f2 = _box(origin=(0.0, 30.0, 0.0))
    v3, f3 = _box(origin=(100.0, 0.0, 0.0))
    col = BuildingCollection()
    col.add(BuildingMesh(name="b_c0", vertices=v3, indices=f3.reshape(-1).astype(np.uint32)))
    col.add(BuildingMesh(name="b", vertices=np.vstack([v1, v2]),
                         indices=np.vstack([f1, f2 + len(v1)]).reshape(-1).astype(np.uint32)))
    counts = clean_building_collection(col, weld_tol_m=5e-3)
    assert counts == {"clean": 1, "split": 1}
    assert sorted(col.names) == ["b_c0", "b_c0_1", "b_c1"]
    assert col["b_c0"].vertices[:, 0].min() == 100.0
    assert col["b_c0_1"].vertices[:, 1].max() < 15.0
    assert col["b_c1"].vertices[:, 1].min() > 15.0


def test_collection_cleanup_skips_already_gated_and_records_rejections(caplog):
    v, f = _box()
    gated = BuildingMesh(name="osm", vertices=v, indices=f.reshape(-1).astype(np.uint32),
                         contract={"status": "clean", "repaired": False, "residual": {}})
    open_v, open_f = v, f[2:]
    holed = BuildingMesh(name="holed", vertices=open_v.copy(),
                         indices=open_f.reshape(-1).astype(np.uint32))
    col = BuildingCollection()
    col.add(gated)
    col.add(holed)
    with caplog.at_level(logging.WARNING, logger="aodt_py.shell_gate"):
        counts = clean_building_collection(col)
    assert counts == {"skipped": 1, "rejected": 1}
    assert np.array_equal(col["holed"].indices, open_f.reshape(-1))
    assert col["holed"].contract["status"] == "rejected"
    assert any("holed" in r.message for r in caplog.records)


def test_snapshot_textures_is_idempotent():
    b = _textured_island_building()
    snapshot_textures(b)
    first = b._tex_vertices
    b.vertices = b.vertices + 1.0
    snapshot_textures(b)
    assert b._tex_vertices is first


def test_face_attributes_validation():
    v, f = _box()
    b = BuildingMesh(name="x", vertices=v, indices=f.reshape(-1).astype(np.uint32),
                     surface_tags=np.array([1], dtype=np.int32))
    attrs, groups = face_attributes(b)
    assert groups.shape == (12, 1) and set(attrs) == {"surface_tags"}
    b.material_tags = np.arange(5, dtype=np.int32)
    with pytest.raises(ValueError):
        face_attributes(b)


def test_prefer_raw_leaves_passing_input_untouched_but_repairs_islands():
    v, f = _box()
    # a clean shell re-imported from USD: identical geometry back, no re-cut
    res = gate_shell(v, f, prefer_raw=True)
    assert res.status == "clean" and not res.touched, res.reasons
    rv, ri, _ = res.shells[0]
    np.testing.assert_array_equal(ri.reshape(-1, 3), f)
    np.testing.assert_allclose(rv, v)
    # GML-style islands never pass raw and are repaired as before
    iv, if_ = _islands(v, f, jitter_m=1e-3)
    res2 = gate_shell(iv, if_, weld_tol_m=5e-3, prefer_raw=True)
    assert res2.accepted and res2.status in ("clean", "repaired") and res2.touched, res2.reasons
    assert len(res2.shells[0][0]) == 8          # welded back to one box, not left as islands
    assert shell_defects(*res2.shells[0][:2])["ok"]


def test_collection_cleanup_skips_malformed_building_and_keeps_going(caplog):
    """A per-face attribute array of the wrong length (e.g. after an importer
    dropped degenerate faces) must not abort the export: that building is
    left unchanged with one WARNING, the others are still gated."""
    v, f = _box()
    bad_v = v + (50.0, 0.0, 0.0)
    bad = BuildingMesh(name="bad_tags", vertices=bad_v.copy(),
                       indices=f.reshape(-1).astype(np.uint32),
                       surface_tags=np.arange(5, dtype=np.int32))
    iv, if_ = _islands(v, f, jitter_m=1e-3)
    good = BuildingMesh(name="good", vertices=iv, indices=if_.reshape(-1).astype(np.uint32))
    col = BuildingCollection()
    col.add(bad)
    col.add(good)
    with caplog.at_level(logging.WARNING, logger="aodt_py.shell_gate"):
        counts = clean_building_collection(col, weld_tol_m=5e-3)
    assert counts.get("failed") == 1
    assert counts.get("clean", 0) + counts.get("repaired", 0) == 1
    np.testing.assert_array_equal(col["bad_tags"].vertices, bad_v)
    np.testing.assert_array_equal(col["bad_tags"].indices, f.reshape(-1))
    assert col["bad_tags"].contract is None
    assert col["good"].contract["status"] in ("clean", "repaired")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("bad_tags" in m and "surface_tags" in m for m in warnings) == 1
    assert any("1 building(s) skipped" in m for m in warnings)


def test_orientation_invariant_holds_for_inward_wound_input():
    """An inward-wound (negative volume) input must not be replaced by a
    candidate whose shells are wound the other way, and vice versa."""
    v, f = _box()
    out_i = f.reshape(-1).astype(np.uint32)
    in_i = f[:, ::-1].reshape(-1).astype(np.uint32)
    parent = np.arange(len(f))
    for ref_i, same, flipped in ((out_i, out_i, in_i), (in_i, in_i, out_i)):
        ref = {"faces": len(f), "lo": v.min(axis=0), "hi": v.max(axis=0),
               "closed": True, "volume": signed_volume(v, ref_i)}
        assert _check_invariants(ref, [(v, same, parent)], 5e-3) == []
        assert "invariant:orientation" in _check_invariants(ref, [(v, flipped, parent)], 5e-3)
    # The full gate keeps an inward-wound box as it is.
    res = gate_shell(v, in_i, prefer_raw=True)
    assert res.accepted, res.reasons
    assert signed_volume(*res.shells[0][:2]) < 0

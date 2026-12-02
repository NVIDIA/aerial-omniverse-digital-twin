# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the building_part_compose orchestrator."""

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

# mesh_utils (imported by building_part_compose) needs geometry_tools.
import geometry_tools  # noqa: F401

from aodt_py.building_part_compose import compose_osm_buildings, recover_footprint


def _prism_structure(outer, holes, base, top):
    """Build an osm3d-style prism dict (matches emit_prism packing)."""
    rings = [np.asarray(outer, dtype=np.float64)] + [
        np.asarray(h, dtype=np.float64) for h in holes
    ]
    verts: list[list[float]] = []
    poly_rings: list[int] = []
    poly_indices: list[int] = []

    poly_indices.append(len(poly_rings))  # bottom
    for ring in rings:
        poly_rings.append(len(verts))
        for p in ring:
            verts.append([float(p[0]), float(p[1]), base])

    poly_indices.append(len(poly_rings))  # top (reversed winding)
    for ring in rings:
        poly_rings.append(len(verts))
        for p in reversed(list(ring)):
            verts.append([float(p[0]), float(p[1]), top])

    for ring in rings:  # walls
        n = len(ring)
        for k in range(n):
            a = ring[k]
            b = ring[(k + 1) % n]
            poly_indices.append(len(poly_rings))
            poly_rings.append(len(verts))
            verts.extend(
                [
                    [float(a[0]), float(a[1]), base],
                    [float(a[0]), float(a[1]), top],
                    [float(b[0]), float(b[1]), top],
                    [float(b[0]), float(b[1]), base],
                ]
            )

    return {
        "polygon_vertices": np.asarray(verts, dtype=np.float64),
        "polygon_rings": np.asarray(poly_rings, dtype=np.uint32),
        "polygon_indices": np.asarray(poly_indices, dtype=np.uint32),
    }


class _IdentityTransformer:
    """Stand-in for pyproj.Transformer that passes coordinates through."""

    def transform(self, x, y):
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def test_recover_footprint_simple_square():
    outer = [[0, 0], [10, 0], [10, 10], [0, 10]]
    structure = _prism_structure(outer, [], base=0.0, top=5.0)

    recovered = recover_footprint(structure)
    assert recovered is not None
    got_outer, holes, base, top = recovered

    assert base == pytest.approx(0.0)
    assert top == pytest.approx(5.0)
    assert holes == []
    np.testing.assert_allclose(got_outer, np.asarray(outer, dtype=np.float64))


def test_recover_footprint_with_hole():
    outer = [[0, 0], [10, 0], [10, 10], [0, 10]]
    hole = [[3, 3], [6, 3], [6, 6], [3, 6]]
    structure = _prism_structure(outer, [hole], base=2.0, top=8.0)

    got_outer, holes, base, top = recover_footprint(structure)
    assert base == pytest.approx(2.0)
    assert top == pytest.approx(8.0)
    assert len(holes) == 1
    np.testing.assert_allclose(got_outer, np.asarray(outer, dtype=np.float64))
    np.testing.assert_allclose(holes[0], np.asarray(hole, dtype=np.float64))


def test_recover_footprint_rejects_zero_height():
    outer = [[0, 0], [10, 0], [10, 10], [0, 10]]
    structure = _prism_structure(outer, [], base=5.0, top=5.0)
    assert recover_footprint(structure) is None


def test_recover_footprint_rejects_malformed():
    assert (
        recover_footprint(
            {
                "polygon_vertices": np.zeros((0, 3), dtype=np.float64),
                "polygon_rings": np.zeros((0,), dtype=np.uint32),
                "polygon_indices": np.zeros((0,), dtype=np.uint32),
            }
        )
        is None
    )


def test_compose_osm_buildings_end_to_end():
    pytest.importorskip("building_compose")

    from aodt_py.mesh_utils import validate_watertight_shell

    raw = {
        "a": _prism_structure([[0, 0], [10, 0], [10, 10], [0, 10]], [], 0.0, 5.0),
        "b": _prism_structure(
            [[100, 0], [110, 0], [110, 10], [100, 10]], [], 0.0, 7.0
        ),
    }
    collection = compose_osm_buildings(raw, _IdentityTransformer())

    assert len(collection) == 2
    for b in collection:
        ok, reasons = validate_watertight_shell(b.vertices, b.indices)
        assert ok, reasons
    assert sorted(collection.names) == ["osm3d_bldg_000000", "osm3d_bldg_000001"]


def test_compose_osm_buildings_skips_unusable_parts():
    pytest.importorskip("building_compose")

    raw = {
        "good": _prism_structure([[0, 0], [10, 0], [10, 10], [0, 10]], [], 0.0, 5.0),
        "flat": _prism_structure([[0, 0], [10, 0], [10, 10], [0, 10]], [], 3.0, 3.0),
    }
    collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) == 1


def test_compose_does_not_merge_touching_distinct_buildings():
    pytest.importorskip("building_compose")

    from aodt_py.mesh_utils import validate_watertight_shell

    raw = {
        "bldg_1": _prism_structure([[0, 0], [10, 0], [10, 10], [0, 10]], [], 0.0, 5.0),
        "bldg_2": _prism_structure(
            [[10, 0], [20, 0], [20, 10], [10, 10]], [], 0.0, 5.0
        ),
    }
    collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) == 2
    for b in collection:
        ok, reasons = validate_watertight_shell(b.vertices, b.indices)
        assert ok, reasons


def test_compose_merges_parts_under_same_outline():
    pytest.importorskip("building_compose")

    from aodt_py.mesh_utils import validate_watertight_shell

    raw = {
        "bldg_100_part_101": _prism_structure(
            [[0, 0], [20, 0], [20, 20], [0, 20]], [], 0.0, 12.0
        ),
        "bldg_100_part_102": _prism_structure(
            [[5, 5], [15, 5], [15, 15], [5, 15]], [], 12.0, 40.0
        ),
    }
    collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) == 1
    b = next(iter(collection))
    ok, reasons = validate_watertight_shell(b.vertices, b.indices)
    assert ok, reasons
    assert float(b.vertices[:, 2].min()) == pytest.approx(0.0)
    assert float(b.vertices[:, 2].max()) == pytest.approx(40.0)


def test_compose_snaps_mismatched_shared_nodes():
    """Parts whose shared corner nodes differ by 2 mm weld into one clean shell."""
    pytest.importorskip("building_compose")

    from aodt_py.mesh_validate import shell_defects

    raw = {
        "bldg_7_part_1": _prism_structure(
            [[0, 0], [10, 0], [10, 10], [0, 10]], [], 0.0, 5.0
        ),
        "bldg_7_part_2": _prism_structure(
            [[10.002, 0], [20, 0], [20, 10], [10.002, 10]], [], 0.0, 5.0
        ),
    }
    collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) == 1
    b = next(iter(collection))
    d = shell_defects(b.vertices, b.indices)
    assert d["ok"], d
    assert d["near_duplicate_vertex_pairs"] == 0


def test_compose_drops_repeated_consecutive_ring_node():
    """A repeated consecutive footprint node must not emit a zero-width wall."""
    pytest.importorskip("building_compose")

    from aodt_py.mesh_validate import shell_defects

    raw = {
        "bldg_9": _prism_structure(
            [[0, 0], [10, 0], [10, 0], [10, 10], [0, 10]], [], 0.0, 5.0
        ),
    }
    collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) == 1
    b = next(iter(collection))
    d = shell_defects(b.vertices, b.indices)
    assert d["zero_area_tris"] == 0, d
    assert d["ok"], d


def test_compose_parts_touching_along_one_edge_unpinched():
    """Squares sharing only a corner column: repair un-pinches the 4-face
    edge and the gate emits two clean coincident shells."""
    pytest.importorskip("building_compose")

    from aodt_py.mesh_validate import shell_defects

    raw = {
        "bldg_5_part_1": _prism_structure(
            [[0, 0], [10, 0], [10, 10], [0, 10]], [], 0.0, 5.0
        ),
        "bldg_5_part_2": _prism_structure(
            [[10, 10], [20, 10], [20, 20], [10, 20]], [], 0.0, 5.0
        ),
    }
    collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) == 2
    for b in collection:
        d = shell_defects(b.vertices, b.indices)
        assert d["ok"], (b.name, d)
        assert d["overfull_edges"] == 0, d


def test_compose_splits_disjoint_cluster_pieces():
    """A merged cluster that falls apart into disjoint clean pieces emits
    one shell per piece."""
    pytest.importorskip("building_compose")

    from aodt_py.mesh_validate import shell_defects

    # Two parts touching only along a vertical edge: the weld creates a
    # 4-face edge, so the pieces stay connected -- but a cluster whose
    # pieces are truly disjoint (nothing shared) splits into two shells.
    # Simulate via a direct _finalize_shell call on concatenated boxes.
    import numpy as np

    from aodt_py.building_part_compose import _finalize_shell

    corners = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=np.float64,
    )
    quads = [
        [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
        [2, 3, 7, 6], [0, 4, 7, 3], [1, 2, 6, 5],
    ]
    tris = np.asarray([[q[0], q[1], q[2]] for q in quads] +
                      [[q[0], q[2], q[3]] for q in quads], dtype=np.int64)
    v = np.vstack([corners, corners + [0.0, 2.0, 0.0]])
    f = np.vstack([tris, tris + 8])
    shells, reasons, stats, info = _finalize_shell(
        {"vertices": v, "triangles": f.astype(np.uint32)}
    )
    assert shells is not None, reasons
    assert len(shells) == 2
    for sv, si in shells:
        assert shell_defects(sv, si)["ok"]


def test_compose_snaps_vertex_to_offset_edge():
    """Part B's side sits 1.5 cm off the middle of part A's wall: the vertex
    is snapped onto the wall and inserted into A's ring, so the union has no
    fin and every edge is shared by two faces."""
    pytest.importorskip("building_compose")

    from aodt_py.mesh_validate import shell_defects

    raw = {
        "bldg_3_part_1": _prism_structure(
            [[0, 0], [10, 0], [10, 10], [0, 10]], [], 0.0, 5.0
        ),
        "bldg_3_part_2": _prism_structure(
            [[10.015, 2], [20, 2], [20, 8], [10.015, 8]], [], 0.0, 7.0
        ),
    }
    collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) == 1
    b = next(iter(collection))
    d = shell_defects(b.vertices, b.indices)
    assert d["ok"], d
    assert d["overfull_edges"] == 0, d


def test_compose_snaps_corner_into_wall_for_el_shape():
    """L/T shape: one corner of part B lands 2 cm off the middle of part A's
    wall; snapping makes them share the point exactly -> one clean shell."""
    pytest.importorskip("building_compose")

    from aodt_py.mesh_validate import shell_defects

    raw = {
        "bldg_4_part_1": _prism_structure(
            [[0, 0], [10, 0], [10, 10], [0, 10]], [], 0.0, 5.0
        ),
        "bldg_4_part_2": _prism_structure(
            [[10.02, 4], [20, 4], [20, 14], [10.02, 14]], [], 0.0, 5.0
        ),
    }
    collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) == 1
    b = next(iter(collection))
    d = shell_defects(b.vertices, b.indices)
    assert d["ok"], d


def test_compose_emitted_shells_pass_export_gate():
    """Every shell emitted by compose satisfies the export contract."""
    pytest.importorskip("building_compose")

    from aodt_py.mesh_validate import shell_defects

    raw = {
        "bldg_1": _prism_structure([[0, 0], [10, 0], [10, 10], [0, 10]], [], 0.0, 5.0),
        "bldg_2": _prism_structure(
            [[10, 0], [20, 0], [20, 10], [10, 10]], [], 0.0, 5.0
        ),
        "bldg_100_part_101": _prism_structure(
            [[0, 0], [20, 0], [20, 20], [0, 20]], [], 0.0, 12.0
        ),
        "bldg_100_part_102": _prism_structure(
            [[5, 5], [15, 5], [15, 15], [5, 15]], [], 12.0, 40.0
        ),
    }
    collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) == 3
    for b in collection:
        d = shell_defects(b.vertices, b.indices)
        assert d["ok"], (b.name, d)


_BEST_V = np.array(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64
)
_BEST_I = np.array(
    [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3], dtype=np.uint32
)


def _patch_finalize(monkeypatch, per_part_best_defects):
    """Force the cluster gate to reject (open edges -> per-part fallback) and
    make each per-part finalize return the given best_defects."""
    import aodt_py.building_part_compose as bpc
    from aodt_py.shell_gate import GATE_KEYS

    def _defects(**kw):
        return {**{k: 0 for k in GATE_KEYS}, "components": 1, **kw}

    calls = {"n": 0}

    def fake(cluster):
        calls["n"] += 1
        if calls["n"] == 1:
            # Cluster path: rejected with open edges -> per-part fallback.
            return None, ["open_edges"], None, {
                "empty": False,
                "contract": {},
                "best": (_BEST_V, _BEST_I, None),
                "best_defects": _defects(open_edges=1),
            }
        return None, ["overfull_edges"], None, {
            "repaired": False,
            "contract": {},
            "best": (_BEST_V, _BEST_I, None),
            "best_defects": per_part_best_defects(_defects()),
        }

    monkeypatch.setattr(bpc, "_finalize_shell", fake)


def test_fallback_part_accepted_with_residual_defects(monkeypatch, caplog):
    """A per-part fallback shell with no open edges is kept with a residual
    warning instead of being dropped."""
    import logging

    pytest.importorskip("building_compose")

    _patch_finalize(
        monkeypatch, lambda d: {**d, "overfull_edges": 1, "components": 1}
    )
    raw = {
        "bldg_100_part_101": _prism_structure(
            [[0, 0], [20, 0], [20, 20], [0, 20]], [], 0.0, 12.0
        ),
        "bldg_100_part_102": _prism_structure(
            [[5, 5], [15, 5], [15, 15], [5, 15]], [], 12.0, 40.0
        ),
    }
    with caplog.at_level(logging.WARNING, "aodt_py.building_part_compose"):
        collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) > 0
    residual = [
        r.getMessage() for r in caplog.records
        if "accepted with residual defects" in r.getMessage()
    ]
    assert residual
    assert all("overfull_edges=1" in m for m in residual)


def test_fallback_part_with_open_edges_is_skipped(monkeypatch, caplog):
    import logging

    pytest.importorskip("building_compose")

    _patch_finalize(
        monkeypatch, lambda d: {**d, "open_edges": 1, "components": 1}
    )
    raw = {
        "bldg_100_part_101": _prism_structure(
            [[0, 0], [20, 0], [20, 20], [0, 20]], [], 0.0, 12.0
        ),
        "bldg_100_part_102": _prism_structure(
            [[5, 5], [15, 5], [15, 15], [5, 15]], [], 12.0, 40.0
        ),
    }
    with caplog.at_level(logging.WARNING, "aodt_py.building_part_compose"):
        collection = compose_osm_buildings(raw, _IdentityTransformer())
    assert len(collection) == 0
    assert any("skipping" in r.getMessage() for r in caplog.records)



def test_snap_reverts_when_a_narrow_part_would_collapse():
    """A 2 cm wide part beside a wall: both of its long edges lie within the
    snap tolerance of the wall, so the snap would collapse it onto the wall.
    The group must keep its original rings and report the reversion."""
    import numpy as np

    from aodt_py.building_part_compose import SNAP_TOL_M, _snap_group_rings

    a = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    x0 = 10.0 + 0.6 * SNAP_TOL_M
    x1 = 10.0 + 0.98 * SNAP_TOL_M
    b = np.array([[x0, 2.0], [x1, 2.0], [x1, 8.0], [x0, 8.0]])
    outer, holes, keep, n_snapped, n_edge, n_removed, reverted = (
        _snap_group_rings([a, b], [[], []])
    )
    assert reverted is True
    assert keep == [0, 1]
    assert np.array_equal(outer[0], a) and np.array_equal(outer[1], b)
    assert (n_snapped, n_edge, n_removed) == (0, 0, 0)


def test_snap_keeps_a_valid_offset_part():
    """A 1 m wide part offset 3 cm from the wall still snaps onto it."""
    import numpy as np

    from aodt_py.building_part_compose import SNAP_TOL_M, _snap_group_rings

    a = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    x0 = 10.0 + 0.6 * SNAP_TOL_M
    b = np.array([[x0, 2.0], [x0 + 1.0, 2.0], [x0 + 1.0, 8.0], [x0, 8.0]])
    outer, holes, keep, n_snapped, n_edge, n_removed, reverted = (
        _snap_group_rings([a, b], [[], []])
    )
    assert reverted is False
    assert n_edge == 2
    assert np.allclose(outer[1][[0, 3], 0], 10.0)


def test_snap_welds_points_of_different_parts_only():
    """The weld closes gaps between parts, not inside one part.

    A hole vertex 3 cm from its own outer ring is a thin wall, not a seam:
    it stays where it is, while the 3 cm gap to the neighbouring part still
    closes.
    """
    import numpy as np

    from aodt_py.building_part_compose import _snap_group_rings

    a = np.array(
        [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 5.0]]
    )
    hole = np.array([[0.03, 5.0], [5.0, 3.0], [5.0, 7.0]])
    b = np.array([[10.03, 0.0], [20.0, 0.0], [20.0, 10.0], [10.03, 10.0]])
    outer, holes, keep, n_snapped, n_edge, n_removed, reverted = (
        _snap_group_rings([a, b], [[hole], []])
    )
    assert reverted is False and keep == [0, 1]
    assert n_snapped == 2
    assert np.array_equal(outer[0][4], [0.0, 5.0])
    assert np.array_equal(holes[0][0], hole)
    assert np.allclose(outer[0][[1, 2], 0], 10.015)
    assert np.allclose(outer[1][[0, 3], 0], 10.015)

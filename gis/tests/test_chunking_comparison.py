# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare chunked vs unchunked glTF export — vertex-level fidelity.

Creates a synthetic USD stage with many buildings spread across a wide area
(including buildings at extreme edges), then exports once with
``export_mesh_to_gltf`` (monolithic) and once with ``chunk_meshes_to_gltf``
(spatially partitioned).  The test reads back ALL written glTF/bin files and
compares vertex data, index data, bounding boxes, and batch-table entries to
pinpoint any data loss.

Run with:
    pytest tests/test_chunking_comparison.py -s
"""

import json
import os
import struct
import sys
import pathlib

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.cesium3dtiles.usd_to_gltf import (
    export_mesh_to_gltf,
    chunk_meshes_to_gltf,
    _compute_grid_cell,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_gltf_vertices(gltf_path: pathlib.Path) -> np.ndarray:
    """Load all POSITION vertices from a glTF + sidecar .bin file."""
    with open(gltf_path) as f:
        gltf = json.load(f)
    acc = gltf["accessors"][0]
    bv = gltf["bufferViews"][acc["bufferView"]]
    bin_path = gltf_path.parent / gltf["buffers"][0]["uri"]
    with open(bin_path, "rb") as f:
        f.seek(bv["byteOffset"])
        raw = f.read(bv["byteLength"])
    count = acc["count"]
    return np.frombuffer(raw, dtype=np.float32).reshape(count, 3).copy()


def _read_gltf_indices(gltf_path: pathlib.Path) -> np.ndarray:
    """Load all triangle indices from a glTF + sidecar .bin file."""
    with open(gltf_path) as f:
        gltf = json.load(f)
    acc = gltf["accessors"][1]
    bv = gltf["bufferViews"][acc["bufferView"]]
    bin_path = gltf_path.parent / gltf["buffers"][0]["uri"]
    with open(bin_path, "rb") as f:
        f.seek(bv["byteOffset"])
        raw = f.read(bv["byteLength"])
    return np.frombuffer(raw, dtype=np.uint32).copy()


def _read_gltf_bounds(gltf_path: pathlib.Path) -> tuple[list[float] | None, list[float] | None]:
    """Extract POSITION accessor min/max from a glTF file."""
    with open(gltf_path) as f:
        gltf = json.load(f)
    acc = gltf["accessors"][0]
    return acc.get("min"), acc.get("max")


def _read_gltf_batch_table(gltf_path: pathlib.Path) -> dict:
    """Read the aodt_batch_table from glTF extras."""
    with open(gltf_path) as f:
        gltf = json.load(f)
    extras = gltf.get("extras", {})
    return extras.get("aodt_batch_table", {})


def _make_wide_stage(
    n_buildings: int = 50,
    area_size_cm: float = 50_000.0,
) -> tuple[Usd.Stage, list[str]]:
    """Create an in-memory USD stage with buildings spread over a large area.

    The first 8 buildings are placed at the 4 corners + 4 edge midpoints
    of the scene so that edge-loss detection is possible.
    """
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/buildings")
    UsdGeom.Scope.Define(stage, "/World/buildings/exterior")

    half = area_size_cm / 2
    edge_positions = [
        (-half, -half),
        (half, -half),
        (half, half),
        (-half, half),
        (0, -half),
        (half, 0),
        (0, half),
        (-half, 0),
    ]

    rng = np.random.default_rng(42)
    names: list[str] = []
    for i in range(n_buildings):
        if i < len(edge_positions):
            cx, cy = edge_positions[i]
        else:
            cx = rng.uniform(-half, half)
            cy = rng.uniform(-half, half)

        name = f"building_{i:04d}"
        path = f"/World/buildings/exterior/{name}"
        names.append(path)
        mesh = UsdGeom.Mesh.Define(stage, path)
        bh = 2.0
        bw = 5.0
        pts = [
            Gf.Vec3f(cx - bw, cy - bw, 0),
            Gf.Vec3f(cx + bw, cy - bw, 0),
            Gf.Vec3f(cx + bw, cy + bw, 0),
            Gf.Vec3f(cx - bw, cy + bw, 0),
            Gf.Vec3f(cx - bw, cy - bw, bh * 100),
            Gf.Vec3f(cx + bw, cy - bw, bh * 100),
            Gf.Vec3f(cx + bw, cy + bw, bh * 100),
            Gf.Vec3f(cx - bw, cy + bw, bh * 100),
        ]
        mesh.GetPointsAttr().Set(pts)
        mesh.GetFaceVertexCountsAttr().Set([3] * 12)
        mesh.GetFaceVertexIndicesAttr().Set([
            0, 1, 2, 0, 2, 3,
            4, 6, 5, 4, 7, 6,
            0, 1, 5, 0, 5, 4,
            2, 3, 7, 2, 7, 6,
            0, 3, 7, 0, 7, 4,
            1, 2, 6, 1, 6, 5,
        ])

    return stage, names


# ---------------------------------------------------------------------------
# TestChunkingComparison
# ---------------------------------------------------------------------------

class TestChunkingComparison:
    """Byte-level comparison of monolithic vs chunked glTF export."""

    CHUNK_SIZES = [50, 100, 250, 500]

    @pytest.fixture(scope="class")
    def stage_and_names(self):
        return _make_wide_stage(n_buildings=50, area_size_cm=50_000.0)

    @pytest.fixture(scope="class")
    def monolithic_data(self, stage_and_names, tmp_path_factory):
        stage, names = stage_and_names
        td = tmp_path_factory.mktemp("mono")
        out = td / "monolithic.gltf"
        ok = export_mesh_to_gltf(
            stage, out,
            only_prim="/World/buildings/exterior",
        )
        assert ok, "Monolithic export failed"
        verts = _read_gltf_vertices(out)
        indices = _read_gltf_indices(out)
        bounds = _read_gltf_bounds(out)
        batch = _read_gltf_batch_table(out)
        return {
            "verts": verts,
            "indices": indices,
            "bounds": bounds,
            "batch": batch,
            "path": out,
        }

    @pytest.fixture(scope="class", params=CHUNK_SIZES, ids=[f"chunk_{s}m" for s in CHUNK_SIZES])
    def chunked_data(self, request, stage_and_names, tmp_path_factory):
        chunk_size = request.param
        stage, names = stage_and_names
        td = tmp_path_factory.mktemp(f"chunked_{chunk_size}")
        n = chunk_meshes_to_gltf(
            stage, td,
            only_prim="/World/buildings/exterior",
            chunk_size=float(chunk_size),
        )
        assert n > 0, f"No chunks written for chunk_size={chunk_size}"

        chunk_files = sorted(td.glob("chunk_*.gltf"))
        all_verts = []
        all_indices = []
        all_building_ids = []
        all_building_names = []
        chunk_bounds_min = []
        chunk_bounds_max = []
        per_chunk_info = []

        for cf in chunk_files:
            v = _read_gltf_vertices(cf)
            ix = _read_gltf_indices(cf)
            lo, hi = _read_gltf_bounds(cf)
            bt = _read_gltf_batch_table(cf)
            all_verts.append(v)
            all_indices.append(ix)
            if lo:
                chunk_bounds_min.append(lo)
            if hi:
                chunk_bounds_max.append(hi)
            bids = bt.get("building_id", []) if bt else []
            bnames = bt.get("building_name", []) if bt else []
            all_building_ids.extend(bids)
            all_building_names.extend(bnames)
            per_chunk_info.append({
                "file": cf.name,
                "n_verts": v.shape[0],
                "n_indices": ix.shape[0],
                "n_buildings": len(bids),
                "building_ids": bids,
                "bounds_min": lo,
                "bounds_max": hi,
            })

        combined_verts = np.concatenate(all_verts, axis=0) if all_verts else np.empty((0, 3), dtype=np.float32)
        combined_indices_count = sum(ix.shape[0] for ix in all_indices)

        union_min = np.min(chunk_bounds_min, axis=0).tolist() if chunk_bounds_min else None
        union_max = np.max(chunk_bounds_max, axis=0).tolist() if chunk_bounds_max else None

        return {
            "chunk_size": chunk_size,
            "n_chunks": n,
            "chunk_files": chunk_files,
            "combined_verts": combined_verts,
            "combined_indices_count": combined_indices_count,
            "all_building_ids": all_building_ids,
            "all_building_names": all_building_names,
            "union_bounds": (union_min, union_max),
            "per_chunk_info": per_chunk_info,
        }

    def test_total_vertex_count_matches(self, monolithic_data, chunked_data):
        mono_n = monolithic_data["verts"].shape[0]
        chunk_n = chunked_data["combined_verts"].shape[0]
        print(f"\n[chunk_size={chunked_data['chunk_size']}m] "
              f"Vertex count: monolithic={mono_n}, chunked={chunk_n}, "
              f"delta={chunk_n - mono_n}")
        assert mono_n == chunk_n, (
            f"Vertex count mismatch: monolithic={mono_n}, chunked={chunk_n}"
        )

    def test_total_index_count_matches(self, monolithic_data, chunked_data):
        mono_n = monolithic_data["indices"].shape[0]
        chunk_n = chunked_data["combined_indices_count"]
        print(f"\n[chunk_size={chunked_data['chunk_size']}m] "
              f"Index count: monolithic={mono_n}, chunked={chunk_n}, "
              f"delta={chunk_n - mono_n}")
        assert mono_n == chunk_n, (
            f"Index count mismatch: monolithic={mono_n}, chunked={chunk_n}"
        )

    def test_building_count_matches(self, stage_and_names, monolithic_data, chunked_data):
        _, expected_names = stage_and_names
        mono_ids = monolithic_data["batch"]["building_id"]
        chunk_ids = chunked_data["all_building_ids"]
        print(f"\n[chunk_size={chunked_data['chunk_size']}m] "
              f"Building count: expected={len(expected_names)}, "
              f"monolithic={len(mono_ids)}, chunked={len(chunk_ids)}")
        assert len(mono_ids) == len(expected_names), (
            f"Monolithic building count wrong: {len(mono_ids)} vs {len(expected_names)}"
        )
        assert len(chunk_ids) == len(expected_names), (
            f"Chunked building count wrong: {len(chunk_ids)} vs {len(expected_names)}"
        )

    def test_no_missing_buildings(self, monolithic_data, chunked_data):
        mono_set = set(monolithic_data["batch"]["building_id"])
        chunk_set = set(chunked_data["all_building_ids"])
        missing = mono_set - chunk_set
        extra = chunk_set - mono_set
        print(f"\n[chunk_size={chunked_data['chunk_size']}m] "
              f"Missing from chunks: {len(missing)}, Extra in chunks: {len(extra)}")
        if missing:
            print(f"  Missing building IDs: {sorted(missing)[:20]}...")
        if extra:
            print(f"  Extra building IDs: {sorted(extra)[:20]}...")
        assert not missing, f"{len(missing)} buildings missing from chunked output"
        assert not extra, f"{len(extra)} extra buildings in chunked output"

    def test_no_duplicate_buildings(self, chunked_data):
        ids = chunked_data["all_building_ids"]
        unique = set(ids)
        n_dup = len(ids) - len(unique)
        print(f"\n[chunk_size={chunked_data['chunk_size']}m] "
              f"Total building IDs: {len(ids)}, Unique: {len(unique)}, "
              f"Duplicates: {n_dup}")
        if n_dup:
            from collections import Counter
            counts = Counter(ids)
            dups = {k: v for k, v in counts.items() if v > 1}
            print(f"  Duplicated: {dict(list(dups.items())[:10])}...")
        assert n_dup == 0, f"{n_dup} duplicate building IDs across chunks"

    def test_bounding_box_matches(self, monolithic_data, chunked_data):
        mono_min, mono_max = monolithic_data["bounds"]
        union_min, union_max = chunked_data["union_bounds"]

        print(f"\n[chunk_size={chunked_data['chunk_size']}m] Bounding boxes:")
        print(f"  Monolithic min: [{mono_min[0]:.4f}, {mono_min[1]:.4f}, {mono_min[2]:.4f}]")
        print(f"  Monolithic max: [{mono_max[0]:.4f}, {mono_max[1]:.4f}, {mono_max[2]:.4f}]")
        print(f"  Chunks union min: [{union_min[0]:.4f}, {union_min[1]:.4f}, {union_min[2]:.4f}]")
        print(f"  Chunks union max: [{union_max[0]:.4f}, {union_max[1]:.4f}, {union_max[2]:.4f}]")

        for axis, label in enumerate(["X", "Y", "Z"]):
            assert abs(mono_min[axis] - union_min[axis]) < 0.01, (
                f"{label} min differs: mono={mono_min[axis]}, union={union_min[axis]}"
            )
            assert abs(mono_max[axis] - union_max[axis]) < 0.01, (
                f"{label} max differs: mono={mono_max[axis]}, union={union_max[axis]}"
            )

    def test_vertex_data_identical(self, monolithic_data, chunked_data):
        mono_v = monolithic_data["verts"]
        chunk_v = chunked_data["combined_verts"]
        if mono_v.shape != chunk_v.shape:
            print(f"\n[chunk_size={chunked_data['chunk_size']}m] "
                  f"Shape mismatch: mono={mono_v.shape}, chunk={chunk_v.shape}")
            pytest.fail(f"Shape mismatch: {mono_v.shape} vs {chunk_v.shape}")

        mono_sorted = mono_v[np.lexsort(mono_v.T)]
        chunk_sorted = chunk_v[np.lexsort(chunk_v.T)]

        if not np.allclose(mono_sorted, chunk_sorted, atol=1e-4):
            diffs = np.abs(mono_sorted - chunk_sorted)
            max_diff = diffs.max()
            n_differ = (diffs > 1e-4).any(axis=1).sum()
            print(f"\n[chunk_size={chunked_data['chunk_size']}m] "
                  f"Vertex data differs: {n_differ}/{mono_v.shape[0]} vertices, "
                  f"max diff={max_diff:.6f}")
            pytest.fail(f"{n_differ} vertices differ (max {max_diff:.6f})")
        else:
            print(f"\n[chunk_size={chunked_data['chunk_size']}m] "
                  f"All {mono_v.shape[0]} vertices match (atol=1e-4)")

    def test_print_chunk_summary(self, chunked_data):
        """Not a real assertion — prints per-chunk breakdown for debugging."""
        cs = chunked_data["chunk_size"]
        info = chunked_data["per_chunk_info"]
        print(f"\n{'=' * 70}")
        print(f"CHUNK SUMMARY  (chunk_size={cs}m, {len(info)} chunks)")
        print(f"{'=' * 70}")
        for ci in info:
            print(f"  {ci['file']:25s}  verts={ci['n_verts']:6d}  "
                  f"indices={ci['n_indices']:6d}  buildings={ci['n_buildings']}")
        total_v = sum(c["n_verts"] for c in info)
        total_i = sum(c["n_indices"] for c in info)
        total_b = sum(c["n_buildings"] for c in info)
        print(f"  {'TOTAL':25s}  verts={total_v:6d}  indices={total_i:6d}  "
              f"buildings={total_b}")

    def test_edge_buildings_present(self, chunked_data):
        """Verify that buildings placed at the 4 corners and 4 edge
        midpoints of the scene are present in the chunked output."""
        chunk_ids = set(chunked_data["all_building_ids"])
        edge_names = [f"/World/buildings/exterior/building_{i:04d}" for i in range(8)]
        missing_edges = [n for n in edge_names if n not in chunk_ids]
        print(f"\n[chunk_size={chunked_data['chunk_size']}m] "
              f"Edge buildings: {len(edge_names)} expected, "
              f"{len(edge_names) - len(missing_edges)} found")
        if missing_edges:
            print(f"  Missing edge buildings: {missing_edges}")
        assert not missing_edges, (
            f"{len(missing_edges)} edge buildings missing from chunks"
        )

    def test_no_mesh_loss_during_binning(self, stage_and_names, chunked_data):
        """Every USD mesh must appear in exactly one grid cell with no loss."""
        _, expected_names = stage_and_names
        n_expected = len(expected_names)
        chunk_ids = chunked_data["all_building_ids"]
        assert len(chunk_ids) == n_expected, (
            f"Binning lost meshes: {len(chunk_ids)} in chunks vs {n_expected} in USD"
        )
        assert len(set(chunk_ids)) == n_expected, (
            f"Duplicate meshes after binning: "
            f"{len(chunk_ids)} total vs {len(set(chunk_ids))} unique"
        )

    def test_chunk_files_match_written_count(self, chunked_data):
        """The number of .gltf files on disk must equal the count returned
        by chunk_meshes_to_gltf."""
        n_files = len(chunked_data["chunk_files"])
        n_returned = chunked_data["n_chunks"]
        assert n_files == n_returned, (
            f"File count mismatch: {n_files} files on disk vs "
            f"{n_returned} returned by chunk_meshes_to_gltf"
        )
        assert n_files > 0, "No chunk files were written"

class TestChunkingEdgeCases:
    """Test specific edge-case scenarios for the chunking grid."""

    def test_single_cell_when_chunk_size_exceeds_scene(self, tmp_path):
        """If chunk_size > scene extent, everything goes in one cell."""
        stage, names = _make_wide_stage(n_buildings=10, area_size_cm=10_000.0)
        n = chunk_meshes_to_gltf(
            stage, tmp_path,
            only_prim="/World/buildings/exterior",
            chunk_size=9999.0,
        )
        print(f"\nHuge chunk_size: {n} files written (expect 1)")
        assert n == 1, f"Expected 1 chunk file, got {n}"

        chunk_file = list(tmp_path.glob("chunk_*.gltf"))[0]
        bt = _read_gltf_batch_table(chunk_file)
        assert len(bt["building_id"]) == 10

    def test_very_small_chunks(self, tmp_path):
        """Very small chunk_size — each building gets its own cell."""
        stage, names = _make_wide_stage(n_buildings=20, area_size_cm=50_000.0)
        mono_dir = tmp_path / "mono"
        mono_dir.mkdir()
        mono_path = mono_dir / "monolithic.gltf"
        export_mesh_to_gltf(stage, mono_path, only_prim="/World/buildings/exterior")
        mono_verts = _read_gltf_vertices(mono_path)

        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        n = chunk_meshes_to_gltf(
            stage, chunk_dir,
            only_prim="/World/buildings/exterior",
            chunk_size=1.0,
        )
        print(f"\nTiny chunk_size=1m: {n} files for {len(names)} buildings")

        chunk_files = sorted(chunk_dir.glob("chunk_*.gltf"))
        total_chunk_verts = sum(_read_gltf_vertices(f).shape[0] for f in chunk_files)
        total_chunk_bids = []
        for f in chunk_files:
            bt = _read_gltf_batch_table(f)
            if bt:
                total_chunk_bids.extend(bt.get("building_id", []))

        print(f"  Mono verts: {mono_verts.shape[0]}, Chunk verts: {total_chunk_verts}")
        print(f"  Mono buildings: {len(names)}, Chunk buildings: {len(total_chunk_bids)}")
        assert mono_verts.shape[0] == total_chunk_verts
        assert len(total_chunk_bids) == len(names)

    def test_grid_cell_boundary_building(self, tmp_path):
        """A building whose centroid is exactly on a grid-cell boundary."""
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Scope.Define(stage, "/World/buildings")
        UsdGeom.Scope.Define(stage, "/World/buildings/exterior")

        for i, (cx, cy) in enumerate([(0, 0), (100, 0), (0, 100), (100, 100), (50, 50)]):
            mesh = UsdGeom.Mesh.Define(stage, f"/World/buildings/exterior/b{i}")
            half = 2.0
            pts = [
                Gf.Vec3f(cx - half, cy - half, 0),
                Gf.Vec3f(cx + half, cy - half, 0),
                Gf.Vec3f(cx + half, cy + half, 0),
                Gf.Vec3f(cx - half, cy + half, 0),
                Gf.Vec3f(cx - half, cy - half, 10),
                Gf.Vec3f(cx + half, cy - half, 10),
                Gf.Vec3f(cx + half, cy + half, 10),
                Gf.Vec3f(cx - half, cy + half, 10),
            ]
            mesh.GetPointsAttr().Set(pts)
            mesh.GetFaceVertexCountsAttr().Set([3] * 12)
            mesh.GetFaceVertexIndicesAttr().Set([
                0, 1, 2, 0, 2, 3,
                4, 6, 5, 4, 7, 6,
                0, 1, 5, 0, 5, 4,
                2, 3, 7, 2, 7, 6,
                0, 3, 7, 0, 7, 4,
                1, 2, 6, 1, 6, 5,
            ])

        mono_path = tmp_path / "mono.gltf"
        export_mesh_to_gltf(stage, mono_path, only_prim="/World/buildings/exterior")
        mono_bt = _read_gltf_batch_table(mono_path)

        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        n = chunk_meshes_to_gltf(
            stage, chunk_dir,
            only_prim="/World/buildings/exterior",
            chunk_size=100.0,
        )

        chunk_bids = []
        for f in sorted(chunk_dir.glob("chunk_*.gltf")):
            bt = _read_gltf_batch_table(f)
            if bt:
                chunk_bids.extend(bt.get("building_id", []))

        print(f"\nBoundary test: {n} chunks, {len(chunk_bids)} buildings "
              f"(expected {len(mono_bt['building_id'])})")
        for bid in mono_bt["building_id"]:
            assert bid in chunk_bids, f"Building {bid} missing from chunks"
        assert len(chunk_bids) == len(mono_bt["building_id"])

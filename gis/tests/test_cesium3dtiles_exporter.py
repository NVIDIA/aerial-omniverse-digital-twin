# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gzip
import os
import sys
import pathlib
import json
import struct
import shutil
import pytest
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import aodt_py.exporters.cesium3dtiles_exporter as cexp
import aodt_py.jobs.osm as osm_job
import aodt_py.jobs.gml as gml_job
from aodt_py.cesium3dtiles import helpers as chelp
from pxr import Usd, UsdGeom, Sdf, Gf
import pycitygml


def test_cesium_exporter_requires_source_usd(tmp_path):
    exporter = cexp.Cesium3dtilesExporter()
    try:
        exporter.export(scene=None, path=str(tmp_path / "tiles"))
        assert False, "Expected ValueError"
    except ValueError as e:
        assert "source_usd" in str(e)


def test_cesium_exporter_calls_helper(monkeypatch, tmp_path):
    called = {}

    def _fake(src, out, **kwargs):
        called["src"] = src
        called["out"] = out
        called["kwargs"] = kwargs

    monkeypatch.setattr(cexp, "export_usd_to_cesium3dtiles", _fake)

    exporter = cexp.Cesium3dtilesExporter()
    exporter.export(
        scene=None,
        path=str(tmp_path / "tiles"),
        source_usd="/tmp/scene.usd",
        split_layers=False,
        mago_jar="/opt/custom.jar",
    )
    assert called["src"] == "/tmp/scene.usd"
    assert str(called["out"]).endswith("tiles")
    assert called["kwargs"]["split_layers"] is False
    assert called["kwargs"]["b3dm"] is False
    assert called["kwargs"]["draco"] is True
    assert called["kwargs"]["gzip"] is True
    assert called["kwargs"]["mago_jar"] == "/opt/custom.jar"


def _make_minimal_usd(usd_path: pathlib.Path) -> None:
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.LinearUnits.meters)
    world = UsdGeom.Xform.Define(stage, "/World")
    world_prim = world.GetPrim()
    world_prim.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set("EPSG:32610")
    world_prim.CreateAttribute("asim:center_lat", Sdf.ValueTypeNames.Float).Set(47.62)
    world_prim.CreateAttribute("asim:center_lon", Sdf.ValueTypeNames.Float).Set(-122.35)

    ext = UsdGeom.Xform.Define(stage, "/World/buildings/exterior")
    _ = ext
    mesh = UsdGeom.Mesh.Define(stage, "/World/buildings/exterior/B_0")
    mesh.GetPointsAttr().Set(
        [
            Gf.Vec3f(0, 0, 0),
            Gf.Vec3f(1, 0, 0),
            Gf.Vec3f(0, 1, 0),
        ]
    )
    mesh.GetFaceVertexCountsAttr().Set([3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    mesh.GetSubdivisionSchemeAttr().Set("none")
    stage.SetDefaultPrim(world_prim)
    stage.GetRootLayer().Save()


def _read_b3dm_batch_table(path: pathlib.Path) -> dict:
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    assert data[:4] == b"b3dm"
    ft_json_len = struct.unpack("<I", data[12:16])[0]
    bt_json_len = struct.unpack("<I", data[20:24])[0]
    bt_start = 28 + ft_json_len
    if bt_json_len == 0:
        return {}
    bt_json = data[bt_start : bt_start + bt_json_len].decode("utf-8").strip()
    return json.loads(bt_json)
    ft_json_len = struct.unpack("<I", data[12:16])[0]
    bt_json_len = struct.unpack("<I", data[20:24])[0]
    bt_start = 28 + ft_json_len
    if bt_json_len == 0:
        return {}
    bt_json = data[bt_start : bt_start + bt_json_len].decode("utf-8").strip()
    return json.loads(bt_json)


def _first_content_uri(node: dict) -> str | None:
    content = node.get("content")
    if isinstance(content, dict):
        uri = content.get("uri")
        if isinstance(uri, str):
            return uri
    for child in node.get("children", []):
        if isinstance(child, dict):
            uri = _first_content_uri(child)
            if uri is not None:
                return uri
    return None


def _usd_exterior_building_attrs(usd_path: pathlib.Path) -> tuple[list[str], list[str]]:
    stage = Usd.Stage.Open(str(usd_path))
    assert stage is not None
    ids: list[str] = []
    names: list[str] = []
    root = stage.GetPrimAtPath("/World/buildings/exterior")
    if not root or not root.IsValid():
        return ids, names
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        p = str(prim.GetPath())
        if p == "/World/ground_plane":
            continue
        if p.startswith("/World/buildings/exterior"):
            ids.append(p)
            names.append(prim.GetName())
    return ids, names


def _collect_b3dm_batch_attrs(exterior_tiles_dir: pathlib.Path) -> tuple[list[str], list[str], bool]:
    ids: list[str] = []
    names: list[str] = []
    has_gsh = True
    b3dms = list(exterior_tiles_dir.rglob("*.b3dm"))
    if not b3dms:
        return ids, names, False
    for b3dm_file in b3dms:
        table = _read_b3dm_batch_table(b3dm_file)
        b_ids = table.get("building_id", [])
        b_names = table.get("building_name", [])
        if isinstance(b_ids, list):
            ids.extend(str(x) for x in b_ids)
        if isinstance(b_names, list):
            names.extend(str(x) for x in b_names)
        if "GlobalSurfaceHash" not in table:
            has_gsh = False
    return ids, names, has_gsh


def _persist_test_outputs(out_usd: pathlib.Path, out_dir: pathlib.Path) -> None:
    dest_root = pathlib.Path(
        os.environ.get(
            "AODT_CESIUM_TEST_OUTPUT_DIR",
            str(SCRIPT_DIR.parent / "data" / "tmp" / "test_cesium3dtiles_exporter_output"),
        )
    )
    try:
        dest_root.mkdir(parents=True, exist_ok=True)
        dest_usd = dest_root / "scene.usd"
        dest_tiles = dest_root / "tiles"
        if dest_tiles.exists():
            shutil.rmtree(dest_tiles, ignore_errors=True)
        shutil.copyfile(out_usd, dest_usd)
        shutil.copytree(out_dir, dest_tiles, dirs_exist_ok=True)
        print(f"[test artifacts] saved USD: {dest_usd}")
        print(f"[test artifacts] saved 3D Tiles: {dest_tiles}")
    except Exception as exc:
        print(f"[test artifacts] warning: could not save artifacts: {exc}")


def test_osm_job_export_tileset_preserves_building_attributes(monkeypatch, tmp_path):
    out_usd = tmp_path / "scene.usd"
    out_dir = tmp_path / "tiles"
    mago_jar = pathlib.Path("/opt/mago-3d-tiler.jar")
    if shutil.which("java") is None or not mago_jar.exists():
        import pytest
        pytest.skip("Requires java and /opt/mago-3d-tiler.jar for full Cesium pipeline test")

    osm_job.run(
        {
            "job": "osm",
            "output": str(out_usd),
            # Small OSM bbox to keep integration runtime reasonable.
            "coords": [-122.3525, 47.6208, -122.3507, 47.6220],
            "include_elevation": False,
            "disable_interiors": True,
            "export_formats": ["usd", "cesium3dtiles"],
            "cesium3dtiles_output": str(out_dir),
            "cesium3dtiles_b3dm": True,
            "cesium3dtiles_mago_jar": str(mago_jar),
        }
    )
    _persist_test_outputs(out_usd, out_dir)

    assert out_usd.exists()
    root_tileset = out_dir / "tileset.json"
    assert root_tileset.exists()
    layer_tileset = out_dir / "exterior" / "tileset.json"
    assert layer_tileset.exists()
    raw = layer_tileset.read_bytes()
    layer_data = json.loads(gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw)
    content_uri = _first_content_uri(layer_data["root"])
    assert content_uri is not None
    assert content_uri.endswith(".b3dm")

    usd_ids, usd_names = _usd_exterior_building_attrs(out_usd)
    assert usd_ids, "Expected real OSM job to produce exterior building meshes in USD"

    b3dm_ids, b3dm_names, _ = _collect_b3dm_batch_attrs(out_dir / "exterior")
    assert b3dm_ids, "Expected B3DM outputs to carry building_id metadata"
    assert b3dm_names, "Expected B3DM outputs to carry building_name metadata"

    # Compare as sets because IDs can be repeated across tiles/Lods.
    assert set(b3dm_ids) == set(usd_ids)
    assert set(b3dm_names) == set(usd_names)


def _count_glb_mesh_prims(tile_dir: pathlib.Path) -> int:
    """Walk *tile_dir* and count mesh primitives across all .glb/.b3dm files."""
    count = 0
    for tile_path in tile_dir.rglob("*"):
        if tile_path.suffix not in (".glb", ".b3dm"):
            continue
        try:
            data = tile_path.read_bytes()
            glb_data = None
            if data[:4] == b"glTF":
                glb_data = data
            elif data[:4] == b"b3dm" and len(data) >= 28:
                ft_j = struct.unpack_from("<I", data, 12)[0]
                ft_b = struct.unpack_from("<I", data, 16)[0]
                bt_j = struct.unpack_from("<I", data, 20)[0]
                bt_b = struct.unpack_from("<I", data, 24)[0]
                off = 28 + ft_j + ft_b + bt_j + bt_b
                if off < len(data) and data[off:off + 4] == b"glTF":
                    glb_data = data[off:]
            if not glb_data or len(glb_data) < 20:
                continue
            json_len = struct.unpack_from("<I", glb_data, 12)[0]
            gltf = json.loads(glb_data[20:20 + json_len])
            for m in gltf.get("meshes", []):
                count += len(m.get("primitives", []))
        except Exception:
            continue
    return count


def _count_usd_meshes(usd_path: pathlib.Path, layer: str = "exterior") -> int:
    """Count meshes under /World/buildings/<layer> in a USD file."""
    stage = Usd.Stage.Open(str(usd_path))
    prefix = f"/World/buildings/{layer}"
    count = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) and str(prim.GetPath()).startswith(prefix):
            count += 1
    return count


def _make_wide_usd(usd_path: pathlib.Path, n_buildings: int = 30, with_interior: bool = False) -> int:
    """Create a USD stage with buildings spread over a large area. Returns count."""
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.LinearUnits.meters)
    world = UsdGeom.Xform.Define(stage, "/World")
    wp = world.GetPrim()
    wp.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set("EPSG:32610")
    wp.CreateAttribute("asim:center_lat", Sdf.ValueTypeNames.Float).Set(47.62)
    wp.CreateAttribute("asim:center_lon", Sdf.ValueTypeNames.Float).Set(-122.35)
    UsdGeom.Scope.Define(stage, "/World/buildings")
    UsdGeom.Scope.Define(stage, "/World/buildings/exterior")
    if with_interior:
        UsdGeom.Scope.Define(stage, "/World/buildings/interior")

    rng = np.random.default_rng(42)
    for i in range(n_buildings):
        cx = rng.uniform(-200, 200)
        cy = rng.uniform(-200, 200)
        h = rng.uniform(3, 15)
        half = 2.0
        mesh = UsdGeom.Mesh.Define(stage, f"/World/buildings/exterior/b_{i:04d}")
        pts = [
            Gf.Vec3f(cx - half, cy - half, 0),
            Gf.Vec3f(cx + half, cy - half, 0),
            Gf.Vec3f(cx + half, cy + half, 0),
            Gf.Vec3f(cx - half, cy + half, 0),
            Gf.Vec3f(cx - half, cy - half, h),
            Gf.Vec3f(cx + half, cy - half, h),
            Gf.Vec3f(cx + half, cy + half, h),
            Gf.Vec3f(cx - half, cy + half, h),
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
        mesh.GetSubdivisionSchemeAttr().Set("none")
        gsh = mesh.GetPrim().CreateAttribute(
            "primvars:GlobalSurfaceHash", Sdf.ValueTypeNames.IntArray,
        )
        gsh.Set([i, 1, 2, 3, 4, 5, 6])

        if with_interior:
            slab = UsdGeom.Mesh.Define(stage, f"/World/buildings/interior/b_{i:04d}")
            slab_half = half - 0.5
            slab_z = h / 2
            slab.GetPointsAttr().Set([
                Gf.Vec3f(cx - slab_half, cy - slab_half, slab_z),
                Gf.Vec3f(cx + slab_half, cy - slab_half, slab_z),
                Gf.Vec3f(cx + slab_half, cy + slab_half, slab_z),
                Gf.Vec3f(cx - slab_half, cy + slab_half, slab_z),
            ])
            slab.GetFaceVertexCountsAttr().Set([3, 3])
            slab.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
            slab.GetSubdivisionSchemeAttr().Set("none")
            slab.GetPrim().CreateAttribute(
                "primvars:GlobalSurfaceHash", Sdf.ValueTypeNames.IntArray,
            ).Set([i + 1000, 7, 8, 9])

    stage.SetDefaultPrim(wp)
    stage.GetRootLayer().Save()
    return n_buildings


class TestChunkMeshesToGltf:
    """Pure-Python tests for BakedMesh + chunk_to_gltf (no Mago required)."""

    def test_all_buildings_present_in_chunks(self, tmp_path):
        n = 25
        usd_path = tmp_path / "scene.usd"
        _make_wide_usd(usd_path, n)
        stage = Usd.Stage.Open(str(usd_path))

        from aodt_py.cesium3dtiles.usd_to_gltf import BakedMesh, chunk_to_gltf
        meshes = BakedMesh.from_meshes(stage, only_prim=["/World/buildings/exterior"])
        out = tmp_path / "chunks"
        out.mkdir()
        written = chunk_to_gltf(meshes, out, chunk_size=50.0)
        assert written > 0

        all_ids: list[str] = []
        for gltf_path in out.glob("chunk_*.gltf"):
            gltf = json.loads(gltf_path.read_text())
            ids = gltf.get("extras", {}).get("aodt_batch_table", {}).get("building_id", [])
            all_ids.extend(ids)

        assert len(all_ids) == n, f"Expected {n} buildings, got {len(all_ids)}"
        assert len(set(all_ids)) == n, "Duplicate building IDs across chunks"

    def test_all_vertices_preserved_in_chunks(self, tmp_path):
        n = 20
        usd_path = tmp_path / "scene.usd"
        _make_wide_usd(usd_path, n)
        stage = Usd.Stage.Open(str(usd_path))

        from aodt_py.cesium3dtiles.usd_to_gltf import BakedMesh, export_to_gltf, chunk_to_gltf

        meshes = BakedMesh.from_meshes(stage, only_prim=["/World/buildings/exterior"])

        mono_dir = tmp_path / "mono"
        mono_dir.mkdir()
        mono_gltf = mono_dir / "all.gltf"
        export_to_gltf(meshes, mono_gltf)
        mono_data = json.loads(mono_gltf.read_text())
        mono_verts = mono_data["accessors"][0]["count"]

        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        chunk_to_gltf(meshes, chunk_dir, chunk_size=50.0)
        chunk_verts = 0
        for gltf_path in chunk_dir.glob("chunk_*.gltf"):
            gltf = json.loads(gltf_path.read_text())
            chunk_verts += gltf["accessors"][0]["count"]

        assert chunk_verts == mono_verts, (
            f"Vertex mismatch: chunked={chunk_verts}, monolithic={mono_verts}"
        )


_requires_mago = pytest.mark.skipif(
    shutil.which("java") is None
    or not pathlib.Path("/opt/mago-3d-tiler.jar").exists(),
    reason="Requires java and /opt/mago-3d-tiler.jar",
)


def _parse_glb_gltf_json(data: bytes) -> dict | None:
    """Extract the glTF JSON from GLB bytes."""
    if len(data) < 20 or data[:4] != b"glTF":
        return None
    json_len = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + json_len])


def _collect_glb_metadata_attrs(tile_dir: pathlib.Path) -> tuple[bool, bool, bool]:
    """Check GLB tiles for EXT_structural_metadata.

    Returns (has_metadata, has_feature_ids, has_gsh) — True if ALL GLB
    files in *tile_dir* have the expected properties.
    """
    glbs = list(tile_dir.rglob("*.glb"))
    if not glbs:
        return False, False, False
    all_meta = True
    all_fid = True
    all_gsh = True
    for glb_path in glbs:
        data = glb_path.read_bytes()
        gltf = _parse_glb_gltf_json(data)
        if gltf is None:
            all_meta = all_fid = all_gsh = False
            continue
        ext = gltf.get("extensions", {}).get("EXT_structural_metadata", {})
        tables = ext.get("propertyTables", [])
        if not tables:
            all_meta = all_gsh = False
            continue
        props = tables[0].get("properties", {})
        if "building_id" not in props or "building_name" not in props:
            all_meta = False
        if "GlobalSurfaceHash" not in props:
            all_gsh = False
        has_fid = False
        for m in gltf.get("meshes", []):
            for p in m.get("primitives", []):
                if "_FEATURE_ID_0" in p.get("attributes", {}):
                    has_fid = True
        if not has_fid:
            all_fid = False
    return all_meta, all_fid, all_gsh


def _run_export(usd_path, out_dir, *, b3dm, chunk_size=None):
    from aodt_py.cesium3dtiles.helpers import export_usd_to_cesium3dtiles
    export_usd_to_cesium3dtiles(
        usd_path, out_dir,
        split_layers=True,
        b3dm=b3dm,
        draco=False,
        gzip=False,
        chunk_size=chunk_size,
    )


class TestPipelineIntegrity:
    """End-to-end tests for GLB and B3DM, chunked and unchunked.

    Unchunked: Mago merges meshes (fewer prims than USD meshes is normal).
    Chunked: each chunk processed independently, prim count >= USD meshes.
    Both: attributes (building_id, building_name, GlobalSurfaceHash) present.
    """

    N = 20

    def test_glb_unchunked_preserves_buildings_and_attrs(self, tmp_path):
        assert shutil.which("java") is not None, "Java is required for the Mago integration test"
        assert pathlib.Path("/opt/mago-3d-tiler.jar").is_file(), (
            "Mago is required at /opt/mago-3d-tiler.jar"
        )
        usd_path = tmp_path / "scene.usd"
        _make_wide_usd(usd_path, self.N)
        out = tmp_path / "tiles"
        _run_export(usd_path, out, b3dm=False)

        tile_prims = _count_glb_mesh_prims(out / "exterior")
        assert tile_prims > 0, "No tile output produced"
        has_meta, has_fid, has_gsh = _collect_glb_metadata_attrs(out / "exterior")
        assert has_meta, "GLB tiles missing EXT_structural_metadata (building_id/building_name)"
        assert has_fid, "GLB tiles missing _FEATURE_ID_0"
        assert has_gsh, "GLB tiles missing GlobalSurfaceHash"

    @_requires_mago
    def test_glb_chunked_preserves_buildings_and_attrs(self, tmp_path):
        usd_path = tmp_path / "scene.usd"
        _make_wide_usd(usd_path, self.N)
        out = tmp_path / "tiles"
        _run_export(usd_path, out, b3dm=False, chunk_size=50.0)

        usd_count = _count_usd_meshes(usd_path)
        tile_prims = _count_glb_mesh_prims(out / "exterior")
        assert tile_prims >= usd_count, (
            f"Building loss: {usd_count} USD → {tile_prims} tile prims"
        )
        has_meta, has_fid, has_gsh = _collect_glb_metadata_attrs(out / "exterior")
        assert has_meta, "Chunked GLB tiles missing EXT_structural_metadata"
        assert has_fid, "Chunked GLB tiles missing _FEATURE_ID_0"
        assert has_gsh, "Chunked GLB tiles missing GlobalSurfaceHash"

    @_requires_mago
    def test_glb_interior_uses_per_building_pipeline(self, tmp_path):
        usd_path = tmp_path / "scene.usd"
        _make_wide_usd(usd_path, self.N, with_interior=True)
        out = tmp_path / "tiles"
        _run_export(usd_path, out, b3dm=False)

        # Only the per-building pipeline injects building attributes into
        # tiles; the merged pipeline emits attributeless content.
        has_meta, has_fid, has_gsh = _collect_glb_metadata_attrs(out / "interior")
        assert has_meta, "Interior GLB tiles missing EXT_structural_metadata (building_id/building_name)"
        assert has_fid, "Interior GLB tiles missing _FEATURE_ID_0"
        assert has_gsh, "Interior GLB tiles missing GlobalSurfaceHash"

    @_requires_mago
    def test_b3dm_unchunked_preserves_buildings_and_attrs(self, tmp_path):
        usd_path = tmp_path / "scene.usd"
        _make_wide_usd(usd_path, self.N)
        out = tmp_path / "tiles"
        _run_export(usd_path, out, b3dm=True)

        tile_prims = _count_glb_mesh_prims(out / "exterior")
        assert tile_prims > 0, "No tile output produced"
        ids, names, has_gsh = _collect_b3dm_batch_attrs(out / "exterior")
        assert ids, "B3DM tiles missing building_id"
        assert names, "B3DM tiles missing building_name"
        assert has_gsh, "B3DM tiles missing GlobalSurfaceHash"

    @_requires_mago
    def test_b3dm_chunked_preserves_buildings_and_attrs(self, tmp_path):
        usd_path = tmp_path / "scene.usd"
        _make_wide_usd(usd_path, self.N)
        out = tmp_path / "tiles"
        _run_export(usd_path, out, b3dm=True, chunk_size=50.0)

        usd_count = _count_usd_meshes(usd_path)
        tile_prims = _count_glb_mesh_prims(out / "exterior")
        assert tile_prims >= usd_count, (
            f"Building loss: {usd_count} USD → {tile_prims} tile prims"
        )
        ids, names, has_gsh = _collect_b3dm_batch_attrs(out / "exterior")
        assert ids, "Chunked B3DM tiles missing building_id"
        assert names, "Chunked B3DM tiles missing building_name"
        assert has_gsh, "Chunked B3DM tiles missing GlobalSurfaceHash"


def _make_instancer_usd(usd_path: pathlib.Path, n_instances: int = 5):
    """Create a USD with a PointInstancer using two prototype meshes (trunk + canopy)."""
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.LinearUnits.meters)
    world = UsdGeom.Xform.Define(stage, "/World")
    wp = world.GetPrim()
    wp.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set("EPSG:32610")
    wp.CreateAttribute("asim:center_lat", Sdf.ValueTypeNames.Float).Set(47.62)
    wp.CreateAttribute("asim:center_lon", Sdf.ValueTypeNames.Float).Set(-122.35)

    UsdGeom.Scope.Define(stage, "/World/vegetation")
    UsdGeom.Xform.Define(stage, "/World/vegetation/Prototypes/tree_0")

    trunk = UsdGeom.Mesh.Define(stage, "/World/vegetation/Prototypes/tree_0/trunk")
    trunk.GetPointsAttr().Set([
        Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.1, 0, 0),
        Gf.Vec3f(0, 0.1, 0), Gf.Vec3f(0, 0, 2),
    ])
    trunk.GetFaceVertexCountsAttr().Set([3, 3])
    trunk.GetFaceVertexIndicesAttr().Set([0, 1, 3, 1, 2, 3])
    trunk.GetSubdivisionSchemeAttr().Set("none")

    canopy = UsdGeom.Mesh.Define(stage, "/World/vegetation/Prototypes/tree_0/canopyCylinder")
    canopy.GetPointsAttr().Set([
        Gf.Vec3f(-0.5, -0.5, 2), Gf.Vec3f(0.5, -0.5, 2),
        Gf.Vec3f(0.5, 0.5, 2), Gf.Vec3f(-0.5, 0.5, 2),
        Gf.Vec3f(0, 0, 3),
    ])
    canopy.GetFaceVertexCountsAttr().Set([3, 3, 3, 3])
    canopy.GetFaceVertexIndicesAttr().Set([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4])
    canopy.GetSubdivisionSchemeAttr().Set("none")

    instancer = UsdGeom.PointInstancer.Define(stage, "/World/vegetation/instancer")
    instancer.GetPrototypesRel().SetTargets([
        Sdf.Path("/World/vegetation/Prototypes/tree_0"),
    ])
    positions = [Gf.Vec3f(i * 5, 0, 0) for i in range(n_instances)]
    instancer.GetPositionsAttr().Set(positions)
    instancer.GetProtoIndicesAttr().Set([0] * n_instances)

    stage.SetDefaultPrim(wp)
    stage.GetRootLayer().Save()
    return n_instances


class TestMeshPartBakedMesh:
    """Tests for mesh_part field on BakedMesh."""

    def test_from_point_instancer_populates_mesh_part(self, tmp_path):
        usd_path = tmp_path / "veg.usd"
        n = _make_instancer_usd(usd_path, 3)
        stage = Usd.Stage.Open(str(usd_path))
        from aodt_py.cesium3dtiles.usd_to_gltf import BakedMesh
        baked = BakedMesh.from_point_instancer(stage, "/World/vegetation/instancer")
        assert len(baked) == n * 2  # trunk + canopy per instance
        parts = {m.mesh_part for m in baked}
        assert "trunk" in parts
        assert "canopyCylinder" in parts

    def test_from_meshes_has_empty_mesh_part(self, tmp_path):
        usd_path = tmp_path / "building.usd"
        _make_minimal_usd(usd_path)
        stage = Usd.Stage.Open(str(usd_path))
        from aodt_py.cesium3dtiles.usd_to_gltf import BakedMesh
        baked = BakedMesh.from_meshes(stage)
        assert len(baked) > 0
        for m in baked:
            assert m.mesh_part == ""

    def test_mesh_part_grouping(self, tmp_path):
        usd_path = tmp_path / "veg.usd"
        _make_instancer_usd(usd_path, 4)
        stage = Usd.Stage.Open(str(usd_path))
        from aodt_py.cesium3dtiles.usd_to_gltf import BakedMesh
        baked = BakedMesh.from_point_instancer(stage, "/World/vegetation/instancer")
        groups: dict[str, list] = {}
        for m in baked:
            groups.setdefault(m.mesh_part, []).append(m)
        assert len(groups) == 2
        assert len(groups["trunk"]) == 4
        assert len(groups["canopyCylinder"]) == 4


class TestWhiteMaterialGltf:
    """Tests for white PBR material in glTF export."""

    def test_gltf_has_white_material(self, tmp_path):
        usd_path = tmp_path / "building.usd"
        _make_minimal_usd(usd_path)
        stage = Usd.Stage.Open(str(usd_path))
        from aodt_py.cesium3dtiles.usd_to_gltf import BakedMesh, export_to_gltf
        baked = BakedMesh.from_meshes(stage)
        out_gltf = tmp_path / "out.gltf"
        export_to_gltf(baked, out_gltf)

        gltf = json.loads(out_gltf.read_text())
        mats = gltf.get("materials", [])
        assert len(mats) >= 1
        assert mats[0]["pbrMetallicRoughness"]["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0]
        prim = gltf["meshes"][0]["primitives"][0]
        assert prim.get("material") == 0

    def test_instancer_gltf_has_white_material(self, tmp_path):
        usd_path = tmp_path / "veg.usd"
        _make_instancer_usd(usd_path, 2)
        stage = Usd.Stage.Open(str(usd_path))
        from aodt_py.cesium3dtiles.usd_to_gltf import BakedMesh, export_to_gltf
        baked = BakedMesh.from_point_instancer(stage, "/World/vegetation/instancer")
        out_gltf = tmp_path / "veg.gltf"
        export_to_gltf(baked, out_gltf)

        gltf = json.loads(out_gltf.read_text())
        mats = gltf.get("materials", [])
        assert len(mats) >= 1
        assert mats[0]["pbrMetallicRoughness"]["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0]


def test_cesium_georef_extraction_osm_and_gml_two_tiles(tmp_path):
    # OSM (Seattle)
    osm_usd = tmp_path / "seattle.usd"
    bbox = (-122.3525, 47.6208, -122.3507, 47.6220)
    try:
        osm_job.run(
            {
                "job": "osm",
                "output": str(osm_usd),
                "coords": list(bbox),
                "include_elevation": False,
                "disable_interiors": True,
                "export_formats": ["usd"],
            }
        )
    except (RuntimeError, ValueError) as e:
        if "Overpass" in str(e) or "Gateway" in str(e) or "Too Many" in str(e) or "empty" in str(e).lower():
            pytest.skip(f"Overpass API unavailable: {e}")
        raise
    crs, lat, lon, _vdatum, _cz = chelp._extract_georef(osm_usd)
    assert crs is not None
    assert lat == pytest.approx(0.5 * (bbox[1] + bbox[3]), abs=0.01)
    assert lon == pytest.approx(0.5 * (bbox[0] + bbox[2]), abs=0.01)

    # GML (Tokyo area) + tiled-usd (2 tiles)
    gml1 = SCRIPT_DIR / "gml_src" / "53393589_bldg_6697_2_op.gml"
    gml2 = SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml"
    gml_usd = tmp_path / "tokyo.usd"
    master = tmp_path / "tokyo_master.usd"
    gml_job.run(
        {
            "job": "gml",
            "publish_map_osm": False,
            "output": str(gml_usd),
            "input_files": [str(gml1), str(gml2)],
            "epsg_in": 6697,
            "epsg_out": 32654,
            "include_elevation": False,
            "disable_interiors": True,
            "export_formats": ["usd", "tiled-usd"],
            "tiledusd_output": str(master),
            "tiledusd_mode": "num_tiles",
            "tiledusd_num_tiles": 2,
        }
    )
    g_crs, g_lat, g_lon, _g_vdatum, _g_cz = chelp._extract_georef(gml_usd)
    assert g_crs == "EPSG:32654"
    assert g_lat is not None and g_lon is not None

    stage = Usd.Stage.Open(str(master))
    assert stage is not None
    prims = chelp._layer_prims(stage, "exterior")
    # Ensure Cesium layer discovery supports tiled USD composition.
    assert len(prims) >= 2

    m_crs, m_lat, m_lon, _m_vdatum, _m_cz = chelp._extract_georef(master)
    assert m_crs == g_crs
    assert m_lat is not None and m_lon is not None
    assert m_lat == pytest.approx(g_lat, abs=0.05)
    assert m_lon == pytest.approx(g_lon, abs=0.05)


# ---------------------------------------------------------------------------
# E2E attribute consistency: USD ↔ 3D Tiles
# ---------------------------------------------------------------------------

def _count_gml_source_buildings(gml_files: list[pathlib.Path]) -> set[str]:
    """Count buildings directly from GML source files.

    Returns the set of building names (GML IDs) parsed by pycitygml,
    excluding terrain structures (TINRelief / ReliefFeature).
    """
    names: set[str] = set()
    for gml_path in gml_files:
        data = pycitygml.load_city_gml_non_triangulated(str(gml_path))
        for name, structure in data.items():
            if structure["kind"] in (pycitygml.TINRelief, pycitygml.ReliefFeature):
                continue
            names.add(name)
    return names


def _usd_building_metadata(usd_path: pathlib.Path) -> dict[str, dict]:
    """Collect per-building metadata from USD.

    Returns ``{building_id: {"name": str, "gsh": list[int], "has_geometry": bool}}``.
    The building_id is the full USD prim path.
    ``has_geometry`` indicates whether the prim has non-empty points,
    faceVertexCounts, and faceVertexIndices (matching the pipeline's
    ``_collect_meshes`` filter).
    """
    stage = Usd.Stage.Open(str(usd_path))
    assert stage is not None
    result: dict[str, dict] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        p = str(prim.GetPath())
        if not p.startswith("/World/buildings/exterior") and not p.startswith("/World/tile_"):
            continue
        if "/buildings/exterior" not in p:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        has_geo = bool(points and counts and indices)
        gsh_attr = prim.GetAttribute("primvars:GlobalSurfaceHash")
        gsh = [int(v) for v in gsh_attr.Get()] if gsh_attr and gsh_attr.IsValid() and gsh_attr.Get() else []
        result[p] = {"name": prim.GetName(), "gsh": gsh, "has_geometry": has_geo}
    return result


def _parse_glb(data: bytes) -> tuple[dict, bytes]:
    """Parse GLB into (gltf_json, binary_chunk)."""
    assert data[:4] == b"glTF", f"Not a GLB: {data[:4]}"
    json_len = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + json_len])
    bin_offset = 20 + json_len
    if bin_offset + 8 <= len(data):
        bin_len = struct.unpack_from("<I", data, bin_offset)[0]
        binary = data[bin_offset + 8: bin_offset + 8 + bin_len]
    else:
        binary = b""
    return gltf, binary


def _read_string_property(gltf: dict, binary: bytes, prop: dict) -> list[str]:
    """Read a STRING property from an EXT_structural_metadata property table."""
    views = gltf.get("bufferViews", [])
    val_bv = views[prop["values"]]
    val_bytes = binary[val_bv["byteOffset"]:val_bv["byteOffset"] + val_bv["byteLength"]]
    off_bv = views[prop["stringOffsets"]]
    off_bytes = binary[off_bv["byteOffset"]:off_bv["byteOffset"] + off_bv["byteLength"]]
    n = len(off_bytes) // 4
    offsets = struct.unpack(f"<{n}I", off_bytes)
    return [val_bytes[offsets[i]:offsets[i + 1]].decode("utf-8") for i in range(n - 1)]


def _read_uint64_varlen_property(gltf: dict, binary: bytes, prop: dict) -> list[list[int]]:
    """Read a variable-length UINT64 array property from EXT_structural_metadata."""
    views = gltf.get("bufferViews", [])
    val_bv = views[prop["values"]]
    val_bytes = binary[val_bv["byteOffset"]:val_bv["byteOffset"] + val_bv["byteLength"]]
    off_bv = views[prop["arrayOffsets"]]
    off_bytes = binary[off_bv["byteOffset"]:off_bv["byteOffset"] + off_bv["byteLength"]]
    n_off = len(off_bytes) // 4
    offsets = struct.unpack(f"<{n_off}I", off_bytes)
    all_vals = np.frombuffer(val_bytes, dtype=np.uint64)
    result: list[list[int]] = []
    for i in range(n_off - 1):
        result.append([int(v) for v in all_vals[offsets[i]:offsets[i + 1]]])
    return result


def _collect_glb_building_metadata(
    tile_dir: pathlib.Path,
) -> dict[str, dict]:
    """Extract building metadata from GLB tiles with EXT_structural_metadata.

    Returns ``{building_id: {"name": str, "gsh": list[int]}}``.
    Handles gzip-compressed GLBs.
    """
    import gzip as _gzip

    result: dict[str, dict] = {}
    for glb_path in tile_dir.rglob("*.glb"):
        data = glb_path.read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = _gzip.decompress(data)
        if data[:4] != b"glTF":
            continue
        gltf, binary = _parse_glb(data)
        ext = gltf.get("extensions", {}).get("EXT_structural_metadata", {})
        tables = ext.get("propertyTables", [])
        if not tables:
            continue
        props = tables[0].get("properties", {})
        if "building_id" not in props:
            continue

        ids = _read_string_property(gltf, binary, props["building_id"])
        names = _read_string_property(gltf, binary, props["building_name"]) if "building_name" in props else [""] * len(ids)
        gsh_arrays = _read_uint64_varlen_property(gltf, binary, props["GlobalSurfaceHash"]) if "GlobalSurfaceHash" in props else [[] for _ in ids]

        assert len(set(ids)) == len(ids), (
            f"{glb_path.name}: duplicate building_ids within tile: {ids}"
        )
        for bid, bname, gsh in zip(ids, names, gsh_arrays):
            if bid not in result:
                result[bid] = {"name": bname, "gsh": gsh}
    return result


def _collect_b3dm_building_metadata(
    tile_dir: pathlib.Path,
) -> dict[str, dict]:
    """Extract building metadata from B3DM tiles.

    Returns ``{building_id: {"name": str, "gsh": list[int]}}``.
    Handles gzip-compressed B3DMs.
    """
    import gzip as _gzip

    result: dict[str, dict] = {}
    for b3dm_path in tile_dir.rglob("*.b3dm"):
        data = b3dm_path.read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = _gzip.decompress(data)
        if data[:4] != b"b3dm":
            continue
        ft_json_len = struct.unpack("<I", data[12:16])[0]
        bt_json_len = struct.unpack("<I", data[20:24])[0]
        bt_start = 28 + ft_json_len
        if bt_json_len == 0:
            continue
        table = json.loads(data[bt_start:bt_start + bt_json_len].decode("utf-8").strip())
        ids = table.get("building_id", [])
        names = table.get("building_name", [])
        gsh_arrays = table.get("GlobalSurfaceHash", [[] for _ in ids])

        assert len(set(ids)) == len(ids), (
            f"{b3dm_path.name}: duplicate building_ids within tile: {ids}"
        )
        for i, bid in enumerate(ids):
            bid = str(bid)
            bname = str(names[i]) if i < len(names) else ""
            gsh = gsh_arrays[i] if i < len(gsh_arrays) else []
            if isinstance(gsh, str):
                gsh = [k for k in gsh.split(",") if k.strip()]
            gsh = [int(v) for v in gsh] if isinstance(gsh, list) else []
            if bid not in result:
                result[bid] = {"name": bname, "gsh": gsh}
    return result


def _assert_attribute_consistency(
    usd_meta: dict[str, dict],
    tile_meta: dict[str, dict],
    label: str,
) -> None:
    """Assert full attribute consistency between USD and 3D Tiles metadata."""
    usd_ids = set(usd_meta.keys())
    tile_ids = set(tile_meta.keys())

    missing = usd_ids - tile_ids
    extra = tile_ids - usd_ids
    assert not missing, f"[{label}] {len(missing)} USD buildings missing from tiles: {sorted(missing)[:10]}"
    assert not extra, f"[{label}] {len(extra)} extra buildings in tiles not in USD: {sorted(extra)[:10]}"
    assert tile_ids == usd_ids, f"[{label}] Building ID sets differ"

    usd_names = {m["name"] for m in usd_meta.values()}
    tile_names = {m["name"] for m in tile_meta.values()}
    assert tile_names == usd_names, f"[{label}] Building name sets differ"

    for bid in usd_ids:
        usd_gsh = usd_meta[bid]["gsh"]
        tile_gsh = tile_meta[bid]["gsh"]
        assert len(tile_gsh) == len(usd_gsh), (
            f"[{label}] GSH array size mismatch for {bid}: "
            f"USD has {len(usd_gsh)}, tiles have {len(tile_gsh)}"
        )
        assert tile_gsh == usd_gsh, (
            f"[{label}] GSH values mismatch for {bid}: "
            f"USD={usd_gsh[:5]}..., tiles={tile_gsh[:5]}..."
        )


class TestAttributeConsistencyE2E:
    """End-to-end tests verifying per-building attribute consistency
    between USD source and 3D Tiles output for real OSM and GML data.
    """

    def test_osm_glb_attributes(self, tmp_path):
        """OSM → GLB (EXT_structural_metadata): attributes match USD."""
        usd = tmp_path / "scene.usd"
        tiles = tmp_path / "tiles"
        try:
            osm_job.run({
                "job": "osm",
                "output": str(usd),
                "coords": [-122.3525, 47.6208, -122.3507, 47.6220],
                "include_elevation": False,
                "disable_interiors": True,
                "export_formats": ["usd", "cesium3dtiles"],
                "cesium3dtiles_output": str(tiles),
                "cesium3dtiles_b3dm": False,
                "cesium3dtiles_chunk_size": 200,
            })
        except RuntimeError as e:
            if "Overpass" in str(e) or "Gateway" in str(e):
                pytest.skip(f"Overpass API unavailable: {e}")
            raise
        usd_meta = _usd_building_metadata(usd)
        assert usd_meta, "OSM job produced no exterior buildings"
        tile_meta = _collect_glb_building_metadata(tiles / "exterior")
        assert tile_meta, "No GLB metadata found in tiles"
        _assert_attribute_consistency(usd_meta, tile_meta, "OSM/GLB")

    def test_osm_b3dm_attributes(self, tmp_path):
        """OSM → B3DM (batch table): attributes match USD."""
        usd = tmp_path / "scene.usd"
        tiles = tmp_path / "tiles"
        try:
            osm_job.run({
                "job": "osm",
                "output": str(usd),
                "coords": [-122.3525, 47.6208, -122.3507, 47.6220],
                "include_elevation": False,
                "disable_interiors": True,
                "export_formats": ["usd", "cesium3dtiles"],
                "cesium3dtiles_output": str(tiles),
                "cesium3dtiles_b3dm": True,
                "cesium3dtiles_chunk_size": 200,
            })
        except RuntimeError as e:
            if "Overpass" in str(e) or "Gateway" in str(e):
                pytest.skip(f"Overpass API unavailable: {e}")
            raise
        usd_meta = _usd_building_metadata(usd)
        assert usd_meta, "OSM job produced no exterior buildings"
        tile_meta = _collect_b3dm_building_metadata(tiles / "exterior")
        assert tile_meta, "No B3DM metadata found in tiles"
        _assert_attribute_consistency(usd_meta, tile_meta, "OSM/B3DM")

    def test_gml_glb_attributes(self, tmp_path):
        """GML → GLB (EXT_structural_metadata): attributes match USD."""
        gml1 = SCRIPT_DIR / "gml_src" / "53393589_bldg_6697_2_op.gml"
        gml2 = SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml"
        gml_files = [gml1, gml2]
        usd = tmp_path / "scene.usd"
        tiles = tmp_path / "tiles"
        gml_job.run({
            "job": "gml",
            "publish_map_osm": False,
            "output": str(usd),
            "input_files": [str(gml1), str(gml2)],
            "epsg_in": 6697,
            "epsg_out": 32654,
            "include_elevation": False,
            "disable_interiors": True,
            "export_formats": ["usd", "cesium3dtiles"],
            "cesium3dtiles_output": str(tiles),
            "cesium3dtiles_b3dm": False,
            "cesium3dtiles_chunk_size": 200,
        })

        gml_names = _count_gml_source_buildings(gml_files)
        usd_meta = _usd_building_metadata(usd)
        assert usd_meta, "GML job produced no exterior buildings"
        assert len(usd_meta) == len(gml_names), (
            f"GML→USD count mismatch: GML has {len(gml_names)}, "
            f"USD has {len(usd_meta)}"
        )
        usd_no_geo = [k for k, v in usd_meta.items() if not v["has_geometry"]]
        assert not usd_no_geo, (
            f"{len(usd_no_geo)} USD buildings have empty geometry: "
            f"{sorted(usd_no_geo)[:10]}"
        )

        tile_meta = _collect_glb_building_metadata(tiles / "exterior")
        assert tile_meta, "No GLB metadata found in tiles"
        assert len(tile_meta) == len(gml_names), (
            f"GML→tiles count mismatch: GML has {len(gml_names)}, "
            f"tiles have {len(tile_meta)}"
        )
        _assert_attribute_consistency(usd_meta, tile_meta, "GML/GLB")

    def test_gml_b3dm_attributes(self, tmp_path):
        """GML → B3DM (batch table): attributes match USD."""
        gml1 = SCRIPT_DIR / "gml_src" / "53393589_bldg_6697_2_op.gml"
        gml2 = SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml"
        gml_files = [gml1, gml2]
        usd = tmp_path / "scene.usd"
        tiles = tmp_path / "tiles"
        gml_job.run({
            "job": "gml",
            "publish_map_osm": False,
            "output": str(usd),
            "input_files": [str(gml1), str(gml2)],
            "epsg_in": 6697,
            "epsg_out": 32654,
            "include_elevation": False,
            "disable_interiors": True,
            "export_formats": ["usd", "cesium3dtiles"],
            "cesium3dtiles_output": str(tiles),
            "cesium3dtiles_b3dm": True,
            "cesium3dtiles_chunk_size": 200,
        })

        gml_names = _count_gml_source_buildings(gml_files)
        usd_meta = _usd_building_metadata(usd)
        assert usd_meta, "GML job produced no exterior buildings"
        assert len(usd_meta) == len(gml_names), (
            f"GML→USD count mismatch: GML has {len(gml_names)}, "
            f"USD has {len(usd_meta)}"
        )
        usd_no_geo = [k for k, v in usd_meta.items() if not v["has_geometry"]]
        assert not usd_no_geo, (
            f"{len(usd_no_geo)} USD buildings have empty geometry: "
            f"{sorted(usd_no_geo)[:10]}"
        )

        tile_meta = _collect_b3dm_building_metadata(tiles / "exterior")
        assert tile_meta, "No B3DM metadata found in tiles"
        assert len(tile_meta) == len(gml_names), (
            f"GML→tiles count mismatch: GML has {len(gml_names)}, "
            f"tiles have {len(tile_meta)}"
        )
        _assert_attribute_consistency(usd_meta, tile_meta, "GML/B3DM")

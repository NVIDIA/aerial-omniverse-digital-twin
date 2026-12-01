# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate AODT pipeline output across USD, 3D Tiles, and vegetation GeoJSON.

Cross-checks GlobalSurfaceHash consistency, structural completeness,
vegetation counts, and metadata presence across all output formats.

Works on both single-scene USDs and tiled USD masters.

Usage
-----
    python validate_output.py --usd scene.usd
    python validate_output.py --usd scene.usd --tiles tiles/ --geojson veg.geojson -v
    python validate_output.py --usd scene.usd --tiled-usd master.usd --tiles tiles/
"""

from __future__ import annotations

import argparse
import gzip as gzip_mod
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

from pxr import Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "python"))
from aodt_py.usd_utils import find_prims_by_role


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

class _Reporter:
    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self.errors = 0
        self.warnings = 0
        self.sections = 0

    def section(self, title: str) -> None:
        self.sections += 1
        print(f"\n=== {title} ===")

    def ok(self, msg: str) -> None:
        if self.verbose:
            print(f"  OK   {msg}")

    def warn(self, msg: str) -> None:
        self.warnings += 1
        print(f"  WARN {msg}")

    def fail(self, msg: str) -> None:
        self.errors += 1
        print(f"  FAIL {msg}")

    def info(self, msg: str) -> None:
        print(f"  INFO {msg}")

    def summary(self) -> int:
        print("\n=== Summary ===")
        print(
            f"  {self.sections} section(s), "
            f"{self.errors} error(s), "
            f"{self.warnings} warning(s)"
        )
        return 1 if self.errors else 0


# ---------------------------------------------------------------------------
# USD helpers
# ---------------------------------------------------------------------------

def _triangle_count(mesh: UsdGeom.Mesh) -> int:
    fvc = mesh.GetFaceVertexCountsAttr().Get()
    if fvc is None:
        return 0
    return sum(max(0, int(c) - 2) for c in fvc)


def _open_stage(path: str) -> Usd.Stage | None:
    try:
        return Usd.Stage.Open(path)
    except Exception:
        return None


def _get_attr(prim, name: str):
    attr = prim.GetAttribute(name)
    if attr and attr.HasValue():
        return attr.Get()
    return None


# ---------------------------------------------------------------------------
# GLB parsing helpers
# ---------------------------------------------------------------------------

def _parse_glb_json(data: bytes) -> dict | None:
    """Parse the JSON chunk from already-decompressed GLB bytes."""
    if len(data) < 20:
        return None
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic != 0x46546C67:
        return None
    chunk_len = struct.unpack_from("<I", data, 12)[0]
    chunk_type = struct.unpack_from("<I", data, 16)[0]
    if chunk_type != 0x4E4F534A:
        return None
    try:
        return json.loads(data[20 : 20 + chunk_len])
    except json.JSONDecodeError:
        return None


def _read_glb_json(path: Path) -> dict | None:
    """Read the JSON chunk from a GLB (or gzipped GLB) file."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip_mod.decompress(data)
        except Exception:
            return None
    return _parse_glb_json(data)


def _read_b3dm_json(path: Path) -> tuple[dict | None, dict | None]:
    """Read feature table JSON and batch table JSON from a B3DM file."""
    try:
        data = path.read_bytes()
    except OSError:
        return None, None

    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip_mod.decompress(data)
        except Exception:
            return None, None

    if len(data) < 28 or data[:4] != b"b3dm":
        return None, None

    ft_json_len = struct.unpack_from("<I", data, 12)[0]
    ft_bin_len = struct.unpack_from("<I", data, 16)[0]
    bt_json_len = struct.unpack_from("<I", data, 20)[0]

    offset = 28
    ft_json = None
    if ft_json_len > 0:
        try:
            ft_json = json.loads(data[offset : offset + ft_json_len])
        except json.JSONDecodeError:
            pass
    offset += ft_json_len + ft_bin_len

    bt_json = None
    if bt_json_len > 0:
        try:
            bt_json = json.loads(data[offset : offset + bt_json_len])
        except json.JSONDecodeError:
            pass

    return ft_json, bt_json


# ---------------------------------------------------------------------------
# Tileset.json walking
# ---------------------------------------------------------------------------

def _walk_tileset(tileset: dict, base_dir: Path) -> list[Path]:
    """Collect all content URIs (resolved to file paths) from a tileset."""
    files: list[Path] = []

    def _walk(node: dict) -> None:
        content = node.get("content")
        if content:
            uri = content.get("uri") or content.get("url", "")
            if uri:
                files.append(base_dir / uri)
        for child in node.get("children", []):
            _walk(child)

    root = tileset.get("root")
    if root:
        _walk(root)
    return files


def _classify_tile_file(path: Path) -> str:
    """Return 'glb', 'b3dm', or 'unknown'."""
    suffix = path.suffix.lower()
    if suffix == ".glb":
        return "glb"
    if suffix == ".b3dm":
        return "b3dm"
    return "unknown"


def _classify_tile_layer(path: Path, base: Path) -> str:
    """Determine the layer a tile belongs to from its path."""
    try:
        rel = path.relative_to(base)
        return rel.parts[0] if rel.parts else "unknown"
    except (ValueError, IndexError):
        return "unknown"


def _count_glb_triangles(gltf: dict) -> int:
    """Count triangles from glTF index accessors (works even with Draco)."""
    accessors = gltf.get("accessors", [])
    total = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            idx = prim.get("indices")
            if idx is not None and idx < len(accessors):
                total += accessors[idx].get("count", 0) // 3
    return total


def _first_content_prefix(node: dict) -> str | None:
    """Find the first content URI prefix (layer directory) in a tileset subtree."""
    content = node.get("content", {})
    uri = content.get("uri") or content.get("url", "")
    if uri and "/" in uri:
        return uri.split("/")[0]
    for child in node.get("children", []):
        result = _first_content_prefix(child)
        if result:
            return result
    return None


def _detect_layers_from_tileset(tileset: dict) -> dict[str, dict]:
    """Extract layer names and bounding volumes from the tileset tree."""
    root = tileset.get("root", {})
    layers: dict[str, dict] = {}
    for child in root.get("children", []):
        name = _first_content_prefix(child)
        if name:
            layers[name] = {
                "boundingVolume": child.get("boundingVolume"),
                "geometricError": child.get("geometricError"),
            }
    return layers


def _region_to_degrees(region: list[float]) -> dict[str, float] | None:
    """Convert boundingVolume.region [W,S,E,N,minH,maxH] radians to degrees."""
    if not region or len(region) < 6:
        return None
    return {
        "west": math.degrees(region[0]),
        "south": math.degrees(region[1]),
        "east": math.degrees(region[2]),
        "north": math.degrees(region[3]),
        "min_height": region[4],
        "max_height": region[5],
    }


def _format_size(nbytes: int) -> str:
    if nbytes >= 1_048_576:
        return f"{nbytes / 1_048_576:.1f} MB"
    if nbytes >= 1024:
        return f"{nbytes / 1024:.0f} KB"
    return f"{nbytes} B"


def _new_layer_stats() -> dict[str, Any]:
    return {
        "file_count": 0, "total_bytes": 0, "gzip_count": 0,
        "triangle_count": 0,
        "meta_file_count": 0, "building_count": 0,
        "with_gsh": 0, "without_gsh": 0,
        "instanced_files": 0, "instance_total": 0,
        "with_mesh_part": 0, "mesh_parts": set(),
        "gsh_by_name": {},
    }


# ---------------------------------------------------------------------------
# 3D Tiles metadata extraction
# ---------------------------------------------------------------------------

def _extract_building_metadata_glb(
    gltf: dict,
) -> dict[str, Any] | None:
    """Extract per-building metadata from EXT_structural_metadata in a GLB JSON."""
    ext = (gltf.get("extensions") or {}).get("EXT_structural_metadata")
    if not ext:
        return None

    schema = ext.get("schema", {})
    tables = ext.get("propertyTables", [])
    if not tables:
        return None

    table = tables[0]
    props = table.get("properties", {})
    count = table.get("count", 0)
    class_name = table.get("class", "")

    has_gsh = "GlobalSurfaceHash" in props
    has_mp = "mesh_part" in props
    has_bid = "building_id" in props
    has_bname = "building_name" in props

    return {
        "class": class_name,
        "count": count,
        "has_GlobalSurfaceHash": has_gsh,
        "has_mesh_part": has_mp,
        "has_building_id": has_bid,
        "has_building_name": has_bname,
        "properties": list(props.keys()),
    }


def _extract_instancing_info(gltf: dict) -> dict | None:
    """Check for EXT_mesh_gpu_instancing on the root node."""
    nodes = gltf.get("nodes", [])
    if not nodes:
        return None

    for node in nodes:
        ext = (node.get("extensions") or {}).get("EXT_mesh_gpu_instancing")
        if ext:
            attrs = ext.get("attributes", {})
            accessors = gltf.get("accessors", [])
            count = 0
            has_translation = "TRANSLATION" in attrs
            has_scale = "SCALE" in attrs
            if has_translation:
                acc_idx = attrs["TRANSLATION"]
                if acc_idx < len(accessors):
                    count = accessors[acc_idx].get("count", 0)
            return {
                "has_translation": has_translation,
                "has_scale": has_scale,
                "instance_count": count,
            }
    return None


def _extract_mesh_part_strings(gltf: dict, glb_data: bytes) -> list[str]:
    """Decode mesh_part string values from the GLB binary buffer."""
    ext = (gltf.get("extensions") or {}).get("EXT_structural_metadata")
    if not ext:
        return []

    tables = ext.get("propertyTables", [])
    if not tables:
        return []

    props = tables[0].get("properties", {})
    mp = props.get("mesh_part")
    if not mp:
        return []

    vals_bv_idx = mp.get("values")
    off_bv_idx = mp.get("stringOffsets")
    if vals_bv_idx is None or off_bv_idx is None:
        return []

    buffer_views = gltf.get("bufferViews", [])
    if vals_bv_idx >= len(buffer_views) or off_bv_idx >= len(buffer_views):
        return []

    json_chunk_len = struct.unpack_from("<I", glb_data, 12)[0]
    bin_start = 20 + json_chunk_len
    padding = (4 - json_chunk_len % 4) % 4
    bin_start += padding
    bin_start += 8

    vals_bv = buffer_views[vals_bv_idx]
    off_bv = buffer_views[off_bv_idx]

    vals_offset = bin_start + vals_bv["byteOffset"]
    vals_length = vals_bv["byteLength"]
    off_offset = bin_start + off_bv["byteOffset"]
    off_length = off_bv["byteLength"]

    if vals_offset + vals_length > len(glb_data) or off_offset + off_length > len(glb_data):
        return []

    vals_bytes = glb_data[vals_offset : vals_offset + vals_length]
    off_bytes = glb_data[off_offset : off_offset + off_length]

    off_type = mp.get("stringOffsetType", "UINT32")
    fmt = "<I" if off_type == "UINT32" else "<H"
    elem_size = 4 if off_type == "UINT32" else 2
    n_offsets = len(off_bytes) // elem_size

    offsets = [struct.unpack_from(fmt, off_bytes, i * elem_size)[0] for i in range(n_offsets)]

    strings = []
    for i in range(len(offsets) - 1):
        s = vals_bytes[offsets[i] : offsets[i + 1]]
        try:
            strings.append(s.decode("utf-8"))
        except UnicodeDecodeError:
            strings.append(f"<decode_error_{i}>")

    return strings


# ---------------------------------------------------------------------------
# Section 1: USD Structural Completeness
# ---------------------------------------------------------------------------

def check_usd_structure(stage: Usd.Stage, r: _Reporter, label: str) -> dict:
    """Check USD structural completeness. Returns collected stats."""
    r.section(f"USD Structural Completeness ({label})")
    stats: dict[str, Any] = {}

    world = stage.GetPrimAtPath("/World")
    if not world.IsValid():
        r.fail("/World prim not found")
        return stats
    r.ok("/World prim present")

    ext_prims = find_prims_by_role(
        stage, "exterior",
        prim_filter=lambda p: UsdGeom.Mesh(p).GetPointsAttr().HasValue(),
    )
    n_ext = len(ext_prims)
    stats["exterior_count"] = n_ext
    if n_ext > 0:
        r.ok(f"/World/buildings/exterior: {n_ext} meshes")
    else:
        r.fail("/World/buildings/exterior: no meshes found")

    int_prims = find_prims_by_role(
        stage, "interior",
        prim_filter=lambda p: UsdGeom.Mesh(p).GetPointsAttr().HasValue(),
    )
    n_int = len(int_prims)
    stats["interior_count"] = n_int
    if n_int > 0:
        r.ok(f"/World/buildings/interior: {n_int} meshes")
    else:
        r.warn("/World/buildings/interior: not present")

    gp_prims = find_prims_by_role(stage, "ground_plane")
    if gp_prims:
        gp = gp_prims[0]
        mesh = UsdGeom.Mesh(gp)
        has_points = mesh.GetPointsAttr().HasValue() if mesh else False
        if has_points:
            r.ok("/World/ground_plane: terrain mesh present")
        else:
            r.ok("/World/ground_plane: prim present (no mesh data)")
        stats["ground_plane"] = True
    else:
        r.warn("/World/ground_plane not found (may still have georef on /World)")
        stats["ground_plane"] = False

    georef = {}
    world_prim = stage.GetPrimAtPath("/World")
    georef_prim = None
    georef_prim_label = "/World"
    if world_prim and world_prim.IsValid() and world_prim.HasAttribute("asim:crs"):
        georef_prim = world_prim
    elif gp_prims:
        georef_prim = gp_prims[0]
        georef_prim_label = "/World/ground_plane"

    if georef_prim:
        for attr_name in ("asim:crs", "asim:center_lat", "asim:center_lon", "asim:center_z"):
            val = _get_attr(georef_prim, attr_name)
            if val is not None:
                georef[attr_name] = val
            else:
                r.warn(f"{georef_prim_label} missing {attr_name}")

        if len(georef) == 4:
            r.ok(
                f"Georef ({georef_prim_label}): crs={georef['asim:crs']}, "
                f"lat={georef['asim:center_lat']:.6f}, "
                f"lon={georef['asim:center_lon']:.6f}, "
                f"z={georef['asim:center_z']:.2f}"
            )
    else:
        r.fail("No georef found on /World or /World/ground_plane")
    stats["georef"] = georef

    veg_prims = find_prims_by_role(stage, "vegetation")
    veg_count = 0
    for vp in veg_prims:
        for child in vp.GetAllChildren():
            if child.IsA(UsdGeom.PointInstancer):
                pi = UsdGeom.PointInstancer(child)
                indices = pi.GetProtoIndicesAttr().Get()
                if indices is not None:
                    veg_count += len(indices)
    stats["veg_usd_count"] = veg_count
    if veg_count > 0:
        r.ok(f"Vegetation: {veg_count} instances (PointInstancer)")
    elif veg_prims:
        r.warn("Vegetation scope exists but no instances found")
    else:
        r.info("No vegetation scope found")

    for prim in ext_prims[:3]:
        ot = _get_attr(prim, "ObjectType")
        rf = _get_attr(prim, "AerialRFMesh")
        if ot is None:
            r.warn(f"{prim.GetPath()}: missing ObjectType")
            break
        if rf is None:
            r.warn(f"{prim.GetPath()}: missing AerialRFMesh")
            break
    else:
        if ext_prims:
            r.ok("AODT attributes (ObjectType, AerialRFMesh) present on sampled buildings")

    root_layer = stage.GetRootLayer()
    custom = root_layer.customLayerData
    meta_keys = ["gis:dateOfCreation", "gis:mapCRS", "gis:version"]
    found_meta = [k for k in meta_keys if k in custom]
    missing_meta = [k for k in meta_keys if k not in custom]
    if missing_meta:
        r.warn(f"Root metadata missing: {missing_meta}")
    else:
        r.ok(f"Root metadata present: {found_meta}")

    return stats


# ---------------------------------------------------------------------------
# Section 2: GSH Consistency (USD)
# ---------------------------------------------------------------------------

def check_gsh_consistency(stage: Usd.Stage, r: _Reporter, label: str) -> dict:
    """Check GSH/SurfaceTag/MaterialTag vs triangle counts."""
    r.section(f"GlobalSurfaceHash Consistency ({label})")
    stats: dict[str, Any] = {}

    ext_prims = find_prims_by_role(
        stage, "exterior",
        prim_filter=lambda p: UsdGeom.Mesh(p).GetPointsAttr().HasValue(),
    )

    ok_count = 0
    fail_count = 0
    building_gsh: dict[str, int] = {}

    for prim in ext_prims:
        mesh = UsdGeom.Mesh(prim)
        path = str(prim.GetPath())
        name = prim.GetName()
        tri = _triangle_count(mesh)

        st = _get_attr(prim, "primvars:SurfaceTag")
        mt = _get_attr(prim, "primvars:MaterialTag")
        gsh = _get_attr(prim, "primvars:GlobalSurfaceHash")

        lengths = {"triangles": tri}
        errors_here = []
        if st is not None:
            lengths["SurfaceTag"] = len(st)
        else:
            errors_here.append("SurfaceTag missing")

        if mt is not None:
            lengths["MaterialTag"] = len(mt)
        else:
            errors_here.append("MaterialTag missing")

        if gsh is not None:
            lengths["GSH"] = len(gsh)
            building_gsh[name] = len(gsh)
            if all(h == 0 for h in gsh):
                r.warn(f"{path}: all GlobalSurfaceHash values are 0")
        else:
            errors_here.append("GlobalSurfaceHash missing")

        vals = list(lengths.values())
        if len(set(vals)) != 1 or errors_here:
            fail_count += 1
            detail = ", ".join(errors_here) if errors_here else f"lengths={lengths}"
            r.fail(f"{path}: {detail}")
        else:
            ok_count += 1

    total = ok_count + fail_count
    if total > 0:
        if fail_count == 0:
            r.ok(f"{ok_count}/{total} buildings: GSH length == triangle count")
        else:
            r.fail(f"{fail_count}/{total} buildings FAILED GSH consistency "
                   f"(see above for details)")
            r.info(f"{ok_count}/{total} buildings passed")

    stats["building_gsh"] = building_gsh

    veg_prims = find_prims_by_role(stage, "vegetation")
    for vp in veg_prims:
        for child in vp.GetAllChildren():
            if not child.IsA(UsdGeom.PointInstancer):
                continue
            pi = UsdGeom.PointInstancer(child)
            indices = pi.GetProtoIndicesAttr().Get()
            n = len(indices) if indices is not None else 0
            gsh = _get_attr(child, "primvars:GlobalSurfaceHash")
            cpath = str(child.GetPath())
            if gsh is not None:
                if len(gsh) == n:
                    r.ok(f"vegetation ({cpath}): {len(gsh)} hashes == {n} instances")
                else:
                    r.fail(f"vegetation ({cpath}): GSH={len(gsh)}, instances={n}")
                if n > 0 and all(h == 0 for h in gsh):
                    r.warn(f"vegetation ({cpath}): all GlobalSurfaceHash values are 0")
            else:
                r.warn(f"vegetation ({cpath}): GlobalSurfaceHash not present")

    return stats


# ---------------------------------------------------------------------------
# Section 3: Vegetation Count Consistency
# ---------------------------------------------------------------------------

def check_vegetation_counts(
    r: _Reporter,
    usd_count: int,
    geojson_path: str | None,
    tiles_dir: str | None,
) -> None:
    r.section("Vegetation Count Consistency")

    counts: dict[str, int | None] = {"USD PointInstancer": usd_count if usd_count > 0 else None}

    if geojson_path:
        try:
            with open(geojson_path) as f:
                gj = json.load(f)
            features = gj.get("features", [])
            meta_total = (gj.get("metadata") or {}).get("total_trees")
            gj_count = len(features)
            counts["GeoJSON features"] = gj_count
            if meta_total is not None and meta_total != gj_count:
                r.warn(
                    f"GeoJSON metadata.total_trees={meta_total} "
                    f"!= feature count={gj_count}"
                )
        except Exception as exc:
            r.fail(f"Cannot read GeoJSON: {exc}")
            counts["GeoJSON features"] = None

    if tiles_dir:
        veg_count = _count_vegetation_instances_3dtiles(Path(tiles_dir))
        if veg_count is not None:
            counts["3D Tiles instances"] = veg_count
        else:
            counts["3D Tiles instances"] = None
            r.info("No vegetation instances found in 3D Tiles")

    for source, count in counts.items():
        if count is not None:
            r.info(f"  {source:.<30s} {count}")

    non_none = {k: v for k, v in counts.items() if v is not None}
    if len(non_none) >= 2:
        vals = list(non_none.values())
        if len(set(vals)) == 1:
            r.ok(f"All {len(non_none)} sources match: {vals[0]}")
        else:
            r.fail(f"Count mismatch: {non_none}")
    elif len(non_none) == 1:
        r.info("Only one source available — no cross-check possible")
    else:
        r.info("No vegetation counts found in any source")


def check_geojson_vegetation_gsh(geojson_path: str, r: _Reporter) -> None:
    """Check that every vegetation feature in the GeoJSON has a GlobalSurfaceHash."""
    r.section("Vegetation GeoJSON \u2013 GlobalSurfaceHash")

    try:
        with open(geojson_path) as f:
            gj = json.load(f)
    except Exception as exc:
        r.fail(f"Cannot read GeoJSON: {exc}")
        return

    features = gj.get("features", [])
    if not features:
        r.info("No features in GeoJSON")
        return

    with_gsh = 0
    without_gsh = 0
    zero_gsh = 0

    for feat in features:
        props = feat.get("properties") or {}
        gsh = props.get("GlobalSurfaceHash")
        if gsh is None or gsh == "":
            without_gsh += 1
        else:
            with_gsh += 1
            if gsh == "0":
                zero_gsh += 1

    total = with_gsh + without_gsh
    if without_gsh == 0:
        r.ok(f"{with_gsh}/{total} vegetation features have GlobalSurfaceHash")
    else:
        r.fail(f"{without_gsh}/{total} vegetation features missing GlobalSurfaceHash")

    if zero_gsh > 0:
        r.warn(f"{zero_gsh}/{with_gsh} features have GlobalSurfaceHash = 0")


def _count_vegetation_instances_3dtiles(tiles_dir: Path) -> int | None:
    """Sum EXT_mesh_gpu_instancing TRANSLATION counts across vegetation GLBs."""
    veg_dir = tiles_dir / "vegetation"
    if not veg_dir.is_dir():
        return None

    total = 0
    found = False
    for glb_path in sorted(veg_dir.rglob("*.glb")):
        gltf = _read_glb_json(glb_path)
        if gltf is None:
            continue
        info = _extract_instancing_info(gltf)
        if info:
            total += info["instance_count"]
            found = True

    return total if found else None


# ---------------------------------------------------------------------------
# Section 4: 3D Tiles Structure
# ---------------------------------------------------------------------------

def check_tiles_structure(
    tiles_dir: str,
    r: _Reporter,
    usd_georef: dict | None = None,
) -> dict:
    r.section("3D Tiles Structure")
    stats: dict[str, Any] = {"building_glbs": [], "building_gsh_by_name": {}}

    base = Path(tiles_dir)
    tileset_path = base / "tileset.json"
    if not tileset_path.exists():
        r.fail("tileset.json not found")
        return stats

    try:
        raw = tileset_path.read_bytes()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip_mod.decompress(raw)
        tileset = json.loads(raw)
    except (json.JSONDecodeError, OSError) as exc:
        r.fail(f"tileset.json could not be read: {exc}")
        return stats

    root = tileset.get("root")
    asset = tileset.get("asset")
    if not root:
        r.fail("tileset.json missing 'root'")
        return stats
    if not asset:
        r.warn("tileset.json missing 'asset'")
    r.ok(f"tileset.json valid (asset version={asset.get('version', '?') if asset else '?'})")

    layer_info = _detect_layers_from_tileset(tileset)
    layer_names = sorted(layer_info.keys())
    if layer_names:
        r.ok(f"Layers: {', '.join(layer_names)}")
    else:
        r.warn("No layers detected in tileset tree")

    content_files = _walk_tileset(tileset, base)
    existing = [f for f in content_files if f.exists()]
    missing = [f for f in content_files if not f.exists()]
    if missing:
        r.fail(f"{len(missing)}/{len(content_files)} content files missing")
        for m in missing[:5]:
            r.info(f"  missing: {m}")
    else:
        r.ok(f"{len(existing)}/{len(content_files)} content files exist")

    # ------------------------------------------------------------------
    # Single pass over all content files — collect per-layer statistics
    # ------------------------------------------------------------------
    per_layer: dict[str, dict[str, Any]] = {}

    for cf in existing:
        layer = _classify_tile_layer(cf, base)
        if layer not in per_layer:
            per_layer[layer] = _new_layer_stats()
        ls = per_layer[layer]

        try:
            file_bytes = cf.read_bytes()
        except OSError:
            continue

        ls["file_count"] += 1
        ls["total_bytes"] += len(file_bytes)

        is_gzipped = file_bytes[:2] == b"\x1f\x8b"
        if is_gzipped:
            ls["gzip_count"] += 1
            try:
                file_bytes = gzip_mod.decompress(file_bytes)
            except Exception:
                continue

        suffix = cf.suffix.lower()

        if suffix == ".glb":
            gltf = _parse_glb_json(file_bytes)
            if gltf is None:
                continue

            ls["triangle_count"] += _count_glb_triangles(gltf)

            is_instanced = False
            inst = _extract_instancing_info(gltf)
            if inst:
                is_instanced = True
                ls["instanced_files"] += 1
                ls["instance_total"] += inst["instance_count"]

            meta = _extract_building_metadata_glb(gltf)
            if meta:
                ls["meta_file_count"] += 1

                if not is_instanced:
                    ls["building_count"] += meta["count"]
                    if meta["has_GlobalSurfaceHash"]:
                        ls["with_gsh"] += 1
                    else:
                        ls["without_gsh"] += 1
                    if layer == "exterior":
                        stats["building_glbs"].append(cf)

                if meta["has_mesh_part"]:
                    ls["with_mesh_part"] += 1
                    if layer == "vegetation":
                        parts = _extract_mesh_part_strings(gltf, file_bytes)
                        ls["mesh_parts"].update(parts)

        elif suffix == ".b3dm":
            _, bt = _read_b3dm_json(cf)
            if bt is None:
                continue
            if "GlobalSurfaceHash" in bt:
                ls["with_gsh"] += 1
                gsh_arrays = bt["GlobalSurfaceHash"]
                if isinstance(gsh_arrays, list):
                    ls["building_count"] += len(gsh_arrays)
                    bid = bt.get("building_name", bt.get("building_id"))
                    if isinstance(bid, list):
                        for name, arr in zip(bid, gsh_arrays, strict=True):
                            # One comma-joined decimal string per feature;
                            # older tilesets hold a list of numbers.
                            if isinstance(arr, str):
                                arr = [k for k in arr.split(",") if k.strip()]
                            if isinstance(arr, list):
                                ls["gsh_by_name"][str(name)] = len(arr)
            else:
                ls["without_gsh"] += 1

    # ------------------------------------------------------------------
    # Report per-layer summary
    # ------------------------------------------------------------------
    r.section("3D Tiles \u2013 Layer Details")

    total_triangles = 0
    for lname in sorted(per_layer.keys()):
        ls = per_layer[lname]
        size_str = _format_size(ls["total_bytes"])
        gzip_pct = (
            f"{ls['gzip_count'] / ls['file_count'] * 100:.0f}%"
            if ls["file_count"] else "0%"
        )
        r.info(f"[{lname}] {ls['file_count']} files, {size_str}, {gzip_pct} gzipped")

        if ls["triangle_count"] > 0:
            r.info(f"  Triangles: {ls['triangle_count']:,}")
            total_triangles += ls["triangle_count"]

        if lname == "exterior":
            total_gsh = ls["with_gsh"] + ls["without_gsh"]
            if total_gsh > 0:
                if ls["without_gsh"] == 0:
                    r.ok(f"  {total_gsh} exterior tile(s): all have GlobalSurfaceHash")
                else:
                    r.warn(
                        f"  {ls['without_gsh']}/{total_gsh} exterior tile(s) "
                        f"missing GlobalSurfaceHash"
                    )
            if ls["building_count"]:
                r.info(f"  Buildings in metadata: {ls['building_count']}")
            stats["building_gsh_by_name"].update(ls.get("gsh_by_name", {}))

        elif lname == "interior":
            if ls["building_count"]:
                r.info(f"  Entries in metadata: {ls['building_count']}")

        elif lname == "ground_plane":
            r.ok("  Ground plane present in 3D Tiles")

        elif lname == "vegetation":
            if ls["instanced_files"] > 0:
                r.ok(
                    f"  {ls['instanced_files']} instanced file(s), "
                    f"{ls['instance_total']:,} total instances"
                )
            if ls["with_mesh_part"] > 0:
                r.ok(
                    f"  {ls['with_mesh_part']} file(s) with "
                    f"EXT_structural_metadata (mesh_part)"
                )
                if ls["mesh_parts"]:
                    r.ok(f"  mesh_part values: {', '.join(sorted(ls['mesh_parts']))}")
            elif ls["meta_file_count"] > 0:
                r.warn("  No mesh_part found in structural metadata")
            if ls["instanced_files"] > 0 and ls["instanced_files"] == ls["file_count"]:
                r.ok("  All vegetation GLBs use EXT_mesh_gpu_instancing")
            elif ls["instanced_files"] > 0:
                r.info(
                    f"  {ls['instanced_files']}/{ls['file_count']} GLBs "
                    f"use EXT_mesh_gpu_instancing"
                )

    if total_triangles > 0:
        r.info(f"Total triangles across all layers: {total_triangles:,}")

    if "ground_plane" not in per_layer:
        r.warn("ground_plane layer not found in 3D Tiles")

    # ------------------------------------------------------------------
    # Bounding volumes
    # ------------------------------------------------------------------
    r.section("3D Tiles \u2013 Bounding Volumes")

    root_bv = root.get("boundingVolume", {})
    root_region = root_bv.get("region")
    if root_region:
        deg = _region_to_degrees(root_region)
        if deg:
            r.ok(
                f"Root region: lat=[{deg['south']:.6f}, {deg['north']:.6f}], "
                f"lon=[{deg['west']:.6f}, {deg['east']:.6f}], "
                f"height=[{deg['min_height']:.1f}, {deg['max_height']:.1f}]"
            )

            for lname, linfo in sorted(layer_info.items()):
                lbv = (linfo.get("boundingVolume") or {}).get("region")
                if lbv:
                    ld = _region_to_degrees(lbv)
                    if ld:
                        r.info(
                            f"  [{lname}] lat=[{ld['south']:.6f}, {ld['north']:.6f}], "
                            f"lon=[{ld['west']:.6f}, {ld['east']:.6f}], "
                            f"height=[{ld['min_height']:.1f}, {ld['max_height']:.1f}]"
                        )

            if usd_georef:
                usd_lat = usd_georef.get("asim:center_lat")
                usd_lon = usd_georef.get("asim:center_lon")
                if usd_lat is not None and usd_lon is not None:
                    tile_lat = (deg["south"] + deg["north"]) / 2
                    tile_lon = (deg["west"] + deg["east"]) / 2
                    dlat = abs(tile_lat - usd_lat)
                    dlon = abs(tile_lon - usd_lon)
                    if dlat < 0.01 and dlon < 0.01:
                        r.ok(
                            f"Tileset center ({tile_lat:.6f}, {tile_lon:.6f}) "
                            f"matches USD georef ({usd_lat:.6f}, {usd_lon:.6f})"
                        )
                    else:
                        r.warn(
                            f"Tileset center ({tile_lat:.6f}, {tile_lon:.6f}) "
                            f"differs from USD georef ({usd_lat:.6f}, {usd_lon:.6f}) "
                            f"by ({dlat:.6f}\u00b0, {dlon:.6f}\u00b0)"
                        )
    elif root_bv.get("box"):
        r.info("Root uses box bounding volume (no lat/lon comparison possible)")
    elif root_bv.get("sphere"):
        r.info("Root uses sphere bounding volume (no lat/lon comparison possible)")
    else:
        r.warn("No bounding volume on tileset root")

    return stats


# ---------------------------------------------------------------------------
# Section 4b: 3D Tiles vs USD GSH Cross-Check
# ---------------------------------------------------------------------------

def check_tiles_vs_usd_gsh(
    usd_building_gsh: dict[str, int],
    tiles_building_gsh: dict[str, int],
    r: _Reporter,
) -> None:
    r.section("3D Tiles vs USD GSH Cross-Check")

    if not usd_building_gsh:
        r.info("No USD building GSH data available for cross-check")
        return
    if not tiles_building_gsh:
        r.info("No 3D Tiles building GSH data available for cross-check")
        return

    matched = 0
    match_ok = 0
    match_fail = 0

    for name, usd_count in usd_building_gsh.items():
        tiles_count = tiles_building_gsh.get(name)
        if tiles_count is None:
            continue
        matched += 1
        if tiles_count == usd_count:
            match_ok += 1
            r.ok(f"{name}: GSH array length {usd_count} matches")
        else:
            match_fail += 1
            r.fail(f"{name}: 3D Tiles GSH={tiles_count}, USD triangles={usd_count}")

    usd_only = set(usd_building_gsh) - set(tiles_building_gsh)
    tiles_only = set(tiles_building_gsh) - set(usd_building_gsh)

    r.info(f"{matched}/{len(usd_building_gsh)} USD buildings matched in 3D Tiles")
    if match_fail == 0 and matched > 0:
        r.ok(f"{match_ok}/{matched} GSH array lengths match")
    if usd_only:
        r.info(f"{len(usd_only)} buildings in USD only (not in 3D Tiles metadata)")
    if tiles_only:
        r.info(f"{len(tiles_only)} buildings in 3D Tiles only (not in USD)")


# ---------------------------------------------------------------------------
# Section 5: Tiled USD vs Single USD Consistency
# ---------------------------------------------------------------------------

def check_tiled_vs_single(
    single_stage: Usd.Stage,
    tiled_stage: Usd.Stage,
    r: _Reporter,
) -> None:
    r.section("Tiled USD vs Single USD Consistency")

    s_world = single_stage.GetPrimAtPath("/World")
    s_gp = find_prims_by_role(single_stage, "ground_plane")
    s_georef_prim = None
    if s_world and s_world.IsValid() and s_world.HasAttribute("asim:crs"):
        s_georef_prim = s_world
    elif s_gp:
        s_georef_prim = s_gp[0]

    t_world = tiled_stage.GetPrimAtPath("/World")
    t_gps = find_prims_by_role(tiled_stage, "ground_plane")
    t_georef_prim = None
    if t_world and t_world.IsValid() and t_world.HasAttribute("asim:crs"):
        t_georef_prim = t_world
    elif t_gps:
        t_georef_prim = t_gps[0]

    s_center_z = None
    if s_georef_prim:
        s_center_z = _get_attr(s_georef_prim, "asim:center_z")

    t_center_zs = []
    if t_georef_prim:
        cz = _get_attr(t_georef_prim, "asim:center_z")
        if cz is not None:
            t_center_zs.append(cz)
    for gp in t_gps:
        cz = _get_attr(gp, "asim:center_z")
        if cz is not None:
            t_center_zs.append(cz)

    if s_center_z is not None and t_center_zs:
        mismatched = [z for z in t_center_zs if abs(z - s_center_z) > 0.01]
        if not mismatched:
            r.ok(f"asim:center_z consistent: {s_center_z:.4f} across single + {len(t_center_zs)} tile(s)")
        else:
            r.fail(
                f"asim:center_z mismatch: single={s_center_z:.4f}, "
                f"tiles={[f'{z:.4f}' for z in mismatched]}"
            )
    elif s_center_z is None:
        r.warn("Single USD missing asim:center_z")
    elif not t_center_zs:
        r.warn("Tiled USD missing asim:center_z on all tiles")

    s_ext = find_prims_by_role(
        single_stage, "exterior",
        prim_filter=lambda p: UsdGeom.Mesh(p).GetPointsAttr().HasValue(),
    )
    t_ext = find_prims_by_role(
        tiled_stage, "exterior",
        prim_filter=lambda p: UsdGeom.Mesh(p).GetPointsAttr().HasValue(),
    )
    s_count = len(s_ext)
    t_count = len(t_ext)
    if s_count == t_count:
        r.ok(f"Building count matches: {s_count}")
    else:
        r.fail(f"Building count mismatch: single={s_count}, tiled={t_count}")

    georef_attrs = ("asim:crs", "asim:center_lat", "asim:center_lon")
    if s_georef_prim and t_georef_prim:
        for attr in georef_attrs:
            s_val = _get_attr(s_georef_prim, attr)
            t_val = _get_attr(t_georef_prim, attr)
            if s_val is None:
                r.warn(f"{attr} not set on single USD")
            elif t_val is None:
                r.warn(f"{attr} not set on tiled USD")
            elif isinstance(s_val, float) and isinstance(t_val, float):
                if abs(s_val - t_val) < 1e-8:
                    r.ok(f"{attr} matches: {s_val}")
                else:
                    r.fail(f"{attr} mismatch: single={s_val}, tiled={t_val}")
            elif str(s_val) == str(t_val):
                r.ok(f"{attr} matches: {s_val}")
            else:
                r.fail(f"{attr} mismatch: single={s_val}, tiled={t_val}")


# ---------------------------------------------------------------------------
# Section 6: Quantized Mesh Validation
# ---------------------------------------------------------------------------

def check_quantized_mesh(terrain_dir: str, r: _Reporter) -> None:
    r.section("Quantized Mesh Validation")
    base = Path(terrain_dir)

    layer_json_path = base / "layer.json"
    if not layer_json_path.exists():
        r.fail(f"layer.json not found at {layer_json_path.resolve()}")
        return

    try:
        lj = json.loads(layer_json_path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        r.fail(f"layer.json could not be read: {exc}")
        return

    r.ok("layer.json valid")

    fmt = lj.get("format")
    if fmt:
        r.info(f"Format: {fmt}")

    scheme = lj.get("scheme")
    if scheme:
        r.info(f"Tiling scheme: {scheme}")

    version = lj.get("version")
    if version:
        r.info(f"Version: {version}")

    bounds = lj.get("bounds")
    if bounds and len(bounds) >= 4:
        r.ok(
            f"Bounds: lon=[{bounds[0]:.6f}, {bounds[2]:.6f}], "
            f"lat=[{bounds[1]:.6f}, {bounds[3]:.6f}]"
        )

    available = lj.get("available")
    if available:
        total_ranges = sum(len(level) for level in available)
        r.ok(f"{total_ranges} tile range(s) across {len(available)} zoom level(s)")
        for i, level in enumerate(available):
            tile_count = sum(
                (rng.get("endX", 0) - rng.get("startX", 0) + 1)
                * (rng.get("endY", 0) - rng.get("startY", 0) + 1)
                for rng in level
            )
            r.info(f"  Level {i}: {tile_count} tile(s)")
    else:
        r.warn("No 'available' array in layer.json")

    terrain_files = list(base.rglob("*.terrain"))
    r.info(f"{len(terrain_files)} .terrain file(s) on disk")

    if terrain_files:
        sizes = [f.stat().st_size for f in terrain_files]
        r.info(
            f"Tile sizes: min={_format_size(min(sizes))}, "
            f"max={_format_size(max(sizes))}, "
            f"total={_format_size(sum(sizes))}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate AODT pipeline output across USD, 3D Tiles, and vegetation GeoJSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python validate_output.py --usd scene.usd\n"
            "  python validate_output.py --usd scene.usd --tiles tiles/ --geojson veg.geojson -v\n"
            "  python validate_output.py --usd scene.usd --tiled-usd master.usd --tiles tiles/\n"
            "  python validate_output.py --usd scene.usd --tiles tiles/ --terrain terrain/ -v\n"
        ),
    )
    parser.add_argument("--usd", help="Path to single-scene USD file")
    parser.add_argument("--tiled-usd", help="Path to tiled USD master file")
    parser.add_argument("--tiles", help="Path to 3D Tiles output directory")
    parser.add_argument("--terrain", help="Path to quantized mesh terrain directory")
    parser.add_argument("--geojson", help="Path to vegetation GeoJSON file")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print OK for each passing check")
    args = parser.parse_args()

    if not any([args.usd, args.tiled_usd, args.tiles, args.geojson, args.terrain]):
        parser.error(
            "At least one of --usd, --tiled-usd, --tiles, --terrain, "
            "or --geojson is required"
        )

    r = _Reporter(verbose=args.verbose)
    usd_stage = None
    tiled_stage = None
    usd_stats: dict[str, Any] = {}
    tiled_stats: dict[str, Any] = {}
    gsh_stats: dict[str, Any] = {}

    if args.usd:
        usd_stage = _open_stage(args.usd)
        if usd_stage is None:
            r.fail(f"Cannot open USD: {args.usd}")
        else:
            usd_stats = check_usd_structure(usd_stage, r, "single")
            gsh_stats = check_gsh_consistency(usd_stage, r, "single")

    if args.tiled_usd:
        tiled_stage = _open_stage(args.tiled_usd)
        if tiled_stage is None:
            r.fail(f"Cannot open tiled USD: {args.tiled_usd}")
        else:
            tiled_stats = check_usd_structure(tiled_stage, r, "tiled")
            if not args.usd:
                gsh_stats = check_gsh_consistency(tiled_stage, r, "tiled")

    veg_usd_count = usd_stats.get("veg_usd_count", 0) or tiled_stats.get("veg_usd_count", 0)

    if args.geojson or veg_usd_count > 0 or args.tiles:
        check_vegetation_counts(r, veg_usd_count, args.geojson, args.tiles)

    if args.geojson:
        check_geojson_vegetation_gsh(args.geojson, r)

    usd_georef = usd_stats.get("georef") or tiled_stats.get("georef")

    tiles_stats: dict[str, Any] = {}
    if args.tiles:
        tiles_stats = check_tiles_structure(args.tiles, r, usd_georef=usd_georef)

    usd_building_gsh = gsh_stats.get("building_gsh", {})
    tiles_building_gsh = tiles_stats.get("building_gsh_by_name", {})
    if usd_building_gsh and tiles_building_gsh:
        check_tiles_vs_usd_gsh(usd_building_gsh, tiles_building_gsh, r)

    if args.terrain:
        check_quantized_mesh(args.terrain, r)

    if usd_stage and tiled_stage:
        check_tiled_vs_single(usd_stage, tiled_stage, r)

    return r.summary()


if __name__ == "__main__":
    sys.exit(main())

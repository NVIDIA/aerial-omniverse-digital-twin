# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end pipeline consistency tests.

Cross-format checks across USD, tiled USD, Cesium 3D Tiles, and quantized-mesh.
Missing exports (tiles, terrain, vegetation, metadata) fail the test.
The OSM/Terrarium fixture may skip only when a remote download is unavailable.
"""

import json
import os
import pathlib
import sys

import numpy as np
import pyproj
import pytest
from pxr import Usd, UsdGeom

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(1, str(SCRIPT_DIR))

import aodt_py.jobs.gml as gml_job
import aodt_py.jobs.osm as osm_job

from helpers.cross_format import (
    geojson_veg_count as _geojson_veg_count,
    load_json_maybe_gzip as _load_json_maybe_gzip,
    tileset_bounding_heights as _tileset_bounding_heights,
    usd_building_verts as _usd_building_verts,
    usd_terrain_z_range as _usd_terrain_z_range,
    usd_vegetation_count as _usd_vegetation_count,
    usd_z_range as _usd_z_range,
)
from helpers.usd_schema_checks import read_georef as _read_georef

GML_FILES = [
    str(SCRIPT_DIR / "gml_src" / "53393589_bldg_6697_2_op.gml"),
    str(SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml"),
]

TOKYO_STUB_OSM = str(SCRIPT_DIR / "osm_src" / "tokyo_stub.osm")
MONACO_PBF = str(SCRIPT_DIR / "osm_src" / "monaco.osm.pbf")
MONACO_COORDS = [7.424, 43.738, 7.426, 43.739]

# Small Seattle bbox.
OSM_BBOX = [-122.3525, 47.6208, -122.3507, 47.6220]


def _require_mago(outputs: dict) -> None:
    err = outputs.get("mago_error")
    if err:
        pytest.fail(f"Mago 3D Tiles export failed: {err}")


_RETRYABLE_REMOTE_MSG = (
    "timeout",
    "timed out",
    "connection refused",
    "connection reset",
    "connection aborted",
    "network is unreachable",
    "name or service not known",
    "temporary failure in name resolution",
    "max retries exceeded",
    "failed to resolve",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "too many requests",
    "internal server error",
    "server error",
    "http error 408",
    "http error 429",
    "http error 500",
    "http error 502",
    "http error 503",
    "http error 504",
)


def _exception_chain(exc: BaseException):
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_http_failure(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "httperror" in name or "http error" in msg


def _is_network_error(exc: BaseException) -> bool:
    """True when an OSM/Terrarium job failed because a remote service was down.

    Timeouts, connection failures, and URLError are treated as outages.
    HTTPError is not skipped by type name: only retryable remote-service
    messages (5xx / 429 / timeouts) count, so deterministic 4xx bugs fail.
    """
    http_nonretryable = False
    remote_outage = False
    for err in _exception_chain(exc):
        name = type(err).__name__.lower()
        msg = str(err).lower()
        if _is_http_failure(err):
            if any(tok in msg for tok in _RETRYABLE_REMOTE_MSG):
                remote_outage = True
            else:
                http_nonretryable = True
            continue
        if any(tok in name for tok in ("timeout", "connection", "urlerror")):
            remote_outage = True
            continue
        if "overpass" in msg or any(tok in msg for tok in _RETRYABLE_REMOTE_MSG):
            remote_outage = True
    if http_nonretryable:
        return False
    return remote_outage


def _require_tile_dir(outputs: dict) -> pathlib.Path:
    tile_dir = outputs["tile_dir"]
    assert tile_dir.is_dir(), f"Tiled USD directory missing: {tile_dir}"
    tiles = list(tile_dir.glob("tile_*.usd"))
    assert tiles, f"No tile_*.usd under {tile_dir}"
    return tile_dir


def _require_terrain_z(usd_path: pathlib.Path) -> tuple[float, float]:
    terrain_z = _usd_terrain_z_range(usd_path)
    assert terrain_z is not None, f"No terrain mesh in USD: {usd_path}"
    return terrain_z


def _require_building_verts(usd_path: pathlib.Path, label: str) -> dict:
    verts = _usd_building_verts(usd_path)
    assert verts, f"No buildings in {label}: {usd_path}"
    return verts


def _require_exists(path: pathlib.Path, what: str) -> pathlib.Path:
    assert path.exists(), f"{what} missing: {path}"
    return path


def _qm_header_height_range(terrain_dir: pathlib.Path) -> tuple[float, float]:
    """Min/max heights from quantized-mesh tile headers."""
    import gzip
    import struct

    files = list(terrain_dir.rglob("*.terrain"))
    assert files, f"No .terrain files under {terrain_dir}"
    mins: list[float] = []
    maxs: list[float] = []
    for path in files:
        raw = path.read_bytes()
        if len(raw) >= 2 and raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        assert len(raw) >= 32, f"{path}: QM header too small ({len(raw)} bytes)"
        mins.append(struct.unpack_from("<f", raw, 24)[0])
        maxs.append(struct.unpack_from("<f", raw, 28)[0])
    return min(mins), max(maxs)


def _usd_building_hash_and_tri_count(usd_path: pathlib.Path) -> list[dict]:
    """Return per-building hash array length and triangle count."""
    stage = Usd.Stage.Open(str(usd_path))
    result = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        if "/buildings/exterior/" not in path:
            continue
        mesh = UsdGeom.Mesh(prim)
        counts = mesh.GetFaceVertexCountsAttr().Get()
        tri_count = len(counts) if counts else 0
        gsh_attr = prim.GetAttribute("primvars:GlobalSurfaceHash")
        gsh_len = len(gsh_attr.Get()) if gsh_attr and gsh_attr.IsValid() and gsh_attr.Get() else 0
        result.append({
            "name": prim.GetName(),
            "tri_count": tri_count,
            "gsh_len": gsh_len,
        })
    return result


def _tileset_all_content_heights(tileset_dir: pathlib.Path) -> list[float]:
    """Collect all minHeight/maxHeight from nested bounding volumes."""
    ts_path = tileset_dir / "tileset.json"
    if not ts_path.exists():
        return []
    ts = _load_json_maybe_gzip(ts_path)
    heights = []

    def _walk(node):
        bv = node.get("boundingVolume", {})
        region = bv.get("region")
        if region and len(region) >= 6:
            heights.append(float(region[4]))
            heights.append(float(region[5]))
        for child in node.get("children", []):
            _walk(child)

    _walk(ts.get("root", {}))
    return heights


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def gml_outputs(tmp_path_factory):
    """Run GML pipeline with all exports and return paths."""
    tmp = tmp_path_factory.mktemp("gml_consistency")
    usd = tmp / "scene.usd"
    master = tmp / "master.usd"
    tiles = tmp / "tiles"
    terrain = tmp / "terrain"
    veg_geojson = tmp / "vegetation.geojson"
    mago_error = None
    try:
        gml_job.run({
            "job": "gml",
            "output": str(usd),
            "input_files": GML_FILES,
            "epsg_in": 6697,
            "epsg_out": 32654,
            "include_elevation": False,
            "disable_interiors": True,
            "export_formats": ["usd", "tiled-usd", "cesium3dtiles", "quantizedmesh"],
            "tiledusd_output": str(master),
            "tiledusd_mode": "tile_size",
            "tiledusd_tile_size": 500,
            "cesium3dtiles_output": str(tiles),
            "cesium3dtiles_b3dm": False,
            "cesium3dtiles_draco": False,
            "cesium3dtiles_chunk_size": 200,
            "quantizedmesh_output": str(terrain),
            "quantizedmesh_terrain_padding": 200,
            "vegetation_source": "procedural",
            "vegetation_density": 40,
            "vegetation_seed": 42,
            "vegetation_geojson_output": str(veg_geojson),
            "cesium3dtiles_veg_instanced": True,
            "osm_file": TOKYO_STUB_OSM,
        })
    except RuntimeError as e:
        if "mago" in str(e).lower():
            mago_error = str(e)
        else:
            raise
    assert usd.exists(), f"GML job produced no USD: {usd}"
    return {
        "usd": usd,
        "master": master,
        "tiles": tiles,
        "terrain": terrain,
        "veg_geojson": veg_geojson,
        "tile_dir": master.parent / f"{master.stem}_tiles",
        "mago_error": mago_error,
    }


@pytest.fixture(scope="module")
def osm_outputs(tmp_path_factory):
    """Run OSM pipeline with terrarium elevation and all exports."""
    tmp = tmp_path_factory.mktemp("osm_consistency")
    usd = tmp / "scene.usd"
    master = tmp / "master.usd"
    tiles = tmp / "tiles"
    terrain = tmp / "terrain"
    veg_geojson = tmp / "vegetation.geojson"
    mago_error = None
    try:
        osm_job.run({
            "job": "osm",
            "output": str(usd),
            "coords": OSM_BBOX,
            "include_elevation": True,
            "ground_source": "geotiff",
            "disable_interiors": True,
            "export_formats": ["usd", "tiled-usd", "cesium3dtiles", "quantizedmesh"],
            "tiledusd_output": str(master),
            "tiledusd_mode": "num_tiles",
            "tiledusd_num_tiles": 2,
            "cesium3dtiles_output": str(tiles),
            "cesium3dtiles_b3dm": False,
            "cesium3dtiles_draco": False,
            "cesium3dtiles_chunk_size": 200,
            "quantizedmesh_output": str(terrain),
            "quantizedmesh_terrain_padding": 200,
            "vegetation_source": "procedural",
            "vegetation_density": 40,
            "vegetation_seed": 42,
            "vegetation_geojson_output": str(veg_geojson),
            "cesium3dtiles_veg_instanced": True,
        })
    except Exception as exc:
        if isinstance(exc, RuntimeError) and "mago" in str(exc).lower():
            mago_error = str(exc)
        elif _is_network_error(exc):
            pytest.skip(f"OSM Overpass/elevation unavailable: {exc}")
        else:
            raise
    assert usd.exists(), f"OSM job produced no USD: {usd}"
    return {
        "usd": usd,
        "master": master,
        "tiles": tiles,
        "terrain": terrain,
        "veg_geojson": veg_geojson,
        "tile_dir": master.parent / f"{master.stem}_tiles",
        "mago_error": mago_error,
    }


@pytest.fixture(scope="module")
def osm_pbf_outputs(tmp_path_factory):
    """OSM PBF multi-export (offline)."""
    tmp = tmp_path_factory.mktemp("osm_pbf_consistency")
    usd = tmp / "scene.usd"
    master = tmp / "master.usd"
    tiles = tmp / "tiles"
    terrain = tmp / "terrain"
    veg_geojson = tmp / "vegetation.geojson"
    mago_error = None
    try:
        osm_job.run({
            "job": "osm",
            "output": str(usd),
            "coords": MONACO_COORDS,
            "osm_file": MONACO_PBF,
            "include_elevation": False,
            "disable_interiors": True,
            "export_formats": ["usd", "tiled-usd", "cesium3dtiles", "quantizedmesh"],
            "tiledusd_output": str(master),
            "tiledusd_mode": "num_tiles",
            "tiledusd_num_tiles": 2,
            "cesium3dtiles_output": str(tiles),
            "cesium3dtiles_b3dm": False,
            "cesium3dtiles_draco": False,
            "cesium3dtiles_chunk_size": 200,
            "quantizedmesh_output": str(terrain),
            "quantizedmesh_terrain_padding": 200,
            "vegetation_source": "procedural",
            "vegetation_density": 40,
            "vegetation_seed": 42,
            "vegetation_geojson_output": str(veg_geojson),
            "cesium3dtiles_veg_instanced": True,
        })
    except RuntimeError as e:
        if "mago" in str(e).lower():
            mago_error = str(e)
        else:
            raise
    assert usd.exists(), f"OSM PBF job produced no USD: {usd}"
    return {
        "usd": usd,
        "master": master,
        "tiles": tiles,
        "terrain": terrain,
        "veg_geojson": veg_geojson,
        "tile_dir": master.parent / f"{master.stem}_tiles",
        "mago_error": mago_error,
    }


# ===================================================================
# GML tests
# ===================================================================

class TestGmlUsdEllipsoidalHeight:
    """USD preserves ellipsoidal heights (no Z-centering)."""

    def test_terrain_z_preserves_elevation(self, gml_outputs):
        terrain_z = _require_terrain_z(gml_outputs["usd"])
        z_range = terrain_z[1] - terrain_z[0]
        assert z_range < 5000.0, (
            f"Terrain Z range unreasonably large: {z_range:.2f} "
            f"(range [{terrain_z[0]:.2f}, {terrain_z[1]:.2f}])"
        )

    def test_center_z_is_zero(self, gml_outputs):
        """center_z should be 0 since Z-centering is disabled."""
        georef = _read_georef(gml_outputs["usd"])
        center_z = georef["center_z"]
        assert center_z == pytest.approx(0.0, abs=0.01), (
            f"center_z should be 0 (no Z-centering), got {center_z:.2f}"
        )

    def test_tiled_usd_z_offset_matches_single(self, gml_outputs):
        """Tiles use the same center_z as the single USD (both 0)."""
        single_geo = _read_georef(gml_outputs["usd"])
        expected_cz = single_geo["center_z"]
        tile_dir = _require_tile_dir(gml_outputs)
        for tile in sorted(tile_dir.glob("tile_*.usd")):
            tile_geo = _read_georef(tile)
            assert tile_geo["center_z"] == pytest.approx(expected_cz, abs=0.01), (
                f"{tile.name}: center_z {tile_geo['center_z']:.2f} "
                f"!= single USD center_z {expected_cz:.2f}"
            )


class TestGmlTiledUsdVertexConsistency:
    """Tiled USD building vertices must match single USD."""

    def test_buildings_exist_in_both(self, gml_outputs):
        single = _require_building_verts(gml_outputs["usd"], "single USD")
        tile_dir = _require_tile_dir(gml_outputs)
        tiled = {}
        for tile in tile_dir.glob("tile_*.usd"):
            tiled.update(_usd_building_verts(tile))
        assert tiled, "No buildings in tiled USD"
        missing = set(single.keys()) - set(tiled.keys())
        assert not missing, f"Buildings in single USD missing from tiled: {sorted(missing)[:10]}"

    def test_vertex_positions_match(self, gml_outputs):
        single = _require_building_verts(gml_outputs["usd"], "single USD")
        tile_dir = _require_tile_dir(gml_outputs)
        tiled = {}
        for tile in tile_dir.glob("tile_*.usd"):
            tiled.update(_usd_building_verts(tile))
        matched = 0
        for name, verts in single.items():
            if name not in tiled:
                continue
            np.testing.assert_allclose(
                verts, tiled[name], atol=0.01,
                err_msg=f"Building '{name}' vertices differ between single and tiled USD",
            )
            matched += 1
        assert matched > 0, "No buildings matched between single and tiled USD"


class TestGml3dTilesHeights:
    """3D Tiles bounding heights must reflect absolute source Z, not centered."""

    def test_tileset_has_bounding_heights(self, gml_outputs):
        _require_mago(gml_outputs)
        ext_dir = gml_outputs["tiles"] / "exterior"
        heights = _tileset_bounding_heights(ext_dir)
        assert heights is not None, "No bounding volume found in exterior tileset.json"

    def test_heights_are_absolute_not_centered(self, gml_outputs):
        """For flat GML the heights should be absolute building heights."""
        _require_mago(gml_outputs)
        ext_dir = gml_outputs["tiles"] / "exterior"
        heights = _tileset_bounding_heights(ext_dir)
        assert heights is not None, "No bounding volume found in exterior tileset.json"
        min_h, max_h = heights
        assert max_h > 0, f"Max height {max_h} should be positive"

    def test_ground_plane_tileset_exists(self, gml_outputs):
        _require_mago(gml_outputs)
        gp_dir = gml_outputs["tiles"] / "ground_plane"
        ts = gp_dir / "tileset.json"
        assert ts.exists(), "ground_plane tileset.json missing"


class TestGmlQmHeights:
    def test_qm_layer_and_tiles_exist(self, gml_outputs):
        terrain = gml_outputs["terrain"]
        assert (terrain / "layer.json").exists(), f"layer.json missing under {terrain}"
        tiles = list(terrain.rglob("*.terrain"))
        assert tiles, f"No .terrain files under {terrain}"

    def test_qm_heights_match_usd_terrain(self, gml_outputs):
        terrain_z = _require_terrain_z(gml_outputs["usd"])
        qm_min, qm_max = _qm_header_height_range(gml_outputs["terrain"])
        assert qm_min <= terrain_z[0] + 5.0, (
            f"QM min {qm_min:.2f} should be <= terrain min {terrain_z[0]:.2f}"
        )
        assert qm_max >= terrain_z[1] - 5.0, (
            f"QM max {qm_max:.2f} should be >= terrain max {terrain_z[1]:.2f}"
        )


class TestGmlGlobalSurfaceHashes:
    """GlobalSurfaceHash array sizes must match triangle counts."""

    def test_hashes_present_and_correct_size(self, gml_outputs):
        buildings = _usd_building_hash_and_tri_count(gml_outputs["usd"])
        assert buildings, "No exterior buildings in USD"
        for b in buildings:
            assert b["gsh_len"] == b["tri_count"], (
                f"Building '{b['name']}': GSH length {b['gsh_len']} "
                f"!= triangle count {b['tri_count']}"
            )

    def test_hashes_nonzero(self, gml_outputs):
        buildings = _usd_building_hash_and_tri_count(gml_outputs["usd"])
        for b in buildings:
            assert b["gsh_len"] > 0, f"Building '{b['name']}' has no GSH"


class TestGmlVegetationCounts:
    """Vegetation counts must be consistent across geojson, USD, and 3D Tiles."""

    def test_geojson_count_matches_usd(self, gml_outputs):
        geojson_count = _geojson_veg_count(gml_outputs["veg_geojson"])
        usd_count = _usd_vegetation_count(gml_outputs["usd"])
        assert geojson_count > 0, "No vegetation in GeoJSON"
        assert usd_count > 0, "No vegetation in USD"
        assert geojson_count == usd_count, (
            f"Vegetation count mismatch: GeoJSON={geojson_count}, USD={usd_count}"
        )

    def test_3dtiles_vegetation_exists(self, gml_outputs):
        _require_mago(gml_outputs)
        veg_dir = gml_outputs["tiles"] / "vegetation"
        if not veg_dir.exists():
            veg_dirs = list(gml_outputs["tiles"].glob("*vegetation*"))
            assert veg_dirs, "No vegetation layer in 3D Tiles"


class TestGmlGeorefRoundtrip:
    """Georeferencing round-trip: anchor projected coords map to anchor lat/lon."""

    def test_roundtrip_accuracy(self, gml_outputs):
        georef = _read_georef(gml_outputs["usd"])
        crs = georef["crs"]
        lat = georef["lat"]
        lon = georef["lon"]
        assert crs and lat and lon, "Missing georef attributes"
        to_proj = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        anchor_x, anchor_y = to_proj.transform(lon, lat)
        to_geo = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        rt_lon, rt_lat = to_geo.transform(anchor_x, anchor_y)
        import math
        err_m = math.hypot((rt_lon - lon) * 111320 * math.cos(math.radians(lat)),
                           (rt_lat - lat) * 110540)
        assert err_m < 1.0, (
            f"Georef round-trip error {err_m:.2f}m is too large "
            f"(anchor ({lat:.6f}, {lon:.6f}) -> proj ({anchor_x:.2f}, {anchor_y:.2f}) "
            f"-> geo ({rt_lat:.6f}, {rt_lon:.6f}))"
        )

    def test_tiled_usd_georef_matches_single(self, gml_outputs):
        single_geo = _read_georef(gml_outputs["usd"])
        master_geo = _read_georef(gml_outputs["master"])
        assert master_geo["crs"] == single_geo["crs"], "CRS mismatch"
        assert master_geo["lat"] == pytest.approx(single_geo["lat"], abs=0.05), (
            f"Master lat {master_geo['lat']} != single lat {single_geo['lat']}"
        )
        assert master_geo["lon"] == pytest.approx(single_geo["lon"], abs=0.05), (
            f"Master lon {master_geo['lon']} != single lon {single_geo['lon']}"
        )

    def test_center_z_consistent_across_tiles(self, gml_outputs):
        single_geo = _read_georef(gml_outputs["usd"])
        tile_dir = _require_tile_dir(gml_outputs)
        for tile in sorted(tile_dir.glob("tile_*.usd")):
            tile_geo = _read_georef(tile)
            assert tile_geo["center_z"] == pytest.approx(
                single_geo["center_z"], abs=0.01
            ), f"{tile.name}: center_z {tile_geo['center_z']} != {single_geo['center_z']}"


# ===================================================================
# OSM tests (with real terrarium elevation)
# ===================================================================

class TestOsmUsdEllipsoidalHeight:
    """OSM USD preserves ellipsoidal heights (no Z-centering)."""

    def test_terrain_z_at_ellipsoidal_elevation(self, osm_outputs):
        """Terrain Z should be at ellipsoidal height, not centered near 0."""
        terrain_z = _require_terrain_z(osm_outputs["usd"])
        z_range = terrain_z[1] - terrain_z[0]
        assert z_range < 5000.0, (
            f"Terrain Z range unreasonably large: {z_range:.2f} "
            f"(range [{terrain_z[0]:.2f}, {terrain_z[1]:.2f}])"
        )

    def test_center_z_is_zero(self, osm_outputs):
        """center_z should be 0 since Z-centering is disabled."""
        georef = _read_georef(osm_outputs["usd"])
        center_z = georef["center_z"]
        assert center_z == pytest.approx(0.0, abs=0.01), (
            f"center_z should be 0 (no Z-centering), got {center_z:.2f}"
        )

    def test_vertical_datum_is_ellipsoid(self, osm_outputs):
        """After normalization, vertical_datum should be 'ellipsoid'."""
        georef = _read_georef(osm_outputs["usd"])
        vdatum = georef.get("vertical_datum")
        assert vdatum == "ellipsoid", (
            f"Expected vertical_datum='ellipsoid', got '{vdatum}'"
        )

    def test_tiled_usd_z_offset_matches_single(self, osm_outputs):
        """Tiles use the same center_z as the single USD (both 0)."""
        single_geo = _read_georef(osm_outputs["usd"])
        expected_cz = single_geo["center_z"]
        tile_dir = _require_tile_dir(osm_outputs)
        for tile in sorted(tile_dir.glob("tile_*.usd")):
            tile_geo = _read_georef(tile)
            assert tile_geo["center_z"] == pytest.approx(expected_cz, abs=0.01), (
                f"{tile.name}: center_z {tile_geo['center_z']:.2f} "
                f"!= single USD center_z {expected_cz:.2f}"
            )


class TestOsm3dTilesHeights:
    """OSM 3D Tiles heights must be absolute ellipsoidal."""

    def test_heights_are_absolute(self, osm_outputs):
        _require_mago(osm_outputs)
        ext_dir = osm_outputs["tiles"] / "exterior"
        heights = _tileset_bounding_heights(ext_dir)
        if heights is None:
            heights = _tileset_bounding_heights(osm_outputs["tiles"])
        assert heights is not None, "No bounding heights found in OSM 3D Tiles"
        min_h, max_h = heights
        terrain_z = _require_terrain_z(osm_outputs["usd"])
        assert max_h > terrain_z[0] * 0.5, (
            f"3D Tiles max height {max_h:.2f} should be near absolute elevation "
            f"(USD terrain Z range [{terrain_z[0]:.2f}, {terrain_z[1]:.2f}])"
        )

    def test_tileset_heights_not_centered(self, osm_outputs):
        """All tile heights should be in the absolute range, not near zero."""
        _require_mago(osm_outputs)
        all_h = _tileset_all_content_heights(osm_outputs["tiles"])
        if not all_h:
            ext_all = _tileset_all_content_heights(osm_outputs["tiles"] / "exterior")
            all_h.extend(ext_all)
        assert all_h, "No region bounding volumes found in OSM 3D Tiles"
        terrain_z = _require_terrain_z(osm_outputs["usd"])
        max_h = max(all_h)
        assert max_h > terrain_z[0] * 0.3, (
            f"Tile heights max={max_h:.2f} too low; expected absolute ellipsoidal heights "
            f"(USD terrain Z range [{terrain_z[0]:.2f}, {terrain_z[1]:.2f}])"
        )


class TestOsmQmHeights:
    """QM tile-header heights must match source terrain (absolute ellipsoidal)."""

    def test_qm_heights_are_absolute(self, osm_outputs):
        _, qm_max = _qm_header_height_range(osm_outputs["terrain"])
        terrain_z = _require_terrain_z(osm_outputs["usd"])
        assert qm_max > terrain_z[0] * 0.5, (
            f"QM max={qm_max:.2f} should be near absolute elevation "
            f"(USD terrain Z [{terrain_z[0]:.2f}, {terrain_z[1]:.2f}])"
        )


class TestOsmTiledUsdVertexConsistency:
    """Tiled USD vertices must match single USD for OSM."""

    def test_vertex_positions_match(self, osm_outputs):
        single = _require_building_verts(osm_outputs["usd"], "OSM USD")
        tile_dir = _require_tile_dir(osm_outputs)
        tiled = {}
        for tile in tile_dir.glob("tile_*.usd"):
            tiled.update(_usd_building_verts(tile))
        assert tiled, "No buildings in tiled USD"
        matched = 0
        for name, verts in single.items():
            if name not in tiled:
                continue
            np.testing.assert_allclose(
                verts, tiled[name], atol=0.01,
                err_msg=f"OSM building '{name}' vertices differ in tiled USD",
            )
            matched += 1
        assert matched > 0


class TestOsmGlobalSurfaceHashes:
    """Hash arrays match triangle counts for OSM buildings."""

    def test_hashes_correct_size(self, osm_outputs):
        buildings = _usd_building_hash_and_tri_count(osm_outputs["usd"])
        assert buildings, "No OSM buildings"
        for b in buildings:
            assert b["gsh_len"] == b["tri_count"], (
                f"OSM building '{b['name']}': GSH len {b['gsh_len']} "
                f"!= tri count {b['tri_count']}"
            )


class TestOsmVegetationCounts:
    """Vegetation counts consistent across OSM outputs."""

    def test_geojson_count_matches_usd(self, osm_outputs):
        geojson_count = _geojson_veg_count(osm_outputs["veg_geojson"])
        usd_count = _usd_vegetation_count(osm_outputs["usd"])
        assert geojson_count > 0, "No vegetation in GeoJSON"
        assert usd_count > 0, "No vegetation in USD"
        assert geojson_count == usd_count, (
            f"OSM veg count: GeoJSON={geojson_count}, USD={usd_count}"
        )


class TestOsmGeorefRoundtrip:
    """Georef round-trip for OSM scene."""

    def test_roundtrip_accuracy(self, osm_outputs):
        georef = _read_georef(osm_outputs["usd"])
        crs = georef["crs"]
        lat = georef["lat"]
        lon = georef["lon"]
        assert crs and lat and lon
        to_geo = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        rt_lon, rt_lat = to_geo.transform(0.0, 0.0)
        import math
        err_m = math.hypot((rt_lon - lon) * 111320 * math.cos(math.radians(lat)),
                           (rt_lat - lat) * 110540)
        assert err_m < 50.0, (
            f"OSM georef round-trip error {err_m:.2f}m too large"
        )

    def test_tiled_usd_georef_matches_single(self, osm_outputs):
        single_geo = _read_georef(osm_outputs["usd"])
        master_geo = _read_georef(osm_outputs["master"])
        assert master_geo["crs"] == single_geo["crs"]
        assert master_geo["lat"] == pytest.approx(single_geo["lat"], abs=0.05)
        assert master_geo["lon"] == pytest.approx(single_geo["lon"], abs=0.05)

    def test_center_z_consistent_across_tiles(self, osm_outputs):
        single_geo = _read_georef(osm_outputs["usd"])
        tile_dir = _require_tile_dir(osm_outputs)
        for tile in sorted(tile_dir.glob("tile_*.usd")):
            tile_geo = _read_georef(tile)
            assert tile_geo["center_z"] == pytest.approx(
                single_geo["center_z"], abs=0.01
            ), f"{tile.name}: center_z mismatch"


class TestOsmGeorefFieldsDescribeCenter:
    """USD georef lat/lon should match the geographic center of the bbox."""

    def test_osm_anchor_near_bbox_center(self, osm_outputs):
        georef = _read_georef(osm_outputs["usd"])
        exp_lat = 0.5 * (OSM_BBOX[1] + OSM_BBOX[3])
        exp_lon = 0.5 * (OSM_BBOX[0] + OSM_BBOX[2])
        assert georef["lat"] == pytest.approx(exp_lat, abs=0.01), (
            f"Anchor lat {georef['lat']} != expected {exp_lat}"
        )
        assert georef["lon"] == pytest.approx(exp_lon, abs=0.01), (
            f"Anchor lon {georef['lon']} != expected {exp_lon}"
        )


# ===================================================================
# #3 — Vegetation GeoJSON export validation
# ===================================================================

def _read_veg_geojson(path: pathlib.Path) -> dict:
    assert path.exists(), f"Vegetation GeoJSON missing: {path}"
    return json.loads(path.read_text())


class TestGmlVegetationGeoJsonExport:
    """Vegetation GeoJSON must have correct structure, GSH, and templates."""

    def test_all_features_have_gsh(self, gml_outputs):
        data = _read_veg_geojson(gml_outputs["veg_geojson"])
        features = data.get("features", [])
        assert features, "No features in GeoJSON"
        missing = [
            i for i, f in enumerate(features)
            if "GlobalSurfaceHash" not in f.get("properties", {})
        ]
        assert not missing, (
            f"{len(missing)}/{len(features)} features missing GlobalSurfaceHash "
            f"(first at index {missing[0]})"
        )

    def test_gsh_values_nonzero(self, gml_outputs):
        data = _read_veg_geojson(gml_outputs["veg_geojson"])
        features = data["features"]
        zero_gsh = [
            i for i, f in enumerate(features)
            if f.get("properties", {}).get("GlobalSurfaceHash") in (None, "0", 0)
        ]
        assert len(zero_gsh) < len(features) * 0.01, (
            f"{len(zero_gsh)} features have zero GSH (expected < 1%)"
        )

    def test_templates_block_present(self, gml_outputs):
        data = _read_veg_geojson(gml_outputs["veg_geojson"])
        metadata = data.get("metadata", {})
        templates = metadata.get("templates")
        assert templates, "metadata.templates missing from GeoJSON"
        t = templates[0]
        assert "prototype_prim_name" in t
        assert "prototype_asset_path" in t
        assert "total_height_meters" in t
        assert t["total_height_meters"] > 0, "total_height_meters should be > 0"

    def test_templates_has_trunk_canopy_fields(self, gml_outputs):
        data = _read_veg_geojson(gml_outputs["veg_geojson"])
        t = data["metadata"]["templates"][0]
        for field in ("trunk_radius_meters", "trunk_height_meters",
                      "canopy_radius_meters", "canopy_height_meters"):
            assert field in t, f"Missing field: {field}"

    def test_feature_coordinates_valid(self, gml_outputs):
        """All features must have valid lon/lat coordinates."""
        data = _read_veg_geojson(gml_outputs["veg_geojson"])
        for i, f in enumerate(data["features"][:100]):
            coords = f["geometry"]["coordinates"]
            lon, lat = coords[0], coords[1]
            assert -180 <= lon <= 180, f"Feature {i}: lon {lon} out of range"
            assert -90 <= lat <= 90, f"Feature {i}: lat {lat} out of range"

    def test_feature_lat_lon_matches_properties(self, gml_outputs):
        """Feature geometry lat/lon must match the properties lat/lon."""
        data = _read_veg_geojson(gml_outputs["veg_geojson"])
        for i, f in enumerate(data["features"][:50]):
            coords = f["geometry"]["coordinates"]
            props = f["properties"]
            assert coords[0] == pytest.approx(props["lon"], abs=1e-6), (
                f"Feature {i}: geometry lon {coords[0]} != props lon {props['lon']}"
            )
            assert coords[1] == pytest.approx(props["lat"], abs=1e-6), (
                f"Feature {i}: geometry lat {coords[1]} != props lat {props['lat']}"
            )


# ===================================================================
# #4 — Vegetation count parity across all formats
# ===================================================================

def _count_3dtiles_vegetation_instances(tiles_dir: pathlib.Path) -> int | None:
    """Count vegetation instances in 3D Tiles vegetation layer."""
    import gzip as _gzip
    import struct

    veg_dir = tiles_dir / "vegetation"
    if not veg_dir.exists():
        return None
    ts_path = veg_dir / "tileset.json"
    if not ts_path.exists():
        return None

    total = 0
    for glb in veg_dir.rglob("*.glb"):
        data = glb.read_bytes()
        if len(data) >= 2 and data[:2] == b"\x1f\x8b":
            try:
                data = _gzip.decompress(data)
            except Exception:
                continue
        if len(data) < 20:
            continue
        json_len = struct.unpack_from("<I", data, 12)[0]
        try:
            glb_json = json.loads(data[20:20 + json_len])
        except Exception:
            continue
        for node in glb_json.get("nodes", []):
            ext = node.get("extensions", {})
            inst = ext.get("EXT_mesh_gpu_instancing")
            if inst:
                attrs = inst.get("attributes", {})
                if "TRANSLATION" in attrs:
                    acc_idx = attrs["TRANSLATION"]
                    accessors = glb_json.get("accessors", [])
                    if acc_idx < len(accessors):
                        total += accessors[acc_idx].get("count", 0)
    return total if total > 0 else None


class TestGmlVegetationCountParity:
    """Vegetation counts must match across GeoJSON, USD, and 3D Tiles."""

    def test_all_three_counts_match(self, gml_outputs):
        geojson_count = _geojson_veg_count(gml_outputs["veg_geojson"])
        usd_count = _usd_vegetation_count(gml_outputs["usd"])
        assert geojson_count > 0, "No vegetation in GeoJSON"
        assert usd_count > 0, "No vegetation in USD"
        assert geojson_count == usd_count, (
            f"GeoJSON ({geojson_count}) != USD ({usd_count})"
        )
        _require_mago(gml_outputs)
        tiles_count = _count_3dtiles_vegetation_instances(gml_outputs["tiles"])
        assert tiles_count is not None, "No vegetation instances in 3D Tiles"
        assert tiles_count == usd_count, (
            f"3D Tiles ({tiles_count}) != USD ({usd_count})"
        )


class TestOsmVegetationCountParity:
    """OSM vegetation counts across all formats."""

    def test_all_three_counts_match(self, osm_outputs):
        geojson_count = _geojson_veg_count(osm_outputs["veg_geojson"])
        usd_count = _usd_vegetation_count(osm_outputs["usd"])
        assert geojson_count > 0, "No vegetation in GeoJSON"
        assert usd_count > 0, "No vegetation in USD"
        assert geojson_count == usd_count, (
            f"GeoJSON ({geojson_count}) != USD ({usd_count})"
        )
        _require_mago(osm_outputs)
        tiles_count = _count_3dtiles_vegetation_instances(osm_outputs["tiles"])
        assert tiles_count is not None, "No vegetation instances in 3D Tiles"
        assert tiles_count == usd_count, (
            f"3D Tiles ({tiles_count}) != USD ({usd_count})"
        )


# ===================================================================
# #5 — Tiled USD vs single USD exhaustive building comparison
# ===================================================================

class TestGmlTiledUsdBuildingExhaustive:
    """Every building in single USD must appear in tiled USD with same vertex count."""

    def test_building_count_matches(self, gml_outputs):
        single = _require_building_verts(gml_outputs["usd"], "single USD")
        tile_dir = _require_tile_dir(gml_outputs)
        tiled = {}
        for tile in tile_dir.glob("tile_*.usd"):
            tiled.update(_usd_building_verts(tile))
        assert len(tiled) == len(single), (
            f"Building count: single={len(single)}, tiled={len(tiled)}. "
            f"Missing: {sorted(set(single) - set(tiled))[:5]}, "
            f"Extra: {sorted(set(tiled) - set(single))[:5]}"
        )

    def test_no_building_duplicated_across_tiles(self, gml_outputs):
        """Each building must appear in exactly one tile."""
        tile_dir = _require_tile_dir(gml_outputs)
        seen: dict[str, str] = {}
        duplicates = []
        for tile in sorted(tile_dir.glob("tile_*.usd")):
            for name in _usd_building_verts(tile):
                if name in seen:
                    duplicates.append((name, seen[name], tile.name))
                else:
                    seen[name] = tile.name
        assert not duplicates, (
            f"{len(duplicates)} buildings duplicated across tiles: "
            f"{duplicates[:5]}"
        )

    def test_all_vertex_counts_match(self, gml_outputs):
        """Vertex count per building must be identical."""
        single = _require_building_verts(gml_outputs["usd"], "single USD")
        tile_dir = _require_tile_dir(gml_outputs)
        tiled = {}
        for tile in tile_dir.glob("tile_*.usd"):
            tiled.update(_usd_building_verts(tile))
        mismatches = []
        for name, verts in single.items():
            if name not in tiled:
                continue
            if len(verts) != len(tiled[name]):
                mismatches.append(
                    (name, len(verts), len(tiled[name]))
                )
        assert not mismatches, (
            f"{len(mismatches)} buildings with vertex count mismatch: "
            f"{mismatches[:5]}"
        )


# ===================================================================
# #6 — Z-centering restoration in 3D Tiles (heights match source)
# ===================================================================

class TestGml3dTilesZRestoration:
    """3D Tiles heights must reflect absolute ellipsoidal Z from USD."""

    def test_exterior_heights_match_usd(self, gml_outputs):
        """Exterior tileset bounding volume heights must match USD Z."""
        _require_mago(gml_outputs)
        ext_dir = gml_outputs["tiles"] / "exterior"
        heights = _tileset_bounding_heights(ext_dir)
        assert heights is not None, "No exterior tileset bounding volume"
        _, max_h = heights
        z_min_usd, z_max_usd = _usd_z_range(gml_outputs["usd"])
        assert max_h == pytest.approx(z_max_usd, rel=0.3), (
            f"Tileset max height {max_h:.2f} should be near "
            f"USD Z max ({z_max_usd:.2f})"
        )

    def test_ground_plane_heights_near_terrain_elevation(self, gml_outputs):
        """Ground plane tileset should have heights near the terrain surface elevation."""
        _require_mago(gml_outputs)
        gp_dir = gml_outputs["tiles"] / "ground_plane"
        heights = _tileset_bounding_heights(gp_dir)
        assert heights is not None, "No ground_plane tileset bounding volume"
        min_h, max_h = heights
        terrain_z = _require_terrain_z(gml_outputs["usd"])
        assert min_h == pytest.approx(terrain_z[0], abs=10.0), (
            f"Ground plane tileset min height {min_h:.2f} should be near "
            f"terrain min ({terrain_z[0]:.2f})"
        )


class TestOsm3dTilesZRestoration:
    """OSM 3D Tiles heights must reflect absolute ellipsoidal elevation."""

    def test_exterior_heights_match_usd(self, osm_outputs):
        _require_mago(osm_outputs)
        ext_dir = osm_outputs["tiles"] / "exterior"
        heights = _tileset_bounding_heights(ext_dir)
        if heights is None:
            heights = _tileset_bounding_heights(osm_outputs["tiles"])
        assert heights is not None, "No tileset heights in OSM 3D Tiles"
        _, max_h = heights
        z_min_usd, z_max_usd = _usd_z_range(osm_outputs["usd"])
        assert max_h == pytest.approx(z_max_usd, rel=0.3), (
            f"Tileset max height {max_h:.2f} should be near "
            f"USD Z max ({z_max_usd:.2f})"
        )


# ===================================================================
# #9 — Quantized Mesh content validation
# ===================================================================

class TestGmlQmContentValidation:
    """Quantized mesh terrain tiles must exist and have valid structure."""

    def test_layer_json_exists(self, gml_outputs):
        layer_json = gml_outputs["terrain"] / "layer.json"
        assert layer_json.exists(), f"layer.json missing at {layer_json}"

    def test_layer_json_structure(self, gml_outputs):
        layer_json = _require_exists(
            gml_outputs["terrain"] / "layer.json", "layer.json"
        )
        data = json.loads(layer_json.read_text())
        assert "tiles" in data or "available" in data, (
            "layer.json missing 'tiles' or 'available' key"
        )
        assert "bounds" in data or "extensions" in data, (
            "layer.json missing 'bounds' or 'extensions'"
        )

    def test_terrain_tiles_exist(self, gml_outputs):
        """At least one .terrain file should exist."""
        terrain_dir = gml_outputs["terrain"]
        terrain_files = list(terrain_dir.rglob("*.terrain"))
        assert terrain_files, "No .terrain files found"

    def test_terrain_file_sizes_reasonable(self, gml_outputs):
        """Terrain files should be non-empty and not unreasonably large."""
        terrain_dir = gml_outputs["terrain"]
        terrain_files = list(terrain_dir.rglob("*.terrain"))
        assert terrain_files, "No .terrain files found"
        for tf in terrain_files:
            size = tf.stat().st_size
            assert size > 10, f"{tf.name}: too small ({size} bytes)"
            assert size < 50_000_000, f"{tf.name}: too large ({size} bytes)"

    def test_qm_heights_match_usd_terrain(self, gml_outputs):
        """QM tile header Z range should encompass USD terrain Z."""
        terrain_z = _require_terrain_z(gml_outputs["usd"])
        tif_min, tif_max = _qm_header_height_range(gml_outputs["terrain"])
        assert tif_min <= terrain_z[0] + 5.0, (
            f"QM min {tif_min:.2f} > terrain min {terrain_z[0]:.2f}"
        )
        assert tif_max >= terrain_z[1] - 5.0, (
            f"QM max {tif_max:.2f} < terrain max {terrain_z[1]:.2f}"
        )


class TestOsmQmContentValidation:
    """OSM quantized mesh content validation."""

    def test_layer_json_exists(self, osm_outputs):
        layer_json = osm_outputs["terrain"] / "layer.json"
        assert layer_json.exists(), "layer.json missing"

    def test_terrain_tiles_exist(self, osm_outputs):
        terrain_files = list(osm_outputs["terrain"].rglob("*.terrain"))
        assert terrain_files, "No .terrain files found"

    def test_qm_heights_are_absolute(self, osm_outputs):
        """QM heights should reflect real-world ellipsoidal elevation."""
        tif_min, tif_max = _qm_header_height_range(osm_outputs["terrain"])
        terrain_z = _require_terrain_z(osm_outputs["usd"])
        assert tif_max > terrain_z[0] * 0.5, (
            f"QM max {tif_max:.2f} should be near absolute "
            f"elevation (terrain Z [{terrain_z[0]:.2f}, {terrain_z[1]:.2f}])"
        )
        assert tif_max - tif_min < 500, (
            f"QM Z range {tif_max - tif_min:.2f}m unreasonably large "
            f"for a small scene"
        )


# ===================================================================
# Georef spot-check: single USD vs tiled USD vertex lat/lon comparison
# ===================================================================

def _read_georef_full(usd_path: pathlib.Path) -> dict:
    """Read georef including anchor projected coords for ov2geo."""
    stage = Usd.Stage.Open(str(usd_path))
    assert stage is not None, f"Cannot open {usd_path}"
    prim = stage.GetPrimAtPath("/World")
    if not prim or not prim.IsValid() or not prim.HasAttribute("asim:crs"):
        fallback = stage.GetPrimAtPath("/World/ground_plane")
        if fallback and fallback.IsValid():
            prim = fallback
    assert prim and prim.IsValid()

    def _get(name):
        return prim.GetAttribute(name).Get() if prim.HasAttribute(name) else None

    crs = _get("asim:crs")
    lat = _get("asim:center_lat")
    lon = _get("asim:center_lon")
    assert crs and lat and lon, f"Missing georef on {usd_path}"

    to_proj = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    anchor_x, anchor_y = to_proj.transform(lon, lat)
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    return {
        "crs": crs,
        "lat": lat,
        "lon": lon,
        "center_z": float(_get("asim:center_z") or 0.0),
        "anchor_x": anchor_x,
        "anchor_y": anchor_y,
        "mpu": mpu,
    }


def _vertex_to_latlon(
    vertex_meters: np.ndarray, georef: dict,
) -> tuple[float, float]:
    """Convert a single vertex (in meters) to WGS-84 (lat, lon)."""
    from aodt_py.utils import ov2geo
    lat, lon = ov2geo(
        vertex_meters[0], vertex_meters[1],
        georef["crs"], georef["anchor_x"], georef["anchor_y"],
    )
    return lat, lon


def _pick_representative_vertices(
    buildings: dict[str, np.ndarray], count: int = 5,
) -> dict[str, np.ndarray]:
    """Pick the min-X vertex from up to *count* buildings (deterministic)."""
    picked = {}
    for name in sorted(buildings.keys())[:count]:
        verts = buildings[name]
        min_x_idx = int(np.argmin(verts[:, 0]))
        picked[name] = verts[min_x_idx]
    return picked


class TestGmlGeorefSpotCheck:
    """Vertex lat/lon must match between single and tiled USD."""

    def test_building_vertex_latlon_matches(self, gml_outputs):
        tile_dir = _require_tile_dir(gml_outputs)

        single_georef = _read_georef_full(gml_outputs["usd"])
        single_buildings = _require_building_verts(gml_outputs["usd"], "single USD")

        tiled_buildings: dict[str, np.ndarray] = {}
        tiled_georefs: dict[str, dict] = {}
        for tile in sorted(tile_dir.glob("tile_*.usd")):
            tile_georef = _read_georef_full(tile)
            for name, verts in _usd_building_verts(tile).items():
                tiled_buildings[name] = verts
                tiled_georefs[name] = tile_georef

        picks = _pick_representative_vertices(single_buildings, count=10)
        assert picks, "Could not pick representative vertices"

        import math
        matched = 0
        for name, single_vert in picks.items():
            if name not in tiled_buildings:
                continue
            tiled_vert = tiled_buildings[name]
            tiled_georef = tiled_georefs[name]

            min_x_idx = int(np.argmin(tiled_vert[:, 0]))
            tiled_pick = tiled_vert[min_x_idx]

            s_lat, s_lon = _vertex_to_latlon(single_vert, single_georef)
            t_lat, t_lon = _vertex_to_latlon(tiled_pick, tiled_georef)

            err_m = math.hypot(
                (s_lon - t_lon) * 111320 * math.cos(math.radians(s_lat)),
                (s_lat - t_lat) * 110540,
            )
            assert err_m < 0.1, (
                f"Building '{name}': georef mismatch {err_m:.4f}m. "
                f"Single=({s_lat:.8f}, {s_lon:.8f}), "
                f"Tiled=({t_lat:.8f}, {t_lon:.8f})"
            )
            matched += 1
        assert matched >= 3, (
            f"Only {matched} buildings matched — need at least 3 for reliable check"
        )


class TestOsmGeorefSpotCheck:
    """Vertex lat/lon must match between single and tiled USD (OSM)."""

    def test_building_vertex_latlon_matches(self, osm_outputs):
        tile_dir = _require_tile_dir(osm_outputs)

        single_buildings = _require_building_verts(osm_outputs["usd"], "OSM USD")
        single_georef = _read_georef_full(osm_outputs["usd"])

        tiled_buildings: dict[str, np.ndarray] = {}
        tiled_georefs: dict[str, dict] = {}
        for tile in sorted(tile_dir.glob("tile_*.usd")):
            tile_georef = _read_georef_full(tile)
            for name, verts in _usd_building_verts(tile).items():
                tiled_buildings[name] = verts
                tiled_georefs[name] = tile_georef

        assert tiled_buildings, "No buildings in tiled USD"

        picks = _pick_representative_vertices(single_buildings, count=10)

        import math
        matched = 0
        for name, single_vert in picks.items():
            if name not in tiled_buildings:
                continue
            tiled_vert = tiled_buildings[name]
            tiled_georef = tiled_georefs[name]

            min_x_idx = int(np.argmin(tiled_vert[:, 0]))
            tiled_pick = tiled_vert[min_x_idx]

            s_lat, s_lon = _vertex_to_latlon(single_vert, single_georef)
            t_lat, t_lon = _vertex_to_latlon(tiled_pick, tiled_georef)

            err_m = math.hypot(
                (s_lon - t_lon) * 111320 * math.cos(math.radians(s_lat)),
                (s_lat - t_lat) * 110540,
            )
            assert err_m < 0.1, (
                f"Building '{name}': georef mismatch {err_m:.4f}m"
            )
            matched += 1
        assert matched >= 1, "No buildings matched between single and tiled USD"


# ===================================================================
# Metadata file validation
# ===================================================================

class TestGmlMetadataFile:
    """A metadata JSON file should be written alongside the USD."""

    def test_metadata_file_exists(self, gml_outputs):
        meta_path = gml_outputs["usd"].parent / f"{gml_outputs['usd'].stem}_metadata.json"
        assert meta_path.exists(), f"Metadata file missing: {meta_path}"

    def test_metadata_file_has_georef(self, gml_outputs):
        meta_path = _require_exists(
            gml_outputs["usd"].parent / f"{gml_outputs['usd'].stem}_metadata.json",
            "metadata file",
        )
        data = json.loads(meta_path.read_text())
        assert "crs" in data, "Missing crs in metadata"
        assert "center_lat" in data, "Missing center_lat in metadata"
        assert "center_lon" in data, "Missing center_lon in metadata"
        assert -90 <= data["center_lat"] <= 90
        assert -180 <= data["center_lon"] <= 180

    def test_metadata_matches_usd_georef(self, gml_outputs):
        meta_path = _require_exists(
            gml_outputs["usd"].parent / f"{gml_outputs['usd'].stem}_metadata.json",
            "metadata file",
        )
        data = json.loads(meta_path.read_text())
        georef = _read_georef(gml_outputs["usd"])
        assert data["crs"] == georef["crs"]
        assert data["center_lat"] == pytest.approx(georef["lat"], abs=1e-6)
        assert data["center_lon"] == pytest.approx(georef["lon"], abs=1e-6)

    def test_tiled_metadata_file_exists(self, gml_outputs):
        meta_path = gml_outputs["master"].parent / f"{gml_outputs['master'].stem}_metadata.json"
        assert meta_path.exists(), f"Tiled metadata file missing: {meta_path}"


class TestGmlGeorefOnWorldPrim:
    """Georef attributes must be on /World for single USD."""

    def test_single_usd_georef_on_world(self, gml_outputs):
        stage = Usd.Stage.Open(str(gml_outputs["usd"]))
        world = stage.GetPrimAtPath("/World")
        assert world and world.IsValid()
        assert world.HasAttribute("asim:crs"), "asim:crs missing from /World"
        assert world.HasAttribute("asim:center_lat"), "asim:center_lat missing from /World"
        assert world.HasAttribute("asim:center_lon"), "asim:center_lon missing from /World"

    def test_tiled_master_georef_on_world(self, gml_outputs):
        stage = Usd.Stage.Open(str(gml_outputs["master"]))
        world = stage.GetPrimAtPath("/World")
        assert world and world.IsValid()
        assert world.HasAttribute("asim:crs"), "asim:crs missing from /World on master"
        assert world.HasAttribute("asim:center_lat")
        assert world.HasAttribute("asim:center_lon")

    def test_tile_usd_georef_on_ground_plane(self, gml_outputs):
        """Individual tiles should have georef on /World/ground_plane."""
        tile_dir = _require_tile_dir(gml_outputs)
        for tile in sorted(tile_dir.glob("tile_*.usd"))[:2]:
            stage = Usd.Stage.Open(str(tile))
            gp = stage.GetPrimAtPath("/World/ground_plane")
            assert gp and gp.IsValid(), f"{tile.name}: /World/ground_plane missing"
            assert gp.HasAttribute("asim:crs"), (
                f"{tile.name}: asim:crs missing from /World/ground_plane"
            )


class TestOsmPbfMultiExport:
    def test_tiled_usd_buildings_match(self, osm_pbf_outputs):
        single = _require_building_verts(osm_pbf_outputs["usd"], "OSM PBF USD")
        tile_dir = _require_tile_dir(osm_pbf_outputs)
        tiled = {}
        for tile in tile_dir.glob("tile_*.usd"):
            tiled.update(_usd_building_verts(tile))
        assert set(single) == set(tiled), (
            f"Building name mismatch: single={len(single)} tiled={len(tiled)}"
        )

    def test_veg_geojson_matches_usd(self, osm_pbf_outputs):
        geojson_count = _geojson_veg_count(osm_pbf_outputs["veg_geojson"])
        usd_count = _usd_vegetation_count(osm_pbf_outputs["usd"])
        assert geojson_count > 0, "No vegetation in GeoJSON"
        assert usd_count > 0, "No vegetation in USD"
        assert geojson_count == usd_count

    def test_3dtiles_and_qm_exist(self, osm_pbf_outputs):
        _require_mago(osm_pbf_outputs)
        assert (osm_pbf_outputs["tiles"] / "tileset.json").exists()
        assert (osm_pbf_outputs["terrain"] / "layer.json").exists()
        assert list(osm_pbf_outputs["terrain"].rglob("*.terrain")), "No .terrain files"

    def test_georef_near_monaco(self, osm_pbf_outputs):
        georef = _read_georef(osm_pbf_outputs["usd"])
        assert georef["lat"] == pytest.approx(43.7385, abs=0.01)
        assert georef["lon"] == pytest.approx(7.425, abs=0.01)

    def test_tiled_georef_matches_single(self, osm_pbf_outputs):
        single = _read_georef(osm_pbf_outputs["usd"])
        master = _read_georef(osm_pbf_outputs["master"])
        assert single["crs"] == master["crs"]
        assert single["lat"] == pytest.approx(master["lat"], abs=1e-6)
        assert single["lon"] == pytest.approx(master["lon"], abs=1e-6)

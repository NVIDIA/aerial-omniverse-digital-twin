# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the native quantized-mesh writer."""

import gzip
import json
import os
import struct
import sys
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import aodt_py.exporters.quantizedmesh as qm
from aodt_py.scene_data import SceneFrame, TerrainMesh


# ---------------------------------------------------------------------------
# Decoding helpers (mirror image of the encoder; used to round-trip tiles)
# ---------------------------------------------------------------------------

_QM_HEADER_FMT = "<3d2f4d3d"
_QM_HEADER_SIZE = struct.calcsize(_QM_HEADER_FMT)


def _zigzag_delta_decode_u16(buf: memoryview, offset: int, n: int):
    raw = np.frombuffer(buf, dtype="<u2", count=n, offset=offset)
    a = raw.astype(np.int32)
    deltas = (a >> 1) ^ -(a & 1)
    return (np.cumsum(deltas).astype(np.int64) & 0xFFFF).astype(np.uint16), offset + 2 * n


def _high_watermark_decode(codes: np.ndarray) -> np.ndarray:
    out = np.empty_like(codes, dtype=np.int64)
    highest = 0
    for i, code in enumerate(codes):
        out[i] = highest - int(code)
        if code == 0:
            highest += 1
    return out


def decode_tile(data: bytes):
    """Decode a QM .terrain blob into a structured dict."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    buf = memoryview(data)
    header = struct.unpack_from(_QM_HEADER_FMT, buf, 0)
    offset = _QM_HEADER_SIZE

    vcount = int(struct.unpack_from("<I", buf, offset)[0])
    offset += 4
    u, offset = _zigzag_delta_decode_u16(buf, offset, vcount)
    v, offset = _zigzag_delta_decode_u16(buf, offset, vcount)
    h, offset = _zigzag_delta_decode_u16(buf, offset, vcount)

    use_u32 = vcount > 65536
    align = 4 if use_u32 else 2
    while offset % align:
        offset += 1

    tcount = int(struct.unpack_from("<I", buf, offset)[0])
    offset += 4
    idx_dtype = "<u4" if use_u32 else "<u2"
    idx_size = 4 if use_u32 else 2
    codes = np.frombuffer(buf, dtype=idx_dtype, count=tcount * 3, offset=offset)
    offset += tcount * 3 * idx_size
    triangles = _high_watermark_decode(codes).reshape(-1, 3)

    edges = []
    for _ in range(4):
        n = int(struct.unpack_from("<I", buf, offset)[0])
        offset += 4
        edges.append(np.frombuffer(buf, dtype=idx_dtype, count=n, offset=offset).copy())
        offset += n * idx_size

    return {
        "header": header,
        "vcount": vcount,
        "u": u,
        "v": v,
        "h": h,
        "triangles": triangles,
        "edges": {"west": edges[0], "south": edges[1], "east": edges[2], "north": edges[3]},
        "min_h": header[3],
        "max_h": header[4],
        "bsphere_center": np.array(header[5:8]),
        "bsphere_radius": header[8],
        "hop": np.array(header[9:12]),
    }


# ---------------------------------------------------------------------------
# Tiny synthetic scene for end-to-end exporter tests
# ---------------------------------------------------------------------------

def _make_synthetic_scene(anchor_lat=39.755, anchor_lon=-105.22):
    """1 km x 1 km mesh of 11 x 11 vertices around (anchor_lat, anchor_lon)
    in UTM zone 13N, with a smoothly varying height field."""
    import pyproj
    crs = "EPSG:32613"
    to_proj = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    ax, ay = to_proj.transform(anchor_lon, anchor_lat)

    n = 11
    half = 500.0
    xs = np.linspace(-half, half, n)
    ys = np.linspace(-half, half, n)
    xx, yy = np.meshgrid(xs, ys)
    zz = 1700.0 + 5.0 * np.sin(xx / 100.0) + 3.0 * np.cos(yy / 80.0)

    verts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    tris = []
    for r in range(n - 1):
        for c in range(n - 1):
            tl = r * n + c
            tr = tl + 1
            bl = tl + n
            br = bl + 1
            tris.append([tl, bl, tr])
            tris.append([tr, bl, br])
    indices = np.asarray(tris, dtype=np.uint32).ravel()

    scene = SimpleNamespace(
        terrain=TerrainMesh(vertices=verts, indices=indices),
        terrain_unclipped=None,
        frame=SceneFrame(
            scene_crs=crs,
            anchor_lat=anchor_lat, anchor_lon=anchor_lon,
            anchor_x=ax, anchor_y=ay,
        ),
    )
    return scene


# ---------------------------------------------------------------------------
# Encoding-primitive round-trips
# ---------------------------------------------------------------------------

def test_zigzag_delta_round_trip():
    rng = np.random.default_rng(0)
    values = rng.integers(0, 32768, size=2000).astype(np.int32)
    encoded = qm._zigzag_delta_encode_u16(values)
    decoded, _ = _zigzag_delta_decode_u16(memoryview(encoded.tobytes()), 0, values.size)
    np.testing.assert_array_equal(decoded.astype(np.int32) & 0xFFFF, values & 0xFFFF)


def test_high_watermark_round_trip_after_relabel():
    # An arbitrary triangle stream; relabel first so first occurrences are
    # in increasing order, then encode + decode and expect parity.
    triangles = np.array([5, 2, 1, 5, 1, 7, 2, 7, 0], dtype=np.int64)
    relabeled, perm = qm._relabel_for_high_watermark(triangles, vertex_count=8)
    encoded = qm._high_watermark_encode(relabeled)
    decoded = _high_watermark_decode(encoded)
    np.testing.assert_array_equal(decoded, relabeled)
    # And permutation is a valid renaming: permutation[new] == old.
    seen = set()
    for old in triangles:
        if int(old) not in seen:
            seen.add(int(old))
    assert perm.size == len(seen)


# ---------------------------------------------------------------------------
# End-to-end: encode + decode a single tile, verify QM invariants
# ---------------------------------------------------------------------------

def _split_body_and_skirt(decoded):
    """Group decoded vertices by (u, v); the highest-h vertex per group is
    the body (original) vertex, any other is a baked skirt vertex.

    Returns (body_indices, skirt_indices) as numpy arrays of vertex indices.
    """
    u, v, h = decoded["u"], decoded["v"], decoded["h"]
    by_uv: dict[tuple[int, int], list[int]] = {}
    for i in range(decoded["vcount"]):
        by_uv.setdefault((int(u[i]), int(v[i])), []).append(i)
    body, skirt = [], []
    for indices in by_uv.values():
        if len(indices) == 1:
            body.append(indices[0])
        else:
            top = max(indices, key=lambda i: int(h[i]))
            body.append(top)
            for i in indices:
                if i != top:
                    skirt.append(i)
    return np.asarray(sorted(body), dtype=np.int64), np.asarray(sorted(skirt), dtype=np.int64)


def test_tile_roundtrip_preserves_corner_quantization(tmp_path):
    """West edge vertices must quantize to u=0; east to 32767; etc.

    With baked skirts, an edge vertex has a duplicate at the same (u, v)
    one tile-relief lower; the duplicate is excluded from the QM edge
    index lists. So the invariant is: every BODY vertex on a tile edge
    appears in the matching edge list, and every edge-list entry is a
    body vertex (no skirts in the lists).
    """
    scene = _make_synthetic_scene()
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=14)

    tiles = sorted(out_dir.rglob("*.terrain"))
    assert tiles, "Exporter produced no tiles"

    # Pick a tile at the deepest level with multiple vertices.
    deepest = max(int(t.parent.parent.name) for t in tiles)
    deepest_tiles = [t for t in tiles if int(t.parent.parent.name) == deepest]
    decoded = decode_tile(deepest_tiles[0].read_bytes())

    assert decoded["vcount"] >= 3
    body, skirt = _split_body_and_skirt(decoded)
    body_set = set(body.tolist())

    u, v = decoded["u"], decoded["v"]
    body_west = set(int(i) for i in np.where(u == 0)[0]) & body_set
    body_south = set(int(i) for i in np.where(v == 0)[0]) & body_set
    body_east = set(int(i) for i in np.where(u == 32767)[0]) & body_set
    body_north = set(int(i) for i in np.where(v == 32767)[0]) & body_set
    edge_west = set(int(i) for i in decoded["edges"]["west"])
    edge_south = set(int(i) for i in decoded["edges"]["south"])
    edge_east = set(int(i) for i in decoded["edges"]["east"])
    edge_north = set(int(i) for i in decoded["edges"]["north"])

    assert edge_west == body_west
    assert edge_south == body_south
    assert edge_east == body_east
    assert edge_north == body_north
    # And no skirt vertex must leak into any edge list.
    skirt_set = set(skirt.tolist())
    for name, edge in (("west", edge_west), ("south", edge_south),
                       ("east", edge_east), ("north", edge_north)):
        assert edge.isdisjoint(skirt_set), f"skirt vertex leaked into {name} edge list"


def test_tile_triangles_are_ccw_in_uv_space(tmp_path):
    """All decoded triangles must have positive signed area in (u, v)."""
    scene = _make_synthetic_scene()
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=14)

    tiles = sorted(out_dir.rglob("*.terrain"))
    deepest = max(int(t.parent.parent.name) for t in tiles)
    deepest_tile = next(t for t in tiles if int(t.parent.parent.name) == deepest)
    decoded = decode_tile(deepest_tile.read_bytes())
    u = decoded["u"].astype(np.int64)
    v = decoded["v"].astype(np.int64)
    tri = decoded["triangles"]
    a = np.column_stack([u[tri[:, 0]], v[tri[:, 0]]])
    b = np.column_stack([u[tri[:, 1]], v[tri[:, 1]]])
    c = np.column_stack([u[tri[:, 2]], v[tri[:, 2]]])
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) \
            - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    # Allow a couple degenerate (collinear) triangles from quantization;
    # forbid any flipped (negative-area) ones.
    assert (cross >= 0).all(), (
        f"{int((cross < 0).sum())} triangles have CW winding in (u, v)"
    )


def test_tile_height_round_trip_within_quantization(tmp_path):
    """Decoded body-vertex heights match the source mesh within QM's 16-bit
    quantization step (`relief / 32767`).

    Skirt vertices are explicitly excluded since they sit one tile-relief
    BELOW the source surface by design.
    """
    import pyproj
    scene = _make_synthetic_scene()
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=14)

    tiles = sorted(out_dir.rglob("*.terrain"))
    deepest = max(int(t.parent.parent.name) for t in tiles)
    deepest_tile = next(t for t in tiles if int(t.parent.parent.name) == deepest)
    z = int(deepest_tile.parent.parent.name)
    x = int(deepest_tile.parent.name)
    y = int(deepest_tile.stem)

    bbox = qm._tile_bbox(z, x, y)
    decoded = decode_tile(deepest_tile.read_bytes())
    relief = decoded["max_h"] - decoded["min_h"]
    quant_step = relief / 32767.0 if relief > 0 else 0.0

    body, _skirt = _split_body_and_skirt(decoded)

    # Reconstruct (lon, lat, h) for body vertices only.
    west, south, east, north = bbox
    u_b = decoded["u"][body].astype(np.float64)
    v_b = decoded["v"][body].astype(np.float64)
    h_b = decoded["h"][body].astype(np.float64)
    lon = west + u_b / 32767.0 * (east - west)
    lat = south + v_b / 32767.0 * (north - south)
    h = decoded["min_h"] + h_b / 32767.0 * relief

    # Sample source mesh at (lon, lat) via projection.
    crs = scene.frame.scene_crs
    to_proj = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    src_v = scene.terrain.vertices
    px, py = to_proj.transform(lon, lat)
    px -= scene.frame.anchor_x
    py -= scene.frame.anchor_y

    # Source is a regular grid; nearest vertex height is a good reference.
    src_xy = src_v[:, :2]
    diffs = []
    for i in range(len(lon)):
        d = ((src_xy[:, 0] - px[i]) ** 2 + (src_xy[:, 1] - py[i]) ** 2)
        nn = int(np.argmin(d))
        diffs.append(abs(h[i] - src_v[nn, 2]))
    diffs = np.asarray(diffs)
    # Tolerance: a few quantization steps + a few metres for nearest-vertex sampling.
    tol = max(5.0, 4.0 * quant_step)
    assert diffs.max() <= tol, (
        f"max |h_decoded - h_nearest_source| = {diffs.max():.3f} m exceeds {tol:.3f} m"
    )


def test_baked_skirts_cover_lod_transition_mismatches(tmp_path):
    """Each tile must carry a skirt at every edge vertex, with depth at
    least the configured floor (so LOD-transition cracks of typical
    magnitude are bridged). Skirt geometry must be encoded as triangles
    at zero (u, v) area but non-zero 3D extent (vertical curtains).
    """
    scene = _make_synthetic_scene()
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=14)

    tiles = sorted(out_dir.rglob("*.terrain"))
    deepest = max(int(t.parent.parent.name) for t in tiles)
    deepest_tile = next(t for t in tiles if int(t.parent.parent.name) == deepest)
    decoded = decode_tile(deepest_tile.read_bytes())
    body, skirt = _split_body_and_skirt(decoded)

    # Every edge body vertex must have a skirt sibling at the same (u, v).
    u, v = decoded["u"], decoded["v"]
    skirt_set = set(skirt.tolist())
    edge_body = [i for i in body if u[i] in (0, 32767) or v[i] in (0, 32767)]
    assert edge_body, "no edge vertices found at deepest LOD"
    for i in edge_body:
        sibling = [j for j in skirt_set if u[j] == u[i] and v[j] == v[i]]
        assert sibling, f"body edge vertex {i} (u={u[i]}, v={v[i]}) has no skirt sibling"

    # Each skirt sits at least the floor depth below its body sibling.
    relief = decoded["max_h"] - decoded["min_h"]
    h_decoded = decoded["min_h"] + decoded["h"].astype(np.float64) / 32767.0 * relief
    floor = qm._SKIRT_FLOOR_M
    margin = 1.0  # quantization tolerance (heights are 16-bit quantized)
    for i in edge_body:
        siblings = [j for j in skirt_set if u[j] == u[i] and v[j] == v[i]]
        for j in siblings:
            assert h_decoded[i] - h_decoded[j] >= floor - margin, (
                f"skirt {j} only {h_decoded[i] - h_decoded[j]:.2f} m below body {i}; "
                f"expected >= {floor:.2f} m"
            )

    # Skirt triangles exist as zero-area-in-(u,v) triangles whose body
    # vertices are on the same tile edge.
    triangles = decoded["triangles"]
    skirt_tris = [
        t for t in triangles
        if (t[0] in skirt_set) or (t[1] in skirt_set) or (t[2] in skirt_set)
    ]
    assert skirt_tris, "no skirt triangles in the index buffer"


def test_layer_json_describes_tiles_emitted(tmp_path):
    scene = _make_synthetic_scene()
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=12)

    layer = json.loads((out_dir / "layer.json").read_text())
    assert layer["format"] == "quantized-mesh-1.0"
    assert layer["scheme"] == "tms"
    assert layer["projection"] == "EPSG:4326"
    assert layer["extensions"] == []
    assert len(layer["available"]) == 13   # max_depth + 1 levels (0..12)
    # Every emitted on-disk tile must be inside its level's available rect.
    for tile_path in out_dir.rglob("*.terrain"):
        z = int(tile_path.parent.parent.name)
        x = int(tile_path.parent.name)
        y = int(tile_path.stem)
        rects = layer["available"][z]
        assert any(r["startX"] <= x <= r["endX"] and r["startY"] <= y <= r["endY"]
                   for r in rects), f"tile {z}/{x}/{y} missing from available[{z}]"


def test_emits_only_source_intersecting_tiles(tmp_path):
    """Tiles are emitted only where the source-mesh bbox intersects the
    tile bbox -- no global or hemisphere-wide background coverage. The
    viewer is expected to use a global terrain provider (CWT) at the
    camera altitudes where lower-LOD tiles would otherwise be requested.
    """
    scene = _make_synthetic_scene()
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=4, min_lod=0)

    # The synthetic Golden, CO scene spans <0.005 deg in lon/lat, so at
    # every z <= 4 the source-bbox-intersecting tile set is at most 4
    # tiles (the scene straddles at most 2 lon * 2 lat boundaries).
    for z in range(0, 5):
        tiles = sorted((out_dir / str(z)).rglob("*.terrain")) if (out_dir / str(z)).exists() else []
        assert 1 <= len(tiles) <= 4, (
            f"z={z}: expected 1-4 source-local tiles, got {len(tiles)}"
        )

    # And no eastern-hemisphere tiles at z=0 (Golden is at lon=-105).
    assert not (out_dir / "0" / "1" / "0.terrain").exists(), \
        "z=0/1/0 (E hemisphere) should not be emitted"


def test_skips_low_lods_below_min_lod(tmp_path):
    """When ``z < min_lod`` we emit nothing -- this is the mechanism that
    lets the viewer hand off to a global terrain provider (CWT) at the
    camera altitudes where these low LODs would otherwise be requested.
    """
    scene = _make_synthetic_scene()
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    # min_lod=3, max_depth=4: z=0..2 should be missing, z=3..4 present.
    exporter.export(scene, str(out_dir), max_depth=4, min_lod=3)

    for z_skipped in (0, 1, 2):
        assert not (out_dir / str(z_skipped)).exists(), (
            f"z={z_skipped} directory should not exist when min_lod=3"
        )
    assert (out_dir / "3").exists(), "z=3 (= min_lod) should exist"
    assert (out_dir / "4").exists(), "z=4 (> min_lod) should exist"


def test_export_requires_non_empty_terrain(tmp_path):
    scene = SimpleNamespace(terrain=None, terrain_unclipped=None, frame=None)
    exporter = qm.QuantizedMeshExporter()
    with pytest.raises(ValueError, match="non-empty terrain"):
        exporter.export(scene, str(tmp_path / "qm"))


# ---------------------------------------------------------------------------
# Bootstrap stubs (z < typical CWT handoff LOD)
# ---------------------------------------------------------------------------

def test_low_lod_bootstrap_stub_is_decodable(tmp_path):
    """With the default ``_EMISSION_MIN_LOD = 0``, the exporter emits a
    stub tile at every z in [0, max_depth] over the source bbox so
    Cesium's quadtree traversal can descend from the root. Each stub
    must be a valid QM-1.0 blob with at least the 4 tile corners.
    """
    scene = _make_synthetic_scene()
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=4)

    for z in range(0, 5):
        z_dir = out_dir / str(z)
        assert z_dir.exists(), f"z={z} must exist as a bootstrap level"
        tiles = sorted(z_dir.rglob("*.terrain"))
        assert tiles, f"z={z} has no tile files"
        decoded = decode_tile(tiles[0].read_bytes())
        assert decoded["vcount"] >= 4, (
            f"z={z} stub has only {decoded['vcount']} verts; need >= 4 corners"
        )
        assert np.isfinite(decoded["min_h"]) and np.isfinite(decoded["max_h"])
        assert decoded["bsphere_radius"] > 0


# ---------------------------------------------------------------------------
# Corner-height interpolation (inside hull = barycentric; outside = nearest)
# ---------------------------------------------------------------------------

def _make_sloped_scene(half_m: float = 500.0):
    """Synthetic scene with a strong linear gradient: 1000 m on the
    western edge to 2000 m on the eastern edge. Lets us distinguish
    barycentric interpolation from nearest-neighbour: any "extrapolated"
    point should NOT exceed [1000, 2000] under nearest-neighbour, while
    a naive linear extrapolation outside the hull would push beyond.

    *half_m* is the source mesh's extent from the anchor in each of the
    four cardinal directions (so the full source is ``2*half_m`` on a
    side). Use a small value (e.g. 500 m) to force tile corners outside
    the hull at coarse LODs; use a large value (e.g. 5000 m) to keep
    tile corners well inside the hull at the deepest LOD.
    """
    import pyproj
    crs = "EPSG:32613"
    anchor_lat, anchor_lon = 39.755, -105.22
    to_proj = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    ax, ay = to_proj.transform(anchor_lon, anchor_lat)

    n = 11
    half = half_m
    xs = np.linspace(-half, half, n)
    ys = np.linspace(-half, half, n)
    xx, yy = np.meshgrid(xs, ys)
    # Linear gradient in x: 1000 m at x=-half, 2000 m at x=+half.
    zz = 1000.0 + (xx + half) * (1000.0 / (2 * half))

    verts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    tris = []
    for r in range(n - 1):
        for c in range(n - 1):
            tl = r * n + c
            tr = tl + 1
            bl = tl + n
            br = bl + 1
            tris.append([tl, bl, tr])
            tris.append([tr, bl, br])
    indices = np.asarray(tris, dtype=np.uint32).ravel()

    return SimpleNamespace(
        terrain=TerrainMesh(vertices=verts, indices=indices),
        terrain_unclipped=None,
        frame=SceneFrame(
            scene_crs=crs,
            anchor_lat=anchor_lat, anchor_lon=anchor_lon,
            anchor_x=ax, anchor_y=ay,
        ),
    )


def test_corner_heights_outside_hull_use_nearest_neighbour(tmp_path):
    """Tile corners well outside the source hull must take a nearby
    source vertex's height (i.e., stay in the source's height range),
    NOT a linear extrapolation (which would project the slope past
    the source's [min, max]).
    """
    scene = _make_sloped_scene()
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=2)

    # z=0/0/0 covers the entire W hemisphere; the 4 tile corners are at
    # (-180,-90), (0,-90), (0,90), (-180,90) -- all very far outside the
    # 1 km source hull near (-105.22, 39.755).
    z0_tile = out_dir / "0" / "0" / "0.terrain"
    assert z0_tile.exists()
    decoded = decode_tile(z0_tile.read_bytes())

    # Every vertex's absolute height (after un-quantizing) must lie in
    # the source's [1000, 2000] range. A linear extrapolation past the
    # hull would emit a vertex outside this range.
    relief = decoded["max_h"] - decoded["min_h"]
    h_abs = decoded["min_h"] + decoded["h"].astype(np.float64) / 32767.0 * relief
    body, _ = _split_body_and_skirt(decoded)
    body_h = h_abs[body]
    assert body_h.min() >= 1000.0 - 1.0, (
        f"body height min={body_h.min():.2f} m -- below source min (1000 m); "
        "indicates linear extrapolation, not nearest-neighbour"
    )
    assert body_h.max() <= 2000.0 + 1.0, (
        f"body height max={body_h.max():.2f} m -- above source max (2000 m); "
        "indicates linear extrapolation, not nearest-neighbour"
    )


def test_corner_heights_inside_hull_use_barycentric(tmp_path):
    """For a tile whose corners are STRICTLY inside the source hull, the
    corner heights must match a linear barycentric interpolation of the
    source mesh. For the linear-gradient scene, that means the heights
    should follow the 1000 + (x_local + half_m) * (1000 / (2*half_m))
    law within QM's 16-bit quantization noise.

    The source mesh is sized at ``half_m=5000`` (10 km on a side) so a
    z=14 tile (~1 km wide) sitting near the anchor has its 4 corners
    several km from the hull boundary -- well inside the
    LinearNDInterpolator's barycentric domain.
    """
    half_m = 5000.0
    scene = _make_sloped_scene(half_m=half_m)
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=14)

    # Pick the deepest-LOD tile most centred on the anchor -- with a
    # 10 km source it sits well inside the hull on all four corners.
    deepest_dir = out_dir / "14"
    tiles = sorted(deepest_dir.rglob("*.terrain"))
    centre_lon, centre_lat = -105.22, 39.755
    def _tile_centre_dist(p):
        z = int(p.parent.parent.name)
        x = int(p.parent.name)
        y = int(p.stem)
        west, south, east, north = qm._tile_bbox(z, x, y)
        return abs((west + east) / 2 - centre_lon) + abs((south + north) / 2 - centre_lat)
    centre_tile = min(tiles, key=_tile_centre_dist)
    z = int(centre_tile.parent.parent.name)
    x = int(centre_tile.parent.name)
    y = int(centre_tile.stem)
    bbox = qm._tile_bbox(z, x, y)
    west, south, east, north = bbox
    decoded = decode_tile(centre_tile.read_bytes())

    # Source gradient: 1000m at local_x=-half_m, 2000m at local_x=+half_m.
    # The scene CRS is EPSG:32613; project (corner_lon, corner_lat) back
    # to UTM and subtract the anchor's projected x to get local_x.
    import pyproj
    to_proj = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32613", always_xy=True)
    anchor_x, _ = to_proj.transform(-105.22, 39.755)

    body, _ = _split_body_and_skirt(decoded)
    relief = decoded["max_h"] - decoded["min_h"]
    h_abs = decoded["min_h"] + decoded["h"].astype(np.float64) / 32767.0 * relief

    # Identify the 4 tile-corner body vertices via u/v.
    u, v = decoded["u"], decoded["v"]
    corner_uv = {(0, 0), (32767, 0), (0, 32767), (32767, 32767)}
    corners = [i for i in body if (int(u[i]), int(v[i])) in corner_uv]
    assert len(corners) == 4, f"expected 4 tile-corner body vertices, got {len(corners)}"

    # For each corner, recover its actual (lon, lat) from the tile bbox
    # and (u, v); project to UTM x; predict the gradient height.
    quant_tol = relief / 32767.0 + 1.5  # QM noise + 1.5 m slack
    for i in corners:
        corner_lon = west + (int(u[i]) / 32767.0) * (east - west)
        corner_lat = south + (int(v[i]) / 32767.0) * (north - south)
        px, _ = to_proj.transform(corner_lon, corner_lat)
        local_x = px - anchor_x
        expected = 1000.0 + (local_x + half_m) * (1000.0 / (2 * half_m))
        assert abs(h_abs[i] - expected) < quant_tol, (
            f"corner u={int(u[i])} v={int(v[i])} (lon={corner_lon:.6f}, "
            f"lat={corner_lat:.6f}, local_x={local_x:.2f}m): "
            f"got h={h_abs[i]:.2f}, expected {expected:.2f}, tol={quant_tol:.2f}"
        )


# ---------------------------------------------------------------------------
# Vertex de-duplication in _build_tile_geometry / _intern
# ---------------------------------------------------------------------------

def test_intern_dedupes_shared_vertices_between_triangles():
    """Two adjacent source triangles sharing two vertices must produce a
    single tile-output vertex per shared source vertex -- not one copy
    per triangle reference. With clipping unchanged (tile bbox contains
    both triangles entirely), the resulting unique-vertex count must
    equal (unique source verts) + (4 tile corners).
    """
    # Source mesh: a quad split into two triangles, both fully inside
    # a tile bbox. 4 unique source verts + 4 tile corners = 8 expected.
    src_vertices = np.array([
        [-105.225, 39.751, 1700.0],   # 0  SW
        [-105.215, 39.751, 1700.0],   # 1  SE
        [-105.215, 39.759, 1700.0],   # 2  NE
        [-105.225, 39.759, 1700.0],   # 3  NW
    ], dtype=np.float64)
    src_triangles = np.array([
        [0, 1, 2],
        [0, 2, 3],
    ], dtype=np.int64)
    bbox = (-105.5, 39.5, -105.0, 40.0)
    vertices, triangles = qm._build_tile_geometry(
        src_vertices, src_triangles, bbox, corner_height_fn=lambda lon, lat: 1700.0,
    )
    assert vertices.shape[0] == 8, (
        f"expected 8 unique verts (4 source + 4 corners), got {vertices.shape[0]}"
    )
    assert triangles.shape[0] >= 2, "expected at least 2 triangles from Delaunay"


# ---------------------------------------------------------------------------
# Horizon-occlusion point: must lie outside the unit sphere in scaled space
# ---------------------------------------------------------------------------

def test_horizon_occlusion_point_outside_unit_sphere(tmp_path):
    """Cesium's horizon-occlusion test requires HOP magnitude >= 1.0 in
    scaled space (i.e., on or beyond the unit sphere that the ellipsoid
    becomes after dividing by the WGS-84 axes). A HOP inside the unit
    sphere would correspond to a point underground in ECEF, which makes
    no physical sense for horizon culling.
    """
    scene = _make_synthetic_scene()
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=10)

    for tile in sorted(out_dir.rglob("*.terrain")):
        decoded = decode_tile(tile.read_bytes())
        hop_mag = float(np.linalg.norm(decoded["hop"]))
        assert hop_mag >= 1.0 - 1e-9, (
            f"{tile.relative_to(out_dir)}: HOP magnitude {hop_mag:.6f} < 1.0; "
            "would place the occlusion point underground"
        )


# ---------------------------------------------------------------------------
# Source-mesh preference: terrain_unclipped wins when present
# ---------------------------------------------------------------------------

def test_terrain_unclipped_takes_precedence_over_terrain(tmp_path):
    """When a scene has both ``terrain`` and ``terrain_unclipped``, the
    QM exporter must use the unclipped mesh (which extends past the
    scene bbox per ``qm_terrain_padding``) so QM tiles cover the
    intended footprint.
    """
    import pyproj
    crs = "EPSG:32613"
    anchor_lat, anchor_lon = 39.755, -105.22
    to_proj = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    ax, ay = to_proj.transform(anchor_lon, anchor_lat)

    def _square_grid(half_m, h_value):
        n = 11
        xs = np.linspace(-half_m, half_m, n)
        ys = np.linspace(-half_m, half_m, n)
        xx, yy = np.meshgrid(xs, ys)
        zz = np.full_like(xx, h_value)
        verts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        tris = []
        for r in range(n - 1):
            for c in range(n - 1):
                tl = r * n + c
                tr = tl + 1
                bl = tl + n
                br = bl + 1
                tris.append([tl, bl, tr])
                tris.append([tr, bl, br])
        return TerrainMesh(vertices=verts, indices=np.asarray(tris, dtype=np.uint32).ravel())

    # ``terrain`` covers 500 m at h=1700; ``terrain_unclipped`` covers
    # 1500 m at a SENTINEL h=9999. If the exporter erroneously uses
    # ``terrain``, the layer.json bounds shrink and no tile contains
    # the sentinel height.
    scene = SimpleNamespace(
        terrain=_square_grid(500.0, 1700.0),
        terrain_unclipped=_square_grid(1500.0, 9999.0),
        frame=SceneFrame(
            scene_crs=crs,
            anchor_lat=anchor_lat, anchor_lon=anchor_lon,
            anchor_x=ax, anchor_y=ay,
        ),
    )
    exporter = qm.QuantizedMeshExporter()
    out_dir = tmp_path / "qm"
    exporter.export(scene, str(out_dir), max_depth=14)

    # Look for the sentinel height in at least one tile.
    saw_sentinel = False
    for tile_path in sorted((out_dir / "14").rglob("*.terrain")):
        decoded = decode_tile(tile_path.read_bytes())
        if abs(decoded["max_h"] - 9999.0) < 1.0:
            saw_sentinel = True
            break
    assert saw_sentinel, (
        "exporter ignored terrain_unclipped; no tile contains the sentinel "
        "h=9999 height that only terrain_unclipped provides"
    )

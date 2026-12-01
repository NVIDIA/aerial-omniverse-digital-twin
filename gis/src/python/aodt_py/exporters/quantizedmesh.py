# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native quantized-mesh-1.0 writer.

Drop-in replacement for the GeoTIFF + mago-3d-terrainer pipeline. The USD
ground_plane mesh is clipped per quadtree tile (Sutherland-Hodgman per
triangle), Delaunay-triangulated, quantized to QM's 16-bit (u, v, h)
encoding, and written as Cesium-compatible ``.terrain`` files plus a
``layer.json``.

No rasterization, no Java subprocess. At max LOD, vertex heights are
within the QM 16-bit quantization noise (``relief_in_tile / 32767``) of
the source mesh.

References:
    QM spec:         https://github.com/CesiumGS/quantized-mesh
    Horizon culling: https://cesium.com/blog/2013/05/09/computing-the-horizon-occlusion-point/
"""

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path
from typing import Optional

import numpy as np
import pyproj
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

logger = logging.getLogger(__name__)


# WGS-84 axes (used for ellipsoid-scaled space in horizon-occlusion calc).
_WGS84_A = 6378137.0
_WGS84_B = 6356752.314245179

# Cached transformer for (lon, lat, h_ellipsoidal) → ECEF (X, Y, Z).
_GEO_TO_ECEF = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)

# Tile vertex-budget knobs.
_BUDGET_AT_MAX_LOD = 8192
_BUDGET_FLOOR = 64
_U16_INDEX_LIMIT = 65536

# Per-tile skirt depth (metres) baked as vertical curtain geometry.
# CesiumTerrainProvider's runtime skirt is 5 * geometric_error / 2^level,
# which is shallower than typical tile-boundary relief, so skirts here
# are max(ratio * tile_relief, floor).
_SKIRT_RELIEF_RATIO = 1.5
_SKIRT_FLOOR_M = 250.0
_EDGE_SNAP_TOL_DEG = 1e-7

# Emit a tile at every z in [_EMISSION_MIN_LOD, max_depth] whose bbox
# intersects the source mesh. CesiumTerrainProvider walks the quadtree
# from z=0, so ancestor stubs at z=0..7 over the scene area are required
# for traversal to reach the high-LOD tiles. Coverage is the source mesh
# only — not a global or hemisphere layer.
#
# Tile-corner heights: nearest source vertex outside the source convex
# hull; barycentric interpolation inside the hull. Low-LOD stubs are a
# nearly flat sheet at scene elevation over a large tile bbox.
_EMISSION_MIN_LOD = 0


# ---------------------------------------------------------------------------
# Encoding primitives (zigzag-delta + webgl-loader high-water-mark)
# ---------------------------------------------------------------------------

def _zigzag_delta_encode_u16(values: np.ndarray) -> np.ndarray:
    """Delta then zigzag-encode a u16 stream (inverse of the QM decoder)."""
    a = values.astype(np.int32)
    deltas = np.empty_like(a)
    deltas[0] = a[0]
    deltas[1:] = a[1:] - a[:-1]
    return ((deltas << 1) ^ (deltas >> 31)).astype(np.uint16)


def _high_watermark_encode(indices: np.ndarray) -> np.ndarray:
    """Encode triangle indices via webgl-loader high-water-mark.

    Caller must have already relabeled vertices so that first occurrences
    in the index stream appear in increasing order (vertex 0 referenced
    before vertex 1, etc.). See ``_relabel_for_high_watermark``.
    """
    out = np.empty_like(indices, dtype=np.int64)
    highest = 0
    for i, idx in enumerate(indices):
        code = highest - int(idx)
        out[i] = code
        if code == 0:
            highest += 1
    return out


def _relabel_for_high_watermark(
    triangles: np.ndarray, vertex_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Renumber vertices so first-occurrence order in *triangles* is 0, 1, 2, ....

    Returns ``(new_triangles, permutation)`` where the new vertex buffer is
    ``old_vertices[permutation]``. Drops vertices that no triangle references.
    """
    new_for_old = np.full(vertex_count, -1, dtype=np.int64)
    next_id = 0
    new_triangles = np.empty_like(triangles)
    for i, old in enumerate(triangles):
        old_int = int(old)
        if new_for_old[old_int] == -1:
            new_for_old[old_int] = next_id
            next_id += 1
        new_triangles[i] = new_for_old[old_int]
    permutation = np.empty(next_id, dtype=np.int64)
    for old in range(vertex_count):
        new = new_for_old[old]
        if new >= 0:
            permutation[new] = old
    return new_triangles, permutation


# ---------------------------------------------------------------------------
# Bounding sphere + horizon-occlusion (Cesium algorithm)
# ---------------------------------------------------------------------------

def _bounding_sphere(ecef: np.ndarray) -> tuple[np.ndarray, float]:
    """Conservative bounding sphere: AABB centroid + max-distance radius."""
    center = ecef.mean(axis=0)
    radius = float(np.linalg.norm(ecef - center, axis=1).max())
    return center, radius


def _to_scaled_space(ecef: np.ndarray) -> np.ndarray:
    """Scale ECEF by inverse WGS-84 axes; the ellipsoid becomes a unit sphere."""
    scaled = ecef.copy()
    scaled[..., 0] /= _WGS84_A
    scaled[..., 1] /= _WGS84_A
    scaled[..., 2] /= _WGS84_B
    return scaled


def _horizon_occlusion_point(
    ecef_pts: np.ndarray, bsphere_center: np.ndarray,
) -> np.ndarray:
    """Per the Cesium "computing the horizon occlusion point" article. The
    returned point is in *scaled* space — that is what the QM header stores.
    """
    sc = _to_scaled_space(bsphere_center.reshape(1, 3))[0]
    direction = sc / np.linalg.norm(sc)

    s = _to_scaled_space(ecef_pts)
    m_sq = np.maximum(1.0, np.sum(s ** 2, axis=1))
    m = np.sqrt(m_sq)
    d = s / m[:, None]

    cos_alpha = d @ direction
    sin_alpha = np.linalg.norm(np.cross(d, direction), axis=1)
    cos_beta = 1.0 / m
    sin_beta = np.sqrt(np.maximum(0.0, m_sq - 1.0)) * cos_beta

    denom = cos_alpha * cos_beta - sin_alpha * sin_beta
    valid = denom > 1e-12
    magnitudes = np.where(valid, 1.0 / np.where(valid, denom, 1.0), 1.0)
    return direction * float(magnitudes.max())


# ---------------------------------------------------------------------------
# Per-triangle clipping (Sutherland-Hodgman on lon/lat tile bbox)
# ---------------------------------------------------------------------------

def _clip_polygon_axis(
    polygon: list[tuple[float, float, float]],
    axis: int, sign: float, value: float,
) -> list[tuple[float, float, float]]:
    """Clip a convex polygon against ``sign * (point[axis] - value) >= 0``."""
    if not polygon:
        return polygon
    out: list[tuple[float, float, float]] = []
    n = len(polygon)
    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        da = sign * (a[axis] - value)
        db = sign * (b[axis] - value)
        if da >= 0:
            out.append(a)
        if (da > 0) != (db > 0):
            t = da / (da - db)
            out.append((
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            ))
    return out


def _clip_triangle_to_bbox(
    v0, v1, v2, west: float, south: float, east: float, north: float,
) -> list[tuple[float, float, float]]:
    """Sutherland-Hodgman clip of a triangle against a lon/lat bbox."""
    poly = [tuple(v0), tuple(v1), tuple(v2)]
    poly = _clip_polygon_axis(poly, 0, +1.0, west)
    poly = _clip_polygon_axis(poly, 0, -1.0, east)
    poly = _clip_polygon_axis(poly, 1, +1.0, south)
    poly = _clip_polygon_axis(poly, 1, -1.0, north)
    return poly


# ---------------------------------------------------------------------------
# Per-tile geometry build
# ---------------------------------------------------------------------------

def _build_tile_geometry(
    src_vertices: np.ndarray,           # (N, 3) (lon, lat, h)
    src_triangles: np.ndarray,          # (T, 3) int
    bbox: tuple[float, float, float, float],
    corner_height_fn,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip *src_triangles* to *bbox*, fan-triangulate, add tile corners
    with heights from *corner_height_fn(lon, lat)*, return
    ``(vertices, triangles)``.
    """
    west, south, east, north = bbox

    # Bbox-cull triangles whose AABB doesn't touch the tile.
    tri_lo = np.minimum.reduce([
        src_vertices[src_triangles[:, 0], :2],
        src_vertices[src_triangles[:, 1], :2],
        src_vertices[src_triangles[:, 2], :2],
    ])
    tri_hi = np.maximum.reduce([
        src_vertices[src_triangles[:, 0], :2],
        src_vertices[src_triangles[:, 1], :2],
        src_vertices[src_triangles[:, 2], :2],
    ])
    keep = (
        (tri_hi[:, 0] >= west) & (tri_lo[:, 0] <= east)
        & (tri_hi[:, 1] >= south) & (tri_lo[:, 1] <= north)
    )
    candidate_tris = src_triangles[keep]

    # Clip each candidate triangle and intern the polygon vertices.
    vertices: list[tuple[float, float, float]] = []
    key_to_idx: dict[tuple[float, float, float], int] = {}

    def _intern(v: tuple[float, float, float]) -> int:
        lon, lat, h = v
        # Snap to tile edges so quantization gives u==0/32767 / v==0/32767.
        if abs(lon - west) < 1e-9: lon = west
        elif abs(lon - east) < 1e-9: lon = east
        if abs(lat - south) < 1e-9: lat = south
        elif abs(lat - north) < 1e-9: lat = north
        key = (round(lon, 12), round(lat, 12), round(h, 6))
        idx = key_to_idx.get(key)
        if idx is None:
            idx = len(vertices)
            key_to_idx[key] = idx
            vertices.append((lon, lat, h))
        return idx

    for tri in candidate_tris:
        v0 = src_vertices[tri[0]]
        v1 = src_vertices[tri[1]]
        v2 = src_vertices[tri[2]]
        poly = _clip_triangle_to_bbox(v0, v1, v2, west, south, east, north)
        if len(poly) >= 3:
            for p in poly:
                _intern(p)

    # Always add the four tile corners with their interpolated source-mesh
    # height (linear barycentric inside the source hull, nearest-vertex
    # outside). Edge tiles whose AABB-overlapping triangles all fail to
    # clip in still get a 4-corner mesh so neighbouring tiles have a
    # consistent boundary to join against.
    for lon, lat in ((west, south), (east, south), (east, north), (west, north)):
        _intern((lon, lat, corner_height_fn(lon, lat)))

    vertices_arr = np.asarray(vertices, dtype=np.float64)
    if vertices_arr.shape[0] < 3:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)

    try:
        triangles = Delaunay(vertices_arr[:, :2]).simplices.astype(np.int64)
    except Exception as exc:
        logger.debug("Delaunay failed for tile %s (n=%d): %s",
                     bbox, vertices_arr.shape[0], exc)
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    return vertices_arr, triangles


def _decimate(
    vertices: np.ndarray, triangles: np.ndarray, budget: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce vertex count to *budget* via deterministic random subsample +
    re-Delaunay. Always preserves the last 4 vertices (tile corners).
    """
    n = vertices.shape[0]
    if n <= budget:
        return vertices, triangles
    keep_count = max(0, budget - 4)
    rng = np.random.default_rng(seed=42)
    interior = np.arange(0, n - 4)
    chosen = rng.choice(interior, size=keep_count, replace=False) if keep_count else np.empty(0, dtype=np.int64)
    keep = np.concatenate([np.sort(chosen), np.arange(n - 4, n)])
    new_vertices = vertices[keep]
    try:
        new_triangles = Delaunay(new_vertices[:, :2]).simplices.astype(np.int64)
    except Exception:
        return vertices, triangles
    return new_vertices, new_triangles


def _ensure_ccw(vertices_xy: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Flip CW triangles to CCW (positive signed area in lon/lat space)."""
    v0 = vertices_xy[triangles[:, 0]]
    v1 = vertices_xy[triangles[:, 1]]
    v2 = vertices_xy[triangles[:, 2]]
    cross = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) \
            - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])
    flip = cross < 0
    out = triangles.copy()
    out[flip, 1] = triangles[flip, 2]
    out[flip, 2] = triangles[flip, 1]
    return out


# ---------------------------------------------------------------------------
# Per-tile baked skirts (mask LOD-transition cracks Cesium's runtime
# skirt is too shallow to cover)
# ---------------------------------------------------------------------------

def _skirt_depth_m(vertices_ll: np.ndarray) -> float:
    """Per-tile skirt depth: deep enough to bridge LOD-transition mismatches."""
    if vertices_ll.shape[0] == 0:
        return 0.0
    relief = float(vertices_ll[:, 2].max() - vertices_ll[:, 2].min())
    return max(_SKIRT_FLOOR_M, _SKIRT_RELIEF_RATIO * relief)


def _add_skirts(
    vertices_ll: np.ndarray, triangles: np.ndarray,
    bbox: tuple[float, float, float, float], skirt_depth: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Append a vertical curtain of duplicate vertices at ``h - skirt_depth``
    around the four tile edges, plus two triangles per edge segment.

    Returns ``(vertices_new, triangles_new, is_skirt)`` where
    ``is_skirt`` is a bool array of length ``vertices_new.shape[0]``
    flagging the appended skirt vertices.

    Triangle winding is chosen so the 3D face normal points OUTWARD from
    the tile, matching Cesium's default back-face culling (CCW = front).
    Edges are walked in canonical CCW perimeter order (W: south→north,
    N: west→east, E: north→south, S: east→west) so a single pattern
    ``(a_orig, b_orig, a_skirt)`` + ``(b_orig, b_skirt, a_skirt)``
    produces outward-facing triangles for every edge.
    """
    west, south, east, north = bbox
    n_orig = vertices_ll.shape[0]
    is_skirt = np.zeros(n_orig, dtype=bool)
    if skirt_depth <= 0.0 or n_orig < 2:
        return vertices_ll, triangles, is_skirt

    lon = vertices_ll[:, 0]
    lat = vertices_ll[:, 1]
    is_west = np.abs(lon - west) < _EDGE_SNAP_TOL_DEG
    is_east = np.abs(lon - east) < _EDGE_SNAP_TOL_DEG
    is_south = np.abs(lat - south) < _EDGE_SNAP_TOL_DEG
    is_north = np.abs(lat - north) < _EDGE_SNAP_TOL_DEG
    is_edge = is_west | is_east | is_south | is_north
    edge_idx = np.where(is_edge)[0]
    if edge_idx.size < 2:
        return vertices_ll, triangles, is_skirt

    # One skirt vertex per edge vertex (corners get exactly one).
    skirt_verts = vertices_ll[edge_idx].copy()
    skirt_verts[:, 2] -= skirt_depth
    skirt_for_orig = -np.ones(n_orig, dtype=np.int64)
    skirt_for_orig[edge_idx] = n_orig + np.arange(edge_idx.size)

    skirt_tris: list[tuple[int, int, int]] = []
    edge_specs = (
        (is_west, lat, True),    # W: south -> north (lat asc)
        (is_north, lon, True),   # N: west -> east  (lon asc)
        (is_east, lat, False),   # E: north -> south (lat desc)
        (is_south, lon, False),  # S: east -> west  (lon desc)
    )
    for mask, axis, ascending in edge_specs:
        idxs = np.where(mask)[0]
        if idxs.size < 2:
            continue
        order = np.argsort(axis[idxs], kind="stable")
        if not ascending:
            order = order[::-1]
        sorted_idx = idxs[order]
        for i in range(len(sorted_idx) - 1):
            a_o = int(sorted_idx[i])
            b_o = int(sorted_idx[i + 1])
            a_s = int(skirt_for_orig[a_o])
            b_s = int(skirt_for_orig[b_o])
            skirt_tris.append((a_o, b_o, a_s))
            skirt_tris.append((b_o, b_s, a_s))

    if not skirt_tris:
        return vertices_ll, triangles, is_skirt

    new_verts = np.vstack([vertices_ll, skirt_verts])
    new_tris = np.vstack([triangles, np.asarray(skirt_tris, dtype=np.int64)])
    new_is_skirt = np.zeros(new_verts.shape[0], dtype=bool)
    new_is_skirt[n_orig:] = True
    return new_verts, new_tris, new_is_skirt


# ---------------------------------------------------------------------------
# Per-tile QM byte encoder
# ---------------------------------------------------------------------------

def _edge_index_lists(
    u_q: np.ndarray, v_q: np.ndarray, is_skirt: np.ndarray,
):
    """Return ``(west, south, east, north)`` index arrays into the vertex
    buffer. West/east sorted by v ascending; south/north by u ascending.
    Skirt vertices share (u, v) with their originals but are excluded so
    Cesium treats the originals as the only boundary vertices.
    """
    not_skirt = ~is_skirt
    west = np.where((u_q == 0) & not_skirt)[0]
    west = west[np.argsort(v_q[west], kind="stable")]
    south = np.where((v_q == 0) & not_skirt)[0]
    south = south[np.argsort(u_q[south], kind="stable")]
    east = np.where((u_q == 32767) & not_skirt)[0]
    east = east[np.argsort(v_q[east], kind="stable")]
    north = np.where((v_q == 32767) & not_skirt)[0]
    north = north[np.argsort(u_q[north], kind="stable")]
    return west, south, east, north


def _encode_tile(
    vertices_ll: np.ndarray, triangles: np.ndarray,
    bbox: tuple[float, float, float, float],
    skirt_depth: float = 0.0,
) -> Optional[bytes]:
    """Encode a per-tile mesh as a quantized-mesh-1.0 ``.terrain`` blob.

    If ``skirt_depth > 0``, per-tile vertical-curtain skirts are baked
    into the mesh before encoding.
    """
    n_orig = vertices_ll.shape[0]
    if n_orig < 3 or triangles.shape[0] < 1:
        return None

    triangles = _ensure_ccw(vertices_ll[:, :2], triangles)
    vertices_ll, triangles, is_skirt = _add_skirts(
        vertices_ll, triangles, bbox, skirt_depth,
    )
    n_total = vertices_ll.shape[0]

    tris_flat = triangles.ravel().astype(np.int64)
    relabeled, permutation = _relabel_for_high_watermark(tris_flat, n_total)
    n = permutation.shape[0]
    if n < 3:
        return None
    verts = vertices_ll[permutation]
    is_skirt_perm = is_skirt[permutation]

    west, south, east, north = bbox
    lon = verts[:, 0]
    lat = verts[:, 1]
    h = verts[:, 2]
    min_h = float(h.min())
    max_h = float(h.max())
    h_range = max_h - min_h

    u_q = np.clip(np.round((lon - west) / (east - west) * 32767.0), 0, 32767).astype(np.int32)
    v_q = np.clip(np.round((lat - south) / (north - south) * 32767.0), 0, 32767).astype(np.int32)
    h_q = (
        np.clip(np.round((h - min_h) / h_range * 32767.0), 0, 32767).astype(np.int32)
        if h_range > 0 else np.zeros(n, dtype=np.int32)
    )

    ecef_x, ecef_y, ecef_z = _GEO_TO_ECEF.transform(lon, lat, h)
    ecef = np.column_stack([ecef_x, ecef_y, ecef_z])
    bs_center, bs_radius = _bounding_sphere(ecef)
    hop = _horizon_occlusion_point(ecef, bs_center)

    out = bytearray(struct.pack(
        "<3d2f4d3d",
        bs_center[0], bs_center[1], bs_center[2],
        min_h, max_h,
        bs_center[0], bs_center[1], bs_center[2], bs_radius,
        hop[0], hop[1], hop[2],
    ))
    out += struct.pack("<I", n)
    out += _zigzag_delta_encode_u16(u_q).tobytes()
    out += _zigzag_delta_encode_u16(v_q).tobytes()
    out += _zigzag_delta_encode_u16(h_q).tobytes()

    use_u32 = n > _U16_INDEX_LIMIT
    align = 4 if use_u32 else 2
    while len(out) % align:
        out += b"\x00"

    triangle_count = relabeled.size // 3
    out += struct.pack("<I", triangle_count)
    encoded_tris = _high_watermark_encode(relabeled)
    out += encoded_tris.astype("<u4" if use_u32 else "<u2").tobytes()

    edge_dtype = "<u4" if use_u32 else "<u2"
    for edge in _edge_index_lists(u_q, v_q, is_skirt_perm):
        out += struct.pack("<I", edge.size)
        out += edge.astype(edge_dtype).tobytes()

    return bytes(out)


# ---------------------------------------------------------------------------
# LOD pyramid driver
# ---------------------------------------------------------------------------

def _tiles_for_bbox(
    z: int, bbox: tuple[float, float, float, float],
    min_lod: int = 0,
) -> list[tuple[int, int]]:
    """Tile (x, y) coords at level *z* in EPSG:4326 TMS whose tile bbox
    intersects *bbox*. Returns nothing when ``z < min_lod``.

    The eps shift on the upper bounds avoids accidentally including the
    next-tile-over when the bbox east/north edge sits exactly on a tile
    boundary.
    """
    if z < min_lod:
        return []
    nx = 2 << z
    ny = 1 << z
    west, south, east, north = bbox
    lon_step = 360.0 / nx
    lat_step = 180.0 / ny
    eps = 1e-9
    x_min = max(0, min(nx - 1, int((west + 180.0) // lon_step)))
    x_max = max(0, min(nx - 1, int((east - eps + 180.0) // lon_step)))
    y_min = max(0, min(ny - 1, int((south + 90.0) // lat_step)))
    y_max = max(0, min(ny - 1, int((north - eps + 90.0) // lat_step)))
    return [(x, y) for x in range(x_min, x_max + 1) for y in range(y_min, y_max + 1)]


def _tile_bbox(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """EPSG:4326 TMS west/south/east/north for tile ``(z, x, y)``."""
    nx = 2 << z
    ny = 1 << z
    lon_step = 360.0 / nx
    lat_step = 180.0 / ny
    west = -180.0 + x * lon_step
    south = -90.0 + y * lat_step
    return west, south, west + lon_step, south + lat_step


def _budget_for_z(z: int, max_depth: int) -> int:
    """Vertex budget at LOD *z*, quartered for each level below *max_depth*."""
    levels_below = max(0, max_depth - z)
    return max(_BUDGET_FLOOR, _BUDGET_AT_MAX_LOD // (4 ** levels_below))


def _available_for_level(tiles_xy: list[tuple[int, int]]) -> list[dict]:
    """Cesium ``available`` range covering the emitted ``(x, y)`` tiles at one LOD."""
    if not tiles_xy:
        return []
    xs = [x for x, _ in tiles_xy]
    ys = [y for _, y in tiles_xy]
    return [{
        "startX": min(xs), "endX": max(xs),
        "startY": min(ys), "endY": max(ys),
    }]


def _write_layer_json(
    out_dir: Path,
    bbox: tuple[float, float, float, float],
    available: list[list[dict]],
) -> None:
    """Write Cesium ``layer.json`` for a quantized-mesh tileset."""
    layer = {
        "tilejson": "2.1.0",
        "format": "quantized-mesh-1.0",
        "version": "1.0.0",
        "scheme": "tms",
        "projection": "EPSG:4326",
        "tiles": ["{z}/{x}/{y}.terrain?v={version}"],
        "extensions": [],
        "bounds": [bbox[0], bbox[1], bbox[2], bbox[3]],
        "available": available,
    }
    (out_dir / "layer.json").write_text(json.dumps(layer))


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------

def _scene_to_lonlat_mesh(scene) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lon_lat_h, triangles)`` for the scene's terrain mesh.

    Prefers ``terrain_unclipped`` (created by ``normalize`` when
    ``qm_terrain_padding > 0``) so QM tiles extend slightly past the
    scene bbox; falls back to the clipped ``terrain`` mesh.
    """
    unclipped = getattr(scene, "terrain_unclipped", None)
    terrain = unclipped if (unclipped is not None and not unclipped.is_empty) else getattr(scene, "terrain", None)
    if terrain is None or terrain.is_empty:
        raise ValueError("QuantizedMeshExporter requires a non-empty terrain mesh.")
    if scene.frame is None or scene.frame.scene_crs is None:
        raise ValueError("QuantizedMeshExporter requires scene.frame.scene_crs.")
    if scene.frame.anchor_x is None or scene.frame.anchor_y is None:
        raise ValueError("QuantizedMeshExporter requires anchor_x / anchor_y.")
    if terrain.vertical_crs != "ellipsoid" and not getattr(terrain, "synthetic", False):
        logger.warning(
            "Terrain vertical_crs is %r, not 'ellipsoid' — QM heights are "
            "ellipsoidal by spec", terrain.vertical_crs,
        )

    v = terrain.vertices
    lon, lat = scene.frame.to_geo(v[:, 0], v[:, 1])
    vertices_ll = np.column_stack([
        np.asarray(lon, dtype=np.float64),
        np.asarray(lat, dtype=np.float64),
        np.asarray(v[:, 2], dtype=np.float64),
    ])
    triangles = terrain.indices.reshape(-1, 3).astype(np.int64)
    return vertices_ll, triangles


class QuantizedMeshExporter:
    """Native QM writer; replaces the GeoTIFF + mago-3d-terrainer pipeline."""

    def export(self, scene, path: str, **kwargs) -> None:
        """Write a quantized-mesh LOD pyramid for *scene* under *path*."""
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        max_depth = int(kwargs.get("max_depth", 14))
        min_lod = int(kwargs.get("min_lod", _EMISSION_MIN_LOD))

        src_vertices, src_triangles = _scene_to_lonlat_mesh(scene)
        scene_bbox = (
            float(src_vertices[:, 0].min()), float(src_vertices[:, 1].min()),
            float(src_vertices[:, 0].max()), float(src_vertices[:, 1].max()),
        )

        # Corner heights:
        #  * Inside source hull   -> linear barycentric (matches USD's
        #    local Delaunay exactly).
        #  * Outside source hull  -> nearest-source-vertex height (hard
        #    cliff at the scene boundary; viewer's global terrain
        #    provider fills beyond).
        src_linear = LinearNDInterpolator(
            src_vertices[:, :2], src_vertices[:, 2], fill_value=np.nan,
        )
        src_tree = cKDTree(src_vertices[:, :2])

        def corner_height(lon: float, lat: float) -> float:
            h = float(src_linear(lon, lat))
            if np.isfinite(h):
                return h
            _, idx = src_tree.query([lon, lat])
            return float(src_vertices[int(idx), 2])

        available: list[list[dict]] = []
        emitted_total = 0
        for z in range(0, max_depth + 1):
            budget = _budget_for_z(z, max_depth)
            emitted_at_z: list[tuple[int, int]] = []
            for x, y in _tiles_for_bbox(z, scene_bbox, min_lod):
                bbox = _tile_bbox(z, x, y)
                vertices, triangles = _build_tile_geometry(
                    src_vertices, src_triangles, bbox, corner_height,
                )
                if vertices.shape[0] < 3:
                    continue
                vertices, triangles = _decimate(vertices, triangles, budget)
                skirt_depth = _skirt_depth_m(vertices)
                tile_bytes = _encode_tile(
                    vertices, triangles, bbox, skirt_depth=skirt_depth,
                )
                if tile_bytes is None:
                    continue
                tile_path = out_dir / str(z) / str(x) / f"{y}.terrain"
                tile_path.parent.mkdir(parents=True, exist_ok=True)
                tile_path.write_bytes(tile_bytes)
                emitted_at_z.append((x, y))
                emitted_total += 1
            available.append(_available_for_level(emitted_at_z))

        _write_layer_json(out_dir, scene_bbox, available)
        logger.info(
            "QuantizedMesh: wrote %d tiles in z=[%d, %d] under %s",
            emitted_total, min_lod, max_depth, out_dir,
        )

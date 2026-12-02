# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""S2 cell tiling for tiled-USD export."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon

from ..scene_data import (
    BuildingCollection,
    BuildingMesh,
    InstanceLayer,
    MobilityMesh,
    TerrainMesh,
)
from ..terrain_sampler import TerrainSampler

logger = logging.getLogger(__name__)

try:
    from s2sphere import Cell, CellId, LatLng, LatLngRect, RegionCoverer
except ImportError:  # pragma: no cover
    Cell = CellId = LatLng = LatLngRect = RegionCoverer = None  # type: ignore


@dataclass(frozen=True)
class S2Tile:
    """One S2 covering cell: identity plus scene-XY boundary polygon."""

    cell_id: object  # s2sphere.CellId
    token: str
    id_u64: int
    boundary_xy: Polygon


def _require_s2sphere() -> None:
    """Raise if s2sphere is not installed."""
    if CellId is None:
        raise RuntimeError(
            "s2sphere is required for tiledusd_mode=s2; install with: pip install s2sphere"
        )


def _normalize_level(level: int) -> int:
    """Validate that *level* is in ``[0, 30]`` and return it."""
    if level < 0 or level > 30:
        raise ValueError(f"s2_level must be in [0, 30], got {level}")
    return level


def is_s2_tiledusd(config: dict[str, Any]) -> bool:
    """True when *config* has tiledusd_mode=s2 and a tiledusd_s2_level."""
    return (
        config.get("tiledusd_mode") == "s2"
        and config.get("tiledusd_s2_level") is not None
    )


def _unique_parents(cell_ids: list, level: int) -> list:
    """Unique parent CellIds at *level*, sorted by id."""
    level = _normalize_level(level)
    seen: set[int] = set()
    out = []
    for cid in cell_ids:
        parent = cid.parent(level) if cid.level() != level else cid
        uid = int(parent.id())
        if uid in seen:
            continue
        seen.add(uid)
        out.append(parent)
    out.sort(key=lambda c: int(c.id()))
    return out


def covering_cell_ids_wgs84(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    level: int,
) -> list:
    """S2 CellIds at *level* covering the WGS84 bbox."""
    _require_s2sphere()
    level = _normalize_level(level)
    lo = LatLng.from_degrees(float(min_lat), float(min_lon))
    hi = LatLng.from_degrees(float(max_lat), float(max_lon))
    rect = LatLngRect.from_point_pair(lo, hi)
    coverer = RegionCoverer()
    coverer.min_level = level
    coverer.max_level = level
    coverer.max_cells = 1_000_000
    out = _unique_parents(coverer.get_covering(rect), level)
    if not out:
        raise RuntimeError(f"S2 covering at level {level} produced no cells")
    return out


def _lon_bbox(lons: list[float]) -> tuple[float, float]:
    """Tightest longitude interval covering *lons* (handles antimeridian).

    Returns ``(west, east)``. When the interval crosses ±180°, ``west > east``
    (e.g. ``(179.0, -179.0)``); otherwise ``west <= east``.
    """
    xs = sorted(lons)
    if len(xs) == 1:
        return xs[0], xs[0]
    max_gap = -1.0
    after_gap = 0
    for i in range(len(xs) - 1):
        gap = xs[i + 1] - xs[i]
        if gap > max_gap:
            max_gap = gap
            after_gap = i + 1
    wrap_gap = (xs[0] + 360.0) - xs[-1]
    if wrap_gap > max_gap:
        return xs[0], xs[-1]
    return xs[after_gap], xs[after_gap - 1]


def download_extent_from_cell_ids(cell_ids: list) -> tuple[float, float, float, float]:
    """WGS84 (west, south, east, north) AABB of *cell_ids* vertices."""
    _require_s2sphere()
    if not cell_ids:
        raise RuntimeError("download_extent_from_cell_ids: empty cell set")
    min_lat, max_lat = 90.0, -90.0
    lons: list[float] = []
    for cid in cell_ids:
        cell = Cell(cid)
        for i in range(4):
            ll = LatLng.from_point(cell.get_vertex(i))
            lat = float(ll.lat().degrees)
            lon = float(ll.lng().degrees)
            min_lat = min(min_lat, lat)
            max_lat = max(max_lat, lat)
            lons.append(lon)
    west, east = _lon_bbox(lons)
    return (west, min_lat, east, max_lat)


def resolve_s2_download_extent(
    interest_wgs84: tuple[float, float, float, float],
    level: int,
    *,
    clip: bool = True,
) -> tuple[tuple[float, float, float, float], list]:
    """Return (download_extent, cells). clip=false → AABB of whole covering cells."""
    min_lon, min_lat, max_lon, max_lat = interest_wgs84
    cells = covering_cell_ids_wgs84(min_lon, min_lat, max_lon, max_lat, level)
    if clip:
        return (float(min_lon), float(min_lat), float(max_lon), float(max_lat)), cells
    return download_extent_from_cell_ids(cells), cells


def configure_s2_download(
    config: dict[str, Any],
    interest_wgs84: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Store interest/cells on *config*; return download_extent WGS84 bbox."""
    level = int(config["tiledusd_s2_level"])
    clip = bool(config.get("clip", True))
    download, cells = resolve_s2_download_extent(interest_wgs84, level, clip=clip)
    config["s2_interest_wgs84"] = interest_wgs84
    config["s2_cell_ids"] = [int(c.id()) for c in cells]
    if not clip:
        logger.info(
            "S2 clip=false: download_extent %s (interest %s, %d cells)",
            download, interest_wgs84, len(cells),
        )
    return download


def cell_ids_from_u64(ids: list[int], level: int) -> list:
    """Rebuild S2 CellIds from uint64 ids, parented to *level*."""
    _require_s2sphere()
    level = _normalize_level(level)
    out = []
    for uid in ids:
        cid = CellId(int(uid))
        if cid.level() != level:
            cid = cid.parent(level)
        out.append(cid)
    return out


def _cell_boundary_xy(cell_id, frame) -> Polygon:
    """Scene-XY polygon of an S2 cell's four vertices via *frame*."""
    cell = Cell(cell_id)
    coords = []
    for i in range(4):
        ll = LatLng.from_point(cell.get_vertex(i))
        x, y = frame.geo2ov(ll.lat().degrees, ll.lng().degrees)
        coords.append((float(x), float(y)))
    poly = Polygon(coords)
    if not poly.is_valid or poly.is_empty or poly.area <= 0.0:
        poly = Polygon(coords).buffer(0)
    return poly


def covering_tiles(
    frame,
    x_min: float,
    x_span: float,
    y_min: float,
    y_span: float,
    level: int,
) -> list[S2Tile]:
    """S2 tiles covering a scene-XY AABB at *level*."""
    corners = [
        (x_min, y_min),
        (x_min + x_span, y_min),
        (x_min + x_span, y_min + y_span),
        (x_min, y_min + y_span),
    ]
    lats, lons = [], []
    for x, y in corners:
        lat, lon = frame.ov2geo(float(x), float(y))
        lats.append(lat)
        lons.append(lon)
    return covering_tiles_wgs84(
        frame, min(lons), min(lats), max(lons), max(lats), level,
    )


def covering_tiles_wgs84(
    frame,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    level: int,
) -> list[S2Tile]:
    """S2 tiles covering a WGS84 bbox at *level*."""
    return tiles_from_cell_ids(
        frame,
        covering_cell_ids_wgs84(min_lon, min_lat, max_lon, max_lat, level),
        level,
    )


def tiles_from_cell_ids(frame, cell_ids: list, level: int) -> list[S2Tile]:
    """S2Tile list (scene-XY boundaries) for *cell_ids* at *level*."""
    parents = _unique_parents(cell_ids, level)
    tiles = [
        S2Tile(
            cell_id=cid,
            token=cid.to_token(),
            id_u64=int(cid.id()),
            boundary_xy=_cell_boundary_xy(cid, frame),
        )
        for cid in parents
    ]
    if not tiles:
        raise RuntimeError(f"S2 covering at level {level} produced no cells")
    logger.info("S2 covering level=%d: %d cells", level, len(tiles))
    return tiles


def interest_polygon_xy(
    frame,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
) -> Polygon:
    """WGS84 bbox → scene-XY polygon via *frame*."""
    coords = []
    for lat, lon in (
        (min_lat, min_lon),
        (min_lat, max_lon),
        (max_lat, max_lon),
        (max_lat, min_lon),
    ):
        x, y = frame.geo2ov(float(lat), float(lon))
        coords.append((float(x), float(y)))
    poly = Polygon(coords)
    if not poly.is_valid or poly.is_empty:
        poly = poly.buffer(0)
    return poly


def _footprint_hull_xy(building: BuildingMesh) -> Polygon | None:
    """XY convex hull of a building, or a tiny polygon for degenerate hulls."""
    if building.vertices.size == 0:
        return None
    hull = MultiPoint(building.vertices[:, :2]).convex_hull
    if hull.is_empty:
        return None
    if hull.geom_type == "Polygon":
        return hull
    if hull.geom_type == "Point":
        x, y = hull.x, hull.y
        eps = 1e-3
        return Polygon([
            (x - eps, y - eps), (x + eps, y - eps),
            (x + eps, y + eps), (x - eps, y + eps),
        ])
    if hull.geom_type == "LineString":
        return hull.buffer(1e-3)
    return None


def assign_building_to_tile(
    building: BuildingMesh,
    tiles: list[S2Tile],
) -> int | None:
    """Area-majority footprint → tile; tie-break lowest cell id. None if no overlap."""
    hull = _footprint_hull_xy(building)
    if hull is None or not tiles:
        return None

    best_idx = 0
    best_area = -1.0
    best_id = tiles[0].id_u64
    for i, tile in enumerate(tiles):
        inter = hull.intersection(tile.boundary_xy)
        area = float(inter.area) if not inter.is_empty else 0.0
        if area > best_area or (area == best_area and tile.id_u64 < best_id):
            best_area = area
            best_id = tile.id_u64
            best_idx = i

    if best_area > 0.0:
        return best_idx

    pt = Point(
        float(np.mean(building.vertices[:, 0])),
        float(np.mean(building.vertices[:, 1])),
    )
    for i, tile in enumerate(tiles):
        if tile.boundary_xy.contains(pt) or tile.boundary_xy.touches(pt):
            return i
    return None


def tile_buildings_s2(
    scene,
    tiles: list[S2Tile],
) -> tuple[list[BuildingCollection], dict[str, int]]:
    """Assign buildings to S2 tiles (area-majority); return per-tile collections."""
    out = [BuildingCollection() for _ in tiles]
    name_to_tile: dict[str, int] = {}
    if scene.buildings is None:
        return out, name_to_tile
    skipped = 0
    for b in scene.buildings:
        if b.vertices.size == 0:
            continue
        idx = assign_building_to_tile(b, tiles)
        if idx is None:
            skipped += 1
            continue
        out[idx].add(b)
        name_to_tile[b.name] = idx
    if skipped:
        logger.info(
            "S2 tiling: skipped %d buildings with no overlap of covering cells",
            skipped,
        )
    return out, name_to_tile


def _barycentric_z(
    px: float, py: float,
    tri_xy: np.ndarray, tri_z: np.ndarray,
) -> float:
    """Interpolate triangle Z at ``(px, py)`` via barycentric weights."""
    x1, y1 = tri_xy[0]
    x2, y2 = tri_xy[1]
    x3, y3 = tri_xy[2]
    denom = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    if abs(denom) < 1e-18:
        return float(np.mean(tri_z))
    w1 = ((y2 - y3) * (px - x3) + (x3 - x2) * (py - y3)) / denom
    w2 = ((y3 - y1) * (px - x3) + (x1 - x3) * (py - y3)) / denom
    w3 = 1.0 - w1 - w2
    return float(w1 * tri_z[0] + w2 * tri_z[1] + w3 * tri_z[2])


def _fan_triangulate(coords: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Fan-triangulate a polygon ring from vertex 0; return index triples."""
    if len(coords) < 3:
        return []
    return [(0, i, i + 1) for i in range(1, len(coords) - 1)]


def _clip_triangle_to_poly(
    v0: np.ndarray, v1: np.ndarray, v2: np.ndarray,
    clip_poly: Polygon,
) -> list[np.ndarray]:
    """Clip a 3D triangle to *clip_poly* and return triangulated fragments with interpolated Z."""
    tri = Polygon([(float(v0[0]), float(v0[1])),
                   (float(v1[0]), float(v1[1])),
                   (float(v2[0]), float(v2[1]))])
    if not tri.is_valid or tri.is_empty or tri.area <= 0.0:
        return []
    inter = tri.intersection(clip_poly)
    if inter.is_empty:
        return []

    if inter.geom_type == "Polygon":
        polys = [inter]
    elif inter.geom_type == "MultiPolygon":
        polys = list(inter.geoms)
    elif inter.geom_type == "GeometryCollection":
        polys = [g for g in inter.geoms if g.geom_type == "Polygon"]
    else:
        return []

    tri_xy = np.array([[v0[0], v0[1]], [v1[0], v1[1]], [v2[0], v2[1]]], dtype=np.float64)
    tri_z = np.array([v0[2], v1[2], v2[2]], dtype=np.float64)
    out: list[np.ndarray] = []
    for poly in polys:
        if poly.is_empty or poly.area <= 0.0:
            continue
        ring = list(poly.exterior.coords[:-1])
        if len(ring) < 3:
            continue
        for a, b, c in _fan_triangulate(ring):
            pts = [
                [ring[i][0], ring[i][1], _barycentric_z(ring[i][0], ring[i][1], tri_xy, tri_z)]
                for i in (a, b, c)
            ]
            out.append(np.asarray(pts, dtype=np.float64))
    return out


def clip_mesh_to_polygon(
    vertices: np.ndarray,
    indices: np.ndarray,
    clip_poly: Polygon,
    *,
    face_data: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Clip triangle mesh to *clip_poly*; keep aligned *face_data* if given."""
    if vertices.size == 0 or indices.size == 0 or clip_poly.is_empty:
        empty_v = np.empty((0, 3), dtype=np.float64)
        empty_i = np.empty(0, dtype=np.uint32)
        empty_f = None if face_data is None else np.empty((0,), dtype=face_data.dtype)
        return empty_v, empty_i, empty_f

    tri = indices.reshape(-1, 3)
    out_verts: list[list[float]] = []
    out_idx: list[int] = []
    out_face: list = []
    vert_map: dict[tuple[float, float, float], int] = {}

    def _vid(pt: np.ndarray) -> int:
        key = (round(float(pt[0]), 9), round(float(pt[1]), 9), round(float(pt[2]), 9))
        existing = vert_map.get(key)
        if existing is not None:
            return existing
        vid = len(out_verts)
        vert_map[key] = vid
        out_verts.append([float(pt[0]), float(pt[1]), float(pt[2])])
        return vid

    for ti, (i0, i1, i2) in enumerate(tri):
        for ct in _clip_triangle_to_poly(
            vertices[i0], vertices[i1], vertices[i2], clip_poly,
        ):
            a, b, c = _vid(ct[0]), _vid(ct[1]), _vid(ct[2])
            if a == b or b == c or a == c:
                continue
            out_idx.extend([a, b, c])
            if face_data is not None:
                out_face.append(face_data[ti])

    if not out_idx:
        empty_v = np.empty((0, 3), dtype=np.float64)
        empty_i = np.empty(0, dtype=np.uint32)
        empty_f = None if face_data is None else np.empty((0,), dtype=face_data.dtype)
        return empty_v, empty_i, empty_f

    v = np.asarray(out_verts, dtype=np.float64)
    i = np.asarray(out_idx, dtype=np.uint32)
    f = None if face_data is None else np.asarray(out_face, dtype=face_data.dtype)
    return v, i, f


def _sample_z_at_xy(
    x: float, y: float,
    terrain: TerrainMesh | None,
    mean_z: float,
    sampler: "TerrainSampler | None" = None,
) -> float:
    """Barycentric terrain Z at ``(x, y)``, or *mean_z* if terrain is empty."""
    if terrain is None or terrain.is_empty:
        return mean_z
    if sampler is None:
        sampler = TerrainSampler(terrain.vertices, terrain.indices)
    return float(sampler.sample(np.array([[x, y]]))[0])


def _terrain_meta(terrain: TerrainMesh | None) -> dict:
    """Copy frame and CRS flags from *terrain*."""
    if terrain is None or terrain.is_empty:
        return dict(source_crs=None, vertical_crs=None)
    return dict(
        frame=terrain.frame,
        source_crs=terrain.source_crs,
        vertical_crs=terrain.vertical_crs,
    )


def _terrain_covering_poly(
    clip_poly: Polygon,
    terrain: TerrainMesh | None,
    mean_z: float,
    **meta,
) -> TerrainMesh:
    """Fan-triangulated terrain covering *clip_poly*, sampling Z from *terrain*."""
    if clip_poly.is_empty or clip_poly.area <= 0.0:
        return _flat_terrain_for_poly(
            clip_poly if not clip_poly.is_empty else Polygon([(0, 0), (1, 0), (1, 1)]),
            mean_z,
            **meta,
        )
    ring = list(clip_poly.exterior.coords[:-1])
    if len(ring) < 3:
        return _flat_terrain_for_poly(clip_poly, mean_z, **meta)
    sampler = (
        None if terrain is None or terrain.is_empty
        else TerrainSampler(terrain.vertices, terrain.indices)
    )
    verts = [
        [float(x), float(y), _sample_z_at_xy(float(x), float(y), terrain, mean_z, sampler)]
        for x, y in ring
    ]
    idx: list[int] = []
    for a, b, c in _fan_triangulate([(v[0], v[1]) for v in verts]):
        idx.extend([a, b, c])
    return TerrainMesh(
        vertices=np.asarray(verts, dtype=np.float64),
        indices=np.asarray(idx, dtype=np.uint32),
        **meta,
    )


def _flat_terrain_for_poly(
    clip_poly: Polygon,
    z: float,
    **meta,
) -> TerrainMesh:
    """Fan-triangulated constant-Z terrain covering *clip_poly*."""
    ring = []
    if not clip_poly.is_empty:
        ring = list(clip_poly.exterior.coords[:-1])
    if len(ring) < 3:
        ring = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    verts = [[float(x), float(y), float(z)] for x, y in ring]
    idx: list[int] = []
    for a, b, c in _fan_triangulate([(v[0], v[1]) for v in verts]):
        idx.extend([a, b, c])
    return TerrainMesh(
        vertices=np.asarray(verts, dtype=np.float64),
        indices=np.asarray(idx, dtype=np.uint32),
        **meta,
    )


def _tile_clip_poly(tile: S2Tile, interest_xy: Polygon | None) -> Polygon:
    """Tile boundary intersected with *interest_xy* if given; else the cell polygon."""
    if interest_xy is None:
        return tile.boundary_xy
    inter = tile.boundary_xy.intersection(interest_xy)
    if inter.is_empty:
        return Polygon()
    if inter.geom_type == "Polygon":
        return inter
    if inter.geom_type == "MultiPolygon":
        return max(inter.geoms, key=lambda g: g.area)
    return Polygon()


def terrain_xy_coverage_ratio(terrain: TerrainMesh, poly: Polygon) -> float:
    """Fraction of *poly* covered by the XY convex hull of *terrain*."""
    if terrain is None or terrain.is_empty or poly.is_empty or poly.area <= 0.0:
        return 0.0
    hull = MultiPoint(terrain.vertices[:, :2]).convex_hull
    if hull.is_empty:
        return 0.0
    inter = hull.intersection(poly)
    if inter.is_empty:
        return 0.0
    return float(inter.area) / float(poly.area)


def assert_s2_ground_coverage(
    tiles: list[S2Tile],
    terrains: list[TerrainMesh],
    *,
    interest_xy: Polygon | None = None,
    min_coverage: float = 0.95,
) -> None:
    """Raise if per-cell or union terrain XY coverage is below *min_coverage*."""
    from shapely.ops import unary_union

    if len(tiles) != len(terrains):
        raise RuntimeError(
            f"S2 ground coverage check: tile/terrain count mismatch "
            f"({len(tiles)} tiles, {len(terrains)} terrains)"
        )
    failures: list[str] = []
    required_polys: list[Polygon] = []
    terrain_hulls: list = []
    for tile, terrain in zip(tiles, terrains):
        required = _tile_clip_poly(tile, interest_xy)
        if required.is_empty or required.area <= 0.0:
            continue
        required_polys.append(required)
        if terrain is None or terrain.is_empty:
            failures.append(f"{tile.token}: missing ground_plane mesh")
            continue
        ratio = terrain_xy_coverage_ratio(terrain, required)
        if ratio < min_coverage:
            failures.append(
                f"{tile.token}: coverage {ratio:.1%} < {min_coverage:.0%} "
                f"(required area {required.area:.1f} m^2)"
            )
        hull = MultiPoint(terrain.vertices[:, :2]).convex_hull
        if not hull.is_empty:
            terrain_hulls.append(hull)

    if required_polys and terrain_hulls:
        required_union = unary_union(required_polys)
        terrain_union = unary_union(terrain_hulls)
        if not required_union.is_empty and required_union.area > 0.0:
            union_ratio = float(terrain_union.intersection(required_union).area) / float(
                required_union.area
            )
            if union_ratio < min_coverage:
                failures.append(
                    f"covering union: coverage {union_ratio:.1%} < {min_coverage:.0%} "
                    f"(holes or gaps in solid S2 ground)"
                )

    if failures:
        raise RuntimeError(
            "S2 ground plane does not cover the full S2 tiling area:\n  - "
            + "\n  - ".join(failures)
        )
    logger.info(
        "S2 ground coverage OK: %d cells, solid covering at >= %.0f%%",
        len(tiles), min_coverage * 100.0,
    )


def split_terrain_s2(
    terrain: TerrainMesh | None,
    tiles: list[S2Tile],
    *,
    interest_xy: Polygon | None = None,
) -> list[TerrainMesh]:
    """Clip DEM per cell. Whole-cell (interest_xy=None) requires full coverage; else fill gaps."""
    mean_z = 0.0
    meta = _terrain_meta(terrain)
    if terrain is not None and not terrain.is_empty:
        mean_z = float(np.mean(terrain.vertices[:, 2]))

    whole_cells = interest_xy is None
    out: list[TerrainMesh] = []
    empty_mesh = TerrainMesh(
        vertices=np.empty((0, 3), dtype=np.float64),
        indices=np.empty(0, dtype=np.uint32),
        **meta,
    )
    for tile in tiles:
        clip_poly = _tile_clip_poly(tile, interest_xy)
        if clip_poly.is_empty or clip_poly.area <= 0.0:
            if whole_cells:
                raise RuntimeError(
                    f"S2 cell {tile.token}: empty clip polygon for whole-cell ground"
                )
            out.append(empty_mesh)
            continue
        if terrain is None or terrain.is_empty:
            if whole_cells:
                raise RuntimeError(
                    f"S2 cell {tile.token}: no source terrain available for "
                    f"whole-cell ground (clip=false requires DEM over download_extent)"
                )
            out.append(_flat_terrain_for_poly(clip_poly, mean_z, **meta))
            continue

        verts, idx, _ = clip_mesh_to_polygon(
            terrain.vertices, terrain.indices, clip_poly,
        )
        if idx.size == 0:
            if whole_cells:
                raise RuntimeError(
                    f"S2 cell {tile.token}: source terrain does not intersect "
                    f"cell (clip=false requires DEM over the full S2 covering)"
                )
            out.append(_flat_terrain_for_poly(clip_poly, mean_z, **meta))
            continue

        candidate = TerrainMesh(vertices=verts, indices=idx, **meta)
        ratio = terrain_xy_coverage_ratio(candidate, clip_poly)
        if ratio >= 0.95:
            out.append(candidate)
            continue

        if whole_cells:
            raise RuntimeError(
                f"S2 cell {tile.token}: source terrain covers only {ratio:.1%} "
                f"of cell (need >= 95%). DEM was likely clipped to building "
                f"bounds before S2 split — use clip=false download_extent path "
                f"with terrain clip-to-buildings disabled."
            )
        out.append(_terrain_covering_poly(clip_poly, terrain, mean_z, **meta))
    return out


def split_vegetation_s2(
    vegetation: InstanceLayer | None,
    tiles: list[S2Tile],
    *,
    interest_xy: Polygon | None = None,
) -> list[InstanceLayer | None]:
    """Assign vegetation instances to S2 cells by point-in-polygon.

    Boundary-touching instances go to the tile with the lowest cell id
    (mirroring the building tie-break).
    """
    if (
        vegetation is None
        or vegetation.is_empty
        or vegetation.positions_local is None
    ):
        return [None for _ in tiles]

    from shapely import points as _points
    from shapely.strtree import STRtree

    from ..vegetation_bounds import _subset_instance_layer

    clip_polys = [_tile_clip_poly(tile, interest_xy) for tile in tiles]
    valid = np.array(
        [not p.is_empty and p.area > 0.0 for p in clip_polys], dtype=bool,
    )
    if not valid.any():
        return [None for _ in tiles]
    valid_idx = np.nonzero(valid)[0]
    tree = STRtree([clip_polys[i] for i in valid_idx])
    pts = _points(vegetation.positions_local[:, 0], vegetation.positions_local[:, 1])
    pairs = tree.query(pts, predicate="intersects")

    tile_for_point: dict[int, int] = {}
    for pt_i, geom_i in pairs.T:
        tile_i = int(valid_idx[geom_i])
        current = tile_for_point.get(int(pt_i))
        if current is None or tiles[tile_i].id_u64 < tiles[current].id_u64:
            tile_for_point[int(pt_i)] = tile_i

    masks: list[np.ndarray] = []
    for i in range(len(tiles)):
        sel = [pi for pi, ti in tile_for_point.items() if ti == i]
        mask = np.zeros(vegetation.count, dtype=bool)
        if sel:
            mask[np.asarray(sel, dtype=np.int64)] = True
        masks.append(mask)

    out: list[InstanceLayer | None] = []
    for mask in masks:
        out.append(_subset_instance_layer(vegetation, mask) if mask.any() else None)
    return out


def split_mobility_s2(
    mobility: MobilityMesh | None,
    tiles: list[S2Tile],
    *,
    interest_xy: Polygon | None = None,
) -> list[MobilityMesh | None]:
    """Clip *mobility* per S2 cell (intersected with *interest_xy* if given)."""
    if mobility is None or mobility.indices.size == 0:
        return [None for _ in tiles]
    out: list[MobilityMesh | None] = []
    for tile in tiles:
        clip_poly = _tile_clip_poly(tile, interest_xy)
        verts, idx, face = clip_mesh_to_polygon(
            mobility.vertices,
            mobility.indices,
            clip_poly,
            face_data=mobility.mobility_type,
        )
        if idx.size == 0:
            out.append(None)
            continue
        out.append(
            MobilityMesh(vertices=verts, indices=idx, mobility_type=face)
        )
    return out

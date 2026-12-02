# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export scene as tiled USDs with a georeferenced master stage."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdLux

from ..crs import exported_vertical_datum
from ..scene_data import (
    BuildingCollection,
    GroundPatchMesh,
    InstanceLayer,
    InteriorMesh,
    MobilityMesh,
    TerrainMesh,
)
from .aodt_usd_exporter import AodtUsdExporter

logger = logging.getLogger(__name__)

try:
    import pyproj
except ImportError:  # pragma: no cover - optional dependency in some envs
    pyproj = None


@dataclass
class _TileGeo:
    """Georef and bounds metadata for one exported tile USD."""
    path: Path
    anchor_m: tuple[float, float]
    bounds_m: tuple[float, float, float, float, float, float]
    meters_per_unit: float
    crs: str | None
    center_lat: float | None
    center_lon: float | None
    center_z: float
    vertical_datum: str | None
    has_visual: bool
    prim_name: str = ""


def _name_to_index(name: str, count: int) -> int:
    """Map a trailing ``_N`` name suffix to a tile index in ``[0, count)``."""
    if count <= 1:
        return 0
    try:
        num = int(name.rsplit("_", 1)[-1])
    except Exception:
        return 0
    return abs(num) % count


def _compute_grid(
    x_span: float, y_span: float,
    tile_size: float | None = None,
    num_tiles: int | None = None,
) -> tuple[int, int]:
    """Return ``(tiles_x, tiles_y)`` for a 2D grid.

    If *tile_size* is given, the grid is derived from scene extent.
    Otherwise *num_tiles* is factored into a near-square grid weighted
    by the scene aspect ratio.
    """
    if tile_size is not None and tile_size > 0:
        tx = max(1, math.ceil(x_span / tile_size))
        ty = max(1, math.ceil(y_span / tile_size))
        return tx, ty
    n = max(1, num_tiles or 1)
    if n == 1:
        return 1, 1
    aspect = x_span / y_span if y_span > 0 else 1.0
    ty = max(1, round(math.sqrt(n / aspect)))
    tx = max(1, round(n / ty))
    return tx, ty


def _xy_index(
    cx: float, cy: float,
    x_min: float, x_span: float,
    y_min: float, y_span: float,
    tiles_x: int, tiles_y: int,
) -> int:
    """Flat tile index for a point in the scene XY grid."""
    tx = (cx - x_min) / x_span if x_span > 0 else 0.0
    ty = (cy - y_min) / y_span if y_span > 0 else 0.0
    ix = min(max(int(tx * tiles_x), 0), tiles_x - 1)
    iy = min(max(int(ty * tiles_y), 0), tiles_y - 1)
    return iy * tiles_x + ix


def _assign_triangles_to_tiles(
    vertices: np.ndarray, indices: np.ndarray,
    tiles_x: int, tiles_y: int,
    x_min: float, x_span: float,
    y_min: float, y_span: float,
) -> np.ndarray:
    """Return a 1-D int32 array mapping each triangle to its flat tile index.

    ``tri_tiles[i]`` is the tile index for the *i*-th triangle
    (``indices[3*i : 3*i+3]``).
    """
    if vertices.size == 0 or indices.size == 0:
        return np.empty(0, dtype=np.int32)
    tri = indices.reshape(-1, 3)
    cx = (vertices[tri[:, 0], 0] + vertices[tri[:, 1], 0] + vertices[tri[:, 2], 0]) / 3.0
    cy = (vertices[tri[:, 0], 1] + vertices[tri[:, 1], 1] + vertices[tri[:, 2], 1]) / 3.0
    tx = np.clip(((cx - x_min) / x_span * tiles_x).astype(np.int32), 0, tiles_x - 1)
    ty = np.clip(((cy - y_min) / y_span * tiles_y).astype(np.int32), 0, tiles_y - 1)
    return (ty * tiles_x + tx).astype(np.int32)


def _pack_tile_mesh(
    vertices: np.ndarray, indices: np.ndarray, tri_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the subset of triangles selected by *tri_mask*.

    Returns ``(new_vertices, new_indices)`` with compact vertex numbering.
    """
    tri = indices.reshape(-1, 3)
    selected = tri[tri_mask]
    if selected.size == 0:
        return np.empty((0, 3), dtype=vertices.dtype), np.empty(0, dtype=np.uint32)
    used_ids = np.unique(selected)
    remap = np.empty(int(used_ids.max()) + 1, dtype=np.uint32)
    remap[used_ids] = np.arange(len(used_ids), dtype=np.uint32)
    new_vertices = vertices[used_ids]
    new_indices = remap[selected.ravel()]
    return new_vertices, new_indices


def _cut_at(p: tuple, q: tuple, axis: int, bound: float) -> tuple:
    """Return the point of segment *pq* where coordinate *axis* equals *bound*.

    The point is interpolated along the segment (z included), so it lies on
    every plane holding the segment. The ends are taken in a fixed order, so
    an edge shared by two triangles is cut at the same point in both.
    """
    if q < p:
        p, q = q, p
    if p[axis] == bound:
        return p
    if q[axis] == bound:
        return q
    t = (bound - p[axis]) / (q[axis] - p[axis])
    cut = [p[k] + t * (q[k] - p[k]) for k in range(3)]
    cut[axis] = bound
    return tuple(cut)


def _clip_to_half_plane(poly: list, axis: int, bound: float, keep_above: bool) -> list:
    """Clip a convex polygon of xyz tuples to one side of ``coord[axis] = bound``.

    One Sutherland-Hodgman step: the kept side is closed (points on the line
    are kept) and the vertex order, hence the winding, is preserved.
    """
    out = []
    prev = poly[-1]
    prev_in = prev[axis] >= bound if keep_above else prev[axis] <= bound
    for cur in poly:
        cur_in = cur[axis] >= bound if keep_above else cur[axis] <= bound
        if cur_in != prev_in:
            out.append(_cut_at(prev, cur, axis, bound))
        if cur_in:
            out.append(cur)
        prev, prev_in = cur, cur_in
    return out


def _clip_terrain_to_rect(
    vertices: np.ndarray, indices: np.ndarray,
    x0: float, x1: float, y0: float, y1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip a terrain triangle mesh to the xy rectangle ``[x0, x1] x [y0, y1]``.

    Each triangle is clipped in xy; a point made by a cut is interpolated
    along a triangle edge or a cut through the triangle, so the piece stays
    on its triangle's plane. A clipped polygon is convex and keeps the
    triangle's winding; it is fanned into triangles and slivers are dropped.
    Vertices are shared by exact coordinates, so a triangle inside the
    rectangle comes out as it went in. Works on any triangle mesh.

    Returns ``(vertices (N, 3) float64, indices (3M,) uint32)``, both empty
    when no triangle overlaps the rectangle.
    """
    tri = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    corners = np.asarray(vertices, dtype=np.float64)[tri]
    lo = corners[:, :, :2].min(axis=1)
    hi = corners[:, :, :2].max(axis=1)
    near = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)
    sides = ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False))
    ids: dict[tuple, int] = {}
    out_idx: list[int] = []
    for t in np.nonzero(near)[0]:
        poly = [tuple(float(c) for c in v) for v in corners[t]]
        for axis, bound, keep_above in sides:
            poly = _clip_to_half_plane(poly, axis, bound, keep_above)
            if len(poly) < 3:
                break
        ring = [p for k, p in enumerate(poly) if p != poly[k - 1]]
        for k in range(1, len(ring) - 1):
            a, b, c = ring[0], ring[k], ring[k + 1]
            e1 = (b[0] - a[0], b[1] - a[1])
            e2 = (c[0] - a[0], c[1] - a[1])
            cross = e1[0] * e2[1] - e1[1] * e2[0]
            if abs(cross) <= 1e-12 * max(e1[0] ** 2 + e1[1] ** 2, e2[0] ** 2 + e2[1] ** 2):
                continue
            for p in (a, b, c):
                out_idx.append(ids.setdefault(p, len(ids)))
    if not out_idx:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.uint32)
    return (
        np.array(list(ids), dtype=np.float64).reshape(-1, 3),
        np.asarray(out_idx, dtype=np.uint32),
    )


def _split_terrain(
    terrain: TerrainMesh | None,
    tiles_x: int, tiles_y: int,
    x_min: float, x_span: float,
    y_min: float, y_span: float,
) -> list[TerrainMesh | None]:
    """Split terrain into per-tile meshes.

    A 4-vertex ground (two triangles, e.g. the synthetic plane, which the
    vertical datum conversion may tilt) is clipped to each tile rectangle,
    each piece on its triangle's plane: the tiles carry the surface the
    buildings were grounded on. Any other terrain is assigned to tiles by
    triangle centroid.
    """
    total = tiles_x * tiles_y
    if terrain is None or terrain.is_empty:
        return [None for _ in range(total)]
    if terrain.vertices.shape[0] == 4 and terrain.indices.shape[0] == 6:
        out_rects: list[TerrainMesh | None] = []
        for iy in range(tiles_y):
            for ix in range(tiles_x):
                x0 = x_min + (ix / tiles_x) * x_span
                x1 = x_min + ((ix + 1) / tiles_x) * x_span
                y0 = y_min + (iy / tiles_y) * y_span
                y1 = y_min + ((iy + 1) / tiles_y) * y_span
                verts, idx = _clip_terrain_to_rect(
                    terrain.vertices, terrain.indices, x0, x1, y0, y1,
                )
                out_rects.append(
                    TerrainMesh(vertices=verts, indices=idx) if idx.size else None
                )
        return out_rects
    tri_tiles = _assign_triangles_to_tiles(
        terrain.vertices, terrain.indices,
        tiles_x, tiles_y, x_min, x_span, y_min, y_span,
    )
    out: list[TerrainMesh | None] = []
    for tile_idx in range(total):
        mask = tri_tiles == tile_idx
        verts, idx = _pack_tile_mesh(terrain.vertices, terrain.indices, mask)
        if idx.size == 0:
            out.append(None)
            continue
        out.append(TerrainMesh(vertices=verts, indices=idx))
    return out


def _split_mobility(
    mobility: MobilityMesh | None,
    tiles_x: int, tiles_y: int,
    x_min: float, x_span: float,
    y_min: float, y_span: float,
) -> list[MobilityMesh | None]:
    """Split mobility into per-tile meshes by triangle centroid, preserving mobility types."""
    total = tiles_x * tiles_y
    if mobility is None or mobility.indices.size == 0:
        return [None for _ in range(total)]
    tri_tiles = _assign_triangles_to_tiles(
        mobility.vertices, mobility.indices,
        tiles_x, tiles_y, x_min, x_span, y_min, y_span,
    )
    out: list[MobilityMesh | None] = []
    for tile_idx in range(total):
        mask = tri_tiles == tile_idx
        if not np.any(mask):
            out.append(None)
            continue
        verts, idx = _pack_tile_mesh(mobility.vertices, mobility.indices, mask)
        if idx.size == 0:
            out.append(None)
            continue
        mob_types = mobility.mobility_type[np.nonzero(mask)[0]]
        out.append(MobilityMesh(vertices=verts, indices=idx, mobility_type=mob_types))
    return out


def _scene_xy_extent(scene) -> tuple[float, float, float, float]:
    """Return ``(x_min, x_span, y_min, y_span)`` for the scene."""
    x_min = float("inf")
    x_max = float("-inf")
    y_min = float("inf")
    y_max = float("-inf")
    found = False
    if scene.terrain is not None and not scene.terrain.is_empty:
        v = scene.terrain.vertices
        x_min = min(x_min, float(v[:, 0].min()))
        x_max = max(x_max, float(v[:, 0].max()))
        y_min = min(y_min, float(v[:, 1].min()))
        y_max = max(y_max, float(v[:, 1].max()))
        found = True
    if scene.buildings is not None:
        for b in scene.buildings:
            if b.vertices.size:
                x_min = min(x_min, float(b.vertices[:, 0].min()))
                x_max = max(x_max, float(b.vertices[:, 0].max()))
                y_min = min(y_min, float(b.vertices[:, 1].min()))
                y_max = max(y_max, float(b.vertices[:, 1].max()))
                found = True
    veg = scene.vegetation
    if veg is not None and veg.positions_local is not None and len(veg.positions_local):
        vp = veg.positions_local
        x_min = min(x_min, float(vp[:, 0].min()))
        x_max = max(x_max, float(vp[:, 0].max()))
        y_min = min(y_min, float(vp[:, 1].min()))
        y_max = max(y_max, float(vp[:, 1].max()))
        found = True
    if not found:
        return 0.0, 1.0, 0.0, 1.0
    x_span = max(x_max - x_min, 1.0)
    y_span = max(y_max - y_min, 1.0)
    return x_min, x_span, y_min, y_span


def _tile_buildings(
    scene,
    tiles_x: int, tiles_y: int,
    x_min: float, x_span: float,
    y_min: float, y_span: float,
) -> tuple[list[BuildingCollection], dict[str, int]]:
    """Assign buildings to XY tiles by centroid; return collections and a name-to-tile map."""
    total = tiles_x * tiles_y
    out = [BuildingCollection() for _ in range(total)]
    name_to_tile: dict[str, int] = {}
    if scene.buildings is None:
        return out, name_to_tile
    for b in scene.buildings:
        if b.vertices.size == 0:
            continue
        cx = float(np.mean(b.vertices[:, 0]))
        cy = float(np.mean(b.vertices[:, 1]))
        idx = _xy_index(cx, cy, x_min, x_span, y_min, y_span, tiles_x, tiles_y)
        out[idx].add(b)
        name_to_tile[b.name] = idx
    return out, name_to_tile


def _tile_interiors(
    scene, count: int, building_tile_map: dict[str, int],
) -> list[dict[str, InteriorMesh] | None]:
    """Assign interiors to the same tile as their building, else by name suffix."""
    if not scene.interiors:
        return [None for _ in range(count)]
    out: list[dict[str, InteriorMesh] | None] = [dict() for _ in range(count)]
    for name, mesh in scene.interiors.items():
        idx = building_tile_map.get(name)
        if idx is None:
            idx = _name_to_index(name, count)
        out[idx][name] = mesh
    return [x if x else None for x in out]


def _tile_ground_patches(
    scene, count: int, building_tile_map: dict[str, int],
) -> list[dict[str, GroundPatchMesh] | None]:
    """Put each ground patch, whole, in its building's tile (as the interiors).

    A patch whose building is in no tile is not written: it belongs to no
    exported building.
    """
    patches = getattr(scene, "ground_patches", None)
    if not patches:
        return [None for _ in range(count)]
    out: list[dict[str, GroundPatchMesh]] = [dict() for _ in range(count)]
    dropped = 0
    for name, patch in patches.items():
        idx = building_tile_map.get(name)
        if idx is None:
            dropped += 1
            continue
        out[idx][name] = patch
    if dropped:
        logger.info("Tiling: %d ground patches without a tiled building not written", dropped)
    return [x if x else None for x in out]


def _split_vegetation(
    vegetation: InstanceLayer | None,
    tiles_x: int, tiles_y: int,
    x_min: float, x_span: float,
    y_min: float, y_span: float,
) -> list[InstanceLayer | None]:
    """Assign vegetation instances to XY tiles by ``positions_local`` XY."""
    total = tiles_x * tiles_y
    if (
        vegetation is None
        or vegetation.is_empty
        or vegetation.positions_local is None
    ):
        return [None for _ in range(total)]

    from ..vegetation_bounds import _subset_instance_layer

    pos = vegetation.positions_local
    tile_idx = np.array([
        _xy_index(px, py, x_min, x_span, y_min, y_span, tiles_x, tiles_y)
        for px, py in pos[:, :2]
    ], dtype=np.int32)
    out: list[InstanceLayer | None] = []
    for i in range(total):
        mask = tile_idx == i
        out.append(_subset_instance_layer(vegetation, mask) if mask.any() else None)
    return out


def _scene_local_bounds_m(tile_scene) -> tuple[float, float, float, float, float, float]:
    """Min/max of the tile's local vertex coordinates (metres), incl. the anchor."""
    arrays: list[np.ndarray] = []
    if tile_scene.terrain is not None and not tile_scene.terrain.is_empty:
        arrays.append(tile_scene.terrain.vertices)
    if tile_scene.buildings is not None:
        arrays.extend(
            b.vertices for b in tile_scene.buildings if b.vertices.size
        )
    if tile_scene.interiors:
        arrays.extend(
            m.vertices for m in tile_scene.interiors.values()
            if m.vertices.size
        )
    if getattr(tile_scene, "ground_patches", None):
        arrays.extend(
            p.vertices for p in tile_scene.ground_patches.values()
            if p.vertices.size
        )
    if tile_scene.mobility is not None and tile_scene.mobility.vertices.size:
        arrays.append(tile_scene.mobility.vertices)
    if (
        tile_scene.vegetation is not None
        and tile_scene.vegetation.positions_local is not None
        and tile_scene.vegetation.positions_local.size
    ):
        arrays.append(tile_scene.vegetation.positions_local)
    arrays.append(np.zeros((1, 3), dtype=np.float64))
    all_v = np.vstack(arrays)
    lo = all_v.min(axis=0)
    hi = all_v.max(axis=0)
    return (
        float(lo[0]), float(lo[1]), float(lo[2]),
        float(hi[0]), float(hi[1]), float(hi[2]),
    )


def _tile_has_visual(tile_scene) -> bool:
    """Mirror ``_write_textures``: True when any tile building has textures."""
    if tile_scene.buildings is None:
        return False
    return any(b.textures for b in tile_scene.buildings)


def _tile_geo_from_scene(
    tile_scene,
    tile_path: Path,
    mpu: float,
    prim_name: str,
) -> _TileGeo:
    """Compute a tile's georef/bounds metadata in memory (no re-open)."""
    frame = tile_scene.frame
    if frame is None:
        raise RuntimeError(f"Tile scene has no frame: {tile_path}")
    frame._check_resolved()
    bounds = _scene_local_bounds_m(tile_scene)
    return _TileGeo(
        path=tile_path,
        anchor_m=(float(frame.anchor_x), float(frame.anchor_y)),
        bounds_m=bounds,
        meters_per_unit=mpu,
        crs=frame.scene_crs,
        center_lat=frame.anchor_lat,
        center_lon=frame.anchor_lon,
        center_z=0.0,
        vertical_datum=frame.vertical_datum,
        has_visual=_tile_has_visual(tile_scene),
        prim_name=prim_name,
    )


def _finalize_tile_usd(tile_path: Path, s2: tuple[int, int] | None = None) -> None:
    """Set ``/World`` default prim and stamp optional S2 attrs in one open/save."""
    stage = Usd.Stage.Open(str(tile_path))
    if not stage:
        raise RuntimeError(f"Could not open tile USD: {tile_path}")
    world = stage.GetPrimAtPath("/World")
    if world and world.IsValid():
        stage.SetDefaultPrim(world)
    if s2 is not None:
        for prim_path in ("/World", "/World/ground_plane"):
            prim = stage.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid():
                continue
            prim.CreateAttribute("asim:s2CellId", Sdf.ValueTypeNames.UInt64).Set(int(s2[0]))
            prim.CreateAttribute("asim:s2Level", Sdf.ValueTypeNames.Int).Set(int(s2[1]))
    stage.GetRootLayer().Save()


def _write_world_georef(
    world_prim,
    crs: str | None,
    lat: float,
    lon: float,
    center_z: float = 0.0,
    vertical_datum: str | None = None,
) -> None:
    """Write asim CRS, center lat/lon/z, and vertical datum onto a world prim."""
    if crs is not None:
        world_prim.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set(str(crs))
    world_prim.CreateAttribute("asim:center_lat", Sdf.ValueTypeNames.Double).Set(float(lat))
    world_prim.CreateAttribute("asim:center_lon", Sdf.ValueTypeNames.Double).Set(float(lon))
    world_prim.CreateAttribute("asim:center_z", Sdf.ValueTypeNames.Double).Set(float(center_z))
    world_prim.CreateAttribute("asim:vertical_datum", Sdf.ValueTypeNames.String).Set(
        exported_vertical_datum(vertical_datum)
    )


def _create_master(
    master_path: Path,
    tiles: list[_TileGeo],
    *,
    input_hash: str | None = None,
    input_hash_recipe: str | None = None,
    anchor: tuple[float, float, float, float] | None = None,
) -> None:
    """Write a master USD that references all tiles at a shared georef origin.

    *anchor* is the scene anchor ``(x, y, lat, lon)`` (x, y in the scene
    CRS, metres): the master origin and its ``asim:center_lat/lon``, the
    same centre the metadata sidecar carries; each tile is translated by
    its own anchor minus this one. Without it the origin is the midpoint
    of the union of the tile bounds.
    """
    if not tiles:
        raise RuntimeError("No tile USDs produced for tiled-usd export")
    mpu = tiles[0].meters_per_unit
    global_min = [float("inf"), float("inf"), float("inf")]
    global_max = [float("-inf"), float("-inf"), float("-inf")]
    for t in tiles:
        ax, ay = t.anchor_m
        min_x, min_y, min_z, max_x, max_y, max_z = t.bounds_m
        min_x += ax
        max_x += ax
        min_y += ay
        max_y += ay
        global_min[0] = min(global_min[0], min_x)
        global_min[1] = min(global_min[1], min_y)
        global_min[2] = min(global_min[2], min_z)
        global_max[0] = max(global_max[0], max_x)
        global_max[1] = max(global_max[1], max_y)
        global_max[2] = max(global_max[2], max_z)
    crs = tiles[0].crs
    if anchor is not None and all(v is not None for v in anchor):
        gx, gy, center_lat, center_lon = (float(v) for v in anchor)
    else:
        gx = 0.5 * (global_min[0] + global_max[0])
        gy = 0.5 * (global_min[1] + global_max[1])
        if pyproj is None:
            raise RuntimeError(
                "pyproj is required for tiled-usd exporter georeferencing"
            )
        out_crs = (pyproj.CRS.from_user_input(crs) if crs
                   else pyproj.CRS.from_epsg(4326))
        to_geo = pyproj.Transformer.from_crs(
            out_crs, pyproj.CRS.from_epsg(4326), always_xy=True,
        )
        center_lon, center_lat = to_geo.transform(gx, gy)

    stage = Usd.Stage.CreateNew(str(master_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, mpu)
    world = UsdGeom.Xform.Define(stage, "/World")
    _visual = UsdGeom.Xform.Define(stage, "/visual")
    _write_world_georef(
        world.GetPrim(), crs, center_lat, center_lon,
        center_z=tiles[0].center_z,
        vertical_datum=tiles[0].vertical_datum,
    )
    meter_to_stage = 1.0 / mpu
    seen_names: set[str] = set()
    for t in tiles:
        tile_name = t.prim_name or t.path.stem
        if tile_name in seen_names:
            raise RuntimeError(f"Duplicate tile name generated: {tile_name}")
        seen_names.add(tile_name)
        prim = stage.OverridePrim(f"/World/{tile_name}")
        rel_ref = os.path.relpath(t.path, start=master_path.parent).replace("\\", "/")
        prim.GetReferences().AddReference(rel_ref, Sdf.Path("/World"))
        vprim = None
        if t.has_visual:
            vprim = stage.OverridePrim(f"/visual/{tile_name}")
            vprim.GetReferences().AddReference(rel_ref, Sdf.Path("/visual"))
        cx, cy = t.anchor_m
        translate_val = (
            (cx - gx) * meter_to_stage,
            (cy - gy) * meter_to_stage,
            0.0,
        )
        # Same tile placement for /World and /visual (visual refs have no
        # inherited translate from the tile /World xform).
        for p in (prim, vprim):
            if p is None:
                continue
            xform = UsdGeom.Xformable(p)
            for op in xform.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    op.Set(translate_val)
                    break
            else:
                xform.AddTranslateOp().Set(translate_val)

    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(1000.0)
    dome.CreateTextureFormatAttr("latlong")

    if input_hash is not None or input_hash_recipe is not None:
        try:
            import datetime as _dt
            from ..usd_metadata_writer import UsdMetadataWriter
            metadata: dict = {
                "gis:dateOfCreation": _dt.datetime.now().isoformat(),
                "gis:mapCRS": str(crs) if crs is not None else "Unknown",
            }
            if input_hash is not None:
                metadata["gis:inputHash"] = input_hash
            if input_hash_recipe is not None:
                metadata["gis:inputHashRecipe"] = input_hash_recipe
            try:
                import json as _json
                from ..code_version import collect_code_versions
                metadata["gis:codeVersion"] = _json.dumps(
                    collect_code_versions(), sort_keys=True, separators=(",", ":")
                )
            except Exception as exc:
                logger.warning(
                    "Could not collect code versions for tiled-usd master: %s", exc
                )
            UsdMetadataWriter().write_to_stage_root_layer(stage, metadata)
        except Exception as exc:
            logger.warning(
                "Could not write input hash to tiled-usd master: %s", exc
            )

    stage.SetDefaultPrim(world.GetPrim())
    stage.GetRootLayer().Save()


def _tile_scene(scene, terrain, buildings, interiors, mobility, vegetation=None, ground_patches=None):
    """Lightweight scene namespace holding one tile's geometry and the parent frame."""
    return SimpleNamespace(
        terrain=terrain,
        buildings=buildings,
        interiors=interiors,
        mobility=mobility,
        vegetation=vegetation,
        ground_patches=ground_patches,
        frame=scene.frame,
    )


def _export_tile_usd(
    exporter: AodtUsdExporter,
    tile_scene,
    tile_path: Path,
    *,
    units,
    pipeline_params,
    mpu: float,
    prim_name: str,
    s2: tuple[int, int] | None = None,
) -> _TileGeo:
    """Export one tile USD, set default prim, optional S2 attrs, and return geo."""
    exporter.export(
        tile_scene,
        str(tile_path),
        units=units,
        pipeline_params=pipeline_params,
        georef_prim_path="/World/ground_plane",
        write_metadata_file=False,
    )
    _finalize_tile_usd(tile_path, s2=s2)
    return _tile_geo_from_scene(tile_scene, tile_path, mpu, prim_name)


def _export_s2_tiles(
    scene,
    exporter: AodtUsdExporter,
    tile_dir: Path,
    *,
    units,
    pipeline_params,
    mpu: float,
    x_min: float,
    x_span: float,
    y_min: float,
    y_span: float,
    s2_level: int,
    s2_clip: bool,
    interest,
    cell_id_u64s,
) -> tuple[list[_TileGeo], str]:
    """Cover the scene with S2 cells, split geometry, and export per-cell USDs."""
    from .s2_tiling import (
        assert_s2_ground_coverage,
        cell_ids_from_u64,
        covering_tiles,
        covering_tiles_wgs84,
        interest_polygon_xy,
        split_mobility_s2,
        split_terrain_s2,
        split_vegetation_s2,
        tile_buildings_s2,
        tiles_from_cell_ids,
    )

    if cell_id_u64s:
        s2_tiles = tiles_from_cell_ids(
            scene.frame, cell_ids_from_u64(list(cell_id_u64s), s2_level), s2_level,
        )
    elif interest is not None:
        s2_tiles = covering_tiles_wgs84(scene.frame, *interest, s2_level)
    else:
        s2_tiles = covering_tiles(
            scene.frame, x_min, x_span, y_min, y_span, s2_level,
        )

    interest_xy = (
        interest_polygon_xy(scene.frame, *interest)
        if s2_clip and interest is not None else None
    )
    tile_buildings, building_tile_map = tile_buildings_s2(scene, s2_tiles)
    # clip=false needs the pre-building-clip DEM (normalize always snapshots it
    # as terrain_unclipped). Other exports keep using clipped scene.terrain.
    terrain_src = scene.terrain
    if not s2_clip:
        unclipped = getattr(scene, "terrain_unclipped", None)
        if unclipped is not None and not unclipped.is_empty:
            terrain_src = unclipped
            logger.info("S2 clip=false: tiling from terrain_unclipped")
    tile_terrain = split_terrain_s2(
        terrain_src, s2_tiles, interest_xy=interest_xy,
    )
    assert_s2_ground_coverage(s2_tiles, tile_terrain, interest_xy=interest_xy)
    tile_mobility = split_mobility_s2(
        scene.mobility, s2_tiles, interest_xy=interest_xy,
    )
    tile_vegetation = split_vegetation_s2(
        scene.vegetation, s2_tiles, interest_xy=interest_xy,
    )
    tile_interiors = _tile_interiors(scene, len(s2_tiles), building_tile_map)
    tile_patches = _tile_ground_patches(scene, len(s2_tiles), building_tile_map)

    written: list[_TileGeo] = []
    for i, s2_tile in enumerate(s2_tiles):
        tile_name = f"tile_s2_{s2_tile.token}"
        written.append(_export_tile_usd(
            exporter,
            _tile_scene(
                scene,
                tile_terrain[i],
                tile_buildings[i],
                tile_interiors[i],
                tile_mobility[i],
                tile_vegetation[i],
                tile_patches[i],
            ),
            tile_dir / f"{tile_name}.usd",
            units=units,
            pipeline_params=pipeline_params,
            mpu=mpu,
            prim_name=tile_name,
            s2=(s2_tile.id_u64, s2_level),
        ))
    return written, f"s2 level={s2_level} clip={s2_clip}"


class TiledUsdExporter:
    """Write tiled USDs plus a georeferenced master stage."""

    def export(self, scene, path: str, **kwargs) -> None:
        """Write tiled USDs and a master stage at *path*."""
        units = kwargs.get("units", "m")
        mode = kwargs.get("mode")
        if mode is None:
            raise ValueError(
                "tiled-usd export requires mode "
                "('tile_size', 'num_tiles', or 's2')"
            )
        mode = str(mode).strip().lower()
        if mode not in ("tile_size", "num_tiles", "s2"):
            raise ValueError(
                f"Unknown tiled-usd mode {mode!r}; "
                "expected 'tile_size', 'num_tiles', or 's2'"
            )

        master_path = Path(path)
        if master_path.suffix.lower() != ".usd":
            master_path = master_path.with_suffix(".usd")
        master_path.parent.mkdir(parents=True, exist_ok=True)
        tile_dir = master_path.parent / f"{master_path.stem}_tiles"
        tile_dir.mkdir(parents=True, exist_ok=True)

        x_min, x_span, y_min, y_span = _scene_xy_extent(scene)
        mpu = 0.01 if units == "cm" else 1.0
        exporter = AodtUsdExporter()
        pipeline_params = kwargs.get("pipeline_params")

        if mode == "s2":
            s2_level = kwargs.get("s2_level")
            if s2_level is None:
                raise ValueError("tiledusd_mode=s2 requires s2_level")
            if scene.frame is None:
                raise RuntimeError(
                    "S2 tiled-usd requires a resolved SceneFrame (normalize first)"
                )
            written_tiles, grid_desc = _export_s2_tiles(
                scene, exporter, tile_dir,
                units=units,
                pipeline_params=pipeline_params,
                mpu=mpu,
                x_min=x_min, x_span=x_span, y_min=y_min, y_span=y_span,
                s2_level=int(s2_level),
                s2_clip=bool(kwargs.get("s2_clip", True)),
                interest=kwargs.get("s2_interest_wgs84"),
                cell_id_u64s=kwargs.get("s2_cell_ids"),
            )
            total = len(written_tiles)
        else:
            tile_size: float | None = kwargs.get("tile_size")
            num_tiles: int | None = kwargs.get("num_tiles")
            if mode == "tile_size":
                if tile_size is None or float(tile_size) <= 0:
                    raise ValueError("tiledusd_mode=tile_size requires a positive tile_size")
                tiles_x, tiles_y = _compute_grid(
                    x_span, y_span, tile_size=float(tile_size), num_tiles=None,
                )
            else:
                if num_tiles is None or int(num_tiles) < 1:
                    raise ValueError("tiledusd_mode=num_tiles requires num_tiles >= 1")
                tiles_x, tiles_y = _compute_grid(
                    x_span, y_span, tile_size=None, num_tiles=int(num_tiles),
                )
            total = tiles_x * tiles_y
            logger.info(
                "Tiled USD grid: %dx%d (%d tiles), scene extent %.0fx%.0f m",
                tiles_x, tiles_y, total, x_span, y_span,
            )

            tile_buildings, building_tile_map = _tile_buildings(
                scene, tiles_x, tiles_y, x_min, x_span, y_min, y_span,
            )
            tile_terrain = _split_terrain(
                scene.terrain, tiles_x, tiles_y, x_min, x_span, y_min, y_span,
            )
            tile_mobility = _split_mobility(
                scene.mobility, tiles_x, tiles_y, x_min, x_span, y_min, y_span,
            )
            tile_vegetation = _split_vegetation(
                scene.vegetation, tiles_x, tiles_y, x_min, x_span, y_min, y_span,
            )
            tile_interiors = _tile_interiors(scene, total, building_tile_map)
            tile_patches = _tile_ground_patches(scene, total, building_tile_map)

            written_tiles = []
            for flat_idx in range(total):
                ix = flat_idx % tiles_x
                iy = flat_idx // tiles_x
                tile_name = f"tile_{ix}_{iy}"
                written_tiles.append(_export_tile_usd(
                    exporter,
                    _tile_scene(
                        scene,
                        tile_terrain[flat_idx],
                        tile_buildings[flat_idx],
                        tile_interiors[flat_idx],
                        tile_mobility[flat_idx],
                        tile_vegetation[flat_idx],
                        tile_patches[flat_idx],
                    ),
                    tile_dir / f"{tile_name}.usd",
                    units=units,
                    pipeline_params=pipeline_params,
                    mpu=mpu,
                    prim_name=tile_name,
                ))
            grid_desc = f"{tiles_x}x{tiles_y}"

        input_hash = kwargs.get("input_hash")
        input_hash_recipe = kwargs.get("input_hash_recipe")
        input_manifest = kwargs.get("input_manifest")
        # One centre per export: the master georef is the scene anchor,
        # the same one _write_metadata_file() writes to the sidecar.
        frame = scene.frame
        _create_master(
            master_path, written_tiles,
            input_hash=input_hash,
            input_hash_recipe=input_hash_recipe,
            anchor=(
                None if frame is None else
                (frame.anchor_x, frame.anchor_y,
                 frame.anchor_lat, frame.anchor_lon)
            ),
        )

        from .aodt_usd_exporter import _write_metadata_file
        _write_metadata_file(
            scene, str(master_path),
            input_hash=input_hash,
            input_hash_recipe=input_hash_recipe,
        )

        if input_manifest is not None:
            try:
                from ..input_hash import write_manifest_sidecar
                out = write_manifest_sidecar(master_path, input_manifest)
                logger.info("Wrote input manifest for tiled USD master: %s", out)
            except OSError as exc:
                logger.warning(
                    "Could not write input manifest for tiled USD master: %s", exc
                )

        logger.info(
            "Exported tiled USD master: %s (%d tiles [%s] in %s)",
            master_path, total, grid_desc, tile_dir,
        )

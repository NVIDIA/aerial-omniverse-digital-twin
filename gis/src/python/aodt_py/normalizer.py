# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scene normalization: CRS reprojection, anchoring, terrain clipping, synthetic ground."""

from __future__ import annotations

import copy
import dataclasses
import logging
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pyproj

from .scene_data import LayerFrame, SceneBounds, TerrainMesh

if TYPE_CHECKING:
    from .scene_builder import SceneBuilder

logger = logging.getLogger(__name__)


def normalize_scene(
    scene: "SceneBuilder",
    skip_clip: bool = False,
    terrain_clip_margin: float | None = None,
    qm_terrain_padding: float = 0.0,
) -> None:
    """Normalize all layers into the anchor-local scene frame.

    Steps:
        1. Validate the scene CRS (must be projected when set)
        2. Reproject SOURCE layers into scene CRS (frame=SCENE)
        3. Resolve the anchor (explicit, building centroid, suggested, or midpoints)
        4. Localize SCENE layers around the anchor (frame=LOCAL)
        5. Compute scene bounds
        6. Snapshot/clip terrain, ensure a ground plane, coverage check
        7. Convert per-layer vertical datums to WGS-84 ellipsoidal heights
    """
    if scene.frame is not None and scene.frame.scene_crs:
        scene.frame.require_projected()
        anchor_preset = scene.frame.anchor_explicit or (
            scene.frame.anchor_lat is not None
            and scene.frame.anchor_lon is not None
        )
        if not anchor_preset:
            for name, layer in _layers(scene):
                if _is_unplaced_local(layer):
                    raise ValueError(
                        f"Scene has CRS {scene.frame.scene_crs} but layer "
                        f"'{name}' is anchor-local and no anchor is set, so "
                        "its coordinates cannot be placed: give the layer a "
                        "CRS (epsg_in, terrain_epsg) or set the anchor "
                        "(lat/lon)"
                    )
    else:
        for name, layer in _layers(scene):
            if layer is not None and getattr(layer, "frame", LayerFrame.LOCAL) != LayerFrame.LOCAL:
                raise ValueError(
                    f"Scene has no CRS but layer '{name}' is not anchor-local"
                )

    _reproject_to_scene(scene)
    _resolve_anchor(scene)
    _localize(scene)
    _compute_bounds(scene)

    if scene.terrain is not None and not scene.terrain.is_empty:
        scene.terrain_unclipped = copy.deepcopy(scene.terrain)

    if not skip_clip:
        clip_margin = 100.0 if terrain_clip_margin is None else float(terrain_clip_margin)
        _clip_terrain(scene, margin=clip_margin)
    else:
        logger.info("Terrain clipping skipped (--no-clip)")
    _ensure_terrain(scene)

    if scene.terrain_unclipped is None and qm_terrain_padding > 0 and scene.bounds is not None:
        _generate_padded_terrain_unclipped(scene, qm_terrain_padding)

    _check_terrain_coverage(scene)
    _convert_to_ellipsoidal(scene)
    logger.info("Normalization complete")


def _is_unplaced_local(layer) -> bool:
    """True for a non-empty, non-synthetic layer whose frame is LOCAL.

    In a georeferenced scene such a layer is only meaningful relative to an
    anchor set before normalization (explicit or suggested by an importer);
    an anchor derived from the other layers would guess its origin.
    """
    if layer is None or getattr(layer, "frame", None) != LayerFrame.LOCAL:
        return False
    if getattr(layer, "synthetic", False):
        return False
    if hasattr(layer, "positions_local"):
        pos = layer.positions_local
        return pos is not None and pos.size > 0
    if hasattr(layer, "is_empty"):
        return not layer.is_empty
    try:
        return len(layer) > 0
    except TypeError:
        return True


def _layers(scene: "SceneBuilder"):
    """Yield ``(name, layer)`` for buildings, terrain, and vegetation."""
    yield "buildings", scene.buildings
    yield "terrain", scene.terrain
    yield "vegetation", scene.vegetation


def _reproject_to_scene(scene: "SceneBuilder") -> None:
    """Transform every SOURCE layer into ``frame.scene_crs`` (frame=SCENE)."""
    scene_crs = scene.frame.scene_crs if scene.frame else None

    from .crs import get_transformer, horizontal_crs

    def _transform(vertices: np.ndarray, source_crs: str) -> None:
        tx = get_transformer(horizontal_crs(source_crs), horizontal_crs(scene_crs))
        vertices[:, 0], vertices[:, 1] = tx.transform(
            vertices[:, 0], vertices[:, 1],
        )

    if scene.buildings is not None and len(scene.buildings) > 0 \
            and scene.buildings.frame == LayerFrame.SOURCE:
        if scene.buildings.source_crs is None:
            raise ValueError("Layer 'buildings' is frame=SOURCE but has no source_crs")
        for b in scene.buildings:
            _transform(b.vertices, scene.buildings.source_crs)
        scene.buildings.frame = LayerFrame.SCENE
        logger.info(
            "Reprojected %d buildings %s -> %s",
            len(scene.buildings), scene.buildings.source_crs, scene_crs,
        )

    if scene.terrain is not None and not scene.terrain.is_empty \
            and scene.terrain.frame == LayerFrame.SOURCE:
        if scene.terrain.source_crs is None:
            raise ValueError("Layer 'terrain' is frame=SOURCE but has no source_crs")
        _transform(scene.terrain.vertices, scene.terrain.source_crs)
        scene.terrain.frame = LayerFrame.SCENE
        logger.info(
            "Reprojected terrain %s -> %s", scene.terrain.source_crs, scene_crs,
        )

    if scene.vegetation is not None and not scene.vegetation.is_empty \
            and scene.vegetation.frame == LayerFrame.SOURCE:
        # positions_geo is always WGS-84 (lon, lat).
        tx = get_transformer("EPSG:4326", horizontal_crs(scene_crs))
        x, y = tx.transform(
            scene.vegetation.positions_geo[:, 0],
            scene.vegetation.positions_geo[:, 1],
        )
        scene.vegetation.positions_local = np.column_stack(
            [x, y, np.zeros(len(x), dtype=np.float64)]
        )
        scene.vegetation.frame = LayerFrame.SCENE
        logger.info(
            "Reprojected %d vegetation points to %s", len(x), scene_crs,
        )


def _resolve_anchor(scene: "SceneBuilder") -> None:
    """Resolve ``anchor_x``/``anchor_y`` (and lat/lon) on the scene frame."""
    frame = scene.frame
    if frame is None:
        return

    from .crs import get_transformer, horizontal_crs

    def _forward(lat: float, lon: float) -> tuple[float, float]:
        tx = get_transformer("EPSG:4326", horizontal_crs(frame.scene_crs))
        x, y = tx.transform(lon, lat)
        return float(x), float(y)

    def _inverse(x: float, y: float) -> tuple[float, float]:
        tx = get_transformer(horizontal_crs(frame.scene_crs), "EPSG:4326")
        lon, lat = tx.transform(x, y)
        return float(lat), float(lon)

    has_buildings = scene.buildings is not None and len(scene.buildings) > 0
    has_terrain = scene.terrain is not None and not scene.terrain.is_empty
    has_veg = (
        scene.vegetation is not None
        and scene.vegetation.positions_local is not None
        and scene.vegetation.positions_local.size > 0
    )

    if frame.anchor_explicit:
        frame.anchor_x, frame.anchor_y = _forward(
            frame.anchor_lat, frame.anchor_lon,
        )
        logger.info(
            "Anchor (explicit): lat=%.6f, lon=%.6f",
            frame.anchor_lat, frame.anchor_lon,
        )
    elif has_buildings and scene.buildings.frame == LayerFrame.SCENE:
        lower = scene.buildings.bounds_lower
        upper = scene.buildings.bounds_upper
        frame.anchor_x = float(0.5 * (lower[0] + upper[0]))
        frame.anchor_y = float(0.5 * (lower[1] + upper[1]))
        frame.anchor_lat, frame.anchor_lon = _inverse(
            frame.anchor_x, frame.anchor_y,
        )
        logger.info(
            "Anchor (building centroid): lat=%.6f, lon=%.6f",
            frame.anchor_lat, frame.anchor_lon,
        )
    elif frame.anchor_lat is not None and frame.anchor_lon is not None:
        frame.anchor_x, frame.anchor_y = _forward(
            frame.anchor_lat, frame.anchor_lon,
        )
        logger.info(
            "Anchor (suggested): lat=%.6f, lon=%.6f",
            frame.anchor_lat, frame.anchor_lon,
        )
    elif has_terrain and scene.terrain.frame == LayerFrame.SCENE:
        lower = scene.terrain.bounds_lower
        upper = scene.terrain.bounds_upper
        frame.anchor_x = float(0.5 * (lower[0] + upper[0]))
        frame.anchor_y = float(0.5 * (lower[1] + upper[1]))
        frame.anchor_lat, frame.anchor_lon = _inverse(
            frame.anchor_x, frame.anchor_y,
        )
        logger.info(
            "Anchor (terrain midpoint): lat=%.6f, lon=%.6f",
            frame.anchor_lat, frame.anchor_lon,
        )
    elif has_veg and scene.vegetation.frame == LayerFrame.SCENE:
        pos = scene.vegetation.positions_local
        lower = pos.min(axis=0)
        upper = pos.max(axis=0)
        frame.anchor_x = float(0.5 * (lower[0] + upper[0]))
        frame.anchor_y = float(0.5 * (lower[1] + upper[1]))
        frame.anchor_lat, frame.anchor_lon = _inverse(
            frame.anchor_x, frame.anchor_y,
        )
        logger.info(
            "Anchor (vegetation midpoint): lat=%.6f, lon=%.6f",
            frame.anchor_lat, frame.anchor_lon,
        )
    elif frame.scene_crs is None:
        logger.info("No scene CRS — anchor left unresolved (non-georeferenced)")
    else:
        raise ValueError("Cannot resolve anchor: no georeferenced layer and no anchor set")


def _localize(scene: "SceneBuilder") -> None:
    """Shift every SCENE layer so (anchor_x, anchor_y) maps to local (0, 0)."""
    frame = scene.frame
    if frame is None or frame.anchor_x is None or frame.anchor_y is None:
        return
    shift = np.array([frame.anchor_x, frame.anchor_y, 0.0], dtype=np.float64)

    if scene.buildings is not None and scene.buildings.frame == LayerFrame.SCENE:
        for b in scene.buildings:
            b.vertices -= shift
        scene.buildings.frame = LayerFrame.LOCAL

    if scene.terrain is not None and not scene.terrain.is_empty \
            and scene.terrain.frame == LayerFrame.SCENE:
        scene.terrain.vertices -= shift
        scene.terrain.frame = LayerFrame.LOCAL

    if scene.vegetation is not None and scene.vegetation.frame == LayerFrame.SCENE:
        if scene.vegetation.positions_local is not None:
            scene.vegetation.positions_local -= shift
        scene.vegetation.frame = LayerFrame.LOCAL

    logger.info("Localized scene at anchor (%.2f, %.2f)", frame.anchor_x, frame.anchor_y)


def _compute_bounds(scene: "SceneBuilder") -> None:
    """Compute scene bounds from buildings, else terrain, else vegetation."""
    zero_center = np.zeros(3, dtype=np.float64)

    if scene.buildings is not None and len(scene.buildings) > 0:
        lower = scene.buildings.bounds_lower.astype(np.float64).copy()
        upper = scene.buildings.bounds_upper.astype(np.float64).copy()
    elif scene.terrain is not None and not scene.terrain.is_empty:
        lower = scene.terrain.bounds_lower.astype(np.float64).copy()
        upper = scene.terrain.bounds_upper.astype(np.float64).copy()
    elif scene.vegetation is not None and scene.vegetation.positions_local is not None \
            and scene.vegetation.positions_local.size > 0:
        pos = scene.vegetation.positions_local
        lower = pos.min(axis=0).astype(np.float64).copy()
        upper = pos.max(axis=0).astype(np.float64).copy()
    else:
        warnings.warn(
            "Could not compute scene bounds — no buildings, terrain, or "
            "vegetation loaded. Centering will be skipped.",
            stacklevel=3,
        )
        return

    scene.bounds = SceneBounds(lower=lower, upper=upper, center=zero_center)
    logger.info(
        "Scene bounds: X [%.1f, %.1f]  Y [%.1f, %.1f]",
        lower[0], upper[0], lower[1], upper[1],
    )


def clip_terrain_to_box(
    mesh: TerrainMesh, box: tuple[float, float, float, float],
) -> TerrainMesh:
    """Clip *mesh* to the XY box ``(lo_x, lo_y, hi_x, hi_y)``; returns a new mesh."""
    import tessellation_tools

    from .mesh_utils import cleanup_simple

    lo_x, lo_y, hi_x, hi_y = box
    clip_planes = np.array([
        [1, 0, 0, hi_x],
        [-1, 0, 0, -lo_x],
        [0, 1, 0, hi_y],
        [0, -1, 0, -lo_y],
    ], dtype=np.float64)

    v, i = tessellation_tools.clipMesh(mesh.vertices, mesh.indices, clip_planes)
    v, i = cleanup_simple(v, i)
    return dataclasses.replace(mesh, vertices=v, indices=i)


def _clip_terrain(scene: "SceneBuilder", margin: float = 100.0) -> None:
    """Clip terrain to building extent + margin."""
    if scene.terrain is None or scene.terrain.is_empty:
        return
    if scene.bounds is None:
        warnings.warn(
            "Cannot clip terrain — scene bounds not computed. "
            "This usually means no buildings were imported.",
            stacklevel=3,
        )
        return

    try:
        import tessellation_tools  # noqa: F401
    except ImportError:
        warnings.warn(
            "tessellation_tools is not installed — terrain clipping skipped. "
            "The terrain will not be trimmed to the scene extent.",
            stacklevel=3,
        )
        return

    lo = scene.bounds.lower
    hi = scene.bounds.upper
    scene.terrain_clip_box = (
        lo[0] - margin, lo[1] - margin, hi[0] + margin, hi[1] + margin,
    )
    scene.terrain = clip_terrain_to_box(scene.terrain, scene.terrain_clip_box)
    logger.info("Clipped terrain: %d verts, %d tris",
                scene.terrain.vertex_count, scene.terrain.triangle_count)


def _generate_padded_terrain_unclipped(scene: "SceneBuilder", padding: float) -> None:
    """Create a larger synthetic ground plane for QM export when no real terrain exists."""
    lo = scene.bounds.lower
    hi = scene.bounds.upper
    verts = np.array([
        [hi[0] + padding, hi[1] + padding, 0],
        [lo[0] - padding, hi[1] + padding, 0],
        [lo[0] - padding, lo[1] - padding, 0],
        [hi[0] + padding, lo[1] - padding, 0],
    ], dtype=np.float64)
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    scene.terrain_unclipped = TerrainMesh(
        vertices=verts, indices=indices,
        frame=LayerFrame.LOCAL, vertical_crs=None, synthetic=True,
    )
    logger.info("Generated padded synthetic terrain for QM (%.0fm padding)", padding)


def _ensure_terrain(scene: "SceneBuilder") -> None:
    """Generate a synthetic flat ground plane if no terrain exists."""
    if scene.terrain is not None and not scene.terrain.is_empty:
        return
    if scene.bounds is None:
        return

    margin = 10.0
    lo = scene.bounds.lower
    hi = scene.bounds.upper

    verts = np.array([
        [hi[0] + margin, hi[1] + margin, 0],
        [lo[0] - margin, hi[1] + margin, 0],
        [lo[0] - margin, lo[1] - margin, 0],
        [hi[0] + margin, lo[1] - margin, 0],
    ], dtype=np.float64)

    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    scene.terrain = TerrainMesh(
        vertices=verts, indices=indices,
        frame=LayerFrame.LOCAL, vertical_crs=None, synthetic=True,
    )
    warnings.warn(
        "No terrain was imported — using a flat synthetic ground plane. "
        "Import terrain via import_terrain() for real elevation data.",
        stacklevel=3,
    )


def _place_vegetation_on_terrain(scene: "SceneBuilder") -> None:
    """Set vegetation Z values by sampling the terrain mesh at each XY."""
    if scene.vegetation is None or scene.vegetation.is_empty:
        return
    if scene.vegetation.positions_local is None:
        return
    if scene.terrain is None or scene.terrain.is_empty:
        logger.info("No terrain mesh — vegetation Z stays at 0")
        return

    from .terrain_sampler import TerrainSampler

    sampler = TerrainSampler(scene.terrain.vertices, scene.terrain.indices)
    z = sampler.sample(scene.vegetation.positions_local[:, :2])
    scene.vegetation.positions_local[:, 2] = z

    logger.info(
        "Placed %d / %d vegetation instances on terrain",
        int(np.count_nonzero(np.isfinite(z))), scene.vegetation.count,
    )


def _check_terrain_coverage(scene: "SceneBuilder") -> None:
    """Log terrain vs building extents and warn if terrain doesn't fully cover buildings."""
    if scene.terrain is None or scene.terrain.is_empty:
        return
    if scene.bounds is None:
        return

    t_lo = scene.terrain.bounds_lower
    t_hi = scene.terrain.bounds_upper
    s_lo = scene.bounds.lower
    s_hi = scene.bounds.upper

    logger.debug("Terrain extent:  X [%.1f, %.1f]  Y [%.1f, %.1f]",
                 t_lo[0], t_hi[0], t_lo[1], t_hi[1])
    logger.debug("Building extent: X [%.1f, %.1f]  Y [%.1f, %.1f]",
                 s_lo[0], s_hi[0], s_lo[1], s_hi[1])

    gaps = []
    if t_lo[0] > s_lo[0]:
        gaps.append(f"X-min: terrain starts at {t_lo[0]:.1f}, buildings at {s_lo[0]:.1f}")
    if t_hi[0] < s_hi[0]:
        gaps.append(f"X-max: terrain ends at {t_hi[0]:.1f}, buildings at {s_hi[0]:.1f}")
    if t_lo[1] > s_lo[1]:
        gaps.append(f"Y-min: terrain starts at {t_lo[1]:.1f}, buildings at {s_lo[1]:.1f}")
    if t_hi[1] < s_hi[1]:
        gaps.append(f"Y-max: terrain ends at {t_hi[1]:.1f}, buildings at {s_hi[1]:.1f}")

    if gaps:
        for g in gaps:
            logger.warning("Terrain coverage gap: %s", g)
        logger.warning("Some buildings may not have terrain beneath them")
    else:
        logger.debug("Terrain fully covers building extent")


# ---------------------------------------------------------------------------
# Vertical datum: per-layer orthometric → ellipsoidal height conversion
# ---------------------------------------------------------------------------

def _convert_to_ellipsoidal(scene: "SceneBuilder") -> None:
    """Convert each layer's heights to WGS-84 ellipsoidal in-place.

    ``vertical_crs`` of ``None`` warns and skips, ``"ellipsoid"`` skips,
    and ``"EPSG:<v>"`` converts via a grid-accurate PROJ operation. A flat
    synthetic ground stands for height 0 in the buildings' height system:
    it is converted with their vertical CRS, which puts it at the local
    geoid height. Grounding puts the buildings on the ground, so the ground
    sets the frame: ellipsoidal when the ground is in ellipsoidal heights,
    no datum when the ground's datum is unknown.
    """
    frame = scene.frame
    if frame is None or frame.scene_crs is None:
        logger.info("No scene CRS — skipping vertical-datum conversion")
        return

    from .crs import get_transformer

    def _convert_vertices(vertices: np.ndarray, vertical_crs: str) -> None:
        if vertices.size == 0:
            return
        tx = get_transformer(f"EPSG:4326+{vertical_crs.split(':', 1)[1]}",
                             "EPSG:4979", vertical=True)
        lon, lat = frame.to_geo(vertices[:, 0], vertices[:, 1])
        z = tx.transform(lon, lat, vertices[:, 2])[2]
        vertices[:, 2] = z

    def _convert_layer(name: str, vertices: np.ndarray, layer,
                       vcrs: str | None = None) -> str | None:
        if vcrs is None:
            vcrs = getattr(layer, "vertical_crs", None)
        if vcrs is None:
            if getattr(layer, "synthetic", False):
                logger.debug("Layer %s: synthetic plane — no vertical datum", name)
            else:
                logger.warning(
                    "Layer %s: unknown vertical datum, heights used as-is", name,
                )
            return None
        if vcrs == "ellipsoid":
            return "ellipsoid"
        _convert_vertices(vertices, vcrs)
        layer.vertical_crs = "ellipsoid"
        logger.info("Layer %s: converted heights %s -> ellipsoid", name, vcrs)
        return "ellipsoid"

    results: list[str | None] = []

    bvcrs = None
    if scene.buildings is not None and len(scene.buildings) > 0:
        bvcrs = scene.buildings.vertical_crs

    terrain_vcrs: str | None = None
    ground: str | None = None
    if scene.terrain is not None and not scene.terrain.is_empty:
        terrain_vcrs = scene.terrain.vertical_crs
        if terrain_vcrs is None and getattr(scene.terrain, "synthetic", False):
            terrain_vcrs = bvcrs
        ground = _convert_layer("terrain", scene.terrain.vertices, scene.terrain,
                                vcrs=terrain_vcrs)
        results.append(ground)
        unclipped = getattr(scene, "terrain_unclipped", None)
        if unclipped is not None and not unclipped.is_empty:
            _convert_layer("terrain_unclipped", unclipped.vertices, unclipped,
                           vcrs=terrain_vcrs)

    if scene.buildings is not None and len(scene.buildings) > 0:
        if bvcrs is None:
            logger.warning("Layer buildings: unknown vertical datum, heights used as-is")
            results.append(None)
        elif bvcrs == "ellipsoid":
            results.append("ellipsoid")
        else:
            for b in scene.buildings:
                _convert_vertices(b.vertices, bvcrs)
            scene.buildings.vertical_crs = "ellipsoid"
            logger.info("Layer buildings: converted %d meshes %s -> ellipsoid",
                        len(scene.buildings), bvcrs)
            results.append("ellipsoid")

    if scene.vegetation is not None and not scene.vegetation.is_empty \
            and scene.vegetation.positions_local is not None:
        if terrain_vcrs is None:
            logger.info("Vegetation: no terrain vertical datum — Z left for resampling")
            results.append(scene.vegetation.vertical_crs)
        else:
            results.append(
                _convert_layer("vegetation", scene.vegetation.positions_local,
                               scene.vegetation, vcrs=terrain_vcrs)
            )

    if scene.terrain is not None and not scene.terrain.is_empty:
        frame.vertical_datum = "ellipsoid" if ground == "ellipsoid" else None
    else:
        frame.vertical_datum = (
            "ellipsoid" if results and all(r == "ellipsoid" for r in results) else None
        )


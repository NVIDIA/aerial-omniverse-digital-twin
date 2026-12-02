# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Procedural vegetation importer — generates tree positions from OSM exclusion zones.

Mapped OSM trees (``natural=tree`` and ``natural=tree_row``) are imported
first at their exact positions, then procedural trees fill the remaining
permissible area up to the requested density.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box, Point, mapping

from ..crs import (
    get_transformer,
    horizontal_crs,
    require_projected,
    utm_crs_for,
)
from ..scene_data import InstanceLayer
from .osm_geometry import parse_osm_polygons, parse_osm_tree_positions
from .point_sampler import sample_points_per_hectare

logger = logging.getLogger(__name__)

EXCLUSION_TAGS: dict[str, dict[str, list[str] | None]] = {
    "buildings": {"building": None},
    "roads": {"highway": None},
    "railways": {"railway": ["rail", "light_rail", "tram", "subway", "narrow_gauge", "monorail"]},
    "water": {
        "natural": ["water", "bay", "strait", "mud", "shoal", "reef",
                     "glacier", "beach", "shingle"],
        "waterway": None,
        "water": None,
    },
    "bare_terrain": {
        "natural": ["bare_rock", "scree", "sand", "dune", "blockfield"],
    },
    "harbors": {
        "leisure": ["marina"],
        "harbour": None,
        "landuse": ["harbour", "port"],
        "industrial": ["port"],
        "amenity": ["ferry_terminal"],
    },
    "maritime_infrastructure": {
        "man_made": ["pier", "quay", "breakwater", "groyne"],
    },
    "sports": {"leisure": ["pitch", "stadium", "sports_centre", "track", "ice_rink", "swimming_pool"]},
    "playgrounds": {"leisure": ["playground"]},
    "parking": {"amenity": ["parking", "fountain"], "parking": None},
    "aeroways": {"aeroway": ["runway", "taxiway", "apron", "helipad"]},
    "power": {"power": ["substation", "plant"]},
}

DEFAULT_PROTOTYPE_HEIGHT_M = 10.0


def _save_debug_exclusions(osm_file: str, features: list[dict]) -> None:
    """Write exclusion-zone polygons next to map.osm for GIS debugging."""
    if not features:
        return
    out = Path(osm_file).parent / "debug_exclusion_zones.geojson"
    geojson = {
        "type": "FeatureCollection",
        "features": features,
    }
    try:
        out.write_text(json.dumps(geojson))
        logger.info("Wrote %d exclusion-zone features to %s", len(features), out)
    except OSError as exc:
        logger.warning("Could not write debug exclusion GeoJSON: %s", exc)


class ProceduralVegetationImporter:
    """Place mapped OSM trees, then fill remaining area with procedural vegetation."""

    def run(
        self,
        *,
        osm_file: str,
        bounds: tuple[float, float, float, float],
        density: float = 50.0,
        scale_min: float = 0.8,
        scale_max: float = 1.2,
        prototype_width_m: float = 6.0,
        prototype_height_m: float = DEFAULT_PROTOTYPE_HEIGHT_M,
        cluster_size: int = 5,
        cluster_sigma_m: float = 15.0,
        seed: int | None = None,
        enforce_no_overlap: bool = True,
        extra_building_polys: list[shapely.Geometry] | None = None,
        extra_water_polys: list[shapely.Geometry] | None = None,
        work_crs: str | None = None,
        debug: bool = False,
        **_kwargs,
    ) -> InstanceLayer:
        """Generate vegetation positions within *bounds*, avoiding OSM obstacles.

        Mapped OSM trees (``natural=tree``, ``natural=tree_row``) are placed
        first at their exact coordinates and count toward the target density.
        Procedural trees then fill the remaining permissible space.

        Parameters
        ----------
        osm_file:
            Path to downloaded ``.osm`` XML.
        bounds:
            ``(minLon, minLat, maxLon, maxLat)``
        density:
            Target trees per hectare across the permissible area.
        scale_min, scale_max:
            Uniform random scale range per instance.
        prototype_width_m:
            Full canopy diameter of the prototype at scale 1.0 (metres).
        prototype_height_m:
            Height of the prototype at scale 1.0 (metres).
            Used to derive scale from OSM ``height`` tags.
        cluster_size:
            Trees per cluster parent (1 = uniform, >1 = Thomas clustering).
        cluster_sigma_m:
            Gaussian scatter radius for clustering (metres).
        seed:
            Random seed for reproducibility.
        enforce_no_overlap:
            When ``True`` (default), a post-placement pass shrinks or removes
            trees so that no canopy overlaps another canopy or a building.
        extra_building_polys:
            Additional building footprints (WGS-84 Shapely polygons) to use
            as exclusion zones alongside OSM buildings.  Typically GML
            building footprints that may differ from OSM data.
        extra_water_polys:
            Supplemental water polygons (WGS-84) from external sources
            (Marine Regions WFS, ESA WorldCover).  When provided, these
            *supplement* the ``map.osm``-parsed inland water features.
            ``None`` means only ``map.osm`` water is used.
        work_crs:
            Projected CRS used for all geometry work (buffers, spacing,
            areas) in metres.  ``None`` derives a UTM CRS from *bounds*.
        """
        rng = np.random.default_rng(seed)
        min_lon, min_lat, max_lon, max_lat = bounds

        if work_crs is None:
            work_crs = utm_crs_for(
                (min_lon + max_lon) / 2.0, (min_lat + max_lat) / 2.0,
                "EPSG:4326",
            )
        require_projected(work_crs, name="work_crs")
        unit = horizontal_crs(work_crs).axis_info[0].unit_name
        if unit not in ("metre", "meter"):
            raise ValueError(f"work_crs must use metre units, got {unit!r}")
        to_work = get_transformer("EPSG:4326", work_crs)
        to_geo = get_transformer(work_crs, "EPSG:4326")

        canopy_buffer_m = 0.5 * scale_max * prototype_width_m

        # -- Parse buildings separately (unbuffered for overlap checks) --------
        building_polys_geo = parse_osm_polygons(osm_file, {"building": None})

        if extra_building_polys:
            logger.debug("  extra building footprints (GML): %d polygons", len(extra_building_polys))
            building_polys_geo = (building_polys_geo or []) + list(extra_building_polys)

        # -- Exclusion zones ---------------------------------------------------
        _CANOPY_BUFFERED_CATEGORIES = {"buildings", "railways"}

        exclusions: list[shapely.Geometry] = []
        _debug_features: list[dict] = []

        for category, tags in EXCLUSION_TAGS.items():
            if category == "buildings":
                if building_polys_geo:
                    for p in building_polys_geo:
                        _debug_features.append({
                            "type": "Feature",
                            "properties": {"category": "buildings", "source": "osm+gml"},
                            "geometry": mapping(p),
                        })
                continue
            polys = parse_osm_polygons(osm_file, tags)
            if category == "water" and extra_water_polys:
                osm_count = len(polys) if polys else 0
                extra = list(extra_water_polys)
                for p in (polys or []):
                    _debug_features.append({
                        "type": "Feature",
                        "properties": {"category": "water", "source": "map.osm"},
                        "geometry": mapping(p),
                    })
                for p in extra:
                    _debug_features.append({
                        "type": "Feature",
                        "properties": {"category": "water", "source": "external"},
                        "geometry": mapping(p),
                    })
                polys = (polys or []) + extra
                logger.debug(
                    "  water: %d from map.osm + %d from external sources = %d total",
                    osm_count, len(extra), len(polys),
                )
            else:
                if polys:
                    for p in polys:
                        _debug_features.append({
                            "type": "Feature",
                            "properties": {"category": category, "source": "map.osm"},
                            "geometry": mapping(p),
                        })
            if polys:
                polys = [_project(p, to_work) for p in polys]
                if category in _CANOPY_BUFFERED_CATEGORIES:
                    polys = [p.buffer(canopy_buffer_m) for p in polys]
                logger.debug("  %s: %d exclusion polygons", category, len(polys))
                exclusions.extend(polys)

        building_polys = [_project(p, to_work) for p in (building_polys_geo or [])]
        if building_polys:
            exclusions.extend([p.buffer(canopy_buffer_m) for p in building_polys])

        span = max(max_lon - min_lon, max_lat - min_lat)
        scene_box_geo = box(min_lon, min_lat, max_lon, max_lat).segmentize(
            max_segment_length=span / 50.0,
        )
        scene_box = _project(scene_box_geo, to_work)

        if debug:
            _save_debug_exclusions(osm_file, _debug_features)

        if exclusions:
            exclusion_union = shapely.union_all(exclusions)
            permissible = scene_box.difference(exclusion_union)
        else:
            permissible = scene_box

        if permissible.is_empty:
            logger.warning("No permissible area for vegetation — all excluded")
            return _empty_layer()

        area_m2 = float(permissible.area)
        if area_m2 <= 0:
            logger.warning("Permissible area ≈ 0 m² — no vegetation")
            return _empty_layer()

        # -- Mapped OSM trees --------------------------------------------------
        mapped_trees = parse_osm_tree_positions(osm_file)
        mapped_positions: list[tuple[float, float]] = []
        mapped_heights: list[float | None] = []
        for lon, lat, height in mapped_trees:
            if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                continue
            mx, my = to_work.transform(lon, lat)
            if not permissible.contains(Point(mx, my)):
                continue
            mapped_positions.append((mx, my))
            mapped_heights.append(height)

        n_mapped = len(mapped_positions)
        if n_mapped:
            logger.info("  mapped OSM trees: %d within bounds", n_mapped)

        # -- Procedural fill ---------------------------------------------------
        target_total = int(density * area_m2 / 10_000)
        n_procedural = max(0, target_total - n_mapped)

        spacing_m = scale_max * prototype_width_m

        if n_mapped > 0:
            mapped_exclusion_circles = [
                Point(x, y).buffer(spacing_m)
                for x, y in mapped_positions
            ]
            all_excl = exclusions + mapped_exclusion_circles
            exclusion_union = shapely.union_all(all_excl)
            procedural_area = scene_box.difference(exclusion_union)
        else:
            procedural_area = permissible

        if n_procedural > 0 and not procedural_area.is_empty:
            procedural_area_m2 = float(procedural_area.area)
            if procedural_area_m2 > 0:
                procedural_density = n_procedural / (procedural_area_m2 / 10_000)
                proc_points = sample_points_per_hectare(
                    procedural_area,
                    procedural_density,
                    area_m2=procedural_area_m2,
                    cluster_size=cluster_size,
                    cluster_sigma=cluster_sigma_m,
                    min_spacing=spacing_m,
                    rng=rng,
                )
            else:
                proc_points = np.empty((0, 2), dtype=np.float64)
        else:
            proc_points = np.empty((0, 2), dtype=np.float64)

        # -- Combine mapped + procedural ---------------------------------------
        all_positions: list[np.ndarray] = []
        all_scales: list[np.ndarray] = []
        all_orientations: list[np.ndarray] = []

        if n_mapped > 0:
            mapped_pos_arr = np.array(mapped_positions, dtype=np.float64)
            all_positions.append(mapped_pos_arr)

            mapped_scales = np.empty(n_mapped, dtype=np.float64)
            for i, h in enumerate(mapped_heights):
                if h is not None and prototype_height_m > 0:
                    mapped_scales[i] = np.clip(
                        h / prototype_height_m, scale_min, scale_max,
                    )
                else:
                    mapped_scales[i] = rng.uniform(scale_min, scale_max)
            all_scales.append(
                np.column_stack([mapped_scales, mapped_scales, mapped_scales])
            )
            all_orientations.append(rng.uniform(0, 360, size=n_mapped))

        n_proc = len(proc_points)
        if n_proc > 0:
            all_positions.append(proc_points)
            proc_scales_1d = rng.uniform(scale_min, scale_max, size=n_proc)
            all_scales.append(
                np.column_stack([proc_scales_1d, proc_scales_1d, proc_scales_1d])
            )
            all_orientations.append(rng.uniform(0, 360, size=n_proc))

        n_total = n_mapped + n_proc
        if n_total == 0:
            logger.warning("Procedural vegetation produced 0 trees")
            return _empty_layer()

        positions_work = np.concatenate(all_positions, axis=0)
        scales = np.concatenate(all_scales, axis=0)
        orientations = np.concatenate(all_orientations, axis=0)

        # -- Post-placement overlap resolution ---------------------------------
        if enforce_no_overlap:
            positions_work, scales, orientations = _resolve_overlaps(
                positions_work, scales, orientations,
                canopy_unit_radius_m=prototype_width_m / 2.0,
                scale_min=scale_min,
                building_polys=building_polys or None,
            )
            n_removed = n_total - len(positions_work)
            if n_removed > 0:
                logger.info(
                    "  overlap resolution: shrunk/removed %d trees (%d remain)",
                    n_removed, len(positions_work),
                )

        lons, lats = to_geo.transform(positions_work[:, 0], positions_work[:, 1])
        positions_geo = np.column_stack([lons, lats])

        n_final = len(positions_geo)
        logger.info(
            "Procedural vegetation: %d trees (%d mapped + %d procedural%s), "
            "density=%.1f/ha, area=%.1f ha, scale=%.2f–%.2f",
            n_final, n_mapped, n_proc,
            f", {n_total - n_final} removed" if n_total != n_final else "",
            density, area_m2 / 10_000, scale_min, scale_max,
        )

        if n_final == 0:
            return _empty_layer()

        return InstanceLayer(
            positions_geo=positions_geo,
            usd_path="/World/vegetation",
            scales=scales,
            orientations=orientations,
        )


# ---------------------------------------------------------------------------
# Post-placement overlap resolution
# ---------------------------------------------------------------------------

def _resolve_overlaps(
    positions: np.ndarray,
    scales: np.ndarray,
    orientations: np.ndarray,
    *,
    canopy_unit_radius_m: float,
    scale_min: float,
    building_polys: list[shapely.Geometry] | None = None,
    max_passes: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shrink or remove trees to eliminate canopy overlaps.

    For each overlapping pair, the larger tree is shrunk until canopies
    just touch.  Trees that cannot be shrunk to ``scale_min`` without
    still overlapping are removed.  All geometry must be in a projected
    CRS (metres).

    Parameters
    ----------
    canopy_unit_radius_m:
        Canopy radius at scale 1.0, in metres
        (= ``prototype_width_m / 2``).
    """
    from scipy.spatial import KDTree

    n = len(positions)
    if n == 0:
        return positions, scales, orientations

    s = scales[:, 0].copy()
    r = canopy_unit_radius_m

    # --- Building proximity: shrink canopy to not enter building footprint ---
    if building_polys:
        building_union = shapely.union_all(building_polys)
        for i in range(n):
            dist = Point(positions[i, 0], positions[i, 1]).distance(building_union)
            max_s = dist / r
            if max_s < s[i]:
                s[i] = max_s

    # --- Tree-tree overlap: iterative greedy shrink --------------------------
    for _ in range(max_passes):
        max_search = 2.0 * s.max() * r if s.max() > 0 else 0
        if max_search <= 0:
            break
        tree = KDTree(positions)
        pairs = tree.query_pairs(max_search)
        changed = False
        for i, j in pairs:
            overlap = s[i] * r + s[j] * r - np.linalg.norm(positions[i] - positions[j])
            if overlap <= 0:
                continue
            dist = np.linalg.norm(positions[i] - positions[j])
            if s[i] >= s[j]:
                s[i] = max(dist / r - s[j], 0.0)
            else:
                s[j] = max(dist / r - s[i], 0.0)
            changed = True
        if not changed:
            break

    # --- Remove trees below scale_min ----------------------------------------
    keep = s >= scale_min
    s_kept = s[keep]
    scales_out = np.column_stack([s_kept, s_kept, s_kept])

    return positions[keep], scales_out, orientations[keep]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _project(geom: shapely.Geometry, tx) -> shapely.Geometry:
    """Transform every coordinate of *geom* through a pyproj transformer."""
    return shapely.transform(
        geom, lambda c: np.column_stack(tx.transform(c[:, 0], c[:, 1])),
    )


def _empty_layer() -> InstanceLayer:
    """Return an empty vegetation InstanceLayer."""
    return InstanceLayer(
        positions_geo=np.empty((0, 2), dtype=np.float64),
        usd_path="/World/vegetation",
    )

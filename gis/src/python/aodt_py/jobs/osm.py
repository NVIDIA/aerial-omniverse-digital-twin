# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..downloaders import OverpassDownloader
from ..osm_input import collect_osm_file_validation_errors, prepare_user_osm
from ..scene_builder import SceneBuilder
from ..utils import bb_area
from .common import (
    ALL_SHARED_PARAMS,
    Param,
    build_schema,
    build_shared_parser,
    cli_config_from_args,
    is_finite_number,
    parse_bool,
    run_pipeline,
    validate_against_schema,
    validate_shared_constraints,
)

logger = logging.getLogger("aodt-job")

OSM_ONLY_PARAMS: dict[str, Param] = {
    "job":               Param(str, required=True),
    "output":            Param(str, required=True, description="Output USD path"),
    "coords":            Param((list, tuple), required=True, description="Bounding box: minLon minLat maxLon maxLat"),
    "include_elevation": Param(bool, False, description="Fetch elevation data for terrain"),
    "osm_file":          Param(str, description="Path to a .osm or .pbf file; skips Overpass download"),
    "building_source":   Param(
        str, "osm",
        description="Building importer: 'osm' or 'osm3d' (both use in-process osm3d)",
    ),
}

OSM_SCHEMA = {
    **build_schema(OSM_ONLY_PARAMS),
    **build_schema(ALL_SHARED_PARAMS),
}


def validate(config: dict[str, Any]) -> list[str]:
    """Validate an OSM job config and return error messages (empty if valid)."""
    errors = validate_against_schema(config, OSM_SCHEMA, "osm")

    if "coords" in config and isinstance(config.get("coords"), (list, tuple)):
        coords = config["coords"]
        if len(coords) != 4:
            errors.append(
                "'coords' must have exactly 4 values [minLon, minLat, maxLon, maxLat], "
                f"got {len(coords)}"
            )
        elif not all(is_finite_number(c) for c in coords):
            errors.append("'coords' values must all be finite numbers")
        else:
            min_lon, min_lat, max_lon, max_lat = coords
            if min_lon >= max_lon:
                errors.append(f"'coords' minLon ({min_lon}) must be less than maxLon ({max_lon})")
            if min_lat >= max_lat:
                errors.append(f"'coords' minLat ({min_lat}) must be less than maxLat ({max_lat})")
            if not (-90 <= min_lat <= 90 and -90 <= max_lat <= 90):
                errors.append("'coords' latitude values must be in [-90, 90]")
            if not (-180 <= min_lon <= 180 and -180 <= max_lon <= 180):
                errors.append("'coords' longitude values must be in [-180, 180]")
            check_bounds = (min_lon, min_lat, max_lon, max_lat)
            from ..exporters.s2_tiling import is_s2_tiledusd, resolve_s2_download_extent
            if is_s2_tiledusd(config) and config.get("clip", True) is False:
                try:
                    check_bounds, _ = resolve_s2_download_extent(
                        check_bounds, int(config["tiledusd_s2_level"]), clip=False,
                    )
                except Exception as exc:
                    errors.append(f"Could not resolve S2 download_extent: {exc}")
                    check_bounds = None
            if (
                check_bounds is not None
                and not config.get("osm_file")
                and bb_area(
                    check_bounds[0], check_bounds[2],
                    check_bounds[1], check_bounds[3],
                ) > 100
            ):
                errors.append(
                    "'coords' download_extent area is too large (>100 km^2). "
                    "Use a smaller bounding box, provide --osm_file, or "
                    "--clip true."
                )

    osm_file = config.get("osm_file")
    if osm_file is not None:
        if not isinstance(osm_file, str) or not osm_file.strip():
            errors.append("'osm_file' must be a non-empty path string")
        else:
            bounds = None
            coords = config.get("coords")
            if (
                isinstance(coords, (list, tuple))
                and len(coords) == 4
                and all(is_finite_number(c) for c in coords)
            ):
                bounds = tuple(coords)
            errors.extend(collect_osm_file_validation_errors(osm_file, bounds))

    validate_shared_constraints(config, errors)

    building_source = config.get("building_source", "osm")
    if building_source not in ("osm", "osm3d"):
        errors.append(
            f"'building_source' must be 'osm' or 'osm3d', got {building_source!r}"
        )

    return errors


def run(config: dict[str, Any]) -> None:
    """Run an OSM job: import buildings (and optional terrain), then the shared pipeline."""
    coords = config["coords"]
    output = config["output"]
    interest = (
        float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]),
    )
    bounds = interest
    include_elevation = config.get("include_elevation", False)
    building_source = config.get("building_source", "osm")
    qm_padding = min(float(config.get("quantizedmesh_terrain_padding", 2000)), 3000.0)

    from ..exporters.s2_tiling import configure_s2_download, is_s2_tiledusd
    if is_s2_tiledusd(config):
        bounds = configure_s2_download(config, interest)

    logger.info(
        "OSM job: bounds=%s, output=%s, include_elevation=%s, building_source=%s",
        bounds, output, include_elevation, building_source,
    )

    terrain_clip_margin = float(config.get("terrain_clip_margin", 200.0))
    terrain_margin = max(terrain_clip_margin, qm_padding)

    output_dir = Path(output).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    config.setdefault("job", "osm")

    osm_file = config.get("osm_file")
    if osm_file:
        osm_path = prepare_user_osm(osm_file, bounds, output_dir)
        logger.info("Using OSM file: %s", osm_path)
        osm_origin = "user"
    else:
        osm_path = OverpassDownloader(cache=True).download(bounds, output_dir / "map.osm")
        logger.info("OSM data saved to %s", osm_path)
        osm_origin = "overpass"

    scene = SceneBuilder()
    scene.set_download_extent(*bounds)
    scene.osm_file = str(osm_path)
    try:
        scene.sources.add("osm", osm_path, origin=osm_origin, ref=str(bounds))
    except OSError as exc:
        logger.warning("Could not hash OSM file '%s': %s", osm_path, exc)
    scene.import_buildings(building_source, bounds=bounds)

    buildings = getattr(scene, "buildings", None)
    if buildings is None or len(buildings) == 0:
        # Only auto-promote when the user didn't explicitly choose; an
        # explicit ``include_elevation: false`` is honored as-is.
        include_elevation_explicit = "include_elevation" in config
        if include_elevation:
            logger.warning(
                "OSM returned 0 buildings for bounds=%s — exporting a "
                "terrain-only scene.", bounds,
            )
        elif not include_elevation_explicit:
            logger.warning(
                "OSM returned 0 buildings for bounds=%s — auto-enabling "
                "terrain import so the scene is not empty. Pass "
                "include_elevation=true explicitly to silence this warning.",
                bounds,
            )
            include_elevation = True
        else:
            logger.warning(
                "OSM returned 0 buildings for bounds=%s and "
                "include_elevation=false — the scene will be empty and "
                "validate() will fail.",
                bounds,
            )

    if include_elevation:
        geotiff_path = config.get("terrain_geotiff_path")
        ground = config.get("ground_source", "terrarium")
        if geotiff_path:
            source_crs = (
                f"EPSG:{config['terrain_epsg']}" if config.get("terrain_epsg") else None
            )
            try:
                scene.sources.add("terrain", geotiff_path, origin="user")
            except OSError as exc:
                logger.warning("Could not hash terrain GeoTIFF '%s': %s",
                               geotiff_path, exc)
            scene.import_terrain(
                "geotiff",
                files=[geotiff_path],
                max_resolution=config.get("terrain_max_resolution"),
                source_crs=source_crs,
            )
        elif ground == "srtm":
            scene.import_terrain(
                "srtm",
                margin=terrain_margin,
                max_resolution=config.get("terrain_max_resolution"),
            )
            scene.set_vertical_datum("egm96")
        else:
            scene.import_terrain(
                "terrarium",
                margin=terrain_margin,
                zoom=config.get("terrain_zoom", 12),
                max_resolution=config.get("terrain_max_resolution"),
            )
            scene.set_vertical_datum("egm96")

    run_pipeline(scene, config, output)


def _build_parser():
    """Build the argparse parser for a standalone OSM job."""
    import argparse

    p = argparse.ArgumentParser(description="Run OSM SceneBuilder job directly")
    p.add_argument("--output", required=True)
    p.add_argument("--coords", nargs=4, type=float, required=True)
    p.add_argument("--include_elevation", type=parse_bool)
    p.add_argument(
        "--osm_file",
        help="Path to a .osm or .pbf file; skips Overpass download",
    )
    p.add_argument(
        "--building_source",
        choices=("osm", "osm3d"),
        default="osm",
        help="Building importer: osm or osm3d (both use in-process osm3d)",
    )
    build_shared_parser(p, skip=frozenset({"export_formats"}))
    return p


def main(argv: list[str] | None = None) -> int:
    """Parse CLI args and run an OSM job; return 0 on success, 1 on failure."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = cli_config_from_args(args, "osm")

    errors = validate(config)
    if errors:
        for err in errors:
            logger.error("  - %s", err)
        return 1

    try:
        run(config)
    except Exception as exc:
        logger.error("Job failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

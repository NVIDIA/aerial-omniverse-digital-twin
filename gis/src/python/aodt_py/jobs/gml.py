# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..crs import horizontal_crs, normalize_crs, utm_crs_for
from ..downloaders import OverpassDownloader
from ..importers.gml_cache import detect_gml_crs
from ..osm_input import collect_osm_file_validation_errors, prepare_user_osm
from ..scene_builder import SceneBuilder
from ..utils import expand_bounds_m, find_citygml_bounds_geographic
from .common import (
    ALL_SHARED_PARAMS,
    Param,
    build_schema,
    build_shared_parser,
    cli_config_from_args,
    parse_bool,
    run_pipeline,
    validate_against_schema,
    validate_shared_constraints,
)

logger = logging.getLogger("aodt-job")

GML_ONLY_PARAMS: dict[str, Param] = {
    "job":               Param(str, required=True),
    "output":            Param(str, required=True, description="Output USD path"),
    "input_files":       Param(list, required=True, description="CityGML input file path(s)"),
    "epsg_in":           Param((str, int),
                               description="Input CRS override (default: from CityGML srsName)"),
    "epsg_out":          Param((str, int),
                               description="Output CRS (EPSG code, EPSG:code, or PROJ string)"),
    "include_elevation": Param(bool, False, description="Fetch elevation data for terrain"),
    "osm_file":          Param(str, description="Path to a .osm or .pbf file staged as map.osm instead of an Overpass download"),
    "publish_map_osm":   Param(bool, True,
                               description="Write map.osm (OSM data for the map extent) beside the output so the "
                                           "simulator builds its road networks from it instead of querying Overpass"),
}

# Overpass refuses larger map extents; the simulator then fetches OSM data itself.
_MAX_MAP_OSM_AREA_KM2 = 100

GML_SCHEMA = {
    **build_schema(GML_ONLY_PARAMS),
    **build_schema(ALL_SHARED_PARAMS),
}


def _derive_utm_epsg(files: list[str], source_crs: str) -> str | None:
    """Derive a datum-preserving UTM CRS from the geographic centre of GML files."""
    try:
        min_lon, min_lat, max_lon, max_lat = find_citygml_bounds_geographic(
            files, source_crs,
        )
        if None in (min_lon, min_lat, max_lon, max_lat):
            return None
        if min_lon > max_lon:  # the box crosses the antimeridian
            max_lon += 360.0
        center_lon = (min_lon + max_lon) / 2.0
        if center_lon > 180.0:
            center_lon -= 360.0
        center_lat = (min_lat + max_lat) / 2.0
        return utm_crs_for(center_lon, center_lat, source_crs)
    except Exception as exc:
        logger.warning("Could not auto-derive UTM EPSG: %s", exc)
        return None


def validate(config: dict[str, Any]) -> list[str]:
    """Validate a CityGML job config and return error messages (empty if valid)."""
    errors = validate_against_schema(config, GML_SCHEMA, "gml")

    if "input_files" in config and isinstance(config.get("input_files"), list):
        files = config["input_files"]
        if len(files) == 0:
            errors.append("'input_files' must not be empty")
        elif not all(isinstance(f, str) for f in files):
            errors.append("'input_files' entries must all be strings")

    osm_file = config.get("osm_file")
    if osm_file is not None:
        if not isinstance(osm_file, str) or not osm_file.strip():
            errors.append("'osm_file' must be a non-empty path string")
        else:
            # Coverage vs GML extent is checked at run time.
            errors.extend(collect_osm_file_validation_errors(osm_file, bounds=None))

    _append_crs_error(errors, "epsg_in", config.get("epsg_in"))
    _append_crs_error(errors, "epsg_out", config.get("epsg_out"))

    validate_shared_constraints(config, errors)
    return errors


def _append_crs_error(errors: list[str], key: str, value: Any) -> None:
    """Append a CRS-normalization error for *key* if *value* is invalid."""
    if value is None:
        return
    try:
        normalize_crs(value, name=key)
    except (TypeError, ValueError) as exc:
        errors.append(str(exc))


def run(config: dict[str, Any]) -> None:
    """Run a CityGML job: import buildings and terrain, then the shared pipeline."""
    files = config["input_files"]
    output = config["output"]
    crs_in = config.get("epsg_in")
    epsg_out = config.get("epsg_out")
    include_elevation = config.get("include_elevation", False)
    ground_source = config.get("ground_source")
    terrain_clip_margin = config.get("terrain_clip_margin", 200.0)
    qm_padding = min(float(config.get("quantizedmesh_terrain_padding", 2000)), 3000.0)
    terrain_fetch_margin = max(terrain_clip_margin, qm_padding)

    if crs_in is not None:
        # The documented override: detection only informs. Mixed or
        # missing headers are not an error here (each file still logs a
        # warning when its srsName differs from the override).
        effective_in = normalize_crs(crs_in, name="epsg_in")
        try:
            detected = detect_gml_crs(files)
        except ValueError as exc:
            logger.warning("epsg_in=%s overrides the input files: %s",
                           effective_in, exc)
            detected = None
    else:
        detected = detect_gml_crs(files)
        effective_in = detected
    if effective_in is None:
        raise ValueError(
            "Could not determine the CityGML CRS: no srsName found in the "
            "input files — pass epsg_in"
        )

    if epsg_out is not None:
        epsg_out = normalize_crs(epsg_out, name="epsg_out")
    elif effective_in is not None:
        epsg_out = _derive_utm_epsg(files, effective_in)
        if epsg_out is not None:
            logger.info("Auto-derived output CRS: %s", epsg_out)
        else:
            if horizontal_crs(effective_in).is_geographic:
                raise ValueError(
                    "Could not derive a projected output CRS from the "
                    f"geographic input CRS {effective_in} — pass epsg_out"
                )
            logger.warning(
                "Could not auto-derive a UTM output CRS. "
                "Data will not be reprojected. Specify 'epsg_out' explicitly to force reprojection."
            )

    logger.info(
        "GML job: %d file(s), output=%s, epsg_in=%s (detected=%s), epsg_out=%s",
        len(files), output, crs_in, detected, epsg_out,
    )

    config.setdefault("job", "gml")

    scene = SceneBuilder()
    for f in files:
        try:
            scene.sources.add("gml", f, origin="user")
        except OSError as exc:
            logger.warning("Could not hash GML input '%s': %s", f, exc)
    scene.import_buildings("gml", files=files, crs=effective_in)
    if effective_in is not None or epsg_out is not None:
        scene.set_crs(effective_in or epsg_out, epsg_out)

    from ..exporters.s2_tiling import configure_s2_download, is_s2_tiledusd
    if is_s2_tiledusd(config):
        download_bounds = configure_s2_download(
            config, scene.building_bounds_geographic(),
        )
        scene.set_download_extent(*download_bounds)

    veg_source = config.get("vegetation_source", "geojson")
    osm_file = config.get("osm_file")
    procedural = veg_source == "procedural"
    if procedural or config.get("publish_map_osm", True):
        output_dir = Path(output).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        staged = _stage_map_osm(scene, osm_file, output_dir, required=procedural)
        if staged is not None:
            osm_path, osm_origin, wgs_bounds = staged
            logger.info("Map OSM data (%s): %s", osm_origin, osm_path)
            if procedural:
                scene.osm_file = str(osm_path)
            try:
                scene.sources.add("osm", osm_path, origin=osm_origin, ref=str(wgs_bounds))
            except OSError as exc:
                logger.warning("Could not hash OSM file '%s': %s", osm_path, exc)
    elif osm_file:
        logger.warning(
            "Ignoring osm_file=%s because publish_map_osm is false and "
            "vegetation_source=%r does not use OSM.",
            osm_file, veg_source,
        )

    explicit_ground_source = ground_source is not None
    if explicit_ground_source and ground_source != "gml":
        scene.terrain = None
    else:
        scene.import_terrain("gml", files=files, crs=effective_in)

    if explicit_ground_source:
        if ground_source == "gml":
            if scene.terrain is not None and scene.terrain.is_empty:
                scene.terrain = None
        elif ground_source == "geotiff":
            _import_geotiff_terrain(scene, config)
        elif ground_source == "terrarium":
            terrarium_bounds = expand_bounds_m(
                scene.download_extent, terrain_fetch_margin,
            )
            _import_terrarium_terrain(scene, config, terrarium_bounds)
        elif ground_source == "srtm":
            srtm_bounds = expand_bounds_m(
                scene.download_extent, terrain_fetch_margin,
            )
            _import_srtm_terrain(scene, config, srtm_bounds)
    elif scene.terrain is not None and scene.terrain.is_empty:
        if include_elevation:
            logger.warning(
                "No terrain found in GML files, falling back to Terrarium terrain"
            )
            terrarium_bounds = expand_bounds_m(
                scene.download_extent, terrain_fetch_margin,
            )
            _import_terrarium_terrain(scene, config, terrarium_bounds)
        else:
            logger.info(
                "No terrain found in GML files and include_elevation is false; "
                "continuing with synthetic ground generation."
            )
            scene.terrain = None

    run_pipeline(scene, config, output)


def _stage_map_osm(
    scene: SceneBuilder,
    osm_file: str | None,
    output_dir: Path,
    required: bool,
) -> tuple[Path, str, tuple[float, float, float, float]] | None:
    """Stage the OSM data for the map extent as ``output_dir/map.osm``.

    The file ships with the map bundle: the simulator clips its SUMO road
    network for every spawn zone from it, so a simulation on this map never
    queries Overpass. A user-supplied ``osm_file`` is clipped into place;
    otherwise the extent is downloaded once. Procedural vegetation reads the
    file as well (``required``), in which case failing to obtain it aborts
    the job; otherwise the map is still built without it and the simulator
    fetches the data itself.

    Returns ``(path, origin, extent)`` or None when the file was not staged.
    """
    try:
        wgs_bounds = scene.download_extent
        if osm_file:
            return prepare_user_osm(osm_file, wgs_bounds, output_dir), "user", wgs_bounds
        from ..utils import bb_area
        area_km2 = bb_area(wgs_bounds[0], wgs_bounds[2], wgs_bounds[1], wgs_bounds[3])
        if area_km2 > _MAX_MAP_OSM_AREA_KM2:
            raise RuntimeError(
                f"Overpass download_extent is too large ({area_km2:.1f} km^2 > "
                f"{_MAX_MAP_OSM_AREA_KM2}). Provide --osm_file, or use --clip true."
            )
        osm_path = OverpassDownloader(cache=True).download(wgs_bounds, output_dir / "map.osm")
        return osm_path, "overpass", wgs_bounds
    except Exception as exc:  # noqa: BLE001 - optional step, any failure is reported
        if required:
            raise
        logger.warning(
            "map.osm not written (%s); the simulator will fetch OSM data for this map itself.",
            exc,
        )
        return None


def _import_geotiff_terrain(scene: SceneBuilder, config: dict):
    """Import terrain from a user GeoTIFF path onto *scene*."""
    geotiff_path = config.get("terrain_geotiff_path")
    if not geotiff_path:
        raise RuntimeError("ground_source=geotiff requires 'terrain_geotiff_path'.")
    source_crs = f"EPSG:{config['terrain_epsg']}" if config.get("terrain_epsg") else None
    try:
        scene.sources.add("terrain", geotiff_path, origin="user")
    except OSError as exc:
        logger.warning("Could not hash terrain GeoTIFF '%s': %s", geotiff_path, exc)
    scene.import_terrain(
        "geotiff",
        files=[geotiff_path],
        max_resolution=config.get("terrain_max_resolution"),
        source_crs=source_crs,
    )


def _import_terrarium_terrain(scene: SceneBuilder, config: dict, bounds):
    """Import Terrarium terrain for *bounds* and set EGM96 vertical datum."""
    scene.import_terrain(
        "terrarium",
        bounds=bounds,
        zoom=config.get("terrain_zoom", 12),
        max_resolution=config.get("terrain_max_resolution"),
    )
    scene.set_vertical_datum("egm96")


def _import_srtm_terrain(scene: SceneBuilder, config: dict, bounds):
    """Import SRTM terrain for *bounds* and set EGM96 vertical datum."""
    scene.import_terrain(
        "srtm",
        bounds=bounds,
        max_resolution=config.get("terrain_max_resolution"),
    )
    scene.set_vertical_datum("egm96")


def _build_parser():
    """Build the argparse parser for a standalone GML job."""
    import argparse

    p = argparse.ArgumentParser(description="Run GML SceneBuilder job directly")
    p.add_argument("--output", required=True)
    p.add_argument("--input_files", nargs="+", required=True)
    p.add_argument(
        "--epsg_in",
        help="Input CRS: EPSG code, EPSG:code, or PROJ string",
    )
    p.add_argument(
        "--epsg_out",
        help="Output CRS: EPSG code, EPSG:code, or PROJ string",
    )
    p.add_argument("--include_elevation", type=parse_bool)
    p.add_argument(
        "--osm_file",
        help="Path to a .osm or .pbf file; skips Overpass for procedural vegetation",
    )
    build_shared_parser(p, skip=frozenset({"export_formats"}))
    return p


def main(argv: list[str] | None = None) -> int:
    """Parse CLI args and run a CityGML job; return 0 on success, 1 on failure."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = cli_config_from_args(args, "gml")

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

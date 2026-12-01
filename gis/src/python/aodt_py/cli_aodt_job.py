# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI: SceneBuilder job runner (YAML or flag-based) for OSM/GML/USD.

Accepts a YAML string as a single argument, validates it against a strict
per-job schema, and runs the appropriate SceneBuilder pipeline.

Usage:
    aodt-job '<yaml string>'
    aodt-job --job osm --output /tmp/out.usd --coords minLon minLat maxLon maxLat
    aodt-job --job gml --output /tmp/out.usd --input_files a.gml b.gml --epsg_in 6697
    aodt-job --job usd --output /tmp/out.usd --files input.usd

    # --dir mode: derive all output paths from a single root directory
    aodt-job --job osm --dir /tmp/myproject --name golden --coords ...
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings

import yaml

from .jobs.common import (
    ALL_SHARED_PARAMS,
    VALID_EXPORT_FORMATS,
    add_params_to_parser,
    parse_bool,
    parse_export_formats,
)
from .jobs.registry import VALID_JOB_TYPES, run_job, validate_job_config

logger = logging.getLogger("aodt-job")

_DIR_DEFAULT_FORMATS = sorted(VALID_EXPORT_FORMATS - {"usd"})


def _resolve_dir_layout(config: dict) -> None:
    """Populate output paths from --dir/--name when --dir is given.

    Layout:
        <dir>/sim/<name>.usd                   (--output, used as intermediate for Cesium)
        <dir>/sim/master.usd                   (--tiledusd_output)
        <dir>/sim/vegetation.geojson           (--vegetation_geojson_output)
        <dir>/viz/tiles/                       (--cesium3dtiles_output)
        <dir>/viz/terrain/                     (--quantizedmesh_output)

    Individual flags override the derived path.  If --export is not
    given, tiled-usd + cesium3dtiles + quantizedmesh are enabled
    (single USD is opt-in via --export).  When tiled-usd is enabled
    without an explicit mode, default to num_tiles=1.
    """
    
    root = config.pop("dir")
    name = config.pop("name", "scene")

    sim_dir = os.path.join(root, "sim")
    viz_dir = os.path.join(root, "viz")

    defaults = {
        "output":                    os.path.join(sim_dir, f"{name}.usd"),
        "tiledusd_output":           os.path.join(sim_dir, "master.usd"),
        "vegetation_geojson_output": os.path.join(sim_dir, "vegetation.geojson"),
        "cesium3dtiles_output":      os.path.join(viz_dir, "tiles"),
        "quantizedmesh_output":      os.path.join(viz_dir, "terrain"),
    }

    for key, path in defaults.items():
        config.setdefault(key, path)

    if "export_formats" not in config:
        config["export_formats"] = list(_DIR_DEFAULT_FORMATS)

    if "tiled-usd" in config.get("export_formats", []):
        config.setdefault("tiledusd_mode", "num_tiles")
        if config.get("tiledusd_mode") == "num_tiles":
            config.setdefault("tiledusd_num_tiles", 1)

    os.makedirs(sim_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)

    logger.info("--dir layout under %s (name=%s):", root, name)
    logger.info("  sim:  %s", sim_dir)
    logger.info("  viz:  %s", viz_dir)


def _build_flag_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for ``aodt-job`` CLI flags."""
    p = argparse.ArgumentParser(description="Run AODT SceneBuilder job")
    p.add_argument("--job", choices=VALID_JOB_TYPES, required=True)
    p.add_argument("--output", help="Output USD path (required unless --dir is given)")

    p.add_argument(
        "--dir",
        help="Root output directory; derives all output paths automatically. "
             "See --name for the USD filename stem.",
    )
    p.add_argument(
        "--name",
        help="Scene name used for the USD filename when --dir is given [default: scene]",
    )

    p.add_argument(
        "--coords", nargs=4, type=float,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        help="OSM bounds",
    )
    p.add_argument("--input_files", nargs="+", help="GML input files")
    p.add_argument(
        "--epsg_in",
        help="Input CRS (GML): EPSG code, EPSG:code, or PROJ string",
    )
    p.add_argument(
        "--epsg_out",
        help="Output CRS (GML): EPSG code, EPSG:code, or PROJ string",
    )
    p.add_argument("--include_elevation", type=parse_bool,
                   help="Fetch elevation data for terrain")
    p.add_argument(
        "--osm_file",
        help="Path to a .osm or .pbf file; skips Overpass",
    )

    p.add_argument("--files", nargs="+", help="Input USD file(s)")
    p.add_argument("--terrain_included", type=parse_bool,
                   help="Whether input USD contains terrain meshes [default: true]")
    p.add_argument("--crs", help="CRS override (EPSG code, EPSG:code, or PROJ string)")
    p.add_argument("--lat", type=float, help="Anchor latitude override")
    p.add_argument("--lon", type=float, help="Anchor longitude override")

    add_params_to_parser(p, ALL_SHARED_PARAMS, skip=frozenset({"export_formats"}))
    p.add_argument(
        "--export", dest="export_formats", nargs="+", default=None,
        help="Export formats (space/comma separated), e.g. --export usd,cesium3dtiles",
    )
    return p


def _parse_flags_to_config(argv: list[str]) -> dict:
    """Parse *argv* into a job config dict, resolving ``--dir`` layout."""
    parser = _build_flag_parser()
    ns = parser.parse_args(argv)
    config = {k: v for k, v in vars(ns).items() if v is not None}
    if "export_formats" in config:
        config["export_formats"] = parse_export_formats(config["export_formats"])

    if "dir" in config:
        _resolve_dir_layout(config)

    if "output" not in config:
        parser.error("--output is required (or use --dir to derive all paths)")

    if config["job"] == "osm" and "coords" not in config:
        parser.error("--coords is required when --job osm")
    if config["job"] == "gml" and "input_files" not in config:
        parser.error("--input_files is required when --job gml")
    if config["job"] == "usd" and "files" not in config:
        parser.error("--files is required when --job usd")
    return config


def _validate(config: dict) -> list[str]:
    """Return validation errors for *config* (empty if valid)."""
    return validate_job_config(config)


def main():
    """CLI entry point for ``aodt-job`` (YAML or argparse GIS jobs)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    warnings.filterwarnings(
        "ignore",
        message="You will likely lose important projection",
        category=UserWarning,
    )

    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        raw = sys.argv[1]
        try:
            config = yaml.safe_load(raw)
        except yaml.YAMLError as e:
            logger.error("Malformed YAML:\n  %s", e)
            raise SystemExit(1)
        if not isinstance(config, dict):
            logger.error("YAML input must be a key-value mapping, got %s", type(config).__name__)
            raise SystemExit(1)
    else:
        config = _parse_flags_to_config(sys.argv[1:])

    errors = _validate(config)
    if errors:
        logger.error("Job config validation failed with %d error(s):", len(errors))
        for err in errors:
            logger.error("  - %s", err)
        raise SystemExit(1)

    job_type = config["job"]
    logger.info("=== AODT JOB: %s ===", job_type.upper())

    try:
        run_job(config)
    except Exception as e:
        logger.error("Job failed: %s", e)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

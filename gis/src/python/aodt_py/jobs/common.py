# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared GIS job parameter schema, validation, and pipeline runner."""

from __future__ import annotations

import argparse
import logging
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ..scene_builder import SceneBuilder

logger = logging.getLogger("aodt-job")

_SENTINEL = object()


@dataclass(frozen=True)
class Param:
    """Typed job-config field: type, default, constraints, and CLI help."""

    type_: type | tuple[type, ...]
    default: Any = _SENTINEL
    nonneg: bool = False
    required: bool = False
    description: str = ""
    choices: tuple | None = None

    @property
    def has_default(self) -> bool:
        """True when this field has an explicit default (not the unset sentinel)."""
        return self.default is not _SENTINEL

    @property
    def cli_type(self):
        """Return the argparse type converter for this field, or ``None`` for string/list."""
        if self.type_ is bool:
            return parse_bool
        if self.type_ is int:
            return int
        if self.type_ is float or self.type_ == (int, float):
            return float
        return None


HARMONIZE_PARAMS: dict[str, Param] = {
    "terraform":                   Param(bool, False,
                                         description="Merge building footprints into terrain mesh"),
    "pad_radius":                  Param((int, float), 8.0, nonneg=True,
                                         description="Building footprint padding radius (m)"),
    "pre_tessellation_length":     Param((int, float), 4.0, nonneg=True,
                                         description="Target edge length for pre-harmonize tessellation (m)"),
    "pre_smooth_terrain":          Param(bool, True,
                                         description="Smooth terrain before terraforming"),
    "pre_smooth_iters":            Param(int, 2, nonneg=True,
                                         description="Number of pre-smooth iterations"),
    "pre_smooth_lambda":           Param((int, float), 0.5,
                                         description="Smoothing lambda for pre-smooth pass"),
    "terraform_smooth":            Param(bool, True,
                                         description="Smooth terrain after terraforming"),
    "terraform_smooth_iters":      Param(int, 8, nonneg=True,
                                         description="Number of post-terraform smooth iterations"),
    "terraform_smooth_lambda":     Param((int, float), 0.6,
                                         description="Smoothing lambda for post-terraform pass"),
    "terraform_smooth_radius":     Param((int, float), 0.0, nonneg=True,
                                         description="Smooth radius in metres (0 = global)"),
    "building_base_method":        Param(str, "max",
                                         description="How to set building base height",
                                         choices=("min", "max", "average", "top10", "bottom10")),
    "base_merge_distance":         Param((int, float), 175.0, nonneg=True,
                                         description="Distance threshold for merging nearby building bases (m)"),
    "base_influence_radius":       Param((int, float), 140.0, nonneg=True,
                                         description="Radius of influence for base height blending (m)"),
    "base_influence_sigma":        Param((int, float), 80.0, nonneg=True,
                                         description="Gaussian sigma for base height blending (m)"),
    "base_smooth_iters":           Param(int, 1, nonneg=True,
                                         description="Number of base-height smoothing iterations"),
    "adaptive_bands":              Param(bool, False,
                                         description="Use adaptive near/far tessellation bands"),
    "near_radius":                 Param((int, float), 1.5, nonneg=True,
                                         description="Near-band radius (m)"),
    "near_tessellation_threshold": Param((int, float), 5.0, nonneg=True,
                                         description="Edge-length threshold for near-band tessellation (m)"),
    "far_tessellation_threshold":  Param((int, float), 100.0, nonneg=True,
                                         description="Edge-length threshold for far-band tessellation (m)"),
    "ground_buildings":            Param(str, "auto",
                                         description="Snap building bases to terrain (auto/always: all "
                                                     "buildings; never: keep source heights)",
                                         choices=("auto", "always", "never")),
}

MOBILITY_PARAMS: dict[str, Param] = {
    "rough":             Param(bool, True,
                               description="Generate rough mobility mesh"),
    "reverse_cut":       Param(bool, False,
                               description="Reverse cut direction for mobility mesh"),
    "remove_narrow_tri": Param(bool, False,
                               description="Remove narrow triangles from mobility mesh"),
}

PIPELINE_PARAMS: dict[str, Param] = {
    "disable_interiors":          Param(bool, False,
                                        description="Skip interior floor-slice generation"),
    "disable_mobility":           Param(bool, True,
                                        description="Skip mobility-domain mesh generation "
                                                    "(default: True; set to false to emit "
                                                    "/World/mobility_domain for AODT sim)"),
    "vegetation_file":            Param(str,
                                        description="GeoJSON or CSV file with vegetation points"),
    "vegetation_source":          Param(str, "geojson",
                                        description="Vegetation source method",
                                        choices=("geojson", "csv", "procedural")),
    "vegetation_crs":             Param(str,
                                        description="Source CRS for vegetation_file (default EPSG:4326)"),
    "vegetation_density":         Param((int, float), 50.0, nonneg=True,
                                        description="Trees per hectare for procedural vegetation"),
    "vegetation_scale_min":       Param((int, float), 0.8, nonneg=True,
                                        description="Minimum random scale for procedural vegetation"),
    "vegetation_scale_max":       Param((int, float), 1.2, nonneg=True,
                                        description="Maximum random scale for procedural vegetation"),
    "vegetation_seed":            Param(int,
                                        description="Random seed for deterministic procedural vegetation"),
    "vegetation_no_overlap":      Param(bool, True,
                                        description="Shrink/remove trees to prevent canopy overlaps"),
    "vegetation_geojson_output":  Param(str,
                                        description="Output path for vegetation GeoJSON export"),
    "debug":                      Param(bool, False,
                                        description="Write debug artifacts (exclusion zones, water cache files)"),
}

TERRAIN_SOURCE_PARAMS: dict[str, Param] = {
    "terrain_clip_margin":    Param((int, float), 200.0, nonneg=True,
                                    description="Terrain clipping margin (m)"),
    "terrain_geotiff_path":   Param(str,
                                    description="Path to GeoTIFF DEM file"),
    "terrain_zoom":           Param(int, 12, nonneg=True,
                                    description="Terrarium tile zoom level"),
    "terrain_max_resolution": Param((int, float),
                                    description="Maximum terrain mesh resolution (m)"),
    "terrain_epsg":           Param(int,
                                    description="Source EPSG code for GeoTIFF terrain"),
    "ground_source":          Param(str,
                                    description="Terrain source override "
                                                "(default: terrarium for OSM "
                                                "jobs; GML's own TIN with "
                                                "Terrarium fallback for GML "
                                                "jobs)",
                                    choices=("gml", "geotiff", "terrarium", "srtm")),
    "vertical_datum":         Param(str,
                                    description="Vertical datum of source elevation data "
                                    "('egm96', 'egm2008', 'ellipsoid', or geoid grid path). "
                                    "Auto-detected for Terrarium; set explicitly for "
                                    "user-provided GeoTIFF or GML terrain."),
}

EXPORT_PARAMS: dict[str, Param] = {
    "export_formats":              Param(list,
                                         description="Output formats: usd, cesium3dtiles, quantizedmesh, tiled-usd"),
    "tiledusd_output":             Param(str,
                                         description="Output path for tiled USD master stage"),
    "tiledusd_mode":               Param(str,
                                         description="Tiled USD partitioning mode",
                                         choices=("tile_size", "num_tiles", "s2")),
    "tiledusd_num_tiles":          Param(int, nonneg=True,
                                         description="Number of spatial tiles (required when tiledusd_mode=num_tiles)"),
    "tiledusd_tile_size":          Param((int, float), nonneg=True,
                                         description="Tile size in meters (required when tiledusd_mode=tile_size)"),
    "tiledusd_s2_level":           Param(int, nonneg=True,
                                         description="S2 cell level (required when tiledusd_mode=s2)"),
    "clip":                        Param(bool, True,
                                         description="S2 only: clip download/meshes to interest "
                                                     "(true), or fetch/fill whole covering cells "
                                                     "(false)"),
    "cesium3dtiles_output":        Param(str,
                                         description="Output directory for Cesium 3D Tiles"),
    "cesium3dtiles_split_layers":  Param(bool, True,
                                         description="Split buildings/terrain into separate tile layers"),
    "cesium3dtiles_b3dm":          Param(bool, False,
                                         description="Convert GLB tiles to B3DM format"),
    "cesium3dtiles_draco":         Param(bool, True,
                                         description="Apply Draco mesh compression to GLB tiles "
                                                     "(requires b3dm=false). Auto-enabled when "
                                                     "b3dm=false and this flag is not set "
                                                     "explicitly."),
    "cesium3dtiles_gzip":          Param(bool, True,
                                         description="Gzip-compress tile payloads for static "
                                                     "hosting (default: true). The hosting "
                                                     "layer must set Content-Encoding: gzip "
                                                     "on each object for transparent "
                                                     "decompression; pass false if you serve "
                                                     "tiles from somewhere that does not."),
    "cesium3dtiles_chunk_size":    Param((int, float),
                                         description="Chunk size in meters for spatial partitioning (omit to disable)"),
    "cesium3dtiles_mago_jar":      Param(str, "/opt/mago-3d-tiler.jar",
                                         description="Path to mago-3d-tiler JAR"),
    "cesium3dtiles_veg_instanced": Param(bool, True,
                                         description="Use GPU instancing for vegetation tiles (faster, smaller). "
                                                     "Set false to fall back to baked mesh tiles."),
    "cesium3dtiles_max_lod":       Param(int, 0, nonneg=True,
                                         description="Maximum LOD depth for mago-3d-tiler (0 = single level, "
                                                     "no duplicate geometry)"),
    "quantizedmesh_output":        Param(str,
                                         description="Output directory for quantized-mesh terrain tiles"),
    "quantizedmesh_max_depth":     Param(int, 14, nonneg=True,
                                         description="Maximum tile tree depth for quantized-mesh"),
    "quantizedmesh_terrain_padding": Param((int, float), 2000, nonneg=True,
                                           description="Extra terrain padding for quantized-mesh (m, max 3000) "
                                           "[default: 2000]"),
    "scene_units":                   Param(str, "cm",
                                           description="Scene linear units: 'cm' or 'm'",
                                           choices=("cm", "m")),
}

ALL_SHARED_PARAMS: dict[str, Param] = {
    **HARMONIZE_PARAMS,
    **MOBILITY_PARAMS,
    **PIPELINE_PARAMS,
    **TERRAIN_SOURCE_PARAMS,
    **EXPORT_PARAMS,
}

VALID_EXPORT_FORMATS = {"usd", "tiled-usd", "cesium3dtiles", "quantizedmesh"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_params(config: dict[str, Any], params: dict[str, Param]) -> dict[str, Any]:
    """Return values for *params* from *config*, filling defaults where omitted."""
    resolved = {}
    for name, p in params.items():
        if name in config:
            resolved[name] = config[name]
        elif p.has_default:
            resolved[name] = p.default
    return resolved


def build_schema(params: dict[str, Param]) -> dict[str, tuple[Any, bool]]:
    """Build a ``{name: (type, required)}`` schema from a param map."""
    return {name: (p.type_, p.required) for name, p in params.items()}


def add_params_to_parser(
    parser: argparse.ArgumentParser,
    params: dict[str, Param],
    *,
    skip: frozenset[str] = frozenset(),
) -> None:
    """Add ``--name`` CLI arguments for *params* onto *parser*, omitting names in *skip*."""
    for name, p in params.items():
        if name in skip:
            continue
        cli_type = p.cli_type
        kwargs: dict[str, Any] = {}
        if cli_type is not None:
            kwargs["type"] = cli_type
        if p.description:
            help_text = p.description
            if p.choices:
                help_text += f" ({', '.join(str(c) for c in p.choices)})"
            if p.has_default:
                help_text += f" [default: {p.default}]"
            kwargs["help"] = help_text
        parser.add_argument(f"--{name}", **kwargs)


def parse_bool(value: str) -> bool:
    """argparse type converter that parses a boolean from a CLI string."""
    v = str(value).strip().lower()
    if v in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if v in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_export_formats(values: list[str]) -> list[str]:
    """Normalize space- and comma-separated export format names into a lowercase list."""
    formats: list[str] = []
    for raw in values:
        for part in str(raw).split(","):
            v = part.strip().lower()
            if v:
                formats.append(v)
    return formats



# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def is_finite_number(value: Any) -> bool:
    """True for a non-bool int/float that is not NaN or Inf."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _matches_type(value: Any, expected_type: Any) -> bool:
    """Like isinstance, but bool is only valid when the schema asks for bool."""
    if isinstance(value, bool):
        if expected_type is bool:
            return True
        types = expected_type if isinstance(expected_type, tuple) else (expected_type,)
        return bool in types
    return isinstance(value, expected_type)


def _is_numeric_schema_type(expected_type: Any) -> bool:
    return expected_type in (int, float) or expected_type == (int, float)


def validate_against_schema(
    config: dict[str, Any],
    schema: dict[str, tuple[Any, bool]],
    job_type: str,
) -> list[str]:
    """Return unknown-field, missing-required, and type-mismatch errors for *config*."""
    errors: list[str] = []

    for key in config:
        if key not in schema:
            errors.append(f"Unknown field '{key}' for job type '{job_type}'")

    for field, (expected_type, required) in schema.items():
        if field not in config:
            if required:
                errors.append(f"Missing required field: '{field}'")
            continue
        value = config[field]
        if not _matches_type(value, expected_type):
            type_name = (
                " or ".join(t.__name__ for t in expected_type)
                if isinstance(expected_type, tuple)
                else expected_type.__name__
            )
            errors.append(
                f"Field '{field}' must be {type_name}, got {type(value).__name__}"
            )
    return errors


def validate_shared_constraints(config: dict[str, Any], errors: list[str]) -> None:
    """Append shared-param constraint errors (nonneg, finite, choices, export deps) to *errors*."""
    for name, p in ALL_SHARED_PARAMS.items():
        if name not in config:
            continue
        value = config[name]
        if not _matches_type(value, p.type_):
            continue
        if _is_numeric_schema_type(p.type_):
            if not is_finite_number(value):
                errors.append(f"'{name}' must be a finite number, got {value}")
                continue
            if p.nonneg and value < 0:
                errors.append(f"'{name}' must be >= 0, got {value}")
        if p.choices is not None and value not in p.choices:
            errors.append(
                f"'{name}' must be one of {sorted(p.choices)}, got '{value}'"
            )

    # A DEM provider is only consulted when elevation is enabled; asking for
    # one while explicitly disabling elevation is contradictory, so fail
    # loudly instead of silently emitting a flat scene or fetching a DEM.
    ground_source = config.get("ground_source")
    if (
        ground_source not in (None, "gml")
        and "include_elevation" in config
        and not config["include_elevation"]
    ):
        errors.append(
            f"'ground_source' = {ground_source!r} requires include_elevation=true; "
            "omit ground_source for a flat scene"
        )

    if "export_formats" in config:
        formats = config["export_formats"]
        if not isinstance(formats, list):
            pass
        elif not all(isinstance(x, str) for x in formats):
            errors.append("'export_formats' entries must all be strings")
        else:
            bad = [x for x in formats if x not in VALID_EXPORT_FORMATS]
            if bad:
                errors.append(
                    f"'export_formats' contains unsupported values {bad}; "
                    f"supported={sorted(VALID_EXPORT_FORMATS)}"
                )
            if "cesium3dtiles" in formats and "cesium3dtiles_output" not in config:
                errors.append(
                    "'cesium3dtiles_output' is required when export_formats includes 'cesium3dtiles'"
                )
            if "tiled-usd" in formats and "tiledusd_output" not in config:
                errors.append(
                    "'tiledusd_output' is required when export_formats includes 'tiled-usd'"
                )
            if "tiled-usd" in formats:
                mode = config.get("tiledusd_mode")
                if mode is None:
                    errors.append(
                        "'tiledusd_mode' is required when export_formats includes "
                        "'tiled-usd' (tile_size, num_tiles, or s2)"
                    )
                elif mode == "tile_size":
                    if config.get("tiledusd_tile_size") is None:
                        errors.append(
                            "'tiledusd_tile_size' is required when tiledusd_mode=tile_size"
                        )
                elif mode == "num_tiles":
                    if config.get("tiledusd_num_tiles") is None:
                        errors.append(
                            "'tiledusd_num_tiles' is required when tiledusd_mode=num_tiles"
                        )
                elif mode == "s2":
                    if config.get("tiledusd_s2_level") is None:
                        errors.append(
                            "'tiledusd_s2_level' is required when tiledusd_mode=s2"
                        )
            if "quantizedmesh" in formats and "quantizedmesh_output" not in config:
                errors.append(
                    "'quantizedmesh_output' is required when export_formats includes 'quantizedmesh'"
                )


# ---------------------------------------------------------------------------
# Shared pipeline tail (harmonize → interiors → mobility → ground patches → export)
# ---------------------------------------------------------------------------

def run_pipeline(
    scene: "SceneBuilder",
    config: dict[str, Any],
    output: str,
    *,
    skip_clip: bool = False,
) -> None:
    """Run the shared tail after import.

    Vegetation, validate, normalize, harmonize, interiors, mobility, ground
    patches, and export.
    """
    terrain_clip_margin = resolve_params(config, TERRAIN_SOURCE_PARAMS).get("terrain_clip_margin")
    disable_interiors = config.get("disable_interiors", False)
    ep_early = resolve_params(config, EXPORT_PARAMS)
    qm_padding = min(float(ep_early.get("quantizedmesh_terrain_padding", 2000)), 3000.0)

    scene.debug = config.get("debug", False)

    veg_source = config.get("vegetation_source", "geojson")
    veg_file = config.get("vegetation_file")
    if veg_source == "procedural":
        veg_kwargs: dict = {
            "density": config.get("vegetation_density", 50.0),
            "scale_min": config.get("vegetation_scale_min", 0.8),
            "scale_max": config.get("vegetation_scale_max", 1.2),
            "enforce_no_overlap": config.get("vegetation_no_overlap", True),
        }
        if config.get("vegetation_seed") is not None:
            veg_kwargs["seed"] = config["vegetation_seed"]
        scene.import_vegetation("procedural", **veg_kwargs)
    elif veg_file:
        if veg_source not in ("geojson", "csv"):
            raise ValueError(
                f"vegetation_file requires vegetation_source 'geojson' or 'csv', "
                f"got {veg_source!r}"
            )
        try:
            scene.sources.add("vegetation", veg_file, origin="user")
        except OSError as exc:
            logger.warning("Could not hash vegetation_file '%s': %s", veg_file, exc)
        veg_kwargs: dict = {"file": veg_file}
        if config.get("vegetation_crs"):
            veg_kwargs["source_crs"] = config["vegetation_crs"]
        scene.import_vegetation(veg_source, **veg_kwargs)

    config_vdatum = config.get("vertical_datum")
    if config_vdatum is not None:
        scene.set_vertical_datum(config_vdatum)

    scene.validate()
    scene.normalize(skip_clip=skip_clip, terrain_clip_margin=terrain_clip_margin,
                    qm_terrain_padding=qm_padding)
    scene.harmonize(**resolve_params(config, HARMONIZE_PARAMS))
    scene.clean_building_shells()

    if scene.vegetation is not None and not scene.vegetation.is_empty:
        scene.place_vegetation_on_terrain()

    if not disable_interiors:
        scene.build_interiors()

    if not config.get("disable_mobility", True):
        scene.generate_mobility(**resolve_params(config, MOBILITY_PARAMS))
    else:
        logger.debug("Mobility-domain generation skipped (disable_mobility=true)")
    scene.build_ground_patches()
    scene.compute_global_hashes()

    scene_units = config.get("scene_units", "cm")
    scene.set_units(scene_units)

    veg_geojson_out = config.get("vegetation_geojson_output")
    if veg_geojson_out and scene.vegetation is not None:
        from ..exporters.vegetation_geojson_exporter import export_vegetation_geojson
        export_vegetation_geojson(scene, veg_geojson_out)

    from ..input_hash import compute_input_hash, INPUT_HASH_RECIPE
    job_name = config.get("job", "unknown")
    try:
        input_hash, input_manifest = compute_input_hash(job_name, config, scene.sources)
        logger.info("Input hash (%s): %s", INPUT_HASH_RECIPE, input_hash)
    except Exception as exc:
        logger.warning("Could not compute input hash: %s", exc)
        input_hash, input_manifest = None, None

    ep = resolve_params(config, EXPORT_PARAMS)
    export_formats = [f.lower() for f in ep.get("export_formats", ["usd"])]
    needs_tiled_usd = "tiled-usd" in export_formats
    needs_cesium = "cesium3dtiles" in export_formats
    needs_quantizedmesh = "quantizedmesh" in export_formats
    keep_usd = "usd" in export_formats
    temp_dir = None
    source_usd = output
    if needs_cesium and not keep_usd:
        temp_dir = tempfile.mkdtemp(prefix="aodt_cesium_")
        source_usd = os.path.join(temp_dir, "intermediate.usd")

    export_extra: dict = {}
    if input_hash is not None:
        export_extra["input_hash"] = input_hash
        export_extra["input_hash_recipe"] = INPUT_HASH_RECIPE
        export_extra["input_manifest"] = input_manifest

    try:
        if keep_usd or needs_cesium:
            scene.export(source_usd, units=scene_units, fmt="usd", pipeline_params=str(config),
                         **export_extra)
        if needs_tiled_usd:
            tiled_kwargs: dict = {
                "units": scene_units,
                "fmt": "tiled-usd",
                "pipeline_params": str(config),
                "mode": ep["tiledusd_mode"],
                **export_extra,
            }
            mode = ep["tiledusd_mode"]
            if mode == "tile_size":
                tiled_kwargs["tile_size"] = float(ep["tiledusd_tile_size"])
            elif mode == "num_tiles":
                tiled_kwargs["num_tiles"] = int(ep["tiledusd_num_tiles"])
            elif mode == "s2":
                tiled_kwargs["s2_level"] = int(ep["tiledusd_s2_level"])
                tiled_kwargs["s2_clip"] = bool(ep.get("clip", True))
                interest = config.get("s2_interest_wgs84")
                if interest is not None:
                    tiled_kwargs["s2_interest_wgs84"] = interest
                cell_ids = config.get("s2_cell_ids")
                if cell_ids is not None:
                    tiled_kwargs["s2_cell_ids"] = cell_ids
            else:
                raise ValueError(f"Unknown tiledusd_mode: {mode!r}")
            scene.export(ep["tiledusd_output"], **tiled_kwargs)
        if needs_cesium:
            chunk_size_val = ep.get("cesium3dtiles_chunk_size")
            b3dm = ep.get("cesium3dtiles_b3dm", False)
            draco = ep.get("cesium3dtiles_draco", True)
            if b3dm and draco:
                if "cesium3dtiles_draco" in config:
                    logger.warning(
                        "cesium3dtiles_draco=True ignored because "
                        "cesium3dtiles_b3dm=True (Draco requires raw glTF)."
                    )
                draco = False
            scene.export(
                ep["cesium3dtiles_output"],
                fmt="cesium3dtiles",
                source_usd=source_usd,
                split_layers=ep.get("cesium3dtiles_split_layers", True),
                b3dm=b3dm,
                draco=draco,
                gzip=ep.get("cesium3dtiles_gzip", True),
                mago_jar=ep.get("cesium3dtiles_mago_jar", "/opt/mago-3d-tiler.jar"),
                chunk_size=float(chunk_size_val) if chunk_size_val is not None else None,
                veg_instanced=ep.get("cesium3dtiles_veg_instanced", True),
                max_lod=ep.get("cesium3dtiles_max_lod", 0),
            )
        if needs_quantizedmesh:
            scene.export(
                ep["quantizedmesh_output"],
                fmt="quantizedmesh",
                max_depth=ep.get("quantizedmesh_max_depth", 14),
            )
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)

    from ..cesium3dtiles import flush_diagnostic_report
    flush_diagnostic_report()

    logger.info("Done: %s", output)


# ---------------------------------------------------------------------------
# Shared CLI builder
# ---------------------------------------------------------------------------

def build_shared_parser(
    parser: argparse.ArgumentParser,
    *,
    skip: frozenset[str] = frozenset(),
) -> None:
    """Add all shared GIS job flags (and ``--export``) to *parser*."""
    add_params_to_parser(parser, ALL_SHARED_PARAMS, skip=skip)
    parser.add_argument(
        "--export",
        dest="export_formats",
        nargs="+",
        default=None,
        help="Export formats (space/comma separated), e.g. --export usd,cesium3dtiles",
    )


def cli_config_from_args(args: argparse.Namespace, job_type: str) -> dict[str, Any]:
    """Build a job config dict from parsed CLI args, dropping unset values and tagging *job_type*."""
    config = {k: v for k, v in vars(args).items() if v is not None}
    if "export_formats" in config:
        config["export_formats"] = parse_export_formats(config["export_formats"])
    config["job"] = job_type
    return config

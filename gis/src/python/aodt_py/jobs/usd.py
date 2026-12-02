# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from ..crs import UNKNOWN_VERTICAL_DATUM, normalize_crs
from ..scene_builder import SceneBuilder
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

USD_ONLY_PARAMS: dict[str, Param] = {
    "job":               Param(str, required=True),
    "output":            Param(str, required=True, description="Output path for AODT USD"),
    "files":             Param(list, required=True, description="Input USD file(s)"),
    "terrain_included":  Param(bool, True, description="Whether input contains terrain meshes"),
    "cleanup":           Param(str, "auto",
                               description="Mesh cleanup mode",
                               choices=("auto", "always", "never")),
    "crs":               Param(str, description="CRS override (EPSG code, EPSG:code, or PROJ string)"),
    "lat":               Param(float, description="Anchor latitude override"),
    "lon":               Param(float, description="Anchor longitude override"),
}

USD_SCHEMA = {
    **build_schema(USD_ONLY_PARAMS),
    **build_schema(ALL_SHARED_PARAMS),
}


def _extract_georef_from_usd(
    usd_path: str,
) -> tuple[str | None, float | None, float | None, str | None, float]:
    """Read AODT georef attributes from a USD file.

    Returns ``(crs, lat, lon, vertical_datum, center_z)`` — strings may be
    ``None``; ``center_z`` defaults to ``0.0``.
    """
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        return None, None, None, None, 0.0
    prim = stage.GetPrimAtPath("/World")
    if not prim or not prim.IsValid() or not prim.HasAttribute("asim:crs"):
        fallback = stage.GetPrimAtPath("/World/ground_plane")
        if fallback and fallback.IsValid():
            prim = fallback
    if not prim or not prim.IsValid():
        return None, None, None, None, 0.0

    def _get(attr_name: str):
        return prim.GetAttribute(attr_name).Get() if prim.HasAttribute(attr_name) else None

    center_z = _get("asim:center_z")
    center_z = 0.0 if center_z is None else float(center_z)
    if not math.isfinite(center_z):
        raise ValueError(f"{usd_path}: asim:center_z is not finite ({center_z!r})")
    return (
        _get("asim:crs"), _get("asim:center_lat"), _get("asim:center_lon"),
        _get("asim:vertical_datum"), center_z,
    )


def validate(config: dict[str, Any]) -> list[str]:
    """Validate a USD reprocess job config and return error messages (empty if valid)."""
    errors = validate_against_schema(config, USD_SCHEMA, "usd")

    files = config.get("files")
    if isinstance(files, list):
        if len(files) == 0:
            errors.append("'files' must contain at least one USD path")
        for f in files:
            if not Path(f).exists():
                errors.append(f"USD file not found: {f}")

    crs = config.get("crs")
    if crs is not None:
        try:
            normalize_crs(crs, name="crs")
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))

    validate_shared_constraints(config, errors)
    return errors


def run(config: dict[str, Any]) -> None:
    """Reprocess existing USD files through import and the shared pipeline."""
    files = config["files"]
    output = config["output"]
    terrain_included = config.get("terrain_included", True)
    cleanup = config.get("cleanup", "auto")

    logger.info("USD job: files=%s, output=%s, terrain_included=%s, cleanup=%s",
                files, output, terrain_included, cleanup)

    crs, lat, lon, vdatum, center_z = _extract_georef_from_usd(files[0])
    # The Z offset below is restored on every merged mesh, so every input
    # must carry the same asim:center_z (a missing one counts as 0.0).
    for f in files[1:]:
        other_z = _extract_georef_from_usd(f)[4]
        if other_z != center_z:
            raise ValueError(
                "USD inputs declare different asim:center_z values: "
                f"{files[0]}={center_z!r}, {f}={other_z!r}"
                " — import them separately"
            )

    cli_crs = config.get("crs")
    cli_lat = config.get("lat")
    cli_lon = config.get("lon")
    if cli_crs is not None:
        crs = cli_crs
    if cli_lat is not None:
        lat = cli_lat
    if cli_lon is not None:
        lon = cli_lon

    config.setdefault("job", "usd")

    scene = SceneBuilder()
    for f in files:
        try:
            scene.sources.add("usd", f, origin="user")
        except OSError as exc:
            logger.warning("Could not hash USD input '%s': %s", f, exc)
    scene.import_buildings("usd", files=files, terrain_included=terrain_included,
                           cleanup=cleanup)
    if terrain_included:
        scene.import_terrain("usd", files=files, terrain_included=terrain_included,
                             cleanup=cleanup)

    if center_z:
        logger.info("Restoring Z offset %.3f m from input USD", center_z)
        for layer in (scene.buildings, scene.terrain, scene.mobility):
            meshes = layer if layer is not None and not hasattr(layer, "vertices") else [layer]
            for m in (meshes or []):
                if m is not None and getattr(m, "vertices", None) is not None:
                    m.vertices[:, 2] += center_z
        for m in (scene.interiors or {}).values():
            m.vertices[:, 2] += center_z

    if crs:
        scene.set_scene_crs(crs)
    if lat is not None and lon is not None:
        scene.set_scene_anchor(lat, lon)
    if vdatum and vdatum != UNKNOWN_VERTICAL_DATUM:
        scene.set_vertical_datum(vdatum)

    has_georef = crs and lat is not None and lon is not None
    if not has_georef:
        logger.warning(
            "No complete georeferencing available — global hashes and "
            "Cesium export will be skipped"
        )

    run_pipeline(scene, config, output)


def _build_parser():
    """Build the argparse parser for a standalone USD reprocess job."""
    import argparse

    p = argparse.ArgumentParser(description="Run USD SceneBuilder job (reprocess existing USD)")
    p.add_argument("--output", required=True, help="Output path for AODT USD")
    p.add_argument("--files", nargs="+", required=True, help="Input USD file(s)")
    p.add_argument("--terrain_included", type=parse_bool, default=True,
                   help="Whether input contains terrain meshes (default: true)")
    p.add_argument("--cleanup", default="auto", choices=("auto", "always", "never"),
                   help="Mesh cleanup mode: auto skips for AODT USDs, "
                        "always runs cleanup, never skips (default: auto)")
    p.add_argument("--crs", default=None, help="CRS override (EPSG code, EPSG:code, or PROJ string)")
    p.add_argument("--lat", type=float, default=None, help="Anchor latitude override")
    p.add_argument("--lon", type=float, default=None, help="Anchor longitude override")
    build_shared_parser(p, skip=frozenset({"export_formats"}))
    return p


def main(argv: list[str] | None = None) -> int:
    """Parse CLI args and run a USD reprocess job; return 0 on success, 1 on failure."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = cli_config_from_args(args, "usd")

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

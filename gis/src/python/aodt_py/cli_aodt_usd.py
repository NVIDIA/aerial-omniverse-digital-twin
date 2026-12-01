# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI: process existing USD files through the SceneBuilder pipeline.

Reads buildings (and optionally terrain) from pre-made USD files, then
generates interiors, mobility domain, RF attributes, and exports to
AODT USD format.

Usage:
    aodt-usd input.usd -o output.usd [options]
"""

import argparse
import logging
import sys

from .scene_builder import SceneBuilder


def main():
    """CLI entry point for ``aodt-usd`` (reprocess an existing USD scene)."""
    parser = argparse.ArgumentParser(
        prog="aodt-usd",
        description="Process existing USD scenes into AODT format with "
                    "interiors, mobility domain, and RF attributes.",
    )

    parser.add_argument(
        "files", nargs="+", type=str,
        help="Input USD file(s) to process",
    )
    parser.add_argument(
        "-o", "--output", type=str, required=True,
        help="Output USD file path",
    )
    parser.add_argument(
        "--units", choices=["cm", "m"], default="cm",
        help="Output stage units (default: cm)",
    )
    parser.add_argument(
        "--terrain-included", action="store_true", default=False,
        help="Detect and import terrain/ground plane meshes from the input USD",
    )
    parser.add_argument(
        "--terrain-geotiff", type=str, default=None, metavar="PATH",
        help="Import terrain from a GeoTIFF DEM instead of from the USD",
    )
    parser.add_argument(
        "--terrain-max-resolution", type=float, default=None, metavar="M",
        help="Downsample GeoTIFF to this pixel size in meters (default: native)",
    )
    parser.add_argument(
        "--terrain-epsg", type=int, default=None,
        help="Override the GeoTIFF's CRS with this EPSG code "
             "(use when auto-detection fails due to PROJ conflicts)",
    )
    parser.add_argument(
        "--scene-origin", type=float, nargs=2, default=None, metavar=("LAT", "LON"),
        help="Lat/lon of the USD scene's origin point. The scene is anchored "
             "so this coordinate maps to (0, 0).",
    )
    parser.add_argument(
        "--epsg-out", type=int, default=None,
        help="Target EPSG code for reprojection (e.g. 32635 for UTM 35N)",
    )
    parser.add_argument(
        "--disable-interiors", action="store_true", default=False,
        help="Skip interior generation for buildings",
    )
    parser.add_argument(
        "--enable-mobility", action="store_true", default=False,
        help="Generate /World/mobility_domain mesh (skipped by default; "
             "enable when producing scenes for the AODT simulator).",
    )
    parser.add_argument(
        "--tessellation-threshold", type=float, default=20.0,
        help="Max edge length for terrain tessellation in meters (default: 20). "
             "Lower values = finer mesh, better footprint cuts, more memory.",
    )
    parser.add_argument(
        "--no-clip", action="store_true", default=False,
        help="Skip terrain clipping. Use for premade scenes where the "
             "terrain is already sized to fit.",
    )
    parser.add_argument(
        "--rough", action="store_true", default=False,
        help="Use fast approximate footprint cutting instead of precise "
             "edge-based cutting. Much faster for large scenes.",
    )

    # Terraform parameters
    tf = parser.add_argument_group("terraforming")
    tf.add_argument(
        "--terraform", action="store_true", default=False,
        help="Conform terrain to building bases",
    )
    tf.add_argument("--pad-radius", type=float, default=8.0)
    tf.add_argument("--pre-tessellation-length", type=float, default=4.0)
    tf.add_argument("--pre-smooth-terrain", action="store_true", default=False)
    tf.add_argument("--pre-smooth-iters", type=int, default=2)
    tf.add_argument("--pre-smooth-lambda", type=float, default=0.5)
    tf.add_argument("--terraform-smooth", action="store_true", default=False)
    tf.add_argument("--terraform-smooth-iters", type=int, default=8)
    tf.add_argument("--terraform-smooth-lambda", type=float, default=0.6)
    tf.add_argument("--terraform-smooth-radius", type=float, default=0.0)
    tf.add_argument(
        "--building-base-method", type=str, default="max",
        choices=["min", "max", "average", "top10", "bottom10"],
    )
    tf.add_argument("--base-merge-distance", type=float, default=175.0)
    tf.add_argument("--base-influence-radius", type=float, default=140.0)
    tf.add_argument("--base-influence-sigma", type=float, default=80.0)
    tf.add_argument("--base-smooth-iters", type=int, default=1)

    parser.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    log = logging.getLogger("aodt-usd")

    scene = SceneBuilder()

    log.info("=== IMPORT BUILDINGS ===")
    scene.import_buildings(
        "usd",
        files=args.files,
        terrain_included=args.terrain_included,
    )
    log.info("  %d buildings imported", len(scene.buildings) if scene.buildings else 0)

    if args.epsg_out:
        scene.set_scene_crs(f"EPSG:{args.epsg_out}")

    if args.scene_origin:
        scene.set_scene_anchor(args.scene_origin[0], args.scene_origin[1])

    if args.terrain_geotiff:
        source_crs = f"EPSG:{args.terrain_epsg}" if args.terrain_epsg else None
        log.info("=== IMPORT TERRAIN (GeoTIFF) ===")
        scene.import_terrain(
            "geotiff",
            files=[args.terrain_geotiff],
            max_resolution=args.terrain_max_resolution,
            source_crs=source_crs,
        )
        log.info("  terrain: %d verts, %d tris",
                 scene.terrain.vertex_count, scene.terrain.triangle_count)
    elif args.terrain_included:
        log.info("=== IMPORT TERRAIN (USD) ===")
        scene.import_terrain(
            "usd",
            files=args.files,
            terrain_included=True,
        )
        log.info("  terrain: %d verts, %d tris",
                 scene.terrain.vertex_count, scene.terrain.triangle_count)

    log.info("=== VALIDATE ===")
    scene.validate()

    log.info("=== NORMALIZE ===")
    scene.normalize(skip_clip=args.no_clip)

    harmonize_kwargs = {"terraform": args.terraform}
    if args.terraform:
        harmonize_kwargs.update(
            pad_radius=args.pad_radius,
            pre_tessellation_length=args.pre_tessellation_length,
            pre_smooth_terrain=args.pre_smooth_terrain,
            pre_smooth_iters=args.pre_smooth_iters,
            pre_smooth_lambda=args.pre_smooth_lambda,
            terraform_smooth=args.terraform_smooth,
            terraform_smooth_iters=args.terraform_smooth_iters,
            terraform_smooth_lambda=args.terraform_smooth_lambda,
            terraform_smooth_radius=args.terraform_smooth_radius,
            building_base_method=args.building_base_method,
            base_merge_distance=args.base_merge_distance,
            base_influence_radius=args.base_influence_radius,
            base_influence_sigma=args.base_influence_sigma,
            base_smooth_iters=args.base_smooth_iters,
        )

    log.info("=== HARMONIZE ===")
    scene.harmonize(**harmonize_kwargs)

    # Same export gate as the job runner, so both entry points emit the
    # same exterior geometry.
    log.info("=== CLEAN BUILDING SHELLS ===")
    scene.clean_building_shells()

    if not args.disable_interiors:
        log.info("=== BUILD INTERIORS (%d buildings) ===",
                 len(scene.buildings) if scene.buildings else 0)
        scene.build_interiors()
        log.info("  interiors generated for %d buildings",
                 len(scene.interiors) if scene.interiors else 0)

    if args.enable_mobility:
        log.info("=== GENERATE MOBILITY (tessellation=%.1fm, %s) ===",
                 args.tessellation_threshold, "rough" if args.rough else "precise")
        scene.generate_mobility(
            tessellation_threshold=args.tessellation_threshold,
            rough=args.rough,
        )
        if scene.mobility:
            log.info("  mobility: %d verts, %d tris",
                     scene.mobility.vertices.shape[0],
                     scene.mobility.indices.shape[0] // 3)
    else:
        log.info("=== MOBILITY SKIPPED (pass --enable-mobility to generate) ===")

    # Hash last, as the job runner does: the shell gate and the interior
    # slicing above both change the exterior triangles. The hash needs a
    # georeferenced frame; a USD-only input without one keeps zero hashes.
    frame = scene.frame
    if frame is not None and None not in (
        frame.scene_crs, frame.anchor_x, frame.anchor_y
    ):
        log.info("=== GLOBAL SURFACE HASHES ===")
        scene.compute_global_hashes()
    else:
        log.warning("No georeferenced scene frame: GlobalSurfaceHash "
                    "is exported as zero")

    log.info("=== EXPORT ===")
    scene.export(args.output, units=args.units)

    log.info("=== DONE: %s ===", args.output)


if __name__ == "__main__":
    main()

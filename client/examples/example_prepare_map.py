#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Digital Twin Client - PrepareMap Example

Demonstrates GIS map generation (OSM / GML) via the DTWorker gRPC service.
Does NOT require a loaded simulation scenario.

OSM constructs OSMTask with every configurable attribute (binding defaults).
GML constructs GMLTask with only required fields to show that omitted kwargs
fall back to defaults. For TerraformConfig nested overrides, see
example_prepare_map_terraform.py.

Usage:
    python example_prepare_map.py --s3_endpoint http://10.152.138.172:9000
    python example_prepare_map.py --task gml --s3_endpoint http://10.152.138.172:9000
"""

import sys
import argparse

try:
    import aodt_client
    from aodt_client import OSMTask, GMLTask
    try:
        from aodt_client.config import S3Config  # installed package
    except ImportError:
        from _config import S3Config  # development build via PYTHONPATH
except ImportError:
    print("Error: aodt_client or _config module not found.")
    print("Make sure the Python bindings are built and installed.")
    sys.exit(1)


def main(args: argparse.Namespace):
    print(f"Connecting to Digital Twin server at {args.server_address}")

    client = aodt_client.DigitalTwinClient(args.server_address)
    client.start_server_log_streaming("dt_server.log", "INFO")

    s3 = S3Config(
        bucket=args.s3_bucket,
        provider=args.s3_provider,
        endpoint_url=args.s3_endpoint,
        access_key=args.s3_access_key,
        secret_key=args.s3_secret_key,
    )

    if args.task == "osm":
        # Full explicit OSMTask configuration (all attributes from BaseTaskConfig).
        task = OSMTask(
            output_folder_key=args.output_folder_key,
            coords=(args.min_lon, args.min_lat, args.max_lon, args.max_lat),
            include_elevation=False,
            ground_source=None,  # DEM provider; only valid with include_elevation=True
            vegetation_source="procedural",
            vegetation_density=50.0,
            vegetation_scale_min=0.8,
            vegetation_scale_max=1.2,
            cesium3dtiles_b3dm=None,
            cesium3dtiles_draco=None,
            cesium3dtiles_gzip=None,
            cesium3dtiles_chunk_size=None,
            cesium3dtiles_veg_instanced=True,
            rough=True,
            disable_interiors=False,
            disable_mobility=True,
            terrain_clip_margin=None,
            terraform_config=None,
        )
    elif args.task == "gml":
        # Partial config: only required fields; other kwargs use defaults.
        task = GMLTask(
            output_folder_key=args.output_folder_key,
            input_files=args.input_files,
            epsg_in=args.epsg_in,
            include_elevation=False,
        )
    else:
        print(f"Unknown task type: {args.task}")
        return 1

    print(f"\nPreparing {args.task.upper()} map -> s3://{args.s3_bucket}/{args.output_folder_key}")
    print("(streaming heartbeats will appear below while the workflow runs)\n")

    try:
        result = client.prepare_map(task, s3)
        print()  # newline after spinner
        if result["success"]:
            print(f"Map ready: {result['s3_url']}")
        else:
            print(f"Failed: {result['message']}")
            return 1
    except RuntimeError as e:
        print(f"\nError: {e}")
        return 1
    finally:
        client.stop_server_log_streaming()

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PrepareMap Example")
    parser.add_argument("--server_address", type=str, default="localhost:50051")
    parser.add_argument("--task", type=str, default="osm", choices=["osm", "gml"])
    parser.add_argument("--output_folder_key", type=str, default="demo_gis/test_osm.usd")

    # S3
    parser.add_argument("--s3_endpoint", type=str, default="", help="S3 endpoint URL. Required for s3compatible; leave empty for AWS.")
    parser.add_argument("--s3_bucket", type=str, default="aerial-data")
    parser.add_argument("--s3_provider", type=str, default=None, choices=["s3compatible", "aws"], help="S3 provider. Defaults to 's3compatible' if --s3_endpoint is set, otherwise 'aws'.")
    parser.add_argument("--s3_access_key", type=str, default="")
    parser.add_argument("--s3_secret_key", type=str, default="")

    # OSM
    parser.add_argument("--min_lon", type=float, default=-122.33)
    parser.add_argument("--min_lat", type=float, default=47.61)
    parser.add_argument("--max_lon", type=float, default=-122.32)
    parser.add_argument("--max_lat", type=float, default=47.62)

    # GML
    parser.add_argument("--input_files", nargs="+", default=[])
    parser.add_argument("--epsg_in", type=str, default="6697")

    args = parser.parse_args()

    if args.s3_provider is None:
        args.s3_provider = "s3compatible" if args.s3_endpoint else "aws"

    if args.s3_provider == "s3compatible":
        if not args.s3_endpoint:
            args.s3_endpoint = "http://local-s3:9000"
        if not args.s3_access_key:
            args.s3_access_key = "aodtadmin"
        if not args.s3_secret_key:
            args.s3_secret_key = "aodtadmin"

    sys.exit(main(args))

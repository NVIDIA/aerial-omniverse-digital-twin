#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Digital Twin Client - Calibration Example

This example loads the calibration YAML and runs calibration. The server
traces the rays itself, so no simulation run is needed first.

This is the simplest way to run calibration via the DT server.
"""

import sys
import argparse
from pathlib import Path

# Import the C++ client bindings
try:
    import aodt_client
except ImportError:
    print(
        "Error: aodt_client module not found. Make sure the Python bindings are built and installed."
    )
    print("Install with: pip install aodt_client")
    print("Or, from client/, build and install: cmake --build build && sudo cmake --install build")
    print("Or, from client/, build and skip the install: cmake --build build && export PYTHONPATH=build/:build/config/")
    sys.exit(1)

from example_client_calibration_yaml_config import (
    CALIBRATION_TARGETS,
    DEFAULT_TIMELINE,
    gen_example_yaml_string,
    missing_sample_data,
    parse_targets,
    parse_timeline,
    S3Args,
    IcebergArgs,
)


def print_scenario_status(client: object) -> int:
    """Print current scenario status."""
    try:
        status = client.get_status()
        print("\n📊 Scenario Status:")
        print(f"  Scenario loaded: {status['scenario_loaded']}")
        print(f"  Number of RUs: {status['num_rus']}")
        print(f"  Number of UEs: {status['num_ues']}")
        print(f"  Total batches: {status['total_batches']}")

        if status["is_slot_symbol_mode"]:
            print("  Temporal Mode: Slot/Symbols")
            print(f"  Slots per batch: {status['num_slots_or_timesteps_per_batch']}")
        else:
            print("  Temporal Mode: Duration/Interval")
            print(
                f"  Time steps per batch: {status['num_slots_or_timesteps_per_batch']}"
            )

        if not status["scenario_loaded"]:
            print(
                "❌ Scenario not loaded. Call client.start_server_log_streaming() and check dt_server.log for server-side errors."
            )
            return 1
    except RuntimeError as e:
        print(f"❌ Failed to get status: {e}")
        return 1
    return 0


def start_scenario(client: object, yaml_content: str, description: str) -> int:
    """Start a scenario and print status."""
    try:
        if not client.start(yaml_content):
            print(
                f"❌ Failed to start {description}. Check dt_server.log for server-side errors."
            )
            return 1
        print(f"✅ {description} loaded successfully!")
    except RuntimeError as e:
        print(f"❌ Failed to start {description}: {e}")
        return 1
    return print_scenario_status(client)


def main(args: argparse.Namespace) -> int:
    message = missing_sample_data(args.scene)
    if message:
        print(f"Error: {message}")
        return 1

    server_address = args.server_address

    print(f"Connecting to Digital Twin server at {server_address}")

    # Create client
    client = aodt_client.DigitalTwinClient(server_address)

    # Start streaming server logs to a local file (non-blocking)
    client.start_server_log_streaming("dt_server.log", "INFO")
    print("Server log streaming started -> dt_server.log")

    s3_args = S3Args(
        s3_endpoint=args.s3_endpoint,
        s3_bucket=args.s3_bucket,
        s3_provider=args.s3_provider,
        s3_access_key=args.s3_access_key,
        s3_secret_key=args.s3_secret_key,
    )
    iceberg_args = IcebergArgs(
        iceberg_catalog_type=args.iceberg_catalog_type,
        iceberg_uri=args.iceberg_uri,
    )

    print("\n" + "=" * 60)
    print("Calibrate from the calibration YAML")
    print("=" * 60)

    calibration_yaml_content, ret = gen_example_yaml_string(
        scene=args.scene,
        asset_config=args.asset_config,
        s3=s3_args,
        iceberg=iceberg_args,
        sim_id=args.sim_id,
        calibration_output_folder=args.calibration_output_folder,
        targets=args.targets,
        timeline=args.timeline,
        codebook=args.codebook,
    )
    if ret != 0:
        print(
            f"Error: Failed to generate calibration YAML string: {calibration_yaml_content}"
        )
        return 1
    print(f"Generated calibration YAML config ({len(calibration_yaml_content)} bytes)")

    if start_scenario(client, calibration_yaml_content, "Calibration scenario") != 0:
        return 1

    print("\n🚀 Starting calibration...")
    print("   (This may take a while depending on scenario complexity)")

    try:
        result = client.run_calibration()

        print("\n✅ Calibration completed!")
        print(f"  Final stage: {result['stage']}")
        print(f"  Total time: {result['total_time_seconds']:.2f} seconds")
        print(f"  Message: {result['message']}")

    except RuntimeError as e:
        print(f"❌ Calibration failed: {e}")
        return 1

    print("\n" + "=" * 60)
    print("✅ Calibration example completed!")
    print("=" * 60)

    client.stop_server_log_streaming()

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Digital Twin Client - Calibration Example",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Calibrate from the generated calibration YAML
  python example_calibration.py --server_address localhost:50051

  # Run with a specific scene
  python example_calibration.py --scene test_data/calibration/sample_campaign_1/maps/hels
        """,
    )
    parser.add_argument(
        "--server_address",
        type=str,
        default="localhost:50051",
        help="Server address (default: localhost:50051)",
    )
    # Options for string generation
    parser.add_argument(
        "--scene",
        type=str,
        default="test_data/calibration/sample_campaign_1/maps/hels",
        help="Scene URL (relative to assets home or full omniverse URL)",
    )
    default_assets = str(Path(__file__).parent / "example_client_assets.yml")
    parser.add_argument(
        "--asset_config",
        type=str,
        default=default_assets,
        help="Asset config file path",
    )
    parser.add_argument(
        "--targets",
        type=parse_targets,
        default=None,
        help="Comma list of calibration targets: "
        + ",".join(CALIBRATION_TARGETS)
        + ". Default: rus_beams, or ues with --codebook.",
    )
    parser.add_argument(
        "--timeline",
        type=parse_timeline,
        default=DEFAULT_TIMELINE,
        help="Calibration time indices as start,step,end",
    )
    parser.add_argument(
        "--sim_id",
        type=str,
        default="test_calibration_db",
        help="Simulation ID (DB name and identifier)",
    )
    parser.add_argument(
        "--calibration_output_folder",
        type=str,
        default="test_calibration_run/output",
        help="S3 folder key for the calibration outputs",
    )
    parser.add_argument(
        "--s3_endpoint",
        type=str,
        default="",
        help="S3 endpoint URL. Required for s3compatible; leave empty for AWS.",
    )
    parser.add_argument(
        "--s3_bucket", type=str, default="aerial-data", help="S3 bucket name"
    )
    parser.add_argument(
        "--s3_provider",
        type=str,
        default=None,
        choices=["s3compatible", "aws"],
        help="S3 provider. Defaults to 's3compatible' if --s3_endpoint is set, otherwise 'aws'.",
    )
    parser.add_argument(
        "--s3_access_key",
        type=str,
        default="",
        help="S3 access key (s3compatible only)",
    )
    parser.add_argument(
        "--s3_secret_key",
        type=str,
        default="",
        help="S3 secret key (s3compatible only)",
    )
    parser.add_argument(
        "--iceberg_uri",
        type=str,
        default="http://nessie:19120/iceberg",
        help="Iceberg catalog URI. Needs to be running and reachable.",
    )
    parser.add_argument(
        "--iceberg_catalog_type",
        type=str,
        default="rest",
        choices=["sql", "rest", "glue"],
        help="Iceberg catalog type",
    )
    parser.add_argument(
        "--codebook",
        type=str,
        default="",
        help="RU codebook CSV (path on the sim server or S3 key). Ingests it verbatim instead of calibrating the RU beams.",
    )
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

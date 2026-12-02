#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Generate the example calibration YAML.

One YAML carries the scenario (scene, nodes, panels, UE mobility) and the
calibration settings. The server traces the rays for calibration itself, so no
prior simulation run is needed.
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

try:
    try:
        from aodt_client.config import (  # installed package (pip / cmake --install)
            SimConfig,
            SimMode,
            DBTable,
            Panel,
            Nodes,
            DiffusionModel,
            AntennaElement,
            Position,
            S3Config,
            GPXSource,
        )
    except ImportError:
        from _config import (  # development build via PYTHONPATH
            SimConfig,
            SimMode,
            DBTable,
            Panel,
            Nodes,
            DiffusionModel,
            AntennaElement,
            Position,
            S3Config,
            GPXSource,
        )
    from omegaconf import OmegaConf
except ImportError as e:
    logging.error(f"Import error: {e}")
    logging.error("Make sure config module is built and in PYTHONPATH")
    raise


CALIBRATION_TARGETS = ("materials", "veg_materials", "rus", "rus_beams", "ues")

# The reduced sample campaign is 60 samples long, with a measured sample at
# every index for both pairs and every beam id the files use, so the exported
# codebook can be ingested back with the same measurements.
SAMPLE_CAMPAIGN = "test_data/calibration/sample_campaign_1_reduced"
DEFAULT_TIMELINE = (0, 1, 59)
# The sample campaign ships separately from this repository. The local S3
# gateway is seeded from the sim tree's tests/s3_test_data folder, so a
# test_data/ key of the sample campaign is expected under that folder on disk.
SAMPLE_DATA_DIR = Path(__file__).resolve().parents[2] / "sim" / "tests" / "s3_test_data"


def missing_sample_data(scene: str) -> str:
    """Return one message when the sample campaign is not on disk, else ''.

    ``scene`` is checked too when it points into the sample campaign data.
    """
    for key in (SAMPLE_CAMPAIGN, scene):
        if not key.startswith("test_data/calibration/"):
            continue
        folder = SAMPLE_DATA_DIR / key[len("test_data/") :]
        if not folder.is_dir():
            return (
                f"Sample campaign folder not found: {folder}. The sample campaign "
                "ships separately from this repository: place it there and rerun."
            )
    return ""


def parse_targets(value: str) -> Tuple[str, ...]:
    """Parse a comma-separated list of calibration target names."""
    return tuple(name.strip() for name in value.split(",") if name.strip())


def parse_timeline(value: str) -> Tuple[int, int, int]:
    """Parse a 'start,step,end' timeline string into ints."""
    parts = [int(part) for part in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("timeline must be start,step,end")
    return parts[0], parts[1], parts[2]


@dataclass
class S3Args:
    """S3 connection arguments (shared across parquet export, GIS, etc.)."""

    s3_endpoint: str = ""
    s3_bucket: str = ""
    s3_provider: str = ""
    s3_access_key: str = ""
    s3_secret_key: str = ""


@dataclass
class IcebergArgs:
    """Iceberg catalog arguments for parquet export."""

    iceberg_catalog_type: str = ""
    iceberg_uri: str = ""


def gen_example_yaml_string(
    scene: str,
    asset_config: str,
    s3: S3Args,
    sim_id: str = "test_calibration_db",
    output_file: str = "",
    iceberg: Optional[IcebergArgs] = None,
    calibration_output_folder: str = "",
    targets: Optional[Sequence[str]] = None,
    timeline: Tuple[int, int, int] = DEFAULT_TIMELINE,
    codebook: str = "",
) -> Tuple[str, int]:
    """Generate the calibration YAML and return it and exit code.

    Args:
        scene: Scene URL (S3 key prefix or local path).
        asset_config: Path to assets.yml (required).
        s3: S3 connection settings.
        sim_id: Simulation ID (used as DB name and identifier).
        output_file: Output file path. Empty = return YAML string.
        iceberg: Iceberg catalog settings for parquet export (optional).
        calibration_output_folder: Output S3 folder key for calibration artifacts.
        targets: Calibration target groups to optimize, any of
            materials, veg_materials, rus, rus_beams, ues. Default: rus_beams,
            or ues when a codebook is given.
        timeline: (start, step, end) time indices used by calibration.
        codebook: RU codebook CSV (path on the sim server or S3 key). When set, the RU beams
            are ingested verbatim instead of calibrated, so rus_beams cannot be
            a target.

    Returns:
        Tuple[str, int]: YAML string and exit code (0 for success, -1 for error).
    """
    if not calibration_output_folder:
        return "calibration_output_folder is required", -1
    if targets is None:
        targets = ("ues",) if codebook else ("rus_beams",)
    if codebook and "rus_beams" in targets:
        return "rus_beams cannot be a target: the codebook provides the RU beams", -1
    unknown = set(targets) - set(CALIBRATION_TARGETS)
    if unknown or not targets:
        return f"targets must be a non-empty subset of {CALIBRATION_TARGETS}", -1

    try:
        logging.info(f"Creating SimConfig from {asset_config}...")
        config = SimConfig(scene, SimMode.EM, asset_config)
        config.set_simulation_id(sim_id)
        config.set_db(db_host="clickhouse", db_port=9000, db_author="aerial")

        # Calibration uploads its outputs to the parquet export S3 target.
        s3_config = S3Config(
            bucket=s3.s3_bucket,
            provider=s3.s3_provider,
            endpoint_url=s3.s3_endpoint,
            access_key=s3.s3_access_key,
            secret_key=s3.s3_secret_key,
        )
        config.set_s3_config(s3_config)
        config.enable_parquet_export(timesteps_per_file=100)
        config.add_parquet_s3_config(s3_config)
        if iceberg and iceberg.iceberg_catalog_type:
            config.set_parquet_iceberg(
                catalog_type=iceberg.iceberg_catalog_type,
                catalog_uri=iceberg.iceberg_uri,
            )

        config.set_seed(42)
        config.add_tables_to_db(DBTable.CIRS)
        config.add_tables_to_db(DBTable.CFRS)
        # Calibration needs every traced path (no fast mode) and calibrates
        # the Lambertian diffuse lobe only.
        config.set_ray_tracing_model(
            DiffusionModel.LAMBERTIAN,
            max_num_paths_per_ant_pair=500,
            emitted_rays_in_thousands=100,
            fast_mode=False,
        )

        ue_panel = Panel.create_panel(
            antenna_elements=[AntennaElement.HalfwaveDipole],
            frequency_mhz=3619,
            horizontal_num=1,
            dual_polarized=False,
        )
        config.set_default_panel_ue(ue_panel)

        # 2x2 array: RU beams need more than one element to steer.
        ru_panel = Panel.create_panel(
            antenna_elements=[AntennaElement.ThreeGPP38901],
            frequency_mhz=3619,
            horizontal_num=2,
            vertical_num=2,
            dual_polarized=False,
        )
        config.set_default_panel_ru(ru_panel)

        # Network nodes. FFT 256 / SCS 60 kHz (not the 4096/30 defaults).
        ru1 = Nodes.create_ru(
            ru_id=1,
            frequency_mhz=3619,
            fft_size=256,
            scs_khz=60.0,
        )
        # Cartesian positions are metres in the map frame.
        ru1.set_position(Position.cartesian(-133.9, -40.9, 32.75))
        ru1.set_height(1.5)
        ru1.set_mech_azimuth(280.0)
        ru1.set_mech_tilt(5.0)
        ru1.assign_panel(ru_panel)
        config.add_ru(ru1)

        ru2 = Nodes.create_ru(
            ru_id=2,
            frequency_mhz=3619,
            fft_size=256,
            scs_khz=60.0,
        )
        ru2.set_position(Position.cartesian(34.2, 39.8, 30.25))
        ru2.set_height(1.5)
        ru2.set_mech_azimuth(195.0)
        ru2.set_mech_tilt(5.0)
        ru2.assign_panel(ru_panel)
        config.add_ru(ru2)

        ue1 = Nodes.create_ue(ue_id=1)
        gpx = GPXSource()
        # S3 object path in the configured bucket.
        gpx.src = f"{SAMPLE_CAMPAIGN}/gpx/sample_route.gpx"
        gpx.usePathfinding = False
        ue1.set_gpx_source(gpx)
        ue1.assign_panel(ue_panel)
        config.add_ue(ue1)

        config.set_ue_speed(1.5, 1.5)
        # Cars: calibration regenerates them from the seed and the spawn zone.
        config.enable_urban_mobility(vehicles=10)
        # Box around the UE route with about 300 m margin, counter-clockwise.
        config.add_spawn_zone(
            [
                Position.georef(60.16744, 24.92886),
                Position.georef(60.16744, 24.94034),
                Position.georef(60.17302, 24.94034),
                Position.georef(60.17302, 24.92886),
            ]
        )
        # One car sample per timeline step: 60 steps of 1 s.
        config.set_timeline(duration=60.0, interval=1.0)
        config.enable_vegetation(f"{scene}/vegetation.geojson")
        config.set_bldg_exterior_attr(
            activate_rf=True,
            activate_diffraction=True,
            activate_diffusion=True,
            activate_transmission=True,
            diffuse_surface_element_area=15.0,
        )

        # Choose what calibration should optimize. The default calibrates
        # RU beams only. With a codebook the beams are fixed to it, so
        # rus_beams is not a target and another one must be selected.
        config.set_calibration_targets(
            **{name: name in targets for name in CALIBRATION_TARGETS}
        )
        if codebook:
            config.set_calibration_codebook(codebook)
        # Add measured links used as calibration references. Each entry
        # points to an S3 object path for one RU/UE pair in the scenario.
        config.add_calibration_measurement(
            ru_id=1,
            ue_id=1,
            measurement_file=(
                f"{SAMPLE_CAMPAIGN}/measurements/ru1_ue1_with_beams_filled.csv"
            ),
        )
        config.add_calibration_measurement(
            ru_id=2,
            ue_id=1,
            measurement_file=(
                f"{SAMPLE_CAMPAIGN}/measurements/ru2_ue1_with_beams_filled.csv"
            ),
        )

        # Select which time indices from the scenario are used.
        start, step, end = timeline
        config.set_calibration_timeline(start=start, step=step, end=end)

        # Required output folder key under the configured S3 bucket.
        config.set_calibration_output(calibration_output_folder)

        config_dict = config.to_dict()
        yaml_string = OmegaConf.to_yaml(config_dict)
        if output_file:
            OmegaConf.save(config_dict, output_file)
            logging.info(f"Configuration saved to {output_file}")
        else:
            logging.info("Configuration saved to string")
        return yaml_string, 0
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error generating YAML: {e}")
        return "", -1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate calibration YAML config")
    parser.add_argument(
        "--server_address",
        type=str,
        default="",
        help="Ignored; accepted for CLI parity with run examples.",
    )
    parser.add_argument(
        "--scene", type=str, default="test_data/calibration/sample_campaign_1/maps/hels"
    )
    default_assets = str(Path(__file__).parent / "example_client_assets.yml")
    parser.add_argument(
        "--asset-config", "--asset_config", type=str, default=default_assets
    )
    parser.add_argument("--output-file", "--output_file", type=str, default="")
    parser.add_argument("--sim-id", "--sim_id", type=str, default="example_calibration")
    parser.add_argument(
        "--calibration-output-folder",
        "--calibration_output_folder",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--targets",
        type=parse_targets,
        default=None,
        help="Comma list of calibration targets: "
        + ",".join(CALIBRATION_TARGETS)
        + ". Default: rus_beams.",
    )
    parser.add_argument(
        "--timeline",
        type=parse_timeline,
        default=DEFAULT_TIMELINE,
        help="Calibration time indices as start,step,end",
    )
    parser.add_argument(
        "--s3-endpoint", "--s3_endpoint", type=str, default="http://local-s3:9000"
    )
    parser.add_argument("--s3-bucket", "--s3_bucket", type=str, default="aerial-data")
    parser.add_argument(
        "--s3-provider", "--s3_provider", type=str, default="s3compatible"
    )
    parser.add_argument(
        "--s3-access-key", "--s3_access_key", type=str, default="aodtadmin"
    )
    parser.add_argument(
        "--s3-secret-key", "--s3_secret_key", type=str, default="aodtadmin"
    )
    parser.add_argument(
        "--iceberg-uri",
        type=str,
        default="http://nessie:19120/iceberg",
    )
    parser.add_argument(
        "--iceberg-catalog-type",
        type=str,
        default="rest",
        choices=["rest", "glue"],
    )
    args = parser.parse_args()

    message = missing_sample_data(args.scene)
    if message:
        raise SystemExit(f"Error: {message}")

    yaml_string, exit_code = gen_example_yaml_string(
        scene=args.scene,
        asset_config=args.asset_config,
        sim_id=args.sim_id,
        output_file=args.output_file,
        iceberg=IcebergArgs(
            iceberg_catalog_type=args.iceberg_catalog_type,
            iceberg_uri=args.iceberg_uri,
        ),
        calibration_output_folder=args.calibration_output_folder,
        targets=args.targets,
        timeline=args.timeline,
        s3=S3Args(
            s3_endpoint=args.s3_endpoint,
            s3_bucket=args.s3_bucket,
            s3_provider=args.s3_provider,
            s3_access_key=args.s3_access_key,
            s3_secret_key=args.s3_secret_key,
        ),
    )
    if yaml_string:
        print(yaml_string)
    raise SystemExit(exit_code)

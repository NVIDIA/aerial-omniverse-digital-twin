# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporal activity for GIS map preparation.

Single activity: parse GIS YAML, generate USD, upload to S3.

This is a sync (def-based) activity. Temporal runs it in a
ThreadPoolExecutor with activity context injected, so
activity.heartbeat() and activity.is_cancelled() work natively.

Error semantics:
  - Business/input errors (bad YAML, invalid bbox) →
      GISResult(success=False), workflow COMPLETED.
  - Infra/runtime failures (S3 unreachable after retries, USD gen crash) →
      RuntimeError propagated, workflow FAILED (non-retryable).
"""

import argparse
import logging
import tempfile
import threading
from asyncio import CancelledError
from pathlib import Path
from typing import Callable
from omegaconf import OmegaConf
from temporalio import activity
from temporalio.testing import ActivityEnvironment
from aodt_py.config import drive
from aodt_py.sim_ctrl_interface.gis_yaml_parser import (
    parse_gis_prepare_map_request,
    write_gis_request_yaml_for_upload,
)
from aodt_py.sim_ctrl_interface.map_generator import generate_usd_map
from aodt_py.sim_ctrl_interface.models import (
    GISResult,
    GisPrepareMapRequest,
    GMLTask,
    OSMTask,
    S3UploadConfig,
    TaskType,
)
from aodt_py.sim_ctrl_interface.s3_client import upload_folder_to_s3, download_s3_keys_to_dir


HEARTBEAT_INTERVAL_SECONDS = 30.0
GIS_REQUEST_YAML_FILENAME = "gis_prepare_map_request.yaml"


def _replace_gml_input_files(gml_task: GMLTask, local_paths: list[Path]) -> None:
    """Rewrite ``gml_task.input_files`` to the given local paths (str form)."""
    gml_task.input_files = [str(p) for p in local_paths]


def _download_and_rewrite_gml_inputs(
    request: GisPrepareMapRequest, tmpdir: Path
) -> None:
    """Download S3 GML inputs into ``tmpdir/_gml_inputs`` and rewrite paths in-place."""
    staging_dir = tmpdir / "_gml_inputs"
    if not isinstance(request.gml_task, GMLTask):
        raise ValueError(f"Expected GMLTask for GML task type, got {type(request.gml_task)}")
    local_paths = download_s3_keys_to_dir(
        request.gml_task.input_files, staging_dir, request.s3_config,
    )
    _replace_gml_input_files(request.gml_task, local_paths)


def _validate_generated_usd_file(local_output_path: Path) -> None:
    """Validate generated USD output file existence/type/size."""
    if not local_output_path.exists():
        raise RuntimeError(
            f"USD generation failed: output file not found at '{local_output_path}'"
        )
    sub_dirs = ["sim", "viz"]
    for sub_dir in sub_dirs:
        sub_dir_path = local_output_path / sub_dir
        if not sub_dir_path.exists():
            raise RuntimeError(
                f"USD generation failed: sub-directory '{sub_dir_path}' not found"
            )
        if not sub_dir_path.is_dir():
            raise RuntimeError(
                f"USD generation failed: sub-directory '{sub_dir_path}' is not a directory"
            )
    
    master_usd = local_output_path / "sim" / "master.usd"
    if not master_usd.exists() or not master_usd.is_file():
        raise RuntimeError(
            f"USD generation failed: '{master_usd}' not found or is not a file"
        )


def _safe_heartbeat(stage: str) -> None:
    """Heartbeat only when running inside a Temporal activity context."""
    if activity.in_activity():
        activity.heartbeat(stage)


def _run_blocking_with_heartbeats(
    stage: str,
    operation: Callable[[], None],
    heartbeat_interval: float = HEARTBEAT_INTERVAL_SECONDS,
) -> None:
    """Run blocking work on a worker thread, heartbeat on activity thread.

    Temporal activity context is thread-local/contextvar-based. Heartbeats must
    be sent from the activity thread; running heartbeats in a separate thread
    can raise "Not in activity context".

    If the activity is cancelled, ``activity.heartbeat()`` raises
    ``CancelledError``.  This is caught, logged, and re-raised so Temporal
    records a clean cancellation rather than a cryptic stack trace.
    """
    done_event = threading.Event()
    worker_errors: list[BaseException] = []

    def _worker() -> None:
        try:
            operation()
        except BaseException as exc:  # pylint: disable=broad-exception-caught
            worker_errors.append(exc)
        finally:
            done_event.set()

    worker_thread = threading.Thread(target=_worker, daemon=True)
    worker_thread.start()

    try:
        while not done_event.wait(timeout=heartbeat_interval):
            _safe_heartbeat(stage)
    except CancelledError:
        logging.warning(
            "Heartbeat loop cancelled during stage '%s'; "
            "abandoning worker thread (daemon=True)",
            stage,
        )
        raise
    except Exception:
        logging.warning(
            "Heartbeat loop interrupted during stage '%s'; "
            "abandoning worker thread (daemon=True)",
            stage,
        )
        raise

    worker_thread.join(timeout=5.0)
    if worker_thread.is_alive():
        raise RuntimeError(
            f"Internal activity error: worker thread did not finish for stage '{stage}'"
        )

    if worker_errors:
        raise worker_errors[0]


def _preprocess_generate_usd_map(request: GisPrepareMapRequest, local_output_dir: Path) -> None:
    """Preprocess the request before USD generation.

    Errors propagate unchanged so the outer activity's ValueError/RuntimeError
    split (business vs. infra) keeps working.
    """
    match request.task_type:
        case TaskType.GML:
            _run_blocking_with_heartbeats(
                stage=f"downloading:{request.request_id}",
                operation=lambda: _download_and_rewrite_gml_inputs(
                    request, local_output_dir
                ),
            )
            _safe_heartbeat(f"downloaded:{request.request_id}")
        case TaskType.OSM:
            pass
        case _:
            raise ValueError(f"Invalid task type: {request.task_type}")


@activity.defn
def gis_prepare_map_activity(yaml_str: str) -> GISResult:
    """Single activity: parse GIS YAML, generate USD, upload to S3.

    Sync activity — Temporal runs this in a ThreadPoolExecutor with
    activity context injected. All called functions are sync.

    Business errors (ValueError from YAML parsing) return
    GISResult(success=False) so the workflow completes normally.

    Infra failures (RuntimeError from USD generation or S3 upload)
    propagate as-is so Temporal marks the workflow FAILED.
    """
    # Phase 1: Parse YAML — business error → GISResult(success=False)
    try:
        request = parse_gis_prepare_map_request(yaml_str)
    except (ValueError, RuntimeError) as exc:
        logging.error("GIS YAML parsing failed: %s", exc)
        return GISResult(
            s3_url="",
            request_id="unknown",
            success=False,
            message=f"YAML parsing error: {exc}",
        )

    _safe_heartbeat(f"parsed:{request.request_id}")

    logging.debug("A `gis_prepare_map_activity` request is successfully parsed.")

    # Phase 2: Generate USD + Upload
    # Business errors (ValueError) → GISResult(success=False)
    # Infra errors (RuntimeError) → propagated, workflow FAILED
    try:
        with tempfile.TemporaryDirectory(prefix="gis_usd_") as tmpdir:
            local_output_dir = Path(tmpdir)

            write_gis_request_yaml_for_upload(
                request,
                local_output_dir / GIS_REQUEST_YAML_FILENAME,
            )

            _preprocess_generate_usd_map(request, local_output_dir)

            _run_blocking_with_heartbeats(
                stage=f"generating:{request.request_id}",
                operation=lambda: generate_usd_map(request, local_output_dir),
            )
            _validate_generated_usd_file(local_output_dir)

            _safe_heartbeat(f"generated:{request.request_id}")

            _run_blocking_with_heartbeats(
                stage=f"uploading:{request.request_id}",
                operation=lambda: upload_folder_to_s3(
                    Path(tmpdir),
                    request.s3_config,
                ),
            )
    except ValueError as exc:
        logging.error(
            "Business error during map generation for request '%s': %s",
            request.request_id,
            exc,
        )
        return GISResult(
            s3_url="",
            request_id=request.request_id,
            success=False,
            message=f"Map generation input error: {exc}",
        )

    _safe_heartbeat(f"uploaded:{request.request_id}")

    logging.debug("A `gis_prepare_map_activity` request is successfully uploaded to S3.")
    logging.debug("A `gis_prepare_map_activity` request is successfully completed.")

    return GISResult(
        s3_url=request.s3_config.s3_url,
        request_id=request.request_id,
        success=True,
        message="USD map generated and uploaded successfully",
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for local gis_prepare_map_activity runs."""
    parser = argparse.ArgumentParser(
        description=(
            "Run gis_prepare_map_activity locally using ActivityEnvironment "
            "(no Temporal server required)."
        )
    )
    parser.add_argument(
        "--task",
        default="osm",
        choices=["osm", "gml"],
        help="Task (osm, gml). Default: osm.",
    )
    parser.add_argument(
        "--s3-endpoint-url",
        help="S3 endpoint URL.",
        default="http://local-s3:9000",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR). Default: INFO.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for local activity execution without a Temporal server."""
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    log_level_name = str(args.log_level).upper()
    log_level = getattr(logging, log_level_name, logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    match args.task:
        case "osm":
            task_type = TaskType.OSM
        case "gml":
            task_type = TaskType.GML
        case _:
            raise ValueError(f"Invalid task type: {args.task}")
    
    s3_config = S3UploadConfig(
        bucket="aerial-data",
        folder_key="test_gis/prepare_map_request",
        region="us-east-1",
        endpoint_url=args.s3_endpoint_url,
    )
    request_id = "aerial-prepare-map-test-001"

    match task_type:
        case TaskType.OSM:
            prepare_map_request = GisPrepareMapRequest(
                task_type=TaskType.OSM,
                s3_config=s3_config,
                request_id=request_id,
                osm_task=OSMTask(
                    coords=(-122.33, 47.61, -122.32, 47.62),
                    include_elevation=True,
                ),
            )
        case TaskType.GML:
            prepare_map_request = GisPrepareMapRequest(
                task_type=TaskType.GML,
                s3_config=s3_config,
                request_id=request_id,
                gml_task=GMLTask(
                    input_files=[
                        str(Path(drive) / "53393597_bldg_6697_2_op.gml"),
                        str(Path(drive) / "53393598_bldg_6697_2_op.gml"),
                    ],
                    epsg_in="6697",
                    include_elevation=True,
                ),
            )
        case _:
            raise ValueError(f"Invalid task type: {task_type}")

    # Instantiate and wrap in OmegaConf
    conf = OmegaConf.structured(prepare_map_request)
    # Convert to YAML string
    yaml_str = OmegaConf.to_yaml(conf)

    try:
        result = ActivityEnvironment().run(gis_prepare_map_activity, yaml_str)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.error("Activity execution failed: %s", exc)
        return 2

    print(result)

    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporal client for GIS map preparation workflow.

Called by DigitalTwinServerWorker (sync gRPC handlers) in aodt_sim container.
Uses asyncio.run() to bridge sync callers with the async Temporal SDK.
"""

import argparse
import asyncio
import logging
import sys
import os
import uuid
from typing import cast
from dataclasses import asdict
from omegaconf import OmegaConf
from temporalio.client import Client
from aodt.controller.gis_models import (
    TaskType,
    GisRequestS3Config,
    GisPrepareMapRequest,
    OSMTask,
    GMLTask,
    GISResult,
    BaseTask,
)

GIS_TASK_QUEUE = "gis-prepare-map"
DEFAULT_TEMPORAL_HOST = os.environ.get("TEMPORAL_HOST", "localhost:7233")
TIMEOUT_SECONDS = float(os.environ.get("GIS_TIMEOUT_SECONDS", "3600"))

# sysexits.h EX_TEMPFAIL: distinguishes a transient upstream-service failure
# (e.g. the public Overpass API being unreachable) from a real code/test bug,
# so callers can choose to tolerate it rather than treat it as exit code 1.
EXIT_OVERPASS_UNAVAILABLE = 75


def _format_exception_chain(exc: BaseException) -> str:
    """Render a useful cause-chain string from Temporal exceptions."""
    chain: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc

    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).strip() or "<no message>"
        chain.append(f"{type(current).__name__}: {text}")

        next_cause = getattr(current, "cause", None)
        if isinstance(next_cause, BaseException):
            current = next_cause
            continue

        py_cause = getattr(current, "__cause__", None)
        if isinstance(py_cause, BaseException):
            current = py_cause
            continue

        current = None

    return " -> ".join(chain)


async def start_workflow_prepare_map_async(
    yaml_str: str,
    request_id: str,
    temporal_host: str = DEFAULT_TEMPORAL_HOST,
    timeout_seconds: float = TIMEOUT_SECONDS,
) -> GISResult:
    """Async GIS map workflow client.

    Use this function when the caller already runs inside an event loop.
    """
    return await _start_workflow_prepare_map_async(
        yaml_str=yaml_str,
        request_id=request_id,
        temporal_host=temporal_host,
        timeout_seconds=timeout_seconds,
    )


def start_workflow_prepare_map(
    yaml_str: str,
    request_id: str,
    temporal_host: str = DEFAULT_TEMPORAL_HOST,
    timeout_seconds: float = TIMEOUT_SECONDS,
) -> GISResult:
    """Sync GIS map workflow client.

    Safe for sync callers (e.g., sync gRPC handlers). If called from an
    existing event loop, raises a clear error directing callers to the async
    variant.

    Args:
        yaml_str: GIS YAML configuration string.
        request_id: Unique identifier for this request.
        temporal_host: Temporal frontend address.
        timeout_seconds: Timeout while waiting for workflow result.

    Returns:
        GISResult

    Raises:
        Exception: If workflow fails or times out.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            start_workflow_prepare_map_async(
                yaml_str=yaml_str,
                request_id=request_id,
                temporal_host=temporal_host,
                timeout_seconds=timeout_seconds,
            )
        )

    raise RuntimeError(
        "start_workflow_prepare_map() cannot run inside an active event loop. "
        "Use 'await start_workflow_prepare_map_async(...)' instead."
    )


async def _start_workflow_prepare_map_async(
    yaml_str: str,
    request_id: str,
    temporal_host: str,
    timeout_seconds: float,
) -> GISResult:
    """Async implementation — Temporal SDK requires async."""
    logging.info(f"Starting GIS workflow for request {request_id}")

    client = await Client.connect(temporal_host)
    handle = await client.start_workflow(
        "gis_prepare_map_wf",
        yaml_str,
        id=f"gis-{request_id}",
        task_queue=GIS_TASK_QUEUE,
        result_type=GISResult,
    )

    logging.info(f"GIS prepare_map_workflow started: workflow_id={handle.id}")

    try:
        raw_result = await asyncio.wait_for(handle.result(), timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        logging.error(
            f"GIS workflow timed out after {timeout_seconds:.1f}s, "
            f"cancelling: {handle.id}"
        )
        await handle.cancel()
        raise RuntimeError(
            "GIS prepare_map_workflow request "
            f"{request_id} timed out after {timeout_seconds:.1f} seconds"
        ) from exc
    except Exception as exc:
        details = _format_exception_chain(exc)
        logging.error(
            f"GIS prepare_map_workflow request {request_id} failed: {details}"
        )
        raise RuntimeError(
            f"GIS prepare_map_workflow request {request_id} failed: {details}"
        ) from exc

    logging.info(
        f"GIS prepare_map_workflow completed: "
        f"request_id={raw_result.request_id}, "
        f"success={raw_result.success}",
    )

    if not raw_result.success:
        logging.warning(
            "GIS prepare_map_workflow request "
            f"{request_id} returned failure result: {raw_result.message}"
        )

    return cast(GISResult, raw_result)


def _gis_base_task(*, include_elevation: bool) -> BaseTask:
    """Return BaseTask values owned by GIS ``sim_ctrl_interface.models.BaseTask``.

    Keep this in lockstep with
    ``gis/src/python/aodt_py/sim_ctrl_interface/models.py``. Cesium flags
    are sent explicitly (not omitted) so the worker does not inherit a
    stale client-side b3dm/geojson default.
    """
    return BaseTask(
        ground_source="terrarium",
        vegetation_source="procedural",
        vegetation_density=50.0,
        vegetation_scale_min=0.8,
        vegetation_scale_max=1.2,
        cesium3dtiles_b3dm=False,
        cesium3dtiles_draco=True,
        cesium3dtiles_gzip=True,
        cesium3dtiles_chunk_size=None,
        cesium3dtiles_veg_instanced=True,
        rough=True,
        include_elevation=include_elevation,
        disable_interiors=False,
        disable_mobility=True,
    )


def _build_task(task: TaskType) -> OSMTask | GMLTask:
    """Build a smoke-test task using GIS BaseTask defaults."""
    base_task_dict = asdict(_gis_base_task(include_elevation=True))

    match task:
        case TaskType.OSM:
            return OSMTask(
                # Same ~0.01° span as the old waterfront box, shifted inland
                # onto First Hill / east downtown (off Elliott Bay).
                coords=(-122.33, 47.61, -122.32, 47.62),
                **base_task_dict,
            )
        case TaskType.GML:
            return GMLTask(
                input_files=[
                    "test_data/maps/gml_src/53393597_bldg_6697_2_op.gml",
                    "test_data/maps/gml_src/53393598_bldg_6697_2_op.gml",
                ],
                epsg_in="6697",
                epsg_out=None,
                **base_task_dict,
            )
        case _:
            raise ValueError(f"Invalid task type: {task}")


def main(argv: list[str] | None = None) -> GISResult:
    """CLI entrypoint for submitting a GIS prepare-map workflow request."""
    parser = argparse.ArgumentParser(description="gis_stub")
    parser.add_argument(
        "--temporal-host",
        type=str,
        default=DEFAULT_TEMPORAL_HOST,
        help=f"Temporal frontend address (default: {DEFAULT_TEMPORAL_HOST})",
    )
    parser.add_argument(
        "--s3-endpoint-url",
        type=str,
        default="http://local-s3:9000",
        help="S3 endpoint URL (default: http://local-s3:9000)",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=TIMEOUT_SECONDS,
        help=f"Timeout in seconds (default: {TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--task",
        default="osm",
        choices=["osm", "gml"],
        help="Task (osm, gml). Default: osm.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.info(f"Starting GIS prepare_map_workflow with args: {args}")

    task_type = TaskType.OSM if args.task == "osm" else TaskType.GML

    s3_config = GisRequestS3Config(
        bucket="aerial-data",
        folder_key="test_gis_worker",
        endpoint_url=args.s3_endpoint_url,
        region="us-east-1",
        provider="s3compatible",
        access_key="aodtadmin",
        secret_key="aodtadmin",
    )
    cli_request_id = f"aerial-prepare-map-test-{task_type.value}-{uuid.uuid4().hex[:8]}"

    match task_type:
        case TaskType.OSM:
            prepare_map_request = GisPrepareMapRequest(
                task_type=TaskType.OSM,
                s3_config=s3_config,
                request_id=cli_request_id,
                osm_task=cast(OSMTask, _build_task(TaskType.OSM)),
            )
        case TaskType.GML:
            prepare_map_request = GisPrepareMapRequest(
                task_type=TaskType.GML,
                s3_config=s3_config,
                request_id=cli_request_id,
                gml_task=cast(GMLTask, _build_task(TaskType.GML)),
            )
        case _:
            raise ValueError(f"Invalid task type: {task_type}")

    # Instantiate and wrap in OmegaConf
    conf = OmegaConf.structured(prepare_map_request)
    # Convert to YAML string
    request_yaml = OmegaConf.to_yaml(conf)
    logged = OmegaConf.create(OmegaConf.to_container(conf))
    logged.s3_config.access_key = "***"
    logged.s3_config.secret_key = "***"
    logging.info(
        "GIS prepare_map request YAML (secrets redacted):\n%s",
        OmegaConf.to_yaml(logged),
    )

    result = start_workflow_prepare_map(
        yaml_str=request_yaml,
        request_id=cli_request_id,
        temporal_host=args.temporal_host,
        timeout_seconds=args.timeout_seconds,
    )

    logging.info(f"Result: {result}")
    if not result.success:
        raise RuntimeError(f"GIS workflow failed: {result.message}")
    return result


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error: {e}")
        if "All Overpass servers failed" in str(e):
            sys.exit(EXIT_OVERPASS_UNAVAILABLE)
        sys.exit(1)

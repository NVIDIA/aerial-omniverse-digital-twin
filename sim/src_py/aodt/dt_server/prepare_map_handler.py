# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PrepareMap gRPC handler -- GIS map generation via Temporal workflow.

Separated from server.py because PrepareMap is independent of the
simulation state (no loaded scenario required).
"""

import logging
import os
import threading
import time
from dataclasses import fields
from typing import Generator
import grpc
from omegaconf import MISSING, OmegaConf

from aodt.dt_server.service_pb2 import (
    PrepareMapRequest,
    PrepareMapProgress,
    TerraformConfig as ProtoTerraformConfig,
)
from aodt.controller.gis_models import (
    TaskType as GisTaskType,
    GisRequestS3Config,
    GisPrepareMapRequest,
    OSMTask as GisOSMTask,
    GMLTask as GisGMLTask,
    BaseTask as GisBaseTask,
    TerraformConfig as GisTerraformConfig,
    GISResult,
)
from aodt.controller.gis_stub import start_workflow_prepare_map

TEMPORAL_HOST = os.environ.get("TEMPORAL_HOST", "localhost:7233")
GIS_TIMEOUT_SECONDS = float(os.environ.get("GIS_TIMEOUT_SECONDS", "3600"))
HEARTBEAT_INTERVAL = 5.0


_TERRAFORM_FIELDS = tuple(f.name for f in fields(GisTerraformConfig) if f.init)


def _proto_to_terraform_config(
    proto_tf: ProtoTerraformConfig,
) -> GisTerraformConfig:
    """Forward only the terraform fields the client actually set."""
    overrides = {
        name: getattr(proto_tf, name)
        for name in _TERRAFORM_FIELDS
        if proto_tf.HasField(name)
    }
    return GisTerraformConfig(**overrides)


def _proto_to_gis_base_task(
    proto_task: PrepareMapRequest, task_field: str
) -> GisBaseTask:
    """Extract BaseTask fields from a PrepareMapRequest proto."""
    match task_field:
        case "osm_task":
            task = proto_task.osm_task
        case "gml_task":
            task = proto_task.gml_task
        case _:
            raise ValueError(f"Invalid task field: {task_field}")

    try:
        terraform_config = (
            _proto_to_terraform_config(task.terraform_config)
            if task.HasField("terraform_config")
            else None
        )
        return GisBaseTask(
            ground_source=(
                task.ground_source if task.HasField("ground_source") else None
            ),
            vegetation_source=task.vegetation_source,
            vegetation_density=task.vegetation_density,
            vegetation_scale_min=task.vegetation_scale_min,
            vegetation_scale_max=task.vegetation_scale_max,
            cesium3dtiles_b3dm=(
                task.cesium3dtiles_b3dm
                if task.HasField("cesium3dtiles_b3dm")
                else MISSING
            ),
            cesium3dtiles_draco=(
                task.cesium3dtiles_draco
                if task.HasField("cesium3dtiles_draco")
                else MISSING
            ),
            cesium3dtiles_gzip=(
                task.cesium3dtiles_gzip
                if task.HasField("cesium3dtiles_gzip")
                else MISSING
            ),
            cesium3dtiles_chunk_size=(
                task.cesium3dtiles_chunk_size
                if task.HasField("cesium3dtiles_chunk_size")
                else None
            ),
            cesium3dtiles_veg_instanced=task.cesium3dtiles_veg_instanced,
            rough=task.rough,
            include_elevation=task.include_elevation,
            disable_interiors=task.disable_interiors,
            disable_mobility=(
                task.disable_mobility if task.HasField("disable_mobility") else MISSING
            ),
            terrain_clip_margin=(
                task.terrain_clip_margin
                if task.HasField("terrain_clip_margin")
                else None
            ),
            terraform_config=terraform_config,
        )
    except Exception as e:  # pylint: disable=broad-except
        raise ValueError(f"Invalid base task field assignment: {e}") from e


def _build_prepare_map_request(
    request: PrepareMapRequest,
) -> GisPrepareMapRequest:
    """Convert proto PrepareMapRequest to GisPrepareMapRequest dataclass."""
    s3_cfg = request.s3_config
    task_field = request.WhichOneof("task")

    match task_field:
        case "osm_task":
            folder_key = request.osm_task.output_folder_key
            task_type = GisTaskType.OSM
        case "gml_task":
            folder_key = request.gml_task.output_folder_key
            task_type = GisTaskType.GML
        case _:
            raise ValueError(f"Invalid task field: {task_field}")

    s3_config = GisRequestS3Config(
        bucket=s3_cfg.bucket,
        folder_key=folder_key,
        endpoint_url=s3_cfg.endpoint_url,
        region=s3_cfg.region,
        access_key=s3_cfg.access_key or None,
        secret_key=s3_cfg.secret_key or None,
        provider=s3_cfg.provider,
    )

    if task_field == "osm_task":
        osm = request.osm_task
        try:
            return GisPrepareMapRequest(
                task_type=task_type,
                s3_config=s3_config,
                request_id=request.request_id,
                osm_task=GisOSMTask(
                    coords=(osm.min_lon, osm.min_lat, osm.max_lon, osm.max_lat),
                    **vars(_proto_to_gis_base_task(request, "osm_task")),
                ),
            )
        except Exception as exc:
            raise ValueError(f"Invalid osm_task field assignment: {exc}") from exc

    if task_field == "gml_task":
        gml = request.gml_task
        try:
            return GisPrepareMapRequest(
                task_type=task_type,
                s3_config=s3_config,
                request_id=request.request_id,
                gml_task=GisGMLTask(
                    input_files=list(gml.input_files),
                    epsg_in=gml.epsg_in,
                    epsg_out=gml.epsg_out if gml.HasField("epsg_out") else None,
                    **vars(_proto_to_gis_base_task(request, "gml_task")),
                ),
            )
        except Exception as exc:
            raise ValueError(f"Invalid gml_task field assignment: {exc}") from exc

    raise ValueError("No task provided (must set osm_task or gml_task)")


def handle_prepare_map(
    request: PrepareMapRequest,
    _context: grpc.ServicerContext,
) -> Generator[PrepareMapProgress, None, None]:
    """Streaming PrepareMap handler with heartbeats.

    Runs the Temporal workflow in a background thread and yields
    periodic heartbeat messages until completion.
    """
    logging.info(
        f"PrepareMap request: task_type={request.task_type}, "
        f"request_id={request.request_id}"
    )
    try:
        prepare_req = _build_prepare_map_request(request)
        conf = OmegaConf.structured(prepare_req)
        yaml_str = OmegaConf.to_yaml(conf)

        result_holder: dict[str, GISResult] = {}
        error_holder: dict[str, str] = {}

        def run_workflow() -> None:
            try:
                result_holder["result"] = start_workflow_prepare_map(
                    yaml_str=yaml_str,
                    request_id=request.request_id,
                    temporal_host=TEMPORAL_HOST,
                    timeout_seconds=GIS_TIMEOUT_SECONDS,
                )
            except (RuntimeError, TimeoutError, ConnectionError, OSError) as exc:
                error_holder["error"] = str(exc)

        thread = threading.Thread(target=run_workflow, daemon=True)
        thread.start()

        start_time = time.time()
        while thread.is_alive():
            thread.join(timeout=HEARTBEAT_INTERVAL)
            if thread.is_alive():
                yield PrepareMapProgress(
                    elapsed_seconds=time.time() - start_time,
                    stage="processing",
                    success=False,
                    message="GIS workflow running",
                    request_id=request.request_id,
                )

        elapsed = time.time() - start_time
        if "error" in error_holder:
            logging.error(f"PrepareMap failed: {error_holder['error']}")
            yield PrepareMapProgress(
                elapsed_seconds=elapsed,
                stage="error",
                success=False,
                message=error_holder["error"],
                request_id=request.request_id,
            )
        else:
            result = result_holder["result"]
            logging.info(
                f"PrepareMap completed: success={result.success}, "
                f"s3_url={result.s3_url}"
            )
            yield PrepareMapProgress(
                elapsed_seconds=elapsed,
                stage="completed",
                success=result.success,
                message=result.message,
                s3_url=result.s3_url,
                request_id=result.request_id,
            )

    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        error_msg = f"PrepareMap failed: {str(exc)}"
        logging.error(error_msg)
        yield PrepareMapProgress(
            elapsed_seconds=0.0,
            stage="error",
            success=False,
            message=error_msg,
            request_id=request.request_id,
        )

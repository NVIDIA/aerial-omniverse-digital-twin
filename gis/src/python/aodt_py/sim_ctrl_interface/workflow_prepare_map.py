# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporal workflow for GIS map preparation.

Thin orchestration wrapper around the single activity.
"""

import argparse
import os
import asyncio
import concurrent.futures
import logging
import uuid
from datetime import timedelta
from omegaconf import OmegaConf
from temporalio import workflow
from temporalio.common import RetryPolicy
with workflow.unsafe.imports_passed_through():
    from aodt_py.sim_ctrl_interface.activity_prepare_map import gis_prepare_map_activity
    from aodt_py.sim_ctrl_interface.models import (
        GISResult,
        GMLTask,
        GisPrepareMapRequest,
        S3UploadConfig,
        OSMTask,
        TaskType,
    )


@workflow.defn(name="gis_prepare_map_wf")
class GISPrepareMapWorkflow:
    """Temporal workflow for GIS map preparation.

    One workflow instance = one GIS map request.
    The control plane starts this via Temporal client and awaits the result.
    """

    @workflow.run
    async def run(self, yaml_str: str) -> GISResult:
        """Execute the GIS map preparation workflow."""
        workflow.logger.info("received `gis_prepare_map_activity` request.")
        return await workflow.execute_activity(
            gis_prepare_map_activity,
            yaml_str,
            start_to_close_timeout=timedelta(minutes=60),
            heartbeat_timeout=timedelta(minutes=2),
            retry_policy=RetryPolicy(
                maximum_attempts=1,
                non_retryable_error_types=["RuntimeError", "ValueError"],
            ),
        )


def _build_cli_parser() -> argparse.ArgumentParser:
    """Build CLI parser for local workflow execution."""
    parser = argparse.ArgumentParser(
        description=(
            "Run GISPrepareMapWorkflow locally with WorkflowEnvironment "
            "(starts a local Temporal test server)."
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
        required=True,
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR). Default: INFO.",
    )
    return parser


def _build_sample_request(task_type: TaskType, s3_endpoint_url: str) -> GisPrepareMapRequest:
    """Build sample request payload, mirroring activity local main."""
    access_key = os.environ.get("AWS_ACCESS_KEY_ID", "aodtadmin")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY", "aodtadmin")
    s3_config = S3UploadConfig(
        bucket="warehouse",
        folder_key="demo_gis_aerial",
        endpoint_url=s3_endpoint_url,
        region="us-east-1",
        access_key=access_key,
        secret_key=secret_key,
        provider="s3compatible",
    )
    request_id = "aerial-prepare-map-workflow-test-001"

    match task_type:
        case TaskType.OSM:
            return GisPrepareMapRequest(
                task_type=TaskType.OSM,
                s3_config=s3_config,
                request_id=request_id,
                osm_task=OSMTask(
                    coords=(-122.33, 47.61, -122.32, 47.62),
                    include_elevation=True,
                ),
            )
        case TaskType.GML:
            return GisPrepareMapRequest(
                task_type=TaskType.GML,
                s3_config=s3_config,
                request_id=request_id,
                gml_task=GMLTask(
                    input_files=[
                        "demo_gis_aerial/53393597_bldg_6697_2_op.gml",
                        "demo_gis_aerial/53393598_bldg_6697_2_op.gml",
                    ],
                    epsg_in="6697",
                    include_elevation=True,
                ),
            )
        case _:
            raise ValueError(f"Invalid task type: {task_type}")


async def _run_workflow_local(yaml_str: str) -> GISResult:
    """Execute workflow against a local Temporal test server."""
    import tempfile
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Worker

    task_queue = "gis-prepare-map-local-queue"
    workflow_id = f"gis-prepare-map-local-{uuid.uuid4().hex[:8]}"

    home = os.environ.get("HOME", "")
    home_writable = os.access(home, os.W_OK) if os.path.isdir(home) else False
    if not home_writable:
        os.environ["HOME"] = tempfile.gettempdir()
    try:
        env_cm = await WorkflowEnvironment.start_local()
        async with env_cm as env:
            async with Worker(
                env.client,
                task_queue=task_queue,
                workflows=[GISPrepareMapWorkflow],
                activities=[gis_prepare_map_activity],
                activity_executor=concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                ),
            ):
                return await env.client.execute_workflow(
                    GISPrepareMapWorkflow.run,
                    yaml_str,
                    id=workflow_id,
                    task_queue=task_queue,
                )
    finally:
        if not home_writable:
            os.environ["HOME"] = home


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for local workflow execution."""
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
    s3_endpoint_url = args.s3_endpoint_url
    request = _build_sample_request(task_type, s3_endpoint_url)
    yaml_str = OmegaConf.to_yaml(OmegaConf.structured(request))

    try:
        result = asyncio.run(_run_workflow_local(yaml_str))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.error("Workflow execution failed: %s", exc)
        return 2

    print(result)
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for GIS prepare map workflow using Temporal local test server.

Verifies the two error semantics:
  - Business errors → GISResult(success=False), workflow COMPLETED.
  - Infra errors → RuntimeError propagated, workflow FAILED.
"""

import concurrent.futures
from pathlib import Path
from unittest.mock import patch

import pytest
from temporalio.client import WorkflowFailureError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from aodt_py.sim_ctrl_interface.activity_prepare_map import gis_prepare_map_activity
from aodt_py.sim_ctrl_interface.models import GISResult
from aodt_py.sim_ctrl_interface.workflow_prepare_map import GISPrepareMapWorkflow
from aodt_py.sim_ctrl_interface.models import (
    GisPrepareMapRequest,
    OSMTask,
    S3UploadConfig,
    TaskType,
)
from omegaconf import OmegaConf


_DEFAULT_S3_ENDPOINT_URL = "http://local-s3:9000"
_DEFAULT_REQUEST_ID = "wf-test-001"


@pytest.fixture
def valid_osm_yaml() -> str:
    """Build a valid OSM YAML request string via OmegaConf structured serialization."""
    request = GisPrepareMapRequest(
        task_type=TaskType.OSM,
        s3_config=S3UploadConfig(
            bucket="test-bucket",
            folder_key="output/maps",
            endpoint_url=_DEFAULT_S3_ENDPOINT_URL,
            region="us-east-1",
        ),
        request_id=_DEFAULT_REQUEST_ID,
        osm_task=OSMTask(
            coords=(139.740, 35.660, 139.750, 35.670),
            include_elevation=True,
        ),
    )
    return OmegaConf.to_yaml(OmegaConf.structured(request))


@pytest.fixture
async def workflow_env():
    """Start a Temporal time-skipping test server (bundled, no external binary required)."""
    async with await WorkflowEnvironment.start_time_skipping() as env:
        yield env


async def test_workflow_end_to_end(
    workflow_env: WorkflowEnvironment,
    valid_osm_yaml: str,
) -> None:
    """Test full workflow with mocked activity deps."""
    task_queue = "test-gis-queue"

    with (
        patch("aodt_py.sim_ctrl_interface.activity_prepare_map.generate_usd_map") as mock_gen,
        patch("aodt_py.sim_ctrl_interface.activity_prepare_map.upload_folder_to_s3") as mock_upload,
    ):
        def _write_valid_output(_request: object, output_path: Path) -> None:
            (output_path / "sim").mkdir(parents=True, exist_ok=True)
            (output_path / "viz").mkdir(parents=True, exist_ok=True)
            (output_path / "sim" / "master.usd").write_bytes(b"u" * (11 * 1024))

        mock_gen.side_effect = _write_valid_output
        mock_upload.return_value = None

        async with Worker(
            workflow_env.client,
            task_queue=task_queue,
            workflows=[GISPrepareMapWorkflow],
            activities=[gis_prepare_map_activity],
            activity_executor=concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
            ),
        ):
            result = await workflow_env.client.execute_workflow(
                GISPrepareMapWorkflow.run,
                valid_osm_yaml,
                id="test-wf-001",
                task_queue=task_queue,
            )

    assert isinstance(result, GISResult)
    assert result.success is True
    assert result.request_id == _DEFAULT_REQUEST_ID


async def test_workflow_business_error_invalid_yaml(
    workflow_env: WorkflowEnvironment,
) -> None:
    """Business error: invalid YAML → GISResult(success=False), COMPLETED."""
    task_queue = "test-gis-queue-bad"

    async with Worker(
        workflow_env.client,
        task_queue=task_queue,
        workflows=[GISPrepareMapWorkflow],
        activities=[gis_prepare_map_activity],
        activity_executor=concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
        ),
    ):
        result = await workflow_env.client.execute_workflow(
            GISPrepareMapWorkflow.run,
            "invalid:\n  yaml: true\n",
            id="test-wf-bad",
            task_queue=task_queue,
        )

    assert isinstance(result, GISResult)
    assert result.success is False
    assert "YAML parsing error" in result.message


async def test_workflow_infra_error_usd_gen_fails(
    workflow_env: WorkflowEnvironment,
    valid_osm_yaml: str,
) -> None:
    """Infra error: USD generation RuntimeError → workflow FAILED."""
    task_queue = "test-gis-queue-infra"

    with patch(
        "aodt_py.sim_ctrl_interface.activity_prepare_map.generate_usd_map"
    ) as mock_gen:
        mock_gen.side_effect = RuntimeError("disk full")

        async with Worker(
            workflow_env.client,
            task_queue=task_queue,
            workflows=[GISPrepareMapWorkflow],
            activities=[gis_prepare_map_activity],
            activity_executor=concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
            ),
        ):
            with pytest.raises(WorkflowFailureError):
                await workflow_env.client.execute_workflow(
                    GISPrepareMapWorkflow.run,
                    valid_osm_yaml,
                    id="test-wf-infra",
                    task_queue=task_queue,
                )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for GIS prepare map activity.

Error semantics:
  - Business errors (bad YAML) → GISResult(success=False), workflow COMPLETED.
  - Infra errors (USD gen / S3 upload) → RuntimeError propagated, workflow FAILED.

The activity is sync (def-based). ActivityEnvironment.run() for sync
activities returns the result directly (not a coroutine), so tests
must not await it.
"""

import threading
from pathlib import Path
from unittest.mock import patch
import pytest
from temporalio.testing import ActivityEnvironment
from omegaconf import OmegaConf
from aodt_py.sim_ctrl_interface.activity_prepare_map import gis_prepare_map_activity
from aodt_py.sim_ctrl_interface.gis_yaml_parser import (
    parse_gis_prepare_map_request,
    write_gis_request_yaml_for_upload,
)
from aodt_py.sim_ctrl_interface.models import (
    GISResult,
    GMLTask,
    GisPrepareMapRequest,
    OSMTask,
    S3UploadConfig,
    TaskType,
)


def _default_s3_config() -> S3UploadConfig:
    return S3UploadConfig(
        bucket="test-bucket",
        folder_key="output/maps",
        endpoint_url="http://local-s3:9000",
        region="us-east-1",
    )


@pytest.fixture
def valid_gml_yaml() -> str:
    """Build a valid GML YAML request string via OmegaConf structured serialization."""
    request = GisPrepareMapRequest(
        task_type=TaskType.GML,
        s3_config=_default_s3_config(),
        request_id="act-gml-001",
        gml_task=GMLTask(
            input_files=["/inputs/a.gml", "/inputs/b.gml"],
            epsg_in="6697",
            include_elevation=True,
        ),
    )
    return OmegaConf.to_yaml(OmegaConf.structured(request))


@pytest.fixture
def valid_osm_yaml() -> str:
    """Build a valid OSM YAML request string via OmegaConf structured serialization."""
    request = GisPrepareMapRequest(
        task_type=TaskType.OSM,
        s3_config=_default_s3_config(),
        request_id="act-osm-001",
        osm_task=OSMTask(
            coords=(139.740, 35.660, 139.750, 35.670),
            include_elevation=True,
        ),
    )
    return OmegaConf.to_yaml(OmegaConf.structured(request))


@pytest.fixture
def activity_env() -> ActivityEnvironment:
    """Create a Temporal activity test environment."""
    return ActivityEnvironment()


def _write_valid_output(_request: object, output_path: Path) -> None:
    """Mock for generate_usd_map: create the expected sim/viz directory structure."""
    (output_path / "sim").mkdir(parents=True, exist_ok=True)
    (output_path / "viz").mkdir(parents=True, exist_ok=True)
    (output_path / "sim" / "master.usd").write_bytes(b"u" * (11 * 1024))


def test_activity_success(activity_env: ActivityEnvironment, valid_osm_yaml: str) -> None:
    """Full activity succeeds with mocked generate + folder upload."""
    with (
        patch("aodt_py.sim_ctrl_interface.activity_prepare_map.generate_usd_map") as mock_gen,
        patch("aodt_py.sim_ctrl_interface.activity_prepare_map.upload_folder_to_s3") as mock_upload,
    ):
        mock_gen.side_effect = _write_valid_output
        mock_upload.return_value = None

        result = activity_env.run(gis_prepare_map_activity, valid_osm_yaml)

    assert isinstance(result, GISResult)
    assert result.success is True
    assert result.request_id == "act-osm-001"
    assert result.s3_url == "s3://test-bucket/output/maps"
    assert mock_gen.call_count == 1
    generated_local_path = mock_gen.call_args.args[1]
    assert isinstance(generated_local_path, Path)

    upload_args = mock_upload.call_args
    uploaded_config = upload_args.args[1]
    assert uploaded_config.bucket == "test-bucket"
    assert uploaded_config.folder_key == "output/maps"
    assert uploaded_config.endpoint_url == "http://local-s3:9000"
    assert uploaded_config.region == "us-east-1"


def test_activity_invalid_yaml_missing_section(
    activity_env: ActivityEnvironment,
) -> None:
    """Activity returns business failure for invalid schema."""
    result = activity_env.run(
        gis_prepare_map_activity, "invalid:\n  yaml: true\n"
    )
    assert isinstance(result, GISResult)
    assert result.success is False
    assert "YAML parsing error" in result.message


def test_activity_malformed_yaml_syntax(
    activity_env: ActivityEnvironment,
) -> None:
    """Activity returns business failure for syntactically malformed YAML."""
    result = activity_env.run(
        gis_prepare_map_activity, "{{{{not valid yaml at all"
    )
    assert isinstance(result, GISResult)
    assert result.success is False
    assert "YAML parsing error" in result.message
    assert "Malformed YAML" in result.message


def test_activity_usd_generation_failure_raises(
    activity_env: ActivityEnvironment,
    valid_osm_yaml: str,
) -> None:
    """Infra failure: USD generation RuntimeError propagates (workflow FAILED)."""
    with patch(
        "aodt_py.sim_ctrl_interface.activity_prepare_map.generate_usd_map"
    ) as mock_gen:
        mock_gen.side_effect = RuntimeError("USD generation crashed")

        with pytest.raises(RuntimeError, match="USD generation crashed"):
            activity_env.run(gis_prepare_map_activity, valid_osm_yaml)


def test_activity_s3_upload_failure_raises(
    activity_env: ActivityEnvironment,
    valid_osm_yaml: str,
) -> None:
    """Infra failure: S3 upload RuntimeError propagates (workflow FAILED)."""
    with (
        patch("aodt_py.sim_ctrl_interface.activity_prepare_map.generate_usd_map") as mock_gen,
        patch("aodt_py.sim_ctrl_interface.activity_prepare_map.upload_folder_to_s3") as mock_upload,
    ):
        mock_gen.side_effect = _write_valid_output
        mock_upload.side_effect = RuntimeError("S3 upload failed after 3")

        with pytest.raises(RuntimeError, match="S3 upload failed after 3"):
            activity_env.run(gis_prepare_map_activity, valid_osm_yaml)


def test_activity_value_error_from_generation_returns_business_failure(
    activity_env: ActivityEnvironment,
    valid_osm_yaml: str,
) -> None:
    """Business error from USD generation -> GISResult(success=False), not RuntimeError."""
    with patch(
        "aodt_py.sim_ctrl_interface.activity_prepare_map.generate_usd_map"
    ) as mock_gen:
        mock_gen.side_effect = ValueError("Invalid EPSG code: 9999")

        result = activity_env.run(gis_prepare_map_activity, valid_osm_yaml)

    assert isinstance(result, GISResult)
    assert result.success is False
    assert result.request_id == "act-osm-001"
    assert "Invalid EPSG code" in result.message


def test_replace_gml_input_files_mutates_in_place() -> None:
    """_replace_gml_input_files rewrites input_files to str(Path) entries in order."""
    from aodt_py.sim_ctrl_interface.activity_prepare_map import (
        _replace_gml_input_files,
    )

    task = GMLTask(
        input_files=["/s3/old_a.gml", "/s3/old_b.gml"],
        epsg_in="6697",
        include_elevation=True,
    )

    _replace_gml_input_files(task, [Path("/tmp/a.gml"), Path("/tmp/b.gml")])

    assert task.input_files == [str(Path("/tmp/a.gml")), str(Path("/tmp/b.gml"))]


def test_write_gis_request_yaml_for_upload_sanitizes_credentials(
    tmp_path: Path,
) -> None:
    """Request sidecar is parsed-request YAML and does not leak S3 credentials."""
    request = GisPrepareMapRequest(
        task_type=TaskType.OSM,
        s3_config=S3UploadConfig(
            bucket="test-bucket",
            folder_key="output/maps",
            endpoint_url="http://local-s3:9000",
            region="us-east-1",
            access_key="AKIA_TEST",
            secret_key="SECRET_TEST",
        ),
        request_id="sidecar-osm-001",
        osm_task=OSMTask(
            coords=(139.740, 35.660, 139.750, 35.670),
            include_elevation=True,
        ),
    )
    output_path = tmp_path / "gis_prepare_map_request.yaml"

    write_gis_request_yaml_for_upload(request, output_path)

    assert output_path.is_file()
    yaml_text = output_path.read_text(encoding="utf-8")
    assert "AKIA_TEST" not in yaml_text
    assert "SECRET_TEST" not in yaml_text

    # Sanitizing the uploaded artifact must not mutate the live request object.
    assert request.s3_config.access_key == "AKIA_TEST"
    assert request.s3_config.secret_key == "SECRET_TEST"

    parsed = parse_gis_prepare_map_request(yaml_text)
    assert parsed.request_id == "sidecar-osm-001"
    assert parsed.task_type == TaskType.OSM
    assert parsed.osm_task is not None
    assert parsed.s3_config.access_key == "Hidden for security"
    assert parsed.s3_config.secret_key == "Hidden for security"


def test_activity_gml_happy_path_downloads_then_generates(
    activity_env: ActivityEnvironment,
    valid_gml_yaml: str,
) -> None:
    """GML flow: download inputs, rewrite input_files, then generate, then upload."""
    download_call_args: dict[str, object] = {}
    input_files_at_gen_time: list[list[str]] = []

    def _fake_download(
        keys: list[str], local_dir: Path, s3_config: object
    ) -> list[Path]:
        download_call_args["keys"] = list(keys)
        download_call_args["local_dir"] = local_dir
        download_call_args["s3_config"] = s3_config
        local_dir.mkdir(parents=True, exist_ok=True)
        return [local_dir / "a.gml", local_dir / "b.gml"]

    def _capture_then_write(request: object, output_path: Path) -> None:
        input_files_at_gen_time.append(
            list(request.gml_task.input_files)  # type: ignore[attr-defined]
        )
        _write_valid_output(request, output_path)

    with (
        patch(
            "aodt_py.sim_ctrl_interface.activity_prepare_map.download_s3_keys_to_dir"
        ) as mock_download,
        patch(
            "aodt_py.sim_ctrl_interface.activity_prepare_map.generate_usd_map"
        ) as mock_gen,
        patch(
            "aodt_py.sim_ctrl_interface.activity_prepare_map.upload_folder_to_s3"
        ) as mock_upload,
    ):
        mock_download.side_effect = _fake_download
        mock_gen.side_effect = _capture_then_write
        mock_upload.return_value = None

        result = activity_env.run(gis_prepare_map_activity, valid_gml_yaml)

    assert isinstance(result, GISResult)
    assert result.success is True
    assert result.request_id == "act-gml-001"

    assert mock_download.call_count == 1
    assert download_call_args["keys"] == ["/inputs/a.gml", "/inputs/b.gml"]
    local_dir = download_call_args["local_dir"]
    assert isinstance(local_dir, Path)
    assert local_dir.name == "_gml_inputs"
    s3_config = download_call_args["s3_config"]
    assert s3_config.bucket == "test-bucket"  # type: ignore[attr-defined]

    assert len(input_files_at_gen_time) == 1
    captured = input_files_at_gen_time[0]
    assert len(captured) == 2
    for entry in captured:
        assert entry.endswith(".gml")
        assert "_gml_inputs" in entry

    assert mock_upload.call_count == 1


def test_activity_gml_bad_keys_returns_business_failure(
    activity_env: ActivityEnvironment,
    valid_gml_yaml: str,
) -> None:
    """ValueError from downloader -> GISResult(success=False); generate not called."""
    with (
        patch(
            "aodt_py.sim_ctrl_interface.activity_prepare_map.download_s3_keys_to_dir"
        ) as mock_download,
        patch(
            "aodt_py.sim_ctrl_interface.activity_prepare_map.generate_usd_map"
        ) as mock_gen,
        patch(
            "aodt_py.sim_ctrl_interface.activity_prepare_map.upload_folder_to_s3"
        ) as mock_upload,
    ):
        mock_download.side_effect = ValueError(
            "input_files entries must start with '/': 'inputs/a.gml'"
        )

        result = activity_env.run(gis_prepare_map_activity, valid_gml_yaml)

    assert isinstance(result, GISResult)
    assert result.success is False
    assert result.request_id == "act-gml-001"
    assert "inputs/a.gml" in result.message
    assert mock_gen.call_count == 0
    assert mock_upload.call_count == 0


def test_activity_gml_download_infra_failure_propagates(
    activity_env: ActivityEnvironment,
    valid_gml_yaml: str,
) -> None:
    """RuntimeError from downloader propagates; generate not called (workflow FAILED)."""
    with (
        patch(
            "aodt_py.sim_ctrl_interface.activity_prepare_map.download_s3_keys_to_dir"
        ) as mock_download,
        patch(
            "aodt_py.sim_ctrl_interface.activity_prepare_map.generate_usd_map"
        ) as mock_gen,
        patch(
            "aodt_py.sim_ctrl_interface.activity_prepare_map.upload_folder_to_s3"
        ) as mock_upload,
    ):
        mock_download.side_effect = RuntimeError(
            "S3 connection/credential error: bad endpoint"
        )

        with pytest.raises(RuntimeError, match="S3 connection/credential error"):
            activity_env.run(gis_prepare_map_activity, valid_gml_yaml)

    assert mock_gen.call_count == 0
    assert mock_upload.call_count == 0


def test_heartbeat_cancellation_propagates() -> None:
    """CancelledError from heartbeat during blocking work is propagated."""
    from asyncio import CancelledError
    from aodt_py.sim_ctrl_interface.activity_prepare_map import _run_blocking_with_heartbeats

    blocker = threading.Event()

    with patch(
        "aodt_py.sim_ctrl_interface.activity_prepare_map._safe_heartbeat",
        side_effect=CancelledError("activity cancelled"),
    ):
        with pytest.raises(CancelledError):
            _run_blocking_with_heartbeats(
                "test-stage",
                lambda: blocker.wait(timeout=10),
                heartbeat_interval=0.01,
            )


def test_gml_yaml_helper_round_trips_through_parser(valid_gml_yaml: str) -> None:
    """valid_gml_yaml fixture output parses back to a GML request with matching fields."""
    from aodt_py.sim_ctrl_interface.gis_yaml_parser import (
        parse_gis_prepare_map_request,
    )

    request = parse_gis_prepare_map_request(valid_gml_yaml)
    assert request.task_type == TaskType.GML
    assert request.request_id == "act-gml-001"
    assert request.gml_task is not None
    assert request.gml_task.input_files == ["/inputs/a.gml", "/inputs/b.gml"]
    assert request.s3_config.bucket == "test-bucket"
    assert request.s3_config.folder_key == "output/maps"
    assert request.gml_task.epsg_in == "6697"
    assert request.gml_task.include_elevation is True
    assert request.s3_config.endpoint_url == "http://local-s3:9000"
    assert request.s3_config.region == "us-east-1"


def test_cli_default_s3_endpoint_is_local_s3() -> None:
    """Local activity CLI defaults to the in-compose local S3 endpoint."""
    from aodt_py.sim_ctrl_interface.activity_prepare_map import _build_cli_parser

    args = _build_cli_parser().parse_args([])
    assert args.s3_endpoint_url == "http://local-s3:9000"


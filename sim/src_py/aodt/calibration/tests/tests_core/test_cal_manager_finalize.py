# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for YAML-only finalize_calibration."""

import shutil
from dataclasses import dataclass
from unittest import mock
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, cast

import numpy as np
import pytest
import yaml

from aodt.calibration.adapters.prims import FetcherPrimContainer
from aodt.calibration.cal_records import CalibrationParams
from aodt.fetcher.antenna_prim import PanelPrim
from aodt.fetcher.node_prim import RUPrim

from aodt.calibration import cal_manager
from aodt.calibration import (  # type: ignore[attr-defined]
    CalTargets,
    CalTimeline,
    UeBaselineAngles,
)
from aodt.calibration.tests.calibration_test_utils import (
    CALIBRATED_UE_GPX_SRC,
    make_calibrated_ue_prim,
    make_start_sim_result,
    make_submitted_config,
)
from aodt.calibration.models import MeasurementLink, SimConfigCalibration
from aodt.connector.omni_messages import StartSimResult
from aodt.dt_server.simulation_objects_container import SimulationObjectsContainer
from aodt.fetcher.sim_config_parser import SimConfigContainer
from aodt.utils.return_wrapper import Failure, Success


def _make_soc(
    *,
    sim_cfg_submitted: SimConfigContainer | None = None,
    cal_config: SimConfigCalibration | None = None,
) -> SimulationObjectsContainer:
    """Build the minimal simulation object container needed by finalization."""
    submitted = sim_cfg_submitted or make_submitted_config()
    return SimulationObjectsContainer(
        simulation_state=mock.MagicMock(),
        start_sim_result=make_start_sim_result(),
        mobility_state=mock.MagicMock(),
        cal_config=cal_config if cal_config is not None else submitted.cal,
        sim_cfg_submitted=submitted,
    )


def _no_publish_params() -> CalibrationParams:
    """Params with no artifact S3 target, so only the YAML sidecars upload.

    These tests pin the sidecar half of finalization; the artifact publish is
    a no-op when ``calibration_s3_config`` is None.
    """
    return cast(
        CalibrationParams,
        SimpleNamespace(
            export=SimpleNamespace(calibration_s3_config=None),
            native=SimpleNamespace(locked_codebook=None),
        ),
    )


@dataclass
class _FakeS3Client:
    """Capture uploads made by finalize_calibration."""

    uploaded_files: list[tuple[str, str, str]]
    uploaded_file_contents: dict[str, str]


def _patch_s3(
    monkeypatch: pytest.MonkeyPatch,
    upload_file_result: Callable[[str, str, str], object] | None = None,
) -> _FakeS3Client:
    fake = _FakeS3Client(uploaded_files=[], uploaded_file_contents={})

    def fake_upload_folder_to_s3(
        client: object,
        bucket: str,
        src_dir: str,
        prefix: str,
        max_attempts: int = 3,
    ) -> object:
        _ = client, max_attempts
        count = 0
        src_root = Path(src_dir)
        for path in sorted(src_root.rglob("*")):
            if not path.is_file():
                continue
            rel_path = path.relative_to(src_root).as_posix()
            key = f"{prefix}{rel_path}" if prefix else rel_path
            src_path = str(path)
            fake.uploaded_files.append((src_path, bucket, key))
            fake.uploaded_file_contents[key] = path.read_text(encoding="utf-8")
            if upload_file_result is not None:
                result = upload_file_result(src_path, bucket, key)
                if isinstance(result, Failure):
                    return result
            count += 1
        return Success(count)

    monkeypatch.setattr(
        "aodt.fetcher.s3_handler.S3Config.get_boto3_client",
        lambda _s3_config: fake,
    )
    monkeypatch.setattr(
        "aodt.fetcher.s3_handler.upload_folder_to_s3",
        fake_upload_folder_to_s3,
    )
    return fake


def _cal_prims() -> FetcherPrimContainer:
    return FetcherPrimContainer(
        ru_prims={
            1: RUPrim(
                id=1,
                aerial_gnb_mech_azimuth=12.0,
                # Prim schema constrains these; a real run always fills them.
                aerial_gnb_carrier_freq=3500.0,
                height_m=3.0,
            )
        },
        ue_prims={1: make_calibrated_ue_prim()},
        panel_prims={
            5: PanelPrim(
                id=5,
                antenna_names=["infinitesimal_dipole"],
                reference_freq_mhz=3500.0,
            )
        },
    )


@pytest.mark.parametrize("targets", [None, CalTargets(UEs=True)])
def test_build_params_populates_native_inputs_and_python_export(
    monkeypatch: pytest.MonkeyPatch, targets: object
) -> None:
    """Build native API facts separately from Python publication settings."""
    cfg = make_submitted_config().cal
    assert cfg is not None
    cfg.targets = targets
    cfg.timeline = CalTimeline(start=2, end=8, step=2)
    angles = UeBaselineAngles(angles={7: [[0.0, 0.0, 0.0]] * 9})
    antenna_info = SimpleNamespace(panels=[], patterns=[])
    ssr = SimpleNamespace(
        list_of_hashes=np.array([1], dtype=np.int64),
        geometry_info=SimpleNamespace(
            meters_per_unit=1.0, material_dict={}, vegetation_material_ITUR_dict={}
        ),
        panels=[],
        patterns=[],
        parquet_export_config=None,
        mobility_config=SimpleNamespace(duration=3.0, interval=1.0),
    )
    monkeypatch.setattr(
        cal_manager, "to_emsolver_antenna_info", lambda *_: (antenna_info, 0)
    )
    monkeypatch.setattr(
        cal_manager, "build_ue_baseline_angles", lambda *_, **__: angles
    )
    monkeypatch.setattr(
        cal_manager, "_make_run_output_dir", lambda _: "/tmp/cal_params_test"
    )
    monkeypatch.setattr(cal_manager, "build_debug_output_writer", lambda _: None)

    result = cal_manager.get_params_for_calibration(cast(StartSimResult, ssr), cfg, [])

    assert result is not None
    params = result[0]
    assert params.native is cfg.native
    assert list(params.time_axis) == [2, 4, 6, 8]
    assert params.native.campaign_extent == 9
    assert params.export.local_staging_dir == "/tmp/cal_params_test"
    assert params.native.targets.UEs is (targets is not None)
    if targets is None:
        # A missing cal.targets takes the YAML default: Materials on.
        assert params.native.targets.Materials is True
    assert params.export.calibration_s3_config is not None
    assert params.export.calibration_s3_config.folder_key == "runs/calibration_e2e"


def test_build_params_reports_file_errors_before_the_beam_scan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A missing file and a short file are reported together by the pre-flight."""
    cfg = make_submitted_config().cal
    assert cfg is not None
    cfg.timeline = CalTimeline(start=0, end=2, step=1)
    short = tmp_path / "ru2.csv"
    short.write_text("time,Power_PCI_2\n0,-70.0\n", encoding="utf-8")
    cfg.measurements = [
        MeasurementLink(ru_id=1, ue_id=7, measurement_file=str(tmp_path / "gone.csv")),
        MeasurementLink(ru_id=2, ue_id=7, measurement_file=str(short)),
    ]
    angles = UeBaselineAngles(angles={7: [[0.0, 0.0, 0.0]] * 3})
    ssr = SimpleNamespace(
        list_of_hashes=np.array([1], dtype=np.int64),
        geometry_info=SimpleNamespace(
            meters_per_unit=1.0, material_dict={}, vegetation_material_ITUR_dict={}
        ),
        panels=[],
        patterns=[],
        parquet_export_config=None,
        mobility_config=SimpleNamespace(duration=3.0, interval=1.0),
    )
    monkeypatch.setattr(
        cal_manager,
        "to_emsolver_antenna_info",
        lambda *_: (SimpleNamespace(panels=[], patterns=[]), 0),
    )
    monkeypatch.setattr(
        cal_manager, "build_ue_baseline_angles", lambda *_, **__: angles
    )
    monkeypatch.setattr(cal_manager, "_make_run_output_dir", lambda _: str(tmp_path))

    with pytest.raises(ValueError) as excinfo:
        cal_manager.get_params_for_calibration(cast(StartSimResult, ssr), cfg, [])

    message = str(excinfo.value)
    assert "[FILE] 'gone.csv' does not exist" in message
    assert "ru2.csv" in message


def test_finalize_calibration_uploads_submitted_and_calibrated_yamls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Success uploads submitted archive YAML before runnable calibrated YAML."""
    fake = _patch_s3(monkeypatch)
    soc = _make_soc()
    assert soc.sim_cfg_submitted is not None
    soc.sim_cfg_submitted.db.s3_config.access_key = "asset-key"
    soc.sim_cfg_submitted.db.s3_config.secret_key = "asset-secret"

    result = cal_manager.finalize_calibration(soc, _cal_prims(), _no_publish_params())

    assert isinstance(result, Success)
    assert len(fake.uploaded_files) == 2
    uploaded_keys = [key for _, _, key in fake.uploaded_files]
    assert uploaded_keys == [
        "runs/calibration_e2e/sim_config_submitted_cal.yml",
        "runs/calibration_e2e/sim_config_calibrated.yml",
    ]
    assert [bucket for _, bucket, _ in fake.uploaded_files] == [
        "aerial-data",
        "aerial-data",
    ]

    submitted_body = yaml.safe_load(fake.uploaded_file_contents[uploaded_keys[0]])
    assert "cal" in submitted_body
    assert submitted_body["db"]["sim_id"] == "e2e_test"
    assert submitted_body["db"]["s3_config"]["access_key"] == ""
    assert submitted_body["db"]["s3_config"]["secret_key"] == ""
    assert submitted_body["sim"]["Materials"]["calibration"]["definition"] == []

    body = yaml.safe_load(fake.uploaded_file_contents[uploaded_keys[1]])
    assert "cal" not in body
    assert body["db"]["sim_id"] == "e2e_test_calibrated"
    assert body["sim"]["Materials"]["calibration"]["definition"] == [
        "runs/calibration_e2e/Calibrated/Assets/Materials/materials_calibrated.json"
    ]
    assert body["sim"]["UEs"]["add"][0]["gpx"]["src"] == CALIBRATED_UE_GPX_SRC
    assert (
        body["sim"]["RUs"]["update"][-1]["attributes"]["aerial_gnb_mech_azimuth"]
        == 12.0
    )
    assert body["sim"]["Panels"]["add"][-1]["id"] == 5
    assert body["sim"]["Panels"]["update"][-1]["attributes"]["antenna_names"] == [
        "infinitesimal_dipole"
    ]


def test_finalize_calibration_missing_cal_config_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing calibration config fails before upload."""
    fake = _patch_s3(monkeypatch)
    soc = _make_soc()
    soc.cal_config = None

    result = cal_manager.finalize_calibration(soc, _cal_prims(), _no_publish_params())

    assert isinstance(result, Failure)
    assert not fake.uploaded_files


def test_finalize_calibration_missing_submitted_config_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing submitted config snapshot fails before upload."""
    fake = _patch_s3(monkeypatch)
    soc = _make_soc()
    soc.sim_cfg_submitted = None

    result = cal_manager.finalize_calibration(soc, _cal_prims(), _no_publish_params())

    assert isinstance(result, Failure)
    assert not fake.uploaded_files


def test_finalize_calibration_missing_parquet_export_config_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing parquet export S3 config fails before upload."""
    fake = _patch_s3(monkeypatch)
    soc = _make_soc()
    soc.start_sim_result.parquet_export_config = None

    result = cal_manager.finalize_calibration(soc, _cal_prims(), _no_publish_params())

    assert isinstance(result, Failure)
    assert not fake.uploaded_files


def test_finalize_calibration_contract_failure_prevents_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid calibrated prims fail before YAML serialization and upload."""
    fake = _patch_s3(monkeypatch)
    bad_prims = FetcherPrimContainer(ru_prims={99: RUPrim(id=99)})

    result = cal_manager.finalize_calibration(
        _make_soc(), bad_prims, _no_publish_params()
    )

    assert isinstance(result, Failure)
    assert not fake.uploaded_files


def test_finalize_calibration_build_failure_prevents_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A build failure returns Failure and does not upload YAML."""
    fake = _patch_s3(monkeypatch)

    def fail_build(
        ssr: StartSimResult,
        sim_cfg: SimConfigContainer,
        cal_prims: FetcherPrimContainer,
    ) -> Failure:
        _ = ssr, sim_cfg, cal_prims
        return Failure(-1)

    monkeypatch.setattr(cal_manager, "build_calibrated_sim_config", fail_build)

    published: list[object] = []

    def record_publish(params: object) -> int:
        published.append(params)
        return 0

    monkeypatch.setattr(cal_manager, "_publish_calibrated_outputs", record_publish)

    result = cal_manager.finalize_calibration(
        _make_soc(), _cal_prims(), _no_publish_params()
    )

    assert isinstance(result, Failure)
    assert not fake.uploaded_files
    # The artifact publish prunes every object under the folder_key it did not
    # upload. A failure that needs no S3 access must stop before it, or the
    # shared prefix is left holding new artifacts and no YAML sidecars.
    assert not published


def test_finalize_calibration_publishes_artifacts_before_yaml_sidecars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The artifact publish runs after every offline check, before the sidecars."""
    fake = _patch_s3(monkeypatch)
    sidecars_at_publish: list[int] = []

    def record_publish(_params: object) -> int:
        sidecars_at_publish.append(len(fake.uploaded_files))
        return 0

    monkeypatch.setattr(cal_manager, "_publish_calibrated_outputs", record_publish)

    result = cal_manager.finalize_calibration(
        _make_soc(), _cal_prims(), _no_publish_params()
    )

    assert isinstance(result, Success)
    # Publish happened exactly once, with no sidecar written yet: its prune
    # deletes the previous run's sidecars, so they are rewritten after it.
    assert sidecars_at_publish == [0]
    assert len(fake.uploaded_files) == 2


def test_finalize_calibration_s3_client_failure_returns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S3 client construction errors are reported as Failure."""
    fake = _patch_s3(monkeypatch)

    def raise_client_error(s3_config: object) -> object:
        _ = s3_config
        raise RuntimeError("client boom")

    monkeypatch.setattr(
        "aodt.fetcher.s3_handler.S3Config.get_boto3_client",
        raise_client_error,
    )

    result = cal_manager.finalize_calibration(
        _make_soc(), _cal_prims(), _no_publish_params()
    )

    assert isinstance(result, Failure)
    assert not fake.uploaded_files


def test_finalize_calibration_upload_failure_returns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed submitted YAML upload returns Failure after one attempt."""

    def fail_upload(src_path: str, bucket: str, key: str) -> Failure:
        _ = src_path, bucket, key
        return Failure(-1)

    fake = _patch_s3(monkeypatch, upload_file_result=fail_upload)

    result = cal_manager.finalize_calibration(
        _make_soc(), _cal_prims(), _no_publish_params()
    )

    assert isinstance(result, Failure)
    assert len(fake.uploaded_files) == 1
    assert fake.uploaded_files[0][2] == (
        "runs/calibration_e2e/sim_config_submitted_cal.yml"
    )


def test_finalize_calibration_second_upload_failure_returns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed calibrated YAML upload returns Failure after two attempts."""

    def fail_second_upload(src_path: str, bucket: str, key: str) -> object:
        _ = src_path, bucket
        if key.endswith("sim_config_calibrated.yml"):
            return Failure(-1)
        return Success(None)

    fake = _patch_s3(monkeypatch, upload_file_result=fail_second_upload)

    result = cal_manager.finalize_calibration(
        _make_soc(), _cal_prims(), _no_publish_params()
    )

    assert isinstance(result, Failure)
    assert [key for _, _, key in fake.uploaded_files] == [
        "runs/calibration_e2e/sim_config_submitted_cal.yml",
        "runs/calibration_e2e/sim_config_calibrated.yml",
    ]


def _publish_params(staging_dir: str) -> CalibrationParams:
    """Params with an S3 artifact target pointing at ``staging_dir``."""
    return cast(
        CalibrationParams,
        SimpleNamespace(
            export=SimpleNamespace(
                calibration_s3_config=SimpleNamespace(folder_key="runs/cal"),
                s3_access=SimpleNamespace(bucket="bucket"),
                local_staging_dir=staging_dir,
            ),
        ),
    )


def test_publish_removes_the_minted_staging_dir_after_a_successful_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mkdtemp staging directory has no reader once the artifacts are in S3."""
    monkeypatch.setattr(
        cal_manager, "upload_calibration_output_to_s3", lambda *_, **__: 0
    )
    staging_dir = cal_manager._make_run_output_dir(  # pylint: disable=protected-access
        _publish_params("")
    )
    assert Path(staging_dir).is_dir()

    assert (
        cal_manager._publish_calibrated_outputs(  # pylint: disable=protected-access
            _publish_params(staging_dir)
        )
        == 0
    )

    assert not Path(staging_dir).exists()


def test_publish_keeps_the_staging_dir_when_the_upload_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The failure message promises the local copy survives, so it must."""
    monkeypatch.setattr(
        cal_manager, "upload_calibration_output_to_s3", lambda *_, **__: -1
    )
    staging_dir = cal_manager._make_run_output_dir(  # pylint: disable=protected-access
        _publish_params("")
    )

    assert (
        cal_manager._publish_calibrated_outputs(  # pylint: disable=protected-access
            _publish_params(staging_dir)
        )
        == -1
    )
    cal_manager.discard_minted_staging_dirs()

    assert Path(staging_dir).is_dir()
    assert any(
        r.levelname == "WARNING" and staging_dir in r.getMessage()
        for r in caplog.records
    )
    shutil.rmtree(staging_dir, ignore_errors=True)


def test_publish_never_removes_a_configured_staging_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A caller-configured directory is not ours to delete, upload or not."""
    monkeypatch.setattr(
        cal_manager, "upload_calibration_output_to_s3", lambda *_, **__: 0
    )
    configured = tmp_path / "caller_owned"
    staging_dir = cal_manager._make_run_output_dir(  # pylint: disable=protected-access
        _publish_params(str(configured))
    )
    assert staging_dir == str(configured)

    assert (
        cal_manager._publish_calibrated_outputs(  # pylint: disable=protected-access
            _publish_params(staging_dir)
        )
        == 0
    )
    cal_manager.discard_minted_staging_dirs()

    assert configured.is_dir()

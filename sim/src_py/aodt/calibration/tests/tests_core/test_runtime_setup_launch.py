# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for seam GPU launch validation and recap logging.

These cover ``aodt.calibration.runtime.runtime_setup``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest
import torch

from aodt.calibration.runtime.runtime_setup import (
    validate_gpu_launch,
    log_calibration_recap,
)
from aodt.calibration import CalibrationParamFacts  # type: ignore[attr-defined]
from aodt.calibration.cal_records import CalibrationExportSettings, CalibrationParams


@dataclass
class _PreLaunchParamsRecord:
    """Pre-launch diagnostics params record for skipped placeholder tests."""

    ru_ids: list[str] | None = None


@dataclass
class _StartSimResultRecord:
    """StartSimResult-shaped record for skipped placeholder tests."""

    ru_infos: list[str] | None = None


def _make_calib_params(
    **overrides: bool | int | str | list[str] | None,
) -> CalibrationParams:
    """Build real CalibrationParams for infrastructure tests."""
    params = CalibrationParams(
        num_gpus=cast(int, overrides.pop("num_gpus", 1)),
        native=CalibrationParamFacts(),
        export=CalibrationExportSettings(
            local_staging_dir=cast(
                str, overrides.pop("local_staging_dir", "/tmp/test_out")
            ),
        ),
    )
    if "ru_ids" in overrides:
        setattr(params, "ru_ids", overrides["ru_ids"])
    return params


def _make_prelaunch_params(ru_ids: list[str] | None = None) -> _PreLaunchParamsRecord:
    return _PreLaunchParamsRecord(ru_ids=ru_ids)


def _make_start_sim_result(
    ru_infos: list[str] | None = None,
) -> _StartSimResultRecord:
    return _StartSimResultRecord(ru_infos=ru_infos)


class TestValidateGpuLaunch:
    """Validate single-device launch eligibility without a context wrapper."""

    @pytest.mark.parametrize("variable", ["RANK", "WORLD_SIZE", "LOCAL_RANK"])
    def test_distributed_environment_rejected_for_single_gpu(
        self, monkeypatch: pytest.MonkeyPatch, variable: str
    ) -> None:
        """Distributed environment rejected for single gpu."""
        for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv(variable, "0")
        assert validate_gpu_launch(1) is False

    def test_default_request_and_missing_device(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Default request and missing device."""
        for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        assert validate_gpu_launch(None) is True
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
        assert validate_gpu_launch(1) is False

    def test_num_gpus_zero_returns_error(self) -> None:
        """Num_gpus <= 0 must return error context."""
        ctx = validate_gpu_launch(0)
        assert ctx is False

    def test_num_gpus_negative_returns_error(self) -> None:
        """Verify negative num_gpus returns error context."""
        ctx = validate_gpu_launch(-1)
        assert ctx is False

    def test_single_gpu_no_torchrun(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Single GPU without RANK/WORLD_SIZE env vars -> normal context."""
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.setattr(
            torch.cuda,
            "is_available",
            lambda: True,
        )
        monkeypatch.setattr(
            torch.cuda,
            "device_count",
            lambda: 1,
        )
        ctx = validate_gpu_launch(1)
        assert ctx is True

    def test_single_gpu_without_cuda_returns_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Single GPU request requires CUDA availability."""
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.setattr(
            torch.cuda,
            "is_available",
            lambda: False,
        )
        ctx = validate_gpu_launch(1)
        assert ctx is False

    def test_torchrun_world_size_mismatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Any torchrun-style environment returns an error."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "4")
        monkeypatch.setenv("LOCAL_RANK", "0")
        ctx = validate_gpu_launch(2)
        assert ctx is False

    def test_torchrun_world_size_matches(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Matching RANK/WORLD_SIZE is still unsupported."""
        monkeypatch.setenv("RANK", "1")
        monkeypatch.setenv("WORLD_SIZE", "2")
        monkeypatch.setenv("LOCAL_RANK", "1")
        ctx = validate_gpu_launch(2)
        assert ctx is False

    def test_num_gpus_gt_one_returns_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Num_gpus > 1 is rejected before any launch path."""
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        ctx = validate_gpu_launch(2)
        assert ctx is False


@pytest.mark.skip(reason="log_pre_launch_diagnostics() not yet implemented")
class TestLogPreLaunchDiagnostics:
    """Placeholder: wire to log_pre_launch_diagnostics() once it exists."""

    def test_with_ssr_and_ru_infos(self) -> None:
        """Validates SSR + params fixture construction."""
        ssr = _make_start_sim_result(ru_infos=["ru0"])
        params = _make_prelaunch_params(ru_ids=["id_1"])
        print("[LogPreLaunch] with SSR + ru_infos")
        assert ssr.ru_infos == ["ru0"]
        assert params.ru_ids == ["id_1"]

    def test_with_none_ssr(self) -> None:
        """Verify pre-launch params when SSR is None."""
        params = _make_prelaunch_params()
        print("[LogPreLaunch] SSR=None")
        assert params.ru_ids is None

    def test_ssr_without_ru_infos(self) -> None:
        """Verify SSR without ru_infos defaults to None."""
        ssr = _make_start_sim_result()
        params = _make_prelaunch_params()
        assert ssr.ru_infos is None
        assert params.ru_ids is None


class TestLogCalibrationRecap:  # pylint: disable=too-few-public-methods
    """Verify log_calibration_recap runs without error."""

    def test_basic_recap(self) -> None:
        """Runs without error with minimal args (no sim_id: stage E)."""
        params = _make_calib_params()
        log_calibration_recap(
            2,
            params.native.targets,
            params.export.local_staging_dir,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

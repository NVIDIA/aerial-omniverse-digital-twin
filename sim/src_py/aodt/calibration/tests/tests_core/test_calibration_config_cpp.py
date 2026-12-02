# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public calibration configuration boundary tests.

The native core owns CalibrationConfig, its resolvers, and phase seeding.
Python receives only the total epoch operation and CalibrationParamFacts.
"""

import pytest
from pydantic import ValidationError

from aodt.calibration import (  # type: ignore[attr-defined]
    CalibrationParamFacts,
    calibration_total_epochs,
)
from aodt.calibration.cal_records import CalibrationParams


def test_native_default_epoch_total_is_exposed_without_schedule_state() -> None:
    """The declared native schedule totals 3000 epochs (500 + 500 + 2000)."""
    assert calibration_total_epochs() == 3000


def test_epoch_budget_is_not_a_calibration_input() -> None:
    """The epoch budget comes only from the declared schedule."""
    assert not hasattr(CalibrationParamFacts(), "epochs_override")
    with pytest.raises(TypeError):
        calibration_total_epochs(3)


def test_native_facts_carry_no_gate_synthetic_or_staging_field() -> None:
    """The run's gate and synthetic switches and the staging dir are not API inputs."""
    facts = CalibrationParamFacts()
    for removed in ("is_e2e_gate", "is_synthetic", "calibration_local_staging_dir"):
        assert not hasattr(facts, removed)


def test_run_envelope_has_one_native_owner_and_separate_export_settings() -> None:
    """Keep copied native facts independent of Python publication settings."""
    params = CalibrationParams()
    assert set(CalibrationParams.model_fields) == {
        "locked_beam_id_to_slot",
        "native",
        "export",
        "time_axis",
        "num_gpus",
    }
    params.native.targets.UEs = True
    params.export.output_display_root = "s3://bucket/run"
    copied = params.model_copy(deep=True)
    copied.native.targets.UEs = False
    assert params.native.targets.UEs is True
    assert copied.export.output_display_root == "s3://bucket/run"
    for removed in (
        "ue_ant_idx",
        "ru_ant_idx",
        "calibration_target",
        "epochs_per_phase_override",
    ):
        with pytest.raises(ValidationError):
            CalibrationParams.model_validate({removed: 0})

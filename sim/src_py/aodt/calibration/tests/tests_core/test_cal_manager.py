# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Minimal tests for cal_manager.get_params_for_calibration inputs."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

try:
    from aodt.calibration.cal_manager import (
        get_params_for_calibration,
        require_single_element_ue_panels,
    )

    _HAS_MODULE = True
except ImportError:
    _HAS_MODULE = False

pytestmark = pytest.mark.skipif(
    not _HAS_MODULE,
    reason="requires aodt.calibration.cal_manager (and its transitive deps)",
)


@dataclass
class _StartSimResultRecord:
    """StartSimResult-shaped record for early-return tests."""

    list_of_hashes: dict[str, str] | None


@dataclass
class _CalibrationOutputRecord:
    """cal.output-shaped record for folder_key validation tests."""

    folder_key: str


@dataclass
class _CalibrationConfigRecord:
    """Truthy calibration config placeholder for early-return tests."""

    output: _CalibrationOutputRecord | None = None


def test_returns_none_no_geometry() -> None:
    """Must return None when list_of_hashes is missing."""
    ssr = _StartSimResultRecord(list_of_hashes=None)
    cal_cfg = _CalibrationConfigRecord()
    mobility_users: list[int] = []

    result = get_params_for_calibration(
        ssr,  # type: ignore[arg-type]
        cal_cfg,  # type: ignore[arg-type]
        mobility_users,
    )
    print(f"DEBUG: result (no geometry) = {result}")
    assert result is None


def test_returns_none_no_cal_cfg() -> None:
    """Must return None when cal_cfg is falsy."""
    ssr = _StartSimResultRecord(list_of_hashes={"present": "yes"})
    mobility_users: list[int] = []

    result = get_params_for_calibration(
        ssr,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        mobility_users,
    )
    print(f"DEBUG: result (no cal_cfg) = {result}")
    assert result is None


def test_returns_none_blank_folder_key() -> None:
    """Must return None when cal.output.folder_key is empty/whitespace."""
    ssr = _StartSimResultRecord(list_of_hashes={"present": "yes"})
    cal_cfg = _CalibrationConfigRecord(
        output=_CalibrationOutputRecord(folder_key="   ")
    )
    mobility_users: list[int] = []

    result = get_params_for_calibration(
        ssr,  # type: ignore[arg-type]
        cal_cfg,  # type: ignore[arg-type]
        mobility_users,
    )
    print(f"DEBUG: result (blank folder_key) = {result}")
    assert result is None


def _ue_scene(ue_panel_h: int, ue_panel_v: int) -> SimpleNamespace:
    """Scene with a 4x4 RU panel (index 0) and a UE panel (index 1)."""
    return SimpleNamespace(
        panels=[
            SimpleNamespace(num_loc_antenna_horz=4, num_loc_antenna_vert=4),
            SimpleNamespace(
                num_loc_antenna_horz=ue_panel_h, num_loc_antenna_vert=ue_panel_v
            ),
        ],
        ue_infos=[SimpleNamespace(rx_id=7, panel_id=[1])],
    )


def test_single_element_ue_panel_is_accepted() -> None:
    """A 1x1 UE panel passes, whatever the RU panel size."""
    require_single_element_ue_panels(_ue_scene(1, 1))  # type: ignore[arg-type]


@pytest.mark.parametrize("n_hor, n_ver", [(2, 1), (1, 2), (2, 2)])
def test_multi_element_ue_panel_is_refused(n_hor: int, n_ver: int) -> None:
    """A UE panel with more than one element names the UE, panel and grid."""
    with pytest.raises(
        ValueError, match=r"\[UE_PANEL_NOT_SINGLE_ELEMENT\] UE 7"
    ) as exc:
        require_single_element_ue_panels(_ue_scene(n_hor, n_ver))  # type: ignore[arg-type]
    assert f"{n_hor}x{n_ver}" in str(exc.value)

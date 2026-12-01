# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test aodt.config.scenario_handler functions."""

import json
import logging
from csv import writer
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import pytest
from aodt.fetcher.antenna_prim import deploy_antennas_and_patterns
from aodt.fetcher.sim_config_parser import (
    SimConfigPanel,
    AddPanel,
    UpdateAttrGroup,
)
from aodt.utils.return_wrapper import is_failure


@pytest.fixture(scope="session", name="panel_asset_file")
def fixture_panel_asset_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a temporary panel.json asset file for testing.

    This fixture creates a panel.json file in a temporary directory that persists
    for the entire test session and is automatically cleaned up afterwards.
    Uses tmp_path_factory for session-scoped temporary directory creation.

    Returns:
        Path: Path to the temporary panel.json file.
    """
    tmp_dir = tmp_path_factory.mktemp("assets")
    panel_file = tmp_dir / "panel.json"

    panel_data = {
        "id": {
            "displayName": "Panel ID",
            "doc": "The id of the antenna panel.",
            "value": 0,
        },
        "antenna_names": {
            "displayName": "Antenna Names",
            "doc": "The antenna element names in the panel.",
            "value": [
                "halfwave_dipole",
                "halfwave_dipole",
                "halfwave_dipole",
                "halfwave_dipole",
            ],
        },
        "dual_polarized": {
            "displayName": "Dual Polarized",
            "doc": "Whether the panel is dual polarized.",
            "value": True,
        },
        "reference_freq_mhz": {
            "displayName": "Reference Frequency (MHz)",
            "doc": "The reference frequency (MHz) of the panel.",
            "value": 3600.0,
        },
        "antenna_spacing_horz_mm": {
            "displayName": "Horizontal Spacing (mm)",
            "doc": "The horizontal spacing (mm) between antenna elements.",
            "value": 46.0,
        },
        "antenna_spacing_vert_mm": {
            "displayName": "Vertical Spacing (mm)",
            "doc": "The vertical spacing (mm) between antenna elements.",
            "value": 46.0,
        },
        "num_loc_antenna_horz": {
            "displayName": "Num Horizontal Elements",
            "doc": "The number of horizontal antenna elements in the panel.",
            "value": 1,
        },
        "num_loc_antenna_vert": {
            "displayName": "Num Vertical Elements",
            "doc": "The number of vertical antenna elements in the panel.",
            "value": 2,
        },
        "antenna_roll_angle_first_polz_degree": {
            "displayName": "Roll First Pol Element (degrees)",
            "doc": "The roll angle (degrees) of the first polarization element.",
            "value": 0.0,
        },
        "antenna_roll_angle_second_polz_degree": {
            "displayName": "Roll Second Pol Element (degrees)",
            "doc": "The roll angle (degrees) of the second polarization element.",
            "value": 90.0,
        },
        "thetas": {
            "displayName": "Thetas",
            "doc": "The theta values (radians) for the antenna pattern.",
            "value": [],
        },
        "phis": {
            "displayName": "Phis",
            "doc": "The phi values (radians) for the antenna pattern.",
            "value": [],
        },
    }

    with open(panel_file, "w", encoding="utf-8") as f:
        json.dump(panel_data, f, indent=2)

    return panel_file


@dataclass
class CreatePatternParams:
    """Create pattern parameters."""

    is_per_element_file: bool
    n_horz: int
    n_vert: int
    n_pol: int


def _create_test_pattern_file(pattern_file: Path, params: CreatePatternParams) -> Path:
    """Create a test pattern file."""
    data2write: list[list[object]] = []
    n_horz = params.n_horz
    n_vert = params.n_vert
    n_pol = params.n_pol
    n_elements = int(n_horz * n_vert * n_pol)
    thetas = [0, 180, 3]
    phis = [0, 359, 4]

    if not params.is_per_element_file:
        data2write.append(["[Antenna panel parameters]"])
        data2write.append([f"HorizontalElements {n_horz}"])
        data2write.append([f"VerticalElements {n_vert}"])
        data2write.append([f"DualPolarized {n_pol == 2}"])
        data2write.append(["HorizontalSpacing 46"])
        data2write.append(["VerticalSpacing 46"])
        data2write.append(["RollAngleFirstPolarization 0"])
        data2write.append(["RollAngleSecondPolarization 90"])
    # Always write thetas and phis
    data2write.append([f"Thetas {' '.join([str(theta) for theta in thetas])}"])
    data2write.append([f"Phis {' '.join([str(phi) for phi in phis])}"])
    data2write.append(["Frequencies 1"])
    data2write.append([])

    for idx in range(n_elements):
        if not params.is_per_element_file:
            data2write.append([f"[Antenna {idx+1}]"])
        data2write.append(["Frequency 3600000000"])
        data2write.append(
            ["Theta", "Phi", "EThetaReal", "EThetaImag", "EPhiReal", "EPhiImag"]
        )
        for theta in np.linspace(thetas[0], thetas[1], thetas[2]):
            for phi in np.linspace(phis[0], phis[1], phis[2]):
                data2write.append([theta, phi, 1, 0, 1, 0])
        if not params.is_per_element_file:
            data2write.append([f"[End Antenna {idx+1}]"])
        data2write.append([])

    with open(pattern_file, "w", encoding="utf-8") as f:
        w = writer(f)
        w.writerows(data2write)
    return pattern_file


@dataclass
class DeployAntennasAndPatternsBuiltInTest:
    """Test deploy_antennas_and_patterns function."""

    name: str
    sim_config_panel: SimConfigPanel
    is_failure: bool


DEPLOY_ANTENNAS_AND_PATTERNS_BUILT_IN_TEST_CASES = [
    DeployAntennasAndPatternsBuiltInTest(
        name="normal_two_panels",
        sim_config_panel=SimConfigPanel(
            default="",  # Will be replaced by fixture
            add=[
                AddPanel(id=1),
                AddPanel(id=2),
            ],
            update=[
                UpdateAttrGroup(
                    ids=[1],
                    attributes={
                        "antenna_names": ["isotropic", "isotropic"],
                        "dual_polarized": True,
                        "reference_freq_mhz": 3600.0,
                        "antenna_spacing_horz_mm": 46.0,
                        "antenna_spacing_vert_mm": 46.0,
                        "num_loc_antenna_horz": 1,
                        "num_loc_antenna_vert": 1,
                    },
                ),
                UpdateAttrGroup(
                    ids=[2],
                    attributes={
                        "antenna_names": ["halfwave_dipole"],
                        "dual_polarized": True,
                        "reference_freq_mhz": 3600.0,
                        "antenna_spacing_horz_mm": 46.0,
                        "antenna_spacing_vert_mm": 46.0,
                        "num_loc_antenna_horz": 1,
                        "num_loc_antenna_vert": 2,
                    },
                ),
            ],
        ),
        is_failure=False,
    ),
    DeployAntennasAndPatternsBuiltInTest(
        name="inconsistent_panel_size",
        sim_config_panel=SimConfigPanel(
            default="",  # Will be replaced by fixture
            add=[
                AddPanel(id=1),
            ],
            update=[
                UpdateAttrGroup(
                    ids=[1],
                    attributes={
                        "antenna_names": ["isotropic", "isotropic"],
                        "dual_polarized": True,
                        "reference_freq_mhz": 3600.0,
                        "antenna_spacing_horz_mm": 46.0,
                        "antenna_spacing_vert_mm": 46.0,
                        "num_loc_antenna_horz": 1,
                        "num_loc_antenna_vert": 2,
                    },
                ),
            ],
        ),
        is_failure=True,
    ),
    DeployAntennasAndPatternsBuiltInTest(
        name="inconsistent_reference_frequency",
        sim_config_panel=SimConfigPanel(
            default="",
            add=[
                AddPanel(id=1),
                AddPanel(id=2),
            ],
            update=[
                UpdateAttrGroup(
                    ids=[1],
                    attributes={
                        "antenna_names": ["isotropic", "isotropic"],
                        "dual_polarized": True,
                        "reference_freq_mhz": 3600.0,
                        "antenna_spacing_horz_mm": 46.0,
                        "antenna_spacing_vert_mm": 46.0,
                        "num_loc_antenna_horz": 1,
                        "num_loc_antenna_vert": 2,
                    },
                ),
                UpdateAttrGroup(
                    ids=[2],
                    attributes={
                        "reference_freq_mhz": 2000.0,
                    },
                ),
            ],
        ),
        is_failure=True,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    DEPLOY_ANTENNAS_AND_PATTERNS_BUILT_IN_TEST_CASES,
    ids=[tc.name for tc in DEPLOY_ANTENNAS_AND_PATTERNS_BUILT_IN_TEST_CASES],
)
def test_deploy_antennas_and_patterns_built_in(
    test_case: DeployAntennasAndPatternsBuiltInTest,
    panel_asset_file: Path,
) -> None:
    """Test deploy_antennas_and_patterns function."""
    # Update the SimConfigPanel with the actual fixture path
    sim_config_panel = replace(
        test_case.sim_config_panel, default=str(panel_asset_file)
    )
    res = deploy_antennas_and_patterns(sim_config_panel)
    assert is_failure(res) is test_case.is_failure


def test_deploy_antennas_and_patterns_import_panel_and_patterns(
    tmp_path: Path, panel_asset_file: Path
) -> None:
    """Test deploy_antennas_and_patterns function with imported panel and patterns."""
    pattern_file = tmp_path / "test_pattern.csv"
    panel_file = tmp_path / "test_panel.csv"
    _create_test_pattern_file(
        panel_file,
        CreatePatternParams(is_per_element_file=False, n_horz=1, n_vert=2, n_pol=2),
    )
    _create_test_pattern_file(
        pattern_file,
        CreatePatternParams(is_per_element_file=True, n_horz=1, n_vert=1, n_pol=1),
    )

    sim_config_panel = SimConfigPanel(
        default=str(panel_asset_file),
        add=[
            AddPanel(id=1, panel_file=str(panel_file)),
            AddPanel(id=2),
        ],
        update=[
            UpdateAttrGroup(
                ids=[2],
                attributes={
                    "antenna_names": [str(pattern_file), str(pattern_file)],
                    "dual_polarized": False,
                    "num_loc_antenna_horz": 1,
                    "num_loc_antenna_vert": 2,
                },
            ),
        ],
    )
    res = deploy_antennas_and_patterns(sim_config_panel)
    assert is_failure(res) is False


def _panel_config(panel_asset_file: Path, panel_file: Path) -> SimConfigPanel:
    return SimConfigPanel(
        default=str(panel_asset_file),
        add=[AddPanel(id=1, panel_file=str(panel_file))],
    )


def test_element_count_mismatch_logs_validation_detail(
    tmp_path: Path,
    panel_asset_file: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A wrong element count must log the ValueError from _validate_file."""
    panel_file = tmp_path / "count.csv"
    _create_test_pattern_file(
        panel_file,
        CreatePatternParams(is_per_element_file=False, n_horz=1, n_vert=1, n_pol=2),
    )
    text = panel_file.read_text(encoding="utf-8")
    panel_file.write_text(
        text.replace("HorizontalElements 1", "HorizontalElements 2", 1),
        encoding="utf-8",
    )

    with caplog.at_level(logging.ERROR):
        res = deploy_antennas_and_patterns(_panel_config(panel_asset_file, panel_file))

    assert is_failure(res)
    assert "Failed to validate antenna patterns:" in caplog.text
    assert "Number of antenna elements found (2)" in caplog.text
    assert "horizontal (2)" in caplog.text
    assert "vertical (1)" in caplog.text


def test_frequency_mismatch_logs_validation_detail(
    tmp_path: Path,
    panel_asset_file: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A differing element frequency must log the ValueError from _validate_file."""
    panel_file = tmp_path / "freq.csv"
    _create_test_pattern_file(
        panel_file,
        CreatePatternParams(is_per_element_file=False, n_horz=1, n_vert=1, n_pol=2),
    )
    text = panel_file.read_text(encoding="utf-8")
    first = text.find("Frequency 3600000000")
    second = text.find("Frequency 3600000000", first + 1)
    assert second != -1
    old = "Frequency 3600000000"
    text = text[:second] + "Frequency 3700000000" + text[second + len(old) :]
    panel_file.write_text(text, encoding="utf-8")

    with caplog.at_level(logging.ERROR):
        res = deploy_antennas_and_patterns(_panel_config(panel_asset_file, panel_file))

    assert is_failure(res)
    assert "Failed to validate antenna patterns:" in caplog.text
    assert "All antennas should have the same frequency" in caplog.text
    assert "3700.0" in caplog.text


def _write_panel(panel_file: Path, n_horz: int, n_vert: int, n_pol: int) -> None:
    _create_test_pattern_file(
        panel_file,
        CreatePatternParams(
            is_per_element_file=False, n_horz=n_horz, n_vert=n_vert, n_pol=n_pol
        ),
    )


def test_missing_end_before_next_antenna_fails(
    tmp_path: Path,
    panel_asset_file: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A new [Antenna without a preceding [End must fail."""
    panel_file = tmp_path / "missing_mid_end.csv"
    _write_panel(panel_file, n_horz=1, n_vert=1, n_pol=2)
    text = panel_file.read_text(encoding="utf-8")
    panel_file.write_text(text.replace("[End Antenna 1]", "", 1), encoding="utf-8")

    with caplog.at_level(logging.ERROR):
        res = deploy_antennas_and_patterns(_panel_config(panel_asset_file, panel_file))

    assert is_failure(res)
    assert "Failed to parse antenna patterns:" in caplog.text
    assert "Missing [End before [Antenna 2]" in caplog.text


def test_missing_final_end_fails(
    tmp_path: Path,
    panel_asset_file: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The last panel section must be closed with [End."""
    panel_file = tmp_path / "missing_final_end.csv"
    _write_panel(panel_file, n_horz=1, n_vert=1, n_pol=1)
    text = panel_file.read_text(encoding="utf-8")
    panel_file.write_text(text.replace("[End Antenna 1]", "", 1), encoding="utf-8")

    with caplog.at_level(logging.ERROR):
        res = deploy_antennas_and_patterns(_panel_config(panel_asset_file, panel_file))

    assert is_failure(res)
    assert "Missing [End for [Antenna 1]" in caplog.text


def test_end_without_open_antenna_fails(
    tmp_path: Path,
    panel_asset_file: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """[End before any [Antenna section must fail."""
    panel_file = tmp_path / "end_first.csv"
    _write_panel(panel_file, n_horz=1, n_vert=1, n_pol=1)
    text = panel_file.read_text(encoding="utf-8")
    panel_file.write_text(
        text.replace("[Antenna 1]", "[End Antenna 1]", 1),
        encoding="utf-8",
    )

    with caplog.at_level(logging.ERROR):
        res = deploy_antennas_and_patterns(_panel_config(panel_asset_file, panel_file))

    assert is_failure(res)
    assert "no open [Antenna" in caplog.text


def test_short_section_with_end_logs_row_count(
    tmp_path: Path,
    panel_asset_file: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A short [Antenna block that still has [End reports the row count."""
    panel_file = tmp_path / "short_rows.csv"
    _write_panel(panel_file, n_horz=1, n_vert=1, n_pol=1)
    lines = panel_file.read_text(encoding="utf-8").splitlines(keepends=True)
    removed = False
    kept: list[str] = []
    for line in lines:
        if not removed and line.startswith("0.0,"):
            removed = True
            continue
        kept.append(line)
    assert removed
    panel_file.write_text("".join(kept), encoding="utf-8")

    with caplog.at_level(logging.ERROR):
        res = deploy_antennas_and_patterns(_panel_config(panel_asset_file, panel_file))

    assert is_failure(res)
    assert "does not match the number of thetas * number of phis" in caplog.text


def test_per_element_file_without_section_markers_loads(
    tmp_path: Path, panel_asset_file: Path
) -> None:
    """A per-element pattern file has no [Antenna or [End markers."""
    pattern_file = tmp_path / "element.csv"
    _create_test_pattern_file(
        pattern_file,
        CreatePatternParams(is_per_element_file=True, n_horz=1, n_vert=1, n_pol=1),
    )
    sim_config_panel = SimConfigPanel(
        default=str(panel_asset_file),
        add=[AddPanel(id=1)],
        update=[
            UpdateAttrGroup(
                ids=[1],
                attributes={
                    "antenna_names": [str(pattern_file)],
                    "dual_polarized": False,
                    "num_loc_antenna_horz": 1,
                    "num_loc_antenna_vert": 1,
                },
            ),
        ],
    )
    res = deploy_antennas_and_patterns(sim_config_panel)
    assert is_failure(res) is False

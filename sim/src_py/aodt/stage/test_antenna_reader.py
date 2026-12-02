# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test antenna stage read functionality."""

from typing import Dict, Any
from dataclasses import dataclass
import pytest
from pxr import Usd, Sdf
from aodt.stage.antenna_reader import (
    PatternIDAssigner,
    read_antenna_panel,
    read_antenna_pattern,
    read_antenna_panels_and_patterns,
    is_panels_valid,
)


def test_pattern_id_assigner() -> None:
    """Test the PatternIDAssigner class functionality."""
    assigner = PatternIDAssigner()

    assert assigner.get_id("isotropic") == 0
    assert assigner.get_id("infinitesimal_dipole") == 1
    assert assigner.get_id("halfwave_dipole") == 2
    assert assigner.get_id("rec_microstrip_patch") == 3
    assert assigner.get_id("threeGPP_38901") == 4
    assert assigner.get_id("polarized_isotropic") == 5

    assert assigner.get_id("custom_pattern1") == 100
    assert assigner.get_id("custom_pattern2") == 101

    assert assigner.get_id("custom_pattern1") == 100
    assert assigner.get_id("isotropic") == 0


def create_test_stage() -> Usd.Stage:
    """Create an in-memory USD stage for testing."""
    stage = Usd.Stage.CreateInMemory()

    stage.DefinePrim("/AntennaPatterns", "Xform")
    stage.DefinePrim("/Panels", "Xform")
    return stage


def add_pattern_to_stage(  # type: ignore[explicit-any]
    stage: Usd.Stage, pattern_name: str, pattern_data: Dict[str, Any]
) -> None:
    """Add an antenna pattern to the test stage."""
    pattern_path = f"/AntennaPatterns/{pattern_name}"
    pattern_prim = stage.DefinePrim(pattern_path, "Xform")

    pattern_prim.CreateAttribute(
        "aerial:pattern:ampls_theta", Sdf.ValueTypeNames.Float2Array
    ).Set(pattern_data.get("ampls_theta", [(1.0, 0.0)]))
    pattern_prim.CreateAttribute(
        "aerial:pattern:ampls_phi", Sdf.ValueTypeNames.Float2Array
    ).Set(pattern_data.get("ampls_phi", [(1.0, 0.0)]))


def add_panel_to_stage(  # type: ignore[explicit-any]
    stage: Usd.Stage, panel_name: str, panel_data: Dict[str, Any]
) -> None:
    """Add an antenna panel to the test stage."""
    panel_path = f"/Panels/{panel_name}"
    panel_prim = stage.DefinePrim(panel_path, "Xform")

    panel_prim.CreateAttribute(
        "aerial:panel:antenna_elements", Sdf.ValueTypeNames.StringArray
    ).Set(panel_data.get("antenna_elements", ["isotropic"]))
    panel_prim.CreateAttribute(
        "aerial:panel:num_horizontal_elements", Sdf.ValueTypeNames.Int
    ).Set(panel_data.get("num_horizontal_elements", 1))
    panel_prim.CreateAttribute(
        "aerial:panel:num_vertical_elements", Sdf.ValueTypeNames.Int
    ).Set(panel_data.get("num_vertical_elements", 1))
    panel_prim.CreateAttribute(
        "aerial:panel:dual_polarized", Sdf.ValueTypeNames.Bool
    ).Set(panel_data.get("dual_polarized", False))
    panel_prim.CreateAttribute(
        "aerial:panel:reference_freq", Sdf.ValueTypeNames.Float
    ).Set(panel_data.get("reference_freq", 2400.0))
    panel_prim.CreateAttribute(
        "aerial:panel:horizontal_spacing", Sdf.ValueTypeNames.Float
    ).Set(panel_data.get("horizontal_spacing", 100.0))
    panel_prim.CreateAttribute(
        "aerial:panel:vertical_spacing", Sdf.ValueTypeNames.Float
    ).Set(panel_data.get("vertical_spacing", 100.0))
    panel_prim.CreateAttribute(
        "aerial:panel:roll_first_pol_element", Sdf.ValueTypeNames.Float
    ).Set(panel_data.get("roll_first_pol_element", 0.0))
    panel_prim.CreateAttribute(
        "aerial:panel:roll_second_pol_element", Sdf.ValueTypeNames.Float
    ).Set(panel_data.get("roll_second_pol_element", 90.0))
    panel_prim.CreateAttribute(
        "aerial:panel:thetas", Sdf.ValueTypeNames.FloatArray
    ).Set(panel_data.get("thetas", [0.0, 45.0, 90.0]))
    panel_prim.CreateAttribute("aerial:panel:phis", Sdf.ValueTypeNames.FloatArray).Set(
        panel_data.get("phis", [0.0, 90.0, 180.0, 270.0])
    )


@pytest.mark.parametrize(
    "pattern_data,expected_result",
    [
        (
            {
                "ampls_theta": [(1.0, 0.0), (0.7, 0.0)],
                "ampls_phi": [(0.0, 0.0), (0.3, 0.0)],
            },
            0,
        ),
        (
            {
                "ampls_theta": [],  # empty data should fail
                "ampls_phi": [(0.0, 0.0)],
            },
            -1,
        ),
    ],
)
def test_read_antenna_pattern(  # type: ignore[explicit-any, misc]
    pattern_data: Dict[str, Any], expected_result: int
) -> None:
    """Test reading antenna patterns with various input data."""
    stage = create_test_stage()

    pattern_name = "test_pattern"
    add_pattern_to_stage(stage, pattern_name, pattern_data)

    add_panel_to_stage(stage, "test_panel", {})
    panel_prim = stage.GetPrimAtPath("/Panels/test_panel")

    id_assigner = PatternIDAssigner()

    pattern, result = read_antenna_pattern(stage, panel_prim, pattern_name, id_assigner)

    assert result == expected_result
    if expected_result == 0:
        assert pattern is not None
        assert pattern.name == pattern_name
        assert len(pattern.ampls_theta_complex[0]) == len(pattern_data["ampls_theta"])
        assert len(pattern.ampls_phi_complex[0]) == len(pattern_data["ampls_phi"])


@pytest.mark.parametrize(
    "panel_data,expected_result",
    [
        (
            {
                "antenna_elements": ["isotropic", "halfwave_dipole"],
                "num_horizontal_elements": 2,
                "num_vertical_elements": 1,
                "dual_polarized": False,
                "reference_freq": 2400.0,
                "horizontal_spacing": 100.0,
                "vertical_spacing": 100.0,
            },
            0,
        ),
        (
            {
                "antenna_elements": ["isotropic"],
                "num_horizontal_elements": 1,
                "num_vertical_elements": 1,
                "dual_polarized": True,  # test dual polarization
                "reference_freq": 2400.0,
            },
            0,
        ),
    ],
)
def test_read_antenna_panel(  # type: ignore[explicit-any, misc]
    panel_data: Dict[str, Any], expected_result: int
) -> None:
    """Test reading antenna panels with various configurations."""
    stage = create_test_stage()

    panel_name = "test_panel"
    add_panel_to_stage(stage, panel_name, panel_data)
    panel_prim = stage.GetPrimAtPath(f"/Panels/{panel_name}")

    panel, result = read_antenna_panel(panel_prim)

    assert result == expected_result
    if expected_result == 0:
        exp_len = (
            panel_data["num_horizontal_elements"]
            * panel_data["num_vertical_elements"]
            * (2 if panel_data.get("dual_polarized", False) else 1)
        )
        assert panel is not None
        assert panel.name == panel_name
        assert len(panel.antenna_names) == exp_len
        assert panel.dual_polarized == panel_data.get("dual_polarized", False)
        assert panel.reference_freq_mhz == panel_data.get("reference_freq", 2400.0)


def test_read_panel_missing_attributes() -> None:
    """Test behavior when attributes are missing."""
    stage = create_test_stage()

    panel_prim = stage.DefinePrim("/Panels/test_panel", "Xform")
    panel_prim.CreateAttribute(
        "aerial:panel:antenna_elements", Sdf.ValueTypeNames.StringArray
    ).Set(["isotropic"])

    panel, result = read_antenna_panel(panel_prim)
    assert result == -1
    assert panel is None


def test_read_pattern_invalid_pattern() -> None:
    """Test reading an invalid pattern."""
    stage = create_test_stage()
    add_panel_to_stage(stage, "test_panel", {})
    panel_prim = stage.GetPrimAtPath("/Panels/test_panel")

    id_assigner = PatternIDAssigner()
    pattern, result = read_antenna_pattern(
        stage, panel_prim, "non_existent_pattern", id_assigner
    )
    assert result == -1
    assert pattern is None


def test_read_panel_element_reordering() -> None:
    """Test that elements are correctly reordered in panel reading."""
    stage = create_test_stage()

    panel_data = {
        "antenna_elements": ["a1", "a2", "a3", "a4"],
        "num_horizontal_elements": 2,
        "num_vertical_elements": 2,
        "dual_polarized": False,
        "reference_freq": 2400.0,
        "horizontal_spacing": 100.0,
        "vertical_spacing": 100.0,
    }

    add_panel_to_stage(stage, "test_panel", panel_data)
    panel_prim = stage.GetPrimAtPath("/Panels/test_panel")

    panel, result = read_antenna_panel(panel_prim)
    assert result == 0
    assert panel is not None

    # re-ordering should go from bottom-left to top-right
    expected_order = ["a3", "a1", "a4", "a2"]
    assert panel.antenna_names == expected_order


def test_read_panels_patterns_with_empty_stage() -> None:
    """Test reading panels and patterns from an empty stage."""
    stage = Usd.Stage.CreateInMemory()
    panels, patterns, ret = read_antenna_panels_and_patterns(stage)
    assert ret == -1
    assert len(panels) == 0
    assert len(patterns) == 0


@pytest.mark.parametrize(
    "test_config",
    [
        {
            "panels": [
                {
                    "name": "panel1",
                    "antenna_elements": ["isotropic"],
                    "num_horizontal_elements": 1,
                    "num_vertical_elements": 1,
                    "dual_polarized": False,
                }
            ],
            "patterns": [],
            "expected_panels": 1,
            "expected_patterns": 1,
            "expected_status": 0,
        },
        {
            "panels": [
                {
                    "name": "panel1",
                    "antenna_elements": ["custom_pattern1", "custom_pattern2"],
                    "num_horizontal_elements": 2,
                    "num_vertical_elements": 1,
                    "dual_polarized": False,
                }
            ],
            "patterns": [
                {
                    "name": "custom_pattern1",
                    "ampls_theta": [(0.5, 0.0), (0.7, 0.0)],
                    "ampls_phi": [(0.3, 0.0), (0.4, 0.0)],
                },
                {
                    "name": "custom_pattern2",
                    "ampls_theta": [(0.6, 0.0), (0.8, 0.0)],
                    "ampls_phi": [(0.2, 0.0), (0.5, 0.0)],
                },
            ],
            "expected_panels": 1,
            "expected_patterns": 2,
            "expected_status": 0,
        },
        {
            "panels": [
                {
                    "name": "panel1",
                    "antenna_elements": ["custom_pattern1"],
                    "num_horizontal_elements": 1,
                    "num_vertical_elements": 1,
                    "dual_polarized": False,
                },
                {
                    "name": "panel2",
                    "antenna_elements": ["custom_pattern1"],  # reuse same pattern
                    "num_horizontal_elements": 1,
                    "num_vertical_elements": 1,
                    "dual_polarized": False,
                },
            ],
            "patterns": [
                {
                    "name": "custom_pattern1",
                    "ampls_theta": [(0.5, 0.0)],
                    "ampls_phi": [(0.3, 0.0)],
                }
            ],
            "expected_panels": 2,
            "expected_patterns": 1,  # pattern should only appear once
            "expected_status": 0,
        },
    ],
)
def test_read_antenna_system(  # type: ignore[explicit-any, misc]
    test_config: Dict[str, Any],
) -> None:
    """Test reading complete antenna systems with various configurations."""
    stage = create_test_stage()

    for pattern_data in test_config["patterns"]:
        add_pattern_to_stage(stage, pattern_data["name"], pattern_data)

    for panel_data in test_config["panels"]:
        add_panel_to_stage(stage, panel_data["name"], panel_data)

    panels, patterns, status = read_antenna_panels_and_patterns(stage)

    assert status == test_config["expected_status"]
    assert len(panels) == test_config["expected_panels"]
    assert len(patterns) == test_config["expected_patterns"]

    for panel in panels:
        assert len(panel.antenna_pattern_indices) == len(panel.antenna_names)
        for idx in panel.antenna_pattern_indices:
            assert 0 <= idx < len(patterns)


def test_read_panels_patterns_with_missing_pattern() -> None:
    """Test read panels and patterns when a referenced pattern is missing."""
    stage = create_test_stage()

    panel_data = {
        "name": "panel1",
        "antenna_elements": ["missing_pattern"],
        "num_horizontal_elements": 1,
        "num_vertical_elements": 1,
        "dual_polarized": False,
    }
    add_panel_to_stage(stage, str(panel_data["name"]), panel_data)

    _, _, status = read_antenna_panels_and_patterns(stage)
    assert status == -4


def test_read_panels_patterns_with_mixed_patterns() -> None:
    """Test read panels and patterns with both built-in and custom patterns."""
    stage = create_test_stage()

    pattern_data = {
        "name": "custom_pattern",
        "ampls_theta": [(0.5, 0.0)],
        "ampls_phi": [(0.3, 0.0)],
    }
    add_pattern_to_stage(stage, str(pattern_data["name"]), pattern_data)

    panel_data = {
        "name": "panel1",
        "antenna_elements": ["isotropic", "custom_pattern"],
        "num_horizontal_elements": 2,
        "num_vertical_elements": 1,
        "dual_polarized": False,
    }
    add_panel_to_stage(stage, str(panel_data["name"]), panel_data)

    panels, patterns, status = read_antenna_panels_and_patterns(stage)
    assert status == 0
    assert len(patterns) == 2
    assert len(panels) == 1

    pattern_names = [p.name for p in patterns]
    assert "isotropic" in pattern_names
    assert "custom_pattern" in pattern_names


def test_read_panels_patterns_with_invalid_panel() -> None:
    """Test read panels and patterns when a panel has invalid attributes."""
    stage = create_test_stage()

    panel_prim = stage.DefinePrim("/Panels/invalid_panel", "Xform")
    panel_prim.CreateAttribute(
        "aerial:panel:antenna_elements", Sdf.ValueTypeNames.StringArray
    ).Set(["isotropic"])

    _, _, status = read_antenna_panels_and_patterns(stage)
    assert status == -5


@dataclass
class IsPanelValidTestCase:
    """Test case for _is_panel_valid function."""

    name: str
    n_vert: int | None
    n_horz: int | None
    n_dual: int | None
    n_antenna_elements: int
    expected_result: bool


TEST_CASES_IS_PANEL_VALID = [
    IsPanelValidTestCase(
        name="Valid Panel",
        n_vert=2,
        n_horz=3,
        n_dual=1,
        n_antenna_elements=6,
        expected_result=True,
    ),
    IsPanelValidTestCase(
        name="Invalid Panel - Missing n_vert",
        n_vert=None,
        n_horz=3,
        n_dual=1,
        n_antenna_elements=6,
        expected_result=False,
    ),
    IsPanelValidTestCase(
        name="Invalid Panel - imcompatible number of antenna elements",
        n_vert=2,
        n_horz=2,
        n_dual=2,
        n_antenna_elements=6,
        expected_result=False,
    ),
    IsPanelValidTestCase(
        name="Valid Panel - singleton antenna elements to be scaled",
        n_vert=2,
        n_horz=2,
        n_dual=2,
        n_antenna_elements=1,
        expected_result=True,
    ),
    IsPanelValidTestCase(
        name="Invalid Panel - Missing n_dual",
        n_vert=2,
        n_horz=3,
        n_dual=None,
        n_antenna_elements=6,
        expected_result=False,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_IS_PANEL_VALID,
    ids=[tc.name for tc in TEST_CASES_IS_PANEL_VALID],
)
def test_is_panel_valid(test_case: IsPanelValidTestCase) -> None:
    """Test the _is_panel_valid function."""
    stage = Usd.Stage.CreateInMemory()
    panel_prim = stage.DefinePrim("/Panels/panel_01", "Scope")

    if test_case.n_vert is not None:
        panel_prim.CreateAttribute(
            "aerial:panel:num_vertical_elements", Sdf.ValueTypeNames.UInt, True
        ).Set(test_case.n_vert)
    if test_case.n_horz is not None:
        panel_prim.CreateAttribute(
            "aerial:panel:num_horizontal_elements", Sdf.ValueTypeNames.UInt, True
        ).Set(test_case.n_horz)
    if test_case.n_dual is not None:
        polarized = test_case.n_dual > 1
        panel_prim.CreateAttribute(
            "aerial:panel:dual_polarized", Sdf.ValueTypeNames.Bool, True
        ).Set(polarized)

    antenna_elements = ["isotropic"] * test_case.n_antenna_elements
    panel_prim.CreateAttribute(
        "aerial:panel:antenna_elements", Sdf.ValueTypeNames.StringArray, True
    ).Set(antenna_elements)

    result = is_panels_valid(stage)
    assert result == test_case.expected_result

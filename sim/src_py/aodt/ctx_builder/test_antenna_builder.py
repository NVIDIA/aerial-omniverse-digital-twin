# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for config/sim antenna converter (prim-based workflow)."""

import math
from typing import Any, Dict, List

import pytest
from pxr import Sdf, Usd

from aodt.ctx_builder.antenna_builder import (
    convert_prims_to_antenna_info,
    panel_prim_to_om,
    pattern_prim_to_om,
    _reorder_antenna_names,
)
from aodt.fetcher.antenna_prim import AntennaPattern as PatternPrim
from aodt.fetcher.antenna_prim import PanelPrim
from aodt.utils.return_wrapper import Success, Failure
from aodt.emsolver import AntennaInfo  # type: ignore[attr-defined]
from aodt.ctx_builder.antenna_builder import to_emsolver_antenna_info  # type: ignore[attr-defined]
from aodt.stage.antenna_reader import (
    PatternIDAssigner,
    read_antenna_panels_and_patterns,
)


# =============================================================================
# Test PatternIDAssigner (from antenna_reader)
# =============================================================================


def test_pattern_id_assigner_builtin() -> None:
    """Test that built-in patterns get correct IDs."""
    assigner = PatternIDAssigner()

    assert assigner.get_id("isotropic") == 0
    assert assigner.get_id("infinitesimal_dipole") == 1
    assert assigner.get_id("halfwave_dipole") == 2
    assert assigner.get_id("rec_microstrip_patch") == 3
    assert assigner.get_id("threeGPP_38901") == 4
    assert assigner.get_id("polarized_isotropic") == 5


def test_pattern_id_assigner_custom() -> None:
    """Test that custom patterns get IDs starting from 100."""
    assigner = PatternIDAssigner()

    assert assigner.get_id("custom_pattern1") == 100
    assert assigner.get_id("custom_pattern2") == 101

    # Repeated calls should return the same ID
    assert assigner.get_id("custom_pattern1") == 100
    assert assigner.get_id("isotropic") == 0


# =============================================================================
# Test Element Reordering
# =============================================================================


def test_reorder_antenna_names_2x2() -> None:
    """Test element reordering for a 2x2 single-polarized panel."""
    names = ["a1", "a2", "a3", "a4"]
    reordered = _reorder_antenna_names(names, 2, 2, False)
    # Expected: bottom-left to top-right
    # Original layout (row-major):
    #   a1  a2  (row 0)
    #   a3  a4  (row 1)
    # Reordered (col-major, bottom to top):
    #   col 0: row 1 → row 0 = a3, a1
    #   col 1: row 1 → row 0 = a4, a2
    assert reordered == ["a3", "a1", "a4", "a2"]


def test_reorder_antenna_names_dual_polarized() -> None:
    """Test element reordering for a 2x1 dual-polarized panel."""
    names = ["a1_p1", "a1_p2", "a2_p1", "a2_p2"]
    reordered = _reorder_antenna_names(names, 2, 1, True)
    # 2 cols, 1 row, 2 pols: shape (1, 2, 2)
    # Original: a1_p1, a1_p2, a2_p1, a2_p2 → reshape to (1,2,2)
    # col 0, row 0, pol 0,1: a1_p1, a1_p2
    # col 1, row 0, pol 0,1: a2_p1, a2_p2
    assert reordered == ["a1_p1", "a1_p2", "a2_p1", "a2_p2"]


def test_reorder_antenna_names_singleton_scaled() -> None:
    """Test that singleton elements are scaled to expected size."""
    names = ["iso"]
    reordered = _reorder_antenna_names(names, 2, 2, False)
    assert len(reordered) == 4
    assert all(e == "iso" for e in reordered)


# =============================================================================
# Test Pattern Conversion to om.AntennaPattern
# =============================================================================


def test_pattern_prim_to_om_with_data() -> None:
    """Test pattern conversion with amplitude data."""
    pattern = PatternPrim(
        name="test_pattern",
        pattern_type=100,
        ampls_theta_complex=[[(1.0, 0.0), (0.0, 1.0)]],
        ampls_phi_complex=[[(0.5, 0.5), (-0.5, 0.5)]],
        thetas=[0.0, 1.57],
        phis=[0.0, 3.14],
    )

    om_pattern = pattern_prim_to_om(pattern, 100)

    assert om_pattern.name == "test_pattern"
    assert om_pattern.pattern_type == 100
    assert len(om_pattern.ampls_theta_complex) == 1
    assert len(om_pattern.ampls_theta_complex[0]) == 2
    assert om_pattern.ampls_theta_complex[0][0] == (1.0, 0.0)


def test_pattern_prim_to_om_empty() -> None:
    """Test pattern conversion with empty amplitude data."""
    pattern = PatternPrim(
        name="empty_pattern",
        pattern_type=100,
        ampls_theta_complex=[[]],
        ampls_phi_complex=[[]],
    )

    om_pattern = pattern_prim_to_om(pattern, 100)

    assert om_pattern.pattern_type == 100
    assert om_pattern.ampls_theta_complex == [[]]


# =============================================================================
# Test Panel Conversion to om.AntennaPanel
# =============================================================================


def test_panel_prim_to_om() -> None:
    """Test panel conversion with unit conversions."""
    panel = PanelPrim(
        id=1,
        antenna_names=["isotropic"],
        dual_polarized=False,
        reference_freq_mhz=3600.0,
        frequencies=[3600.0],
        antenna_spacing_horz_mm=46.0,
        antenna_spacing_vert_mm=46.0,
        num_loc_antenna_horz=1,
        num_loc_antenna_vert=1,
        antenna_roll_angle_first_polz_degree=0.0,
        antenna_roll_angle_second_polz_degree=90.0,
        thetas=[0.0, 1.57, 3.14],
        phis=[0.0, 1.57, 3.14, 4.71, 6.28],
    )

    om_panel = panel_prim_to_om(panel, "panel_01", [0])

    assert om_panel.name == "panel_01"
    assert om_panel.antenna_names == ["isotropic"]
    assert om_panel.antenna_pattern_indices == [0]
    assert om_panel.reference_freq_mhz == 3600.0
    assert om_panel.dual_polarized is False
    assert om_panel.num_loc_antenna_horz == 1
    assert om_panel.num_loc_antenna_vert == 1
    assert om_panel.antenna_spacing_horz_mm == 46.0
    assert om_panel.antenna_spacing_vert_mm == 46.0
    # Roll angles converted from degrees to radians
    assert abs(om_panel.antenna_roll_angle_first_polz_rad - 0.0) < 1e-6
    assert abs(om_panel.antenna_roll_angle_second_polz_rad - math.pi / 2) < 1e-6


# =============================================================================
# Test Full Conversion
# =============================================================================


def test_convert_prims_to_antenna_info_builtin_only() -> None:
    """Test conversion with only built-in patterns."""
    panel_prims = {
        1: PanelPrim(
            id=1,
            antenna_names=["isotropic", "halfwave_dipole"],
            dual_polarized=False,
            reference_freq_mhz=3600.0,
            frequencies=[3600.0],
            antenna_spacing_horz_mm=46.0,
            antenna_spacing_vert_mm=46.0,
            num_loc_antenna_horz=2,
            num_loc_antenna_vert=1,
            antenna_roll_angle_first_polz_degree=0.0,
            antenna_roll_angle_second_polz_degree=90.0,
            thetas=[0.0, 1.57],
            phis=[0.0, 3.14],
        )
    }
    pattern_prims: Dict[str, PatternPrim] = {}  # No custom patterns

    result = convert_prims_to_antenna_info(panel_prims, pattern_prims)
    assert isinstance(result, Success)

    conv_result = result.value
    assert len(conv_result.antenna_info.panels) == 1
    assert len(conv_result.antenna_info.patterns) == 2
    assert conv_result.pattern_name_to_idx["isotropic"] == 0
    assert conv_result.pattern_name_to_idx["halfwave_dipole"] == 1


def test_convert_prims_to_antenna_info_with_custom() -> None:
    """Test conversion with custom patterns."""
    panel_prims = {
        1: PanelPrim(
            id=1,
            antenna_names=["custom1"],
            dual_polarized=False,
            reference_freq_mhz=3600.0,
            frequencies=[3600.0],
            antenna_spacing_horz_mm=46.0,
            antenna_spacing_vert_mm=46.0,
            num_loc_antenna_horz=1,
            num_loc_antenna_vert=1,
            antenna_roll_angle_first_polz_degree=0.0,
            antenna_roll_angle_second_polz_degree=90.0,
            thetas=[0.0, 1.57],
            phis=[0.0, 3.14],
        )
    }
    pattern_prims = {
        "custom1": PatternPrim(
            name="custom1",
            pattern_type=100,
            ampls_theta_complex=[[(1.0, 0.0)]],
            ampls_phi_complex=[[(0.5, 0.5)]],
            thetas=[0.0, 1.57],
            phis=[0.0, 3.14],
        )
    }

    result = convert_prims_to_antenna_info(panel_prims, pattern_prims)
    assert isinstance(result, Success)

    conv_result = result.value
    assert len(conv_result.antenna_info.patterns) == 1
    assert conv_result.antenna_info.patterns[0].pattern_type == 100


def test_convert_prims_to_antenna_info_multiple_panels() -> None:
    """Test conversion with multiple panels sharing patterns."""
    panel_prims = {
        1: PanelPrim(
            id=1,
            antenna_names=["isotropic"],
            dual_polarized=False,
            reference_freq_mhz=3600.0,
            frequencies=[3600.0],
            antenna_spacing_horz_mm=46.0,
            antenna_spacing_vert_mm=46.0,
            num_loc_antenna_horz=1,
            num_loc_antenna_vert=1,
            antenna_roll_angle_first_polz_degree=0.0,
            antenna_roll_angle_second_polz_degree=90.0,
            thetas=[0.0, 1.57],
            phis=[0.0, 3.14],
        ),
        2: PanelPrim(
            id=2,
            antenna_names=["isotropic"],  # Same pattern
            dual_polarized=True,
            reference_freq_mhz=3600.0,
            frequencies=[3600.0],
            antenna_spacing_horz_mm=46.0,
            antenna_spacing_vert_mm=46.0,
            num_loc_antenna_horz=1,
            num_loc_antenna_vert=1,
            antenna_roll_angle_first_polz_degree=0.0,
            antenna_roll_angle_second_polz_degree=90.0,
            thetas=[0.0, 1.57],
            phis=[0.0, 3.14],
        ),
    }
    pattern_prims: Dict[str, PatternPrim] = {}

    result = convert_prims_to_antenna_info(panel_prims, pattern_prims)
    assert isinstance(result, Success)

    conv_result = result.value
    assert len(conv_result.antenna_info.panels) == 2
    assert len(conv_result.antenna_info.patterns) == 1  # Deduplicated
    assert conv_result.panel_id_to_idx[1] == 0
    assert conv_result.panel_id_to_idx[2] == 1


def test_convert_prims_to_antenna_info_missing_pattern() -> None:
    """Test that conversion fails when referenced pattern is missing."""
    panel_prims = {
        1: PanelPrim(
            id=1,
            antenna_names=["nonexistent_pattern"],
            dual_polarized=False,
            reference_freq_mhz=3600.0,
            num_loc_antenna_horz=1,
            num_loc_antenna_vert=1,
        )
    }
    pattern_prims: Dict[str, PatternPrim] = {}  # Empty - pattern not found

    result = convert_prims_to_antenna_info(panel_prims, pattern_prims)
    assert isinstance(result, Failure)


# =============================================================================
# Comparison Tests: New Workflow vs Legacy Workflow
# =============================================================================


def _create_test_stage() -> Usd.Stage:
    """Create an in-memory USD stage for testing."""
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/AntennaPatterns", "Xform")
    stage.DefinePrim("/Panels", "Xform")
    return stage


def _add_pattern_to_stage(  # type: ignore[explicit-any]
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


def _add_panel_to_stage(  # type: ignore[explicit-any]
    stage: Usd.Stage, panel_name: str, panel_data: Dict[str, Any]
) -> None:
    """Add an antenna panel to the test stage (using LEGACY field names for USD)."""
    panel_path = f"/Panels/{panel_name}"
    panel_prim = stage.DefinePrim(panel_path, "Xform")

    # Legacy USD uses old field names
    panel_prim.CreateAttribute(
        "aerial:panel:antenna_elements", Sdf.ValueTypeNames.StringArray
    ).Set(panel_data.get("antenna_names", ["isotropic"]))
    panel_prim.CreateAttribute(
        "aerial:panel:num_horizontal_elements", Sdf.ValueTypeNames.Int
    ).Set(panel_data.get("num_loc_antenna_horz", 1))
    panel_prim.CreateAttribute(
        "aerial:panel:num_vertical_elements", Sdf.ValueTypeNames.Int
    ).Set(panel_data.get("num_loc_antenna_vert", 1))
    panel_prim.CreateAttribute(
        "aerial:panel:dual_polarized", Sdf.ValueTypeNames.Bool
    ).Set(panel_data.get("dual_polarized", False))
    panel_prim.CreateAttribute(
        "aerial:panel:reference_freq", Sdf.ValueTypeNames.Float
    ).Set(panel_data.get("reference_freq_mhz", 2400.0))
    panel_prim.CreateAttribute(
        "aerial:panel:horizontal_spacing", Sdf.ValueTypeNames.Float
    ).Set(panel_data.get("antenna_spacing_horz_mm", 100.0))
    panel_prim.CreateAttribute(
        "aerial:panel:vertical_spacing", Sdf.ValueTypeNames.Float
    ).Set(panel_data.get("antenna_spacing_vert_mm", 100.0))
    panel_prim.CreateAttribute(
        "aerial:panel:roll_first_pol_element", Sdf.ValueTypeNames.Float
    ).Set(panel_data.get("antenna_roll_angle_first_polz_degree", 0.0))
    panel_prim.CreateAttribute(
        "aerial:panel:roll_second_pol_element", Sdf.ValueTypeNames.Float
    ).Set(panel_data.get("antenna_roll_angle_second_polz_degree", 90.0))
    panel_prim.CreateAttribute(
        "aerial:panel:thetas", Sdf.ValueTypeNames.FloatArray
    ).Set(panel_data.get("thetas", [0.0, 0.785, 1.57]))
    panel_prim.CreateAttribute("aerial:panel:phis", Sdf.ValueTypeNames.FloatArray).Set(
        panel_data.get("phis", [0.0, 1.57, 3.14, 4.71])
    )


def _create_panel_prim_from_data(  # type: ignore[explicit-any]
    panel_id: int, panel_data: Dict[str, Any]
) -> PanelPrim:
    """Create a PanelPrim from test data dict (using NEW field names)."""
    return PanelPrim(
        id=panel_id,
        antenna_names=panel_data.get("antenna_names", ["isotropic"]),
        dual_polarized=panel_data.get("dual_polarized", False),
        reference_freq_mhz=panel_data.get("reference_freq_mhz", 2400.0),
        frequencies=[panel_data.get("reference_freq_mhz", 2400.0)],
        antenna_spacing_horz_mm=panel_data.get("antenna_spacing_horz_mm", 100.0),
        antenna_spacing_vert_mm=panel_data.get("antenna_spacing_vert_mm", 100.0),
        num_loc_antenna_horz=panel_data.get("num_loc_antenna_horz", 1),
        num_loc_antenna_vert=panel_data.get("num_loc_antenna_vert", 1),
        antenna_roll_angle_first_polz_degree=panel_data.get(
            "antenna_roll_angle_first_polz_degree", 0.0
        ),
        antenna_roll_angle_second_polz_degree=panel_data.get(
            "antenna_roll_angle_second_polz_degree", 90.0
        ),
        thetas=panel_data.get("thetas", [0.0, 0.785, 1.57]),
        phis=panel_data.get("phis", [0.0, 1.57, 3.14, 4.71]),
    )


def _create_pattern_prim_from_data(  # type: ignore[explicit-any]
    name: str, pattern_data: Dict[str, Any]
) -> PatternPrim:
    """Create a PatternPrim from test data dict."""
    ampls_theta = pattern_data.get("ampls_theta", [(1.0, 0.0)])
    ampls_phi = pattern_data.get("ampls_phi", [(1.0, 0.0)])
    return PatternPrim(
        name=name,
        pattern_type=None,  # Will be assigned by converter
        ampls_theta_complex=[[tuple(a) for a in ampls_theta]],
        ampls_phi_complex=[[tuple(a) for a in ampls_phi]],
        thetas=[],
        phis=[],
    )


# pylint: disable-next=too-many-branches
def _compare_antenna_info(  # noqa: C901
    legacy_info: AntennaInfo,
    new_info: AntennaInfo,
    tolerance: float = 1e-5,
) -> List[str]:
    """Compare two AntennaInfo objects, return list of differences."""
    differences: List[str] = []

    # Compare number of panels
    if len(legacy_info.panels) != len(new_info.panels):
        differences.append(
            f"Panel count mismatch: legacy={len(legacy_info.panels)}, new={len(new_info.panels)}"
        )
        return differences

    # Compare number of patterns
    if len(legacy_info.patterns) != len(new_info.patterns):
        differences.append(
            f"Pattern count mismatch: legacy={len(legacy_info.patterns)}, "
            f"new={len(new_info.patterns)}"
        )
        return differences

    # Compare panels
    for i, (legacy_panel, new_panel) in enumerate(
        zip(legacy_info.panels, new_info.panels)
    ):
        prefix = f"Panel[{i}]"

        if legacy_panel.dual_polarized != new_panel.dual_polarized:
            differences.append(
                f"{prefix} dual_polarized: {legacy_panel.dual_polarized} "
                f"vs {new_panel.dual_polarized}"
            )

        if abs(legacy_panel.reference_freq - new_panel.reference_freq) > tolerance:
            differences.append(
                f"{prefix} reference_freq: {legacy_panel.reference_freq} "
                f"vs {new_panel.reference_freq}"
            )

        if legacy_panel.num_loc_antenna_horz != new_panel.num_loc_antenna_horz:
            differences.append(
                f"{prefix} num_loc_antenna_horz: "
                f"{legacy_panel.num_loc_antenna_horz} vs {new_panel.num_loc_antenna_horz}"
            )

        if legacy_panel.num_loc_antenna_vert != new_panel.num_loc_antenna_vert:
            differences.append(
                f"{prefix} num_loc_antenna_vert: "
                f"{legacy_panel.num_loc_antenna_vert} vs {new_panel.num_loc_antenna_vert}"
            )

        if (
            abs(legacy_panel.antenna_spacing_horz - new_panel.antenna_spacing_horz)
            > tolerance
        ):
            differences.append(
                f"{prefix} antenna_spacing_horz: {legacy_panel.antenna_spacing_horz} "
                f"vs {new_panel.antenna_spacing_horz}"
            )

        if (
            abs(legacy_panel.antenna_spacing_vert - new_panel.antenna_spacing_vert)
            > tolerance
        ):
            differences.append(
                f"{prefix} antenna_spacing_vert: {legacy_panel.antenna_spacing_vert} "
                f"vs {new_panel.antenna_spacing_vert}"
            )

        if (
            abs(
                legacy_panel.antenna_roll_angle_first_polz
                - new_panel.antenna_roll_angle_first_polz
            )
            > tolerance
        ):
            differences.append(
                f"{prefix} roll_first: {legacy_panel.antenna_roll_angle_first_polz} "
                f"vs {new_panel.antenna_roll_angle_first_polz}"
            )

        if (
            abs(
                legacy_panel.antenna_roll_angle_second_polz
                - new_panel.antenna_roll_angle_second_polz
            )
            > tolerance
        ):
            differences.append(
                f"{prefix} roll_second: {legacy_panel.antenna_roll_angle_second_polz} "
                f"vs {new_panel.antenna_roll_angle_second_polz}"
            )

        # Compare antenna names
        if list(legacy_panel.antenna_names) != list(new_panel.antenna_names):
            differences.append(
                f"{prefix} antenna_names: {list(legacy_panel.antenna_names)} "
                f"vs {list(new_panel.antenna_names)}"
            )

        # Compare pattern indices
        if list(legacy_panel.antenna_pattern_indices) != list(
            new_panel.antenna_pattern_indices
        ):
            differences.append(
                f"{prefix} pattern_indices: "
                f"{list(legacy_panel.antenna_pattern_indices)} "
                f"vs {list(new_panel.antenna_pattern_indices)}"
            )

    # Compare patterns
    for i, (legacy_pattern, new_pattern) in enumerate(
        zip(legacy_info.patterns, new_info.patterns)
    ):
        prefix = f"Pattern[{i}]"

        if legacy_pattern.pattern_type != new_pattern.pattern_type:
            differences.append(
                f"{prefix} pattern_type: {legacy_pattern.pattern_type} "
                f"vs {new_pattern.pattern_type}"
            )

    return differences


@pytest.mark.parametrize(
    "test_config",
    [
        # Test case 1: Single panel with built-in pattern
        {
            "panels": [
                {
                    "name": "panel_01",
                    "antenna_names": ["isotropic"],
                    "num_loc_antenna_horz": 1,
                    "num_loc_antenna_vert": 1,
                    "dual_polarized": False,
                    "reference_freq_mhz": 3600.0,
                    "antenna_spacing_horz_mm": 46.0,
                    "antenna_spacing_vert_mm": 46.0,
                    "antenna_roll_angle_first_polz_degree": 0.0,
                    "antenna_roll_angle_second_polz_degree": 90.0,
                    "thetas": [0.0, 0.785, 1.57],
                    "phis": [0.0, 1.57, 3.14],
                }
            ],
            "patterns": [],
        },
        # Test case 2: Single panel with custom pattern
        {
            "panels": [
                {
                    "name": "panel_01",
                    "antenna_names": ["custom_pattern"],
                    "num_loc_antenna_horz": 1,
                    "num_loc_antenna_vert": 1,
                    "dual_polarized": False,
                    "reference_freq_mhz": 3600.0,
                    "antenna_spacing_horz_mm": 46.0,
                    "antenna_spacing_vert_mm": 46.0,
                    "thetas": [0.0, 0.785, 1.57],
                    "phis": [0.0, 1.57, 3.14],
                }
            ],
            "patterns": [
                {
                    "name": "custom_pattern",
                    "ampls_theta": [(1.0, 0.0), (0.5, 0.5)],
                    "ampls_phi": [(0.0, 1.0), (-0.5, 0.5)],
                }
            ],
        },
        # Test case 3: Panel with mixed built-in and custom patterns
        {
            "panels": [
                {
                    "name": "panel_01",
                    "antenna_names": ["isotropic", "custom_pattern"],
                    "num_loc_antenna_horz": 2,
                    "num_loc_antenna_vert": 1,
                    "dual_polarized": False,
                    "reference_freq_mhz": 2400.0,
                    "antenna_spacing_horz_mm": 100.0,
                    "antenna_spacing_vert_mm": 100.0,
                    "thetas": [0.0, 0.785, 1.57],
                    "phis": [0.0, 1.57, 3.14, 4.71],
                }
            ],
            "patterns": [
                {
                    "name": "custom_pattern",
                    "ampls_theta": [(0.8, 0.2)],
                    "ampls_phi": [(0.3, 0.7)],
                }
            ],
        },
    ],
    ids=["builtin_only", "custom_only", "mixed"],
)
def test_legacy_vs_new_workflow(  # type: ignore[explicit-any, misc]
    test_config: Dict[str, Any],
) -> None:
    """Compare legacy USD workflow with new prim-based workflow."""
    # =========================================================================
    # Setup Legacy Workflow (USD Stage)
    # =========================================================================
    stage = _create_test_stage()

    for pattern_data in test_config["patterns"]:
        _add_pattern_to_stage(stage, pattern_data["name"], pattern_data)

    for panel_data in test_config["panels"]:
        _add_panel_to_stage(stage, panel_data["name"], panel_data)

    # Run legacy workflow
    legacy_panels, legacy_patterns, legacy_ret = read_antenna_panels_and_patterns(stage)
    assert legacy_ret == 0, f"Legacy workflow failed with code {legacy_ret}"

    legacy_info, legacy_conv_ret = to_emsolver_antenna_info(
        legacy_panels, legacy_patterns
    )
    assert legacy_conv_ret == 0, f"Legacy conversion failed with code {legacy_conv_ret}"

    # =========================================================================
    # Setup New Workflow (Prims)
    # =========================================================================
    panel_prims: Dict[int, PanelPrim] = {}
    for i, panel_data in enumerate(test_config["panels"]):
        panel_prims[i + 1] = _create_panel_prim_from_data(i + 1, panel_data)

    pattern_prims: Dict[str, PatternPrim] = {}
    for pattern_data in test_config["patterns"]:
        pattern_prims[pattern_data["name"]] = _create_pattern_prim_from_data(
            pattern_data["name"], pattern_data
        )

    # Run new workflow
    new_result = convert_prims_to_antenna_info(panel_prims, pattern_prims)
    assert isinstance(new_result, Success), f"New workflow failed: {new_result}"
    new_info = new_result.value.antenna_info

    # =========================================================================
    # Compare Results
    # =========================================================================
    differences = _compare_antenna_info(legacy_info, new_info)

    if differences:
        print("\n=== Differences Found ===")
        for diff in differences:
            print(f"  {diff}")

    assert (
        len(differences) == 0
    ), f"Found {len(differences)} differences between legacy and new workflow"


# =============================================================================
# Edge Cases
# =============================================================================


def test_empty_panels_and_patterns() -> None:
    """Test conversion with empty inputs."""
    result = convert_prims_to_antenna_info({}, {})
    assert isinstance(result, Success)
    assert len(result.value.antenna_info.panels) == 0
    assert len(result.value.antenna_info.patterns) == 0


def test_panel_name_to_id_mapping() -> None:
    """Test that panel_name_to_id mapping is correctly generated."""
    panel_prims = {
        5: PanelPrim(
            id=5,
            antenna_names=["isotropic"],
            num_loc_antenna_horz=1,
            num_loc_antenna_vert=1,
        ),
        10: PanelPrim(
            id=10,
            antenna_names=["isotropic"],
            num_loc_antenna_horz=1,
            num_loc_antenna_vert=1,
        ),
    }

    result = convert_prims_to_antenna_info(panel_prims, {})
    assert isinstance(result, Success)

    # Check mappings
    assert result.value.panel_name_to_id["panel_05"] == 5
    assert result.value.panel_name_to_id["panel_10"] == 10
    assert result.value.panel_id_to_idx[5] == 0
    assert result.value.panel_id_to_idx[10] == 1


def test_om_structures_exposed() -> None:
    """Test that intermediate om structures are accessible in result."""
    panel_prims = {
        1: PanelPrim(
            id=1,
            antenna_names=["isotropic"],
            dual_polarized=False,
            reference_freq_mhz=3600.0,
            num_loc_antenna_horz=1,
            num_loc_antenna_vert=1,
        )
    }

    result = convert_prims_to_antenna_info(panel_prims, {})
    assert isinstance(result, Success)

    # Check om structures are exposed
    assert len(result.value.om_panels) == 1
    assert len(result.value.om_patterns) == 1
    assert result.value.om_panels[0].name == "panel_01"
    assert result.value.om_patterns[0].name == "isotropic"

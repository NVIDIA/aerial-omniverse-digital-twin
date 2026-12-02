# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test prim composer functionality."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, cast
from unittest.mock import MagicMock
import pytest

from aodt.fetcher.prim_composer import (
    _sorted_dict_by_key,
    _cross_validate_ru_panels,
    _postprocess_prim_container,
    _validate_calibration_config,
    SimPrimContainer,
    count_3d_manual_users,
)
from aodt.fetcher.node_prim import RUPrim, UEPrim, WaypointConfig
from aodt.fetcher.sim_config_parser import GPXConfig, SimConfigContainer
from aodt.fetcher.antenna_prim import PanelPrim, AntennaPattern
from aodt.fetcher.scenario_prim import ScenarioPrim
from aodt.fetcher.material_prim import (
    BldgMaterial,
    BldgMaterialContainer,
    VegetationMaterialContainer,
)
from aodt.fetcher.scatterer_prim import ScattererPrim
from aodt.fetcher.utils import Float3


# ============================================================================
# _sorted_dict_by_key Tests
# ============================================================================


@dataclass
class SortedDictTestCase:
    """Test case for _sorted_dict_by_key function."""

    name: str
    input_dict: Dict[object, object]
    expected_keys_order: List[object]


TEST_CASES_SORTED_DICT = [
    SortedDictTestCase(
        name="int_keys_unsorted",
        input_dict={3: "c", 1: "a", 2: "b"},
        expected_keys_order=[1, 2, 3],
    ),
    SortedDictTestCase(
        name="str_keys_unsorted",
        input_dict={"c": 3, "a": 1, "b": 2},
        expected_keys_order=["a", "b", "c"],
    ),
    SortedDictTestCase(
        name="empty_dict",
        input_dict={},
        expected_keys_order=[],
    ),
    SortedDictTestCase(
        name="single_item",
        input_dict={5: "x"},
        expected_keys_order=[5],
    ),
    SortedDictTestCase(
        name="already_sorted",
        input_dict={1: "a", 2: "b", 3: "c"},
        expected_keys_order=[1, 2, 3],
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_SORTED_DICT,
    ids=[tc.name for tc in TEST_CASES_SORTED_DICT],
)
def test_sorted_dict_by_key(test_case: SortedDictTestCase) -> None:
    """Test _sorted_dict_by_key function."""
    result = _sorted_dict_by_key(test_case.input_dict)

    assert list(result.keys()) == test_case.expected_keys_order
    # Verify values are preserved
    for key in test_case.input_dict:
        assert result[key] == test_case.input_dict[key]


# ============================================================================
# _cross_validate_ru_panels Tests
# ============================================================================


def _create_ru_for_validation(
    ru_id: int = 1,
    panel_type: int = 1,
    carrier_freq: float = 3600.0,
) -> RUPrim:
    """Create an RUPrim for validation tests."""
    # Use model_validate to avoid mypy alias-name confusion.
    return RUPrim.model_validate(
        {
            "id": ru_id,
            "aerial_gnb_panel_type": panel_type,
            "aerial_gnb_carrier_freq": carrier_freq,
        }
    )


def _create_panel_for_validation(
    panel_id: int = 1,
    antenna_names: List[str] | None = None,
) -> PanelPrim:
    """Create a PanelPrim for validation tests."""
    if antenna_names is None:
        antenna_names = ["ant0", "ant1", "ant2", "ant3"]
    # Use model_validate to avoid mypy alias-name confusion.
    return PanelPrim.model_validate(
        {
            "id": panel_id,
            "antenna_names": antenna_names,
            "antenna_spacing_horz_mm": 46.0,
            "antenna_spacing_vert_mm": 46.0,
            "num_loc_antenna_horz": 1,
            "num_loc_antenna_vert": len(antenna_names),
            "dual_polarized": False,
        }
    )


@dataclass
class CrossValidateRuPanelsTestCase:
    """Test case for _cross_validate_ru_panels function."""

    name: str
    ru_prims: Dict[int, RUPrim]
    panel_prims: Dict[int, PanelPrim]
    expected_valid: bool


TEST_CASES_CROSS_VALIDATE_RU_PANELS = [
    CrossValidateRuPanelsTestCase(
        name="valid_single_ru",
        ru_prims={1: _create_ru_for_validation(ru_id=1, panel_type=1)},
        panel_prims={
            1: _create_panel_for_validation(
                panel_id=1, antenna_names=["a", "b", "c", "d"]
            )
        },
        expected_valid=True,
    ),
    CrossValidateRuPanelsTestCase(
        name="valid_multiple_rus",
        ru_prims={
            1: _create_ru_for_validation(ru_id=1, panel_type=1),
            2: _create_ru_for_validation(ru_id=2, panel_type=1),
        },
        panel_prims={
            1: _create_panel_for_validation(
                panel_id=1, antenna_names=["a", "b", "c", "d"]
            )
        },
        expected_valid=True,
    ),
    CrossValidateRuPanelsTestCase(
        name="invalid_panel_not_found",
        ru_prims={1: _create_ru_for_validation(ru_id=1, panel_type=999)},
        panel_prims={1: _create_panel_for_validation(panel_id=1)},
        expected_valid=False,
    ),
    CrossValidateRuPanelsTestCase(
        name="carrier_freq_mismatch",
        ru_prims={
            1: _create_ru_for_validation(ru_id=1, panel_type=1, carrier_freq=2600.0)
        },
        panel_prims={1: _create_panel_for_validation(panel_id=1)},
        expected_valid=False,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_CROSS_VALIDATE_RU_PANELS,
    ids=[tc.name for tc in TEST_CASES_CROSS_VALIDATE_RU_PANELS],
)
def test_cross_validate_ru_panels(test_case: CrossValidateRuPanelsTestCase) -> None:
    """Test _cross_validate_ru_panels function."""
    result = _cross_validate_ru_panels(
        test_case.ru_prims,
        test_case.panel_prims,
    )
    assert result == test_case.expected_valid


# ============================================================================
# _postprocess_prim_container Tests
# ============================================================================


def _create_minimal_prim_container(
    num_ues: int = 1,
    num_procedural_ues: int = 0,
    ru_panel_type: int = 0,  # 0 means unset
    ue_panel_type: int = 0,  # 0 means unset
    procedural_ue_panel_type: int = 0,  # 0 means unset
    scenario_gnb_panel_type: int = 1,
    scenario_ue_panel_type: int = 1,
) -> SimPrimContainer:
    """Create a minimal SimPrimContainer for testing."""
    # Create mock WorldPrim (dataclass requires coordinate_transformer, stage, meters_per_unit)
    world_prim = MagicMock()
    world_prim.meters_per_unit = 0.01

    # Create ScenarioPrim
    # Use model_validate to avoid mypy alias-name confusion.
    scenario_prim = ScenarioPrim.model_validate(
        {
            "sim_gnb_panel_type": scenario_gnb_panel_type,
            "sim_ue_panel_type": scenario_ue_panel_type,
            "sim_num_procedural_ues": num_procedural_ues,
        }
    )

    # Create RU
    ru_prims = {
        1: RUPrim.model_validate(
            {
                "id": 1,
                "aerial_gnb_panel_type": ru_panel_type,
            }
        )
    }

    # Create UEs
    ue_prims = {}
    for i in range(num_ues):
        ue = UEPrim.model_validate({"id": i + 1, "aerial_ue_panel_type": ue_panel_type})
        ue.waypoints_cartesian = [
            WaypointConfig(
                pos=Float3(x=0, y=0, z=0),
                speed=0.0,
                pause_duration=0.0,
                azimuth_offset=0.0,
                arrival_time=-1.0,
            )
        ]
        ue_prims[i + 1] = ue

    # Create procedural UE template
    procedural_ue_prim = UEPrim.model_validate(
        {"id": 0, "aerial_ue_panel_type": procedural_ue_panel_type}
    )

    # Create Panel
    panel_prims = {
        1: _create_panel_for_validation(panel_id=1, antenna_names=["a", "b", "c", "d"])
    }

    # Create Pattern (empty for now)
    pattern_prims: Dict[str, AntennaPattern] = {}

    # Create Materials
    material_container = BldgMaterialContainer(
        materials={"Concrete": BldgMaterial.model_validate({"id": 1})},
    )

    # Create Vegetation Materials
    vegetation_material_container = VegetationMaterialContainer()

    # Create Scatterer template
    scatterer_prim = ScattererPrim.model_validate({})

    return SimPrimContainer(
        world_prim=world_prim,
        scenario_prim=scenario_prim,
        ru_prims=ru_prims,
        ue_prims=ue_prims,
        procedural_ue_prim=procedural_ue_prim,
        panel_prims=panel_prims,
        pattern_prims=pattern_prims,
        material_container=material_container,
        vegetation_material_container=vegetation_material_container,
        scatterer_prim=scatterer_prim,
    )


def test_postprocess_updates_num_users() -> None:
    """Test that _postprocess_prim_container updates sim_num_users."""
    container = _create_minimal_prim_container(
        num_ues=3,
        num_procedural_ues=5,
    )

    _postprocess_prim_container(container)

    # num_users = manual UEs + procedural UEs
    assert container.scenario_prim.sim_num_users == 8


def test_postprocess_fallback_ru_panel_type() -> None:
    """Test that RU with panel_type=0 gets Scenario default."""
    container = _create_minimal_prim_container(
        ru_panel_type=0,  # Unset
        scenario_gnb_panel_type=1,
    )

    _postprocess_prim_container(container)

    assert container.ru_prims[1].aerial_gnb_panel_type == 1


def test_postprocess_fallback_ue_panel_type() -> None:
    """Test that UE with panel_type=0 gets Scenario default."""
    container = _create_minimal_prim_container(
        ue_panel_type=0,  # Unset
        scenario_ue_panel_type=1,
    )

    _postprocess_prim_container(container)

    assert container.ue_prims[1].aerial_ue_panel_type == 1


def test_postprocess_fallback_procedural_ue_panel_type() -> None:
    """Test that procedural UE template with panel_type=0 gets Scenario default."""
    container = _create_minimal_prim_container(
        procedural_ue_panel_type=0,  # Unset
        scenario_ue_panel_type=1,
    )

    _postprocess_prim_container(container)

    assert container.procedural_ue_prim.aerial_ue_panel_type == 1


def test_postprocess_preserves_explicit_panel_type() -> None:
    """Test that explicitly set panel types are preserved."""
    container = _create_minimal_prim_container(
        ru_panel_type=1,  # Explicitly set
        ue_panel_type=1,  # Explicitly set
        procedural_ue_panel_type=1,  # Explicitly set
        scenario_gnb_panel_type=2,  # Different from explicit
        scenario_ue_panel_type=2,  # Different from explicit
    )

    _postprocess_prim_container(container)

    # Should preserve the explicit panel types, not use scenario defaults
    assert container.ru_prims[1].aerial_gnb_panel_type == 1
    assert container.ue_prims[1].aerial_ue_panel_type == 1
    assert container.procedural_ue_prim.aerial_ue_panel_type == 1


# ============================================================================
# count_3d_manual_users Tests
# ============================================================================


def _ue_with(wp_dim: int, gpx_src: str = "", waypoints: bool = True) -> UEPrim:
    """Build a UE with one waypoint of the given dimension, or a GPX source."""
    ue = UEPrim.model_validate({"id": 1})
    ue.wp_dim = wp_dim
    ue.gpx_config = GPXConfig(src=gpx_src)
    if waypoints:
        ue.waypoints_cartesian = [
            WaypointConfig(
                pos=Float3(x=0, y=0, z=600),
                speed=0.0,
                pause_duration=0.0,
                azimuth_offset=0.0,
                arrival_time=-1.0,
            )
        ]
    return ue


def test_count_3d_manual_users() -> None:
    """Only manual users with 3-D waypoints count; 2-D and GPX users do not."""
    ue_prims = {
        1: _ue_with(3),
        2: _ue_with(2),
        3: _ue_with(3, gpx_src="route.gpx", waypoints=False),
        4: _ue_with(3),
        5: _ue_with(3, waypoints=False),
    }
    assert count_3d_manual_users(ue_prims) == 2
    assert count_3d_manual_users({}) == 0


def _cal_cfg(
    targets: Dict[str, bool], codebook: bool = False, vegetation: bool = True
) -> SimpleNamespace:
    """Return a minimal calibration config for _validate_calibration_config."""
    return SimpleNamespace(
        cal=SimpleNamespace(
            targets=SimpleNamespace(**targets),
            measurements=[object()],
            beams=SimpleNamespace(codebook=object()) if codebook else None,
            timeline=SimpleNamespace(start=0, step=1, end=None),
        ),
        gis=SimpleNamespace(
            vegetation=SimpleNamespace(
                active=vegetation,
                geojson=["veg.geojson"] if vegetation else [],
                tree_instancer=SimpleNamespace(instances=[]),
            )
        ),
    )


@pytest.mark.parametrize(
    "targets,codebook,vegetation,tag",
    [
        ({"Materials": False, "UEs": False}, False, True, "[TARGETS_EMPTY]"),
        ({"Materials": False, "UEs": False}, True, True, "[TARGETS_EMPTY]"),
        ({"Materials": True, "UEs": False}, True, True, ""),
        ({"Materials": True, "VegMaterials": True}, False, False, "[TARGETS_VEG]"),
        ({"Materials": True, "VegMaterials": True}, False, True, ""),
    ],
)
def test_calibration_targets_must_train_something(
    caplog: pytest.LogCaptureFixture,
    targets: Dict[str, bool],
    codebook: bool,
    vegetation: bool,
    tag: str,
) -> None:
    """No target without a codebook, or VegMaterials without vegetation, fails."""
    prims = SimpleNamespace(
        scenario_prim=SimpleNamespace(sim_num_procedural_ues=0, sim_batches=1),
        ue_prims={},
    )
    ok = _validate_calibration_config(
        cast(SimPrimContainer, prims),
        cast(SimConfigContainer, _cal_cfg(targets, codebook, vegetation)),
    )
    assert ok is (not tag)
    if tag:
        assert tag in caplog.text


@pytest.mark.parametrize("batches,passes", [(2, False), (1, True)])
def test_calibration_requires_one_batch(
    caplog: pytest.LogCaptureFixture, batches: int, passes: bool
) -> None:
    """sim_batches other than 1 stops the run with [BATCHES]."""
    prims = SimpleNamespace(
        scenario_prim=SimpleNamespace(sim_num_procedural_ues=0, sim_batches=batches),
        ue_prims={},
    )
    ok = _validate_calibration_config(
        cast(SimPrimContainer, prims),
        cast(SimConfigContainer, _cal_cfg({"Materials": True})),
    )
    assert ok is passes
    if not passes:
        assert (
            "[BATCHES] calibration requires sim_batches: 1 (got 2); every GPX "
            "trackpoint is one sample and one measurement row" in caplog.text
        )

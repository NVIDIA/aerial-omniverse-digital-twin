# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for scenario reader."""

from typing import Optional, Dict, Tuple, TypeVar, List, Callable, Any
import pytest
from pxr import Usd, Sdf, UsdGeom, Gf
from aodt.database import Material, Scenario  # type: ignore[attr-defined]
from aodt.emsolver import (  # type: ignore[attr-defined]
    EMDiffractionCoefficient,
    EMDiffuseType,
    EMTruncationPolicy,
    RTConfig,
)
from aodt.stage.material_reader import read_materials
from aodt.stage.scenario_reader import (
    SCENARIO_PRIM_CONTAINER,
    read_scenarios,
    read_rt_config,
    read_is_mobility_seeded,
    read_mobility_params,
    read_enable_wideband,
    update_ue_ru_from_scenario,
)

ScenarioDict = Dict[str, Tuple[Sdf.ValueTypeName, Any]]  # type: ignore[explicit-any]


def create_scenario_test_stage(
    attributes: Optional[ScenarioDict] = None,
) -> tuple[Usd.Stage, Usd.Prim]:
    """Create a temporary USD stage with RT config data."""
    stage = Usd.Stage.CreateInMemory()

    scenario_prim = UsdGeom.Xform.Define(stage, "/Scenario").GetPrim()
    if attributes:
        for attr_name, (attr_type, value) in attributes.items():
            scenario_prim.CreateAttribute(attr_name, attr_type).Set(value)
    return stage, scenario_prim


def test_read_scenarios() -> None:
    """Test reading scenario data from a USD stage."""
    test_values = {
        "sim:ue:panel_type": (Sdf.ValueTypeNames.String, "TestUEPanel"),
        "sim:gnb:panel_type": (Sdf.ValueTypeNames.String, "TestRUPanel"),
        "sim:em:rays": (Sdf.ValueTypeNames.Int, 1000),
        "sim:em:interactions": (Sdf.ValueTypeNames.Int, 5),
        "sim:em:sphere_radius": (Sdf.ValueTypeNames.Float, 1.5),
        "sim:em:diffuse_type": (Sdf.ValueTypeNames.Int, 2),
        "pathViz:maxNumPaths": (Sdf.ValueTypeNames.Int, 100),
        "pathViz:raysSparsity": (Sdf.ValueTypeNames.Int, 10),
        "sim:batches": (Sdf.ValueTypeNames.Int, 50),
        "sim:slots_per_batch": (Sdf.ValueTypeNames.Int, 20),
        "sim:samples_per_slot": (Sdf.ValueTypeNames.Int, 30),
        "sim:duration": (Sdf.ValueTypeNames.Float, 2.5),
        "sim:interval": (Sdf.ValueTypeNames.Float, 0.1),
        "sim:enable_wideband": (Sdf.ValueTypeNames.Bool, True),
        "sim:num_users": (Sdf.ValueTypeNames.Int, 10),
        "sim:perc_indoor_procedural_ues": (Sdf.ValueTypeNames.Float, 5.5),
        "sim:ue:height": (Sdf.ValueTypeNames.Float, 1.8),
        "sim:ueMinSpeed": (Sdf.ValueTypeNames.Float, 0.5),
        "sim:ueMaxSpeed": (Sdf.ValueTypeNames.Float, 2.0),
        "sim:is_seeded": (Sdf.ValueTypeNames.Bool, True),
        "sim:seed": (Sdf.ValueTypeNames.Int, 12345),
    }
    stage, _ = create_scenario_test_stage(test_values)
    scenarios = read_scenarios(stage)

    assert len(scenarios) == 1
    scenario = scenarios[0]
    assert isinstance(scenario, Scenario)
    assert scenario.default_ue_panel == "TestUEPanel"
    assert scenario.default_ru_panel == "TestRUPanel"
    assert scenario.num_emitted_rays_in_thousands == 1000
    assert scenario.num_scene_interactions_per_ray == 5
    assert scenario.rx_sphere_radius_m == pytest.approx(1.5)
    assert scenario.diffuse_type == 2
    assert scenario.max_paths_per_ru_ue_pair == 100
    assert scenario.ray_sparsity == 10
    assert scenario.num_batches == 50
    assert scenario.slots_per_batch == 20
    assert scenario.symbols_per_slot == 30
    assert scenario.duration == pytest.approx(2.5)
    assert scenario.interval == pytest.approx(0.1)
    assert scenario.enable_wideband_cfrs is True
    assert scenario.num_ues == 10
    assert scenario.ue_height == pytest.approx(1.8)
    assert scenario.ue_min_speed == pytest.approx(0.5)
    assert scenario.ue_max_speed == pytest.approx(2.0)
    assert scenario.is_seeded is True
    assert scenario.seed == 12345
    assert scenario.percentage_indoor_ues == pytest.approx(5.5)


def test_missing_scenario_prim() -> None:
    """Test behavior when the Scenario prim is missing."""
    stage, _ = create_scenario_test_stage()
    stage.RemovePrim("/Scenario")
    scenarios = read_scenarios(stage)
    assert len(scenarios) == 0, "Expected empty list when Scenario prim is missing"


def test_missing_scenario_attributes() -> None:
    """Test behavior with missing attributes."""
    stage, _ = create_scenario_test_stage()
    # remove some attributes
    scenario_prim = stage.GetPrimAtPath("/Scenario")
    scenario_prim.RemoveProperty("sim:ue:panel_type")
    scenario_prim.RemoveProperty("sim:em:rays")

    scenarios = read_scenarios(stage)
    assert len(scenarios) == 1
    scenario = scenarios[0]
    assert scenario.default_ue_panel == ""  # default string value
    assert scenario.num_emitted_rays_in_thousands == 0  # default int value


T = TypeVar("T", Scenario, Material)


@pytest.mark.parametrize(
    "reader_func, expected_type",
    [(read_scenarios, Scenario), (read_materials, Material)],
)
def test_invalid_stage(  # type: ignore[misc]
    reader_func: Callable[[Usd.Stage], List[T]], expected_type: type[T]
) -> None:
    """Test behavior with an invalid stage for different types."""
    stage = Usd.Stage.CreateInMemory()

    results = reader_func(stage)
    assert isinstance(results, list), f"Expected list of {type(expected_type)}"
    assert (
        len(results) == 0
    ), f"Expected empty list for invalid stage when reading {type(expected_type)}"


@pytest.mark.parametrize(
    "reader_func, attribute_name",
    [
        (read_is_mobility_seeded, "sim:is_seeded"),
        (read_enable_wideband, "sim:enable_wideband"),
    ],
)
def test_read_scenario_sim_flag(  # type: ignore[misc]
    reader_func: Callable[[Usd.Stage], bool], attribute_name: str
) -> None:
    """Test read enable training attribute from Scenario."""
    stage, scenario_prim = create_scenario_test_stage()
    attr = scenario_prim.CreateAttribute(attribute_name, Sdf.ValueTypeNames.Bool)
    attr.Set(True)
    assert reader_func(
        stage
    ), f"Expected flag to be true for attribute: {attribute_name}"
    attr.Set(False)
    assert not reader_func(
        stage
    ), f"Expected flag to be false for attribute: {attribute_name}"


def test_read_rt_config_defaults() -> None:
    """Test reading RT config with no attributes set (should use defaults)."""
    stage, _ = create_scenario_test_stage()
    config = read_rt_config(stage)

    assert config.num_rays_in_thousands == 500
    assert config.max_num_bounces == 3
    assert config.rx_sphere_radius_cm == pytest.approx(200.0)  # 2.0m * 100
    assert config.em_diffuse_type == EMDiffuseType.LAMBERTIAN
    assert config.use_only_first_antenna_pair is False
    assert config.write_tau_mins is False
    assert config.simulate_ran is False
    assert config.max_num_paths_per_ant_pair == 1000
    # The simulation path never reads the angle buffers, so the stage path
    # builds with them off although the solver's own default is on.
    assert config.write_cir_angles is False
    assert RTConfig().write_cir_angles is True


def test_read_rt_config_custom_values() -> None:
    """Test reading RT config with custom values set."""
    test_values = {
        "sim:em:rays": (Sdf.ValueTypeNames.Int, 1000),
        "sim:em:interactions": (Sdf.ValueTypeNames.Int, 5),
        "sim:em:sphere_radius": (Sdf.ValueTypeNames.Float, 3.0),
        "sim:em:diffuse_type": (Sdf.ValueTypeNames.Int, 1),  # DIRECTIONAL
        "sim:em:max_num_paths_per_ant_pair": (
            Sdf.ValueTypeNames.Int,
            100,
        ),  # DIRECTIONAL
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    # Check custom values
    assert config.num_rays_in_thousands == 1000
    assert config.max_num_bounces == 5
    assert config.rx_sphere_radius_cm == pytest.approx(300.0)  # 3.0m * 100
    assert config.em_diffuse_type == EMDiffuseType.DIRECTIONAL
    assert config.use_only_first_antenna_pair is False
    assert config.write_tau_mins is False
    assert config.simulate_ran is False
    assert config.max_num_paths_per_ant_pair == 100
    assert config.write_cir_angles is False


def test_read_rt_config_vram_budget_default() -> None:
    """A stage without the attribute keeps automatic sizing (0)."""
    stage, _ = create_scenario_test_stage()
    config = read_rt_config(stage)

    assert config.vram_budget_bytes == 0


def test_read_rt_config_vram_budget_set() -> None:
    """A stage that declares a budget hands it to the solver unchanged."""
    budget = 40_000_000_000
    test_values = {
        "sim:em:vram_budget_bytes": (Sdf.ValueTypeNames.Int64, budget),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert config.vram_budget_bytes == budget


def test_read_rt_config_vram_budget_negative() -> None:
    """A negative budget falls back to automatic sizing."""
    test_values = {
        "sim:em:vram_budget_bytes": (Sdf.ValueTypeNames.Int64, -1),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert config.vram_budget_bytes == 0


def test_read_rt_config_vram_budget_not_a_number() -> None:
    """A budget that is not readable as an integer falls back to automatic sizing."""
    test_values = {
        "sim:em:vram_budget_bytes": (Sdf.ValueTypeNames.String, "plenty"),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert config.vram_budget_bytes == 0


def test_scenario_prim_template_declares_the_vram_budget() -> None:
    """A Scenario prim authored from the template carries the budget at 0.

    Without the entry the attribute cannot be created on such a prim at all:
    the attribute-update path only authors names the template declares, so a
    request to set the budget fails and the whole import with it.  0 is the
    value the reader falls back to, so authoring it changes nothing.
    """
    attr = SCENARIO_PRIM_CONTAINER.attrs["sim:em:vram_budget_bytes"]

    assert attr.type == Sdf.ValueTypeNames.Int64
    assert attr.default_value == 0


def test_read_rt_config_fast_mode_default() -> None:
    """A stage without the attribute keeps the shipped default: fast mode on."""
    stage, _ = create_scenario_test_stage()
    config = read_rt_config(stage)

    assert bool(config.fast_mode) is True


def test_read_rt_config_fast_mode_off_when_asked() -> None:
    """A stage that asks for the full trace gets slow mode on the stage path."""
    test_values = {
        "sim:em:fast_mode": (Sdf.ValueTypeNames.Bool, False),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert bool(config.fast_mode) is False


def test_scenario_prim_template_defaults_to_fast_mode() -> None:
    """A Scenario prim authored from the template carries fast mode on."""
    attr = SCENARIO_PRIM_CONTAINER.attrs["sim:em:fast_mode"]

    assert attr.type == Sdf.ValueTypeNames.Bool
    assert attr.default_value is True


def test_read_rt_config_fast_mode_set() -> None:
    """A stage that asks for fast mode now gets it on the stage path too."""
    test_values = {
        "sim:em:fast_mode": (Sdf.ValueTypeNames.Bool, True),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert bool(config.fast_mode) is True


def test_read_rt_config_fast_mode_authored_as_text() -> None:
    """A text value is read as written, where bool("false") would be True."""
    for text, expected in (("false", False), ("true", True), ("", False)):
        test_values = {
            "sim:em:fast_mode": (Sdf.ValueTypeNames.String, text),
        }

        stage, _ = create_scenario_test_stage(test_values)
        config = read_rt_config(stage)

        assert bool(config.fast_mode) is expected


def test_read_rt_config_edge_model_and_policy_defaults() -> None:
    """A stage without the attributes keeps the solver's own defaults."""
    stage, _ = create_scenario_test_stage()
    config = read_rt_config(stage)
    solver_defaults = RTConfig()

    assert config.edge_min_dihedral_deg == solver_defaults.edge_min_dihedral_deg
    assert config.edge_capsule_radius_cm == solver_defaults.edge_capsule_radius_cm
    assert config.truncation_policy == solver_defaults.truncation_policy


def test_read_rt_config_edge_model_and_policy_set() -> None:
    """A stage that declares the three hands them to the solver unchanged."""
    test_values = {
        "sim:em:edge_min_dihedral_deg": (Sdf.ValueTypeNames.Float, 12.0),
        "sim:em:edge_capsule_radius_cm": (Sdf.ValueTypeNames.Float, 100.0),
        "sim:em:truncation_policy": (
            Sdf.ValueTypeNames.Int,
            EMTruncationPolicy.STRONGEST_POWER.value,
        ),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert config.edge_min_dihedral_deg == pytest.approx(12.0)
    assert config.edge_capsule_radius_cm == pytest.approx(100.0)
    assert config.truncation_policy == EMTruncationPolicy.STRONGEST_POWER


def test_read_rt_config_edge_model_out_of_range() -> None:
    """A value the solver would refuse falls back to the default."""
    solver_defaults = RTConfig()
    for attr_name, value in (
        ("sim:em:edge_min_dihedral_deg", 0.5),
        ("sim:em:edge_min_dihedral_deg", 90.0),
        ("sim:em:edge_capsule_radius_cm", 9.0),
        ("sim:em:edge_capsule_radius_cm", 2001.0),
    ):
        stage, _ = create_scenario_test_stage(
            {attr_name: (Sdf.ValueTypeNames.Float, value)}
        )
        config = read_rt_config(stage)

        assert config.edge_min_dihedral_deg == solver_defaults.edge_min_dihedral_deg
        assert config.edge_capsule_radius_cm == solver_defaults.edge_capsule_radius_cm


def test_read_rt_config_edge_model_not_a_number() -> None:
    """A radius that is not readable as a number falls back to the default."""
    test_values = {
        "sim:em:edge_capsule_radius_cm": (Sdf.ValueTypeNames.String, "wide"),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert config.edge_capsule_radius_cm == RTConfig().edge_capsule_radius_cm


def test_read_rt_config_unknown_truncation_policy() -> None:
    """A ranking order the solver does not know falls back to the default."""
    test_values = {
        "sim:em:truncation_policy": (Sdf.ValueTypeNames.Int, 7),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert config.truncation_policy == RTConfig().truncation_policy


def test_read_rt_config_window_caps_and_switches_defaults() -> None:
    """A stage without the four attributes keeps the solver's own defaults."""
    stage, _ = create_scenario_test_stage()
    config = read_rt_config(stage)
    solver_defaults = RTConfig()

    assert (
        config.edge_capsule_radius_max_cm == solver_defaults.edge_capsule_radius_max_cm
    )
    assert config.rx_sphere_radius_max_cm == solver_defaults.rx_sphere_radius_max_cm
    assert config.aimed_los_rays == solver_defaults.aimed_los_rays
    assert config.relaunch_election == solver_defaults.relaunch_election


def test_read_rt_config_window_caps_and_switches_set() -> None:
    """A stage that declares the four hands them to the solver unchanged."""
    test_values = {
        "sim:em:edge_capsule_radius_max_cm": (Sdf.ValueTypeNames.Float, 0.0),
        "sim:em:rx_sphere_radius_max_cm": (Sdf.ValueTypeNames.Float, 0.0),
        "sim:em:aimed_los_rays": (Sdf.ValueTypeNames.Int, 0),
        "sim:em:relaunch_election": (Sdf.ValueTypeNames.Int, 0),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert config.edge_capsule_radius_max_cm == pytest.approx(0.0)
    assert config.rx_sphere_radius_max_cm == pytest.approx(0.0)
    assert config.aimed_los_rays == 0
    assert config.relaunch_election == 0


def test_read_rt_config_window_caps_out_of_range() -> None:
    """A cap the solver would refuse falls back to the default."""
    solver_defaults = RTConfig()
    for attr_name, value in (
        ("sim:em:edge_capsule_radius_max_cm", 9.0),
        ("sim:em:edge_capsule_radius_max_cm", 2001.0),
        ("sim:em:rx_sphere_radius_max_cm", 9.0),
        ("sim:em:rx_sphere_radius_max_cm", 501.0),
    ):
        stage, _ = create_scenario_test_stage(
            {attr_name: (Sdf.ValueTypeNames.Float, value)}
        )
        config = read_rt_config(stage)

        assert (
            config.edge_capsule_radius_max_cm
            == solver_defaults.edge_capsule_radius_max_cm
        )
        assert config.rx_sphere_radius_max_cm == solver_defaults.rx_sphere_radius_max_cm


def test_read_rt_config_unknown_discovery_switch() -> None:
    """A switch that is neither 0 nor 1 falls back to the default."""
    solver_defaults = RTConfig()
    for attr_name in ("sim:em:aimed_los_rays", "sim:em:relaunch_election"):
        stage, _ = create_scenario_test_stage({attr_name: (Sdf.ValueTypeNames.Int, 2)})
        config = read_rt_config(stage)

        assert config.aimed_los_rays == solver_defaults.aimed_los_rays
        assert config.relaunch_election == solver_defaults.relaunch_election


def test_read_rt_config_scatter_first_and_guards_defaults() -> None:
    """A stage without the three attributes keeps the solver's own defaults."""
    stage, _ = create_scenario_test_stage()
    config = read_rt_config(stage)
    solver_defaults = RTConfig()

    assert config.scatter_first_reflections == solver_defaults.scatter_first_reflections
    assert config.building_contact_tol_cm == solver_defaults.building_contact_tol_cm
    assert config.building_inside_guard == solver_defaults.building_inside_guard


def test_read_rt_config_scatter_first_and_guards_set() -> None:
    """A stage that declares the three hands them to the solver unchanged."""
    test_values = {
        "sim:em:scatter_first_reflections": (Sdf.ValueTypeNames.Int, -1),
        "sim:em:building_contact_tol_cm": (Sdf.ValueTypeNames.Float, 50.0),
        "sim:em:building_inside_guard": (Sdf.ValueTypeNames.Int, 1),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert config.scatter_first_reflections == -1
    assert config.building_contact_tol_cm == pytest.approx(50.0)
    assert config.building_inside_guard == 1


def test_read_rt_config_scatter_first_and_guards_out_of_range() -> None:
    """A value the solver would refuse falls back to the default."""
    solver_defaults = RTConfig()
    for attr_name, attr_type, value in (
        ("sim:em:scatter_first_reflections", Sdf.ValueTypeNames.Int, -2),
        ("sim:em:scatter_first_reflections", Sdf.ValueTypeNames.Int, 6),
        ("sim:em:building_contact_tol_cm", Sdf.ValueTypeNames.Float, 0.5),
        ("sim:em:building_contact_tol_cm", Sdf.ValueTypeNames.Float, 101.0),
        ("sim:em:building_inside_guard", Sdf.ValueTypeNames.Int, 3),
    ):
        stage, _ = create_scenario_test_stage({attr_name: (attr_type, value)})
        config = read_rt_config(stage)

        assert (
            config.scatter_first_reflections
            == solver_defaults.scatter_first_reflections
        )
        assert config.building_contact_tol_cm == solver_defaults.building_contact_tol_cm
        assert config.building_inside_guard == solver_defaults.building_inside_guard


def test_read_rt_config_party_wall_rule_steps_down_without_a_tolerance() -> None:
    """A tolerance of 0 keeps the guard but drops the party-wall rule."""
    stage, _ = create_scenario_test_stage(
        {"sim:em:building_contact_tol_cm": (Sdf.ValueTypeNames.Float, 0.0)}
    )
    config = read_rt_config(stage)

    assert config.building_contact_tol_cm == pytest.approx(0.0)
    assert config.building_inside_guard == 1


def test_read_rt_config_guards_off_together() -> None:
    """A stage that turns both guards off is handed to the solver as it is."""
    stage, _ = create_scenario_test_stage(
        {
            "sim:em:building_contact_tol_cm": (Sdf.ValueTypeNames.Float, 0.0),
            "sim:em:building_inside_guard": (Sdf.ValueTypeNames.Int, 0),
        }
    )
    config = read_rt_config(stage)

    assert config.building_contact_tol_cm == pytest.approx(0.0)
    assert config.building_inside_guard == 0


def test_read_rt_config_diffraction_and_diffuse_defaults() -> None:
    """A stage without the three attributes keeps the solver's own defaults."""
    stage, _ = create_scenario_test_stage()
    config = read_rt_config(stage)
    solver_defaults = RTConfig()

    assert config.keller_exact_children == solver_defaults.keller_exact_children
    assert config.diffraction_coefficient == solver_defaults.diffraction_coefficient
    assert config.diffuse_after_reflections == solver_defaults.diffuse_after_reflections


def test_read_rt_config_diffraction_and_diffuse_set() -> None:
    """A stage that declares the three hands them to the solver unchanged."""
    test_values = {
        "sim:em:keller_exact_children": (Sdf.ValueTypeNames.Int, 0),
        "sim:em:diffraction_coefficient": (Sdf.ValueTypeNames.Int, 0),
        "sim:em:diffuse_after_reflections": (Sdf.ValueTypeNames.Int, 2),
    }

    stage, _ = create_scenario_test_stage(test_values)
    config = read_rt_config(stage)

    assert config.keller_exact_children == 0
    assert config.diffraction_coefficient == EMDiffractionCoefficient.WEIGHT_FREE
    assert config.diffuse_after_reflections == 2


def test_read_rt_config_diffraction_and_diffuse_out_of_range() -> None:
    """A value the solver would refuse falls back to the default."""
    solver_defaults = RTConfig()
    for attr_name, value in (
        ("sim:em:keller_exact_children", 2),
        ("sim:em:diffraction_coefficient", 2),
        ("sim:em:diffuse_after_reflections", -2),
        ("sim:em:diffuse_after_reflections", 6),
    ):
        stage, _ = create_scenario_test_stage(
            {attr_name: (Sdf.ValueTypeNames.Int, value)}
        )
        config = read_rt_config(stage)

        assert config.keller_exact_children == solver_defaults.keller_exact_children
        assert config.diffraction_coefficient == solver_defaults.diffraction_coefficient
        assert (
            config.diffuse_after_reflections
            == solver_defaults.diffuse_after_reflections
        )


def test_read_rt_config_invalid_stage() -> None:
    """Test reading RT config from an invalid stage."""
    stage = Usd.Stage.CreateInMemory()
    # Don't create prims so empty stage
    config = read_rt_config(stage)

    # Should get default values
    assert config.num_rays_in_thousands == 500
    assert config.max_num_bounces == 3
    assert config.rx_sphere_radius_cm == pytest.approx(200.0)
    assert config.em_diffuse_type == EMDiffuseType.LAMBERTIAN
    assert config.max_num_paths_per_ant_pair == 1000


def test_read_rt_config_invalid_diffuse_type() -> None:
    """Test reading RT config with invalid diffuse type."""
    test_values = {
        "sim:em:diffuse_type": (Sdf.ValueTypeNames.Int, 99)
    }  # Invalid enum value should raise value error

    stage, _ = create_scenario_test_stage(test_values)
    with pytest.raises(ValueError):
        read_rt_config(stage)


@pytest.mark.parametrize(
    "test_params",
    [
        {
            "description": "basic_timing_mode",
            "attributes": {
                "sim:duration": (Sdf.ValueTypeNames.Double, 2.0),
                "sim:interval": (Sdf.ValueTypeNames.Double, 0.1),
                "sim:num_procedural_ues": (Sdf.ValueTypeNames.Int, 10),
                "sim:perc_indoor_procedural_ues": (Sdf.ValueTypeNames.Float, 15.5),
                "sim:batches": (Sdf.ValueTypeNames.Int, 5),
            },
            "expected": {
                "duration": 2.0,
                "interval": 0.1,
                "num_procedural_outdoor_2d_users": 8,
                "batches": 5,
                "slots_per_batch": 0,
                "samples_per_slot": 1,
                "enable_slot_symbol_mode": False,
            },
        },
        {
            "description": "slot_symbol_mode",
            "attributes": {
                "sim:slots_per_batch": (Sdf.ValueTypeNames.Int, 14),
                "sim:samples_per_slot": (Sdf.ValueTypeNames.Int, 2),
                "sim:num_procedural_ues": (Sdf.ValueTypeNames.Int, 5),
                "sim:perc_indoor_procedural_ues": (Sdf.ValueTypeNames.Float, 35.0),
            },
            "expected": {
                "slots_per_batch": 14,
                "samples_per_slot": 2,
                "num_procedural_outdoor_2d_users": 3,
                "batches": 1,
                "enable_slot_symbol_mode": True,
            },
        },
    ],
)
def test_mobility_params_configurations(test_params: Dict) -> None:  # type: ignore[misc, type-arg]
    """Test different mobility parameter configurations."""
    stage, _ = create_scenario_test_stage(test_params["attributes"])
    config = read_mobility_params(stage)

    for key, expected_value in test_params["expected"].items():
        actual = getattr(config, key)
        assert actual == pytest.approx(
            expected_value
        ), f"Failed {test_params['description']}: {key} = {actual} != {expected_value}"


@pytest.mark.parametrize(
    "speed_params",
    [
        (0.0, 0.0),
        (1.0, 2.0),
        (5.0, 10.0),
    ],
)
def test_mobility_params_speed(speed_params: Tuple[float, float]) -> None:
    """Test speed parameter configurations."""
    stage, scenario = create_scenario_test_stage()
    min_speed, max_speed = speed_params

    scenario.CreateAttribute("sim:ueMinSpeed", Sdf.ValueTypeNames.Double).Set(min_speed)
    scenario.CreateAttribute("sim:ueMaxSpeed", Sdf.ValueTypeNames.Double).Set(max_speed)

    config = read_mobility_params(stage).mcfg

    assert config is not None
    assert config.speed.x == min_speed
    assert config.speed.y == max_speed


@pytest.mark.parametrize(
    "panel_params",
    [
        ("panel1", "panel2"),
        ("omnidirectional", "directional"),
        ("", ""),
    ],
)
def test_mobility_params_panel(panel_params: Tuple[str, str]) -> None:
    """Test panel type configurations."""
    stage, scenario = create_scenario_test_stage()
    gnb_panel, ue_panel = panel_params

    scenario.CreateAttribute("sim:gnb:panel_type", Sdf.ValueTypeNames.String).Set(
        gnb_panel
    )
    scenario.CreateAttribute("sim:ue:panel_type", Sdf.ValueTypeNames.String).Set(
        ue_panel
    )

    config = read_mobility_params(stage).mcfg

    assert config is not None
    assert config.panel_gnb == gnb_panel
    assert config.panel_ue == ue_panel


def test_mobility_params_seeding() -> None:
    """Test seeding parameter configurations."""
    stage, scenario = create_scenario_test_stage()

    scenario.CreateAttribute("sim:is_seeded", Sdf.ValueTypeNames.Bool).Set(True)
    scenario.CreateAttribute("sim:seed", Sdf.ValueTypeNames.Int).Set(12345)

    config = read_mobility_params(stage).mcfg

    assert config is not None
    assert config.is_seeded is True
    assert config.seed == 12345


def test_mobility_params_scale() -> None:
    """Test scale configuration."""
    stage, _ = create_scenario_test_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 0.25)
    assert UsdGeom.GetStageMetersPerUnit(stage) == pytest.approx(0.25)

    config = read_mobility_params(stage).mcfg

    assert config is not None
    assert config.scale == pytest.approx(4.0)  # 1 / 0.25


def test_mobility_params_ue_height() -> None:
    """Test UE height configuration."""
    stage, scenario = create_scenario_test_stage()

    test_height = 1.5
    scenario.CreateAttribute("sim:ue:height", Sdf.ValueTypeNames.Double).Set(
        test_height
    )

    config = read_mobility_params(stage).mcfg

    assert config is not None
    assert config.height_ue == test_height


def test_mobility_params_empty_stage() -> None:
    """Test reading configuration from an empty stage."""
    stage, _ = create_scenario_test_stage()
    config = read_mobility_params(stage).mcfg

    assert config is not None
    assert config.duration == pytest.approx(0.0005)  # 1 slot, scs=30khz
    assert config.interval == pytest.approx(0.0005)  # 1 slot, scs=30khz
    assert config.users == 0
    assert config.batches == 1  # default
    assert config.slot_symbol_mode is True
    assert config.slots_per_batch == 1  # default in slot_symbol_mode
    assert config.samples_per_slot == 1  # default in slot_symbol_mode
    assert config.percentage_indoor_users == pytest.approx(0.0)


def test_update_ue_ru_prim_from_scenario() -> None:
    """Test updating UEs/RUs from Scenario."""
    ue_height_in_scenario = 1.8
    ue_radius_in_scenario = 1.5
    test_values = {
        "sim:ue:panel_type": (Sdf.ValueTypeNames.String, "TestUEPanel"),
        "sim:gnb:panel_type": (Sdf.ValueTypeNames.String, "TestRUPanel"),
        "sim:ue:radius": (Sdf.ValueTypeNames.Float, ue_radius_in_scenario),
        "sim:ue:height": (Sdf.ValueTypeNames.Float, ue_height_in_scenario),
    }
    stage, _ = create_scenario_test_stage(test_values)
    stage_unit = UsdGeom.GetStageMetersPerUnit(stage)
    ru = stage.DefinePrim("/RUs/ru_0002")
    ru.CreateAttribute("aerial:gnb:panel_type", Sdf.ValueTypeNames.String).Set(
        "InitialRUPanel"
    )
    n_ue = 2
    for ue_id in range(1, n_ue + 1):
        ue = stage.DefinePrim(f"/UEs/ue_{ue_id:04d}", "Capsule")
        ue.CreateAttribute("aerial:ue:panel_type", Sdf.ValueTypeNames.String).Set(
            "InitialUEPanel"
        )
        ue_height = ue_height_in_scenario - 0.5
        ue_radius = ue_radius_in_scenario - 0.5
        ue.CreateAttribute("height", Sdf.ValueTypeNames.Double).Set(
            ue_height / stage_unit
        )
        ue.CreateAttribute("radius", Sdf.ValueTypeNames.Double).Set(
            ue_radius / stage_unit
        )
        z_offset = (ue_height - ue_radius) / 2.0
        xform_api = UsdGeom.XformCommonAPI(ue)
        xform_api.SetTranslate(Gf.Vec3d(0.0, 0.0, z_offset))

    ret = update_ue_ru_from_scenario(stage)
    assert ret == 0

    assert ru.GetAttribute("aerial:gnb:panel_type").Get() == "TestRUPanel"
    for ue_id in range(1, n_ue + 1):
        ue = stage.GetPrimAtPath(f"/UEs/ue_{ue_id:04d}")
        assert ue.GetAttribute("aerial:ue:panel_type").Get() == "TestUEPanel"
        assert ue.GetAttribute("height").Get() == pytest.approx(
            ue_height_in_scenario / stage_unit, rel=1e-6
        )
        assert ue.GetAttribute("radius").Get() == pytest.approx(
            ue_radius_in_scenario / stage_unit, rel=1e-6
        )

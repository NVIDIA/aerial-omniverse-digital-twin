# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test configs builder functionality."""

from aodt.fetcher.scenario_prim import ScenarioPrim
from aodt.ctx_builder.configs_builder import _get_rt_config
from aodt.utils.return_wrapper import Success
from aodt.emsolver import (  # type: ignore[attr-defined]
    EMDiffractionCoefficient,
    EMTruncationPolicy,
    EMTruncationScope,
    RTConfig,
)

# ============================================================================
# _get_rt_config Tests
# ============================================================================


def test_get_rt_config_maps_scenario_prim_fields() -> None:
    """Test that _get_rt_config maps scenario prim fields to rt config."""
    scenario = ScenarioPrim()
    scenario.sim_em_max_num_transmissions = 2
    scenario.sim_em_write_cir_angles = True
    scenario.sim_em_vram_budget_bytes = 1000000000
    # assert default truncation scope is COMMON_SET
    assert scenario.sim_em_truncation_scope == EMTruncationScope.COMMON_SET.value
    # change truncation scope to POOLED
    scenario.sim_em_truncation_scope = EMTruncationScope.POOLED.value

    result = _get_rt_config(scenario)
    assert isinstance(result, Success)
    rt_config = result.value
    assert rt_config.max_num_transmissions == scenario.sim_em_max_num_transmissions
    assert rt_config.truncation_scope == scenario.sim_em_truncation_scope
    assert (
        rt_config.write_truncation_receipts == scenario.sim_em_write_truncation_receipts
    )
    # The simulation path never reads the angle buffers: off, whatever the key says.
    assert rt_config.write_cir_angles is False
    assert rt_config.vram_budget_bytes == scenario.sim_em_vram_budget_bytes


def test_scenario_defaults_match_the_solver_defaults() -> None:
    """The scenario defaults are the solver's own, field by field.

    A default that drifts away from the header's would change the program a
    configuration runs without anyone asking for it, so the scenario is
    compared against a default-constructed RTConfig, which carries exactly
    what the solver header declares.
    """
    scenario = ScenarioPrim()
    solver_defaults = RTConfig()

    assert (
        scenario.sim_em_edge_min_dihedral_deg == solver_defaults.edge_min_dihedral_deg
    )
    assert (
        scenario.sim_em_edge_capsule_radius_cm == solver_defaults.edge_capsule_radius_cm
    )
    assert (
        scenario.sim_em_edge_capsule_radius_max_cm
        == solver_defaults.edge_capsule_radius_max_cm
    )
    assert (
        scenario.sim_em_rx_sphere_radius_max_cm
        == solver_defaults.rx_sphere_radius_max_cm
    )
    assert scenario.sim_em_aimed_los_rays == solver_defaults.aimed_los_rays
    assert scenario.sim_em_relaunch_election == solver_defaults.relaunch_election
    assert (
        scenario.sim_em_scatter_first_reflections
        == solver_defaults.scatter_first_reflections
    )
    assert (
        scenario.sim_em_building_contact_tol_cm
        == solver_defaults.building_contact_tol_cm
    )
    assert (
        scenario.sim_em_building_inside_guard == solver_defaults.building_inside_guard
    )
    assert scenario.sim_em_truncation_policy == solver_defaults.truncation_policy
    assert (
        scenario.sim_em_keller_exact_children == solver_defaults.keller_exact_children
    )
    assert (
        scenario.sim_em_diffraction_coefficient
        == solver_defaults.diffraction_coefficient
    )
    assert (
        scenario.sim_em_diffuse_after_reflections
        == solver_defaults.diffuse_after_reflections
    )


def test_get_rt_config_default_is_fast_mode() -> None:
    """A scenario that says nothing about the mode runs fast mode.

    This is the one field where the scenario default deliberately differs
    from the solver header's: the solver library keeps fast_mode off, so a
    caller that builds its own RTConfig gets the full trace unless it asks,
    while the product (every configuration file, stage and generated
    configuration) runs fast mode unless the user asks for slow mode.
    """
    result = _get_rt_config(ScenarioPrim())
    assert isinstance(result, Success)
    assert bool(result.value.fast_mode) is True
    assert bool(RTConfig().fast_mode) is False

    slow = ScenarioPrim()
    slow.sim_em_fast_mode = False
    result = _get_rt_config(slow)
    assert isinstance(result, Success)
    assert bool(result.value.fast_mode) is False


def test_get_rt_config_carries_the_construction_time_fields() -> None:
    """Every frozen field reaches the solver configuration."""
    scenario = ScenarioPrim()
    scenario.sim_em_edge_min_dihedral_deg = 12.0
    scenario.sim_em_edge_capsule_radius_cm = 100.0
    scenario.sim_em_edge_capsule_radius_max_cm = 0.0
    scenario.sim_em_rx_sphere_radius_max_cm = 0.0
    scenario.sim_em_aimed_los_rays = 0
    scenario.sim_em_relaunch_election = 0
    scenario.sim_em_scatter_first_reflections = 0
    # The party-wall rule needs the tolerance, so the state steps down first.
    scenario.sim_em_building_inside_guard = 0
    scenario.sim_em_building_contact_tol_cm = 0.0
    scenario.sim_em_truncation_policy = EMTruncationPolicy.STRONGEST_POWER.value
    scenario.sim_em_keller_exact_children = 0
    scenario.sim_em_diffraction_coefficient = EMDiffractionCoefficient.WEIGHT_FREE.value
    scenario.sim_em_diffuse_after_reflections = 2

    result = _get_rt_config(scenario)
    assert isinstance(result, Success)
    rt_config = result.value

    assert rt_config.edge_min_dihedral_deg == 12.0
    assert rt_config.edge_capsule_radius_cm == 100.0
    assert rt_config.edge_capsule_radius_max_cm == 0.0
    assert rt_config.rx_sphere_radius_max_cm == 0.0
    assert rt_config.aimed_los_rays == 0
    assert rt_config.relaunch_election == 0
    assert rt_config.scatter_first_reflections == 0
    assert rt_config.building_contact_tol_cm == 0.0
    assert rt_config.building_inside_guard == 0
    assert rt_config.truncation_policy == EMTruncationPolicy.STRONGEST_POWER
    assert rt_config.keller_exact_children == 0
    assert rt_config.diffraction_coefficient == EMDiffractionCoefficient.WEIGHT_FREE
    assert rt_config.diffuse_after_reflections == 2


def test_get_rt_config_leaves_the_defaults_alone() -> None:
    """A scenario that names none of them keeps the solver defaults."""
    result = _get_rt_config(ScenarioPrim())
    assert isinstance(result, Success)
    rt_config = result.value
    solver_defaults = RTConfig()

    assert rt_config.edge_min_dihedral_deg == solver_defaults.edge_min_dihedral_deg
    assert rt_config.edge_capsule_radius_cm == solver_defaults.edge_capsule_radius_cm
    assert (
        rt_config.edge_capsule_radius_max_cm
        == solver_defaults.edge_capsule_radius_max_cm
    )
    assert rt_config.rx_sphere_radius_max_cm == solver_defaults.rx_sphere_radius_max_cm
    assert rt_config.aimed_los_rays == solver_defaults.aimed_los_rays
    assert rt_config.relaunch_election == solver_defaults.relaunch_election
    assert (
        rt_config.scatter_first_reflections == solver_defaults.scatter_first_reflections
    )
    assert rt_config.building_contact_tol_cm == solver_defaults.building_contact_tol_cm
    assert rt_config.building_inside_guard == solver_defaults.building_inside_guard
    assert rt_config.truncation_policy == solver_defaults.truncation_policy
    assert rt_config.keller_exact_children == solver_defaults.keller_exact_children
    assert rt_config.diffraction_coefficient == solver_defaults.diffraction_coefficient
    assert (
        rt_config.diffuse_after_reflections == solver_defaults.diffuse_after_reflections
    )

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simulation context builder for static configuration."""

from dataclasses import dataclass
from typing import TypeVar
import logging
from aodt.fetcher.prim_composer import SimPrimContainer
from aodt.fetcher.scenario_prim import ScenarioPrim
from aodt.ctx_builder.antenna_builder import (
    convert_prims_to_antenna_info,
    AntennaContext,
)
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.emsolver import (  # type: ignore[attr-defined]
    EMDiffractionCoefficient,
    EMDiffuseType,
    EMTruncationPolicy,
    EMTruncationScope,
    EMVegetationModel,
    RTConfig,
)


# pybind11 enums are not iterable so write a wrapper for it
T = TypeVar("T", EMVegetationModel, EMDiffuseType, EMTruncationScope)


def _iterate_pybind_enum(enum_type: T) -> T:
    for _, member in enum_type.__members__.items():
        yield member


@dataclass
class ConfigsContextContainer:
    """Container for static configuration parameters."""

    rt_config: RTConfig
    antenna_context: AntennaContext
    # Where the per-antenna-pair path cap got its value, for the setup log.
    em_path_cap_source: str = ""


def _apply_construction_time_fields(
    rt_config: RTConfig, scenario_prim: ScenarioPrim
) -> None:
    """Set the RTConfig fields the solver reads once, at construction.

    The edge model (which folds count as diffracting edges, how wide the
    detector around them is and how far that detector may grow with range),
    the receiver detector window, the aimed line-of-sight probe, the
    relaunch election, the depth of the scatter-first class, the two
    building guards, the order in which candidate paths are admitted when
    the per-pair cap binds, the exact diffraction children, the diffraction
    coefficient and the depth after which a diffuse scatter may still end a
    specular chain are all frozen when the solver is built: a later call
    carrying different values is refused.  None of them is a
    parameter of the RTConfig constructor, whose argument list is the
    replay-dump compatibility contract, so they are set on the built object.

    Args:
        rt_config: The configuration to complete, modified in place
        scenario_prim: ScenarioPrim carrying the requested values
    """
    rt_config.edge_min_dihedral_deg = scenario_prim.sim_em_edge_min_dihedral_deg
    rt_config.edge_capsule_radius_cm = scenario_prim.sim_em_edge_capsule_radius_cm
    rt_config.edge_capsule_radius_max_cm = (
        scenario_prim.sim_em_edge_capsule_radius_max_cm
    )
    rt_config.rx_sphere_radius_max_cm = scenario_prim.sim_em_rx_sphere_radius_max_cm
    rt_config.aimed_los_rays = scenario_prim.sim_em_aimed_los_rays
    rt_config.relaunch_election = scenario_prim.sim_em_relaunch_election
    rt_config.scatter_first_reflections = scenario_prim.sim_em_scatter_first_reflections
    rt_config.building_contact_tol_cm = scenario_prim.sim_em_building_contact_tol_cm
    rt_config.building_inside_guard = scenario_prim.sim_em_building_inside_guard
    rt_config.truncation_policy = EMTruncationPolicy(
        scenario_prim.sim_em_truncation_policy
    )
    rt_config.keller_exact_children = scenario_prim.sim_em_keller_exact_children
    rt_config.diffraction_coefficient = EMDiffractionCoefficient(
        scenario_prim.sim_em_diffraction_coefficient
    )
    rt_config.diffuse_after_reflections = scenario_prim.sim_em_diffuse_after_reflections


def _get_rt_config(scenario_prim: ScenarioPrim) -> Result[RTConfig]:
    """Build RTConfig C++ object from ScenarioPrim.

    Args:
        scenario_prim: ScenarioPrim containing simulation parameters

    Returns:
        Result containing RTConfig on success, Failure on error
    """
    try:
        # Direct attribute access now works normally as these are standard python types
        max_interactions = scenario_prim.sim_em_interactions
        diffuse_type = EMDiffuseType(scenario_prim.sim_em_diffuse_type)
        num_rays_in_thousands = scenario_prim.sim_em_rays
        rx_sphere_radius_meter = scenario_prim.sim_em_sphere_radius
        max_num_paths_per_ant_pair = scenario_prim.sim_em_max_num_paths_per_ant_pair
        vegetation_model = EMVegetationModel(scenario_prim.sim_em_vegetation_model)
        fast_mode = scenario_prim.sim_em_fast_mode
        max_num_transmissions = scenario_prim.sim_em_max_num_transmissions
        truncation_scope = EMTruncationScope(scenario_prim.sim_em_truncation_scope)
        write_truncation_receipts = scenario_prim.sim_em_write_truncation_receipts
        if scenario_prim.sim_em_write_cir_angles:
            logging.info(
                "sim_em_write_cir_angles is set, but the simulation path never "
                "reads the angle buffers and runs with them off; an on-demand "
                "CIR allocation takes the flag from its own request"
            )

        # Validate enum values
        valid_diffuse_types = _iterate_pybind_enum(EMDiffuseType)
        if diffuse_type not in valid_diffuse_types:
            logging.error(
                f"Invalid diffuse_type value: {diffuse_type}. "
                f"Must be one of {valid_diffuse_types}"
            )
            return Failure(code=-1)

        valid_vegetation_models = _iterate_pybind_enum(EMVegetationModel)
        if vegetation_model not in valid_vegetation_models:
            logging.error(
                f"Invalid vegetation_model value: {vegetation_model}. "
                f"Must be one of {valid_vegetation_models}"
            )
            return Failure(code=-2)

        valid_truncation_scopes = _iterate_pybind_enum(EMTruncationScope)
        if truncation_scope not in valid_truncation_scopes:
            logging.error(
                f"Invalid truncation_scope value: {truncation_scope}. "
                f"Must be one of {valid_truncation_scopes}"
            )
            return Failure(code=-3)

        rt_config = RTConfig(
            max_num_bounces=max_interactions,
            em_diffuse_type=diffuse_type,
            use_only_first_antenna_pair=False,
            write_tau_mins=False,
            # Used by emsolver when writing CFR result memory.
            # Defaults to False; set later in the simulation context.
            write_cfr_results=False,
            num_rays_in_thousands=num_rays_in_thousands,
            rx_sphere_radius_cm=rx_sphere_radius_meter * 100,
            # Retained for emsolver ABI compatibility; asim_em is EM-only.
            simulate_ran=False,
            max_num_paths_per_ant_pair=max_num_paths_per_ant_pair,
            em_vegetation_model=vegetation_model,
            write_cir_results=False,
            copy_ray_paths_to_host=False,
            fast_mode=fast_mode,
            vram_budget_bytes=scenario_prim.sim_em_vram_budget_bytes,
            max_num_transmissions=max_num_transmissions,
            truncation_scope=truncation_scope,
            write_truncation_receipts=write_truncation_receipts,
            # The simulation path never reads the angle buffers; leaving them
            # off saves their share of every tap's result reservation.
            write_cir_angles=False,
        )
        _apply_construction_time_fields(rt_config, scenario_prim)

        return Success(rt_config)

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to get RT configuration: {e}")
        return Failure(code=-1)


def build_configs_context(
    prim_container: SimPrimContainer,
) -> Result[ConfigsContextContainer]:
    """Build ConfigsContextContainer from prim container.

    This builds:
    1. RTConfig from ScenarioPrim
    2. AntennaInfo from PanelPrims + PatternPrims

    Args:
        prim_container: SimPrimContainer with all prims

    Returns:
        Result containing ConfigsContextContainer on success, Failure on error
    """
    # 1. Build RTConfig
    match _get_rt_config(prim_container.scenario_prim):
        case Success(value=rt_config):
            pass
        case Failure(code=c):
            return Failure(c)

    # 2. Build AntennaInfo
    match convert_prims_to_antenna_info(
        prim_container.panel_prims,
        prim_container.pattern_prims,
    ):
        case Success(value=antenna_result):
            pass
        case Failure(code=c):
            logging.error(f"Failed to convert prims to antenna info: {c}")
            return Failure(c)

    return Success(
        ConfigsContextContainer(
            rt_config=rt_config,
            antenna_context=antenna_result,
            em_path_cap_source=prim_container.scenario_prim.attribute_source(
                "sim_em_max_num_paths_per_ant_pair"
            ),
        )
    )

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AODT EM Worker context composer."""

import logging
from dataclasses import dataclass
from typing import List, Optional
from aodt.ctx_builder.configs_builder import (
    ConfigsContextContainer,
    build_configs_context,
)
from aodt.ctx_builder.mobility_builder import (
    MobilityContextContainer,
    build_mobility_context,
)
from aodt.ctx_builder.geometry_builder import (
    GeometryContextContainer,
    build_geometry_context,
)
from aodt.ctx_builder.db_builder import DBContextContainer, build_db_context
from aodt.dt_server.simulation_objects_container import SimulationObjectsContainer
from aodt.fetcher.sim_config_parser import (
    SimConfigDb,
    SimConfigContainer,
)
from aodt.calibration.models import SimConfigCalibration
from aodt.fetcher.prim_composer import SimPrimContainer
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.connector.sim_state import SimTrigger, SimulationState
from aodt.connector.omni_messages import StartSimResult
from aodt.mobility import (  # type: ignore[attr-defined]
    ReadOnlyUserVec,
    UserEquipment,
)


def _build_simulation_state() -> SimulationState:
    """Build simulation state and transition to mobility available.

    Returns:
        SimulationState: Initialized state machine in MOBILITY_AVAILABLE state
    """
    ss = SimulationState()
    ss.consume(SimTrigger.SIM_MOBILITY)  # Transition to mobility available
    return ss


def _build_user_equipments_from_users(
    users: ReadOnlyUserVec,
) -> List[UserEquipment]:
    """Extract UserEquipment list from users.

    Each User object has a `params` field that is already a UserEquipment.
    This is the authoritative source for UE parameters (panel, height,
    radiated_power_w, mech_tilt_degs).

    Note: RXInfo (ue_infos) is time-dependent and reconstructed each time step
    via build_ue_info. UserEquipment is time-independent static configuration.

    Args:
        users: ReadOnlyUserVec containing User objects from mobility model

    Returns:
        List of UserEquipment extracted from users
    """
    return [user.params for user in users]


def _assemble_sim_obj_container(
    configs_context: ConfigsContextContainer,
    mobility_context: MobilityContextContainer,
    geometry_context: GeometryContextContainer,
    db_context: DBContextContainer,
    cal_config: Optional[SimConfigCalibration] = None,
    sim_cfg_submitted: Optional[SimConfigContainer] = None,
) -> Result[SimulationObjectsContainer]:
    """Assemble SimulationObjectsContainer from individual context containers.

    Args:
        configs_context: Contains RTConfig, AntennaInfo, om_panels, om_patterns
        mobility_context: Contains MobilityConfig, RU/UE info, mstate
        geometry_context: Contains GeometryInfo
        db_context: Contains database configuration
        cal_config: containing calibration configuration
        sim_cfg_submitted: containing submitted simulation configuration

    Returns:
        Result[SimulationObjectsContainer]: Success with SimulationObjectsContainer or Failure.
    """
    ss = _build_simulation_state()

    # Extract UserEquipment from users (each user.params is already a UserEquipment)
    user_equipments = _build_user_equipments_from_users(
        mobility_context.mstate.mobility_users
    )

    enable_dynamic_scattering = bool(mobility_context.scatterer_infos)

    # Build StartSimResult from context containers
    # This mirrors the structure created in handler_play_stage
    ssr = StartSimResult(
        patterns=configs_context.antenna_context.om_patterns,
        panels=configs_context.antenna_context.om_panels,
        ue_infos=mobility_context.ue_infos,
        ru_infos=mobility_context.ru_infos,
        user_equipments=user_equipments,
        opt_in_db_tables=db_context.opt_in_tables,
        opt_in_tables_options=db_context.opt_in_tables_options,
        geometry_info=geometry_context.geometry_info,
        list_of_hashes=geometry_context.list_of_hashes,
        rt_config=configs_context.rt_config,
        mobility_config=mobility_context.mobility_config,
        enable_dynamic_scattering=enable_dynamic_scattering,
        start_success=True,
        db_host=db_context.db_host,
        sim_id=db_context.sim_id,
        db_port=db_context.db_port,
        db_worker_mode=db_context.worker_mode,
        parquet_export_config=db_context.parquet_export,
        em_path_cap_source=configs_context.em_path_cap_source,
    )

    soc = SimulationObjectsContainer(
        simulation_state=ss,
        start_sim_result=ssr,
        mobility_state=mobility_context.mstate,
        cal_config=cal_config,
        sim_cfg_submitted=sim_cfg_submitted,
    )
    return Success(soc)


@dataclass
class ConfigContainerNonSim:
    """Container for non-simconfigurations."""

    db_cfg: SimConfigDb
    cal_cfg: Optional[SimConfigCalibration] = None
    sim_cfg_submitted: Optional[SimConfigContainer] = None


def validate_sim_obj_container(soc: SimulationObjectsContainer) -> int:
    """Validate SimulationObjectsContainer.

    Args:
        soc: SimulationObjectsContainer containing simulation configuration

    Returns:
        int: 0 on success, negative error code on failure
    """
    if not soc.start_sim_result or not soc.mobility_state or not soc.simulation_state:
        logging.error("Invalid SimulationObjectsContainer from parsing YAML config.")
        return -1
    return 0


def build_sim_objects_container(  # pylint: disable=too-many-return-statements
    prim_container: SimPrimContainer,
    config_container: ConfigContainerNonSim,
) -> Result[SimulationObjectsContainer]:
    """Build SimulationObjectsContainer from prim container and db configuration.

    Args:
        prim_container: The prim container to build context from.
        config_container: Container for non-sim configurations.

    Returns:
        Result[SimulationObjectsContainer]: Success with SimulationObjectsContainer or Failure.
    """
    db_cfg = config_container.db_cfg
    cal_cfg = config_container.cal_cfg

    match build_configs_context(prim_container):
        case Success(value=configs_context):
            pass
        case Failure(code=_):
            logging.error("Failed to build configs context")
            return Failure(-1)

    match build_db_context(db_cfg):
        case Success(value=db_context):
            pass
        case Failure(code=_):
            logging.error("Failed to build db context")
            return Failure(-1)

    match build_geometry_context(prim_container, cal_cfg):
        case Success(value=geometry_context):
            pass
        case Failure(code=_):
            logging.error("Failed to build geometry context")
            return Failure(-1)

    match build_mobility_context(
        prim_container, configs_context, geometry_context, db_context, cal_cfg
    ):
        case Success(value=mobility_context):
            pass
        case Failure(code=_):
            logging.error("Failed to build mobility context")
            return Failure(-1)

    match _assemble_sim_obj_container(
        configs_context,
        mobility_context,
        geometry_context,
        db_context,
        cal_cfg,
        config_container.sim_cfg_submitted,
    ):
        case Success(value=sim_obj_container):
            return Success(sim_obj_container)
        case Failure(code=_):
            logging.error("Failed to assemble simulation objects container")
            return Failure(-1)

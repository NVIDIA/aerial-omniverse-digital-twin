# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mobility handler functions.  Combines stage read functions with mobility state functions."""

import logging
import time
from typing import List, Optional, Tuple
from pxr import Usd

from mobility_model.adapters.aodt import MobilityManager, MobilityParams
from aodt.connector.omni_messages import StageUser
from aodt.connector.sim_state import SimState, SimTrigger, SimulationState
from aodt.database import (  # type: ignore[attr-defined]
    DBSettings,
    clear_table,
    create_database_and_tables,
    insert_scatterers,
    insert_ues,
)
from aodt.mobility import (  # type: ignore[attr-defined]
    MobilityConfig,
    MobilityState,
    ScattererVec,
    UserEquipment,
    UserVec,
    WaypointConfig,
    WaypointParamsVec,
)
from aodt.sim.time_sample import add_time_info_to_db, calculate_time_steps_and_params
from aodt.stage.scenario_reader import read_mobility_params
from aodt.stage.ue_reader import (
    collect_user_equipment,
    read_manual_users,
    read_spawn_zone_bounding_area,
)
from aodt.utils import Float3Vec  # type: ignore[attr-defined]
from aodt.utils.cuda_checks import check_nvml_health


def stage_users_to_manual_users(
    state: MobilityState, stage_users: List[StageUser]
) -> Tuple[UserVec, int]:
    """Convert stage users to manual users.

    Args:
        state: Mobility state to update
        stage_users: List of users read from the stage

    Returns:
        Tuple containing:
        - Vector of users
        - Error code (0 on success, negative on error)
    """
    prior_users = UserVec([])

    for user in stage_users:
        wp_cfg = (
            WaypointConfig.USER_DEFINED
            if user.waypoints.is_user_defined
            else WaypointConfig.NONE
        )

        ret: int = state.add_manual_user(
            waypoints=Float3Vec(user.waypoints.points),
            id=user.user_id,
            wp_cfg=wp_cfg,
            waypoint_params=WaypointParamsVec(user.waypoints.waypoint_params),
            prior_users=prior_users,
        )

        if ret != 0:
            logging.error(
                f"add_manual_user id={user.user_id} returned an error ({ret})"
            )
            return UserVec([]), -1

    return prior_users, 0


# pylint: disable=too-many-return-statements, too-many-branches
def run_and_validate_mobility(  # noqa: C901
    total_user_count: int,
    stage_users: List[StageUser],
    mobility_params: MobilityParams,
    mstate: MobilityState,
) -> int:
    """Generate UE mobility.

    The helper returns 0 on success or a negative error code on failure.
    """
    try:
        # Set up mobility configuration
        if mobility_params.mcfg is None:
            logging.error("Mobility config is None.")
            return -1

        mobility_params.mcfg.users = total_user_count
        mstate.set_mm_config(mobility_params.mcfg)

        # Convert stage users to manual users
        manual_users, ret = stage_users_to_manual_users(mstate, stage_users)
        if ret != 0:
            return ret

        # Initialize mobility manager and generate mobility
        mobility_params.manual_outdoor_2d_users = manual_users
        mobility_manager = MobilityManager(mobility_params, mstate)
        ret = mobility_manager.generate_mobility()
        if ret != 0:
            logging.error(f"Mobility manager failed with error code {ret}")
            return ret

        if not mstate.mobility_users and not mstate.mobility_scatterers:
            logging.error("No mobility was generated.")
            return -1

    except Exception:  # pylint: disable=broad-except
        logging.exception("run_and_validate_mobility failed")
        return -1

    return 0


def _validate_user_samples(users: UserVec) -> bool:
    """Validate user samples."""
    if len(users) <= 0:
        logging.error("No users found after mobility model.")
        return False

    ref_batch_indices = set(users[0].batch_indices())
    if any(set(u.batch_indices()) != ref_batch_indices for u in users):
        logging.error(
            "All UEs must have identical batch indices. "
            f"Expected: {ref_batch_indices}"
        )
        return False

    n_batches = len(ref_batch_indices)
    for b_idx in range(n_batches):
        num_samples = {len(u.batch_samples[b_idx]) for u in users}
        if len(num_samples) > 1:
            logging.error(
                f"UEs must have the same number of samples in batch {b_idx}"
                f"Detected different number of samples: {num_samples}"
            )
            return False
    num_samples_flattened: set[int] = {len(u.flattened_samples) for u in users}
    if len(num_samples_flattened) > 1:
        logging.error(
            "UEs must have the same number of flattened samples"
            f"Detected different number of flattened samples: {num_samples_flattened}"
        )
        return False

    return True


def validate_and_write_mobility_data_to_db(
    users: UserVec,
    scatterers: ScattererVec,
    mcfg: MobilityConfig,
    db_settings: DBSettings,
) -> int:
    """Validate and write mobility data to database.

    Args:
        users: List of users
        scatterers: List of scatterers
        mcfg: Mobility configuration
        db_settings: Database connection settings

    Returns:
        int: 0 on success, negative value on error
    """
    if len(users) > 0:
        if not _validate_user_samples(users):
            return -1
        ret = insert_ues(db_settings, users, mcfg.scale)
        if ret != 0:
            return ret  # type: ignore

    if len(scatterers) > 0:
        ret = insert_scatterers(db_settings, scatterers, mcfg.scale)
        if ret != 0:
            return ret  # type: ignore

    return 0


def clear_mobility_tables_and_data(
    db_settings: DBSettings, mstate: MobilityState
) -> int:
    """Clear mobility tables and data from database.

    Args:
        db_settings: Database connection settings
        mstate: Mobility state containing UE configuration

    Returns:
        int: 0 on success, negative value on error
    """
    ret = clear_table(db_settings, "ues")
    if ret != 0:
        return ret  # type: ignore

    mstate.set_mobility_scatterers(ScattererVec([]))
    ret = clear_table(db_settings, "scatterers")
    if ret != 0:
        return ret  # type: ignore

    return 0


# pylint: disable-next=too-many-return-statements, too-many-branches
def handler_mobility_sim(  # noqa: C901
    sim_state: SimulationState,
    mstate: MobilityState,
    mobility_params: MobilityParams,
    stage_users: List[StageUser],
    total_user_count: int,
    db_settings: DBSettings,
) -> int:
    """Handle mobility generation and database population for simulation.

    Args:
        sim_state: Current simulation state object
        mstate: Mobility state containing UE configuration
        mobility_params: Mobility parameters for mobility engines
        stage_users: List of users read from the stage
        total_user_count: Total number of users (manual + procedural)
        db_settings: Database connection settings

    Returns:
        int: 0 on success, negative value on error
    """
    # Check if GPU device is still available. An unknown cause can lead to loss
    # of GPU device access intermittently, particularly when the container is
    # idle for a long time.
    gpu_ret = check_nvml_health("generate mobility")
    if gpu_ret != 0:
        return -1

    start_handler = time.time()
    internal_state = sim_state.get_state()

    if internal_state not in (SimState.INIT, SimState.MOBILITY_AVAILABLE):
        logging.error(
            "Unable to generate mobility. You may need to stop any active simulations first."
        )
        return -1

    try:
        ret: int = create_database_and_tables(db_settings)
        if ret != 0:
            return ret

        ret = clear_mobility_tables_and_data(db_settings, mstate)
        if ret != 0:
            return ret

        ret = run_and_validate_mobility(
            total_user_count, stage_users, mobility_params, mstate
        )
        if ret != 0:
            return ret

        users: UserVec = mstate.mobility_users
        scatterers: ScattererVec = mstate.mobility_scatterers

        user_equipments, ret = collect_user_equipment(
            db_settings, mobility_params.mcfg, stage_users, users
        )
        if ret != 0:
            return ret

        # update user equipment for manual users and set default values for procedural users
        if update_user_equipment(mstate, user_equipments) != 0:
            logging.error("Failed to update user equipment.")
            return -3

        ret = validate_and_write_mobility_data_to_db(
            users, scatterers, mobility_params.mcfg, db_settings
        )
        if ret != 0:
            return ret

        ret = clear_table(db_settings, "time_info")
        if ret != 0:
            return ret

        _, tp = calculate_time_steps_and_params(users, scatterers, mobility_params.mcfg)

        ret = add_time_info_to_db(db_settings=db_settings, time_params=tp)
        if ret != 0:
            return ret

        sim_state.consume(SimTrigger.SIM_MOBILITY)

        logging.debug(
            f"handler_mobility_sim took {(time.time() - start_handler):.3f} seconds"
        )

        return 0

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error in handler_mobility_sim: {str(e)}")
        return -1


def handler_mobility_stage(
    stage: Usd.Stage,
) -> Tuple[
    Optional[MobilityParams],
    List[StageUser],
    int,
    int,
]:
    """Read spawn zone and user information from USD stage.

    Args:
        stage: USD stage containing scene information

    Returns:
        Tuple containing:
            - Optional[MobilityParams]: Mobility parameters for mobility engines, None if not found
            - List[StageUser]: List of users read from stage
            - int: Total number of users
            - int: 0 on success, negative on error
    """
    try:
        start_handler = time.time()
        mobility_params = read_mobility_params(stage)
        mobility_params.bbi = read_spawn_zone_bounding_area(stage)
        ret, users, num_users = read_manual_users(stage)
        if ret != 0:
            return None, [], 0, -1

        logging.debug(
            f"handler_mobility_stage took {(time.time() - start_handler):.3f} seconds"
        )
        return mobility_params, users, num_users, 0
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error in handler_mobility_stage: {str(e)}")
        return None, [], 0, -2


def update_user_equipment(
    mstate: MobilityState, user_equipments: List[UserEquipment]
) -> int:
    """Update the equipment parameters for all users in the mobility state.

    Args:
        mstate: MobilityState object containing the users to be updated
        user_equipments: List of UserEquipment objects containing the parameters
            to deploy. Must have same length as number of users in mstate.

    Returns:
        0 if all equipment was successfully deployed
        -1 if there is a mismatch between number of users and equipment entries
        Non-zero error code from deploy_user_equipment if deployment fails
    """
    mstate_user_count = len(mstate.mobility_users)
    user_equipment_count = len(user_equipments)
    if mstate_user_count != user_equipment_count:
        logging.error(
            f"Mismatch in number of mobility state users ({mstate_user_count}) and "
            f"user equipments ({user_equipment_count})"
        )
        return -1

    for k, equipment in enumerate(user_equipments):
        ret: int = mstate.deploy_user_equipment(k, equipment)
        if ret != 0:
            logging.error(f"deploy user equipment for user {k} returned {ret}")
            return ret

    return 0

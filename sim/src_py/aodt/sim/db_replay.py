# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Database replay functionality."""

import logging
import time
from aodt.sim.sim_config_handler import sim_config_handler
from aodt.connector.omni_messages import (
    format_timestamp,
    WriteDbAndAssetsRequest,
    OpenSceneRequest,
    MobilityRequest,
    StateHandlers,
    DbUpdateRequest,
    StartSimRequest,
)
from aodt.stage.db_reader import read_db_info_table
from aodt.database import DBSettings  # type: ignore[attr-defined]


def _add_ue_scatterer_prim_to_stage(handlers: StateHandlers) -> int:
    """Add UE and scatterer prims to the stage."""
    reply = handlers.on_create_ue_prim_request()  # type: ignore[misc]
    if not reply or not reply.create_ue_prim_success:
        logging.error("Error handling CreateUePrimsRequest in database replay.")
        return -1

    reply = handlers.on_create_scatterer_prim_request()  # type: ignore[misc]
    if not reply or not reply.create_scatterer_prim_success:
        logging.error("Error handling CreateScattererPrimsRequest in database replay.")
        return -1
    return 0


# pylint: disable-next=too-many-return-statements
def replay_sim_from_db(  # noqa: C901
    handlers: StateHandlers,
    db: DBSettings,
    live_session_to_create: str,
    restore_session_db_name: str,
    sim_config_path: str,
    dt_server: bool = False,
) -> int:
    """Replay simulation from the database without using a state machine."""
    logging.debug(
        f"Restoring from source database: {restore_session_db_name} "
        f"to destination database: {db.name} "
        f"using live session: {live_session_to_create}."
    )

    restore_db_settings = DBSettings(
        address=db.address, name=restore_session_db_name, port=db.port
    )

    if sim_config_path:
        if (
            sim_config_handler(
                sim_config_path=sim_config_path, db_src=restore_db_settings, db_dst=db
            )
            != 0
        ):
            logging.error(
                f"Failed to handle sim config in {db.address}:{db.name}:{db.port}"
            )
            return -1
        # update the restore_session_db_name to the destination database name,
        # since after sim_config_handler, the destination db is ready to replay.
        # In the sequel, it is equivalent to replay from destination db to itself.
        restore_session_db_name = db.name
        restore_db_settings = DBSettings(
            address=db.address, name=restore_session_db_name, port=db.port
        )

    db_info, ret = read_db_info_table(restore_db_settings)
    if ret != 0:
        logging.error(f"Failed to read database info from {restore_db_settings.name}")
        return -1

    timestamp = format_timestamp(time.time())

    reply = handlers.on_write_db_and_assets_request(  # type: ignore[misc]
        WriteDbAndAssetsRequest(
            db_host=db.address,
            db_port=db.port,
            db_name=db.name,
            db_author=db_info.db_author,
            db_notes=db_info.db_notes,
            db_timestamp=db_info.db_timestamp,
            du_asset_path=db_info.du_asset_path,
            ru_asset_path=db_info.ru_asset_path,
            ue_asset_path=db_info.ue_asset_path,
            vehicle_asset_path=db_info.vehicle_asset_path,
            material_asset_path=db_info.material_asset_path,
            vegetation_asset_path=db_info.vegetation_asset_path,
            vegetation_material_asset_path=db_info.vegetation_material_asset_path,
            restore_session_from_db=True,
            restore_session_db_name=restore_session_db_name,
        )
    )
    if not reply.update_assets_success or not reply.update_db_success:
        logging.error("Error handling WriteDbAndAssetsRequest in database replay.")
        return -1

    reply = handlers.on_db_update_request(  # type: ignore[misc]
        DbUpdateRequest(
            scene_url=db_info.scene_url,
            scene_timestamp=timestamp,
            db_host=db.address,
            db_port=db.port,
            db_name=db.name,
            db_author=db_info.db_author,
            db_notes=db_info.db_notes,
            db_timestamp=timestamp,
            opt_in_tables=list(db_info.opt_in_tables),
            opt_in_tables_options=dict(db_info.opt_in_tables_options),
            restore_session_from_db=True,
            restore_session_db_name=restore_session_db_name,
        )
    )
    if not reply.update_success:
        logging.error("Error handling DbUpdateRequest in database replay.")
        return -2

    result = handlers.on_open_scene_request_stage(  # type: ignore[misc]
        OpenSceneRequest(
            scene_url=db_info.scene_url,
            live_session_name=live_session_to_create,
            restore_session_from_db=True,
            restore_session_db_name=restore_session_db_name,
        )
    )
    if result is None:
        logging.error("Error handling OpenSceneResult in database replay.")
        return -3
    reply = handlers.on_open_scene_request_sim(result)  # type: ignore[misc]
    if not reply.open_success:
        logging.error("Error handling OpenSceneReply in database replay.")
        return -3

    result = handlers.on_mobility_request_stage(MobilityRequest())  # type: ignore[misc]
    if result is None:
        logging.error("Error handling MobilityRequest in database replay.")
        return -4

    reply = handlers.on_mobility_request_sim(result)  # type: ignore[misc]
    if not reply.mobility_success:
        logging.error("Error handling MobilityResult in database replay.")
        return -4

    if _add_ue_scatterer_prim_to_stage(handlers) != 0:
        logging.error("Error adding UE and scatterer prims to the stage in replay.")
        return -4

    result = handlers.on_start_sim_request_stage(StartSimRequest())  # type: ignore[misc]
    if result is None:
        logging.error("Error handling StartSimRequest in database replay.")
        return -5

    reply = handlers.on_start_sim_request_sim(result, dt_server)  # type: ignore[misc]
    if not reply.start_success:
        logging.error("Error handling StartSimResult in database replay.")
        return -6
    return 0

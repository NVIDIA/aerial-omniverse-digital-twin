# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simulation handlers."""

import random
import time
import logging
import multiprocessing as mp
import os
from dataclasses import dataclass, asdict, field
from typing import Union, cast, List, Optional, Dict
from pxr import Usd, Sdf, Vt
import numpy as np
from aodt.connector.sim_state import SimulationManager, SimTrigger
from aodt.connector.omni_messages import (
    AttachWorkerRequest,
    AttachWorkerReply,
    AttachWorkerDecision,
    AntennaPattern,
    ReadyForSimConfig,
    DetachWorkerRequest,
    DetachWorkerReply,
    WriteDbAndAssetsRequest,
    WriteDbAndAssetsReply,
    OpenSceneRequest,
    OpenSceneResult,
    OpenSceneReply,
    MobilityRequest,
    MobilityResult,
    MobilityReply,
    DbUpdateRequest,
    DbUpdateReply,
    StartSimRequest,
    StartSimReply,
    StartSimResult,
    PauseSimRequest,
    PauseSimReply,
    StopSimRequest,
    StopSimReply,
    AntennaPanelsRequest,
    AntennaPanelsReply,
    CalculateActiveElementPatternsRequest,
    CalculateActiveElementPatternsReply,
    CalculateActiveElementPatternsResult,
    CreateScattererPrimsReply,
    CreateUePrimsReply,
    Heartbeat,
    HeartbeatReply,
)
from aodt.sim.antenna_converter import (
    to_asim_pattern,
    to_emsolver_panel,
    to_emsolver_antenna_info,
)
from aodt.stage.scenario_reader import read_is_mobility_seeded
from aodt.stage.world_reader import read_mobility_triangles_and_vertices
from aodt.stage.db_reader import (
    restore_stage_from_db,
    copy_db_content,
    setup_database,
    save_stage_to_db,
    get_asset_info,
)
from aodt.sim.mobility_handler import (
    handler_mobility_stage,
    handler_mobility_sim,
    update_user_equipment,
)
from aodt.sim.sim_handler import handler_play_stage, handler_play_sim
from aodt.mobility import MobilityState  # type: ignore[attr-defined]
from aodt.utils import (  # type: ignore[attr-defined]
    Float3Vec,
    Int3Vec,
    StringVec,
    dict_to_string_pair_vec,
)
from aodt.database import (  # type: ignore[attr-defined]
    DBInfo,
    read_db_info,
    DBSettings,
)
from aodt.stage.ue_reader import deploy_ues_to_stage
from aodt.stage.scatterer_reader import deploy_scatterers_to_stage


ValueType = Union[str, int, bool, List[str], Dict[str, str]]


def db_fields_are_invalid(db_host: str, db_name: str, db_port: int) -> bool:
    """Return if any of the database settings are invalid."""
    invalid_db_fields = not db_name or not db_host or not db_port or db_port == 0
    return invalid_db_fields


def default_opt_in_tables() -> List[str]:
    """Return the default opt in tables for the database.

    The channel frequency response table is not written unless it is asked
    for: building and storing it costs far more than the tables below and
    most runs never read it. Add "cfrs" to the opt-in tables to turn it on.
    """
    tables = ["cirs", "raypaths"]
    return tables.copy()


def default_opt_in_tables_options() -> Dict[str, str]:
    """Return the fallback opt-in table options for a request without any.

    "first" writes element pair (0, 0) of every path to the raypaths table.
    This is the fallback of the simulation process only: the client SimConfig
    writes the option itself, "full" (every element pair) unless changed, so
    a configuration produced by it never reaches this fallback.
    """
    return {"raypaths": "first"}


@dataclass
class SharedState:
    """Container for shared state values across processes.

    Attributes:
        db_name: Name of the database
        db_port: Port number for database connection
        db_host: Host address of the database
        opt_in_tables: List of table names to include in operations
        opened_at_least_one_scene: Flag indicating if any scene has been opened
    """

    db_name: str = ""
    db_port: int = 0
    db_host: str = ""
    opt_in_tables: List[str] = field(default_factory=list)
    opt_in_tables_options: Dict[str, str] = field(default_factory=dict)
    # used to determine if the main simulation state needs to be created or not
    opened_at_least_one_scene: bool = False

    def db_fields_are_invalid(self) -> bool:
        """Return if any of the database settings are invalid."""
        return db_fields_are_invalid(self.db_host, self.db_name, self.db_port)

    def db_settings(self) -> tuple[str, str, int]:
        """Return database host, name, port settings."""
        return self.db_host, self.db_name, self.db_port


class StateManager:
    """Manages shared state across multiple processes using multiprocessing."""

    def __init__(self) -> None:
        """Initialize state manager with multiprocessing manager and default state."""
        self.manager = mp.Manager()
        self._state = self.manager.dict(asdict(SharedState()))

    @property
    def state(self) -> SharedState:
        """Get current state as SharedState object."""
        return SharedState(**dict(self._state))

    def set_field(self, key: str, value: ValueType) -> None:
        """Set value for specified state field."""
        self._state[key] = value

    def get_field(self, key: str) -> ValueType:
        """Get value of specified state field."""
        return cast(ValueType, self._state[key])

    def db_fields_are_invalid(self) -> bool:
        """Return if any of the database settings are invalid."""
        return self.state.db_fields_are_invalid()

    def db_settings(self) -> tuple[str, str, int]:
        """Return database host, name, port settings."""
        return self.state.db_settings()


class MobilityStateContainer:  # pylint: disable=too-few-public-methods
    """Manages mobility state."""

    def __init__(self) -> None:
        """Initialize mobility state with default state."""
        self.mstate = MobilityState(Float3Vec(), Int3Vec(), Int3Vec())


class StageContainer:  # pylint: disable=too-few-public-methods
    """Manages stage."""

    def __init__(self) -> None:
        """Initialize stage with default state."""
        self.mstage: Optional[Usd.Stage] = None


sm = StateManager()
ssm = SimulationManager()
msc = MobilityStateContainer()
sc = StageContainer()


def handle_attach_worker_request(_wrq: AttachWorkerRequest) -> AttachWorkerReply:
    """Handle the attach worker request message."""
    logging.debug(f"(process {os.getpid()}) got worker request")
    return AttachWorkerReply(versions_compatible=True)


def handle_attach_worker_decision(_wd: AttachWorkerDecision) -> ReadyForSimConfig:
    """Handle the attach worker decision message."""
    logging.debug(f"(process {os.getpid()}) got worker decision")
    return ReadyForSimConfig(ready=True)


def handle_detach_worker_request(_dwq: DetachWorkerRequest) -> DetachWorkerReply:
    """Handle the detach worker request message."""
    logging.debug(f"(process {os.getpid()}) got detach worker request")
    return DetachWorkerReply(detach_success=True)


def handle_heartbeat(hb: Heartbeat) -> HeartbeatReply:
    """Handle the heartbeat request message."""
    logging.debug(f"(process {os.getpid()}) got heartbeat")
    return HeartbeatReply(count=hb.count)


def handle_heartbeat_reply(_hr: HeartbeatReply) -> None:
    """Handle the heartbeat reply message."""
    logging.debug(f"(process {os.getpid()}) got heartbeat reply")


def handle_write_db_and_assets_request(
    wdar: WriteDbAndAssetsRequest,
) -> WriteDbAndAssetsReply:
    """Handle the write DB and assets request message."""
    logging.debug(f"(process {os.getpid()}) got write db and assets request")
    sm.set_field("db_name", wdar.db_name)
    sm.set_field("db_port", wdar.db_port)
    sm.set_field("db_host", wdar.db_host)

    invalid_db_fields = (
        not wdar.db_name or not wdar.db_host or not wdar.db_port or wdar.db_port == 0
    )
    invalid_assets = (
        not wdar.ru_asset_path
        or not wdar.du_asset_path
        or not wdar.ue_asset_path
        or not wdar.material_asset_path
        or not wdar.vehicle_asset_path
    )

    if invalid_db_fields:
        logging.warning(
            f"Some database settings were empty (db_host: {wdar.db_host}, "
            f"db_port: {wdar.db_port}, db_name: {wdar.db_name})"
        )

    if invalid_assets:
        logging.warning(
            "Some asset settings were empty\n"
            f"\tru_asset_path: {wdar.ru_asset_path}\n"
            f"\tdu_asset_path: {wdar.du_asset_path}\n"
            f"\tue_asset_path: {wdar.ue_asset_path}\n"
            f"\tmaterial_asset_path: {wdar.material_asset_path}\n"
            f"\tvehicle_asset_path: {wdar.vehicle_asset_path}"
        )

    if invalid_assets or invalid_db_fields:
        return WriteDbAndAssetsReply(
            update_db_success=False, update_assets_success=False
        )

    db_info_insert = DBInfo(
        scene_url="",
        scene_timestamp=wdar.db_timestamp,
        db_author=wdar.db_author,
        db_notes=wdar.db_notes,
        db_timestamp=wdar.db_timestamp,
        db_schemas_version="1.3.0",
        db_content="",
        du_asset_path=wdar.du_asset_path,
        ru_asset_path=wdar.ru_asset_path,
        ue_asset_path=wdar.ue_asset_path,
        material_asset_path=wdar.material_asset_path,
        vehicle_asset_path=wdar.vehicle_asset_path,
        vegetation_asset_path=StringVec(wdar.vegetation_asset_path),
        vegetation_material_asset_path=wdar.vegetation_material_asset_path,
        opt_in_tables=StringVec(),
    )

    if (
        setup_database(
            db_settings=DBSettings(wdar.db_host, wdar.db_name, wdar.db_port),
            db_info=db_info_insert,
            restore_session_from_db=wdar.restore_session_from_db,
            restore_session_db_name=wdar.restore_session_db_name,
        )
        != 0
    ):
        return WriteDbAndAssetsReply(
            update_db_success=False, update_assets_success=False
        )

    return WriteDbAndAssetsReply(update_db_success=True, update_assets_success=True)


def handle_open_scene_request_stage(  # pylint: disable=too-many-return-statements  # noqa: C901
    osr: OpenSceneRequest,
) -> OpenSceneResult:
    """Handle the open scene request message."""
    logging.debug(f"(process {os.getpid()}) got open scene request stage")
    logging.debug(f"Opening scene: {osr.scene_url}")
    try:
        sc.mstage = Usd.Stage.Open(osr.scene_url)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to open stage {osr.scene_url}: {e}")
        return OpenSceneResult(open_success=False)
    if sc.mstage is None:
        logging.error(f"Failed to open stage: {osr.scene_url}")
        return OpenSceneResult(open_success=False)

    logging.debug(f"Finished opening scene: {osr.scene_url}")

    logging.debug("reading mobility triangles and vertices")
    start = time.time()
    outdoor_triangles, indoor_triangles, vertices, ret = (
        read_mobility_triangles_and_vertices(sc.mstage)
    )
    if outdoor_triangles is None or vertices is None or ret != 0:
        # outdoor triangles must be there, but it is valid if indoor triangles is not
        logging.error(f"read_mobility_triangles_and_vertices returned {ret}")
        return OpenSceneResult(open_success=False)
    seconds = time.time() - start
    logging.debug(
        f"Finished reading stage triangles and vertices in {seconds:0.3f} seconds"
    )

    if osr.restore_session_from_db:
        db_host, db_name, db_port = sm.db_settings()
        if sm.db_fields_are_invalid() or osr.restore_session_db_name == "":
            logging.error(
                f"Cannot replay sim from database with invalid settings "
                f"(db_host: {db_host}, db_port: {db_port}, db_name: {db_name}, "
                f" restore_db_name: {osr.restore_session_db_name})"
            )
            return OpenSceneResult(open_success=False)

        source_db = DBSettings(
            address=db_host, name=osr.restore_session_db_name, port=db_port
        )
        ret = restore_stage_from_db(sc.mstage, source_db)
        if ret != 0:
            logging.error(f"restore_stage_from_db returned {ret}")
            return OpenSceneResult(open_success=False)

        dbi = read_db_info(source_db)
        if dbi is None or len(dbi) == 0:
            logging.error(f"Failed to read database info from {source_db.name}")
            return OpenSceneResult(open_success=False)

        sm.set_field("opt_in_tables", dbi[0].opt_in_tables)
        sm.set_field("opt_in_tables_options", dict(dbi[0].opt_in_tables_options))

        if db_name != osr.restore_session_db_name:
            dest_db = DBSettings(address=db_host, name=db_name, port=db_port)
            ret = copy_db_content(source_db, dest_db)
            if ret != 0:
                logging.error(
                    f"Failed to copy db_content from {source_db.name} to {dest_db.name}"
                )
                return OpenSceneResult(open_success=False)

        seeded_mobility = read_is_mobility_seeded(sc.mstage)
        if not seeded_mobility:
            logging.warning(
                "Replaying sim from database without seeded mobility: "
                "results may be different due to randomized UE mobility."
            )

    sm.set_field("opened_at_least_one_scene", True)
    return OpenSceneResult(
        mobility_indoor_triangles=indoor_triangles,
        mobility_outdoor_triangles=outdoor_triangles,
        mobility_vertices=vertices,
        open_success=True,
    )


def handle_open_scene_request_sim(osr: OpenSceneResult) -> OpenSceneReply:
    """Handle the open scene request message."""
    logging.debug(f"(process {os.getpid()}) got open scene request sim")
    if not osr.open_success:
        return OpenSceneReply(open_success=False)

    logging.debug("setting up mobility state")
    start = time.time()
    msc.mstate = MobilityState(
        ext_vertices=osr.mobility_vertices,
        ext_triangles_outdoor=osr.mobility_outdoor_triangles,
        ext_triangles_indoor=osr.mobility_indoor_triangles,
    )
    seconds = time.time() - start
    logging.debug(f"finished setting up mobility state in {seconds:0.3f} seconds")

    return OpenSceneReply(open_success=osr.open_success)


def handle_db_update_request(dur: DbUpdateRequest) -> DbUpdateReply:
    """Handle the DB update request message."""
    logging.debug(f"(process {os.getpid()}) got db update request")

    sm.set_field("db_name", dur.db_name)
    sm.set_field("db_port", dur.db_port)
    sm.set_field("db_host", dur.db_host)
    # What the run will actually write, defaults included.  The state machine
    # drives the run and the db_info row is read back on restore and replay,
    # so both are given this one value: a row saying nothing was asked for,
    # while the run wrote the defaults, makes the restored session write no
    # result table at all.
    opt_in_tables = dur.opt_in_tables or default_opt_in_tables()
    opt_in_tables_options = dur.opt_in_tables_options or default_opt_in_tables_options()
    sm.set_field("opt_in_tables", opt_in_tables)
    sm.set_field("opt_in_tables_options", opt_in_tables_options)

    invalid_db_fields = (
        not dur.db_name or not dur.db_host or not dur.db_port or dur.db_port == 0
    )
    if invalid_db_fields:
        logging.warning(
            f"Some database settings were empty (db_host: {dur.db_host}, "
            f"db_port: {dur.db_port}, db_name: {dur.db_name})"
        )
        return DbUpdateReply(update_success=False)

    if not dur.opt_in_tables:
        logging.warning(
            "No tables specified in opt_in_tables. Defaulting to: "
            f"{opt_in_tables} "
            "(cfrs is off by default; list it in opt_in_tables to enable it)"
        )

    if not dur.opt_in_tables_options:
        logging.info(
            "No opt-in tables options in the request; the fallback applies: "
            f"{opt_in_tables_options} (the raypaths table gets element pair "
            "(0, 0) of every path; a configuration that asks for raypaths=full "
            "gets every element pair)"
        )

    asset_info = get_asset_info(
        DBSettings(address=dur.db_host, name=dur.db_name, port=dur.db_port)
    )

    db_info_insert = DBInfo(
        scene_url=dur.scene_url,
        scene_timestamp=dur.db_timestamp,
        db_author=dur.db_author,
        db_notes=dur.db_notes,
        db_timestamp=dur.db_timestamp,
        db_schemas_version="1.3.0",
        db_content="",
        du_asset_path=asset_info.du_asset_path,
        ru_asset_path=asset_info.ru_asset_path,
        ue_asset_path=asset_info.ue_asset_path,
        vehicle_asset_path=asset_info.vehicle_asset_path,
        material_asset_path=asset_info.material_asset_path,
        vegetation_asset_path=StringVec(asset_info.vegetation_asset_path),
        vegetation_material_asset_path=asset_info.vegetation_material_asset_path,
        opt_in_tables=StringVec(opt_in_tables),
        opt_in_tables_options=dict_to_string_pair_vec(opt_in_tables_options),
    )

    if (
        setup_database(
            db_settings=DBSettings(
                address=dur.db_host, name=dur.db_name, port=dur.db_port
            ),
            db_info=db_info_insert,
            restore_session_from_db=dur.restore_session_from_db,
            restore_session_db_name=dur.restore_session_db_name,
        )
        != 0
    ):
        return DbUpdateReply(update_success=False)

    return DbUpdateReply(update_success=True)


def handle_pause_sim_request(_psr: PauseSimRequest) -> PauseSimReply:
    """Handle the pause simulation request message."""
    logging.debug(f"(process {os.getpid()}) got pause sim request")
    did_transition = ssm.state.consume(SimTrigger.SIM_PAUSE)
    return PauseSimReply(pause_success=did_transition)


def handle_stop_sim_request(_ssr: StopSimRequest) -> StopSimReply:
    """Handle the stop simulation request message."""
    logging.debug(f"(process {os.getpid()}) got stop sim request")
    did_transition = ssm.state.consume(SimTrigger.SIM_STOP)
    return StopSimReply(stop_success=did_transition)


def handle_mobility_request_stage(_mrq: MobilityRequest) -> MobilityResult:
    """Handle the mobility request stage message."""
    logging.debug(f"(process {os.getpid()}) got mobility request stage")
    if sc.mstage is None or not sm.get_field("opened_at_least_one_scene"):
        logging.error("Got mobility request before any scene was opened")
        return MobilityResult(mobility_success=False)

    mobility_params, stage_users, total_users, ret = handler_mobility_stage(sc.mstage)
    if mobility_params is None or ret != 0:
        logging.error(f"handler_mobility_stage returned {ret}")
        return MobilityResult(mobility_success=False)

    ss = sm.state
    return MobilityResult(
        mobility_params=mobility_params,
        stage_users=stage_users,
        total_user_count=total_users,
        mobility_success=True,
        db_host=ss.db_host,
        db_name=ss.db_name,
        db_port=ss.db_port,
        sim_state=ssm.state,
    )


def handle_mobility_request_sim(mr: MobilityResult) -> MobilityReply:
    """Handle the mobility request sim message."""
    logging.debug(f"(process {os.getpid()}) got mobility request sim")
    if not mr.mobility_success or mr.mobility_params is None or mr.sim_state is None:
        return MobilityReply(mobility_success=False)

    if db_fields_are_invalid(mr.db_host, mr.db_name, mr.db_port):
        logging.error(
            f"Some database settings were invalid (db_host: {mr.db_host}, "
            f"db_port: {mr.db_port}, db_name: {mr.db_name})"
        )
        return MobilityReply(mobility_success=False)

    db_settings = DBSettings(address=mr.db_host, name=mr.db_name, port=mr.db_port)
    ret = handler_mobility_sim(
        sim_state=mr.sim_state,
        mstate=msc.mstate,
        mobility_params=mr.mobility_params,
        stage_users=mr.stage_users,
        total_user_count=mr.total_user_count,
        db_settings=db_settings,
    )
    if ret != 0:
        logging.error(f"handler_mobility_sim returned {ret}")
        return MobilityReply(mobility_success=False)

    return MobilityReply(mobility_success=True)


def handle_start_sim_request_stage(_ssr: StartSimRequest) -> StartSimResult:
    """Handle the start sim request stage message."""
    logging.debug(f"(process {os.getpid()}) got start sim request stage")

    if sc.mstage is None or not sm.get_field("opened_at_least_one_scene"):
        logging.error("Got start sim request before any scene was opened")
        return StartSimResult(start_success=False)

    db_host, db_name, db_port = sm.db_settings()
    if sm.db_fields_are_invalid():
        logging.error(
            f"Some database settings were invalid (db_host: {db_host}, "
            f"db_port: {db_port}, db_name: {db_name})"
        )
        return StartSimResult(start_success=False)

    settings = DBSettings(address=db_host, name=db_name, port=db_port)

    ret = save_stage_to_db(settings, sc.mstage)
    if ret != 0:
        logging.error(f"save_stage_to_db returned {ret}")
        return StartSimResult(start_success=False)

    ss_result, ret = handler_play_stage(sc.mstage, ssm.state, settings)
    if ss_result is None or ret != 0:
        logging.error(f"handler_play_stage returned {ret}")
        return StartSimResult(start_success=False)
    s = sm.state
    ss_result.db_host = s.db_host
    ss_result.sim_id = s.db_name
    ss_result.db_port = s.db_port
    ss_result.opt_in_db_tables = s.opt_in_tables
    ss_result.opt_in_tables_options = s.opt_in_tables_options
    ss_result.sim_state = ssm.state

    return ss_result


def handle_start_sim_request_sim(
    ssr: StartSimResult, dt_server: bool = False
) -> StartSimReply:
    """Handle the start sim request sim message."""
    logging.debug(f"(process {os.getpid()}) got start sim request sim")

    if db_fields_are_invalid(ssr.db_host, ssr.sim_id, ssr.db_port):
        logging.error(
            f"Some database settings were invalid (db_host: {ssr.db_host}, "
            f"db_port: {ssr.db_port}, sim_id: {ssr.sim_id})"
        )
        return StartSimReply(start_success=False)

    if (
        not ssr.start_success  # pylint: disable=too-many-boolean-expressions
        or len(ssr.patterns) == 0
        or len(ssr.panels) == 0
        or len(ssr.ue_infos) == 0
        or len(ssr.ru_infos) == 0
        or len(ssr.user_equipments) == 0
        or ssr.geometry_info is None
        or ssr.rt_config is None
        or ssr.mobility_config is None
        or ssr.sim_state is None
        or ssr.opt_in_tables_options is None
    ):
        logging.error("Start sim result was invalid.")
        return StartSimReply(start_success=False)

    ret = update_user_equipment(msc.mstate, ssr.user_equipments)
    if ret != 0:
        logging.error(f"update_user_equipment returned {ret}.")
        return StartSimReply(start_success=False)

    if dt_server:
        logging.error(
            "Digital Twin server mode no longer supported from replay_sim_from_db. "
            "Use the main sim.py entrypoint with --dt-server flag instead."
        )
        ret = -1
    else:
        ret = handler_play_sim(
            ssr.sim_state,
            ssr,
            msc.mstate.mobility_users,
            msc.mstate.mobility_scatterers,
        )
    if ret != 0:
        logging.error(f"handler_play_sim returned {ret}")
        return StartSimReply(start_success=False)

    return StartSimReply(start_success=True)


def handle_antenna_panels_request(apr: AntennaPanelsRequest) -> AntennaPanelsReply:
    """Handle the antenna panels request message."""
    logging.debug(f"(process {os.getpid()}) got antenna panels request")

    _, ret = to_emsolver_antenna_info(apr.panels, apr.patterns)
    success = ret == 0
    return AntennaPanelsReply(valid_antenna_data=success)


def handle_active_element_patterns_request_sim(
    req: CalculateActiveElementPatternsRequest,
) -> CalculateActiveElementPatternsResult:
    """Handle the calculate active element patterns request message."""
    logging.debug(
        f"(process {os.getpid()}) got calculate active element pattern request sim"
    )

    try:
        panel = to_emsolver_panel(req.panel)
        panel_name = panel.panel_name
        em_patterns: list[object] = []  # deprecated, waiting for asim_mc
        asim_patterns = [to_asim_pattern(pattern) for pattern in em_patterns]
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Unable to process active element patterns: {e}")
        return CalculateActiveElementPatternsResult(
            panel_name="", patterns=[], patterns_start_index=0
        )

    return CalculateActiveElementPatternsResult(
        panel_name=panel_name, patterns=asim_patterns, patterns_start_index=0
    )


def handle_create_scatterer_prim_request() -> CreateScattererPrimsReply:
    """Handle the create scatterer prims request message."""
    logging.debug(f"(process {os.getpid()}) got create scatterer prims request")
    db_host, db_name, db_port = sm.db_settings()
    if sm.db_fields_are_invalid():
        logging.error(
            f"Cannot replay sim from database with invalid settings "
            f"(db_host: {db_host}, db_port: {db_port}, db_name: {db_name}."
        )
        return CreateScattererPrimsReply(create_scatterer_prim_success=False)

    db = DBSettings(address=db_host, name=db_name, port=db_port)
    if deploy_scatterers_to_stage(msc.mstate, db, sc.mstage) != 0:
        logging.error("Failed to deploy scatterers to stage")
        return CreateScattererPrimsReply(create_scatterer_prim_success=False)

    return CreateScattererPrimsReply(create_scatterer_prim_success=True)


def handle_active_element_patterns_request_stage(
    req: CalculateActiveElementPatternsResult,
) -> CalculateActiveElementPatternsReply:
    """Handle the calculate active element patterns request message."""
    logging.debug(
        f"(process {os.getpid()}) got calculate active element pattern request stage"
    )

    update_id = _write_active_element_patterns_to_stage(req.panel_name, req.patterns)

    return CalculateActiveElementPatternsReply(
        panel_name=req.panel_name, update_id=update_id
    )


def _write_active_element_patterns_to_stage(  # pylint: disable=too-many-branches # noqa: C901
    panel_name: str,
    asim_patterns: List[AntennaPattern],
) -> int:
    """Write active element patterns to the USD stage.

    Args:
        panel_name: Name of the panel
        asim_patterns: List of antenna patterns to write

    Returns:
        The update id of the scenario prim.
    """
    if not sc.mstage:
        logging.error("Stage is not initialized")
        return -1
    stage = sc.mstage
    edit_target = stage.GetEditTarget()
    layer = edit_target.GetLayer()
    if not layer:
        logging.error(f"Failed to get layer for {stage.GetRootLayer().identifier}")
        return -1

    panel_prim = stage.GetPrimAtPath(f"/Panels/{panel_name}")
    if panel_prim is None:
        logging.error(f"Panel prim not found: {panel_name}")
        return -1

    # Get panel attributes
    antenna_elements_attr = panel_prim.GetAttribute("aerial:panel:antenna_elements")
    if not antenna_elements_attr or not antenna_elements_attr.Get():
        logging.error(f"Antenna elements attribute not found for panel: {panel_name}")
        return -1

    antenna_elements = antenna_elements_attr.Get()
    col_count = panel_prim.GetAttribute("aerial:panel:num_horizontal_elements").Get()
    row_count = panel_prim.GetAttribute("aerial:panel:num_vertical_elements").Get()
    dual_polarized = panel_prim.GetAttribute("aerial:panel:dual_polarized").Get()
    pol_count = 2 if dual_polarized else 1

    # Convert the 1D elements array that was flattened from a 3D array that starts from bottom
    # left, goes vertically up first, then horizontally to the upper right, back into a 3D
    # array.
    element_3d = np.empty((row_count, col_count, pol_count), dtype=object)
    counter = -1

    # Convert the 1D elements array ordered from top left, going horizontally first, then
    # vertically, into a 3D array with the desired ordering for EM, which starts from bottom
    # left, goes vertically up first, then horizontally to the upper right, while preserving
    # the shape of the 3D array.
    for col in range(col_count):
        for row in reversed(range(row_count)):
            for dp in range(pol_count):
                counter += 1
                if counter < len(asim_patterns):
                    element_3d[row, col, dp] = asim_patterns[counter]

    parent_path = "/AntennaPatterns"
    parent_prim = stage.GetPrimAtPath(parent_path)
    if not parent_prim.IsValid():
        stage.DefinePrim(parent_path)

    # Create antenna pattern prims
    for idx, pattern_obj in enumerate(element_3d.flatten()):
        if pattern_obj is None:
            continue
        pattern_name = (
            f"{panel_name}_aep_{idx + 1}"  # make idx start from 1 to be intuitive
        )
        antenna_elements[idx] = pattern_name

        pattern_path = f"/AntennaPatterns/{pattern_name}"
        pattern_prim = stage.GetPrimAtPath(pattern_path)
        if not pattern_prim.IsValid():
            pattern_prim = stage.DefinePrim(pattern_path, "Scope")

        # For now ampls_theta and ampls_phi are both a 1-D array since only single frequency is
        # supported. Use HalfArray to make sure the message is compact.
        if (
            pattern_obj.ampls_theta_complex
            and len(pattern_obj.ampls_theta_complex[0]) > 0
        ):
            pattern_prim.CreateAttribute(
                "aerial:pattern:ampls_theta", Sdf.ValueTypeNames.Half2Array, True
            ).Set(Vt.Vec2hArray.FromNumpy(np.array(pattern_obj.ampls_theta_complex[0])))
        if pattern_obj.ampls_phi_complex and len(pattern_obj.ampls_phi_complex[0]) > 0:
            pattern_prim.CreateAttribute(
                "aerial:pattern:ampls_phi", Sdf.ValueTypeNames.Half2Array, True
            ).Set(Vt.Vec2hArray.FromNumpy(np.array(pattern_obj.ampls_phi_complex[0])))
        logging.info(f"Created antenna pattern: {pattern_name}")

    antenna_elements_attr.Set(antenna_elements)
    update_id = generate_update_id()
    logging.info(f"{panel_name} changes have been saved, update_id: {update_id}")
    return update_id


def handle_create_ue_prim_request() -> CreateUePrimsReply:
    """Handle the create UE prims request message."""
    logging.debug(f"(process {os.getpid()}) got create UE prims request")
    db_host, db_name, db_port = sm.db_settings()
    if sm.db_fields_are_invalid():
        logging.error(
            f"Cannot replay sim from database with invalid settings "
            f"(db_host: {db_host}, db_port: {db_port}, db_name: {db_name}."
        )
        return CreateUePrimsReply(create_ue_prim_success=False)

    db = DBSettings(address=db_host, name=db_name, port=db_port)
    if deploy_ues_to_stage(msc.mstate, db, sc.mstage) != 0:
        logging.error("Failed to deploy UEs to stage")
        return CreateUePrimsReply(create_ue_prim_success=False)

    return CreateUePrimsReply(create_ue_prim_success=True)


def handle_sim_cleanup() -> None:
    """Handle sim thread cleanup."""
    logging.debug(f"(process {os.getpid()}) handle sim cleanup")


def get_stage() -> Usd.Stage:
    """Get the stage from the stage container."""
    if sc.mstage is None:
        raise RuntimeError("Stage is not initialized")
    return sc.mstage


def generate_update_id() -> int:
    """Generate a random update id and set it on the Scenario prim.

    Ensures consecutive calls don't generate the same ID to avoid potential conflicts.
    """
    # Check the current update_id to avoid duplicates
    current_update_id = None
    try:
        scenario_prim = get_stage().GetPrimAtPath("/Scenario")
        if scenario_prim.IsValid() and scenario_prim.HasAttribute("update_id"):
            current_update_id = scenario_prim.GetAttribute("update_id").Get()
    except Exception:  # pylint: disable=broad-exception-caught
        # If we can't get the current ID, just proceed with random generation
        pass

    # Generate a new ID, ensuring it's different from the current one
    max_attempts = 10  # Prevent infinite loops
    for attempt in range(max_attempts):
        update_id = random.randint(0, 1000000)
        if update_id != current_update_id:
            break
        if attempt == max_attempts - 1:
            # If we somehow still have a collision after 10 attempts, add a small offset to
            # ensure uniqueness
            update_id = (update_id + 1) % 1000001

    scenario_prim = get_stage().GetPrimAtPath("/Scenario")
    scenario_prim.CreateAttribute("update_id", Sdf.ValueTypeNames.UInt, True).Set(
        update_id
    )
    return update_id

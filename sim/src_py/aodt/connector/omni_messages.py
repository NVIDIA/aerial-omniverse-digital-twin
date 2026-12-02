# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Omniclient messages."""
# pylint: disable=too-many-lines
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from mobility_model.adapters.aodt import MobilityParams
from aodt.connector.sim_state import SimulationState
from aodt.mobility import (  # type: ignore[attr-defined]
    MobilityConfig,
    UserEquipment,
    WaypointParams,
)
from aodt.utils import Float3, Int3  # type: ignore[attr-defined]

if TYPE_CHECKING:
    from aodt.database.parquet_config import ParquetExportConfig
    from aodt.emsolver import GeometryInfo, RTConfig, RXInfo, TXInfo  # type: ignore[attr-defined]


class SetupState(Enum):
    """Represents the different states of a setup process."""

    WAITING_FOR_CONNECTION = 0
    REQUEST_ATTACH_WORKER = 1
    REPLY_ATTACH_WORKER = 2
    REQUEST_ATTACH_WORKER_DECISION = 3
    REPLY_READY_FOR_SIM_CONFIG = 4
    REQUEST_WRITE_DB_AND_ASSETS = 5
    REPLY_WRITE_DB_AND_ASSETS = 6
    REQUEST_DETACH_WORKER = 7
    UNKNOWN = 8


class AppType(Enum):
    """Represents different types of applications in the system."""

    UI = 0
    CONNECTOR = 1


class ConnectorMessage(Enum):
    """Enum representing the connector message types."""

    ATTACH_WORKER_REQUEST = 0
    ATTACH_WORKER_REPLY = 1
    ATTACH_WORKER_DECISION = 2
    READY_FOR_SIM_CONFIG = 3
    WRITE_DB_AND_ASSETS_REQUEST = 4
    WRITE_DB_AND_ASSETS_REPLY = 5
    DB_UPDATE_REQUEST = 6
    DB_UPDATE_REPLY = 7
    OPEN_SCENE_REQUEST = 8
    OPEN_SCENE_REPLY = 9
    ANTENNA_PANELS_REQUEST = 10
    ANTENNA_PANELS_REPLY = 11
    CALCULATE_ACTIVE_ELEMENT_PATTERNS_REQUEST = 12
    CALCULATE_ACTIVE_ELEMENT_PATTERNS_REPLY = 13
    SIM_PROGRESS_UPDATE = 14
    MOBILITY_REQUEST = 15
    MOBILITY_REPLY = 16
    START_SIM_REQUEST = 17
    START_SIM_REPLY = 18
    PAUSE_SIM_REQUEST = 19
    PAUSE_SIM_REPLY = 20
    STOP_SIM_REQUEST = 21
    STOP_SIM_REPLY = 22
    DETACH_WORKER_REQUEST = 23
    DETACH_WORKER_REPLY = 24
    HEARTBEAT = 25
    HEARTBEAT_REPLY = 26
    ERROR_MESSAGE = 28
    UNKNOWN = 27

    def to_string(self) -> str:
        """
        Convert enum value to its string representation.

        Returns:
            str: String representation of the enum
        """
        return self.name.lower()

    @classmethod
    def from_string(cls, value: str) -> "ConnectorMessage":
        """
        Create enum value from its string representation.

        Args:
            value (str): String representation of the enum

        Returns:
            ConnectorMessage: The corresponding enum value
        """
        try:
            return cls[value.upper()]
        except (KeyError, ValueError):
            return cls.UNKNOWN


JSONType = Dict[str, Any]  # type: ignore[explicit-any]


class TaskType(Enum):
    """Represents the types of task queues."""

    SIM = 0
    ASYNC_LOW_PRIORITY = 1
    ASYNC_HIGH_PRIORITY = 2
    STAGE = 3


@dataclass
class MsgArgs:
    """
    Represents the arguments for a message.

    Parameters:
    -----------
    sender : str
        The origin of the message.

    to : str
        The destination of the message.

    msg_type : ConnectorMessage
        The type of message (represents `connector_message` from the original struct).

    payload : Dict[str, Union[str, int, float, bool, None]]
        The payload data in JSON-like format. This is represented as a dictionary with
        string keys and values that can be either arrays, strings, numbers, booleans, or None.

    """

    sender: str = ""
    to: str = ""
    msg_type: ConnectorMessage = ConnectorMessage.UNKNOWN
    payload: JSONType = field(default_factory=dict)


def is_stage_and_sim_message(msg_type: ConnectorMessage) -> bool:
    """Determine if the message type is a stage and sim message."""
    messages = {
        ConnectorMessage.CALCULATE_ACTIVE_ELEMENT_PATTERNS_REQUEST,
        ConnectorMessage.OPEN_SCENE_REQUEST,
        ConnectorMessage.MOBILITY_REQUEST,
        ConnectorMessage.START_SIM_REQUEST,
    }
    return msg_type in messages


def is_async_high_priority_message(msg_type: ConnectorMessage) -> bool:
    """Determine if the message type is high priority (e.g., stop, pause, heartbeat)."""
    high_priority_msgs = {
        ConnectorMessage.STOP_SIM_REQUEST,
        ConnectorMessage.STOP_SIM_REPLY,
        ConnectorMessage.PAUSE_SIM_REQUEST,
        ConnectorMessage.PAUSE_SIM_REPLY,
        ConnectorMessage.HEARTBEAT,
        ConnectorMessage.HEARTBEAT_REPLY,
    }
    return msg_type in high_priority_msgs


def is_async_low_priority_message(msg_type: ConnectorMessage) -> bool:
    """Determine if the message type is low priority (e.g., background tasks)."""
    low_priority_msgs = {
        ConnectorMessage.CALCULATE_ACTIVE_ELEMENT_PATTERNS_REQUEST,
        ConnectorMessage.CALCULATE_ACTIVE_ELEMENT_PATTERNS_REPLY,
    }
    return msg_type in low_priority_msgs


def message_requires_state_transition(msg_type: ConnectorMessage) -> bool:
    """
    Determine if the provided message type requires a state transition.

    Parameters:
    -----------
    msg_type : str
        The type of the connector message.

    Returns:
    --------
    bool
        True if the message requires a state transition, False otherwise.
    """
    msgs: List[ConnectorMessage] = [
        ConnectorMessage.ATTACH_WORKER_REQUEST,
        ConnectorMessage.ATTACH_WORKER_REPLY,
        ConnectorMessage.ATTACH_WORKER_DECISION,
        ConnectorMessage.READY_FOR_SIM_CONFIG,
        ConnectorMessage.WRITE_DB_AND_ASSETS_REQUEST,
        ConnectorMessage.WRITE_DB_AND_ASSETS_REPLY,
        ConnectorMessage.DETACH_WORKER_REQUEST,
        ConnectorMessage.DETACH_WORKER_REPLY,
    ]

    return msg_type in msgs


@dataclass
class MessageBase:
    """
    Base class for all messages in the system.

    This class defines the common interface that all message classes must implement.
    It provides methods for message name generation and type mapping to ConnectorMessage enums.

    Parameters:
    -----------
    sender : str
        The uuid of the sender of the message.

    to : str
        The uuid of the receiver of the message.
    """

    sender: str = ""
    to: str = ""

    @classmethod
    def get_message_name(cls) -> str:
        """Convert message class name to a message name in the UPPER_SNAKE_CASE format."""
        upper_snake_case = (
            "".join(["_" + c.lower() if c.isupper() else c for c in cls.__name__])
            .lstrip("_")
            .upper()
        )
        return upper_snake_case

    @classmethod
    def get_message_type(cls) -> ConnectorMessage:
        """
        Get the corresponding ConnectorMessage for the class.

        Returns:
        --------
        ConnectorMessage
            The corresponding ConnectorMessage enum value for the class.
        """
        message_name = cls.get_message_name()
        try:
            return ConnectorMessage[message_name]
        except KeyError:
            return ConnectorMessage.UNKNOWN


@dataclass
class AttachWorkerRequest(MessageBase):
    """
    Represents a request to attach a worker.

    Parameters:
    -----------
    my_version : str
        The version of the worker sending the request.
    """

    my_version: str = ""


@dataclass
class AttachWorkerReply(MessageBase):
    """
    Represents a reply after attempting to attach a worker.

    Parameters:
    -----------
    my_version : str
        The version of the worker receiving the request.

    your_version : str
        The version of the worker that sent the request.

    versions_compatible : bool
        Indicates whether the versions of the two workers are compatible.
    """

    my_version: str = ""
    your_version: str = ""
    versions_compatible: bool = False


@dataclass
class AttachWorkerDecision(MessageBase):
    """
    Represents a decision made after processing the attach worker reply.

    Parameters:
    -----------
    worker_accepted : bool
        Indicates whether the worker was accepted.

    versions_compatible : bool
        Indicates whether the versions of the worker and system are compatible.
    """

    worker_accepted: bool = False
    versions_compatible: bool = False


@dataclass
class ReadyForSimConfig(MessageBase):
    """
    A class representing the configuration for readiness for simulation.

    Parameters:
    -----------
    ready : bool
        Indicates whether the system is ready for simulation.
    """

    ready: bool = False


@dataclass
class DetachWorkerRequest(MessageBase):
    """
    A class representing a request to detach a worker.

    This class does not contain any fields as it is just a signal for detachment.
    """


@dataclass
class DetachWorkerReply(MessageBase):
    """
    A class representing the reply to a worker detachment request.

    Parameters:
    -----------
    detach_success : bool
        Indicates whether the detachment was successful.
    """

    detach_success: bool = False


@dataclass
class MobilityRequest(MessageBase):
    """
    Request to handle mobility update request.

    Parameters:
        update_id (int): The update id set on the scenario prim before the message is sent from the
        writer (UI), used by the reader (EM) to confirm that all the pending live updates have been
        received.
    """

    update_id: int = -1


@dataclass
class MobilityReply(MessageBase):
    """
    Reply to indicate if mobility request was successful.

    Parameters:
        mobility_success (bool): Whether the mobility update was successful.
    """

    mobility_success: bool = False


@dataclass
class UserWaypoints(MessageBase):
    """
    Represents waypoint configuration for a user.

    Attributes:
        is_user_defined (bool): Whether these waypoints were manually defined
        points (List[Float3]): Waypoint positions (x, y, z)
        waypoint_params: List of waypoint parameters
    """

    is_user_defined: bool = False
    points: List[Float3] = field(default_factory=list)
    waypoint_params: List[WaypointParams] = field(default_factory=list)


@dataclass
class StageUser(MessageBase):
    """
    Represents a manual user in the simulation with their properties.

    Attributes:
        user_id (int): Unique identifier for the user
        height (float): Height of the user in meters
        radius (float): Radius of the user's physical bounds in meters
        waypoints (UserWaypoints): Collection of waypoints for this user's movement
        position (Float3): Current 3D position of the user
    """

    user_id: int = 0
    height: float = 0.0
    radius: float = 0.0
    waypoints: UserWaypoints = field(default_factory=UserWaypoints)
    position: Float3 = field(default_factory=lambda: Float3(0.0, 0.0, 0.0))
    user_equipment: UserEquipment = field(default_factory=UserEquipment)


@dataclass
# pylint: disable-next=too-many-instance-attributes
class MobilityResult(MessageBase):
    """
    Reply to indicate if mobility request was successful.

    This result is returned from on_mobility_request_stage and passed
    to on_mobility_request_sim.  It includes the objects that were read
    from the stage.

    Attributes:
        sim_state (Optional[SimulationState]): Simulation state if available
        mcfg (Optional[MobilityConfig]): Mobility configuration if available
        bbi (Optional[BoundingAreaInfo]): Bounding box information if available
        stage_users (List[StageUser]): List of users in the current stage
        total_user_count (int): Total number of users in the current stage
        mobility_success (bool): Whether the mobility update was successful
        db_host (str): Database hostname
        db_name (str): Database name
        db_port (int): Database port number
    """

    sim_state: Optional[SimulationState] = None
    mobility_params: Optional[MobilityParams] = None
    stage_users: List[StageUser] = field(default_factory=list)
    total_user_count: int = 0
    mobility_success: bool = False
    db_host: str = ""
    db_name: str = ""
    db_port: int = 0


@dataclass
class WriteDbAndAssetsRequest(
    MessageBase
):  # pylint: disable=too-many-instance-attributes
    """
    Request to write database and assets information.

    Parameters:
        db_host (str): Hostname for the database.
        db_port (int): Port number for the database.
        db_name (str): Name of the database to write results to.
        db_author (str): Author of the database entry.
        db_notes (str): Notes for the database entry.
        db_timestamp (str): Timestamp of the database entry.
        du_asset_path (str): Path to DU assets on the nucleus server.
        ru_asset_path (str): Path to RU assets on the nucleus server.
        ue_asset_path (str): Path to UE assets on the nucleus server.
        vehicle_asset_path (str): Path to vehicle assets on the nucleus server.
        material_asset_path (str): Path to material assets on the nucleus server.
        vegetation_asset_path (List[str]): Paths to vegetation assets on the nucleus server.
        vegetation_material_asset_path (str): Path to vegetation material assets on the
                                              nucleus server.
        restore_session_from_db (bool): Restore session from serialized prims in database.
        restore_session_db_name (str): Database name to restore session from.
                                       Only valid if restore_session_from_db is True.
    """

    db_host: str = ""
    db_port: int = 0
    db_name: str = ""
    db_author: str = ""
    db_notes: str = ""
    db_timestamp: str = ""
    du_asset_path: str = ""
    ru_asset_path: str = ""
    ue_asset_path: str = ""
    vehicle_asset_path: str = ""
    material_asset_path: str = ""
    vegetation_asset_path: List[str] = field(default_factory=list)
    vegetation_material_asset_path: str = ""
    restore_session_from_db: bool = False
    restore_session_db_name: str = ""


@dataclass
class WriteDbAndAssetsReply(MessageBase):
    """
    Reply indicating success of database and asset updates.

    Parameters:
        update_db_success (bool): Whether the database update was successful.
        update_assets_success (bool): Whether the assets update was successful.
    """

    update_db_success: bool = False
    update_assets_success: bool = False


@dataclass
class OpenSceneRequest(MessageBase):
    """
    Request to open a scene.

    Parameters:
        scene_url (str): URL of the scene to open on the nucleus server.
        live_session_name (str): Name of the live session.
        restore_session_from_db (bool): Restore session from serialized prims in database.
        restore_session_db_name (str): Database name to restore session from.
                                       Only valid if restore_session_from_db is True.
    """

    scene_url: str = ""
    live_session_name: str = ""
    restore_session_from_db: bool = False
    restore_session_db_name: str = ""


@dataclass
class OpenSceneResult(MessageBase):
    """
    Result from reading world from the stage upon opening a scene.

    This result is returned from on_open_scene_stage and passed
    to on_open_scene_sim.  It includes the objects that were read
    from the stage when the scene was opened.

    Parameters:
        mobility_vertices (List[Float3]): Vertices representing the mobility domain.
        mobility_indoor_triangles (List[Int3]): Indoor triangles in the mobility domain.
        mobility_outdoor_triangles (List[Int3]): Outdoor triangles in the mobility domain.
        open_success (bool): Whether opening the scene was successful.
    """

    mobility_vertices: List[Float3] = field(default_factory=list)
    mobility_indoor_triangles: List[Int3] = field(default_factory=list)
    mobility_outdoor_triangles: List[Int3] = field(default_factory=list)
    open_success: bool = False


@dataclass
class OpenSceneReply(MessageBase):
    """
    Reply indicating success of opening a scene.

    Parameters:
        open_success (bool): Whether opening the scene was successful.
    """

    open_success: bool = False


@dataclass
class DbUpdateRequest(MessageBase):  # pylint: disable=too-many-instance-attributes
    """
    Request to update database information.

    Parameters:
        scene_url (str): URL of the scene on the nucleus server.
        scene_timestamp (str): Timestamp of the scene.
        db_host (str): Hostname for the database.
        db_port (int): Port number for the database.
        db_name (str): Name of the database.
        db_author (str): Author of the database entry.
        db_notes (str): Notes for the database entry.
        db_timestamp (str): Timestamp of the database entry.
        opt_in_tables (List[str]): List of tables to opt in.
        opt_in_tables_options (Dict[str, str]): Options for writing opt-in tables to the database.
        restore_session_from_db (bool): Restore session from serialized prims in database.
        restore_session_db_name (str): Database name to restore session from.
                                       Only valid if restore_session_from_db is True.
    """

    scene_url: str = ""
    scene_timestamp: str = ""
    db_host: str = ""
    db_port: int = 0
    db_name: str = ""
    db_author: str = ""
    db_notes: str = ""
    db_timestamp: str = ""
    opt_in_tables: List[str] = field(default_factory=list)
    opt_in_tables_options: Dict[str, str] = field(default_factory=dict)
    restore_session_from_db: bool = False
    restore_session_db_name: str = ""


@dataclass
class DbUpdateReply(MessageBase):
    """
    Reply indicating success of database update.

    Parameters:
        update_success (bool): Whether the database update was successful.
    """

    update_success: bool = False


@dataclass
class AntennaPattern(MessageBase):
    """
    Pattern information for antennas.

    Parameters:
        pattern_type (int): Type of antenna pattern.
        ampls_theta_complex (List[List[Tuple[float, float]]]): Complex amplitude data for theta.
        ampls_phi_complex (List[List[Tuple[float, float]]]): Complex amplitude data for phi.
    """

    name: str = ""
    pattern_type: int = 0
    ampls_theta_complex: List[List[Tuple[float, float]]] = field(default_factory=list)
    ampls_phi_complex: List[List[Tuple[float, float]]] = field(default_factory=list)
    thetas: List[float] = field(default_factory=list)
    phis: List[float] = field(default_factory=list)


@dataclass
class AntennaPanel(MessageBase):  # pylint: disable=too-many-instance-attributes
    """
    Information about an antenna panel.

    Parameters:
        name (str): Name of the antenna panel.
        antenna_names (List[str]): Names of the antennas in the panel.
        antenna_pattern_indices (List[int]): Indices to antenna patterns.
        frequencies (List[float]): Frequencies of the antennas in Hz.
        thetas (List[float]): Theta angles of the antennas in radians.
        phis (List[float]): Phi angles of the antennas in radians.
        reference_freq_mhz (float): Reference frequency in MHz.
        dual_polarized (bool): Whether the panel is dual-polarized.
        num_loc_antenna_horz (int): Number of horizontal local antennas.
        num_loc_antenna_vert (int): Number of vertical local antennas.
        antenna_spacing_horz_mm (float): Horizontal spacing between antennas in mm.
        antenna_spacing_vert_mm (float): Vertical spacing between antennas in mm.
        antenna_roll_angle_first_polz_rad (float): Angle of the first polarization in radians.
        antenna_roll_angle_second_polz_rad (float): Angle of the second polarization in radians.
    """

    name: str = ""
    antenna_names: List[str] = field(default_factory=list)
    antenna_pattern_indices: List[int] = field(default_factory=list)
    frequencies: List[float] = field(default_factory=list)
    thetas: List[float] = field(default_factory=list)
    phis: List[float] = field(default_factory=list)
    reference_freq_mhz: float = 0.0
    dual_polarized: bool = False
    num_loc_antenna_horz: int = 0
    num_loc_antenna_vert: int = 0
    antenna_spacing_horz_mm: float = 0.0
    antenna_spacing_vert_mm: float = 0.0
    antenna_roll_angle_first_polz_rad: float = 0.0
    antenna_roll_angle_second_polz_rad: float = 0.0


@dataclass
class AntennaPanelsRequest(MessageBase):
    """
    Request containing antenna panel information.

    Parameters:
        panels (List[AntennaPanel]): List of antenna panels.
        patterns (List[AntennaPattern]): List of antenna patterns.
    """

    panels: List[AntennaPanel] = field(default_factory=list)
    patterns: List[AntennaPattern] = field(default_factory=list)


@dataclass
class AntennaPanelsReply(MessageBase):
    """
    Reply indicating validity of antenna data.

    Parameters:
        valid_antenna_data (bool): Whether the antenna data is valid.
    """

    valid_antenna_data: bool = False


@dataclass
class CalculateActiveElementPatternsRequest(MessageBase):
    """
    Request to calculate active element patterns for a panel.

    Parameters:
        panel (AntennaPanel): The antenna panel for which to calculate patterns.
        update_id (int): The update id set on the scenario prim before the message is sent from
        the UI (writer), used by the EM (reader) to confirm that all the pending live updates have
        been received.
    """

    panel: AntennaPanel = field(default_factory=AntennaPanel)
    update_id: int = -1


@dataclass
class CalculateActiveElementPatternsResult(MessageBase):
    """
    Result of calculated active element patterns.

    Parameters:
        panel_name (str): Name of the panel.
        patterns_start_index (int): Starting index of the patterns chunk.
            The patterns are chunked to make the messages smaller and more
            efficient to send.
        patterns (List[AntennaPattern]): List of calculated antenna patterns.
    """

    panel_name: str = ""
    patterns_start_index: int = 0
    patterns: List[AntennaPattern] = field(default_factory=list)


@dataclass
class CalculateActiveElementPatternsReply(MessageBase):
    """
    Reply with calculated active element patterns.

    Parameters:
        panel_name (str): Name of the panel.
        update_id (int): The update id set on the scenario prim before the message is sent from
        the EM (writer), used by the reader (UI) to confirm that all the pending live updates have
        been received.
    """

    panel_name: str = ""
    update_id: int = -1


@dataclass
class StartSimRequest(MessageBase):
    """Request to start a simulation.

    Parameters:
        opt_in_tables_options (Dict[str, str]): Options for writing tables to the database.
        update_id (int): The update id set on the scenario prim before the message is sent from the
        writer (UI), used by the reader (EM) to confirm that all the pending live updates have been
        received.
    """

    opt_in_tables_options: Dict[str, str] = field(default_factory=dict)
    update_id: int = -1


@dataclass
class StartSimReply(MessageBase):
    """
    Reply indicating success of starting a simulation.

    Parameters:
        start_success (bool): Whether the simulation started successfully.
    """

    start_success: bool = False


@dataclass
# pylint: disable-next=too-many-instance-attributes
class StartSimResult(MessageBase):
    """
    Result indicating success of starting a simulation.

    This result is returned from on_start_sim_request_stage and
    passed to on_start_sim_request_sim.  It includes the objects
    that were read from the stage.

    Parameters:
        antenna_patterns (List[AntennaPattern]): List of antenna radiation patterns
        antenna_panels (List[AntennaPanel]): List of antenna panel configurations
        rx_info (List[RXInfo]): List of UE information objects
        tx_info (List[TXInfo]): List of RU information objects
        user_equipment (List[UserEquipment]): List of user equipment configurations
        opt_in_db_tables (List[str]): List of optional database tables
        opt_in_tables_options (Dict[str, str]): Options for writing tables to the database
        geometry_info (GeometryInfo): Stage geometry information
        list_of_hashes (NDArray[np.int64]): Stage hashes for calibration
        rt_config (RTConfig): Ray tracing configuration parameters
        mobility_config (MobilityConfig): Mobility configuration
        sim_state (SimulationState): Simulation state if available
        start_success (bool): Indicates whether simulation started successfully. Defaults to False.
        db_host (str): Database hostname
        sim_id (str): Simulation ID (used as database name)
        db_port (int): Database port number
        db_worker_mode (str): Where the result-table inserts run, "process",
            "thread", or empty for the built-in default (thread)
        em_path_cap_source (str): Where the per-antenna-pair path cap got its
            value, in the words the setup log uses; empty when unknown
    """

    patterns: List[AntennaPattern] = field(default_factory=list)
    panels: List[AntennaPanel] = field(default_factory=list)
    ue_infos: List[RXInfo] = field(default_factory=list)
    ru_infos: List[TXInfo] = field(default_factory=list)
    user_equipments: List[UserEquipment] = field(default_factory=list)
    opt_in_db_tables: List[str] = field(default_factory=list)
    opt_in_tables_options: Dict[str, str] = field(default_factory=dict)
    geometry_info: Optional[GeometryInfo] = None
    list_of_hashes: Optional[NDArray[np.int64]] = None
    rt_config: Optional[RTConfig] = None
    mobility_config: Optional[MobilityConfig] = None
    sim_state: Optional[SimulationState] = None
    enable_dynamic_scattering: bool = False
    start_success: bool = False
    db_host: str = ""
    sim_id: str = ""
    db_port: int = 0
    db_worker_mode: str = ""
    em_path_cap_source: str = ""
    parquet_export_config: Optional[ParquetExportConfig] = None


@dataclass
class PauseSimRequest(MessageBase):
    """Request to pause a simulation."""


@dataclass
class PauseSimReply(MessageBase):
    """
    Reply indicating success of pausing a simulation.

    Parameters:
        pause_success (bool): Whether the simulation was paused successfully.
    """

    pause_success: bool = False


@dataclass
class StopSimRequest(MessageBase):
    """Request to stop a simulation."""


@dataclass
class StopSimReply(MessageBase):
    """
    Reply indicating success of stopping a simulation.

    Parameters:
        stop_success (bool): Whether the simulation was stopped successfully.
    """

    stop_success: bool = False


@dataclass
class SimProgressUpdate(MessageBase):
    """
    Update on simulation progress.

    Parameters:
        progress (float): The progress percentage of the simulation.
            The value ranges from 0 and 1.0, where -1 indicates the sim was completed.
    """

    progress: float = 0.0


@dataclass
class Heartbeat(MessageBase):
    """
    Heartbeat information to monitor system status.

    Parameters:
        count (int): Number of heartbeats counted so far since attaching to the state machine.
        periodicity_in_seconds (float): Periodicity of heartbeats in seconds.
    """

    count: int = 0
    periodicity_in_seconds: float = 0


@dataclass
class HeartbeatReply(MessageBase):
    """
    Reply containing heartbeat information.

    Parameters:
        count (int): Number of heartbeats received so far since attaching to the state machine.
    """

    count: int = 0


@dataclass
class ErrorMessage(MessageBase):
    """
    Error message to communicate errors back to the UI.

    Parameters:
        error_message (str): Human-readable error message
        error_details (str): Additional error details or stack trace
        severity (str): Error severity level ('error', 'warning', 'info')
    """

    error_message: str = ""
    error_details: str = ""
    severity: str = "error"


@dataclass
class CreateScattererPrimsReply(MessageBase):
    """Results of creating scatterer prims."""

    create_scatterer_prim_success: bool = False


@dataclass
class CreateUePrimsReply(MessageBase):
    """Results of creating UE prims."""

    create_ue_prim_success: bool = False


@dataclass
class StateHandlers(MessageBase):  # pylint: disable=too-many-instance-attributes
    """A collection of function handlers for managing various state transitions."""

    on_attach_worker_request: Optional[
        Callable[[AttachWorkerRequest], AttachWorkerReply]
    ] = None
    on_attach_worker_reply: Optional[
        Callable[[AttachWorkerReply], AttachWorkerDecision]
    ] = None
    on_attach_worker_decision: Optional[
        Callable[[AttachWorkerDecision], ReadyForSimConfig]
    ] = None
    on_ready_for_sim_config: Optional[Callable[[ReadyForSimConfig], None]] = None
    on_detach_worker_request: Optional[
        Callable[[DetachWorkerRequest], DetachWorkerReply]
    ] = None
    on_detach_worker_reply: Optional[Callable[[DetachWorkerReply], None]] = None
    on_write_db_and_assets_request: Optional[
        Callable[[WriteDbAndAssetsRequest], WriteDbAndAssetsReply]
    ] = None
    on_write_db_and_assets_reply: Optional[Callable[[WriteDbAndAssetsReply], None]] = (
        None
    )
    on_open_scene_request_stage: Optional[
        Callable[[OpenSceneRequest], OpenSceneResult]
    ] = None
    on_open_scene_request_sim: Optional[Callable[[OpenSceneResult], OpenSceneReply]] = (
        None
    )
    on_open_scene_reply: Optional[Callable[[OpenSceneReply], None]] = None
    on_antenna_panels_request: Optional[
        Callable[[AntennaPanelsRequest], AntennaPanelsReply]
    ] = None
    on_antenna_panels_reply: Optional[Callable[[AntennaPanelsReply], None]] = None
    on_calculate_active_element_patterns_request_sim: Optional[
        Callable[
            [CalculateActiveElementPatternsRequest],
            CalculateActiveElementPatternsResult,
        ]
    ] = None
    on_calculate_active_element_patterns_request_stage: Optional[
        Callable[
            [CalculateActiveElementPatternsResult], CalculateActiveElementPatternsReply
        ]
    ] = None
    on_mobility_request_stage: Optional[Callable[[MobilityRequest], MobilityResult]] = (
        None
    )
    on_mobility_request_sim: Optional[Callable[[MobilityResult], MobilityReply]] = None
    on_mobility_reply: Optional[Callable[[MobilityReply], None]] = None
    on_sim_progress_update: Optional[Callable[[SimProgressUpdate], None]] = None
    on_db_update_request: Optional[Callable[[DbUpdateRequest], DbUpdateReply]] = None
    on_db_update_reply: Optional[Callable[[DbUpdateReply], None]] = None
    on_start_sim_request_stage: Optional[
        Callable[[StartSimRequest], StartSimResult]
    ] = None
    on_start_sim_request_sim: Optional[
        Callable[[StartSimResult, bool], StartSimReply]
    ] = None
    on_start_sim_reply: Optional[Callable[[StartSimReply], None]] = None
    on_pause_sim_request: Optional[Callable[[PauseSimRequest], PauseSimReply]] = None
    on_pause_sim_reply: Optional[Callable[[PauseSimReply], None]] = None
    on_stop_sim_request: Optional[Callable[[StopSimRequest], StopSimReply]] = None
    on_stop_sim_reply: Optional[Callable[[StopSimReply], None]] = None
    on_heartbeat: Optional[Callable[[Heartbeat], HeartbeatReply]] = None
    on_heartbeat_reply: Optional[Callable[[HeartbeatReply], None]] = None
    on_create_scatterer_prim_request: Optional[
        Callable[[], CreateScattererPrimsReply]
    ] = None
    on_create_ue_prim_request: Optional[Callable[[], CreateUePrimsReply]] = None
    on_sim_cleanup: Optional[Callable[[], None]] = None


def format_timestamp(timestamp: float) -> str:
    """
    Format a Unix timestamp into a string like '2025_7_24_15_49_18'.

    Args:
        timestamp: Unix timestamp (seconds since epoch)

    Returns:
        Formatted timestamp string like '2025_7_24_15_49_18'
    """
    dt = datetime.fromtimestamp(timestamp)
    return f"{dt.year}_{dt.month}_{dt.day}_{dt.hour}_{dt.minute}_{dt.second}"

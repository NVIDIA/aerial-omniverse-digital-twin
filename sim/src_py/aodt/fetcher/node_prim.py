# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Handler for AODT Node (RU, UE) from parsing SimConfigContainer."""

import logging
from dataclasses import dataclass
from typing import List, Dict, Type, TypeVar, cast, Literal, TypeAlias
from pydantic import Field, field_validator
from aodt.fetcher.world_prim import (
    WorldPrim,
    proj_point_to_cartesian,
    get_validated_point_dim,
)
from aodt.stage.world_reader import DownwardProjectionCache
from aodt.fetcher.prim_base import (
    PrimBase,
    create_prim_from_asset_file,
    update_prims_from_update_groups,
)
from aodt.fetcher.sim_config_parser import (
    SimConfigNode,
    UpdateId,
    AddNode,
    GPXConfig,
    Position,
)
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.fetcher.utils import Float3


@dataclass
class WaypointConfig:
    """Container for waypoint."""

    pos: Float3
    speed: float
    pause_duration: float
    azimuth_offset: float
    arrival_time: float


class NodePrim(PrimBase):  # type: ignore[explicit-any]
    """
    Base class for network node prims (RU, UE).

    Provides common fields: id, positions, transform related fields.
    """

    id: int = Field(default=-1, description="Node identifier")
    positions_cartesian: List[Float3] = Field(
        default_factory=list,
        description="List of positions",
    )
    waypoints_cartesian: List[WaypointConfig] = Field(
        default_factory=list,
        description="List of waypoints",
    )
    gpx_config: GPXConfig = Field(
        default_factory=GPXConfig,
        description="GPX configuration for the trajectory",
    )
    wp_dim: int = Field(
        default=2,
        description="Dimensionality of the points from SimConfig",
    )

    # common fields to all node types
    height_m: float = Field(
        default=1.5,
        ge=0.0,
        description=(
            "UE: height in meters of the receiver centroid above the mounting "
            "surface (the route point); not read for an RU"
        ),
    )


# For RAN, just 30 kHz is supported now.
RuScsSize: TypeAlias = Literal[15, 30, 60, 120, 240, 480, 960]


class RUPrim(NodePrim):  # type: ignore[explicit-any]
    """
    RU (Radio Unit) configuration, corresponds to gNB in AODT.

    Source of truth: assets/gnb.json
    YAML and JSON use underscore field names. Colon aliases exist for
    model_validate / historical USD keys.
    """

    name: str = "RU"

    aerial_gnb_panel_type: int = Field(
        default=0,
        alias="aerial:gnb:panel_type",
        description="Type of installed antenna panel",
    )
    aerial_gnb_radiated_power: float = Field(
        default=43.0,
        alias="aerial:gnb:radiated_power",
        ge=-20.0,
        le=80.0,
        description="Total radiated power per component carrier in dBm",
    )
    aerial_gnb_carrier_freq: float = Field(
        default=3600.0,
        alias="aerial:gnb:carrier_freq",
        ge=500.0,
        le=500000.0,
        description="Central frequency for the component carrier in MHz",
    )
    aerial_gnb_fft_size: int = Field(
        default=4096,
        alias="aerial:gnb:fft_size",
        description="Number of points in the FFT of the OFDM waveform",
        ge=1,
    )
    aerial_gnb_subcarrier_spacing: RuScsSize = Field(
        default=30,
        alias="aerial:gnb:subcarrier_spacing",
        description="Sub-carrier spacing in kHz",
    )  # kHz
    aerial_gnb_mech_azimuth: float = Field(
        default=0.0,
        alias="aerial:gnb:mech_azimuth",
        ge=0.0,
        le=360.0,
        description="Azimuth angle for the deployed boresight (degrees)",
    )
    aerial_gnb_mech_tilt: float = Field(
        default=0.0,
        alias="aerial:gnb:mech_tilt",
        ge=0.0,
        le=360.0,
        description="Tilt angle for the deployed boresight (degrees)",
    )
    aerial_gnb_height: float = Field(
        default=2.5,
        alias="aerial:gnb:height",
        ge=0.5,
        le=100.0,
        description=(
            "Height of the antenna panel centroid above the mounting surface "
            "(the roof or terrain the position projects to, or a 3D position's z), m"
        ),
    )

    # RU specific height
    height: float = Field(
        default=250.0,
        ge=0.0,
        description="RU height in meters (for visualization)",
    )

    @field_validator("id")
    @classmethod
    def _validate_id_range(cls, v: int) -> int:
        """UI range 0..10000; -1 is the auto-assign sentinel before deployment."""
        if v < 0 or v > 10000:
            if v == -1:
                return v
            raise ValueError(f"RU ID {v} must be in [0, 10000]")
        return v


class UEPrim(NodePrim):  # type: ignore[explicit-any]
    """
    UE (User Equipment) configuration.

    Source of truth: assets/ue.json
    """

    name: str = "UE"

    aerial_ue_panel_type: int = Field(
        default=0,
        alias="aerial:ue:panel_type",
        description="Type of installed antenna panel",
    )
    aerial_ue_initial_mech_azimuth: float = Field(
        default=0.0,
        alias="aerial:ue:initial_mech_azimuth",
        description="Angle for the initial heading of the UE",
    )
    aerial_ue_mech_tilt: float = Field(
        default=45.0,
        alias="aerial:ue:mech_tilt",
        ge=0.0,
        le=360.0,
        description="Tilt angle for the deployed boresight",
    )
    aerial_ue_radiated_power: float = Field(
        default=26.0,
        alias="aerial:ue:radiated_power",
        ge=-20.0,
        le=60.0,
        description="Total radiated power per component carrier (dBm)",
    )
    aerial_ue_manual: bool = Field(
        default=True,
        alias="aerial:ue:manual",
        description="Manually created UE",
    )

    @field_validator("id")
    @classmethod
    def _validate_id_range(cls, v: int) -> int:
        """UI range 0..10000; -1 is the auto-assign sentinel before deployment."""
        if v < 0 or v > 10000:
            if v == -1:
                return v
            raise ValueError(f"UE ID {v} must be in [0, 10000]")
        return v


def _validate_points(points: List[Position]) -> Result[int]:
    """Validate that a points list shares a single dimension.

    Currently, only apply to UE's manual waypoints.
    Returns Success(2) for an all-2D list and Success(3) for an all-3D list.
    Returns Failure(-1) on mixed lists or partial/unsupported key sets.
    """
    if not points:
        logging.error("Unexpected empty points list.")
        return Failure(-1)

    match get_validated_point_dim(points[0].pos):
        case Success(value=first_dim):
            pass
        case _:
            logging.error(f"Invalid point pos keys: {points[0].pos.keys()}")
            return Failure(-1)

    for p in points[1:]:
        match get_validated_point_dim(p.pos):
            case Success(value=p_dim):
                pass
            case _:
                logging.error(f"Invalid point pos keys: {p.pos.keys()}")
                return Failure(-1)
        if p_dim != first_dim:
            logging.error("Waypoints/Positions must be all 2D or all 3D.")
            return Failure(-1)

    return Success(first_dim)


T = TypeVar("T", bound="NodePrim")


@dataclass
class ValidatedNodeInfo:
    """Container for validated node information."""

    node_dim: int


# pylint: disable-next=too-many-return-statements, too-many-branches
def _check_add_node_config(  # noqa: C901
    add_cfg: AddNode, node_cls: Type[NodePrim]
) -> Result[ValidatedNodeInfo]:
    """Check if the add node configuration is valid.

    For UEs: exactly one of position, waypoints, or gpx must be provided.
    For RU: only position is allowed (no waypoints or gpx).
    """
    is_ue = issubclass(node_cls, UEPrim)

    if not is_ue:
        if add_cfg.waypoints:
            logging.error(f"Waypoints are not supported for {node_cls.__name__}.")
            return Failure(-1)
        if add_cfg.gpx.src:
            logging.error(f"GPX source is not supported for {node_cls.__name__}.")
            return Failure(-1)

    if is_ue:
        if not (add_cfg.gpx.src or add_cfg.waypoints):
            logging.error("For UE, either waypoints or GPX source must be provided.")
            return Failure(-1)
        if add_cfg.position.pos:
            logging.error(
                "Position is not supported for UE. Use waypoints or GPX source instead."
            )
            return Failure(-1)

    if not (add_cfg.position.pos or add_cfg.waypoints or add_cfg.gpx.src):
        logging.error("Either position, waypoints, or GPX source must be provided.")
        return Failure(-1)

    if add_cfg.position.pos:
        if add_cfg.waypoints or add_cfg.gpx.src:
            logging.error(
                "Waypoints or GPX source cannot be provided if position is provided."
            )
            return Failure(-1)

    if add_cfg.waypoints and add_cfg.gpx.src:
        logging.error("Waypoints and GPX source cannot be provided at the same time.")
        return Failure(-1)

    # Validate waypoints if it's a UE with waypoints provided
    if is_ue:
        if not add_cfg.waypoints:  # must have no positions as above check.
            # default to 2D for non-waypoint (GPX) UEs
            return Success(ValidatedNodeInfo(node_dim=2))
        p2check = add_cfg.waypoints
        ptype = "waypoints"
    else:  # Validate position if it's provided for RU
        p2check = [add_cfg.position]
        ptype = "position"

    match _validate_points(p2check):
        case Success(value=node_dim):
            pass
        case Failure(code=_):
            logging.error(f"Invalid {ptype} for {node_cls.__name__} {add_cfg.id}.")
            return Failure(-1)

    return Success(ValidatedNodeInfo(node_dim=node_dim))


# pylint: disable-next=too-many-return-statements
def deploy_nodes_from_sim_config(
    node_cls: Type[T],
    cfg: SimConfigNode,
    world: WorldPrim,
    *,
    ue_gpx_only: bool = False,
) -> Result[Dict[int, T]]:
    """Deploy nodes from SimConfigNode.

    1. Create a prototype node from the asset file.
    2. Deepcopy the prototype for each node in 'add'.
        2-1. Update deployment attributes (like position, ID).
    3. Update node-specific attributes
    """
    nodes: Dict[int, T] = {}
    skipped_update_ids: List[int] = []
    # The stage does not change while the nodes are placed, so every point
    # projects through one cache of the terrain and building triangles.
    projection_cache = DownwardProjectionCache()
    kind = "UE" if issubclass(node_cls, UEPrim) else "RU"  # names points in messages

    # 1. Create Prototype
    match create_prim_from_asset_file(node_cls, cfg.default):
        case Success(value=proto_node):
            pass
        case Failure(code=c):
            return Failure(c)

    # 2. Iterate 'add' list
    for add_cfg in cfg.add:
        # Calibration mode only consumes GPX-backed UEs; skip the entire
        # non-GPX add entry before validation, projection, and dict insertion.
        should_skip_non_gpx_ue = (
            ue_gpx_only and issubclass(node_cls, UEPrim) and not add_cfg.gpx.src
        )
        if should_skip_non_gpx_ue:
            logging.info(
                f"Skipping non-GPX UE {add_cfg.id} during GPX-only UE deployment."
            )
            skipped_update_ids.append(add_cfg.id)
            continue

        # 2-1. Deepcopy & Update deployment attributes
        node = proto_node.model_copy(deep=True)

        node.id = add_cfg.id

        match _check_add_node_config(add_cfg, node_cls):
            case Failure(code=_):
                return Failure(-1)
            case Success(value=validated_info):
                node.wp_dim = validated_info.node_dim

        try:
            if add_cfg.position.pos:
                match proj_point_to_cartesian(
                    add_cfg.position.pos,
                    world,
                    node.wp_dim,
                    projection_cache=projection_cache,
                    label=f"{kind} {add_cfg.id} position.pos",
                ):
                    case Success(value=cartesian):
                        node.positions_cartesian.append(cartesian)
                    case Failure(code=c):
                        return Failure(c)
            if add_cfg.gpx.src:
                node.gpx_config = GPXConfig(
                    src=add_cfg.gpx.src, use_pathfinding=add_cfg.gpx.use_pathfinding
                )
            if add_cfg.waypoints:
                waypoints = []
                for index, waypoint in enumerate(add_cfg.waypoints):
                    match proj_point_to_cartesian(
                        waypoint.pos,
                        world,
                        node.wp_dim,
                        projection_cache=projection_cache,
                        label=f"{kind} {add_cfg.id} waypoints[{index}].pos",
                    ):
                        case Success(value=cartesian):
                            waypoints.append(
                                WaypointConfig(
                                    pos=cartesian,
                                    speed=waypoint.speed,
                                    pause_duration=waypoint.pause_duration,
                                    azimuth_offset=waypoint.azimuth_offset,
                                    arrival_time=waypoint.arrival_time,
                                )
                            )
                        case Failure(code=_):
                            return Failure(-1)
                node.waypoints_cartesian = waypoints
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(
                f"Failed to project position to Cartesian for node {add_cfg.id}: {e}"
            )
            return Failure(-1)

        nodes[add_cfg.id] = node

    # 3. Update attributes (validate here)
    match update_prims_from_update_groups(
        cast(Dict[UpdateId, T], nodes),
        cfg.update,
        ignore_ids=skipped_update_ids,
    ):
        case Success():
            return Success(nodes)
        case Failure(code=c):
            return Failure(c)


def _validate_shared_ru_attr(rus: Dict[int, RUPrim], attr: str) -> bool:
    """Require every RU to share one value of `attr`. Log IDs and values on mismatch."""
    values = {ru_id: getattr(ru, attr) for ru_id, ru in rus.items()}
    unique = set(values.values())
    if len(unique) <= 1:
        return True
    logging.error(f"All RUs must share {attr}. RU IDs and values: {values}")
    return False


def _validate_shared_ru_waveform(rus: Dict[int, RUPrim]) -> bool:
    """Require all RUs to share FFT size, SCS, and carrier frequency."""
    attrs = (
        "aerial_gnb_fft_size",
        "aerial_gnb_subcarrier_spacing",
        "aerial_gnb_carrier_freq",
    )
    ok = True
    for attr in attrs:
        if not _validate_shared_ru_attr(rus, attr):
            ok = False
    return ok


def _validate_ru_mobility(rus: Dict[int, RUPrim]) -> bool:
    """Reject RU waypoints and GPX sources."""
    errors = ""
    if any(ru.waypoints_cartesian for ru in rus.values()):
        errors += "RU waypoints are not supported.\n"
    if any(ru.gpx_config.src for ru in rus.values()):
        errors += "RU GPX source is not supported.\n"
    if errors:
        logging.error(f"Invalid RU mobility configuration: {errors}")
        return False
    return True


def _validate_ues(ues: Dict[int, UEPrim]) -> bool:
    """Validate the UEs."""
    errors = ""
    for _, ue_prim in ues.items():
        if not ue_prim.waypoints_cartesian and not ue_prim.gpx_config.src:
            errors += f"UE {ue_prim.id} has no waypoints or GPX source.\n"

    if errors:
        logging.error(f"{errors}")
        return False
    return True


def validate_node_prims(rus: Dict[int, RUPrim], ues: Dict[int, UEPrim]) -> bool:
    """Validate the node prims."""
    errors = ""
    if not rus:
        errors += "No RUs provided.\n"
    # No check for UEs for the case of procedural UEs only

    if ues and not _validate_ues(ues):  # if there are UEs, validate them
        errors += "Invalid UEs.\n"

    if rus and not _validate_shared_ru_waveform(rus):
        errors += "Invalid RU waveform configuration.\n"

    if rus and not _validate_ru_mobility(rus):
        errors += "Invalid RU mobility configuration.\n"

    if errors:
        logging.error(f"Invalid node prims: {errors}")
        return False
    return True

# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UE stage read functionality."""

from typing import List, Optional, Tuple
from copy import deepcopy
import math
import logging
import numpy as np
from pxr import Usd, UsdGeom, Sdf, Gf, Vt
from aodt.connector.omni_messages import (
    StageUser,
    UserWaypoints,
)
from aodt.stage.ru_reader import (
    panel_name_to_index,
)
from aodt.stage.prim_reader import read_optional_attribute, read_prim_or_error
from aodt.stage.antenna_reader import read_antenna_panels_and_patterns
from aodt.sim.antenna_converter import to_emsolver_panel
from aodt.emsolver import RXInfo, AntennaPanel, build_ue_info  # type: ignore[attr-defined]
from aodt.utils import Float3  # type: ignore[attr-defined]
from aodt.mobility import (  # type: ignore[attr-defined]
    BoundingAreaInfo,
    ReadOnlyUserVec,
    UserEquipment,
    WaypointParams,
    UserVec,
    Sample2DVec,
    MobilityConfig,
    MobilityState,
    Waypoint2DVec,
)
from aodt.database import DBSettings  # type: ignore[attr-defined]
from aodt.stage.db_reader import get_asset_info


def read_spawn_zone_bounding_area(stage: Usd.Stage) -> Optional[BoundingAreaInfo]:
    """
    Get spawn zone information.

    Return bounding area information, including the bounding polygon and bounding box min/max
    in world coordinates.

    Args:
        stage: USD stage object

    Returns:
        Optional[BoundingAreaInfo]: Bounding area information or None if spawn zone not found
    """
    try:
        mesh = UsdGeom.Mesh.Get(stage, Sdf.Path("/World/spawn_zone"))

        # Get number of vertices
        attr = mesh.GetFaceVertexCountsAttr()
        spawn_zone_vertex_count = 0
        if attr:
            counts = attr.Get()
            if not counts or len(counts) != 1:
                logging.debug("Spawn zone mesh should contain exactly one face")
            spawn_zone_vertex_count = counts[0]

        points_attr = mesh.GetPointsAttr()
        points = []
        if points_attr:
            points = points_attr.Get()

        xformcache = UsdGeom.XformCache()
        transform = xformcache.GetLocalToWorldTransform(mesh.GetPrim())

        ring = []

        indices_attr = mesh.GetFaceVertexIndicesAttr()
        if indices_attr and indices_attr.Get():
            indices = indices_attr.Get()
            for idx in indices[0:spawn_zone_vertex_count]:
                point = points[idx]
                v = transform.TransformAffine(point)
                ring.append(Float3(v[0], v[1], v[2]))
        else:
            for point in points[0:spawn_zone_vertex_count]:
                v = transform.TransformAffine(point)
                ring.append(Float3(v[0], v[1], v[2]))

        return BoundingAreaInfo(ring)
    except (IndexError, ValueError, TypeError, RuntimeError) as err:
        logging.debug(f"Failed to retrieve spawn zone '{err}'".format(err=err))
        return None


# pylint: disable-next=too-many-return-statements, too-many-branches
def load_deployed_ues(  # noqa: C901
    stage: Usd.Stage,
    panels: List[AntennaPanel],
    height_ue_m: float,
) -> Tuple[List[RXInfo], List[UserEquipment], int]:
    """
    Load deployed user equipment information from USD stage.

    Note the orientation and position of the RXInfo objects are invalid
    until update_ue_info is called at the timestep of interest.

    Args:
        stage: USD stage containing UE information
        panels: List of antenna panel information
        height_ue_m: Height of user equipment in meters

    Returns:
        Tuple of (rx_info_list, user_params_list, int)
    """
    ues_prim = stage.GetPrimAtPath("/UEs")
    if not ues_prim.IsValid():
        logging.error("UEs prim not found or invalid")
        return [], [], -1

    user_ids_and_prims: List[Tuple[int, Usd.Prim]] = []
    for child in ues_prim.GetChildren():
        # Expected format: ue_XXXX where XXXX is the user ID
        prim_name = child.GetName()
        if not prim_name.startswith("ue_"):
            logging.error(f"Skipping invalid UE prim name: {prim_name}")
            continue

        try:
            user_id = int(prim_name[3:])  # Extract XXXX part
            user_ids_and_prims.append((user_id, child))
        except ValueError:
            logging.warning(f"Could not parse user ID from prim name: {prim_name}")
            continue

    rx_infos: List[RXInfo] = [RXInfo()] * len(user_ids_and_prims)
    user_params: List[UserEquipment] = [UserEquipment()] * len(user_ids_and_prims)
    logged_ue_panel_node = False

    for i, (user_id, node) in enumerate(user_ids_and_prims):
        ue_path = node.GetPath()

        # skip invisible prims
        visibility = read_optional_attribute(
            node, "aerialVisibility", "visibility", bool, required=False
        )
        if visibility is not None:
            if not visibility:
                logging.debug(f"invisible so skipping prim {node.GetName()}")
                # remove the items in the list so don't return an extra user
                rx_infos.pop()
                user_params.pop()
                continue

        _, err = read_prim_or_error(node, "aerial:ue:user_id", int)
        if err:
            return [], [], -2

        params = UserEquipment()
        params.height = height_ue_m

        radiated_power_dbm, err = read_prim_or_error(
            node, "aerial:ue:radiated_power", float
        )
        if err != 0:
            logging.error(f"Couldn't read radiated power for node {ue_path}: {err}")
            return [], [], -3
        params.radiated_power_w = 10.0 ** ((radiated_power_dbm - 30) / 10.0)

        mech_tilt_deg, err = read_prim_or_error(node, "aerial:ue:mech_tilt", float)
        if err != 0:
            logging.error(f"Couldn't read mech. tilt for node {ue_path}: {err}")
            return [], [], -4
        params.mech_tilt_degs = mech_tilt_deg

        panel_type, err = read_prim_or_error(node, "aerial:ue:panel_type", str)
        if err:
            logging.error(f"Couldn't read panel type for node {ue_path}: {err}")
            return [], [], -5

        rx_panel_path = Sdf.Path("/Panels").AppendPath(Sdf.Path(panel_type))
        if not logged_ue_panel_node:
            logging.debug(f"Found ue{user_id} panel node at: {rx_panel_path}")
            logged_ue_panel_node = True

        panel_id = panel_name_to_index(panel_type, panels)
        if panel_id < 0:
            logging.error(f"Invalid panel type: {panel_type}")
            return [], [], -6
        params.panel = panel_id

        rx_info, err = build_ue_info(
            user_id=user_id,
            point=Float3(0.0, 0.0, 0.0),
            orientation=Float3(0.0, 0.0, 0.0),
            user_height_m=params.height,
            user_mech_tilt_deg=mech_tilt_deg,
            radiated_power_w=params.radiated_power_w,
            rx_panel=panels[panel_id],
            rx_panel_id=panel_id,
            meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
            velocity_3d=Float3(0.0, 0.0, 0.0),
        )
        if err != 0:
            logging.error(f"build_ue_info for user {user_id} failed with error {err}")
            return [], [], -8

        if rx_info is not None:
            rx_infos[i] = rx_info
            user_params[i] = params

    if rx_infos and user_params:
        # sort both rx_info and user_params together based on user ID
        rxi_tuple, up_tuple = zip(
            *sorted(zip(rx_infos, user_params), key=lambda x: x[0].rx_id)
        )
        rx_infos = list(rxi_tuple)
        user_params = list(up_tuple)

    return rx_infos, user_params, 0


def update_ue_info(  # noqa: C901
    time: int,
    users: ReadOnlyUserVec,
    panels: List[AntennaPanel],
    meters_per_unit: float,
) -> tuple[List[RXInfo], int]:
    """Update User Equipment (UE) information for multiple users at a specific time.

    Args:
        time (int): The time step at which to sample user positions and orientations.
        users (ReadOnlyUserVec): Vector of user objects.
        panels (List[emsolver_bindings.AntennaPanel]): List of antenna panels configurations.
        meters_per_unit (float): Conversion from meters to stage units.

    Returns:
        tuple[List[RXInfo], int]: A tuple containing:
            - List[RXInfo]: List of receiver information objects.  Empty if any error occurs.
            - int: Error code (0 for success, -1 if error occurs for any user)
    """
    num_users = len(users)
    rx_infos = [None] * num_users

    for i, user in enumerate(users):
        params = user.params
        panel_id = params.panel
        point = user.flattened_samples[time].point
        orientation = user.flattened_samples[time].orientation
        mech_tilt_deg = (
            params.mech_tilt_degs + user.flattened_samples[time].mech_tilt_deg
        )

        try:
            speed_mps = float(getattr(user.flattened_samples[time], "speed_mps"))
        except AttributeError:
            speed_mps = 0.0

        velocity_3d = Float3(
            orientation.x * speed_mps,
            orientation.y * speed_mps,
            orientation.z * speed_mps,
        )

        rx_info, err = build_ue_info(
            user_id=user.user_id,
            point=point,
            orientation=orientation,
            user_height_m=params.height,
            user_mech_tilt_deg=mech_tilt_deg,
            radiated_power_w=params.radiated_power_w,
            rx_panel=panels[panel_id],
            rx_panel_id=panel_id,
            meters_per_unit=meters_per_unit,
            velocity_3d=velocity_3d,
        )
        if err:
            return [], -1

        rx_infos[i] = rx_info

    return rx_infos, 0


# pylint: disable-next=too-many-return-statements
def _get_user_equipment_from_prim(  # noqa: C901
    prim: Usd.Prim,
    meters_per_unit: float,
    read_panel_from_stage: bool,
    stage: Optional[Usd.Stage] = None,
) -> Optional[UserEquipment]:
    """Get UserEquipment object from a UE USD prim.

    Args:
        prim: USD prim representing a UE
        stage: USD stage

    Returns:
        UserEquipment object
    """
    if not prim.IsValid():
        logging.error(f"Invalid prim: {prim.GetPath()}")
        return None

    radiated_power_dbm, err = read_prim_or_error(
        prim, "aerial:ue:radiated_power", float
    )
    if err != 0:
        logging.error(f"Failed to read radiated power for UE: {prim.GetPath()}: {err}")
        return None

    radiated_power_w = 10.0 ** ((radiated_power_dbm - 30) / 10.0)

    height, err = read_prim_or_error(prim, "height", float)
    if err != 0:
        logging.error(f"Failed to read height for UE: {prim.GetPath()}: {err}")
        return None

    mech_tilt_degs, err = read_prim_or_error(prim, "aerial:ue:mech_tilt", float)
    if err != 0:
        logging.error(f"Failed to read mech. tilt for UE: {prim.GetPath()}: {err}")
        return None

    if read_panel_from_stage:
        if stage is None:
            logging.error("Stage is required when read_panel_from_stage is True")
            return None

        ue_panel_name, err = read_prim_or_error(prim, "aerial:ue:panel_type", str)
        if err != 0:
            logging.error(f"Failed to read panel type for UE: {prim.GetPath()}")
            return None

        om_panels, _, ret = read_antenna_panels_and_patterns(stage)
        if ret != 0:
            logging.error(f"Failed to read antenna panels and patterns: {ret}")
            return None
        em_panels = [to_emsolver_panel(p) for p in om_panels]
        panel_id = panel_name_to_index(ue_panel_name, em_panels)
        if panel_id < 0:
            logging.error(
                f"ue panel type: {ue_panel_name} not found in panels: {em_panels}"
            )
            return None
    else:
        panel_id = 0

    height = height * meters_per_unit

    return UserEquipment(
        radiated_power_w=radiated_power_w,
        height=height,
        mech_tilt_degs=mech_tilt_degs,
        panel=panel_id,
    )


def _gen_default_user_equipment_from_asset(
    db: DBSettings, meters_per_unit: float
) -> UserEquipment:
    """Generate default user equipment from asset."""
    asset_paths = get_asset_info(db)
    ue_asset_path = asset_paths.ue_asset_path
    if ue_asset_path == "":
        logging.error(f"No required UE asset path found in database: {db.name}")
        return None

    stage = Usd.Stage.CreateInMemory()
    ue_prim = stage.DefinePrim("/ue")
    ue_prim.GetReferences().AddReference(ue_asset_path)

    return _get_user_equipment_from_prim(
        ue_prim, meters_per_unit, read_panel_from_stage=False, stage=None
    )


def collect_user_equipment(
    db: DBSettings,
    mcfg: MobilityConfig,
    manual_users: List[StageUser],
    all_users: UserVec,
) -> Tuple[List[UserEquipment], int]:
    """
    Collect user equipment for both manual and procedural users.

    Manual UEs: from manual_users, which is from stage.
    Procedural UEs: set the user equipment to the default values.

    Args:
        manual_users: List of manual users
        total_user_count: Total number of users

    Returns:
        List of user equipment
    """
    user_equipments: List[UserEquipment] = [None] * len(all_users)

    meters_per_unit = 1 / mcfg.scale
    default_user_equipment: Optional[UserEquipment] = (
        _gen_default_user_equipment_from_asset(db, meters_per_unit)
    )

    if default_user_equipment is None:
        logging.error(
            f"Failed to generate default user equipment from asset: {db.name}"
        )
        return [], -1

    # user can (1) add manual UE, (2) gen procedural UE, (3) add manual UE again.
    # Then, not all manual UEs have their ID at the beginning.
    # So, we need to traverse manual_users to find the corresponding user_equipment in all_users.
    idx_manual = 0
    for idx, user in enumerate(all_users):
        if user.is_manual:
            user_equipments[idx] = manual_users[idx_manual].user_equipment
            idx_manual += 1
        else:
            user_equipments[idx] = deepcopy(default_user_equipment)

    if idx_manual != len(manual_users):
        logging.error(
            f"Mismatch between manual users in all_users and manual_users list. "
            f"Found {idx_manual} but expected {len(manual_users)}"
        )
        return [], -1

    return user_equipments, 0


# pylint: disable-next=too-many-branches, too-many-return-statements
def read_manual_users(  # noqa: C901
    stage: Usd.Stage,
) -> Tuple[int, List[StageUser], int]:
    """
    Retrieve manual users from the USD stage and their properties.

    Args:
        stage: USD stage containing the user data

    Returns:
        Tuple containing:
        - Error code (0 for success, negative for errors)
        - List of User objects representing manual users
        - Final number of users (max of manual users and scenario config)
    """
    users: List[StageUser] = []
    num_manual_users = 0
    ue_path = "/UEs"
    ue_prim = stage.GetPrimAtPath(ue_path)
    if not ue_prim.IsValid():
        logging.warning(f"No UEs prim found at {ue_path}")
        return -1, [], 0

    for prim in ue_prim.GetChildren():
        if not (
            prim.HasAttribute("aerial:ue:user_id")
            and prim.HasAttribute("aerial:ue:manual")
        ):
            continue

        user_id = prim.GetAttribute("aerial:ue:user_id").Get()
        is_manual = prim.GetAttribute("aerial:ue:manual").Get()
        if not is_manual:
            continue

        height_attr = prim.GetAttribute("height")
        radius_attr = prim.GetAttribute("radius")
        if not (height_attr and radius_attr):
            logging.error(f"Missing height or radius attributes for user {user_id}")
            return -2, users, num_manual_users

        height = height_attr.Get()
        radius = radius_attr.Get()
        offset_z = height / 2 + radius

        # Get waypoints if they exist
        meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
        points: List[Float3] = []
        waypoint_params: List[WaypointParams] = []
        is_user_defined = False

        waypoint_attr = prim.GetAttribute("aerial:ue:waypoints")
        if waypoint_attr and waypoint_attr.IsValid():
            raw_waypoints = waypoint_attr.Get()
            if raw_waypoints:
                points = [Float3(wp[0], wp[1], wp[2]) for wp in raw_waypoints]
                is_user_defined = True

                wp_speed_attr = prim.GetAttribute("aerial:ue:waypoint_speed")
                wp_pause_attr = prim.GetAttribute("aerial:ue:waypoint_pause_duration")
                wp_azimuth_attr = prim.GetAttribute("aerial:ue:waypoint_azimuth_offset")
                wp_arrival_time_attr = prim.GetAttribute(
                    "aerial:ue:waypoint_arrival_time"
                )

                speeds = (
                    wp_speed_attr.Get()
                    if (wp_speed_attr and wp_speed_attr.IsValid())
                    else None
                )
                pause_durations = (
                    wp_pause_attr.Get()
                    if (wp_pause_attr and wp_pause_attr.IsValid())
                    else None
                )
                azimuth_offsets = (
                    wp_azimuth_attr.Get()
                    if (wp_azimuth_attr and wp_azimuth_attr.IsValid())
                    else None
                )
                # Set invalid arrival times by default, only update if valid arrival times are found
                arrival_times = [-1] * len(speeds) if speeds else None
                if (
                    speeds
                    and wp_arrival_time_attr
                    and wp_arrival_time_attr.IsValid()
                    and wp_arrival_time_attr.Get()
                    and len(speeds) == len(wp_arrival_time_attr.Get())
                ):
                    arrival_times = wp_arrival_time_attr.Get()

                if (
                    speeds is not None
                    and azimuth_offsets is not None
                    and pause_durations is not None
                    and arrival_times is not None
                ):
                    if not (
                        len(speeds)
                        == len(azimuth_offsets)
                        == len(pause_durations)
                        == len(arrival_times)
                    ):
                        logging.error(
                            f"Mismatched lengths for waypoint parameters for UE {user_id}. "
                            f"speeds: {len(speeds)}, azimuth_offsets: {len(azimuth_offsets)}, "
                            f"pause_durations: {len(pause_durations)}, "
                            f"arrival_times: {len(arrival_times)}"
                        )
                        return -4, users, num_manual_users

                    for speed, azimuth, pause, arrival_time in zip(
                        speeds, azimuth_offsets, pause_durations, arrival_times
                    ):
                        rads = azimuth * math.pi / 180.0  # degrees to radians
                        waypoint_params.append(
                            WaypointParams(
                                speed_mps=speed / meters_per_unit,
                                pause_duration_seconds=pause,
                                azimuth_offset_rad=rads,
                                arrival_time_seconds=arrival_time,
                            )
                        )
                else:
                    logging.debug(f"Did not find waypoint parameters for UE {user_id}")
            else:
                logging.debug(
                    f"Did not find aerial:ue:waypoints attribute for UE {user_id}. "
                    "Treating it as a manual UE without user-defined waypoints."
                )

        if not points:
            xform_api = UsdGeom.XformCommonAPI(prim)
            transform = xform_api.GetXformVectors(Usd.TimeCode(0))
            if not transform:
                logging.error(f"Failed to get transform for user {user_id}")
                return -3, users, num_manual_users
            translate, _, _, _, _ = transform
            position = Float3(translate[0], translate[1], translate[2] - offset_z)
            points = [position]
            logging.debug(
                f"Manual UE position: ({position.x}, {position.y}, {position.z})"
            )

        user_equipment = _get_user_equipment_from_prim(
            prim, meters_per_unit, read_panel_from_stage=True, stage=stage
        )
        if user_equipment is None:
            logging.error(f"Failed to get UserEquipment for UE {user_id}")
            return -5, users, num_manual_users

        user = StageUser(
            user_id=user_id,
            waypoints=UserWaypoints(
                is_user_defined=is_user_defined,
                points=points,
                waypoint_params=waypoint_params,
            ),
            height=height,
            radius=radius,
            position=points[0],  # First waypoint is current position
            user_equipment=user_equipment,
        )
        users.append(user)
        num_manual_users += 1

    scenario_prim = stage.GetPrimAtPath("/Scenario")
    if not scenario_prim.IsValid():
        logging.warning("No Scenario prim found, using number of manual users")
        return 0, users, num_manual_users

    num_users_attr = scenario_prim.GetAttribute("sim:num_users")
    if not num_users_attr:
        logging.warning(
            "No sim:num_users attribute found, using number of manual users"
        )
        return 0, users, num_manual_users

    configured_num_users = num_users_attr.Get()
    final_num_users = max(configured_num_users, num_manual_users)
    if final_num_users != configured_num_users:
        num_users_attr.Set(final_num_users)
        logging.info(
            f"Updated sim:num_users from {configured_num_users} to {final_num_users}"
        )

    return 0, users, final_num_users


def _create_ue_prim(  # noqa: C901
    stage: Usd.Stage,
    position: tuple[float, float, float],
    ue_id: int,
    ue_asset_path: str = "",
) -> Usd.Prim:
    ue_prim_path = f"/UEs/ue_{ue_id:04d}"
    ue_prim = stage.GetPrimAtPath(ue_prim_path)
    if not ue_prim.IsValid():
        ue_prim = stage.DefinePrim(ue_prim_path, "Capsule")
        ue_prim.GetReferences().AddReference(ue_asset_path)

    if not ue_prim.HasAttribute("aerial:ue:user_id"):
        ue_prim.CreateAttribute("aerial:ue:user_id", Sdf.ValueTypeNames.Int)
    ue_prim.GetAttribute("aerial:ue:user_id").Set(ue_id)
    if not ue_prim.HasAttribute("aerial:ue:panel_type"):
        ue_prim.CreateAttribute("aerial:ue:panel_type", Sdf.ValueTypeNames.String)
    if not ue_prim.HasAttribute("aerial:ue:manual"):
        ue_prim.CreateAttribute("aerial:ue:manual", Sdf.ValueTypeNames.Bool)
    if not ue_prim.HasAttribute("aerial:ue:radiated_power"):
        ue_prim.CreateAttribute("aerial:ue:radiated_power", Sdf.ValueTypeNames.Float)
    if not ue_prim.HasAttribute("aerial:ue:mech_tilt"):
        ue_prim.CreateAttribute("aerial:ue:mech_tilt", Sdf.ValueTypeNames.Float)

    stage_units = UsdGeom.GetStageMetersPerUnit(stage)
    scenario = stage.GetPrimAtPath("/Scenario")
    ue_height_meters = 1.5
    ue_radius_meters = 0.5
    offset_units = 0.0

    if scenario.IsValid():
        if scenario.HasAttribute("sim:ue:height"):
            ue_height_meters = scenario.GetAttribute("sim:ue:height").Get()
        if scenario.HasAttribute("sim:ue:radius"):
            ue_radius_meters = scenario.GetAttribute("sim:ue:radius").Get()
        if scenario.HasAttribute("sim:ue:panel_type"):
            panel_type = scenario.GetAttribute("sim:ue:panel_type").Get()
            ue_prim.GetAttribute("aerial:ue:panel_type").Set(panel_type)

    ue_height = ue_height_meters / stage_units
    ue_radius = ue_radius_meters / stage_units

    if ue_prim.IsA(UsdGeom.Capsule):
        capsule = UsdGeom.Capsule(ue_prim)
        # Adjust the capsule size based on the scenario settings.
        capsule.GetRadiusAttr().Set(ue_radius)
        capsule.GetHeightAttr().Set(ue_height)
        # The offset is needed so the UE is centered on the cursor.
        offset_units = ue_height / 2 + ue_radius

    xform_api = UsdGeom.XformCommonAPI(ue_prim)
    translate = [position[0], position[1], position[2] + offset_units]
    xform_api.SetTranslate(translate, 0)
    return ue_prim


def _calculate_rotation(
    prev_point: tuple[float, float, float], point: tuple[float, float, float]
) -> Gf.Vec3d:
    """
    Calculate the Euler angles for the rotation.

    The Euler angles are needed to align a prim's forward direction with the direction vector
    between two points. The function assumes the forward direction of the prim is along the
    y-axis, which means the vehicle moves forward along the y-axis in the x-y plane. It
    calculates the direction vector, normalizes it, and then computes the rotation quaternion.
    This quaternion is converted to Euler angles using the ZYX order for yaw-pitch-roll.

    Args:
        prev_point (tuple[float, float, float]): The previous point in 3D space.
        point (tuple[float, float, float]): The current point in 3D space.

    Returns:
        Gf.Vec3d: The Euler angles representing the rotation.
    """
    direction = Gf.Vec3d(
        point[0] - prev_point[0], point[1] - prev_point[1], point[2] - prev_point[2]
    )
    if Gf.IsClose(direction.GetLength(), 0.0, 1e-9):
        return Gf.Vec3d(0, 0, 0)  # no movement ⇒ no rotation
    direction.Normalize()
    forward = Gf.Vec3d(
        0, 1, 0
    )  # Assume the forward direction of the prim is along the y-axis
    rotation = Gf.Rotation(forward, direction)
    quaternion = rotation.GetQuat()
    rotation_from_quat = Gf.Rotation(quaternion)
    euler_angles = rotation_from_quat.Decompose(
        Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1)
    )
    return euler_angles


def _create_ue_mobility_prim(
    ue_prim: Usd.Prim,
    points: List[tuple[float, float, float]] | List[Gf.Vec3f],
    vertex_counts: List[int],
) -> int:
    stage = ue_prim.GetStage()
    ue_prim_path = ue_prim.GetPath()
    mobility_prim_path = f"/runtime/mobility_{ue_prim_path.elementString}"

    # Always create/define mobility paths as BasisCurves.
    basis_curves = UsdGeom.BasisCurves.Define(stage, mobility_prim_path)
    mobility_prim = basis_curves.GetPrim()

    if not mobility_prim.IsValid():
        logging.error(f"Failed to create mobility prim for {ue_prim_path}")
        return -1

    if not points:
        logging.error(f"No mobility points provided for {ue_prim_path}")
        return -1

    # Ensure curveVertexCounts is consistent with the number of points; if the
    # sum does not match, Hydra may cull the curves or treat them as invalid.
    if not vertex_counts:
        vertex_counts = [len(points)]
    elif sum(vertex_counts) != len(points):
        logging.debug(
            f"Adjusting vertex_counts for {ue_prim_path}:",
            f"sum({vertex_counts}) != len(points)={len(points)}",
        )
        vertex_counts = [len(points)]

    width = 0.2 / UsdGeom.GetStageMetersPerUnit(stage)

    basis_curves.CreatePointsAttr().Set(Vt.Vec3fArray(points))
    basis_curves.CreateCurveVertexCountsAttr().Set(vertex_counts)
    basis_curves.CreateWidthsAttr().Set([width])
    basis_curves.SetWidthsInterpolation("constant")
    basis_curves.CreateDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(1.0, 1.0, 1.0)]))
    basis_curves.GetTypeAttr().Set(UsdGeom.Tokens.linear)

    return 0


def deploy_ues_to_stage(  # noqa: C901, E501, pylint: disable=too-many-branches, too-many-return-statements
    mstate: MobilityState, db: DBSettings, stage: Usd.Stage
) -> int:
    """
    Deploy UEs read from the database to the stage. Only for headless mode.

    Args:
        stage: USD stage
        scale: Scale factor for the stage
    Returns:
        int: Error code (0 for success, negative for errors)
    """
    users: UserVec = mstate.mobility_users
    stage_unit = UsdGeom.GetStageMetersPerUnit(stage)

    # Clear any existing /runtime hierarchy so stale visibility, transforms,
    # or geometry do not affect the newly authored mobility curves.
    runtime_path = Sdf.Path("/runtime")
    runtime_prim = stage.GetPrimAtPath(runtime_path)
    if runtime_prim and runtime_prim.IsValid():
        stage.RemovePrim(runtime_path)
    asset_info = get_asset_info(db)
    ue_asset_path = asset_info.ue_asset_path
    if not ue_asset_path:
        logging.error(f"UE asset path not found in db_info of '{db.name}'")
        return -1

    try:
        ue_prims_to_delete = {
            prim.GetPath().pathString
            for prim in stage.GetPrimAtPath("/UEs").GetChildren()
        }
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to get UEs prims: {e}")
        return -1

    try:
        ue_radius = (
            stage.GetAttributeAtPath("/Scenario.sim:ue:radius").Get() / stage_unit
        )
        panel_names = stage.GetPrimAtPath("/Panels").GetChildrenNames()
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to fetch parameters from stage for UE deployment: {e}")
        return -1

    fps = stage.GetTimeCodesPerSecond()

    for user in users:
        try:
            is_manual: bool = user.is_manual
            prim_path = f"/UEs/ue_{user.user_id:04d}"

            prim = stage.GetPrimAtPath(prim_path)
            if prim_path in ue_prims_to_delete:
                ue_prims_to_delete.remove(prim_path)

            user_equipment: UserEquipment = user.params
            ue_id: int = user.user_id
            radiated_power_dbm: float = (
                10 * np.log10(user_equipment.radiated_power_w) + 30
            )
            height: float = user_equipment.height
            mech_tilt: float = user_equipment.mech_tilt_degs
            panel_id: int = user_equipment.panel
            batched_route_positions: Sample2DVec = user.batch_samples
            route_positions_all_batches: List[Tuple[float, float, float]] = []
            for sample_per_batch in batched_route_positions:
                route_positions_all_batches.extend(
                    [
                        tuple([sample.point.x, sample.point.y, sample.point.z])
                        for sample in sample_per_batch
                    ]
                )

            initial_position = None
            if route_positions_all_batches and route_positions_all_batches[0]:
                initial_position = route_positions_all_batches[0]
            if not initial_position:
                logging.error(f"UE {ue_id} has no initial position in the DB.")
                return -1

            if not prim or not prim.IsValid():
                # Disable prim property display since multiple UEs will be created at a time.
                prim = _create_ue_prim(
                    stage=stage,
                    position=initial_position,
                    ue_id=ue_id,
                    ue_asset_path=ue_asset_path,
                )

            batch_waypoints: Waypoint2DVec = user.batch_waypoints
            waypoints_all_batches: List[Gf.Vec3f] = []
            waypoint_stops_all_batches: List[float] = []
            waypoint_speeds_all_batches: List[float] = []
            waypoint_azimuth_offsets_all_batches: List[float] = []
            for waypoints_per_batch in batch_waypoints:
                waypoints_all_batches.extend(
                    [
                        Gf.Vec3f(waypoint.point.x, waypoint.point.y, waypoint.point.z)
                        for waypoint in waypoints_per_batch
                    ]
                )
                waypoint_stops_all_batches.extend(
                    [waypoint.stop_sec for waypoint in waypoints_per_batch]
                )
                waypoint_speeds_all_batches.extend(
                    [waypoint.speed_mps for waypoint in waypoints_per_batch]
                )
                waypoint_azimuth_offsets_all_batches.extend(
                    [waypoint.azimuth_offset_rad for waypoint in waypoints_per_batch]
                )
            prim.GetAttribute("aerial:ue:waypoints").Set(
                Vt.Vec3fArray(waypoints_all_batches)
            )
            prim.GetAttribute("aerial:ue:waypoint_pause_duration").Set(
                waypoint_stops_all_batches
            )
            prim.GetAttribute("aerial:ue:waypoint_speed").Set(
                waypoint_speeds_all_batches
            )
            prim.GetAttribute("aerial:ue:waypoint_azimuth_offset").Set(
                waypoint_azimuth_offsets_all_batches
            )

            prim.GetAttribute("aerial:ue:manual").Set(is_manual)
            prim.GetAttribute("aerial:ue:radiated_power").Set(radiated_power_dbm)
            prim.GetAttribute("aerial:ue:mech_tilt").Set(mech_tilt)
            prim.GetAttribute("aerial:ue:panel_type").Set(panel_names[panel_id])
            ue_height = height / stage_unit
            offset_z = ue_height / 2 + ue_radius
            if prim.IsA(UsdGeom.Capsule):
                UsdGeom.Capsule(prim).GetRadiusAttr().Set(ue_radius)
                UsdGeom.Capsule(prim).GetHeightAttr().Set(ue_height)

            xform = UsdGeom.Xformable(prim)

            # Helper to fetch an existing op of a given type (moved out of the loop).
            def _get_existing_op(
                xformable: UsdGeom.Xformable, op_type: UsdGeom.XformOp.Type
            ) -> Optional[UsdGeom.XformOp]:
                for op in xformable.GetOrderedXformOps():
                    if op.GetOpType() == op_type:
                        return op
                return None

            # Translate op
            translate_op = _get_existing_op(xform, UsdGeom.XformOp.TypeTranslate)
            if not translate_op:
                translate_op = xform.AddTranslateOp()
            translate_attr = translate_op.GetAttr()

            # RotateXYZ op
            rotate_op = _get_existing_op(xform, UsdGeom.XformOp.TypeRotateXYZ)
            if not rotate_op:
                rotate_op = xform.AddRotateXYZOp()
            # rotate_attr = rotate_op.GetAttr()

            # time_idx increments with each new point in route_positions_all_batches sequentially
            time_idx = 0
            for point in route_positions_all_batches:
                translate = Gf.Vec3d(point[0], point[1], point[2] + offset_z)
                translate_attr.Set(translate, time_idx * fps)

                # Given the UE asset is symmetrical, we don't need to set the rotation for now
                # if time_idx > 0:
                #     # Derive the previous rotation from previous and current position
                #     prev_translate = translate_attr.Get(time_idx - 1)
                #     rotation = _calculate_rotation(prev_translate, translate)
                #     rotate_attr.Set(rotation, time_idx - 1)
                time_idx += 1

            # Create mobility prim from the per-sample positions stored in the DB.
            stage.RemovePrim(f"/runtime/mobility_{prim.GetPath().elementString}")
            # create /runtime/mobility_ue_000x for trajectory visualization
            vertex_counts = [
                len(route_positions_per_batch)
                for route_positions_per_batch in batched_route_positions
            ]
            if (
                _create_ue_mobility_prim(
                    prim, route_positions_all_batches, vertex_counts
                )
                != 0
            ):
                logging.error(f"Failed to create mobility prim for UE {ue_id}")
                return -1
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Failed to create UE prim {prim_path}: {e}")
            return -1

    for prim_path in ue_prims_to_delete:
        stage.RemovePrim(prim_path)

    return 0

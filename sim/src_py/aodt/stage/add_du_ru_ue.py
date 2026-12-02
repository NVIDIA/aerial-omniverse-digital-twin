# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functionality to add DU/RU/UE prims to stage."""

from datetime import datetime
from typing import List, Set, Union, Dict, Any, Optional, TypeAlias, Tuple
import logging
from dataclasses import dataclass, field
from pxr import Usd, UsdGeom, Gf, Sdf, Vt
import boto3
import gpxpy
import numpy as np
import numpy.typing as npt
from mobility_model.utils import CoordinateTransformer
from aodt.stage.db_reader import _get_prim_asset_paths
from aodt.stage.scenario_reader import update_ue_ru_from_scenario
from aodt.stage.world_reader import (
    get_coordinate_transformer,
    normalize_point_to_cartesian,
    Point,
    CartesianPoint,
    GeoPoint,
)
from aodt.stage.prim_reader import (
    set_attr,
    apply_rule_to_attribute,
    create_prim_in_stage_from_usda,
)


@dataclass
class ConfigPositions:
    """Config for the positions/waypoints of the DU/RU/UE prims during adding them to stage.

    Attributes:
        id: ID of the prim
        position: Position of the RUs/DUs.
        waypoints: Waypoints of the UEs, the 1st of which is UE's initial position.
    """

    id: int
    position: Optional[Point] = None
    waypoints: Optional[List[Point]] = None


@dataclass
class ConfigAddDuRuUe:
    """The interfacce between function add_du_ru_ue_prim_per_folder and db_content_updater.py.

    Attributes:
        asset: Path to the asset file
        position_waypoints: List of ConfigPositions
        delete_ids: List of IDs to delete
        active: Whether this folder has config for 'add'
    """

    asset: str = ""
    position_waypoints: List[ConfigPositions] = field(default_factory=list)
    delete_ids: Union[List[int], List[str]] = field(default_factory=list)
    active: bool = False


PositionData: TypeAlias = Dict[str, Union[float, int]]


def _parse_point(point_data: PositionData) -> Optional[Point]:
    """Parse a dictionary into a CartesianPoint or GeoPoint."""
    if not isinstance(point_data, dict):
        logging.error(f"Point data is not a dict: {type(point_data)}")
        return None

    if "x" in point_data and "y" in point_data and "z" in point_data:
        try:
            return CartesianPoint(
                x=float(point_data["x"]),
                y=float(point_data["y"]),
                z=float(point_data["z"]),
            )
        except (TypeError, ValueError):
            logging.error("Cartesian coordinates must be numeric")
            return None

    if "lat" in point_data and "lon" in point_data:
        try:
            return GeoPoint(
                lat=float(point_data["lat"]),
                lon=float(point_data["lon"]),
            )
        except (TypeError, ValueError):
            logging.error("Geographic coordinates must be numeric")
            return None

    logging.error(
        "Point data is a dict, the keys should be either 'x' and 'y' and 'z', "
        "or 'lat' and 'lon'"
    )
    return None


def _set_prim_id(prim: Usd.Prim, prim_id: int) -> int:
    if prim.GetPath().pathString.startswith("/UEs"):
        attribute_name = "aerial:ue:user_id"
    elif prim.GetPath().pathString.startswith("/RUs"):
        attribute_name = "aerial:gnb:cell_id"
    elif prim.GetPath().pathString.startswith("/DUs"):
        attribute_name = "aerial:du:id"
    else:
        logging.error("Only prims under /UEs, /RUs, /DUs should call _set_prim_id")
        return -1

    attr = prim.GetAttribute(attribute_name)
    if not attr.IsValid():
        attr = prim.CreateAttribute(attribute_name, Sdf.ValueTypeNames.Int, True)
    attr.Set(prim_id)

    return 0


def _get_template_prim(
    stage: Usd.Stage, folder: str, asset_path: str
) -> Usd.Prim | None:
    try:
        template_prim = stage.GetPrimAtPath(folder).GetChildren()[0]
        return template_prim
    except (IndexError, AttributeError, RuntimeError):
        logging.warning(
            f"No existing prim under: {folder}, try to create from asset file {asset_path}"
        )

    template_prim = create_prim_in_stage_from_usda(
        stage=stage, prim_path=f"{folder}/template", asset_path=asset_path
    )
    if template_prim is None:
        logging.error(f"Failed to create template prim from asset file {asset_path}")

    return template_prim


def _remove_prims(
    stage: Usd.Stage, folder: str, config: ConfigAddDuRuUe, prim_paths_added: Set[str]
) -> None:
    """Remove the prims that are not in the prim_paths_added."""
    if "*" in config.delete_ids[:1]:
        candidate_prim_paths_to_remove = [
            prim.GetPath().pathString
            for prim in stage.GetPrimAtPath(folder).GetChildren()
        ]
    else:
        prim_name = folder.strip("/")[:-1].lower()  # e.g. /DUs -> du
        candidate_prim_paths_to_remove = [
            f"{folder}/{prim_name}_{str(id).zfill(4)}" for id in config.delete_ids
        ]

    for prim_path in candidate_prim_paths_to_remove:
        if prim_path not in prim_paths_added:
            ret = stage.RemovePrim(prim_path)
            if not ret:
                logging.warning(
                    f"Failed to remove prim {prim_path}. Please check if the prim is valid."
                )


def _post_process_stage_for_add_du_ru_ue(
    stage: Usd.Stage, folder: str, config: ConfigAddDuRuUe, prim_paths_added: Set[str]
) -> int:
    """Post-process the stage to have a valid simulation."""
    # remove possible template prim created from .usda file
    prim = stage.GetPrimAtPath(f"{folder}/template")
    if prim.IsValid():
        stage.RemovePrim(prim.GetPath())

    _remove_prims(
        stage=stage, folder=folder, config=config, prim_paths_added=prim_paths_added
    )

    folder_prim = stage.GetPrimAtPath(folder)
    if not folder_prim.IsValid():
        logging.error(f"'{folder}' is not valid.")
        return -1
    if len(folder_prim.GetChildren()) == 0:
        logging.error(
            f"Empty '{folder}' is not allowed. Please check 'delete_ids' in 'add' section."
        )
        return -1

    # update the number of UEs, important for Mobility Request to have a valid number of UEs
    num_ues = 0
    ues = stage.GetPrimAtPath("/UEs")
    if ues.IsValid():
        num_ues = len(ues.GetChildren())

    scenario = stage.GetPrimAtPath("/Scenario")
    if scenario.HasAttribute("sim:num_users"):
        logging.debug(f"Updating 'sim:num_users' to {num_ues}")
        attr = scenario.GetAttribute("sim:num_users")
    else:
        logging.debug(f"Creating 'sim:num_users' attribute with value {num_ues}")
        attr = scenario.CreateAttribute("sim:num_users", Sdf.ValueTypeNames.UInt, True)
    attr.Set(num_ues)

    # update from scenario to guarantee consistency
    scenario_attribute_list = [
        "sim:ue:height",
        "sim:ue:radius",
        "sim:gnb:panel_type",
        "sim:ue:panel_type",
    ]
    logging.info(
        f"Use attributes: {scenario_attribute_list} in '/Scenario' to update UEs and RUs"
    )
    ret = update_ue_ru_from_scenario(
        stage=stage, attr_name_list=scenario_attribute_list
    )

    return ret


def _get_cartesian_point_for_translate(
    prim: Usd.Prim, config_position: ConfigPositions
) -> Tuple[Optional[CartesianPoint], int]:
    point_to_set: Optional[Point] = None
    if prim.GetPath().pathString.startswith("/UEs"):
        if not config_position.waypoints:
            logging.error(f"UE {prim.GetPath()} missing waypoints.")
            return None, -1
        point_to_set = config_position.waypoints[0]
    else:
        point_to_set = config_position.position

    if point_to_set is None:
        logging.error(f"No position or waypoint found for {prim.GetPath()}")
        return None, -1

    # This check ensures we only return a CartesianPoint.
    if not isinstance(point_to_set, CartesianPoint):
        logging.error(f"Point for {prim.GetPath()} was not normalized to Cartesian")
        return None, -1

    return point_to_set, 0


def _set_prim_translate(prim: Usd.Prim, config_position: ConfigPositions) -> int:
    translate_attr = prim.GetAttribute("xformOp:translate")
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(prim.GetStage())
    if not translate_attr.IsValid():
        logging.warning(
            f"Prim {prim.GetPath()} is missing 'xformOp:translate' attribute. "
            "Creating it..."
        )
        translate_attr = prim.CreateAttribute(
            "xformOp:translate", Sdf.ValueTypeNames.Double3, True
        )

    try:
        cartesian_point, ret = _get_cartesian_point_for_translate(
            prim=prim, config_position=config_position
        )
        if ret != 0 or cartesian_point is None:
            logging.error(f"Failed to get cartesian point for {prim.GetPath()}")
            return -1

        if prim.GetPath().pathString.startswith("/UEs"):
            capsule = UsdGeom.Capsule(prim)
            height_unit = capsule.GetHeightAttr().Get()
            radius_unit = capsule.GetRadiusAttr().Get()
            z_offset = height_unit / 2 + radius_unit
            pos = Gf.Vec3d(
                cartesian_point.x,
                cartesian_point.y,
                cartesian_point.z + z_offset,
            )
            time_code = 0
        else:
            if prim.GetPath().pathString.startswith("/RUs"):
                ru_height_meter = prim.GetAttribute("aerial:gnb:height").Get()
                offset = ru_height_meter / meters_per_unit / 2
            else:
                offset = 0.0
            pos = Gf.Vec3d(
                cartesian_point.x, cartesian_point.y, cartesian_point.z + offset
            )
            time_code = Usd.TimeCode.Default()
    except (IndexError, TypeError, AttributeError, RuntimeError) as e:
        logging.error(
            f"Failed to set translate attribute for {prim.GetPath()}: {e}. "
            "Check whether the prim is a valid UsdGeom.Xformable "
            "and the position/waypoints data is valid."
        )
        return -1

    logging.debug(f"Set translate attribute for {prim.GetPath()} to {pos}")

    try:
        # pos is already in USD units through normalize_point_to_cartesian
        translate_attr.Set(pos, time_code)
    except (TypeError, RuntimeError, ValueError, KeyError) as e:
        logging.error(
            f"Failed to set translate attribute for {prim.GetPath()}: {e}. "
            "Check whether the prim is a valid UsdGeom.Xformable"
        )
        return -1

    return 0


def _align_speed_pause_azimuth_arrival_to_waypoints(
    ue_prim: Usd.Prim, waypoints: List[Point]
) -> int:
    def align_length_to_waypoints(prim: Usd.Prim, attribute_name: str) -> None:
        attr = prim.GetAttribute(attribute_name)
        if not attr.IsValid():
            attr = prim.CreateAttribute(
                attribute_name, Sdf.ValueTypeNames.FloatArray, True
            )
        attr_val = attr.Get()
        default_val = (
            -1.0 if attribute_name == "aerial:ue:waypoint_arrival_time" else 0.0
        )
        if not attr_val:
            attr_val_to_set = [default_val] * len(waypoints)
        elif len(attr_val) == len(waypoints):
            return
        elif len(attr_val) > len(waypoints):
            attr_val_to_set = attr_val[: len(waypoints)]
        else:
            repeat_val = attr_val[-1] if attr_val else default_val
            attr_val_to_set = list(attr_val) + [
                repeat_val for _ in range(len(waypoints) - len(attr_val))
            ]
        attr.Set(attr_val_to_set)

    if (
        apply_rule_to_attribute(
            ue_prim, "aerial:ue:waypoint_speed", align_length_to_waypoints
        )
        != 0
    ):
        logging.error(
            f"Failed to align waypoint_speed to waypoint length for {ue_prim.GetPath()}"
        )
        return -1
    if (
        apply_rule_to_attribute(
            ue_prim, "aerial:ue:waypoint_pause_duration", align_length_to_waypoints
        )
        != 0
    ):
        logging.error(
            f"Failed to align waypoint_pause_duration to waypoint length for {ue_prim.GetPath()}"
        )
        return -1
    if (
        apply_rule_to_attribute(
            ue_prim, "aerial:ue:waypoint_azimuth_offset", align_length_to_waypoints
        )
        != 0
    ):
        logging.error(
            f"Failed to align waypoint_azimuth_offset to waypoint length for {ue_prim.GetPath()}"
        )
        return -1
    if (
        apply_rule_to_attribute(
            ue_prim, "aerial:ue:waypoint_arrival_time", align_length_to_waypoints
        )
        != 0
    ):
        logging.error(
            f"Failed to align waypoint_arrival_time to waypoint length for {ue_prim.GetPath()}"
        )
        return -1
    return 0


def _set_ue_waypoints(prim: Usd.Prim, waypoints_data: List[Point]) -> int:
    if not waypoints_data:
        logging.error(
            f"The 'waypoints' attribute of {prim.GetPath()} must be provided for UE prim"
        )
        return -1

    waypoints_attr = prim.GetAttribute("aerial:ue:waypoints")
    if not waypoints_attr.IsValid():
        waypoints_attr = prim.CreateAttribute(
            "aerial:ue:waypoints", Sdf.ValueTypeNames.Point3fArray, True
        )

    waypoints = []
    for point in waypoints_data:
        try:
            if not isinstance(point, CartesianPoint):
                logging.error(
                    f"Waypoint for {prim.GetPath()} was not normalized to Cartesian"
                )
                return -1

            cartesian_point = point
            waypoint = Gf.Vec3f(cartesian_point.x, cartesian_point.y, cartesian_point.z)
            waypoints.append(waypoint)
        except (IndexError, TypeError, AttributeError, RuntimeError) as e:
            logging.error(f"Failed to process waypoint {point}: {e}")
            return -1
    waypoints_attr.Set(Vt.Vec3fArray(waypoints))

    if (
        _align_speed_pause_azimuth_arrival_to_waypoints(
            ue_prim=prim, waypoints=waypoints
        )
        != 0
    ):
        return -1

    return 0


def _copy_attributes_from_template_prim(
    template_prim: Usd.Prim, new_prim: Usd.Prim
) -> int:
    """Copy attributes from template prim to new prim."""
    for attr in template_prim.GetAttributes():
        attr_name = attr.GetName()
        attr_type = attr.GetTypeName()
        new_attr = new_prim.CreateAttribute(attr_name, attr_type, attr.IsCustom())

        if attr.HasValue():
            try:
                if attr.GetTimeSamples():  # Copy time-sampled values
                    for time in attr.GetTimeSamples():
                        new_attr.Set(attr.Get(time), time)
                else:  # Copy single value
                    new_attr.Set(attr.Get())
            except (TypeError, RuntimeError, ValueError, KeyError) as e:
                logging.error(
                    f"Unable to set attribute {attr_name} with value type {attr_type}"
                    f"on {new_prim.GetPath()}: {e}"
                )
                return -1
    return 0


def _create_prim_in_stage_from_template(
    stage: Usd.Stage, template_prim: Usd.Prim, prim_path: str, prim_id: int
) -> int:
    """Create a new prim in stage from template prim.

    Args:
        stage: Usd.Stage
        template_prim: Usd.Prim
        prim_path: target prim path to create in stage
        prim_id: prim id of the new prim

    Returns:
        int: 0 on success, -1 on failure
    """
    new_prim = stage.DefinePrim(prim_path, template_prim.GetTypeName())

    # update the asset paths of the prim
    asset_paths = _get_prim_asset_paths(template_prim)
    for asset_path in asset_paths:
        new_prim.GetReferences().AddReference(asset_path)

    if (
        _copy_attributes_from_template_prim(
            template_prim=template_prim, new_prim=new_prim
        )
        != 0
    ):
        logging.error("Failed to copy attributes from template prim to new prim")
        return -1

    if _set_prim_id(prim=new_prim, prim_id=prim_id) != 0:
        logging.error(f"Failed to set prim id for {new_prim.GetPath()}")
        return -1

    if prim_path.startswith("/UEs"):
        # set the 'aerial:ue:manual' attribute to true
        attr = new_prim.GetAttribute("aerial:ue:manual")
        if not attr.IsValid():
            attr = new_prim.CreateAttribute(
                "aerial:ue:manual", Sdf.ValueTypeNames.Bool, True
            )
        logging.debug(
            f"Set 'aerial:ue:manual' attribute to true for {new_prim.GetPath()}"
        )
        attr.Set(True)

    return 0


def _construct_config_positions(  # type: ignore[explicit-any]
    prim_id: int,
    position_data: Optional[Dict[str, Any]],
    waypoints_data: Optional[List[Dict[str, Any]]],
    folder: str,
) -> Optional[ConfigPositions]:
    """Construct the config positions from the list of dictionaries."""
    waypoints: Optional[List[Point]] = None
    position: Optional[Point] = None

    if folder == "/UEs":
        waypoints = []

        if (
            not waypoints_data
            or not isinstance(waypoints_data, list)
            or not all(
                isinstance(waypoint_data, dict) for waypoint_data in waypoints_data
            )
        ):
            logging.error(
                f"{folder} with ID {prim_id} requires a waypoints to be a List of Dict"
            )
            return None

        for waypoint_data in waypoints_data:
            waypoint = _parse_point(waypoint_data)
            if waypoint is None:
                logging.error(f"Failed to parse waypoint for prim ID {prim_id}")
                return None
            waypoints.append(waypoint)
    elif folder in ("/RUs", "/DUs"):
        if not position_data or not isinstance(position_data, dict):
            logging.error(
                f"{folder} with ID {prim_id} requires a position to be a Dict"
            )
            return None

        position = _parse_point(position_data)
        if position is None:
            logging.error(f"Failed to parse position for prim ID {prim_id}")
            return None
    else:
        logging.error(f"Folder '{folder}' should not have a non-empty 'add' section")
        return None

    config_position = ConfigPositions(
        id=prim_id, position=position, waypoints=waypoints
    )
    return config_position


def construct_config_add_du_ru_ue(  # type: ignore[explicit-any]
    list_of_dict_for_add: List[Dict[str, Any]],
    asset_path: str,
    delete_ids: Union[List[int], List[str]],
    folder: str,
) -> ConfigAddDuRuUe | None:
    """Construct the config for adding DU/RU/UE prims to stage.

    Args:
        list_of_dict_for_add: List of dictionaries for adding DU/RU/UE prims to stage
        asset_path: Path to the asset file
        delete_ids: List of IDs to delete
        folder: Folder name

    Returns:
        ConfigAddDuRuUe | None: The constructed config container, None on failure
    """
    list_of_config_positions: List[ConfigPositions] = []
    for dict_for_one_prim in list_of_dict_for_add:
        prim_id = dict_for_one_prim.get("id", None)
        if not isinstance(prim_id, int):
            logging.error(
                f"Each entry in 'add' section in {folder} requires an int 'id'"
            )
            return None
        position_data = dict_for_one_prim.get("position", None)
        waypoints_data = dict_for_one_prim.get("waypoints", None)

        config_position = _construct_config_positions(
            prim_id=prim_id,
            position_data=position_data,
            waypoints_data=waypoints_data,
            folder=folder,
        )
        if config_position is None:
            logging.error(
                f"Failed to construct ConfigPositions from {dict_for_one_prim}"
            )
            return None

        list_of_config_positions.append(config_position)

    ret_config_add_du_ru_ue = ConfigAddDuRuUe(
        asset=asset_path,
        position_waypoints=list_of_config_positions,
        delete_ids=delete_ids,
        active=bool(list_of_config_positions) or bool(delete_ids),
    )
    return ret_config_add_du_ru_ue


def normalize_config_positions_to_cartesian(
    stage: Usd.Stage,
    config_positions: List[ConfigPositions],
    coordinate_transformer: Optional[CoordinateTransformer],
) -> int:
    """Normalize the config positions to Cartesian coordinates. This modifies the list in-place."""
    for config_position in config_positions:
        if config_position.waypoints is not None:
            for i, waypoint in enumerate(config_position.waypoints):
                point, ret = normalize_point_to_cartesian(
                    stage=stage,
                    point=waypoint,
                    coordinate_transformer=coordinate_transformer,
                    require_z=False,
                )
                if ret != 0:
                    logging.error(
                        f"Failed to set waypoints to Cartesian coordinates "
                        f"for UE {config_position.id}"
                    )
                    return -1
                config_position.waypoints[i] = (
                    point  # This correctly updates the list in-place
                )
        if config_position.position is not None:
            point, ret = normalize_point_to_cartesian(
                stage=stage,
                point=config_position.position,
                coordinate_transformer=coordinate_transformer,
                require_z=True,
            )
            if ret != 0:
                logging.error(
                    f"Failed to set position to Cartesian coordinates "
                    f"for RU/DU {config_position.id}"
                )
                return -1
            config_position.position = point
    return 0


def add_du_ru_ue_prim_per_folder(
    stage: Usd.Stage, folder: str, config: ConfigAddDuRuUe
) -> int:
    """Add DU, RU, UE prims to stage from sim_config.

    Args:
        stage: Usd.Stage
        folder: str
        config: ConfigAddDuRuUe

    Returns:
        int: 0 on success, -1 on failure
    """
    # validity of folder and config already checked in the caller
    prim_name = folder.strip("/")[:-1].lower()  # e.g. /DUs -> du

    template_prim = _get_template_prim(
        stage=stage, folder=folder, asset_path=config.asset
    )
    if template_prim is None:
        logging.error(
            f"Failed to get a template prim under {folder}. "
            f"Please check if the folder '{folder}' contains at least one prim "
            f"or the asset file {config.asset} is a valid .usda file"
        )
        return -1

    prim_paths_added: Set[str] = set()

    for config_position in config.position_waypoints:
        prim_path = f"{folder}/{prim_name}_{str(config_position.id).zfill(4)}"
        # step-1: create a new prim in stage from template with correct prim_id
        if (
            _create_prim_in_stage_from_template(
                stage=stage,
                template_prim=template_prim,
                prim_path=prim_path,
                prim_id=config_position.id,
            )
            != 0
        ):
            logging.error(f"Failed to create prim from template for {prim_path}")
            return -1

        prim = stage.GetPrimAtPath(prim_path)
        prim_paths_added.add(prim_path)

        # step-2: set the translate attribute of the prim
        if _set_prim_translate(prim=prim, config_position=config_position) != 0:
            logging.error(f"Failed to set translate attribute for {prim.GetPath()}")
            return -1

        # step-2.1: set the waypoints attribute of the UE prim
        if prim_path.startswith("/UEs"):
            if not config_position.waypoints:
                logging.error(
                    f"UE prim {prim.GetPath()} requires a list of Cartesian waypoints"
                )
                return -1

            if (
                _set_ue_waypoints(prim=prim, waypoints_data=config_position.waypoints)
                != 0
            ):
                logging.error(f"Failed to set waypoints attribute for {prim.GetPath()}")
                return -1

    ret = _post_process_stage_for_add_du_ru_ue(
        stage=stage, folder=folder, config=config, prim_paths_added=prim_paths_added
    )

    return ret


def _get_next_available_id(stage: Usd.Stage, prefix: str) -> int:
    """Get the next available id in the stage."""
    for idx in range(1, 10000):
        path = f"{prefix}_{str(idx).zfill(4)}"
        if not stage.GetPrimAtPath(path).IsValid():
            return idx
    logging.error("Failed to get the next available id in the stage.")
    return -1


def _get_total_seconds(gpx_time: Optional[datetime]) -> float:
    if gpx_time is None:
        return 0
    return round(gpx_time.timestamp())


def _post_process_gpx_ue(
    stage: Usd.Stage, prim_id: int, gpx_times: npt.NDArray[np.object_]
) -> int:
    """Post process the stage for the added UEs."""
    try:
        ue_prim = stage.GetPrimAtPath(f"/UEs/ue_{str(prim_id).zfill(4)}")

        n_waypoints = len(gpx_times)

        if not ue_prim.HasAttribute("aerial:ue:waypoint_speed"):
            ue_prim.CreateAttribute(
                "aerial:ue:waypoint_speed", Sdf.ValueTypeNames.FloatArray
            )
        if not ue_prim.HasAttribute("aerial:ue:waypoint_pause_duration"):
            ue_prim.CreateAttribute(
                "aerial:ue:waypoint_pause_duration", Sdf.ValueTypeNames.FloatArray
            )
        if not ue_prim.HasAttribute("aerial:ue:waypoint_azimuth_offset"):
            ue_prim.CreateAttribute(
                "aerial:ue:waypoint_azimuth_offset", Sdf.ValueTypeNames.FloatArray
            )

        ret_ws = set_attr(
            ue_prim.GetAttribute("aerial:ue:waypoint_speed"), [0.0] * n_waypoints
        )
        ret_wp = set_attr(
            ue_prim.GetAttribute("aerial:ue:waypoint_pause_duration"),
            [0.0] * n_waypoints,
        )
        ret_wa = set_attr(
            ue_prim.GetAttribute("aerial:ue:waypoint_azimuth_offset"),
            [0.0] * n_waypoints,
        )
        if ret_ws != 0 or ret_wp != 0 or ret_wa != 0:
            logging.error(
                f"Failed to set waypoint attributes for UE {prim_id}, please check "
                "ue.usda contains 'aerial:ue:waypoint_speed', "
                "'aerial:ue:waypoint_pause_duration', and "
                "'aerial:ue:waypoint_azimuth_offset' attributes"
            )
            return -1
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to post process GPX UE: {e}")
        return -1

    if not np.all(gpx_times):
        # GPX trace contains not timesampled points, treating as regular manual UE
        return 0

    timestamps = np.vectorize(_get_total_seconds)(gpx_times)
    timestamps -= timestamps[0]

    if not ue_prim.HasAttribute("aerial:ue:waypoint_arrival_time"):
        ue_prim.CreateAttribute(
            "aerial:ue:waypoint_arrival_time", Sdf.ValueTypeNames.FloatArray
        )
    set_attr(
        ue_prim.GetAttribute("aerial:ue:waypoint_arrival_time"), timestamps.tolist()
    )

    return 0


# pylint: disable-next=too-many-return-statements,too-many-branches
def _convert_gpx_file_to_ues(stage: Usd.Stage, gpx_file: str) -> int:  # noqa: C901
    """Get the config positions from a gpx file."""
    try:
        if gpx_file.startswith("s3://"):
            path = gpx_file[len("s3://") :]
            bucket, _, key = path.partition("/")
            s3 = boto3.client("s3")
            content = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        else:
            with open(gpx_file, "rb") as f:
                content = f.read()
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(f"Failed to read GPX file {gpx_file}: {e}. skipping...")
        return 0
    try:
        gpx_data = gpxpy.parse(content.decode("utf-8"))
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(f"Failed to parse GPX file {gpx_file}: {e}. skipping...")
        return 0

    coordinate_transformer, ret = get_coordinate_transformer(stage)
    if ret == -1:
        logging.error("Failed to get coordinate transformer from the ground plane prim")
        return -1

    for track in gpx_data.tracks:
        for segment in track.segments:
            points = segment.points
            if len(points) < 2:
                logging.warning(
                    f"Skipping segment with less than 2 points in {gpx_file}."
                )
                continue
            gpx_times = np.array([p.time for p in points])

            prim_id = _get_next_available_id(stage, "/UEs/ue")
            if prim_id < 0:
                logging.error(
                    "Failed to get the next available id in the stage. "
                    "At most 10000 UEs can be added to the stage."
                )
                return -1

            waypoints: List[Point] = []
            for p in points:
                geo_point = GeoPoint(lat=p.latitude, lon=p.longitude)
                cartesian_point, ret = normalize_point_to_cartesian(
                    stage, geo_point, coordinate_transformer, require_z=False
                )
                if ret != 0 or not isinstance(cartesian_point, CartesianPoint):
                    logging.error(
                        f"Failed to normalize point to Cartesian coordinates for {geo_point}"
                    )
                    return -1
                waypoints.append(cartesian_point)
            config_position = ConfigPositions(id=prim_id, waypoints=waypoints)

            config_add_du_ru_ue = ConfigAddDuRuUe(
                asset="",  # no need for asset, at least one UE as template must be there in stage
                position_waypoints=[config_position],
                delete_ids=[],
                active=True,
            )

            if add_du_ru_ue_prim_per_folder(stage, "/UEs", config_add_du_ru_ue) != 0:
                logging.error("Failed to add UEs to the stage.")
                return -1

            if _post_process_gpx_ue(stage, prim_id, gpx_times) != 0:
                logging.error("Failed to post process GPX UEs.")
                return -1

    return 0


def add_gpx_ues_to_stage(stage: Usd.Stage) -> int:
    """Add UEs from 'sim:ue:gpx_file_paths' in Scenario to the stage."""
    scenario_prim = stage.GetPrimAtPath("/Scenario")
    if not scenario_prim.IsValid():
        logging.error("'/Scenario' must exist in the stage")
        return -1

    gpx_path_attr = scenario_prim.GetAttribute("sim:ue:gpx_file_paths")
    if not gpx_path_attr.IsValid() or not gpx_path_attr.Get():  # invalid or empty
        logging.debug("No gpx file paths found in '/Scenario'")
        return 0

    gpx_file_paths: Vt.StringArray = gpx_path_attr.Get()

    try:
        for file_path in gpx_file_paths:
            if not file_path.endswith(".gpx"):
                logging.error(f"GPX file path {file_path} must end with .gpx")
                continue

            if _convert_gpx_file_to_ues(stage, file_path) != 0:
                logging.error(f"Failed to convert GPX file {file_path} to UEs.")
                return -1

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(
            f"Failed to iterate through gpx files from 'sim:ue:gpx_file_paths': {e}"
        )
        return -1

    return 0

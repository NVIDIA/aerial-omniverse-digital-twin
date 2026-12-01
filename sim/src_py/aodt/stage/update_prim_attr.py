# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functions to update prim attributes in db_content."""

from typing import List, Dict, Union, TypeAlias, Any, Tuple, Optional
import logging
from math import isclose
from dataclasses import dataclass, field
from pxr import Usd, Gf, UsdGeom
from aodt.stage.scenario_reader import (
    update_ue_ru_from_scenario,
    SCENARIO_PRIM_CONTAINER,
    is_scenario_valid,
)
from aodt.stage.antenna_reader import PANEL_PRIM_CONTAINER
from aodt.stage.ru_reader import postprocess_update_ru_attr
from aodt.stage.prim_reader import (
    read_prim_or_error,
    PrimContainer,
    recursively_collect_prim_by_rule,
)
from aodt.stage.add_du_ru_ue import add_gpx_ues_to_stage
from aodt.stage.antenna_reader import is_panels_valid


AttrValue: TypeAlias = Union[
    str,
    int,
    float,
    bool,
    List[str],
    List[float],
    List[int],
    List[List[float]],
    List[List[int]],
]


@dataclass
class ConfigUpdateAttr:
    """Configuration for updating prim attributes."""

    ids: Union[List[int], List[str]] = field(
        default_factory=list
    )  # '*' for all, [1,2,3] for ids, ['concrete', 'glass'] for material
    attributes: Dict[str, AttrValue] = field(default_factory=dict)


def construct_config_update_attr(  # type: ignore[explicit-any]
    list_of_dict_for_update: List[Dict[str, Any]],
) -> List[ConfigUpdateAttr] | None:
    """Construct a list of ConfigUpdateAttr from a list of dicts.

    Args:
        list_of_dict_for_update: A list of dicts, with 'ids' and 'attributes'.

    Returns:
        A list of ConfigUpdateAttr, or None if the input is not a list of dicts.
    """
    if not isinstance(list_of_dict_for_update, list):
        logging.error(
            f"'Update' section must be a list of dicts, got {type(list_of_dict_for_update)}"
        )
        return None

    ret_list_of_config_update_attr: List[ConfigUpdateAttr] = []
    for dict_for_update in list_of_dict_for_update:
        try:
            container_per_prim_set: ConfigUpdateAttr = ConfigUpdateAttr(
                **dict_for_update
            )
            if not container_per_prim_set.attributes:  # "attributes: " in YAML file
                continue
            ret_list_of_config_update_attr.append(container_per_prim_set)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Error constructing ConfigUpdateAttr: {e}")
            return None
    return ret_list_of_config_update_attr


# collect attributes that should not be updated to have the same behavior as UI.
# <attr_name>: <reason>
attr_name_cannot_update_all: Dict[str, str] = {
    "aerial:ue:height": "UE height should be updated through 'sim:ue:height' in scenario",
    "radius": "UE radius should be updated through 'sim:ue:radius' in scenario",
    "height": "UE height should be updated through 'sim:ue:height' in scenario",
}
attr_name_cannot_update_ru: Dict[str, str] = {
    "xformOp:rotateXYZ": "'xformOp:rotateXYZ' should be updated from tilt/azimuth",
}
attr_name_cannot_update_spawn_zone: Dict[str, str] = {
    "points": (
        "'points' should be updated through 'xformOp:translate' and 'xformOp:scale'."
    ),
}
attr_name_cannot_update_ue: Dict[str, str] = {
    "xformOp:translate": "'xformOp:translate' for UE cannot be updated directly.",
    "xformOp:rotateXYZ": "'xformOp:rotateXYZ' should be updated from tilt/azimuth",
    "aerial:ue:waypoints": "'aerial:ue:waypoints' should be set in 'add' section.",
}


def _check_attr_name_allowed_to_update(prim_path: str, attr_name: str) -> bool:
    """Check if the attribute name is allowed to be updated."""
    if attr_name in attr_name_cannot_update_all:
        logging.error(
            f"Attribute '{attr_name}' is not allowed to be updated for {prim_path}. "
            f"Reason: {attr_name_cannot_update_all[attr_name]}"
        )
        return False
    # additional checks for UE prims
    if prim_path.startswith("/UEs"):
        if attr_name in attr_name_cannot_update_ue:
            logging.error(
                f"Attribute '{attr_name}' is not allowed to be updated for {prim_path}. "
                f"Reason: {attr_name_cannot_update_ue[attr_name]}"
            )
            return False
    if prim_path.startswith("/World/spawn_zone"):
        if attr_name in attr_name_cannot_update_spawn_zone:
            logging.error(
                f"Attribute '{attr_name}' is not allowed to be updated for {prim_path}. "
                f"Reason: {attr_name_cannot_update_spawn_zone[attr_name]}"
            )
            return False
    if prim_path.startswith("/RUs"):
        if attr_name in attr_name_cannot_update_ru:
            logging.error(
                f"Attribute '{attr_name}' is not allowed to be updated for {prim_path}. "
                f"Reason: {attr_name_cannot_update_ru[attr_name]}"
            )
            return False
    return True


def _get_prims_to_update(
    stage: Usd.Stage, prim_folder: str, target_ids: Union[List[str], List[int]]
) -> List[Usd.Prim]:
    """Get all leaf prims to update."""
    folder_prim = stage.GetPrimAtPath(prim_folder)
    if not folder_prim.IsValid():
        logging.warning(f"Prim {prim_folder} is not valid, skipped all prims under it.")
        return []

    prim_ret: List[Usd.Prim] = []  # list of prims to return for updating

    if prim_folder in ["/Scenario", "/World/spawn_zone"]:
        prim_ret = [folder_prim]
    elif prim_folder in ["/RUs", "/UEs", "/DUs", "/Panels"]:
        if "*" in target_ids[:1]:  # '*' for all
            prim_ret = list(folder_prim.GetChildren())
        else:
            # update specific prims
            prim_name = prim_folder.strip("/")[:-1].lower()  # e.g., 'ru' from '/RUs'
            n_digits = (
                2 if prim_name == "panel" else 4
            )  # RU id has 2 digits, UE id has 4 digits
            prim_ret = [
                stage.GetPrimAtPath(
                    f"{prim_folder}/{prim_name}_{target_id:0{n_digits}d}"
                )
                for target_id in target_ids
            ]
    elif prim_folder in [
        "/World/buildings",
        "/World/buildings/exterior",
        "/World/buildings/interior",
    ]:
        if "*" in target_ids[:1]:  # '*' for all
            prims_bldg = list(folder_prim.GetChildren())
        else:
            prims_bldg = [
                stage.GetPrimAtPath(f"{prim_folder}/{target_id}")
                for target_id in target_ids
            ]
        prim_ret = [
            prim
            for prim in prims_bldg
            if prim.IsValid()
            and prim.IsA(UsdGeom.Mesh)
            and prim.HasAttribute("AerialRFMesh")
        ]
    elif prim_folder == "/Materials":
        prims_materials: Optional[List[Usd.Prim]] = recursively_collect_prim_by_rule(
            prim_start=folder_prim,
            collect_rule=lambda prim: prim.HasAttribute("k_xpol"),
        )
        if prims_materials is None:
            logging.error(f"Failed to collect prims for {prim_folder}")
            return []
        if "*" in target_ids[:1]:  # '*' for all
            prim_ret = prims_materials
        else:
            # update specific prims
            prim_ret = [
                prim
                for prim in prims_materials
                if prim.GetPath().pathString.split("/")[-1] in target_ids
            ]

    return prim_ret


def _set_attr_value(attr: Usd.Attribute, attr_value: AttrValue) -> None:
    """Set attribute value."""
    if attr.GetNumTimeSamples() > 0:  # time-sampled attr
        if isinstance(attr_value, list):
            for t_idx, attr_value_per_time in enumerate(attr_value):
                attr.Set(attr_value_per_time, t_idx)
        else:
            attr.Set(attr_value, 0)
    else:
        if attr.GetTypeName().cppTypeName in ["GfVec3d", "GfVec3f"]:
            attr.Set(Gf.Vec3f(attr_value))
        else:
            attr.Set(attr_value)


def _update_attr_per_prim_no_postprocess(
    prim: Usd.Prim,
    attrs_per_prim: Dict[str, AttrValue],
    prim_container: Optional[PrimContainer] = None,
) -> int:
    """Update attribute for a prim."""
    if not prim.IsValid():
        logging.error(f"Prim {prim.GetPath()} is not valid.")
        return -1

    for attr_name, attr_value in attrs_per_prim.items():
        if not _check_attr_name_allowed_to_update(prim.GetPath().pathString, attr_name):
            return -1

        attr = prim.GetAttribute(attr_name)
        if not attr.IsValid():
            # Attribute does not exist, try to create it.
            if prim_container and attr_name in prim_container.attrs:
                attr = prim.CreateAttribute(
                    attr_name, prim_container.attrs[attr_name].type
                )
                if not attr.IsValid():
                    logging.error(
                        f"Failed to create attribute '{attr_name}' on prim {prim.GetPath()}."
                    )
                    return -1
            else:
                logging.error(
                    f"Attribute '{attr_name}' is not valid for prim {prim.GetPath()}."
                )
                return -1

        try:
            _set_attr_value(attr, attr_value)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(
                f"Failed to set attribute '{attr_name}' on prim {prim.GetPath()}: {e}"
            )
            return -1

    return 0


def _update_attr_per_ru_prim(
    prim: Usd.Prim,
    attrs_per_prim: Dict[str, AttrValue],
    prim_container: Optional[PrimContainer] = None,
) -> int:
    """Update attribute for a RU prim."""
    old_ru_height = prim.GetAttribute("aerial:gnb:height").Get()

    if _update_attr_per_prim_no_postprocess(prim, attrs_per_prim, prim_container) != 0:
        logging.error(f"Failed to update attributes for {prim.GetPath()}")
        return -1

    if (
        postprocess_update_ru_attr(prim, list(attrs_per_prim.keys()), old_ru_height)
        != 0
    ):
        logging.error(
            f"Failed to postprocess update RU attributes for {prim.GetPath()}"
        )
        return -1

    return 0


def _update_attr_per_scenario_prim(
    prim: Usd.Prim,
    attrs_per_prim: Dict[str, AttrValue],
    prim_container: Optional[PrimContainer] = None,
) -> int:
    """Update attribute for a scenario prim."""
    if (
        _update_attr_per_prim_no_postprocess(
            prim, attrs_per_prim, prim_container=prim_container
        )
        != 0
    ):
        logging.error(f"Failed to update attributes for {prim.GetPath()}")
        return -1

    if "sim:ue:gpx_file_paths" in attrs_per_prim:
        ret = add_gpx_ues_to_stage(prim.GetStage())
        if ret != 0:
            logging.error("Failed to add GPX UEs to stage.")
            return -1

    if update_ue_ru_from_scenario(prim.GetStage(), list(attrs_per_prim.keys())) != 0:
        logging.error(f"Failed to update UE and RU from scenario for {prim.GetPath()}")
        return -1

    return 0


def update_attr_per_attr_group(  # noqa: C901
    stage: Usd.Stage, folder: str, config_update_attr: ConfigUpdateAttr
) -> int:
    """Update attributes for prims with the same updating policy."""
    target_ids = (
        config_update_attr.ids
    )  # ['*'] for all, [1,2,3] for ids, ['concrete', 'glass'] for material
    attrs_per_prim = config_update_attr.attributes

    try:
        prims_to_update = _get_prims_to_update(
            stage=stage, prim_folder=folder, target_ids=target_ids
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to get prims to update for {folder}: {e}")
        return -1

    if folder == "/RUs":
        prim_container = None
        func_update_attr_per_prim = _update_attr_per_ru_prim
    elif folder == "/Scenario":
        prim_container = SCENARIO_PRIM_CONTAINER
        func_update_attr_per_prim = _update_attr_per_scenario_prim
    elif folder == "/Panels":
        prim_container = PANEL_PRIM_CONTAINER
        func_update_attr_per_prim = _update_attr_per_prim_no_postprocess
    else:
        prim_container = None
        func_update_attr_per_prim = _update_attr_per_prim_no_postprocess

    # update each attribute in attrs for each prim in prims_to_update
    for prim in prims_to_update:
        if not prim.IsValid():
            logging.error(
                f"Prims for {folder} are not valid. Make sure the prims have been created."
            )
            return -1

        if func_update_attr_per_prim(prim, attrs_per_prim, prim_container) != 0:
            logging.error(f"Failed to update attributes for {prim.GetPath()}")
            return -1

    return 0


def _is_carrier_freq_compatible_ru_du_panel(
    ru: Usd.Prim, du_prim: Usd.Prim, panel_prim: Usd.Prim
) -> bool:
    """Check if RU, DU, and Panel carrier frequencies are consistent."""
    ru_carrier_freq, ret = read_prim_or_error(
        ru, "aerial:gnb:carrier_freq", dtype=float
    )
    if ret != 0:
        logging.error(f"Failed to read 'aerial:gnb:carrier_freq' from {ru.GetPath()}")
        return False
    du_carrier_freq, ret = read_prim_or_error(
        du_prim, "aerial:du:reference_freq", dtype=float
    )
    if ret != 0:
        logging.error(
            f"Failed to read 'aerial:du:reference_freq' from {du_prim.GetPath()}"
        )
        return False
    panel_carrier_freq, ret = read_prim_or_error(
        panel_prim, "aerial:panel:reference_freq", dtype=float
    )
    if ret != 0:
        logging.error(
            f"Failed to read 'aerial:panel:reference_freq' from {panel_prim.GetPath()}"
        )
        return False
    if not isclose(ru_carrier_freq, du_carrier_freq) or not isclose(
        ru_carrier_freq, panel_carrier_freq
    ):
        logging.error(
            f"RU {ru.GetPath()} carrier frequency ({ru_carrier_freq}) does not match "
            f"DU {du_prim.GetPath()} ({du_carrier_freq}) "
            f"or Panel {panel_prim.GetPath()} ({panel_carrier_freq})."
        )
        return False

    return True


def _is_num_ant_compatible_du_panel(du_prim: Usd.Prim, panel_prim: Usd.Prim) -> bool:
    """Check if DU and Panel number of antenna elements are consistent."""
    du_n_ant, ret = read_prim_or_error(du_prim, "aerial:du:num_antennas", dtype=int)
    if ret != 0:
        logging.error(
            f"Failed to read 'aerial:du:num_antennas' from {du_prim.GetPath()}"
        )
        return False

    panel_antenna_elements, ret = read_prim_or_error(
        panel_prim, "aerial:panel:antenna_elements", dtype=list
    )
    if ret != 0:
        logging.error(
            f"Failed to read 'aerial:panel:num_antenna_elements' from {panel_prim.GetPath()}"
        )
        return False

    if du_n_ant != len(panel_antenna_elements):
        logging.error(
            f"DU {du_prim.GetPath()} has {du_n_ant} antenna elements, "
            f"but Panel {panel_prim.GetPath()} has {len(panel_antenna_elements)}."
        )
        return False

    return True


def _get_ru_panel_for_ru(
    ru: Usd.Prim,
) -> Tuple[Usd.Prim, Usd.Prim] | None:
    """Get DU and Panel prims for a given RU prim."""
    stage = ru.GetStage()

    du_id, ret = read_prim_or_error(ru, "aerial:gnb:du_id", dtype=int)
    if ret != 0:
        logging.error(f"Failed to read 'aerial:gnb:du_id' from {ru.GetPath()}")
        return None

    du_prim = stage.GetPrimAtPath(f"/DUs/du_{du_id:04d}")
    if not du_prim.IsValid():
        logging.error(
            f"DU prim ({du_prim.GetPath()}) for RU {ru.GetPath()} is not valid."
        )
        return None

    panel_type, ret = read_prim_or_error(ru, "aerial:gnb:panel_type", dtype=str)
    if ret != 0:
        logging.error(f"Failed to read 'aerial:gnb:panel_type' from {ru.GetPath()}")
        return None

    panel_prim = stage.GetPrimAtPath(f"/Panels/{panel_type}")
    if not panel_prim.IsValid():
        logging.error(
            f"Panel prim ({panel_prim.GetPath()}) for RU {ru.GetPath()} is not valid."
        )
        return None

    return (du_prim, panel_prim)


# pylint: disable-next=too-many-return-statements
def _is_ru_du_compatible(stage: Usd.Stage) -> bool:
    """Check if the RU and DU are compatible."""
    logging.debug("Checking if RU and DU are compatible...")

    rus_container = stage.GetPrimAtPath("/RUs")
    if not rus_container.IsValid():
        logging.error("'/RUs' prim is not valid.")
        return False

    rus = rus_container.GetChildren()
    if len(rus) == 0:
        logging.error("Expect at least one RU under '/RUs'.")
        return False

    for ru in rus:
        if not ru.IsValid():
            logging.error(f"RU prim {ru.GetPath()} is not valid.")
            return False

        prims = _get_ru_panel_for_ru(ru)
        if prims is None:
            logging.error(f"Failed to get DU and Panel for RU {ru.GetPath()}.")
            return False
        du_prim, panel_prim = prims

        if not _is_carrier_freq_compatible_ru_du_panel(ru, du_prim, panel_prim):
            logging.error(
                f"RU {ru.GetPath()} has incompatible carrier frequency with \n"
                f"DU {du_prim.GetPath()}, and\n"
                f"Panel {panel_prim.GetPath()}."
            )
            return False

        if not _is_num_ant_compatible_du_panel(du_prim, panel_prim):
            logging.error(
                f"RU {ru.GetPath()} has incompatible number of antennas with \n"
                f"DU {du_prim.GetPath()}, and\n"
                f"Panel {panel_prim.GetPath()}."
            )
            return False

    return True


def _delete_tmp_prims(stage: Usd.Stage) -> None:
    """Delete the temporary prims."""
    prim_paths_to_delete = ["/DUs/du_0000", "/RUs/ru_0000", "/UEs/ue_0000"]
    for prim_path in prim_paths_to_delete:
        if not stage.GetPrimAtPath(prim_path).IsValid():
            continue
        if not stage.RemovePrim(prim_path):
            logging.warning(f"Failed to delete temporary prim '{prim_path}'.")


def _check_deployment_empty(stage: Usd.Stage) -> bool:
    """Check if the deployment is empty. Must be called after `is_scenario_valid`."""
    errors = ""
    try:
        if len(stage.GetPrimAtPath("/DUs").GetChildren()) == 0:
            errors += "No DU prims under '/DUs'.\n"
        if len(stage.GetPrimAtPath("/RUs").GetChildren()) == 0:
            errors += "No RU prims under '/RUs'.\n"
        if len(stage.GetPrimAtPath("/UEs").GetChildren()) == 0:
            # No need to check scenario prim after is_scenario_valid()
            n_procedural_ues = (
                stage.GetPrimAtPath("/Scenario")
                .GetAttribute("sim:num_procedural_ues")
                .Get()
            )
            if n_procedural_ues == 0:
                errors += "No UE prims under '/UEs' and no procedural UE in scenario.\n"
            logging.debug(
                f"No manual UE added, with {n_procedural_ues} procedural UE in scenario."
            )
    except Exception as e:  # pylint: disable=broad-exception-caught
        errors += f"Failed to check deployment empty: {e}\n"

    if errors:
        logging.error(errors)
        return False
    return True


def is_stage_valid(stage: Usd.Stage) -> bool:
    """Check if the stage is valid and consistent."""
    logging.info("Checking if stage is valid...")

    _delete_tmp_prims(stage)

    if not is_scenario_valid(stage):
        logging.error("Scenario is not valid.")
        return False

    if not _check_deployment_empty(stage):
        logging.error("Deployment is invalid due to empty DU, RU, or UE.")
        return False

    if not is_panels_valid(stage):
        logging.error("Panels are not valid.")
        return False

    if not _is_ru_du_compatible(stage):
        logging.error("RU and DU are not compatible.")
        return False

    return True

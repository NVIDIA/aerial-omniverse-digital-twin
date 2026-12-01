# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functionality to create database content from scratch."""

import logging
from typing import Dict, Union
from pxr import Usd
from aodt.stage.db_reader import (
    save_stage_to_db,
    AssetInfoContainer,
)
from aodt.stage.scenario_reader import (
    update_ue_ru_from_scenario,
    SCENARIO_PRIM_CONTAINER,
)
from aodt.stage.ru_reader import postprocess_update_ru_attr
from aodt.stage.prim_reader import (
    PrimContainer,
    create_prim_in_stage_from_prim_container,
    create_prim_in_stage_from_usda,
)
from aodt.stage.antenna_reader import PANEL_PRIM_CONTAINER
from aodt.database import DBSettings  # type: ignore[attr-defined]


def _post_process_scenario(stage: Usd.Stage) -> int:
    """Post-process the scenario to have a valid simulation setup."""
    scenario = stage.GetPrimAtPath("/Scenario")
    scenario.GetAttribute("sim:gnb:panel_type").Set(
        "panel_02"
    )  # To guarantee the default panel type exists under /Panels
    scenario.GetAttribute("sim:ue:panel_type").Set(
        "panel_01"
    )  # To guarantee the default panel type exists under /Panels

    ues = stage.GetPrimAtPath("/UEs")
    if ues.IsValid() and len(ues.GetChildren()) > 0:
        attr = stage.GetPrimAtPath("/Scenario").GetAttribute("sim:num_users")
        attr.Set(len(ues.GetChildren()))
    else:
        logging.error(
            "No UEs found in the stage during post-processing scenario. "
            "At least one UE is required."
        )
        return -1

    return 0


def _post_process_du(stage: Usd.Stage) -> int:
    """Post-process the DUs to have a valid simulation setup."""
    try:  # catch any exception due to invalid prim or attribute
        panel_for_ru = stage.GetPrimAtPath("/Panels/panel_02")
        carrier_freq = panel_for_ru.GetAttribute("aerial:panel:reference_freq").Get()
        n_vert = panel_for_ru.GetAttribute("aerial:panel:num_vertical_elements").Get()
        n_horiz = panel_for_ru.GetAttribute(
            "aerial:panel:num_horizontal_elements"
        ).Get()
        n_pol = (
            2 if panel_for_ru.GetAttribute("aerial:panel:dual_polarized").Get() else 1
        )
        n_antennas = n_vert * n_horiz * n_pol

        for du in stage.GetPrimAtPath("/DUs").GetChildren():
            # du id consistent with the path name
            du_id = int(du.GetPath().pathString.split("_")[-1])
            du.GetAttribute("aerial:du:id").Set(du_id)
            # make sure DU and panel have consistent settings
            du.GetAttribute("aerial:du:reference_freq").Set(carrier_freq)
            du.GetAttribute("aerial:du:num_antennas").Set(n_antennas)

        return 0
    except (AttributeError, RuntimeError, ValueError, TypeError, IndexError) as e:
        logging.error(f"Failed to post-process DUs: {e}")
        return -1


def _post_process_ru(stage: Usd.Stage) -> int:
    """Post-process the RUs to have a valid simulation setup."""
    for ru in stage.GetPrimAtPath("/RUs").GetChildren():
        try:
            ru_id = int(ru.GetPath().pathString.split("_")[-1])
            ru.GetAttribute("aerial:gnb:cell_id").Set(
                ru_id
            )  # do not create for users, raise error to warn the issue with the asset file
            ru.GetAttribute("aerial:gnb:du_id").Set(1)
            ru.GetAttribute("aerial:gnb:panel_type").Set("panel_02")
        except (AttributeError, RuntimeError, ValueError, TypeError, IndexError) as e:
            logging.error(
                f"Failed to set 'aerial:gnb:cell_id' or 'aerial:gnb:du_id' for RU: "
                f"{ru.GetPath()}. Error: {e}"
            )
            return -1
        attr_name_list = [
            "aerial:gnb:mech_azimuth",
            "aerial:gnb:mech_tilt",
            "aerial:gnb:height",
        ]
        for attr_name in attr_name_list:
            if not ru.GetAttribute(attr_name).IsValid():
                logging.error(
                    f"'{attr_name}' is not available for RU. "
                    "Please check the asset file."
                )
                return -1

        # remove 'aerial:gnb:height', calibrate rotate by azimuth and tilt
        attr_name_list.pop()
        if postprocess_update_ru_attr(ru, attr_name_list, 10.0) != 0:
            logging.error(f"Failed to post-process RU: {ru.GetPath()}")
            return -1

    return 0


def _post_process_ue(stage: Usd.Stage) -> int:
    """Post-process the UEs to have a valid simulation setup."""
    for ue in stage.GetPrimAtPath("/UEs").GetChildren():
        try:
            ue_id = int(ue.GetPath().pathString.split("_")[-1])
            ue.GetAttribute("aerial:ue:user_id").Set(ue_id)
            ue.GetAttribute("aerial:ue:panel_type").Set("panel_01")
        except (AttributeError, RuntimeError, ValueError, TypeError, IndexError) as e:
            logging.error(
                f"Failed to set the following attributes for '{ue.GetPath()}': "
                "'aerial:ue:user_id', "
                f"'aerial:ue:panel_type': {e}"
            )
            return -1
    return 0


def _post_process_stage_create(stage: Usd.Stage) -> int:
    """Post-process the stage to have a valid simulation."""
    if _post_process_scenario(stage) != 0:
        return -1
    if _post_process_du(stage) != 0:
        return -1
    if _post_process_ru(stage) != 0:
        return -1
    if _post_process_ue(stage) != 0:
        return -1

    return update_ue_ru_from_scenario(stage=stage)


def reset_db_content(dbs: DBSettings, asset_info: AssetInfoContainer) -> int:
    """Create a new db_content with 1 RU, 1 DU, 1 UE, 2 panels, and 1 scenario.

    This function needs to guarantee a compatible simulation setup to replay.

    Args:
        dbs: DBSettings
        asset_info: AssetInfoContainer

    Returns:
        int: 0 on success, -1 on failure
    """
    # ignore vehicle asset path, not used in reset_db_content. The vehicle asset path
    # is used in create_init_scatterer_prim after mobility handler. This function only
    # creates a standard db_content with no scatterers.
    if (
        not asset_info.ru_asset_path
        or not asset_info.du_asset_path
        or not asset_info.ue_asset_path
        or not asset_info.material_asset_path
    ):
        logging.error(
            "Some asset settings were empty to refresh the db_content\n"
            f"\tru_asset_path: {asset_info.ru_asset_path}\n"
            f"\tdu_asset_path: {asset_info.du_asset_path}\n"
            f"\tue_asset_path: {asset_info.ue_asset_path}\n"
            f"\tmaterial_asset_path: {asset_info.material_asset_path}\n"
        )
        return -1

    stage = Usd.Stage.CreateInMemory()  # no need to open the scene_url

    logging.debug(
        "Create a new db_content with the following assets:\n"
        f"du: {asset_info.du_asset_path}\n"
        f"ru: {asset_info.ru_asset_path}\n"
        f"ue: {asset_info.ue_asset_path}\n"
        f"material: {asset_info.material_asset_path}"
    )
    map_primpath_to_source: Dict[str, Union[str, PrimContainer]] = {
        "/Scenario": SCENARIO_PRIM_CONTAINER,
        "/Panels/panel_01": PANEL_PRIM_CONTAINER,
        "/Panels/panel_02": PANEL_PRIM_CONTAINER,
        "/DUs/du_0000": asset_info.du_asset_path,  # id=0000 as a temporary template
        "/RUs/ru_0000": asset_info.ru_asset_path,
        "/UEs/ue_0000": asset_info.ue_asset_path,
        "/Materials/standard": asset_info.material_asset_path,
    }

    for prim_path, prim_source in map_primpath_to_source.items():
        if isinstance(prim_source, PrimContainer):
            prim = create_prim_in_stage_from_prim_container(
                stage=stage, prim_path=prim_path, prim_container=prim_source
            )
        else:
            prim = create_prim_in_stage_from_usda(
                stage=stage, prim_path=prim_path, asset_path=prim_source
            )
        if prim is None:
            return -1

    if _post_process_stage_create(stage=stage) != 0:
        logging.error("Failed to post-process stage")
        return -1

    if save_stage_to_db(db=dbs, stage=stage, num_check_saved=5) != 0:
        logging.error("Failed to save stage to created database")
        return -1

    return 0

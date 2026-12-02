# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DU stage read functionality."""

from typing import Tuple, List
import logging
from pxr import Usd, Sdf, Gf
from aodt.stage.prim_reader import read_prim_or_error
from aodt.utils import Float3  # type: ignore[attr-defined]
from aodt.database import DUInfo, DUInfoMap  # type: ignore[attr-defined]


# pylint: disable-next=too-many-return-statements
def read_stage_du_info(stage: Usd.Stage, du_path: Sdf.Path) -> Tuple[DUInfo, int]:
    """
    Get DU info from USD stage at specified path.

    Args:
        stage (Usd.Stage): The USD stage from which to read the DU information.
        du_path (Sdf.Path): The path of the DU prim in the USD stage.

    Returns:
        Tuple[DUInfo, int]: A tuple containing:
            - DUInfo: A populated `DUInfo` instance if successful.
            - int: An error code, where `0` indicates success and `< 0` indicates failure
    """
    du_info = DUInfo()

    # Get prim at path
    node = stage.GetPrimAtPath(du_path)

    # Read ID
    id_res = read_prim_or_error(node, "aerial:du:id", int)
    if id_res[1] != 0:
        return du_info, -1

    du_info.id = id_res[0]

    # Read subcarrier spacing
    subcarrier_spacing_res = read_prim_or_error(
        node, "aerial:du:subcarrier_spacing", float
    )
    if subcarrier_spacing_res[1] != 0:
        return du_info, -2
    du_info.subcarrier_spacing_hz = (
        subcarrier_spacing_res[0] * 1000.0
    )  # convert kHz to Hz

    # Read FFT size
    fft_size_res = read_prim_or_error(node, "aerial:du:fft_size", int)
    if fft_size_res[1] != 0:
        return du_info, -3
    du_info.fft_size = fft_size_res[0]

    # Read number of antennas
    num_antennas_res = read_prim_or_error(node, "aerial:du:num_antennas", int)
    if num_antennas_res[1] != 0:
        return du_info, -4
    du_info.num_antennas = num_antennas_res[0]

    # Read center/reference frequency
    reference_freq_res = read_prim_or_error(node, "aerial:du:reference_freq", float)
    if reference_freq_res[1] != 0:
        return du_info, -5
    du_info.reference_freq = reference_freq_res[0]

    # Read max channel bandwidth
    max_channel_bandwidth_res = read_prim_or_error(
        node, "aerial:du:max_channel_bandwidth", float
    )
    if max_channel_bandwidth_res[1] != 0:
        return du_info, -6
    du_info.max_channel_bandwidth = max_channel_bandwidth_res[0]

    # Read translation (center position)
    translate_attr = node.GetAttribute("xformOp:translate")
    if not translate_attr or not translate_attr.HasValue():
        logging.error(
            f"Could not read attribute 'xformOp:translate' from {node.GetName()}"
        )
        return du_info, -7

    translation = translate_attr.Get()  # Directly get the float3 value
    if not isinstance(translation, Gf.Vec3d):
        return du_info, -8

    du_info.center = Float3(
        float(translation[0]), float(translation[1]), float(translation[2])
    )

    return du_info, 0


def read_scs_from_stage(stage: Usd.Stage) -> float:
    """
    Get subcarrier spacing from USD stage.

    Args:
        stage (Usd.Stage): USD stage reference

    Returns:
        float: Subcarrier spacing in kHz
    """
    scs_khz = 0.0
    warn = False

    # Get all children of the /DUs prim
    dus_prim = stage.GetPrimAtPath("/DUs")
    if not dus_prim or not dus_prim.IsValid():
        logging.warning(
            "Did not find DU with valid subcarrier spacing so defaulting to 30khz"
        )
        return 30.0

    for du in dus_prim.GetChildren():
        this_scs_khz = 0.0

        # Get the subcarrier spacing attribute
        scs_attr = du.GetAttribute("aerial:du:subcarrier_spacing")
        if scs_attr and scs_attr.Get() is not None:
            this_scs_khz = scs_attr.Get()

            if this_scs_khz > 0:
                if scs_khz > 0.0 and scs_khz != this_scs_khz:
                    warn = True
                    logging.warning(
                        f"{du.GetName()} has different subcarrier spacing than others "
                        f"({this_scs_khz}khz != {scs_khz}khz)"
                    )
                scs_khz = max(this_scs_khz, scs_khz)

    if scs_khz == 0.0:
        scs_khz = 30
        logging.warning(
            "Did not find DU with valid subcarrier spacing so defaulting to 30khz"
        )

    if warn:
        logging.warning(
            f"Found different DU subcarrier spacings so using max {scs_khz}khz"
        )

    return scs_khz


def fill_du_info_map(stage: Usd.Stage, du_ids: List[int]) -> Tuple[DUInfoMap, int]:
    """
    Process DUs from a given stage and return a mapping of DU info.

    Args:
        stage: The USD stage to process

    Returns:
        Tuple containing:
        - Dictionary mapping DU IDs to DU info
        - Error code (0 for success, non-zero for failure)
    """
    du_info_map = DUInfoMap()

    dus_prim = stage.GetPrimAtPath("/DUs")
    if not dus_prim or not dus_prim.IsValid():
        logging.error("Could not find valid /DUs path in stage")
        return None, -1

    for node in dus_prim.GetChildren():
        du_info, ret = read_stage_du_info(stage, node.GetPath())
        if ret != 0:
            logging.error("Error in get_stage_du_info")
            return None, -1

        du_info_map[du_info.id] = du_info

    for i, du_id in enumerate(du_ids):
        if du_id not in du_info_map:
            logging.error(f"DU ID {du_id} was not found in stage")
            return du_info_map, -1

        du_info_map[du_id].ru_info_indices.append(i)  # i is index in tx_info list

    return du_info_map, 0

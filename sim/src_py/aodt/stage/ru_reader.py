# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RU stage read functionality."""

import logging
from typing import Tuple, Optional, List
import math
import numpy as np
from pxr import Usd, Gf, UsdGeom
from aodt.stage.prim_reader import read_prim_or_error, read_optional_attribute
from aodt.stage.du_reader import read_stage_du_info
from aodt.emsolver import TXInfo, Matrix4x4, AntennaPanel  # type: ignore[attr-defined]
from aodt.utils import Float3, Float3Vec, IntPairVec  # type: ignore[attr-defined]
from aodt.database import RUDUInfoMap, RUDUInfo  # type: ignore[attr-defined]


def calculate_antenna_positions(
    panel: AntennaPanel, meters_per_unit: float
) -> Tuple[Float3Vec, IntPairVec]:
    """Calculate positions of horizontal and vertical antenna elements.

    Args:
        panel: The AntennaPanel used to compute the element positions.
        meters_per_unit: Conversion from stage units to meters.

    Returns:
        A tuple containing the antenna (x, y, z) positions and
        the antenna (h, z) element indices.
    """
    antenna_positions = Float3Vec()
    antennas_ij = IntPairVec()
    scale_loc = 0.01 / meters_per_unit  # spacing in cm, scale to unit

    for i in range(panel.num_loc_antenna_horz):
        loc_i = (
            -(panel.num_loc_antenna_horz - 1) / 2.0 * panel.antenna_spacing_horz
            + i * panel.antenna_spacing_horz
        )

        for j in range(panel.num_loc_antenna_vert):
            loc_j = (
                -(panel.num_loc_antenna_vert - 1) / 2.0 * panel.antenna_spacing_vert
                + j * panel.antenna_spacing_vert
            )

            antenna_positions.append(Float3(0.0, loc_i * scale_loc, loc_j * scale_loc))
            antennas_ij.append((i, j))

    return antenna_positions, antennas_ij


def apply_rotation(xform: Matrix4x4, pos: Float3) -> Float3:
    """Apply the rotation matrix to a point.  Returns the rotated point."""
    return Float3(
        xform.m[0][0] * pos.x
        + xform.m[0][1] * pos.y
        + xform.m[0][2] * pos.z
        + xform.m[0][3],
        xform.m[1][0] * pos.x
        + xform.m[1][1] * pos.y
        + xform.m[1][2] * pos.z
        + xform.m[1][3],
        xform.m[2][0] * pos.x
        + xform.m[2][1] * pos.y
        + xform.m[2][2] * pos.z
        + xform.m[2][3],
    )


# pylint: disable-next=too-many-positional-arguments, too-many-arguments
def build_ru_info(
    tx_translation: Float3,
    tx_panel: AntennaPanel,
    tx_id: int,
    panel_id: int,
    height_from_cylinder_base_m: float,
    mech_azimuth_deg: float,
    mech_tilt_deg: float,
    subcarrier_spacing_hz: float,
    fft_size: int,
    radiated_power_w: float,
    meters_per_unit: float,
) -> Tuple[Optional[TXInfo], int]:
    """
    Build an RU object for an antenna panel with specified configuration.

    Args:
        tx_translation: (x, y, z) of the RU prim's translation in stage units: the
            centre of the RU cylinder, half the height above the mounting surface.
        tx_panel: AntennaPanel object containing the antenna array configuration including
            number of elements, spacing, and polarization settings.
        tx_id: Unique identifier for this transmitter.
        panel_id: Identifier for the antenna panel configuration being used.
        height_from_cylinder_base_m: Distance in meters from the base of the mounting cylinder
            (the mounting surface) to the antenna panel centroid.
        mech_azimuth_deg: Mechanical azimuth angle in degrees.
        mech_tilt_deg: Mechanical tilt angle in degrees.
        subcarrier_spacing_hz: Frequency spacing between subcarriers in Hz.
        fft_size: FFT size used for frequency domain transformations.
        radiated_power_w: Transmitted power in W.
        meters_per_unit: Conversion between meters and stage units.

    Returns:
        A tuple containing:
        - TXInfo object with the complete transmitter configuration if successful, None if failed
        - Integer error code: 0 for success, < 0 for failure.
    """
    mech_azimuth_rads = math.radians(mech_azimuth_deg)
    mech_tilt_rads = math.radians(mech_tilt_deg)

    cos_alpha = math.cos(mech_azimuth_rads)
    sin_alpha = math.sin(mech_azimuth_rads)
    cos_beta = math.cos(mech_tilt_rads)
    sin_beta = math.sin(mech_tilt_rads)

    # (1) translation[2] is at center of RU cylinder/prim
    # (2) height_from_cylinder_base is in meters
    # (3) height_from_cylinder_center is half the height of the RU cylinder
    # (4) tx_center_z is calculating the center of the antenna panel, not the RU
    # cylinder (5) the antenna panel is at the top of the RU cylinder, where the
    # rays originate from
    height_from_cylinder_center = height_from_cylinder_base_m / 2.0 / meters_per_unit
    tx_center_z = tx_translation.z + height_from_cylinder_center

    xform = Matrix4x4()
    xform.m = np.array(
        [
            [cos_alpha * cos_beta, -sin_alpha, cos_alpha * sin_beta, tx_translation.x],
            [sin_alpha * cos_beta, cos_alpha, sin_alpha * sin_beta, tx_translation.y],
            [-sin_beta, 0.0, cos_beta, tx_center_z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    txi = TXInfo()
    txi.tx_center = Float3(tx_translation.x, tx_translation.y, tx_center_z)
    txi.t_tx = xform
    txi.tx_id = tx_id

    txi.panel_id.append(panel_id)
    txi.height = height_from_cylinder_base_m
    txi.mech_azimuth_deg = mech_azimuth_deg
    txi.mech_tilt_deg = mech_tilt_deg
    txi.carrier_freq = tx_panel.reference_freq
    txi.subcarrier_spacing_hz = subcarrier_spacing_hz
    txi.fft_size = fft_size
    txi.radiated_power_w = radiated_power_w
    txi.antenna_names = tx_panel.antenna_names
    txi.antenna_pattern_indices = tx_panel.antenna_pattern_indices
    txi.num_loc_antenna_horz = tx_panel.num_loc_antenna_horz
    txi.num_loc_antenna_vert = tx_panel.num_loc_antenna_vert

    # In AODT 1.6.0, we removed the restriction on the maximum number of RU antennas.

    antenna_positions, antennas_ij = calculate_antenna_positions(
        tx_panel, meters_per_unit
    )

    transformed_antennas = Float3Vec()
    for pos in antenna_positions:
        transformed = apply_rotation(xform, pos)
        transformed_antennas.append(transformed)

    txi.antenna_rotation_angles.append(
        Float3(
            tx_panel.antenna_roll_angle_first_polz, mech_tilt_rads, mech_azimuth_rads
        )
    )

    txi.dual_polarized_antenna = tx_panel.dual_polarized
    if tx_panel.dual_polarized:
        txi.antenna_rotation_angles.append(
            Float3(
                tx_panel.antenna_roll_angle_second_polz,
                mech_tilt_rads,
                mech_azimuth_rads,
            )
        )

    txi.loc_antenna = transformed_antennas
    txi.ij_antenna = antennas_ij

    return txi, 0


def panel_name_to_index(target_panel_name: str, panels: List[AntennaPanel]) -> int:
    """
    Find the index of a panel by its name in a list of antenna panels.

    Args:
        target_panel_name: The name of the panel to find
        panels: List of antenna panels to search

    Returns:
        The index of the panel if found, -1 if not found
    """
    try:
        return next(
            i for i, panel in enumerate(panels) if panel.panel_name == target_panel_name
        )
    except StopIteration:
        logging.error(
            f"Did not find panel name: {target_panel_name} in list of antenna panels. "
            "Check your panels and UE/RU panel assignments."
        )
        return -1


def _get_fft_params_from_du_info(
    node: Usd.Prim, stage: Usd.Stage, du_id: int, existing_tx_info: List[TXInfo]
) -> Tuple[float, int, int]:
    """
    Process DU info and return subcarrier spacing and FFT size.

    Returns:
        Tuple of (subcarrier_spacing_hz, fft_size, error_code)
    """
    du_info, ret = read_stage_du_info(stage, f"/DUs/du_{du_id:04d}")
    if ret != 0:
        logging.error("error in read_stage_du_info")
        return 0.0, 0, -1

    subcarrier_spacing_hz = du_info.subcarrier_spacing_hz

    # Check for consistent subcarrier spacing across all RUs
    if len(existing_tx_info) > 0:
        existing_scs = existing_tx_info[0].subcarrier_spacing_hz
        if existing_scs < subcarrier_spacing_hz:
            logging.warning(
                f"Found a larger subcarrier spacing in {node.GetPath()}: "
                f"use it across all RUs, existing_scs_hz={existing_scs}, "
                f"found_scs_hz={subcarrier_spacing_hz}"
            )
            # Update all existing TX infos with new spacing
            for tx_info in existing_tx_info:
                tx_info.subcarrier_spacing_hz = float(subcarrier_spacing_hz)

        elif existing_scs > subcarrier_spacing_hz:
            logging.warning(
                f"The subcarrier spacing set for {node.GetPath()} is smaller than "
                f"the max subcarrier spacing across all RUs: use the max value, "
                f"existing_scs_hz={existing_scs}, found_scs_hz={subcarrier_spacing_hz}"
            )
            subcarrier_spacing_hz = float(existing_scs)

    fft_size = du_info.fft_size
    max_fft_size = 4096
    if fft_size > max_fft_size:
        logging.error(
            f"FFT size ({fft_size}) larger than maximum allowed ({max_fft_size})"
        )
        return 0.0, 0, -1

    return subcarrier_spacing_hz, fft_size, 0


# pylint: disable-next=too-many-return-statements, too-many-branches
def load_deployed_rus(  # noqa: C901
    stage: Usd.Stage, panels: List[AntennaPanel]
) -> Tuple[RUDUInfoMap, List[TXInfo], int]:
    """Load deployed RUs from a stage and return error code, list of TXInfo, RUDUInfoMap."""
    tx_info_list: List[TXInfo] = []
    ru_du_map = RUDUInfoMap()

    for prim in stage.Traverse():
        # skip invisible prims
        visibility = read_optional_attribute(
            prim, "aerialVisibility", "visibility", bool, required=False
        )
        if visibility is not None:
            if not visibility:
                logging.debug(f"invisible so skipping prim {prim.GetName()}")
                continue

        # skip non-ru prims
        is_ru = read_optional_attribute(
            prim, "aerial:gnb:cell_id", "cell_id", int, required=False
        )
        if is_ru is None:
            continue

        tx_id, err = read_prim_or_error(prim, "aerial:gnb:cell_id", int)
        if err != 0:
            return RUDUInfoMap(), [], -1

        du_id, err = read_prim_or_error(prim, "aerial:gnb:du_id", int)
        if err != 0:
            return RUDUInfoMap(), [], -2

        du_manual_assign, err = read_prim_or_error(
            prim, "aerial:gnb:du_manual_assign", bool
        )
        if err != 0:
            return RUDUInfoMap(), [], -3

        subcarrier_spacing_hz, fft_size, err = _get_fft_params_from_du_info(
            prim, stage, du_id, tx_info_list
        )
        if err != 0:
            logging.error("error in get_fft_params_from_du_info")
            return RUDUInfoMap(), [], -4

        radiated_power_dbm, err = read_prim_or_error(
            prim, "aerial:gnb:radiated_power", float
        )
        if err != 0:
            return RUDUInfoMap(), [], -5
        radiated_power_w = math.pow(10.0, 0.1 * (radiated_power_dbm - 30))  # dBm to W

        height_m, err = read_prim_or_error(prim, "aerial:gnb:height", float)
        if err != 0:
            return RUDUInfoMap(), [], -6

        mech_azimuth_deg, err = read_prim_or_error(
            prim, "aerial:gnb:mech_azimuth", float
        )
        if err != 0:
            return RUDUInfoMap(), [], -7

        mech_tilt_deg, err = read_prim_or_error(prim, "aerial:gnb:mech_tilt", float)
        if err != 0:
            return RUDUInfoMap(), [], -8

        panel_type, err = read_prim_or_error(prim, "aerial:gnb:panel_type", str)
        if err != 0:
            return RUDUInfoMap(), [], -9

        panel_id = panel_name_to_index(panel_type, panels)
        if panel_id < 0:
            logging.error(f"Invalid panel type: {panel_type}")
            return RUDUInfoMap(), [], -10

        reference_freq = panels[panel_id].reference_freq
        if -(fft_size / 2) * subcarrier_spacing_hz + reference_freq < 0:
            logging.error(
                f"Invalid frequency configuration fft_size={fft_size}, "
                f"subcarrier_spacing_hz={subcarrier_spacing_hz}, "
                f"panel_reference_freq={reference_freq}"
            )
            return RUDUInfoMap(), [], -11

        trans, err = read_prim_or_error(prim, "xformOp:translate", Gf.Vec3d)
        if err != 0:
            return RUDUInfoMap(), [], -12

        tx_info, err = build_ru_info(
            tx_translation=Float3(trans[0], trans[1], trans[2]),
            tx_panel=panels[panel_id],
            tx_id=tx_id,
            panel_id=panel_id,
            height_from_cylinder_base_m=height_m,
            mech_azimuth_deg=mech_azimuth_deg,
            mech_tilt_deg=mech_tilt_deg,
            subcarrier_spacing_hz=subcarrier_spacing_hz,
            fft_size=fft_size,
            radiated_power_w=radiated_power_w,
            meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
        )
        if tx_info is None or err != 0:
            return RUDUInfoMap(), [], -13

        ru_du_map[tx_id] = RUDUInfo(du_id=du_id, du_manual_assign=du_manual_assign)
        tx_info_list.append(tx_info)

    return ru_du_map, tx_info_list, 0


def _update_scale_translate_from_heigh_ru(
    ru_prim: Usd.Prim, old_height_m: float
) -> int:
    """Update scale and translate if height is updated for RU."""
    stage: Usd.Stage = ru_prim.GetStage()
    stage_unit = UsdGeom.GetStageMetersPerUnit(stage)
    new_height_meters = ru_prim.GetAttribute("aerial:gnb:height").Get()

    default_asset_meters_per_unit = 0.01
    scale_factor = (
        default_asset_meters_per_unit / stage_unit
    )  # get_scale_factor() in UI with 0.01 as default

    scale_attr = ru_prim.GetAttribute("xformOp:scale")
    translate_attr = ru_prim.GetAttribute("xformOp:translate")
    if not scale_attr.IsValid() or not translate_attr.IsValid():
        return -1

    scale_value = scale_attr.Get()
    translate_value = translate_attr.Get()

    # Get the current scale factor for height dimension
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:
        current_height_scale_factor = scale_value[1]
    else:
        current_height_scale_factor = scale_value[2]

    # Recover default_height_meters from current scale and old height
    # current_height_scale_factor = old_height_m / default_height_meters * scale_factor
    # Therefore: default_height_meters = old_height_m * scale_factor / current_height_scale_factor
    default_height_meters = old_height_m * scale_factor / current_height_scale_factor

    # Now use the original logic with the recovered default_height_meters, following UI code
    height_scale_factor = new_height_meters / default_height_meters * scale_factor

    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:
        scale_vec = Gf.Vec3d(scale_value[0], height_scale_factor, scale_value[2])
        current_height = scale_value[1] * default_height_meters / scale_factor
        offset_height = (new_height_meters - current_height) / 2 / stage_unit
        translate_vec = Gf.Vec3d(
            translate_value[0], translate_value[1] + offset_height, translate_value[2]
        )
    else:
        scale_vec = Gf.Vec3d(scale_value[0], scale_value[1], height_scale_factor)
        current_height = scale_value[2] * default_height_meters / scale_factor
        offset_height = (new_height_meters - current_height) / 2 / stage_unit
        translate_vec = Gf.Vec3d(
            translate_value[0], translate_value[1], translate_value[2] + offset_height
        )

    scale_attr.Set(scale_vec)
    translate_attr.Set(translate_vec)

    return 0


def _update_rotate_from_mech_azimuth(ru_prim: Usd.Prim) -> int:
    """Update the rotate attribute of the RU mesh from the mechanical azimuth, copied from UI."""
    mech_azimuth_deg = ru_prim.GetAttribute("aerial:gnb:mech_azimuth").Get()
    rotate_attr = ru_prim.GetAttribute("xformOp:rotateXYZ")
    rotate_vec = rotate_attr.Get()
    if (
        rotate_vec is None
        or mech_azimuth_deg is None
        or math.isclose(rotate_vec[2], mech_azimuth_deg)
    ):
        return 0
    rotate_attr.Set(Gf.Vec3f(rotate_vec[0], rotate_vec[1], mech_azimuth_deg))
    return 0


def _update_rotate_from_mech_tilt(ru_prim: Usd.Prim) -> int:
    """Update the rotate attribute of the RU mesh from the mechanical tilt, copied from UI."""
    mech_tilt_deg = ru_prim.GetAttribute("aerial:gnb:mech_tilt").Get()
    rotate_attr = ru_prim.GetAttribute("xformOp:rotateXYZ")
    rotate_vec = rotate_attr.Get()
    if (
        rotate_vec is None
        or mech_tilt_deg is None
        or math.isclose(rotate_vec[1], mech_tilt_deg)
    ):
        return 0
    rotate_attr.Set(Gf.Vec3f(rotate_vec[0], mech_tilt_deg, rotate_vec[2]))
    return 0


def postprocess_update_ru_attr(
    prim: Usd.Prim, list_attr_name: List[str], old_height: float
) -> int:
    """Postprocess update RU attributes.

    If 'aerial:gnb:height' is updated, update scale and translate.
    If 'aerial:gnb:mech_azimuth' or 'aerial:gnb:mech_tilt' is updated, update 'xformOp:rotateXYZ'.

    Args:
        stage: The stage to update
        prim: The prim to update
        old_height: The old height of the RU before update
        list_attr_name: The list of attribute names to trigger postprocess

    Returns 0 if success, -1 if failed.
    """
    for attr_name in list_attr_name:
        if attr_name == "aerial:gnb:height":
            if _update_scale_translate_from_heigh_ru(prim, old_height) != 0:
                return -1
        elif attr_name == "aerial:gnb:mech_azimuth":
            if _update_rotate_from_mech_azimuth(prim) != 0:
                return -1
        elif attr_name == "aerial:gnb:mech_tilt":
            if _update_rotate_from_mech_tilt(prim) != 0:
                return -1
        else:
            continue
    return 0

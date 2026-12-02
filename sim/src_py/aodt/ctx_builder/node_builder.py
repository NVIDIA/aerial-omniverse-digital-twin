# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Node builder: RUPrim/UEPrim → TXInfo/RXInfo.

This module converts prim-based node configurations to emsolver format:
- RUPrim → TXInfo
- UEPrim → RXInfo (BLACK BOX - mobility model not ready)

Reuses `build_ru_info` from aodt.stage.ru_reader for TXInfo construction.
"""

import logging
from typing import Dict, List

from aodt.fetcher.node_prim import RUPrim, UEPrim
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.utils import Float3  # type: ignore[attr-defined]
from aodt.emsolver import AntennaInfo, TXInfo, RXInfo  # type: ignore[attr-defined]
from aodt.stage.ru_reader import build_ru_info


def dbm_to_watts(power_dbm: float) -> float:
    """Convert power from dBm to Watts.

    Formula: P(W) = 10^((P(dBm) - 30) / 10)
    """
    return 10 ** ((power_dbm - 30) / 10)


def build_ru_infos(  # pylint: disable=too-many-return-statements
    ru_prims: Dict[int, RUPrim],
    antenna_info: AntennaInfo,
    panel_id_to_idx: Dict[int, int],
    meters_per_unit: float,
) -> Result[list[TXInfo]]:
    """Create TXInfo list from RU prims.

    This function:
    1. For each RU prim, looks up the associated panel
    2. Reads FFT size and SCS from the RU prim
    3. Calls build_ru_info() to construct TXInfo

    Args:
        ru_prims: Dictionary mapping RU ID to RUPrim
        antenna_info: AntennaInfo containing panels (for build_ru_info)
        panel_id_to_idx: Maps panel ID to index in antenna_info.panels
        meters_per_unit: Scale factor from stage units to meters

    Returns:
        Result containing list[TXInfo] on success
    """
    try:
        tx_infos: list[TXInfo] = []

        # Sort RU prims by ID for deterministic ordering
        sorted_ru_ids = sorted(ru_prims.keys())

        for ru_id in sorted_ru_ids:
            ru_prim = ru_prims[ru_id]

            # 1. Get panel info: panel_id -> index
            panel_id = ru_prim.aerial_gnb_panel_type
            if panel_id not in panel_id_to_idx:
                logging.error(
                    f"RU {ru_id}: panel ID {panel_id} not found in panel_id_to_idx. "
                    f"Available IDs: {list(panel_id_to_idx.keys())}"
                )
                return Failure(-1)

            panel_idx = panel_id_to_idx[panel_id]
            if panel_idx >= len(antenna_info.panels):
                logging.error(
                    f"Panel index {panel_idx} out of range for antenna_info.panels "
                    f"(len={len(antenna_info.panels)})"
                )
                return Failure(-2)

            tx_panel = antenna_info.panels[panel_idx]

            # 2. FFT/SCS live on the RU (SCS is stored in kHz)
            subcarrier_spacing_hz = ru_prim.aerial_gnb_subcarrier_spacing * 1000.0
            fft_size = ru_prim.aerial_gnb_fft_size

            # 3. Get position
            if not ru_prim.positions_cartesian:
                logging.error(f"RU {ru_id} has no position")
                return Failure(-3)

            # A configuration RU stands on its projected point (the roof or
            # terrain top, or the given z of a 3-D point). A stage RU prim's
            # translation is the centre of its cylinder, half the configured
            # height above that point (stage.add_du_ru_ue._set_prim_translate),
            # and build_ru_info puts the panel a further half height up. The
            # same translation here puts the antenna panel's centroid at the
            # configured height above the mounting point on both paths.
            pos = ru_prim.positions_cartesian[0]
            cylinder_centre_z = pos.z + ru_prim.aerial_gnb_height / meters_per_unit / 2
            tx_translation = Float3(pos.x, pos.y, cylinder_centre_z)

            # 4. Convert power from dBm to Watts
            radiated_power_w = dbm_to_watts(ru_prim.aerial_gnb_radiated_power)

            # 5. Build TXInfo using reused function
            tx_info, ret = build_ru_info(
                tx_translation=tx_translation,
                tx_panel=tx_panel,
                tx_id=ru_id,
                panel_id=panel_idx,
                height_from_cylinder_base_m=ru_prim.aerial_gnb_height,
                mech_azimuth_deg=ru_prim.aerial_gnb_mech_azimuth,
                mech_tilt_deg=ru_prim.aerial_gnb_mech_tilt,
                subcarrier_spacing_hz=subcarrier_spacing_hz,
                fft_size=fft_size,
                radiated_power_w=radiated_power_w,
                meters_per_unit=meters_per_unit,
            )

            if ret != 0 or tx_info is None:
                logging.error(f"Failed to build TXInfo for RU {ru_id}: error {ret}")
                return Failure(ret)

            tx_infos.append(tx_info)

        logging.debug(f"Built {len(tx_infos)} TXInfo entries for RUs")

        return Success(tx_infos)

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to build RU infos: {e}")
        return Failure(-1)


def build_ue_infos(
    ue_prims: Dict[int, UEPrim],
    antenna_info: AntennaInfo,
    panel_id_to_idx: Dict[int, int],
    meters_per_unit: float,
) -> Result[List[RXInfo]]:
    """Create RXInfo list from UE prims.

    NOTE: BLACK BOX - This function depends on the mobility model which is not ready.
    Currently raises NotImplementedError.

    Data Mapping (for future implementation):
    | UEPrim Field | RXInfo Field | Conversion |
    |--------------|--------------|------------|
    | id | rx_id | Direct |
    | aerial_ue_panel_type | panel_id | Lookup via panel_id_to_idx |
    | aerial_ue_radiated_power (dBm) | radiated_power_w | 10^((dBm-30)/10) |
    | aerial_ue_mech_tilt | mech_tilt_deg | Direct |
    | positions_cartesian / waypoints | (via mobility model) | Complex |

    Args:
        ue_prims: Dictionary mapping UE ID to UEPrim
        antenna_info: AntennaInfo containing panels
        panel_id_to_idx: Maps panel ID to index in antenna_info.panels
        meters_per_unit: Scale factor from stage units to meters

    Returns:
        Result containing List[RXInfo] on success

    Raises:
        NotImplementedError: Always, since mobility model is not ready
    """
    # Next step: Implement when mobility model is ready
    # This should:
    # 1. For each UE prim, look up the associated panel
    # 2. Use mobility model to get positions/trajectories
    # 3. Build RXInfo using emsolver's build_ue_info function

    raise NotImplementedError(
        "UE info building (build_ue_infos) depends on mobility model which is not ready. "
        f"UE prims available: {list(ue_prims.keys())}"
    )

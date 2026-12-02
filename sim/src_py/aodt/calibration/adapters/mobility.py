# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UE mobility trajectory to baseline rotation angles (asim_em seam).

The calibration pipeline takes no ``aodt.mobility`` users. This adapter
walks each user's ``flattened_samples`` and precomputes the per-timestep
baseline rotation angles in float32:

- velocity = sample.orientation * sample.speed_mps (direction only)
- direction -> (elevation, azimuth) via ``calculaterotations``
- tilt = angle_mech - elevation + radians(sample.mech_tilt_deg)
- roll = radians(degrees(rx_info.antenna_rotation_angles[0].x))

``angle_mech`` is the UE's static mechanical tilt. Both tilt compositions,
with and without it, are provided; which one applies depends on whether UE
angles are calibrated, and the pipeline picks it per row.
"""

import logging
import math
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import torch

from aodt.calibration import UeBaselineAngles  # type: ignore[attr-defined]

if TYPE_CHECKING:
    from aodt.emsolver import RXInfo  # type: ignore[attr-defined]
    from aodt.mobility import (  # type: ignore[attr-defined]
        ReadOnlyUserVec,
        User,
        UserVec,
    )

__all__ = ["build_ue_baseline_angles"]


def calculaterotations(k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute rotation angles from a direction vector."""
    dtype = k.dtype
    if k[2] > 1.0 - 1e-5:
        theta = torch.tensor(torch.pi / 2, dtype=dtype)
        phi = torch.tensor(0.0, dtype=dtype)
    elif k[2] < -1.0 + 1e-5:
        theta = torch.tensor(-torch.pi / 2, dtype=dtype)
        phi = torch.tensor(0.0, dtype=dtype)
    else:
        theta = (torch.pi / 2.0 - torch.acos(k[2])).clone().detach()
        phi = torch.atan2(k[1], k[0])

    return theta, phi


def _static_roll_and_mech_tilt_deg(rx_info: "RXInfo") -> Tuple[float, float]:
    """Extract the UE's static roll and mechanical tilt in degrees.

    The tilt is ``degrees(antenna_rotation_angles[0].y)`` and the roll is
    ``degrees(antenna_rotation_angles[0].x)``; a missing rotation reads as
    ``(0.0, 0.0)``.
    """
    rot_angles = getattr(rx_info, "antenna_rotation_angles", None)
    if not rot_angles or len(rot_angles) == 0:
        return 0.0, 0.0
    roll_deg = math.degrees(getattr(rot_angles[0], "x", 0.0))
    mech_tilt_deg = math.degrees(getattr(rot_angles[0], "y", 0.0))
    return roll_deg, mech_tilt_deg


def _baseline_rows_for_user(
    user: "User",
    roll_deg: float,
    mech_tilt_deg: float,
    user_height_m: float,
    meters_per_unit: float,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Compute per-sample (roll, tilt, azimuth) radians for one mobility user.

    Returns ``(rows, positions)`` where ``rows`` is ``[T, 3]`` with the static
    mechanical tilt composed in (a learned UE tilt is a correction on top of
    it) and ``positions`` is the ``[T, 3]`` x,y,z row list in scene units
    with the height offset already applied
    (``point.z + user_height_m / meters_per_unit``, matching
    ``asim.build_ue_info``). All arithmetic stays in torch float32 so values
    match the simulator's bit-for-bit.
    """
    rows: List[List[float]] = []
    positions: List[List[float]] = []
    angle_pol = math.radians(roll_deg)
    angle_mech = math.radians(mech_tilt_deg)
    # Last non-zero mobility heading (unit vector). A stationary sample
    # (speed 0, e.g. a GPS pause) keeps this heading instead of tilting
    # the antenna to the +z fallback.
    last_direction: Optional[torch.Tensor] = None

    for sample in user.flattened_samples:
        velocity_vector = torch.tensor(
            (
                sample.orientation.x * sample.speed_mps,
                sample.orientation.y * sample.speed_mps,
                sample.orientation.z * sample.speed_mps,
            ),
            dtype=torch.float32,
        )
        velocity_magnitude = torch.norm(velocity_vector, p=2)
        if velocity_magnitude > 0:
            direction = velocity_vector / velocity_magnitude
            last_direction = direction
        elif last_direction is not None:
            # Stationary sample (GPS pause): the UE keeps the heading it had
            # when it stopped. A [0, 0, 1] fallback would make
            # calculaterotations return elevation +90 deg, tilting the
            # antenna to -90 deg (dipole horizontal) for that time index only.
            direction = last_direction
        else:
            # Stationary with no earlier heading: use the sample's own heading;
            # if that is degenerate fall back to elevation 0 / azimuth 0.
            o = torch.tensor(
                (sample.orientation.x, sample.orientation.y, sample.orientation.z),
                dtype=torch.float32,
            )
            o_norm = torch.norm(o, p=2)
            if o_norm > 0:
                direction = o / o_norm
            else:
                direction = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)

        orientation_elevation, orientation_azimuth = calculaterotations(direction)

        # sample.orientation already includes the route heading plus UE azimuth
        # residual, so the mobility azimuth offset is always zero here.
        tilt_offset = torch.tensor(
            math.radians(sample.mech_tilt_deg),
            dtype=torch.float32,
        )
        mech_tilt_rads = (angle_mech - orientation_elevation) + tilt_offset

        row = torch.tensor(
            [angle_pol, mech_tilt_rads, orientation_azimuth],
            dtype=torch.float32,
        )
        rows.append(row.tolist())

        point = sample.point
        positions.append(
            [
                float(point.x),
                float(point.y),
                float(point.z + user_height_m / meters_per_unit),
            ]
        )

    return rows, positions


def build_ue_baseline_angles(
    mobility_users: Optional[Union["UserVec", "ReadOnlyUserVec"]],
    ue_infos: Optional[List["RXInfo"]],
    meters_per_unit: float = 1.0,
) -> UeBaselineAngles:
    """Precompute baseline UE rotation angles from the mobility trajectory.

    Keyed by UE id, not by row index: which UEs are active and their row
    order are decided by the pipeline. ``positions`` is emitted alongside the
    angles for ray tracing; an empty map, from a caller that never sets
    ``meters_per_unit``, means "no per-time poses" and the pipeline rejects
    it.
    """
    result = UeBaselineAngles()
    if not mobility_users:
        return result

    # UeBaselineAngles' map fields are returned BY VALUE (each attribute
    # access yields a fresh python dict), so `result.angles[user_id] = rows`
    # silently mutates a throwaway copy. Accumulate locally and assign each
    # map ONCE at the end -- a real setter call, not a subscript on a
    # temporary.
    angles: Dict[int, List[List[float]]] = {}
    positions_by_id: Dict[int, List[List[float]]] = {}

    rx_info_by_id = {}
    for rx_info in ue_infos or []:
        rx_id = getattr(rx_info, "rx_id", None)
        if rx_id is not None:
            rx_info_by_id[int(rx_id)] = rx_info

    for user in mobility_users:
        user_id = getattr(user, "user_id", None)
        if user_id is None:
            continue
        if not getattr(user, "flattened_samples", None):
            logging.debug(
                f"UE {user_id}: no flattened_samples, no baseline angles",
            )
            continue
        rx_info = rx_info_by_id.get(int(user_id))
        if rx_info is None:
            logging.warning(
                f"UE {user_id}: mobility user without RXInfo, " "no baseline angles",
            )
            continue
        roll_deg, mech_tilt_deg = _static_roll_and_mech_tilt_deg(rx_info)
        user_height_m = float(getattr(getattr(user, "params", None), "height", 0.0))
        rows, positions = _baseline_rows_for_user(
            user,
            roll_deg,
            mech_tilt_deg,
            user_height_m,
            meters_per_unit,
        )
        angles[int(user_id)] = rows
        positions_by_id[int(user_id)] = positions

    result.angles = angles
    result.positions = positions_by_id
    return result

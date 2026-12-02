# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scatterer read functionality."""
import logging
import math

from aodt.emsolver import ScattererInfoVec, build_scatterer_info  # type: ignore[attr-defined]
from aodt.utils import Float3  # type: ignore[attr-defined]
from aodt.mobility import (  # type: ignore[attr-defined]
    ReadOnlyScattererVec,
)


def _scatterer_velocity_from_euler_and_speed(
    euler_deg: Float3, speed_mps: float, meters_per_unit: float
) -> Float3:
    """World-frame velocity (m/s) for vehicle scatterers.

    ``rotations`` use the same Euler-degree convention as ``build_scatterer_info``
    (``Rz * Ry * Rx``). Local +X is taken as the speed direction in mesh space,
    matching ``build_transform_matrix_from_trans_and_rots`` in emsolver_conversions.
    """
    spd = float(speed_mps) * float(meters_per_unit)
    ry = euler_deg.y * math.pi / 180.0
    rz = euler_deg.z * math.pi / 180.0
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    r00 = cy * cz
    r10 = cy * sz
    r20 = -sy
    return Float3(r00 * spd, r10 * spd, r20 * spd)


def load_scatterers(
    scatterers: ReadOnlyScattererVec,
) -> tuple[ScattererInfoVec, int]:
    """Load scatterers at the begining of the simulation.

    Note the orientation and position of the ScattererInfo objects are invalid
    until update_scatterer_info is called at the timestep of interest.

    Args:
        scatterers (ReadOnlyScattererVec): vector of scatterers objects generated
        from vehicular mobility model

    Returns:
        tuple[ScattererInfoVec, int]: A tuple containing:
            - ScattererInfoVec: Vectort of scatterer information objects. Empty if any error occurs.
            - int: Error code (0 for success, -1 if error occurs for any user)
    """
    scatterer_infos = ScattererInfoVec()

    num_scatterers = len(scatterers)

    if num_scatterers == 0:
        return scatterer_infos, 0

    for scatterer in scatterers:
        scatterer_info, err = build_scatterer_info(
            scatterer_id=scatterer.scatterer_id,
            point=Float3(0.0, 0.0, 0.0),
            rotations=Float3(0.0, 0.0, 0.0),
            velocity_3d=Float3(0.0, 0.0, 0.0),
        )
        if err:
            return ScattererInfoVec(), -1

        scatterer_infos.append(scatterer_info)

    return scatterer_infos, 0


def update_scatterer_info(
    time: int,
    scatterers: ReadOnlyScattererVec,
    meters_per_unit: float,
) -> tuple[ScattererInfoVec, int]:
    """Update scatterer information for multiple scatteres at a specific time.

    Args:
        time (int): The time step at which to sample user positions and orientations.
        scatterers (ReadOnlyScattererVec): vector of scatterers objects generated from vehicular
        mobility model
        meters_per_unit (float): Conversion between stage units and meters
    Returns:
        tuple[ScattererInfoVec, int]: A tuple containing:
            - ScattererInfoVec: Vector of scatterer information objects. Empty if any error occurs.
            - int: Error code (0 for success, -1 if error occurs for any user)
    """
    scatterer_infos = ScattererInfoVec()

    num_scatterers = len(scatterers)

    if num_scatterers == 0:
        return scatterer_infos, 0

    num_samples_per_batch = len(scatterers[0].batch_samples[0])
    if num_samples_per_batch == 0:
        logging.error("No scatterer sample in the first simulation batch")
        return scatterer_infos, -1

    batch_index = time // num_samples_per_batch
    sample_index_in_batch = time % num_samples_per_batch

    if batch_index >= len(scatterers[0].batch_samples):
        logging.error(f"Requested time step {time} exceeds available scatterer batches")
        return ScattererInfoVec(), -1

    for scatterer in scatterers:
        sample = scatterer.batch_samples[batch_index][sample_index_in_batch]
        point = sample.point
        rotations = sample.orientation
        try:
            speed_mps = float(getattr(sample, "speed_mps"))
        except AttributeError:
            speed_mps = 0.0

        velocity_3d = _scatterer_velocity_from_euler_and_speed(
            rotations, speed_mps, meters_per_unit
        )

        scatterer_info, err = build_scatterer_info(
            scatterer_id=scatterer.scatterer_id,
            point=point,
            rotations=rotations,
            velocity_3d=velocity_3d,
        )
        if err:
            return ScattererInfoVec(), -1

        scatterer_infos.append(scatterer_info)

    return scatterer_infos, 0

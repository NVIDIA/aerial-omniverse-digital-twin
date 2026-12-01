# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SUMO trajectory processing."""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import logging
import numpy as np
from numpy.typing import NDArray
import warp as wp

from mobility_model.model import SMP, WP, Batch, MobilityScatterer, MobilityUser
from mobility_model.utils import (
    calculate_speeds,
    add_pause_and_cull_stationary,
    sample_trajectory,
    calculate_rotations,
    align_points_to_terrain,
)
from mobility_model.engines.rrt.rrt_warp import (
    RRTConfig,
    _batch_check_outdoor_points_3d_kernel,
)
from mobility_model.engines.sumo.sumo_smoothing import smooth_repositioning_jumps

_rrt_cfg = RRTConfig()


def _check_points_have_no_building_above(
    points: NDArray[np.float64],
    terrain_mesh_id: int,
    buildings_mesh_id: int,
    raycast_dist: float,
    raycast_overshoot: float,
) -> NDArray[np.bool_]:
    """Check if points of SUMO trajectories are not within a building.

    The vertical ray reaches raycast_dist + raycast_overshoot, both in stage
    units (the RRTConfig values scaled to the map).
    """
    is_clear = wp.zeros(len(points), dtype=wp.int32)
    points_wp = wp.array(points.astype(np.float32), dtype=wp.vec3)
    wp.launch(
        _batch_check_outdoor_points_3d_kernel,
        dim=len(points),
        inputs=[
            points_wp,
            buildings_mesh_id,
            terrain_mesh_id,
            0.0,
            raycast_dist,
            raycast_overshoot,
            is_clear,
        ],
    )
    return is_clear.numpy() == 1  # type: ignore[no-untyped-call, no-any-return]


@dataclass
class SumoTrajectoryParams:
    """Parameters for processing SUMO trajectories."""

    batch_idx: int
    actor_id: int
    is_pedestrian: bool
    trajectory: NDArray[np.float64]
    scale: float
    duration: float
    interval: float
    slot_symbol_mode: bool
    slots_per_batch: int
    samples_per_slot: int
    terrain_mesh_id: int
    buildings_mesh_id: int


def _process_trajectory(  # noqa: C901
    args: SumoTrajectoryParams,
) -> tuple[int, int, NDArray[np.float64], NDArray[np.float64]] | None:
    """Process a single SUMO trajectory into waypoints and samples."""
    timestamps = args.trajectory[:, 0]
    x_coords = args.trajectory[:, 1]
    y_coords = args.trajectory[:, 2]
    points = np.column_stack((x_coords, y_coords))
    headings = args.trajectory[:, 3]
    speeds = args.trajectory[:, 4]
    rrt_cfg = _rrt_cfg.for_scale(args.scale)
    if args.is_pedestrian:
        # SUMO's striping model re-maps a pedestrian's lateral offset whenever the
        # reference lane changes at a junction, which moves x/y by up to ~2 m in
        # one step while the reported speed stays at walking pace. Spread those
        # jumps out so the sampled path, speed and heading stay continuous.
        points, n_jumps = smooth_repositioning_jumps(points, speeds, timestamps, scale=args.scale)
        if n_jumps:
            logging.debug(
                f"SUMO: smoothed {n_jumps} repositioning jump(s) for pedestrian"
                f" {args.actor_id} in batch {args.batch_idx}"
            )
    try:
        proj_pos, proj_rot = align_points_to_terrain(
            args.terrain_mesh_id,
            points,
            raycast_dist=rrt_cfg.raycast_dist,
            raycast_overshoot=rrt_cfg.raycast_overshoot,
        )
    except ValueError:
        logging.warning(
            f"SUMO: Skipping actor {args.actor_id} in batch {args.batch_idx}"
            " due to projection failure."
        )
        return None
    proj_rot = np.column_stack((proj_rot[:, 0], proj_rot[:, 1], -headings + 90))

    speeds = calculate_speeds(
        positions=proj_pos,
        timestamps=timestamps,
    )

    # Each stop becomes a pause at one waypoint that keeps the speed the
    # actor leaves with, so a zero speed only remains where the track ends
    # standing still, which is where sample_trajectory stops anyway.
    c_pos, c_rot, c_spd, c_pauses = add_pause_and_cull_stationary(
        timestamps, proj_pos, proj_rot, speeds
    )
    waypoints_np = WP.build(
        positions=c_pos,
        speeds=c_spd,
        stops=c_pauses,
    )
    s_t, s_pos, s_ori, s_speeds, s_azi_offs, s_mech_tilts = sample_trajectory(
        positions=c_pos,
        speeds=c_spd,
        stops=c_pauses,
        azimuth_offsets=np.zeros(len(c_pos)),
        duration=args.duration,
        interval=args.interval,
        slot_symbol_mode=args.slot_symbol_mode,
        slots_per_batch=args.slots_per_batch,
        samples_per_slot=args.samples_per_slot,
    )
    if not np.all(
        _check_points_have_no_building_above(
            s_pos,
            args.terrain_mesh_id,
            args.buildings_mesh_id,
            rrt_cfg.raycast_dist,
            rrt_cfg.raycast_overshoot,
        )
    ):
        actor_type = "pedestrian" if args.is_pedestrian else "vehicle"
        logging.warning(
            f"SUMO: Skipping {actor_type} {args.actor_id} in batch {args.batch_idx}"
            " due to building collision."
        )
        return None
    if not args.is_pedestrian:
        s_rots = calculate_rotations(
            terrain_mesh_id=args.terrain_mesh_id,
            positions=s_pos,
            waypoint_rotations=c_rot,
            slot_symbol_mode=args.slot_symbol_mode,
        )
        # Seed initial heading from SUMO, then forward-fill yaw at stops
        # where position-derived heading is unreliable.
        s_rots[0, 2] = -headings[0] + 90
        stopped = np.linalg.norm(np.diff(s_pos, axis=0), axis=1) < 1e-6
        for i in range(1, len(s_rots)):
            if stopped[i - 1]:
                s_rots[i, 2] = s_rots[i - 1, 2]
    else:
        s_rots = None

    samples = SMP.build(
        timestamps=s_t,
        positions=s_pos,
        orientations=s_ori,
        speeds=s_speeds,
        azi_offsets=s_azi_offs,
        rotations=s_rots,
        mech_tilt_degs=s_mech_tilts,
    )

    return args.batch_idx, args.actor_id, waypoints_np, samples


def _generate_users(
    trajectories: list[tuple[int, int, NDArray[np.float64], NDArray[np.float64]]],
) -> list[MobilityUser]:
    """Generate users from processed trajectories."""
    users: dict[int, MobilityUser] = {}
    for _, actor_id, waypoints, samples in trajectories:
        if actor_id not in users:
            users[actor_id] = MobilityUser(
                is_manual=False, is_manual_mobility=False, is_indoor_mobility=False
            )
        user = users[actor_id]
        user.user_id = actor_id
        user.batches.append(Batch(samples=samples, waypoints=waypoints, trajectories=waypoints))

    return list(users.values())


def _generate_scatterers(
    trajectories: list[tuple[int, int, NDArray[np.float64], NDArray[np.float64]]],
) -> list[MobilityScatterer]:
    """Generate scatterers from processed trajectories."""
    scatterers: dict[int, MobilityScatterer] = {}
    for _, actor_id, _, samples in trajectories:
        if actor_id not in scatterers:
            scatterers[actor_id] = MobilityScatterer(
                is_manual=False, is_3d=False, is_indoor_mobility=False
            )
        scatterer = scatterers[actor_id]
        scatterer.scatterer_id = actor_id
        scatterer.batches.append(Batch(samples=samples))

    return list(scatterers.values())


def process_sumo_trajectories(
    pedestrian_batch_trajectories: NDArray[np.float64],
    vehicle_batch_trajectories: NDArray[np.float64],
    terrain_mesh_id: int,
    buildings_mesh_id: int,
    scale: float,
    duration: float,
    interval: float,
    slot_symbol_mode: bool = False,
    slots_per_batch: int = 1,
    samples_per_slot: int = 1,
) -> tuple[list[MobilityUser], list[MobilityScatterer]]:
    """Process SUMO trajectories into users and scatterers.

    ``terrain_mesh_id`` is the surface the actors stand on and are projected
    onto: the ground mesh, without the interior floors of the buildings.
    """
    assert isinstance(pedestrian_batch_trajectories, np.ndarray)
    assert isinstance(vehicle_batch_trajectories, np.ndarray)
    assert pedestrian_batch_trajectories.ndim == 4
    assert vehicle_batch_trajectories.ndim == 4
    assert pedestrian_batch_trajectories.shape[-1] == 5
    assert vehicle_batch_trajectories.shape[-1] == 5

    batches, num_pedestrians, _, _ = pedestrian_batch_trajectories.shape
    pedestrian_args = [
        SumoTrajectoryParams(
            batch_idx=batch_idx,
            actor_id=pedestrian_id,
            is_pedestrian=True,
            trajectory=pedestrian_batch_trajectories[batch_idx, pedestrian_id],
            scale=scale,
            duration=duration,
            interval=interval,
            slot_symbol_mode=slot_symbol_mode,
            slots_per_batch=slots_per_batch,
            samples_per_slot=samples_per_slot,
            terrain_mesh_id=terrain_mesh_id,
            buildings_mesh_id=buildings_mesh_id,
        )
        for batch_idx, pedestrian_id in np.ndindex(batches, num_pedestrians)
    ]

    batches, num_vehicles, _, _ = vehicle_batch_trajectories.shape
    vehicle_args = [
        SumoTrajectoryParams(
            batch_idx=batch_idx,
            actor_id=vehicle_id,
            is_pedestrian=False,
            trajectory=vehicle_batch_trajectories[batch_idx, vehicle_id],
            scale=scale,
            duration=duration,
            interval=interval,
            slot_symbol_mode=slot_symbol_mode,
            slots_per_batch=slots_per_batch,
            samples_per_slot=samples_per_slot,
            terrain_mesh_id=terrain_mesh_id,
            buildings_mesh_id=buildings_mesh_id,
        )
        for batch_idx, vehicle_id in np.ndindex(batches, num_vehicles)
    ]

    pedestrian_trajectories = [
        r for r in (_process_trajectory(a) for a in pedestrian_args) if r is not None
    ]
    vehicle_trajectories = [
        r for r in (_process_trajectory(a) for a in vehicle_args) if r is not None
    ]

    ped_counts = Counter(actor_id for _, actor_id, _, _ in pedestrian_trajectories)
    pedestrian_trajectories = [t for t in pedestrian_trajectories if ped_counts[t[1]] == batches]
    veh_counts = Counter(actor_id for _, actor_id, _, _ in vehicle_trajectories)
    vehicle_trajectories = [t for t in vehicle_trajectories if veh_counts[t[1]] == batches]

    pedestrian_users = _generate_users(pedestrian_trajectories)
    vehicle_scatterers = _generate_scatterers(vehicle_trajectories)

    return pedestrian_users, vehicle_scatterers

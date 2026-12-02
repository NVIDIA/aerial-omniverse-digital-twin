# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPX Engine."""

from __future__ import annotations

import math
import logging
import numpy as np
from typing import Optional
from numpy.typing import NDArray
import gpxpy
import pyproj
import warp as wp
from mobility_model.utils import (
    CoordinateTransformer,
    pad_actor_batches,
    align_points_to_terrain,
    calculate_speeds,
    calculate_headings,
    sample_trajectory,
)
from mobility_model.config import GPXMobilityRequest, MobilityParams, MobilityError
from mobility_model.model import WP, SMP, Batch, EngineOutput, MobilityUser
from mobility_model.spawn import SpawnZone
from mobility_model.engines.base import MobilityEngine
from mobility_model.engines.rrt.rrt_warp import (
    RRTSolver,
    RRTConfig,
    _batch_check_outdoor_points_2d_kernel,
    sample_2d_outdoor_points,
)
from mobility_model.engines.rrt.rrt_engine import extend_waypoints

_rrt_cfg = RRTConfig()


def parse_gpx(  # noqa: C901
    gpx_file_path: str | None, ct: CoordinateTransformer
) -> NDArray[np.float64]:
    """
    Parse a single GPX file and return a Numpy array containing the parsed data.

    If a GPX file is not parseable, an empty array is returned.
    Args:
        gpx_file_path: Path to the GPX file
        ct: Coordinate transformer
    Returns:
        Numpy array of shape (N, (time, x, y, z, mech_tilt, azimuth_offset))
    """
    if gpx_file_path is None:
        return np.empty((0, 6), dtype=np.float64)
    try:
        times: list[float] = []
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        tilts: list[float] = []
        azi_off: list[float] = []
        all_have_time = True
        with open(gpx_file_path, "r", encoding="utf-8") as f:
            gpx = gpxpy.parse(f)
            for track in gpx.tracks:
                for segment in track.segments:
                    if len(segment.points) < 2:
                        continue
                    for point in segment.points:
                        # use timestamp if available, otherwise use -1.0
                        if point.time is None:
                            all_have_time = False
                            times.append(-1.0)
                        else:
                            times.append(float(point.time.timestamp()))
                        xs.append(point.latitude)
                        ys.append(point.longitude)
                        zs.append(point.elevation if point.elevation is not None else 0.0)
                        ue_tilt = 0.0
                        ue_azimuth = 0.0
                        if point.extensions is not None:
                            for extension in point.extensions:
                                if extension.tag == "angles":
                                    tilt_elem = extension.find("ue_tilt")
                                    azimuth_elem = extension.find("ue_azimuth")
                                    ue_tilt = (
                                        float(tilt_elem.text) if tilt_elem is not None else 0.0
                                    )
                                    ue_azimuth = (
                                        float(azimuth_elem.text)
                                        if azimuth_elem is not None
                                        else 0.0
                                    )
                                    break
                        tilts.append(ue_tilt)
                        azi_off.append(ue_azimuth)
        if not xs:
            return np.empty((0, 6), dtype=np.float64)
        times_np = np.array(times, dtype=np.float64)
        xs_np, ys_np = ct.geo2ov_batch(
            np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)
        )
        zs_np = np.array(zs, dtype=np.float64) * ct.scale_factor
        tilts_np = np.array(tilts, dtype=np.float64)
        azi_off_np = np.array(azi_off, dtype=np.float64)
        if all_have_time:
            times_np -= times_np[0]  # Normalize time to start at 0
        else:
            times_np = np.full(xs_np.shape, fill_value=-1.0, dtype=np.float64)

        return np.column_stack((times_np, xs_np, ys_np, zs_np, tilts_np, azi_off_np))
    except (
        gpxpy.gpx.GPXXMLSyntaxException,
        pyproj.exceptions.CRSError,
        pyproj.exceptions.ProjError,
        FileNotFoundError,
        TypeError,
        ValueError,
    ) as e:
        raise MobilityError(f"Failed to process GPX file <{gpx_file_path}>: {e}") from e


def parse_multiple_gpx(
    gpx_file_paths: list[str], ct: CoordinateTransformer
) -> list[NDArray[np.float64]]:
    """
    Parse multiple GPX files and return a list of Numpy arrays containing the parsed data.

    Args:
        gpx_file_paths: List of paths to the GPX files
        ct: Coordinate transformer
    Returns:
        List of Numpy arrays of shape (N, 6) containing the parsed data for each GPX file
    """
    gpx_data_list = []
    for gpx_file_path in gpx_file_paths:
        try:
            gpx_data = parse_gpx(gpx_file_path, ct)
        except MobilityError:
            logging.warning("Skipping invalid GPX file: %s", gpx_file_path)
            continue
        if len(gpx_data) > 0:
            gpx_data_list.append(gpx_data)
    return gpx_data_list


def calculate_segment_distances(path_np: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Calculate distances of segments between anchor waypoints in the path.

    Args:
        path_np: Numpy array of shape (N, 8) containing the path data
    Returns:
        Numpy array of shape (N-1,) containing the distances of the segments
    """
    ids = path_np[:, 0]
    pos = path_np[:, WP.XYZ]

    anchor_ids = np.flatnonzero(ids >= 0)
    if anchor_ids.size < 2:
        return np.array([])

    last_anchor = anchor_ids[-1]
    if last_anchor < len(pos) - 1:  # ignore procedural waypoints after the last anchor
        pos = pos[: last_anchor + 1]
        ids = ids[: last_anchor + 1]

    lengths = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    cdist = np.zeros(len(lengths) + 1, dtype=np.float64)
    cdist[1:] = np.cumsum(lengths)

    seg_start = anchor_ids[:-1]
    seg_end = anchor_ids[1:]
    seg_distances = cdist[seg_end] - cdist[seg_start]

    return seg_distances


def _check_points_collide_with_buildings(
    points: NDArray[np.float64],
    terrain_mesh_id: int,
    buildings_mesh_id: int,
    raycast_dist: float,
    point_clearance: float,
    raycast_overshoot: float,
) -> NDArray[np.bool_]:
    """Check if points collide with buildings.

    ``terrain_mesh_id`` is the surface the points stand on (the ground mesh
    for GPX points); a point with no such surface under it is not clear.
    The vertical rays reach raycast_dist + raycast_overshoot, both in stage
    units (the RRTConfig values scaled to the map).
    """
    n_samples = len(points)
    is_clear = wp.zeros(n_samples, dtype=wp.int32)
    points_wp = wp.array(points.astype(np.float32), dtype=wp.vec3)
    wp.launch(
        _batch_check_outdoor_points_2d_kernel,
        dim=n_samples,
        inputs=[
            points_wp,
            terrain_mesh_id,
            buildings_mesh_id,
            point_clearance,
            raycast_dist,
            raycast_overshoot,
            is_clear,
        ],
    )
    return is_clear.numpy() == 1  # type: ignore[no-untyped-call, no-any-return]


def _create_user(
    user_id: int,
    waypoints: NDArray[np.float64],
    samples: NDArray[np.float64],
) -> MobilityUser:
    """Create a user from a waypoints array and a samples array."""
    user = MobilityUser(is_manual=True, is_manual_mobility=True, is_indoor_mobility=False)
    user.user_id = user_id
    user.batches.append(Batch(samples=samples, waypoints=waypoints, trajectories=waypoints))
    return user


class GPXEngine(MobilityEngine):
    """GPX Mobility Engine.

    GPX users are outdoor users: their points are projected onto the ground
    mesh (``MobilityParams.ground_surface_id``), not onto the terrain with its
    interior floors, so a point under a canopy or inside a building footprint
    stands on the ground and not on the floor slab above it. The RRT solver
    that routes a track and extends it traces against the same ground.

    A GPX elevation is parsed but never used: the ground under each point
    sets its height. Indoor geometry (the ``buildings/interior`` floors,
    ramps and stairs of the terrain) is never stood on by a GPX user; a track
    through a building runs on the ground floor.
    """

    def __init__(self, params: MobilityParams):
        """Initialize GPX engine."""
        super().__init__(params)
        mean_speed_mps = (self._params.max_speed + self._params.min_speed) / 2
        # A speed of the engine, in stage units per second like every other
        # speed of the engines (m/s times the scale); it continues a track
        # beyond its last GPX point.
        self._default_speed = mean_speed_mps * self._params.scale
        # calculate_speeds() divides a distance by this value where two GPX
        # points share a timestamp (or none has one), i.e. it takes it as a
        # time there: that use keeps the number it has always had.
        self._zero_time_step_divisor = mean_speed_mps
        self._rrt_cfg = _rrt_cfg.for_scale(self._params.scale)
        self._rrt_solver = RRTSolver(
            is_3d=False,  # GPX trajectories assumed to be 2D only
            buildings_mesh_id=self._params.buildings_mesh_id,
            terrain_mesh_id=self._params.ground_surface_id,
            rrt_cfg=self._rrt_cfg,
            rng=self._params.rng,
        )

    def _run_timed_gpx_simulation(self, request: GPXMobilityRequest) -> MobilityUser:  # noqa: C901
        """Run the timed GPX simulation for a single GPX file."""
        if len(request.user_ids) == 0:
            raise MobilityError(
                "GPXEngine: No user IDs specified for "
                f"timed GPX simulation: {request.gpx_file_path}"
            )
        if len(request.user_ids) > 1:
            raise MobilityError(
                "GPXEngine: Too many user IDs specified for timed. Only one user ID is supported."
                f"GPX file: {request.gpx_file_path}"
            )

        gpx_traj = parse_gpx(request.gpx_file_path, self._params.coordinate_transformer)
        if len(gpx_traj) == 0:
            raise MobilityError(
                f"GPXEngine: No trajectory data found for GPX file: {request.gpx_file_path}"
            )
        logging.debug(f"GPXEngine: Found {len(gpx_traj)} GPX points in <{request.gpx_file_path}>.")

        # align gpx points to the ground and calculate initial straightline speeds
        try:
            proj_pos, _ = align_points_to_terrain(
                self._params.ground_surface_id,
                gpx_traj[:, WP.XYZ],
                raycast_dist=self._rrt_cfg.raycast_dist,
                raycast_overshoot=self._rrt_cfg.raycast_overshoot,
                ground_offset=self._rrt_cfg.ground_offset,
            )
        except Exception as e:
            raise MobilityError(
                "GPXEngine: Failed to project one or more points onto the ground. "
                "Trajectory may be invalid or out of bounds for the map. "
                f"GPX file: {request.gpx_file_path}, user IDs: {request.user_ids}"
            ) from e
        initial_speed = calculate_speeds(
            positions=proj_pos,
            timestamps=gpx_traj[:, 0],
            default_speed=self._zero_time_step_divisor,
        )
        gpx_azimuth_offsets_rad = np.radians(gpx_traj[:, 5])
        # create waypoints from aligned positions and initial speeds
        gpx_waypoints = WP.build(
            positions=proj_pos,
            speeds=initial_speed,
            azimuth_offsets=gpx_azimuth_offsets_rad,
            mech_tilts=gpx_traj[:, 4],
        )

        # run rrt on gpx waypoints
        path_np = self._rrt_solver.waypoint_rrt(
            waypoints=gpx_waypoints,
            local_spawn_zone=SpawnZone.from_waypoints(
                waypoints=gpx_waypoints,
                rng=self._params.rng,
                buffer=50.0 * self._params.scale,
                scale=self._params.scale,
            ),
        )
        if len(path_np) == 0:
            raise MobilityError(
                "GPXEngine: No valid path found for GPX file: " f"{request.gpx_file_path}"
            )

        # need to recalculate speeds based the new rrt paths between waypoints, which may be
        # longer than the straightline paths between waypoints.
        segment_durations = np.diff(gpx_traj[:, 0], axis=0)
        if np.all(segment_durations > 0):
            # recalculate speeds based on GPX timestamps if available,
            # otherwise keep default speed generated by RRT
            segment_distances = calculate_segment_distances(path_np)
            if segment_distances.size > 0:
                segment_speeds = segment_distances / segment_durations
                ids = path_np[:, WP.ID]
                anchor_idx = np.flatnonzero(ids >= 0)
                speeds = np.empty(len(path_np), dtype=np.float64)

                # assign waypoint speeds to segments, and last segment speed to remaining samples
                for seg_idx, (s, end) in enumerate(zip(anchor_idx[:-1], anchor_idx[1:])):
                    speeds[s:end] = segment_speeds[seg_idx]
                speeds[anchor_idx[-1] :] = segment_speeds[-1]  # noqa: E203

                path_np[:, WP.SPEED] = speeds

        # compute actual traversal time of the GPX path to determine if
        # procedural extension is needed for the remaining scenario duration
        seg_dists = np.linalg.norm(np.diff(path_np[:, WP.XYZ], axis=0), axis=1)
        seg_speeds = path_np[:-1, WP.SPEED]
        time_diffs = np.zeros_like(seg_dists)
        segment_time_diffs = np.maximum(np.diff(gpx_traj[:, 0]), 0.0)
        ids = path_np[:-1, WP.ID].astype(np.int64)
        valid_ids = (ids >= 0) & (ids < len(segment_time_diffs))
        time_diffs[valid_ids] = segment_time_diffs[ids[valid_ids]]
        nonzero = seg_speeds > 0
        seg_times = np.divide(seg_dists, seg_speeds, out=time_diffs, where=nonzero)
        gpx_path_time = float(np.sum(seg_times))
        remaining = self._params.duration - gpx_path_time
        if remaining > 0:
            # spawn zone buffer arouynd the last waypoint
            local_spawn_zone = SpawnZone.from_waypoints(
                waypoints=path_np[-1:],
                rng=self._params.rng,
                buffer=50.0 * self._params.scale,
                scale=self._params.scale,
            )
            o_clear_pts = sample_2d_outdoor_points(
                n_samples=self._rrt_cfg.n_outdoor_point_samples,
                buildings_mesh_id=self._params.buildings_mesh_id,
                terrain_mesh_id=self._params.ground_surface_id,
                spawn_zone=local_spawn_zone,
                point_clearance=self._rrt_cfg.point_clearance,
                z_offset=self._rrt_cfg.raycast_dist,
                raycast_dist=self._rrt_cfg.raycast_dist * 2.0,
                ground_offset=self._rrt_cfg.ground_offset,
                raycast_overshoot=self._rrt_cfg.raycast_overshoot,
                rng=self._params.rng,
            )
            path_len = len(path_np)
            if len(o_clear_pts) > 0:
                extended = extend_waypoints(
                    waypoints=path_np[-1:],
                    clear_points=o_clear_pts,
                    speed=self._default_speed,
                    duration=remaining,
                    rng=self._params.rng,
                )

                for waypoint in extended[1:]:
                    procedural_path = self._rrt_solver.waypoint_rrt(
                        waypoints=np.vstack((path_np[-1:], waypoint[None, :])),
                        local_spawn_zone=local_spawn_zone,
                    )
                    if len(procedural_path) == 0:
                        continue
                    path_np = np.concatenate([path_np, procedural_path[1:]])

            if len(path_np) == path_len:
                logging.warning(
                    "GPXEngine: Failed to extend GPX trace: " f"{request.gpx_file_path}"
                )

        # sample trajectory from waypoints and convert to waypoint and sample arrays
        ts, s_pos, s_ori, s_speeds, s_azi_offs, s_mech_tilts = sample_trajectory(
            positions=path_np[:, WP.XYZ],
            speeds=path_np[:, WP.SPEED],
            stops=path_np[:, WP.STOP],
            azimuth_offsets=path_np[:, WP.AZI_OFFSET],
            duration=self._params.duration,
            interval=self._params.interval,
            mech_tilts=path_np[:, WP.MECH_TILT],
            slot_symbol_mode=self._params.enable_slot_symbol_mode,
            slots_per_batch=self._params.slots_per_batch,
            samples_per_slot=self._params.samples_per_slot,
        )
        waypoints = WP.build(
            ids=path_np[:, WP.ID],
            positions=path_np[:, WP.XYZ],
            stops=path_np[:, WP.STOP],
            speeds=path_np[:, WP.SPEED],
            azimuth_offsets=path_np[:, WP.AZI_OFFSET],
            mech_tilts=path_np[:, WP.MECH_TILT],
        )
        samples = SMP.build(
            timestamps=ts,
            positions=s_pos,
            orientations=s_ori,
            speeds=s_speeds,
            azi_offsets=s_azi_offs,
            rotations=None,
            mech_tilt_degs=s_mech_tilts,
        )

        return _create_user(
            user_id=request.user_ids[0],
            waypoints=waypoints,
            samples=samples,
        )

    def _run_static_gpx_simulation(  # noqa: C901
        self, request: GPXMobilityRequest
    ) -> list[MobilityUser]:
        """Run the static GPX simulation for a single GPX file."""
        if len(request.user_ids) == 0:
            raise MobilityError(
                "GPXEngine: No UE IDs specified for "
                f"static GPX simulation: {request.gpx_file_path}"
            )

        gpx_traj = parse_gpx(request.gpx_file_path, self._params.coordinate_transformer)
        if len(gpx_traj) == 0:
            raise MobilityError(
                f"GPXEngine: No trajectory data found for GPX file: {request.gpx_file_path}"
            )
        logging.debug(f"GPXEngine: Found {len(gpx_traj)} GPX points in <{request.gpx_file_path}>.")

        # align gpx points to the ground and calculate initial straightline speeds
        try:
            proj_pos, _ = align_points_to_terrain(
                self._params.ground_surface_id,
                gpx_traj[:, WP.XYZ],
                raycast_dist=self._rrt_cfg.raycast_dist,
                raycast_overshoot=self._rrt_cfg.raycast_overshoot,
                ground_offset=self._rrt_cfg.ground_offset,
            )
        except Exception as e:
            raise MobilityError(
                "GPXEngine: Failed to project one or more points onto the ground. "
                "Trajectory may be invalid or out of bounds for the map. "
                f"GPX file: {request.gpx_file_path}, user IDs: {request.user_ids}"
            ) from e
        initial_speed = calculate_speeds(
            positions=proj_pos,
            timestamps=gpx_traj[:, 0],
            default_speed=self._zero_time_step_divisor,
        )
        gpx_azimuth_offsets_rad = np.radians(gpx_traj[:, 5])
        # create waypoints from aligned positions and initial speeds
        gpx_waypoints = WP.build(
            positions=proj_pos,
            speeds=initial_speed,
            azimuth_offsets=gpx_azimuth_offsets_rad,
            mech_tilts=gpx_traj[:, 4],
        )
        n = len(gpx_waypoints)
        headings = calculate_headings(proj_pos) + gpx_azimuth_offsets_rad
        orientations = np.column_stack(
            (np.cos(headings), np.sin(headings), np.zeros(len(headings)))
        )

        # check if any points collide with buildings
        clear_mask = _check_points_collide_with_buildings(
            proj_pos,
            self._params.ground_surface_id,
            self._params.buildings_mesh_id,
            self._rrt_cfg.raycast_dist,
            self._rrt_cfg.point_clearance,
            self._rrt_cfg.raycast_overshoot,
        )
        if not np.all(clear_mask):
            # The points stand on the ground regardless; this flags geometry
            # above or around them (a canopy, an arcade, a wall) that blocks
            # the radio paths the track may be expected to have.
            logging.warning(
                "GPXEngine: One or more points lie under or inside building geometry: "
                f"{request.gpx_file_path}"
            )

        # actors with adjacent segments will share boundary points to ensure smooth
        # transitions between each actor's segment of the trajectory.
        # for example, with 2 actors and 5 samples, the split is :
        # actor 1: [0, 1, 2] and actor 2: [2, 3, 4]
        num_actors = min(len(request.user_ids), n - 1)
        if num_actors <= 0:
            raise MobilityError(
                f"GPXEngine: Not enough points or user IDs for "
                f"static simulation: {request.gpx_file_path}"
            )
        if len(request.user_ids) > num_actors:
            raise MobilityError(
                "GPXEngine: Number of actors is greater than the "
                f"number of samples: {request.gpx_file_path}"
            )
        samples_per_user = math.floor(n / num_actors)
        start_idx_lst = []
        end_idx_lst = []
        for i in range(num_actors):
            start = i * samples_per_user
            if i == num_actors - 1:
                end = n - 1
            else:
                end = (i + 1) * samples_per_user
            start_idx_lst.append(start)
            end_idx_lst.append(end)

        start_idx = np.array(start_idx_lst)
        end_idx = np.array(end_idx_lst)
        max_len = np.max(end_idx - start_idx) + 1
        offsets = np.arange(max_len)
        expanded_indices = start_idx[:, None] + offsets
        traj_segment_idx = np.minimum(expanded_indices, end_idx[:, None])

        def _segment_to_arrays(
            seg_ids: NDArray[np.int64],
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            """Convert a segment of trajectory to waypoint and sample arrays."""
            seg_wps = gpx_waypoints[seg_ids]
            seg_oris = orientations[seg_ids]
            seg_times = gpx_traj[seg_ids, 0]

            waypoints = WP.build(
                ids=seg_wps[:, WP.ID].astype(np.int32),
                positions=seg_wps[:, WP.XYZ],
                stops=seg_wps[:, WP.STOP],
                speeds=seg_wps[:, WP.SPEED],
                azimuth_offsets=seg_wps[:, WP.AZI_OFFSET],
                mech_tilts=seg_wps[:, WP.MECH_TILT],
            )
            samples = SMP.build(
                timestamps=seg_times,
                positions=seg_wps[:, WP.XYZ],
                orientations=seg_oris,
                speeds=seg_wps[:, WP.SPEED],
                azi_offsets=seg_wps[:, WP.AZI_OFFSET],
                mech_tilt_degs=seg_wps[:, WP.MECH_TILT],
            )
            return waypoints, samples

        def _arrays_to_user(
            wp_a: NDArray[np.float64],
            s_a: NDArray[np.float64],
            uid: int,
        ) -> Optional[MobilityUser]:
            """Convert waypoint and sample arrays to a user."""
            return _create_user(uid, wp_a, s_a)

        # convert trajectory segments to waypoint and sample arrays, then to users
        users = []
        for uid, seg_ids in zip(request.user_ids, traj_segment_idx):
            seg_wps, seg_smps = _segment_to_arrays(seg_ids)
            users.append(_arrays_to_user(seg_wps, seg_smps, uid))

        return users  # type: ignore[return-value]

    def run(self) -> EngineOutput:
        """Run GPX engine and return actors."""
        gpx_users: list[MobilityUser] = []
        gpx_requests = self._params.gpx_mobility_requests

        for req in gpx_requests:
            logging.info(f"GPXEngine: Running GPX simulation for gpx file: {req.gpx_file_path}")
            if req.use_pathfinding:
                user = self._run_timed_gpx_simulation(req)
                gpx_users.append(user)
            else:
                users = self._run_static_gpx_simulation(req)
                gpx_users.extend(users)

        # pad gpx users to match the number of batches
        padded_gpx_users = pad_actor_batches(gpx_users, self._params.batches)
        return EngineOutput(manual_users=padded_gpx_users)

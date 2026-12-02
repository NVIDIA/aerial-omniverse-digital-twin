# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mobility utilities."""

from __future__ import annotations
from typing import Tuple
import logging
import math
import os

import numpy as np
from numpy.typing import NDArray
import trimesh
import warp as wp
from pyproj import CRS, Transformer
from scipy.spatial.transform import Rotation

from mobility_model.model import Actor, Batch, MobilityScatterer, MobilityUser


# Coordinate Transformer
class CoordinateTransformer:  # pylint: disable=too-many-instance-attributes
    """Class to transform coords between a custom projection and geographic coordinates (WGS84)."""

    def __init__(self, crs: str, center_lat: float, center_lon: float, meters_per_unit: float):
        """Initialize the coordinate transformer.

        Args:
            crs (str): `asim:crs` of '/World/ground_plane'.
            center_lat (float): `asim:center_lat` of '/World/ground_plane'.
            center_lon (float): `asim:center_lon` of '/World/ground_plane'.
            meters_per_unit (float): `meters_per_unit` from USD stage, must be positive.
        """
        if meters_per_unit <= 0.0:
            raise ValueError(f"meters_per_unit must be positive, got {meters_per_unit}")
        self._scale_factor = 1.0 / meters_per_unit  # 100 for cm

        if isinstance(crs, CRS):
            self._crs = crs
        elif isinstance(crs, (str, int)):
            self._crs = CRS(str(crs))  # type: ignore[assignment]
        else:
            raise ValueError(f"Unsupported CRS format: {crs!r}")

        self._to_proj = Transformer.from_crs(CRS.from_epsg(4326), self._crs, always_xy=True)
        self._to_geo = Transformer.from_crs(self._crs, CRS.from_epsg(4326), always_xy=True)
        self._center_lat, self._center_lon = center_lat, center_lon
        self._x_center, self._y_center = self._to_proj.transform(center_lon, center_lat)

    def ov2geo(self, x: float, y: float) -> Tuple[float, float]:
        """
        Convert coordinates from a custom projection to geographic coordinates.

        Args:
            x (float): X coordinate in the custom projection
            y (float): Y coordinate in the custom projection
        Returns:
            Tuple[float, float]: Latitude and longitude in WGS84
        """
        # Convert input from centimeters to meters and add the center offset
        x_proj = (x / self._scale_factor) + self._x_center
        y_proj = (y / self._scale_factor) + self._y_center

        # Transform back to geographic coordinates
        lon, lat = self._to_geo.transform(x_proj, y_proj)

        return lat, lon

    def ov_box_to_geo_extent(
        self, min_x: float, min_y: float, max_x: float, max_y: float
    ) -> Tuple[float, float, float, float] | None:
        """Geographic (west, south, east, north) extent of a box in the custom projection.

        Returns None, with a warning, when the corners cannot be transformed
        or come back non-finite (pyproj signals out-of-domain input with
        ``inf`` rather than an exception).
        """
        try:
            lat_min, lon_min = self.ov2geo(min_x, min_y)
            lat_max, lon_max = self.ov2geo(max_x, max_y)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logging.warning(f"Could not convert the map bounds to geographic coordinates: {exc}")
            return None
        corners = (lat_min, lon_min, lat_max, lon_max)
        if not all(math.isfinite(v) for v in corners):
            logging.warning(
                f"Map bounds ({min_x}, {min_y})-({max_x}, {max_y}) do not map to "
                f"finite geographic coordinates: {corners}"
            )
            return None
        return (
            min(lon_min, lon_max),
            min(lat_min, lat_max),
            max(lon_min, lon_max),
            max(lat_min, lat_max),
        )

    def geo2ov(self, lat: float, lon: float) -> Tuple[float, float]:
        """
        Convert geographic coordinates to a custom projection.

        Args:
            lat (float): Latitude in WGS84
            lon (float): Longitude in WGS84
        Returns:
            Tuple[float, float]: X and Y coordinates in the custom projection
        """
        # Transform the input coordinates and convert to centimeters
        x_proj, y_proj = self._to_proj.transform(lon, lat)
        x = (x_proj - self._x_center) * self._scale_factor
        y = (y_proj - self._y_center) * self._scale_factor

        return x, y

    def geo2ov_batch(
        self, lat: NDArray[np.float64], lon: NDArray[np.float64]
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Convert geographic coordinates to a custom projection in batch.

        Args:
            lat (np.ndarray): Array of latitudes
            lon (np.ndarray): Array of longitudes
        Returns:
            Tuple[np.ndarray, np.ndarray]: X and Y coordinates in the custom projection
        """
        x_proj, y_proj = self._to_proj.transform(lon, lat)
        x = (x_proj - self._x_center) * self._scale_factor
        y = (y_proj - self._y_center) * self._scale_factor
        return x, y

    @property
    def scale_factor(self) -> float:
        """Get the scale factor (1/meters_per_unit)."""
        return self._scale_factor

    def get_crs(self) -> str:
        """Get the CRS."""
        epsg = self._crs.to_epsg()
        if epsg is not None:
            return f"EPSG:{epsg}"
        return self._crs.to_wkt()  # fallback for non-EPSG CRS

    def get_center_lat(self) -> float:
        """Get the center latitude."""
        return self._center_lat

    def get_center_lon(self) -> float:
        """Get the center longitude."""
        return self._center_lon


# Trajectory Utilities
def calculate_headings(
    positions: NDArray[np.float64], degrees: bool = False
) -> NDArray[np.float64]:
    """
    Calculate headings from x and y coordinates.

    Retains the last known heading for stationary points.

    Args:
        positions: Numpy array of shape (N, 3) representing positions
        degrees: Whether to return headings in degrees (default is radians)
    Returns:
        headings: Numpy array of shape (N,) representing headings
    """
    x = positions[:, 0]
    y = positions[:, 1]
    if len(x) < 2:
        return np.zeros_like(x)

    diff_x = np.diff(x)
    diff_y = np.diff(y)
    # arctan2(y, x) is the angle between the positive x-axis and the point (x, y)
    headings_rad = np.arctan2(diff_y, diff_x)
    headings = headings_rad if not degrees else np.degrees(headings_rad)
    non_stationary_mask = (diff_x != 0) | (diff_y != 0)

    # if all points are stationary, return zero headings
    if not np.any(non_stationary_mask):
        return np.zeros(len(x))

    indices = np.where(non_stationary_mask, np.arange(len(headings)), -1)
    propagated_indices = np.maximum.accumulate(indices)
    filtered_headings = headings[propagated_indices]
    return np.append(filtered_headings, filtered_headings[-1])


def sample_trajectory(
    positions: NDArray[np.float64],
    speeds: NDArray[np.float64],
    stops: NDArray[np.float64],
    azimuth_offsets: NDArray[np.float64],
    duration: float,
    interval: float,
    mech_tilts: NDArray[np.float64] | None = None,
    slot_symbol_mode: bool = False,
    slots_per_batch: int = 1,
    samples_per_slot: int = 1,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """
    Generate waypoints and samples for a given trajectory.

    Args:
        positions: Numpy array of shape (N, 3) representing positions
        speeds: Numpy array of shape (N,) representing speeds
        stops: Numpy array of shape (N,) representing stops
        azimuth_offsets: Numpy array of shape (N,) representing azimuth offsets
        duration: Duration of the trajectory
        interval: Interval between samples
        mech_tilts: Numpy array of shape (N,) representing mechanical tilts in degrees
        slot_symbol_mode: Whether to use slot symbol mode
        slots_per_batch: Number of slots in each batch
        samples_per_slot: Number of samples in each slot
    Returns:
        timestamps: Numpy array of shape (M,) representing timestamps
        sampled_pos: Numpy array of shape (M, 3) representing positions
        sampled_ori: Numpy array of shape (M, 3) representing orientations
        sampled_speeds: Numpy array of shape (M,) representing speeds
        sampled_azimuth_offsets: Numpy array of shape (M,) representing azimuth offsets
        sampled_mech_tilts: Numpy array of shape (M,) representing mechanical tilts in degrees
    """
    if mech_tilts is None:
        mech_tilts = np.zeros(len(positions), dtype=np.float64)

    # calculate end time and generate timestamps
    if slot_symbol_mode:
        n_samples = slots_per_batch * samples_per_slot
        timestamps = np.arange(0, n_samples) * interval
    else:
        timestamps = np.arange(0.0, duration + interval, interval)
    timestamps = np.asarray(timestamps, dtype=np.float64)

    # check for zero speeds and truncate trajectory at that point (stationary point)
    zero_speed_mask = speeds == 0.0
    if np.any(zero_speed_mask):
        first_zero = int(np.argmax(zero_speed_mask))
        positions = positions[: first_zero + 1]
        speeds = speeds[: first_zero + 1]
        stops = stops[: first_zero + 1]
        azimuth_offsets = azimuth_offsets[: first_zero + 1]
        mech_tilts = mech_tilts[: first_zero + 1]

    # calculate segment durations and schedules of arrival and departure
    distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    nonzero_speed = speeds[:-1] != 0.0
    segment_travel_time = np.divide(
        distances, speeds[:-1], out=np.zeros_like(distances), where=nonzero_speed
    )
    segment_durations = segment_travel_time + stops[:-1]
    schedule = np.cumsum(segment_durations)
    arrival_times = np.r_[0.0, schedule]
    departure_times = arrival_times + stops
    times = np.column_stack((arrival_times, departure_times)).reshape(-1)

    # set speeds and azimuth offsets
    segment_indices = np.searchsorted(schedule, timestamps, side="right")
    sampled_speeds = speeds[segment_indices]
    # A sample taken while the actor waits at a waypoint (arrived there, not
    # yet departed) is at speed 0, not at the speed of the leg that follows.
    paused = timestamps < departure_times[segment_indices]
    sampled_speeds = np.where(paused, 0.0, sampled_speeds)
    sampled_azimuth_offsets = azimuth_offsets[segment_indices]
    sampled_mech_tilts = mech_tilts[segment_indices]

    # interpolate positions
    pos_keys = np.repeat(positions, 2, axis=0)
    sampled_x = np.interp(timestamps, times, pos_keys[:, 0])
    sampled_y = np.interp(timestamps, times, pos_keys[:, 1])
    sampled_z = np.interp(timestamps, times, pos_keys[:, 2])
    sampled_pos = np.column_stack((sampled_x, sampled_y, sampled_z))

    # calculate orientations + azimuth offsets
    headings = calculate_headings(sampled_pos) + sampled_azimuth_offsets
    sampled_ori = np.column_stack((np.cos(headings), np.sin(headings), np.zeros(len(headings))))

    return (
        timestamps,
        sampled_pos,
        sampled_ori,
        sampled_speeds,
        sampled_azimuth_offsets,
        sampled_mech_tilts,
    )  # type: ignore[return-value]


def calculate_rotations(
    terrain_mesh_id: int,
    positions: NDArray[np.float64],
    waypoint_rotations: NDArray[np.float64],
    slot_symbol_mode: bool,
) -> NDArray[np.float64]:
    """
    Calculate rotations (pitch, roll, yaw) from samples projected onto terrain.

    Args:
        terrain_mesh_id: The ID of the terrain mesh
        samples: List of Sample objects
        waypoint_rotations: Numpy array of shape (N, 3) representing waypoint rotations
        slot_symbol_mode: Whether slot symbol mode is enabled
    Returns:
        rotations: Numpy array of shape (N, 3) representing rotations for each sample
    """
    n = len(positions)
    w_n = len(waypoint_rotations)
    if n == 0 or w_n == 0:
        return np.zeros((1, 3), dtype=np.float64)
    if slot_symbol_mode:
        return np.repeat(waypoint_rotations[np.newaxis, 0], n, axis=0)

    _, rotations = align_points_to_terrain(terrain_mesh_id, positions)

    return rotations


def calculate_speeds(
    positions: NDArray[np.float64],
    timestamps: NDArray[np.float64],
    default_speed: float = 1.5,
) -> NDArray[np.float64]:
    """
    Calculate speeds from positions and timestamps.

    Args:
        positions: Numpy array of shape (N, 3) representing positions
        timestamps: Numpy array of shape (N,) representing timestamps
        default_speed: Default speed to use if time delta is zero
    Returns:
        speeds: Numpy array of shape (N,) representing speed required at each point to get to
                the next point.
    """
    if len(timestamps) < 2:
        return np.zeros_like(timestamps, dtype=np.float64)

    distances = np.sqrt(
        np.diff(positions[:, 0]) ** 2
        + np.diff(positions[:, 1]) ** 2
        + np.diff(positions[:, 2]) ** 2
    )
    time_deltas = np.diff(timestamps)

    # Guards the division below: a zero time delta takes default_speed as the
    # divisor, so repeated timestamps yield distance / default_speed.
    time_deltas[time_deltas == 0] = default_speed

    speeds = np.divide(distances, time_deltas, where=~np.isnan(time_deltas))
    speeds = np.append(speeds, speeds[-1])
    return np.array(speeds, dtype=np.float64)


def add_pause_and_cull_stationary(
    timestamps: NDArray[np.float64],
    positions: NDArray[np.float64],
    rotations: NDArray[np.float64],
    speeds: NDArray[np.float64],
) -> Tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """
    Replace stationary points with pause durations and cull duplicates.

    Args:
        timestamps: Numpy array of shape (N,) representing timestamps
        positions: Numpy array of shape (N, 3) representing positions
        rotations: Numpy array of shape (N, 3) representing rotations
        speeds: Numpy array of shape (N,) representing speeds
    Returns:
        positions: Numpy array of shape (M, 3) representing positions after culling
        rotations: Numpy array of shape (M, 3) representing rotations after culling
        speeds: Numpy array of shape (M,) representing speeds after culling
        pause_times: Numpy array of shape (M,) representing pause durations after culling
    """
    n = len(speeds)
    if n == 0:
        return positions, rotations, speeds, np.array([], dtype=np.float64)

    # Keep first element, then keep an element only if position changed vs previous.
    same_as_prev = np.all(positions[1:] == positions[:-1], axis=1)
    keep = np.r_[True, ~same_as_prev]

    # Each kept point starts a run of identical positions [s, e]. The actor
    # stands there from timestamps[s] to timestamps[e] and then leaves at the
    # speed of the step e -> e+1, so it reaches the next kept point at the
    # original time. A point that is not repeated has e == s: no pause, and
    # its own speed.
    starts = np.flatnonzero(keep)
    ends = np.r_[starts[1:] - 1, n - 1]
    pause_times = timestamps[ends] - timestamps[starts]

    return (
        positions[keep],
        rotations[keep],
        speeds[ends],
        pause_times,
    )


# Terrain Utilities
# mypy: disable-error-code="misc, valid-type, call-arg, attr-defined, arg-type, var-annotated"
@wp.kernel
def _align_points_to_terrain_kernel(
    points: wp.array(dtype=wp.vec2),
    terrain_mesh_id: wp.uint64,
    raycast_dist: wp.float32,
    raycast_overshoot: wp.float32,
    # output
    zs: wp.array(dtype=wp.float32),
    projected_normals: wp.array(dtype=wp.vec3),
) -> None:
    """Warp kernel to project points onto terrain mesh and return z and normals."""
    tid = wp.tid()
    point = points[tid]
    x = point.x
    y = point.y
    down = wp.vec3(0.0, 0.0, -1.0)
    max_dist = raycast_dist + raycast_overshoot

    # find the terrain height by querying the terrain mesh
    origin = wp.vec3(x, y, raycast_dist)
    gp_query = wp.mesh_query_ray(terrain_mesh_id, origin, down, max_dist)
    if not gp_query.result:
        zs[tid] = math.nan
        projected_normals[tid] = wp.vec3(0.0, 0.0, 1.0)
        return
    z = raycast_dist - gp_query.t
    zs[tid] = z
    projected_normals[tid] = gp_query.normal


def align_points_to_terrain(
    terrain_mesh_id: int,
    positions: NDArray[np.float64],
    raycast_dist: float = 100000.0,
    raycast_overshoot: float = 1000.0,
    ground_offset: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Project points onto a terrain mesh and calculate rotations and z offset.

    Args:
        terrain_mesh_id: The ID of the mesh to project onto: the surface the
            points stand on (the terrain, or the ground mesh for outdoor actors)
        positions: (N, 2) or (N, 3) array of [x, y] or [x, y, z] coordinates
    Returns:
        positions: (N, 3) array of [x, y, z] coordinates
        rotations: (N, 3) array of [roll, pitch, yaw] angles in degrees
    """
    n = len(positions)
    positions_wp = wp.array(positions[:, :2].astype(np.float32), dtype=wp.vec2)
    zs_wp = wp.zeros(n, dtype=wp.float32)
    normals_wp = wp.zeros(n, dtype=wp.vec3)
    wp.launch(
        _align_points_to_terrain_kernel,
        dim=n,
        inputs=[
            positions_wp,
            terrain_mesh_id,
            raycast_dist,
            raycast_overshoot,
            zs_wp,
            normals_wp,
        ],
    )
    if np.any(np.isnan(zs_wp.numpy())):  # type: ignore[no-untyped-call]
        raise ValueError(
            "align_points_to_terrain: " "Failed to project one or more points onto terrain."
        )
    proj_pos = np.column_stack(
        (
            positions[:, 0],
            positions[:, 1],
            zs_wp.numpy() + ground_offset,  # type: ignore[no-untyped-call]
        )
    )
    headings = calculate_headings(proj_pos, degrees=False)

    # Compute rotation matrix from normal and heading
    normals = normals_wp.numpy()  # type: ignore[no-untyped-call]
    forward_dir = np.column_stack([np.cos(headings), np.sin(headings), np.zeros(len(headings))])
    forward_axis = np.array([[1.0, 0.0, 0.0]] * len(headings))
    up_axis = np.array([[0.0, 0.0, 1.0]] * len(headings))

    # stack into shape (n, 2, 3)
    a_vec = np.stack([normals, forward_dir], axis=1)
    b_vec = np.stack([up_axis, forward_axis], axis=1)

    v_func = np.vectorize(Rotation.align_vectors, signature="(2, 3),(2, 3),(2)->(),()")
    rot, _ = v_func(a_vec, b_vec, [1.0, 0.5])
    combined_rot = Rotation.concatenate(rot.flatten())
    proj_rot = combined_rot.as_euler("xyz", degrees=True).reshape(rot.shape + (3,))

    return proj_pos, proj_rot


def preprocess_mesh_list(
    meshes: list[trimesh.Trimesh],
) -> wp.Mesh:
    """
    Preprocess a list of meshes into a single Warp mesh.

    Args:
        meshes: List of trimesh objects representing meshes.
    Returns:
        mesh: The Warp mesh object.
    """
    b_verts = []
    b_faces = []
    v_offset = 0
    for b in meshes:
        v = np.array(b.vertices, dtype=np.float32)
        f = np.array(b.faces, dtype=np.int32)
        b_verts.append(v)
        b_faces.append(f + v_offset)
        v_offset += len(v)

    if len(b_verts) == 0 or len(b_faces) == 0:
        # Return an empty mesh if there are no building meshes
        return wp.Mesh(
            points=wp.zeros(shape=(1, 3), dtype=wp.vec3),
            indices=wp.zeros(shape=(3,), dtype=wp.int32),
        )

    np_b_verts = np.ascontiguousarray(np.vstack(b_verts), dtype=np.float32)
    np_b_faces = np.ascontiguousarray(np.vstack(b_faces).flatten(), dtype=np.int32)
    wp_b_verts = wp.array(np_b_verts, dtype=wp.vec3)
    wp_b_faces = wp.array(np_b_faces, dtype=wp.int32)
    mesh = wp.Mesh(points=wp_b_verts, indices=wp_b_faces, support_winding_number=True)
    return mesh


def configure_kernel_cache(root: str) -> str | None:
    """Keep Warp's compiled kernels under ``root`` across runs.

    Warp compiles the mobility kernels on first use and caches the binaries
    in its default per-user directory, which a fresh container loses: every
    cold start compiles them again (about 3.4 s).  A root that persists
    across runs makes every start after the first a warm one.  The cache
    goes to ``root/<warp version>``, as Warp's default layout does.

    Must run before Warp is initialised: the location is then Warp's for the
    process.  When Warp is already initialised, or the directory cannot be
    created or written, the cache stays where it is; the directory in use is
    returned, None when it is Warp's default.
    """
    if wp.config.kernel_cache_dir is not None:
        logging.debug(f"Warp kernel cache already at {wp.config.kernel_cache_dir}")
        return str(wp.config.kernel_cache_dir)
    path = os.path.join(root, wp.config.version)
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as e:
        logging.warning(f"Warp kernel cache stays at its default: cannot create {path}: {e}")
        return None
    if not os.access(path, os.W_OK):
        logging.warning(f"Warp kernel cache stays at its default: {path} is not writable")
        return None
    wp.config.kernel_cache_dir = path
    wp.init()  # type: ignore[no-untyped-call]
    return str(wp.config.kernel_cache_dir)


# Actor Utilities
def pad_actor_batches(actors: list[Actor], batches: int) -> list[Actor]:
    """
    Pad manual actor batches to match the number of batches.

    Args:
        actors: List of manual actors (MobilityUser or MobilityScatterer)
        batches: Total number of batches
    Returns:
        actors: List of manual actors with padded batches
    """
    for actor in actors:
        # A batch that exists but carries no samples must still be skipped.
        if len(actor.batches) == 0 or len(actor.batches[0].samples) == 0 or batches <= 1:
            continue

        # extend actor's batches with the first batch's samples
        first = actor.batches[0]
        # copied per batch below, so no padded batch aliases the first one
        wps, trajs = first.waypoints, first.trajectories
        for batch_idx in range(1, batches):
            if isinstance(actor, MobilityUser):
                padded = Batch(
                    samples=first.samples.copy(),
                    waypoints=None if wps is None else wps.copy(),
                    trajectories=None if trajs is None else trajs.copy(),
                )
            elif isinstance(actor, MobilityScatterer):
                padded = Batch(
                    samples=first.samples.copy(),
                    waypoints=None if wps is None else wps.copy(),
                )
            else:
                continue
            if batch_idx < len(actor.batches):
                actor.batches[batch_idx] = padded
            else:
                actor.batches.append(padded)

    return actors


def clean_actor_ids(
    manual_actors: list[Actor],
    procedural_actors: list[Actor],
) -> list[Actor]:
    """
    Clean actor IDs to avoid conflicts between manual and procedural actors.

    Args:
        manual_actors: List of manual actors (MobilityUser or MobilityScatterer)
        procedural_actors: List of procedural actors (MobilityUser or MobilityScatterer)
    Returns:
        Combined list of actors with unique IDs
    """
    manual_actor_ids = set()
    for actor in manual_actors:
        if isinstance(actor, MobilityUser):
            manual_actor_ids.add(actor.user_id)
        elif isinstance(actor, MobilityScatterer):
            manual_actor_ids.add(actor.scatterer_id)
    procedural_actor_ids = set(range(1, len(procedural_actors) + len(manual_actors) + 1))
    procedural_actor_ids -= manual_actor_ids
    for actor_id, actor in zip(procedural_actor_ids, procedural_actors):
        if isinstance(actor, MobilityUser):
            actor.user_id = actor_id
        elif isinstance(actor, MobilityScatterer):
            actor.scatterer_id = actor_id
    return manual_actors + procedural_actors

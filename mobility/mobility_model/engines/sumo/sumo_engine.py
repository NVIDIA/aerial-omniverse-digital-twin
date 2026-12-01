# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SUMO Mobility Engine."""

from __future__ import annotations
import logging
import xml.etree.ElementTree as eTree
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
import math
import tempfile

from mobility_model.utils import CoordinateTransformer
from mobility_model.config import MobilityError, MobilityParams
from mobility_model.model import WP, EngineOutput
from mobility_model.engines.base import MobilityEngine
from mobility_model.engines.sumo.sumo_config import SumoMobilityJobPaths, SumoTools
from mobility_model.engines.sumo.sumo_processor import process_sumo_trajectories
from mobility_model.engines.sumo.sumo_net import generate_net
from mobility_model.engines.sumo.sumo_model import run_sumo_simulation, simulation_timesteps

_SUMO_MIN_STEP_LENGTH = 0.001


# Per-timestep FCD records: actor tag ("vehicle" or "person") -> actor ID ->
# [time, lat, lon, angle, speed].
_FcdStep = dict[str, dict[str, list[float]]]


def _read_fcd(trajectories_file_path: Path) -> list[_FcdStep]:
    """Read SUMO's geo FCD output into one record dict per timestep."""
    steps: list[_FcdStep] = []
    for timestep in eTree.parse(trajectories_file_path).getroot().iter("timestep"):
        t = float(timestep.attrib["time"])
        step: _FcdStep = {"vehicle": {}, "person": {}}
        for tag, records in step.items():
            for actor in timestep.iter(tag):
                records[actor.attrib["id"]] = [
                    t,
                    float(actor.attrib["y"]),
                    float(actor.attrib["x"]),
                    float(actor.attrib["angle"]),
                    float(actor.attrib["speed"]),
                ]
        steps.append(step)
    return steps


def _best_window_start(steps: list[_FcdStep], num_samples: int) -> int | None:
    """First start of the ``num_samples``-step window that most actors span whole.

    An actor counts for a window only if it is present at every step of it: a
    vehicle that leaves the network is replaced by a new one under another ID,
    and the two must not be merged into one trajectory or counted as two.
    None when the run is shorter than one window.
    """
    num_starts = len(steps) - num_samples + 1
    if num_samples < 1 or num_starts < 1:
        return None
    # covered[s] - covered[s - 1] counts actors whose presence begins spanning
    # windows at start s minus those whose presence stops spanning them.
    covered = np.zeros(num_starts + 1, dtype=np.int64)
    run_begin: dict[tuple[str, str], int] = {}

    def close_run(key: tuple[str, str], end: int) -> None:
        last_start = end - num_samples  # the window [last_start, end) still fits
        first_start = run_begin.pop(key)
        if last_start >= first_start:
            covered[first_start] += 1
            covered[last_start + 1] -= 1

    for i, step in enumerate(steps):
        present = {(tag, actor_id) for tag, records in step.items() for actor_id in records}
        for key in [k for k in run_begin if k not in present]:
            close_run(key, i)
        for key in present:
            run_begin.setdefault(key, i)
    for key in list(run_begin):
        close_run(key, len(steps))

    counts = np.cumsum(covered[:-1])
    return int(np.argmax(counts))


def _window_trajectories(
    window: list[_FcdStep], tag: str, max_actors: int, num_samples: int
) -> NDArray[np.float64]:
    """Trajectories of the ``tag`` actors present at every step of ``window``.

    Shape (actors, num_samples, 5). At most ``max_actors`` are kept, in the
    order SUMO inserted them.
    """
    if len(window) < num_samples or max_actors <= 0:
        return np.empty((0, num_samples, 5))
    spanning = [
        actor_id
        for actor_id in window[0][tag]
        if all(actor_id in step[tag] for step in window[1:])
    ][:max_actors]
    if not spanning:
        return np.empty((0, num_samples, 5))
    return np.array(
        [[step[tag][actor_id] for step in window] for actor_id in spanning], dtype=np.float64
    )


def _stack_batches(batches: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Stack per-batch (actors, samples, 5) arrays into (batches, actors, samples, 5).

    An actor index stands for the same actor in every batch, so each batch is
    cut to the smallest actor count among them.
    """
    if not batches:
        return np.empty((0, 0, 0, 5))
    num_actors = min(len(batch) for batch in batches)
    return np.stack([batch[:num_actors] for batch in batches])


def _filter_stationary_collisions(
    trajectories: NDArray[np.float64],
    scale: float,
    stationary_ratio: float = 0.3,
    collision_dist_m: float = 3.0,
) -> NDArray[np.float64]:
    """Remove vehicles that are mostly stationary and spatially overlap with others."""
    if trajectories.shape[1] < 2:
        return trajectories
    positions = trajectories[:, :, :, 1:3]
    step_disp = np.linalg.norm(np.diff(positions, axis=2), axis=-1)
    frac_stopped = np.mean(step_disp < 0.01 * scale, axis=2)
    is_stuck = np.any(frac_stopped > stationary_ratio, axis=0)
    if not np.any(is_stuck):
        return trajectories
    dist_threshold = collision_dist_m * scale
    drop = np.zeros(trajectories.shape[1], dtype=bool)
    for i in np.flatnonzero(is_stuck):
        dists = np.linalg.norm(positions - positions[:, i : i + 1], axis=-1)
        dists[:, i] = np.inf
        if np.any(dists < dist_threshold):
            drop[i] = True
    if np.any(drop):
        logging.info(f"SUMO: Removed {np.sum(drop)} stationary colliding vehicle(s)")
        return trajectories[:, ~drop]
    return trajectories


class SumoEngine(MobilityEngine):
    """Sumo Mobility Engine."""

    def __init__(self, params: MobilityParams):
        """Initialize SUMO engine."""
        super().__init__(params)
        self._sumo_mobility_job_paths = SumoMobilityJobPaths.set(self._params.mobility_job_dir)
        self._sumo_tools = SumoTools.set()

    @staticmethod
    def _calculate_bbox(
        ring: NDArray[np.float64], ct: CoordinateTransformer
    ) -> tuple[float, float, float, float]:
        """Calculate bounding box coordinates in lat/lon from bounding area info."""
        try:
            bb_min = ring.min(axis=0)
            bb_max = ring.max(axis=0)
            geo_mins = ct.ov2geo(bb_min[0], bb_min[1])
            geo_maxs = ct.ov2geo(bb_max[0], bb_max[1])
            bbox = (geo_mins[1], geo_mins[0], geo_maxs[1], geo_maxs[0])
            logging.info(f"Bounding box: {bbox}")
        except Exception as e:
            raise MobilityError(f"Error calculating bounding box: {e}") from e

        return bbox

    @staticmethod
    def _occupied_latlon(
        params: MobilityParams, placed_starts: list[NDArray[np.float64]], batch_idx: int
    ) -> NDArray[np.float64]:
        """Return the (lat, lon) the pedestrians of one batch depart clear of.

        These are the first authored waypoint of every manual user (a manual
        user's route lives in its first batch and later batches are copies of
        it, so the same positions hold for every batch) and the starts of the
        users that earlier engines placed in ``batch_idx``.
        """
        ct = params.coordinate_transformer
        latlon = []
        for user in params.manual_outdoor_2d_users + params.manual_outdoor_3d_users:
            wps = user.batches[0].waypoints if user.batches else None
            if wps is not None and len(wps):
                latlon.append(ct.ov2geo(float(wps[0, WP.X]), float(wps[0, WP.Y])))
        if batch_idx < len(placed_starts):
            latlon.extend(ct.ov2geo(float(x), float(y)) for x, y in placed_starts[batch_idx][:, :2])
        return np.asarray(latlon, dtype=np.float64).reshape(-1, 2)

    @staticmethod
    def _bbox_diagonal_meters(
        bbox: tuple[float, float, float, float],
    ) -> float:
        """Approximate diagonal of a lon/lat bbox in meters."""
        try:
            lon1, lat1, lon2, lat2 = bbox
            lat_mid = math.radians((lat1 + lat2) / 2)
            dx = (lon2 - lon1) * math.cos(lat_mid) * 111_320
            dy = (lat2 - lat1) * 111_320
        except Exception as e:
            raise MobilityError(f"Error calculating bounding box diagonal: {e}") from e

        return math.sqrt(dx * dx + dy * dy)

    @staticmethod
    def _parse_traj(
        trajectories_file_path: Path,
        duration: float,
        interval: float,
        num_vehicles: int,
        num_pedestrians: int,
        ct: CoordinateTransformer,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Parse and export SUMO simulation results.

        Returns pedestrian and vehicle trajectories as numpy arrays in the shape:
        (num_actors, num_timesteps, 5), where each timestep contains
        [time, x, y, angle, speed]. Only actors present at every sample of one
        common window are returned, at most ``num_vehicles`` vehicles and
        ``num_pedestrians`` pedestrians.
        """
        if not trajectories_file_path.exists():
            raise MobilityError("SUMO trajectories output file not found")

        if num_vehicles == 0 and num_pedestrians == 0:
            raise MobilityError("No vehicles or pedestrians to export")

        steps = _read_fcd(trajectories_file_path)
        num_samples, _ = simulation_timesteps(duration, interval)
        start = _best_window_start(steps, num_samples)
        window = steps[start : start + num_samples] if start is not None else []

        vehicle_trajectories = _window_trajectories(window, "vehicle", num_vehicles, num_samples)
        pedestrian_trajectories = _window_trajectories(
            window, "person", num_pedestrians, num_samples
        )
        if len(vehicle_trajectories) < num_vehicles:
            logging.warning(
                f"SUMO: only {len(vehicle_trajectories)} of {num_vehicles} vehicle(s) stay on "
                f"the spawn zone's roads for the whole {duration:g} s; the others leave the "
                "road network earlier and are dropped. A larger spawn zone or a shorter "
                "duration keeps more of them."
            )

        for trajectories in (pedestrian_trajectories, vehicle_trajectories):
            x, y = ct.geo2ov_batch(
                trajectories[:, :, 1].flatten(), trajectories[:, :, 2].flatten()
            )
            trajectories[:, :, 1] = x.reshape(trajectories.shape[:2])
            trajectories[:, :, 2] = y.reshape(trajectories.shape[:2])

        return pedestrian_trajectories, vehicle_trajectories

    def _run_simulation(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Run the SUMO simulation."""
        bbox = self._calculate_bbox(
            ring=self._params.spawn_ring, ct=self._params.coordinate_transformer
        )
        generate_net(
            bbox=bbox,
            job_paths=self._sumo_mobility_job_paths,
            sumo_tools=self._sumo_tools,
            osm_cache_dir=self._params.osm_cache_dir,
            map_extent=self._params.map_extent,
        )

        sumo_interval = max(self._params.interval, _SUMO_MIN_STEP_LENGTH)
        if sumo_interval > self._params.interval:
            logging.warning(
                f"SUMO step-length clamped to {_SUMO_MIN_STEP_LENGTH}s"
                f" (requested {self._params.interval:.6g}s)"
            )

        pedestrian_batch_trajectories = []
        vehicle_batch_trajectories = []
        for batch_idx in range(self._params.batches):
            logging.info(f"Running batch {batch_idx + 1}/{self._params.batches}")

            with tempfile.TemporaryDirectory(
                dir=self._params.mobility_job_dir, prefix=f"batch_{batch_idx}_"
            ) as temp_dir:
                batch_mobility_dir_path = Path(temp_dir)

                # Run SUMO simulation
                trajectories_file_path = run_sumo_simulation(
                    sumo_tools=self._sumo_tools,
                    output_dir_path=batch_mobility_dir_path,
                    sumocfg_file_path=self._sumo_mobility_job_paths.sumocfg_file_path,
                    sumo_net_file_path=self._sumo_mobility_job_paths.sumo_net_file_path,
                    duration=self._params.duration,
                    interval=sumo_interval,
                    num_vehicles=self._params.num_sumo_vehicles,
                    num_pedestrians=self._params.num_sumo_pedestrians,
                    seed=int(self._params.rng.integers(100000)),
                    max_distance=self._bbox_diagonal_meters(bbox),
                    occupied_latlon=self._occupied_latlon(
                        self._params, self.placed_starts, batch_idx
                    ),
                )

                # Parse SUMO simulation results
                pedestrian_trajectories, vehicle_trajectories = self._parse_traj(
                    trajectories_file_path=trajectories_file_path,
                    duration=self._params.duration,
                    interval=sumo_interval,
                    num_vehicles=self._params.num_sumo_vehicles,
                    num_pedestrians=self._params.num_sumo_pedestrians,
                    ct=self._params.coordinate_transformer,
                )
                pedestrian_batch_trajectories.append(pedestrian_trajectories)
                vehicle_batch_trajectories.append(vehicle_trajectories)

        vehicle_batch_arr = _filter_stationary_collisions(
            _stack_batches(vehicle_batch_trajectories), self._params.scale
        )
        return _stack_batches(pedestrian_batch_trajectories), vehicle_batch_arr

    def run(self) -> EngineOutput:
        """Run SUMO engine and return actors."""
        pedestrian_batch_trajectories, vehicle_batch_trajectories = self._run_simulation()

        # SUMO actors are outdoors and stand on the ground, like GPX users.
        # An actor under a roof is dropped by the building check of the
        # processor anyway, so this only matters where an interior floor of
        # the terrain has no exterior above it.
        pedestrian_users, vehicle_scatterers = process_sumo_trajectories(
            pedestrian_batch_trajectories,
            vehicle_batch_trajectories,
            terrain_mesh_id=self._params.ground_surface_id,
            buildings_mesh_id=self._params.buildings_mesh_id,
            scale=self._params.scale,
            duration=self._params.duration,
            interval=self._params.interval,
            slot_symbol_mode=self._params.enable_slot_symbol_mode,
            slots_per_batch=self._params.slots_per_batch,
            samples_per_slot=self._params.samples_per_slot,
        )

        return EngineOutput(
            procedural_users=pedestrian_users,
            procedural_scatterers=vehicle_scatterers,
        )

# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mobility configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

import trimesh
import warp as wp
from numpy.typing import NDArray

from mobility_model.model import MobilityScatterer, MobilityUser
from mobility_model.spawn import SpawnZone
from mobility_model.utils import CoordinateTransformer


class MobilityError(Exception):
    """Mobility error class."""

    def __init__(self, message: str = ""):
        """Initialize the mobility error."""
        self.message = message
        super().__init__(message)

    def __str__(self) -> str:
        """Return a string representation of the mobility error."""
        return f"Mobility error: {self.message}"


class GetOSMError(Exception):
    """Exception raised for errors in the OSM data retrieval process."""


@dataclass
class GPXMobilityRequest:  # pylint: disable=too-many-instance-attributes
    """GPX mobility request."""

    user_ids: list[int] = field(default_factory=lambda: [0])
    gpx_file_path: str = ""
    use_pathfinding: bool = True


def _default_device() -> str:
    """Pick the device the warp kernels run on: CUDA when available, else CPU."""
    return "cuda" if wp.is_cuda_available() else "cpu"


@dataclass
class MobilityParams:  # pylint: disable=too-many-instance-attributes
    """Parameters for all mobility engines."""

    # compute device for the warp kernels: "cpu", "cuda", "cuda:1", ...
    # (CPU works anywhere but is much slower)
    device: str = field(default_factory=_default_device)

    # flags
    enable_urban_mobility: bool = False
    enable_dynamic_scattering: bool = False
    enable_slot_symbol_mode: bool = False

    # simulation environment
    # The terrain: the ground planes of the map and the interior floors of its
    # buildings, i.e. every surface an actor can stand on. The RRT solvers
    # trace against it and indoor users walk on its floors.
    terrain_mesh: list[trimesh.Trimesh] = field(default_factory=list)
    terrain_mesh_id: int = 0
    # The ground planes alone. Outdoor actors (GPX tracks, SUMO pedestrians
    # and vehicles) are projected onto this mesh: projected onto the terrain,
    # a point in a building footprint would land on the topmost interior
    # floor, a canopy or a roof slab, instead of the ground under it. Empty
    # (or the terrain's own meshes) when the terrain holds no interior floors;
    # the terrain is the ground then (see ``ground_surface_id``).
    ground_mesh: list[trimesh.Trimesh] = field(default_factory=list)
    ground_mesh_id: int = 0
    building_meshes: list[trimesh.Trimesh] = field(default_factory=list)
    buildings_mesh_id: int = 0

    # SUMO engine params
    num_sumo_pedestrians: int = 0
    num_sumo_vehicles: int = 0

    # RRT2 engine params
    num_procedural_outdoor_2d_users: int = 0
    num_procedural_indoor_2d_users: int = 0
    manual_outdoor_2d_users: list[MobilityUser] = field(default_factory=list)

    # RRT3 engine params
    manual_outdoor_3d_users: list[MobilityUser] = field(default_factory=list)
    manual_outdoor_3d_scatterers: list[MobilityScatterer] = field(default_factory=list)

    # GPX engine params
    gpx_mobility_requests: list[GPXMobilityRequest] = field(default_factory=list)

    # geographic reference
    coordinate_transformer: CoordinateTransformer = field(
        default_factory=lambda: CoordinateTransformer(
            center_lat=35.662410736083984,
            center_lon=139.7437744140625,
            crs="EPSG:32654",
            meters_per_unit=1 / 100.0,
        )
    )

    # bounding area
    spawn_ring: NDArray[np.float64] = field(
        default_factory=lambda: np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    global_spawn_zone: SpawnZone | None = None
    global_z_bounds: tuple[float, float] = (0, 100)

    # simulation parameters
    duration: float = 5.0
    interval: float = 0.1
    batches: int = 1
    slots_per_batch: int = 1
    samples_per_slot: int = 1
    min_speed: float = 1.5
    max_speed: float = 2.5
    seed: int = 42
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    scale: float = 1.0

    # road data (OSM)
    # Directory of the loaded map's bundle, which is where its OSM road data
    # lives. The SUMO engine reads map.osm there. A bundle may instead ship
    # that same data under another name or layout (a compressed copy,
    # per-tile extracts); those files are merged into map.osm once, so the
    # map's roads still come from the bundle rather than from the network.
    # Only when the bundle has no OSM data at all is map_extent downloaded
    # from Overpass once and stored there. None disables this cache.
    osm_cache_dir: Path | None = None
    # Geographic extent (west, south, east, north) of the loaded map.
    map_extent: tuple[float, float, float, float] | None = None
    mobility_job_dir: Path | None = None

    @property
    def ground_surface_id(self) -> int:
        """Warp mesh id outdoor actors are projected onto: the ground mesh, else the terrain.

        The terrain is the ground when no ground mesh was given (a map without
        interior floors, or params built with the mesh ids alone).
        """
        return self.ground_mesh_id if self.ground_mesh_id else self.terrain_mesh_id

# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapter between the AODT simulator and mobility_model.

The simulator's mobility data plane is C++ (``aodt.mobility`` pybind types:
``User``, ``Scatterer``, ``MobilityState``, ``MobilityConfig``, ``Sample``,
``Waypoint``). This module is the only place where those types meet the
pure-numpy core: it converts the simulator's inputs, runs the engine pipeline,
and writes the results back into the C++ ``MobilityState``.

The simulator-facing interface is ``MobilityParams.from_mcfg(...)``, which
builds parameters from the C++ mobility configuration, and
``MobilityManager(params, mstate).generate_mobility() -> int``, which runs the
pipeline and stores the results in the given mobility state.

``aodt`` is imported lazily: importing this module never requires the
simulator; only running the adapter does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import trimesh
from numpy.typing import NDArray

from mobility_model.config import GPXMobilityRequest, MobilityError
from mobility_model.config import MobilityParams as CoreMobilityParams
from mobility_model.manager import MobilityManager as CoreMobilityManager
from mobility_model.model import SMP, WP, Batch, MobilityScatterer, MobilityUser
from mobility_model.spawn import SpawnZone
from mobility_model.utils import CoordinateTransformer

if TYPE_CHECKING:
    from aodt.mobility import (
        BoundingAreaInfo,
        MobilityConfig,
        MobilityState,
        Scatterer,
        User,
    )


def _ring_from_bbi(bbi: BoundingAreaInfo) -> NDArray[np.float64]:
    """Extract the bounding ring of a C++ ``BoundingAreaInfo`` as an (n, 3) array."""
    return np.array([[v.x, v.y, v.z] for v in bbi.ring], dtype=np.float64)


def spawn_zone_from_bbi(
    bbi: BoundingAreaInfo,
    rng: np.random.Generator,
    z_bounds: tuple[float, float] | None = None,
    scale: float = 100.0,
) -> SpawnZone:
    """Create a ``SpawnZone`` from a C++ ``BoundingAreaInfo``.

    When ``z_bounds`` is not given, ``SpawnZone.from_ring`` derives it from the
    ring's z-range, opened 10 m upward so indoor users can spawn above ground
    level. ``scale`` is the stage units per metre of the map (100 for cm).
    """
    return SpawnZone.from_ring(_ring_from_bbi(bbi), rng, z_bounds=z_bounds, scale=scale)


def _np_waypoints(waypoints: Any) -> NDArray[np.float64]:
    """Convert a pybind ``WaypointVec`` to a WP-layout array of shape (n, 8)."""
    rows = [
        [
            wpt.id,
            wpt.point.x,
            wpt.point.y,
            wpt.point.z,
            wpt.stop_sec,
            wpt.speed_mps,
            wpt.azimuth_offset_rad,
            wpt.mech_tilt_deg,
        ]
        for wpt in waypoints
    ]
    if not rows:
        return np.empty((0, WP.WIDTH), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def _to_mobility_user(user: User) -> MobilityUser:
    """Convert a manual C++ ``User`` (authored waypoints) to a ``MobilityUser``."""
    return MobilityUser(
        user_id=user.user_id,
        is_manual=user.is_manual,
        is_manual_mobility=user.is_manual_mobility,
        is_indoor_mobility=user.is_indoor_mobility,
        is_3d=user.is_3d,
        batches=[Batch(waypoints=_np_waypoints(wps)) for wps in user.batch_waypoints],
    )


def _to_mobility_scatterer(scatterer: Scatterer) -> MobilityScatterer:
    """Convert a manual C++ ``Scatterer`` (authored waypoints) to a ``MobilityScatterer``."""
    return MobilityScatterer(
        scatterer_id=scatterer.scatterer_id,
        is_manual=scatterer.is_manual,
        is_3d=scatterer.is_3d,
        is_indoor_mobility=scatterer.is_indoor_mobility,
        batches=[Batch(waypoints=_np_waypoints(wps)) for wps in scatterer.batch_waypoints],
    )


def _sample_vec(samples: NDArray[np.float64]) -> Any:
    """Convert an SMP-layout array of shape (m, 10) to a pybind ``SampleVec``."""
    # pylint: disable=import-outside-toplevel
    from aodt.mobility import Sample, SampleVec
    from aodt.utils import Float3

    return SampleVec(
        [
            Sample(
                point=Float3(float(r[SMP.X]), float(r[SMP.Y]), float(r[SMP.Z])),
                orientation=Float3(float(r[SMP.OX]), float(r[SMP.OY]), float(r[SMP.OZ])),
                time=float(r[SMP.TIME]),
                speed_mps=float(r[SMP.SPEED]),
                azimuth_offset_rad=float(r[SMP.AZI_OFFSET]),
                mech_tilt_deg=float(r[SMP.MECH_TILT]),
            )
            for r in samples
        ]
    )


def _waypoint_vec(waypoints: NDArray[np.float64] | None) -> Any:
    """Convert a WP-layout array of shape (n, 8) to a pybind ``WaypointVec``."""
    # pylint: disable=import-outside-toplevel
    from aodt.mobility import Waypoint, WaypointVec
    from aodt.utils import Float3

    if waypoints is None:
        return WaypointVec([])
    return WaypointVec(
        [
            Waypoint(
                id=abs(int(r[WP.ID])),
                point=Float3(float(r[WP.X]), float(r[WP.Y]), float(r[WP.Z])),
                stop=float(r[WP.STOP]),
                speed_mps=float(r[WP.SPEED]),
                azimuth_offset_rad=float(r[WP.AZI_OFFSET]),
                mech_tilt_deg=float(r[WP.MECH_TILT]),
            )
            for r in waypoints
        ]
    )


def _set_or_append(vec: Any, idx: int, value: Any) -> None:
    """Set index ``idx`` of an opaque 2D pybind vector, appending when it is new.

    The C++ ``User`` constructor pre-creates an empty batch 0 in
    ``batch_waypoints``, so plain ``append`` would shift every batch by one.
    """
    if idx < len(vec):
        vec[idx] = value
    else:
        vec.append(value)


def _to_user(mobility_user: MobilityUser) -> User:
    """Convert a ``MobilityUser`` to a C++ ``User``, rebuilding ``flattened_samples``."""
    # pylint: disable-next=import-outside-toplevel
    from aodt.mobility import User

    user = User(
        mobility_user.is_manual,
        mobility_user.is_manual_mobility,
        mobility_user.is_indoor_mobility,
        mobility_user.is_3d,
    )
    user.user_id = mobility_user.user_id
    for idx, batch in enumerate(mobility_user.batches):
        samples = _sample_vec(batch.samples)
        _set_or_append(user.batch_samples, idx, samples)
        _set_or_append(user.batch_waypoints, idx, _waypoint_vec(batch.waypoints))
        _set_or_append(user.batch_trajectories, idx, _waypoint_vec(batch.trajectories))
        # flattened_samples concatenates every batch's samples, in batch order
        user.flattened_samples.extend(samples)
    return user


def _to_scatterer(mobility_scatterer: MobilityScatterer) -> Scatterer:
    """Convert a ``MobilityScatterer`` to a C++ ``Scatterer``."""
    # pylint: disable-next=import-outside-toplevel
    from aodt.mobility import Scatterer

    scatterer = Scatterer(
        mobility_scatterer.scatterer_id,
        mobility_scatterer.is_manual,
        mobility_scatterer.is_3d,
        mobility_scatterer.is_indoor_mobility,
    )
    for idx, batch in enumerate(mobility_scatterer.batches):
        _set_or_append(scatterer.batch_samples, idx, _sample_vec(batch.samples))
        _set_or_append(scatterer.batch_waypoints, idx, _waypoint_vec(batch.waypoints))
    return scatterer


@dataclass
class MobilityParams:  # pylint: disable=too-many-instance-attributes
    """Simulator-facing mobility parameters.

    Fields are expressed in the simulator's native types: manual actors are C++
    ``User``/``Scatterer`` objects, the bounding area is the C++
    ``BoundingAreaInfo``, and ``mcfg`` rides along for the simulator's own use
    (``mstate.set_mm_config``, DB writes, time stepping). The conversion to the
    core numpy ``MobilityParams`` happens inside ``MobilityManager``.
    """

    # compute device for the core engines: "cpu", "cuda", "cuda:1", ...
    # None picks the core default (CUDA when available, else CPU)
    device: str | None = None

    # flags
    enable_urban_mobility: bool = False
    enable_dynamic_scattering: bool = False
    enable_slot_symbol_mode: bool = False

    # simulation environment (see the core ``MobilityParams``): the terrain is
    # the ground planes plus the interior floors, the ground the planes alone
    terrain_mesh: list[trimesh.Trimesh] = field(default_factory=list)
    ground_mesh: list[trimesh.Trimesh] = field(default_factory=list)
    building_meshes: list[trimesh.Trimesh] = field(default_factory=list)

    # SUMO engine params
    num_sumo_pedestrians: int = 0
    num_sumo_vehicles: int = 0

    # RRT2 engine params
    num_procedural_outdoor_2d_users: int = 0
    num_procedural_indoor_2d_users: int = 0
    manual_outdoor_2d_users: list[User] = field(default_factory=list)

    # RRT3 engine params
    manual_outdoor_3d_users: list[User] = field(default_factory=list)
    manual_outdoor_3d_scatterers: list[Scatterer] = field(default_factory=list)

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
    bbi: BoundingAreaInfo | None = None
    global_spawn_zone: SpawnZone | None = None
    global_z_bounds: tuple[float, float] = (0, 100)

    # simulation parameters
    mcfg: MobilityConfig | None = None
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

    @classmethod
    def from_mcfg(cls, mcfg: MobilityConfig, **kwargs: Any) -> MobilityParams:
        """Create mobility parameters from the C++ mobility configuration."""
        percentage_indoor_users = mcfg.percentage_indoor_users / 100.0
        # derive one count from the other so the split always sums to mcfg.users
        num_users_indoor = round(mcfg.users * percentage_indoor_users)
        num_users_outdoor = mcfg.users - num_users_indoor
        rng = np.random.default_rng(mcfg.seed) if mcfg.is_seeded else np.random.default_rng()
        defaults: dict[str, Any] = {
            "mcfg": mcfg,
            "duration": mcfg.duration,
            "interval": mcfg.interval,
            "batches": mcfg.batches,
            "enable_slot_symbol_mode": mcfg.slot_symbol_mode,
            "slots_per_batch": mcfg.slots_per_batch,
            "samples_per_slot": mcfg.samples_per_slot,
            "min_speed": mcfg.speed.x,
            "max_speed": mcfg.speed.y,
            "seed": mcfg.seed,
            "rng": rng,
            "scale": mcfg.scale,
            "num_sumo_pedestrians": num_users_outdoor,
            "num_procedural_outdoor_2d_users": num_users_outdoor,
            "num_procedural_indoor_2d_users": num_users_indoor,
        }
        defaults.update(kwargs)
        return cls(**defaults)


def _core_params(params: MobilityParams) -> CoreMobilityParams:
    """Convert the simulator-facing params to the core numpy ``MobilityParams``."""
    kwargs: dict[str, Any] = {
        "enable_urban_mobility": params.enable_urban_mobility,
        "enable_dynamic_scattering": params.enable_dynamic_scattering,
        "enable_slot_symbol_mode": params.enable_slot_symbol_mode,
        "terrain_mesh": params.terrain_mesh,
        "ground_mesh": params.ground_mesh,
        "building_meshes": params.building_meshes,
        "num_sumo_pedestrians": params.num_sumo_pedestrians,
        "num_sumo_vehicles": params.num_sumo_vehicles,
        "num_procedural_outdoor_2d_users": params.num_procedural_outdoor_2d_users,
        "num_procedural_indoor_2d_users": params.num_procedural_indoor_2d_users,
        "manual_outdoor_2d_users": [_to_mobility_user(u) for u in params.manual_outdoor_2d_users],
        "manual_outdoor_3d_users": [_to_mobility_user(u) for u in params.manual_outdoor_3d_users],
        "manual_outdoor_3d_scatterers": [
            _to_mobility_scatterer(s) for s in params.manual_outdoor_3d_scatterers
        ],
        "gpx_mobility_requests": list(params.gpx_mobility_requests),
        "coordinate_transformer": params.coordinate_transformer,
        "global_spawn_zone": params.global_spawn_zone,
        "global_z_bounds": params.global_z_bounds,
        "duration": params.duration,
        "interval": params.interval,
        "batches": params.batches,
        "slots_per_batch": params.slots_per_batch,
        "samples_per_slot": params.samples_per_slot,
        "min_speed": params.min_speed,
        "max_speed": params.max_speed,
        "seed": params.seed,
        "rng": params.rng,
        "scale": params.scale,
        "osm_cache_dir": params.osm_cache_dir,
        "map_extent": params.map_extent,
        "mobility_job_dir": params.mobility_job_dir,
    }
    if params.bbi is not None:
        kwargs["spawn_ring"] = _ring_from_bbi(params.bbi)
    if params.device is not None:
        kwargs["device"] = params.device
    return CoreMobilityParams(**kwargs)


class MobilityManager:  # pylint: disable=too-few-public-methods
    """Simulator-facing mobility manager.

    Runs the core engine pipeline and writes the generated users and scatterers
    into the C++ ``MobilityState``. Returns 0 on success and -1 on
    ``MobilityError`` (already logged).
    """

    def __init__(self, mobility_params: MobilityParams, mstate: MobilityState) -> None:
        """Initialize with simulator-facing params and the C++ mobility state."""
        self._mobility_params = mobility_params
        self._mstate = mstate

    def generate_mobility(self) -> int:
        """Generate mobility and store the results in the mobility state."""
        # pylint: disable-next=import-outside-toplevel
        from aodt.mobility import ScattererVec, UserVec

        try:
            core_manager = CoreMobilityManager(_core_params(self._mobility_params))
            users, scatterers = core_manager.generate_mobility()
        except MobilityError:
            # already logged by the core manager; keep the old numeric contract
            return -1

        self._mstate.set_mobility_scatterers(ScattererVec([_to_scatterer(s) for s in scatterers]))
        # users arrive sorted by user_id from the core manager
        self._mstate.set_mobility_data(UserVec([_to_user(u) for u in users]))
        return 0

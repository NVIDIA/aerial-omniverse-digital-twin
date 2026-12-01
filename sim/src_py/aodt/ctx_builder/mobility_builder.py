# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Handler for AODT Mobility from parsing SimConfigContainer."""
import logging
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Iterable, Optional, Tuple
import numpy as np
import trimesh
from pxr import Usd, UsdGeom
from mobility_model import GPXMobilityRequest
from mobility_model.adapters.aodt import (
    MobilityManager,
    MobilityParams,
    spawn_zone_from_bbi,
)
from mobility_model.utils import CoordinateTransformer, configure_kernel_cache
from aodt.mobility import (  # type: ignore[attr-defined]
    User,
    UserVec,
    MobilityConfig,
    MobilityState,
    UserEquipment,
    Waypoint,
)
from aodt.sim.mobility_handler import (
    clear_mobility_tables_and_data,
    update_user_equipment,
    validate_and_write_mobility_data_to_db,
)
from aodt.utils import Float3Vec, Int3Vec, Float3  # type: ignore[attr-defined]
from aodt.utils.cuda_checks import check_nvml_health
from aodt.emsolver import (  # type: ignore[attr-defined]
    AntennaPanel,
    TXInfo,
    RXInfo,
    ScattererInfo,
    build_ue_info,
    build_scatterer_info,
)
from aodt.database import create_database_and_tables  # type: ignore[attr-defined]
from aodt.fetcher.prim_composer import SimPrimContainer
from aodt.fetcher.world_prim import GroundBounds
from aodt.fetcher.s3_handler import warp_kernel_cache_root
from aodt.ctx_builder.node_builder import build_ru_infos, dbm_to_watts
from aodt.ctx_builder.configs_builder import ConfigsContextContainer
from aodt.fetcher.scenario_prim import ScenarioPrim
from aodt.fetcher.node_prim import UEPrim, WaypointConfig
from aodt.calibration.models import SimConfigCalibration
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.stage.scenario_reader import read_trimesh_from_prim, trimesh_from_arrays
from aodt.stage.material_reader import MeshArrays
from aodt.ctx_builder.db_builder import DBContextContainer
from aodt.ctx_builder.geometry_builder import GeometryContextContainer
from aodt.ctx_builder.layout_checks import (
    check_layout_after_mobility,
    check_layout_before_mobility,
)


def _offset_duplicate_waypoint(
    wp0: WaypointConfig,
    meters_per_unit: float,
    ue_id: int,
    rng: np.random.Generator,
) -> None:
    """Apply a small random offset to a waypoint to avoid EM solver collision."""
    offset = float(rng.uniform(0.005, 0.015)) / meters_per_unit
    logging.warning(
        f"UE {ue_id} has identical starting position as another UE;"
        "which may cause EM solver collision."
        f" offsetting by {offset * meters_per_unit:.4f}m."
    )
    wp0.pos = Float3(wp0.pos.x + offset, wp0.pos.y + offset, wp0.pos.z)


def _create_manual_user(
    ue_prim: UEPrim, ue_id: int, meters_per_unit: float
) -> Result[User]:
    """Create a manual user from UEPrim."""
    if not ue_prim.waypoints_cartesian:
        logging.error(f"UE {ue_id} has no waypoints_cartesian and no GPX source")
        return Failure(-1)

    # Create navmesh-free manual user with explicit batch-0 waypoints.
    is_3d = ue_prim.wp_dim == 3
    user = User(True, True, False, is_3d)
    user.user_id = ue_id

    for wp in ue_prim.waypoints_cartesian:
        user.add_waypoint(
            0,
            Waypoint(
                0,
                Float3(wp.pos.x, wp.pos.y, wp.pos.z),
                wp.pause_duration,
                wp.speed / meters_per_unit,  # legacy: mps
                math.radians(wp.azimuth_offset),
                wp.arrival_time,
            ),
        )
    return Success(user)


def _add_gpx_user(
    gpx_users: Dict[str, GPXMobilityRequest], ue_prim: UEPrim, ue_id: int
) -> Result[None]:
    """Add a GPX user to the gpx_users dictionary."""
    if ue_prim.gpx_config.src not in gpx_users:
        gpx_users[ue_prim.gpx_config.src] = GPXMobilityRequest(
            user_ids=[ue_id],
            gpx_file_path=ue_prim.gpx_config.src,
            use_pathfinding=ue_prim.gpx_config.use_pathfinding,
        )
    else:
        gpx_mob_req = gpx_users[ue_prim.gpx_config.src]
        if ue_prim.gpx_config.use_pathfinding != gpx_mob_req.use_pathfinding:
            logging.error(
                f"GPX user {ue_id} has different use_pathfinding than others"
                f" sharing the same GPX file {ue_prim.gpx_config.src}. "
                "All users must use the same use_pathfinding setting."
            )
            return Failure(-1)
        gpx_mob_req.user_ids.append(ue_id)

    return Success(None)


# pylint: disable-next=too-many-return-statements
def run_and_validate_mobility(  # noqa: C901
    prim_container: SimPrimContainer,
    mobility_params: MobilityParams,
    mstate: MobilityState,
    total_user_count: int,
    meters_per_unit: float,
) -> int:
    """New-workflow mobility generation without StageUser dependency.

    This is a ctx-builder replacement for `aodt.sim.mobility_handler.run_and_validate_mobility`.
    Manual UEs are injected from `prim_container.ue_prims` via `mstate.add_manual_user(...)`.
    """
    try:
        if mobility_params.mcfg is None:
            logging.error("Mobility config is None.")
            return -1

        mobility_params.mcfg.users = total_user_count
        mstate.set_mm_config(mobility_params.mcfg)

        # Build prior/manual users directly (navmesh-free new workflow).
        manual_users_2d = UserVec([])
        manual_users_3d = UserVec([])
        gpx_users: Dict[str, GPXMobilityRequest] = {}
        seen_first_wp: set[tuple[float, float, float]] = set()

        for ue_id in sorted(prim_container.ue_prims.keys()):
            ue_prim = prim_container.ue_prims[ue_id]
            if ue_prim.waypoints_cartesian:
                wp0 = ue_prim.waypoints_cartesian[0]
                key = (wp0.pos.x, wp0.pos.y, wp0.pos.z)
                if key in seen_first_wp:
                    _offset_duplicate_waypoint(
                        wp0, meters_per_unit, ue_id, mobility_params.rng
                    )
                seen_first_wp.add(key)
            if not ue_prim.gpx_config.src:
                match _create_manual_user(ue_prim, ue_id, meters_per_unit):
                    case Success(value=user):
                        match ue_prim.wp_dim:
                            case 2:
                                manual_users_2d.append(user)
                            case 3:
                                manual_users_3d.append(user)
                            case _:
                                logging.error(
                                    f"UE {ue_id} has invalid derived dimension {ue_prim.wp_dim}"
                                )
                                return -1
                    case Failure(code=_):
                        logging.error(f"Failed to create manual user for UE {ue_id}")
                        return -1
            else:
                match _add_gpx_user(gpx_users, ue_prim, ue_id):
                    case Success(value=None):
                        pass
                    case Failure(code=_):
                        logging.error(f"Failed to add GPX user for UE {ue_id}")
                        return -1

        # Feed manual users into MobilityParams so engines can account for them.
        mobility_params.manual_outdoor_2d_users = manual_users_2d
        mobility_params.manual_outdoor_3d_users = manual_users_3d
        mobility_params.gpx_mobility_requests = list(gpx_users.values())

        mobility_manager = MobilityManager(mobility_params, mstate)
        ret = mobility_manager.generate_mobility()
        if ret != 0:
            logging.error(f"Mobility manager failed with error code {ret}")
            return ret

        if not mstate.mobility_users and not mstate.mobility_scatterers:
            logging.error("No mobility was generated.")
            return -1

        return 0

    except Exception:  # pylint: disable=broad-exception-caught
        logging.exception("New-workflow run_and_validate_mobility failed")
        return -1


def _read_user_equipments_from_ue_prim(
    ue_prim: UEPrim, panel_id_to_idx: Dict[int, int]
) -> Result[UserEquipment]:
    """Read user equipment from UEPrim."""
    ue_id = ue_prim.id
    panel_id = ue_prim.aerial_ue_panel_type
    if panel_id not in panel_id_to_idx:
        logging.error(
            f"UE {ue_id} panel ID {panel_id} not found. "
            f"Available panel IDs: {list(panel_id_to_idx.keys())}"
        )
        return Failure(-1)
    panel_idx = panel_id_to_idx[panel_id]

    return Success(
        UserEquipment(
            radiated_power_w=dbm_to_watts(ue_prim.aerial_ue_radiated_power),
            height=ue_prim.height_m,
            mech_tilt_degs=ue_prim.aerial_ue_mech_tilt,
            panel=panel_idx,
        )
    )


def _local_stage_dir(stage_identifier: str) -> Optional[Path]:
    """Directory of a USD stage identifier when it is a local file, else None.

    Anonymous layers and remote (URL) identifiers have no directory to keep
    map-level OSM data in.
    """
    try:
        stage_path = Path(str(stage_identifier))
        return stage_path.parent if stage_path.is_file() else None
    except (TypeError, ValueError, OSError):
        return None


def _map_extent_geo(
    ground_bounds: Optional[GroundBounds], ct: CoordinateTransformer
) -> Optional[Tuple[float, float, float, float]]:
    """Geographic (west, south, east, north) extent of the map's ground planes.

    None when the extent cannot be derived; SUMO then fetches OSM data per
    spawn zone.
    """
    if ground_bounds is None:
        return None
    return ct.ov_box_to_geo_extent(
        ground_bounds.min_x,
        ground_bounds.min_y,
        ground_bounds.max_x,
        ground_bounds.max_y,
    )


def _build_user_equipments(
    prim_container: SimPrimContainer,
    users: Iterable[User],
    panel_id_to_idx: Dict[int, int],
) -> Result[List[UserEquipment]]:
    """Build UserEquipment list aligned to the generated mobility users.

    Manual users are configured from UEPrims by user_id.
    Procedural users are assigned a default equipment derived from assets.
    """
    ue_by_id = prim_container.ue_prims
    match _read_user_equipments_from_ue_prim(
        prim_container.procedural_ue_prim, panel_id_to_idx
    ):
        case Success(value=default_equipment):
            pass
        case Failure(code=_):
            logging.error("Failed to read user equipment for procedural UE")
            return Failure(-1)

    equipments: List[UserEquipment] = []
    for user in users:
        if user.is_manual:
            ue_id = int(user.user_id)
            if ue_id not in ue_by_id:
                logging.error(f"Manual user {ue_id} not found in UE prims")
                return Failure(-1)
            ue_prim = ue_by_id[ue_id]

            match _read_user_equipments_from_ue_prim(ue_prim, panel_id_to_idx):
                case Success(value=user_equipment):
                    pass
                case Failure(code=_):
                    logging.error(f"Failed to read user equipment for UE {ue_id}")
                    return Failure(-1)

            equipments.append(user_equipment)
        else:
            equipments.append(deepcopy(default_equipment))

    return Success(equipments)


@dataclass
class MobilityContextContainer:
    """Container for mobility and network topology.

    The `mstate` field owns the UserVec/ScattererVec data. Access users via
    `mstate.mobility_users` (ReadOnlyUserVec) and scatterers via
    `mstate.mobility_scatterers` (ReadOnlyScattererVec).
    """

    mobility_config: MobilityConfig
    ru_infos: List[TXInfo]
    # MobilityState owns the UserVec/ScattererVec data
    mstate: MobilityState
    # Potentially redundant fields for backwards compatibility, to be removed later
    ue_infos: List[RXInfo]
    scatterer_infos: List[ScattererInfo]


def _extract_mobility_config(
    scenario_prim: ScenarioPrim,
    scs_khz: float,
    stage_meters_per_unit: float,
) -> Result[MobilityConfig]:
    """Extract mobility parameters from ScenarioPrim to MobilityConfig.

    Args:
        scenario_prim: The scenario prim to extract mobility parameters from.
        scs_khz: Subcarrier spacing in kHz from the lowest-id RU.
        stage_meters_per_unit: meters_per_unit of the map (the USD stage); the
            mobility scale is its inverse.

    Returns:
        Result[MobilityConfig]: Success containing MobilityConfig or Failure.
    """
    try:
        cfg = MobilityConfig()

        cfg.duration = scenario_prim.sim_duration
        cfg.interval = scenario_prim.sim_interval
        cfg.users = scenario_prim.sim_num_procedural_ues
        cfg.percentage_indoor_users = scenario_prim.sim_perc_indoor_procedural_ues
        cfg.batches = scenario_prim.sim_batches
        cfg.slots_per_batch = scenario_prim.sim_slots_per_batch
        cfg.samples_per_slot = scenario_prim.sim_samples_per_slot
        cfg.speed.x = scenario_prim.sim_ue_min_speed
        cfg.speed.y = scenario_prim.sim_ue_max_speed
        cfg.is_seeded = scenario_prim.sim_is_seeded
        cfg.seed = scenario_prim.sim_seed
        cfg.panel_gnb = f"panel_{scenario_prim.sim_gnb_panel_type:02d}"
        cfg.panel_ue = f"panel_{scenario_prim.sim_ue_panel_type:02d}"
        # In 1.5 and later, UE height is read from UEPrim.height_m,
        # Kept for legacy API compatibility
        cfg.height_ue = 1.5

        # The mobility scale (stage units per metre: the speeds, the RRT
        # distances, the DB speed columns and the positions the server
        # returns) comes from the map, like every other conversion of a
        # configuration length. The Scenario's meters_per_unit is only compared.
        if scenario_prim.meters_per_unit != stage_meters_per_unit:
            logging.warning(
                f"Scenario meters_per_unit {scenario_prim.meters_per_unit:g} differs "
                f"from the map's {stage_meters_per_unit:g}; the map's value is used "
                "for the mobility speeds and distances and the RU / UE positions "
                "the server returns."
            )
        cfg.scale = 1.0 / stage_meters_per_unit

        if cfg.batches <= 0:
            cfg.batches = 1
            logging.warning(
                f"Did not find attribute sim:batches, so setting to default value of {cfg.batches}"
            )

        no_duration_interval = cfg.duration == 0 or cfg.interval == 0
        cfg.slot_symbol_mode = no_duration_interval

        if no_duration_interval:
            logging.info("sim_duration or sim_interval is 0, using slot/symbol instead")

            if cfg.samples_per_slot == 0:
                cfg.samples_per_slot = 1
            if cfg.slots_per_batch == 0:
                cfg.slots_per_batch = 1

            subframe_time_in_seconds = 1.0e-3
            slots_per_subframe = scs_khz / 15
            slot_time_in_seconds = subframe_time_in_seconds / slots_per_subframe

            cfg.duration = cfg.slots_per_batch * slot_time_in_seconds
            cfg.interval = slot_time_in_seconds / cfg.samples_per_slot
        else:
            logging.info(
                "Found attributes sim_duration/sim_interval so using default value "
                "of 1 sample per slot"
            )
            cfg.samples_per_slot = 1
            cfg.slots_per_batch = 0

        logging.debug(f"Read mobility config from stage: {cfg}")
        return Success(value=cfg)

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to extract mobility params: {e}")
        return Failure(code=-1)


# Next step: remove total_user_count if we have it in MobilityParams in the future
def _run_mobility_model(  # pylint: disable=too-many-return-statements
    mobility_params: MobilityParams,
    db_context: DBContextContainer,
    total_user_count: int,
    prim_container: SimPrimContainer,
    panel_id_to_idx: Dict[int, int],
    meters_per_unit: float,
) -> Result[MobilityState]:
    """Run the mobility model and return a MobilityState that owns the user/scatterer data.

    Args:
        mobility_params: Parameters for the mobility model
        db_context: Database context container
        total_user_count: Total number of users (manual + procedural)
        prim_container: SimPrimContainer (source of UE prims and scenario)
        panel_id_to_idx: Mapping from panel ID to index in antenna_info.panels
        meters_per_unit: Conversion factor from stage units to meters

    Returns:
        Result containing MobilityState that owns UserVec/ScattererVec
    """
    mstate = MobilityState(Float3Vec(), Int3Vec(), Int3Vec())

    # Health check (mirrors handler_mobility_sim)
    if check_nvml_health("generate mobility") != 0:
        return Failure(-1)

    db_settings = db_context.db_settings

    # DB init + clear mobility tables (mirrors handler_mobility_sim)
    if create_database_and_tables(db_settings) != 0:
        return Failure(-1)
    if clear_mobility_tables_and_data(db_settings, mstate) != 0:
        return Failure(-1)

    # Generate mobility without StageUsers (new workflow)
    if (
        run_and_validate_mobility(
            prim_container=prim_container,
            mobility_params=mobility_params,
            mstate=mstate,
            total_user_count=total_user_count,
            meters_per_unit=meters_per_unit,
        )
        != 0
    ):
        logging.error("Failed to generate mobility")
        return Failure(-1)

    # Build and deploy user equipment (fills user.params)
    match _build_user_equipments(
        prim_container=prim_container,
        users=mstate.mobility_users,
        panel_id_to_idx=panel_id_to_idx,
    ):
        case Success(value=user_equipments):
            pass
        case Failure(code=c):
            return Failure(c)

    if update_user_equipment(mstate, user_equipments) != 0:
        logging.error("Failed to update user equipment.")
        return Failure(-1)

    # Write mobility results to DB
    if (
        validate_and_write_mobility_data_to_db(
            mstate.mobility_users,
            mstate.mobility_scatterers,
            mobility_params.mcfg,
            db_settings,
        )
        != 0
    ):
        return Failure(-1)

    return Success(mstate)


def _build_scatterer_infos_from_mobility_state(
    mstate: MobilityState,
) -> Result[List[ScattererInfo]]:
    """Build scatterer infos from the MobilityState.

    Args:
        mstate: MobilityState containing scatterers

    Returns:
        Result containing List[ScattererInfo] on success, Failure on error
    """
    scatterers = mstate.mobility_scatterers
    if not scatterers:
        return Success([])

    scatterer_infos: List[ScattererInfo] = []
    for scatterer in scatterers:
        # Set point/rotations to 0 to follow the convention of 1.4.
        scatterer_info, err = build_scatterer_info(
            scatterer_id=scatterer.scatterer_id,
            point=Float3(0.0, 0.0, 0.0),
            rotations=Float3(0.0, 0.0, 0.0),
            velocity_3d=Float3(0.0, 0.0, 0.0),
        )
        if err != 0:
            logging.error(
                f"build_scatterer_info for scatterer {scatterer.scatterer_id} "
                f"failed with error {err}"
            )
            return Failure(err)
        scatterer_infos.append(scatterer_info)

    return Success(scatterer_infos)


def _build_ue_infos_from_mobility_state(
    mstate: MobilityState,
    panels: List[AntennaPanel],
    meters_per_unit: float,
    time_idx: int = 0,
) -> Result[List[RXInfo]]:
    """Build UE infos from the MobilityState.

    Converts users from MobilityState to emsolver RXInfo format.
    Uses build_ue_info (C++ pybind) which creates transformation matrices,
    antenna positions, and rotation angles.

    The workflow mirrors update_ue_info in ue_reader.py:
    1. For each user, extract position and orientation at the given time step
    2. Get user parameters (height, panel, radiated power, mech tilt)
    3. Call build_ue_info to create RXInfo with proper transformations

    Args:
        mstate: MobilityState containing users
        panels: List of antenna panels (emsolver format)
        meters_per_unit: Conversion factor from stage units to meters
        time_idx: Time index to sample user positions (default: 0)

    Returns:
        Result containing List[RXInfo] on success, Failure on error
    """
    users = mstate.mobility_users
    if not users:
        return Success([])

    rx_infos: List[RXInfo] = []
    for user in users:
        params = user.params
        panel_id = params.panel
        if panel_id < 0 or panel_id >= len(panels):
            logging.error(
                f"Invalid panel_id {panel_id} for user {user.user_id}. "
                f"Available panels: 0-{len(panels) - 1}"
            )
            return Failure(-1)

        # Get position and orientation at the specified time step
        # flattened_samples contains Sample objects with point and orientation
        if time_idx >= len(user.flattened_samples):
            logging.error(
                f"Time index {time_idx} out of range for user {user.user_id}. "
                f"Available samples: {len(user.flattened_samples)}"
            )
            return Failure(-2)

        sample = user.flattened_samples[time_idx]
        point = sample.point
        orientation = sample.orientation

        rx_info, err = build_ue_info(
            user_id=user.user_id,
            point=point,
            orientation=orientation,
            user_height_m=params.height,
            user_mech_tilt_deg=params.mech_tilt_degs,
            radiated_power_w=params.radiated_power_w,
            rx_panel=panels[panel_id],
            rx_panel_id=panel_id,
            meters_per_unit=meters_per_unit,
            velocity_3d=Float3(0.0, 0.0, 0.0),
        )
        if err != 0:
            logging.error(
                f"build_ue_info for user {user.user_id} failed with error {err}"
            )
            return Failure(err)

        rx_infos.append(rx_info)

    return Success(rx_infos)


@dataclass
class TrimeshPerTile:
    """Container for trimesh per tile."""

    terrain_meshes: List[trimesh.Trimesh]  # ground_plane + interior floors/ramps
    ground_meshes: List[trimesh.Trimesh]  # ground_plane only: what outdoor actors stand on
    building_meshes: List[trimesh.Trimesh]  # exterior walls/roof only


def _tile_trimesh(
    prim: Usd.Prim,
    mesh_arrays: Dict[str, MeshArrays],
    xform_cache: UsdGeom.XformCache,
) -> Optional[trimesh.Trimesh]:
    """Trimesh of a tile prim: from the arrays the solver read, else from the stage."""
    arrays = mesh_arrays.get(prim.GetPath().pathString)
    if arrays is not None:
        return trimesh_from_arrays(
            arrays.points, arrays.face_indices, arrays.local_to_world
        )
    return read_trimesh_from_prim(prim, xform_cache=xform_cache)


def _read_trimesh_per_tile(
    tile_prim: Usd.Prim, mesh_arrays: Optional[Dict[str, MeshArrays]] = None
) -> Result[TrimeshPerTile]:
    """Read trimesh per tile.

    ``mesh_arrays`` holds the points and face indices the geometry builder
    read for the solver, by prim path; prims found there are built from the
    arrays, the others (and everything when None) are read from the stage.
    """
    try:
        arrays = mesh_arrays if mesh_arrays is not None else {}
        xcache = UsdGeom.XformCache()
        building_meshes = []
        terrain_mesh = _tile_trimesh(tile_prim.GetChild("ground_plane"), arrays, xcache)
        if not terrain_mesh:
            logging.error(
                "Failed to read terrain mesh from /World/ground_plane prim in stage."
            )
            return Failure(-1)

        terrain_meshes = [terrain_mesh]
        bldgs = tile_prim.GetChild("buildings")
        for bldg in bldgs.GetChild("exterior").GetChildren():
            mesh = _tile_trimesh(bldg, arrays, xcache)
            if not mesh:
                logging.error(
                    f"Failed to read building mesh from {bldg.GetPath().pathString} in stage."
                )
                return Failure(-1)
            building_meshes.append(mesh)
        for bldg in bldgs.GetChild("interior").GetChildren():
            mesh = _tile_trimesh(bldg, arrays, xcache)
            if not mesh:
                logging.error(
                    f"Failed to read interior mesh from {bldg.GetPath().pathString} in stage."
                )
                return Failure(-1)
            terrain_meshes.append(mesh)
        return Success(TrimeshPerTile(terrain_meshes, [terrain_mesh], building_meshes))
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error reading trimesh per tile: {e}")
        return Failure(-1)


def _read_mobility_params(
    prim_container: SimPrimContainer,
    mobility_config: MobilityConfig,
    geom_context: GeometryContextContainer,
) -> Result[MobilityParams]:
    """Read mobility parameters from prim container and configs context.

    Args:
        prim_container: SimPrimContainer with all prims
        mobility_config: MobilityConfig to read from
        geom_context: GeometryContextContainer with geometry info

    Returns:
        Result containing MobilityParams on success, Failure on error
    """
    try:
        params = MobilityParams.from_mcfg(mobility_config)

        scenario_prim = prim_container.scenario_prim
        params.enable_urban_mobility = scenario_prim.um_enable_urban_mobility
        if params.enable_urban_mobility:
            logging.debug("Urban mobility is enabled, only pedestrian users.")
            # Only pedestrian users in urban mobility
            params.num_procedural_outdoor_2d_users = 0
        else:
            # No SUMO pedestrians when urban mobility is disabled
            logging.debug("Urban mobility is disabled, no pedestrian users.")
            params.num_sumo_pedestrians = 0

        params.enable_dynamic_scattering = scenario_prim.sim_enable_dynamic_scattering
        params.num_sumo_vehicles = (
            scenario_prim.um_num_vehicles if params.enable_urban_mobility else 0
        )

        # Map-level OSM data for SUMO: the map bundle directory (where a
        # GIS-built map ships map.osm, where other bundled .osm/.pbf files are
        # merged into it, and where a one-time download for the map extent is
        # kept otherwise) and the loaded map's extent.
        stage = prim_container.world_prim.stage
        if stage is not None:
            params.osm_cache_dir = _local_stage_dir(stage.GetRootLayer().identifier)
            params.map_extent = _map_extent_geo(
                prim_container.world_prim.ground_bounds,
                prim_container.world_prim.coordinate_transformer,
            )
            logging.debug(
                f"OSM cache dir: {params.osm_cache_dir}, map extent: {params.map_extent}"
            )
        else:
            logging.debug("No USD stage available — SUMO fetches OSM data per spawn zone")

        # Coordinate transformer
        params.coordinate_transformer = prim_container.world_prim.coordinate_transformer

        # Spawn zone
        params.bbi = geom_context.spawn_zone
        params.global_spawn_zone = spawn_zone_from_bbi(
            geom_context.spawn_zone, rng=params.rng, scale=params.scale
        )

        # Read meshes from tiles (requires USD stage)
        if stage is not None:
            world_in_usd = stage.GetPrimAtPath("/World")
            if not world_in_usd.IsValid():
                logging.error("World prim '/World' not found in USD map")
                return Failure(-1)

            for tile_prim in world_in_usd.GetChildren():
                if not tile_prim.IsValid():
                    continue

                tile_path = tile_prim.GetPath().pathString
                tile_name = tile_path.split("/")[-1]

                if tile_name not in prim_container.world_prim.bbox_window.tiles:
                    continue

                # Ground plane
                match _read_trimesh_per_tile(tile_prim, geom_context.mesh_arrays):
                    case Success(value=trimesh_per_tile):
                        valid_terrain_meshes = [
                            m for m in trimesh_per_tile.terrain_meshes if m is not None
                        ]
                        valid_ground_meshes = [
                            m for m in trimesh_per_tile.ground_meshes if m is not None
                        ]
                        valid_building_meshes = [
                            m for m in trimesh_per_tile.building_meshes if m is not None
                        ]
                        params.terrain_mesh.extend(valid_terrain_meshes)
                        params.ground_mesh.extend(valid_ground_meshes)
                        params.building_meshes.extend(valid_building_meshes)
                    case Failure(code=_):
                        logging.error("Failed to read trimesh per tile")
                        return Failure(-1)

        return Success(params)

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error reading mobility params: {e}")
        return Failure(-1)


# pylint: disable-next=too-many-return-statements
def build_mobility_context(
    prim_container: SimPrimContainer,
    configs_context: ConfigsContextContainer,
    geom_context: GeometryContextContainer,
    db_context: DBContextContainer,
    cal_cfg: Optional[SimConfigCalibration] = None,
) -> Result[MobilityContextContainer]:
    """Build MobilityContextContainer from prim container.

    Args:
        prim_container: SimPrimContainer with all prims
        configs_context: ConfigsContextContainer with antenna info (for panel lookups)
        geom_context: GeometryContextContainer with geometry info
        db_context: DBContextContainer with database configuration
        cal_cfg: Optional calibration config, which skips the layout checks

    Returns:
        Result containing MobilityContextContainer on success, Failure on error
    """
    # Warp compiles the mobility kernels on first use; keep them with the assets
    configure_kernel_cache(warp_kernel_cache_root())
    if not prim_container.ru_prims:
        logging.error("No RU prims found in container")
        return Failure(-1)

    lowest_ru_id = min(prim_container.ru_prims)
    scs_khz = float(prim_container.ru_prims[lowest_ru_id].aerial_gnb_subcarrier_spacing)

    meters_per_unit = prim_container.world_prim.meters_per_unit

    match _extract_mobility_config(
        prim_container.scenario_prim, scs_khz, meters_per_unit
    ):
        case Success(value=mobility_config):
            pass
        case Failure(code=_):
            return Failure(-1)

    match build_ru_infos(
        prim_container.ru_prims,
        configs_context.antenna_context.antenna_info,
        configs_context.antenna_context.panel_id_to_idx,
        meters_per_unit,
    ):
        case Success(value=ru_infos):
            pass
        case Failure(code=_):
            logging.error("Failed to build RU infos")
            return Failure(-1)

    match _read_mobility_params(prim_container, mobility_config, geom_context):
        case Success(value=mobility_params):
            pass
        case Failure(code=_):
            logging.error("Failed to read mobility params")
            return Failure(-1)

    # An RU off the map is refused before the mobility model spends its
    # start-up, and the layout warnings are printed before it too; a
    # calibration reuses the layout of the simulation it calibrates, so it is
    # not checked again.
    if cal_cfg is None:
        match check_layout_before_mobility(
            ru_infos,
            geom_context.spawn_zone,
            prim_container.scenario_prim,
            prim_container.world_prim,
        ):
            case Failure(code=_):
                return Failure(-1)

    match _run_mobility_model(
        mobility_params=mobility_params,
        db_context=db_context,
        total_user_count=mobility_config.users,
        prim_container=prim_container,
        panel_id_to_idx=configs_context.antenna_context.panel_id_to_idx,
        meters_per_unit=meters_per_unit,
    ):
        case Success(value=mstate):
            pass
        case Failure(code=_):
            logging.error("Failed to run mobility model")
            return Failure(-1)

    if cal_cfg is None:
        match check_layout_after_mobility(
            ru_infos,
            mstate.mobility_users,
            prim_container.scenario_prim,
            prim_container.world_prim,
        ):
            case Failure(code=_):
                return Failure(-1)

    # Get emsolver panels for UE info building
    em_panels = list(configs_context.antenna_context.antenna_info.panels)

    match _build_ue_infos_from_mobility_state(
        mstate,
        panels=em_panels,
        meters_per_unit=meters_per_unit,
        time_idx=0,
    ):
        case Success(value=ue_infos):
            pass
        case Failure(code=_):
            logging.error("Failed to build UE infos")
            return Failure(-1)

    match _build_scatterer_infos_from_mobility_state(mstate):
        case Success(value=scatterer_infos):
            pass
        case Failure(code=_):
            logging.error("Failed to build scatterer infos")
            return Failure(-1)

    return Success(
        MobilityContextContainer(
            mobility_config=mobility_config,
            ru_infos=ru_infos,
            mstate=mstate,
            ue_infos=ue_infos,
            scatterer_infos=scatterer_infos,
        )
    )

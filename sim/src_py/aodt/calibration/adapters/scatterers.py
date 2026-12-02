# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate vehicle poses in memory using the simulation's mobility engine."""

import logging
from typing import Sequence, TYPE_CHECKING
from copy import deepcopy
from pathlib import Path

import numpy as np
import trimesh
import warp as wp
from numpy.typing import NDArray

from mobility_model.adapters.aodt import _to_scatterer
from mobility_model.config import MobilityParams
from mobility_model.engines.sumo.sumo_engine import SumoEngine
from mobility_model.utils import (
    CoordinateTransformer,
    clean_actor_ids,
    preprocess_mesh_list,
)
from aodt.fetcher.scenario_prim import ScenarioPrim, create_scenario_prim
from aodt.fetcher.sim_config_parser import SimConfigContainer
from aodt.fetcher.s3_handler import _replace_asset_to_cache
from aodt.fetcher.world_prim import config_xy_to_stage
from aodt.mobility import ScattererVec  # type: ignore[attr-defined]
from aodt.emsolver import MeshVec, ScattererInfo  # type: ignore[attr-defined]
from aodt.sim.scatterer_reader import update_scatterer_info
from aodt.utils.return_wrapper import Success

if TYPE_CHECKING:
    from aodt.dt_server.simulation_objects_container import SimulationObjectsContainer


def scatterer_steps(
    scatterers: ScattererVec, time_indices: Sequence[int], meters_per_unit: float
) -> list[list[ScattererInfo]]:
    """Select raw mobility samples, retaining the solver's ID and pose convention."""
    if not scatterers:
        return []
    lengths = [[len(batch) for batch in car.batch_samples] for car in scatterers]
    if not lengths[0] or not lengths[0][0] or any(row != lengths[0] for row in lengths):
        raise ValueError("cal: scatterer batch lengths differ or are empty")
    if len(set(lengths[0])) != 1:
        raise ValueError("cal: scatterer batches must have uniform sample counts")
    ids = [car.scatterer_id for car in scatterers]
    if len(set(ids)) != len(ids):
        raise ValueError("cal: duplicate scatterer IDs")
    steps = []
    for time_index in time_indices:
        if time_index < 0 or time_index >= sum(lengths[0]):
            raise ValueError(f"cal: scatterer sample {time_index} is unavailable")
        infos, status = update_scatterer_info(time_index, scatterers, meters_per_unit)
        if status:
            raise ValueError(f"cal: scatterer pose conversion failed at {time_index}")
        steps.append(list(infos))
    return steps


def _spawn_ring(
    points_ccw: Sequence[dict[str, float]],
    coordinate_transformer: CoordinateTransformer,
    meters_per_unit: float,
) -> NDArray[np.float64]:
    """Return the spawn polygon in stage units, read as the simulation reads it.

    ``x``/``y`` are metres and ``lat``/``lon`` go through the map's
    projection (``config_xy_to_stage``, the reader's own conversion). The
    points are 2-D, and the car generation reads only their x, y, so z is 0.
    """
    try:
        return np.array(
            [
                [*config_xy_to_stage(p, coordinate_transformer, meters_per_unit), 0.0]
                for p in points_ccw
            ],
            dtype=np.float64,
        )
    except KeyError as err:
        raise ValueError(
            f"cal: spawn polygon point without x/y or lat/lon: {err}"
        ) from err


def _triangle_meshes(meshes: MeshVec) -> list[trimesh.Trimesh]:
    result = []
    for mesh in meshes:
        vertices = np.array([[v.x, v.y, v.z] for v in mesh.mesh_vertices])
        if vertices.size:
            result.append(
                trimesh.Trimesh(
                    vertices=vertices,
                    faces=np.arange(len(vertices)).reshape(-1, 3),
                    process=False,
                )
            )
    return result


def _submitted_scenario(cfg: SimConfigContainer) -> ScenarioPrim:
    """Resolve the submitted Scenario, its asset from the cache when needed."""
    scenario_cfg = deepcopy(cfg.sim.Scenario)
    if not Path(scenario_cfg.default).is_file():
        if not isinstance(_replace_asset_to_cache([scenario_cfg]), Success):
            raise ValueError("cal: cannot resolve cached scenario asset")
    match create_scenario_prim(scenario_cfg):
        case Success(value=scenario):
            return scenario
        case _:
            raise ValueError("cal: cannot resolve car scenario")


def car_grid_error(soc: "SimulationObjectsContainer", time_axis: range) -> str:
    """Describe a car time grid shorter than the timeline window, or "".

    With cars on, the mobility engine samples each car once per step of its
    single batch (calibration requires sim_batches: 1, [BATCHES]):
    ``slots_per_batch * samples_per_slot`` in slot/symbol mode, else
    ``len(arange(0, duration + interval, interval))``. Every timeline index
    needs one of those samples.
    """
    ssr = soc.start_sim_result
    mcfg = ssr.mobility_config
    cfg = soc.sim_cfg_submitted
    geometry = ssr.geometry_info
    if geometry is None or not geometry.scatterer_mesh or cfg is None or mcfg is None:
        return ""
    scenario = _submitted_scenario(cfg)
    if not (scenario.um_enable_urban_mobility and scenario.um_num_vehicles > 0):
        return ""
    if mcfg.slot_symbol_mode:
        samples = mcfg.slots_per_batch * mcfg.samples_per_slot
    else:
        samples = len(np.arange(0.0, mcfg.duration + mcfg.interval, mcfg.interval))
    # The last sampled index, not cal.timeline.end: with step > 1 the window
    # can stop short of end.
    last = time_axis[-1]
    if samples >= last + 1:
        return ""
    return (
        "[CAR_GRID] cars need one sample per timeline step: "
        f"sim_duration={mcfg.duration:g} / sim_interval={mcfg.interval:g} "
        f"gives {samples} samples, "
        f"last timeline index {last} needs {last + 1}"
    )


def build_scatterer_steps(
    soc: "SimulationObjectsContainer", time_axis: range
) -> list[list[ScattererInfo]]:
    """Use submitted scenario and loaded geometry, never stored car trajectories."""
    ssr = soc.start_sim_result
    geometry = ssr.geometry_info
    if geometry is None or not geometry.scatterer_mesh:
        return []
    cfg = soc.sim_cfg_submitted
    if (
        cfg is None
        or soc.cal_config is None
        or soc.cal_config.coordinate_transformer is None
    ):
        raise ValueError(
            "cal: car generation needs submitted scenario and map transform"
        )
    scenario = _submitted_scenario(cfg)
    if scenario.um_num_vehicles <= 0:
        return []
    mcfg = ssr.mobility_config
    if mcfg is None or not mcfg.is_seeded:
        raise ValueError("cal: regenerated cars require sim_is_seeded=true")
    ring = _spawn_ring(
        cfg.gis.spawn_zone.points_ccw,
        soc.cal_config.coordinate_transformer,
        geometry.meters_per_unit,
    )
    if len(ring) < 3 or not np.isfinite(ring).all():
        raise ValueError("cal: car generation needs an explicit valid spawn polygon")
    indoor = round(
        scenario.sim_num_procedural_ues
        * scenario.sim_perc_indoor_procedural_ues
        / 100.0
    )
    params = MobilityParams(
        enable_urban_mobility=True,
        enable_dynamic_scattering=True,
        num_sumo_vehicles=scenario.um_num_vehicles,
        num_sumo_pedestrians=scenario.sim_num_procedural_ues - indoor,
        coordinate_transformer=soc.cal_config.coordinate_transformer,
        spawn_ring=ring,
        duration=mcfg.duration,
        interval=mcfg.interval,
        batches=mcfg.batches,
        scale=mcfg.scale,
        enable_slot_symbol_mode=mcfg.slot_symbol_mode,
        slots_per_batch=mcfg.slots_per_batch,
        samples_per_slot=mcfg.samples_per_slot,
        seed=mcfg.seed,
        rng=np.random.default_rng(mcfg.seed),
    )
    with wp.ScopedDevice(params.device):
        # The calibration terrain is the ground plane and the ground patches,
        # no interior floors, so it is also the ground the SUMO actors stand
        # on: no ground mesh id is needed (``ground_surface_id`` falls back).
        terrain = preprocess_mesh_list(_triangle_meshes(geometry.terrain_mesh))
        buildings = preprocess_mesh_list(_triangle_meshes(geometry.building_mesh))
        params.terrain_mesh_id = terrain.id
        params.buildings_mesh_id = buildings.id
        output = SumoEngine(params).run()
    cars = clean_actor_ids([], output.procedural_scatterers)
    scatterers = ScattererVec([_to_scatterer(car) for car in cars])
    if not scatterers:
        raise ValueError("cal: requested cars but mobility generated none")
    indices = time_axis
    steps = scatterer_steps(scatterers, indices, geometry.meters_per_unit)
    logging.info(
        f"Generated {len(cars)} cars in memory across {len(steps)} trace steps"
    )
    return steps

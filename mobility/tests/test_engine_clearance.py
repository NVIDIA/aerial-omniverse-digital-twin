# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The clearance checks of the SUMO and GPX engines run and see the buildings.

Each engine checks its points with a Warp kernel of the RRT module: SUMO that
no building stands above a vehicle, GPX that a static track keeps clear of the
buildings. The tests launch both checks, and the engine paths around them, on
a small hand-built centimetre map: a point in the open is clear, a point
inside the tower is not, and the vertical rays reach raycast_dist plus
raycast_overshoot.

Run from this directory::

    pytest test_engine_clearance.py -v
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
import trimesh
from numpy.typing import NDArray

from mobility_model import MobilityParams
from mobility_model.config import GPXMobilityRequest
from mobility_model.engines.gpx import gpx_engine
from mobility_model.engines.rrt.rrt_warp import RRTConfig
from mobility_model.engines.sumo import sumo_processor
from mobility_model.utils import preprocess_mesh_list

pytestmark = pytest.mark.gpu

# Centimetre map (scale 100): a 100 m square of ground and a 20 m x 20 m x 30 m
# tower at the origin, walls and roof only.
SCALE = 100.0
GROUND_Z = 23.0
HALF_WIDTH = 5000.0
TOWER_HALF = 1000.0
TOWER_ROOF_Z = GROUND_Z + 3000.0
OPEN = (3000.0, -3000.0)
IN_TOWER = (0.0, 0.0)
ABOVE_GROUND = 100.0  # 1 m
CFG = RRTConfig().for_scale(SCALE)

ClearanceCheck = Callable[[NDArray[np.float64], int, int, float, float], NDArray[np.bool_]]


def _scene() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Return the ground and the tower; the tower keeps its walls and roof, not its floor."""
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ground = trimesh.Trimesh(
        vertices=[(sx * HALF_WIDTH, sy * HALF_WIDTH, GROUND_Z) for sx, sy in corners],
        faces=[[0, 1, 2], [0, 2, 3]],
    )
    width = 2.0 * TOWER_HALF
    height = TOWER_ROOF_Z - GROUND_Z
    lift = np.eye(4)
    lift[2, 3] = GROUND_Z + height / 2.0
    solid = trimesh.creation.box(extents=(width, width, height), transform=lift)
    keep = solid.face_normals[:, 2] > -0.5  # the walls and the roof
    tower = trimesh.Trimesh(vertices=solid.vertices, faces=solid.faces[keep], process=False)
    return ground, tower


@pytest.fixture(name="mesh_ids", scope="module")
def _mesh_ids() -> Iterator[tuple[int, int]]:
    """Yield the Warp ids of the ground and of the tower, alive for the module's tests."""
    ground, tower = _scene()
    terrain = preprocess_mesh_list([ground])
    buildings = preprocess_mesh_list([tower])
    yield terrain.id, buildings.id


def _sumo_check(
    points: NDArray[np.float64],
    terrain_mesh_id: int,
    buildings_mesh_id: int,
    raycast_dist: float,
    raycast_overshoot: float,
) -> NDArray[np.bool_]:
    """Run the SUMO check: no building above the point."""
    # pylint: disable=protected-access
    return sumo_processor._check_points_have_no_building_above(
        points, terrain_mesh_id, buildings_mesh_id, raycast_dist, raycast_overshoot
    )


def _gpx_check(
    points: NDArray[np.float64],
    terrain_mesh_id: int,
    buildings_mesh_id: int,
    raycast_dist: float,
    raycast_overshoot: float,
) -> NDArray[np.bool_]:
    """Run the GPX check at the engine's wall clearance: clear of every building."""
    # pylint: disable=protected-access
    return gpx_engine._check_points_collide_with_buildings(
        points,
        terrain_mesh_id,
        buildings_mesh_id,
        raycast_dist,
        CFG.point_clearance,
        raycast_overshoot,
    )


CHECKS = [pytest.param(_sumo_check, id="sumo"), pytest.param(_gpx_check, id="gpx")]


def _points(*xys: tuple[float, float]) -> NDArray[np.float64]:
    """Return points 1 m above the ground at those x, y."""
    return np.array([(x, y, GROUND_Z + ABOVE_GROUND) for x, y in xys], dtype=np.float64)


@pytest.mark.parametrize("check", CHECKS)
def test_open_point_is_clear_and_tower_point_is_not(
    check: ClearanceCheck, mesh_ids: tuple[int, int]
) -> None:
    """At the engines' scaled distances the open point passes, the one in the tower does not."""
    clear = check(_points(OPEN, IN_TOWER), *mesh_ids, CFG.raycast_dist, CFG.raycast_overshoot)
    assert clear.tolist() == [True, False]


@pytest.mark.parametrize("check", CHECKS)
def test_vertical_ray_reaches_the_overshoot(
    check: ClearanceCheck, mesh_ids: tuple[int, int]
) -> None:
    """The roof 29 m above the point is found at 20 m + 10 m, not at 20 m + 0 m."""
    points = _points(IN_TOWER)
    raycast_dist = 2000.0
    assert check(points, *mesh_ids, raycast_dist, 1000.0).tolist() == [False]
    assert check(points, *mesh_ids, raycast_dist, 0.0).tolist() == [True]


def _track(y: float, x0: float, x1: float, n: int = 5) -> NDArray[np.float64]:
    """Return a SUMO track along x at y: rows (time s, x, y, heading deg, speed), 1 s apart."""
    xs = np.linspace(x0, x1, n)
    speed = (x1 - x0) / (n - 1)
    return np.column_stack(
        (np.arange(n, dtype=np.float64), xs, np.full(n, y), np.full(n, 90.0), np.full(n, speed))
    )


def test_sumo_keeps_the_street_vehicle_and_skips_the_one_through_the_tower(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """A vehicle in the open becomes a scatterer; one driving into the tower is skipped."""
    vehicles = np.stack([_track(OPEN[1], OPEN[0], OPEN[0] + 1000.0), _track(0.0, -1500.0, 1500.0)])
    pedestrians = np.zeros((1, 0, 5, 5), dtype=np.float64)
    with caplog.at_level(logging.WARNING):
        users, scatterers = sumo_processor.process_sumo_trajectories(
            pedestrian_batch_trajectories=pedestrians,
            vehicle_batch_trajectories=vehicles[None],
            terrain_mesh_id=mesh_ids[0],
            buildings_mesh_id=mesh_ids[1],
            scale=SCALE,
            duration=2.0,
            interval=0.5,
        )
    assert not users
    assert [s.scatterer_id for s in scatterers] == [0]
    assert "Skipping vehicle 1 in batch 0 due to building collision" in caplog.text


def _write_gpx(path: Path, params: MobilityParams, xys: list[tuple[float, float]]) -> str:
    """Write a GPX track without timestamps through those stage x, y; return its path."""
    transformer = params.coordinate_transformer
    points = []
    for x, y in xys:
        lat, lon = transformer.ov2geo(x, y)
        points.append(f'<trkpt lat="{lat:.10f}" lon="{lon:.10f}"></trkpt>')
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">\n'
        f"<trk><trkseg>{''.join(points)}</trkseg></trk></gpx>\n",
        encoding="utf-8",
    )
    return str(path)


@pytest.mark.parametrize("through_tower", [False, True])
def test_gpx_static_track_is_checked_against_the_buildings(
    through_tower: bool,
    mesh_ids: tuple[int, int],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A static GPX track runs; a point in the tower is reported, the street track is not."""
    params = MobilityParams(terrain_mesh_id=mesh_ids[0], buildings_mesh_id=mesh_ids[1], scale=SCALE)
    x, y = OPEN
    xys = [(x, y), (x + 600.0, y), (x + 1200.0, y)]
    if through_tower:
        xys[1] = IN_TOWER
    params.gpx_mobility_requests = [
        GPXMobilityRequest(
            user_ids=[7],
            gpx_file_path=_write_gpx(tmp_path / "track.gpx", params, xys),
            use_pathfinding=False,
        )
    ]
    with caplog.at_level(logging.WARNING):
        output = gpx_engine.GPXEngine(params).run()
    assert [user.user_id for user in output.manual_users] == [7]
    reported = "One or more points lie under or inside building geometry" in caplog.text
    assert reported == through_tower

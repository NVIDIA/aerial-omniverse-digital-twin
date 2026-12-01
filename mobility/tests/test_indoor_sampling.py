# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Indoor floor selection and coverage through routing and trajectory sampling."""

from dataclasses import replace

import numpy as np
import pytest
import trimesh

from mobility_model.config import MobilityError, MobilityParams
from mobility_model.engines.rrt import rrt_engine
from mobility_model.engines.rrt.rrt_warp import (
    RRTConfig,
    RRTSolver,
    _rrt_iteration,
    sample_2d_indoor_points,
)
from mobility_model.model import SMP, WP
from mobility_model.spawn import SpawnZone
from mobility_model.utils import preprocess_mesh_list


def plane(z, x0=-3000, x1=3000, y0=-3000, y1=3000):
    """A horizontal floor or roof in a centimetre map."""
    return trimesh.Trimesh(
        vertices=np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        process=False,
    )


@pytest.fixture
def layered_scene():
    """A usable ground floor below a roof and an exposed interior slab."""
    terrain = preprocess_mesh_list([plane(0), plane(1800)])
    buildings = preprocess_mesh_list([plane(1790)])
    ring = np.array(
        [[-1000.0, -1000.0, 0], [1000.0, -1000.0, 0], [1000.0, 1000.0, 0], [-1000.0, 1000.0, 0]]
    )
    zone = SpawnZone.from_ring(ring, np.random.default_rng(4))
    return terrain, buildings, zone


def solver_for(scene, indoor=True, cfg=None):
    """Keep the mesh owners alive in the caller for the lifetime of this solver."""
    terrain, buildings, zone = scene
    return RRTSolver(
        is_3d=False,
        terrain_mesh_id=terrain.id,
        buildings_mesh_id=buildings.id,
        global_spawn_zone=zone,
        rrt_cfg=cfg or RRTConfig(),
        rng=np.random.default_rng(4),
        require_indoor=indoor,
    )


def test_indoor_waypoints_keep_the_validated_floor(layered_scene):
    """Routing cannot lift an indoor floor point onto a higher slab."""
    solver = solver_for(layered_scene)
    points = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    assert solver.inside_buildings(points).all()
    path = solver.waypoint_rrt(WP.build(points, np.full(2, 100.0)))
    np.testing.assert_array_equal(path[:, WP.XYZ], points)


def test_outdoor_projection_is_unchanged(layered_scene):
    """Outdoor routing still applies its existing terrain projection policy."""
    solver = solver_for(layered_scene, indoor=False)
    points = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    path = solver.waypoint_rrt(WP.build(points, np.full(2, 100.0)))
    np.testing.assert_allclose(path[:, WP.Z], 1800.0)


def test_indoor_sampler_rejects_the_exterior_roof_surface():
    """A ray starting on a roof must not mistake that roof for a ceiling."""
    terrain = preprocess_mesh_list([plane(0), plane(1800)])
    buildings = preprocess_mesh_list([plane(1800)])

    class RoofSpawn:
        def sample(self, n_samples):
            return np.tile([0.0, 0.0, 1800.0], (n_samples, 1))

    with pytest.raises(MobilityError, match="No collision-free points"):
        sample_2d_indoor_points(
            n_samples=4,
            buildings_mesh_id=buildings.id,
            terrain_mesh_id=terrain.id,
            spawn_zone=RoofSpawn(),
            point_clearance=500.0,
            z_offset=0.0,
            raycast_dist=100000.0,
            ground_offset=0.0,
            rng=np.random.default_rng(4),
        )


@pytest.mark.parametrize("speed", [0.0, 100.0])
def test_indoor_solver_rejects_outside_waypoints(layered_scene, speed):
    """Static actors and moving actors both require indoor endpoints."""
    solver = solver_for(layered_scene)
    points = np.array([[0.0, 0.0, 1800.0], [100.0, 0.0, 1800.0]])
    assert len(solver.waypoint_rrt(WP.build(points, np.full(2, speed)))) == 0


def test_static_paths_apply_the_indoor_endpoint_check(layered_scene):
    """``static_waypoint_paths`` rejects the waypoint sets ``waypoint_rrt`` rejects."""
    solver = solver_for(layered_scene)
    inside = WP.build(np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]]), np.zeros(2))
    outside = WP.build(np.array([[0.0, 0.0, 1800.0], [100.0, 0.0, 1800.0]]), np.zeros(2))
    kept, rejected = solver.static_waypoint_paths([inside, outside])
    np.testing.assert_array_equal(kept, solver.waypoint_rrt(inside))
    np.testing.assert_array_equal(kept[:, WP.Z], 0.0)
    assert len(rejected) == 0


def courtyard_scene():
    """A U-shaped roof over a continuous walkable floor, with an open courtyard."""
    terrain = preprocess_mesh_list([plane(0)])
    buildings = preprocess_mesh_list(
        [
            plane(1000, -500, -100, -500, 500),
            plane(1000, 100, 500, -500, 500),
            plane(1000, -500, 500, 100, 500),
        ]
    )
    ring = np.array(
        [[-500.0, -500.0, 0], [500.0, -500.0, 0], [500.0, 500.0, 0], [-500.0, 500.0, 0]]
    )
    zone = SpawnZone.from_ring(ring, np.random.default_rng(4))
    return terrain, buildings, zone


def test_indoor_edges_cannot_cross_an_open_courtyard():
    """Indoor endpoints are insufficient when the middle of an edge is outdoors."""
    scene = courtyard_scene()
    terrain, buildings, _ = scene
    start = np.array([[-200.0, 0.0, 0.0]])
    goal = np.array([[200.0, 0.0, 0.0]])
    args = dict(
        nearest_nodes=start,
        new_nodes=goal,
        total_samples=1,
        buildings_mesh_id=buildings.id,
        terrain_mesh_id=terrain.id,
        path_clearance=10.0,
        ground_clearance=10.0,
    )
    assert _rrt_iteration(**args).all()
    assert not _rrt_iteration(**args, require_indoor=True).any()


def test_probe_spacing_is_bounded_by_the_path_clearance():
    """A terrain tolerance wider than the courtyard cannot space the probes past it."""
    scene = courtyard_scene()
    terrain, buildings, _ = scene
    start = np.array([-200.0, 0.0, 0.0])
    goal = np.array([[200.0, 0.0, 0.0]])
    # Probes 400 apart straddle the 200 wide courtyard.
    assert _rrt_iteration(
        nearest_nodes=start[None, :],
        new_nodes=goal,
        total_samples=1,
        buildings_mesh_id=buildings.id,
        terrain_mesh_id=terrain.id,
        path_clearance=50.0,
        ground_clearance=400.0,
        require_indoor=True,
        indoor_sample_spacing=400.0,
    ).all()
    cfg = replace(RRTConfig(), path_clearance=50.0, terrain_tolerance_height=400.0)
    solver = solver_for(scene, cfg=cfg)
    assert not solver.connected_points(start, goal).any()


def test_smoothing_keeps_the_indoor_detour():
    """Smoothing cannot shortcut a covered path across the uncovered centre."""
    scene = courtyard_scene()
    cfg = replace(RRTConfig(), path_clearance=10.0, terrain_tolerance_height=10.0)
    solver = solver_for(scene, cfg=cfg)
    points = np.array(
        [[-200.0, 0.0, 0.0], [-200.0, 200.0, 0.0], [200.0, 200.0, 0.0], [200.0, 0.0, 0.0]]
    )
    path = np.array(solver._smooth_path(list(points)))
    assert len(path) > 2
    for start, end in zip(path[:-1], path[1:]):
        samples = np.linspace(start, end, 101)
        assert solver.inside_buildings(samples).all()


def test_engine_emits_indoor_samples_on_the_selected_floor(layered_scene, monkeypatch):
    """The complete indoor generation path preserves heights through interpolation."""
    terrain, buildings, zone = layered_scene
    points = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0]])
    monkeypatch.setattr(rrt_engine, "sample_2d_outdoor_points", lambda **kwargs: points)
    monkeypatch.setattr(rrt_engine, "sample_2d_indoor_points", lambda *args, **kwargs: points)
    params = MobilityParams(
        terrain_mesh_id=terrain.id,
        buildings_mesh_id=buildings.id,
        global_spawn_zone=zone,
        num_procedural_indoor_2d_users=2,
        duration=2.0,
        interval=0.1,
        min_speed=0.5,
        max_speed=0.5,
        scale=100.0,
        rng=np.random.default_rng(4),
    )
    result = rrt_engine.RRT2Engine(params).run()
    assert len(result.procedural_users) == 2
    validator = solver_for(layered_scene)
    for user in result.procedural_users:
        assert user.is_indoor_mobility
        for batch in user.batches:
            assert len(batch.samples) > 2
            np.testing.assert_allclose(batch.samples[:, SMP.Z], 0.0)
            assert validator.inside_buildings(batch.samples[:, SMP.XYZ]).all()


def test_engine_drops_users_whose_samples_leave_building_coverage(
    layered_scene, monkeypatch, caplog
):
    """A missed path constraint cannot silently export outdoor samples as indoor."""
    terrain, buildings, zone = layered_scene
    points = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    monkeypatch.setattr(rrt_engine, "sample_2d_outdoor_points", lambda **kwargs: points)
    monkeypatch.setattr(rrt_engine, "sample_2d_indoor_points", lambda *args, **kwargs: points)
    postprocess = rrt_engine._postprocess_waypoint_trajectory

    def outside_samples(**kwargs):
        waypoints, samples = postprocess(**kwargs)
        samples[len(samples) // 2, SMP.Z] = 1800.0
        return waypoints, samples

    monkeypatch.setattr(rrt_engine, "_postprocess_waypoint_trajectory", outside_samples)
    params = MobilityParams(
        terrain_mesh_id=terrain.id,
        buildings_mesh_id=buildings.id,
        global_spawn_zone=zone,
        num_procedural_indoor_2d_users=1,
        duration=2.0,
        interval=0.1,
        min_speed=0.5,
        max_speed=0.5,
        scale=100.0,
        rng=np.random.default_rng(4),
    )
    result = rrt_engine.RRT2Engine(params).run()
    assert result.procedural_users == []
    assert "leaves building coverage" in caplog.text


# Two closed rooms on a shared ground floor, 10 m apart, in a centimetre map:
# nothing an actor can walk joins them.
ROOM_HALF = 1000.0
ROOM_CENTRES = (-1500.0, 1500.0)
ROOM_HEIGHT = 1000.0


def closed_box(x0, x1, y0, y1, z0, z1):
    """Return a watertight box, as a building shell."""
    lift = np.eye(4)
    lift[:3, 3] = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
    return trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0), transform=lift)


def two_rooms_scene():
    """Two closed rooms whose floor is the ground, with a spawn zone over both."""
    terrain = preprocess_mesh_list([plane(0, -4000, 4000, -4000, 4000)])
    buildings = preprocess_mesh_list(
        [
            closed_box(c - ROOM_HALF, c + ROOM_HALF, -ROOM_HALF, ROOM_HALF, -10.0, ROOM_HEIGHT)
            for c in ROOM_CENTRES
        ]
    )
    ring = np.array(
        [[-3000.0, -2000.0, 0], [3000.0, -2000.0, 0], [3000.0, 2000.0, 0], [-3000.0, 2000.0, 0]]
    )
    zone = SpawnZone.from_ring(ring, np.random.default_rng(4))
    return terrain, buildings, zone


def room_of(points):
    """Which room each point is in: 0 for the left, 1 for the right, -1 for neither."""
    x = np.asarray(points)[:, 0]
    return np.where(
        np.abs(x - ROOM_CENTRES[0]) < ROOM_HALF,
        0,
        np.where(np.abs(x - ROOM_CENTRES[1]) < ROOM_HALF, 1, -1),
    )


def test_unreached_goal_ends_the_route_instead_of_stitching():
    """The route to a goal the tree cannot reach ends at the tree's farthest node, standing."""
    scene = two_rooms_scene()
    cfg = replace(RRTConfig(), max_iterations=30, batch_size=32)
    solver = solver_for(scene, cfg=cfg)
    waypoints = WP.build(
        np.array([[ROOM_CENTRES[0], 0.0, 0.0], [ROOM_CENTRES[1], 0.0, 0.0]]), np.full(2, 100.0)
    )
    path = solver.waypoint_rrt(waypoints, any_valid_path=True)
    assert len(path) >= 2
    assert (room_of(path[:, WP.XYZ]) == 0).all()
    assert path[-1, WP.SPEED] == 0.0
    assert not rrt_engine._route_walks_to(path, waypoints)
    # the route never crosses the gap: every leg stays under the left room's roof
    for start, end in zip(path[:-1, WP.XYZ], path[1:, WP.XYZ]):
        assert solver.inside_buildings(np.linspace(start, end, 51)).all()


def test_procedural_goals_come_from_the_actors_own_room():
    """A procedural actor is only sent to clear points a chain of clear legs joins to its start."""
    scene = two_rooms_scene()
    terrain, buildings, zone = scene
    solver = solver_for(scene)
    grid = np.array(
        [
            [c + dx, dy, 0.0]
            for c in ROOM_CENTRES
            for dx in range(-800, 801, 400)
            for dy in range(-800, 801, 400)
        ],
        dtype=np.float64,
    )
    start = grid[0]
    pool = rrt_engine._reachable_goal_pool(solver, start, grid, goal_radius=5000.0)
    assert len(pool) == len(grid) // 2 - 1
    assert (room_of(pool) == 0).all()

    trajectories = rrt_engine._run_procedural_trajectories(
        rrt_solver=solver,
        clear_points=grid,
        batches=1,
        num_actors=4,
        min_speed=1.0,
        max_speed=1.0,
        scale=100.0,
        duration=3.0,
        rng=np.random.default_rng(4),
    )
    assert len(trajectories) == 4
    for _, _, path in trajectories:
        rooms = room_of(path[:, WP.XYZ])
        assert (rooms == rooms[0]).all() and rooms[0] >= 0
        assert rrt_engine._route_length(path) > 0.0
        assert path[-1, WP.SPEED] == 0.0


def test_actor_without_a_goal_pool_stands_at_speed_zero(layered_scene):
    """A lone clear point leaves an actor no goal: its one-row route reports no speed."""
    solver = solver_for(layered_scene, indoor=False)
    trajectories = rrt_engine._run_procedural_trajectories(
        rrt_solver=solver,
        clear_points=np.array([[0.0, 0.0, 0.0]]),
        batches=1,
        num_actors=1,
        min_speed=1.0,
        max_speed=1.0,
        scale=100.0,
        duration=3.0,
        rng=np.random.default_rng(4),
    )
    assert len(trajectories) == 1
    path = trajectories[0][2]
    assert len(path) == 1
    assert path[0, WP.SPEED] == 0.0


def test_fallback_node_within_reach_tolerance_is_not_the_goal(monkeypatch):
    """A fallback ending near the goal, its connection blocked, ends the route there."""
    scene = two_rooms_scene()
    solver = solver_for(scene)
    start = np.array([ROOM_CENTRES[0], 0.0, 0.0])
    goal = np.array([ROOM_CENTRES[1], 0.0, 0.0])
    near = goal - np.array([100.0, 0.0, 0.0])  # inside goal_reach_tolerance (150)
    waypoints = WP.build(np.array([start, goal]), np.full(2, 100.0))
    monkeypatch.setattr(solver, "_rrt", lambda **kwargs: [kwargs["start"], near])
    path = solver.waypoint_rrt(waypoints, any_valid_path=True)
    np.testing.assert_array_equal(path[-1, WP.XYZ], near)
    assert path[-1, WP.SPEED] == 0.0
    assert not rrt_engine._route_walks_to(path, waypoints)
    # the goal itself, appended by a successful _rrt, still completes the route
    monkeypatch.setattr(solver, "_rrt", lambda **kwargs: [kwargs["start"], kwargs["goal"]])
    path = solver.waypoint_rrt(waypoints, any_valid_path=True)
    np.testing.assert_array_equal(path[-1, WP.XYZ], goal)
    assert rrt_engine._route_walks_to(path, waypoints)


class PointSpawn:
    """A spawn zone that always yields one point."""

    def __init__(self, point):
        """Keep the point every sample repeats."""
        self._point = np.asarray(point, dtype=np.float64)

    def sample(self, n_samples):
        """Return ``n_samples`` copies of the point."""
        return np.tile(self._point, (n_samples, 1))


def sample_indoor_at(terrain, buildings, point):
    """Return the indoor sampler's points for a spawn that always yields ``point``."""
    return sample_2d_indoor_points(
        n_samples=4,
        buildings_mesh_id=buildings.id,
        terrain_mesh_id=terrain.id,
        spawn_zone=PointSpawn(point),
        point_clearance=500.0,
        z_offset=0.0,
        raycast_dist=100000.0,
        ground_offset=0.0,
        rng=np.random.default_rng(4),
    )


def test_indoor_sampler_accepts_a_point_on_a_slab_inside_a_shell():
    """A floor slab six metres under the roof of a closed shell is indoors."""
    terrain = preprocess_mesh_list([plane(0), plane(600, -1400, 1400, -1400, 1400)])
    buildings = preprocess_mesh_list([closed_box(-1500, 1500, -1500, 1500, -10.0, 1200.0)])
    points = sample_indoor_at(terrain, buildings, [0.0, 0.0, 650.0])
    np.testing.assert_allclose(points, [[0.0, 0.0, 600.0]] * 4)


@pytest.mark.parametrize(
    "box, name",
    [
        ((-1500, 1500, -1500, 1500, 800.0, 1800.0), "an overhang eight metres up"),
        ((-1500, 1500, -1500, 1500, 10.0, 110.0), "a one metre tall box"),
    ],
)
def test_indoor_sampler_rejects_a_point_under_a_building_it_is_not_inside(box, name):
    """A building face overhead does not make a point indoors: the body must be in the shell."""
    terrain = preprocess_mesh_list([plane(0)])
    buildings = preprocess_mesh_list([closed_box(*box)])
    with pytest.raises(MobilityError, match="No collision-free points"):
        sample_indoor_at(terrain, buildings, [0.0, 0.0, 5.0])

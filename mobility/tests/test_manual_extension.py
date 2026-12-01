# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Extending a manual actor's route only goes where the actor can get to.

A manual user whose authored route is shorter than speed * duration walks on
to clear points drawn around it.  Those used to be drawn from the whole 50 m
sampling box regardless of what stands between: a user in a courtyard drew
goals on the streets outside and the run died with "no valid path" (NVBug
6840748).  Now only clear points joined to the user by clear straight legs are
drawn, near the route first; a user that cannot be extended at all follows
its authored waypoints and stands, and only unreachable *authored* waypoints
raise.

Two follow-ups from the review of that fix: a user whose route ends before
the duration (its authored legs alone, or one reachable clear point) stands
at speed 0 rather than at the final waypoint's speed, and a pool of one
clear point ends the extension instead of being drawn for ever.

Run from this directory::

    pytest test_manual_extension.py -v
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence

import numpy as np
import pytest
import trimesh
from numpy.typing import NDArray

from mobility_model import MobilityError, SpawnZone
from mobility_model.engines.rrt import rrt_engine
from mobility_model.engines.rrt.rrt_warp import RRTSolver, sample_2d_outdoor_points
from mobility_model.model import Actor, Batch, MobilityUser, WP
from mobility_model.utils import preprocess_mesh_list, sample_trajectory

pytestmark = pytest.mark.gpu

# Centimetre map: a 400 m square of ground, a closed block of four 2 m thick,
# 12 m tall walls around a 30 m x 30 m courtyard (room for clear points 5 m
# off the walls), and a second block around an 8 m x 8 m yard, too tight for
# any clear point.  The streets around both are open ground.
SCALE = 100.0
GROUND_Z = 0.0
HALF_WIDTH = 20000.0
WALL = 200.0
ROOF_Z = GROUND_Z + 1200.0
YARD_HALF = 1500.0
YARD_CENTRE = (0.0, 0.0)
TIGHT_HALF = 400.0
TIGHT_CENTRE = (9000.0, 9000.0)
STREET = (-9000.0, -9000.0)
STREET_2 = (-9000.0, -8000.0)

SEED = 3
SPEED_MPS = 1.5
Trajectories = list[tuple[int, int, NDArray[np.float64]]]


def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    """Return an axis-aligned building standing on the ground: walls and roof, no bottom."""
    transform = np.eye(4)
    transform[:3, 3] = [(x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0]
    box = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0), transform=transform)
    return trimesh.Trimesh(
        vertices=box.vertices, faces=box.faces[box.face_normals[:, 2] > -0.5], process=False
    )


def _quad(x0: float, x1: float, y0: float, y1: float, z: float) -> trimesh.Trimesh:
    """Return a horizontal rectangle, two triangles."""
    return trimesh.Trimesh(
        vertices=np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
    )


def _block(centre: tuple[float, float], half: float) -> list[trimesh.Trimesh]:
    """Four walls closing a square yard of that half width around ``centre``."""
    cx, cy = centre
    outer = half + WALL
    return [
        _box(cx - outer, cx + outer, cy + half, cy + outer, GROUND_Z, ROOF_Z),
        _box(cx - outer, cx + outer, cy - outer, cy - half, GROUND_Z, ROOF_Z),
        _box(cx - outer, cx - half, cy - half, cy + half, GROUND_Z, ROOF_Z),
        _box(cx + half, cx + outer, cy - half, cy + half, GROUND_Z, ROOF_Z),
    ]


def _ring() -> NDArray[np.float64]:
    return np.array(
        [
            [-HALF_WIDTH, -HALF_WIDTH, GROUND_Z],
            [HALF_WIDTH, -HALF_WIDTH, GROUND_Z],
            [HALF_WIDTH, HALF_WIDTH, GROUND_Z],
            [-HALF_WIDTH, HALF_WIDTH, GROUND_Z],
        ]
    )


@pytest.fixture(name="mesh_ids", scope="module")
def _mesh_ids() -> Iterator[tuple[int, int]]:
    """Yield the Warp (terrain, buildings) mesh ids, kept alive for the module's tests."""
    ground = _quad(-HALF_WIDTH, HALF_WIDTH, -HALF_WIDTH, HALF_WIDTH, GROUND_Z)
    buildings = _block(YARD_CENTRE, YARD_HALF) + _block(TIGHT_CENTRE, TIGHT_HALF)
    wp_terrain = preprocess_mesh_list([ground])
    wp_buildings = preprocess_mesh_list(buildings)
    yield wp_terrain.id, wp_buildings.id


def _cfg() -> rrt_engine.RRTConfig:
    return rrt_engine._rrt_cfg.for_scale(SCALE)  # pylint: disable=protected-access


def _solver(mesh_ids: tuple[int, int], rng: np.random.Generator) -> RRTSolver:
    return RRTSolver(
        is_3d=False,
        terrain_mesh_id=mesh_ids[0],
        buildings_mesh_id=mesh_ids[1],
        rrt_cfg=_cfg(),
        rng=rng,
        global_spawn_zone=SpawnZone.from_ring(_ring(), rng),
    )


def _user(user_id: int, points: Sequence[tuple[float, float]], speed_mps: float) -> MobilityUser:
    route = np.array([(*p, 0.0) for p in points], dtype=np.float64)
    return MobilityUser(
        user_id=user_id,
        is_manual=True,
        is_manual_mobility=True,
        batches=[
            Batch(
                waypoints=WP.build(positions=route, speeds=np.full(len(route), speed_mps * SCALE))
            )
        ],
    )


def _run(actors: list[Actor], mesh_ids: tuple[int, int], duration: float) -> Trajectories:
    rng = np.random.default_rng(SEED)
    # pylint: disable-next=protected-access
    return rrt_engine._run_manual_trajectories(
        rrt_solver=_solver(mesh_ids, rng),
        rrt_cfg=_cfg(),
        manual_actors=actors,
        min_speed=SPEED_MPS,
        max_speed=SPEED_MPS,
        scale=SCALE,
        duration=duration,
        is_3d=False,
        rng=rng,
    )


def _in_yard(
    xy: NDArray[np.float64], centre: tuple[float, float], half: float
) -> NDArray[np.bool_]:
    return np.asarray(np.all(np.abs(xy - np.array(centre)) < half, axis=1), dtype=bool)


def _clear_points_around(
    solver: RRTSolver, point: tuple[float, float], rng: np.random.Generator
) -> NDArray[np.float64]:
    """The outdoor clear points the engine samples in the 50 m box around a waypoint."""
    wps = WP.build(positions=np.array([(*point, 0.0)]), speeds=np.zeros(1))
    cfg = _cfg()
    return np.asarray(
        sample_2d_outdoor_points(
            n_samples=cfg.n_outdoor_point_samples,
            buildings_mesh_id=solver._buildings_mesh_id,  # pylint: disable=protected-access
            terrain_mesh_id=solver._terrain_mesh_id,  # pylint: disable=protected-access
            spawn_zone=SpawnZone.from_waypoints(
                waypoints=wps, rng=rng, buffer=50.0 * SCALE, scale=SCALE
            ),
            point_clearance=cfg.point_clearance,
            z_offset=cfg.raycast_dist,
            raycast_dist=cfg.raycast_dist * 2.0,
            ground_offset=cfg.ground_offset,
            raycast_overshoot=cfg.raycast_overshoot,
            rng=rng,
        )
    )


def test_connected_points_are_the_ones_inside_the_courtyard(mesh_ids: tuple[int, int]) -> None:
    """From the yard, the clear points in the yard are joined and the street ones are not."""
    rng = np.random.default_rng(SEED)
    solver = _solver(mesh_ids, rng)
    points = _clear_points_around(solver, YARD_CENTRE, rng)
    inside = _in_yard(points[:, :2], YARD_CENTRE, YARD_HALF)
    assert inside.any() and (~inside).any(), "the box must hold yard and street points"
    joined = solver.connected_points(np.array([*YARD_CENTRE, 0.0]), points)
    assert joined.tolist() == inside.tolist()
    # from the street, the yard is the far side of a wall; the graph is
    # conservative, so not every street point need be joined, but some are
    joined = solver.connected_points(np.array([*STREET, 0.0]), points)
    assert not joined[inside].any()
    assert joined[~inside].any()
    # a start off the terrain joins nothing
    off = np.array([HALF_WIDTH * 3.0, 0.0, 0.0])
    assert not solver.connected_points(off, points).any()
    assert solver.connected_points(off, points[:0]).shape == (0,)


def test_extension_goals_stay_in_the_courtyard(mesh_ids: tuple[int, int]) -> None:
    """The goals a yard user may be extended to are the yard's clear points, flagged joined."""
    rng = np.random.default_rng(SEED)
    solver = _solver(mesh_ids, rng)
    wps = WP.build(positions=np.array([(*YARD_CENTRE, 0.0)]), speeds=np.array([SPEED_MPS * SCALE]))
    points = _clear_points_around(solver, YARD_CENTRE, rng)
    # pylint: disable-next=protected-access
    goals, joined = rrt_engine._extension_goals(solver, wps, points)
    assert joined
    assert _in_yard(goals[:, :2], YARD_CENTRE, YARD_HALF).all()
    assert len(goals) == len(np.unique(goals, axis=0))
    # most of the box's clear points were on the streets: that is the bug
    assert len(goals) < len(np.unique(points, axis=0)) / 2


def test_extension_goals_fall_back_to_the_nearest_when_none_is_joined(
    mesh_ids: tuple[int, int],
) -> None:
    """In the tight yard no clear point is joined: the nearest few are offered, flagged so."""
    rng = np.random.default_rng(SEED)
    solver = _solver(mesh_ids, rng)
    wps = WP.build(positions=np.array([(*TIGHT_CENTRE, 0.0)]), speeds=np.array([SPEED_MPS * SCALE]))
    points = _clear_points_around(solver, TIGHT_CENTRE, rng)
    assert not _in_yard(points[:, :2], TIGHT_CENTRE, TIGHT_HALF).any()
    # pylint: disable-next=protected-access
    goals, joined = rrt_engine._extension_goals(solver, wps, points)
    assert not joined
    assert len(goals) == rrt_engine._FALLBACK_GOALS  # pylint: disable=protected-access
    dists = np.linalg.norm(goals[:, :2] - np.array(TIGHT_CENTRE), axis=1)
    assert np.all(np.diff(dists) >= 0.0)
    all_dists = np.sort(
        np.linalg.norm(np.unique(points, axis=0)[:, :2] - np.array(TIGHT_CENTRE), axis=1)
    )
    assert dists == pytest.approx(all_dists[: len(goals)])


def test_extend_waypoints_draws_near_the_route_first() -> None:
    """With a goal radius the goals come from the clear points within it; without, from all."""
    rng = np.random.default_rng(SEED)
    wps = WP.build(positions=np.array([[0.0, 0.0, 0.0]]), speeds=np.array([100.0]))
    near = np.column_stack([np.linspace(100.0, 900.0, 9), np.zeros(9), np.zeros(9)])
    far = np.column_stack([np.linspace(5000.0, 9000.0, 9), np.zeros(9), np.zeros(9)])
    clear = np.vstack([near, far])
    for _ in range(20):
        ext = rrt_engine.extend_waypoints(
            waypoints=wps,
            clear_points=clear,
            speed=100.0,
            duration=1.0,
            rng=rng,
            goal_radius=1000.0,
        )
        assert len(ext) >= 2 and np.all(ext[1:, WP.X] <= 900.0 + 1000.0 * (len(ext) - 2) + 1e-9)
        assert ext[1, WP.X] <= 900.0
    # nothing within the radius: all the clear points are drawn from
    ext = rrt_engine.extend_waypoints(
        waypoints=wps, clear_points=far, speed=100.0, duration=1.0, rng=rng, goal_radius=1000.0
    )
    assert ext[1, WP.X] >= 5000.0
    # no radius: the former behaviour, any clear point
    drawn = {
        float(
            rrt_engine.extend_waypoints(
                waypoints=wps, clear_points=clear, speed=100.0, duration=1.0, rng=rng
            )[1, WP.X]
        )
        for _ in range(60)
    }
    assert any(x >= 5000.0 for x in drawn)


@pytest.mark.parametrize("duration", [1.0, 20.0])
def test_a_courtyard_user_walks_inside_the_courtyard(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture, duration: float
) -> None:
    """One waypoint in the yard, speed > 0: a route, inside the yard, no error, no warning."""
    caplog.set_level(logging.DEBUG)
    trajectories = _run([_user(1, [YARD_CENTRE], SPEED_MPS)], mesh_ids, duration)
    assert [user_id for _, user_id, _ in trajectories] == [1]
    route = trajectories[0][2]
    assert len(route) >= 2
    assert _in_yard(route[:, WP.X : WP.Y + 1], YARD_CENTRE, YARD_HALF).all()
    assert route[0, WP.SPEED] > 0.0, "the user walks"
    length = np.linalg.norm(np.diff(route[:, WP.XYZ], axis=0), axis=1).sum()
    assert length >= SPEED_MPS * SCALE * duration - 1e-6
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_user_in_a_tight_yard_stands_with_a_warning(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """No clear point in the yard, none reachable outside: the user stands, the run goes on."""
    caplog.set_level(logging.DEBUG)
    trajectories = _run(
        [_user(2, [TIGHT_CENTRE], SPEED_MPS), _user(3, [STREET], SPEED_MPS)], mesh_ids, 5.0
    )
    assert [user_id for _, user_id, _ in trajectories] == [2, 3]
    stuck = trajectories[0][2]
    assert stuck[:, WP.X].tolist() == [TIGHT_CENTRE[0]] * 2
    assert stuck[:, WP.Y].tolist() == [TIGHT_CENTRE[1]] * 2
    assert stuck[0, WP.SPEED] == 0.0
    walker = trajectories[1][2]
    assert len(walker) >= 2 and walker[0, WP.SPEED] > 0.0
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].startswith(
        "UE 2: no outdoor route from its last waypoint at (90.00, 90.00) m"
    )
    assert "stands at the last one" in warnings[0]
    attempts = [r for r in caplog.records if "no route to extension goal" in r.getMessage()]
    assert len(attempts) == rrt_engine._EXTENSION_ATTEMPTS  # pylint: disable=protected-access


def test_a_route_into_a_closed_yard_raises(mesh_ids: tuple[int, int]) -> None:
    """Authored waypoints on both sides of a wall: that is an authoring error and still raises."""
    with pytest.raises(MobilityError, match="between its authored waypoints"):
        _run([_user(4, [STREET, YARD_CENTRE], SPEED_MPS)], mesh_ids, 5.0)


def test_a_street_user_is_extended_as_before(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """A user with everything around it reachable keeps walking, no warning."""
    caplog.set_level(logging.DEBUG)
    trajectories = _run([_user(5, [STREET, STREET_2], SPEED_MPS)], mesh_ids, 30.0)
    route = trajectories[0][2]
    length = np.linalg.norm(np.diff(route[:, WP.XYZ], axis=0), axis=1).sum()
    assert length >= SPEED_MPS * SCALE * 30.0 - 1e-6
    assert route[0, WP.XYZ].tolist()[:2] == list(STREET)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_extend_waypoints_stops_when_the_only_goal_is_reached() -> None:
    """A pool of one clear point: the actor walks to it once and the route ends there.

    Drawing it again added no distance, so the loop never ended (a review
    finding on the fix of NVBug 6840748: the connectivity filter can leave
    one goal).
    """
    rng = np.random.default_rng(SEED)
    wps = WP.build(positions=np.array([[0.0, 0.0, 0.0]]), speeds=np.array([100.0]))
    only = np.array([[50.0, 0.0, 0.0]])
    for radius in (None, 1000.0):
        ext = rrt_engine.extend_waypoints(
            waypoints=wps,
            clear_points=only,
            speed=100.0,
            duration=2.0,
            rng=rng,
            goal_radius=radius,
        )
        assert ext[:, WP.XYZ].tolist() == [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]]
        assert ext[1, WP.SPEED] == 100.0
    # the one clear point is the waypoint itself: nothing to walk to
    ext = rrt_engine.extend_waypoints(
        waypoints=wps, clear_points=wps[:, WP.XYZ], speed=100.0, duration=2.0, rng=rng
    )
    assert len(ext) == 1
    # two points: the actor walks back and forth to the duration, as before
    two = np.array([[50.0, 0.0, 0.0], [-50.0, 0.0, 0.0]])
    ext = rrt_engine.extend_waypoints(
        waypoints=wps, clear_points=two, speed=100.0, duration=2.0, rng=rng
    )
    assert np.linalg.norm(np.diff(ext[:, WP.XYZ], axis=0), axis=1).sum() >= 200.0
    assert len(ext) == 4


def _sampled(
    route: NDArray[np.float64], duration: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The positions and speeds ``sample_trajectory`` draws from a route, one a second."""
    _, pos, _, speeds, _, _ = sample_trajectory(
        positions=route[:, WP.XYZ],
        speeds=route[:, WP.SPEED],
        stops=route[:, WP.STOP],
        azimuth_offsets=route[:, WP.AZI_OFFSET],
        duration=duration,
        interval=1.0,
    )
    return pos, speeds


def _assert_walks_5m_east_then_stands(route: NDArray[np.float64], duration: float) -> None:
    """A route from the yard centre to 5 m east of it, 10 s: at 1.5 m/s there after 3.33 s."""
    assert route[0, WP.X : WP.Y + 1].tolist() == list(YARD_CENTRE)
    assert route[-1, WP.X : WP.Y + 1].tolist() == [500.0, 0.0]
    assert route[0, WP.SPEED] == pytest.approx(SPEED_MPS * SCALE)
    assert route[-1, WP.SPEED] == 0.0, "the route ends where the user stands"
    pos, speeds = _sampled(route, duration)
    arrived = np.all(pos[:, :2] == [500.0, 0.0], axis=1)
    assert arrived.tolist() == [False] * 4 + [True] * 7
    assert speeds[~arrived] == pytest.approx(SPEED_MPS * SCALE)
    assert (speeds[arrived] == 0.0).all(), "standing still is speed 0, not the last leg's"


def test_a_user_that_cannot_be_extended_stands_at_speed_zero(
    mesh_ids: tuple[int, int], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The authored route alone ends before the duration: once there, the sampled speed is 0.

    The route's final row is the authored last waypoint, whose SPEED is the
    pace of a leg that does not exist; ``sample_trajectory`` reported it
    for the rest of the duration, the position frozen at 1.5 m/s.
    """
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(rrt_engine, "_routed_extension", lambda **_: (None, None))
    duration = 10.0
    trajectories = _run([_user(6, [YARD_CENTRE, (500.0, 0.0)], SPEED_MPS)], mesh_ids, duration)
    assert [user_id for _, user_id, _ in trajectories] == [6]
    _assert_walks_5m_east_then_stands(trajectories[0][2], duration)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "stands at the last one" in warnings[0]


def test_a_user_with_one_reachable_point_walks_to_it_and_stands(
    mesh_ids: tuple[int, int], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One clear point joined to the route: the user walks to it and stands, with a warning.

    Once the user was on that point it was still the only candidate, adding
    no distance, and the extension never returned.
    """
    caplog.set_level(logging.DEBUG)
    only = np.array([[500.0, 0.0, GROUND_Z]])
    monkeypatch.setattr(rrt_engine, "_extension_goals", lambda *_: (only, True))
    duration = 10.0
    trajectories = _run([_user(7, [YARD_CENTRE], SPEED_MPS)], mesh_ids, duration)
    assert [user_id for _, user_id, _ in trajectories] == [7]
    _assert_walks_5m_east_then_stands(trajectories[0][2], duration)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].startswith("UE 7: one clear point only is reachable")
    assert "walks to it, at (5.00, 0.00) m, and stands" in warnings[0]


# Authored speeds and pauses: each waypoint's speed is that of the leg leaving
# it, and the user waits there for its pause before setting off.
BOUNDS_MPS = (1.5, 2.5)
STEP = 0.05


def _bounded_run(
    actor: MobilityUser, mesh_ids: tuple[int, int], duration: float
) -> NDArray[np.float64]:
    """The route of one manual user, on a solver bounded to BOUNDS_MPS."""
    rng = np.random.default_rng(SEED)
    solver = RRTSolver(
        is_3d=False,
        terrain_mesh_id=mesh_ids[0],
        buildings_mesh_id=mesh_ids[1],
        rrt_cfg=_cfg(),
        rng=rng,
        global_spawn_zone=SpawnZone.from_ring(_ring(), rng),
        speed_bounds=(BOUNDS_MPS[0] * SCALE, BOUNDS_MPS[1] * SCALE),
    )
    # pylint: disable-next=protected-access
    trajectories = rrt_engine._run_manual_trajectories(
        rrt_solver=solver,
        rrt_cfg=_cfg(),
        manual_actors=[actor],
        min_speed=BOUNDS_MPS[0],
        max_speed=BOUNDS_MPS[1],
        scale=SCALE,
        duration=duration,
        is_3d=False,
        rng=rng,
    )
    return trajectories[0][2]


def _authored(
    user_id: int, rows: Sequence[tuple[float, float, float, float]]
) -> MobilityUser:
    """A manual user from (x, y, speed m/s, pause s) rows."""
    return MobilityUser(
        user_id=user_id,
        is_manual=True,
        is_manual_mobility=True,
        batches=[
            Batch(
                waypoints=WP.build(
                    positions=np.array([(x, y, GROUND_Z) for x, y, _, _ in rows]),
                    speeds=np.array([v * SCALE for _, _, v, _ in rows]),
                    stops=np.array([p for _, _, _, p in rows], dtype=np.float64),
                )
            )
        ],
    )


def _time_at(
    route: NDArray[np.float64], point: tuple[float, float], duration: float
) -> tuple[float, float, NDArray[np.float64]]:
    """First and last sample time at ``point``, and the step speeds in m/s, sampled every STEP."""
    ts, pos, _, _, _, _ = sample_trajectory(
        positions=route[:, WP.XYZ],
        speeds=route[:, WP.SPEED],
        stops=route[:, WP.STOP],
        azimuth_offsets=route[:, WP.AZI_OFFSET],
        duration=duration,
        interval=STEP,
    )
    at = np.all(np.isclose(pos[:, :2], point, atol=1.0), axis=1)
    assert at.any(), f"the user never reaches {point}"
    step_speeds = np.linalg.norm(np.diff(pos, axis=0), axis=1) / STEP / SCALE
    return float(ts[at][0]), float(ts[at][-1]), step_speeds


def test_authored_speeds_and_pauses_set_the_schedule(mesh_ids: tuple[int, int]) -> None:
    """Three 10 m street legs at 1, 2 and 1.5 m/s with 3 s and 2 s pauses between them."""
    x, y = STREET
    rows = [
        (x, y, 1.0, 0.0),
        (x, y + 1000.0, 2.0, 3.0),
        (x + 1000.0, y + 1000.0, 1.5, 2.0),
        (x + 1000.0, y, 0.0, 0.0),
    ]
    duration = 40.0
    route = _bounded_run(_authored(8, rows), mesh_ids, duration)
    legs = route[route[:, WP.ID] >= 0]
    assert legs[:-1, WP.SPEED] / SCALE == pytest.approx([1.0, 2.0, 1.5])
    arrive_1, leave_1, steps = _time_at(route, rows[1][:2], duration)
    arrive_2, leave_2, _ = _time_at(route, rows[2][:2], duration)
    arrive_3, _, _ = _time_at(route, rows[3][:2], duration)
    assert (arrive_1, leave_1) == pytest.approx((10.0, 13.0), abs=STEP)
    assert (arrive_2, leave_2) == pytest.approx((18.0, 20.0), abs=STEP)
    assert arrive_3 == pytest.approx(20.0 + 10.0 / 1.5, abs=STEP)
    assert steps.max() <= 2.0 + 1e-6


def test_a_detour_leg_is_walked_at_its_authored_speed(mesh_ids: tuple[int, int]) -> None:
    """A 2 m/s leg through the walled block detours at exactly 2 m/s, then pauses 4 s.

    The detour is about 1.4 times the straight leg, so timing it by the
    straight line would walk it near 2.8 m/s, and the speed bounds alone would
    still let it reach 2.5 m/s. The authored speed is held instead: the user
    arrives later and still holds the full pause.
    """
    rows = [(-3000.0, 0.0, 2.0, 2.0), (3000.0, 0.0, 1.0, 4.0), (3000.0, 3000.0, 0.0, 0.0)]
    duration = 120.0
    route = _bounded_run(_authored(9, rows), mesh_ids, duration)
    first = np.where(route[:, WP.ID] >= 0)[0][:2]
    leg = route[first[0] : first[1]]
    routed = np.linalg.norm(np.diff(route[first[0] : first[1] + 1, WP.XYZ], axis=0), axis=1).sum()
    assert routed / 6000.0 > 2.5 / 2.0, "the leg must detour past the max speed"
    assert leg[:, WP.SPEED] / SCALE == pytest.approx(np.full(len(leg), 2.0))
    arrive, leave, steps = _time_at(route, rows[1][:2], duration)
    assert arrive == pytest.approx(2.0 + routed / (2.0 * SCALE), abs=STEP)
    assert leave - arrive == pytest.approx(4.0, abs=STEP)
    assert steps.max() <= 2.0 + 1e-6
    # the 1 m/s leg is below the min but authored, so it keeps its speed
    assert route[first[1], WP.SPEED] / SCALE == pytest.approx(1.0)

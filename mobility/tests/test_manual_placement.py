# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manual users are outdoor only: where their authored waypoints are placed.

A 2D waypoint goes on the outdoor surface under its x, y: the roof when x, y
lies in a building footprint, the ground elsewhere, a courtyard included.  A
2D user with any waypoint in a footprint is static at its first waypoint.
A 3D waypoint never moves; one inside a building is reported.  Procedural
users are not touched.

Run from this directory::

    pytest test_manual_placement.py -v

Warp runs the kernels on its default device (the CPU when there is no CUDA
device).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from unittest import mock

import numpy as np
import pytest
import trimesh
from numpy.typing import NDArray

from mobility_model import MobilityError, MobilityManager, MobilityParams, SpawnZone
from mobility_model.engines.rrt import rrt_engine
from mobility_model.engines.rrt.rrt_warp import RRTSolver
from mobility_model.model import SMP, Actor, Batch, MobilityScatterer, MobilityUser, WP
from mobility_model.utils import preprocess_mesh_list

# Centimetre map (the engines' default scale): a 100 m square of ground, a
# 20 m x 20 m x 30 m tower with an interior floor 4 m under its roof, and a
# 10 m tall block around an open 8 m x 8 m courtyard.
SCALE = 100.0
GROUND_Z = 23.0
HALF_WIDTH = 5000.0
TOWER_ROOF_Z = GROUND_Z + 3000.0
TOWER_FLOOR_Z = TOWER_ROOF_Z - 400.0
RING_ROOF_Z = GROUND_Z + 1000.0
RING_CENTRE = (-3000.0, 3000.0)

IN_TOWER = (0.0, 0.0)
IN_TOWER_2 = (300.0, -200.0)
IN_TOWER_3 = (-400.0, 500.0)
ON_RING = (RING_CENTRE[0], RING_CENTRE[1] + 600.0)
COURTYARD = RING_CENTRE
OPEN = (3000.0, -3000.0)
OPEN_2 = (3600.0, -2400.0)
OPEN_3 = (2400.0, -3600.0)
OPEN_4 = (3600.0, -3600.0)

SEED = 11
SLOT = 0.0005  # one 30 kHz slot: a static user draws a single clear point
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


def _ring() -> NDArray[np.float64]:
    """Return the map's outline, the spawn ring."""
    return np.array(
        [
            [-HALF_WIDTH, -HALF_WIDTH, GROUND_Z],
            [HALF_WIDTH, -HALF_WIDTH, GROUND_Z],
            [HALF_WIDTH, HALF_WIDTH, GROUND_Z],
            [-HALF_WIDTH, HALF_WIDTH, GROUND_Z],
        ]
    )


def _map() -> tuple[list[trimesh.Trimesh], list[trimesh.Trimesh]]:
    """Return the (terrain, buildings) meshes; the terrain holds the tower's interior floor."""
    ground = _quad(-HALF_WIDTH, HALF_WIDTH, -HALF_WIDTH, HALF_WIDTH, GROUND_Z)
    floor = _quad(-900.0, 900.0, -900.0, 900.0, TOWER_FLOOR_Z)
    tower = _box(-1000.0, 1000.0, -1000.0, 1000.0, GROUND_Z, TOWER_ROOF_Z)
    cx, cy = RING_CENTRE
    ring = [
        _box(cx - 800.0, cx + 800.0, cy + 400.0, cy + 800.0, GROUND_Z, RING_ROOF_Z),
        _box(cx - 800.0, cx + 800.0, cy - 800.0, cy - 400.0, GROUND_Z, RING_ROOF_Z),
        _box(cx - 800.0, cx - 400.0, cy - 400.0, cy + 400.0, GROUND_Z, RING_ROOF_Z),
        _box(cx + 400.0, cx + 800.0, cy - 400.0, cy + 400.0, GROUND_Z, RING_ROOF_Z),
    ]
    return [ground, floor], [tower, *ring]


@pytest.fixture(name="mesh_ids", scope="module")
def _mesh_ids() -> Iterator[tuple[int, int]]:
    """Yield the Warp (terrain, buildings) mesh ids, kept alive for the module's tests."""
    terrain, buildings = _map()
    wp_terrain = preprocess_mesh_list(terrain)
    wp_buildings = preprocess_mesh_list(buildings)
    yield wp_terrain.id, wp_buildings.id


# A second map: one 99 m x 99 m x 20 m building on a 300 m square of ground.
# Its footprint covers the whole +-50 m box the outdoor clear points of a
# waypoint at its centre are sampled from, so that box has no clear point.
BIG_HALF = 4950.0
BIG_ROOF_Z = GROUND_Z + 2000.0


@pytest.fixture(name="big_roof_ids", scope="module")
def _big_roof_ids() -> Iterator[tuple[int, int]]:
    """Yield the Warp (terrain, buildings) mesh ids of the one-building map."""
    ground = _quad(-15000.0, 15000.0, -15000.0, 15000.0, GROUND_Z)
    building = _box(-BIG_HALF, BIG_HALF, -BIG_HALF, BIG_HALF, GROUND_Z, BIG_ROOF_Z)
    wp_terrain = preprocess_mesh_list([ground])
    wp_buildings = preprocess_mesh_list([building])
    yield wp_terrain.id, wp_buildings.id


def _solver(mesh_ids: tuple[int, int], rng: np.random.Generator, is_3d: bool = False) -> RRTSolver:
    """Return an RRT solver on the map, at the centimetre scale."""
    return RRTSolver(
        is_3d=is_3d,
        terrain_mesh_id=mesh_ids[0],
        buildings_mesh_id=mesh_ids[1],
        rrt_cfg=rrt_engine._rrt_cfg.for_scale(SCALE),  # pylint: disable=protected-access
        rng=rng,
        global_spawn_zone=SpawnZone.from_ring(_ring(), rng),
    )


def _user(
    user_id: int, points: Sequence[tuple[float, ...]], speed_mps: float, is_3d: bool = False
) -> MobilityUser:
    """Return a manual user authored with those points (z 0 when 2D), all at one speed."""
    route = np.array([p if len(p) == 3 else (*p, 0.0) for p in points], dtype=np.float64)
    return MobilityUser(
        user_id=user_id,
        is_manual=True,
        is_manual_mobility=True,
        is_3d=is_3d,
        batches=[
            Batch(
                waypoints=WP.build(
                    positions=route,
                    speeds=np.full(len(route), speed_mps * SCALE, dtype=np.float64),
                )
            )
        ],
    )


def _run(
    actors: list[Actor],
    mesh_ids: tuple[int, int],
    *,
    rule: bool = True,
    is_3d: bool = False,
    duration: float = SLOT,
) -> tuple[Trajectories, str]:
    """Run the manual trajectories once; return them and the generator's final state.

    ``rule=False`` runs the engine with the placement step switched off: the
    routes the engine built before manual users were kept outdoors.
    """
    rng = np.random.default_rng(SEED)
    solver = _solver(mesh_ids, rng, is_3d)
    with ExitStack() as stack:
        if not rule:
            stack.enter_context(
                mock.patch.object(rrt_engine, "_place_manual_2d_waypoints", lambda *a: {})
            )
            stack.enter_context(
                mock.patch.object(rrt_engine, "_flag_manual_3d_waypoints_inside", lambda *a: None)
            )
        # pylint: disable-next=protected-access
        trajectories = rrt_engine._run_manual_trajectories(
            rrt_solver=solver,
            rrt_cfg=rrt_engine._rrt_cfg.for_scale(SCALE),  # pylint: disable=protected-access
            manual_actors=actors,
            min_speed=SPEED_MPS,
            max_speed=SPEED_MPS,
            scale=SCALE,
            duration=duration,
            is_3d=is_3d,
            rng=rng,
        )
    return trajectories, str(rng.bit_generator.state)


def _placement_log(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    """Return the records of the placement step, as (level, message)."""
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.getMessage().startswith(("UE ", "and "))
        or "manual 2-D waypoints" in r.getMessage()
        or "manual 3-D waypoints" in r.getMessage()
    ]


def _xy(point: tuple[float, float]) -> str:
    return f"({point[0] / SCALE:.2f}, {point[1] / SCALE:.2f}) m"


def _roof_line(user_id: int, point: tuple[float, float], z: float) -> str:
    return (
        f"UE {user_id}: waypoint 0 at {_xy(point)} lies inside a building footprint; "
        f"placed on the roof at z = {z / SCALE:.2f} m (manual users are outdoor only)"
    )


def _static_line(user_id: int, k: int, point: tuple[float, float], dropped: int) -> str:
    return (
        f"UE {user_id}: waypoint {k} at {_xy(point)} lies inside a building footprint; "
        f"a rooftop UE is static, its movement is rejected ({dropped} waypoints dropped)"
    )


def _summary_2d(roofs: int, total: int, static: int, dropped: int) -> str:
    return (
        f"{roofs} of {total} manual 2-D waypoints placed on roofs; {static} manual 2-D users "
        f"made static ({dropped} waypoints dropped); manual users are outdoor only"
    )


def test_outdoor_surface_is_the_roof_in_a_footprint_and_the_ground_elsewhere(
    mesh_ids: tuple[int, int],
) -> None:
    """Footprint -> roof (not the interior floor), open ground and courtyard -> ground."""
    solver = _solver(mesh_ids, np.random.default_rng(SEED))
    points = np.array([(*p, 0.0) for p in (IN_TOWER, ON_RING, OPEN, COURTYARD)])
    z, on_building = solver.outdoor_surface(points)
    assert on_building.tolist() == [True, True, False, False]
    assert z == pytest.approx([TOWER_ROOF_Z, RING_ROOF_Z, GROUND_Z, GROUND_Z], abs=1e-2)

    # the terrain projection a 2D route gets: the interior floor under the
    # tower's roof, the ground elsewhere -- bit for bit the z of the surface
    wps = WP.build(positions=points, speeds=np.zeros(len(points)))
    terrain_z = solver.project_waypoints(wps, np.full(len(points), np.nan))[:, WP.Z]
    assert terrain_z[0] == pytest.approx(TOWER_FLOOR_Z, abs=1e-2)
    assert terrain_z[2:].tobytes() == z[2:].tobytes()


def test_project_waypoints_keyword_keeps_the_default_projection(
    mesh_ids: tuple[int, int],
) -> None:
    """``waypoint_rrt`` projects onto the terrain by default; ``False`` keeps z as it is."""
    solver = _solver(mesh_ids, np.random.default_rng(SEED))
    wps = WP.build(
        positions=np.array([(*IN_TOWER, TOWER_ROOF_Z), (*IN_TOWER, TOWER_ROOF_Z)]),
        speeds=np.zeros(2),
    )
    default = solver.waypoint_rrt(wps)
    explicit = solver.waypoint_rrt(wps, project_waypoints=True)
    kept = solver.waypoint_rrt(wps, project_waypoints=False)
    assert default.tobytes() == explicit.tobytes()
    assert default[0, WP.Z] == pytest.approx(TOWER_FLOOR_Z, abs=1e-2)
    assert kept[0, WP.Z] == TOWER_ROOF_Z
    static_default = solver.static_waypoint_paths([wps])[0]
    static_kept = solver.static_waypoint_paths([wps], project_waypoints=False)[0]
    assert static_default.tobytes() == default.tobytes()
    assert static_kept.tobytes() == kept.tobytes()


def test_static_users_are_placed_on_the_outdoor_surface(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """A standing user in a footprint moves up to the roof; the others do not move at all."""
    caplog.set_level(logging.DEBUG)

    def actors() -> list[MobilityUser]:
        return [
            _user(1, [OPEN], 0.0),
            _user(2, [IN_TOWER], 0.0),
            _user(3, [COURTYARD], 0.0),
            _user(4, [ON_RING], 0.0),
        ]

    placed, placed_state = _run(actors(), mesh_ids)
    before, before_state = _run(actors(), mesh_ids, rule=False)
    assert placed_state == before_state, "the placement changed the random draws"
    assert [i for _, i, _ in placed] == [1, 2, 3, 4]
    for (_, user_id, new), (_, _, old) in zip(placed, before):
        if user_id in (1, 3):
            assert new.tobytes() == old.tobytes(), f"user {user_id} moved"
            continue
        roof = TOWER_ROOF_Z if user_id == 2 else RING_ROOF_Z
        assert old[0, WP.Z] != pytest.approx(roof, abs=1.0)
        assert new[0, WP.Z] == pytest.approx(roof, abs=1e-2)
        # only the authored waypoint moves, and only in z
        changed = np.flatnonzero(np.any(new != old, axis=1))
        assert changed.tolist() == [0]
        assert new[0, WP.X] == old[0, WP.X] and new[0, WP.Y] == old[0, WP.Y]

    solver = _solver(mesh_ids, np.random.default_rng(SEED))
    roof_z, _ = solver.outdoor_surface(np.array([(*IN_TOWER, 0.0), (*ON_RING, 0.0)]))
    assert [r for r in _placement_log(caplog) if r[1].startswith("UE ")] == [
        (logging.WARNING, _roof_line(2, IN_TOWER, roof_z[0])),
        (logging.WARNING, _roof_line(4, ON_RING, roof_z[1])),
    ]
    summaries = [r for r in _placement_log(caplog) if "manual 2-D" in r[1]]
    assert summaries == [(logging.WARNING, _summary_2d(2, 4, 0, 0))]


def test_summary_is_info_when_nothing_is_placed(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """No waypoint in a footprint: no line, an INFO summary."""
    caplog.set_level(logging.DEBUG)
    _run([_user(1, [OPEN], 0.0), _user(2, [COURTYARD], 0.0)], mesh_ids)
    assert _placement_log(caplog) == [(logging.INFO, _summary_2d(0, 2, 0, 0))]


def test_warning_lines_are_capped(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """Twenty WARNING lines, one "and N more", the rest at DEBUG, then the summary."""
    caplog.set_level(logging.DEBUG)
    xs = np.linspace(-800.0, 800.0, 25)
    _run([_user(i + 1, [(float(x), 0.0)], 0.0) for i, x in enumerate(xs)], mesh_ids)
    log = _placement_log(caplog)
    lines = [r for r in log if r[1].startswith("UE ")]
    assert [level for level, _ in lines] == [logging.WARNING] * 20 + [logging.DEBUG] * 5
    assert [int(m.split(":")[0][3:]) for _, m in lines] == list(range(1, 26))
    assert (
        logging.WARNING,
        "and 5 more manual 2-D waypoints placed on roofs (each on a DEBUG line)",
    ) in log
    assert log[-1] == (logging.WARNING, _summary_2d(25, 25, 0, 0))


@pytest.mark.parametrize("footprint_at", [0, 1, 2, 3])
def test_a_moving_user_with_a_footprint_waypoint_is_static_at_its_first(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture, footprint_at: int
) -> None:
    """Movement is rejected: the user stands at its first waypoint, as if authored so."""
    caplog.set_level(logging.DEBUG)
    points = [OPEN, OPEN_2, OPEN_3, OPEN_4]
    points[footprint_at] = IN_TOWER
    moving = _user(7, points, SPEED_MPS)
    made_static, made_state = _run([_user(6, [OPEN_2], 0.0), moving], mesh_ids)
    lines = [r for r in _placement_log(caplog) if r[1].startswith("UE 7")]
    caplog.clear()
    authored_static, authored_state = _run(
        [_user(6, [OPEN_2], 0.0), _user(7, points[:1], 0.0)], mesh_ids
    )

    first = moving.batches[0].waypoints
    assert first is not None and len(first) == 1 and first[0, WP.SPEED] == 0.0
    assert first[0, WP.XYZ].tolist() == [*points[0], 0.0]
    assert made_state == authored_state
    for (_, _, new), (_, _, ref) in zip(made_static, authored_static):
        assert new.tobytes() == ref.tobytes()
    route = made_static[1][2]
    expected_z = TOWER_ROOF_Z if footprint_at == 0 else GROUND_Z
    assert route[0, WP.Z] == pytest.approx(expected_z, abs=1e-2)

    expected = [(logging.WARNING, _static_line(7, footprint_at, IN_TOWER, 3))]
    if footprint_at == 0:
        roof_z, _ = _solver(mesh_ids, np.random.default_rng(SEED)).outdoor_surface(
            np.array([(*IN_TOWER, 0.0)])
        )
        expected.insert(0, (logging.WARNING, _roof_line(7, IN_TOWER, roof_z[0])))
    assert lines == expected


def test_a_user_walking_on_one_roof_stands_on_it(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """All waypoints on the same roof: no movement from a roof, the user stands at the first."""
    caplog.set_level(logging.DEBUG)
    user = _user(3, [IN_TOWER, IN_TOWER_2, IN_TOWER_3], SPEED_MPS)
    trajectories, _ = _run([user], mesh_ids)
    route = trajectories[0][2]
    assert route[0, WP.Z] == pytest.approx(TOWER_ROOF_Z, abs=1e-2)
    assert route[0, WP.X] == IN_TOWER[0] and route[0, WP.Y] == IN_TOWER[1]
    assert route[0, WP.SPEED] == 0.0
    messages = [m for _, m in _placement_log(caplog)]
    assert _static_line(3, 0, IN_TOWER, 2) in messages
    assert _summary_2d(1, 3, 1, 2) in messages


def test_street_users_are_routed_as_before(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """No waypoint in a footprint: every route and every draw is the engine's without the rule."""
    caplog.set_level(logging.DEBUG)

    def actors() -> list[MobilityUser]:
        return [
            _user(1, [OPEN], 0.0),
            # walks past the tower: its leg needs the RRT, which draws
            _user(2, [(-3000.0, -500.0), (3000.0, -500.0)], SPEED_MPS),
            _user(3, [COURTYARD], 0.0),
        ]

    new, new_state = _run(actors(), mesh_ids, duration=5.0)
    old, old_state = _run(actors(), mesh_ids, rule=False, duration=5.0)
    assert new_state == old_state
    assert len(new) == len(old) == 3
    for (_, i, a), (_, j, b) in zip(new, old):
        assert i == j and a.tobytes() == b.tobytes(), f"user {i} route changed"
    assert len(new[1][2]) > 2, "the walking user did not need the RRT"
    assert _placement_log(caplog) == [(logging.INFO, _summary_2d(0, 4, 0, 0))]


def test_3d_waypoints_inside_a_building_are_reported_and_kept(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """A 3D waypoint never moves; the one inside the tower gets a WARNING line."""
    caplog.set_level(logging.DEBUG)
    points = [(*IN_TOWER, GROUND_Z + 1500.0), (*IN_TOWER, TOWER_ROOF_Z + 500.0), (*OPEN, 1000.0)]

    def actors() -> list[MobilityUser]:
        return [_user(5, points, 0.0, is_3d=True)]

    new, new_state = _run(actors(), mesh_ids, is_3d=True)
    old, old_state = _run(actors(), mesh_ids, rule=False, is_3d=True)
    assert new_state == old_state
    assert new[0][2].tobytes() == old[0][2].tobytes()
    assert new[0][2][0, WP.XYZ].tolist() == list(points[0])
    x, y, z = points[0]
    assert _placement_log(caplog) == [
        (
            logging.WARNING,
            f"UE 5: 3-D waypoint 0 at ({x / SCALE:.2f}, {y / SCALE:.2f}, {z / SCALE:.2f}) m is "
            "inside a building; manual users are outdoor only, the position is kept",
        ),
        (
            logging.WARNING,
            "1 of 3 manual 3-D waypoints inside buildings, positions kept; "
            "manual users are outdoor only",
        ),
    ]

    # scatterers are not users: not checked
    caplog.clear()
    scatterer = MobilityScatterer(scatterer_id=9, is_manual=True, is_3d=True)
    scatterer.batches = [
        Batch(waypoints=WP.build(positions=np.array([points[0]]), speeds=np.zeros(1)))
    ]
    _run([scatterer], mesh_ids, is_3d=True)
    assert not _placement_log(caplog)


def test_2d_scatterers_are_untouched(
    mesh_ids: tuple[int, int], caplog: pytest.LogCaptureFixture
) -> None:
    """A manual scatterer walking in a footprint keeps its waypoints, speed and route; no line."""
    caplog.set_level(logging.DEBUG)
    route = np.array([(*IN_TOWER, 0.0), (*IN_TOWER_2, 0.0)])

    def scatterer() -> MobilityScatterer:
        return MobilityScatterer(
            scatterer_id=9,
            is_manual=True,
            batches=[
                Batch(waypoints=WP.build(positions=route, speeds=np.full(2, SPEED_MPS * SCALE)))
            ],
        )

    walker = scatterer()
    authored = walker.batches[0].waypoints
    assert authored is not None
    authored = authored.copy()
    new, new_state = _run([walker], mesh_ids)
    assert not _placement_log(caplog)
    old, old_state = _run([scatterer()], mesh_ids, rule=False)
    assert new_state == old_state
    assert new[0][2].tobytes() == old[0][2].tobytes()
    kept = walker.batches[0].waypoints
    assert kept is not None and kept.tobytes() == authored.tobytes()
    # routed on the tower's interior floor as before, not on its roof
    assert new[0][2][0, WP.Z] == pytest.approx(TOWER_FLOOR_Z, abs=1e-2)
    assert new[0][2][0, WP.SPEED] == SPEED_MPS * SCALE


def test_procedural_users_are_untouched(mesh_ids: tuple[int, int]) -> None:
    """Procedural outdoor and indoor users come out bit for bit as without the rule."""
    del mesh_ids  # the manager builds its own meshes
    terrain, buildings = _map()
    ring = _ring()

    def generate(rule: bool) -> tuple[list[MobilityUser], str]:
        rng = np.random.default_rng(SEED)
        params = MobilityParams(
            terrain_mesh=terrain,
            building_meshes=buildings,
            num_procedural_outdoor_2d_users=3,
            num_procedural_indoor_2d_users=2,
            manual_outdoor_2d_users=[_user(101, [IN_TOWER], 0.0), _user(102, [OPEN], 0.0)],
            duration=5.0,
            interval=1.0,
            min_speed=SPEED_MPS,
            max_speed=SPEED_MPS,
            scale=SCALE,
            spawn_ring=ring,
            global_spawn_zone=SpawnZone.from_ring(ring, rng),
            rng=rng,
            seed=SEED,
        )
        with ExitStack() as stack:
            if not rule:
                stack.enter_context(
                    mock.patch.object(rrt_engine, "_place_manual_2d_waypoints", lambda *a: {})
                )
            users, _ = MobilityManager(params).generate_mobility()
        return users, str(rng.bit_generator.state)

    new, new_state = generate(True)
    old, old_state = generate(False)
    assert new_state == old_state
    procedural = [(a, b) for a, b in zip(new, old) if not a.is_manual]
    assert len(procedural) == 5 and sum(a.is_indoor_mobility for a, _ in procedural) == 2
    for a, b in procedural:
        assert a.user_id == b.user_id
        for batch_a, batch_b in zip(a.batches, b.batches):
            assert batch_a.samples.tobytes() == batch_b.samples.tobytes()
            assert batch_a.trajectories is not None and batch_b.trajectories is not None
            assert batch_a.trajectories.tobytes() == batch_b.trajectories.tobytes()
    manual = {a.user_id: (a, b) for a, b in zip(new, old) if a.is_manual}
    in_tower_new, in_tower_old = manual[min(manual)]
    assert in_tower_new.batches[0].samples[0, SMP.Z] == pytest.approx(TOWER_ROOF_Z, abs=1e-2)
    assert in_tower_old.batches[0].samples[0, SMP.Z] == pytest.approx(TOWER_FLOOR_Z, abs=1e-2)
    open_new, open_old = manual[max(manual)]
    assert open_new.batches[0].samples.tobytes() == open_old.batches[0].samples.tobytes()


@pytest.mark.parametrize("moving", [False, True], ids=["authored_standing", "made_static"])
def test_a_static_user_on_a_roof_wider_than_the_sampling_box_is_placed(
    big_roof_ids: tuple[int, int], moving: bool
) -> None:
    """A static user needs no outdoor clear points, so a roof with none around it is no error.

    At the centre of a 99 m footprint every point of the +-50 m sampling box
    is under the roof: the outdoor sampling itself fails there.  The user
    standing at the centre, authored so or made static by the rule, stands
    on the roof.
    """
    rng = np.random.default_rng(SEED)
    solver = _solver(big_roof_ids, rng)
    centre = WP.build(positions=np.array([[0.0, 0.0, 0.0]]), speeds=np.zeros(1))
    with pytest.raises(MobilityError, match="No collision-free points found"):
        rrt_engine._sample_clear_points_from_waypoints(  # pylint: disable=protected-access
            rrt_solver=solver,
            rrt_cfg=rrt_engine._rrt_cfg.for_scale(SCALE),  # pylint: disable=protected-access
            waypoints=centre,
            scale=SCALE,
            is_3d=False,
            rng=rng,
        )

    points = [(0.0, 0.0), (8000.0, 0.0)] if moving else [(0.0, 0.0)]
    user = _user(8, points, SPEED_MPS if moving else 0.0)
    trajectories, _ = _run([user], big_roof_ids, duration=5.0)
    assert [user_id for _, user_id, _ in trajectories] == [8]
    route = trajectories[0][2]
    assert route[:, WP.X].tolist() == [0.0, 0.0] and route[:, WP.Y].tolist() == [0.0, 0.0]
    assert route[:, WP.Z] == pytest.approx([BIG_ROOF_Z, BIG_ROOF_Z], abs=1e-2)
    assert route[0, WP.SPEED] == 0.0

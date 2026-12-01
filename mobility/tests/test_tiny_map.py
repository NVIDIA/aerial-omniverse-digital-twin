# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke test: generate mobility on a tiny demo map.

Run from this directory::

    pytest test_tiny_map.py -v

Needs a CUDA device -- the RRT engine's warp kernels are hardcoded to it.
"""

from __future__ import annotations

from contextlib import ExitStack
from unittest import mock

import numpy as np
import pytest
import trimesh
from numpy.typing import NDArray

from mobility_model import MobilityManager, MobilityParams, SpawnZone, SMP
from mobility_model.engines.rrt import rrt_engine
from mobility_model.engines.rrt.rrt_warp import RRTSolver
from mobility_model.model import Batch, MobilityUser, WP
from mobility_model.utils import preprocess_mesh_list

# The demo map: a flat 1000x1000 ground plane with one box building in the
# middle. Units are centimetres (the engines' default scale), so this is a 10 m
# square with a 2 m building.
GROUND_Z = 23.0
HALF_WIDTH = 500.0

USERS = 4
DURATION = 5.0
INTERVAL = 1.0
SEED = 42


def _demo_map() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Return the (terrain, building) meshes of the demo map."""
    terrain = trimesh.Trimesh(
        vertices=np.array(
            [
                [-HALF_WIDTH, -HALF_WIDTH, GROUND_Z],
                [HALF_WIDTH, -HALF_WIDTH, GROUND_Z],
                [HALF_WIDTH, HALF_WIDTH, GROUND_Z],
                [-HALF_WIDTH, HALF_WIDTH, GROUND_Z],
            ]
        ),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
    )
    lift = np.eye(4)
    lift[:3, 3] = [0.0, 0.0, GROUND_Z + 100.0]
    building = trimesh.creation.box(extents=(200.0, 200.0, 200.0), transform=lift)
    return terrain, building


@pytest.mark.gpu
def test_generates_mobility_on_the_demo_map() -> None:
    """Every requested user gets a full, finite track that sits on the ground."""
    terrain, building = _demo_map()
    rng = np.random.default_rng(SEED)
    ring = terrain.vertices.copy()

    users, _ = MobilityManager(
        MobilityParams(
            terrain_mesh=[terrain],
            building_meshes=[building],
            num_procedural_outdoor_2d_users=USERS,
            duration=DURATION,
            interval=INTERVAL,
            spawn_ring=ring,
            global_spawn_zone=SpawnZone.from_ring(ring, rng),
            rng=rng,
            seed=SEED,
        )
    ).generate_mobility()

    assert len(users) == USERS
    expected_samples = int(DURATION / INTERVAL) + 1
    for user in users:
        samples = np.vstack([batch.samples for batch in user.batches])
        assert samples.shape == (expected_samples, SMP.WIDTH)
        assert np.isfinite(samples).all()
        assert samples[:, SMP.Z] == pytest.approx(GROUND_Z, abs=1.0)


# A manual mix on a roomier map: 100 m square with a 20 m box in the middle,
# centimetres again, so the RRT config's authored distances apply as they are.
MANUAL_HALF_WIDTH = 5000.0
MANUAL_BOX = 2000.0
MANUAL_SEED = 7
Trajectories = list[tuple[int, int, NDArray[np.float64]]]


def _manual_map() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Return the (terrain, building) meshes the manual-actor test walks on."""
    terrain = trimesh.Trimesh(
        vertices=np.array(
            [
                [-MANUAL_HALF_WIDTH, -MANUAL_HALF_WIDTH, GROUND_Z],
                [MANUAL_HALF_WIDTH, -MANUAL_HALF_WIDTH, GROUND_Z],
                [MANUAL_HALF_WIDTH, MANUAL_HALF_WIDTH, GROUND_Z],
                [-MANUAL_HALF_WIDTH, MANUAL_HALF_WIDTH, GROUND_Z],
            ]
        ),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
    )
    lift = np.eye(4)
    lift[:3, 3] = [0.0, 0.0, GROUND_Z + MANUAL_BOX / 2.0]
    building = trimesh.creation.box(extents=(MANUAL_BOX, MANUAL_BOX, MANUAL_BOX), transform=lift)
    return terrain, building


def _manual_user(user_id: int, positions: list[list[float]], speed: float) -> MobilityUser:
    """Return a manual user whose authored route is those points at that speed."""
    route = np.array(positions, dtype=np.float64)
    return MobilityUser(
        user_id=user_id,
        is_manual=True,
        is_manual_mobility=True,
        batches=[
            Batch(
                waypoints=WP.build(
                    positions=route, speeds=np.full(len(route), speed, dtype=np.float64)
                )
            )
        ],
    )


def _manual_actors() -> list[MobilityUser]:
    """Two actors that stand still, with one walking past the building between them."""
    return [
        _manual_user(0, [[-4000.0, -4000.0, 0.0], [-4000.0, -4000.0, 0.0]], 0.0),
        _manual_user(1, [[-3000.0, 0.0, 0.0], [3000.0, 0.0, 0.0]], 1.0),
        _manual_user(2, [[4000.0, 4000.0, 0.0], [4000.0, 4000.0, 0.0]], 0.0),
    ]


def _run_manual(
    mesh_ids: tuple[int, int], deferred: bool, seen: list[int]
) -> tuple[Trajectories, str]:
    """Run the manual trajectories once; return them and the generator's state."""
    rrt_cfg = rrt_engine._rrt_cfg.for_scale(100.0)  # pylint: disable=protected-access
    rng = np.random.default_rng(MANUAL_SEED)
    solver = RRTSolver(
        is_3d=False,
        terrain_mesh_id=mesh_ids[0],
        buildings_mesh_id=mesh_ids[1],
        rrt_cfg=rrt_cfg,
        rng=rng,
    )
    original = RRTSolver.static_waypoint_paths

    def spy(
        solver_self: RRTSolver, waypoints_list: list[NDArray[np.float64]]
    ) -> list[NDArray[np.float64]]:
        seen.append(len(waypoints_list))
        paths: list[NDArray[np.float64]] = original(solver_self, waypoints_list)
        return paths

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(RRTSolver, "static_waypoint_paths", spy))
        if not deferred:
            # The route every actor took before the standing ones were deferred.
            stack.enter_context(
                mock.patch.object(
                    RRTSolver, "pairs_are_static", staticmethod(lambda waypoints: False)
                )
            )
        # pylint: disable-next=protected-access
        trajectories = rrt_engine._run_manual_trajectories(
            rrt_solver=solver,
            rrt_cfg=rrt_cfg,
            manual_actors=_manual_actors(),
            min_speed=0.0,
            max_speed=0.0,
            scale=100.0,
            duration=DURATION,
            is_3d=False,
            rng=rng,
        )
    return trajectories, str(rng.bit_generator.state)


@pytest.mark.gpu
def test_standing_actors_do_not_move_the_draws_of_a_walking_one() -> None:
    """Deferring the actors that stand still changes no path and no draw.

    Three manual actors, the middle one walking past the building: the
    standing ones are projected together after the loop, the walking one
    goes through the RRT inside it.  Both the paths and the state of the
    generator have to be what they were when every actor went through the
    RRT in turn.
    """
    terrain, building = _manual_map()
    # The Warp meshes own their device memory: keep them alive for both runs.
    wp_terrain = preprocess_mesh_list([terrain])
    wp_buildings = preprocess_mesh_list([building])
    mesh_ids = (wp_terrain.id, wp_buildings.id)
    deferred_seen: list[int] = []
    in_loop_seen: list[int] = []
    deferred, deferred_state = _run_manual(mesh_ids, True, deferred_seen)
    in_loop, in_loop_state = _run_manual(mesh_ids, False, in_loop_seen)

    assert deferred_seen == [2], "the two standing actors were not deferred together"
    assert in_loop_seen == [0], "the reference run deferred an actor after all"
    assert [(b, i) for b, i, _ in deferred] == [(b, i) for b, i, _ in in_loop]
    assert len(deferred) == 3
    for (_, actor_id, new_path), (_, _, old_path) in zip(deferred, in_loop):
        assert new_path.shape == old_path.shape, f"actor {actor_id} path shape"
        assert new_path.tobytes() == old_path.tobytes(), f"actor {actor_id} path"
    assert deferred_state == in_loop_state
    walking = deferred[1][2]
    assert len(walking) > 2, "the walking actor did not need the RRT"

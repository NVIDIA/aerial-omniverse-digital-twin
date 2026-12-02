# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Outdoor actors stand on the ground, not on the interior floors of the terrain.

The terrain mesh holds the ground planes and the interior floors of the
buildings: every storey of a building has one, and so has a canopy (an OSM
``building=roof``), whose only floor lies right under its roof. A GPX point or
a SUMO position under that roof must be projected onto the ground beneath it,
not onto the slab above: the GPX and SUMO engines project onto the ground
mesh, and take the terrain for the ground only when no ground mesh is given.

The map is a centimetre map: a 100 m square of ground with a canopy (walls and
roof in the buildings mesh, a floor slab 3 m up in the terrain mesh) standing
over it, and a second slab 3 m up in the open, with nothing over it.

Run from this directory::

    pytest test_ground_projection.py -v
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import trimesh

from mobility_model import SMP, MobilityManager, MobilityParams, SpawnZone
from mobility_model.config import GPXMobilityRequest
from mobility_model.engines.base import MobilityEngine
from mobility_model.engines.gpx import gpx_engine
from mobility_model.engines.sumo import sumo_engine
from mobility_model.utils import preprocess_mesh_list

SCALE = 100.0
GROUND_Z = 23.0
HALF_WIDTH = 5000.0
SLAB_HEIGHT = 300.0  # the floor slab of a canopy: one storey up
ROOF_HEIGHT = 600.0
CANOPY = (2000.0, 2000.0)  # a 10 m x 10 m canopy standing here
CANOPY_HALF = 500.0
OPEN_SLAB = (-1400.0, -3000.0)  # a 10 m x 10 m slab in the open, nothing over it
SEED = 7


def _quad(x0: float, x1: float, y0: float, y1: float, z: float) -> trimesh.Trimesh:
    """Return a horizontal square at height z."""
    return trimesh.Trimesh(
        vertices=[(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )


def _slab(center: tuple[float, float], half: float, z: float) -> trimesh.Trimesh:
    """Return a floor slab: a square of side 2 * half at height z around center."""
    (cx, cy) = center
    return _quad(cx - half, cx + half, cy - half, cy + half, z)


def _shell(center: tuple[float, float], half: float, z0: float, z1: float) -> trimesh.Trimesh:
    """Return the walls and roof of a box footprint, no bottom, as a building shell."""
    lift = np.eye(4)
    lift[:3, 3] = [center[0], center[1], (z0 + z1) / 2.0]
    solid = trimesh.creation.box(extents=(2.0 * half, 2.0 * half, z1 - z0), transform=lift)
    keep = solid.face_normals[:, 2] > -0.5
    return trimesh.Trimesh(vertices=solid.vertices, faces=solid.faces[keep], process=False)


def _scene() -> tuple[trimesh.Trimesh, list[trimesh.Trimesh], trimesh.Trimesh]:
    """Return the ground, the two slabs (terrain with the ground) and the canopy shell."""
    ground = _quad(-HALF_WIDTH, HALF_WIDTH, -HALF_WIDTH, HALF_WIDTH, GROUND_Z)
    slabs = [
        _slab(CANOPY, CANOPY_HALF, GROUND_Z + SLAB_HEIGHT),
        _slab(OPEN_SLAB, CANOPY_HALF, GROUND_Z + SLAB_HEIGHT),
    ]
    canopy = _shell(CANOPY, CANOPY_HALF, GROUND_Z, GROUND_Z + ROOF_HEIGHT)
    return ground, slabs, canopy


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


def _request(path: str, use_pathfinding: bool) -> GPXMobilityRequest:
    return GPXMobilityRequest(user_ids=[7], gpx_file_path=path, use_pathfinding=use_pathfinding)


def _samples_z(user_batches: list) -> np.ndarray:  # type: ignore[type-arg]
    return np.vstack([batch.samples for batch in user_batches])[:, SMP.Z]


@pytest.mark.gpu
@pytest.mark.parametrize("with_ground_mesh", [True, False], ids=["ground", "no_ground"])
def test_static_gpx_point_under_a_canopy_stands_on_the_ground(
    with_ground_mesh: bool, tmp_path: Path
) -> None:
    """Through the manager: the point under the canopy is on the ground, not on its slab.

    Without a ground mesh the terrain is the ground, slabs included: the point
    then lands on the slab, which is what a caller giving no ground mesh asks.
    """
    ground, slabs, canopy = _scene()
    rng = np.random.default_rng(SEED)
    ring = ground.vertices.copy()
    params = MobilityParams(
        terrain_mesh=[ground, *slabs],
        ground_mesh=[ground] if with_ground_mesh else [],
        building_meshes=[canopy],
        spawn_ring=ring,
        global_spawn_zone=SpawnZone.from_ring(ring, rng),
        rng=rng,
        seed=SEED,
        scale=SCALE,
    )
    x, y = CANOPY
    xys = [(x - 1500.0, y), (x, y), (x + 1500.0, y)]
    params.gpx_mobility_requests = [
        _request(_write_gpx(tmp_path / "canopy.gpx", params, xys), use_pathfinding=False)
    ]

    users, _ = MobilityManager(params).generate_mobility()

    assert len(users) == 1
    zs = _samples_z(users[0].batches)
    under_canopy = GROUND_Z if with_ground_mesh else GROUND_Z + SLAB_HEIGHT
    # float32 ray hits: within a tenth of a millimetre of the surfaces
    assert zs.tolist() == pytest.approx([GROUND_Z, under_canopy, GROUND_Z], abs=0.01)


@pytest.fixture(name="mesh_ids", scope="module")
def _mesh_ids() -> Iterator[tuple[int, int, int]]:
    """Yield the Warp ids of the terrain, the ground and the buildings, alive for the module."""
    ground, slabs, canopy = _scene()
    terrain = preprocess_mesh_list([ground, *slabs])
    ground_only = preprocess_mesh_list([ground])
    buildings = preprocess_mesh_list([canopy])
    yield terrain.id, ground_only.id, buildings.id


@pytest.mark.gpu
def test_timed_gpx_track_over_a_slab_stays_on_the_ground(
    mesh_ids: tuple[int, int, int], tmp_path: Path
) -> None:
    """A routed track whose middle point is over the open slab stands on the ground throughout.

    The engine's RRT solver projects and traces against the ground too, so no
    sample of the routed and extended track climbs onto the slab.
    """
    terrain_id, ground_id, buildings_id = mesh_ids
    params = MobilityParams(
        terrain_mesh_id=terrain_id,
        ground_mesh_id=ground_id,
        buildings_mesh_id=buildings_id,
        scale=SCALE,
        duration=5.0,
        interval=0.5,
        rng=np.random.default_rng(SEED),
    )
    x, y = OPEN_SLAB
    xys = [(x - 600.0, y), (x, y), (x + 600.0, y)]
    params.gpx_mobility_requests = [
        _request(_write_gpx(tmp_path / "slab.gpx", params, xys), use_pathfinding=True)
    ]

    output = gpx_engine.GPXEngine(params).run()

    assert len(output.manual_users) == 1
    zs = _samples_z(output.manual_users[0].batches)
    assert len(zs) > 0
    assert zs == pytest.approx(GROUND_Z, abs=0.01)


@pytest.mark.gpu
@pytest.mark.parametrize("ground", ["empty", "terrain"])
def test_manager_takes_the_terrain_for_the_ground_when_they_are_the_same(ground: str) -> None:
    """One warp mesh serves as terrain and ground when the ground list is empty or the terrain."""
    plane = _quad(-HALF_WIDTH, HALF_WIDTH, -HALF_WIDTH, HALF_WIDTH, GROUND_Z)
    params = MobilityParams(
        terrain_mesh=[plane], ground_mesh=[] if ground == "empty" else [plane], scale=SCALE
    )
    manager = MobilityManager(params)

    manager._initialize_mobility_params()  # pylint: disable=protected-access

    assert manager._wp_ground_mesh is None  # pylint: disable=protected-access
    assert params.ground_mesh_id == params.terrain_mesh_id != 0
    assert params.ground_surface_id == params.terrain_mesh_id


def test_ground_surface_is_the_ground_mesh_else_the_terrain() -> None:
    """The ground mesh id when there is one, the terrain's otherwise."""
    assert MobilityParams(terrain_mesh_id=11).ground_surface_id == 11
    assert MobilityParams(terrain_mesh_id=11, ground_mesh_id=22).ground_surface_id == 22


def test_sumo_engine_projects_its_actors_onto_the_ground(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SUMO engine hands the processor the ground mesh as the surface to stand on."""
    params = MobilityParams(terrain_mesh_id=11, ground_mesh_id=22, buildings_mesh_id=33)
    engine = sumo_engine.SumoEngine.__new__(sumo_engine.SumoEngine)
    MobilityEngine.__init__(engine, params)
    seen: dict[str, object] = {}

    def _process(*_args: object, **kwargs: object) -> tuple[list[object], list[object]]:
        seen.update(kwargs)
        return [], []

    empty = np.zeros((1, 0, 2, 5))
    monkeypatch.setattr(sumo_engine, "process_sumo_trajectories", _process)
    monkeypatch.setattr(engine, "_run_simulation", lambda: (empty, empty))

    engine.run()

    assert seen["terrain_mesh_id"] == 22
    assert seen["buildings_mesh_id"] == 33

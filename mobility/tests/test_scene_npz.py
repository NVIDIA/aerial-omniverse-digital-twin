# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``.npz`` scene files of ``scripts/scene_utils.py`` round-trip the ground mesh.

A scene saved with a ground mesh loads it back as its own mesh when it differs
from the terrain, and as the terrain mesh object itself when the two are the
same geometry (a map without interior floors), so that the mobility manager
builds one Warp mesh for both. A file written before the ground arrays existed
loads with an empty ground mesh.

Run from this directory::

    pytest test_scene_npz.py -v
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
scene_utils = importlib.import_module("scene_utils")


def _quad(z: float) -> trimesh.Trimesh:
    """Return a unit square at height z."""
    return trimesh.Trimesh(
        vertices=[(0.0, 0.0, z), (1.0, 0.0, z), (1.0, 1.0, z), (0.0, 1.0, z)],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )


def _scene(terrain: list[trimesh.Trimesh], ground: list[trimesh.Trimesh]) -> object:
    return scene_utils.TiledScene(
        crs="EPSG:32654",
        center_lat=60.17,
        center_lon=24.94,
        meters_per_unit=0.01,
        terrain_mesh=terrain,
        ground_mesh=ground,
        building_meshes=[_quad(6.0)],
        spawn_ring=np.zeros((4, 3)),
    )


def test_ground_equal_to_the_terrain_loads_as_the_terrain_mesh(tmp_path: Path) -> None:
    """No interior floors: the ground arrays equal the terrain's, one mesh object serves both."""
    ground = _quad(0.0)
    path = tmp_path / "no_floors.npz"

    scene_utils.save_scene_npz(_scene([ground], [ground]), path)
    loaded = scene_utils.load_scene_npz(path)

    assert len(loaded.terrain_mesh) == 1 and len(loaded.ground_mesh) == 1
    assert loaded.ground_mesh[0] is loaded.terrain_mesh[0]
    assert len(loaded.terrain_mesh[0].faces) == 2


def test_ground_under_floors_loads_as_its_own_mesh(tmp_path: Path) -> None:
    """With a floor slab in the terrain the ground is a separate, smaller mesh."""
    ground, slab = _quad(0.0), _quad(3.0)
    path = tmp_path / "floors.npz"

    scene_utils.save_scene_npz(_scene([ground, slab], [ground]), path)
    loaded = scene_utils.load_scene_npz(path)

    assert loaded.ground_mesh[0] is not loaded.terrain_mesh[0]
    assert len(loaded.terrain_mesh[0].faces) == 4
    assert len(loaded.ground_mesh[0].faces) == 2
    assert loaded.ground_mesh[0].vertices[:, 2].tolist() == pytest.approx([0.0] * 4)


def test_file_without_ground_arrays_loads_an_empty_ground_mesh(tmp_path: Path) -> None:
    """A file from before the ground mesh existed still loads; the terrain is the ground then."""
    ground = _quad(0.0)
    path = tmp_path / "old.npz"
    np.savez_compressed(
        path,
        terrain_vertices=np.asarray(ground.vertices, dtype=np.float32),
        terrain_faces=np.asarray(ground.faces, dtype=np.int32),
        buildings_vertices=np.zeros((0, 3), dtype=np.float32),
        buildings_faces=np.zeros((0, 3), dtype=np.int32),
        spawn_ring=np.zeros((4, 3)),
        crs=np.str_("EPSG:32654"),
        center_lat=60.17,
        center_lon=24.94,
        meters_per_unit=0.01,
    )

    loaded = scene_utils.load_scene_npz(path)

    assert loaded.ground_mesh == []
    assert len(loaded.terrain_mesh[0].faces) == 2
    assert loaded.crs == "EPSG:32654"

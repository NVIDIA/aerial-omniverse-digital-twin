# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grounding policy: ``ground_buildings`` auto/always/never in the harmonizer."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from aodt_py.harmonizers.terrain_buildings import TerrainBuildingHarmonizer
from aodt_py.scene_builder import SceneBuilder
from aodt_py.scene_data import (
    BuildingCollection,
    BuildingMesh,
    LayerFrame,
    TerrainMesh,
)


def _scene(
    *, heights_absolute: bool, building_zmin: float = 5.0,
) -> SceneBuilder:
    """Terrain at z=10 under a building whose base is at *building_zmin*."""
    scene = SceneBuilder()
    scene.terrain = TerrainMesh(
        vertices=np.array(
            [
                [-10.0, -10.0, 10.0],
                [10.0, -10.0, 10.0],
                [10.0, 10.0, 10.0],
                [-10.0, 10.0, 10.0],
            ],
            dtype=np.float64,
        ),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
        frame=LayerFrame.LOCAL,
    )
    coll = BuildingCollection(
        frame=LayerFrame.LOCAL, heights_absolute=heights_absolute,
    )
    coll.add(BuildingMesh(
        name="b",
        vertices=np.array(
            [
                [-1.0, -1.0, building_zmin],
                [1.0, -1.0, building_zmin],
                [1.0, 1.0, building_zmin + 5.0],
                [-1.0, 1.0, building_zmin + 5.0],
            ],
            dtype=np.float64,
        ),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
    ))
    scene.buildings = coll
    return scene


def _base_z(scene: SceneBuilder) -> float:
    return float(scene.buildings["b"].vertices[:, 2].min())


def test_auto_grounds_absolute_heights() -> None:
    """auto grounds every building, surveyed heights included."""
    scene = _scene(heights_absolute=True)
    TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    assert _base_z(scene) == pytest.approx(10.0)


def test_auto_grounds_relative_heights() -> None:
    scene = _scene(heights_absolute=False)
    TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    assert _base_z(scene) == pytest.approx(10.0)


def test_always_grounds_absolute_heights() -> None:
    scene = _scene(heights_absolute=True)
    TerrainBuildingHarmonizer().run(scene, ground_buildings="always")
    assert _base_z(scene) == pytest.approx(10.0)


def test_never_skips_grounding() -> None:
    scene = _scene(heights_absolute=False)
    TerrainBuildingHarmonizer().run(scene, ground_buildings="never")
    assert _base_z(scene) == pytest.approx(5.0)


def test_default_is_auto() -> None:
    scene = _scene(heights_absolute=False)
    TerrainBuildingHarmonizer().run(scene)
    assert _base_z(scene) == pytest.approx(10.0)


def _warnings(caplog):
    return [
        r for r in caplog.records
        if r.name == "aodt_py.harmonizers.terrain_buildings"
        and r.levelno >= logging.WARNING
    ]


def test_auto_warns_on_large_disagreement(caplog) -> None:
    """Terrain at z=0 under a surveyed base at z=8 -> median offset +8.0 m."""
    scene = _scene(heights_absolute=True, building_zmin=8.0)
    scene.terrain.vertices[:, 2] = 0.0
    with caplog.at_level(logging.WARNING, "aodt_py.harmonizers.terrain_buildings"):
        TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    msgs = [r.getMessage() for r in _warnings(caplog)]
    assert any("disagree" in m and "+8.0" in m for m in msgs)


def test_auto_no_warning_small_disagreement(caplog) -> None:
    """Terrain at z=0 under a base at z=1 -> INFO only, no WARNING."""
    scene = _scene(heights_absolute=True, building_zmin=1.0)
    scene.terrain.vertices[:, 2] = 0.0
    with caplog.at_level(logging.DEBUG, "aodt_py.harmonizers.terrain_buildings"):
        TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    assert not _warnings(caplog)


def test_relative_heights_never_warn(caplog) -> None:
    """OSM-style extruded footprints start at z=0; a 60 m terrain offset is
    not a DEM/source disagreement and must not warn."""
    scene = _scene(heights_absolute=False, building_zmin=0.0)
    scene.terrain.vertices[:, 2] = 60.0
    with caplog.at_level(logging.DEBUG, "aodt_py.harmonizers.terrain_buildings"):
        TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    assert _base_z(scene) == pytest.approx(60.0)
    assert not _warnings(caplog)


def test_auto_grounds_on_single_triangle_terrain() -> None:
    """A terrain mesh with exactly one triangle still grounds buildings."""
    scene = _scene(heights_absolute=False, building_zmin=5.0)
    scene.terrain = TerrainMesh(
        vertices=np.array(
            [[-10.0, -10.0, 20.0], [20.0, -10.0, 20.0], [-10.0, 20.0, 20.0]],
            dtype=np.float64,
        ),
        indices=np.array([0, 1, 2], dtype=np.uint32),
        frame=LayerFrame.LOCAL,
    )
    TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    assert _base_z(scene) == pytest.approx(20.0)


def _box_building(name: str, zmin: float, height: float = 5.0) -> BuildingMesh:
    """Closed 2x2 box so footprint extraction finds a bottom cap."""
    verts = np.array(
        [
            [-1.0, -1.0, zmin], [1.0, -1.0, zmin],
            [1.0, 1.0, zmin], [-1.0, 1.0, zmin],
            [-1.0, -1.0, zmin + height], [1.0, -1.0, zmin + height],
            [1.0, 1.0, zmin + height], [-1.0, 1.0, zmin + height],
        ],
        dtype=np.float64,
    )
    quads = [
        [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
        [2, 3, 7, 6], [0, 4, 7, 3], [1, 2, 6, 5],
    ]
    tris = np.asarray(
        [[q[0], q[1], q[2]] for q in quads]
        + [[q[0], q[2], q[3]] for q in quads],
        dtype=np.uint32,
    )
    return BuildingMesh(name=name, vertices=verts, indices=tris)


def test_never_terraform_leaves_building_z_unchanged(caplog) -> None:
    """terraform=True with ground_buildings=never: terrain is terraformed but
    building vertices are not adjusted afterwards."""
    import logging

    scene = _scene(heights_absolute=True, building_zmin=8.0)
    scene.buildings = BuildingCollection(
        frame=LayerFrame.LOCAL, heights_absolute=True,
    )
    scene.buildings.add(_box_building("b", zmin=8.0))
    before = scene.buildings["b"].vertices.copy()
    with caplog.at_level(logging.INFO, "aodt_py.harmonizers.terrain_buildings"):
        TerrainBuildingHarmonizer().run(
            scene, ground_buildings="never", terraform=True,
        )
    np.testing.assert_array_equal(scene.buildings["b"].vertices, before)
    assert any(
        "building Z left unchanged" in r.getMessage() for r in caplog.records
    )


def _sloped_scene(*, half_width: float) -> SceneBuilder:
    """Planar terrain z = 0.1 * x on a 10 m grid over [-100, 100]^2 and one
    surveyed building at z=50 whose footprint box is centred on x=20."""
    xs = np.arange(-100.0, 100.0 + 1e-9, 10.0)
    gx, gy = np.meshgrid(xs, xs)
    verts = np.column_stack([gx.ravel(), gy.ravel(), 0.1 * gx.ravel()])
    n = xs.size
    tris = []
    for r in range(n - 1):
        for c in range(n - 1):
            i = r * n + c
            tris += [[i, i + 1, i + n + 1], [i, i + n + 1, i + n]]
    scene = SceneBuilder()
    scene.terrain = TerrainMesh(
        vertices=verts,
        indices=np.asarray(tris, dtype=np.uint32).ravel(),
        frame=LayerFrame.LOCAL,
    )
    building = _box_building("slope_bldg", zmin=50.0)
    building.vertices[:, 0] = building.vertices[:, 0] * half_width + 20.0
    building.vertices[:, 1] = building.vertices[:, 1] * 5.0
    coll = BuildingCollection(frame=LayerFrame.LOCAL, heights_absolute=True)
    coll.add(building)
    scene.buildings = coll
    return scene


def test_sloped_terrain_grounds_at_the_lowest_footprint_point(caplog) -> None:
    """On a 10 % slope the base goes to the lowest terrain under the footprint
    (downhill edge x=10 -> z=1.0): nothing floats, the uphill edge is 2 m
    deep; the 2 m corner spread is reported by name."""
    scene = _sloped_scene(half_width=10.0)
    with caplog.at_level(logging.WARNING, "aodt_py.harmonizers.terrain_buildings"):
        TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    assert scene.buildings["slope_bldg"].vertices[:, 2].min() == pytest.approx(1.0)
    msgs = [r.getMessage() for r in _warnings(caplog)]
    assert any("slope_bldg" in m and "2.00 m" in m for m in msgs)


def test_sloped_terrain_small_footprint_no_spread_warning(caplog) -> None:
    """A 4 m wide footprint on the same slope spans 0.4 m: no WARNING."""
    scene = _sloped_scene(half_width=2.0)
    with caplog.at_level(logging.WARNING, "aodt_py.harmonizers.terrain_buildings"):
        TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    # lowest footprint point: downhill edge x=18 -> z=1.8
    assert scene.buildings["slope_bldg"].vertices[:, 2].min() == pytest.approx(1.8)
    assert not [m for m in (r.getMessage() for r in _warnings(caplog))
                if "spread" in m or "spans" in m]


def test_roof_overhang_does_not_widen_the_grounding_footprint() -> None:
    """A 20 m footprint on the 10 % slope with a 1 m roof overhang on every
    side grounds on its base footprint (downhill base edge x=10 -> z=1.0),
    not on the overhang's downhill edge (x=9 -> z=0.9)."""
    scene = _sloped_scene(half_width=10.0)
    v = scene.buildings["slope_bldg"].vertices
    top = v[:, 2] > v[:, 2].min() + 1.0
    v[top, 0] = 20.0 + np.sign(v[top, 0] - 20.0) * 11.0
    v[top, 1] = np.sign(v[top, 1]) * 6.0
    assert v[:, 0].min() == pytest.approx(9.0)
    TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    assert scene.buildings["slope_bldg"].vertices[:, 2].min() == pytest.approx(1.0)


def test_l_shaped_footprint_ignores_the_box_corner_outside_it() -> None:
    """An L-shaped base on terrain z = 5 - 0.1 * x + 0.1 * y: the lowest
    point of its footprint BOX is the corner (30, -5) of the missing
    quadrant (z=1.5), which is not under the building; the lowest point
    of the footprint is (30, 0) -> z=2.0."""
    scene = _sloped_scene(half_width=10.0)
    t = scene.terrain.vertices
    t[:, 2] = 5.0 - 0.1 * t[:, 0] + 0.1 * t[:, 1]
    # L: [10, 30] x [0, 5] plus [10, 20] x [-5, 0]; the missing quadrant
    # is [20, 30] x [-5, 0].
    zb, h = 50.0, 5.0
    ring = np.array(
        [[10, -5], [20, -5], [20, 0], [30, 0], [30, 5], [10, 5]],
        dtype=np.float64,
    )
    n = len(ring)
    verts = np.vstack([
        np.column_stack([ring, np.full(n, zb)]),
        np.column_stack([ring, np.full(n, zb + h)]),
    ])
    cap = [[0, 2, 1], [0, 5, 2], [2, 5, 4], [2, 4, 3]]
    tris = list(cap) + [[a + n, c + n, b + n] for a, b, c in cap]
    for i in range(n):
        j = (i + 1) % n
        tris += [[i, j, j + n], [i, j + n, i + n]]
    scene.buildings = BuildingCollection(
        frame=LayerFrame.LOCAL, heights_absolute=True,
    )
    scene.buildings.add(BuildingMesh(
        name="l_bldg", vertices=verts,
        indices=np.asarray(tris, dtype=np.uint32).ravel(),
    ))
    TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    assert scene.buildings["l_bldg"].vertices[:, 2].min() == pytest.approx(2.0)


def test_empty_building_is_skipped_by_terrain_grounding() -> None:
    """A building without geometry does not stop terrain grounding."""
    scene = _scene(heights_absolute=True, building_zmin=5.0)
    scene.buildings.add(BuildingMesh(
        name="no_geometry",
        vertices=np.empty((0, 3), dtype=np.float64),
        indices=np.empty(0, dtype=np.uint32),
    ))
    TerrainBuildingHarmonizer().run(scene, ground_buildings="auto")
    assert _base_z(scene) == pytest.approx(10.0)
    assert scene.buildings["no_geometry"].vertices.shape == (0, 3)

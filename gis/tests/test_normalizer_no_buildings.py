# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the anchor-localization paths in normalizer:
no-buildings (terrain/vegetation only) and explicit-anchor (USD reprocess).
"""

from __future__ import annotations

import numpy as np
import pyproj
import pytest

from aodt_py.normalizer import normalize_scene
from aodt_py.scene_builder import SceneBuilder
from aodt_py.scene_data import (
    BuildingCollection,
    BuildingMesh,
    InstanceLayer,
    LayerFrame,
    SceneFrame,
    TerrainMesh,
)


# UTM 18N near Manhattan — projected anchor ~(583500, 4507000), so a
# missed shift is obvious in assertions.
_TEST_CRS = "EPSG:32618"
_ANCHOR_LAT = 40.706
_ANCHOR_LON = -74.012


def _projected_anchor() -> tuple[float, float]:
    fwd = pyproj.Transformer.from_crs(
        pyproj.CRS.from_epsg(4326),
        pyproj.CRS(_TEST_CRS),
        always_xy=True,
    )
    ax, ay = fwd.transform(_ANCHOR_LON, _ANCHOR_LAT)
    return float(ax), float(ay)


def _build_scene(*, anchor_set: bool = True) -> SceneBuilder:
    scene = SceneBuilder()
    scene.frame = SceneFrame(scene_crs=_TEST_CRS)
    if anchor_set:
        scene.frame.anchor_lat = _ANCHOR_LAT
        scene.frame.anchor_lon = _ANCHOR_LON
    return scene


def _make_terrarium_terrain() -> TerrainMesh:
    """Pre-shifted terrain (anchor-local, e.g. USD reprocess pattern)."""
    verts = np.array(
        [
            [-100.0, -100.0, 5.0],
            [100.0, -100.0, 5.0],
            [100.0, 100.0, 5.0],
            [-100.0, 100.0, 5.0],
        ],
        dtype=np.float64,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return TerrainMesh(vertices=verts, indices=indices, frame=LayerFrame.LOCAL)


def _make_gml_terrain(anchor_x: float, anchor_y: float) -> TerrainMesh:
    """Terrain in scene-CRS absolute (frame=SCENE)."""
    verts = np.array(
        [
            [anchor_x - 100.0, anchor_y - 100.0, 5.0],
            [anchor_x + 100.0, anchor_y - 100.0, 5.0],
            [anchor_x + 100.0, anchor_y + 100.0, 5.0],
            [anchor_x - 100.0, anchor_y + 100.0, 5.0],
        ],
        dtype=np.float64,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return TerrainMesh(vertices=verts, indices=indices, frame=LayerFrame.SCENE)


def _make_vegetation_layer(anchor_x: float, anchor_y: float) -> InstanceLayer:
    """Vegetation already reprojected to scene CRS (frame=SCENE)."""
    pos_geo = np.array(
        [
            [_ANCHOR_LON + 0.001, _ANCHOR_LAT + 0.001],
            [_ANCHOR_LON - 0.001, _ANCHOR_LAT - 0.001],
        ],
        dtype=np.float64,
    )
    pos_local = np.array(
        [
            [anchor_x + 80.0, anchor_y + 100.0, 0.0],
            [anchor_x - 80.0, anchor_y - 100.0, 0.0],
        ],
        dtype=np.float64,
    )
    return InstanceLayer(
        positions_geo=pos_geo,
        usd_path="/World/vegetation",
        positions_local=pos_local,
        frame=LayerFrame.SCENE,
    )


def _make_vegetation_source() -> InstanceLayer:
    """Vegetation straight from a WGS-84 importer (frame=SOURCE)."""
    pos_geo = np.array(
        [
            [_ANCHOR_LON + 0.001, _ANCHOR_LAT + 0.001],
            [_ANCHOR_LON - 0.001, _ANCHOR_LAT - 0.001],
        ],
        dtype=np.float64,
    )
    return InstanceLayer(
        positions_geo=pos_geo,
        usd_path="/World/vegetation",
    )


# ---------------------------------------------------------------------------
# Anchor resolution + localization without buildings
# ---------------------------------------------------------------------------


def test_vegetation_only_gets_anchor_shifted() -> None:
    ax, ay = _projected_anchor()
    scene = _build_scene()
    scene.vegetation = _make_vegetation_layer(ax, ay)

    normalize_scene(scene, skip_clip=True)

    assert np.allclose(
        scene.vegetation.positions_local[:, :2],
        [[80.0, 100.0], [-80.0, -100.0]],
        atol=1e-6,
    )
    assert scene.vegetation.frame == LayerFrame.LOCAL


def test_source_vegetation_reprojected_and_shifted() -> None:
    scene = _build_scene()
    scene.vegetation = _make_vegetation_source()

    normalize_scene(scene, skip_clip=True)

    assert scene.vegetation.positions_local is not None
    assert np.allclose(
        scene.frame.to_local(_ANCHOR_LON, _ANCHOR_LAT),
        [0.0, 0.0],
        atol=1e-6,
    )


def test_gml_terrain_gets_anchor_shifted() -> None:
    ax, ay = _projected_anchor()
    scene = _build_scene()
    scene.terrain = _make_gml_terrain(ax, ay)

    normalize_scene(scene, skip_clip=True)

    assert np.all(np.abs(scene.terrain.vertices[:, 0]) <= 100.0 + 1e-6)
    assert np.all(np.abs(scene.terrain.vertices[:, 1]) <= 100.0 + 1e-6)
    assert scene.terrain.frame == LayerFrame.LOCAL


def test_terrarium_terrain_not_shifted_twice() -> None:
    scene = _build_scene()
    scene.terrain = _make_terrarium_terrain()
    original = scene.terrain.vertices.copy()

    normalize_scene(scene, skip_clip=True)

    assert np.array_equal(scene.terrain.vertices, original)


def test_no_anchor_resolves_from_vegetation_midpoint() -> None:
    ax, ay = _projected_anchor()
    scene = _build_scene(anchor_set=False)
    scene.vegetation = _make_vegetation_layer(ax, ay)

    normalize_scene(scene, skip_clip=True)

    # Vegetation midpoint becomes the anchor.
    assert np.allclose(
        scene.vegetation.positions_local[:, :2],
        [[80.0, 100.0], [-80.0, -100.0]],
        atol=1e-6,
    )


def test_no_anchor_resolves_from_terrain_midpoint() -> None:
    ax, ay = _projected_anchor()
    scene = _build_scene(anchor_set=False)
    scene.terrain = _make_gml_terrain(ax, ay)

    normalize_scene(scene, skip_clip=True)

    assert np.all(np.abs(scene.terrain.vertices[:, 0]) <= 100.0 + 1e-6)
    assert np.all(np.abs(scene.terrain.vertices[:, 1]) <= 100.0 + 1e-6)


def test_no_anchor_no_georeferenced_layer_raises() -> None:
    scene = _build_scene(anchor_set=False)
    scene.terrain = _make_terrarium_terrain()

    with pytest.raises(ValueError, match="anchor"):
        normalize_scene(scene, skip_clip=True)


# ---------------------------------------------------------------------------
# Scene bounds
# ---------------------------------------------------------------------------


def test_no_buildings_terrarium_plus_veg_share_anchor_local_frame() -> None:
    ax, ay = _projected_anchor()
    scene = _build_scene()
    scene.terrain = _make_terrarium_terrain()
    scene.vegetation = _make_vegetation_layer(ax, ay)

    normalize_scene(scene, skip_clip=True)

    assert np.all(np.abs(scene.vegetation.positions_local[:, :2]) <= 200.0)
    assert np.allclose(scene.bounds.center, [0.0, 0.0, 0.0])
    assert np.all(np.abs(scene.bounds.lower) <= 200.0)
    assert np.all(np.abs(scene.bounds.upper) <= 200.0)


def test_no_buildings_vegetation_only_bounds_anchor_local() -> None:
    ax, ay = _projected_anchor()
    scene = _build_scene()
    scene.vegetation = _make_vegetation_layer(ax, ay)

    normalize_scene(scene, skip_clip=True)

    assert np.all(np.abs(scene.bounds.lower) <= 200.0)
    assert np.all(np.abs(scene.bounds.upper) <= 200.0)
    assert np.allclose(scene.bounds.center, [0.0, 0.0, 0.0])


def test_no_buildings_gml_terrain_only_anchor_local_after() -> None:
    ax, ay = _projected_anchor()
    scene = _build_scene()
    scene.terrain = _make_gml_terrain(ax, ay)

    normalize_scene(scene, skip_clip=True)

    assert np.all(np.abs(scene.terrain.vertices[:, 0]) <= 200.0)
    assert np.all(np.abs(scene.terrain.vertices[:, 1]) <= 200.0)
    assert np.allclose(scene.bounds.center, [0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# Explicit anchor + buildings (USD reprocess path)
# ---------------------------------------------------------------------------


def _make_local_buildings(
    offset_xy: tuple[float, float] = (0.0, 0.0),
) -> BuildingCollection:
    """Buildings in anchor-local frame (USD reprocess pattern).

    ``offset_xy`` induces a non-zero centroid so any unintended re-center
    is detectable.
    """
    ox, oy = offset_xy
    verts = np.array(
        [
            [ox - 50.0, oy - 50.0, 0.0],
            [ox + 50.0, oy - 50.0, 0.0],
            [ox + 50.0, oy + 50.0, 10.0],
            [ox - 50.0, oy + 50.0, 10.0],
        ],
        dtype=np.float64,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    coll = BuildingCollection()
    coll.add(BuildingMesh(name="bldg_0", vertices=verts, indices=indices))
    coll.frame = LayerFrame.LOCAL
    return coll


def _make_absolute_buildings(
    anchor_x: float, anchor_y: float,
) -> BuildingCollection:
    """Buildings in scene-CRS absolute (frame=SCENE)."""
    verts = np.array(
        [
            [anchor_x - 50.0, anchor_y - 50.0, 0.0],
            [anchor_x + 50.0, anchor_y - 50.0, 0.0],
            [anchor_x + 50.0, anchor_y + 50.0, 10.0],
            [anchor_x - 50.0, anchor_y + 50.0, 10.0],
        ],
        dtype=np.float64,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    coll = BuildingCollection()
    coll.add(BuildingMesh(name="bldg_0", vertices=verts, indices=indices))
    coll.frame = LayerFrame.SCENE
    return coll


def _build_scene_explicit_anchor() -> SceneBuilder:
    scene = _build_scene()
    scene.frame.anchor_explicit = True
    return scene


def test_explicit_anchor_buildings_not_shifted() -> None:
    scene = _build_scene_explicit_anchor()
    scene.buildings = _make_local_buildings(offset_xy=(20.0, -15.0))
    original = scene.buildings["bldg_0"].vertices.copy()

    normalize_scene(scene, skip_clip=True)

    assert np.array_equal(scene.buildings["bldg_0"].vertices, original)
    assert np.allclose(scene.bounds.center, [0.0, 0.0, 0.0])
    assert scene.frame.anchor_lat == _ANCHOR_LAT
    assert scene.frame.anchor_lon == _ANCHOR_LON


def test_explicit_anchor_buildings_plus_vegetation_share_frame() -> None:
    ax, ay = _projected_anchor()
    scene = _build_scene_explicit_anchor()
    scene.buildings = _make_local_buildings(offset_xy=(20.0, -15.0))
    scene.vegetation = _make_vegetation_layer(ax, ay)
    bldg_original = scene.buildings["bldg_0"].vertices.copy()

    normalize_scene(scene, skip_clip=True)

    assert np.array_equal(scene.buildings["bldg_0"].vertices, bldg_original)
    assert np.all(np.abs(scene.vegetation.positions_local[:, :2]) <= 200.0)
    assert np.allclose(scene.bounds.center, [0.0, 0.0, 0.0])


def test_explicit_anchor_usd_terrain_not_double_shifted() -> None:
    scene = _build_scene_explicit_anchor()
    scene.buildings = _make_local_buildings(offset_xy=(20.0, -15.0))
    scene.terrain = _make_terrarium_terrain()
    terrain_original = scene.terrain.vertices.copy()
    bldg_original = scene.buildings["bldg_0"].vertices.copy()

    normalize_scene(scene, skip_clip=True)

    assert np.array_equal(scene.terrain.vertices, terrain_original)
    assert np.array_equal(scene.buildings["bldg_0"].vertices, bldg_original)
    assert np.allclose(scene.bounds.center, [0.0, 0.0, 0.0])


def test_no_explicit_anchor_still_uses_building_centroid() -> None:
    """Regression for the OSM/GML fresh-import path."""
    ax, ay = _projected_anchor()
    scene = _build_scene()
    assert scene.frame.anchor_explicit is False
    scene.buildings = _make_absolute_buildings(ax, ay)

    normalize_scene(scene, skip_clip=True)

    verts = scene.buildings["bldg_0"].vertices
    assert np.all(np.abs(verts[:, 0]) <= 50.0 + 1e-6)
    # Building centroid becomes the anchor: inverse-projecting it must
    # land at the building-centre lon/lat.
    lon, lat = scene.frame.to_geo(0.0, 0.0)
    fwd = pyproj.Transformer.from_crs(
        pyproj.CRS.from_epsg(4326), pyproj.CRS(_TEST_CRS), always_xy=True,
    )
    bx, by = fwd.transform(lon, lat)
    assert np.isclose(bx, ax, atol=1e-3)
    assert np.isclose(by, ay, atol=1e-3)


def test_local_layer_without_anchor_in_georeferenced_scene_raises() -> None:
    """An anchor-local layer in a scene with a CRS but no preset anchor has
    no defined origin; normalization refuses it instead of guessing."""
    scene = _build_scene(anchor_set=False)
    scene.terrain = _make_terrarium_terrain()

    with pytest.raises(ValueError, match="'terrain' is anchor-local"):
        normalize_scene(scene, skip_clip=True)


def test_local_layer_next_to_scene_buildings_without_anchor_raises() -> None:
    """The building centroid must not silently become the origin of an
    anchor-local terrain that was produced relative to something else."""
    ax, ay = _projected_anchor()
    scene = _build_scene(anchor_set=False)
    scene.buildings = _make_absolute_buildings(ax, ay)
    scene.terrain = _make_terrarium_terrain()

    with pytest.raises(ValueError, match="'terrain' is anchor-local"):
        normalize_scene(scene, skip_clip=True)


def test_synthetic_local_terrain_without_anchor_is_accepted() -> None:
    """The placeholder ground plane is LOCAL by construction and exempt."""
    ax, ay = _projected_anchor()
    scene = _build_scene(anchor_set=False)
    scene.buildings = _make_absolute_buildings(ax, ay)
    terrain = _make_terrarium_terrain()
    terrain.synthetic = True
    scene.terrain = terrain

    normalize_scene(scene, skip_clip=True)
    assert scene.buildings.frame == LayerFrame.LOCAL

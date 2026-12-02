# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the LayerFrame model: SOURCE -> SCENE -> LOCAL normalization."""

from __future__ import annotations

import numpy as np
import pyproj
import pytest

from aodt_py.crs import to_xy_order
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

# JGD2011 datum: buildings in EPSG:6677 (Japan Plane Rectangular IX,
# northing-first authority order), scene CRS EPSG:6691 (Plane Rectangular XI).
_BUILDING_CRS = "EPSG:6677"
_SCENE_CRS = "EPSG:6691"

_TOKYO = (139.767, 35.681)  # (lon, lat)


def _authority_order_vertices() -> np.ndarray:
    """Building quad in EPSG:6677 *authority* order (northing, easting).

    A 20 x 30 m quad around Tokyo in JGD2011 plane IX coordinates.
    """
    fwd = pyproj.Transformer.from_crs(
        "EPSG:4326", _BUILDING_CRS, always_xy=True,
    )
    ex, ny = fwd.transform(*_TOKYO)
    # Columns are (northing, easting) as the authority declares.
    return np.array(
        [
            [ny - 15.0, ex - 10.0, 0.0],
            [ny - 15.0, ex + 10.0, 0.0],
            [ny + 15.0, ex + 10.0, 12.0],
            [ny + 15.0, ex - 10.0, 12.0],
        ],
        dtype=np.float64,
    )


def _make_buildings() -> BuildingCollection:
    verts = _authority_order_vertices()
    # The importer contract: when the source CRS is northing-first, the
    # importer swaps columns 0/1 so vertices are (easting, northing).
    if to_xy_order(_BUILDING_CRS):
        verts = verts[:, [1, 0, 2]]
    coll = BuildingCollection(
        frame=LayerFrame.SOURCE, source_crs=_BUILDING_CRS,
        heights_absolute=True,
    )
    coll.add(BuildingMesh(
        name="bldg_0",
        vertices=verts,
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
    ))
    return coll


def _make_terrain() -> TerrainMesh:
    """Terrain quad in WGS-84 lon/lat around Tokyo (frame=SOURCE)."""
    lon, lat = _TOKYO
    verts = np.array(
        [
            [lon - 0.002, lat - 0.002, 40.0],
            [lon + 0.002, lat - 0.002, 41.0],
            [lon + 0.002, lat + 0.002, 42.0],
            [lon - 0.002, lat + 0.002, 40.5],
        ],
        dtype=np.float64,
    )
    return TerrainMesh(
        vertices=verts,
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
        frame=LayerFrame.SOURCE,
        source_crs="EPSG:4326",
    )


def _make_vegetation() -> InstanceLayer:
    lon, lat = _TOKYO
    return InstanceLayer(
        positions_geo=np.array(
            [[lon - 0.001, lat - 0.001], [lon + 0.001, lat + 0.001]],
            dtype=np.float64,
        ),
        usd_path="/World/vegetation",
    )


def _scene(*, explicit_anchor: bool = False) -> SceneBuilder:
    scene = SceneBuilder()
    scene.frame = SceneFrame(scene_crs=_SCENE_CRS)
    if explicit_anchor:
        scene.frame.anchor_lat = _TOKYO[1] + 0.0005
        scene.frame.anchor_lon = _TOKYO[0] - 0.0005
        scene.frame.anchor_explicit = True
    return scene


def test_source_layers_normalize_to_local() -> None:
    scene = _scene()
    scene.buildings = _make_buildings()
    scene.terrain = _make_terrain()
    scene.vegetation = _make_vegetation()

    normalize_scene(scene, skip_clip=True)

    assert scene.buildings.frame == LayerFrame.LOCAL
    assert scene.terrain.frame == LayerFrame.LOCAL
    assert scene.vegetation.frame == LayerFrame.LOCAL

    # Anchor is the building AABB XY midpoint.
    bx = scene.buildings["bldg_0"].vertices
    assert np.allclose(
        0.5 * (bx[:, 0].min() + bx[:, 0].max()), 0.0, atol=1e-6,
    )
    assert np.allclose(
        0.5 * (bx[:, 1].min() + bx[:, 1].max()), 0.0, atol=1e-6,
    )

    # to_local(anchor) == (0, 0).
    x, y = scene.frame.to_local(scene.frame.anchor_lon, scene.frame.anchor_lat)
    assert np.allclose([x, y], [0.0, 0.0], atol=1e-6)

    # Terrain vertices match an independent pyproj computation.
    fwd = pyproj.Transformer.from_crs(
        "EPSG:4326", _SCENE_CRS, always_xy=True,
    )
    lon, lat = _TOKYO
    exp_x, exp_y = fwd.transform(
        np.array([lon - 0.002, lon + 0.002, lon + 0.002, lon - 0.002]),
        np.array([lat - 0.002, lat - 0.002, lat + 0.002, lat + 0.002]),
    )
    np.testing.assert_allclose(
        scene.terrain.vertices[:, 0], exp_x - scene.frame.anchor_x, atol=1e-6,
    )
    np.testing.assert_allclose(
        scene.terrain.vertices[:, 1], exp_y - scene.frame.anchor_y, atol=1e-6,
    )

    # Vegetation positions match the same independent transform.
    exp_vx, exp_vy = fwd.transform(
        [lon - 0.001, lon + 0.001], [lat - 0.001, lat + 0.001],
    )
    np.testing.assert_allclose(
        scene.vegetation.positions_local[:, 0],
        np.asarray(exp_vx) - scene.frame.anchor_x,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        scene.vegetation.positions_local[:, 1],
        np.asarray(exp_vy) - scene.frame.anchor_y,
        atol=1e-6,
    )


def test_explicit_anchor_shifts_all_layers_equally() -> None:
    scene = _scene(explicit_anchor=True)
    scene.buildings = _make_buildings()
    scene.terrain = _make_terrain()
    scene.vegetation = _make_vegetation()

    # Expected anchor in scene CRS.
    fwd = pyproj.Transformer.from_crs(
        "EPSG:4326", _SCENE_CRS, always_xy=True,
    )
    exp_ax, exp_ay = fwd.transform(
        scene.frame.anchor_lon, scene.frame.anchor_lat,
    )

    normalize_scene(scene, skip_clip=True)

    assert np.isclose(scene.frame.anchor_x, exp_ax, atol=1e-6)
    assert np.isclose(scene.frame.anchor_y, exp_ay, atol=1e-6)

    # Buildings' scene-CRS centroid must be shifted by exactly the anchor.
    src = _authority_order_vertices()
    src = src[:, [1, 0, 2]]  # easting, northing
    b_tx = pyproj.Transformer.from_crs(
        _BUILDING_CRS, _SCENE_CRS, always_xy=True,
    )
    sx, sy = b_tx.transform(src[:, 0], src[:, 1])
    exp_bx = np.asarray(sx) - exp_ax
    exp_by = np.asarray(sy) - exp_ay
    np.testing.assert_allclose(
        scene.buildings["bldg_0"].vertices[:, 0], exp_bx, atol=1e-6,
    )
    np.testing.assert_allclose(
        scene.buildings["bldg_0"].vertices[:, 1], exp_by, atol=1e-6,
    )

    # to_local(anchor) == (0, 0) for the explicit anchor too.
    x, y = scene.frame.to_local(scene.frame.anchor_lon, scene.frame.anchor_lat)
    assert np.allclose([x, y], [0.0, 0.0], atol=1e-6)


def test_no_crs_local_layers_normalize() -> None:
    """Non-georeferenced scene: all layers LOCAL, no CRS — passes through."""
    scene = SceneBuilder()
    scene.frame = SceneFrame()
    coll = BuildingCollection(frame=LayerFrame.LOCAL)
    coll.add(BuildingMesh(
        name="b",
        vertices=np.array(
            [[0, 0, 0], [10, 0, 0], [10, 10, 5], [0, 10, 5]],
            dtype=np.float64,
        ),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
    ))
    scene.buildings = coll

    normalize_scene(scene, skip_clip=True)

    assert scene.buildings["b"].vertices[2, 2] == 5.0
    assert scene.bounds is not None


def test_no_crs_with_source_layer_raises() -> None:
    scene = SceneBuilder()
    scene.frame = SceneFrame()
    scene.terrain = _make_terrain()

    with pytest.raises(ValueError, match="no CRS"):
        normalize_scene(scene, skip_clip=True)


def test_terrain_synthetic_flag() -> None:
    """No imported terrain -> normalize generates a plane marked synthetic."""
    scene = SceneBuilder()
    scene.frame = SceneFrame()
    coll = BuildingCollection(frame=LayerFrame.LOCAL)
    coll.add(BuildingMesh(
        name="b",
        vertices=np.array(
            [[0, 0, 0], [10, 0, 0], [10, 10, 5], [0, 10, 5]],
            dtype=np.float64,
        ),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
    ))
    scene.buildings = coll

    with pytest.warns(UserWarning, match="synthetic ground plane"):
        normalize_scene(scene, skip_clip=True)

    assert scene.terrain is not None
    assert scene.terrain.synthetic is True


def test_real_terrain_not_synthetic() -> None:
    scene = _scene()
    scene.terrain = _make_terrain()

    normalize_scene(scene, skip_clip=True)

    assert scene.terrain is not None
    assert scene.terrain.synthetic is False


def test_geographic_scene_crs_raises() -> None:
    scene = SceneBuilder()
    scene.frame = SceneFrame(scene_crs="EPSG:4326")
    scene.terrain = _make_terrain()

    with pytest.raises(ValueError):
        normalize_scene(scene, skip_clip=True)


def test_source_layer_without_source_crs_raises() -> None:
    scene = _scene()
    scene.terrain = TerrainMesh(
        vertices=np.array(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64,
        ),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
        frame=LayerFrame.SOURCE,
        source_crs=None,
    )

    with pytest.raises(ValueError, match="source_crs"):
        normalize_scene(scene, skip_clip=True)

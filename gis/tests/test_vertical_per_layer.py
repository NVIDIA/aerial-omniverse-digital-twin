# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-layer vertical-datum conversion in ``_convert_to_ellipsoidal``.

A fake ``get_transformer`` adds +36 m to every Z so no PROJ grid is needed.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

import aodt_py.crs as crs_mod
from aodt_py.normalizer import _convert_to_ellipsoidal
from aodt_py.scene_builder import SceneBuilder
from aodt_py.scene_data import (
    BuildingCollection,
    BuildingMesh,
    InstanceLayer,
    LayerFrame,
    SceneFrame,
    TerrainMesh,
)


class _FakeTransformer:
    """Mimics pyproj.Transformer.transform for (lon, lat, z) inputs."""

    def transform(self, lon, lat, z=None):
        if z is None:
            return lon, lat
        return lon, lat, np.asarray(z) + 36.0


@pytest.fixture()
def fake_vertical_transformer(monkeypatch):
    calls = []

    def _fake(src, dst, *, vertical=False):
        calls.append((src, dst, vertical))
        return _FakeTransformer()

    monkeypatch.setattr(crs_mod, "get_transformer", _fake)
    return calls


def _scene() -> SceneBuilder:
    scene = SceneBuilder()
    scene.frame = SceneFrame(
        scene_crs="EPSG:32654",
        anchor_lat=35.68,
        anchor_lon=139.76,
        anchor_x=380000.0,
        anchor_y=3952000.0,
    )
    return scene


def _tri_verts(z: float = 0.0) -> np.ndarray:
    return np.array(
        [[0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z]], dtype=np.float64,
    )


def _tri_idx() -> np.ndarray:
    return np.array([0, 1, 2], dtype=np.uint32)


def _add_terrain(scene: SceneBuilder, vertical_crs: str | None) -> None:
    scene.terrain = TerrainMesh(
        vertices=_tri_verts(),
        indices=_tri_idx(),
        frame=LayerFrame.LOCAL,
        vertical_crs=vertical_crs,
    )


def _add_buildings(scene: SceneBuilder, vertical_crs: str | None) -> None:
    coll = BuildingCollection(
        frame=LayerFrame.LOCAL, vertical_crs=vertical_crs,
    )
    coll.add(BuildingMesh(name="b", vertices=_tri_verts(10.0), indices=_tri_idx()))
    scene.buildings = coll


def _add_vegetation(scene: SceneBuilder) -> None:
    scene.vegetation = InstanceLayer(
        positions_geo=np.array([[139.76, 35.68]], dtype=np.float64),
        usd_path="/World/vegetation",
        positions_local=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        frame=LayerFrame.LOCAL,
    )


def test_per_layer_conversion(fake_vertical_transformer) -> None:
    scene = _scene()
    _add_terrain(scene, "EPSG:5773")
    _add_buildings(scene, "ellipsoid")
    _add_vegetation(scene)

    terrain_z0 = scene.terrain.vertices[:, 2].copy()
    bldg_z0 = scene.buildings["b"].vertices[:, 2].copy()
    veg_z0 = scene.vegetation.positions_local[:, 2].copy()

    _convert_to_ellipsoidal(scene)

    # Terrain (+36 via fake) and vegetation (uses terrain's datum) convert;
    # buildings were already ellipsoidal and stay untouched.
    np.testing.assert_allclose(scene.terrain.vertices[:, 2], terrain_z0 + 36.0)
    np.testing.assert_allclose(scene.buildings["b"].vertices[:, 2], bldg_z0)
    np.testing.assert_allclose(
        scene.vegetation.positions_local[:, 2], veg_z0 + 36.0,
    )

    assert scene.terrain.vertical_crs == "ellipsoid"
    assert scene.buildings.vertical_crs == "ellipsoid"
    assert scene.frame.vertical_datum == "ellipsoid"


def test_all_buildings_convert(fake_vertical_transformer) -> None:
    scene = _scene()
    coll = BuildingCollection(frame=LayerFrame.LOCAL, vertical_crs="EPSG:6695")
    for i in range(3):
        coll.add(BuildingMesh(name=f"b{i}", vertices=_tri_verts(10.0 * i), indices=_tri_idx()))
    scene.buildings = coll

    _convert_to_ellipsoidal(scene)

    for i in range(3):
        np.testing.assert_allclose(scene.buildings[f"b{i}"].vertices[:, 2], 10.0 * i + 36.0)
    assert scene.buildings.vertical_crs == "ellipsoid"
    assert scene.frame.vertical_datum == "ellipsoid"


def test_terrain_unclipped_converts_with_terrain(fake_vertical_transformer) -> None:
    scene = _scene()
    _add_terrain(scene, "EPSG:5773")
    scene.terrain_unclipped = TerrainMesh(
        vertices=_tri_verts(5.0),
        indices=_tri_idx(),
        frame=LayerFrame.LOCAL,
        vertical_crs="EPSG:5773",
    )

    _convert_to_ellipsoidal(scene)

    np.testing.assert_allclose(scene.terrain.vertices[:, 2], 36.0)
    np.testing.assert_allclose(scene.terrain_unclipped.vertices[:, 2], 41.0)


def test_unknown_terrain_datum_warns_and_leaves_the_scene_unknown(
    fake_vertical_transformer, caplog,
) -> None:
    """A terrain of unknown datum is used as-is and the scene has no datum.

    Grounding puts the buildings on that terrain, so the scene's heights
    follow its unknown datum: the buildings' own datum does not make the
    scene ellipsoidal, and the export states "unknown".
    """
    from aodt_py.crs import exported_vertical_datum

    scene = _scene()
    _add_terrain(scene, None)
    _add_buildings(scene, "ellipsoid")

    with caplog.at_level(logging.WARNING, logger="aodt_py.normalizer"):
        _convert_to_ellipsoidal(scene)

    np.testing.assert_allclose(scene.terrain.vertices[:, 2], 0.0)
    assert scene.frame.vertical_datum is None
    assert exported_vertical_datum(scene.frame.vertical_datum) == "unknown"
    assert any("unknown vertical datum" in r.message for r in caplog.records)


def test_synthetic_terrain_under_ellipsoidal_buildings_is_ellipsoidal(
    fake_vertical_transformer, caplog,
) -> None:
    """A flat synthetic ground under ellipsoidal buildings stays at 0, ellipsoidal.

    The buildings carry no geoid to lift the ground with, so it stays at
    height 0 of their (ellipsoidal) height system.
    """
    scene = _scene()
    _add_terrain(scene, None)
    scene.terrain.synthetic = True
    _add_buildings(scene, "ellipsoid")

    with caplog.at_level(logging.WARNING, logger="aodt_py.normalizer"):
        _convert_to_ellipsoidal(scene)

    np.testing.assert_allclose(scene.terrain.vertices[:, 2], 0.0)
    assert scene.frame.vertical_datum == "ellipsoid"
    assert not any("unknown vertical datum" in r.message for r in caplog.records)


def test_synthetic_terrain_is_lifted_onto_the_geoid_with_the_buildings(
    fake_vertical_transformer,
) -> None:
    """A flat synthetic ground is lifted with the buildings' vertical CRS.

    It is height 0 of the buildings' height system, so it is converted with
    their vertical CRS to the local geoid height (+36 m in the fake), and the
    scene is ellipsoidal.
    """
    scene = _scene()
    _add_terrain(scene, None)
    scene.terrain.synthetic = True
    _add_buildings(scene, "EPSG:6695")

    _convert_to_ellipsoidal(scene)

    np.testing.assert_allclose(scene.terrain.vertices[:, 2], 36.0)
    np.testing.assert_allclose(scene.buildings["b"].vertices[:, 2], 46.0)
    assert scene.terrain.vertical_crs == "ellipsoid"
    assert scene.frame.vertical_datum == "ellipsoid"


def test_synthetic_terrain_without_any_datum_leaves_none(
    fake_vertical_transformer,
) -> None:
    """No layer has a datum: the flat ground stays at 0 and the frame has none.

    The export then states "unknown".
    """
    scene = _scene()
    _add_terrain(scene, None)
    scene.terrain.synthetic = True
    _add_buildings(scene, None)

    _convert_to_ellipsoidal(scene)

    np.testing.assert_allclose(scene.terrain.vertices[:, 2], 0.0)
    assert scene.frame.vertical_datum is None
    assert not fake_vertical_transformer


def test_real_ellipsoid_terrain_yields_ellipsoid(
    fake_vertical_transformer,
) -> None:
    scene = _scene()
    _add_terrain(scene, "ellipsoid")

    _convert_to_ellipsoidal(scene)

    assert scene.frame.vertical_datum == "ellipsoid"


def test_no_scene_crs_skips(fake_vertical_transformer) -> None:
    scene = _scene()
    scene.frame.scene_crs = None
    _add_terrain(scene, "EPSG:5773")

    _convert_to_ellipsoidal(scene)

    np.testing.assert_allclose(scene.terrain.vertices[:, 2], 0.0)
    assert not fake_vertical_transformer  # no transformer built

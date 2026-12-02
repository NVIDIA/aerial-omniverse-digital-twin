# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for S2 tiled-USD helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

s2sphere = pytest.importorskip("s2sphere")
shapely = pytest.importorskip("shapely")

from aodt_py.exporters.s2_tiling import (
    assign_building_to_tile,
    clip_mesh_to_polygon,
    covering_tiles,
    split_terrain_s2,
    tile_buildings_s2,
)
from aodt_py.scene_data import (
    BuildingCollection,
    BuildingMesh,
    InteriorMesh,
    SceneFrame,
    TerrainMesh,
)
from shapely.geometry import box


def _tokyo_frame() -> SceneFrame:
    return SceneFrame(
        scene_crs="EPSG:32654",
        anchor_lat=35.6812,
        anchor_lon=139.7671,
        anchor_x=372000.0,
        anchor_y=3948000.0,
    )


def _box_mesh(name: str, x0: float, y0: float, x1: float, y1: float, z: float = 10.0):
    verts = np.array([
        [x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0],
        [x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z],
    ], dtype=np.float64)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return BuildingMesh(name=name, vertices=verts, indices=idx)


def _full_cover_terrain() -> TerrainMesh:
    return TerrainMesh(
        vertices=np.array([
            [-500.0, -500.0, 10.0],
            [500.0, -500.0, 10.0],
            [500.0, 500.0, 12.0],
            [-500.0, 500.0, 11.0],
        ], dtype=np.float64),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
    )


def test_covering_tiles_returns_whole_cells_at_level():
    frame = _tokyo_frame()
    tiles = covering_tiles(frame, -200.0, 400.0, -200.0, 400.0, level=14)
    assert len(tiles) >= 1
    for t in tiles:
        assert t.cell_id.level() == 14
        assert t.token == t.cell_id.to_token()
        assert t.id_u64 == int(t.cell_id.id())
        assert not t.boundary_xy.is_empty


def test_assign_building_area_majority_and_tiebreak():
    from aodt_py.exporters.s2_tiling import S2Tile
    from shapely.geometry import Polygon

    left = S2Tile(
        cell_id=object(),
        token="left",
        id_u64=200,
        boundary_xy=Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
    )
    right = S2Tile(
        cell_id=object(),
        token="right",
        id_u64=100,
        boundary_xy=Polygon([(1, 0), (2, 0), (2, 1), (1, 1)]),
    )
    building = BuildingMesh(
        name="b0",
        vertices=np.array([
            [0.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [1.2, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float64),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
    )
    assert assign_building_to_tile(building, [left, right]) == 0

    tied = BuildingMesh(
        name="b1",
        vertices=np.array([
            [0.5, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 1.0, 0.0],
            [0.5, 1.0, 0.0],
        ], dtype=np.float64),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
    )
    assert assign_building_to_tile(tied, [left, right]) == 1

    outside = BuildingMesh(
        name="b2",
        vertices=np.array([
            [5.0, 5.0, 0.0],
            [6.0, 5.0, 0.0],
            [6.0, 6.0, 0.0],
            [5.0, 6.0, 0.0],
        ], dtype=np.float64),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
    )
    assert assign_building_to_tile(outside, [left, right]) is None


def test_clip_mesh_to_polygon_keeps_interior_triangle():
    verts = np.array([
        [0.0, 0.0, 1.0],
        [2.0, 0.0, 2.0],
        [0.0, 2.0, 3.0],
    ], dtype=np.float64)
    idx = np.array([0, 1, 2], dtype=np.uint32)
    poly = box(0.0, 0.0, 3.0, 3.0)
    out_v, out_i, _ = clip_mesh_to_polygon(verts, idx, poly)
    assert out_i.size >= 3
    assert out_v.shape[1] == 3


def test_split_terrain_s2_always_nonempty():
    frame = _tokyo_frame()
    tiles = covering_tiles(frame, -50.0, 100.0, -50.0, 100.0, level=15)
    parts = split_terrain_s2(_full_cover_terrain(), tiles)
    assert len(parts) == len(tiles)
    for mesh in parts:
        assert mesh is not None
        assert not mesh.is_empty


def test_assert_s2_ground_coverage_passes_after_split():
    from aodt_py.exporters.s2_tiling import assert_s2_ground_coverage

    frame = _tokyo_frame()
    tiles = covering_tiles(frame, -50.0, 100.0, -50.0, 100.0, level=15)
    parts = split_terrain_s2(_full_cover_terrain(), tiles)
    assert_s2_ground_coverage(tiles, parts)


def test_split_terrain_s2_whole_cells_requires_full_dem():
    frame = _tokyo_frame()
    tiles = covering_tiles(frame, -50.0, 100.0, -50.0, 100.0, level=15)
    terrain = TerrainMesh(
        vertices=np.array([
            [-10.0, -10.0, 10.0],
            [10.0, -10.0, 10.0],
            [10.0, 10.0, 12.0],
            [-10.0, 10.0, 11.0],
        ], dtype=np.float64),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
    )
    with pytest.raises(RuntimeError, match="source terrain covers only|does not intersect"):
        split_terrain_s2(terrain, tiles)


def test_s2_clip_false_prefers_terrain_unclipped_over_clipped():
    """clip=false tiling must use the unclipped DEM snapshot, not building-clipped terrain."""
    from aodt_py.exporters.s2_tiling import assert_s2_ground_coverage

    frame = _tokyo_frame()
    tiles = covering_tiles(frame, -50.0, 100.0, -50.0, 100.0, level=15)
    clipped = TerrainMesh(
        vertices=np.array([
            [-10.0, -10.0, 10.0],
            [10.0, -10.0, 10.0],
            [10.0, 10.0, 12.0],
            [-10.0, 10.0, 11.0],
        ], dtype=np.float64),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32),
    )
    unclipped = _full_cover_terrain()
    # Mimic exporter selection: clip=false → terrain_unclipped.
    parts = split_terrain_s2(unclipped, tiles)
    assert_s2_ground_coverage(tiles, parts)
    with pytest.raises(RuntimeError, match="source terrain covers only|does not intersect"):
        split_terrain_s2(clipped, tiles)


def test_assert_s2_ground_coverage_raises_on_gap():
    from aodt_py.exporters.s2_tiling import S2Tile, assert_s2_ground_coverage
    from shapely.geometry import Polygon

    tile = S2Tile(
        cell_id=object(),
        token="gap",
        id_u64=1,
        boundary_xy=Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
    )
    tiny = TerrainMesh(
        vertices=np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float64),
        indices=np.array([0, 1, 2], dtype=np.uint32),
    )
    with pytest.raises(RuntimeError, match="ground plane"):
        assert_s2_ground_coverage([tile], [tiny])


def test_resolve_s2_download_extent_clip_false_grows_bbox():
    from aodt_py.exporters.s2_tiling import resolve_s2_download_extent

    interest = (-122.36, 47.61, -122.34, 47.63)
    clipped, cells_c = resolve_s2_download_extent(interest, 14, clip=True)
    whole, cells_w = resolve_s2_download_extent(interest, 14, clip=False)
    assert clipped == interest
    assert cells_c == cells_w
    assert len(cells_w) >= 1
    assert whole[0] <= interest[0] and whole[1] <= interest[1]
    assert whole[2] >= interest[2] and whole[3] >= interest[3]
    assert whole != interest


def test_flat_terrain_follows_polygon_not_aabb():
    from aodt_py.exporters.s2_tiling import _flat_terrain_for_poly
    from shapely.geometry import Point, Polygon

    # Diamond whose AABB corners lie outside the cell.
    diamond = Polygon([(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)])
    mesh = _flat_terrain_for_poly(diamond, z=5.0)
    assert not mesh.is_empty
    assert mesh.vertices.shape[0] == 4
    assert mesh.indices.size >= 6
    for x, y, z in mesh.vertices:
        assert abs(z - 5.0) < 1e-9
        assert diamond.buffer(1e-6).contains(Point(float(x), float(y)))
    # AABB corner (1,1) must not be a mesh vertex.
    xy = {(round(float(v[0]), 9), round(float(v[1]), 9)) for v in mesh.vertices}
    assert (1.0, 1.0) not in xy
    assert (-1.0, -1.0) not in xy


def test_tile_clip_poly_empty_intersection_stays_empty():
    from aodt_py.exporters.s2_tiling import S2Tile, _tile_clip_poly
    from shapely.geometry import Polygon

    tile = S2Tile(
        cell_id=object(),
        token="t",
        id_u64=1,
        boundary_xy=Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
    )
    interest = Polygon([(5, 5), (6, 5), (6, 6), (5, 6)])
    clip = _tile_clip_poly(tile, interest)
    assert clip.is_empty
    # Overlap still returns cell ∩ interest (not full cell).
    overlap = _tile_clip_poly(
        tile, Polygon([(0.5, 0.5), (2, 0.5), (2, 2), (0.5, 2)]),
    )
    assert not overlap.is_empty
    assert overlap.within(tile.boundary_xy.buffer(1e-9))
    assert overlap.bounds[0] >= 0.5 - 1e-9


def test_download_extent_antimeridian_stays_tight():
    from aodt_py.exporters.s2_tiling import (
        covering_cell_ids_wgs84,
        download_extent_from_cell_ids,
    )

    # Two small patches on either side of ±180 (Fiji / date line).
    west_cells = covering_cell_ids_wgs84(179.2, -16.6, 179.8, -16.2, level=12)
    east_cells = covering_cell_ids_wgs84(-179.8, -16.6, -179.2, -16.2, level=12)
    cells = west_cells + east_cells
    assert cells

    west, min_lat, east, max_lat = download_extent_from_cell_ids(cells)
    assert min_lat < max_lat
    # Crossing ±180 → west > east; arc must stay local (not near-global).
    assert west > east
    span = (180.0 - west) + (east - (-180.0))
    assert span < 5.0

    # Non-crossing region still returns west <= east.
    seattle = covering_cell_ids_wgs84(-122.36, 47.61, -122.34, 47.63, level=14)
    w2, _, e2, _ = download_extent_from_cell_ids(seattle)
    assert w2 <= e2
    assert (e2 - w2) < 1.0


def test_interiors_follow_exterior_building_cell():
    from aodt_py.exporters.s2_tiling import S2Tile
    from aodt_py.exporters.tiled_usd_exporter import _tile_interiors
    from shapely.geometry import Polygon

    left = S2Tile(
        cell_id=object(), token="left", id_u64=10,
        boundary_xy=Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
    )
    right = S2Tile(
        cell_id=object(), token="right", id_u64=20,
        boundary_xy=Polygon([(10, 0), (20, 0), (20, 10), (10, 10)]),
    )
    buildings = BuildingCollection()
    buildings.add(_box_mesh("b_left", 1.0, 1.0, 3.0, 3.0))
    buildings.add(_box_mesh("b_right", 12.0, 1.0, 14.0, 3.0))
    interiors = {
        "b_left": InteriorMesh(
            name="b_left",
            vertices=np.array(
                [[1.5, 1.5, 1.0], [2.5, 1.5, 1.0], [1.5, 2.5, 1.0]],
                dtype=np.float64,
            ),
            indices=np.array([0, 1, 2], dtype=np.uint32),
        ),
        "b_right": InteriorMesh(
            name="b_right",
            vertices=np.array(
                [[12.5, 1.5, 1.0], [13.5, 1.5, 1.0], [12.5, 2.5, 1.0]],
                dtype=np.float64,
            ),
            indices=np.array([0, 1, 2], dtype=np.uint32),
        ),
    }
    scene = SimpleNamespace(buildings=buildings, interiors=interiors)
    tile_buildings, building_tile_map = tile_buildings_s2(scene, [left, right])
    assert building_tile_map["b_left"] == 0
    assert building_tile_map["b_right"] == 1
    assert "b_left" in tile_buildings[0].buildings
    assert "b_right" in tile_buildings[1].buildings

    tile_interiors = _tile_interiors(scene, 2, building_tile_map)
    assert tile_interiors[0] is not None and "b_left" in tile_interiors[0]
    assert tile_interiors[1] is not None and "b_right" in tile_interiors[1]
    assert "b_right" not in (tile_interiors[0] or {})
    assert "b_left" not in (tile_interiors[1] or {})


def test_tiled_usd_exporter_s2_smoke(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd
    from aodt_py.exporters.tiled_usd_exporter import TiledUsdExporter

    frame = _tokyo_frame()
    s2_level = 15
    s2_tiles = covering_tiles(frame, -50.0, 100.0, -50.0, 100.0, level=s2_level)
    assert s2_tiles

    buildings = BuildingCollection()
    buildings.add(_box_mesh("b0", 0.0, 0.0, 5.0, 5.0))
    scene = SimpleNamespace(
        terrain=_full_cover_terrain(),
        buildings=buildings,
        interiors=None,
        mobility=None,
        vegetation=None,
        frame=frame,
    )
    master = tmp_path / "master.usd"
    TiledUsdExporter().export(
        scene,
        str(master),
        units="m",
        mode="s2",
        s2_level=s2_level,
        s2_clip=False,
        s2_cell_ids=[t.id_u64 for t in s2_tiles],
    )

    tile_dir = tmp_path / "master_tiles"
    tile_paths = sorted(tile_dir.glob("tile_s2_*.usd"))
    assert master.is_file()
    assert len(tile_paths) == len(s2_tiles)
    expected_names = {f"tile_s2_{t.token}" for t in s2_tiles}
    assert {p.stem for p in tile_paths} == expected_names

    master_stage = Usd.Stage.Open(str(master))
    assert master_stage is not None
    for name in expected_names:
        prim = master_stage.GetPrimAtPath(f"/World/{name}")
        assert prim and prim.IsValid(), f"master missing /World/{name}"
        assert prim.HasAuthoredReferences(), f"master /World/{name} has no reference"

    token_by_id = {t.id_u64: t.token for t in s2_tiles}
    for tile_path in tile_paths:
        stage = Usd.Stage.Open(str(tile_path))
        assert stage is not None
        world = stage.GetPrimAtPath("/World")
        ground = stage.GetPrimAtPath("/World/ground_plane")
        assert world and world.IsValid()
        assert ground and ground.IsValid()
        for prim in (world, ground):
            assert prim.HasAttribute("asim:s2CellId")
            assert prim.HasAttribute("asim:s2Level")
            cell_id = int(prim.GetAttribute("asim:s2CellId").Get())
            assert int(prim.GetAttribute("asim:s2Level").Get()) == s2_level
            assert cell_id in token_by_id
            assert tile_path.stem == f"tile_s2_{token_by_id[cell_id]}"

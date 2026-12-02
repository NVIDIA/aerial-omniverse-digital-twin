# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test world stage read functionality."""

from typing import Tuple, Optional
from dataclasses import dataclass
import struct
import numpy as np
import pytest
from pxr import Usd, UsdGeom, Vt, Gf, Sdf
from mobility_model.utils import CoordinateTransformer
from aodt.utils import Int3, Float3  # type: ignore[attr-defined]
from aodt.stage.world_reader import (
    read_mobility_triangles_and_vertices,
    get_coordinate_transformer,
    get_z_from_x_y,
    DownwardProjectionCache,
    _ray_triangle_intersection,
    _ray_triangles_min_distance,
    _hit_z,
)


def create_test_mobility_domain_stage() -> Tuple[Usd.Stage, Usd.Prim]:
    """Create test mobility stage generator include mesh '/World/mobility_domain'."""
    stage = Usd.Stage.CreateInMemory()
    mobility = UsdGeom.Mesh.Define(stage, "/World/mobility_domain")
    return stage, mobility


def test_read_mobility_simple_triangle() -> None:
    """Test reading a single triangle mesh with identity transform."""
    stage, mobility = create_test_mobility_domain_stage()
    points = Vt.Vec3fArray(3)
    points[0] = Gf.Vec3f(0, 0, 0)
    points[1] = Gf.Vec3f(1, 0, 0)
    points[2] = Gf.Vec3f(0, 1, 0)
    indices = Vt.IntArray([0, 1, 2])
    counts = Vt.IntArray([3])
    mobility.CreatePointsAttr(points)
    mobility.CreateFaceVertexIndicesAttr(indices)
    mobility.CreateFaceVertexCountsAttr(counts)
    # by default (no mobility type), so all triangles should be outdoor
    outdoor_triangles, indoor_triangles, vertices, err = (
        read_mobility_triangles_and_vertices(stage)
    )
    assert err == 0
    assert len(outdoor_triangles) == 1
    assert len(indoor_triangles) == 0
    assert len(vertices) == 3
    assert outdoor_triangles[0] == Int3(0, 1, 2)
    assert vertices[0] == Float3(0, 0, 0)
    assert vertices[1] == Float3(1, 0, 0)
    assert vertices[2] == Float3(0, 1, 0)


def test_read_mobility_with_indoor_triangle() -> None:
    """Test reading a triangle mesh with mobility type set to indoor."""
    stage, mobility = create_test_mobility_domain_stage()
    points = Vt.Vec3fArray(3)
    points[0] = Gf.Vec3f(0, 0, 0)
    points[1] = Gf.Vec3f(1, 0, 0)
    points[2] = Gf.Vec3f(0, 1, 0)
    indices = Vt.IntArray([0, 1, 2])
    counts = Vt.IntArray([3])
    mobility.CreatePointsAttr(points)
    mobility.CreateFaceVertexIndicesAttr(indices)
    mobility.CreateFaceVertexCountsAttr(counts)
    mobility.GetPrim().CreateAttribute(
        "primvars:MobilityType", Sdf.ValueTypeNames.IntArray
    ).Set([1])

    outdoor_triangles, indoor_triangles, vertices, err = (
        read_mobility_triangles_and_vertices(stage)
    )
    assert err == 0
    assert len(outdoor_triangles) == 0
    assert len(indoor_triangles) == 1
    assert len(vertices) == 3
    assert indoor_triangles[0] == Int3(0, 1, 2)
    assert vertices[0] == Float3(0, 0, 0)
    assert vertices[1] == Float3(1, 0, 0)
    assert vertices[2] == Float3(0, 1, 0)


def test_read_mobility_with_transform() -> None:
    """Test reading a triangle mesh with a translation transform."""
    stage, mobility = create_test_mobility_domain_stage()
    # add a translation transform
    xformable = UsdGeom.Xformable(mobility)
    translate_op = xformable.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(1.0, 2.0, 3.0))
    points = Vt.Vec3fArray(3)
    points[0] = Gf.Vec3f(0, 0, 0)
    points[1] = Gf.Vec3f(1, 0, 0)
    points[2] = Gf.Vec3f(0, 1, 0)
    mobility.CreatePointsAttr(points)
    mobility.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2]))
    mobility.CreateFaceVertexCountsAttr(Vt.IntArray([3]))
    outdoor_triangles, indoor_triangles, vertices, err = (
        read_mobility_triangles_and_vertices(stage)
    )
    assert err == 0
    assert len(outdoor_triangles) == 1
    assert len(indoor_triangles) == 0
    assert len(vertices) == 3
    assert vertices[0] == Float3(1, 2, 3)  # original (0,0,0) + translation
    assert vertices[1] == Float3(2, 2, 3)  # original (1,0,0) + translation
    assert vertices[2] == Float3(1, 3, 3)  # original (0,1,0) + translation


def test_read_mobility_mixed_triangles() -> None:
    """Test reading a mesh with both indoor and outdoor triangles."""
    stage, mobility = create_test_mobility_domain_stage()
    points = Vt.Vec3fArray(6)
    points[0] = Gf.Vec3f(0, 0, 0)
    points[1] = Gf.Vec3f(1, 0, 0)
    points[2] = Gf.Vec3f(0, 1, 0)
    points[3] = Gf.Vec3f(2, 0, 0)
    points[4] = Gf.Vec3f(3, 0, 0)
    points[5] = Gf.Vec3f(2, 1, 0)
    indices = Vt.IntArray([0, 1, 2, 3, 4, 5])
    counts = Vt.IntArray([3, 3])
    mobility.CreatePointsAttr(points)
    mobility.CreateFaceVertexIndicesAttr(indices)
    mobility.CreateFaceVertexCountsAttr(counts)
    mobility.GetPrim().CreateAttribute(
        "primvars:MobilityType", Sdf.ValueTypeNames.IntArray
    ).Set([1, 0])

    outdoor_triangles, indoor_triangles, vertices, err = (
        read_mobility_triangles_and_vertices(stage)
    )
    assert err == 0
    assert len(outdoor_triangles) == 1
    assert len(indoor_triangles) == 1
    assert len(vertices) == 6
    assert indoor_triangles[0] == Int3(0, 1, 2)
    assert outdoor_triangles[0] == Int3(3, 4, 5)


def test_read_mobility_missing_prim() -> None:
    """Test error handling when mobility domain prim is missing."""
    stage = Usd.Stage.CreateInMemory()
    outdoor_triangles, indoor_triangles, vertices, err = (
        read_mobility_triangles_and_vertices(stage)
    )
    assert err == -1
    assert len(outdoor_triangles) == 0
    assert len(indoor_triangles) == 0
    assert len(vertices) == 0


def test_read_mobility_missing_attributes() -> None:
    """Test error handling when required attributes are missing."""
    stage, _ = create_test_mobility_domain_stage()
    # create prim but don't add required attributes
    UsdGeom.Mesh.Define(stage, "/World/mobility_domain")
    outdoor_triangles, indoor_triangles, vertices, err = (
        read_mobility_triangles_and_vertices(stage)
    )
    assert err < 0
    assert len(outdoor_triangles) == 0
    assert len(indoor_triangles) == 0
    assert len(vertices) == 0


def test_read_mobility_non_triangle_faces() -> None:
    """Test error handling when mesh contains non-triangle faces."""
    stage, mobility = create_test_mobility_domain_stage()
    points = Vt.Vec3fArray(4)
    points[0] = Gf.Vec3f(0, 0, 0)
    points[1] = Gf.Vec3f(1, 0, 0)
    points[2] = Gf.Vec3f(1, 1, 0)
    points[3] = Gf.Vec3f(0, 1, 0)
    # create a quad (4 vertices), with non-triangle face
    mobility.CreatePointsAttr(points)
    mobility.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    mobility.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    outdoor_triangles, indoor_triangles, vertices, err = (
        read_mobility_triangles_and_vertices(stage)
    )
    assert err < 0
    assert len(outdoor_triangles) == 0
    assert len(indoor_triangles) == 0
    assert len(vertices) == 0


@dataclass
class GetCoordinateTransformerTestCase:
    """Test case for _get_coordinate_transformer function."""

    name: str
    has_ground_plane: bool
    is_georeferenced: bool
    expect_return: Tuple[Optional[CoordinateTransformer], int]


TEST_CASES_GET_COORDINATE_TRANSFORMER = [
    GetCoordinateTransformerTestCase(
        name="normal_case",
        has_ground_plane=True,
        is_georeferenced=True,
        expect_return=(
            CoordinateTransformer(
                crs="EPSG:4326", center_lat=0, center_lon=0, meters_per_unit=0.01
            ),
            0,
        ),
    ),
    GetCoordinateTransformerTestCase(
        name="no_ground_plane",
        has_ground_plane=False,
        is_georeferenced=False,
        expect_return=(None, -1),
    ),
    GetCoordinateTransformerTestCase(
        name="no_georeferenced",
        has_ground_plane=True,
        is_georeferenced=False,
        expect_return=(None, 0),
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_GET_COORDINATE_TRANSFORMER,
    ids=[f"{tc.name}" for tc in TEST_CASES_GET_COORDINATE_TRANSFORMER],
)
def test_get_coordinate_transformer(
    test_case: GetCoordinateTransformerTestCase,
) -> None:
    """Test _get_coordinate_transformer function."""
    stage = Usd.Stage.CreateInMemory()
    if test_case.has_ground_plane:
        ground_plane_prim = stage.DefinePrim("/World/ground_plane", "Scope")

        if test_case.is_georeferenced:
            ground_plane_prim.CreateAttribute(
                "asim:crs", Sdf.ValueTypeNames.String
            ).Set("EPSG:4326")
            ground_plane_prim.CreateAttribute(
                "asim:center_lat", Sdf.ValueTypeNames.Float
            ).Set(0)
            ground_plane_prim.CreateAttribute(
                "asim:center_lon", Sdf.ValueTypeNames.Float
            ).Set(0)

    coordinate_transformer, return_code = get_coordinate_transformer(stage)
    assert (
        coordinate_transformer is not None
        if test_case.is_georeferenced
        else coordinate_transformer is None
    )
    assert return_code == test_case.expect_return[1]


def _bits(value: float) -> bytes:
    return struct.pack("<d", float(value))


def test_vectorised_projection_matches_the_scalar_intersection() -> None:
    """The batched ray-triangle test reproduces the scalar one bit for bit.

    Random triangles at scales from 1e-3 to 1e3, most of them straddling the
    downward ray, some degenerate: hit or miss, distance and float32 hit z
    must agree with ``_ray_triangle_intersection`` for every triangle, and
    the batched minimum must be the minimum of the scalar distances.
    """
    rng = np.random.default_rng(7)
    n = 4000
    scale = (10.0 ** rng.uniform(-3, 3, size=(n, 1))).astype(np.float32)
    v0 = (rng.standard_normal((n, 3)) * scale).astype(np.float32)
    v1 = (v0 + rng.standard_normal((n, 3)) * scale).astype(np.float32)
    v2 = (v0 + rng.standard_normal((n, 3)) * scale).astype(np.float32)
    v2[:50] = v0[:50]  # degenerate triangles
    centre = (v0 + v1 + v2) / 3.0
    origin = np.zeros((n, 3), dtype=np.float32)
    origin[:, 2] = 1000.0
    straddle = rng.random(n) < 0.7
    origin[straddle, :2] = centre[straddle, :2]
    direction = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    hits = 0
    scalar_distances = []
    for i in range(n):
        ray_origin = Gf.Vec3f(*(float(c) for c in origin[i]))
        intersects, distance, point = _ray_triangle_intersection(
            ray_origin,
            Gf.Vec3f(0, 0, -1),
            Gf.Vec3f(*(float(c) for c in v0[i])),
            Gf.Vec3f(*(float(c) for c in v1[i])),
            Gf.Vec3f(*(float(c) for c in v2[i])),
        )
        batched = _ray_triangles_min_distance(
            origin[i], direction, v0[i : i + 1], v1[i : i + 1], v2[i : i + 1]
        )
        assert intersects == (batched is not None)
        if intersects:
            hits += 1
            assert point is not None and batched is not None
            assert _bits(distance) == _bits(batched)
            assert _bits(point[2]) == _bits(_hit_z(origin[i], batched))
            if i < 500:
                scalar_distances.append(distance)
    assert hits > n // 4
    common_origin = origin[0]
    expected = [
        d
        for i in range(500)
        if (
            d := _ray_triangle_intersection(
                Gf.Vec3f(*(float(c) for c in common_origin)),
                Gf.Vec3f(0, 0, -1),
                Gf.Vec3f(*(float(c) for c in v0[i])),
                Gf.Vec3f(*(float(c) for c in v1[i])),
                Gf.Vec3f(*(float(c) for c in v2[i])),
            )[1]
        )
        > 0.0
    ]
    batched_min = _ray_triangles_min_distance(
        common_origin, direction, v0[:500], v1[:500], v2[:500]
    )
    assert (batched_min is None) == (not expected)
    if batched_min is not None:
        assert _bits(min(expected)) == _bits(batched_min)


# pylint: disable-next=too-many-arguments, too-many-positional-arguments
def _define_quad(
    stage: Usd.Stage,
    path: str,
    z: float,
    size: float,
    rf: bool = False,
    rf_value: bool = True,
    visible: Optional[bool] = None,
) -> None:
    """Define a quad; ``rf`` authors AerialRFMesh, ``visible`` aerialVisibility."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(
        [
            Gf.Vec3f(-size, -size, z),
            Gf.Vec3f(size, -size, z),
            Gf.Vec3f(size, size, z),
            Gf.Vec3f(-size, size, z),
        ]
    )
    mesh.GetFaceVertexCountsAttr().Set([4])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    if rf:
        mesh.GetPrim().CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(
            rf_value
        )
    if visible is not None:
        mesh.GetPrim().CreateAttribute("aerialVisibility", Sdf.ValueTypeNames.Bool).Set(
            visible
        )


def test_get_z_from_x_y_cached_matches_uncached_on_tiles() -> None:
    """One cache over many points gives the same z, flag and error as none.

    Two tiles, a roof on the first, an interior mesh that must never be hit,
    points on the roof, on the ground, on the second tile and outside.
    """
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.DefinePrim("/World")
    _define_quad(stage, "/World/tile_a/ground_plane", 1.5, 100.0)
    _define_quad(stage, "/World/tile_a/buildings/exterior/b1", 21.25, 10.0, rf=True)
    _define_quad(stage, "/World/tile_a/buildings/interior/f1", 60.0, 10.0, rf=True)
    _define_quad(stage, "/World/tile_a/buildings/exterior/b2", 30.0, 10.0)
    _define_quad(stage, "/World/tile_b/ground_plane", 2.5, 100.0)
    stage.GetPrimAtPath("/World/tile_b/ground_plane").GetAttribute("points").Set(
        [
            Gf.Vec3f(100.0, -100.0, 2.5),
            Gf.Vec3f(300.0, -100.0, 2.5),
            Gf.Vec3f(300.0, 100.0, 2.5),
            Gf.Vec3f(100.0, 100.0, 2.5),
        ]
    )
    stage.DefinePrim("/World/tile_b/buildings")
    cache = DownwardProjectionCache()
    points = [(0.0, 0.0), (5.0, -5.0), (50.0, 50.0), (200.0, 0.0), (500.0, 500.0)]
    for x, y in points:
        cached = get_z_from_x_y(stage, x, y, cache=cache)
        plain = get_z_from_x_y(stage, x, y)
        assert (cached.z, cached.found_building, cached.error_code) == (
            plain.z,
            plain.found_building,
            plain.error_code,
        )
    roof = get_z_from_x_y(stage, 0.0, 0.0, cache=cache)
    assert roof.found_building and roof.z == 21.25
    ground = get_z_from_x_y(stage, 50.0, 50.0, cache=cache)
    assert not ground.found_building and ground.z == 1.5
    other = get_z_from_x_y(stage, 200.0, 0.0, cache=cache)
    assert not other.found_building and other.z == 2.5
    assert get_z_from_x_y(stage, 500.0, 500.0, cache=cache).error_code == -1
    terrain_only = get_z_from_x_y(stage, 0.0, 0.0, include_buildings=False)
    assert not terrain_only.found_building and terrain_only.z == 1.5


def _define_offset_quad(
    stage: Usd.Stage,
    path: str,
    z: float,
    x0: float,
    x1: float,
    translate_x: float,
    rf: bool = False,
) -> None:
    """Define a quad spanning x0..x1 in x, -10..10 in y, moved by translate_x."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(
        [
            Gf.Vec3f(x0, -10.0, z),
            Gf.Vec3f(x1, -10.0, z),
            Gf.Vec3f(x1, 10.0, z),
            Gf.Vec3f(x0, 10.0, z),
        ]
    )
    mesh.GetFaceVertexCountsAttr().Set([4])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    UsdGeom.Xformable(mesh).AddTranslateOp().Set(Gf.Vec3d(translate_x, 0.0, 0.0))
    if rf:
        mesh.GetPrim().CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(
            True
        )


def test_get_z_from_x_y_tests_the_footprint_in_double_precision() -> None:
    """A point outside a moved prim's bound stays outside, edge included.

    The bound of a prim under a transform is a double and need not be a
    float32 value; the point is a float32 one.  0.7 as a float32 is
    0.699 999 988, just left of a bound at 0.7, so the point is outside and
    the terrain answers.  Deciding that test in float32 would round the
    point onto the edge and report the roof.
    """
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.DefinePrim("/World")
    _define_quad(stage, "/World/tile_a/ground_plane", 1.5, 100.0)
    _define_offset_quad(
        stage, "/World/tile_a/buildings/exterior/b1", 21.25, 0.0, 10.0, 0.7, rf=True
    )
    bound_x = 0.7
    assert float(np.float32(bound_x)) < bound_x
    cache = DownwardProjectionCache()
    for y in (0.0, 0.5, -3.25, 7.0):
        outside = get_z_from_x_y(stage, bound_x, y, cache=cache)
        assert not outside.found_building
        assert outside.z == 1.5
        assert outside.error_code == 0
        assert (outside.z, outside.found_building) == (
            get_z_from_x_y(stage, bound_x, y).z,
            get_z_from_x_y(stage, bound_x, y).found_building,
        )
    inside = get_z_from_x_y(stage, 5.0, 0.0, cache=cache)
    assert inside.found_building and inside.z == 21.25


def test_placement_skips_buildings_the_solver_does_not_read() -> None:
    """A roof answers only while the solver has that mesh.

    Three roofs over three points, all at the same height: one enabled for
    RF, one with the RF attribute set to false, one enabled but marked
    invisible.  Only the first is a building for placement; over the other
    two the terrain answers, because the solver traces no geometry there and
    a node put on such a roof would hover above the street.
    """
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.DefinePrim("/World")
    _define_quad(stage, "/World/tile_a/ground_plane", 1.5, 400.0)
    _define_offset_quad(
        stage, "/World/tile_a/buildings/exterior/on", 21.25, -10.0, 10.0, 0.0, rf=True
    )
    _define_offset_quad(
        stage, "/World/tile_a/buildings/exterior/off", 21.25, -10.0, 10.0, 100.0
    )
    stage.GetPrimAtPath("/World/tile_a/buildings/exterior/off").CreateAttribute(
        "AerialRFMesh", Sdf.ValueTypeNames.Bool
    ).Set(False)
    _define_offset_quad(
        stage,
        "/World/tile_a/buildings/exterior/hidden",
        21.25,
        -10.0,
        10.0,
        200.0,
        rf=True,
    )
    stage.GetPrimAtPath("/World/tile_a/buildings/exterior/hidden").CreateAttribute(
        "aerialVisibility", Sdf.ValueTypeNames.Bool
    ).Set(False)
    cache = DownwardProjectionCache()
    on = get_z_from_x_y(stage, 0.0, 0.0, cache=cache)
    assert on.found_building and on.z == 21.25 and on.error_code == 0
    for x in (100.0, 200.0):
        off = get_z_from_x_y(stage, x, 0.0, cache=cache)
        assert not off.found_building
        assert off.z == 1.5
        assert off.error_code == 0
        plain = get_z_from_x_y(stage, x, 0.0)
        assert (plain.z, plain.found_building) == (off.z, off.found_building)
    assert [
        p.GetName()
        for p in cache.rf_buildings(stage.GetPrimAtPath("/World/tile_a/buildings"))
    ] == ["on"]


def test_a_visible_building_without_the_attribute_is_still_skipped() -> None:
    """The visibility attribute alone does not make a prim an RF mesh."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.DefinePrim("/World")
    _define_quad(stage, "/World/tile_a/ground_plane", 1.5, 100.0)
    _define_quad(stage, "/World/tile_a/buildings/exterior/b1", 30.0, 10.0, visible=True)
    result = get_z_from_x_y(stage, 0.0, 0.0, cache=DownwardProjectionCache())
    assert not result.found_building and result.z == 1.5

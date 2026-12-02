# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test utility functions for AODT fetcher."""

from dataclasses import dataclass
import os
import tempfile
from typing import Tuple, Optional
import pytest

from pxr import Gf, Sdf, Usd, UsdGeom

from mobility_model.utils import CoordinateTransformer
from aodt.fetcher.utils import Float3, read_file_content
from aodt.fetcher.world_prim import BoundingBoxWindow, WorldPrim


# ============================================================================
# Float3 Tests
# ============================================================================


@dataclass
class Float3TestCase:
    """Test case for Float3 class."""

    name: str
    x: float
    y: float
    z: float
    expected_tuple: Tuple[float, float, float]


TEST_CASES_FLOAT3 = [
    Float3TestCase(
        name="origin",
        x=0.0,
        y=0.0,
        z=0.0,
        expected_tuple=(0.0, 0.0, 0.0),
    ),
    Float3TestCase(
        name="positive_values",
        x=1.5,
        y=2.5,
        z=3.5,
        expected_tuple=(1.5, 2.5, 3.5),
    ),
    Float3TestCase(
        name="negative_values",
        x=-1.0,
        y=-2.0,
        z=-3.0,
        expected_tuple=(-1.0, -2.0, -3.0),
    ),
    Float3TestCase(
        name="mixed_values",
        x=100.0,
        y=-50.5,
        z=0.001,
        expected_tuple=(100.0, -50.5, 0.001),
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_FLOAT3,
    ids=[tc.name for tc in TEST_CASES_FLOAT3],
)
def test_float3_creation_and_to_tuple(test_case: Float3TestCase) -> None:
    """Test Float3 creation and to_tuple conversion."""
    f3 = Float3(x=test_case.x, y=test_case.y, z=test_case.z)

    assert f3.x == test_case.x
    assert f3.y == test_case.y
    assert f3.z == test_case.z
    assert f3.to_tuple() == test_case.expected_tuple


def test_float3_default_values() -> None:
    """Test Float3 default values are all zeros."""
    f3 = Float3()
    assert f3.x == 0.0
    assert f3.y == 0.0
    assert f3.z == 0.0
    assert f3.to_tuple() == (0.0, 0.0, 0.0)


def test_float3_validate_assignment() -> None:
    """Test Float3 validates assignment."""
    f3 = Float3(x=1.0, y=2.0, z=3.0)
    f3.x = 10.0
    assert f3.x == 10.0
    assert f3.to_tuple() == (10.0, 2.0, 3.0)


# ============================================================================
# read_file_content Tests
# ============================================================================


def test_read_file_content_local_file() -> None:
    """Test reading a local file."""
    test_content = "line1\nline2\nline3"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(test_content)
        temp_path = f.name
    try:
        result = read_file_content(temp_path)
        assert result == ["line1", "line2", "line3"]
    finally:
        os.unlink(temp_path)


def test_read_file_content_local_empty_file() -> None:
    """Test reading an empty local file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("")
        temp_path = f.name
    try:
        result = read_file_content(temp_path)
        assert result == []
    finally:
        os.unlink(temp_path)


def test_read_file_content_local_single_line() -> None:
    """Test reading a local file with single line (no newline)."""
    test_content = "single line content"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(test_content)
        temp_path = f.name
    try:
        result = read_file_content(temp_path)
        assert result == ["single line content"]
    finally:
        os.unlink(temp_path)


# ============================================================================
# Shared in-memory projection world
# ============================================================================


def define_horizontal_mesh(
    stage: Usd.Stage,
    prim_path: str,
    z_value: float,
    size: float = 100.0,
) -> Usd.Prim:
    """Define a square horizontal mesh centered on the origin."""
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.GetPointsAttr().Set(
        [
            Gf.Vec3f(-size, -size, z_value),
            Gf.Vec3f(size, -size, z_value),
            Gf.Vec3f(size, size, z_value),
            Gf.Vec3f(-size, size, z_value),
        ]
    )
    mesh.GetFaceVertexCountsAttr().Set([4])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    return mesh.GetPrim()


def make_projection_world(
    stage: Optional[Usd.Stage] = None, meters_per_unit: float = 0.01
) -> WorldPrim:
    """Create a georeferenced in-memory world with terrain and a building roof.

    Terrain plane sits at z=5.0; an `AerialRFMesh`-tagged building roof sits
    at z=20.0. Both are centered at the origin and span ±100 in xy.
    """
    if stage is None:
        stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    world_prim = stage.DefinePrim("/World")
    world_prim.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set("EPSG:4326")
    world_prim.CreateAttribute("asim:center_lat", Sdf.ValueTypeNames.Double).Set(0.0)
    world_prim.CreateAttribute("asim:center_lon", Sdf.ValueTypeNames.Double).Set(0.0)

    define_horizontal_mesh(stage, "/World/ground_plane", z_value=5.0)
    stage.DefinePrim("/World/buildings")
    building = define_horizontal_mesh(stage, "/World/buildings/bldg_1", z_value=20.0)
    building.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(True)

    return WorldPrim(
        coordinate_transformer=CoordinateTransformer(
            crs="EPSG:4326",
            center_lat=0.0,
            center_lon=0.0,
            meters_per_unit=meters_per_unit,
        ),
        stage=stage,
        meters_per_unit=meters_per_unit,
        bbox_window=BoundingBoxWindow(tiles=set()),
    )

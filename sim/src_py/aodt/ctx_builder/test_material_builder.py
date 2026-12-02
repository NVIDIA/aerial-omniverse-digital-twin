# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test material builder functionality."""

from dataclasses import dataclass
from typing import Dict, List
import pytest

from aodt.fetcher.material_prim import BldgMaterial, VegetationMaterial
from aodt.ctx_builder.material_builder import (
    build_material_map,
    build_vegetation_material_map,
)
from aodt.utils.return_wrapper import Success, Failure


# ============================================================================
# build_material_map Tests
# ============================================================================


def _create_material_prim(  # pylint: disable=too-many-arguments, too-many-positional-arguments
    mat_id: int = 0,
    a: float = 1.0,
    b: float = 2.0,
    c: float = 3.0,
    d: float = 4.0,
    roughness_rms: float = 0.01,
    k_xpol: float = 0.05,
    scattering_coeff: float = 0.0,
    exponent_alpha_r: int = 10,
    exponent_alpha_i: int = 10,
    lambda_r: float = 1.0,
    thickness: float = 0.25,
) -> BldgMaterial:
    """Create a MaterialPrim with the given parameters."""
    return BldgMaterial(
        id=mat_id,
        a=a,
        b=b,
        c=c,
        d=d,
        roughness_rms=roughness_rms,
        k_xpol=k_xpol,
        scattering_coeff=scattering_coeff,
        exponent_alpha_r=exponent_alpha_r,
        exponent_alpha_i=exponent_alpha_i,
        lambda_r=lambda_r,
        thickness=thickness,
    )


@dataclass
class BuildMaterialMapTestCase:
    """Test case for build_material_map function."""

    name: str
    materials: Dict[str, BldgMaterial]
    expected_success: bool
    expected_material_names: List[str]


TEST_CASES_BUILD_MATERIAL_MAP = [
    BuildMaterialMapTestCase(
        name="single_valid_material",
        materials={
            "Concrete": _create_material_prim(mat_id=1, a=5.31),
        },
        expected_success=True,
        expected_material_names=["Concrete"],
    ),
    BuildMaterialMapTestCase(
        name="multiple_valid_materials",
        materials={
            "Concrete": _create_material_prim(mat_id=1, a=5.31),
            "Glass": _create_material_prim(mat_id=2, a=6.27),
            "Metal": _create_material_prim(mat_id=3, a=5.8),
        },
        expected_success=True,
        expected_material_names=["Concrete", "Glass", "Metal"],
    ),
    BuildMaterialMapTestCase(
        name="empty_materials",
        materials={},
        expected_success=True,
        expected_material_names=[],
    ),
    BuildMaterialMapTestCase(
        name="duplicate_ids",
        materials={
            "Concrete": _create_material_prim(mat_id=1),
            "Glass": _create_material_prim(mat_id=1),  # Same ID as Concrete
        },
        expected_success=False,
        expected_material_names=[],
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_BUILD_MATERIAL_MAP,
    ids=[tc.name for tc in TEST_CASES_BUILD_MATERIAL_MAP],
)
def test_build_material_map(test_case: BuildMaterialMapTestCase) -> None:
    """Test build_material_map function."""
    result = build_material_map(test_case.materials)

    if test_case.expected_success:
        assert isinstance(result, Success)
        material_map = result.value
        assert len(material_map) == len(test_case.expected_material_names)
        for name in test_case.expected_material_names:
            assert name in material_map
            mat_id, em_material = material_map[name]
            source_prim = test_case.materials[name]
            assert mat_id == source_prim.id
            assert em_material.a == pytest.approx(source_prim.a)
            assert em_material.b == pytest.approx(source_prim.b)
    else:
        assert isinstance(result, Failure)


def test_build_material_map_conversion_values() -> None:
    """Test that build_material_map correctly converts MaterialPrim to EMMaterial."""
    material_prim = _create_material_prim(
        mat_id=5,
        a=5.31,
        b=0.12,
        c=0.0,
        d=0.01,
        roughness_rms=0.005,
        k_xpol=0.1,
        scattering_coeff=0.4,
        exponent_alpha_r=8,
        exponent_alpha_i=12,
        lambda_r=0.8,
        thickness=0.15,
    )

    result = build_material_map({"TestMaterial": material_prim})

    assert isinstance(result, Success)
    mat_id, em_material = result.value["TestMaterial"]

    assert mat_id == 5
    assert em_material.a == pytest.approx(5.31)
    assert em_material.b == pytest.approx(0.12)
    assert em_material.c == pytest.approx(0.0)
    assert em_material.d == pytest.approx(0.01)
    assert em_material.roughness_rms == pytest.approx(0.005)
    assert em_material.k_xpol == pytest.approx(0.1)
    assert em_material.scattering_coeff == pytest.approx(0.4)
    assert em_material.exponent_alpha_R == 8
    assert em_material.exponent_alpha_I == 12
    assert em_material.lambda_R == pytest.approx(0.8)
    assert em_material.thickness_m == pytest.approx(0.15)


# ============================================================================
# build_vegetation_material_map Tests
# ============================================================================


def _create_vegetation_material_prim(
    mat_id: int = 0,
    a: float = 1.0,
    b: float = 2.0,
    c: float = 3.0,
    e: float = 4.0,
    g: float = 5.0,
    scattering_power_factor: float = 0.5,
    k_xpol: float = 0.1,
) -> VegetationMaterial:
    """Create a VegetationMaterial for vegetation with the given parameters."""
    return VegetationMaterial(
        id=mat_id,
        a=a,
        b=b,
        c=c,
        e=e,
        g=g,
        scattering_power_factor=scattering_power_factor,
        k_xpol=k_xpol,
    )


@dataclass
class BuildVegetationMaterialMapTestCase:
    """Test case for build_vegetation_material_map function."""

    name: str
    materials: Dict[str, VegetationMaterial]
    expected_success: bool
    expected_material_names: List[str]


TEST_CASES_BUILD_VEGETATION_MATERIAL_MAP = [
    BuildVegetationMaterialMapTestCase(
        name="single_valid_vegetation_material",
        materials={
            "Tree": _create_vegetation_material_prim(mat_id=1),
        },
        expected_success=True,
        expected_material_names=["Tree"],
    ),
    BuildVegetationMaterialMapTestCase(
        name="multiple_valid_vegetation_materials",
        materials={
            "Tree": _create_vegetation_material_prim(mat_id=1),
            "Bush": _create_vegetation_material_prim(mat_id=2),
        },
        expected_success=True,
        expected_material_names=["Tree", "Bush"],
    ),
    BuildVegetationMaterialMapTestCase(
        name="empty_materials",
        materials={},
        expected_success=True,
        expected_material_names=[],
    ),
    BuildVegetationMaterialMapTestCase(
        name="duplicate_ids",
        materials={
            "Tree": _create_vegetation_material_prim(mat_id=1),
            "Bush": _create_vegetation_material_prim(mat_id=1),  # Same ID
        },
        expected_success=False,
        expected_material_names=[],
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_BUILD_VEGETATION_MATERIAL_MAP,
    ids=[tc.name for tc in TEST_CASES_BUILD_VEGETATION_MATERIAL_MAP],
)
def test_build_vegetation_material_map(
    test_case: BuildVegetationMaterialMapTestCase,
) -> None:
    """Test build_vegetation_material_map function."""
    result = build_vegetation_material_map(test_case.materials)

    if test_case.expected_success:
        assert isinstance(result, Success)
        material_map = result.value
        assert len(material_map) == len(test_case.expected_material_names)
        for name in test_case.expected_material_names:
            assert name in material_map
    else:
        assert isinstance(result, Failure)


def test_build_vegetation_material_map_conversion_values() -> None:
    """Test that build_vegetation_material_map correctly converts values."""
    veg_material = VegetationMaterial(
        id=3,
        a=0.2,
        b=0.3,
        c=0.4,
        e=0.5,
        g=0.6,
        scattering_power_factor=0.7,
        k_xpol=0.15,
    )
    material_prim = _create_vegetation_material_prim(
        mat_id=veg_material.id,
        a=veg_material.A,
        b=veg_material.B,
        c=veg_material.C,
        e=veg_material.E,
        g=veg_material.G,
        scattering_power_factor=veg_material.scattering_power_factor,
        k_xpol=veg_material.k_xpol,
    )

    result = build_vegetation_material_map({"TreeMaterial": material_prim})

    assert isinstance(result, Success)
    mat_id, em_veg_material = result.value["TreeMaterial"]

    assert mat_id == 3
    assert em_veg_material.A == pytest.approx(veg_material.A)
    assert em_veg_material.B == pytest.approx(veg_material.B)
    assert em_veg_material.C == pytest.approx(veg_material.C)
    assert em_veg_material.E == pytest.approx(veg_material.E)
    assert em_veg_material.G == pytest.approx(veg_material.G)
    assert em_veg_material.scattering_power_factor == pytest.approx(
        veg_material.scattering_power_factor
    )
    assert em_veg_material.k_xpol == pytest.approx(veg_material.k_xpol)

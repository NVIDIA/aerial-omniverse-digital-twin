# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test material stage read functionality."""

# pylint: disable=too-many-lines

import logging
from typing import Dict, Tuple, List, TypeAlias, TypedDict
from unittest.mock import patch, MagicMock
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
import pytest
from pxr import Usd, Sdf, UsdGeom, Gf, Vt
from aodt.emsolver import (  # type: ignore[attr-defined]
    EMMaterial,
    GeometryInfo,
    MaterialMap,
    MeshVec,
    VegetationMaterialITURMap,
    EMVegetationMaterial_ITUR,
)
from aodt.database import Material  # type: ignore[attr-defined]
from aodt.stage.material_reader import (
    build_material_dictionary,
    read_materials,
    read_building_and_terrain_meshes,
    read_geometry_info,
    build_vegetation_material_dictionary,
    read_vegetation_meshes,
    BldgTerrainMeshResult,
    BuildMeshVecResults,
    VegMaterialParams,
    _assign_material_ids,
    build_meshes_from_prims,
    build_vegetation_info,
    interior_default_material_id,
)


def create_test_material_stage() -> Usd.Stage:
    """Fixture to create and clean up a USD stage."""
    stage = Usd.Stage.CreateInMemory()
    _ = UsdGeom.Scope.Define(stage, "/Materials")
    _ = UsdGeom.Scope.Define(stage, "/Materials/standard")
    return stage


MaterialDict: TypeAlias = Dict[str, Tuple[int | float, Sdf.ValueTypeName]]
VegMaterialAttr: TypeAlias = Tuple[int | float, object]
VegMaterialAttrMap: TypeAlias = Dict[str, VegMaterialAttr]


def _veg_attr(value: int | float, token: object) -> VegMaterialAttr:
    """Create a vegetation material attribute tuple with precise typing."""
    return value, token


class VegMaterialSpec(TypedDict):
    """Specification for a vegetation material prim to add to the stage."""

    name: str
    attrs: VegMaterialAttrMap


def add_material(stage: Usd.Stage, name: str, attrs: MaterialDict) -> None:
    """Add a material with given attributes to the stage."""
    material_path = f"/Materials/standard/{name}"
    material = stage.DefinePrim(material_path)

    for attr_name, (value, type_name) in attrs.items():
        attr = material.CreateAttribute(attr_name, type_name)
        attr.Set(value)


def test_legacy_material() -> None:
    """Test handling of legacy materials without ID attribute."""
    stage = create_test_material_stage()

    material_attrs = {
        "a": (1.0, Sdf.ValueTypeNames.Double),
        "b": (2.0, Sdf.ValueTypeNames.Double),
        "c": (3.0, Sdf.ValueTypeNames.Double),
        "d": (4.0, Sdf.ValueTypeNames.Double),
        "roughness_rms": (0.5, Sdf.ValueTypeNames.Double),
        "k_xpol": (0.3, Sdf.ValueTypeNames.Double),
        "scattering_coeff": (0.7, Sdf.ValueTypeNames.Double),
        "exponent_alpha_r": (2, Sdf.ValueTypeNames.Int),
        "exponent_alpha_i": (3, Sdf.ValueTypeNames.Int),
        "lambda_r": (0.8, Sdf.ValueTypeNames.Double),
        "thickness": (0.01, Sdf.ValueTypeNames.Double),
        # no id attribute
    }
    add_material(stage, "LegacyMaterial", material_attrs)

    material_dict, error_code = build_material_dictionary(stage)

    assert error_code == 0
    assert len(material_dict) == 1
    assert "LegacyMaterial" in material_dict
    material_id, _ = material_dict["LegacyMaterial"]
    assert material_id == 0  # should use incremental ID


def test_missing_required_attribute() -> None:
    """Test handling of missing required attributes."""
    stage = create_test_material_stage()

    material_attrs = {
        # missing 'a'
        "b": (2.0, Sdf.ValueTypeNames.Double),
        "c": (3.0, Sdf.ValueTypeNames.Double),
        "d": (4.0, Sdf.ValueTypeNames.Double),
        "roughness_rms": (0.5, Sdf.ValueTypeNames.Double),
        "k_xpol": (0.3, Sdf.ValueTypeNames.Double),
        "scattering_coeff": (0.7, Sdf.ValueTypeNames.Double),
        "exponent_alpha_r": (2, Sdf.ValueTypeNames.Int),
        "exponent_alpha_i": (3, Sdf.ValueTypeNames.Int),
        "lambda_r": (0.8, Sdf.ValueTypeNames.Double),
        "thickness": (0.01, Sdf.ValueTypeNames.Double),
    }
    add_material(stage, "InvalidMaterial", material_attrs)

    material_dict, error_code = build_material_dictionary(stage)

    assert error_code == -1
    assert len(material_dict) == 0


def test_multiple_materials() -> None:
    """Test handling of multiple materials."""
    stage = create_test_material_stage()

    # first material
    material1_attrs = {
        "a": (1.0, Sdf.ValueTypeNames.Double),
        "b": (2.0, Sdf.ValueTypeNames.Double),
        "c": (3.0, Sdf.ValueTypeNames.Double),
        "d": (4.0, Sdf.ValueTypeNames.Double),
        "roughness_rms": (0.5, Sdf.ValueTypeNames.Double),
        "k_xpol": (0.3, Sdf.ValueTypeNames.Double),
        "scattering_coeff": (0.7, Sdf.ValueTypeNames.Double),
        "exponent_alpha_r": (-2, Sdf.ValueTypeNames.Int),
        "exponent_alpha_i": (-3, Sdf.ValueTypeNames.Int),
        "lambda_r": (0.8, Sdf.ValueTypeNames.Double),
        "thickness": (0.01, Sdf.ValueTypeNames.Double),
    }
    add_material(stage, "Material1", material1_attrs)

    # second material
    material2_attrs = {
        "a": (2.0, Sdf.ValueTypeNames.Double),
        "b": (3.0, Sdf.ValueTypeNames.Double),
        "c": (4.0, Sdf.ValueTypeNames.Double),
        "d": (5.0, Sdf.ValueTypeNames.Double),
        "roughness_rms": (0.6, Sdf.ValueTypeNames.Double),
        "k_xpol": (0.4, Sdf.ValueTypeNames.Double),
        "scattering_coeff": (0.8, Sdf.ValueTypeNames.Double),
        "exponent_alpha_r": (3, Sdf.ValueTypeNames.Int),
        "exponent_alpha_i": (4, Sdf.ValueTypeNames.Int),
        "lambda_r": (0.9, Sdf.ValueTypeNames.Double),
        "thickness": (0.02, Sdf.ValueTypeNames.Double),
    }
    add_material(stage, "Material2", material2_attrs)

    material_dict, error_code = build_material_dictionary(stage)

    assert error_code == 0
    assert len(material_dict) == 2
    assert "Material1" in material_dict
    assert "Material2" in material_dict
    assert material_dict["Material1"][0] == 0
    assert material_dict["Material2"][0] == 1

    # check material 1
    material_id, em_material = material_dict["Material1"]
    assert material_id == 0
    assert em_material.a == pytest.approx(1.0)
    assert em_material.b == pytest.approx(2.0)
    assert em_material.c == pytest.approx(3.0)
    assert em_material.d == pytest.approx(4.0)
    assert em_material.roughness_rms == pytest.approx(0.5)
    assert em_material.k_xpol == pytest.approx(0.3)
    assert em_material.scattering_coeff == pytest.approx(0.7)
    assert em_material.exponent_alpha_R == -2
    assert em_material.exponent_alpha_I == -3
    assert em_material.lambda_R == pytest.approx(0.8)
    assert em_material.thickness_m == pytest.approx(0.01)

    # check material 2
    material_id, em_material = material_dict["Material2"]
    assert material_id == 1
    assert em_material.a == pytest.approx(2.0)
    assert em_material.b == pytest.approx(3.0)
    assert em_material.c == pytest.approx(4.0)
    assert em_material.d == pytest.approx(5.0)
    assert em_material.roughness_rms == pytest.approx(0.6)
    assert em_material.k_xpol == pytest.approx(0.4)
    assert em_material.scattering_coeff == pytest.approx(0.8)
    assert em_material.exponent_alpha_R == 3
    assert em_material.exponent_alpha_I == 4
    assert em_material.lambda_R == pytest.approx(0.9)
    assert em_material.thickness_m == pytest.approx(0.02)


def create_materials_test_stage() -> Usd.Stage:
    """Create a temporary USD stage with material data."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Materials/standard")
    material_prim = UsdGeom.Xform.Define(
        stage, "/Materials/standard/TestMaterial"
    ).GetPrim()

    test_values = {
        "a": (Sdf.ValueTypeNames.Float, 1.5),
        "b": (Sdf.ValueTypeNames.Float, 2.3),
        "c": (Sdf.ValueTypeNames.Float, 0.5),
        "d": (Sdf.ValueTypeNames.Float, 0.7),
        "k_xpol": (Sdf.ValueTypeNames.Float, 15.0),
        "roughness_rms": (Sdf.ValueTypeNames.Float, 0.002),
        "scattering_coeff": (Sdf.ValueTypeNames.Float, 0.3),
        "exponent_alpha_r": (Sdf.ValueTypeNames.Int, 2),
        "exponent_alpha_i": (Sdf.ValueTypeNames.Int, 3),
        "lambda_r": (Sdf.ValueTypeNames.Float, 0.8),
        "thickness": (Sdf.ValueTypeNames.Float, 0.01),
    }

    # Set attributes for the test material
    for attr_name, (attr_type, value) in test_values.items():
        material_prim.CreateAttribute(attr_name, attr_type).Set(value)

    # Create a second material with different values
    material2_prim = UsdGeom.Xform.Define(
        stage, "/Materials/standard/TestMaterial2"
    ).GetPrim()
    for attr_name, (attr_type, value) in test_values.items():
        material2_prim.CreateAttribute(attr_name, attr_type).Set(value * 2)

    return stage


def test_read_materials() -> None:
    """Test reading materials data from a USD stage."""
    stage = create_materials_test_stage()
    materials = read_materials(stage)

    assert len(materials) == 2, "Expected two materials"

    material = materials[0]
    assert isinstance(material, Material)
    assert material.label == "TestMaterial"
    assert material.itu_r_p2040_a == pytest.approx(1.5)
    assert material.itu_r_p2040_b == pytest.approx(2.3)
    assert material.itu_r_p2040_c == pytest.approx(0.5)
    assert material.itu_r_p2040_d == pytest.approx(0.7)
    assert material.scattering_xpd == pytest.approx(15.0)
    assert material.rms_roughness == pytest.approx(0.002)
    assert material.scattering_coeff == pytest.approx(0.3)
    assert material.exponent_alpha_r == 2
    assert material.exponent_alpha_i == 3
    assert material.lambda_r == pytest.approx(0.8)
    assert material.thickness_m == pytest.approx(0.01)

    material2 = materials[1]
    assert isinstance(material2, Material)
    assert material2.label == "TestMaterial2"
    assert material2.itu_r_p2040_a == pytest.approx(3.0)
    assert material2.itu_r_p2040_b == pytest.approx(4.6)
    assert material2.itu_r_p2040_c == pytest.approx(1.0)
    assert material2.itu_r_p2040_d == pytest.approx(1.4)
    assert material2.scattering_xpd == pytest.approx(30.0)
    assert material2.rms_roughness == pytest.approx(0.004)
    assert material2.scattering_coeff == pytest.approx(0.6)
    assert material2.exponent_alpha_r == 4
    assert material2.exponent_alpha_i == 6
    assert material2.lambda_r == pytest.approx(1.6)
    assert material2.thickness_m == pytest.approx(0.02)


def create_test_mesh_stage() -> Usd.Stage:
    """Create a temporary USD stage with test building and terrain meshes and materials."""
    stage = Usd.Stage.CreateInMemory()

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    building = stage.DefinePrim("/World/buildings/building")
    building.CreateAttribute("points", Sdf.ValueTypeNames.Vector3fArray).Set(
        [
            Gf.Vec3f(0, 0, 0),
            Gf.Vec3f(1, 0, 0),
            Gf.Vec3f(0, 1, 0),
            Gf.Vec3f(1, 1, 0),
        ]
    )
    building.CreateAttribute("faceVertexIndices", Sdf.ValueTypeNames.IntArray).Set(
        [0, 1, 2, 2, 1, 3, 3, 2, 1]
    )
    building.CreateAttribute("faceVertexCounts", Sdf.ValueTypeNames.IntArray).Set(
        [3, 3, 3]
    )

    building.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(True)
    building.CreateAttribute("primvars:MaterialTag", Sdf.ValueTypeNames.IntArray).Set(
        [1, 1, 1]
    )
    building.CreateAttribute("AerialRFDiffuse", Sdf.ValueTypeNames.Bool).Set(True)
    building.CreateAttribute("AerialRFDiffraction", Sdf.ValueTypeNames.Bool).Set(True)
    building.CreateAttribute("AerialRFTransmission", Sdf.ValueTypeNames.Bool).Set(True)

    terrain = stage.DefinePrim("/World/ground_plane")
    terrain.CreateAttribute("points", Sdf.ValueTypeNames.Vector3fArray).Set(
        [
            Gf.Vec3f(0, 0, -1),
            Gf.Vec3f(1, 0, -1),
            Gf.Vec3f(0, 0, 0),
        ]
    )
    terrain.CreateAttribute("faceVertexIndices", Sdf.ValueTypeNames.IntArray).Set(
        [0, 1, 2]
    )
    terrain.CreateAttribute("faceVertexCounts", Sdf.ValueTypeNames.IntArray).Set([3])

    terrain.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(True)
    terrain.CreateAttribute("primvars:MaterialTag", Sdf.ValueTypeNames.IntArray).Set(
        [2]
    )
    terrain.CreateAttribute("AerialRFDiffuse", Sdf.ValueTypeNames.Bool).Set(False)
    terrain.CreateAttribute("AerialRFDiffraction", Sdf.ValueTypeNames.Bool).Set(False)
    terrain.CreateAttribute("AerialRFTransmission", Sdf.ValueTypeNames.Bool).Set(False)
    terrain.CreateAttribute("ObjectType", Sdf.ValueTypeNames.String).Set("terrain")

    invisible = stage.DefinePrim("/invisible_terrain")
    invisible.CreateAttribute("aerialVisibility", Sdf.ValueTypeNames.Bool).Set(False)

    no_rf_mesh = stage.DefinePrim("/no_rf_mesh")
    no_rf_mesh.CreateAttribute("aerialVisibility", Sdf.ValueTypeNames.Bool).Set(True)
    no_rf_mesh.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(True)

    return stage


@patch("logging.info")
def test_read_geometry_info(mock_logging: MagicMock) -> None:  # type: ignore[misc]
    """Test successful geometry reading with real stage but mocked processing."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Y")
    UsdGeom.SetStageMetersPerUnit(stage, 0.05)
    stage.DefinePrim("/Materials/vegetation", "Scope")
    stage.DefinePrim("/Scenario", "Scope")

    UsdGeom.Xform.Define(stage, "/TestXform")

    mock_material_dict = MaterialMap()
    mock_building_mesh = MeshVec()
    mock_terrain_mesh = MeshVec()
    mock_scatterer_mesh = MeshVec()
    mock_vegetation_mesh = MeshVec()

    mock_bldg_terrain = BldgTerrainMeshResult(
        bldg_meshes=mock_building_mesh,
        bldg_spatial_indices=[],
        terrain_meshes=mock_terrain_mesh,
        terrain_spatial_indices=[],
        is_success=True,
    )
    mock_veg_result = BuildMeshVecResults(
        mesh_vec=mock_vegetation_mesh,
        spatial_indices=[],
        is_success=True,
    )

    with patch(
        "aodt.stage.material_reader.build_material_dictionary"
    ) as mock_build_materials:
        mock_build_materials.return_value = (mock_material_dict, 0)

        with patch(
            "aodt.stage.material_reader.read_building_and_terrain_meshes"
        ) as mock_read_meshes:
            mock_read_meshes.return_value = mock_bldg_terrain

            with patch(
                "aodt.stage.material_reader.read_scatterer_meshes"
            ) as mock_read_scatterer_meshes:
                mock_read_scatterer_meshes.return_value = (mock_scatterer_mesh, 0)

                with patch(
                    "aodt.stage.material_reader.read_vegetation_meshes"
                ) as mock_read_vegetation_meshes:
                    mock_read_vegetation_meshes.return_value = mock_veg_result

                    with patch(
                        "aodt.stage.material_reader."
                        "build_vegetation_material_dictionary"
                    ) as mock_build_veg_materials:
                        mock_build_veg_materials.return_value = (
                            VegetationMaterialITURMap(),
                            0,
                        )
                        result, ret_code = read_geometry_info(stage)

                        assert ret_code == 0
                        assert isinstance(result, GeometryInfo)
                        assert result.meters_per_unit == pytest.approx(0.05)

                        mock_build_materials.assert_called_once_with(stage)
                        mock_read_meshes.assert_called_once_with(
                            stage, mock_material_dict
                        )

                        assert mock_logging.call_count == 2
                        mock_logging.assert_any_call("Stage up-axis: Y")
                        mock_logging.assert_any_call("Meters per unit: 0.05000")


def test_get_stage_meshes() -> None:
    """Test the read_stage_build_and_terrain_meshes function with a simple stage and meshes."""
    material_dict = {
        "material1": (1, EMMaterial()),
        "material2": (2, EMMaterial()),
    }
    material_dict["material1"][1].roughness_rms = 0.2
    material_dict["material2"][1].roughness_rms = 0.0

    stage = create_test_mesh_stage()
    result = read_building_and_terrain_meshes(stage, material_dict)

    assert result.is_success
    assert len(result.bldg_meshes) == 1
    assert len(result.terrain_meshes) == 1

    building_mesh = result.bldg_meshes[0]
    assert len(building_mesh.mesh_vertices) == 9  # 3 triangles * 3 vertices
    assert len(building_mesh.triangle_material_ids) == 3  # 3 triangles
    assert all(
        mid == 1 for mid in building_mesh.triangle_material_ids
    )  # All building triangles use material 1
    assert (
        building_mesh.is_diffusion
    )  # Diffuse, diffraction enabled and transmission disabled for building
    assert building_mesh.is_diffraction
    assert building_mesh.is_transmission
    assert building_mesh.diffuse_dS_sqm == 1.0

    terrain_mesh = result.terrain_meshes[0]
    assert len(terrain_mesh.mesh_vertices) == 3  # 1 triangle * 3 vertices
    assert len(terrain_mesh.triangle_material_ids) == 1  # 1 triangle
    assert terrain_mesh.triangle_material_ids[0] == 2  # Terrain uses material 2
    assert (
        not terrain_mesh.is_diffusion
    )  # Diffuse, diffraction and transmission are disabled for terrain
    assert not terrain_mesh.is_diffraction
    assert not terrain_mesh.is_transmission
    assert terrain_mesh.diffuse_dS_sqm == 1.0


def test_get_stage_meshes_empty_building_terrain() -> None:
    """Test the read_stage_build_and_terrain_meshes function with no building and terrain."""
    material_dict = {
        "material1": (1, EMMaterial()),
        "material2": (2, EMMaterial()),
    }
    material_dict["material1"][1].roughness_rms = 0.2
    material_dict["material2"][1].roughness_rms = 0.0

    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/buildings", "Xform")
    stage.DefinePrim("/World/ground_plane", "Xform")
    result = read_building_and_terrain_meshes(stage, material_dict)

    assert result.is_success
    assert len(result.bldg_meshes) == 0
    assert len(result.terrain_meshes) == 0


def _create_veg_material_stage(has_veg_prim: bool = True) -> Usd.Stage:
    """Fixture to create and clean up a USD stage for vegetation materials."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Scope.Define(stage, "/Materials")
    if has_veg_prim:
        UsdGeom.Scope.Define(stage, "/Materials/vegetation")
    return stage


def _add_veg_material(stage: Usd.Stage, name: str, attrs: VegMaterialAttrMap) -> None:
    """Add a vegetation material with given attributes to the stage."""
    material_path = f"/Materials/vegetation/{name}"
    material = stage.DefinePrim(material_path)

    for attr_name, (value, type_name) in attrs.items():
        attr = material.CreateAttribute(attr_name, type_name)
        attr.Set(value)


@dataclass
class BuildVegMaterialDictTestCase:
    """Test case for build_vegetation_material_dictionary."""

    name: str
    setup_stage: bool
    materials_to_add: List[VegMaterialSpec]
    expected_ret_code: int
    expected_mat_count: int
    check_values: bool = False


VEG_MATERIAL_ATTRS_SUCCESS: VegMaterialAttrMap = {
    "id": _veg_attr(1, Sdf.ValueTypeNames.Int),
    "A": _veg_attr(1.0, Sdf.ValueTypeNames.Float),
    "B": _veg_attr(2.0, Sdf.ValueTypeNames.Float),
    "C": _veg_attr(3.0, Sdf.ValueTypeNames.Float),
    "E": _veg_attr(4.0, Sdf.ValueTypeNames.Float),
    "G": _veg_attr(5.0, Sdf.ValueTypeNames.Float),
    "scattering_power_factor": _veg_attr(0.5, Sdf.ValueTypeNames.Float),
    "k_xpol": _veg_attr(0.1, Sdf.ValueTypeNames.Float),
}

TEST_CASES_BUILD_VEG_MATERIAL_DICT = [
    BuildVegMaterialDictTestCase(
        name="success",
        setup_stage=True,
        materials_to_add=[
            {"name": "TreeMaterial", "attrs": VEG_MATERIAL_ATTRS_SUCCESS}
        ],
        expected_ret_code=0,
        expected_mat_count=1,
        check_values=True,
    ),
    BuildVegMaterialDictTestCase(
        name="missing_veg_prim",
        setup_stage=False,
        materials_to_add=[],
        expected_ret_code=0,
        expected_mat_count=0,
    ),
    BuildVegMaterialDictTestCase(
        name="missing_attribute",
        setup_stage=True,
        materials_to_add=[
            {
                "name": "IncompleteMaterial",
                "attrs": {
                    k: v for k, v in VEG_MATERIAL_ATTRS_SUCCESS.items() if k != "A"
                },
            }
        ],
        expected_ret_code=-1,
        expected_mat_count=0,
    ),
    BuildVegMaterialDictTestCase(
        name="no_id",
        setup_stage=True,
        materials_to_add=[
            {
                "name": "NoIdMaterial",
                "attrs": {
                    k: v for k, v in VEG_MATERIAL_ATTRS_SUCCESS.items() if k != "id"
                },
            }
        ],
        expected_ret_code=-1,
        expected_mat_count=0,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_BUILD_VEG_MATERIAL_DICT,
    ids=[tc.name for tc in TEST_CASES_BUILD_VEG_MATERIAL_DICT],
)
def test_build_vegetation_material_dictionary(
    test_case: BuildVegMaterialDictTestCase,
) -> None:
    """Test the build_vegetation_material_dictionary function."""
    stage = _create_veg_material_stage(test_case.setup_stage)
    for mat in test_case.materials_to_add:
        _add_veg_material(stage, mat["name"], mat["attrs"])

    material_dict, ret_code = build_vegetation_material_dictionary(stage)

    assert ret_code == test_case.expected_ret_code
    assert len(material_dict) == test_case.expected_mat_count

    if test_case.check_values:
        assert "TreeMaterial" in material_dict
        mat_id, mat_props = material_dict["TreeMaterial"]
        assert mat_id == 1
        assert mat_props.A == 1.0
        assert mat_props.k_xpol == pytest.approx(0.1)


def test_read_vegetation_meshes_success() -> None:
    """Test successful reading of vegetation meshes."""
    stage = Usd.Stage.CreateInMemory()
    instancer_path = "/World/vegetation/TreePointInstancer"
    prototype_path = f"{instancer_path}/TreePrototype"
    stage.DefinePrim(instancer_path, "PointInstancer")
    _ = stage.DefinePrim(prototype_path, "Xform")

    # Define common attributes for the meshes
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    indices = [0, 1, 2]
    counts = [3]

    # Create three mesh prims under the prototype
    mesh_names = ["canopy", "canopyCylinder", "trunk"]
    for name in mesh_names:
        mesh_prim = UsdGeom.Mesh.Define(stage, f"{prototype_path}/{name}")
        mesh_prim.GetPointsAttr().Set(points)
        mesh_prim.GetFaceVertexIndicesAttr().Set(indices)
        mesh_prim.GetFaceVertexCountsAttr().Set(counts)
        mesh_prim.GetPrim().CreateAttribute(
            "primvars:MaterialTag", Sdf.ValueTypeNames.IntArray
        ).Set([1])
        mesh_prim.GetPrim().CreateAttribute(
            "AerialRFMesh", Sdf.ValueTypeNames.Bool
        ).Set(False)
        mesh_prim.GetPrim().CreateAttribute("AerialRFdS", Sdf.ValueTypeNames.Float).Set(
            1.0
        )
        mesh_prim.GetPrim().CreateAttribute(
            "AerialRFDiffuse", Sdf.ValueTypeNames.Bool
        ).Set(True)
        mesh_prim.GetPrim().CreateAttribute(
            "AerialRFTransmission", Sdf.ValueTypeNames.Bool
        ).Set(True)

    # Set AerialRFMesh to True only for canopyCylinder
    stage.GetPrimAtPath(f"{prototype_path}/canopyCylinder").GetAttribute(
        "AerialRFMesh"
    ).Set(True)

    material_dict = VegetationMaterialITURMap()
    material_dict["veg_material"] = (1, EMVegetationMaterial_ITUR())

    veg_result = read_vegetation_meshes(stage, material_dict)

    assert veg_result.is_success
    assert len(veg_result.mesh_vec) == 1


# ============================================================================
# Material ids from GlobalSurfaceHash: values unchanged, fallback counted
# ============================================================================


def _previous_assign_material_id(
    tri_hash: int, material_assignment: Dict[int, int], default_material_id: int = 0
) -> int:
    """Copy of the per-triangle lookup used before the fallback count."""
    if tri_hash in material_assignment:
        return material_assignment[tri_hash]
    return default_material_id


def _previous_material_ids(
    global_hash: List[int], material_assignment: Dict[int, int]
) -> NDArray[np.int32]:
    """Copy of the per-mesh id array built before the fallback count."""
    return np.array(
        [
            _previous_assign_material_id(
                tri_hash, material_assignment, default_material_id=0
            )
            for tri_hash in global_hash
        ],
        dtype=np.int32,
    )


UINT64_MAX = 18446744073709551615


@pytest.mark.parametrize(
    "assignment",
    [
        {},
        {11: 3, 0: 2, UINT64_MAX: 1},
        {h: h % 5 for h in range(0, 400, 3)},
    ],
    ids=["no_assignment", "some_hashes", "many_hashes"],
)
def test_assign_material_ids_matches_previous_code(assignment: Dict[int, int]) -> None:
    """The new lookup gives byte-identical ids and counts the fallback."""
    hashes = [0, 11, 12, UINT64_MAX, 11, 7] + list(range(0, 400, 2))
    global_hash = Vt.UInt64Array(hashes)

    ids, num_fallback = _assign_material_ids(global_hash, assignment, 0)
    expected = _previous_material_ids(list(global_hash), assignment)

    assert ids.dtype == expected.dtype
    assert ids.tobytes() == expected.tobytes()
    assert num_fallback == sum(1 for h in hashes if h not in assignment)


def _add_hashed_mesh(
    stage: Usd.Stage,
    path: str,
    hashes: List[int],
    object_type: str | None,
) -> Usd.Prim:
    """Add a mesh of len(hashes) triangles carrying primvars:GlobalSurfaceHash."""
    prim = stage.DefinePrim(path)
    num = len(hashes)
    prim.CreateAttribute("points", Sdf.ValueTypeNames.Vector3fArray).Set(
        [Gf.Vec3f(float(i), float(i % 2), 0.0) for i in range(num + 2)]
    )
    prim.CreateAttribute("faceVertexIndices", Sdf.ValueTypeNames.IntArray).Set(
        [v for i in range(num) for v in (i, i + 1, i + 2)]
    )
    prim.CreateAttribute("faceVertexCounts", Sdf.ValueTypeNames.IntArray).Set([3] * num)
    prim.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(True)
    prim.CreateAttribute(
        "primvars:GlobalSurfaceHash", Sdf.ValueTypeNames.UInt64Array
    ).Set(hashes)
    if object_type is not None:
        prim.CreateAttribute("ObjectType", Sdf.ValueTypeNames.String).Set(object_type)
    return prim


def _add_tagged_mesh(stage: Usd.Stage, path: str) -> Usd.Prim:
    """Add a one-triangle mesh with primvars:MaterialTag and no hash."""
    prim = stage.DefinePrim(path)
    prim.CreateAttribute("points", Sdf.ValueTypeNames.Vector3fArray).Set(
        [Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)]
    )
    prim.CreateAttribute("faceVertexIndices", Sdf.ValueTypeNames.IntArray).Set(
        [0, 1, 2]
    )
    prim.CreateAttribute("faceVertexCounts", Sdf.ValueTypeNames.IntArray).Set([3])
    prim.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(True)
    prim.CreateAttribute("primvars:MaterialTag", Sdf.ValueTypeNames.IntArray).Set([1])
    prim.CreateAttribute("ObjectType", Sdf.ValueTypeNames.String).Set("building")
    return prim


def test_build_meshes_counts_fallback_by_object_type() -> None:
    """Hashed and fallback triangles are summed per ObjectType; ids unchanged."""
    stage = Usd.Stage.CreateInMemory()
    exterior_hashes = [11, 12, 13]
    prims = [
        _add_hashed_mesh(stage, "/W/exterior/b1", exterior_hashes, "building"),
        _add_hashed_mesh(stage, "/W/exterior/b2", [11, 14], "building"),
        _add_hashed_mesh(stage, "/W/interior/b1", [0, 0], "buildingInterior"),
        _add_hashed_mesh(stage, "/W/other/b3", [15], None),
        _add_tagged_mesh(stage, "/W/exterior/legacy"),
    ]
    assignment = {11: 1, 15: 1}
    material_id_map = {0: EMMaterial(), 1: EMMaterial()}

    res = build_meshes_from_prims(
        prims, material_id_map, UsdGeom.XformCache(), assignment
    )

    assert res.is_success
    assert res.hashed_triangles == {"building": 5, "buildingInterior": 2, "": 1}
    assert res.fallback_triangles == {"building": 3, "buildingInterior": 2, "": 0}
    assert list(res.mesh_vec[0].triangle_material_ids) == list(
        _previous_material_ids(exterior_hashes, assignment)
    )
    assert list(res.mesh_vec[4].triangle_material_ids) == [1]


def test_build_meshes_without_hash_counts_nothing() -> None:
    """A map without GlobalSurfaceHash (MaterialTag only) is not counted."""
    stage = Usd.Stage.CreateInMemory()
    prims = [_add_tagged_mesh(stage, "/W/exterior/legacy")]

    res = build_meshes_from_prims(
        prims, {0: EMMaterial(), 1: EMMaterial()}, UsdGeom.XformCache(), {}
    )

    assert res.is_success
    assert not res.hashed_triangles
    assert not res.fallback_triangles


# ============================================================================
# Interior default material and unknown MaterialTag fallback
# ============================================================================


def _material_set(num: int) -> Dict[str, Tuple[int, EMMaterial]]:
    """Material set of ``num`` entries; the 16th is ``concrete_floor``, id 15."""
    names = ["concrete"] + [f"material_{i}" for i in range(1, 15)] + ["concrete_floor"]
    return {name: (i, EMMaterial()) for i, name in enumerate(names[:num])}


def _add_tags_mesh(
    stage: Usd.Stage, path: str, tags: List[int], object_type: str | None
) -> Usd.Prim:
    """Add a mesh of len(tags) triangles with primvars:MaterialTag and no hash."""
    prim = stage.DefinePrim(path)
    num = len(tags)
    prim.CreateAttribute("points", Sdf.ValueTypeNames.Vector3fArray).Set(
        [Gf.Vec3f(float(i), float(i % 2), 0.0) for i in range(num + 2)]
    )
    prim.CreateAttribute("faceVertexIndices", Sdf.ValueTypeNames.IntArray).Set(
        [v for i in range(num) for v in (i, i + 1, i + 2)]
    )
    prim.CreateAttribute("faceVertexCounts", Sdf.ValueTypeNames.IntArray).Set([3] * num)
    prim.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool).Set(True)
    prim.CreateAttribute("primvars:MaterialTag", Sdf.ValueTypeNames.IntArray).Set(tags)
    if object_type is not None:
        prim.CreateAttribute("ObjectType", Sdf.ValueTypeNames.String).Set(object_type)
    return prim


def _build_with_set(prims: List[Usd.Prim], num_materials: int) -> BuildMeshVecResults:
    """Build the prims with a material set of ``num_materials`` entries."""
    materials = _material_set(num_materials)
    return build_meshes_from_prims(
        prims,
        {v[0]: v[1] for v in materials.values()},
        UsdGeom.XformCache(),
        {},
        interior_default_id=interior_default_material_id(materials),
    )


def test_interior_default_material_id() -> None:
    """concrete_floor's id when the set has it, else 0."""
    assert interior_default_material_id(_material_set(16)) == 15
    assert interior_default_material_id(_material_set(15)) == 0
    materials = MaterialMap()
    materials["concrete"] = (0, EMMaterial())
    materials["concrete_floor"] = (1, EMMaterial())
    assert interior_default_material_id(materials) == 1


@pytest.mark.parametrize(
    "num_materials, interior_id", [(16, 15), (15, 0)], ids=["with_floor", "without"]
)
def test_zero_hash_interior_takes_scope_default(
    num_materials: int, interior_id: int
) -> None:
    """Zero hashes: interiors (by ObjectType or scope) take the floor, exteriors 0."""
    stage = Usd.Stage.CreateInMemory()
    prims = [
        _add_hashed_mesh(stage, "/W/interior/b1", [0, 0], "buildingInterior"),
        _add_hashed_mesh(stage, "/W/exterior/b2", [0], "building"),
        _add_hashed_mesh(stage, "/W/buildings/interior/b3", [0], None),
    ]

    res = _build_with_set(prims, num_materials)

    assert res.is_success
    assert list(res.mesh_vec[0].triangle_material_ids) == [interior_id] * 2
    assert list(res.mesh_vec[1].triangle_material_ids) == [0]
    assert list(res.mesh_vec[2].triangle_material_ids) == [interior_id]
    assert res.hashed_triangles == {"buildingInterior": 3, "building": 1}
    assert res.fallback_triangles == {"buildingInterior": 3, "building": 1}


def test_assigned_interior_hash_keeps_its_entry() -> None:
    """An interior hash with an assignment entry keeps it; only misses fall back."""
    stage = Usd.Stage.CreateInMemory()
    materials = _material_set(16)
    prims = [_add_hashed_mesh(stage, "/W/interior/b1", [7, 8], "buildingInterior")]

    res = build_meshes_from_prims(
        prims,
        {v[0]: v[1] for v in materials.values()},
        UsdGeom.XformCache(),
        {7: 2},
        interior_default_id=interior_default_material_id(materials),
    )

    assert list(res.mesh_vec[0].triangle_material_ids) == [2, 15]


def test_tagged_floor_slab_loads_with_floor_material(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Hash-less interior with MaterialTag 15 and a 16-entry set: id 15, no warning."""
    stage = Usd.Stage.CreateInMemory()
    prims = [_add_tags_mesh(stage, "/W/interior/slab", [15, 15], "buildingInterior")]

    res = _build_with_set(prims, 16)

    assert res.is_success
    assert list(res.mesh_vec[0].triangle_material_ids) == [15, 15]
    assert not res.unknown_tag_triangles
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@dataclass
class UnknownTagCase:
    """A tagged prim with tags 15, 99, 1, 99 and what it loads as."""

    object_type: str
    num_materials: int
    ids: List[int]
    listed: str
    num_unknown: int
    default_id: int


@pytest.mark.parametrize(
    "case",
    [
        UnknownTagCase("buildingInterior", 15, [0, 0, 1, 0], "15, 99", 3, 0),
        UnknownTagCase("building", 15, [0, 0, 1, 0], "15, 99", 3, 0),
        UnknownTagCase("buildingInterior", 16, [15, 15, 1, 15], "99", 2, 15),
        UnknownTagCase("building", 16, [15, 0, 1, 0], "99", 2, 0),
    ],
    ids=["interior_15", "exterior_15", "interior_16", "exterior_16"],
)
def test_unknown_tag_takes_scope_default_and_warns(
    caplog: pytest.LogCaptureFixture, case: UnknownTagCase
) -> None:
    """A tag not in the set no longer fails the load: scope default and a WARNING."""
    stage = Usd.Stage.CreateInMemory()
    prims = [
        _add_tags_mesh(stage, "/W/scope/slab", [15, 99, 1, 99], case.object_type),
        _add_tags_mesh(stage, "/W/scope/ok", [1], case.object_type),
    ]
    caplog.set_level(logging.WARNING)

    res = _build_with_set(prims, case.num_materials)

    assert res.is_success
    assert list(res.mesh_vec[0].triangle_material_ids) == case.ids
    assert list(res.mesh_vec[1].triangle_material_ids) == [1]
    assert res.unknown_tag_triangles == {case.object_type: case.num_unknown}
    assert not res.hashed_triangles
    assert [r.getMessage() for r in caplog.records] == [
        f"Unknown material tags on /W/scope/slab: {case.listed} have no entry in "
        f"the loaded material set; their {case.num_unknown} of 4 triangles use "
        f"material id {case.default_id}."
    ]


def test_unknown_tag_warning_lists_at_most_ten() -> None:
    """Unique tags, at most ten listed, the rest counted."""
    stage = Usd.Stage.CreateInMemory()
    tags = list(range(40, 52)) + [40]
    prims = [_add_tags_mesh(stage, "/W/exterior/b", tags, "building")]

    with patch("aodt.stage.material_reader.logging.warning") as warning:
        res = _build_with_set(prims, 16)

    assert res.is_success
    assert list(res.mesh_vec[0].triangle_material_ids) == [0] * len(tags)
    assert res.unknown_tag_triangles == {"building": 13}
    warning.assert_called_once_with(
        "Unknown material tags on /W/exterior/b: 40, 41, 42, 43, 44, 45, 46, 47, "
        "48, 49 and 2 more have no entry in the loaded material set; their 13 of "
        "13 triangles use material id 0."
    )


def _create_vegetation_instancer_stage(hashes: List[int]) -> Usd.Stage:
    """Stage with /World/vegetation/TreeInstancer carrying one hash per instance."""
    stage = Usd.Stage.CreateInMemory()
    instancer = UsdGeom.PointInstancer.Define(stage, "/World/vegetation/TreeInstancer")
    proto = UsdGeom.Xform.Define(stage, "/World/vegetation/TreeInstancer/Tree")
    instancer.CreatePrototypesRel().SetTargets([proto.GetPath()])
    instancer.CreateProtoIndicesAttr().Set([0] * len(hashes))
    instancer.CreatePositionsAttr().Set(
        [Gf.Vec3f(float(i), 0.0, 0.0) for i in range(len(hashes))]
    )
    instancer.GetPrim().CreateAttribute(
        "vegetation:MaterialHash", Sdf.ValueTypeNames.UInt64Array
    ).Set(hashes)
    return stage


def test_build_vegetation_info_counts_fallback_instances() -> None:
    """Instances whose hash has no entry are counted; ids unchanged."""
    stage = _create_vegetation_instancer_stage([7, 8, 9, 7])

    res = build_vegetation_info(
        stage, VegMaterialParams(assignment={7: 1}, default_material_id=0)
    )

    assert res.is_success
    assert len(res.vegetation_info_vec) == 4
    assert [v.vegetation_material_id for v in res.vegetation_info_vec] == [1, 0, 0, 1]
    assert res.num_fallback_instances == 2


# ── Calibrated-association binding ────────────────────────────────────────
#
# GlobalSurfaceHash is authored as uint64[] and calibration exports its
# association keys as the UNSIGNED decimal of those bits. Reading the same
# bits back as int64 flips every hash above 2**63 negative, which silently
# unbinds every triangle: the export stays fully populated and byte-plausible
# while _assign_material_ids falls through to default_material_id for all of
# them. Both ends report success, so only a BINDING count catches it -- a
# key-count or file-shape check cannot.
#
# Real scene hashes cluster around 1.43e19, so bit 63 is set on essentially
# all of them and the failure is total rather than partial.

_REAL_SCENE_HASHES = [
    14272885333365645539,  # observed on nokia_1; int64 -> -4173858740343906077
    14272885356534410199,
    14272885327742749667,
]


def test_stage_hashes_survive_as_unsigned() -> None:
    """The reader must not reinterpret above-2**63 hashes as negative."""
    spatial_indices = np.array(_REAL_SCENE_HASHES, dtype=np.uint64)

    assert all(int(h) > 0 for h in spatial_indices)
    assert [int(h) for h in spatial_indices] == _REAL_SCENE_HASHES
    # The bug, pinned explicitly so the mechanism cannot be reintroduced.
    as_int64 = np.array(spatial_indices, dtype=np.int64)
    assert all(int(h) < 0 for h in as_int64), "fixture must exercise bit 63"


def test_calibrated_association_actually_binds() -> None:
    """An above-2**63 hash must survive the real USD read and still bind.

    Drives build_meshes_from_prims so the reader's own dtype is what is under
    test -- an inline numpy probe passes even with the dtype reverted.
    Vt.UInt64Array exposes a typed buffer, so numpy takes the array-to-array
    path and reinterprets the bits with no range check and no warning; a plain
    Python list raises OverflowError instead. That silence is why this needs a
    binding gate and not a shape or key-count check.
    """
    stage = create_test_mesh_stage()
    building = stage.GetPrimAtPath("/World/buildings/building")
    building.CreateAttribute(
        "primvars:GlobalSurfaceHash", Sdf.ValueTypeNames.UInt64Array
    ).Set(Vt.UInt64Array(_REAL_SCENE_HASHES))

    # What calibration exports: every hit hash bound to a calibrated row.
    association = {h: 1 for h in _REAL_SCENE_HASHES}

    result = build_meshes_from_prims(
        [building],
        {1: EMMaterial()},
        UsdGeom.XformCache(),
        material_assignment=association,
        require_si=True,  # the calibration path, which is what exports hashes
    )
    assert result.is_success

    indices = result.spatial_indices[0]
    assert indices.dtype == np.uint64, f"reader produced {indices.dtype}, not uint64"

    probes = [int(h) for h in indices]
    assert probes == _REAL_SCENE_HASHES, "hash bits did not survive the read"
    assert all(h > 0 for h in probes), "bit 63 was reinterpreted as a sign bit"

    # Nothing may fall through to the default material.
    bound, fell_through = _assign_material_ids(
        probes, association, default_material_id=0
    )
    assert fell_through == 0, "a triangle fell through to default_material_id"
    assert list(bound) == [1, 1, 1]

    # The mesh the solver actually receives must carry the bound ids too.
    assert list(result.mesh_vec[0].triangle_material_ids) == [1, 1, 1]

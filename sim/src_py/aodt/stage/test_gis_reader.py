# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test material stage read functionality."""

from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Union, TypeAlias, Tuple, cast
from unittest.mock import patch, MagicMock
import pytest
from pxr import Sdf
from aodt.stage.gis_reader import (
    ConfigVegContainer,
    SCGisContainer,
    parse_sim_config_gis,
    _validate_property_container,
    VegPropertyContainer,
    _parse_veg_feature,
    _parse_prototype_template,
    PrototypeTemplate,
    _clear_existing_veg_on_stage,
)


@dataclass
class ParseSimConfigGisTestCase:
    """Test case for parse_sim_config_gis."""

    format_correct: bool
    geojson: str
    active: bool
    expected_config: SCGisContainer
    expected_return: int


TEST_CASES_PARSE_SIM_CONFIG_GIS = [
    ParseSimConfigGisTestCase(
        format_correct=True,
        geojson="test/veg/kyoto_small_veg_1k.geojson",
        active=True,
        expected_config=SCGisContainer(
            vegetation=ConfigVegContainer(
                geojson=["test/veg/kyoto_small_veg_1k.geojson"],
                active=True,
            ),
        ),
        expected_return=0,
    ),
    ParseSimConfigGisTestCase(
        format_correct=False,
        geojson="test/veg/kyoto_small_veg_1k.geojson",
        active=False,
        expected_config=SCGisContainer(),
        expected_return=-1,
    ),
    ParseSimConfigGisTestCase(
        format_correct=True,
        geojson="",
        active=True,
        expected_config=SCGisContainer(
            vegetation=ConfigVegContainer(
                geojson=[""],
                active=True,
            ),
        ),
        expected_return=0,
    ),
    ParseSimConfigGisTestCase(
        format_correct=True,
        geojson="test/veg/kyoto_small_veg_1k.geojson",
        active=True,
        expected_config=SCGisContainer(
            vegetation=ConfigVegContainer(
                geojson=["test/veg/kyoto_small_veg_1k.geojson"],
                active=True,
            ),
        ),
        expected_return=0,
    ),
]


@pytest.mark.parametrize("test_case", TEST_CASES_PARSE_SIM_CONFIG_GIS)
def test_parse_sim_config_gis(test_case: ParseSimConfigGisTestCase) -> None:
    """Test the parse_sim_config_gis function."""
    if test_case.format_correct:
        data_gis = {
            "vegetation": {
                "geojson": [test_case.geojson],
                "active": test_case.active,
            },
        }
    else:
        data_gis = {
            "veg": {
                "geojson": [test_case.geojson],
                "active": test_case.active,
            },
        }
    config, ret = parse_sim_config_gis(data_gis)
    assert ret == test_case.expected_return
    assert config == test_case.expected_config


TupleValues: TypeAlias = int | float | str
VegPropertyContainerArgsValues: TypeAlias = (
    int
    | float
    | str
    | None
    | Tuple[TupleValues, TupleValues, TupleValues]
    | Tuple[TupleValues, TupleValues]
    | List[TupleValues]
)


@dataclass
class ValidatePropertyContainerTestCase:
    """Test case for _validate_property_container function."""

    name: str
    vpc_args: Dict[str, VegPropertyContainerArgsValues]
    expected_result: bool


TEST_CASES_VALIDATE_PROPERTY_CONTAINER = [
    ValidatePropertyContainerTestCase(
        name="valid_case",
        vpc_args={
            "translate_units": (0.0, 0.0, 0.0),
            "scale_factor": (1.0, 1.0, 1.0),
            "elevation_meters": 0.0,
            "orientation": 0.0,
        },
        expected_result=True,
    ),
    ValidatePropertyContainerTestCase(
        name="invalid_translate_units_type",
        vpc_args={
            "translate_units": [0.0, 0.0, 0.0],  # Should be a tuple
            "scale_factor": (1.0, 1.0, 1.0),
            "elevation_meters": 0.0,
            "orientation": 0.0,
        },
        expected_result=False,
    ),
    ValidatePropertyContainerTestCase(
        name="invalid_translate_units_length",
        vpc_args={
            "translate_units": (0.0, 0.0),  # Should have 3 elements
            "scale_factor": (1.0, 1.0, 1.0),
            "elevation_meters": 0.0,
            "orientation": 0.0,
        },
        expected_result=False,
    ),
    ValidatePropertyContainerTestCase(
        name="invalid_translate_units_element_type",
        vpc_args={
            "translate_units": (0.0, "a", 0.0),  # Element should be numeric
            "scale_factor": (1.0, 1.0, 1.0),
            "elevation_meters": 0.0,
            "orientation": 0.0,
        },
        expected_result=False,
    ),
    ValidatePropertyContainerTestCase(
        name="invalid_scale_factor_type",
        vpc_args={
            "translate_units": (0.0, 0.0, 0.0),
            "scale_factor": [1.0, 1.0, 1.0],  # Should be a tuple
            "elevation_meters": 0.0,
            "orientation": 0.0,
        },
        expected_result=False,
    ),
    ValidatePropertyContainerTestCase(
        name="invalid_elevation_meters_type",
        vpc_args={
            "translate_units": (0.0, 0.0, 0.0),
            "scale_factor": (1.0, 1.0, 1.0),
            "elevation_meters": "0.0",  # Should be a float
            "orientation": 0.0,
        },
        expected_result=False,
    ),
    ValidatePropertyContainerTestCase(
        name="invalid_orientation_type",
        vpc_args={
            "translate_units": (0.0, 0.0, 0.0),
            "scale_factor": (1.0, 1.0, 1.0),
            "elevation_meters": 0.0,
            "orientation": None,  # Should be a float
        },
        expected_result=False,
    ),
]


@pytest.mark.parametrize("test_case", TEST_CASES_VALIDATE_PROPERTY_CONTAINER)
def test_validate_property_container(
    test_case: ValidatePropertyContainerTestCase,
) -> None:
    """Test the _validate_property_container function."""
    vpc = VegPropertyContainer(**test_case.vpc_args)  # type: ignore[arg-type]
    assert _validate_property_container(vpc) == test_case.expected_result


@dataclass
class ParseVegFeatureTestCase:
    """Test case for _parse_veg_feature function."""

    name: str
    feature: Dict[str, object]
    validate_return: bool
    expected_ret_code: int
    expected_vpc: Optional[VegPropertyContainer] = None
    expected_proto_name: str = ""


TEST_CASES_PARSE_VEG_FEATURE = [
    ParseVegFeatureTestCase(
        name="valid_feature",
        feature={
            "properties": {
                "x": 1.0,
                "y": 2.0,
                "z": 3.0,
                "scale_3d": [1.0, 1.0, 1.0],
                "elevation_meters": 10.0,
                "orientation": 90.0,
                "prototype_prim": "Tree_A",
            }
        },
        validate_return=True,
        expected_ret_code=0,
        expected_vpc=VegPropertyContainer(
            translate_units=(1.0, 2.0, 3.0),
            scale_factor=(1.0, 1.0, 1.0),
            elevation_meters=10.0,
            orientation=90.0,
            prototype_name="Tree_A",
        ),
        expected_proto_name="Tree_A",
    ),
    ParseVegFeatureTestCase(
        name="empty_feature",
        feature={},
        validate_return=True,
        expected_ret_code=-1,
    ),
    ParseVegFeatureTestCase(
        name="missing_properties",
        feature={"geometry": {}},
        validate_return=True,
        expected_ret_code=-1,
    ),
    ParseVegFeatureTestCase(
        name="missing_key_in_properties",
        feature={
            "properties": {
                "y": 2.0,
                "z": 3.0,  # missing "x"
                "scale_3d": [1.0, 1.0, 1.0],
                "elevation_meters": 10.0,
                "orientation": 90.0,
                "prototype_prim": "Tree_A",
            }
        },
        validate_return=True,
        expected_ret_code=-1,
    ),
    ParseVegFeatureTestCase(
        name="validation_fails",
        feature={
            "properties": {
                "x": 1.0,
                "y": 2.0,
                "z": 3.0,
                "scale_3d": [1.0, 1.0, 1.0],
                "elevation_meters": 10.0,
                "orientation": 90.0,
                "prototype_prim": "Tree_A",
            }
        },
        validate_return=False,  # This will make the patch return False
        expected_ret_code=-1,
    ),
]


@pytest.mark.parametrize("test_case", TEST_CASES_PARSE_VEG_FEATURE)
@patch("aodt.stage.gis_reader._validate_property_container")
def test_parse_veg_feature(  # type: ignore[misc]
    mock_validate: MagicMock, test_case: ParseVegFeatureTestCase
) -> None:
    """Test the _parse_veg_feature function."""
    mock_validate.return_value = test_case.validate_return

    feature = cast(Dict[str, Any], test_case.feature)  # type: ignore[explicit-any]
    vpc, ret_code = _parse_veg_feature(feature)

    assert ret_code == test_case.expected_ret_code
    if ret_code == 0:
        assert vpc == test_case.expected_vpc
        assert vpc.prototype_name == test_case.expected_proto_name
    else:
        assert vpc == VegPropertyContainer()
        assert vpc.prototype_name == ""


@dataclass
class ParsePrototypeTemplateTestCase:
    """Test case for _parse_prototype_template function."""

    name: str
    templates: List[Dict[str, Union[str, int, float]]]
    expected_ret_code: int
    expected_templates: Optional[Dict[str, PrototypeTemplate]] = None


TEST_CASES_PARSE_PROTOTYPE_TEMPLATE = [
    ParsePrototypeTemplateTestCase(
        name="valid_single_template",
        templates=[
            {
                "prototype_prim_name": "Tree_A",
                "prototype_asset_path": "/path/to/tree_a.usda",
                "trunk_radius_meters": 0.5,
                "trunk_height_meters": 5.0,
                "canopy_radius_meters": 2.0,
                "canopy_height_meters": 3.0,
                "total_height_meters": 8.0,
            }
        ],
        expected_ret_code=0,
        expected_templates={
            "Tree_A": PrototypeTemplate(
                prototype_prim_name="Tree_A",
                prototype_asset_path="/path/to/tree_a.usda",
                trunk_radius_meters=0.5,
                trunk_height_meters=5.0,
                canopy_radius_meters=2.0,
                canopy_height_meters=3.0,
                total_height_meters=8.0,
                index_in_instancer=0,
            )
        },
    ),
    ParsePrototypeTemplateTestCase(
        name="valid_multiple_templates",
        templates=[
            {
                "prototype_prim_name": "Tree_A",
                "prototype_asset_path": "/path/to/tree_a.usda",
                "trunk_radius_meters": 0.5,
                "trunk_height_meters": 5.0,
                "canopy_radius_meters": 2.0,
                "canopy_height_meters": 3.0,
                "total_height_meters": 8.0,
            },
            {
                "prototype_prim_name": "Bush_B",
                "prototype_asset_path": "/path/to/bush_b.usda",
                "trunk_radius_meters": 0.2,
                "trunk_height_meters": 1.0,
                "canopy_radius_meters": 1.5,
                "canopy_height_meters": 1.5,
                "total_height_meters": 2.5,
            },
        ],
        expected_ret_code=0,
        expected_templates={
            "Tree_A": PrototypeTemplate(
                prototype_prim_name="Tree_A",
                prototype_asset_path="/path/to/tree_a.usda",
                trunk_radius_meters=0.5,
                trunk_height_meters=5.0,
                canopy_radius_meters=2.0,
                canopy_height_meters=3.0,
                total_height_meters=8.0,
                index_in_instancer=0,
            ),
            "Bush_B": PrototypeTemplate(
                prototype_prim_name="Bush_B",
                prototype_asset_path="/path/to/bush_b.usda",
                trunk_radius_meters=0.2,
                trunk_height_meters=1.0,
                canopy_radius_meters=1.5,
                canopy_height_meters=1.5,
                total_height_meters=2.5,
                index_in_instancer=1,
            ),
        },
    ),
    ParsePrototypeTemplateTestCase(
        name="empty_template_list",
        templates=[],
        expected_ret_code=-1,
    ),
    ParsePrototypeTemplateTestCase(
        name="missing_key",
        templates=[
            {
                "prototype_asset_path": "/path/to/tree_a.usda",
                "trunk_radius_meters": 0.5,
                "trunk_height_meters": 5.0,
                "canopy_radius_meters": 2.0,
                "canopy_height_meters": 3.0,
                "total_height_meters": 8.0,
            }
        ],
        expected_ret_code=-1,
    ),
    ParsePrototypeTemplateTestCase(
        name="duplicate_prim_name",
        templates=[
            {
                "prototype_prim_name": "Tree_A",
                "prototype_asset_path": "/path/to/tree_a.usda",
                "trunk_radius_meters": 0.5,
                "trunk_height_meters": 5.0,
                "canopy_radius_meters": 2.0,
                "canopy_height_meters": 3.0,
                "total_height_meters": 8.0,
            },
            {
                "prototype_prim_name": "Tree_A",
                "prototype_asset_path": "/path/to/another_tree.usda",
                "trunk_radius_meters": 0.6,
                "trunk_height_meters": 6.0,
                "canopy_radius_meters": 2.5,
                "canopy_height_meters": 3.5,
                "total_height_meters": 9.0,
            },
        ],
        expected_ret_code=-1,
    ),
    ParsePrototypeTemplateTestCase(
        name="wrong_data_type",
        templates=[
            {
                "prototype_prim_name": "Tree_A",
                "prototype_asset_path": "/path/to/tree_a.usda",
                "trunk_radius_meters": "should_be_float",
                "trunk_height_meters": 5.0,
                "canopy_radius_meters": 2.0,
                "canopy_height_meters": 3.0,
                "total_height_meters": 8.0,
            }
        ],
        expected_ret_code=-1,
    ),
]


@pytest.mark.parametrize("test_case", TEST_CASES_PARSE_PROTOTYPE_TEMPLATE)
def test_parse_prototype_template(test_case: ParsePrototypeTemplateTestCase) -> None:
    """Test the _parse_prototype_template function."""
    result_templates, ret_code = _parse_prototype_template(test_case.templates)

    assert ret_code == test_case.expected_ret_code
    if ret_code == 0:
        assert result_templates == test_case.expected_templates
    else:
        assert not result_templates


@dataclass
class ClearExistingVegTestCase:
    """Test case for _clear_existing_veg_on_stage function."""

    name: str
    instancer_is_valid: bool
    has_prototypes: bool
    raise_exception: bool
    expected_ret_code: int


TEST_CASES_CLEAR_EXISTING_VEG = [
    ClearExistingVegTestCase(
        name="success_with_prototypes",
        instancer_is_valid=True,
        has_prototypes=True,
        raise_exception=False,
        expected_ret_code=0,
    ),
    ClearExistingVegTestCase(
        name="success_no_prototypes",
        instancer_is_valid=True,
        has_prototypes=False,
        raise_exception=False,
        expected_ret_code=0,
    ),
    ClearExistingVegTestCase(
        name="instancer_not_valid",
        instancer_is_valid=False,
        has_prototypes=False,
        raise_exception=False,
        expected_ret_code=0,
    ),
    ClearExistingVegTestCase(
        name="exception_during_clearing",
        instancer_is_valid=True,
        has_prototypes=True,
        raise_exception=True,
        expected_ret_code=-1,
    ),
]


@pytest.mark.parametrize("test_case", TEST_CASES_CLEAR_EXISTING_VEG)
@patch("aodt.stage.gis_reader.UsdGeom")
def test_clear_existing_veg_on_stage(  # type: ignore[misc]
    mock_usd_geom: MagicMock, test_case: ClearExistingVegTestCase
) -> None:
    """Test the _clear_existing_veg_on_stage function."""
    mock_stage = MagicMock()
    mock_instancer_prim = MagicMock()
    mock_point_instancer = MagicMock()
    mock_proto_rel = MagicMock()
    mock_proto_prim = MagicMock()

    mock_stage.GetPrimAtPath.return_value = mock_instancer_prim
    mock_instancer_prim.IsValid.return_value = test_case.instancer_is_valid

    if test_case.raise_exception:
        mock_stage.GetPrimAtPath.side_effect = Exception("Test exception")
    elif test_case.instancer_is_valid:
        mock_usd_geom.PointInstancer.return_value = mock_point_instancer
        mock_point_instancer.GetPrototypesRel.return_value = mock_proto_rel

        if test_case.has_prototypes:
            mock_proto_path = MagicMock()
            mock_proto_rel.GetTargets.return_value = [mock_proto_path]
            mock_stage.GetPrimAtPath.side_effect = [
                mock_instancer_prim,
                mock_proto_prim,
            ]
            mock_proto_prim.IsValid.return_value = True
        else:
            mock_proto_rel.GetTargets.return_value = []
            mock_stage.GetPrimAtPath.side_effect = [mock_instancer_prim]

    ret_code = _clear_existing_veg_on_stage(mock_stage, Sdf.Path("/fake/path"))

    assert ret_code == test_case.expected_ret_code

    if not test_case.raise_exception and test_case.instancer_is_valid:
        mock_usd_geom.PointInstancer.assert_called_once_with(mock_instancer_prim)
        mock_point_instancer.GetPrototypesRel.assert_called_once()
        mock_proto_rel.ClearTargets.assert_called_once()
        mock_point_instancer.GetProtoIndicesAttr.return_value.Clear.assert_called_once()
        mock_point_instancer.GetPositionsAttr.return_value.Clear.assert_called_once()
        mock_point_instancer.GetScalesAttr.return_value.Clear.assert_called_once()
        mock_point_instancer.GetOrientationsAttr.return_value.Clear.assert_called_once()
        if test_case.has_prototypes:
            mock_stage.RemovePrim.assert_called_once()
        else:
            mock_stage.RemovePrim.assert_not_called()

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test material prim functionality."""

from dataclasses import dataclass
from typing import Dict, List
import json
import logging
import tempfile
import os
import pytest

from aodt.fetcher.material_prim import (
    BldgMaterial,
    VegetationMaterial,
    BldgMaterialContainer,
    VegetationMaterialContainer,
    _load_materials_from_asset,
    create_material_prim_dict,
)
from aodt.fetcher.sim_config_parser import (
    SimConfigMaterial,
    MaterialCalibrationConfig,
    UpdateAttrGroup,
)
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.ctx_builder.material_builder import build_material_map


# ============================================================================
# BldgMaterial Tests
# ============================================================================


@dataclass
class MaterialPrimTestCase:
    """Test case for MaterialPrim class."""

    name: str
    init_data: Dict[str, object]
    expected_values: Dict[str, object]


TEST_CASES_BLDG_MATERIAL = [
    MaterialPrimTestCase(
        name="default_values",
        init_data={},
        expected_values={
            "a": 5.24,
            "b": 0.0,
            "c": 0.0462,
            "d": 0.7822,
            "exponent_alpha_i": 10,
            "exponent_alpha_r": 10,
            "id": 0,
            "k_xpol": 0.1,
            "lambda_r": 1.0,
            "roughness_rms": 0.01,
            "scattering_coeff": 0.0,
            "thickness": 0.25,
        },
    ),
    MaterialPrimTestCase(
        name="concrete_material",
        init_data={
            "a": 5.31,
            "b": 0.0,
            "c": 0.0,
            "d": 0.0,
            "exponent_alpha_i": 10,
            "exponent_alpha_r": 10,
            "id": 1,
            "k_xpol": 0.05,
            "lambda_r": 1.0,
            "roughness_rms": 0.01,
            "scattering_coeff": 0.4,
            "thickness": 0.15,
        },
        expected_values={
            "a": 5.31,
            "b": 0.0,
            "c": 0.0,
            "d": 0.0,
            "exponent_alpha_i": 10,
            "exponent_alpha_r": 10,
            "id": 1,
            "k_xpol": 0.05,
            "lambda_r": 1.0,
            "roughness_rms": 0.01,
            "scattering_coeff": 0.4,
            "thickness": 0.15,
        },
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_BLDG_MATERIAL,
    ids=[tc.name for tc in TEST_CASES_BLDG_MATERIAL],
)
def test_bldg_material_creation(test_case: MaterialPrimTestCase) -> None:
    """Test BldgMaterial creation with various inputs."""
    material = BldgMaterial.model_validate(test_case.init_data)

    for field_name, expected_value in test_case.expected_values.items():
        actual_value = getattr(material, field_name)
        assert actual_value == pytest.approx(
            expected_value
        ), f"Field {field_name}: expected {expected_value}, got {actual_value}"


# ============================================================================
# VegetationMaterial Tests
# ============================================================================


TEST_CASES_VEG_MATERIAL = [
    MaterialPrimTestCase(
        name="default_values",
        init_data={},
        expected_values={
            "A": 0.25,
            "B": 0.39,
            "C": 0.25,
            "E": 0.01,
            "G": 0.05,
            "id": 0,
            "k_xpol": 0.1,
            "scattering_power_factor": 0.75,
        },
    ),
    MaterialPrimTestCase(
        name="custom_vegetation",
        init_data={
            "A": 0.5,
            "B": 0.6,
            "C": 0.7,
            "E": 0.02,
            "G": 0.1,
            "id": 1,
            "k_xpol": 0.2,
            "scattering_power_factor": 0.5,
        },
        expected_values={
            "A": 0.5,
            "B": 0.6,
            "C": 0.7,
            "E": 0.02,
            "G": 0.1,
            "id": 1,
            "k_xpol": 0.2,
            "scattering_power_factor": 0.5,
        },
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_VEG_MATERIAL,
    ids=[tc.name for tc in TEST_CASES_VEG_MATERIAL],
)
def test_vegetation_material_creation(test_case: MaterialPrimTestCase) -> None:
    """Test VegetationMaterial creation with various inputs."""
    material = VegetationMaterial.model_validate(test_case.init_data)

    for field_name, expected_value in test_case.expected_values.items():
        actual_value = getattr(material, field_name)
        assert actual_value == pytest.approx(
            expected_value
        ), f"Field {field_name}: expected {expected_value}, got {actual_value}"


# ============================================================================
# _load_materials_from_asset Tests
# ============================================================================


def _create_temp_json_file(data: object) -> str:
    """Create a temporary JSON file with the given data."""
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)
    return path


@dataclass
class LoadMaterialsTestCase:
    """Test case for _load_materials_from_asset function."""

    name: str
    json_data: object
    expected_success: bool
    expected_material_names: List[str]


TEST_CASES_LOAD_MATERIALS = [
    LoadMaterialsTestCase(
        name="single_material",
        json_data={
            "Concrete": {
                "a": {"value": 5.31},
                "b": {"value": 0.0},
                "c": {"value": 0.0},
                "d": {"value": 0.0},
                "id": {"value": 1},
            }
        },
        expected_success=True,
        expected_material_names=["Concrete"],
    ),
    LoadMaterialsTestCase(
        name="multiple_materials",
        json_data={
            "Concrete": {
                "a": {"value": 5.31},
                "id": {"value": 1},
            },
            "Glass": {
                "a": {"value": 6.27},
                "id": {"value": 2},
            },
        },
        expected_success=True,
        expected_material_names=["Concrete", "Glass"],
    ),
    LoadMaterialsTestCase(
        name="flat_format_without_value_key",
        json_data={
            "Metal": {
                "a": 5.8,
                "b": 0.0,
                "id": 3,
            }
        },
        expected_success=True,
        expected_material_names=["Metal"],
    ),
    LoadMaterialsTestCase(
        name="invalid_not_dict",
        json_data=["not", "a", "dict"],
        expected_success=False,
        expected_material_names=[],
    ),
    LoadMaterialsTestCase(
        name="empty_dict",
        json_data={},
        expected_success=False,
        expected_material_names=[],
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_LOAD_MATERIALS,
    ids=[tc.name for tc in TEST_CASES_LOAD_MATERIALS],
)
def test_load_materials_from_asset(test_case: LoadMaterialsTestCase) -> None:
    """Test _load_materials_from_asset function."""
    json_path = _create_temp_json_file(test_case.json_data)

    try:
        result = _load_materials_from_asset(BldgMaterial, json_path, id_start=0)

        if test_case.expected_success:
            assert isinstance(result, Success)
            materials = result.value
            assert set(materials.keys()) == set(test_case.expected_material_names)
            for name in test_case.expected_material_names:
                assert isinstance(materials[name], BldgMaterial)
        else:
            assert isinstance(result, Failure)
    finally:
        os.unlink(json_path)


def test_load_materials_from_asset_file_not_found() -> None:
    """Test _load_materials_from_asset with non-existent file."""
    result = _load_materials_from_asset(
        BldgMaterial, "/nonexistent/path/materials.json", id_start=0
    )
    assert isinstance(result, Failure)


def test_load_materials_from_asset_invalid_json() -> None:
    """Test _load_materials_from_asset with invalid JSON."""
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        f.write("not valid json {")

    try:
        result = _load_materials_from_asset(BldgMaterial, path, id_start=0)
        assert isinstance(result, Failure)
    finally:
        os.unlink(path)


# ============================================================================
# create_material_prim_dict Tests
# ============================================================================


@dataclass
class CreateMaterialPrimDictTestCase:
    """Test case for create_material_prim_dict function."""

    name: str
    main_asset_data: Dict[str, object]
    calibration_asset_data: List[Dict[str, object]]
    update_groups: List[UpdateAttrGroup]
    expected_success: bool
    expected_material_names: List[str]


TEST_CASES_CREATE_MATERIAL_PRIM_DICT = [
    CreateMaterialPrimDictTestCase(
        name="single_asset_no_updates",
        main_asset_data={
            "Concrete": {"a": {"value": 5.31}, "id": {"value": 1}},
        },
        calibration_asset_data=[],
        update_groups=[],
        expected_success=True,
        expected_material_names=["Concrete"],
    ),
    CreateMaterialPrimDictTestCase(
        name="with_calibration_asset",
        main_asset_data={
            "Concrete": {"a": {"value": 5.31}, "id": {"value": 1}},
        },
        calibration_asset_data=[
            {"Glass": {"a": {"value": 6.27}, "id": {"value": 2}}},
        ],
        update_groups=[],
        expected_success=True,
        expected_material_names=["Concrete", "Glass"],
    ),
    CreateMaterialPrimDictTestCase(
        name="with_update",
        main_asset_data={
            "Concrete": {"a": {"value": 5.31}, "id": {"value": 1}},
        },
        calibration_asset_data=[],
        update_groups=[
            UpdateAttrGroup(ids=["Concrete"], attributes={"a": 6.0}),
        ],
        expected_success=True,
        expected_material_names=["Concrete"],
    ),
    CreateMaterialPrimDictTestCase(
        name="with_wildcard_update",
        main_asset_data={
            "Concrete": {"a": {"value": 5.31}, "id": {"value": 1}},
            "Glass": {"a": {"value": 6.27}, "id": {"value": 2}},
        },
        calibration_asset_data=[],
        update_groups=[
            UpdateAttrGroup(ids=["*"], attributes={"roughness_rms": 0.05}),
        ],
        expected_success=True,
        expected_material_names=["Concrete", "Glass"],
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_CREATE_MATERIAL_PRIM_DICT,
    ids=[tc.name for tc in TEST_CASES_CREATE_MATERIAL_PRIM_DICT],
)
def test_create_material_prim_dict(test_case: CreateMaterialPrimDictTestCase) -> None:
    """Test create_material_prim_dict function."""
    # Create temp files
    main_asset_path = _create_temp_json_file(test_case.main_asset_data)
    calibration_paths = [
        _create_temp_json_file(data) for data in test_case.calibration_asset_data
    ]

    try:
        material_cfg = SimConfigMaterial(
            default=main_asset_path,
            calibration=MaterialCalibrationConfig(definition=calibration_paths),
            update=test_case.update_groups,
        )

        result = create_material_prim_dict(
            material_cfg, BldgMaterial, BldgMaterialContainer
        )

        if test_case.expected_success:
            assert isinstance(result, Success)
            container = result.value
            assert isinstance(container, BldgMaterialContainer)
            assert set(container.materials.keys()) == set(
                test_case.expected_material_names
            )
        else:
            assert isinstance(result, Failure)
    finally:
        os.unlink(main_asset_path)
        for path in calibration_paths:
            os.unlink(path)


def test_create_material_prim_dict_with_update_applies_values() -> None:
    """Test that updates are applied correctly in create_material_prim_dict."""
    main_asset_data = {
        "Concrete": {"a": {"value": 5.31}, "id": {"value": 1}},
    }
    main_asset_path = _create_temp_json_file(main_asset_data)

    try:
        material_cfg = SimConfigMaterial(
            default=main_asset_path,
            calibration=MaterialCalibrationConfig(),
            update=[
                UpdateAttrGroup(ids=["Concrete"], attributes={"a": 7.0, "b": 3.5}),
            ],
        )

        result = create_material_prim_dict(
            material_cfg, BldgMaterial, BldgMaterialContainer
        )

        assert isinstance(result, Success)
        concrete = result.value.materials["Concrete"]
        assert concrete.a == pytest.approx(7.0)
        assert concrete.b == pytest.approx(3.5)
    finally:
        os.unlink(main_asset_path)


def test_create_material_prim_dict_invalid_main_asset() -> None:
    """Test create_material_prim_dict with non-existent main asset."""
    material_cfg = SimConfigMaterial(
        default="/nonexistent/path.json",
        calibration=MaterialCalibrationConfig(),
        update=[],
    )

    result = create_material_prim_dict(
        material_cfg, BldgMaterial, BldgMaterialContainer
    )
    assert isinstance(result, Failure)


def test_create_material_prim_dict_invalid_calibration_asset() -> None:
    """Test create_material_prim_dict with non-existent calibration asset."""
    main_asset_data = {"Concrete": {"a": {"value": 5.31}, "id": {"value": 1}}}
    main_asset_path = _create_temp_json_file(main_asset_data)

    try:
        material_cfg = SimConfigMaterial(
            default=main_asset_path,
            calibration=MaterialCalibrationConfig(
                definition=["/nonexistent/calibration.json"],
            ),
            update=[],
        )

        result = create_material_prim_dict(
            material_cfg, BldgMaterial, BldgMaterialContainer
        )
        assert isinstance(result, Failure)
    finally:
        os.unlink(main_asset_path)


def test_create_material_prim_dict_update_unknown_material() -> None:
    """Test create_material_prim_dict with update for non-existent material."""
    main_asset_data = {"Concrete": {"a": {"value": 5.31}, "id": {"value": 1}}}
    main_asset_path = _create_temp_json_file(main_asset_data)

    try:
        material_cfg = SimConfigMaterial(
            default=main_asset_path,
            calibration=MaterialCalibrationConfig(),
            update=[
                UpdateAttrGroup(ids=["NonExistent"], attributes={"a": 7.0}),
            ],
        )

        result = create_material_prim_dict(
            material_cfg, BldgMaterial, BldgMaterialContainer
        )
        assert isinstance(result, Failure)
    finally:
        os.unlink(main_asset_path)


# ============================================================================
# Assignment files: ordered list, the later file wins
# ============================================================================


STANDARD_NAMES_DATA: Dict[str, object] = {
    "concrete": {"a": 5.24},
    "brick": {"a": 3.91},
    "glass": {"a": 6.31},
}


def _assignment_result(
    assignment_data: List[Dict[str, str]],
) -> Result[BldgMaterialContainer]:
    """Run create_material_prim_dict with the given assignment files, in order."""
    main_asset_path = _create_temp_json_file(STANDARD_NAMES_DATA)
    assignment_paths = [_create_temp_json_file(data) for data in assignment_data]
    try:
        material_cfg = SimConfigMaterial(
            default=main_asset_path,
            calibration=MaterialCalibrationConfig(assignment=assignment_paths),
            update=[],
        )
        return create_material_prim_dict(
            material_cfg, BldgMaterial, BldgMaterialContainer
        )
    finally:
        os.unlink(main_asset_path)
        for path in assignment_paths:
            os.unlink(path)


def test_assignment_single_file_is_unchanged() -> None:
    """One file gives the same hash -> id mapping as before the list support.

    Ids are positions in the default file: concrete 0, brick 1, glass 2.
    """
    result = _assignment_result(
        [
            {
                "11": "brick",
                "12": "glass",
                "13": "concrete",
                "18446744073709551615": "brick",
            }
        ]
    )
    assert isinstance(result, Success)
    assert result.value.assignments == {
        11: 1,
        12: 2,
        13: 0,
        18446744073709551615: 1,
    }


def test_assignment_no_file_gives_empty_mapping() -> None:
    """No assignment file: every triangle is left to the fallback material."""
    result = _assignment_result([])
    assert isinstance(result, Success)
    assert not result.value.assignments


def test_assignment_later_file_wins(caplog: pytest.LogCaptureFixture) -> None:
    """Two files sharing a hash: the later file's material is used."""
    caplog.set_level(logging.INFO)
    result = _assignment_result(
        [
            {"11": "brick", "12": "brick", "13": "glass"},
            {"12": "glass", "14": "concrete"},
        ]
    )
    assert isinstance(result, Success)
    assert result.value.assignments == {11: 1, 12: 2, 13: 2, 14: 0}

    lines = [
        r.getMessage()
        for r in caplog.records
        if "assignment files, applied in list order" in r.getMessage()
    ]
    assert len(lines) == 1
    assert lines[0].startswith("sim.Materials assignment files")
    assert "(3 entries)" in lines[0]
    assert "(2 entries)" in lines[0]
    assert "Hashes overridden by a later file: 1, hashes assigned: 4." in lines[0]


def test_assignment_order_decides() -> None:
    """Swapping the files swaps the winner for the shared hash."""
    first = {"12": "brick"}
    second = {"12": "glass"}
    forward = _assignment_result([first, second])
    backward = _assignment_result([second, first])
    assert isinstance(forward, Success) and isinstance(backward, Success)
    assert forward.value.assignments == {12: 2}
    assert backward.value.assignments == {12: 1}


@pytest.mark.parametrize("bad_file_index", [0, 1])
def test_assignment_unknown_name_is_an_error(bad_file_index: int) -> None:
    """An unknown material name fails the load, in any file of the list."""
    files: List[Dict[str, str]] = [{"11": "brick"}, {"12": "glass"}]
    files[bad_file_index] = {"13": "not_a_material"}
    result = _assignment_result(files)
    assert isinstance(result, Failure)


def test_vegetation_assignment_later_file_wins(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """sim.VegetationMaterials reads its assignment list with the same rule."""
    caplog.set_level(logging.INFO)
    main_asset_path = _create_temp_json_file(
        {"tree_a": {"A": 0.25}, "tree_b": {"A": 0.5}}
    )
    assignment_paths = [
        _create_temp_json_file({"7": "tree_a", "8": "tree_a"}),
        _create_temp_json_file({"8": "tree_b"}),
    ]
    try:
        material_cfg = SimConfigMaterial(
            default=main_asset_path,
            calibration=MaterialCalibrationConfig(assignment=assignment_paths),
            update=[],
        )
        result = create_material_prim_dict(
            material_cfg, VegetationMaterial, VegetationMaterialContainer
        )
    finally:
        os.unlink(main_asset_path)
        for path in assignment_paths:
            os.unlink(path)

    assert isinstance(result, Success)
    assert result.value.assignments == {7: 0, 8: 1}
    assert any(
        r.getMessage().startswith("sim.VegetationMaterials assignment files")
        for r in caplog.records
    )


# ============================================================================
# Definition files: ids are load-order positions, a reused name keeps its id
# ============================================================================


def _definition_result(
    default_data: Dict[str, object],
    definition_data: List[Dict[str, object]],
    assignment_data: List[Dict[str, str]],
) -> Result[BldgMaterialContainer]:
    """Run create_material_prim_dict over a default file and definition files."""
    default_path = _create_temp_json_file(default_data)
    definition_paths = [_create_temp_json_file(data) for data in definition_data]
    assignment_paths = [_create_temp_json_file(data) for data in assignment_data]
    try:
        material_cfg = SimConfigMaterial(
            default=default_path,
            calibration=MaterialCalibrationConfig(
                definition=definition_paths, assignment=assignment_paths
            ),
            update=[],
        )
        return create_material_prim_dict(
            material_cfg, BldgMaterial, BldgMaterialContainer
        )
    finally:
        os.unlink(default_path)
        for path in definition_paths + assignment_paths:
            os.unlink(path)


def _ids(container: BldgMaterialContainer) -> Dict[str, int]:
    """Return name -> id, in the container's order."""
    return {name: material.id for name, material in container.materials.items()}


def test_definition_ids_of_a_single_file_are_unchanged() -> None:
    """One file: each id is the material's position in the file."""
    result = _definition_result(STANDARD_NAMES_DATA, [], [])
    assert isinstance(result, Success)
    assert list(_ids(result.value).items()) == [
        ("concrete", 0),
        ("brick", 1),
        ("glass", 2),
    ]


def test_definition_ids_of_files_without_shared_names_are_unchanged() -> None:
    """Files that share no name: ids and order are the load-order positions."""
    result = _definition_result(
        STANDARD_NAMES_DATA,
        [{"metal": {"a": 1.0}, "wood": {"a": 1.99}}, {"tile": {"a": 4.0}}],
        [],
    )
    assert isinstance(result, Success)
    assert list(_ids(result.value).items()) == [
        ("concrete", 0),
        ("brick", 1),
        ("glass", 2),
        ("metal", 3),
        ("wood", 4),
        ("tile", 5),
    ]


def test_definition_reused_name_replaces_the_earlier_one_under_its_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A later file that defines a name again replaces it and keeps its id.

    Before, the later file's ids started at the count of distinct names
    loaded so far, so a reused name moved to a new id and the next file's
    first material took an id already in use (here wood and metal both 4),
    which the material map build refuses.
    """
    caplog.set_level(logging.INFO)
    result = _definition_result(
        STANDARD_NAMES_DATA,
        [{"brick": {"a": 9.0}, "metal": {"a": 1.0}}, {"wood": {"a": 1.99}}],
        [{"11": "brick", "12": "wood"}],
    )
    assert isinstance(result, Success)
    container = result.value
    assert list(_ids(container).items()) == [
        ("concrete", 0),
        ("brick", 1),
        ("glass", 2),
        ("metal", 3),
        ("wood", 4),
    ]
    assert container.materials["brick"].a == pytest.approx(9.0)
    assert container.assignments == {11: 1, 12: 4}

    material_map = build_material_map(container.materials)
    assert isinstance(material_map, Success)
    assert material_map.value["brick"][0] == 1
    assert material_map.value["brick"][1].a == pytest.approx(9.0)

    lines = [r.getMessage() for r in caplog.records if "redefines" in r.getMessage()]
    assert len(lines) == 1
    assert lines[0].startswith("sim.Materials definition file ")
    assert lines[0].endswith(
        "redefines 1 material(s) of an earlier file, each under its earlier "
        "id: brick."
    )


def test_vegetation_definition_reused_name_keeps_its_id() -> None:
    """sim.VegetationMaterials merges its definition files with the same rule."""
    default_path = _create_temp_json_file({"tree_a": {"A": 0.25}, "tree_b": {"A": 0.5}})
    definition_path = _create_temp_json_file(
        {"tree_b": {"A": 0.75}, "tree_c": {"A": 0.3}}
    )
    try:
        result = create_material_prim_dict(
            SimConfigMaterial(
                default=default_path,
                calibration=MaterialCalibrationConfig(definition=[definition_path]),
                update=[],
            ),
            VegetationMaterial,
            VegetationMaterialContainer,
        )
    finally:
        os.unlink(default_path)
        os.unlink(definition_path)

    assert isinstance(result, Success)
    materials = result.value.materials
    assert {name: m.id for name, m in materials.items()} == {
        "tree_a": 0,
        "tree_b": 1,
        "tree_c": 2,
    }
    assert materials["tree_b"].A == pytest.approx(0.75)

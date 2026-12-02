# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test update_prim_attr_impl functionality."""

from dataclasses import dataclass
from typing import List, Union, Dict, Any, TypeAlias, Tuple
import pytest
from pxr import Usd, Sdf
from aodt.stage.update_prim_attr import (
    construct_config_update_attr,
    ConfigUpdateAttr,
    _get_prims_to_update,
    _is_ru_du_compatible,
)


@dataclass
class ConfigUpdateAttrTestCase:
    """Test case for construct_config_update_attr function."""

    len_of_list_of_dict: int
    keys_in_dict: List[str]
    ids: Union[List[int], List[str]]
    attributes: Dict[Union[int, str], Union[int, float, bool, str]]
    expected_return_code: int


TEST_CASES_CONSTRUCT_CONFIG_UPDATE_ATTR = [
    ConfigUpdateAttrTestCase(
        len_of_list_of_dict=1,
        keys_in_dict=["ids", "attributes"],
        ids=[1, 2, 5],  # int ids
        attributes={
            "test_attr_float": 31.0,
            "test_attr_int": 1,
            "test_attr_bool": True,
            "test_attr_str": "test_str",
        },
        expected_return_code=0,
    ),
    ConfigUpdateAttrTestCase(
        len_of_list_of_dict=2,  # test multiple dicts
        keys_in_dict=["ids", "attributes"],
        ids=[1, 2, 5],  # int ids
        attributes={
            "test_attr_float": 31.0,
            "test_attr_int": 1,
            "test_attr_bool": True,
            "test_attr_str": "test_str",
        },
        expected_return_code=0,
    ),
    ConfigUpdateAttrTestCase(
        len_of_list_of_dict=1,
        keys_in_dict=["ids", "attributes"],
        ids=["id_1", "id_2", "id_5"],  # str ids
        attributes={
            "test_attr_float": 31.0,
            "test_attr_int": 1,
            "test_attr_bool": True,
            "test_attr_str": "test_str",
        },
        expected_return_code=0,
    ),
    ConfigUpdateAttrTestCase(
        len_of_list_of_dict=1,
        keys_in_dict=["ids", "attributes"],
        ids=["id_1", "id_2", "id_5"],  # str ids
        attributes={
            "test_attr_float": 31.0,
            "test_attr_int": 1,
            "test_attr_bool": True,
            "test_attr_str": "test_str",
        },
        expected_return_code=0,
    ),
    ConfigUpdateAttrTestCase(
        len_of_list_of_dict=1,
        keys_in_dict=["ids", "attribute"],  # wrong key name to test typo
        ids=["id_1", "id_2", "id_5"],
        attributes={
            "test_attr_float": 31.0,
            "test_attr_int": 1,
            "test_attr_bool": True,
            "test_attr_str": "test_str",
        },
        expected_return_code=-1,
    ),
    ConfigUpdateAttrTestCase(
        len_of_list_of_dict=1,
        keys_in_dict=[
            "ids",
            "attributes",
            "wrong_key",
        ],  # raise error for additional keys
        ids=["id_1", "id_2", "id_5"],
        attributes={
            "test_attr_float": 31.0,
            "test_attr_int": 1,
            "test_attr_bool": True,
            "test_attr_str": "test_str",
        },
        expected_return_code=-1,
    ),
    ConfigUpdateAttrTestCase(
        len_of_list_of_dict=1,
        keys_in_dict=["attributes"],  # handling empty ids
        ids=[],
        attributes={
            "test_attr_float": 31.0,
            "test_attr_int": 1,
            "test_attr_bool": True,
            "test_attr_str": "test_str",
        },
        expected_return_code=0,
    ),
    ConfigUpdateAttrTestCase(
        len_of_list_of_dict=0,  # update is not a list
        keys_in_dict=["ids", "attributes"],
        ids=[],
        attributes={
            "test_attr_float": 31.0,
            "test_attr_int": 1,
            "test_attr_bool": True,
            "test_attr_str": "test_str",
        },
        expected_return_code=-1,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_CONSTRUCT_CONFIG_UPDATE_ATTR,
    ids=[
        f"{tc.len_of_list_of_dict} {tc.keys_in_dict} {tc.ids} {tc.attributes}"
        for tc in TEST_CASES_CONSTRUCT_CONFIG_UPDATE_ATTR
    ],
)
def test_construct_config_update_attr(test_case: ConfigUpdateAttrTestCase) -> None:
    """Test the construct_config_update_attr function for various types of input data."""
    # input_data_for_function: List[Dict[str, Any]] | Dict[str, Any]  # type: ignore[explicit-any]

    if test_case.len_of_list_of_dict > 0:
        list_of_dicts = []
        for _ in range(test_case.len_of_list_of_dict):
            dict_element: Dict[str, Any] = {}  # type: ignore[explicit-any]
            for key in test_case.keys_in_dict:
                if key == "ids":
                    dict_element["ids"] = test_case.ids
                elif key == "attributes":
                    # This is Dict[Union[int, str], Union[int, float, bool, str]]
                    dict_element["attributes"] = test_case.attributes
                else:
                    # For testing unexpected keys or malformed structures
                    dict_element[key] = "val_for_non_existing_key"  # A raw string value
            list_of_dicts.append(dict_element)
        input_data_for_function = list_of_dicts
    else:
        # This case is to test when the input is not a list
        input_data_for_function = test_case.attributes  # type: ignore[assignment]

    ret_list_of_config_update_attr = construct_config_update_attr(
        input_data_for_function
    )

    if test_case.expected_return_code == 0:
        assert ret_list_of_config_update_attr is not None
        assert len(ret_list_of_config_update_attr) == test_case.len_of_list_of_dict
        for item in ret_list_of_config_update_attr:
            assert isinstance(item, ConfigUpdateAttr)
            if "ids" in test_case.keys_in_dict:
                assert item.ids == test_case.ids
            if "attributes" in test_case.keys_in_dict:
                assert item.attributes == test_case.attributes

    else:
        assert ret_list_of_config_update_attr is None


@dataclass
class GetPrimsToUpdateTestCase:
    """Test case for _get_prims_to_update function."""

    prim_folder: str
    prim_to_add: Union[List[str], List[int]]
    target_ids: Union[List[str], List[int]]
    expected_prim_paths: List[str]


TEST_CASES_GET_PRIMS_TO_UPDATE = [
    GetPrimsToUpdateTestCase(
        prim_folder="/Scenario",
        prim_to_add=[],
        target_ids=[11],
        expected_prim_paths=["/Scenario"],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/RUs",
        prim_to_add=[1, 2, 3, 4, 5],
        target_ids=[1, 3, 5],
        expected_prim_paths=["/RUs/ru_0001", "/RUs/ru_0003", "/RUs/ru_0005"],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/UEs",
        prim_to_add=[1, 2, 3, 4, 5],
        target_ids=["*"],
        expected_prim_paths=[
            "/UEs/ue_0001",
            "/UEs/ue_0002",
            "/UEs/ue_0003",
            "/UEs/ue_0004",
            "/UEs/ue_0005",
        ],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/DUs",
        prim_to_add=[1, 2, 3, 4, 5],
        target_ids=[1, 2, 4],
        expected_prim_paths=["/DUs/du_0001", "/DUs/du_0002", "/DUs/du_0004"],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/Panels",
        prim_to_add=[1, 2],
        target_ids=["*"],
        expected_prim_paths=["/Panels/panel_01", "/Panels/panel_02"],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/Panels",
        prim_to_add=[1, 2],
        target_ids=[2],
        expected_prim_paths=["/Panels/panel_02"],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/Materials",
        prim_to_add=["concrete", "glass", "metal"],
        target_ids=["concrete", "glass"],
        expected_prim_paths=["/Materials/concrete", "/Materials/glass"],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/Materials",
        prim_to_add=["concrete", "glass", "metal"],
        target_ids=["*"],
        expected_prim_paths=[
            "/Materials/concrete",
            "/Materials/glass",
            "/Materials/metal",
        ],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/World/buildings",
        prim_to_add=[4, 5, 11, 12],
        target_ids=["*"],
        expected_prim_paths=[
            "/World/buildings/building_04",
            "/World/buildings/building_05",
            "/World/buildings/building_11",
            "/World/buildings/building_12",
        ],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/World/buildings",
        prim_to_add=[4, 5, 11, 12],
        target_ids=["building_04", "building_05"],
        expected_prim_paths=[
            "/World/buildings/building_04",
            "/World/buildings/building_05",
        ],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/World/buildings/exterior",
        prim_to_add=[4, 5, 11, 12],
        target_ids=["building_04", "building_05"],
        expected_prim_paths=[
            "/World/buildings/exterior/building_04",
            "/World/buildings/exterior/building_05",
        ],
    ),
    GetPrimsToUpdateTestCase(
        prim_folder="/World/buildings/interior",
        prim_to_add=[4, 5, 11, 12],
        target_ids=["building_04", "building_05"],
        expected_prim_paths=[
            "/World/buildings/interior/building_04",
            "/World/buildings/interior/building_05",
        ],
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_GET_PRIMS_TO_UPDATE,
    ids=[
        f"{tc.prim_folder} {tc.prim_to_add} {tc.target_ids}"
        for tc in TEST_CASES_GET_PRIMS_TO_UPDATE
    ],
)
def test_get_prims_to_update(test_case: GetPrimsToUpdateTestCase) -> None:
    """Test the _get_prims_to_update function."""
    stage = Usd.Stage.CreateInMemory()

    attrs: Dict[str, Tuple[Sdf.ValueTypeNames, float | int | bool]] = {}

    if len(test_case.prim_to_add) == 0:
        stage.DefinePrim(test_case.prim_folder)
    else:
        for prim_id in test_case.prim_to_add:
            if test_case.prim_folder.startswith("/World/buildings"):
                prim_name = f"building_{prim_id:02d}"
                attrs = {
                    "AerialRFMesh": (Sdf.ValueTypeNames.Bool, True),
                }
            elif test_case.prim_folder == "/Materials":
                prim_name = str(prim_id)
                attrs = {
                    "k_xpol": (Sdf.ValueTypeNames.Float, 0.1),
                    "exponent_alpha_r": (Sdf.ValueTypeNames.Float, 0.5),
                    "scattering_coeff": (Sdf.ValueTypeNames.UInt, 1),
                }
            elif test_case.prim_folder == "/Panels":
                prim_name = f"panel_{prim_id:02d}"
                attrs = {}
            else:
                prim_name = (
                    f"{test_case.prim_folder.strip('/')[:-1].lower()}_{prim_id:04d}"
                )
                attrs = {}

            if test_case.prim_folder in [
                "/World/buildings",
                "/World/buildings/exterior",
                "/World/buildings/interior",
            ]:
                prim_type = "Mesh"
            else:
                prim_type = "Xform"

            prim = stage.DefinePrim(f"{test_case.prim_folder}/{prim_name}", prim_type)
            for attr_name, (attr_type, attr_value) in attrs.items():
                prim.CreateAttribute(attr_name, attr_type, True).Set(attr_value)

    prims = _get_prims_to_update(stage, test_case.prim_folder, test_case.target_ids)

    assert len(prims) == len(test_case.expected_prim_paths)
    assert set(prim.GetPath().pathString for prim in prims) == set(
        test_case.expected_prim_paths
    )


FC = 3600.0  # Carrier frequency in MHz
N_ANT = 8  # Number of antennas

SdfValue: TypeAlias = Union[int, str, float, List[str]]
DictCompatibleTest: TypeAlias = Dict[str, Tuple[Sdf.ValueTypeNames, SdfValue]]

NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST: DictCompatibleTest = {
    "aerial:gnb:du_id": (Sdf.ValueTypeNames.Int, 1),
    "aerial:gnb:height": (Sdf.ValueTypeNames.Float, 2.0),
    "aerial:gnb:panel_type": (Sdf.ValueTypeNames.String, "panel_01"),
    "aerial:gnb:carrier_freq": (Sdf.ValueTypeNames.Float, FC),
}
NORMAL_DU_CONFIG_FOR_COMPATIBILITY_TEST: DictCompatibleTest = {
    "aerial:du:reference_freq": (Sdf.ValueTypeNames.Float, FC),
    "aerial:du:num_antennas": (Sdf.ValueTypeNames.Int, N_ANT),
}

NORMAL_PANEL_CONFIG_FOR_COMPATIBILITY_TEST: DictCompatibleTest = {
    "aerial:panel:num_vertical_elements": (Sdf.ValueTypeNames.Int, 2),
    "aerial:panel:num_horizontal_elements": (Sdf.ValueTypeNames.Int, 2),
    "aerial:panel:dual_polarized": (Sdf.ValueTypeNames.Int, 2),
    "aerial:panel:reference_freq": (Sdf.ValueTypeNames.Float, FC),
    "aerial:panel:antenna_elements": (
        Sdf.ValueTypeNames.StringArray,
        N_ANT * ["isotropic"],
    ),
}


@dataclass
class IsRuDuCompatibleTestCase:
    """Test case for _is_ru_du_compatible function."""

    name: str
    ru_1_config: DictCompatibleTest
    ru_2_config: DictCompatibleTest
    du_config: DictCompatibleTest
    panel_config: DictCompatibleTest
    expected_result: bool


TEST_CASES_IS_RU_DU_COMPATIBLE = [
    IsRuDuCompatibleTestCase(
        name="normal",
        ru_1_config=NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST,
        ru_2_config=NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST,
        du_config=NORMAL_DU_CONFIG_FOR_COMPATIBILITY_TEST,
        panel_config=NORMAL_PANEL_CONFIG_FOR_COMPATIBILITY_TEST,
        expected_result=True,
    ),
    IsRuDuCompatibleTestCase(
        name="ru_1 has non-existent du_id",
        ru_1_config={
            **NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST,
            "aerial:gnb:du_id": (Sdf.ValueTypeNames.Int, 9999),  # Non-existent DU ID
        },
        ru_2_config=NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST,
        du_config=NORMAL_DU_CONFIG_FOR_COMPATIBILITY_TEST,
        panel_config=NORMAL_PANEL_CONFIG_FOR_COMPATIBILITY_TEST,
        expected_result=False,
    ),
    IsRuDuCompatibleTestCase(
        name="ru_2 has incompatible carrier frequency",
        ru_1_config=NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST,
        ru_2_config={
            **NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST,
            "aerial:gnb:carrier_freq": (
                Sdf.ValueTypeNames.Float,
                FC + 100.0,
            ),  # Different frequency
        },
        du_config=NORMAL_DU_CONFIG_FOR_COMPATIBILITY_TEST,
        panel_config=NORMAL_PANEL_CONFIG_FOR_COMPATIBILITY_TEST,
        expected_result=False,
    ),
    IsRuDuCompatibleTestCase(
        name="du has incompatible reference frequency",
        ru_1_config=NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST,
        ru_2_config=NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST,
        du_config={
            **NORMAL_DU_CONFIG_FOR_COMPATIBILITY_TEST,
            "aerial:du:reference_freq": (
                Sdf.ValueTypeNames.Float,
                FC + 100.0,
            ),  # Different frequency
        },
        panel_config=NORMAL_PANEL_CONFIG_FOR_COMPATIBILITY_TEST,
        expected_result=False,
    ),
    IsRuDuCompatibleTestCase(
        name="panel_01 has incompatible number of vertical elements",
        ru_1_config=NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST,
        ru_2_config=NORMAL_RU_CONFIG_FOR_COMPATIBILITY_TEST,
        du_config=NORMAL_DU_CONFIG_FOR_COMPATIBILITY_TEST,
        panel_config={
            "aerial:panel:num_vertical_elements": (Sdf.ValueTypeNames.Int, 1),
            "aerial:panel:num_horizontal_elements": (Sdf.ValueTypeNames.Int, 2),
            "aerial:panel:dual_polarized": (Sdf.ValueTypeNames.Int, 2),
            "aerial:panel:antenna_elements": (
                Sdf.ValueTypeNames.StringArray,
                ["isotropic" for _ in range(4)],
            ),
        },
        expected_result=False,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_IS_RU_DU_COMPATIBLE,
    ids=[tc.name for tc in TEST_CASES_IS_RU_DU_COMPATIBLE],
)
def test_is_ru_du_compatible(test_case: IsRuDuCompatibleTestCase) -> None:
    """Test the _is_ru_du_compatible function."""
    stage: Usd.Stage = Usd.Stage.CreateInMemory()
    ru_1_prim = stage.DefinePrim("/RUs/ru_0001", "xform")
    for key, (value_type, value) in test_case.ru_1_config.items():
        ru_1_prim.CreateAttribute(key, value_type, True).Set(value)

    ru_2_prim = stage.DefinePrim("/RUs/ru_0002", "xform")
    for key, (value_type, value) in test_case.ru_2_config.items():
        ru_2_prim.CreateAttribute(key, value_type, True).Set(value)

    du_prim = stage.DefinePrim("/DUs/du_0001", "xform")
    for key, (value_type, value) in test_case.du_config.items():
        du_prim.CreateAttribute(key, value_type, True).Set(value)

    panel_prim = stage.DefinePrim("/Panels/panel_01", "scope")
    for key, (value_type, value) in test_case.panel_config.items():
        panel_prim.CreateAttribute(key, value_type, True).Set(value)

    result = _is_ru_du_compatible(stage=stage)
    assert result == test_case.expected_result

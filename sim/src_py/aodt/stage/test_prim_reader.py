# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test prim reader functionality."""

from dataclasses import dataclass
from pathlib import Path
import pytest
from pxr import Usd, Sdf
from aodt.stage.prim_reader import (
    recursively_collect_prim_by_rule,
    save_prim_to_usda,
    create_prim_in_stage_from_usda,
)


def test_recursively_collect_prim_by_rule() -> None:
    """Test the recursively_collect_prim_by_rule function."""
    stage = Usd.Stage.CreateInMemory()
    building_prim_paths = [
        "/World/buildings/level_11/level_21",
        "/World/buildings/level_11/level_22",
        "/World/buildings/level_12/level_21/level_31",
        "/World/buildings/level_12/level_21/level_32",
        "/World/buildings/level_12/level_22/level_31",
        "/World/buildings/level_12/level_22/level_32",
    ]
    for prim_path in building_prim_paths:
        prim = stage.DefinePrim(prim_path)
        prim.CreateAttribute("AerialRFMesh", Sdf.ValueTypeNames.Bool)

    material_prim_paths = [
        "/Materials/material_1",
        "/Materials/standard/material_2",
        "/Materials/special/material_3",
    ]
    for prim_path in material_prim_paths:
        prim = stage.DefinePrim(prim_path)
        prim.CreateAttribute("exponent_alpha_r", Sdf.ValueTypeNames.Float)
        prim.CreateAttribute("primvars:MaterialTag", Sdf.ValueTypeNames.String)

    building_prim = stage.GetPrimAtPath("/World/buildings")
    material_prim = stage.GetPrimAtPath("/Materials")
    building_prims = recursively_collect_prim_by_rule(
        building_prim, lambda prim: prim.HasAttribute("AerialRFMesh")
    )
    assert building_prims
    building_prim_paths_res = [prim.GetPath().pathString for prim in building_prims]
    assert set(building_prim_paths_res) == set(building_prim_paths)

    material_prims = recursively_collect_prim_by_rule(
        material_prim,
        lambda prim: prim.HasAttribute("exponent_alpha_r")
        and prim.HasAttribute("primvars:MaterialTag"),
    )
    assert material_prims
    material_prim_paths_res = [prim.GetPath().pathString for prim in material_prims]
    assert set(material_prim_paths_res) == set(material_prim_paths)


@dataclass
class CreatePrimFromUsdaTestCase:
    """Test case for create_prim_in_stage_from_usda."""

    prim_path: str
    asset_path: str
    expected_return: int


TEST_CASES_CREATE_PRIM_FROM_USDA = [
    CreatePrimFromUsdaTestCase(
        prim_path="/UEs/ue_0002", asset_path="tmp_ue.usda", expected_return=0
    ),
    CreatePrimFromUsdaTestCase(
        prim_path="", asset_path="tmp_ue.usda", expected_return=-1
    ),
    CreatePrimFromUsdaTestCase(
        prim_path="/UEs/ue_0002", asset_path="tmp_ue.usd", expected_return=-1
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_CREATE_PRIM_FROM_USDA,
    ids=[
        tc.prim_path if tc.prim_path else "empty_prim_path"
        for tc in TEST_CASES_CREATE_PRIM_FROM_USDA
    ],
)
def test_create_prim_from_usda(
    test_case: CreatePrimFromUsdaTestCase, tmp_path: Path
) -> None:
    """Test create_prim_in_stage_from_usda."""
    stage = Usd.Stage.CreateInMemory()

    prim_name_in_usda = "ue_template"
    attrs_to_save = {"test_attr": (Sdf.ValueTypeNames.Int, False, 123)}
    asset_file = tmp_path / f"{test_case.asset_path}"
    asset_path_str = str(asset_file)

    if test_case.expected_return == 0:
        save_prim_to_usda(
            prim_name=prim_name_in_usda,
            prim_type="Capsule",
            attrs=attrs_to_save,
            asset_path=asset_path_str,
        )

    created_prim = create_prim_in_stage_from_usda(
        stage=stage, prim_path=test_case.prim_path, asset_path=asset_path_str
    )

    if test_case.expected_return == 0:
        assert created_prim is not None
        assert created_prim.GetPath() == test_case.prim_path
        assert created_prim.HasAttribute("test_attr")
        assert (
            created_prim.GetAttribute("test_attr").Get()
            == attrs_to_save["test_attr"][-1]
        )
    else:
        assert created_prim is None

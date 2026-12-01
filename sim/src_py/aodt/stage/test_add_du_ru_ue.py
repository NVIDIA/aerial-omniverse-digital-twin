# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test add_du_ru_ue_impl functionality."""

from dataclasses import dataclass
from typing import Any, List, Union
from pathlib import Path
import pytest
from pxr import Usd, Gf, Sdf, UsdGeom
from mobility_model.utils import CoordinateTransformer
from aodt.stage.add_du_ru_ue import (
    ConfigAddDuRuUe,
    ConfigPositions,
    construct_config_add_du_ru_ue,
    _set_prim_id,
    _get_template_prim,
    _remove_prims,
    _set_prim_translate,
    _set_ue_waypoints,
    _create_prim_in_stage_from_template,
    normalize_config_positions_to_cartesian,
)
from aodt.stage.world_reader import (
    CartesianPoint,
    GeoPoint,
)
from aodt.stage.prim_reader import save_prim_to_usda


@dataclass
class ConstructConfigAddDuRuUeTestCase:  # type: ignore[explicit-any]
    """Test case for construct_config_add_du_ru_ue."""

    name: str
    folder: str
    len_list: int
    waypoints: Any  # type: ignore[explicit-any]
    position: Any  # type: ignore[explicit-any]
    delete_ids: Union[List[int], List[str]]
    expected_return_code: int


TEST_CASES_CONSTRUCT_CONFIG_ADD_DU_RU_UE = [
    ConstructConfigAddDuRuUeTestCase(
        name="normal_cartesian_ue",
        folder="/UEs",
        len_list=3,
        waypoints=[{"x": 4.0, "y": 3.0, "z": 2.0}, {"x": 1.0, "y": 7.0, "z": 6.0}],
        position=[0.0, 0.0, 0.0],
        delete_ids=[1, 2, 3],
        expected_return_code=0,
    ),
    ConstructConfigAddDuRuUeTestCase(
        name="normal_geo_ue",
        folder="/UEs",
        len_list=3,
        waypoints=[{"lat": 6.0, "lon": 4.3}, {"lat": 7.2, "lon": 7.1}],
        position=[0.0, 0.0, 0.0],
        delete_ids=[1, 2, 3],
        expected_return_code=0,
    ),
    ConstructConfigAddDuRuUeTestCase(
        name="normal_cartesian_ru",
        folder="/RUs",
        len_list=3,
        waypoints=[{"x": 4.0, "y": 3.0, "z": 2.0}, {"x": 1.0, "y": 7.0, "z": 6.0}],
        position={"x": 4.0, "y": 3.0, "z": 2.0},
        delete_ids=[1, 2, 3],
        expected_return_code=0,
    ),
    ConstructConfigAddDuRuUeTestCase(
        name="normal_geo_ru",
        folder="/RUs",
        len_list=3,
        waypoints=[],
        position={"lat": 6.0, "lon": 4.3},
        delete_ids=[1, 2, 3],
        expected_return_code=0,
    ),
    ConstructConfigAddDuRuUeTestCase(
        name="wrong_waypoints_type_dict",
        folder="/UEs",
        len_list=3,
        waypoints={"lat": 6.0, "lon": 4.3},
        position=[0.0, 0.0, 0.0],
        delete_ids=[1, 2, 3],
        expected_return_code=-1,
    ),
    ConstructConfigAddDuRuUeTestCase(
        name="wrong_waypoints_type_list_of_hybrid",
        folder="/UEs",
        len_list=3,
        waypoints=[{"lat": 6.0, "lon": 4.3}, [0.0, 0.0, 0.0]],
        position=[0.0, 0.0, 0.0],
        delete_ids=[1, 2, 3],
        expected_return_code=-1,
    ),
    ConstructConfigAddDuRuUeTestCase(
        name="wrong_position_type_list",
        folder="/UEs",
        len_list=3,
        waypoints={"lat": 6.0, "lon": 4.3},
        position=[{"lat": 6.0, "lon": 4.3}],
        delete_ids=[1, 2, 3],
        expected_return_code=-1,
    ),
    ConstructConfigAddDuRuUeTestCase(
        name="normal_cartesian_len1_no_delete",
        folder="/UEs",
        len_list=1,
        waypoints=[{"x": 2.0, "y": 4.5, "z": 3.0}],
        position=[],
        delete_ids=[],
        expected_return_code=0,
    ),
    ConstructConfigAddDuRuUeTestCase(
        name="waypoints_wrong_dict_keys",
        folder="/UEs",
        len_list=2,
        waypoints=[{"x": 4.0, "ss": 7.0}],
        position=[0.0, 0.0, 0.0],
        delete_ids=[1, 2],
        expected_return_code=-1,
    ),
    ConstructConfigAddDuRuUeTestCase(
        name="position_wrong_dict_keys",
        folder="/RUs",
        len_list=2,
        waypoints=[{"x": 4.0, "y": 7.0, "z": 3.0}],
        position={"x": 4.0, "ss": 7.0},
        delete_ids=[1, 2],
        expected_return_code=-1,
    ),
    ConstructConfigAddDuRuUeTestCase(
        name="normal_empty_add_section",
        folder="/RUs",
        len_list=0,
        waypoints=[],
        position=[],
        delete_ids=[],
        expected_return_code=0,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_CONSTRUCT_CONFIG_ADD_DU_RU_UE,
    ids=[f"{tc.name}" for tc in TEST_CASES_CONSTRUCT_CONFIG_ADD_DU_RU_UE],
)
def test_construct_config_add_du_ru_ue(
    test_case: ConstructConfigAddDuRuUeTestCase,
) -> None:
    """Test construct_config_add_du_ru_ue."""
    input_list_of_dict_for_add = []
    for idx in range(test_case.len_list):  # add 3 elements to the list
        input_list_of_dict_for_add.append(
            {
                "id": idx,
                "waypoints": test_case.waypoints,
                "position": test_case.position,
            }
        )

    ret_config_add_du_ru_ue = construct_config_add_du_ru_ue(
        list_of_dict_for_add=input_list_of_dict_for_add,
        asset_path="",
        delete_ids=test_case.delete_ids,
        folder=test_case.folder,
    )
    if test_case.expected_return_code == 0:
        assert ret_config_add_du_ru_ue is not None
        assert ret_config_add_du_ru_ue.active == bool(input_list_of_dict_for_add)
    else:
        assert ret_config_add_du_ru_ue is None


@dataclass
class SetPrimIdTestCase:
    """Test case for _set_prim_id."""

    prim_path: str
    prim_id: int
    attr: str
    expected_return: int


TEST_CASES_SET_PRIM_ID = [
    SetPrimIdTestCase(
        prim_path="/UEs/ue_0004", prim_id=4, attr="aerial:ue:user_id", expected_return=0
    ),
    SetPrimIdTestCase(  # test automatically create attribute
        prim_path="/UEs/ue_0001",
        prim_id=1,
        attr="aerial:ue:radiated_power",
        expected_return=0,
    ),
    SetPrimIdTestCase(
        prim_path="/RUs/ru_0011",
        prim_id=11,
        attr="aerial:gnb:cell_id",
        expected_return=0,
    ),
    SetPrimIdTestCase(
        prim_path="/DUs/du_0012", prim_id=12, attr="aerial:du:id", expected_return=0
    ),
    SetPrimIdTestCase(  # test error case with wrong prim path
        prim_path="/Panels/panel_01",
        prim_id=13,
        attr="aerial:ue:user_id",
        expected_return=-1,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_SET_PRIM_ID,
    ids=[tc.prim_path for tc in TEST_CASES_SET_PRIM_ID],
)
def test_set_prim_id(test_case: SetPrimIdTestCase) -> None:
    """Test _set_prim_id."""
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim(test_case.prim_path)
    prim.CreateAttribute(test_case.attr, Sdf.ValueTypeNames.Int, True)
    ret = _set_prim_id(prim=prim, prim_id=test_case.prim_id)
    assert ret == test_case.expected_return
    if ret == 0:
        id_attr_name = ""
        if test_case.prim_path.startswith("/UEs"):
            id_attr_name = "aerial:ue:user_id"
        elif test_case.prim_path.startswith("/RUs"):
            id_attr_name = "aerial:gnb:cell_id"
        elif test_case.prim_path.startswith("/DUs"):
            id_attr_name = "aerial:du:id"
        assert prim.GetAttribute(id_attr_name).Get() == test_case.prim_id


@dataclass
class GetTemplatePrimTestCase:
    """Test case for _get_template_prim."""

    folder: str
    asset_path: str
    has_template_prim: bool
    expected_return: int


TEST_CASES_GET_TEMPLATE_PRIM = [
    GetTemplatePrimTestCase(  # test from existing prim
        folder="/UEs", asset_path="", has_template_prim=True, expected_return=0
    ),
    GetTemplatePrimTestCase(  # test from asset file
        folder="/UEs",
        asset_path="tmp_ue.usda",
        has_template_prim=False,
        expected_return=0,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_GET_TEMPLATE_PRIM,
    ids=[
        f"{tc.folder} {tc.asset_path} {tc.has_template_prim}"
        for tc in TEST_CASES_GET_TEMPLATE_PRIM
    ],
)
def test_get_template_prim(test_case: GetTemplatePrimTestCase, tmp_path: Path) -> None:
    """Test _get_template_prim."""
    stage = Usd.Stage.CreateInMemory()
    asset_path_str = ""

    if test_case.has_template_prim:
        prim_name = "ue_template"
        template_prim = stage.DefinePrim(test_case.folder + "/" + prim_name)
    else:
        asset_file = tmp_path / f"{test_case.asset_path}"
        asset_path_str = str(asset_file)
        save_prim_to_usda(
            prim_name="ue_template",
            prim_type="Capsule",
            attrs={},
            asset_path=asset_path_str,
        )

    template_prim = _get_template_prim(
        stage=stage, folder=test_case.folder, asset_path=asset_path_str
    )
    assert template_prim is not None


@dataclass
class RemovePrimsTestCase:
    """Test case for _remove_prims."""

    folder: str
    delete_ids: Union[List[int], List[str]]
    prim_paths_old: List[str]  # existing prim before adding
    prim_paths_added: List[
        str
    ]  # new prim added, should not be deleted even if delete_ids contains the prim_id


TEST_CASES_REMOVE_PRIMS = [
    RemovePrimsTestCase(
        folder="/UEs",
        delete_ids=[1, 2, 3],
        prim_paths_old=["/UEs/ue_0001"],
        prim_paths_added=["/UEs/ue_0002"],
    ),
    RemovePrimsTestCase(
        folder="/UEs",
        delete_ids=[1, 2, 3],
        prim_paths_old=["/UEs/ue_0001"],
        prim_paths_added=["/UEs/ue_0001", "/UEs/ue_0002"],
    ),
    RemovePrimsTestCase(
        folder="/UEs",
        delete_ids=["*"],
        prim_paths_old=["/UEs/ue_0001", "/UEs/ue_0002"],
        prim_paths_added=["/UEs/ue_0003"],
    ),
    RemovePrimsTestCase(
        folder="/UEs",
        delete_ids=[1, 2],
        prim_paths_old=["/UEs/ue_0001"],
        prim_paths_added=["/UEs/ue_0001", "/UEs/ue_0002", "/UEs/ue_0003"],
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_REMOVE_PRIMS,
    ids=[
        f"{tc.folder} {tc.delete_ids} {tc.prim_paths_added}"
        for tc in TEST_CASES_REMOVE_PRIMS
    ],
)
def test_remove_prims(
    test_case: RemovePrimsTestCase,
) -> None:  # only need to test UEs. The same for RUs and DUs
    """Test _remove_prims."""
    stage = Usd.Stage.CreateInMemory()
    for prim_path in test_case.prim_paths_added + test_case.prim_paths_old:
        prim = stage.DefinePrim(prim_path)
        prim.CreateAttribute("aerial:ue:test_attr", Sdf.ValueTypeNames.Int).Set(1)

    config_local = ConfigAddDuRuUe(
        asset="", position_waypoints=[], delete_ids=test_case.delete_ids
    )
    prim_paths_added_set = set(test_case.prim_paths_added)

    _remove_prims(
        stage=stage,
        folder=test_case.folder,
        config=config_local,
        prim_paths_added=prim_paths_added_set,
    )

    if "*" in test_case.delete_ids[:1]:
        prim_ids_to_delete = [
            prim_path.split("_")[-1] for prim_path in prim_paths_added_set
        ]
    else:
        prim_ids_to_delete = [
            f"/UEs/ue_{str(id).zfill(4)}" for id in test_case.delete_ids
        ]

    for prim_path in prim_ids_to_delete:
        prim = stage.GetPrimAtPath(prim_path)
        if prim_path not in prim_paths_added_set:
            assert not prim.IsValid()
        else:
            assert prim.IsValid()


@dataclass
class SetPrimTranslateTestCase:
    """Test case for _set_prim_translate."""

    name: str
    folder: str
    prim_id: int
    position: CartesianPoint | GeoPoint
    waypoints: List[CartesianPoint | GeoPoint]
    expected_return: int


TEST_CASES_SET_PRIM_TRANSLATE = [
    SetPrimTranslateTestCase(
        name="normal_cartesian_ue",
        folder="/UEs",
        prim_id=17,
        position=CartesianPoint(x=0.0, y=0.0, z=0.0),
        waypoints=[
            CartesianPoint(x=4.1, y=4.2, z=0.1),
            CartesianPoint(x=7.1, y=7.2, z=0.2),
        ],
        expected_return=0,
    ),
    SetPrimTranslateTestCase(
        name="wrong_waypoints_not_cartesian",
        folder="/UEs",
        prim_id=17,
        position=CartesianPoint(x=0.0, y=0.0, z=0.0),
        waypoints=[
            GeoPoint(lat=4.0, lon=4.0),
            CartesianPoint(x=4.1, y=4.2, z=0.1),
            GeoPoint(lat=7.0, lon=7.0),
        ],
        expected_return=-1,
    ),
    SetPrimTranslateTestCase(
        name="normal_cartesian_ru",
        folder="/RUs",
        prim_id=3,
        position=CartesianPoint(x=0.0, y=200.0, z=0.0),
        waypoints=[],
        expected_return=0,
    ),
    SetPrimTranslateTestCase(
        name="normal_cartesian_du",
        folder="/DUs",
        prim_id=1,
        position=CartesianPoint(x=1.0, y=0.3, z=6.0),
        waypoints=[],
        expected_return=0,
    ),
    SetPrimTranslateTestCase(
        name="normal_cartesian_du_with_waypoints",
        folder="/DUs",
        prim_id=87,
        position=CartesianPoint(x=0.0, y=0.0, z=0.0),
        waypoints=[CartesianPoint(x=4.0, y=4.0, z=4.0)],
        expected_return=0,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_SET_PRIM_TRANSLATE,
    ids=[f"{tc.name}" for tc in TEST_CASES_SET_PRIM_TRANSLATE],
)
def test_set_prim_translate(test_case: SetPrimTranslateTestCase) -> None:
    """Test _set_prim_translate."""
    stage = Usd.Stage.CreateInMemory()
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    prim_type_str = test_case.folder.strip("/")[:-1].lower()  # e.g. "/UEs" -> "ue"
    prim_type = "Capsule" if test_case.folder == "/UEs" else "Mesh"
    prim = stage.DefinePrim(
        test_case.folder + f"/{prim_type_str}_{str(test_case.prim_id).zfill(4)}",
        prim_type,
    )
    prim.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3, True)
    if test_case.folder == "/RUs":
        prim.CreateAttribute("aerial:gnb:height", Sdf.ValueTypeNames.Float).Set(2.0)

    # test_case.waypoints may be a list of floats,
    # while ConfigPositions.waypoints is a list of lists of floats.
    # Use ignore[arg-type] to bypass the type check
    # since we need to test whether the function can detect the type mismatch.
    config_position = ConfigPositions(
        id=test_case.prim_id, position=test_case.position, waypoints=test_case.waypoints
    )
    ret = _set_prim_translate(prim=prim, config_position=config_position)
    assert ret == test_case.expected_return

    if ret == 0:
        time_code = 0 if test_case.folder == "/UEs" else Usd.TimeCode.Default()
        translate_val = prim.GetAttribute("xformOp:translate").Get(time_code)
        if test_case.folder == "/UEs":
            capsule = UsdGeom.Capsule(prim)
            height_unit = capsule.GetHeightAttr().Get()
            radius_unit = capsule.GetRadiusAttr().Get()
            z_offset = height_unit / 2 + radius_unit
            assert isinstance(test_case.waypoints, list)
            assert len(test_case.waypoints) > 0
            assert isinstance(test_case.waypoints[0], CartesianPoint)
            assert translate_val == Gf.Vec3d(
                test_case.waypoints[0].x,
                test_case.waypoints[0].y,
                test_case.waypoints[0].z + z_offset,
            )
        else:
            assert isinstance(test_case.position, CartesianPoint)
            offset = (2.0 / 2) / meters_per_unit if test_case.folder == "/RUs" else 0.0
            assert translate_val == Gf.Vec3d(
                test_case.position.x,
                test_case.position.y,
                test_case.position.z + offset,
            )


@dataclass
class SetUeWaypointsTestCase:
    """Test case for _set_ue_waypoints."""

    waypoints: List[CartesianPoint | GeoPoint]
    expected_return: int


TEST_CASES_SET_UE_WAYPOINTS = [
    SetUeWaypointsTestCase(
        waypoints=[CartesianPoint(x=4, y=4, z=4), CartesianPoint(x=7, y=7, z=7)],
        expected_return=0,
    ),
    SetUeWaypointsTestCase(waypoints=[], expected_return=-1),
    SetUeWaypointsTestCase(
        waypoints=[CartesianPoint(x=4, y=4, z=4), GeoPoint(lat=7, lon=7)],
        expected_return=-1,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_SET_UE_WAYPOINTS,
    ids=[f"{idx}" for idx, __ in enumerate(TEST_CASES_SET_UE_WAYPOINTS)],
)
def test_set_ue_waypoints(test_case: SetUeWaypointsTestCase) -> None:
    """Test _set_ue_waypoints."""
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/UEs/ue_0001")
    prim.CreateAttribute("aerial:ue:waypoints", Sdf.ValueTypeNames.Point3fArray, True)
    prim.CreateAttribute(
        "aerial:ue:waypoint_speed", Sdf.ValueTypeNames.FloatArray, True
    )
    prim.CreateAttribute(
        "aerial:ue:waypoint_pause_duration", Sdf.ValueTypeNames.FloatArray, True
    )
    prim.CreateAttribute(
        "aerial:ue:waypoint_azimuth_offset", Sdf.ValueTypeNames.FloatArray, True
    )
    prim.CreateAttribute(
        "aerial:ue:waypoint_arrival_time", Sdf.ValueTypeNames.FloatArray, True
    )
    ret = _set_ue_waypoints(prim=prim, waypoints_data=test_case.waypoints)
    assert ret == test_case.expected_return
    if ret == 0:
        waypoints_attr = prim.GetAttribute("aerial:ue:waypoints")
        for idx, waypoint in enumerate(test_case.waypoints):
            assert isinstance(waypoint, CartesianPoint)
            assert waypoints_attr.Get()[idx] == Gf.Vec3f(
                waypoint.x, waypoint.y, waypoint.z
            )
        assert len(prim.GetAttribute("aerial:ue:waypoint_speed").Get()) == len(
            test_case.waypoints
        )
        assert len(prim.GetAttribute("aerial:ue:waypoint_pause_duration").Get()) == len(
            test_case.waypoints
        )
        assert len(prim.GetAttribute("aerial:ue:waypoint_azimuth_offset").Get()) == len(
            test_case.waypoints
        )
        assert len(prim.GetAttribute("aerial:ue:waypoint_arrival_time").Get()) == len(
            test_case.waypoints
        )


@dataclass
class CreatePrimInStageFromTemplateTestCase:
    """Test case for _create_prim_in_stage_from_template."""

    prim_folder: str


TEST_CASES_CREATE_PRIM_IN_STAGE_FROM_TEMPLATE = [
    CreatePrimInStageFromTemplateTestCase(
        prim_folder="/UEs",
    ),
    CreatePrimInStageFromTemplateTestCase(
        prim_folder="/RUs",
    ),
    CreatePrimInStageFromTemplateTestCase(
        prim_folder="/DUs",
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_CREATE_PRIM_IN_STAGE_FROM_TEMPLATE,
    ids=[f"{tc.prim_folder}" for tc in TEST_CASES_CREATE_PRIM_IN_STAGE_FROM_TEMPLATE],
)
def test_create_prim_in_stage_from_template(
    test_case: CreatePrimInStageFromTemplateTestCase,
) -> None:
    """Test _create_prim_in_stage_from_template."""
    stage = Usd.Stage.CreateInMemory()

    prim_name = test_case.prim_folder.strip("/")[:-1].lower()  # e.g. "/UEs" -> "ue"
    template_prim_path = f"{test_case.prim_folder}/{prim_name}_template"
    prim_type = "Capsule" if test_case.prim_folder == "/UEs" else "Mesh"
    template_prim = stage.DefinePrim(template_prim_path, prim_type)

    template_prim.CreateAttribute(
        "non_time_sampled_attr", Sdf.ValueTypeNames.Int, False
    )
    non_time_sampled_attr = template_prim.CreateAttribute(
        "non_time_sampled_attr", Sdf.ValueTypeNames.Int, False
    )
    non_time_sampled_attr.Set(1)

    template_prim.CreateAttribute("time_sampled_attr_1", Sdf.ValueTypeNames.Int, True)
    time_sampled_attr_1 = template_prim.CreateAttribute(
        "time_sampled_attr_1", Sdf.ValueTypeNames.Int, True
    )
    timed_attr_value_1 = [1.0, 4.0, 7.0]
    for t_idx, t_val in enumerate(timed_attr_value_1):
        time_sampled_attr_1.Set(t_val, t_idx)

    template_prim.CreateAttribute(
        "time_sampled_attr_2", Sdf.ValueTypeNames.Double3, True
    )
    time_sampled_attr_2 = template_prim.CreateAttribute(
        "time_sampled_attr_2", Sdf.ValueTypeNames.Double3, True
    )
    timed_attr_value_2 = [Gf.Vec3d(1, 1, 1), Gf.Vec3d(2, 2, 2), Gf.Vec3d(3, 3, 3)]
    for t_idx, t_val in enumerate(timed_attr_value_2):
        time_sampled_attr_2.Set(t_val, t_idx)

    attrs_template = {
        "non_time_sampled_attr": (Sdf.ValueTypeNames.Int, False, 1),
        "time_sampled_attr_1": (Sdf.ValueTypeNames.Int, True, timed_attr_value_1),
        "time_sampled_attr_2": (Sdf.ValueTypeNames.Double3, True, timed_attr_value_2),
    }

    new_prim_path = f"{test_case.prim_folder}/{prim_name}_0001"
    ret = _create_prim_in_stage_from_template(
        stage=stage, template_prim=template_prim, prim_path=new_prim_path, prim_id=1
    )
    assert ret == 0

    prim = stage.GetPrimAtPath(new_prim_path)
    for attr_name, (_, is_time_sampled, value) in attrs_template.items():
        assert prim.HasAttribute(attr_name)
        if is_time_sampled:
            assert isinstance(value, list)
            for t_idx, t_val in enumerate(value):
                assert prim.GetAttribute(attr_name).Get(t_idx) == t_val
        else:
            assert prim.GetAttribute(attr_name).Get() == value

    if test_case.prim_folder.startswith("/UEs"):
        assert prim.GetAttribute("aerial:ue:manual").Get() is True
    else:
        assert not prim.HasAttribute("aerial:ue:manual")


def test_normalize_config_positions_to_cartesian() -> None:
    """Test normalize_config_positions_to_cartesian."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Mesh.Define(stage, "/World/buildings/building")
    ground_plane_mesh = UsdGeom.Mesh.Define(stage, "/World/ground_plane")
    ground_plane_prim = ground_plane_mesh.GetPrim()
    ground_plane_prim.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set(
        "EPSG:4326"
    )
    ground_plane_prim.CreateAttribute("asim:center_lat", Sdf.ValueTypeNames.Float).Set(
        0
    )
    ground_plane_prim.CreateAttribute("asim:center_lon", Sdf.ValueTypeNames.Float).Set(
        0
    )

    # Set mesh attributes for bounding box and intersection tests
    half_size = 10000.0
    points = [
        Gf.Vec3f(-half_size, -half_size, 0),
        Gf.Vec3f(half_size, -half_size, 0),
        Gf.Vec3f(half_size, half_size, 0),
        Gf.Vec3f(-half_size, half_size, 0),
    ]
    ground_plane_mesh.CreatePointsAttr(points)
    ground_plane_mesh.CreateFaceVertexCountsAttr([4])
    ground_plane_mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    ground_plane_mesh.CreateExtentAttr(
        [
            Gf.Vec3f(-half_size, -half_size, 0),
            Gf.Vec3f(half_size, half_size, 0),
        ]
    )

    coordinate_transformer = CoordinateTransformer(
        crs="EPSG:4326", center_lat=0, center_lon=0, meters_per_unit=0.01
    )

    config_positions = [
        ConfigPositions(
            id=1, position=GeoPoint(lat=0, lon=0), waypoints=[GeoPoint(lat=0, lon=0)]
        ),
        ConfigPositions(
            id=2,
            position=CartesianPoint(x=1, y=1, z=1),
            waypoints=[CartesianPoint(x=1, y=1, z=1)],
        ),
        ConfigPositions(
            id=3, position=GeoPoint(lat=1, lon=1), waypoints=[GeoPoint(lat=1, lon=1)]
        ),
    ]
    ret = normalize_config_positions_to_cartesian(
        stage=stage,
        config_positions=config_positions,
        coordinate_transformer=coordinate_transformer,
    )
    assert ret == 0
    for config_position in config_positions:
        assert isinstance(config_position.position, CartesianPoint)
        assert isinstance(config_position.waypoints, list)
        for waypoint in config_position.waypoints:
            assert isinstance(waypoint, CartesianPoint)

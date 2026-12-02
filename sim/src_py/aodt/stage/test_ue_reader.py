# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test UE stage read functionality."""

import math
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any, List
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest
from pxr import Usd, UsdGeom, Gf, Vt, Sdf
from aodt.mobility import (  # type: ignore[attr-defined]
    Sample,
    SampleVec,
    User,
    UserEquipment,
    UserVec,
)
from aodt.utils import Float3, I32Vec  # type: ignore[attr-defined]
from aodt.emsolver import AntennaPanel  # type: ignore[attr-defined]
from aodt.stage.ue_reader import (
    read_spawn_zone_bounding_area,
    update_ue_info,
    load_deployed_ues,
    read_manual_users,
    _get_user_equipment_from_prim,
    _gen_default_user_equipment_from_asset,
    collect_user_equipment,
)
from aodt.database import DBSettings  # type: ignore[attr-defined]
from aodt.mobility import MobilityConfig  # type: ignore[attr-defined]
from aodt.connector.omni_messages import StageUser
from aodt.stage.prim_reader import save_prim_to_usda


def create_panel_in_test_stage(stage: Usd.Stage, panel_name: str) -> None:
    """Create a panel in the test stage.

    Args:
        stage: USD stage to create prim in
        panel_name: Name of the panel
    """
    stage.DefinePrim("/Panels", "Scope")
    panel_0 = stage.DefinePrim(f"/Panels/{panel_name}", "Xform")
    panel_0.CreateAttribute(
        "aerial:panel:antenna_elements", Sdf.ValueTypeNames.StringArray
    ).Set(["isotropic"])
    panel_0.CreateAttribute(
        "aerial:panel:num_horizontal_elements", Sdf.ValueTypeNames.Int
    ).Set(1)
    panel_0.CreateAttribute(
        "aerial:panel:num_vertical_elements", Sdf.ValueTypeNames.Int
    ).Set(1)
    panel_0.CreateAttribute("aerial:panel:dual_polarized", Sdf.ValueTypeNames.Bool).Set(
        False
    )
    panel_0.CreateAttribute(
        "aerial:panel:reference_freq", Sdf.ValueTypeNames.Float
    ).Set(2.0)
    panel_0.CreateAttribute(
        "aerial:panel:horizontal_spacing", Sdf.ValueTypeNames.Float
    ).Set(0.5)
    panel_0.CreateAttribute(
        "aerial:panel:vertical_spacing", Sdf.ValueTypeNames.Float
    ).Set(0.5)
    panel_0.CreateAttribute(
        "aerial:panel:roll_first_pol_element", Sdf.ValueTypeNames.Int
    ).Set(0)
    panel_0.CreateAttribute(
        "aerial:panel:roll_second_pol_element", Sdf.ValueTypeNames.Int
    ).Set(0)


def create_spawn_zone_test_stage(
    extent: Optional[Vt.Vec3fArray] = None,
    xform: Optional[Gf.Matrix4d] = None,
) -> Usd.Stage:
    """Create a spawn zone prim with given extent and transform."""
    stage = Usd.Stage.CreateInMemory()
    sz = UsdGeom.Mesh.Define(stage, "/World/spawn_zone")
    if extent is not None:
        points = [
            Gf.Vec3f(extent[0][0], extent[0][1], extent[0][2]),
            Gf.Vec3f(extent[1][0], extent[0][1], extent[0][2]),
            Gf.Vec3f(extent[1][0], extent[1][1], extent[1][2]),
            Gf.Vec3f(extent[0][0], extent[1][1], extent[1][2]),
        ]
        face_vertex_counts = [4]
        face_vertex_indices = [0, 1, 2, 3]
        sz.GetPointsAttr().Set(points)
        sz.GetFaceVertexCountsAttr().Set(face_vertex_counts)
        sz.GetFaceVertexIndicesAttr().Set(face_vertex_indices)
    if xform is not None:
        UsdGeom.Xformable(sz).AddTransformOp().Set(xform)

    return stage


# pylint: disable=duplicate-code
def test_spawn_zone_identity_transform() -> None:
    """Test reading bounding box with identity transform."""
    extent = Vt.Vec3fArray(2)
    extent[0] = Gf.Vec3f(-1.0, -2.0, -3.0)  # min
    extent[1] = Gf.Vec3f(1.0, 2.0, 3.0)  # max
    stage = create_spawn_zone_test_stage(extent=extent)

    result = read_spawn_zone_bounding_area(stage)

    assert result is not None
    assert result.bb_min == Float3(-1.0, -2.0, -3.0)
    assert result.bb_max == Float3(1.0, 2.0, 3.0)


def test_missing_spawn_zone() -> None:
    """Test handling of missing spawn zone prim."""
    stage = Usd.Stage.CreateInMemory()
    result = read_spawn_zone_bounding_area(stage)
    assert result is None


def test_spawn_zone_missing_extent() -> None:
    """Test handling of spawn zone without extent attribute."""
    stage = create_spawn_zone_test_stage()
    result = read_spawn_zone_bounding_area(stage)
    assert result is None


def test_spawn_zone_multiple_vertices() -> None:
    """Test reading bounding box with multiple vertices."""
    extent = Vt.Vec3fArray(2)
    extent[0] = Gf.Vec3f(-1.0, -1.0, -1.0)
    extent[1] = Gf.Vec3f(1.0, 1.0, 1.0)
    stage = create_spawn_zone_test_stage(extent=extent)
    result = read_spawn_zone_bounding_area(stage)

    assert result is not None


def test_update_ue_info() -> None:
    """Test update UE information."""
    users = UserVec()
    users.append(User(True, True, False))
    users.append(User(True, True, False))
    users[0].flattened_samples = SampleVec(
        [
            Sample(
                point=Float3(0, 0, 0),
                orientation=Float3(1, 0, 0),
                time=0,
                speed_mps=0.1,
                azimuth_offset_rad=0.0,
            ),
            Sample(
                point=Float3(100, 200, 0),
                orientation=Float3(0, 1, 0),
                time=1,
                speed_mps=0.1,
                azimuth_offset_rad=0.0,
                mech_tilt_deg=11.0,
            ),
        ]
    )
    users[0].user_id = 1
    users[0].params = UserEquipment(
        radiated_power_w=1.0, height=2.5, mech_tilt_degs=30.0, panel=0
    )
    users[1].flattened_samples = SampleVec(
        [
            Sample(
                point=Float3(0, 0, 0),
                orientation=Float3(1, 0, 0),
                time=0,
                speed_mps=0.2,
                azimuth_offset_rad=0.0,
            ),
            Sample(
                point=Float3(300, 400, 0),
                orientation=Float3(1, 0, 0),
                time=1,
                speed_mps=0.2,
                azimuth_offset_rad=0.0,
                mech_tilt_deg=2.0,
            ),
        ]
    )
    users[1].user_id = 2
    users[1].params = UserEquipment(
        radiated_power_w=1.0, height=2.0, mech_tilt_degs=5.0, panel=0
    )

    panels = [AntennaPanel()]

    rx_infos, error_code = update_ue_info(
        time=1, users=users, panels=panels, meters_per_unit=0.05
    )

    assert error_code == 0
    assert len(rx_infos) == 2

    assert rx_infos[0].rx_id == 1
    assert rx_infos[0].rx_center.x == 100
    assert rx_infos[0].rx_center.y == 200
    assert rx_infos[0].rx_center.z == 50  # 2.5m height x 20 stage units per m

    assert rx_infos[1].rx_id == 2
    assert rx_infos[1].rx_center.x == 300
    assert rx_infos[1].rx_center.y == 400
    assert rx_infos[1].rx_center.z == 40  # 2.0m height x 20 stage units per m
    assert math.degrees(rx_infos[0].antenna_rotation_angles[0].y) == pytest.approx(41.0)
    assert math.degrees(rx_infos[1].antenna_rotation_angles[0].y) == pytest.approx(7.0)


DictType = Dict[str, Any]  # type: ignore[explicit-any]


def create_test_ue_stage(ue_attributes: DictType, visible: bool = True) -> Usd.Stage:
    """Create a USD stage with specified UE attributes."""
    stage = Usd.Stage.CreateInMemory()

    stage.DefinePrim("/UEs", "Scope")
    stage.DefinePrim("/Panels", "Scope")
    stage.DefinePrim("/Panels/panel_1", "Xform")

    ue_path = f"/UEs/ue_{ue_attributes.get('user_id', 1):04d}"
    ue_prim = stage.DefinePrim(ue_path, "Xform")

    ue_prim.CreateAttribute("aerialVisibility", Sdf.ValueTypeNames.Bool).Set(visible)

    attribute_types = {
        "user_id": (Sdf.ValueTypeNames.Int, "aerial:ue:user_id"),
        "radiated_power": (Sdf.ValueTypeNames.Float, "aerial:ue:radiated_power"),
        "mech_tilt": (Sdf.ValueTypeNames.Float, "aerial:ue:mech_tilt"),
        "panel_type": (Sdf.ValueTypeNames.String, "aerial:ue:panel_type"),
    }

    for key, value in ue_attributes.items():
        if key in attribute_types:
            value_type, attr_name = attribute_types[key]
            ue_prim.CreateAttribute(attr_name, value_type).Set(value)

    return stage


def create_test_user(user_id: int) -> UserVec:
    """Create a test user with specified ID."""
    user = User(True, True, False)
    user.user_id = user_id
    user.flattened_samples = SampleVec(
        [
            Sample(
                point=Float3(1.0, 2.0, 1.5),
                orientation=Float3(1.0, 0.0, 0.0),
                time=0,
                speed_mps=0.2,
                azimuth_offset_rad=0.0,
            )
        ],
    )
    return UserVec([user])


@dataclass
class DeployUEState:
    """State for load deployed ues parameterized tests."""

    name: str
    ue_attributes: DictType
    visible: bool = False
    user_id: int = 0
    expected_status: int = 0
    expected_counts: Tuple[int, int] = (0, 0)


test_cases = [
    DeployUEState(
        name="success",
        ue_attributes={
            "user_id": 1,
            "radiated_power": 20.0,
            "mech_tilt": 45.0,
            "panel_type": "panel_0",
        },
        visible=True,
        expected_status=0,
        expected_counts=(1, 1),  # (rx_infos_count, user_params_count)
    ),
    DeployUEState(
        name="invisible_ue",
        ue_attributes={
            "user_id": 1,
            "radiated_power": 20.0,
            "mech_tilt": 45.0,
            "panel_type": "panel_0",
        },
        visible=False,  # Invisible UE
        expected_status=0,
        expected_counts=(0, 0),
    ),
    DeployUEState(
        "missing_attributes",
        {"user_id": 1},  # Missing required attributes
        True,
        1,
        -3,  # Will fail at radiated_power check
        (0, 0),
    ),
    DeployUEState(
        name="invalid_panel",
        ue_attributes={
            "user_id": 1,
            "radiated_power": 20.0,
            "mech_tilt": 45.0,
            "panel_type": "invalid_panel",
        },
        visible=True,
        expected_status=-6,
        expected_counts=(0, 0),
    ),
]


@pytest.mark.parametrize(
    "ts",
    test_cases,
)
def test_load_deployed_ues(ts: DeployUEState) -> None:
    """Parameterized test for load_deployed_ues function."""
    stage = create_test_ue_stage(ts.ue_attributes, ts.visible)
    panels = [AntennaPanel()]
    panels[0].panel_name = "panel_0"
    height_ue_m = 1.5

    rx_infos, user_params, status = load_deployed_ues(
        stage=stage, panels=panels, height_ue_m=height_ue_m
    )

    assert status == ts.expected_status
    assert len(rx_infos) == ts.expected_counts[0]
    assert len(user_params) == ts.expected_counts[1]

    if ts.name == "success":
        assert user_params[0].height == height_ue_m
        assert pytest.approx(user_params[0].radiated_power_w) == 10.0 ** (
            (20.0 - 30) / 10.0
        )
        assert user_params[0].panel == 0
        assert rx_infos[0].rx_id == 1
        assert rx_infos[0].panel_id == I32Vec([0])


def create_manual_ue(
    stage: Usd.Stage,
    path: str,
    user_id: int,
    height: Optional[float] = 2.0,
    radius: Optional[float] = 0.5,
    position: Optional[List[float]] = None,
    waypoints: Optional[List[List[float]]] = None,
    waypoint_speeds: Optional[List[float]] = None,
    waypoint_pause_durations: Optional[List[float]] = None,
    waypoint_azimuth_offsets: Optional[List[float]] = None,
) -> Usd.Prim:
    """Create a manual UE prim with all required attributes.

    Args:
        stage: USD stage to create prim in
        path: Path for the new prim
        user_id: Unique identifier for the UE
        height: Height of the UE in meters
        radius: Radius of the UE in meters
        position: Optional [x, y, z] position
        waypoints: Optional list of [x, y, z] waypoint positions
        waypoint_speeds: Optional list of speeds (units/sec) for each waypoint
        waypoint_pause_durations: Optional list of pause durations (seconds) for each waypoint
        waypoint_azimuth_offsets: Optional list of azimuth offsets (degrees) for each waypoint

    Returns:
        Created USD prim
    """
    prim = stage.DefinePrim(path, "Xform")
    prim.CreateAttribute("aerial:ue:user_id", Sdf.ValueTypeNames.UInt).Set(user_id)
    prim.CreateAttribute("aerial:ue:manual", Sdf.ValueTypeNames.Bool).Set(True)
    prim.CreateAttribute("aerial:ue:panel_type", Sdf.ValueTypeNames.String).Set(
        "panel_01"
    )
    prim.CreateAttribute("aerial:ue:radiated_power", Sdf.ValueTypeNames.Float).Set(20.0)
    prim.CreateAttribute("aerial:ue:mech_tilt", Sdf.ValueTypeNames.Float).Set(45.0)
    prim.CreateAttribute("height", Sdf.ValueTypeNames.Float).Set(1.5)

    if height is not None:
        prim.CreateAttribute("height", Sdf.ValueTypeNames.Double).Set(height)
    if radius is not None:
        prim.CreateAttribute("radius", Sdf.ValueTypeNames.Double).Set(radius)

    if position:
        xform = UsdGeom.Xformable(prim)
        xform.AddTranslateOp().Set(Gf.Vec3d(*position))

    if waypoints:
        wp_attr = prim.CreateAttribute(
            "aerial:ue:waypoints", Sdf.ValueTypeNames.Vector3fArray
        )
        wp_attr.Set([Gf.Vec3f(*wp) for wp in waypoints])

        # waypoint parameters if provided
        if waypoint_speeds:
            prim.CreateAttribute(
                "aerial:ue:waypoint_speed", Sdf.ValueTypeNames.FloatArray
            ).Set(waypoint_speeds)

        if waypoint_pause_durations:
            prim.CreateAttribute(
                "aerial:ue:waypoint_pause_duration", Sdf.ValueTypeNames.FloatArray
            ).Set(waypoint_pause_durations)

        if waypoint_azimuth_offsets:
            prim.CreateAttribute(
                "aerial:ue:waypoint_azimuth_offset", Sdf.ValueTypeNames.FloatArray
            ).Set(waypoint_azimuth_offsets)

    return prim


def create_procedural_ue(stage: Usd.Stage, path: str, user_id: int) -> Usd.Prim:
    """Create a procedural (non-manual) UE."""
    prim = stage.DefinePrim(path, "Xform")
    prim.CreateAttribute("aerial:ue:user_id", Sdf.ValueTypeNames.UInt).Set(user_id)
    prim.CreateAttribute("aerial:ue:manual", Sdf.ValueTypeNames.Bool).Set(False)
    prim.CreateAttribute("aerial:ue:panel_type", Sdf.ValueTypeNames.String).Set(
        "/Panels/panel_01"
    )
    prim.CreateAttribute("aerial:ue:radiated_power", Sdf.ValueTypeNames.Float).Set(20.0)
    prim.CreateAttribute("aerial:ue:mech_tilt", Sdf.ValueTypeNames.Float).Set(45.0)
    prim.CreateAttribute("height", Sdf.ValueTypeNames.Float).Set(1.5)
    return prim


def test_no_ues_prim() -> None:
    """Verify error when UEs prim is missing."""
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/Scenario", "Xform")
    ret, users, num_users = read_manual_users(stage)
    assert ret == -1
    assert len(users) == 0
    assert num_users == 0


def test_missing_attributes() -> None:
    """Verify error when height/radius attributes are missing."""
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/UEs", "Xform")
    stage.DefinePrim("/Scenario", "Xform").CreateAttribute(
        "sim:num_users", Sdf.ValueTypeNames.Int
    ).Set(5)
    create_manual_ue(stage, "/UEs/ue1", 1, height=None, radius=None)
    ret, users, num_users = read_manual_users(stage)
    assert ret == -2
    assert len(users) == 0
    assert num_users == 0


def test_mixed_users() -> None:
    """Check parsing of mixed manual and procedural users with various waypoint configurations."""
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/UEs", "Xform")
    stage.DefinePrim("/Scenario", "Xform").CreateAttribute(
        "sim:num_users", Sdf.ValueTypeNames.Int
    ).Set(5)
    create_panel_in_test_stage(stage, "panel_01")

    # manual user with just position
    create_manual_ue(stage, "/UEs/ue1", 1, position=[1, 2, 3])

    # manual user with waypoints but no params
    create_manual_ue(stage, "/UEs/ue2", 2, waypoints=[[0, 0, 0], [1, 1, 1]])

    # manual user with waypoints and params
    waypoints = [[2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]
    speeds = [1.0, 2.0]
    pause_durations = [0.5, 1.0]
    azimuth_offsets = [45.0, 90.0]
    create_manual_ue(
        stage,
        "/UEs/ue3",
        3,
        waypoints=waypoints,
        waypoint_speeds=speeds,
        waypoint_pause_durations=pause_durations,
        waypoint_azimuth_offsets=azimuth_offsets,
    )

    # procedural user that should be ignored
    create_procedural_ue(stage, "/UEs/ue4", 4)

    ret, users, num_users = read_manual_users(stage)
    assert ret == 0
    assert len(users) == 3
    assert num_users == 5  # max(configured=5, manual=3)

    # first user (manual without params)
    assert users[0].user_id == 1
    assert not users[0].waypoints.is_user_defined
    assert len(users[0].waypoints.points) == 1
    assert users[0].waypoints.points[0].x == 1
    assert not users[0].waypoints.waypoint_params

    # second user (waypoints without params)
    assert users[1].user_id == 2
    assert users[1].waypoints.is_user_defined
    assert len(users[1].waypoints.points) == 2
    assert not users[1].waypoints.waypoint_params

    # third user (waypoints with params)
    assert users[2].user_id == 3
    assert users[2].waypoints.is_user_defined
    assert len(users[2].waypoints.points) == 2
    assert len(users[2].waypoints.waypoint_params) == 2
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    params = users[2].waypoints.waypoint_params[0]
    assert params.speed_mps == 1.0 / meters_per_unit
    assert params.pause_duration_seconds == 0.5
    assert params.azimuth_offset_rad == pytest.approx(45.0 * math.pi / 180.0)


def test_update_num_users() -> None:
    """Verify num_users is updated when manual users exceed configured count."""
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/UEs", "Xform")
    stage.DefinePrim("/Scenario", "Xform").CreateAttribute(
        "sim:num_users", Sdf.ValueTypeNames.Int
    ).Set(5)
    create_panel_in_test_stage(stage, "panel_01")

    # 6 manual users (more than configured 5)
    for i in range(6):
        create_manual_ue(stage, f"/UEs/ue{i}", i, position=[0, 0, 0])

    ret, users, num_users = read_manual_users(stage)
    assert ret == 0
    assert len(users) == 6
    assert num_users == 6  # max(configured=5, manual=6)

    scenario = stage.GetPrimAtPath("/Scenario")
    assert scenario.GetAttribute("sim:num_users").Get() == 6


def test_mismatched_waypoint_params() -> None:
    """Verify error when waypoint parameter lists have different lengths."""
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/UEs", "Xform")

    waypoints = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
    speeds = [1.0, 2.0]
    pause_durations = [0.5]  # mismatched length
    azimuth_offsets = [45.0, 90.0]

    create_manual_ue(
        stage,
        "/UEs/ue1",
        1,
        waypoints=waypoints,
        waypoint_speeds=speeds,
        waypoint_pause_durations=pause_durations,
        waypoint_azimuth_offsets=azimuth_offsets,
    )

    ret, users, num_users = read_manual_users(stage)
    assert ret == -4  # mismatched lengths for speed, pause, azimuth offset
    assert len(users) == 0
    assert num_users == 0


@dataclass
class GetUserEquipmentFromPrimTest:
    """Test case for get_user_equipment_from_prim."""

    name: str
    read_panel_from_stage: bool
    expected_panel: int


test_cases_get_user_equipment_from_prim = [
    GetUserEquipmentFromPrimTest(
        name="read_panel_from_stage",
        read_panel_from_stage=True,
        expected_panel=0,
    ),
    GetUserEquipmentFromPrimTest(
        name="use_default_panel",
        read_panel_from_stage=False,
        expected_panel=0,
    ),
]


@pytest.mark.parametrize(
    "ts",
    test_cases_get_user_equipment_from_prim,
)
def test_get_user_equipment_from_prim(ts: GetUserEquipmentFromPrimTest) -> None:
    """Parameterized test for get_user_equipment_from_prim."""
    stage = Usd.Stage.CreateInMemory()
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    ue_prim = stage.DefinePrim("/UEs/ue_0002", "Capsule")
    create_panel_in_test_stage(stage, "panel_01")
    ue_panel_type = "panel_01"
    ue_radiated_power = 20.0
    ue_mech_tilt = 45.0
    ue_height = 1.5
    ue_prim.CreateAttribute("aerial:ue:panel_type", Sdf.ValueTypeNames.String).Set(
        ue_panel_type
    )
    ue_prim.CreateAttribute("aerial:ue:radiated_power", Sdf.ValueTypeNames.Float).Set(
        ue_radiated_power
    )
    ue_prim.CreateAttribute("aerial:ue:mech_tilt", Sdf.ValueTypeNames.Float).Set(
        ue_mech_tilt
    )
    ue_prim.CreateAttribute("height", Sdf.ValueTypeNames.Float).Set(ue_height)

    ue_equipment = _get_user_equipment_from_prim(
        ue_prim, meters_per_unit, ts.read_panel_from_stage, stage
    )

    assert ue_equipment is not None
    assert ue_equipment.panel == ts.expected_panel
    assert pytest.approx(ue_equipment.radiated_power_w) == 10.0 ** (
        (ue_radiated_power - 30) / 10.0
    )
    assert ue_equipment.mech_tilt_degs == ue_mech_tilt
    assert ue_equipment.height == ue_height * meters_per_unit


def _gen_mock_asset_info(asset_path: str) -> MagicMock:
    """Generate a mock asset info object."""
    # Create a mock DBSettings object
    mock_db = MagicMock(spec=DBSettings)
    mock_db.name = "test_db"

    # Create a mock asset info object with the test asset path
    mock_asset_info = MagicMock()
    mock_asset_info.ue_asset_path = asset_path

    return mock_asset_info


def test_gen_default_user_equipment_from_asset(tmp_path: Path) -> None:
    """Verify default user equipment is generated from asset."""
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(Usd.Stage.CreateInMemory())

    asset_file = tmp_path / "ue_template.usda"
    asset_path_str = str(asset_file)
    ue_panel_type = "panel_01"
    ue_radiated_power = 20.0
    ue_mech_tilt = 45.0
    ue_height = 1.5

    attrs_to_save = {
        "aerial:ue:panel_type": (Sdf.ValueTypeNames.String, False, ue_panel_type),
        "aerial:ue:radiated_power": (
            Sdf.ValueTypeNames.Float,
            False,
            ue_radiated_power,
        ),
        "aerial:ue:mech_tilt": (Sdf.ValueTypeNames.Float, False, ue_mech_tilt),
        "height": (Sdf.ValueTypeNames.Float, False, ue_height),
    }

    save_prim_to_usda(
        prim_name="ue_template",
        prim_type="Capsule",
        attrs=attrs_to_save,
        asset_path=asset_path_str,
    )

    # Create mock DBSettings object
    mock_db = MagicMock(spec=DBSettings)
    mock_db.name = "test_db"

    mock_asset_info = _gen_mock_asset_info(asset_path_str)

    # Mock get_asset_info to return our mock asset info
    with patch("aodt.stage.ue_reader.get_asset_info", return_value=mock_asset_info):
        ue_equipment = _gen_default_user_equipment_from_asset(mock_db, meters_per_unit)

    # Verify the user equipment was created correctly
    assert ue_equipment is not None
    assert ue_equipment.panel == 0  # Default panel when read_panel_from_stage=False
    assert pytest.approx(ue_equipment.radiated_power_w) == 10.0 ** (
        (ue_radiated_power - 30) / 10.0
    )
    assert ue_equipment.mech_tilt_degs == ue_mech_tilt
    assert ue_equipment.height == ue_height * meters_per_unit


def test_collect_user_equipment() -> None:
    """Test collect_user_equipment function with manual and procedural users."""
    # Create mock UserEquipment that will be returned by the mocked function
    manual_user_equipment = UserEquipment(
        radiated_power_w=1.0,
        height=1.5,
        mech_tilt_degs=45.0,
        panel=0,
    )

    procedural_user_equipment = UserEquipment(
        radiated_power_w=11.0,
        height=11.5,
        mech_tilt_degs=78.0,
        panel=1,
    )

    # Create manual users (these would normally come from stage parsing)
    manual_user1 = StageUser(
        user_id=1,
        waypoints=MagicMock(),
        height=1.5,
        radius=0.5,
        position=Float3(0, 0, 0),
        user_equipment=manual_user_equipment,
    )
    manual_user2 = StageUser(
        user_id=2,
        waypoints=MagicMock(),
        height=1.5,
        radius=0.5,
        position=Float3(10, 10, 0),
        user_equipment=manual_user_equipment,
    )
    manual_users = [manual_user1, manual_user2]

    # Create all users (2 manual, 2 procedural)
    ue0 = User(
        is_manual=True, is_manual_mobility=True, is_indoor_mobility=False
    )  # Manual user 0
    ue1 = User(
        is_manual=False, is_manual_mobility=False, is_indoor_mobility=False
    )  # Procedural user 1
    ue2 = User(
        is_manual=True, is_manual_mobility=True, is_indoor_mobility=False
    )  # Manual user 2
    ue3 = User(
        is_manual=False, is_manual_mobility=False, is_indoor_mobility=False
    )  # Procedural user 3
    all_users = UserVec([ue0, ue1, ue2, ue3])

    # Create mock DB and MobilityConfig
    mock_db = MagicMock(spec=DBSettings)
    mock_db.name = "test_db"

    mock_mcfg = MagicMock(spec=MobilityConfig)
    mock_mcfg.scale = 0.05  # 1/scale = 20 units per meter

    # Mock _gen_default_user_equipment_from_asset to return our test UserEquipment
    with patch(
        "aodt.stage.ue_reader._gen_default_user_equipment_from_asset",
        return_value=procedural_user_equipment,
    ):
        user_equipments, error_code = collect_user_equipment(
            db=mock_db, mcfg=mock_mcfg, manual_users=manual_users, all_users=all_users
        )

    # Verify the function succeeded
    assert error_code == 0
    assert len(user_equipments) == 4

    # Verify manual users got their specific equipment (should be the same object reference)
    assert user_equipments[0] is manual_user_equipment  # Manual user 0
    assert user_equipments[2] is manual_user_equipment  # Manual user 2

    # Verify procedural users got copies of the default equipment
    assert (
        user_equipments[1] is not procedural_user_equipment
    )  # Procedural user 1 (deepcopy)
    assert (
        user_equipments[3] is not procedural_user_equipment
    )  # Procedural user 3 (deepcopy)

    # But the values should be the same
    for i in range(4):
        target_user_equipment = (
            manual_user_equipment
            if all_users[i].is_manual
            else procedural_user_equipment
        )
        assert (
            user_equipments[i].radiated_power_w
            == target_user_equipment.radiated_power_w
        )
        assert user_equipments[i].height == target_user_equipment.height
        assert user_equipments[i].mech_tilt_degs == target_user_equipment.mech_tilt_degs
        assert user_equipments[i].panel == target_user_equipment.panel

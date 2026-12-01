# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test node prim functionality."""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Dict, List, Type

from pydantic import ValidationError
import pytest

from aodt.fetcher.node_prim import (
    NodePrim,
    RUPrim,
    UEPrim,
    WaypointConfig,
    _check_add_node_config,
    _validate_ues,
    deploy_nodes_from_sim_config,
    validate_node_prims,
    _validate_points,
)
from aodt.fetcher.sim_config_parser import (
    AddNode,
    GPXConfig,
    Position,
    SimConfigNode,
    UpdateAttrGroup,
)
from aodt.fetcher.test_utils import make_projection_world
from aodt.fetcher.world_prim import GroundBounds
from aodt.utils.return_wrapper import Success, Failure
from aodt.fetcher.utils import Float3


# ============================================================================
# NodePrim Base Class Tests
# ============================================================================


def test_node_prim_default_values() -> None:
    """Test NodePrim default values."""
    node = NodePrim()

    assert node.id == -1
    assert node.positions_cartesian == []
    assert node.waypoints_cartesian == []
    assert node.height_m == 1.5


# ============================================================================
# RUPrim Tests
# ============================================================================


@dataclass
class RUPrimTestCase:
    """Test case for RUPrim class."""

    name: str
    init_data: Dict[str, object]
    expected_values: Dict[str, object]
    should_raise: bool = False


TEST_CASES_RU_PRIM = [
    RUPrimTestCase(
        name="default_values",
        init_data={},
        expected_values={
            "aerial_gnb_panel_type": 0,
            "aerial_gnb_radiated_power": 43.0,
            "aerial_gnb_carrier_freq": 3600.0,
            "aerial_gnb_fft_size": 4096,
            "aerial_gnb_subcarrier_spacing": 30,
            "aerial_gnb_mech_azimuth": 0.0,
            "aerial_gnb_mech_tilt": 0.0,
            "aerial_gnb_height": 2.5,
        },
    ),
    RUPrimTestCase(
        name="custom_values",
        init_data={
            "id": 10,
            "aerial_gnb_panel_type": 1,
            "aerial_gnb_radiated_power": 40.0,
            "aerial_gnb_fft_size": 2048,
            "aerial_gnb_subcarrier_spacing": 15,
            "aerial_gnb_mech_azimuth": 45.0,
            "aerial_gnb_mech_tilt": 10.0,
        },
        expected_values={
            "id": 10,
            "aerial_gnb_panel_type": 1,
            "aerial_gnb_radiated_power": 40.0,
            "aerial_gnb_fft_size": 2048,
            "aerial_gnb_subcarrier_spacing": 15,
            "aerial_gnb_mech_azimuth": 45.0,
            "aerial_gnb_mech_tilt": 10.0,
        },
    ),
    RUPrimTestCase(
        name="colon_aliases",
        init_data={
            "aerial:gnb:fft_size": 2048,
            "aerial:gnb:subcarrier_spacing": 60,
        },
        expected_values={
            "aerial_gnb_fft_size": 2048,
            "aerial_gnb_subcarrier_spacing": 60,
        },
    ),
    RUPrimTestCase(
        name="scs_float_from_yaml_or_asset",
        init_data={"aerial_gnb_subcarrier_spacing": 30.0},
        expected_values={"aerial_gnb_subcarrier_spacing": 30},
    ),
    RUPrimTestCase(
        name="invalid_carrier_freq",
        init_data={"aerial_gnb_carrier_freq": 0.0},  # Must be > 0
        expected_values={},
        should_raise=True,
    ),
    RUPrimTestCase(
        name="invalid_fft_size",
        init_data={"aerial_gnb_fft_size": 0},
        expected_values={},
        should_raise=True,
    ),
    RUPrimTestCase(
        name="invalid_subcarrier_spacing",
        init_data={"aerial_gnb_subcarrier_spacing": 45},
        expected_values={},
        should_raise=True,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_RU_PRIM,
    ids=[tc.name for tc in TEST_CASES_RU_PRIM],
)
def test_ru_prim_creation(test_case: RUPrimTestCase) -> None:
    """Test RUPrim creation with various inputs."""
    if test_case.should_raise:
        with pytest.raises(ValidationError):
            RUPrim.model_validate(test_case.init_data)
    else:
        ru = RUPrim.model_validate(test_case.init_data)
        for field_name, expected_value in test_case.expected_values.items():
            actual_value = getattr(ru, field_name)
            assert actual_value == pytest.approx(
                expected_value
            ), f"Field {field_name}: expected {expected_value}, got {actual_value}"


# ============================================================================
# UEPrim Tests
# ============================================================================


@dataclass
class UEPrimTestCase:
    """Test case for UEPrim class."""

    name: str
    init_data: Dict[str, object]
    expected_values: Dict[str, object]
    should_raise: bool = False


TEST_CASES_UE_PRIM = [
    UEPrimTestCase(
        name="default_values",
        init_data={},
        expected_values={
            "aerial_ue_panel_type": 0,
            "aerial_ue_initial_mech_azimuth": 0.0,
            "aerial_ue_mech_tilt": 45.0,
            "aerial_ue_radiated_power": 26.0,
            "aerial_ue_manual": True,
        },
    ),
    UEPrimTestCase(
        name="custom_values",
        init_data={
            "id": 100,
            "aerial_ue_panel_type": 2,
            "aerial_ue_radiated_power": 23.0,
        },
        expected_values={
            "id": 100,
            "aerial_ue_panel_type": 2,
            "aerial_ue_radiated_power": 23.0,
        },
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_UE_PRIM,
    ids=[tc.name for tc in TEST_CASES_UE_PRIM],
)
def test_ue_prim_creation(test_case: UEPrimTestCase) -> None:
    """Test UEPrim creation with various inputs."""
    if test_case.should_raise:
        with pytest.raises(ValidationError):
            UEPrim.model_validate(test_case.init_data)
    else:
        ue = UEPrim.model_validate(test_case.init_data)
        for field_name, expected_value in test_case.expected_values.items():
            actual_value = getattr(ue, field_name)
            assert actual_value == pytest.approx(
                expected_value
            ), f"Field {field_name}: expected {expected_value}, got {actual_value}"


# ============================================================================
# _validate_ues Tests
# ============================================================================


def _make_wp(x: float = 0, y: float = 0, z: float = 0) -> WaypointConfig:
    """Create a WaypointConfig with default params for tests."""
    return WaypointConfig(
        pos=Float3(x=x, y=y, z=z),
        speed=0.0,
        pause_duration=0.0,
        azimuth_offset=0.0,
        arrival_time=-1.0,
    )


def _create_ue_prim_for_validation(
    ue_id: int = 1,
    waypoints: List[WaypointConfig] | None = None,
    gpx_src: str = "",
) -> UEPrim:
    """Create a UEPrim for validation tests."""
    ue = UEPrim(id=ue_id)
    if waypoints is not None:
        ue.waypoints_cartesian = waypoints
    if gpx_src:
        ue.gpx_config = GPXConfig(src=gpx_src)
    return ue


@dataclass
class ValidateUesTestCase:
    """Test case for _validate_ues function."""

    name: str
    ues: Dict[int, UEPrim]
    expected_valid: bool


TEST_CASES_VALIDATE_UES = [
    ValidateUesTestCase(
        name="valid_ue_with_waypoints",
        ues={
            1: _create_ue_prim_for_validation(
                ue_id=1,
                waypoints=[_make_wp(0, 0, 0), _make_wp(10, 10, 0)],
            )
        },
        expected_valid=True,
    ),
    ValidateUesTestCase(
        name="valid_ue_with_gpx_source",
        ues={
            1: _create_ue_prim_for_validation(
                ue_id=1, waypoints=[], gpx_src="/path/to/track.gpx"
            )
        },
        expected_valid=True,
    ),
    ValidateUesTestCase(
        name="ue_with_no_waypoints_and_no_gpx",
        ues={1: _create_ue_prim_for_validation(ue_id=1, waypoints=[])},
        expected_valid=False,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_VALIDATE_UES,
    ids=[tc.name for tc in TEST_CASES_VALIDATE_UES],
)
def test_validate_ues(test_case: ValidateUesTestCase) -> None:
    """Test _validate_ues function."""
    result = _validate_ues(test_case.ues)
    assert result == test_case.expected_valid


# ============================================================================
# _check_add_node_config Tests
# ============================================================================


@dataclass
class CheckAddNodeTestCase:
    """Test case for _check_add_node_config function."""

    name: str
    add_cfg: AddNode
    node_cls: type
    expected_valid: bool


TEST_CASES_CHECK_ADD_NODE = [
    CheckAddNodeTestCase(
        name="ue_with_waypoints",
        add_cfg=AddNode(
            id=1,
            waypoints=[Position(pos={"x": 0, "y": 0, "z": 0})],
        ),
        node_cls=UEPrim,
        expected_valid=True,
    ),
    CheckAddNodeTestCase(
        name="ue_with_gpx",
        add_cfg=AddNode(id=1, gpx=GPXConfig(src="/path/to/track.gpx")),
        node_cls=UEPrim,
        expected_valid=True,
    ),
    CheckAddNodeTestCase(
        name="ru_with_position",
        add_cfg=AddNode(id=1, position=Position(pos={"x": 0, "y": 0, "z": 1.0})),
        node_cls=RUPrim,
        expected_valid=True,
    ),
    CheckAddNodeTestCase(
        name="ru_with_gpx_rejected",
        add_cfg=AddNode(id=1, gpx=GPXConfig(src="/path/to/track.gpx")),
        node_cls=RUPrim,
        expected_valid=False,
    ),
    CheckAddNodeTestCase(
        name="ru_with_waypoints_rejected",
        add_cfg=AddNode(
            id=1,
            waypoints=[Position(pos={"x": 0, "y": 0, "z": 0})],
        ),
        node_cls=RUPrim,
        expected_valid=False,
    ),
    CheckAddNodeTestCase(
        name="ue_with_waypoints_and_gpx_rejected",
        add_cfg=AddNode(
            id=1,
            waypoints=[Position(pos={"x": 0, "y": 0, "z": 0})],
            gpx=GPXConfig(src="/path/to/track.gpx"),
        ),
        node_cls=UEPrim,
        expected_valid=False,
    ),
    CheckAddNodeTestCase(
        name="ue_with_nothing_rejected",
        add_cfg=AddNode(id=1),
        node_cls=UEPrim,
        expected_valid=False,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_CHECK_ADD_NODE,
    ids=[tc.name for tc in TEST_CASES_CHECK_ADD_NODE],
)
def test_check_add_node_config(test_case: CheckAddNodeTestCase) -> None:
    """Test _check_add_node_config function."""
    result = _check_add_node_config(test_case.add_cfg, test_case.node_cls)
    if test_case.expected_valid:
        assert isinstance(result, Success)
    else:
        assert isinstance(result, Failure)


# ============================================================================
# validate_node_prims Tests
# ============================================================================


def _create_ru_prim_for_validation(
    ru_id: int = 1,
    carrier_freq: float = 3600.0,
    fft_size: int = 4096,
    subcarrier_spacing: int = 30,
) -> RUPrim:
    """Create an RUPrim for validation tests."""
    return RUPrim.model_validate(
        {
            "id": ru_id,
            "aerial_gnb_carrier_freq": carrier_freq,
            "aerial_gnb_fft_size": fft_size,
            "aerial_gnb_subcarrier_spacing": subcarrier_spacing,
        }
    )


@dataclass
class ValidateNodePrimsTestCase:
    """Test case for validate_node_prims function."""

    name: str
    rus: Dict[int, RUPrim]
    ues: Dict[int, UEPrim]
    expected_valid: bool
    expected_log_parts: List[str]


TEST_CASES_VALIDATE_NODE_PRIMS = [
    ValidateNodePrimsTestCase(
        name="valid_complete_setup",
        rus={1: _create_ru_prim_for_validation(ru_id=1)},
        ues={
            1: _create_ue_prim_for_validation(
                ue_id=1,
                waypoints=[_make_wp(0, 0, 0)],
            )
        },
        expected_valid=True,
        expected_log_parts=[],
    ),
    ValidateNodePrimsTestCase(
        name="empty_rus",
        rus={},
        ues={
            1: _create_ue_prim_for_validation(
                ue_id=1,
                waypoints=[_make_wp(0, 0, 0)],
            )
        },
        expected_valid=False,
        expected_log_parts=["No RUs provided"],
    ),
    ValidateNodePrimsTestCase(
        name="empty_ues",
        rus={1: _create_ru_prim_for_validation(ru_id=1)},
        ues={},
        expected_valid=True,
        expected_log_parts=[],
    ),
    ValidateNodePrimsTestCase(
        name="fft_mismatch_logs_ru_ids",
        rus={
            1: _create_ru_prim_for_validation(ru_id=1, fft_size=4096),
            7: _create_ru_prim_for_validation(ru_id=7, fft_size=256),
        },
        ues={},
        expected_valid=False,
        expected_log_parts=["aerial_gnb_fft_size", "1", "7", "4096", "256"],
    ),
    ValidateNodePrimsTestCase(
        name="scs_mismatch_logs_ru_ids",
        rus={
            1: _create_ru_prim_for_validation(ru_id=1, subcarrier_spacing=30),
            2: _create_ru_prim_for_validation(ru_id=2, subcarrier_spacing=60),
        },
        ues={},
        expected_valid=False,
        expected_log_parts=["aerial_gnb_subcarrier_spacing", "1", "2", "30", "60"],
    ),
    ValidateNodePrimsTestCase(
        name="carrier_mismatch_logs_ru_ids",
        rus={
            1: _create_ru_prim_for_validation(ru_id=1, carrier_freq=3600.0),
            3: _create_ru_prim_for_validation(ru_id=3, carrier_freq=3619.0),
        },
        ues={},
        expected_valid=False,
        expected_log_parts=["aerial_gnb_carrier_freq", "1", "3", "3600", "3619"],
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_VALIDATE_NODE_PRIMS,
    ids=[tc.name for tc in TEST_CASES_VALIDATE_NODE_PRIMS],
)
def test_validate_node_prims(
    test_case: ValidateNodePrimsTestCase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test validate_node_prims function."""
    with caplog.at_level(logging.ERROR):
        result = validate_node_prims(test_case.rus, test_case.ues)
    assert result == test_case.expected_valid
    for part in test_case.expected_log_parts:
        assert part in caplog.text


@dataclass
class ValidatepointsTestCase:
    """Test case for _validate_waypoints."""

    name: str
    waypoints: List[Position]
    expected_success: bool
    expected_dim: int  # only meaningful when expected_success is True


TEST_CASES_VALIDATE_POINTS = [
    ValidatepointsTestCase(
        name="all_xy_is_2d",
        waypoints=[Position(pos={"x": 0.0, "y": 0.0})],
        expected_success=True,
        expected_dim=2,
    ),
    ValidatepointsTestCase(
        name="all_lat_lon_is_2d",
        waypoints=[Position(pos={"lat": 0.0, "lon": 0.0})],
        expected_success=True,
        expected_dim=2,
    ),
    ValidatepointsTestCase(
        name="all_xyz_is_3d",
        waypoints=[Position(pos={"x": 0.0, "y": 0.0, "z": 0.1})],
        expected_success=True,
        expected_dim=3,
    ),
    ValidatepointsTestCase(
        name="all_lat_lon_alt_is_3d",
        waypoints=[Position(pos={"lat": 0.0, "lon": 0.0, "alt": 2.0})],
        expected_success=True,
        expected_dim=3,
    ),
    ValidatepointsTestCase(
        name="mixed_2d_and_3d_rejected",
        waypoints=[
            Position(pos={"x": 0.0, "y": 0.0}),
            Position(pos={"x": 0.01, "y": 0.01, "z": 0.01}),
        ],
        expected_success=False,
        expected_dim=0,
    ),
    ValidatepointsTestCase(
        name="partial_key_set_rejected",
        waypoints=[Position(pos={"lat": 0.0, "lon": 0.0, "z": 1.0})],
        expected_success=False,
        expected_dim=0,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_VALIDATE_POINTS,
    ids=[tc.name for tc in TEST_CASES_VALIDATE_POINTS],
)
def test_validate_points(test_case: ValidatepointsTestCase) -> None:
    """Test points dimension validation."""
    result = _validate_points(test_case.waypoints)

    if test_case.expected_success:
        assert isinstance(result, Success)
        assert result.value == test_case.expected_dim
    else:
        assert isinstance(result, Failure)


@dataclass
class DeployNodesTestCase:
    """Test case for deploy_nodes_from_sim_config."""

    name: str
    node_cls: Type[NodePrim]
    has_position: bool
    has_waypoints: bool  # if True, two 3D {x, y, z} waypoints
    has_gpx: bool
    expected_success: bool
    expected_wp_dim: int = 0  # only checked when has_waypoints and success


TEST_CASES_DEPLOY_NODES = [
    # Valid singletons
    DeployNodesTestCase(
        name="ru_position_only",
        node_cls=RUPrim,
        has_position=True,
        has_waypoints=False,
        has_gpx=False,
        expected_success=True,
    ),
    DeployNodesTestCase(
        name="ue_position_only",
        node_cls=UEPrim,
        has_position=True,
        has_waypoints=False,
        has_gpx=False,
        expected_success=False,
    ),
    DeployNodesTestCase(
        name="ue_waypoints_only",
        node_cls=UEPrim,
        has_position=False,
        has_waypoints=True,
        has_gpx=False,
        expected_success=True,
        expected_wp_dim=3,
    ),
    DeployNodesTestCase(
        name="ue_gpx_only",
        node_cls=UEPrim,
        has_position=False,
        has_waypoints=False,
        has_gpx=True,
        expected_success=True,
    ),
    # RU forbids waypoints and GPX
    DeployNodesTestCase(
        name="ru_waypoints_rejected",
        node_cls=RUPrim,
        has_position=False,
        has_waypoints=True,
        has_gpx=False,
        expected_success=False,
    ),
    DeployNodesTestCase(
        name="ru_gpx_rejected",
        node_cls=RUPrim,
        has_position=False,
        has_waypoints=False,
        has_gpx=True,
        expected_success=False,
    ),
    # Mutual exclusion
    DeployNodesTestCase(
        name="ue_position_and_waypoints_rejected",
        node_cls=UEPrim,
        has_position=True,
        has_waypoints=True,
        has_gpx=False,
        expected_success=False,
    ),
    DeployNodesTestCase(
        name="ue_waypoints_and_gpx_rejected",
        node_cls=UEPrim,
        has_position=False,
        has_waypoints=True,
        has_gpx=True,
        expected_success=False,
    ),
    # Empty add entry
    DeployNodesTestCase(
        name="ue_nothing_provided_rejected",
        node_cls=UEPrim,
        has_position=False,
        has_waypoints=False,
        has_gpx=False,
        expected_success=False,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_DEPLOY_NODES,
    ids=[tc.name for tc in TEST_CASES_DEPLOY_NODES],
)
def test_deploy_nodes_from_sim_config(
    tmp_path: Path,
    test_case: DeployNodesTestCase,
) -> None:
    """Cover the full add-entry matrix for RU/UE deployment."""
    asset_file = tmp_path / "asset.json"
    asset_file.write_text('{"name": "X"}')

    add_cfg = AddNode(id=1)
    if test_case.has_position:
        add_cfg.position = Position(pos={"x": 0.0, "y": 0.0, "z": 0.01})
    if test_case.has_waypoints:
        add_cfg.waypoints = [
            Position(pos={"x": 0.0, "y": 0.0, "z": 0.01}),
            Position(pos={"x": 0.05, "y": 0.05, "z": 0.01}),
        ]
    if test_case.has_gpx:
        add_cfg.gpx = GPXConfig(src="dummy.gpx")

    cfg = SimConfigNode(default=str(asset_file), add=[add_cfg])
    world = make_projection_world(meters_per_unit=0.01)

    result = deploy_nodes_from_sim_config(test_case.node_cls, cfg, world)

    if test_case.expected_success:
        assert isinstance(result, Success)
        node = result.value[1]
        if test_case.has_position:
            assert len(node.positions_cartesian) == 1
        if test_case.has_waypoints:
            assert len(node.waypoints_cartesian) == 2
            assert node.wp_dim == test_case.expected_wp_dim
        if test_case.has_gpx:
            assert node.gpx_config.src == "dummy.gpx"
    else:
        assert isinstance(result, Failure)


def _make_add_node_with_gpx(node_id: int) -> AddNode:
    """Create a UE add config backed by a GPX source."""
    add_cfg = AddNode(id=node_id)
    add_cfg.gpx = GPXConfig(src=f"ue_{node_id}.gpx")
    return add_cfg


def _make_add_node_with_waypoints(node_id: int) -> AddNode:
    """Create a UE add config backed by manual waypoints."""
    add_cfg = AddNode(id=node_id)
    add_cfg.waypoints = [
        Position(pos={"x": 0.0, "y": 0.0, "z": 0.01}),
        Position(pos={"x": 0.05, "y": 0.05, "z": 0.01}),
    ]
    return add_cfg


@pytest.mark.parametrize(
    ("add_nodes", "expected_ids"),
    [
        (
            [
                _make_add_node_with_waypoints(1),
                _make_add_node_with_gpx(2),
                _make_add_node_with_waypoints(3),
            ],
            [2],
        ),
        (
            [
                _make_add_node_with_gpx(1),
                _make_add_node_with_gpx(2),
            ],
            [1, 2],
        ),
        (
            [
                _make_add_node_with_waypoints(1),
                _make_add_node_with_waypoints(2),
            ],
            [],
        ),
    ],
    ids=["mixed_gpx_and_manual", "all_gpx", "no_gpx"],
)
def test_deploy_nodes_from_sim_config_ue_gpx_only(
    tmp_path: Path,
    add_nodes: List[AddNode],
    expected_ids: List[int],
) -> None:
    """UE GPX-only deployment skips non-GPX UE add entries."""
    asset_file = tmp_path / "asset.json"
    asset_file.write_text('{"name": "X"}')
    cfg = SimConfigNode(default=str(asset_file), add=add_nodes)
    world = make_projection_world(meters_per_unit=0.01)

    result = deploy_nodes_from_sim_config(UEPrim, cfg, world, ue_gpx_only=True)

    assert isinstance(result, Success)
    assert list(result.value.keys()) == expected_ids
    for ue_id in expected_ids:
        assert result.value[ue_id].gpx_config.src == f"ue_{ue_id}.gpx"


def test_deploy_nodes_from_sim_config_ue_gpx_only_skips_updates_for_skipped_ues(
    tmp_path: Path,
) -> None:
    """UE GPX-only deployment ignores explicit updates for skipped UE ids."""
    asset_file = tmp_path / "asset.json"
    asset_file.write_text('{"name": "X"}')
    cfg = SimConfigNode(
        default=str(asset_file),
        add=[
            _make_add_node_with_waypoints(1),
            _make_add_node_with_gpx(2),
        ],
        update=[
            UpdateAttrGroup(ids=[1], attributes={"height_m": 3.0}),
            UpdateAttrGroup(ids=[2], attributes={"height_m": 4.0}),
        ],
    )
    world = make_projection_world(meters_per_unit=0.01)

    result = deploy_nodes_from_sim_config(UEPrim, cfg, world, ue_gpx_only=True)

    assert isinstance(result, Success)
    assert list(result.value.keys()) == [2]
    assert result.value[2].height_m == pytest.approx(4.0)


# ============================================================================
# Cartesian positions are metres: stage-unit values off the map are refused
# ============================================================================


@pytest.mark.parametrize(
    ("node_cls", "add_cfg", "label"),
    [
        (
            RUPrim,
            AddNode(id=4, position=Position(pos={"x": 30.0, "y": 0.0})),
            "RU 4 position.pos",
        ),
        (
            UEPrim,
            AddNode(
                id=9,
                waypoints=[
                    Position(pos={"x": 0.0, "y": 0.0}),
                    Position(pos={"x": 0.0, "y": -80.0}),
                ],
            ),
            "UE 9 waypoints[1].pos",
        ),
    ],
    ids=["ru_position", "ue_waypoint"],
)
def test_deploy_refuses_a_point_off_the_map(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    node_cls: Type[NodePrim],
    add_cfg: AddNode,
    label: str,
) -> None:
    """A stage-unit value read as metres lands off the map and names its node."""
    asset_file = tmp_path / "asset.json"
    asset_file.write_text('{"name": "X"}')
    world = make_projection_world(meters_per_unit=0.01)
    world.ground_bounds = GroundBounds(-100.0, -100.0, 5.0, 100.0, 100.0, 5.0)
    caplog.set_level(logging.ERROR)

    result = deploy_nodes_from_sim_config(
        node_cls, SimConfigNode(default=str(asset_file), add=[add_cfg]), world
    )

    assert isinstance(result, Failure)
    assert f"{label}: cartesian coordinates are metres" in caplog.text


def test_deploy_converts_metres_to_stage_units(tmp_path: Path) -> None:
    """An RU at (0.5 m, -0.25 m, 3 m) sits at (50, -25, 300) on a centimetre stage."""
    asset_file = tmp_path / "asset.json"
    asset_file.write_text('{"name": "X"}')
    world = make_projection_world(meters_per_unit=0.01)
    world.ground_bounds = GroundBounds(-100.0, -100.0, 5.0, 100.0, 100.0, 5.0)
    cfg = SimConfigNode(
        default=str(asset_file),
        add=[AddNode(id=1, position=Position(pos={"x": 0.5, "y": -0.25, "z": 3.0}))],
    )

    result = deploy_nodes_from_sim_config(RUPrim, cfg, world)

    assert isinstance(result, Success)
    assert result.value[1].positions_cartesian[0].to_tuple() == pytest.approx(
        (50.0, -25.0, 300.0)
    )

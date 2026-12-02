# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test mobility handler functions."""

from unittest import mock
from typing import Tuple, List
import math
import pytest
from pxr import Usd
from mobility_model.adapters.aodt import MobilityParams
from aodt.sim.mobility_handler import (
    handler_mobility_stage,
    stage_users_to_manual_users,
    handler_mobility_sim,
    update_user_equipment,
    run_and_validate_mobility,
)
from aodt.connector.omni_messages import (
    StageUser,
    UserWaypoints,
)
from aodt.mobility import (  # type: ignore[attr-defined]
    BoundingAreaInfo,
    MobilityConfig,
    MobilityState,
    UserVec,
    UserEquipment,
    WaypointParams,
    Scatterer,
)
from aodt.utils import (  # type: ignore[attr-defined]
    Float3,
    Int3,
    Float3Vec,
    Int3Vec,
    Float2,
)
from aodt.database import DBSettings  # type: ignore[attr-defined]
from aodt.connector.sim_state import SimulationState, SimState


def test_read_spawn_zone_failure() -> None:
    """Test failure when reading spawn zone bounding box."""
    mock_stage = mock.Mock(spec=Usd.Stage)

    with mock.patch(
        "aodt.sim.mobility_handler.read_mobility_params"
    ) as mock_read_bbox, mock.patch(
        "aodt.sim.mobility_handler.read_spawn_zone_bounding_area"
    ) as mock_read_mobility, mock.patch(
        "aodt.sim.mobility_handler.read_manual_users"
    ) as mock_read_users:
        mock_read_bbox.side_effect = Exception("Failed to read spawn zone")

        result = handler_mobility_stage(mock_stage)

        assert result == (None, [], 0, -2)
        mock_read_bbox.assert_called_once_with(mock_stage)
        mock_read_mobility.assert_not_called()
        mock_read_users.assert_not_called()


def test_read_mobility_params_failure() -> None:
    """Test failure when reading mobility parameters."""
    mock_stage = mock.Mock(spec=Usd.Stage)
    mock_bbi = mock.Mock(spec=BoundingAreaInfo)

    with mock.patch(
        "aodt.sim.mobility_handler.read_mobility_params"
    ) as mock_read_bbox, mock.patch(
        "aodt.sim.mobility_handler.read_spawn_zone_bounding_area"
    ) as mock_read_mobility, mock.patch(
        "aodt.sim.mobility_handler.read_manual_users"
    ):
        mock_read_bbox.return_value = mock_bbi
        mock_read_mobility.side_effect = Exception("Failed to read mobility config")

        result = handler_mobility_stage(mock_stage)

        assert result == (None, [], 0, -2)
        mock_read_bbox.assert_called_once_with(mock_stage)
        mock_read_mobility.assert_called_once_with(mock_stage)


def test_read_manual_users_failure() -> None:
    """Test failure when reading manual users."""
    mock_stage = mock.Mock(spec=Usd.Stage)
    mock_bbi = mock.Mock(spec=BoundingAreaInfo)
    mock_mobility = mock.Mock(spec=MobilityConfig)

    with mock.patch(
        "aodt.sim.mobility_handler.read_spawn_zone_bounding_area"
    ) as mock_read_bbox, mock.patch(
        "aodt.sim.mobility_handler.read_mobility_params"
    ) as mock_read_mobility, mock.patch(
        "aodt.sim.mobility_handler.read_manual_users"
    ) as mock_read_users:
        mock_read_bbox.return_value = mock_bbi
        mock_read_mobility.return_value = mock_mobility
        mock_read_users.return_value = (-1, [], 0)

        result = handler_mobility_stage(mock_stage)

        assert result == (None, [], 0, -1)
        mock_read_mobility.assert_called_once_with(mock_stage)
        mock_read_users.assert_called_once_with(mock_stage)


def _generate_ues_setup() -> Tuple[Float3Vec, Int3Vec, Int3Vec, MobilityConfig]:
    vertices = Float3Vec(
        [
            Float3(0.0, 0.0, 0.0),  # V0
            Float3(1.0, 0.0, 0.0),  # V1
            Float3(0.5, 1.0, 0.0),  # V2
            Float3(1.5, 1.0, 0.0),  # V3
            Float3(2.0, 0.0, 0.0),  # V4
            Float3(0.5, 0.0, 0.0),  # V5
            Float3(1.5, 0.0, 0.0),  # V6
            Float3(1.0, 1.0, 0.0),  # V7
        ]
    )

    triangles_outdoor = Int3Vec(
        [
            Int3(0, 1, 2),  # Triangle 1 (V0, V1, V2)
            Int3(1, 3, 2),  # Triangle 2 (V1, V3, V2), shares V1 and V2 with Triangle 1
            Int3(1, 4, 3),  # Triangle 3 (V1, V4, V3), shares V1 and V3 with Triangle 2
            Int3(
                3, 4, 2
            ),  # Triangle 4 (V3, V4, V2), shares V3 and V2 with Triangle 2 and 3
        ]
    )
    triangles_indoor = Int3Vec(
        [
            Int3(4, 5, 6),  # Triangle 1 (V4, V5, V6)
            Int3(5, 6, 7),  # Triangle 2 (V5, V6, V7), shares V5 and V6 with Triangle 1
            Int3(1, 4, 3),  # Triangle 3 (V6, V7, V3), shares V6 and V7 with Triangle 2
        ]
    )
    mm_config = MobilityConfig(
        duration=10.0,
        interval=5.0,
        slot_symbol_mode=False,
        batches=100,
        slots_per_batch=10,
        samples_per_slot=1000,
        users=50,
        percentage_indoor_users=0.0,
        speed=Float2(10.0, 20.0),
        is_seeded=True,
        seed=42,
        scale=2.5,
        panel_gnb="gnb_panel_1",
        panel_ue="ue_panel_1",
        height_ue=1.75,
    )

    return vertices, triangles_outdoor, triangles_indoor, mm_config


def test_stage_users_to_manual_users_populated() -> None:
    """Test stage_users_to_manual_users with actual populated users and verification."""
    vertices, outdoor_triangles, indoor_triangles, _ = _generate_ues_setup()
    state = MobilityState(vertices, outdoor_triangles, indoor_triangles)
    stage_users = [
        StageUser(
            user_id=1,
            height=1.8,
            radius=0.3,
            waypoints=UserWaypoints(
                points=[Float3(x=0.0, y=0.0, z=0.0), Float3(x=1.0, y=0.0, z=0.0)],
                is_user_defined=True,
            ),
            position=Float3(x=0.0, y=0.0, z=0.0),
        ),
        StageUser(
            user_id=2,
            height=1.7,
            radius=0.3,
            waypoints=UserWaypoints(
                points=[Float3(x=2.0, y=0.0, z=0.0)], is_user_defined=False
            ),
            position=Float3(x=2.0, y=0.0, z=0.0),
        ),
        StageUser(
            user_id=3,
            height=1.9,
            radius=0.3,
            waypoints=UserWaypoints(
                points=[
                    Float3(x=0.5, y=0.0, z=0.0),
                    Float3(x=0.6, y=0.0, z=0.0),
                    Float3(x=0.7, y=0.0, z=0.0),
                ],
                is_user_defined=True,
                waypoint_params=[
                    WaypointParams(
                        speed_mps=1.5,
                        pause_duration_seconds=2.0,
                        azimuth_offset_rad=math.pi / 4,
                    ),
                    WaypointParams(
                        speed_mps=2.0,
                        pause_duration_seconds=1.0,
                        azimuth_offset_rad=math.pi / 2,
                    ),
                    WaypointParams(
                        speed_mps=1.0,
                        pause_duration_seconds=3.0,
                        azimuth_offset_rad=math.pi / 6,
                    ),
                ],
            ),
            position=Float3(x=1.5, y=0.0, z=0.0),
        ),
    ]

    prior_users, result = stage_users_to_manual_users(state, stage_users)
    assert result == 0
    assert len(prior_users) == 3

    # first user (user-defined waypoints, no params)
    user1 = prior_users[0]
    assert len(user1.batch_waypoints) == 1, "expected one batch for first user"
    assert len(user1.batch_waypoints[0]) == 2, "expected two waypoints for first user"
    wp1_0 = user1.batch_waypoints[0][0]
    assert wp1_0.point == Float3(0.0, 0.0, 0.0)
    assert wp1_0.id == 0
    assert wp1_0.stop_sec == 0
    assert wp1_0.speed_mps == 0
    assert wp1_0.azimuth_offset_rad == 0
    wp1_1 = user1.batch_waypoints[0][1]
    assert wp1_1.point == Float3(1.0, 0.0, 0.0)
    assert wp1_1.id == 0
    assert wp1_1.stop_sec == 0
    assert wp1_1.speed_mps == 0
    assert wp1_1.azimuth_offset_rad == 0
    assert user1.is_manual
    assert user1.is_manual_mobility
    assert user1.user_id == 1

    # second user (single waypoint, not user-defined)
    user2 = prior_users[1]
    assert len(user2.batch_waypoints) == 1, "expected one batch for second user"
    assert len(user2.batch_waypoints[0]) == 1, "expected one waypoint for second user"
    wp2_0 = user2.batch_waypoints[0][0]
    assert wp2_0.point == Float3(2.0, 0.0, 0.0)
    assert wp2_0.id == 3
    assert wp2_0.stop_sec == 0
    assert wp2_0.speed_mps == 0
    assert wp2_0.azimuth_offset_rad == 0
    assert user2.is_manual
    assert not user2.is_manual_mobility
    assert user2.user_id == 2

    # third user (user-defined waypoints with parameters)
    user3 = prior_users[2]
    assert len(user3.batch_waypoints) == 1, "expected one batch for third user"
    assert len(user3.batch_waypoints[0]) == 3, "expected three waypoints for third user"

    wp3_0 = user3.batch_waypoints[0][0]
    assert wp3_0.point == Float3(0.5, 0.0, 0.0)
    assert wp3_0.stop_sec == 2.0
    assert wp3_0.speed_mps == 1.5
    assert wp3_0.azimuth_offset_rad == pytest.approx(math.pi / 4)

    wp3_1 = user3.batch_waypoints[0][1]
    assert wp3_1.point == Float3(0.6, 0.0, 0.0)
    assert wp3_1.stop_sec == 1.0
    assert wp3_1.speed_mps == 2.0
    assert wp3_1.azimuth_offset_rad == pytest.approx(math.pi / 2)

    wp3_2 = user3.batch_waypoints[0][2]
    assert wp3_2.point == Float3(0.7, 0.0, 0.0)
    assert wp3_2.stop_sec == 3.0
    assert wp3_2.speed_mps == 1.0
    assert wp3_2.azimuth_offset_rad == pytest.approx(math.pi / 6)

    assert user3.is_manual
    assert user3.is_manual_mobility
    assert user3.user_id == 3


def test_handler_mobility_sim_invalid_state() -> None:
    """Test handler_mobility_sim when simulation state is invalid."""
    sim_state = mock.Mock(spec=SimulationState)
    sim_state.state = SimState.ONGOING_SIM  # Invalid state

    mstate = MobilityState(Float3Vec(), Int3Vec(), Int3Vec())
    mobility_params = mock.Mock(spec=MobilityParams)
    stage_users = [
        StageUser(
            user_id=1,
            height=1.8,
            radius=0.3,
            waypoints=UserWaypoints(
                points=[Float3(x=0.0, y=0.0, z=0.0)], is_user_defined=True
            ),
        )
    ]

    result = handler_mobility_sim(
        db_settings=DBSettings(address="localhost", name="test_db", port=9000),
        sim_state=sim_state,
        mstate=mstate,
        mobility_params=mobility_params,
        stage_users=stage_users,
        total_user_count=1,
    )

    assert result == -1


@mock.patch("aodt.sim.mobility_handler.check_nvml_health")
@mock.patch("aodt.sim.mobility_handler.create_database_and_tables")
@mock.patch("aodt.sim.mobility_handler.clear_mobility_tables_and_data")
@mock.patch("aodt.sim.mobility_handler.run_and_validate_mobility")
@mock.patch("aodt.sim.mobility_handler.collect_user_equipment")
@mock.patch("aodt.sim.mobility_handler.update_user_equipment")
@mock.patch("aodt.sim.mobility_handler.validate_and_write_mobility_data_to_db")
@mock.patch("aodt.sim.mobility_handler.clear_table")
@mock.patch("aodt.sim.mobility_handler.calculate_time_steps_and_params")
@mock.patch("aodt.sim.mobility_handler.add_time_info_to_db")
def test_handler_mobility_sim_success(  # type: ignore[misc]
    mock_add_time_info: mock.Mock,
    mock_calculate_time: mock.Mock,
    mock_clear_table: mock.Mock,
    mock_validate_write: mock.Mock,
    mock_update_user_equipment: mock.Mock,
    mock_collect_user_equipment: mock.Mock,
    mock_run_validate: mock.Mock,
    mock_clear_tables: mock.Mock,
    mock_create_db: mock.Mock,
    mock_check_nvml: mock.Mock,
) -> None:
    """Test successful execution of handler_mobility_sim."""
    sim_state = SimulationState()
    # pylint: disable-next=protected-access
    sim_state._state = SimState.INIT.value

    mstate = mock.Mock(spec=MobilityState)
    mstate.generate_ue_mobility.return_value = 0
    mock_user = mock.Mock()
    mock_user.flattened_samples = [1, 2, 3]  # Sample data
    mock_scatterer = mock.MagicMock(spec=Scatterer)
    mock_scatterer.batch_samples = [[1, 2, 3]]  # Sample data
    mstate.mobility_users = [mock_user]
    mstate.mobility_scatterers = [mock_scatterer]  # Empty list for scatterers
    mstate.add_manual_user.return_value = 0
    mstate.deploy_user_equipment.return_value = 0

    mcfg = mock.Mock(spec=MobilityConfig)
    mcfg.slots_per_batch = 10
    mcfg.samples_per_slot = 5
    mcfg.batches = 2
    mcfg.slot_symbol_mode = "mode1"
    mcfg.scale = 1.0
    mstate.mm_config = mcfg

    default_user_equipment = UserEquipment(
        radiated_power_w=20.0,
        height=5.0,
        mech_tilt_degs=1.0,
        panel=0,
    )

    bbi = mock.Mock()
    stage_users = [
        StageUser(
            user_id=1,
            waypoints=UserWaypoints(
                points=[Float3(x=0.0, y=0.0, z=0.0)], is_user_defined=True
            ),
            user_equipment=default_user_equipment,
        )
    ]

    mobility_params = mock.Mock(spec=MobilityParams)
    mobility_params.mcfg = mcfg
    mobility_params.bbi = bbi
    mobility_params.enable_urban_mobility = False
    mobility_params.enable_channel_model_3gpp = False

    mock_check_nvml.return_value = 0
    mock_create_db.return_value = 0
    mock_clear_tables.return_value = 0
    mock_run_validate.return_value = 0
    mock_collect_user_equipment.return_value = ([default_user_equipment], 0)
    mock_update_user_equipment.return_value = 0
    mock_validate_write.return_value = 0
    mock_clear_table.return_value = 0
    mock_calculate_time.return_value = (
        [],
        mock.Mock(),
    )  # returns (time_steps, time_params)
    mock_add_time_info.return_value = 0

    result = handler_mobility_sim(
        sim_state=sim_state,
        mstate=mstate,
        mobility_params=mobility_params,
        stage_users=stage_users,
        total_user_count=1,
        db_settings=DBSettings(address="localhost", name="test_db", port=9000),
    )

    assert result == 0
    mock_create_db.assert_called_once()
    mock_clear_table.assert_called_once()
    mock_validate_write.assert_called_once()
    mock_add_time_info.assert_called_once()
    assert sim_state.get_state() == SimState.MOBILITY_AVAILABLE


def test_update_user_equipment_mismatched_counts() -> None:
    """Test update_user_equipment fails when user count doesn't match equipment count."""
    vertices, outdoor_triangles, indoor_triangles, mm_config = _generate_ues_setup()
    equipment_list_short = [
        UserEquipment(
            radiated_power_w=20.0,
            height=5.0,
            mech_tilt_degs=1.0,
            panel=3,
        )
    ]
    mm_config.users = len(equipment_list_short) + 1  # more users than equipment
    state = MobilityState(vertices, outdoor_triangles, indoor_triangles)
    state.set_mm_config(mm_config)

    assert state.generate_ue_mobility(spawn_zone=None, prior_users=UserVec([])) == 0
    assert update_user_equipment(state, equipment_list_short) == -1


def test_update_user_equipment_successful() -> None:
    """Test successful update of all user equipment parameters."""
    vertices, outdoor_triangles, indoor_triangles, mm_config = _generate_ues_setup()
    equipment_list = [
        UserEquipment(
            radiated_power_w=20.0,
            height=5.0,
            mech_tilt_degs=1.0,
            panel=3,
        ),
        UserEquipment(
            radiated_power_w=25.0,
            height=4.0,
            mech_tilt_degs=2.0,
            panel=2,
        ),
        UserEquipment(
            radiated_power_w=15.0,
            height=6.0,
            mech_tilt_degs=0.5,
            panel=1,
        ),
    ]
    state = MobilityState(vertices, outdoor_triangles, indoor_triangles)
    mm_config.users = len(equipment_list)
    state.set_mm_config(mm_config)

    assert state.generate_ue_mobility(spawn_zone=None, prior_users=UserVec([])) == 0

    assert update_user_equipment(state, equipment_list) == 0
    for idx, equipment in enumerate(equipment_list):
        user = state.mobility_users[idx].params
        assert user.radiated_power_w == equipment.radiated_power_w
        assert user.height == equipment.height
        assert user.mech_tilt_degs == equipment.mech_tilt_degs
        assert user.panel == equipment.panel


def test_update_user_equipment_no_users() -> None:
    """Test update_user_equipment fails when mobility state has no users."""
    vertices, outdoor_triangles, indoor_triangles, mm_config = _generate_ues_setup()
    state = MobilityState(vertices, outdoor_triangles, indoor_triangles)
    mm_config.users = 0  # no users
    state.set_mm_config(mm_config)

    equipment_list = [
        UserEquipment(
            radiated_power_w=20.0,
            height=5.0,
            mech_tilt_degs=1.0,
            panel=3,
        )
    ]
    assert update_user_equipment(state, equipment_list) == -1


def test_run_and_validate_mobility_no_users() -> None:
    """Test run_and_validate_mobility fails when mobility state is invalid."""
    mobility_params = mock.Mock(spec=MobilityParams)
    bbi = BoundingAreaInfo(
        [
            Float3(0.0, 0.0, 0.0),
            Float3(1.0, 0.0, 0.0),
            Float3(1.0, 1.0, 0.0),
            Float3(0.0, 1.0, 0.0),
        ]
    )
    vertices, outdoor_triangles, indoor_triangles, mm_config = _generate_ues_setup()
    state = MobilityState(vertices, outdoor_triangles, indoor_triangles)
    mm_config.users = 0  # no users
    state.set_mm_config(mm_config)

    mobility_params.enable_urban_mobility = False
    mobility_params.enable_channel_model_3gpp = False
    mobility_params.bbi = bbi
    mobility_params.mcfg = mm_config

    stage_users: List[StageUser] = []
    ret = run_and_validate_mobility(
        mm_config.users, stage_users, mobility_params, state
    )
    assert ret == -1
    assert len(state.mobility_users) == 0

# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test simulation handlers."""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
from unittest import mock
import pytest
import numpy as np
from aodt.sim.sim_entrypoint import (
    handle_write_db_and_assets_request,
    handle_db_update_request,
    handle_open_scene_request_stage,
    handle_open_scene_request_sim,
    handle_antenna_panels_request,
    handle_active_element_patterns_request_sim,
    handle_mobility_request_stage,
    handle_mobility_request_sim,
    handle_start_sim_request_stage,
    handle_start_sim_request_sim,
    StateManager,
    SharedState,
    default_opt_in_tables,
)
from aodt.connector.omni_messages import (
    WriteDbAndAssetsRequest,
    WriteDbAndAssetsReply,
    DbUpdateRequest,
    OpenSceneRequest,
    # AntennaPattern,
    AntennaPanelsRequest,
    MobilityRequest,
    MobilityResult,
    MobilityReply,
    CalculateActiveElementPatternsRequest,
    CalculateActiveElementPatternsResult,
    StartSimRequest,
    StartSimResult,
    StartSimReply,
)
from aodt.database import DBSettings, DBInfo, read_db_info  # type: ignore[attr-defined]
from aodt.stage.db_reader import get_asset_info
import aodt.connector.omni_messages as om

from aodt.fetcher.utils import parse_clickhouse_url

_CH_HOST, _CH_PORT = parse_clickhouse_url()


def test_state_manager_initialization() -> None:
    """Test StateManager initialization and default state."""
    manager = StateManager()
    state = manager.state
    assert isinstance(state, SharedState)
    assert state.db_name == ""
    assert state.db_port == 0
    assert state.db_host == ""


def test_default_opt_in_tables_leaves_cfrs_out() -> None:
    """The default result tables are cirs and raypaths, in that order."""
    assert default_opt_in_tables() == ["cirs", "raypaths"]
    # A caller may mutate the returned list without changing the default.
    tables = default_opt_in_tables()
    tables.append("cfrs")
    assert default_opt_in_tables() == ["cirs", "raypaths"]


def test_state_manager_set_and_get_field() -> None:
    """Test setting and getting state fields."""
    manager = StateManager()

    manager.set_field("db_name", "test_db")
    assert manager.get_field("db_name") == "test_db"

    manager.set_field("db_port", 5432)
    assert manager.get_field("db_port") == 5432

    manager.set_field("opt_in_tables", ["table1", "table2"])
    assert manager.get_field("opt_in_tables") == ["table1", "table2"]

    manager.set_field("opt_in_tables_options", {"raypaths": "full"})
    assert manager.get_field("opt_in_tables_options") == {"raypaths": "full"}

    manager.set_field("opened_at_least_one_scene", True)
    assert manager.get_field("opened_at_least_one_scene") is True


def test_state_manager_db_fields_validation() -> None:
    """Test DB fields validation through StateManager."""
    manager = StateManager()
    assert manager.db_fields_are_invalid() is True

    manager.set_field("db_name", "test_db")
    manager.set_field("db_port", 5432)
    manager.set_field("db_host", "localhost")

    assert manager.db_fields_are_invalid() is False


@dataclass
class WriteDBAndAssetsTestCase:
    """Write DB and assets request test case."""

    name: str
    request: WriteDbAndAssetsRequest
    expected_success: bool


wdar_test_cases = [
    WriteDBAndAssetsTestCase(
        name="valid_request",
        request=WriteDbAndAssetsRequest(
            db_name="test_db",
            db_port=_CH_PORT,
            db_host=_CH_HOST,
            ue_asset_path="/test/ue",
            ru_asset_path="/test/ru",
            du_asset_path="/test/du",
            material_asset_path="/test/material",
            vehicle_asset_path="/test/vehicle",
            vegetation_asset_path=["/test/vegetation"],
            vegetation_material_asset_path="/test/vegetation_material",
            db_author="test_author",
            db_notes="test_notes",
            db_timestamp="2024-01-01",
            restore_session_from_db=False,
        ),
        expected_success=True,
    ),
    WriteDBAndAssetsTestCase(
        name="invalid_db_name",
        request=WriteDbAndAssetsRequest(
            db_name="",
            db_port=9000,
            db_host="localhost",
            ue_asset_path="/test/ue",
            ru_asset_path="/test/ru",
            du_asset_path="/test/du",
            material_asset_path="/test/material",
            vehicle_asset_path="/test/vehicle",
            vegetation_asset_path=["/test/vegetation"],
            vegetation_material_asset_path="/test/vegetation_material",
            db_author="test_author",
            db_notes="test_notes",
            db_timestamp="2024-01-01",
            restore_session_from_db=False,
        ),
        expected_success=False,
    ),
    WriteDBAndAssetsTestCase(
        name="invalid_assets",
        request=WriteDbAndAssetsRequest(
            db_name="test_db",
            db_port=9000,
            db_host="localhost",
            ue_asset_path="",
            ru_asset_path="/test/ru",
            du_asset_path="/test/du",
            material_asset_path="/test/material",
            vehicle_asset_path="/test/vehicle",
            vegetation_asset_path=["/test/vegetation"],
            vegetation_material_asset_path="/test/vegetation_material",
            db_author="test_author",
            db_notes="test_notes",
            db_timestamp="2024-01-01",
            restore_session_from_db=False,
        ),
        expected_success=False,
    ),
    WriteDBAndAssetsTestCase(
        name="db_error",
        request=WriteDbAndAssetsRequest(
            db_name="test_db",
            db_port=9000,
            db_host="invalid_host",
            ue_asset_path="/test/ue",
            ru_asset_path="/test/ru",
            du_asset_path="/test/du",
            material_asset_path="/test/material",
            vehicle_asset_path="/test/vehicle",
            vegetation_asset_path=["/test/vegetation"],
            vegetation_material_asset_path="/test/vegetation_material",
            db_author="test_author",
            db_notes="test_notes",
            db_timestamp="2024-01-01",
            restore_session_from_db=False,
        ),
        expected_success=False,
    ),
    WriteDBAndAssetsTestCase(
        name="db_error_missing_material_asset_path",
        request=WriteDbAndAssetsRequest(
            db_name="test_db",
            db_port=9000,
            db_host="invalid_host",
            ue_asset_path="/test/ue",
            ru_asset_path="/test/ru",
            du_asset_path="/test/du",
            material_asset_path="",
            vehicle_asset_path="/test/vehicle",
            vegetation_asset_path=["/test/vegetation"],
            vegetation_material_asset_path="/test/vegetation_material",
            db_author="test_author",
            db_notes="test_notes",
            db_timestamp="2024-01-01",
            restore_session_from_db=False,
        ),
        expected_success=False,
    ),
    WriteDBAndAssetsTestCase(
        name="db_error_missing_vehicle_asset_path",
        request=WriteDbAndAssetsRequest(
            db_name="test_db",
            db_port=9000,
            db_host="invalid_host",
            ue_asset_path="/test/ue",
            ru_asset_path="/test/ru",
            du_asset_path="/test/du",
            material_asset_path="/test/material",
            vehicle_asset_path="",
            vegetation_asset_path=["/test/vegetation"],
            vegetation_material_asset_path="/test/vegetation_material",
            db_author="test_author",
            db_notes="test_notes",
            db_timestamp="2024-01-01",
            restore_session_from_db=False,
        ),
        expected_success=False,
    ),
]


@pytest.mark.parametrize("test_case", wdar_test_cases, ids=lambda t: t.name)
def test_handle_write_db_and_assets_request(
    test_case: WriteDBAndAssetsTestCase,
) -> None:
    """Test handle write db and assets request."""
    result = handle_write_db_and_assets_request(test_case.request)
    assert isinstance(result, WriteDbAndAssetsReply)
    assert result.update_db_success == test_case.expected_success
    assert result.update_assets_success == test_case.expected_success

    if test_case.expected_success:
        db_settings = DBSettings(
            address=test_case.request.db_host,
            name=test_case.request.db_name,
            port=test_case.request.db_port,
        )
        db_info: DBInfo = read_db_info(db_settings)[0]
        assert db_info.du_asset_path == test_case.request.du_asset_path
        assert db_info.ru_asset_path == test_case.request.ru_asset_path
        assert db_info.ue_asset_path == test_case.request.ue_asset_path
        assert db_info.material_asset_path == test_case.request.material_asset_path
        assert db_info.vehicle_asset_path == test_case.request.vehicle_asset_path
        assert len(db_info.vegetation_asset_path) == len(
            test_case.request.vegetation_asset_path
        )
        for veg_asset_ret, veg_asset_exp in zip(
            db_info.vegetation_asset_path, test_case.request.vegetation_asset_path
        ):
            assert veg_asset_ret == veg_asset_exp
        assert (
            db_info.vegetation_material_asset_path
            == test_case.request.vegetation_material_asset_path
        )


@dataclass
class DbUpdateTestCase:  # pylint: disable=too-many-instance-attributes
    """Test case for database update handler."""

    name: str
    db_name: str
    db_port: int
    db_host: str
    opt_in_tables: List[str]
    scene_url: str
    scene_timestamp: str
    db_author: str
    db_notes: str
    db_timestamp: str
    expected_success: bool
    expected_opt_in_tables: Optional[List[str]] = None


db_update_test_cases = [
    DbUpdateTestCase(
        name="valid_request",
        db_name="test_db",
        db_port=_CH_PORT,
        db_host=_CH_HOST,
        opt_in_tables=["table1", "table2"],
        scene_url="scene1",
        scene_timestamp="2024-01-01",
        db_author="test_author",
        db_notes="test notes",
        db_timestamp="2024-01-01T12:00:00",
        expected_success=True,
        expected_opt_in_tables=["table1", "table2"],
    ),
    DbUpdateTestCase(
        name="empty_db_name",
        db_name="",
        db_port=9000,
        db_host="localhost",
        opt_in_tables=["table1"],
        scene_url="scene1",
        scene_timestamp="2024-01-01",
        db_author="test_author",
        db_notes="test notes",
        db_timestamp="2024-01-01T12:00:00",
        expected_success=False,
    ),
    DbUpdateTestCase(
        name="zero_port",
        db_name="test_db",
        db_port=0,
        db_host="localhost",
        opt_in_tables=["table1"],
        scene_url="scene1",
        scene_timestamp="2024-01-01",
        db_author="test_author",
        db_notes="test notes",
        db_timestamp="2024-01-01T12:00:00",
        expected_success=False,
    ),
    DbUpdateTestCase(
        name="empty_host",
        db_name="test_db",
        db_port=9000,
        db_host="",
        opt_in_tables=["table1"],
        scene_url="scene1",
        scene_timestamp="2024-01-01",
        db_author="test_author",
        db_notes="test notes",
        db_timestamp="2024-01-01T12:00:00",
        expected_success=False,
    ),
    DbUpdateTestCase(
        name="empty_opt_in_tables",
        db_name="test_db",
        db_port=_CH_PORT,
        db_host=_CH_HOST,
        opt_in_tables=[],
        scene_url="scene1",
        scene_timestamp="2024-01-01",
        db_author="test_author",
        db_notes="test notes",
        db_timestamp="2024-01-01T12:00:00",
        expected_success=True,
        expected_opt_in_tables=["cirs", "raypaths"],
    ),
]


@pytest.mark.parametrize("test_case", db_update_test_cases, ids=lambda t: t.name)
def test_handle_db_update_request(test_case: DbUpdateTestCase) -> None:
    """Test database update request handler."""
    if test_case.expected_success:
        # handle_db_update_request should leave asset_paths unchanged
        asset_info = get_asset_info(
            DBSettings(
                address=test_case.db_host,
                name=test_case.db_name,
                port=test_case.db_port,
            )
        )

    opt_in_tables_options: Dict[str, str] = {"raypaths": "full"}

    request = DbUpdateRequest(
        db_name=test_case.db_name,
        db_port=test_case.db_port,
        db_host=test_case.db_host,
        opt_in_tables=test_case.opt_in_tables,
        scene_url=test_case.scene_url,
        scene_timestamp=test_case.scene_timestamp,
        db_author=test_case.db_author,
        db_notes=test_case.db_notes,
        db_timestamp=test_case.db_timestamp,
        opt_in_tables_options=opt_in_tables_options,
    )
    result = handle_db_update_request(request)
    assert result.update_success == test_case.expected_success

    if test_case.expected_success:
        db_settings = DBSettings(
            address=test_case.db_host, name=test_case.db_name, port=test_case.db_port
        )
        db_info: DBInfo = read_db_info(db_settings)[0]
        assert list(db_info.opt_in_tables) == test_case.expected_opt_in_tables
        assert db_info.du_asset_path == asset_info.du_asset_path
        assert db_info.ru_asset_path == asset_info.ru_asset_path
        assert db_info.ue_asset_path == asset_info.ue_asset_path
        assert len(db_info.opt_in_tables_options) == len(opt_in_tables_options)
        for table_name, option in db_info.opt_in_tables_options:
            assert table_name in opt_in_tables_options
            assert option == opt_in_tables_options[table_name]


def test_open_scene_request() -> None:
    """Test open scene request handler."""
    osr = OpenSceneRequest(
        scene_url="invalid_scene",
        live_session_name="invalid_session",
        restore_session_from_db=False,
    )
    result = handle_open_scene_request_stage(osr)
    assert not result.open_success

    reply = handle_open_scene_request_sim(result)
    assert not reply.open_success


def test_handle_antenna_panels_request() -> None:
    """Test the antenna panels request handler."""
    theta_ampls = [(1.0, 2.0), (3.0, 4.0)]
    phi_ampls = [(5.0, 6.0), (7.0, 8.0)]
    pattern = om.AntennaPattern(
        pattern_type=1,
        ampls_theta_complex=[theta_ampls],
        ampls_phi_complex=[phi_ampls],
    )
    panel = om.AntennaPanel(
        name="test_panel",
        antenna_names=["ant1"],
        antenna_pattern_indices=[0],
        frequencies=[2400.0],  # MHz
        thetas=[0.0, np.pi / 2],
        phis=[0.0, np.pi],
        reference_freq_mhz=2400.0,
        dual_polarized=True,
        num_loc_antenna_horz=2,
        num_loc_antenna_vert=1,
        antenna_spacing_horz_mm=100.0,
        antenna_spacing_vert_mm=50.0,
        antenna_roll_angle_first_polz_rad=0.0,
        antenna_roll_angle_second_polz_rad=np.pi / 2,
    )
    request = AntennaPanelsRequest(patterns=[pattern], panels=[panel])
    response = handle_antenna_panels_request(request)
    assert response.valid_antenna_data


@dataclass
class ActivePatternTestState:
    """State container for antenna pattern tests."""

    name: str
    array_dims: Tuple[int, int]  # (horizontal, vertical)
    reference_freq_mhz: float
    dual_polarized: bool
    pattern_type: int

    @property
    def expected_num_patterns(self) -> int:
        """Expected number of patterns based on array size and polarization."""
        num_antennas = self.array_dims[0] * self.array_dims[1]
        return num_antennas * (2 if self.dual_polarized else 1)


active_pattern_test_cases = [
    ActivePatternTestState(
        name="2x2_dual",
        array_dims=(2, 2),
        reference_freq_mhz=2600.0,
        dual_polarized=True,
        pattern_type=0,
    ),
    ActivePatternTestState(
        name="4x1_single",
        array_dims=(4, 1),
        reference_freq_mhz=2400.0,
        dual_polarized=False,
        pattern_type=0,
    ),
    ActivePatternTestState(
        name="1x4_dual",
        array_dims=(1, 4),
        reference_freq_mhz=5800.0,
        dual_polarized=True,
        pattern_type=0,
    ),
    ActivePatternTestState(
        name="3x3_single",
        array_dims=(3, 3),
        reference_freq_mhz=3700.0,
        dual_polarized=False,
        pattern_type=0,
    ),
]


@pytest.mark.parametrize(
    "state",
    active_pattern_test_cases,
    ids=lambda t: t.name,
)
def test_handle_active_element_patterns_request(state: ActivePatternTestState) -> None:
    """Test handle active element patterns request."""
    horz, vert = state.array_dims
    num_antennas = horz * vert
    antenna_names = [f"ant{i}" for i in range(num_antennas)]
    antenna_pattern_indices = list(range(state.expected_num_patterns))

    thetas: List[float] = [0.0, 0.393, 0.785, 1.178, 1.571]
    phis: List[float] = [0.0, 0.785, 1.571, 2.356, 3.142, 3.927, 4.712, 5.497]
    assert isinstance(thetas, list)
    assert isinstance(phis, list)

    panel = om.AntennaPanel(
        name=f"test_panel_{horz}x{vert}",
        antenna_names=antenna_names,
        antenna_pattern_indices=antenna_pattern_indices,
        frequencies=[state.reference_freq_mhz],
        thetas=thetas,
        phis=phis,
        reference_freq_mhz=state.reference_freq_mhz,
        dual_polarized=state.dual_polarized,
        num_loc_antenna_horz=horz,
        num_loc_antenna_vert=vert,
        antenna_spacing_horz_mm=100.0,
        antenna_spacing_vert_mm=100.0,
        antenna_roll_angle_first_polz_rad=0.0,
        antenna_roll_angle_second_polz_rad=np.pi / 2 if state.dual_polarized else 0.0,
    )

    request = CalculateActiveElementPatternsRequest(panel=panel)
    response = handle_active_element_patterns_request_sim(request)

    assert isinstance(response, CalculateActiveElementPatternsResult)
    assert response.panel_name == panel.name
    assert isinstance(response.patterns, list)

    # Temporarily disable these assertions until we have a way to test the patterns.
    # assert len(response.patterns) == state.expected_num_patterns
    # expected_pattern_length = len(thetas) * len(phis)

    # for pattern in response.patterns:
    #     assert isinstance(pattern, AntennaPattern)
    #     assert pattern.pattern_type == state.pattern_type

    #     if pattern.ampls_theta_complex:
    #         assert len(pattern.ampls_theta_complex) == len(panel.frequencies)
    #         for freq_patterns in pattern.ampls_theta_complex:
    #             assert len(freq_patterns) == expected_pattern_length

    #     if pattern.ampls_phi_complex:
    #         assert len(pattern.ampls_phi_complex) == len(panel.frequencies)
    #         for freq_patterns in pattern.ampls_phi_complex:
    #             assert len(freq_patterns) == expected_pattern_length


def test_handle_mobility_request_stage_no_scene() -> None:
    """Test handle_mobility_request_stage when no scene is opened."""
    result = handle_mobility_request_stage(MobilityRequest())
    assert isinstance(result, MobilityResult)
    assert result.mobility_success is False


def test_handle_start_sim_request_stage_no_scene() -> None:
    """Test handle_start_sim_request_stage when no scene is opened."""
    result = handle_start_sim_request_stage(StartSimRequest())
    assert isinstance(result, StartSimResult)
    assert result.start_success is False


def test_handle_mobility_request_sim_mobility_failed() -> None:
    """Test mobility_sim when previous mobility request failed or mobility config was none."""
    failed_result = MobilityResult(mobility_success=False)
    reply = handle_mobility_request_sim(failed_result)
    assert isinstance(reply, MobilityReply)
    assert reply.mobility_success is False

    failed_result = MobilityResult(mobility_success=True)
    reply = handle_mobility_request_sim(failed_result)
    assert reply.mobility_success is False


def _db_settings_mock(invalid_db_fields: bool) -> mock.Mock:
    mock_sm = mock.Mock()
    mock_sm.db_settings.return_value = ["test_host", "test_db", 5432]
    mock_sm.db_fields_are_invalid.return_value = invalid_db_fields
    return mock_sm


def test_handle_start_sim_request_failed() -> None:
    """Test start_sim when previous start sim request failed or sim result values were none."""
    mock_sm = _db_settings_mock(invalid_db_fields=False)
    with mock.patch("aodt.sim.sim_entrypoint.sm", mock_sm):
        failed_result = StartSimResult(start_success=False)
        reply = handle_start_sim_request_sim(failed_result)
        assert isinstance(reply, StartSimReply)
        assert reply.start_success is False

        failed_result = StartSimResult(start_success=True, geometry_info=None)
        reply = handle_start_sim_request_sim(failed_result)
        assert reply.start_success is False


def test_handle_mobility_request_sim_invalid_db_settings() -> None:
    """Test mobility_sim when previous mobility request failed when invalid db settings."""
    result = MobilityResult(
        mobility_success=True,
        db_host="host",
        db_name="",
        db_port=10,
    )
    reply = handle_mobility_request_sim(result)
    assert isinstance(reply, MobilityReply)
    assert reply.mobility_success is False


def test_start_sim_request_stage_invalid_db_settings() -> None:
    """Test start_sim when invalid db settings."""
    result = StartSimResult(start_success=True, db_host="", sim_id="name", db_port=100)
    reply = handle_start_sim_request_sim(result)
    assert isinstance(reply, StartSimReply)
    assert reply.start_success is False


def test_handle_start_sim_request_sim_without_du_maps() -> None:
    """Verify a DU-free StartSimResult still works with handle_start_sim_request_sim."""
    ssr = StartSimResult()
    assert not hasattr(ssr, "ru_du_map")
    assert not hasattr(ssr, "du_map")
    reply = handle_start_sim_request_sim(ssr)
    assert isinstance(reply, StartSimReply)
    assert reply.start_success is False


@dataclass
class JoinChannelTestCase:
    """Test case for joining private channel."""

    name: str
    broadcast_url: str
    private_url: str
    ui_uuid: str
    uuid: str
    expected_success: bool


join_channel_test_cases = [
    JoinChannelTestCase(
        name="valid_request",
        broadcast_url="omniverse://localhost/broadcast_1",
        private_url="omniverse://localhost/private_1",
        ui_uuid="ui-123",
        uuid="worker-456",
        expected_success=True,
    ),
    JoinChannelTestCase(
        name="empty_broadcast_url",
        broadcast_url="",  # empty broadcast so not posible to join private channel
        private_url="omniverse://localhost/private_2",
        ui_uuid="ui-123",
        uuid="worker-456",
        expected_success=False,
    ),
]

# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test simuluation handler functions."""

import inspect
import re
import time
from dataclasses import dataclass
from typing import Dict, Generator, Optional, List
from unittest.mock import Mock, patch
import pytest
from aodt.connector.sim_state import SimulationState, SimState
from aodt.sim.sim_handler import (
    finalize_simulation,
    handler_play_stage,
    perform_cleanup,
    prepare_play_sim_context,
    _should_emsolver_copy_ray_paths_to_host,
    _worst_case_host_ray_path_bytes,
    _check_host_ray_path_memory,
    _is_emsolver_uses_device_result_buffers,
    _describe_opt_in_tables,
    _describe_em_mode,
    _describe_raypath_rows,
    _describe_path_cap,
    _describe_edge_model_and_ranking,
    _describe_discovery_model,
    _describe_chains_and_guards,
    _describe_diffraction_and_diffuse,
)
from aodt.database import (  # type: ignore[attr-defined]
    Scenario,
    Material,
    DBSettings,
)
from aodt.database.db_worker import InsertResult
from aodt.emsolver import (  # type: ignore[attr-defined]
    CIRResultVec,
    EMDiffractionCoefficient,
    EMTruncationPolicy,
    RAY_PATH_NBYTES,
    RTConfig,
)
from aodt.utils import IPtrVec  # type: ignore[attr-defined]
import aodt.connector.omni_messages as om

DB_SETTINGS = DBSettings(address="localhost", name="test_db", port=9000)


@pytest.mark.parametrize(
    ("write_cirs", "write_raypaths", "expected"),
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, True),
    ],
)
def test_should_emsolver_copy_ray_paths_to_host_when_clickhouse_needs_rays(
    write_cirs: bool, write_raypaths: bool, expected: bool
) -> None:
    """Host ray paths are only required for CIR or raypath DB writes."""
    assert (
        _should_emsolver_copy_ray_paths_to_host(write_cirs, write_raypaths) is expected
    )


def _antenna_holder(num_elements: int) -> Mock:
    """Return a TXInfo/RXInfo stand-in with num_elements antenna locations."""
    return Mock(loc_antenna=[None] * num_elements)


@dataclass
class HostRayPathBytesCase:
    """A worst-case host ray-path size case."""

    name: str
    ru_elements: List[int]
    ue_elements: List[int]
    cap: int
    fast_mode: bool
    expected_records: int


HOST_RAY_PATH_BYTES_CASES = [
    HostRayPathBytesCase("no_links", [], [4], 500, True, 0),
    HostRayPathBytesCase("slow_one_link", [64], [4], 500, False, 64 * 4 * 500),
    HostRayPathBytesCase("fast_adds_centre", [64], [4], 500, True, (64 * 4 + 1) * 500),
    HostRayPathBytesCase(
        "mixed_panels", [64, 4], [4, 1], 10, False, (64 + 4) * (4 + 1) * 10
    ),
]


@pytest.mark.parametrize(
    "tc", HOST_RAY_PATH_BYTES_CASES, ids=[tc.name for tc in HOST_RAY_PATH_BYTES_CASES]
)
def test_worst_case_host_ray_path_bytes_counts_records_per_antenna_pair(
    tc: HostRayPathBytesCase,
) -> None:
    """Every antenna pair of every link may fill the cap; fast mode adds centres."""
    rus = [_antenna_holder(n) for n in tc.ru_elements]
    ues = [_antenna_holder(n) for n in tc.ue_elements]
    assert (
        _worst_case_host_ray_path_bytes(rus, ues, tc.cap, tc.fast_mode)
        == tc.expected_records * RAY_PATH_NBYTES
    )


@dataclass
class HostRayPathMemoryCase:
    """A host ray-path memory check case."""

    name: str
    copy_ray_paths_to_host: bool
    mem_available: Optional[int]
    expected_ret: int
    expected_level: Optional[str]


_ONE_LINK_BYTES = 64 * 4 * 500 * RAY_PATH_NBYTES
HOST_RAY_PATH_MEMORY_CASES = [
    HostRayPathMemoryCase("copy_off", False, 0, 0, None),
    HostRayPathMemoryCase("fits", True, 4 * _ONE_LINK_BYTES, 0, None),
    HostRayPathMemoryCase("over_half", True, _ONE_LINK_BYTES + 1, 0, "WARNING"),
    HostRayPathMemoryCase("exceeds", True, _ONE_LINK_BYTES - 1, -1, "ERROR"),
    HostRayPathMemoryCase("unknown_memory", True, None, 0, "WARNING"),
]


@pytest.mark.parametrize(
    "tc", HOST_RAY_PATH_MEMORY_CASES, ids=[tc.name for tc in HOST_RAY_PATH_MEMORY_CASES]
)
def test_check_host_ray_path_memory_refuses_runs_that_cannot_fit(
    tc: HostRayPathMemoryCase, caplog: pytest.LogCaptureFixture
) -> None:
    """The run fails before solving when the worst case exceeds host memory."""
    rt_config = RTConfig()
    rt_config.copy_ray_paths_to_host = tc.copy_ray_paths_to_host
    rt_config.max_num_paths_per_ant_pair = 500
    rt_config.fast_mode = False
    with patch(
        "aodt.sim.sim_handler.get_os_mem_available_bytes", return_value=tc.mem_available
    ), caplog.at_level("WARNING"):
        ret = _check_host_ray_path_memory(
            rt_config, [_antenna_holder(64)], [_antenna_holder(4)]
        )
    assert ret == tc.expected_ret
    assert [r.levelname for r in caplog.records] == (
        [tc.expected_level] if tc.expected_level else []
    )


@pytest.mark.parametrize(
    ("write_cfr_results", "write_cir_results", "expected"),
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, True),
    ],
)
def test_is_emsolver_uses_device_result_buffers_when_device_outputs_enabled(
    write_cfr_results: bool, write_cir_results: bool, expected: bool
) -> None:
    """Device result buffers are only needed for EM solver CFR/CIR outputs."""
    rt_config = RTConfig()
    rt_config.write_cfr_results = write_cfr_results
    rt_config.write_cir_results = write_cir_results

    assert _is_emsolver_uses_device_result_buffers(rt_config) is expected


@pytest.mark.parametrize(
    ("write_cfrs", "write_cirs", "write_raypaths", "expected"),
    [
        (
            False,
            True,
            True,
            "DB tables on: cirs, raypaths "
            "(cfrs off by default; add it to db.opt_in_tables to enable)",
        ),
        (
            True,
            True,
            True,
            "DB tables on: cirs, raypaths, cfrs (cfrs opted in)",
        ),
        (
            False,
            False,
            False,
            "DB tables on: none "
            "(cfrs off by default; add it to db.opt_in_tables to enable)",
        ),
    ],
)
def test_describe_opt_in_tables_states_the_cfr_table(
    write_cfrs: bool, write_cirs: bool, write_raypaths: bool, expected: str
) -> None:
    """The setup line lists the tables written and always mentions cfrs."""
    assert _describe_opt_in_tables(write_cfrs, write_cirs, write_raypaths) == expected


@pytest.mark.parametrize(
    ("fast_mode", "samples_per_slot", "expected"),
    [
        (
            False,
            14,
            "EM solver fast mode: off "
            "(every antenna pair is traced at every symbol)",
        ),
        (
            True,
            1,
            "EM solver fast mode: on (receiver centres are traced and the "
            "per-antenna-pair records are derived from those centre paths)",
        ),
        (
            True,
            14,
            "EM solver fast mode: on (receiver centres are traced and the "
            "per-antenna-pair records are derived from those centre paths; "
            "the 13 symbols after the first in a slot reuse the first "
            "symbol's paths, re-anchored to each symbol's pose)",
        ),
    ],
)
def test_describe_em_mode_names_what_is_approximated(
    fast_mode: bool, samples_per_slot: int, expected: str
) -> None:
    """The setup line names the mode and what fast mode replaces."""
    assert _describe_em_mode(fast_mode, samples_per_slot) == expected


def test_the_resolved_em_mode_reaches_the_setup_log() -> None:
    """The mode a run resolved to is stated in its log, at INFO.

    The two modes produce different records, so a finished run has to say
    which one it used without anyone reading the configuration back.  The
    text itself is checked above; what is checked here is that the setup
    path emits it, at INFO rather than a level a normal run drops, and
    that it takes the mode from the configuration the solver was handed
    rather than from the key the scenario carried.

    Plumbing check: it reads the SOURCE of the setup function, not its
    behaviour (the setup needs the full context, which the CPU tier does
    not build), so it pins the call site as written.
    """
    source = inspect.getsource(prepare_play_sim_context)
    assert re.search(
        r"logging\.info\(\s*_describe_em_mode\(\s*bool\(rt_config\.fast_mode\)",
        source,
    ), "the resolved mode is not logged at INFO from the setup path"
    assert _describe_em_mode(True, 1) != _describe_em_mode(False, 1)


@pytest.mark.parametrize(
    ("fast_mode", "option", "expected"),
    [
        (
            False,
            "first",
            "DB raypaths rows: element pair (0, 0) of every path (option raypaths=first)",
        ),
        (
            False,
            "full",
            "DB raypaths rows: every antenna element pair of every path "
            "(option raypaths=full)",
        ),
        (
            True,
            "first",
            "DB raypaths rows: one centroid ray per path per RU-UE pair "
            "(fast mode: the raypaths table holds the centroid rays; "
            "option raypaths=first)",
        ),
        (
            True,
            "full",
            "DB raypaths rows: one centroid ray per path per RU-UE pair "
            '(fast mode: the raypaths table holds the centroid rays; "full" does '
            "not apply; option raypaths=full)",
        ),
    ],
)
def test_describe_raypath_rows_states_what_the_table_holds(
    fast_mode: bool, option: str, expected: str
) -> None:
    """The setup line names the rows written and quotes the option asked for."""
    assert _describe_raypath_rows(fast_mode, option) == expected


@pytest.mark.parametrize(
    ("fast_mode", "expected"),
    [
        (
            False,
            "DB raypaths rows: element pair (0, 0) of every path (no raypaths "
            "option in the configuration; fallback raypaths=first)",
        ),
        (
            True,
            "DB raypaths rows: one centroid ray per path per RU-UE pair "
            "(fast mode: the raypaths table holds the centroid rays; no raypaths "
            "option in the configuration; fallback raypaths=first)",
        ),
    ],
)
def test_describe_raypath_rows_names_the_fallback(
    fast_mode: bool, expected: str
) -> None:
    """A configuration without the option is told apart from one asking for first."""
    assert _describe_raypath_rows(fast_mode, "first", option_given=False) == expected


@pytest.mark.parametrize("cap", [500, 1000])
def test_describe_path_cap_states_the_cap_in_force(cap: int) -> None:
    """The setup line states the cap the run was given, whatever it is."""
    assert _describe_path_cap(cap) == (
        f"EM path cap: {cap} records per antenna pair "
        "(the strongest are kept, the rest are dropped)"
    )


def test_describe_path_cap_names_where_the_value_came_from() -> None:
    """The setup line names the source when the caller knows it."""
    assert _describe_path_cap(500, "the scenario asset") == (
        "EM path cap: 500 records per antenna pair "
        "(the strongest are kept, the rest are dropped; "
        "value from the scenario asset)"
    )


def test_describe_edge_model_and_ranking_states_the_frozen_knobs() -> None:
    """The setup line states the edge model and the ranking in force."""
    rt_config = RTConfig()
    rt_config.truncation_policy = EMTruncationPolicy.WEIGHTED_STABLE
    assert _describe_edge_model_and_ranking(rt_config) == (
        "EM edge model: folds from 5.00 deg, detector radius 200.0 cm; "
        "path ranking: weighted stable"
    )

    rt_config.edge_min_dihedral_deg = 12.0
    rt_config.edge_capsule_radius_cm = 100.0
    rt_config.truncation_policy = EMTruncationPolicy.STRONGEST_POWER
    assert _describe_edge_model_and_ranking(rt_config) == (
        "EM edge model: folds from 12.00 deg, detector radius 100.0 cm; "
        "path ranking: strongest power"
    )


def test_describe_discovery_model_states_the_discovery_knobs() -> None:
    """The setup line states the two window caps and the two switches."""
    rt_config = RTConfig()
    assert _describe_discovery_model(rt_config) == (
        "EM discovery: receiver window cap 500.0 cm, edge window cap "
        "500.0 cm; aimed line-of-sight probe on; relaunch election on"
    )

    rt_config.rx_sphere_radius_max_cm = 0.0
    rt_config.edge_capsule_radius_max_cm = 0.0
    rt_config.aimed_los_rays = 0
    rt_config.relaunch_election = 0
    assert _describe_discovery_model(rt_config) == (
        "EM discovery: receiver window cap fixed, edge window cap fixed; "
        "aimed line-of-sight probe off; relaunch election off"
    )


def test_describe_chains_and_guards_states_the_class_and_the_guards() -> None:
    """The setup line states the scatter-first depth and both guards."""
    rt_config = RTConfig()
    assert _describe_chains_and_guards(rt_config) == (
        "EM chains and guards: scatter-first chains 1 reflection; building "
        "contact tolerance 20.0 cm; inside-building state on, a wall drawn "
        "twice read as one"
    )

    rt_config.scatter_first_reflections = 0
    rt_config.building_contact_tol_cm = 0.0
    rt_config.building_inside_guard = 0
    assert _describe_chains_and_guards(rt_config) == (
        "EM chains and guards: scatter-first chains off; building contact "
        "tolerance off; inside-building state off"
    )

    rt_config.scatter_first_reflections = -1
    rt_config.building_contact_tol_cm = 50.0
    rt_config.building_inside_guard = 1
    assert _describe_chains_and_guards(rt_config) == (
        "EM chains and guards: scatter-first chains any depth; building "
        "contact tolerance 50.0 cm; inside-building state on"
    )


def test_describe_diffraction_and_diffuse_states_the_three_knobs() -> None:
    """The setup line states the exact children, the coefficient and the depth."""
    rt_config = RTConfig()
    assert _describe_diffraction_and_diffuse(rt_config) == (
        "EM diffraction and diffuse: exact diffraction children on; "
        "diffraction coefficient exact weights; diffuse end of specular "
        "chains any depth"
    )

    rt_config.keller_exact_children = 0
    rt_config.diffraction_coefficient = EMDiffractionCoefficient.WEIGHT_FREE
    rt_config.diffuse_after_reflections = 0
    assert _describe_diffraction_and_diffuse(rt_config) == (
        "EM diffraction and diffuse: exact diffraction children off; "
        "diffraction coefficient weight free; diffuse end of specular "
        "chains first surface hit only"
    )

    rt_config.diffuse_after_reflections = 1
    assert _describe_diffraction_and_diffuse(rt_config).endswith(
        "diffuse end of specular chains up to 1 reflection"
    )
    rt_config.diffuse_after_reflections = 3
    assert _describe_diffraction_and_diffuse(rt_config).endswith(
        "diffuse end of specular chains up to 3 reflections"
    )


@pytest.fixture(name="mock_stage")
def fixture_mock_stage() -> Mock:
    """Create a mock stage object for testing."""
    return Mock()


@pytest.fixture(name="mock_sim_state")
def fixture_mock_sim_state() -> SimulationState:
    """Create a SimulationState instance initialized to MOBILITY_AVAILABLE."""
    sim_state = SimulationState()
    # pylint: disable-next=protected-access
    sim_state._state = SimState.MOBILITY_AVAILABLE.value
    return sim_state


@pytest.fixture(name="mock_functions")
def fixture_mock_functions() -> Generator[Dict[str, Mock], None, None]:
    """Create mock objects for all external function dependencies."""
    with patch(
        "aodt.sim.sim_handler.read_mobility_params"
    ) as mock_read_mobility, patch(
        "aodt.sim.sim_handler.read_antenna_panels_and_patterns"
    ) as mock_read_panels, patch(
        "aodt.sim.sim_handler.load_deployed_ues"
    ) as mock_load_ues, patch(
        "aodt.sim.sim_handler.load_deployed_rus"
    ) as mock_load_rus, patch(
        "aodt.sim.sim_handler.fill_du_info_map"
    ) as mock_fill_du_info_map, patch(
        "aodt.sim.sim_handler.read_geometry_info"
    ) as mock_read_geometry, patch(
        "aodt.sim.sim_handler.read_rt_config"
    ) as mock_read_rt, patch(
        "aodt.sim.sim_handler.clear_sim_results_from_db"
    ) as mock_clear_sim, patch(
        "aodt.sim.sim_handler.read_scenarios"
    ) as mock_read_scenarios, patch(
        "aodt.sim.sim_handler.read_materials"
    ) as mock_read_materials, patch(
        "aodt.sim.sim_handler.insert_scenario"
    ) as mock_insert_scenario, patch(
        "aodt.sim.sim_handler.insert_materials"
    ) as mock_insert_materials, patch(
        "aodt.sim.sim_handler.to_emsolver_panel"
    ) as mock_to_emsolver_panel:

        panel = om.AntennaPanel()
        panel.name = "panel1"
        pattern = om.AntennaPattern()
        pattern.name = "pattern1"

        mock_read_mobility.return_value = Mock()
        mock_read_panels.return_value = ([panel], [pattern], 0)
        mock_load_ues.return_value = (["ue1"], ["ue_equip1"], 0)
        mock_load_rus.return_value = ({"ru1": Mock()}, ["ru1"], 0)
        mock_fill_du_info_map.return_value = {1: Mock()}, 0
        mock_read_geometry.return_value = ({}, 0)
        mock_read_rt.return_value = {}
        mock_clear_sim.return_value = 0
        mock_read_scenarios.return_value = [Scenario()]
        mock_read_materials.return_value = [Material()]
        mock_insert_scenario.return_value = 0
        mock_insert_materials.return_value = 0

        yield {
            "read_mobility_params": mock_read_mobility,
            "read_antenna_panels_and_patterns": mock_read_panels,
            "load_deployed_ues": mock_load_ues,
            "load_deployed_rus": mock_load_rus,
            "read_geometry_info": mock_read_geometry,
            "read_rt_config": mock_read_rt,
            "clear_sim_results_from_db": mock_clear_sim,
            "read_scenarios": mock_read_scenarios,
            "read_materials": mock_read_materials,
            "insert_scenario": mock_insert_scenario,
            "insert_materials": mock_insert_materials,
            "to_emsolver_panel": mock_to_emsolver_panel,
        }


def test_invalid_initial_state(
    mock_stage: Mock, mock_sim_state: SimulationState
) -> None:
    """Test that handler rejects invalid initial states."""
    # pylint: disable-next=protected-access
    mock_sim_state._state = SimState.ONGOING_SIM.value
    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert not result.start_success
    assert code == -1


def test_successful_play(
    mock_stage: Mock,
    mock_sim_state: SimulationState,
    mock_functions: Dict[str, Mock],  # pylint: disable=unused-argument
) -> None:
    """Test successful execution path with all components working."""
    mock_sim_state.set_progress(45.0)
    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert result.start_success
    assert code == 0

    # should be reset in handler_play_stage
    assert mock_sim_state.get_progress() == 0.0
    assert len(result.patterns) == 1
    assert len(result.panels) == 1
    assert result.patterns[0].name == "pattern1"
    assert result.panels[0].name == "panel1"
    mock_functions["read_rt_config"].assert_called_once_with(mock_stage)


def test_failed_read_panels(
    mock_stage: Mock, mock_sim_state: SimulationState, mock_functions: Dict[str, Mock]
) -> None:
    """Test handling of failed antenna panel reading."""
    mock_functions["read_antenna_panels_and_patterns"].return_value = ([], [], 1)
    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert not result.start_success
    assert code == -2


def test_no_panels(
    mock_stage: Mock, mock_sim_state: SimulationState, mock_functions: Dict[str, Mock]
) -> None:
    """Test handling of empty antenna panel list."""
    mock_functions["read_antenna_panels_and_patterns"].return_value = ([], [], 0)
    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert not result.start_success
    assert code == -3


def test_failed_load_ues(
    mock_stage: Mock, mock_sim_state: SimulationState, mock_functions: Dict[str, Mock]
) -> None:
    """Test handling of UE loading failure."""
    mock_functions["load_deployed_ues"].return_value = ([], [], 1)
    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert not result.start_success
    assert code == -4


def test_no_ues(
    mock_stage: Mock, mock_sim_state: SimulationState, mock_functions: Dict[str, Mock]
) -> None:
    """Test handling of empty UE list."""
    mock_functions["load_deployed_ues"].return_value = ([], [], 0)
    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert not result.start_success
    assert code == -5


def test_paused_state_no_db_clear(
    mock_stage: Mock, mock_sim_state: SimulationState, mock_functions: Dict[str, Mock]
) -> None:
    """Test that database is not cleared when in paused state."""
    # pylint: disable-next=protected-access
    mock_sim_state._state = SimState.PAUSED_SIM.value
    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert result.start_success
    assert code == 0
    mock_functions["clear_sim_results_from_db"].assert_not_called()


def test_failed_db_clear(
    mock_stage: Mock, mock_sim_state: SimulationState, mock_functions: Dict[str, Mock]
) -> None:
    """Test handling of database clear failure."""
    mock_functions["clear_sim_results_from_db"].return_value = 1
    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert not result.start_success
    assert code == -11


def test_no_scenarios(
    mock_stage: Mock, mock_sim_state: SimulationState, mock_functions: Dict[str, Mock]
) -> None:
    """Test handling of empty scenarios list."""
    mock_functions["read_scenarios"].return_value = []
    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert not result.start_success
    assert code == -12


def test_no_materials(
    mock_stage: Mock, mock_sim_state: SimulationState, mock_functions: Dict[str, Mock]
) -> None:
    """Test handling of empty materials list."""
    mock_functions["read_materials"].return_value = []
    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert not result.start_success
    assert code == -13


def test_failed_insert_scenario(
    mock_stage: Mock, mock_sim_state: SimulationState, mock_functions: Dict[str, Mock]
) -> None:
    """Test handling of scenario insertion failure."""
    mock_functions["insert_scenario"].return_value = 1

    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert not result.start_success
    assert code == -14


def test_failed_insert_materials(
    mock_stage: Mock, mock_sim_state: SimulationState, mock_functions: Dict[str, Mock]
) -> None:
    """Test handling of materials insertion failure."""
    mock_functions["insert_materials"].return_value = 1

    result, code = handler_play_stage(mock_stage, mock_sim_state, DB_SETTINGS)
    assert not result.start_success
    assert code == -15


@dataclass
class PerformCleanupTestCase:  # pylint: disable=too-many-instance-attributes
    """Test case parameters for perform_cleanup tests."""

    name: str
    initial_state: SimState
    initial_time_idx: int
    mock_stream: bool
    mock_solver: bool
    mock_db_worker: Optional[Dict[str, int]]
    error_code: int
    expected_state: Optional[SimState]  # None means any non-ONGOING_SIM state
    expected_progress_values: List[float]
    expected_return: int


@pytest.mark.parametrize(
    "test_case",
    [
        PerformCleanupTestCase(
            name="success",
            initial_state=SimState.INIT,
            initial_time_idx=0,
            mock_stream=True,
            mock_solver=True,
            mock_db_worker=None,
            error_code=0,
            expected_state=SimState.INIT,
            expected_progress_values=[0.99, -1.0],
            expected_return=0,
        ),
        PerformCleanupTestCase(
            name="with_error",
            initial_state=SimState.ONGOING_SIM,
            initial_time_idx=0,
            mock_stream=False,
            mock_solver=False,
            mock_db_worker=None,
            error_code=1,
            expected_state=None,
            expected_progress_values=[0.99, -1.0],
            expected_return=1,
        ),
        PerformCleanupTestCase(
            name="simulation_completed",
            initial_state=SimState.ONGOING_SIM,
            initial_time_idx=10,
            mock_stream=False,
            mock_solver=False,
            mock_db_worker=None,
            error_code=0,
            expected_state=None,
            expected_progress_values=[0.99, -1.0],
            expected_return=0,
        ),
        PerformCleanupTestCase(
            name="with_db_worker",
            initial_state=SimState.INIT,
            initial_time_idx=0,
            mock_stream=False,
            mock_solver=False,
            mock_db_worker={"cirs_ret": 0, "raypaths_ret": 0, "cfrs_ret": 0},
            error_code=0,
            expected_state=SimState.INIT,
            expected_progress_values=[0.99, -1.0],
            expected_return=0,
        ),
        PerformCleanupTestCase(
            name="with_db_worker_error",
            initial_state=SimState.INIT,
            initial_time_idx=0,
            mock_stream=False,
            mock_solver=False,
            mock_db_worker={"cirs_ret": -1, "raypaths_ret": 0, "cfrs_ret": 0},
            error_code=0,
            expected_state=SimState.INIT,
            expected_progress_values=[0.99, -1.0],
            expected_return=-1,
        ),
        PerformCleanupTestCase(
            name="paused_state",
            initial_state=SimState.PAUSED_SIM,
            initial_time_idx=5,
            mock_stream=False,
            mock_solver=False,
            mock_db_worker={"cirs_ret": 0, "raypaths_ret": 0, "cfrs_ret": 0},
            error_code=0,
            expected_state=SimState.PAUSED_SIM,
            expected_progress_values=[-1.0],
            expected_return=0,
        ),
    ],
)
def test_perform_cleanup(test_case: PerformCleanupTestCase) -> None:
    """Test perform cleanup with various configurations."""
    sim_state = SimulationState()
    # pylint: disable-next=protected-access
    sim_state._state = test_case.initial_state.value
    # pylint: disable-next=protected-access
    sim_state._time_idx = test_case.initial_time_idx

    mock_stream = Mock() if test_case.mock_stream else None
    mock_solver = Mock() if test_case.mock_solver else None

    mock_db_worker = None
    if test_case.mock_db_worker is not None:
        mock_db_worker = Mock()
        mock_results = Mock()
        mock_results.cirs_ret = test_case.mock_db_worker["cirs_ret"]
        mock_results.raypaths_ret = test_case.mock_db_worker["raypaths_ret"]
        mock_results.cfrs_ret = test_case.mock_db_worker["cfrs_ret"]
        mock_db_worker.join_all.return_value = mock_results

    progress_values = []
    original_set_progress = sim_state.set_progress

    def spy_set_progress(progress: float) -> None:
        progress_values.append(progress)
        original_set_progress(progress)

    sim_state.set_progress = spy_set_progress  # type: ignore

    return_code = perform_cleanup(
        sim_state=sim_state,
        sim_id="test_db",
        rt_config=RTConfig(),
        d_cfrs=IPtrVec([]),
        d_tau_mins=IPtrVec([]),
        d_cir_results=CIRResultVec([]),
        sim_start=time.time(),
        num_time_steps=10,
        solver=mock_solver,
        cuda_stream=mock_stream,
        db_worker=mock_db_worker,
        return_code=test_case.error_code,
    )

    assert progress_values == test_case.expected_progress_values
    assert sim_state.get_progress() == -1.0

    if test_case.expected_state is None:
        assert sim_state.get_state() != SimState.ONGOING_SIM
    else:
        assert sim_state.get_state() == test_case.expected_state

    assert return_code == test_case.expected_return

    if mock_solver:
        mock_solver.assert_not_called()
    if mock_stream:
        mock_stream.synchronize.assert_called_once()
    if mock_db_worker:
        mock_db_worker.join_all.assert_called_once()
        mock_db_worker.shutdown.assert_called_once()


def test_perform_cleanup_deallocates_interrupted_em_result_buffers() -> None:
    """A stop/error before the last symbol releases pure-EM device results."""
    sim_state = SimulationState()
    rt_config = RTConfig()
    d_cfrs = IPtrVec([123])
    d_tau_mins = IPtrVec([456])
    d_cir_results = CIRResultVec([])
    solver = Mock()
    solver.deallocate_device_mem_for_results.return_value = 0

    result = perform_cleanup(
        sim_state=sim_state,
        sim_id="test_db",
        rt_config=rt_config,
        d_cfrs=d_cfrs,
        d_tau_mins=d_tau_mins,
        d_cir_results=d_cir_results,
        sim_start=time.time(),
        num_time_steps=10,
        solver=solver,
        cuda_stream=None,
        db_worker=None,
    )

    assert result == 0
    solver.deallocate_device_mem_for_results.assert_called_once_with(
        rt_config, d_cfrs, d_tau_mins, d_cir_results
    )


def _finalize_ctx(insert_result: InsertResult, failed_timesteps: set[int]) -> Mock:
    """Return a finalization context: an ongoing sim with a DB worker and a Parquet worker.

    The DB worker's ``join_all`` gives ``insert_result`` and its failed set is
    ``failed_timesteps``; the Parquet worker exports without error and clears
    ClickHouse on completion (the default).
    """
    ctx = Mock()
    ctx.ss.get_state.return_value = SimState.ONGOING_SIM
    ctx.db.db_worker.join_all.return_value = insert_result
    ctx.db.db_worker.get_db_failed_timesteps.return_value = failed_timesteps
    ctx.db.db_worker.get_db_completed_timesteps.return_value = {0, 1, 2}
    ctx.db.parquet_worker.join_all.return_value = 0
    ctx.db.parquet_worker.config.clear_db_on_export_complete = True
    return ctx


def _finalize(ctx: Mock) -> tuple[int, Mock]:
    """Run finalize_simulation on ``ctx``; return its code and the table-clear mock."""
    clear = Mock(return_value=0)
    with patch.multiple(
        "aodt.sim.sim_handler",
        calculate_batch=Mock(return_value=0),
        calculate_time_idx_in_batch=Mock(return_value=0),
        calculate_timesteps_per_batch=Mock(return_value=3),
        clear_sim_results_from_db=clear,
    ):
        return finalize_simulation(ctx), clear


def test_finalize_clears_the_tables_after_a_clean_export() -> None:
    """No insert failed: the export runs and the tables are cleared, return 0."""
    ctx = _finalize_ctx(InsertResult(), set())
    ret, clear = _finalize(ctx)
    assert ret == 0
    ctx.db.parquet_worker.flush_remaining.assert_called_once()
    clear.assert_called_once_with(ctx.db.db_settings)


@pytest.mark.parametrize(
    ("insert_result", "failed_timesteps", "named"),
    [
        (InsertResult(raypaths_ret=-1), {98}, "timesteps: 98)"),
        (InsertResult(), {98, 12}, "timesteps: 12, 98)"),
        (InsertResult(cirs_ret=-1), set(), "timesteps: not recorded)"),
        (InsertResult(), set(range(25)), "19 and 5 more)"),
    ],
    ids=["join_all_and_failed_set", "failed_set_only", "join_all_only", "long_list"],
)
def test_finalize_keeps_the_tables_when_an_insert_failed(
    insert_result: InsertResult,
    failed_timesteps: set[int],
    named: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed insert: the export still runs, the tables stay, an ERROR names the timesteps."""
    ctx = _finalize_ctx(insert_result, failed_timesteps)
    ret, clear = _finalize(ctx)
    assert ret != 0
    ctx.db.parquet_worker.flush_remaining.assert_called_once()
    clear.assert_not_called()
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    assert named in errors[0]
    assert "tables are kept, not cleared" in errors[0]

# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Clickhouse DB tests."""
# pylint: disable=too-many-lines
from typing import List, Tuple
import math
import numpy as np
import pytest
from clickhouse_driver import Client
from aodt.utils import (  # type: ignore[attr-defined]
    Float3,
    Float3Vec,
    I32Vec,
    U32Vec,
    DeviceComplex,
    DeviceComplexVec,
    DeviceComplex2DVec,
    StringVec,
    StringPairVec,
    FloatVec,
    U32VecVec,
)
from aodt.mobility import (  # type: ignore[attr-defined]
    User,
    UserEquipment,
    Waypoint,
    Sample,
    WaypointVec,
    SampleVec,
    ReadOnlyUserVec,
    UserVec,
)
from aodt.emsolver import (  # type: ignore[attr-defined]
    TXInfo,
    TXInfoVec,
    RXInfo,
    RXInfoVec,
    AntennaPanel,
    PanelVec,
    PatternVec,
    AntennaPattern,
    RayPathVec,
    RayPath,
    EMInteractType,
)
from aodt.database import (  # type: ignore[attr-defined]
    create_database_and_tables,
    clear_table,
    DBSettings,
    DBInfo,
    DBInfoVec,
    insert_db_info,
    read_db_info,
    insert_time_info,
    read_time_info,
    TimeInfo,
    TimeInfoVec,
    Material,
    MaterialVec,
    insert_materials,
    read_materials,
    World,
    WorldVec,
    insert_world,
    read_world,
    insert_scenario,
    read_scenario,
    Scenario,
    ScenarioVec,
    insert_rus,
    read_rus,
    insert_panels,
    read_panels,
    insert_patterns,
    read_patterns,
    read_cfrs,
    insert_cfrs,
    insert_raypaths,
    read_raypaths,
    insert_cirs,
    read_cirs,
    insert_ues,
    read_ues,
)
from aodt.fetcher.utils import parse_clickhouse_url

DB_NAME = "asim_test"
DB_HOST, DB_PORT = parse_clickhouse_url()
DB_SETTINGS = DBSettings(address=DB_HOST, name=DB_NAME, port=DB_PORT)


def _drop_database_if_exists(
    db_name: str, db_host: str = DB_HOST, port: int = DB_PORT
) -> None:
    with Client(host=db_host, port=port) as client:
        client.execute(f"DROP DATABASE IF EXISTS {db_name}")


@pytest.fixture(scope="session", autouse=True)
def setup_database() -> None:
    """Fixture to run once before all tests in the file."""
    # clean up any previous databases in case the schema changes between tests
    _drop_database_if_exists(DB_NAME)


def test_patterns() -> None:
    """Test the insertion and retrieval of AntennaPattern data from the database."""
    pattern0 = AntennaPattern()
    pattern0.pattern_type = 0
    pattern0.ampls_theta = DeviceComplex2DVec([DeviceComplexVec()])
    pattern0.ampls_phi = DeviceComplex2DVec([DeviceComplexVec()])

    pattern1 = AntennaPattern()
    pattern1.pattern_type = 100
    pattern1.ampls_theta = DeviceComplex2DVec(
        [
            DeviceComplexVec(
                [
                    DeviceComplex(0.0, 0.0),
                    DeviceComplex(0.0, 0.0),
                    DeviceComplex(0.0, 0.0),
                    DeviceComplex(0.0, 1.2240),
                    DeviceComplex(0.0, 1.2247),
                    DeviceComplex(0.0, 1.225),
                    DeviceComplex(0.0, 0.0),
                    DeviceComplex(0.0, 0.0),
                    DeviceComplex(0.0, 0.0),
                ]
            )
        ]
    )
    pattern1.ampls_phi = DeviceComplex2DVec(
        [
            DeviceComplexVec(
                [
                    DeviceComplex(0.0, 0.0),
                    DeviceComplex(0.0, 0.0),
                    DeviceComplex(0.0, 0.0),
                    DeviceComplex(0.0, 0.000001),
                    DeviceComplex(0.0, 0.000002),
                    DeviceComplex(0.0, 0.000003),
                    DeviceComplex(0.0, 0.0),
                    DeviceComplex(0.0, 0.0),
                    DeviceComplex(0.0, 0.0),
                ]
            )
        ]
    )

    patterns = [pattern0, pattern1]

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "patterns") == 0
    assert insert_patterns(DB_SETTINGS, PatternVec(patterns)) == 0
    act = read_patterns(DB_SETTINGS)

    assert len(patterns) == len(act)
    for e, a in zip(patterns, act):
        assert a.pattern_type == e.pattern_type
        assert a.ampls_theta == e.ampls_theta
        assert a.ampls_phi == e.ampls_phi


def test_panels() -> None:
    """Test the insertion and retrieval of AntennaPanel data from the database."""
    rx_panel = AntennaPanel()
    rx_panel.panel_name = "panel_01"
    rx_panel.antenna_names = StringVec(["isotropic", "isotropic"])
    rx_panel.antenna_pattern_indices = I32Vec([0, 0])
    rx_panel.frequencies = FloatVec([1.0 * 1e9])
    rx_panel.thetas = FloatVec([])
    rx_panel.phis = FloatVec([])
    rx_panel.reference_freq = 1.0 * 1e9
    rx_panel.dual_polarized = False
    rx_panel.num_loc_antenna_horz = 1
    rx_panel.num_loc_antenna_vert = 2
    rx_panel.antenna_spacing_horz = 0.0
    rx_panel.antenna_spacing_vert = 4.2
    rx_panel.antenna_roll_angle_first_polz = 0.0
    rx_panel.antenna_roll_angle_second_polz = math.pi / 2

    tx_panel = AntennaPanel()
    tx_panel.panel_name = "panel_02"
    tx_panel.antenna_names = StringVec(
        [
            "infinitesimal dipole",
            "infinitesimal dipole",
            "infinitesimal dipole",
            "infinitesimal dipole",
        ]
    )
    tx_panel.antenna_pattern_indices = I32Vec([1, 1, 1, 1])
    tx_panel.frequencies = FloatVec([1.0 * 1e9])
    tx_panel.thetas = FloatVec([])
    tx_panel.phis = FloatVec([])
    tx_panel.reference_freq = 1.0 * 1e9
    tx_panel.dual_polarized = True
    tx_panel.num_loc_antenna_horz = 2
    tx_panel.num_loc_antenna_vert = 1
    tx_panel.antenna_spacing_horz = 4.2
    tx_panel.antenna_spacing_vert = 0.0
    tx_panel.antenna_roll_angle_first_polz = 0.0
    tx_panel.antenna_roll_angle_second_polz = math.pi / 2

    panels = [rx_panel, tx_panel]

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "panels") == 0
    assert insert_panels(DB_SETTINGS, PanelVec(panels)) == 0
    act = read_panels(DB_SETTINGS)

    tol = 1.0e-6

    assert len(panels) == len(act)
    for e, a in zip(panels, act):
        assert a.panel_name == e.panel_name
        assert a.antenna_names == e.antenna_names
        assert a.antenna_pattern_indices == e.antenna_pattern_indices
        assert a.frequencies == e.frequencies
        assert a.thetas == e.thetas
        assert a.phis == e.phis
        assert a.reference_freq == e.reference_freq
        assert a.dual_polarized == e.dual_polarized
        assert a.num_loc_antenna_horz == e.num_loc_antenna_horz
        assert a.num_loc_antenna_vert == e.num_loc_antenna_vert
        assert math.isclose(a.antenna_spacing_horz, e.antenna_spacing_horz, abs_tol=tol)
        assert math.isclose(a.antenna_spacing_vert, e.antenna_spacing_vert, abs_tol=tol)
        assert math.isclose(
            a.antenna_roll_angle_first_polz,
            e.antenna_roll_angle_first_polz,
            abs_tol=tol,
        )
        assert math.isclose(
            a.antenna_roll_angle_second_polz,
            e.antenna_roll_angle_second_polz,
            abs_tol=tol,
        )


def test_db_info() -> None:
    """Test insertion and reading back of DB info from database."""
    expected = DBInfoVec(
        [
            DBInfo(
                scene_url="scene",
                scene_timestamp="scene_timestamp",
                db_author="author",
                db_notes="notes",
                db_timestamp="db_timestamp",
                db_schemas_version="version",
                db_content="content",
                du_asset_path="/path/to/du/assets",
                ru_asset_path="/path/to/ru/assets",
                ue_asset_path="/path/to/ue/assets",
                vehicle_asset_path="/path/to/vehicle/assets",
                material_asset_path="/path/to/material/assets",
                vegetation_asset_path=StringVec(
                    ["/path/to/vegetation/assets1", "/path/to/vegetation/assets2"]
                ),
                vegetation_material_asset_path="/path/to/vegetation_material/assets",
                opt_in_tables=StringVec(["table1", "table2", "table3"]),
                opt_in_tables_options=StringPairVec(
                    [
                        ("table1", "option1"),
                        ("table2", "option2"),
                        ("table3", "option3"),
                    ]
                ),
            )
        ]
    )

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "db_info") == 0
    assert insert_db_info(DB_SETTINGS, expected) == 0

    actual = read_db_info(DB_SETTINGS)
    assert len(actual) == len(expected)
    for i, e in enumerate(expected):
        assert actual[i] == e


def test_time_info() -> None:
    """Sets up the test data and verifies insertion and retrieval from the database."""
    exp = [
        TimeInfo(time=1, batch=2, slot=3, symbol=4),
        TimeInfo(time=5, batch=6, slot=7, symbol=8),
    ]

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "time_info") == 0
    assert insert_time_info(DB_SETTINGS, TimeInfoVec(exp)) == 0

    act = read_time_info(DB_SETTINGS)

    assert len(exp) == len(act)
    for e, a in zip(exp, act):
        assert a.time == e.time
        assert a.batch == e.batch
        assert a.slot == e.slot
        assert a.symbol == e.symbol


def test_materials() -> None:
    """Main test case for materials operations."""
    exp = [
        Material(
            label="material1",
            itu_r_p2040_a=1.2,
            itu_r_p2040_b=1.3,
            itu_r_p2040_c=1.4,
            itu_r_p2040_d=1.5,
            scattering_xpd=1.6,
            rms_roughness=1.7,
            scattering_coeff=-1.8,
            exponent_alpha_r=-1,
            exponent_alpha_i=2,
            lambda_r=1.9,
            thickness_m=0.01,
        ),
        Material(
            label="material2",
            itu_r_p2040_a=2.1,
            itu_r_p2040_b=2.2,
            itu_r_p2040_c=2.3,
            itu_r_p2040_d=2.4,
            scattering_xpd=2.5,
            rms_roughness=2.6,
            scattering_coeff=2.7,
            exponent_alpha_r=3,
            exponent_alpha_i=-4,
            lambda_r=2.8,
            thickness_m=0.02,
        ),
    ]

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "materials") == 0
    assert insert_materials(DB_SETTINGS, MaterialVec(exp)) == 0

    act = read_materials(DB_SETTINGS)

    assert len(exp) == len(act)
    for e, a in zip(exp, act):
        assert a.label == e.label
        assert a.itu_r_p2040_a == e.itu_r_p2040_a
        assert a.itu_r_p2040_b == e.itu_r_p2040_b
        assert a.itu_r_p2040_c == e.itu_r_p2040_c
        assert a.itu_r_p2040_d == e.itu_r_p2040_d
        assert a.scattering_xpd == e.scattering_xpd
        assert a.rms_roughness == e.rms_roughness
        assert a.scattering_coeff == e.scattering_coeff
        assert a.exponent_alpha_r == e.exponent_alpha_r
        assert a.exponent_alpha_i == e.exponent_alpha_i
        assert a.lambda_r == e.lambda_r
        assert a.thickness_m == e.thickness_m


def test_world() -> None:
    """Test the insertion and retrieval of world data from the database."""
    exp = [
        World(
            prim_path="path1",
            material="material1",
            is_rf_active=False,
            is_rf_diffuse=True,
            is_rf_diffraction=True,
            is_rf_transmission=False,
        ),
        World(
            prim_path="path2",
            material="material2",
            is_rf_active=True,
            is_rf_diffuse=False,
            is_rf_diffraction=False,
            is_rf_transmission=False,
        ),
        World(
            prim_path="path3",
            material="material3",
            is_rf_active=False,
            is_rf_diffuse=False,
            is_rf_diffraction=False,
            is_rf_transmission=True,
        ),
        World(
            prim_path="path4",
            material="material4",
            is_rf_active=True,
            is_rf_diffuse=True,
            is_rf_diffraction=True,
            is_rf_transmission=True,
        ),
    ]

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "world") == 0
    assert insert_world(DB_SETTINGS, WorldVec(exp)) == 0

    act = read_world(DB_SETTINGS)

    assert len(act) == len(exp)
    for e, a in zip(exp, act):
        assert a.prim_path == e.prim_path
        assert a.material == e.material
        assert a.is_rf_active == e.is_rf_active
        assert a.is_rf_diffuse == e.is_rf_diffuse
        assert a.is_rf_diffraction == e.is_rf_diffraction
        assert a.is_rf_transmission == e.is_rf_transmission


def test_scenario() -> None:
    """Main test case for scenario operations."""
    exp = [
        Scenario(
            default_ue_panel="ue1",
            default_ru_panel="ru1",
            num_emitted_rays_in_thousands=1,
            num_scene_interactions_per_ray=2,
            rx_sphere_radius_m=1.0,
            diffuse_type=1,
            max_paths_per_ru_ue_pair=3,
            ray_sparsity=4,
            num_batches=5,
            slots_per_batch=6,
            symbols_per_slot=7,
            duration=8,
            interval=9,
            enable_wideband_cfrs=True,
            num_ues=11,
            percentage_indoor_ues=0.5,
            ue_height=12,
            ue_min_speed=13,
            ue_max_speed=14,
            is_seeded=False,
            seed=16,
        ),
        Scenario(
            default_ue_panel="ue2",
            default_ru_panel="ru2",
            num_emitted_rays_in_thousands=10,
            num_scene_interactions_per_ray=20,
            rx_sphere_radius_m=1.0,
            diffuse_type=1,
            max_paths_per_ru_ue_pair=30,
            ray_sparsity=40,
            num_batches=50,
            slots_per_batch=60,
            symbols_per_slot=70,
            duration=80,
            interval=90,
            enable_wideband_cfrs=False,
            num_ues=110,
            percentage_indoor_ues=10.1,
            ue_height=120,
            ue_min_speed=130,
            ue_max_speed=140,
            is_seeded=True,
            seed=16,
        ),
    ]

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "scenario") == 0
    assert insert_scenario(DB_SETTINGS, ScenarioVec(exp)) == 0

    act = read_scenario(DB_SETTINGS)

    assert len(exp) == len(act)
    for e, a in zip(exp, act):
        assert a.default_ue_panel == e.default_ue_panel
        assert a.default_ru_panel == e.default_ru_panel
        assert a.num_emitted_rays_in_thousands == e.num_emitted_rays_in_thousands
        assert a.num_scene_interactions_per_ray == e.num_scene_interactions_per_ray
        assert a.diffuse_type == e.diffuse_type
        assert a.rx_sphere_radius_m == e.rx_sphere_radius_m
        assert a.max_paths_per_ru_ue_pair == e.max_paths_per_ru_ue_pair
        assert a.ray_sparsity == e.ray_sparsity
        assert a.num_batches == e.num_batches
        assert a.slots_per_batch == e.slots_per_batch
        assert a.symbols_per_slot == e.symbols_per_slot
        assert a.duration == e.duration
        assert a.interval == e.interval
        assert a.enable_wideband_cfrs == e.enable_wideband_cfrs
        assert a.num_ues == e.num_ues
        assert a.ue_height == e.ue_height
        assert a.ue_min_speed == e.ue_min_speed
        assert a.ue_max_speed == e.ue_max_speed
        assert a.is_seeded == e.is_seeded
        assert a.seed == e.seed
        assert a.percentage_indoor_ues == e.percentage_indoor_ues


RETIRED_RAN_TABLES = {
    "csi_report",
    "ran_config",
    "telemetry",
    "training_result",
}


def test_new_database_omits_ran_schema() -> None:
    """Verify newly created databases contain no retired RAN schema."""
    db_name = "asim_test_no_ran_schema"
    settings = DBSettings(address=DB_HOST, name=db_name, port=DB_PORT)
    _drop_database_if_exists(db_name)

    try:
        assert create_database_and_tables(settings) == 0

        with Client(host=DB_HOST, port=DB_PORT) as client:
            tables = {row[0] for row in client.execute(f"SHOW TABLES FROM {db_name}")}
            scenario_columns = {
                row[0] for row in client.execute(f"DESCRIBE TABLE {db_name}.scenario")
            }

        assert RETIRED_RAN_TABLES.isdisjoint(tables)
        assert "scenario" in tables
        assert "simulate_ran" not in scenario_columns
        assert "enable_training" not in scenario_columns
    finally:
        _drop_database_if_exists(db_name)


def test_new_database_omits_du_schema() -> None:
    """Fresh databases have no dus table and rus has no DU columns."""
    db_name = "asim_test_no_du_schema"
    settings = DBSettings(address=DB_HOST, name=db_name, port=DB_PORT)
    _drop_database_if_exists(db_name)

    try:
        assert create_database_and_tables(settings) == 0

        with Client(host=DB_HOST, port=DB_PORT) as client:
            tables = {row[0] for row in client.execute(f"SHOW TABLES FROM {db_name}")}
            rus_columns = {
                row[0] for row in client.execute(f"DESCRIBE TABLE {db_name}.rus")
            }
            db_info_columns = {
                row[0] for row in client.execute(f"DESCRIBE TABLE {db_name}.db_info")
            }

        assert "dus" not in tables
        assert "rus" in tables
        assert "du_id" not in rus_columns
        assert "du_manual_assign" not in rus_columns
        assert "fft_size" in rus_columns
        assert "subcarrier_spacing" in rus_columns
        assert "du_asset_path" in db_info_columns
    finally:
        _drop_database_if_exists(db_name)


def test_rus() -> None:
    """Main test case for inserting and retrieving TXInfo."""
    tx0 = TXInfo()
    tx0.tx_id = 1
    tx0.tx_center = Float3(9.0, 10.0, 11.0)
    tx0.panel_id = I32Vec([14, 15, 16, 17])
    tx0.height = 6.0
    tx0.mech_azimuth_deg = 7.0
    tx0.mech_tilt_deg = 8.0
    tx0.carrier_freq = 3
    tx0.subcarrier_spacing_hz = 4
    tx0.fft_size = 5
    tx0.radiated_power_w = 2.0

    tx1 = TXInfo()
    tx1.tx_id = 10
    tx1.tx_center = Float3(90.0, 100.0, 110.0)
    tx1.panel_id = I32Vec([140, 150, 160, 170])
    tx1.height = 60.0
    tx1.mech_azimuth_deg = 70.0
    tx1.mech_tilt_deg = 80.0
    tx1.carrier_freq = 30
    tx1.subcarrier_spacing_hz = 40
    tx1.fft_size = 50
    tx1.radiated_power_w = 20.0

    tx_info_list = [tx0, tx1]

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "rus") == 0
    assert insert_rus(DB_SETTINGS, TXInfoVec(tx_info_list)) == 0
    tx_info_read = read_rus(DB_SETTINGS)

    assert len(tx_info_list) == len(tx_info_read)
    for e, a in zip(tx_info_list, tx_info_read):
        assert a.tx_id == e.tx_id
        assert a.subcarrier_spacing_hz == e.subcarrier_spacing_hz
        assert a.fft_size == e.fft_size
        assert a.radiated_power_w == e.radiated_power_w
        assert a.height == e.height
        assert a.mech_azimuth_deg == e.mech_azimuth_deg
        assert a.mech_tilt_deg == e.mech_tilt_deg
        assert a.tx_center == e.tx_center
        assert a.panel_id == e.panel_id


def create_test_ues() -> List[User]:
    """Create test UEs."""
    wp0 = Waypoint(
        id=1,
        point=Float3(1.0, 2.0, 3.0),
        stop=9.0,
        speed_mps=10.0,
        azimuth_offset_rad=0.0,
        mech_tilt_deg=0.0,
    )
    wp1 = Waypoint(
        id=2,
        point=Float3(10.0, 20.0, 30.0),
        stop=10.0,
        speed_mps=11.0,
        azimuth_offset_rad=0.0,
        mech_tilt_deg=0.0,
    )

    s0 = Sample(
        point=Float3(4.0, 5.0, 6.0), time=2.0, speed_mps=3.0, azimuth_offset_rad=0.0
    )
    s0.orientation = Float3(7.0, 8.0, 9.0)

    s1 = Sample(
        point=Float3(9.0, 10.0, 11.0), time=3.0, speed_mps=4.0, azimuth_offset_rad=0.0
    )
    s1.orientation = Float3(10.0, 11.0, 12.0)

    ue0 = User(is_manual=False, is_manual_mobility=True, is_indoor_mobility=False)
    ue0.user_id = 1
    ue0.deploy(UserEquipment(radiated_power_w=1, height=2, mech_tilt_degs=3, panel=4))
    ue0.add_waypoint(0, wp0)
    ue0.batch_trajectories.append(WaypointVec([wp1]))
    ue0.batch_samples.append(SampleVec([s1]))
    ue0.flattened_samples.append(s1)

    ue1 = User(is_manual=True, is_manual_mobility=False, is_indoor_mobility=True)
    ue1.user_id = 10
    ue1.deploy(
        UserEquipment(
            radiated_power_w=10,
            height=20,
            mech_tilt_degs=30,
            panel=40,
        )
    )
    ue1.add_waypoint(0, wp1)
    ue1.batch_trajectories.append(WaypointVec([wp0]))
    ue1.batch_samples.append(SampleVec([s0]))
    ue1.flattened_samples.append(s0)

    exp = [ue0, ue1]

    return exp


def test_insert_ues() -> None:
    """Main test case for inserting and retrieving Users."""
    exp = create_test_ues()
    scale = 2.0

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "ues") == 0
    assert insert_ues(DB_SETTINGS, ReadOnlyUserVec(UserVec(exp)), scale) == 0
    act = read_ues(DB_SETTINGS, scale)

    assert len(act) == len(exp)

    for a, e in zip(act, exp):
        assert a.user_id == e.user_id
        assert a.is_manual == e.is_manual
        assert a.is_manual_mobility == e.is_manual_mobility
        assert a.is_indoor_mobility == e.is_indoor_mobility
        assert a.params.radiated_power_w == e.params.radiated_power_w
        assert a.params.height == e.params.height
        assert a.params.panel == e.params.panel
        assert a.params.mech_tilt_degs == e.params.mech_tilt_degs

        assert len(a.batch_indices()) == len(e.batch_indices())
        for abi, ebi in zip(a.batch_indices(), e.batch_indices()):
            assert abi == ebi

        assert len(a.batch_waypoints) == len(e.batch_waypoints)
        for aws, ews in zip(a.batch_waypoints, e.batch_waypoints):
            assert len(aws) == len(ews)
            for aw, ew in zip(aws, ews):
                assert aw.id == ew.id
                assert aw.speed_mps == ew.speed_mps
                assert aw.stop_sec == ew.stop_sec
                assert aw.point.x == ew.point.x
                assert aw.point.y == ew.point.y
                assert aw.point.z == ew.point.z

        assert len(a.batch_trajectories) == len(e.batch_trajectories)
        for ats, ets in zip(a.batch_trajectories, e.batch_trajectories):
            assert len(ats) == len(ets)
            for at, et in zip(ats, ets):
                assert at.id == et.id
                assert at.speed_mps == et.speed_mps
                assert at.stop_sec == et.stop_sec
                assert at.point.x == et.point.x
                assert at.point.y == et.point.y
                assert at.point.z == et.point.z

        assert len(a.batch_samples) == len(e.batch_samples)
        for abs_, ebs in zip(a.batch_samples, e.batch_samples):

            assert len(abs_) == len(ebs)
            for as_, es in zip(abs_, ebs):
                assert as_.point.x == es.point.x
                assert as_.point.y == es.point.y
                assert as_.point.z == es.point.z
                assert as_.orientation.x == es.orientation.x
                assert as_.orientation.y == es.orientation.y
                assert as_.orientation.z == es.orientation.z
                assert as_.time == es.time
                assert as_.speed_mps == es.speed_mps


def _check_raypath_insertion(
    insert: RayPathVec, exp: RayPathVec, time_idx: int, insert_only_first_ant_pair: bool
) -> None:
    """Check the raypaths are inserted correctly into the database."""
    assert clear_table(DB_SETTINGS, "raypaths") == 0
    assert (
        insert_raypaths(DB_SETTINGS, insert, time_idx, insert_only_first_ant_pair) == 0
    )
    act = read_raypaths(DB_SETTINGS, time_idx)

    assert len(act) == len(exp)
    for a, e in zip(act, exp):
        assert a.tx_id == e.tx_id
        assert a.rx_id == e.rx_id

        assert a.tx_ij[0] == e.tx_ij[0] and a.tx_ij[1] == e.tx_ij[1]
        assert a.rx_ij[0] == e.rx_ij[0] and a.rx_ij[1] == e.rx_ij[1]

        assert len(a.points) == len(e.points)
        for ap, ep in zip(a.points, e.points):
            assert ap[0] == ep[0]
            assert ap[1] == ep[1]
            assert ap[2] == ep[2]

        assert len(a.point_types) == len(e.point_types)
        for ap_t, ep_t in zip(a.point_types, e.point_types):
            assert ap_t == ep_t

        assert len(a.normals) == len(e.normals)
        for an, en in zip(a.normals, e.normals):
            assert an[0] == en[0]
            assert an[1] == en[1]
            assert an[2] == en[2]

        assert len(a.object_ids) == len(e.object_ids)
        for an, en in zip(a.object_ids, e.object_ids):
            assert an == en

        assert len(a.prim_ids) == len(e.prim_ids)
        for an, en in zip(a.prim_ids, e.prim_ids):
            assert an == en

        assert len(a.cir_ampl) == len(e.cir_ampl)
        for ac, ec in zip(a.cir_ampl, e.cir_ampl):
            assert ac == ec


def test_insert_rays() -> None:
    """Test the insertion and retrieval of raypaths data from the database."""
    r0 = RayPath()
    r0.tx_ij = [0, 0]
    r0.rx_ij = [0, 0]
    r0.points = np.array(
        [
            (3.5, 6.7, 8.9),
            (6.7, 4.4, 3.3),
            (4.5, 3.2, 1.1),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ]
    )
    r0.point_types = [
        EMInteractType.EMISSION,
        EMInteractType.REFLECTION,
        EMInteractType.RECEPTION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
    ]
    r0.object_ids = [-1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    r0.prim_ids = [-1, 7, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    r0.normals = np.array(
        [
            (3.57, 68.7, 8.96),
            (6.47, 4.04, -3.3),
            (41.5, 32.2, 12.1),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ]
    )
    r0.vegetation_depths = [0.0] * 12
    r0.tx_id = 1
    r0.rx_id = 2
    r0.rx_index = 0
    r0.num_points = 3
    r0.cir_ampl = np.array(
        [
            1.18 + 1.78j,
            0.0 + 0.0j,
            0.0 + 0.0j,
            2.12 + 2.22j,
        ],
        dtype=np.complex64,
    )

    r0_1 = RayPath()  # the same as r0 from a different antenna pair
    r0_1.tx_ij = [1, 2]
    r0_1.rx_ij = [0, 1]
    r0_1.points = np.array(
        [
            (2.4, 7.7, 8.2),
            (5.3, 4.4, 7.3),
            (2.4, 1.2, 6.9),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ]
    )
    r0_1.point_types = [
        EMInteractType.EMISSION,
        EMInteractType.REFLECTION,
        EMInteractType.RECEPTION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
    ]
    r0_1.prim_ids = [-1, 9, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    r0_1.normals = np.array(
        [
            (3.57, 48.7, 1.96),
            (5.47, 4.04, -3.3),
            (41.6, 32.4, 12.1),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ]
    )
    r0_1.vegetation_depths = [0.0] * 12
    r0_1.tx_id = 1
    r0_1.rx_id = 2
    r0_1.rx_index = 0
    r0_1.num_points = 3
    r0_1.cir_ampl = np.array(
        [
            1.58 + 2.78j,
            0.0 + 0.0j,
            0.0 + 0.0j,
            3.12 + 6.22j,
        ],
        dtype=np.complex64,
    )

    r1 = RayPath()
    r1.tx_ij = [0, 0]
    r1.rx_ij = [0, 0]
    r1.points = np.array(
        [
            (34.5, 6.7, 8.9),
            (64.7, 4.4, 3.3),
            (4.5, 3.2, 1.1),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ]
    )
    r1.point_types = [
        EMInteractType.EMISSION,
        EMInteractType.REFLECTION,
        EMInteractType.RECEPTION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
    ]
    r1.object_ids = [-1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    r1.prim_ids = [-1, 7, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    r1.normals = np.array(
        [
            (3.57, 68.7, 8.96),
            (6.447, 4.604, -3.3),
            (41.5, 32.2, 12.1),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ]
    )
    r1.vegetation_depths = [0.0] * 12
    r1.tx_id = 12
    r1.rx_id = 23
    r1.rx_index = 1
    r1.num_points = 3
    r1.cir_ampl = np.array(
        [
            2.42 + 2.21j,
            1.43 + 1.87j,
            5.21 + 4.83j,
            1.19 + 0.49j,
        ],
        dtype=np.complex64,
    )

    raypathvec_insert = RayPathVec([r0, r0_1, r1])
    exp_all_pairs_ant = RayPathVec([r0, r0_1, r1])
    exp_first_pair_ant = RayPathVec([r0, r1])

    time_idx = 5

    _check_raypath_insertion(raypathvec_insert, exp_all_pairs_ant, time_idx, False)
    _check_raypath_insertion(raypathvec_insert, exp_first_pair_ant, time_idx, True)


def test_cirs() -> None:
    """Test the insertion and retrieval of raypaths data from the database."""
    r0 = RayPath()
    r0.tx_ij = [0, 0]
    r0.rx_ij = [0, 0]
    r0.points = np.array(
        [
            (3.5, 6.7, 8.9),
            (6.7, 4.4, 3.3),
            (4.5, 3.2, 1.1),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ]
    )
    r0.point_types = [
        EMInteractType.RECEPTION,
        EMInteractType.RECEPTION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
        EMInteractType.EMISSION,
    ]
    r0.object_ids = [-1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    r0.prim_ids = [-1, 7, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    r0.normals = np.array(
        [
            (3.57, 68.7, 8.96),
            (6.47, 4.04, -3.3),
            (41.5, 32.2, 12.1),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ]
    )
    r0.vegetation_depths = [0.0] * 12
    r0.tx_id = 0
    r0.rx_id = 0
    r0.rx_index = 0
    r0.num_points = 3

    exp = RayPathVec([r0])
    txs = TXInfoVec([TXInfo()])
    rxs = RXInfoVec([RXInfo()])
    txi = U32Vec([0])
    rxi = U32VecVec([[0]])
    use_first_ant_pair = True
    time_idx = 5

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "cirs") == 0
    assert (
        insert_cirs(DB_SETTINGS, exp, txs, rxs, txi, rxi, use_first_ant_pair, time_idx)
        == 0
    )
    act = read_cirs(DB_SETTINGS, time_idx)

    assert len(exp) == len(act)
    for e, a in zip(exp, act):
        assert a.tx_id == e.tx_id
        assert a.rx_id == e.rx_id
        assert a.tx_ij[0] == e.tx_ij[0]
        assert a.tx_ij[1] == e.tx_ij[1]
        assert a.rx_ij[0] == e.rx_ij[0]
        assert a.rx_ij[1] == e.rx_ij[1]
        assert a.cir_delay == e.cir_delay

        assert len(e.cir_ampl == a.cir_ampl)
        for ep, ap in zip(e.cir_ampl, a.cir_ampl):
            assert ap.real == ep.real
            assert ap.imag == ep.imag


@pytest.mark.parametrize(
    "cfrs,txi,rxi",
    [
        (
            DeviceComplex2DVec(
                [
                    DeviceComplexVec(
                        [
                            DeviceComplex(1.0, 2.0),
                            DeviceComplex(3.0, 4.0),
                            DeviceComplex(5.0, 6.0),
                            DeviceComplex(7.0, 8.0),
                        ]
                    )
                ]
            ),
            [0],  # 1 RU
            [[0]],  # 1 UE
        ),
        (
            DeviceComplex2DVec(
                [
                    DeviceComplexVec(
                        [
                            # UE 0
                            DeviceComplex(-1.0, -2.0),
                            DeviceComplex(-3.0, -4.0),
                            DeviceComplex(-5.0, -6.0),
                            DeviceComplex(-7.0, -8.0),
                            # UE 1
                            DeviceComplex(1.0, 2.0),
                            DeviceComplex(3.0, 4.0),
                            DeviceComplex(5.0, 6.0),
                            DeviceComplex(7.0, 8.0),
                        ]
                    ),
                    DeviceComplexVec(
                        [
                            # UE 0
                            DeviceComplex(9.0, 10.0),
                            DeviceComplex(11.0, 12.0),
                            DeviceComplex(13.0, 14.0),
                            DeviceComplex(15.0, 16.0),
                            # UE 1
                            DeviceComplex(17.0, 18.0),
                            DeviceComplex(19.0, 20.0),
                            DeviceComplex(21.0, 22.0),
                            DeviceComplex(23.0, 24.0),
                        ]
                    ),
                ]
            ),
            [0, 1],  # 2 RUs
            [[0, 1], [0, 1]],  # 2 UEs
        ),
        (
            DeviceComplex2DVec([]),
            [0],  # 1 RU
            [[0]],  # 1 UE
        ),
        (
            DeviceComplex2DVec(
                [
                    DeviceComplexVec(
                        [
                            # UE 0
                            DeviceComplex(-1.0, -2.0),
                            DeviceComplex(-3.0, -4.0),
                            DeviceComplex(-5.0, -6.0),
                            DeviceComplex(-7.0, -8.0),
                            # UE 1
                            DeviceComplex(1.0, 2.0),
                            DeviceComplex(3.0, 4.0),
                            DeviceComplex(5.0, 6.0),
                            DeviceComplex(7.0, 8.0),
                        ]
                    ),
                    DeviceComplexVec(
                        [
                            # UE 1
                            DeviceComplex(17.0, 18.0),
                            DeviceComplex(19.0, 20.0),
                            DeviceComplex(21.0, 22.0),
                            DeviceComplex(23.0, 24.0),
                        ]
                    ),
                ]
            ),
            [0, 1],  # 2 RUs
            [[0, 1], [1]],  # 2 UEs for first RU, 1 UE for second RU
        ),
    ],
)
def test_cfrs(  # type: ignore[misc]
    cfrs: DeviceComplex2DVec, txi: List[int], rxi: List[List[int]]
) -> None:
    """Test the insertion and retrieval of CFR data from the database."""
    txs = TXInfoVec([TXInfo() for _ in range(len(txi))])
    rxs = RXInfoVec([RXInfo() for _ in range(len(rxi[0]))])

    for tx in txs:
        tx.fft_size = 4

    tx_indices = U32Vec(txi)
    rx_indices = U32VecVec(rxi)

    print(f"tx_indices: {tx_indices} rx_indices: {rx_indices}")
    use_first_ant_pair = True
    time_idx = 5
    samples_per_slot = 1

    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "cfrs") == 0

    result = insert_cfrs(
        DB_SETTINGS,
        cfrs,
        txs,
        rxs,
        tx_indices,
        rx_indices,
        use_first_ant_pair,
        samples_per_slot,
        time_idx,
    )
    assert result == 0

    act = read_cfrs(
        DB_SETTINGS,
        time_idx,
        txs,
        rxs,
        tx_indices,
        rx_indices,
        use_first_ant_pair,
        samples_per_slot,
    )

    assert len(cfrs) == len(act)
    for et, a in zip(cfrs, act):
        assert len(et) == len(a)
        for e, a_val in zip(et, a):
            assert a_val.real == e.real
            assert a_val.imag == e.imag


def _fast_mode_record(
    rx_id: int, element_id: int, ampl: complex, second: float
) -> RayPath:
    """One record of RU 0 in a fast-mode export: three points, one amplitude.

    element_id is the horizontal index of both elements (-1 = centre record).
    """
    r = RayPath()
    r.tx_id, r.rx_id, r.rx_index = 0, rx_id, 0
    r.tx_ij, r.rx_ij = [element_id, 0 if element_id >= 0 else -1], [0, 0]
    pts = np.zeros((12, 3), dtype=np.float32)
    pts[:3] = [(1.0, 2.0, 3.0), (second, 5.0, 6.0), (7.0, 8.0, 9.0)]
    r.points = pts
    r.point_types = [
        EMInteractType.EMISSION,
        EMInteractType.REFLECTION,
        EMInteractType.RECEPTION,
    ] + [EMInteractType.EMISSION] * 9
    r.object_ids = [-1, 0, -1] + [0] * 9
    r.prim_ids = [-1, 7, -1] + [0] * 9
    r.normals = np.zeros((12, 3), dtype=np.float32)
    r.vegetation_depths = [0.0] * 12
    r.num_points = 3
    r.cir_delay = 1.5e-7 * (rx_id + 1)
    r.cir_ampl = np.array([ampl, 0j, 0j, ampl * 0.5], dtype=np.complex64)
    return r


def _fast_mode_export() -> Tuple[List[RayPath], List[RayPath]]:
    """Two links of one RU, 2 x 2 element pairs each, then one centre record per link.

    The solver's fast-mode order: the RU's expanded records, then its centre
    set, whose element ids are all -1 and whose amplitude is its own.
    """
    expanded, centre = [], []
    for rx_id in (0, 1):
        for tx_h, rx_h in ((0, 0), (0, 1), (1, 0), (1, 1)):
            record = _fast_mode_record(rx_id, tx_h, complex(tx_h + 1, rx_h), 4.0)
            record.rx_ij = [rx_h, 0]
            expanded.append(record)
        record = _fast_mode_record(rx_id, -1, complex(0.25, -0.75), 4.5)
        record.rx_ij = [-1, -1]
        centre.append(record)
    return expanded, centre


def _read_rows(time_idx: int) -> List[Tuple[Tuple[int, ...], float, complex]]:
    """(ids, x of the second point, first amplitude) of every row, in table order."""
    return [
        (
            (a.tx_id, a.rx_id, a.tx_ij[0], a.tx_ij[1], a.rx_ij[0], a.rx_ij[1]),
            a.points[1][0],
            a.cir_ampl[0],
        )
        for a in read_raypaths(DB_SETTINGS, time_idx)
    ]


def test_insert_rays_fast_mode_writes_one_centre_row_per_path_per_link() -> None:
    """With insert_only_centre_records the table gets the centre set only.

    The rows carry element pair (0, 0).
    """
    expanded, centre = _fast_mode_export()
    export = RayPathVec(expanded + centre)
    assert create_database_and_tables(DB_SETTINGS) == 0
    for only_first_pair in (False, True):  # the pair option is not consulted
        assert clear_table(DB_SETTINGS, "raypaths") == 0
        assert insert_raypaths(DB_SETTINGS, export, 7, only_first_pair, True) == 0
        rows = _read_rows(7)
        assert [row[0] for row in rows] == [(0, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0)]
        # the centre path's own geometry and amplitude, not element pair (0, 0)'s
        assert [row[1] for row in rows] == pytest.approx([4.5, 4.5])
        assert [row[2] for row in rows] == [np.complex64(0.25 - 0.75j)] * 2


def test_insert_rays_never_mixes_centre_records_into_the_expanded_rows() -> None:
    """Without the flag the expanded set is written, the centre records never are."""
    expanded, centre = _fast_mode_export()
    export = RayPathVec(expanded + centre)
    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "raypaths") == 0
    assert insert_raypaths(DB_SETTINGS, export, 8, False) == 0
    rows = _read_rows(8)
    assert len(rows) == len(expanded)
    assert all(row[1] == pytest.approx(4.0) for row in rows)
    assert clear_table(DB_SETTINGS, "raypaths") == 0
    assert insert_raypaths(DB_SETTINGS, export, 8, True, False) == 0
    rows = _read_rows(8)
    assert [row[0] for row in rows] == [(0, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0)]
    assert [row[2] for row in rows] == [np.complex64(1.0 + 0.0j)] * 2


def test_cirs_are_built_from_the_expanded_records_alone() -> None:
    """The CIR rows of a fast-mode export equal those of its expanded records."""
    expanded, centre = _fast_mode_export()
    tx = TXInfo()
    tx.loc_antenna = Float3Vec([Float3(0.0, 0.0, 0.0), Float3(0.5, 0.0, 0.0)])
    tx.num_loc_antenna_vert = 1
    rx_infos = [RXInfo(), RXInfo()]
    for rx_id, rx in enumerate(rx_infos):
        rx.loc_antenna = Float3Vec([Float3(0.0, 0.0, 0.0), Float3(0.25, 0.0, 0.0)])
        rx.num_loc_antenna_vert = 1
        rx.rx_id = rx_id
    txs, rxs = TXInfoVec([tx]), RXInfoVec(rx_infos)
    txi, rxi = U32Vec([0]), U32VecVec([[0, 1]])
    assert create_database_and_tables(DB_SETTINGS) == 0
    seen = []
    for rays in (RayPathVec(expanded), RayPathVec(expanded + centre)):
        assert clear_table(DB_SETTINGS, "cirs") == 0
        assert insert_cirs(DB_SETTINGS, rays, txs, rxs, txi, rxi, False, 9) == 0
        seen.append(
            [
                (a.tx_id, a.rx_id, tuple(a.tx_ij), tuple(a.rx_ij), a.cir_delay)
                + tuple(a.cir_ampl)
                for a in read_cirs(DB_SETTINGS, 9)
            ]
        )
    assert seen[0] == seen[1]
    assert len(seen[0]) == 8  # 2 links x 2 x 2 element pairs


def test_insert_rays_centre_selection_falls_back_to_first_pair_without_centre() -> None:
    """An export without centre records (a solver without the centre export) still fills the table.

    The centre selection then writes element pair (0, 0) of every path, with
    that pair's amplitude, and the database library logs a warning.
    """
    expanded, _ = _fast_mode_export()
    export = RayPathVec(expanded)
    assert create_database_and_tables(DB_SETTINGS) == 0
    assert clear_table(DB_SETTINGS, "raypaths") == 0
    assert insert_raypaths(DB_SETTINGS, export, 10, False, True) == 0
    rows = _read_rows(10)
    assert [row[0] for row in rows] == [(0, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0)]
    assert [row[1] for row in rows] == pytest.approx([4.0, 4.0])
    assert [row[2] for row in rows] == [np.complex64(1.0 + 0.0j)] * 2

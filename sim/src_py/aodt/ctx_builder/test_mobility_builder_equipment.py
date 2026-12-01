# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for new-workflow mobility equipment building."""

import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
import numpy as np
import pytest
from aodt.ctx_builder import mobility_builder as mb
from aodt.fetcher.node_prim import RUPrim, UEPrim, WaypointConfig
from aodt.fetcher.scenario_prim import ScenarioPrim
from aodt.sim import sim_context_builder as scb
from aodt.sim.sim_context_builder import ConfigContainerNonSim
from aodt.utils import Float3  # type: ignore[attr-defined]
from aodt.utils.return_wrapper import Success, Failure
from aodt.mobility import User, UserEquipment  # type: ignore[attr-defined]

if TYPE_CHECKING:
    from aodt.calibration.models import SimConfigCalibration
    from aodt.fetcher.prim_composer import SimPrimContainer
    from aodt.fetcher.sim_config_parser import SimConfigDb


def test_build_user_equipments_manual_and_procedural(
    monkeypatch: pytest.MonkeyPatch,  # pylint: disable=unused-argument
) -> None:
    """Manual users use UEPrim; procedurals use default equipment."""
    scenario = ScenarioPrim()

    ue1 = UEPrim(
        aerial_ue_panel_type=5,
        aerial_ue_radiated_power=26.0,
        aerial_ue_mech_tilt=12.0,
        height_m=1.7,
    )

    prim_container = SimpleNamespace(
        scenario_prim=scenario,
        ue_prims={1: ue1},
        procedural_ue_prim=UEPrim(height_m=2.0, aerial_ue_panel_type=7),
    )

    panel_id_to_idx = {5: 2, 7: 0}

    manual = User(True, True, False)
    manual.user_id = 1

    procedural = User(False, False, False)
    procedural.user_id = 99

    result = mb._build_user_equipments(  # pylint: disable=protected-access
        prim_container=prim_container,  # type: ignore[arg-type]
        users=[manual, procedural],
        panel_id_to_idx=panel_id_to_idx,
    )
    assert not isinstance(result, Failure)
    equipments = result.value
    assert len(equipments) == 2

    # Manual user equipment from UEPrim
    assert equipments[0].panel == 2
    assert equipments[0].height == 1.7
    assert equipments[0].mech_tilt_degs == 12.0
    assert equipments[0].radiated_power_w == pytest.approx(10 ** ((26.0 - 30) / 10))

    # Procedural user equipment from the procedural UEPrim (deepcopied)
    assert isinstance(equipments[1], UserEquipment)
    assert equipments[1].panel == 0
    assert equipments[1].height == 2.0
    assert equipments[1] is not equipments[0]


class _WriteOnlyDbContext:  # pylint: disable=too-few-public-methods
    """DB context that serves the output-side settings and refuses everything else.

    ``db_settings`` is what the mobility writes need. Any other attribute is a
    read of simulation data, which a calibration build must never do.
    """

    db_settings = SimpleNamespace()

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"calibration build read db_context.{name}")


def test_calibration_config_builds_context_without_reading_a_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A calibration config runs the mobility model and reads no DB table.

    The real ``build_mobility_context`` runs. Only the engine and the DB
    writes are stubbed, so a DB read added back into the mobility build
    fails this test.
    """
    engine_calls: list[int] = []
    assembled: list[tuple[object, ...]] = []

    def fake_engine(**kwargs: object) -> int:
        engine_calls.append(cast(int, kwargs["total_user_count"]))
        return 0

    def fake_assemble(*args: object) -> object:
        assembled.append(args)
        return Success(SimpleNamespace())

    monkeypatch.setattr(mb, "check_nvml_health", lambda _: 0)
    monkeypatch.setattr(mb, "create_database_and_tables", lambda _: 0)
    monkeypatch.setattr(mb, "clear_mobility_tables_and_data", lambda *_: 0)
    monkeypatch.setattr(mb, "run_and_validate_mobility", fake_engine)
    monkeypatch.setattr(mb, "update_user_equipment", lambda *_: 0)
    monkeypatch.setattr(mb, "validate_and_write_mobility_data_to_db", lambda *_: 0)
    monkeypatch.setattr(mb, "build_ru_infos", lambda *_: Success([]))
    monkeypatch.setattr(
        mb, "_read_mobility_params", lambda *_: Success(SimpleNamespace(mcfg=None))
    )
    monkeypatch.setattr(mb, "_build_user_equipments", lambda **_: Success([]))

    antenna_context = SimpleNamespace(
        antenna_info=SimpleNamespace(panels=[]), panel_id_to_idx={}
    )
    monkeypatch.setattr(
        scb,
        "build_configs_context",
        lambda prim: Success(SimpleNamespace(antenna_context=antenna_context)),
    )
    monkeypatch.setattr(
        scb, "build_db_context", lambda cfg: Success(_WriteOnlyDbContext())
    )
    monkeypatch.setattr(
        scb, "build_geometry_context", lambda prim, cal: Success(SimpleNamespace())
    )
    monkeypatch.setattr(scb, "_assemble_sim_obj_container", fake_assemble)

    prim_container = SimpleNamespace(
        ru_prims={1: RUPrim(id=1, aerial_gnb_subcarrier_spacing=30)},
        scenario_prim=ScenarioPrim(
            sim_duration=0.0,
            sim_interval=0.0,
            sim_slots_per_batch=1,
            sim_samples_per_slot=1,
        ),
        world_prim=SimpleNamespace(meters_per_unit=1.0),
    )
    result = scb.build_sim_objects_container(
        cast("SimPrimContainer", prim_container),
        ConfigContainerNonSim(
            db_cfg=cast("SimConfigDb", SimpleNamespace()),
            cal_cfg=cast("SimConfigCalibration", SimpleNamespace()),
        ),
    )

    assert isinstance(result, Success)
    mobility_context = cast(mb.MobilityContextContainer, assembled[0][1])
    assert engine_calls == [mobility_context.mobility_config.users]
    assert not hasattr(mb, "_retrieve_mobility_state_from_db")


def test_extract_mobility_config_slot_mode_uses_lowest_ru_scs() -> None:
    """Slot-mode duration/interval use lowest RU id SCS (scs_khz / 15)."""
    ru_prims = {
        2: RUPrim(id=2, aerial_gnb_subcarrier_spacing=30),
        1: RUPrim(id=1, aerial_gnb_subcarrier_spacing=30),
    }
    lowest_ru_id = min(ru_prims)
    scs_khz = float(ru_prims[lowest_ru_id].aerial_gnb_subcarrier_spacing)
    assert lowest_ru_id == 1
    assert scs_khz == 30.0

    scenario = ScenarioPrim(
        sim_duration=0.0,
        sim_interval=0.0,
        sim_slots_per_batch=1,
        sim_samples_per_slot=1,
    )
    result = mb._extract_mobility_config(  # pylint: disable=protected-access
        scenario, scs_khz, 0.01
    )

    assert isinstance(result, Success)
    cfg = result.value
    slots_per_subframe = scs_khz / 15
    slot_time_in_seconds = 1.0e-3 / slots_per_subframe
    assert cfg.slot_symbol_mode is True
    assert cfg.duration == pytest.approx(1 * slot_time_in_seconds)
    assert cfg.interval == pytest.approx(slot_time_in_seconds / 1)


@pytest.mark.parametrize(
    ("scenario_mpu", "stage_mpu", "expected_scale", "warns"),
    [(0.01, 0.01, 100.0, False), (0.01, 1.0, 1.0, True), (1.0, 0.01, 100.0, True)],
    ids=["same", "metre_map", "centimetre_map"],
)
def test_extract_mobility_config_scale_is_the_maps(
    caplog: pytest.LogCaptureFixture,
    scenario_mpu: float,
    stage_mpu: float,
    expected_scale: float,
    warns: bool,
) -> None:
    """The mobility scale is 1 / the map's meters_per_unit; a different Scenario value warns."""
    caplog.set_level(logging.WARNING)
    scenario = ScenarioPrim(meters_per_unit=scenario_mpu)

    result = mb._extract_mobility_config(  # pylint: disable=protected-access
        scenario, 30.0, stage_mpu
    )

    assert isinstance(result, Success)
    assert result.value.scale == pytest.approx(expected_scale)
    lines = [r for r in caplog.records if "differs from the map's" in r.getMessage()]
    assert len(lines) == (1 if warns else 0)
    if warns:
        assert lines[0].levelno == logging.WARNING
        assert lines[0].getMessage() == (
            f"Scenario meters_per_unit {scenario_mpu:g} differs from the map's "
            f"{stage_mpu:g}; the map's value is used for the mobility speeds and "
            "distances and the RU / UE positions the server returns."
        )


def test_duplicate_starting_waypoint_gets_offset() -> None:
    """Verify duplicate UE starting positions are offset apart."""
    wp_kwargs = {
        "speed": 1.0,
        "pause_duration": 0.0,
        "azimuth_offset": 0.0,
        "arrival_time": 0.0,
    }
    ue1 = UEPrim()
    ue1.waypoints_cartesian = [WaypointConfig(pos=Float3(10.0, 20.0, 5.0), **wp_kwargs)]
    ue2 = UEPrim()
    ue2.waypoints_cartesian = [WaypointConfig(pos=Float3(10.0, 20.0, 5.0), **wp_kwargs)]

    rng = np.random.default_rng(42)
    seen: set[tuple[float, float, float]] = set()
    for ue_prim in [ue1, ue2]:
        wp0 = ue_prim.waypoints_cartesian[0]
        key = (wp0.pos.x, wp0.pos.y, wp0.pos.z)
        if key in seen:
            mb._offset_duplicate_waypoint(  # pylint: disable=protected-access
                wp0, 1.0, 0, rng
            )
        seen.add(key)

    assert ue1.waypoints_cartesian[0].pos.x == 10.0
    assert ue2.waypoints_cartesian[0].pos.x != 10.0
    assert ue2.waypoints_cartesian[0].pos.y != 20.0
    assert ue2.waypoints_cartesian[0].pos.z == 5.0

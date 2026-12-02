# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for YAML-only post-calibration SimConfig build."""

from dataclasses import dataclass, replace
import logging

import pytest
from aodt.fetcher.node_prim import RUPrim, UEPrim
from aodt.fetcher.utils import Float3

from aodt.calibration.tests.calibration_test_utils import (
    CALIBRATED_UE_GPX_SRC,
    make_calibrated_ue_prim,
    make_start_sim_result,
    make_submitted_config,
)
from aodt.calibration.adapters.prims import (
    FetcherPrimContainer,
    prepare_prims_for_publish,
)
from aodt.calibration.sim_config_merge import (
    build_calibrated_sim_config,
    validate_calibration_prim_contract,
)
from aodt.connector.omni_messages import StartSimResult
from aodt.fetcher.antenna_prim import PanelPrim
from aodt.fetcher.sim_config_parser import SimConfigContainer, UpdateAttrGroup
from aodt.utils.return_wrapper import Failure, Success


def _submitted_config() -> SimConfigContainer:
    """Create a SimConfig fixture with defaults and existing updates."""
    return make_submitted_config(
        include_asset_defaults=True,
        include_runtime_updates=True,
    )


def _start_sim_result() -> StartSimResult:
    """Runtime panel names after parser/antenna loading."""
    return make_start_sim_result()


@dataclass(frozen=True)
class ContractFailureCase:
    """Invalid calibrated prims rejected before building YAML."""

    name: str
    cal_prims: FetcherPrimContainer


CONTRACT_FAILURE_CASES = [
    ContractFailureCase(
        name="unknown_ru_id_fails",
        cal_prims=FetcherPrimContainer(ru_prims={99: RUPrim(id=99)}),
    ),
    ContractFailureCase(
        name="unknown_ue_id_fails",
        cal_prims=FetcherPrimContainer(ue_prims={99: UEPrim(id=99)}),
    ),
    ContractFailureCase(
        name="existing_panel_id_fails",
        cal_prims=FetcherPrimContainer(panel_prims={1: PanelPrim(id=1)}),
    ),
    ContractFailureCase(
        name="ru_dict_key_mismatch_fails",
        cal_prims=FetcherPrimContainer(ru_prims={2: RUPrim(id=1)}),
    ),
    ContractFailureCase(
        name="ue_dict_key_mismatch_fails",
        cal_prims=FetcherPrimContainer(ue_prims={2: UEPrim(id=1)}),
    ),
    ContractFailureCase(
        name="panel_dict_key_mismatch_fails",
        cal_prims=FetcherPrimContainer(panel_prims={6: PanelPrim(id=5)}),
    ),
]


def test_validate_calibration_prim_contract_success() -> None:
    """Existing RUs/UEs and new Panels satisfy the active contract."""
    cal_prims = FetcherPrimContainer(
        ru_prims={1: RUPrim(id=1, aerial_gnb_mech_azimuth=12.0)},
        ue_prims={1: UEPrim(id=1, aerial_ue_mech_tilt=10.0)},
        panel_prims={5: PanelPrim(id=5, antenna_names=["infinitesimal_dipole"])},
    )

    assert validate_calibration_prim_contract(_submitted_config(), cal_prims)


def test_publication_preserves_source_prims() -> None:
    """Publication preserves source prims."""
    source = FetcherPrimContainer(ue_prims={1: make_calibrated_ue_prim()})
    relative_path = source.ue_prims[1].gpx_config.src
    published = prepare_prims_for_publish(source, "/runs/calibration_e2e/")
    assert published.ue_prims[1].gpx_config.src == CALIBRATED_UE_GPX_SRC
    assert source.ue_prims[1].gpx_config.src == relative_path
    assert published.ue_prims[1] is not source.ue_prims[1]


def test_calibrated_ue_rejects_explicit_positions() -> None:
    """Calibrated ue rejects explicit positions."""
    prim = make_calibrated_ue_prim()
    prim.positions_cartesian = [Float3(x=0.0, y=0.0, z=0.0)]
    assert not validate_calibration_prim_contract(
        _submitted_config(), FetcherPrimContainer(ue_prims={1: prim})
    )


@pytest.mark.parametrize(
    "test_case",
    CONTRACT_FAILURE_CASES,
    ids=[tc.name for tc in CONTRACT_FAILURE_CASES],
)
def test_validate_calibration_prim_contract_failures(
    test_case: ContractFailureCase,
) -> None:
    """Invalid calibrated prim IDs or UE source data fail before merge."""
    assert not validate_calibration_prim_contract(
        _submitted_config(),
        test_case.cal_prims,
    )


def test_build_calibrated_sim_config_adds_yaml_only_calibration_outputs() -> None:
    """Calibrated YAML embeds derived paths and appended update groups."""
    submitted = _submitted_config()
    assert submitted.cal
    submitted.cal.targets.VegMaterials = True
    # build_calibrated_sim_config runs after the adapter, so it takes prims.
    cal_prims = FetcherPrimContainer(
        ru_prims={1: RUPrim(id=1, aerial_gnb_mech_azimuth=12.0)},
        ue_prims={
            1: prepare_prims_for_publish(
                FetcherPrimContainer(ue_prims={1: make_calibrated_ue_prim()}),
                output_key="runs/calibration_e2e",
            ).ue_prims[1]
        },
        panel_prims={
            5: PanelPrim(id=5, antenna_names=["infinitesimal_dipole"]),
            6: PanelPrim(id=6, antenna_names=["test_ele"]),
            7: PanelPrim(id=7, antenna_names=["test_siso_panel_1"]),
        },
    )

    result = build_calibrated_sim_config(_start_sim_result(), submitted, cal_prims)

    match result:
        case Success(value=merged):
            pass
        case Failure(code=code):
            pytest.fail(f"build_calibrated_sim_config failed with {code}")

    assert merged is not submitted
    assert submitted.sim.UEs.add[0].gpx.src == "tests/s3_test_data/gpx/New_file_1.gpx"
    assert merged.sim.UEs.add[0].gpx.src == CALIBRATED_UE_GPX_SRC
    assert merged.sim.Materials.calibration.definition == [
        "runs/calibration_e2e/Calibrated/Assets/Materials/materials_calibrated.json"
    ]
    assert merged.sim.Materials.calibration.assignment == [
        "runs/calibration_e2e/Calibrated/Assets/Materials/association.json"
    ]
    assert merged.sim.VegetationMaterials.calibration.definition == [
        "runs/calibration_e2e/Calibrated/Assets/Vegetation/veg_materials_calibrated.json"
    ]
    assert merged.sim.VegetationMaterials.calibration.assignment == [
        "runs/calibration_e2e/Calibrated/Assets/Vegetation/association.json"
    ]

    ru_update = merged.sim.RUs.update[-1]
    assert ru_update.ids == [1]
    assert ru_update.attributes == {
        "aerial_gnb_panel_type": 0,
        "aerial_gnb_mech_azimuth": 12.0,
        "aerial_gnb_mech_tilt": 0.0,
    }
    ue_update = merged.sim.UEs.update[-1]
    assert ue_update.ids == [1]
    assert ue_update.attributes == {
        "aerial_ue_panel_type": 1,
        "aerial_ue_initial_mech_azimuth": 0.0,
        "aerial_ue_mech_tilt": 10.0,
    }

    added_panels = {
        panel.id: panel for panel in merged.sim.Panels.add if panel.id in {5, 6, 7}
    }
    assert added_panels[5].panel_file == ""
    assert added_panels[6].panel_file == ""
    assert added_panels[7].panel_file == "test_data/panels/test_siso_panel.csv"

    panel_updates_by_id = {
        update.ids[0]: update.attributes
        for update in merged.sim.Panels.update
        if update.ids and update.ids[0] in {5, 6, 7}
    }
    assert panel_updates_by_id[5]["antenna_names"] == ["infinitesimal_dipole"]
    assert panel_updates_by_id[6]["antenna_names"] == ["test_data/panels/test_ele.csv"]
    assert 7 not in panel_updates_by_id
    assert "thetas" not in panel_updates_by_id[5]
    assert "phis" not in panel_updates_by_id[5]


def test_build_calibrated_sim_config_keeps_input_gpx_when_ues_not_trained() -> None:
    """A UE prim without a calibrated GPX keeps the submitted trajectory source."""
    submitted = _submitted_config()
    passthrough_ue = make_calibrated_ue_prim()
    passthrough_ue.gpx_config.src = ""
    cal_prims = FetcherPrimContainer(
        ue_prims={
            1: prepare_prims_for_publish(
                FetcherPrimContainer(ue_prims={1: passthrough_ue}),
                output_key="runs/calibration_e2e",
            ).ue_prims[1]
        },
    )

    match build_calibrated_sim_config(_start_sim_result(), submitted, cal_prims):
        case Success(value=merged):
            pass
        case Failure(code=code):
            pytest.fail(f"build_calibrated_sim_config failed with {code}")

    assert merged.sim.UEs.add[0].gpx.src == "tests/s3_test_data/gpx/New_file_1.gpx"
    ue_update = merged.sim.UEs.update[-1]
    assert ue_update.ids == [1]
    assert ue_update.attributes["aerial_ue_mech_tilt"] == 10.0


def test_build_calibrated_sim_config_merges_into_submitted_single_id_group() -> None:
    """Calibrated RU/UE fields merge into the submitted single-id update group."""
    submitted = _submitted_config()
    submitted.sim.RUs.update = [
        UpdateAttrGroup(ids=[1], attributes={"aerial_gnb_radiated_power": 43.0})
    ]
    submitted.sim.UEs.update = [
        UpdateAttrGroup(ids=["*"], attributes={"height_m": 2.0}),
        UpdateAttrGroup(ids=[1], attributes={"aerial_ue_radiated_power": 23.0}),
    ]
    cal_prims = FetcherPrimContainer(
        ru_prims={1: RUPrim(id=1, aerial_gnb_mech_azimuth=12.0)},
        ue_prims={1: make_calibrated_ue_prim()},
    )

    match build_calibrated_sim_config(_start_sim_result(), submitted, cal_prims):
        case Success(value=merged):
            pass
        case Failure(code=code):
            pytest.fail(f"build_calibrated_sim_config failed with {code}")

    ru_groups = [g for g in merged.sim.RUs.update if g.ids == [1]]
    assert len(ru_groups) == 1
    assert ru_groups[0].attributes == {
        "aerial_gnb_radiated_power": 43.0,
        "aerial_gnb_panel_type": 0,
        "aerial_gnb_mech_azimuth": 12.0,
        "aerial_gnb_mech_tilt": 0.0,
    }
    ue_groups = [g for g in merged.sim.UEs.update if g.ids == [1]]
    assert len(ue_groups) == 1
    assert ue_groups[0].attributes == {
        "aerial_ue_radiated_power": 23.0,
        "aerial_ue_panel_type": 1,
        "aerial_ue_initial_mech_azimuth": 0.0,
        "aerial_ue_mech_tilt": 10.0,
    }
    assert merged.sim.UEs.update[0].ids == ["*"]
    assert merged.sim.UEs.update[0].attributes == {"height_m": 2.0}
    assert len(merged.sim.UEs.update) == 2
    assert submitted.sim.RUs.update[0].attributes == {"aerial_gnb_radiated_power": 43.0}


def test_calibrated_group_moves_after_a_later_wildcard() -> None:
    """A later wildcard group cannot override the calibrated values."""
    submitted = _submitted_config()
    submitted.sim.RUs.update = [
        UpdateAttrGroup(ids=[1], attributes={"aerial_gnb_radiated_power": 43.0}),
        UpdateAttrGroup(ids=["*"], attributes={"aerial_gnb_mech_tilt": 7.0}),
    ]
    cal_prims = FetcherPrimContainer(
        ru_prims={1: RUPrim(id=1, aerial_gnb_mech_tilt=3.0)},
        ue_prims={},
    )

    match build_calibrated_sim_config(_start_sim_result(), submitted, cal_prims):
        case Success(value=merged):
            pass
        case Failure(code=code):
            pytest.fail(f"build_calibrated_sim_config failed with {code}")

    groups = merged.sim.RUs.update
    assert [g.ids for g in groups] == [["*"], [1]]
    assert groups[-1].attributes["aerial_gnb_mech_tilt"] == 3.0
    assert groups[-1].attributes["aerial_gnb_radiated_power"] == 43.0


def test_moved_group_keeps_no_uncalibrated_key_a_later_group_sets() -> None:
    """A later wildcard keeps winning for the keys calibration did not learn.

    Group [1] sets the radiated power to 43 and a later wildcard sets it to 40,
    so the submitted run uses 40. The calibrated YAML must not change that.
    """
    submitted = _submitted_config()
    submitted.sim.RUs.update = [
        UpdateAttrGroup(
            ids=[1],
            attributes={"aerial_gnb_radiated_power": 43.0, "aerial_gnb_mech_tilt": 5.0},
        ),
        UpdateAttrGroup(ids=["*"], attributes={"aerial_gnb_radiated_power": 40.0}),
    ]
    cal_prims = FetcherPrimContainer(
        ru_prims={1: RUPrim(id=1, aerial_gnb_mech_tilt=3.0)},
        ue_prims={},
    )

    match build_calibrated_sim_config(_start_sim_result(), submitted, cal_prims):
        case Success(value=merged):
            pass
        case Failure(code=code):
            pytest.fail(f"build_calibrated_sim_config failed with {code}")

    groups = merged.sim.RUs.update
    assert [g.ids for g in groups] == [["*"], [1]]
    assert groups[0].attributes == {"aerial_gnb_radiated_power": 40.0}
    assert "aerial_gnb_radiated_power" not in groups[-1].attributes
    assert groups[-1].attributes["aerial_gnb_mech_tilt"] == 3.0


def _effective_ru_attributes(
    groups: list[UpdateAttrGroup], ru_id: int
) -> dict[str, object]:
    """Apply the update groups in list order: the attributes one RU ends with."""
    attributes: dict[str, object] = {}
    for group in groups:
        if "*" in group.ids or ru_id in group.ids:
            attributes.update(group.attributes)
    return attributes


def _calibrated_rus_1_and_2() -> FetcherPrimContainer:
    """Calibrated tilt, azimuth and panel type for RU 1 and RU 2."""
    return FetcherPrimContainer(
        ru_prims={
            1: RUPrim(
                id=1,
                aerial_gnb_mech_tilt=3.0,
                aerial_gnb_mech_azimuth=10.0,
                aerial_gnb_panel_type=4,
            ),
            2: RUPrim(
                id=2,
                aerial_gnb_mech_tilt=8.0,
                aerial_gnb_mech_azimuth=20.0,
                aerial_gnb_panel_type=5,
            ),
        },
        ue_prims={},
    )


def _assert_one_value_per_calibrated_key(groups: list[UpdateAttrGroup]) -> None:
    """Each RU sets every calibrated key in one group, to its calibrated value."""
    assert [g.ids for g in groups] == [[1], [2]], "one group per calibrated RU"
    expected = {1: (3.0, 10.0, 4), 2: (8.0, 20.0, 5)}
    for ru_id, (tilt, azimuth, panel_type) in expected.items():
        for key in (
            "aerial_gnb_mech_tilt",
            "aerial_gnb_mech_azimuth",
            "aerial_gnb_panel_type",
        ):
            owners = [g for g in groups if ru_id in g.ids and key in g.attributes]
            assert len(owners) == 1, f"RU {ru_id} sets {key} in {len(owners)} groups"
        effective = _effective_ru_attributes(groups, ru_id)
        assert effective["aerial_gnb_mech_tilt"] == tilt
        assert effective["aerial_gnb_mech_azimuth"] == azimuth
        assert effective["aerial_gnb_panel_type"] == panel_type
        assert effective["aerial_gnb_radiated_power"] == 43.0


def test_calibrated_keys_leave_a_multi_id_group_that_lists_the_ru() -> None:
    """An RU listed in a multi-id group holds each calibrated key in one group only."""
    submitted = _submitted_config()
    submitted.sim.RUs.add.append(replace(submitted.sim.RUs.add[0], id=2))
    submitted.sim.RUs.update = [
        UpdateAttrGroup(
            ids=[1, 2],
            attributes={
                "aerial_gnb_radiated_power": 43.0,
                "aerial_gnb_mech_tilt": 5.0,
                "aerial_gnb_mech_azimuth": 280.0,
                "aerial_gnb_panel_type": 2,
            },
        )
    ]
    cal_prims = _calibrated_rus_1_and_2()

    match build_calibrated_sim_config(_start_sim_result(), submitted, cal_prims):
        case Success(value=merged):
            pass
        case Failure(code=code):
            pytest.fail(f"build_calibrated_sim_config failed with {code}")

    _assert_one_value_per_calibrated_key(merged.sim.RUs.update)


def test_calibrated_keys_leave_every_other_group_that_sets_them_for_the_ru() -> None:
    """A multi-id group and a later single-id group leave one value per key."""
    submitted = _submitted_config()
    submitted.sim.RUs.add.append(replace(submitted.sim.RUs.add[0], id=2))
    submitted.sim.RUs.update = [
        UpdateAttrGroup(
            ids=[1, 2],
            attributes={
                "aerial_gnb_radiated_power": 43.0,
                "aerial_gnb_mech_tilt": 5.0,
                "aerial_gnb_panel_type": 2,
            },
        ),
        UpdateAttrGroup(ids=[1], attributes={"aerial_gnb_mech_azimuth": 280.0}),
        UpdateAttrGroup(ids=[2], attributes={"aerial_gnb_mech_azimuth": 195.0}),
    ]

    match build_calibrated_sim_config(
        _start_sim_result(), submitted, _calibrated_rus_1_and_2()
    ):
        case Success(value=merged):
            pass
        case Failure(code=code):
            pytest.fail(f"build_calibrated_sim_config failed with {code}")

    _assert_one_value_per_calibrated_key(merged.sim.RUs.update)


def test_build_calibrated_sim_config_lists_calibrated_assignment_last(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A user assignment file stays first; the calibrated one is listed after it.

    The assignment files are read in list order and the later file wins for a
    shared hash, so calibration takes precedence over the user's file.
    """
    submitted = _submitted_config()
    assert submitted.cal
    submitted.sim.Materials.calibration.assignment = ["user/my_assignment.json"]
    caplog.set_level(logging.INFO)

    result = build_calibrated_sim_config(
        _start_sim_result(), submitted, FetcherPrimContainer()
    )

    match result:
        case Success(value=merged):
            pass
        case Failure(code=code):
            pytest.fail(f"build_calibrated_sim_config failed with {code}")

    assert merged.sim.Materials.calibration.assignment == [
        "user/my_assignment.json",
        "runs/calibration_e2e/Calibrated/Assets/Materials/association.json",
    ]
    assert submitted.sim.Materials.calibration.assignment == ["user/my_assignment.json"]
    lines = [
        r
        for r in caplog.records
        if r.getMessage().startswith("Calibration listed its MATERIAL_ASSIGN file")
    ]
    assert len(lines) == 1
    assert lines[0].levelno == logging.INFO
    assert "listed last, wins where they overlap" in lines[0].getMessage()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_build_calibrated_sim_config_skips_disabled_material_targets() -> None:
    """Disabled material targets do not append calibrated material YAML paths."""
    submitted = _submitted_config()
    assert submitted.cal
    submitted.cal.targets.Materials = False
    submitted.cal.targets.VegMaterials = False

    result = build_calibrated_sim_config(
        _start_sim_result(),
        submitted,
        FetcherPrimContainer(),
    )

    match result:
        case Success(value=merged):
            pass
        case Failure(code=code):
            pytest.fail(f"build_calibrated_sim_config failed with {code}")

    assert merged.sim.Materials.calibration.definition == []
    assert merged.sim.Materials.calibration.assignment == []
    assert merged.sim.VegetationMaterials.calibration.definition == []
    assert merged.sim.VegetationMaterials.calibration.assignment == []


def test_build_calibrated_sim_config_requires_cal_section() -> None:
    """A submitted config without cal metadata cannot produce calibrated YAML."""
    submitted = _submitted_config()
    submitted.cal = None

    result = build_calibrated_sim_config(
        _start_sim_result(),
        submitted,
        FetcherPrimContainer(),
    )

    assert isinstance(result, Failure)

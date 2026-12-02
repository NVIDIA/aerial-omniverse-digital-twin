# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for `aodt.fetcher.scenario_prim` in the YAML-first workflow."""

import json
import zipfile
from pathlib import Path
from typing import Callable, Dict

import pytest
from pydantic import ValidationError

from aodt.fetcher.prim_base import create_prim_from_dict
from aodt.fetcher.scenario_prim import (
    ScenarioPrim,
    create_scenario_prim,
    validate_scenario,
)
from aodt.fetcher.sim_config_parser import SimConfigBase, UpdateAttrGroup
from aodt.utils.return_wrapper import Failure, Success


@pytest.fixture(scope="session", name="scenario_asset_file")
def fixture_scenario_asset_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a temporary scenario.json asset file for testing.

    This fixture creates a scenario.json file in a temporary directory that persists
    for the entire test session and is automatically cleaned up afterwards.
    Uses tmp_path_factory for session-scoped temporary directory creation.

    Returns:
        Path: Path to the temporary scenario.json file.
    """
    tmp_dir = tmp_path_factory.mktemp("assets")
    scenario_file = tmp_dir / "scenario.json"

    scenario_data = {
        "sim_batches": {
            "displayName": "Simulation Batches",
            "doc": "Number of simulation batches",
            "value": 1,
        },
        "sim_duration": {
            "displayName": "Simulation Duration (s)",
            "doc": "Duration of simulation in seconds",
            "value": 1.0,
        },
        "sim_interval": {
            "displayName": "Simulation Interval (s)",
            "doc": "Time interval between steps in seconds",
            "value": 1.0,
        },
        "sim_em_interactions": {
            "displayName": "EM Interactions",
            "doc": "Max number of electromagnetic interactions (bounces)",
            "value": 5,
        },
        "sim_em_rays": {
            "displayName": "EM Rays (thousands)",
            "doc": "Number of rays in thousands",
            "value": 500,
        },
        "sim_em_sphere_radius": {
            "displayName": "EM Sphere Radius (m)",
            "doc": "Radius of the receiver sphere in meters",
            "value": 2.0,
        },
        "sim_gnb_panel_type": {
            "displayName": "gNB Panel Type",
            "doc": "Type of gNB antenna panel",
            "value": 2,
        },
        "sim_ue_panel_type": {
            "displayName": "UE Panel Type",
            "doc": "Type of UE antenna panel",
            "value": 1,
        },
        "sim_enable_wideband": {
            "displayName": "Enable Wideband",
            "doc": "Enable wideband simulation",
            "value": False,
        },
        "sim_simulation_mode": {
            "displayName": "Simulation Mode",
            "doc": "Simulation mode identifier",
            "value": 0,
        },
        "meters_per_unit": {
            "displayName": "Meters per Unit",
            "doc": "Scale factor: meters per unit",
            "value": 0.01,
        },
    }

    with open(scenario_file, "w", encoding="utf-8") as f:
        json.dump(scenario_data, f, indent=2)

    return scenario_file


class TestCreateScenarioPrim:
    """Tests for `create_scenario_prim`."""

    def test_loads_asset_defaults(self, scenario_asset_file: Path) -> None:
        """Loads default values from scenario asset."""
        cfg = SimConfigBase(default=str(scenario_asset_file))

        match create_scenario_prim(cfg):
            case Success(value=scenario):
                pass
            case Failure(code=c):
                raise AssertionError(f"create_scenario_prim failed: {c}")

        assert isinstance(scenario, ScenarioPrim)
        assert scenario.sim_em_rays == 500
        assert scenario.sim_em_interactions == 5
        assert scenario.sim_em_sphere_radius == 2.0
        # Panel defaults are int IDs in the new workflow
        assert scenario.sim_gnb_panel_type == 2
        assert scenario.sim_ue_panel_type == 1

    def test_applies_update_group_attributes(self, scenario_asset_file: Path) -> None:
        """Applies update group attributes to scenario."""
        cfg = SimConfigBase(
            default=str(scenario_asset_file),
            update=[
                UpdateAttrGroup(
                    ids=["*"], attributes={"sim_em_rays": 800, "sim_duration": 5.0}
                )
            ],
        )

        match create_scenario_prim(cfg):
            case Success(value=scenario):
                pass
            case Failure(code=c):
                raise AssertionError(f"create_scenario_prim failed: {c}")

        assert scenario.sim_em_rays == 800
        assert scenario.sim_duration == 5.0

    def test_records_where_each_attribute_came_from(
        self, scenario_asset_file: Path
    ) -> None:
        """The scenario remembers the source of every value it was given."""
        cfg = SimConfigBase(
            default=str(scenario_asset_file),
            update=[UpdateAttrGroup(ids=["*"], attributes={"sim_em_rays": 800})],
        )

        match create_scenario_prim(cfg):
            case Success(value=scenario):
                pass
            case Failure(code=c):
                raise AssertionError(f"create_scenario_prim failed: {c}")

        assert scenario.attribute_source("sim_em_rays") == "the configuration file"
        assert scenario.attribute_source("sim_em_interactions") == "the scenario asset"
        assert (
            scenario.attribute_source("sim_em_edge_capsule_radius_cm")
            == "the client default"
        )


class TestValidateScenario:
    """Tests for `validate_scenario`."""

    def test_dynamic_scattering_requires_urban_mobility(self) -> None:
        """Dynamic scattering requires urban mobility flag."""
        scenario = ScenarioPrim.model_validate(
            {
                "sim_enable_dynamic_scattering": True,
                "um_enable_urban_mobility": False,
            }
        )
        assert validate_scenario(scenario) is False

    def test_urban_mobility_enables_dynamic_scattering(self) -> None:
        """Urban mobility enables dynamic scattering."""
        scenario = ScenarioPrim.model_validate(
            {
                "um_num_vehicles": 10,
                "sim_enable_dynamic_scattering": False,
                "um_enable_urban_mobility": False,
            }
        )
        assert validate_scenario(scenario) is True
        assert scenario.sim_enable_dynamic_scattering is True
        assert scenario.um_enable_urban_mobility is True

    def test_negative_vram_budget_bytes_rejected(self) -> None:
        """Negative ``sim_em_vram_budget_bytes`` is rejected by Pydantic."""
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_vram_budget_bytes": -1})

    def test_default_vram_budget_bytes_is_zero(self) -> None:
        """Default VRAM budget is zero (automatic sizing)."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_vram_budget_bytes == 0

    def test_default_max_num_transmissions_is_ten(self) -> None:
        """Default max transmissions matches the native RTConfig default."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_max_num_transmissions == 10

    def test_default_max_num_paths_per_ant_pair_is_one_thousand(self) -> None:
        """Default per-antenna-pair path cap is 1000 records."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_max_num_paths_per_ant_pair == 1000

    def test_default_truncation_scope_is_common_set(self) -> None:
        """Default truncation scope is CommonSet (enum value 1)."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_truncation_scope == 1

    def test_default_write_truncation_receipts_is_true(self) -> None:
        """Truncation receipts default on, matching the native RTConfig default."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_write_truncation_receipts is True

    def test_default_write_cir_angles_is_false(self) -> None:
        """AODT Scenario base default is angle-off; DT allocations override it."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_write_cir_angles is False

    def test_default_fast_mode_is_on(self) -> None:
        """Fast mode is the product default; a configuration opts into slow mode."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_fast_mode is True
        slow = ScenarioPrim.model_validate({"sim_em_fast_mode": False})
        assert slow.sim_em_fast_mode is False

    def test_max_num_transmissions_out_of_range_rejected(self) -> None:
        """``sim_em_max_num_transmissions`` must stay in [0, 10]."""
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_max_num_transmissions": -1})
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_max_num_transmissions": 11})

    def test_invalid_truncation_scope_rejected(self) -> None:
        """``sim_em_truncation_scope`` only accepts the two enum values."""
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_truncation_scope": 2})

    def test_invalid_truncation_policy_rejected(self) -> None:
        """``sim_em_truncation_policy`` only accepts the three enum values."""
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_truncation_policy": 3})

    def test_edge_model_values_out_of_range_rejected(self) -> None:
        """The edge model bounds are the ones the solver refuses outside of."""
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_edge_min_dihedral_deg": 0.5})
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_edge_min_dihedral_deg": 90.0})
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_edge_capsule_radius_cm": 9.0})
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_edge_capsule_radius_cm": 2001.0})

    def test_edge_model_and_policy_defaults(self) -> None:
        """The three defaults are the solver's: 5 deg, 200 cm, strongest power."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_edge_min_dihedral_deg == 5.0
        assert scenario.sim_em_edge_capsule_radius_cm == 200.0
        assert scenario.sim_em_truncation_policy == 2

    def test_detector_window_caps_out_of_range_rejected(self) -> None:
        """Each cap takes 0 or a value inside the range of its own floor."""
        for key, value in (
            ("sim_em_rx_sphere_radius_max_cm", 9.0),
            ("sim_em_rx_sphere_radius_max_cm", 501.0),
            ("sim_em_rx_sphere_radius_max_cm", -1.0),
            ("sim_em_edge_capsule_radius_max_cm", 9.0),
            ("sim_em_edge_capsule_radius_max_cm", 2001.0),
            ("sim_em_edge_capsule_radius_max_cm", -1.0),
        ):
            with pytest.raises(ValidationError):
                ScenarioPrim.model_validate({key: value})

    def test_detector_window_caps_accept_zero(self) -> None:
        """Zero is the fixed window of every earlier release, not an error."""
        scenario = ScenarioPrim.model_validate(
            {
                "sim_em_rx_sphere_radius_max_cm": 0.0,
                "sim_em_edge_capsule_radius_max_cm": 0.0,
            }
        )
        assert scenario.sim_em_rx_sphere_radius_max_cm == 0.0
        assert scenario.sim_em_edge_capsule_radius_max_cm == 0.0

    def test_invalid_discovery_switches_rejected(self) -> None:
        """The probe and the election take 0 or 1 only."""
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_aimed_los_rays": 2})
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_relaunch_election": 2})

    def test_window_cap_and_switch_defaults(self) -> None:
        """The four defaults are the solver's: 500 cm, 500 cm, on, on."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_rx_sphere_radius_max_cm == 500.0
        assert scenario.sim_em_edge_capsule_radius_max_cm == 500.0
        assert scenario.sim_em_aimed_los_rays == 1
        assert scenario.sim_em_relaunch_election == 1


class TestScatterFirstAndBuildingGuards:
    """The scatter-first depth and the two building guards.

    Their own class: the values come in pairs the solver checks together,
    and the scenario suite above is already at its method budget.
    """

    def test_scatter_first_depth_out_of_range_rejected(self) -> None:
        """The depth is -1, 0, or a count the bounce budget can carry."""
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_scatter_first_reflections": -2})
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_scatter_first_reflections": 6})

    def test_scatter_first_depth_accepts_off_and_any_depth(self) -> None:
        """Zero is the program before the class and -1 is any depth."""
        for value in (-1, 0, 5):
            scenario = ScenarioPrim.model_validate(
                {"sim_em_scatter_first_reflections": value}
            )
            assert scenario.sim_em_scatter_first_reflections == value

    def test_building_guard_values_out_of_range_rejected(self) -> None:
        """The tolerance is 0 or inside its range, the state 0, 1 or 2."""
        for value in (-1.0, 0.5, 101.0):
            with pytest.raises(ValidationError):
                ScenarioPrim.model_validate({"sim_em_building_contact_tol_cm": value})
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_building_inside_guard": 3})

    def test_party_wall_rule_needs_the_contact_tolerance(self) -> None:
        """A tolerance of 0 beside the party-wall rule is refused here."""
        with pytest.raises(ValidationError):
            ScenarioPrim.model_validate({"sim_em_building_contact_tol_cm": 0.0})

        scenario = ScenarioPrim.model_validate(
            {
                "sim_em_building_contact_tol_cm": 0.0,
                "sim_em_building_inside_guard": 0,
            }
        )
        assert scenario.sim_em_building_contact_tol_cm == 0.0
        assert scenario.sim_em_building_inside_guard == 0

    def test_scatter_first_and_building_guard_defaults(self) -> None:
        """The three defaults are the solver's: one reflection, 20 cm, 2."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_scatter_first_reflections == 1
        assert scenario.sim_em_building_contact_tol_cm == 20.0
        assert scenario.sim_em_building_inside_guard == 2


class TestDiffractionAndDiffuseKnobs:
    """The exact diffraction children, the coefficient and the diffuse depth.

    Their own class, for the same reason as the class above.
    """

    def test_defaults_are_the_solver_defaults(self) -> None:
        """The three defaults are the solver's: on, exact weights, any depth."""
        scenario = ScenarioPrim()
        assert scenario.sim_em_keller_exact_children == 1
        assert scenario.sim_em_diffraction_coefficient == 1
        assert scenario.sim_em_diffuse_after_reflections == -1

    def test_values_the_solver_refuses_are_rejected(self) -> None:
        """Each takes only the values the solver accepts."""
        for key, value in (
            ("sim_em_keller_exact_children", 2),
            ("sim_em_keller_exact_children", -1),
            ("sim_em_diffraction_coefficient", 2),
            ("sim_em_diffuse_after_reflections", -2),
            ("sim_em_diffuse_after_reflections", 6),
        ):
            with pytest.raises(ValidationError):
                ScenarioPrim.model_validate({key: value})

    def test_values_the_solver_accepts_are_kept(self) -> None:
        """Off, the other coefficient and every depth in range are kept."""
        scenario = ScenarioPrim.model_validate(
            {
                "sim_em_keller_exact_children": 0,
                "sim_em_diffraction_coefficient": 0,
            }
        )
        assert scenario.sim_em_keller_exact_children == 0
        assert scenario.sim_em_diffraction_coefficient == 0
        for value in (-1, 0, 1, 5):
            scenario = ScenarioPrim.model_validate(
                {"sim_em_diffuse_after_reflections": value}
            )
            assert scenario.sim_em_diffuse_after_reflections == value


_REPO_ROOT = Path(__file__).resolve().parents[4]
_ASSET_PACK = _REPO_ROOT / "resource" / "assets.zip"
_SEED_ASSET = _REPO_ROOT / "sim" / "tests" / "s3_test_data" / "assets" / "scenario.json"


def _pack_scenario_asset() -> Dict[str, object]:
    """Return ``assets/scenario.json`` from the shipped asset pack.

    The tests also run from the installed package, where the repository
    tree is absent, and on a checkout whose large files were not fetched;
    both leave nothing to read, so the test is skipped rather than failed.
    """
    if not _ASSET_PACK.is_file():
        pytest.skip(f"asset pack not in this tree: {_ASSET_PACK}")
    if _ASSET_PACK.read_bytes().startswith(b"version https://git-lfs"):
        pytest.skip("asset pack is an unfetched large-file pointer")
    with zipfile.ZipFile(_ASSET_PACK) as pack:
        asset: Dict[str, object] = json.loads(pack.read("assets/scenario.json"))
    return asset


def _asset_says_fast_mode(asset: Dict[str, object]) -> bool:
    """Return the mode an asset pins, read the way a prim reads it."""
    entry = asset["sim_em_fast_mode"]
    assert isinstance(entry, dict)
    return bool(entry["value"])


def test_asset_pack_scenario_carries_the_fast_mode_default() -> None:
    """The shipped asset pack must not pin a mode against the field default.

    Every entry of a scenario asset fills its field before the YAML is
    applied, so an asset that names the mode decides it for every
    configuration that stays silent.  The pack therefore has to agree with
    the field default: otherwise a hand-written configuration runs the mode
    the pack chose while the documentation states the other one.
    """
    asset = _pack_scenario_asset()
    assert _asset_says_fast_mode(asset) is True

    built = create_prim_from_dict(ScenarioPrim, asset)
    assert isinstance(built, Success)
    assert built.value.sim_em_fast_mode is ScenarioPrim().sim_em_fast_mode is True


def test_asset_pack_and_seed_asset_agree_on_the_mode() -> None:
    """The pack a user unzips and the asset the tests seed name one mode."""
    assert _asset_says_fast_mode(_seed_scenario_asset()) is _asset_says_fast_mode(
        _pack_scenario_asset()
    )


def _seed_scenario_asset() -> Dict[str, object]:
    """Return the scenario asset the tests seed the object store with."""
    if not _SEED_ASSET.is_file():
        pytest.skip(f"seed asset not in this tree: {_SEED_ASSET}")
    seed: Dict[str, object] = json.loads(_SEED_ASSET.read_text(encoding="utf-8"))
    return seed


_SCENARIO_ASSETS: Dict[str, Callable[[], Dict[str, object]]] = {
    "pack": _pack_scenario_asset,
    "seed": _seed_scenario_asset,
}

# The one entry that names a value its field default does not name, kept here
# with its reason rather than hidden: the prim template, the stage fallback and
# both assets say 0 samples per slot, the builders turn 0 into one sample in
# slot mode, and only the field default says 1.  Moving either side changes
# what a configuration that stays silent simulates, so it is a decision of its
# own; test_the_entry_that_differs_from_its_field_default records the state.
_ENTRIES_ALLOWED_TO_DIFFER = frozenset({"sim_samples_per_slot"})


def _entry_value(asset: Dict[str, object], key: str) -> object:
    """Return one asset entry's value, read the way a prim reads it."""
    entry = asset[key]
    assert isinstance(entry, dict)
    return entry["value"]


@pytest.mark.parametrize("asset_name", sorted(_SCENARIO_ASSETS))
def test_asset_path_cap_entry_is_the_field_default(asset_name: str) -> None:
    """Both scenario assets must name the per-pair path cap the field names.

    An asset entry fills its field before the configuration file is read, so
    a pack that names 500 gives 500 to every configuration that stays silent
    while the field, the stage and the reference all say 1000.
    """
    asset = _SCENARIO_ASSETS[asset_name]()
    assert _entry_value(asset, "sim_em_max_num_paths_per_ant_pair") == 1000

    built = create_prim_from_dict(ScenarioPrim, asset)
    assert isinstance(built, Success)
    assert (
        built.value.sim_em_max_num_paths_per_ant_pair
        == ScenarioPrim().sim_em_max_num_paths_per_ant_pair
        == 1000
    )


@pytest.mark.parametrize("asset_name", sorted(_SCENARIO_ASSETS))
def test_asset_entries_agree_with_the_field_defaults(asset_name: str) -> None:
    """Every entry that shadows a field default has to repeat that default.

    The entry wins over the default, so the two disagreeing means the value a
    user gets is not the value the reference states.  Keys the model does not
    declare are ignored, as the model itself ignores them.
    """
    asset = _SCENARIO_ASSETS[asset_name]()
    defaults: Dict[str, object] = ScenarioPrim().model_dump()
    disagree: Dict[str, str] = {}
    for key in asset:
        if key not in defaults or key in _ENTRIES_ALLOWED_TO_DIFFER:
            continue
        stated = _entry_value(asset, key)
        if stated != defaults[key]:
            disagree[key] = f"asset {stated!r} vs default {defaults[key]!r}"
    assert not disagree, f"{asset_name} asset hides field defaults: {disagree}"


@pytest.mark.parametrize("asset_name", sorted(_SCENARIO_ASSETS))
def test_the_entry_that_differs_from_its_field_default(asset_name: str) -> None:
    """Record the single deviation both assets carry, so it stays visible.

    Zero samples per slot is what the prim template and the stage fallback
    say as well; the field default of one is the outlier, and the builders
    read zero as one sample in slot mode.  Should either side move, this test
    fails and the entry leaves the allowed list.
    """
    asset = _SCENARIO_ASSETS[asset_name]()
    assert _ENTRIES_ALLOWED_TO_DIFFER == frozenset({"sim_samples_per_slot"})
    assert _entry_value(asset, "sim_samples_per_slot") == 0
    assert ScenarioPrim().sim_samples_per_slot == 1

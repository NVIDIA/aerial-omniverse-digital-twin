# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=too-many-lines

"""Test sim_config_handler functionality."""

import json
import math
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Generator, TypedDict, Union, cast, Any
from copy import deepcopy
from pxr import Usd, Sdf, UsdGeom, Gf
from _pytest.fixtures import FixtureRequest
import pytest
import yaml
from clickhouse_driver import Client
from aodt.database import DBSettings, read_db_info, DBInfo  # type: ignore[attr-defined]
from aodt.sim.sim_config_handler import (
    SimConfigContainer,
    SimConfigDbContainer,
    SimConfigSimContainer,
    SimConfigSimAddContainer,
    _parse_db_section_from_sim_config,
    _parse_sim_section_from_sim_config,
    import_sim_config,
    update_prim_attributes,
    add_du_ru_ue_prim,
    _create_db_if_not_exists,
    _reset_db_content_if_required,
    _update_db_info_from_sim_config,
    _update_gis_assets_from_db_info,
    _preprocess_stage,
)
from aodt.stage.update_prim_attr import ConfigUpdateAttr, _get_prims_to_update
from aodt.stage.add_du_ru_ue import (
    ConfigAddDuRuUe,
    ConfigPositions,
)
from aodt.stage.db_reader import (
    restore_stage_from_db,
    setup_database,
)
from aodt.utils import StringVec, dict_to_string_pair_vec  # type: ignore[attr-defined]
from aodt.stage.prim_reader import save_prim_to_usda
from aodt.stage.world_reader import (
    get_coordinate_transformer,
    ConfigSpawnZone,
    CartesianPoint,
    GeoPoint,
)
from aodt.stage.gis_reader import SCGisContainer, ConfigVegContainer
from aodt.fetcher.utils import parse_clickhouse_url


@dataclass
class ParseDbSectionFromSimConfigTestCase:
    """Test case for _parse_db_section_from_sim_config function."""

    name: str
    reset: Union[bool, None]
    scene_url: Union[str, None]
    db_author: Union[str, None]
    db_notes: Union[str, None]
    expect_return_as_none: bool


TEST_CASES_PARSE_DB_SECTION_FROM_SIM_CONFIG = [
    ParseDbSectionFromSimConfigTestCase(
        name="normal_case",
        reset=True,
        scene_url="test_scene_url",
        db_author="test_author",
        db_notes="test_notes",
        expect_return_as_none=False,
    ),
    ParseDbSectionFromSimConfigTestCase(
        name="missing_reset",
        reset=None,
        scene_url="test_scene_url",
        db_author="test_author",
        db_notes="test_notes",
        expect_return_as_none=True,
    ),
    ParseDbSectionFromSimConfigTestCase(
        name="missing_scene_url",
        reset=True,
        scene_url=None,
        db_author="test_author",
        db_notes="test_notes",
        expect_return_as_none=False,
    ),
    ParseDbSectionFromSimConfigTestCase(
        name="missing_db_author",
        reset=True,
        scene_url="test_scene_url",
        db_author=None,
        db_notes="test_notes",
        expect_return_as_none=False,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_PARSE_DB_SECTION_FROM_SIM_CONFIG,
    ids=[f"{tc.name}" for tc in TEST_CASES_PARSE_DB_SECTION_FROM_SIM_CONFIG],
)
def test_parse_db_section_from_sim_config(
    test_case: ParseDbSectionFromSimConfigTestCase,
) -> None:
    """Test _parse_db_section_from_sim_config function."""
    data_db: Dict[str, Any] = {}  # type: ignore[explicit-any]
    if test_case.reset is not None:
        data_db["reset"] = test_case.reset
    if test_case.scene_url is not None:
        data_db["scene_url"] = test_case.scene_url
    if test_case.db_author is not None:
        data_db["db_author"] = test_case.db_author
    if test_case.db_notes is not None:
        data_db["db_notes"] = test_case.db_notes
    test_opt_in_tables = ["cfrs", "cirs", "raypaths", "test_table_0", "test_table_1"]
    data_db["opt_in_tables"] = test_opt_in_tables

    ret = _parse_db_section_from_sim_config(data_db=data_db)
    if test_case.expect_return_as_none:
        assert ret is None
    else:
        assert ret is not None
        assert ret.reset == test_case.reset
        if test_case.scene_url is not None:
            assert ret.scene_url == test_case.scene_url
        if test_case.db_author is not None:
            assert ret.db_author == test_case.db_author
        if test_case.db_notes is not None:
            assert ret.db_notes == test_case.db_notes
        assert ret.opt_in_tables == test_opt_in_tables


def _convert_sim_config_to_dict(  # type: ignore[explicit-any]
    sim_config: SimConfigContainer,
) -> Dict[str, Any]:
    """Convert sim config to dict.

    Args:
        sim_config: Return format from import_sim_config.

    Returns:
        Dict[str, Any]: Converted sim config.
    """
    sim_config_dict: Dict[str, Any] = {}  # type: ignore[explicit-any]
    if sim_config.db is not None:
        sim_config_dict["db"] = asdict(sim_config.db)
    if sim_config.sim is not None:
        dict_for_sim_section = {}
        for folder, sim_config_per_folder in sim_config.sim.items():
            folder_key = folder.strip("/")
            dict_for_sim_section[folder_key] = asdict(sim_config_per_folder)

            # add DU/RU/UE
            dict_for_sim_section[folder_key]["add"] = []
            for (
                position_waypoint
            ) in sim_config_per_folder.add.config_add_du_ru_ue.position_waypoints:
                position_waypoint_dict: Dict[str, Any] = {}  # type: ignore[explicit-any]
                position_waypoint_dict["id"] = position_waypoint.id
                if position_waypoint.position:
                    position_waypoint_dict["position"] = (
                        {
                            "x": position_waypoint.position.x,
                            "y": position_waypoint.position.y,
                            "z": position_waypoint.position.z,
                        }
                        if isinstance(position_waypoint.position, CartesianPoint)
                        else {
                            "lat": position_waypoint.position.lat,
                            "lon": position_waypoint.position.lon,
                        }
                    )
                if position_waypoint.waypoints:
                    position_waypoint_dict["waypoints"] = [
                        (
                            {
                                "x": waypoint.x,
                                "y": waypoint.y,
                                "z": waypoint.z,
                            }
                            if isinstance(waypoint, CartesianPoint)
                            else {
                                "lat": waypoint.lat,
                                "lon": waypoint.lon,
                            }
                        )
                        for waypoint in position_waypoint.waypoints
                    ]
                dict_for_sim_section[folder_key]["add"].append(position_waypoint_dict)

            # add spawn zone
            if sim_config_per_folder.add.config_spawn_zone.active:
                assert isinstance(
                    sim_config_per_folder.add.config_spawn_zone.position, CartesianPoint
                )
                dict_for_sim_section[folder_key]["add"] = [
                    {
                        "position": {
                            "x": sim_config_per_folder.add.config_spawn_zone.position.x,
                            "y": sim_config_per_folder.add.config_spawn_zone.position.y,
                            "z": sim_config_per_folder.add.config_spawn_zone.position.z,
                        }
                    }
                ]

        sim_config_dict["sim"] = dict_for_sim_section

    return sim_config_dict


@pytest.fixture(scope="session")
def create_base_correct_config(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[SimConfigContainer, None, None]:
    """Create a base correct config for YAML files for all test cases.

    Args:
        tmp_path_factory: Pytest tmp_path_factory object.

    Yields:
        SimConfigContainer: A dictionary containing the base correct config.
    """
    session_temp: Path = tmp_path_factory.mktemp("assets")

    base_scenario_config = SimConfigSimContainer(
        folder="/Scenario",
        asset=str(session_temp / "scenario_test.usda"),
        add=SimConfigSimAddContainer(),
        update=[
            ConfigUpdateAttr(
                ids=["*"],
                attributes={"sim:duration": 100, "sim:enable_wideband": False},
            )
        ],
        delete_ids=[],
        active=True,
    )

    base_du_config = SimConfigSimContainer(
        folder="/DUs",
        asset=str(session_temp / "du_test.usda"),
        add=SimConfigSimAddContainer(
            config_add_du_ru_ue=ConfigAddDuRuUe(
                position_waypoints=[
                    ConfigPositions(
                        id=2,
                        position=CartesianPoint(x=10.0, y=10.0, z=10.0),
                        waypoints=[],
                    )
                ],
                delete_ids=[1],
                active=True,
            ),
        ),
        update=[
            ConfigUpdateAttr(
                ids=["*"],
                attributes={"aerial:du:fft_size": 3},
            )
        ],
        delete_ids=[1],
        active=True,
    )

    base_ru_config = SimConfigSimContainer(
        folder="/RUs",
        asset=str(session_temp / "ru_test.usda"),
        add=SimConfigSimAddContainer(
            config_add_du_ru_ue=ConfigAddDuRuUe(
                position_waypoints=[
                    ConfigPositions(
                        id=2,
                        position=CartesianPoint(x=10.12, y=10.12, z=10.12),
                        waypoints=[],
                    ),
                    ConfigPositions(
                        id=3,
                        position=CartesianPoint(x=10.13, y=10.13, z=10.13),
                        waypoints=[],
                    ),
                ],
                delete_ids=[1, 2],
                active=True,
            ),
        ),
        update=[
            ConfigUpdateAttr(
                ids=["*"],
                attributes={"aerial:gnb:radiated_power": 99},
            )
        ],
        delete_ids=[1, 2],
        active=True,
    )

    base_ue_config = SimConfigSimContainer(
        folder="/UEs",
        asset=str(session_temp / "ue_test.usda"),
        add=SimConfigSimAddContainer(
            config_add_du_ru_ue=ConfigAddDuRuUe(
                position_waypoints=[
                    ConfigPositions(
                        id=1,
                        position=CartesianPoint(x=10.0, y=10.0, z=0.0),
                        waypoints=[
                            CartesianPoint(x=10.0, y=10.0, z=0.0),
                            GeoPoint(lat=10.01, lon=10.01),
                        ],
                    ),
                    ConfigPositions(
                        id=2,
                        position=CartesianPoint(x=40.0, y=40.0, z=0.0),
                        waypoints=[
                            GeoPoint(lat=40.0, lon=40.0),
                            GeoPoint(lat=50.0, lon=50.0),
                            GeoPoint(lat=60.0, lon=60.0),
                        ],
                    ),
                ],
                delete_ids=[1, 2],
                active=True,
            ),
        ),
        update=[],
        delete_ids=[1, 2],
        active=True,
    )

    base_panel_config = SimConfigSimContainer(
        folder="/Panels",
        asset=str(session_temp / "panel_test.usda"),
        add=SimConfigSimAddContainer(),
        update=[
            ConfigUpdateAttr(
                ids=[1],
                attributes={"aerial:panel:horizontal_spacing": 31.0},
            ),
            ConfigUpdateAttr(
                ids=[2],
                attributes={"aerial:panel:vertical_spacing": 52.0},
            ),
        ],
        delete_ids=[],
        active=True,
    )

    base_material_config = SimConfigSimContainer(
        folder="/Materials",
        asset=str(session_temp / "material_test.usda"),
        add=SimConfigSimAddContainer(),
        update=[
            ConfigUpdateAttr(
                ids=["concrete"],
                attributes={"lambda_r": 0.5},
            )
        ],
        delete_ids=[],
        active=True,
    )

    base_building_config = SimConfigSimContainer(
        folder="/World/buildings",
        asset=str(session_temp / "building_test.usda"),
        add=SimConfigSimAddContainer(),
        update=[],
        delete_ids=[],
        active=True,
    )

    base_building_exterior_config = SimConfigSimContainer(
        folder="/World/buildings/exterior",
        asset=str(session_temp / "building_test.usda"),
        add=SimConfigSimAddContainer(),
        update=[
            ConfigUpdateAttr(
                ids=["*"],
                attributes={"AerialRFMesh": False},
            )
        ],
        delete_ids=[],
        active=True,
    )

    base_building_interior_config = SimConfigSimContainer(
        folder="/World/buildings/interior",
        asset=str(session_temp / "building_test.usda"),
        add=SimConfigSimAddContainer(),
        update=[],
        delete_ids=[],
        active=True,
    )

    base_spawn_zone_config = SimConfigSimContainer(
        folder="/World/spawn_zone",
        asset=str(session_temp / "spawn_zone_test.usda"),
        add=SimConfigSimAddContainer(
            config_spawn_zone=ConfigSpawnZone(
                asset=str(session_temp / "spawn_zone_test.usda"),
                position=CartesianPoint(x=0, y=10, z=0),
                active=True,
            ),
        ),
        update=[
            ConfigUpdateAttr(
                attributes={"xformOp:translate": [150.2060449, 99.5086621, 0]},
            )
        ],
        delete_ids=[],
        active=True,
    )

    base_scatterers_config = SimConfigSimContainer(
        folder="/World/scatterers",
        asset=str(session_temp / "scatterers_test.usda"),
        add=SimConfigSimAddContainer(),
        update=[],
        delete_ids=[],
        active=True,
    )

    base_db_config = SimConfigDbContainer(
        reset=True,
        scene_url="test_scene_url",
        db_author="test_author",
        db_notes="test_notes",
        opt_in_tables=["cfrs", "cirs"],
        opt_in_tables_options={"raypaths": "first"},
    )

    sim_configs = SimConfigContainer(
        sim={
            "/Scenario": base_scenario_config,
            "/DUs": base_du_config,
            "/RUs": base_ru_config,
            "/UEs": base_ue_config,
            "/Panels": base_panel_config,
            "/Materials": base_material_config,
            "/World/buildings": base_building_config,
            "/World/buildings/exterior": base_building_exterior_config,
            "/World/buildings/interior": base_building_interior_config,
            "/World/scatterers": base_scatterers_config,
            "/World/spawn_zone": base_spawn_zone_config,
        },
        db=base_db_config,
    )

    yield sim_configs


@dataclass
class ParseSimSectionFromSimConfigTestCase:
    """Test case for _parse_sim_section_from_sim_config function."""

    name: str
    ru_position: Union[Dict[str, float], List[float]]
    ue_waypoints: Union[List[Dict[str, float]], List[float]]
    folders_with_invalid_update_section: List[str]
    folders_with_no_update_section: List[str]
    folders_with_invalid_add_section: List[str]
    expect_return_as_none: bool


TEST_CASES_PARSE_SIM_SECTION_FROM_SIM_CONFIG = [
    ParseSimSectionFromSimConfigTestCase(
        name="normal_cartesian_position",
        ru_position={"x": 10.0, "y": 10.0, "z": 10.0},
        ue_waypoints=[
            {"x": 10.0, "y": 10.0, "z": 0.0},
            {"x": 10.1, "y": 10.1, "z": 0.0},
        ],
        folders_with_invalid_update_section=[],
        folders_with_no_update_section=[],
        folders_with_invalid_add_section=[],
        expect_return_as_none=False,
    ),
    ParseSimSectionFromSimConfigTestCase(
        name="normal_geographic_position",
        ru_position={"lat": 10.0, "lon": 10.0, "alt": 10.0},
        ue_waypoints=[
            {"lat": 10.0, "lon": 10.0, "alt": 0.0},
            {"lat": 10.1, "lon": 10.1, "alt": 0.0},
        ],
        folders_with_invalid_update_section=[],
        folders_with_no_update_section=[],
        folders_with_invalid_add_section=[],
        expect_return_as_none=False,
    ),
    ParseSimSectionFromSimConfigTestCase(
        name="invalid_ru_position_type",
        ru_position=[10.0, 10.0],
        ue_waypoints=[
            {"lat": 10.0, "lon": 10.0, "alt": 0.0},
            {"lat": 10.1, "lon": 10.1, "alt": 0.0},
        ],
        folders_with_invalid_update_section=[],
        folders_with_no_update_section=[],
        folders_with_invalid_add_section=[],
        expect_return_as_none=True,
    ),
    ParseSimSectionFromSimConfigTestCase(
        name="invalid_ue_waypoints_type",
        ru_position=[10.0, 10.0, 10.0],
        ue_waypoints=[10.0, 10.0, 0.0, 0.0],
        folders_with_invalid_update_section=[],
        folders_with_no_update_section=[],
        folders_with_invalid_add_section=[],
        expect_return_as_none=True,
    ),
    ParseSimSectionFromSimConfigTestCase(
        name="invalid_scenario_update_section_wrong_keys",
        ru_position={"lat": 10.0, "lon": 10.0, "alt": 10.0},
        ue_waypoints=[],
        folders_with_invalid_update_section=["Scenario"],
        folders_with_no_update_section=[],
        folders_with_invalid_add_section=[],
        expect_return_as_none=True,
    ),
    ParseSimSectionFromSimConfigTestCase(
        name="invalid_scenario_update_section_wrong_type",  # update sec is a list, not a dict
        ru_position=[10.0, 10.0, 10.0],
        ue_waypoints=[],
        folders_with_invalid_update_section=["Scenario"],
        folders_with_no_update_section=[],
        folders_with_invalid_add_section=[],
        expect_return_as_none=True,
    ),
    ParseSimSectionFromSimConfigTestCase(
        name="invalid_ru_add_section_wrong_keys",
        ru_position=[10.0, 10.0, 10.0],
        ue_waypoints=[],
        folders_with_invalid_update_section=[],
        folders_with_no_update_section=[],
        folders_with_invalid_add_section=["RUs"],
        expect_return_as_none=True,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_PARSE_SIM_SECTION_FROM_SIM_CONFIG,
    ids=[f"{tc.name}" for tc in TEST_CASES_PARSE_SIM_SECTION_FROM_SIM_CONFIG],
)
def test_parse_sim_section_from_sim_config(  # pylint: disable=redefined-outer-name
    test_case: ParseSimSectionFromSimConfigTestCase,
    create_base_correct_config: SimConfigContainer,
) -> None:
    """Test _parse_sim_section_from_sim_config function."""
    sim_config_dict = _convert_sim_config_to_dict(create_base_correct_config)
    sim_config_sim_dict = sim_config_dict["sim"]
    sim_config_sim_dict["RUs"]["add"][0]["position"] = test_case.ru_position
    sim_config_sim_dict["UEs"]["add"][0]["waypoints"] = test_case.ue_waypoints
    for folder in test_case.folders_with_invalid_update_section:
        if test_case.name.endswith("wrong_keys"):
            sim_config_sim_dict[folder]["update"][0].update(
                {"invalid_key": "invalid_value"}
            )
        if test_case.name.endswith("wrong_type"):
            sim_config_sim_dict[folder]["update"] = {"invalid_key": "invalid_value"}

    for folder in test_case.folders_with_no_update_section:
        sim_config_sim_dict[folder]["update"] = []
    for folder in test_case.folders_with_invalid_add_section:
        sim_config_sim_dict[folder]["add"][0].update({"invalid_key": "invalid_value"})

    ret = _parse_sim_section_from_sim_config(sim_config_sim_dict)
    if test_case.expect_return_as_none:
        assert ret is None
    else:
        assert ret is not None


@dataclass
class ImportSimConfigTestCase:
    """Test case for import_sim_config function.

    Attributes:
        sim_config_path: Path to the sim config file.
        has_db_section: Whether the config has a db section.
        db_section_valid: Whether the db section is valid.
        has_sim_section: Whether the config has a sim section.
        sim_section_valid: Whether the sim section is valid.
        sim_folder_valid: Whether the sim folder is valid.
        expected_return: Expected return value from read_sim_config.
    """

    sim_config_path: str = ""
    has_db_section: bool = True
    db_section_valid: bool = True
    has_sim_section: bool = True
    sim_section_valid: bool = True
    sim_folder_valid: bool = True
    expected_return: int = 0


TEST_CASES_IMPORT_SIM_CONFIG = [
    ImportSimConfigTestCase(
        sim_config_path="test_sim_config_invalid.json",
        has_db_section=False,
        db_section_valid=False,
        has_sim_section=False,
        sim_section_valid=False,
        sim_folder_valid=False,
        expected_return=-1,
    ),
    ImportSimConfigTestCase(
        sim_config_path="test_sim_config.yml",
        has_db_section=True,
        db_section_valid=True,
        has_sim_section=True,
        sim_section_valid=True,
        sim_folder_valid=True,
        expected_return=0,
    ),
    ImportSimConfigTestCase(
        sim_config_path="test_sim_config.yml",
        has_db_section=True,
        db_section_valid=True,
        has_sim_section=True,
        sim_section_valid=True,
        sim_folder_valid=False,
        expected_return=-1,
    ),
    ImportSimConfigTestCase(
        sim_config_path="test_sim_config.yml",
        has_db_section=True,
        db_section_valid=True,
        has_sim_section=True,
        sim_section_valid=False,
        sim_folder_valid=False,
        expected_return=-1,
    ),
    ImportSimConfigTestCase(
        sim_config_path="test_sim_config.yml",
        has_db_section=True,
        db_section_valid=False,
        has_sim_section=True,
        sim_section_valid=True,
        sim_folder_valid=True,
        expected_return=-1,
    ),
    ImportSimConfigTestCase(
        sim_config_path="test_sim_config.yml",
        has_db_section=True,
        db_section_valid=True,
        has_sim_section=False,
        sim_section_valid=True,
        sim_folder_valid=True,
        expected_return=-1,
    ),
    ImportSimConfigTestCase(
        sim_config_path="test_sim_config.yml",
        has_db_section=False,
        db_section_valid=True,
        has_sim_section=True,
        sim_section_valid=True,
        sim_folder_valid=True,
        expected_return=-1,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_IMPORT_SIM_CONFIG,
    ids=[f"{idx}" for idx, _ in enumerate(TEST_CASES_IMPORT_SIM_CONFIG)],
)
def test_import_sim_config(  # pylint: disable=redefined-outer-name,too-many-branches # noqa: C901
    test_case: ImportSimConfigTestCase,
    create_base_correct_config: SimConfigContainer,  # pylint: disable=redefined-outer-name
    tmp_path: Path,
) -> None:
    """Test import_sim_config function.

    Args:
        test_case: Test case parameters.
        create_base_correct_config: Base correct config fixture.
        tmp_path: Pytest temporary path.
    """
    sim_config_dict = _convert_sim_config_to_dict(create_base_correct_config)

    if not test_case.has_db_section:
        sim_config_dict.pop("db")
    if test_case.has_db_section and not test_case.db_section_valid:
        sim_config_dict["db"].update({"invalid_key": "invalid_value"})

    if not test_case.has_sim_section:
        sim_config_dict.pop("sim")
    if test_case.has_sim_section:
        if not test_case.sim_section_valid:
            scenario_dict = sim_config_dict["sim"]["Scenario"]
            scenario_dict.update({"invalid_key": "invalid_value"})
        if not test_case.sim_folder_valid:
            sim_config_dict["sim"].update({"invalid_folder": "invalid_value"})

    sim_config_path = tmp_path / test_case.sim_config_path
    if test_case.sim_config_path.endswith(".yml"):
        with open(sim_config_path, "w", encoding="utf-8") as f:
            yaml.dump(sim_config_dict, f)
    else:
        with open(sim_config_path, "w", encoding="utf-8") as f:
            json.dump(sim_config_dict, f)

    scc = import_sim_config(str(sim_config_path))

    if (
        not test_case.sim_config_path.endswith(".yml")
        or not test_case.db_section_valid
        or not test_case.sim_section_valid
        or not test_case.sim_folder_valid
    ):
        assert scc is None
        return

    assert scc is not None

    if test_case.has_sim_section:
        assert scc.sim is not None
        assert isinstance(scc.sim, dict)
        assert "/Scenario" in scc.sim
        assert scc.sim["/Scenario"].active
        assert "/DUs" in scc.sim
        assert scc.sim["/DUs"].active
        assert "/RUs" in scc.sim
        assert scc.sim["/RUs"].active
        assert "/UEs" in scc.sim
        assert scc.sim["/UEs"].active
        assert "/Panels" in scc.sim
        assert scc.sim["/Panels"].active
        assert "/Materials" in scc.sim
        assert scc.sim["/Materials"].active
        assert "/World/buildings" in scc.sim
        assert scc.sim["/World/buildings"].active
        assert "/World/buildings/exterior" in scc.sim
        assert scc.sim["/World/buildings/exterior"].active
        assert "/World/buildings/interior" in scc.sim
        assert scc.sim["/World/buildings/interior"].active
    else:
        assert scc.sim is None

    if test_case.has_db_section:
        assert scc.db is not None
    else:
        assert scc.db is None


# Define types for the attributes
SdfValue = Union[str, int, float, bool, List[str], Gf.Vec3d, Gf.Vec3f]
AttrTuple = Tuple[Sdf.ValueTypeNames, SdfValue]
AttrDict = Dict[str, AttrTuple]
FoldersAttrDict = Dict[str, AttrDict]
StageAttrDict = TypedDict(
    "StageAttrDict",
    {
        "AttrsForBaseStage": FoldersAttrDict,
        "meters_per_unit": float,
        "stage_up_axis": str,
    },
)


@pytest.fixture(scope="session")
def create_base_attrs_for_stage() -> Generator[StageAttrDict, None, None]:
    """Create base attributes for a stage to reuse.

    Returns:
        StageAttrDict: Dictionary containing base attributes for different prim types.
    """
    stage: Usd.Stage = Usd.Stage.CreateInMemory()

    stage_up_axis = UsdGeom.Tokens.z
    UsdGeom.SetStageUpAxis(stage, stage_up_axis)

    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    ue_height = 200.0
    ue_radius = 150.0

    attrs_for_base_stage: Dict[str, Dict[str, Tuple[Sdf.ValueTypeNames, SdfValue]]] = {
        "Scenario": {
            "sim:ue:panel_type": (Sdf.ValueTypeNames.String, "TestUEPanel"),
            "sim:gnb:panel_type": (Sdf.ValueTypeNames.String, "TestRUPanel"),
            "sim:em:sphere_radius": (
                Sdf.ValueTypeNames.Float,
                ue_radius * meters_per_unit,
            ),
            "sim:ue:radius": (Sdf.ValueTypeNames.Float, 0.5),
            "sim:enable_wideband": (Sdf.ValueTypeNames.Bool, True),
            "sim:num_users": (Sdf.ValueTypeNames.Int, 10),
            "sim:ue:height": (Sdf.ValueTypeNames.Float, ue_height * meters_per_unit),
            "sim:duration": (Sdf.ValueTypeNames.Float, 1.0),
        },
        "DUs": {
            "aerial:du:fft_size": (Sdf.ValueTypeNames.Int, 4096),
            "aerial:du:reference_freq": (
                Sdf.ValueTypeNames.Float,
                2400,
            ),  # to be different from the panel for RU
            "aerial:du:num_antennas": (Sdf.ValueTypeNames.Int, 64),
            "aerial:du:id": (Sdf.ValueTypeNames.Int, 1),
            "xformOp:translate": (Sdf.ValueTypeNames.Double3, Gf.Vec3d(0, 0, 0)),
        },
        "RUs": {
            "aerial:gnb:cell_id": (Sdf.ValueTypeNames.Int, 1),
            "aerial:gnb:du_id": (Sdf.ValueTypeNames.Int, 1),
            "aerial:gnb:panel_type": (Sdf.ValueTypeNames.String, "TestRUPanel"),
            "aerial:gnb:radiated_power": (Sdf.ValueTypeNames.Double, 46.0),
            "aerial:gnb:height": (Sdf.ValueTypeNames.Double, 10.0),
            "aerial:gnb:mech_azimuth": (Sdf.ValueTypeNames.Float, 0.0),
            "aerial:gnb:mech_tilt": (Sdf.ValueTypeNames.Float, 0.0),
            "xformOp:translate": (Sdf.ValueTypeNames.Double3, Gf.Vec3d(0, 0, 0)),
            "xformOp:rotateXYZ": (Sdf.ValueTypeNames.Double3, Gf.Vec3d(0, 0, 0)),
            "xformOp:scale": (Sdf.ValueTypeNames.Double3, Gf.Vec3d(1, 1, 1)),
        },
        "UEs": {
            "aerial:ue:user_id": (Sdf.ValueTypeNames.Int, 1),
            "aerial:ue:height": (Sdf.ValueTypeNames.Float, ue_height),
            "aerial:ue:radiated_power": (Sdf.ValueTypeNames.Float, 1.0),
            "aerial:ue:panel_type": (Sdf.ValueTypeNames.String, "TestUEPanel"),
            "radius": (Sdf.ValueTypeNames.Float, ue_radius),
            "height": (Sdf.ValueTypeNames.Float, ue_height),
            "xformOp:translate": (Sdf.ValueTypeNames.Double3, Gf.Vec3d(10, 10, 150)),
        },
        "Panels": {
            "aerial:panel:antenna_elements": (
                Sdf.ValueTypeNames.StringArray,
                ["infinitesimal_dipole", "infinitesimal_dipole"],
            ),
            "aerial:panel:num_horizontal_elements": (Sdf.ValueTypeNames.Int, 1),
            "aerial:panel:num_vertical_elements": (Sdf.ValueTypeNames.Int, 1),
            "aerial:panel:dual_polarized": (Sdf.ValueTypeNames.Bool, True),
            "aerial:panel:reference_freq": (Sdf.ValueTypeNames.Float, 3600),
            "aerial:panel:horizontal_spacing": (Sdf.ValueTypeNames.Float, 42),
            "aerial:panel:vertical_spacing": (Sdf.ValueTypeNames.Float, 42),
        },
        "Materials": {"lambda_r": (Sdf.ValueTypeNames.Float, 0.5)},
        "World/buildings": {},
        "World/buildings/exterior": {"AerialRFMesh": (Sdf.ValueTypeNames.Bool, True)},
        "World/buildings/interior": {},
        "World/scatterers": {},
        "World/vegetation": {},
        "World/spawn_zone": {
            "xformOp:translate": (Sdf.ValueTypeNames.Double3, Gf.Vec3d(0, 1000, 0)),
            "xformOp:scale": (Sdf.ValueTypeNames.Double3, Gf.Vec3d(200, 1, 1)),
        },
    }

    yield {
        "AttrsForBaseStage": attrs_for_base_stage,
        "meters_per_unit": meters_per_unit,
        "stage_up_axis": stage_up_axis,
    }


def create_prim_and_add_attributes(
    stage: Usd.Stage,
    prim_path: str,
    attrs: AttrDict,
    prim_type: str,
) -> Usd.Prim:
    """Create a prim with attributes from attrs.

    Args:
        stage: USD stage to create the prim in.
        prim_path: Path of the prim to create.
        attrs: Dictionary of attribute names and their types and values.
        prim_type: Type of the prim to create.

    Returns:
        Usd.Prim: The created prim.
    """
    prim = stage.DefinePrim(prim_path, prim_type)
    for attr_name, (attr_type, value) in attrs.items():
        prim.CreateAttribute(attr_name, attr_type).Set(value)
    return prim


def create_base_stage(
    create_base_attrs_for_stage: StageAttrDict,  # pylint: disable=redefined-outer-name
) -> Usd.Stage:
    """Create a base stage with prims for testing.

    Args:
        create_base_attrs_for_stage: Dictionary containing base attributes for different prim types.

    Returns:
        Usd.Stage: The created stage with prims.
    """
    stage_up_axis = create_base_attrs_for_stage["stage_up_axis"]

    stage: Usd.Stage = Usd.Stage.CreateInMemory()

    UsdGeom.SetStageUpAxis(stage, stage_up_axis)

    attrs_scenario = create_base_attrs_for_stage["AttrsForBaseStage"]["Scenario"]
    # Create prims but don't store unused variables
    create_prim_and_add_attributes(stage, "/Scenario", attrs_scenario, "Scope")

    ue_attrs = create_base_attrs_for_stage["AttrsForBaseStage"]["UEs"]
    create_prim_and_add_attributes(stage, "/UEs/ue_0001", ue_attrs, "Capsule")
    ue_attrs.update({"aerial:ue:user_id": (Sdf.ValueTypeNames.Int, 3)})
    create_prim_and_add_attributes(stage, "/UEs/ue_0003", ue_attrs, "Capsule")
    ue_attrs.update({"aerial:ue:user_id": (Sdf.ValueTypeNames.Int, 5)})
    create_prim_and_add_attributes(stage, "/UEs/ue_0005", ue_attrs, "Capsule")

    ru_attrs = create_base_attrs_for_stage["AttrsForBaseStage"]["RUs"]
    create_prim_and_add_attributes(stage, "/RUs/ru_0001", ru_attrs, "Mesh")
    ru_attrs.update({"aerial:gnb:cell_id": (Sdf.ValueTypeNames.Int, 4)})
    create_prim_and_add_attributes(stage, "/RUs/ru_0004", ru_attrs, "Mesh")

    du_attrs = create_base_attrs_for_stage["AttrsForBaseStage"]["DUs"]
    create_prim_and_add_attributes(stage, "/DUs/du_0001", du_attrs, "Mesh")

    panel_attrs = create_base_attrs_for_stage["AttrsForBaseStage"]["Panels"]
    create_prim_and_add_attributes(stage, "/Panels/panel_01", panel_attrs, "Scope")
    panel_attrs.update(
        {
            "aerial:panel:antenna_elements": (
                Sdf.ValueTypeNames.StringArray,
                ["infinitesimal_dipole"],
            ),
            "aerial:panel:dual_polarized": (Sdf.ValueTypeNames.Bool, False),
        }
    )
    create_prim_and_add_attributes(stage, "/Panels/panel_02", panel_attrs, "Scope")

    material_attrs = create_base_attrs_for_stage["AttrsForBaseStage"]["Materials"]
    create_prim_and_add_attributes(
        stage, "/Materials/standard/concrete", material_attrs, "Scope"
    )
    create_prim_and_add_attributes(
        stage, "/Materials/standard/glass", material_attrs, "Scope"
    )

    spawn_zone_attrs = create_base_attrs_for_stage["AttrsForBaseStage"][
        "World/spawn_zone"
    ]
    create_prim_and_add_attributes(stage, "/World/spawn_zone", spawn_zone_attrs, "Mesh")

    return stage


@dataclass
class UpdatePrimAttributesTestCase:
    """Test case for update_prim_attributes function.

    Attributes:
        name: Name of the test case.
        folders_with_invalid_update_config: List of folders with invalid update config.
        folders_with_no_update_config: List of folders with no update config.
        expected_return: Expected return value from update_prim_attributes.
    """

    name: str
    folders_with_invalid_update_config: List[str]
    folders_with_no_update_config: List[str]
    expected_return: int


TEST_CASES_UPDATE_PRIM_ATTRIBUTES = [
    UpdatePrimAttributesTestCase(
        name="normal_case",
        folders_with_invalid_update_config=[],
        folders_with_no_update_config=[],
        expected_return=0,
    ),
    UpdatePrimAttributesTestCase(
        name="invalid_update_config_DU",  # non-existing attribute
        folders_with_invalid_update_config=["/DUs"],  # folder w/ child prims
        folders_with_no_update_config=[],
        expected_return=-1,
    ),
    UpdatePrimAttributesTestCase(
        name="invalid_update_config_scenario",  # non-existing attribute
        folders_with_invalid_update_config=["/Scenario"],  # folder w/o child prims
        folders_with_no_update_config=[],
        expected_return=-1,
    ),
    UpdatePrimAttributesTestCase(
        name="no_update_config_UE",
        folders_with_invalid_update_config=[],
        folders_with_no_update_config=["/UEs"],
        expected_return=0,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_UPDATE_PRIM_ATTRIBUTES,
    ids=[f"{tc.name}" for tc in TEST_CASES_UPDATE_PRIM_ATTRIBUTES],
)
def test_update_prim_attributes(  # type: ignore[misc] # pylint: disable=redefined-outer-name
    test_case: UpdatePrimAttributesTestCase,
    create_base_attrs_for_stage: StageAttrDict,  # pylint: disable=redefined-outer-name
    create_base_correct_config: SimConfigContainer,  # pylint: disable=redefined-outer-name
) -> None:
    """Test update_prim_attributes function.

    Args:
        test_case: Test case parameters.
        create_base_attrs_for_stage: Base attributes for stage fixture.
        create_base_correct_config: Base correct config fixture.
    """
    stage = create_base_stage(create_base_attrs_for_stage)
    local_sim_config: Dict[str, SimConfigSimContainer] = cast(
        Dict[str, SimConfigSimContainer],
        deepcopy(create_base_correct_config.sim),
    )

    for folder in test_case.folders_with_invalid_update_config:
        local_sim_config[folder].update[0].attributes.update(
            {"non-existing-attribute": "invalid_value"}
        )

    for folder in test_case.folders_with_no_update_config:
        local_sim_config[folder].update = []

    ret = update_prim_attributes(stage, local_sim_config)
    assert ret == test_case.expected_return
    if test_case.expected_return != 0:
        return

    # pylint: disable-next=too-many-nested-blocks
    for config_per_folder in local_sim_config.values():
        for update_config in config_per_folder.update:
            prims = _get_prims_to_update(
                stage,
                config_per_folder.folder,
                update_config.ids,
            )

            for prim in prims:
                # assert isinstance(update_config.attributes, dict)
                for attr_name, value in update_config.attributes.items():
                    if isinstance(value, list) and any(
                        isinstance(item, float) for item in value
                    ):
                        for attr_value_entry, attr_value_expected in zip(
                            prim.GetAttribute(attr_name).Get(), value
                        ):
                            assert isinstance(attr_value_expected, (int, float))
                            assert math.isclose(
                                attr_value_entry,
                                attr_value_expected,
                                rel_tol=1e-07,
                                abs_tol=0.0,
                            )
                    else:
                        assert prim.GetAttribute(attr_name).Get() == value


@dataclass
class AddDuRuUePrimTestCase:
    """Test case for add_du_ru_ue_prim function.

    Attributes:
        name: Name of the test case.
        folders_should_not_have_add_config: List of folders with invalid add config.
        expected_return: Expected return value from add_du_ru_ue_prim.
    """

    name: str
    folders_should_not_have_add_config: List[str]
    expected_return: int


TEST_CASES_ADD_DU_RU_UE_PRIM = [
    AddDuRuUePrimTestCase(
        name="normal_case", folders_should_not_have_add_config=[], expected_return=0
    ),
    AddDuRuUePrimTestCase(
        name="invalid_folder_to_have_add_config",
        folders_should_not_have_add_config=["/Scenario", "/Panels"],
        expected_return=0,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_ADD_DU_RU_UE_PRIM,
    ids=[f"{tc.name}" for tc in TEST_CASES_ADD_DU_RU_UE_PRIM],
)
def test_add_du_ru_ue_prim(  # type: ignore[misc]
    test_case: AddDuRuUePrimTestCase,
    create_base_attrs_for_stage: StageAttrDict,  # pylint: disable=redefined-outer-name
    create_base_correct_config: SimConfigContainer,  # pylint: disable=redefined-outer-name
) -> None:
    """Test add_du_ru_ue_prim function.

    Args:
        test_case: Test case parameters.
        create_base_attrs_for_stage: Base attributes for stage fixture.
        create_base_correct_config: Base correct config fixture.
    """
    stage = create_base_stage(create_base_attrs_for_stage)
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    ground_plane_prim = stage.DefinePrim("/World/ground_plane", "Scope")
    ground_plane_prim.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set(
        "EPSG:4326"
    )
    ground_plane_prim.CreateAttribute("asim:center_lat", Sdf.ValueTypeNames.Float).Set(
        0
    )
    ground_plane_prim.CreateAttribute("asim:center_lon", Sdf.ValueTypeNames.Float).Set(
        0
    )

    coordinate_transformer, return_code = get_coordinate_transformer(stage)
    assert coordinate_transformer is not None
    assert return_code == 0

    local_sim_config: Dict[str, SimConfigSimContainer] = cast(
        Dict[str, SimConfigSimContainer],
        deepcopy(create_base_correct_config.sim),
    )

    for folder in test_case.folders_should_not_have_add_config:
        local_sim_config[folder].add = SimConfigSimAddContainer(
            config_add_du_ru_ue=ConfigAddDuRuUe(
                asset=local_sim_config[folder].asset,
                position_waypoints=[
                    ConfigPositions(
                        id=0,
                        position=CartesianPoint(x=0, y=0, z=0),
                        waypoints=[],
                    )
                ],
                delete_ids=[5],
            )
        )

    # create_prim_from_usda is already tested in test_add_du_ru_ue_prim_impl.py,
    # here we use existing prims as templates without creating usda files.
    # Will call normalize_point_to_cartesian internally to normalize the position and waypoints
    # to Cartesian coordinates with unit into USD units.
    ret = add_du_ru_ue_prim(stage, local_sim_config, coordinate_transformer)
    assert ret == test_case.expected_return
    if test_case.expected_return != 0:
        return

    map_folder_to_prim_name = {"/DUs": "du", "/RUs": "ru", "/UEs": "ue"}
    map_folder_to_id_attr_name = {
        "/DUs": "aerial:du:id",
        "/RUs": "aerial:gnb:cell_id",
        "/UEs": "aerial:ue:user_id",
    }

    for folder in ["/DUs", "/RUs", "/UEs"]:
        config_per_folder: SimConfigSimContainer = local_sim_config[folder]
        prim_name = map_folder_to_prim_name[folder]
        id_attr_name = map_folder_to_id_attr_name[folder]
        for (
            config_position_per_prim
        ) in config_per_folder.add.config_add_du_ru_ue.position_waypoints:
            prim_path = (
                f"{folder}/{prim_name}_{str(config_position_per_prim.id).zfill(4)}"
            )
            prim = stage.GetPrimAtPath(prim_path)
            assert prim.IsValid()
            assert prim.GetAttribute(id_attr_name).Get() == config_position_per_prim.id

            time_code = 0 if folder == "/UEs" else Usd.TimeCode.Default()
            translate_val = prim.GetAttribute("xformOp:translate").Get(time_code)

            if folder == "/UEs":
                assert isinstance(config_position_per_prim.waypoints, list)
                waypoints = config_position_per_prim.waypoints
                assert len(waypoints) > 0
                waypoint_0 = waypoints[0]
                assert isinstance(waypoint_0, CartesianPoint)
                capsule = UsdGeom.Capsule(prim)
                height_unit = capsule.GetHeightAttr().Get()
                radius_unit = capsule.GetRadiusAttr().Get()
                z_offset = height_unit / 2 + radius_unit
                assert ret == 0
                assert translate_val == Gf.Vec3d(
                    waypoint_0.x,
                    waypoint_0.y,
                    waypoint_0.z + z_offset,
                )
                waypoints_attr = prim.GetAttribute("aerial:ue:waypoints")
                assert waypoints_attr.IsValid()
                for idx, waypoint in enumerate(waypoints):
                    assert isinstance(waypoint, CartesianPoint)
                    assert waypoints_attr.Get()[idx] == Gf.Vec3f(
                        waypoint.x, waypoint.y, waypoint.z
                    )
            else:
                assert isinstance(config_position_per_prim.position, CartesianPoint)
                meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
                ru_height_meter = prim.GetAttribute("aerial:gnb:height").Get()
                offset = (
                    ru_height_meter / meters_per_unit / 2 if folder == "/RUs" else 0.0
                )
                assert ret == 0
                assert translate_val == Gf.Vec3d(
                    config_position_per_prim.position.x,
                    config_position_per_prim.position.y,
                    config_position_per_prim.position.z + offset,
                )

    scenario = stage.GetPrimAtPath("/Scenario")
    assert scenario.IsValid()
    num_ue_expected = 0
    if stage.GetPrimAtPath("/UEs").IsValid():
        num_ue_expected = len(stage.GetPrimAtPath("/UEs").GetChildren())
    assert scenario.GetAttribute("sim:num_users").Get() == num_ue_expected


DB_HOST, DB_PORT = parse_clickhouse_url()
DB_NAME = "test_db"


@dataclass
class CreateDbIfNotExistsTestCase:
    """Test case for _create_db_if_not_exists function."""

    name: str
    src_db_exists: bool
    expect_return: int


TEST_CASES_CREATE_DB_IF_NOT_EXISTS = [
    CreateDbIfNotExistsTestCase(
        name="normal_db_exist", src_db_exists=True, expect_return=0
    ),
    CreateDbIfNotExistsTestCase(
        name="normal_db_nonexist", src_db_exists=False, expect_return=0
    ),
    CreateDbIfNotExistsTestCase(
        name="invalid_opt_in_tables", src_db_exists=False, expect_return=-1
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_CREATE_DB_IF_NOT_EXISTS,
    ids=[f"{tc.name}" for tc in TEST_CASES_CREATE_DB_IF_NOT_EXISTS],
)
def test_create_db_if_not_exists(
    test_case: CreateDbIfNotExistsTestCase,
    create_base_correct_config: SimConfigContainer,  # pylint: disable=redefined-outer-name
) -> None:
    """Test create_db_if_not_exists function."""
    local_db_config: SimConfigDbContainer = cast(
        SimConfigDbContainer, deepcopy(create_base_correct_config.db)
    )
    local_sim_config: Dict[str, SimConfigSimContainer] = cast(
        Dict[str, SimConfigSimContainer],
        deepcopy(create_base_correct_config.sim),
    )

    dbs = DBSettings(address=DB_HOST, name=DB_NAME, port=DB_PORT)
    opt_in_tables_init = ["cfrs", "cirs", "raypaths"]
    opt_in_tables_options_init = {"init_table_1": "init_option_1"}
    db_info_init = DBInfo(
        scene_url="",
        scene_timestamp="init_scene_timestamp",
        db_author="init_db_author",
        db_notes="init_db_notes",
        db_timestamp="init_scene_timestamp",
        db_schemas_version="1.3.0",
        db_content="",
        du_asset_path="init_du_asset_path",
        ru_asset_path="init_ru_asset_path",
        ue_asset_path="init_ue_asset_path",
        opt_in_tables=StringVec(opt_in_tables_init),
        opt_in_tables_options=dict_to_string_pair_vec(opt_in_tables_options_init),
    )

    if test_case.src_db_exists:  # if src db exists, we should not change it.
        ret = setup_database(
            db_settings=dbs,
            db_info=db_info_init,
            restore_session_from_db=False,
            restore_session_db_name="",
        )
        assert ret == 0

    if test_case.name == "invalid_opt_in_tables":
        local_db_config.opt_in_tables = ["invalid_table_1", "invalid_table_2"]

    ret = _create_db_if_not_exists(
        db_src=dbs,
        sim_config_db=local_db_config,
        sim_config_sim=local_sim_config,
    )
    assert ret == test_case.expect_return

    if test_case.expect_return != 0:
        return

    db_info = read_db_info(dbs)[0]
    assert (
        db_info.scene_url == db_info_init.scene_url
        if test_case.src_db_exists
        else local_db_config.scene_url
    )
    assert (
        db_info.db_author == db_info_init.db_author
        if test_case.src_db_exists
        else local_db_config.db_author
    )
    assert (
        db_info.db_notes == db_info_init.db_notes
        if test_case.src_db_exists
        else local_db_config.db_notes
    )
    assert (
        list(db_info.opt_in_tables) == opt_in_tables_init
        if test_case.src_db_exists
        else local_db_config.opt_in_tables
    )
    assert (
        db_info.du_asset_path == db_info_init.du_asset_path
        if test_case.src_db_exists
        else local_sim_config["/DUs"].asset
    )
    assert (
        db_info.ru_asset_path == db_info_init.ru_asset_path
        if test_case.src_db_exists
        else local_sim_config["/RUs"].asset
    )
    assert (
        db_info.ue_asset_path == db_info_init.ue_asset_path
        if test_case.src_db_exists
        else local_sim_config["/UEs"].asset
    )
    assert (
        db_info.opt_in_tables_options == db_info_init.opt_in_tables_options
        if test_case.src_db_exists
        else dict_to_string_pair_vec(local_db_config.opt_in_tables_options)
    )


@dataclass
class ResetDbIfRequiredTestCase:
    """Test case for _reset_db_content_if_required function."""

    name: str
    db_has_content: bool
    reset: bool
    expect_return: int


TEST_CASES_RESET_DB_IF_REQUIRED = [
    ResetDbIfRequiredTestCase(
        name="normal_reset_false", db_has_content=False, reset=True, expect_return=0
    ),
    ResetDbIfRequiredTestCase(
        name="normal_reset_false", db_has_content=True, reset=False, expect_return=0
    ),
    ResetDbIfRequiredTestCase(
        name="normal_reset_true", db_has_content=True, reset=True, expect_return=0
    ),
    ResetDbIfRequiredTestCase(
        name="missing_asset_path", db_has_content=False, reset=True, expect_return=-1
    ),
]


def _get_db_content(dbs: DBSettings) -> str:
    """Get the db_content from the db_info table.

    Args:
        dbs: DBSettings instance.
    """
    with Client(host=dbs.address, database=dbs.name, port=dbs.port) as client:
        return cast(
            str,
            client.execute(
                f"""
            SELECT db_content from {dbs.name}.db_info
            LIMIT 1;
            """
            )[0][0],
        )


class DatabaseSetup(TypedDict):
    """Type definition for database setup fixture return value."""

    dbs: DBSettings
    db_info_init: DBInfo


@pytest.fixture(scope="function")
def setup_test_database() -> Generator[DatabaseSetup, None, None]:
    """Fixture to setup test database for test_update_db_info_from_sim_config.

    This fixture is used by
    (1) test_reset_db_if_required
    (2) test_update_db_info_from_sim_config

    Yields:
        DatabaseSetup: Configured database settings and info with initialized database.
    """
    dbs = DBSettings(address=DB_HOST, name=DB_NAME, port=DB_PORT)
    db_info_init = DBInfo(
        scene_url="init_scene_url.usd",
        scene_timestamp="init_scene_timestamp",
        db_author="init_db_author",
        db_notes="init_db_notes",
        db_timestamp="init_scene_timestamp",
        db_schemas_version="1.3.0",
        db_content="",
        du_asset_path="init_du_asset_path",
        ru_asset_path="init_ru_asset_path",
        ue_asset_path="init_ue_asset_path",
        vehicle_asset_path="init_vehicle_asset_path",
        material_asset_path="init_material_asset_path",
        vegetation_asset_path=StringVec(["init_vegetation_asset_path"]),
        vegetation_material_asset_path="init_vegetation_material_asset_path",
        opt_in_tables=StringVec(["init_table_1", "init_table_2"]),
        opt_in_tables_options=dict_to_string_pair_vec(
            {"init_table_1": "init_option_1"}
        ),
    )

    ret = setup_database(
        db_settings=dbs,
        db_info=db_info_init,
        restore_session_from_db=False,
        restore_session_db_name="",
    )
    assert ret == 0

    yield {"db_info_init": db_info_init, "dbs": dbs}

    # Cleanup: Drop the database after the test
    _drop_database_if_exists(db_name=DB_NAME, db_host=DB_HOST, port=DB_PORT)


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_RESET_DB_IF_REQUIRED,
    ids=[f"{tc.name}" for tc in TEST_CASES_RESET_DB_IF_REQUIRED],
)
# pylint: disable-next=too-many-branches
def test_reset_db_if_required(  # type: ignore[misc] # noqa: C901
    test_case: ResetDbIfRequiredTestCase,
    setup_test_database: DatabaseSetup,  # pylint: disable=redefined-outer-name
    create_base_attrs_for_stage: StageAttrDict,  # pylint: disable=redefined-outer-name
    create_base_correct_config: SimConfigContainer,  # pylint: disable=redefined-outer-name
) -> None:
    """Test reset_db_if_required function."""
    local_sim_config: Dict[str, SimConfigSimContainer] = cast(
        Dict[str, SimConfigSimContainer],
        deepcopy(create_base_correct_config.sim),
    )
    local_db_config: SimConfigDbContainer = cast(
        SimConfigDbContainer, deepcopy(create_base_correct_config.db)
    )

    # Use the database settings from the fixture
    dbs = setup_test_database["dbs"]

    # write usda files based on local_sim_config into tmp_path in sim_config_per_folder.asset
    for folder, sim_config_per_folder in local_sim_config.items():
        if folder.startswith(
            "/World/buildings"
        ):  # skip /World/buildings, exterior and interior
            continue

        key = folder.strip("/")
        if key.startswith("UE"):
            prim_type = "Capsule"
        elif key.startswith("RU"):
            prim_type = "Mesh"
        elif key.startswith("DU"):
            prim_type = "Mesh"
        else:
            prim_type = "Scope"

        attrs = {
            attr_name: (type_name, False, value)
            for attr_name, (type_name, value) in create_base_attrs_for_stage[
                "AttrsForBaseStage"
            ][key].items()
        }

        save_prim_to_usda(
            prim_name=key,
            prim_type=prim_type,
            attrs=attrs,
            asset_path=sim_config_per_folder.asset,
        )

    if test_case.name == "missing_asset_path":
        local_sim_config["/Scenario"].asset = ""
        local_sim_config["/UEs"].asset = ""

    local_db_config.reset = test_case.reset

    ret = _reset_db_content_if_required(
        db_src=dbs,
        sim_config_db=local_db_config,
        sim_config_sim=local_sim_config,
    )
    assert ret == test_case.expect_return

    if test_case.expect_return != 0:
        return

    if test_case.db_has_content and (not test_case.reset):
        assert _get_db_content(dbs) == ""
    else:  # 1 /Scenario, 1 /UEs, 1 /RUs, 1 /DUs, 2 /Panels
        stage_test = Usd.Stage.CreateInMemory()
        ret = restore_stage_from_db(stage_test, dbs)
        assert ret == 0
        assert not stage_test.GetPrimAtPath("/init_prim").IsValid()

        scenario = stage_test.GetPrimAtPath("/Scenario")
        ues = stage_test.GetPrimAtPath("/UEs")
        rus = stage_test.GetPrimAtPath("/RUs")
        dus = stage_test.GetPrimAtPath("/DUs")
        panel_01 = stage_test.GetPrimAtPath("/Panels/panel_01")
        panel_02 = stage_test.GetPrimAtPath("/Panels/panel_02")

        assert scenario.IsValid()
        assert scenario.GetAttribute("sim:num_users").Get() == len(ues.GetChildren())
        assert scenario.GetAttribute("sim:ue:panel_type").Get() == "panel_01"
        assert scenario.GetAttribute("sim:gnb:panel_type").Get() == "panel_02"

        assert panel_01.IsValid()
        assert panel_01.HasAttribute("aerial:panel:reference_freq")
        assert panel_02.IsValid()
        assert panel_02.HasAttribute("aerial:panel:reference_freq")
        nh_ant_ru = panel_02.GetAttribute("aerial:panel:num_horizontal_elements").Get()
        nv_ant_ru = panel_02.GetAttribute("aerial:panel:num_vertical_elements").Get()
        n_pol_ru = (
            2 if panel_02.GetAttribute("aerial:panel:dual_polarized").Get() else 1
        )
        n_ant_ru = nh_ant_ru * nv_ant_ru * n_pol_ru

        assert dus.IsValid()
        for du in dus.GetChildren():
            assert du.GetAttribute("aerial:du:id").Get() == int(
                du.GetPath().pathString.split("_")[-1]
            )
            assert (
                du.GetAttribute("aerial:du:reference_freq").Get()
                == panel_02.GetAttribute("aerial:panel:reference_freq").Get()
            )
            assert du.GetAttribute("aerial:du:num_antennas").Get() == n_ant_ru

        assert rus.IsValid()
        for ru in rus.GetChildren():
            assert ru.GetAttribute("aerial:gnb:cell_id").Get() == int(
                ru.GetPath().pathString.split("_")[-1]
            )
            assert ru.GetAttribute("aerial:gnb:du_id").Get() == 1
            assert ru.GetAttribute("aerial:gnb:panel_type").Get() == "panel_02"

        meters_per_unit = create_base_attrs_for_stage["meters_per_unit"]
        assert ues.IsValid()
        for ue in ues.GetChildren():
            assert ue.GetAttribute("aerial:ue:user_id").Get() == int(
                ue.GetPath().pathString.split("_")[-1]
            )
            assert ue.GetAttribute("aerial:ue:panel_type").Get() == "panel_01"
            capsule = UsdGeom.Capsule(ue)
            assert (
                capsule.GetHeightAttr().Get()
                == scenario.GetAttribute("sim:ue:height").Get() / meters_per_unit
            )
            assert (
                capsule.GetRadiusAttr().Get()
                == scenario.GetAttribute("sim:ue:radius").Get() / meters_per_unit
            )


@dataclass
class UpdateDbInfoFromSimConfigTestCase:
    """Test case for _copy_dbinfo_from_src function."""

    name: str
    scene_url_in_sim_config: str
    opt_in_tables_in_sim_config: List[str]
    override_asset_paths: bool


TEST_CASES_UPDATE_DB_INFO_FROM_SIM_CONFIG = [
    UpdateDbInfoFromSimConfigTestCase(
        name="sim_config_db_none",
        scene_url_in_sim_config="",
        opt_in_tables_in_sim_config=[],
        override_asset_paths=False,
    ),  # pass None to _update_db_info_from_sim_config
    UpdateDbInfoFromSimConfigTestCase(
        name="sim_config_db_empty",
        scene_url_in_sim_config="",
        opt_in_tables_in_sim_config=[],
        override_asset_paths=False,
    ),  # pass empty SimConfigDbContainer
    UpdateDbInfoFromSimConfigTestCase(
        name="overide_scene_url",
        scene_url_in_sim_config="test_update_scene_url.usd",
        opt_in_tables_in_sim_config=[],
        override_asset_paths=False,
    ),  # pass normal SimConfigDbContainer
    UpdateDbInfoFromSimConfigTestCase(
        name="overide_opt_in_tables",
        scene_url_in_sim_config="",
        opt_in_tables_in_sim_config=["test_opt_in_table_1", "test_opt_in_table_2"],
        override_asset_paths=False,
    ),  # pass normal SimConfigDbContainer
    UpdateDbInfoFromSimConfigTestCase(
        name="override_asset_paths_and_opt_in_tables",
        scene_url_in_sim_config="",
        opt_in_tables_in_sim_config=["test_opt_in_table_1", "test_opt_in_table_2"],
        override_asset_paths=True,
    ),  # pass normal SimConfigDbContainer
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_UPDATE_DB_INFO_FROM_SIM_CONFIG,
    ids=[f"{tc.name}" for tc in TEST_CASES_UPDATE_DB_INFO_FROM_SIM_CONFIG],
)
def test_update_db_info_from_sim_config(  # type: ignore[misc]
    test_case: UpdateDbInfoFromSimConfigTestCase,
    setup_test_database: DatabaseSetup,  # pylint: disable=redefined-outer-name
) -> None:
    """Test copy_dbinfo_from_src function."""
    dbs: DBSettings = setup_test_database["dbs"]
    db_info_init: DBInfo = setup_test_database["db_info_init"]

    # Create SimConfigDbContainer based on test case
    if test_case.name == "sim_config_db_none":
        sim_config_db = None
    else:
        sim_config_db = SimConfigDbContainer(
            reset=False,
            scene_url=test_case.scene_url_in_sim_config,
            opt_in_tables=test_case.opt_in_tables_in_sim_config,
        )

    if test_case.override_asset_paths:
        sim_config_sim = {
            "/DUs": SimConfigSimContainer(
                asset="test_du_asset_path",
            ),
            "/RUs": SimConfigSimContainer(
                asset="test_ru_asset_path",
            ),
            "/UEs": SimConfigSimContainer(
                asset="test_ue_asset_path",
            ),
            "/World/scatterers": SimConfigSimContainer(
                asset="test_vehicle_asset_path",
            ),
            "/Materials": SimConfigSimContainer(
                asset="test_material_asset_path",
            ),
        }
    else:
        sim_config_sim = {
            "/DUs": SimConfigSimContainer(),
            "/RUs": SimConfigSimContainer(),
            "/UEs": SimConfigSimContainer(),
            "/World/scatterers": SimConfigSimContainer(),
            "/Materials": SimConfigSimContainer(),
        }

    # Call the function under test
    db_info_updated = _update_db_info_from_sim_config(
        db_src=dbs,
        sim_config_db=sim_config_db,
        sim_config_sim=sim_config_sim,
    )

    # Verify the result
    assert db_info_updated is not None

    # Check that the scene_url was updated if provided
    if test_case.scene_url_in_sim_config:
        assert db_info_updated.scene_url == test_case.scene_url_in_sim_config
    else:
        assert db_info_updated.scene_url == db_info_init.scene_url

    # Check that opt_in_tables were updated if provided
    if test_case.opt_in_tables_in_sim_config:
        assert (
            list(db_info_updated.opt_in_tables) == test_case.opt_in_tables_in_sim_config
        )
    else:
        assert list(db_info_updated.opt_in_tables) == list(db_info_init.opt_in_tables)

    # Check that asset paths were updated if provided
    if test_case.override_asset_paths:
        assert db_info_updated.du_asset_path == "test_du_asset_path"
        assert db_info_updated.ru_asset_path == "test_ru_asset_path"
        assert db_info_updated.ue_asset_path == "test_ue_asset_path"
        assert db_info_updated.material_asset_path == "test_material_asset_path"
        assert db_info_updated.vehicle_asset_path == "test_vehicle_asset_path"
    else:
        assert db_info_updated.du_asset_path == db_info_init.du_asset_path
        assert db_info_updated.ru_asset_path == db_info_init.ru_asset_path
        assert db_info_updated.ue_asset_path == db_info_init.ue_asset_path
        assert db_info_updated.material_asset_path == db_info_init.material_asset_path
        assert db_info_updated.vehicle_asset_path == db_info_init.vehicle_asset_path


def test_preprocess_stage() -> None:
    """Test _preprocess_stage function."""
    stage = Usd.Stage.CreateInMemory()
    scenario = stage.DefinePrim("/Scenario")
    scenario.CreateAttribute("sim:em:sphere_radius", Sdf.ValueTypeNames.Float).Set(
        101.0
    )
    ret = _preprocess_stage(stage)
    assert ret == 0
    assert scenario.HasAttribute("sim:ue:radius")
    assert scenario.GetAttribute("sim:ue:radius").Get() == 101.0


def _drop_database_if_exists(
    db_name: str, db_host: str = "localhost", port: int = 9000
) -> None:
    """Drop the database if it exists.

    Args:
        db_name: Name of the database to drop.
        db_host: Host address of the database server.
        port: Port number of the database server.
    """
    with Client(host=db_host, port=port) as client:
        client.execute(f"DROP DATABASE IF EXISTS {db_name}")


@pytest.fixture(scope="function", autouse=True)
def db_drop_teardown(request: FixtureRequest) -> Generator[None, None, None]:
    """Teardown fixture to drop database after tests.

    Args:
        request: Pytest request object.
    """
    yield  # Test function runs here

    test_name = request.function.__name__

    if test_name in ["test_create_db_if_not_exists"]:
        _drop_database_if_exists(db_name=DB_NAME, db_host=DB_HOST, port=DB_PORT)


@dataclass
class UpdateGisAssetsFromDbInfoTestCase:
    """Test case for _update_gis_assets_from_db_info function.

    Attributes:
        name: Name of the test case.
        scene_url: Scene URL from DBInfo.
        vegetation_active: Whether vegetation is active in sim_config_gis.
        has_existing_vegetation_path: Whether vegetation path already exists.
        expected_vegetation_path: Expected vegetation asset path result.
    """

    name: str
    scene_url: str
    vegetation_active: bool
    has_existing_vegetation_path: bool
    expected_vegetation_path: List[str]


TEST_CASES_UPDATE_GIS_ASSETS_FROM_DB_INFO = [
    UpdateGisAssetsFromDbInfoTestCase(
        name="both_paths_missing",
        scene_url=(
            "omniverse://omniverse-server.company.com/Users/aerial/"
            "plateau/tokyo_small.usd"
        ),
        vegetation_active=True,
        has_existing_vegetation_path=False,
        expected_vegetation_path=[
            (
                "omniverse://omniverse-server.company.com/Users/aerial/"
                "plateau/tokyo_small_assets/autosave_vegetation.geojson"
            )
        ],
    ),
    UpdateGisAssetsFromDbInfoTestCase(
        name="only_vegetation_path_missing",
        scene_url="omniverse://server.company.com/Users/john/maps/city/kyoto_large.usd",
        vegetation_active=True,
        has_existing_vegetation_path=False,
        expected_vegetation_path=[
            (
                "omniverse://server.company.com/Users/john/maps/city/"
                "kyoto_large_assets/autosave_vegetation.geojson"
            )
        ],
    ),
    UpdateGisAssetsFromDbInfoTestCase(
        name="both_paths_exist",
        scene_url="omniverse://server.company.com/Users/alice/maps/nagoya_small.usd",
        vegetation_active=True,
        has_existing_vegetation_path=True,
        expected_vegetation_path=["existing/path/vegetation.geojson"],
    ),
    UpdateGisAssetsFromDbInfoTestCase(
        name="vegetation_not_active",
        scene_url="omniverse://host.com/Users/bob/projects/2024/Q1/maps/test_map.usd",
        vegetation_active=False,
        has_existing_vegetation_path=False,
        expected_vegetation_path=[],
    ),
    UpdateGisAssetsFromDbInfoTestCase(
        name="nested_directory_structure",
        scene_url="omniverse://host.com/Users/carol/projects/2024/Q1/maps/test_map.usd",
        vegetation_active=True,
        has_existing_vegetation_path=False,
        expected_vegetation_path=[
            (
                "omniverse://host.com/Users/carol/projects/2024/Q1/maps/"
                "test_map_assets/autosave_vegetation.geojson"
            )
        ],
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_UPDATE_GIS_ASSETS_FROM_DB_INFO,
    ids=[f"{tc.name}" for tc in TEST_CASES_UPDATE_GIS_ASSETS_FROM_DB_INFO],
)
def test_update_gis_assets_from_db_info(
    test_case: UpdateGisAssetsFromDbInfoTestCase,
) -> None:
    """Test _update_gis_assets_from_db_info function.

    This test verifies that the function correctly:
    1. Parses the scene_url to extract the directory and filename
    2. Extracts the map name from the filename (without extension)
    3. Creates the gis_asset_dir_name as {map_name}_assets
    4. Builds the vegetation asset path correctly
    5. Only updates paths if vegetation is active and paths don't already exist

    Args:
        test_case: Test case parameters.
    """
    # Create mock DBInfo with scene_url
    db_info_src = DBInfo(
        scene_url=test_case.scene_url,
        scene_timestamp="2024-01-01",
        db_author="test_author",
        db_notes="test_notes",
        db_timestamp="2024-01-01",
        db_schemas_version="1.3.0",
        db_content="",
        du_asset_path="",
        ru_asset_path="",
        ue_asset_path="",
    )

    # Create SCGisContainer with vegetation config
    if test_case.has_existing_vegetation_path:
        existing_veg_path = ["existing/path/vegetation.geojson"]
    else:
        existing_veg_path = []

    sim_config_gis = SCGisContainer(
        vegetation=ConfigVegContainer(
            active=test_case.vegetation_active,
            geojson=existing_veg_path,
        ),
    )

    # Call the function under test
    result, ret_code = _update_gis_assets_from_db_info(db_info_src, sim_config_gis)

    # Verify results
    assert ret_code == 0
    assert isinstance(result, SCGisContainer)

    # Check vegetation asset path
    if not test_case.vegetation_active:
        # If vegetation not active, paths should remain unchanged
        assert result.vegetation.geojson == existing_veg_path
    else:
        # Check vegetation_asset_path
        if test_case.has_existing_vegetation_path:
            # If existing path, should not be overwritten
            assert result.vegetation.geojson == existing_veg_path
        else:
            # If no existing path, should be set to expected value
            assert result.vegetation.geojson == test_case.expected_vegetation_path

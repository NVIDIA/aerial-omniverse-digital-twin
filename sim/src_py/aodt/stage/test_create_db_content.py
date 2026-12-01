# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test create_db_content_impl functionality."""

from dataclasses import dataclass
from typing import Generator
from pxr import Usd, Sdf, Gf
import pytest
from _pytest.fixtures import SubRequest
from clickhouse_driver import Client
from aodt.stage.create_db_content import (
    _post_process_scenario,
    _post_process_du,
    _post_process_ru,
    _post_process_ue,
)

# _post_process_stage_create is tested in test_create_db_content.py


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


DBHOST = "localhost"
DBPORT = 9000
DBNAME = "test_db"


@pytest.fixture(scope="function", autouse=True)
def db_drop_teardown(request: SubRequest) -> Generator[None, None, None]:
    """Fixture to drop the database after tests.

    Args:
        request: Pytest request object containing test function information.
    """
    yield  # Test function runs here

    test_name = request.function.__name__

    if test_name in ["test_create_db_content"]:
        _drop_database_if_exists(db_name=DBNAME, db_host=DBHOST, port=DBPORT)


@dataclass
class PostProcessScenarioTestCase:
    """Test case for _post_process_scenario function.

    Attributes:
        n_UE: Number of UEs in the /UEs path.
        init_n_UE: Initial value of 'sim:num_users'.
        expected_return: Expected return value from the function.
    """

    n_ue: int  # number of UEs in the /UEs
    init_n_ue: int  # 'sim:num_users'
    expected_return: int


TEST_CASES_POST_PROCESS_SCENARIO = [
    PostProcessScenarioTestCase(n_ue=0, init_n_ue=0, expected_return=-1),
    PostProcessScenarioTestCase(n_ue=1, init_n_ue=0, expected_return=0),
    PostProcessScenarioTestCase(n_ue=2, init_n_ue=0, expected_return=0),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_POST_PROCESS_SCENARIO,
    ids=[f"{tc.n_ue}" for tc in TEST_CASES_POST_PROCESS_SCENARIO],
)
def test_post_process_scenario(test_case: PostProcessScenarioTestCase) -> None:
    """Test the _post_process_scenario function with different UE counts.

    Args:
        test_case: Test case containing UE count and expected return value.
    """
    stage = Usd.Stage.CreateInMemory()
    scenario = stage.DefinePrim("/Scenario")

    attr_num_users = scenario.CreateAttribute(
        "sim:num_users", Sdf.ValueTypeNames.UInt, True
    )
    attr_num_users.Set(test_case.init_n_ue)

    attr_gnb_panel_type = scenario.CreateAttribute(
        "sim:gnb:panel_type", Sdf.ValueTypeNames.String, True
    )
    attr_gnb_panel_type.Set("panel_init_01")

    attr_ue_panel_type = scenario.CreateAttribute(
        "sim:ue:panel_type", Sdf.ValueTypeNames.String, True
    )
    attr_ue_panel_type.Set("panel_init_02")

    for i in range(test_case.n_ue):
        stage.DefinePrim(f"/UEs/ue_000{i}", "Capsule")

    ret = _post_process_scenario(stage)
    if test_case.expected_return == 0:
        assert ret == 0
    else:
        assert ret == -1
        return
    assert (
        stage.GetPrimAtPath("/Scenario").GetAttribute("sim:gnb:panel_type").Get()
        == "panel_02"
    )
    assert (
        stage.GetPrimAtPath("/Scenario").GetAttribute("sim:ue:panel_type").Get()
        == "panel_01"
    )
    assert (
        stage.GetPrimAtPath("/Scenario").GetAttribute("sim:num_users").Get()
        == test_case.n_ue
    )


@dataclass
class PostProcessDuTestCase:
    """Test case for _post_process_du function.

    Attributes:
        n_DU: Number of DUs to create.
        panel_prim_path: Path to the panel prim.
        expected_return: Expected return value from the function.
    """

    n_du: int
    panel_prim_path: str
    expected_return: int


TEST_CASES_POST_PROCESS_DU = [
    # PostProcessDuTestCase(
    #     n_du=1, panel_prim_path="/Panels/panel_02", expected_return=0
    # ),
    PostProcessDuTestCase(
        n_du=2, panel_prim_path="/Panels/panel_01", expected_return=-1
    ),
    # PostProcessDuTestCase(
    #     n_du=2, panel_prim_path="/Panels/panel_02", expected_return=0
    # ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_POST_PROCESS_DU,
    ids=[f"{tc.n_du}" for tc in TEST_CASES_POST_PROCESS_DU],
)
def test_post_process_du(test_case: PostProcessDuTestCase) -> None:
    """Test the _post_process_du function with different DU configurations.

    Args:
        test_case: Test case containing DU count, panel path, and expected return value.
    """
    stage = Usd.Stage.CreateInMemory()

    panel = stage.DefinePrim(test_case.panel_prim_path)

    panel.CreateAttribute("aerial:panel:reference_freq", Sdf.ValueTypeNames.Float, True)
    panel.GetAttribute("aerial:panel:reference_freq").Set(340)

    panel.CreateAttribute(
        "aerial:panel:num_vertical_elements", Sdf.ValueTypeNames.Int, True
    )
    panel.GetAttribute("aerial:panel:num_vertical_elements").Set(4)

    panel.CreateAttribute(
        "aerial:panel:num_horizontal_elements", Sdf.ValueTypeNames.Int, True
    )
    panel.GetAttribute("aerial:panel:num_horizontal_elements").Set(8)

    panel.CreateAttribute("aerial:panel:dual_polarized", Sdf.ValueTypeNames.Bool, True)
    panel.GetAttribute("aerial:panel:dual_polarized").Set(True)

    for i in range(test_case.n_du):
        du = stage.DefinePrim(f"/DUs/du_000{i}", "Mesh")
        du.CreateAttribute("aerial:du:id", Sdf.ValueTypeNames.Int, True)
        du.GetAttribute("aerial:du:id").Set(i + 10)

        du.CreateAttribute("aerial:du:reference_freq", Sdf.ValueTypeNames.Float, True)
        du.GetAttribute("aerial:du:reference_freq").Set(1)  # different from panel

        du.CreateAttribute("aerial:du:num_antennas", Sdf.ValueTypeNames.Int, True)
        du.GetAttribute("aerial:du:num_antennas").Set(1)  # different from panel

    ret = _post_process_du(stage)
    if test_case.expected_return == 0:
        assert ret == 0
    else:
        assert ret == -1
        return

    for du in stage.GetPrimAtPath("/DUs").GetChildren():
        assert du.GetAttribute("aerial:du:id").Get() == int(
            du.GetPath().pathString.split("_")[-1]
        )
        assert du.GetAttribute("aerial:du:reference_freq").Get() == 340
        assert du.GetAttribute("aerial:du:num_antennas").Get() == 64


def test_post_process_ru() -> None:
    """Test the _post_process_ru function.

    Verifies that RU attributes are correctly updated.
    """
    stage = Usd.Stage.CreateInMemory()

    for i in range(3):
        ru = stage.DefinePrim(f"/RUs/ru_000{i}", "Capsule")
        ru.CreateAttribute("aerial:gnb:cell_id", Sdf.ValueTypeNames.Int, True)
        ru.GetAttribute("aerial:gnb:cell_id").Set(i + 10)

        ru.CreateAttribute("aerial:gnb:du_id", Sdf.ValueTypeNames.Int, True)
        ru.GetAttribute("aerial:gnb:du_id").Set(10)

        ru.CreateAttribute("aerial:gnb:panel_type", Sdf.ValueTypeNames.String, True)
        ru.GetAttribute("aerial:gnb:panel_type").Set("not_panel_02")

        ru.CreateAttribute("aerial:gnb:height", Sdf.ValueTypeNames.Float, True)
        ru.GetAttribute("aerial:gnb:height").Set(10.0)

        ru.CreateAttribute("aerial:gnb:mech_azimuth", Sdf.ValueTypeNames.Float, True)
        ru.GetAttribute("aerial:gnb:mech_azimuth").Set(0.0)

        ru.CreateAttribute("aerial:gnb:mech_tilt", Sdf.ValueTypeNames.Float, True)
        ru.GetAttribute("aerial:gnb:mech_tilt").Set(0.0)

        ru.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Float3, True)
        ru.GetAttribute("xformOp:translate").Set(Gf.Vec3f(0.0, 0.0, 0.0))

        ru.CreateAttribute("xformOp:rotateXYZ", Sdf.ValueTypeNames.Float3, True)
        ru.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(0.0, 0.0, 0.0))

        ru.CreateAttribute("xformOp:scale", Sdf.ValueTypeNames.Float3, True)
        ru.GetAttribute("xformOp:scale").Set(Gf.Vec3f(1.0, 1.0, 1.0))

    ret = _post_process_ru(stage)
    assert ret == 0

    for ru in stage.GetPrimAtPath("/RUs").GetChildren():
        assert ru.GetAttribute("aerial:gnb:cell_id").Get() == int(
            ru.GetPath().pathString.split("_")[-1]
        )
        assert ru.GetAttribute("aerial:gnb:du_id").Get() == 1


def test_post_process_ue() -> None:
    """Test the _post_process_ue function.

    Verifies that UE attributes are correctly updated.
    """
    stage = Usd.Stage.CreateInMemory()

    for i in range(3):
        ue = stage.DefinePrim(f"/UEs/ue_000{i}", "Capsule")
        ue.CreateAttribute("aerial:ue:user_id", Sdf.ValueTypeNames.Int, True)
        ue.GetAttribute("aerial:ue:user_id").Set(i + 10)

        ue.CreateAttribute("aerial:ue:panel_type", Sdf.ValueTypeNames.String, True)
        ue.GetAttribute("aerial:ue:panel_type").Set("not_panel_01")

    ret = _post_process_ue(stage)
    assert ret == 0

    for ue in stage.GetPrimAtPath("/UEs").GetChildren():
        assert ue.GetAttribute("aerial:ue:user_id").Get() == int(
            ue.GetPath().pathString.split("_")[-1]
        )

# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test RU stage read functionality."""

import math
from typing import Dict, Union, Any
from dataclasses import dataclass, field
import pytest
import numpy as np
from pxr import Sdf, UsdGeom, Usd, Gf
from aodt.utils import (  # type: ignore[attr-defined]
    Float3,
    I32Vec,
    StringVec,
    FloatVec,
    IntPairVec,
)
from aodt.emsolver import AntennaPanel  # type: ignore[attr-defined]
from aodt.stage.ru_reader import (
    build_ru_info,
    load_deployed_rus,
    postprocess_update_ru_attr,
)


def test_antenna_setup_and_positions() -> None:
    """Test antenna panel setup, transformation, and antenna positions."""
    # 2x2 antenna panel
    tx_panel = AntennaPanel(
        panel_name="panel",
        antenna_names=StringVec(["ant1", "ant2", "ant3", "ant4"]),
        antenna_pattern_indices=I32Vec([0, 1, 2, 3]),
        frequencies=FloatVec(),
        thetas=FloatVec(),
        phis=FloatVec(),
        reference_freq=28e9,
        dual_polarized=True,
        num_loc_antenna_horz=2,
        num_loc_antenna_vert=2,
        antenna_spacing_horz=0.5,  # 0.5m spacing
        antenna_spacing_vert=0.5,
        antenna_roll_angle_first_polz=0.0,
        antenna_roll_angle_second_polz=math.pi / 2,
    )

    test_params: Dict[str, Union[int, float]] = {
        "tx_id": int(1),
        "panel_id": int(1),
        "height_from_cylinder_base_m": float(2.0),  # meters
        "mech_azimuth_deg": float(45.0),  # 45 degrees rotation around Z
        "mech_tilt_deg": float(30.0),  # 30 degrees tilt
        "subcarrier_spacing_hz": float(30e3),  # Hz
        "fft_size": int(2048),
        "radiated_power_w": float(1.0),  # W
        "meters_per_unit": float(0.05),
    }

    tx_translation = Float3(1.0, 2.0, 3.0)
    tx_info, error_code = build_ru_info(
        tx_translation=tx_translation,
        tx_panel=tx_panel,
        tx_id=int(test_params["tx_id"]),
        panel_id=int(test_params["panel_id"]),
        height_from_cylinder_base_m=float(test_params["height_from_cylinder_base_m"]),
        mech_azimuth_deg=float(test_params["mech_azimuth_deg"]),
        mech_tilt_deg=float(test_params["mech_tilt_deg"]),
        subcarrier_spacing_hz=float(test_params["subcarrier_spacing_hz"]),
        fft_size=int(test_params["fft_size"]),
        radiated_power_w=float(test_params["radiated_power_w"]),
        meters_per_unit=float(test_params["meters_per_unit"]),
    )

    assert error_code == 0, "Expected successful execution"
    assert tx_info is not None, "Expected valid TXInfo object"

    assert tx_info.tx_id == test_params["tx_id"]
    assert tx_info.panel_id == I32Vec([test_params["panel_id"]])
    assert tx_info.height == test_params["height_from_cylinder_base_m"]
    assert tx_info.mech_azimuth_deg == test_params["mech_azimuth_deg"]
    assert tx_info.mech_tilt_deg == test_params["mech_tilt_deg"]
    assert tx_info.carrier_freq == tx_panel.reference_freq
    assert tx_info.subcarrier_spacing_hz == test_params["subcarrier_spacing_hz"]
    assert tx_info.fft_size == test_params["fft_size"]
    assert tx_info.radiated_power_w == test_params["radiated_power_w"]

    assert len(tx_info.loc_antenna) == 4, "Expected 2x2=4 antenna elements"
    assert len(tx_info.ij_antenna) == 4, "Expected 2x2=4 antenna indices"
    exp_ij_antenna = IntPairVec([(0, 0), (0, 1), (1, 0), (1, 1)])
    assert len(tx_info.ij_antenna) == len(exp_ij_antenna)
    for a, e in zip(tx_info.ij_antenna, exp_ij_antenna):
        assert a == e

    xform = tx_info.t_tx.m
    translation_vector = xform[:3, 3]

    # Verify translation component
    height_from_cylinder_center = (
        test_params["height_from_cylinder_base_m"]
        / 2.0
        / test_params["meters_per_unit"]
    )
    expected_z = tx_translation.z + height_from_cylinder_center
    assert pytest.approx(translation_vector) == np.array(
        (tx_translation.x, tx_translation.y, expected_z), dtype=np.float32
    )

    # Verify antenna positions relative to each other
    antenna_positions = [(ant.x, ant.y, ant.z) for ant in tx_info.loc_antenna]

    def distance(p1: Float3, p2: Float3) -> float:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

    horizontal_spacing = distance(
        antenna_positions[0], antenna_positions[2]  # (0,0)  # (1,0)
    )
    exp_horz_spacing = 0.5 * (0.01 / test_params["meters_per_unit"])
    assert horizontal_spacing == pytest.approx(
        exp_horz_spacing, 1e-4
    ), f"Horizontal spacing should be {exp_horz_spacing}m"

    exp_vert_spacing = 0.5 * (0.01 / test_params["meters_per_unit"])
    vertical_spacing = distance(
        antenna_positions[0], antenna_positions[1]  # (0,0)  # (0,1)
    )
    assert vertical_spacing == pytest.approx(
        exp_vert_spacing, 1e-4
    ), f"Vertical spacing should be {exp_vert_spacing}m"

    assert tx_info.dual_polarized_antenna
    assert len(tx_info.antenna_rotation_angles) == 2

    first_angle = tx_info.antenna_rotation_angles[0]
    second_angle = tx_info.antenna_rotation_angles[1]

    assert pytest.approx(first_angle.x) == tx_panel.antenna_roll_angle_first_polz
    assert pytest.approx(first_angle.y) == math.radians(test_params["mech_tilt_deg"])
    assert pytest.approx(first_angle.z) == math.radians(test_params["mech_azimuth_deg"])

    assert pytest.approx(second_angle.x) == tx_panel.antenna_roll_angle_second_polz
    assert pytest.approx(second_angle.y) == math.radians(test_params["mech_tilt_deg"])
    assert pytest.approx(second_angle.z) == math.radians(
        test_params["mech_azimuth_deg"]
    )


DictType = Dict[str, Dict[str, tuple[Any, Sdf.ValueTypeName]]]  # type: ignore[explicit-any]
PrimType = Dict[str, tuple[Any, Sdf.ValueTypeName]]  # type: ignore[explicit-any]

BASE_SCENARIO_CONFIG: PrimType = {
    "sim:enable_wideband": (True, Sdf.ValueTypeNames.Bool),  # to allow any fft_size
}


def test_build_ru_info_panel_larger_than_64_elements() -> None:
    """A 16x8 dual-polarized RU panel keeps all 128 element positions."""
    n_horz, n_vert = 16, 8
    n_elements = n_horz * n_vert
    tx_panel = AntennaPanel(
        panel_name="panel",
        antenna_names=StringVec(["ant"] * (2 * n_elements)),
        antenna_pattern_indices=I32Vec([0] * (2 * n_elements)),
        frequencies=FloatVec(),
        thetas=FloatVec(),
        phis=FloatVec(),
        reference_freq=3.5e9,
        dual_polarized=True,
        num_loc_antenna_horz=n_horz,
        num_loc_antenna_vert=n_vert,
        antenna_spacing_horz=4.28,
        antenna_spacing_vert=4.28,
        antenna_roll_angle_first_polz=0.0,
        antenna_roll_angle_second_polz=math.pi / 2,
    )

    tx_info, error_code = build_ru_info(
        tx_translation=Float3(0.0, 0.0, 0.0),
        tx_panel=tx_panel,
        tx_id=1,
        panel_id=1,
        height_from_cylinder_base_m=2.0,
        mech_azimuth_deg=0.0,
        mech_tilt_deg=0.0,
        subcarrier_spacing_hz=30e3,
        fft_size=4096,
        radiated_power_w=1.0,
        meters_per_unit=0.01,
    )

    assert error_code == 0
    assert tx_info is not None
    assert len(tx_info.loc_antenna) == n_elements
    assert len(tx_info.ij_antenna) == n_elements
    assert tx_info.ij_antenna[n_elements - 1] == (n_horz - 1, n_vert - 1)


@dataclass
class RUTestCase:
    """RU test case data class."""

    name: str
    du_configs: DictType
    ru_configs: DictType
    expected_error: int
    expected_tx_count: int
    scenario_config: PrimType = field(default_factory=lambda: BASE_SCENARIO_CONFIG)


def create_ru_test_stage(
    du_configs: DictType, ru_configs: DictType, scenario_config: PrimType
) -> Usd.Stage:
    """Create a temporary USD stage with RUs and DUs defined by config dictionaries."""
    stage = Usd.Stage.CreateInMemory()
    dus_path = Sdf.Path("/DUs")
    UsdGeom.Scope.Define(stage, dus_path)

    for du_name, attributes in du_configs.items():
        du_path = dus_path.AppendChild(du_name)
        du_prim = UsdGeom.Scope.Define(stage, du_path)

        for attr_name, (value, type_name) in attributes.items():
            du_prim.GetPrim().CreateAttribute(attr_name, type_name).Set(value)

    rus_path = Sdf.Path("/RUs")
    UsdGeom.Scope.Define(stage, rus_path)

    for ru_name, attributes in ru_configs.items():
        ru_path = rus_path.AppendChild(ru_name)
        ru_prim = UsdGeom.Xform.Define(stage, ru_path)

        for attr_name, (value, type_name) in attributes.items():
            ru_prim.GetPrim().CreateAttribute(attr_name, type_name).Set(value)

    scenario_prim = UsdGeom.Xform.Define(stage, "/Scenario").GetPrim()
    for attr_name, (value, type_name) in scenario_config.items():
        scenario_prim.CreateAttribute(attr_name, type_name).Set(value)

    return stage


BASE_DU_CONFIG = {
    "du_0001": {
        "aerial:du:subcarrier_spacing": (30.0, Sdf.ValueTypeNames.Double),
        "aerial:du:fft_size": (1024, Sdf.ValueTypeNames.Int),
        "aerial:du:id": (1, Sdf.ValueTypeNames.Int),
        "aerial:du:num_antennas": (4, Sdf.ValueTypeNames.Int),
        "aerial:du:reference_freq": (3600.0, Sdf.ValueTypeNames.Double),
        "aerial:du:max_channel_bandwidth": (100.0, Sdf.ValueTypeNames.Double),
        "xformOp:translate": ((10.0, 20.0, 30.0), Sdf.ValueTypeNames.Double3),
    }
}

BASE_RU_ATTRS = {
    "aerial:gnb:du_id": (1, Sdf.ValueTypeNames.Int),
    "aerial:gnb:du_manual_assign": (True, Sdf.ValueTypeNames.Bool),
    "aerial:gnb:radiated_power": (46.0, Sdf.ValueTypeNames.Double),
    "aerial:gnb:panel_type": ("panel_0", Sdf.ValueTypeNames.String),
}

BASE_RU_CONFIGS = {
    "ru_1": {
        **BASE_RU_ATTRS,
        "aerial:gnb:cell_id": (1, Sdf.ValueTypeNames.Int),
        "aerial:gnb:height": (30.0, Sdf.ValueTypeNames.Double),
        "aerial:gnb:mech_azimuth": (0.0, Sdf.ValueTypeNames.Double),
        "aerial:gnb:mech_tilt": (-10.0, Sdf.ValueTypeNames.Double),
        "xformOp:translate": ((100.0, 200.0, 30.0), Sdf.ValueTypeNames.Double3),
    },
    "ru_2": {
        **BASE_RU_ATTRS,
        "aerial:gnb:cell_id": (2, Sdf.ValueTypeNames.Int),
        "aerial:gnb:height": (25.0, Sdf.ValueTypeNames.Double),
        "aerial:gnb:mech_azimuth": (120.0, Sdf.ValueTypeNames.Double),
        "aerial:gnb:mech_tilt": (-8.0, Sdf.ValueTypeNames.Double),
        "xformOp:translate": ((300.0, 400.0, 25.0), Sdf.ValueTypeNames.Double3),
    },
}

# Test cases
TEST_CASES = [
    RUTestCase(
        name="nominal_case",
        du_configs=BASE_DU_CONFIG,
        ru_configs=BASE_RU_CONFIGS,
        expected_error=0,
        expected_tx_count=2,
    ),
    RUTestCase(
        name="missing_translate",
        du_configs=BASE_DU_CONFIG,
        ru_configs={
            "ru_1": {
                k: v
                for k, v in BASE_RU_CONFIGS["ru_1"].items()
                if k != "xformOp:translate"
            }
        },
        expected_error=-12,
        expected_tx_count=0,
    ),
    RUTestCase(
        name="missing_du_id",
        du_configs=BASE_DU_CONFIG,
        ru_configs={
            "ru_1": {
                k: v
                for k, v in BASE_RU_CONFIGS["ru_1"].items()
                if k != "aerial:gnb:du_id"
            }
        },
        expected_error=-2,
        expected_tx_count=0,
    ),
    RUTestCase(
        name="invalid_fft_size",
        du_configs={
            "du_0001": {
                "aerial:du:subcarrier_spacing": (30.0, Sdf.ValueTypeNames.Double),
                "aerial:du:fft_size": (5000, Sdf.ValueTypeNames.Int),  # too large
            }
        },
        ru_configs={"ru_1": BASE_RU_CONFIGS["ru_1"]},
        expected_error=-4,
        expected_tx_count=0,
    ),
    RUTestCase(
        name="missing_radiated_power",
        du_configs=BASE_DU_CONFIG,
        ru_configs={
            "ru_1": {
                k: v
                for k, v in BASE_RU_CONFIGS["ru_1"].items()
                if k != "aerial:gnb:radiated_power"
            }
        },
        expected_error=-5,
        expected_tx_count=0,
    ),
    RUTestCase(
        name="invalid_panel_type",
        du_configs=BASE_DU_CONFIG,
        ru_configs={
            "ru_1": {
                **BASE_RU_CONFIGS["ru_1"],
                "aerial:gnb:panel_type": (
                    "nonexistent_panel",
                    Sdf.ValueTypeNames.String,
                ),
            }
        },
        expected_error=-10,
        expected_tx_count=0,
    ),
    RUTestCase(
        name="wideband_false",
        du_configs=BASE_DU_CONFIG,
        ru_configs=BASE_RU_CONFIGS,
        expected_error=0,
        expected_tx_count=2,
        scenario_config={
            **BASE_SCENARIO_CONFIG,
            "sim:enable_wideband": (False, Sdf.ValueTypeNames.Bool),
        },
    ),
]


@pytest.mark.parametrize("test_case", TEST_CASES, ids=[tc.name for tc in TEST_CASES])
def test_load_deployed_rus(test_case: RUTestCase) -> None:
    """Parameterized test for load_deployed_rus function."""
    panels = [AntennaPanel()]

    panels[0].panel_name = "panel_0"
    panels[0].reference_freq = 3.5e9

    stage = create_ru_test_stage(
        test_case.du_configs, test_case.ru_configs, test_case.scenario_config
    )
    ru_du_map, tx_info_list, err = load_deployed_rus(stage, panels)

    assert err == test_case.expected_error
    assert len(tx_info_list) == test_case.expected_tx_count

    if test_case.name == "nominal_case":
        for i, (_, ru_config) in enumerate(test_case.ru_configs.items()):

            assert 1 in ru_du_map
            assert 2 in ru_du_map
            assert ru_du_map[1].du_id == 1
            assert ru_du_map[2].du_id == 1
            assert ru_du_map[1].du_manual_assign
            assert ru_du_map[2].du_manual_assign

            tx = tx_info_list[i]
            assert tx.tx_id == ru_config["aerial:gnb:cell_id"][0]
            assert len(tx.panel_id) == 1
            assert tx.panel_id[0] == 0
            assert tx.height == ru_config["aerial:gnb:height"][0]
            assert tx.mech_azimuth_deg == ru_config["aerial:gnb:mech_azimuth"][0]
            assert tx.mech_tilt_deg == ru_config["aerial:gnb:mech_tilt"][0]
            scs_hz = (
                test_case.du_configs["du_0001"]["aerial:du:subcarrier_spacing"][0]
                * 1000.0
            )
            assert tx.subcarrier_spacing_hz == scs_hz
            assert (
                tx.fft_size == test_case.du_configs["du_0001"]["aerial:du:fft_size"][0]
            )
            assert pytest.approx(tx.radiated_power_w) == math.pow(
                10.0, 0.1 * (ru_config["aerial:gnb:radiated_power"][0] - 30)
            )


def test_postprocess_update_ru_attr() -> None:
    """Test postprocess_update_ru_attr function."""
    stage = Usd.Stage.CreateInMemory()
    stage_unit = UsdGeom.GetStageMetersPerUnit(stage)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    default_asset_meters_per_unit = 0.01
    scale_factor = (
        default_asset_meters_per_unit / stage_unit
    )  # get_scale_factor() in UI with 0.01 as default

    # init values
    prim = stage.DefinePrim("/RUs/ru_0003", "Mesh")
    init_height = 10.0
    init_translate = Gf.Vec3d(100.0, 200.0, 30.0)
    init_rotate = Gf.Vec3d(0.0, 0.0, 0.0)
    init_scale = Gf.Vec3d(1.0, 1.0, 1.0)
    init_mech_azimuth = 0.0
    init_mech_tilt = 0.0

    prim.GetPrim().CreateAttribute("aerial:gnb:height", Sdf.ValueTypeNames.Double).Set(
        init_height
    )
    prim.GetPrim().CreateAttribute(
        "aerial:gnb:mech_azimuth", Sdf.ValueTypeNames.Double
    ).Set(init_mech_azimuth)
    prim.GetPrim().CreateAttribute(
        "aerial:gnb:mech_tilt", Sdf.ValueTypeNames.Double
    ).Set(init_mech_tilt)
    prim.GetPrim().CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(
        init_translate
    )
    prim.GetPrim().CreateAttribute("xformOp:rotateXYZ", Sdf.ValueTypeNames.Double3).Set(
        init_rotate
    )
    prim.GetPrim().CreateAttribute("xformOp:scale", Sdf.ValueTypeNames.Double3).Set(
        init_scale
    )

    # new values
    new_height_meters = 20.0
    new_azimuth = 40.0
    new_tilt = 40.0

    height_scale_factor = new_height_meters / init_height * scale_factor
    scale_vec = Gf.Vec3d(init_scale[0], init_scale[1], height_scale_factor)
    current_height = init_scale[2] * init_height / scale_factor
    offset_height = (new_height_meters - current_height) / 2 / stage_unit
    translate_vec = Gf.Vec3d(
        init_translate[0], init_translate[1], init_translate[2] + offset_height
    )

    prim.GetPrim().CreateAttribute("aerial:gnb:height", Sdf.ValueTypeNames.Double).Set(
        new_height_meters
    )
    prim.GetPrim().CreateAttribute(
        "aerial:gnb:mech_azimuth", Sdf.ValueTypeNames.Double
    ).Set(new_azimuth)
    prim.GetPrim().CreateAttribute(
        "aerial:gnb:mech_tilt", Sdf.ValueTypeNames.Double
    ).Set(new_tilt)

    ret = postprocess_update_ru_attr(
        prim,
        ["aerial:gnb:height", "aerial:gnb:mech_azimuth", "aerial:gnb:mech_tilt"],
        init_height,
    )
    assert ret == 0
    assert prim.GetAttribute("xformOp:translate").Get() == translate_vec
    assert prim.GetAttribute("xformOp:rotateXYZ").Get() == Gf.Vec3d(
        0.0, new_tilt, new_azimuth
    )
    assert prim.GetAttribute("xformOp:scale").Get() == scale_vec

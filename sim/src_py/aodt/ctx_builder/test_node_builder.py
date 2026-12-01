# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test node builder functionality."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List
from unittest.mock import patch, MagicMock
import pytest
from pxr import Sdf, Usd, UsdGeom

from aodt.emsolver import AntennaPanel  # type: ignore[attr-defined]
from aodt.fetcher.node_prim import RUPrim, RuScsSize, UEPrim
from aodt.fetcher.utils import Float3
from aodt.ctx_builder.node_builder import (
    dbm_to_watts,
    build_ru_infos,
    build_ue_infos,
)
from aodt.stage.add_du_ru_ue import ConfigPositions, _set_prim_translate
from aodt.stage.ru_reader import build_ru_info
from aodt.stage.world_reader import CartesianPoint
from aodt.utils import Float3 as EmFloat3  # type: ignore[attr-defined]
from aodt.utils.return_wrapper import Success, Failure


# ============================================================================
# dbm_to_watts Tests
# ============================================================================


@dataclass
class DbmToWattsTestCase:
    """Test case for dbm_to_watts function."""

    name: str
    power_dbm: float
    expected_watts: float


TEST_CASES_DBM_TO_WATTS = [
    DbmToWattsTestCase(
        name="30dbm_is_1watt",
        power_dbm=30.0,
        expected_watts=1.0,
    ),
    DbmToWattsTestCase(
        name="0dbm_is_1milliwatt",
        power_dbm=0.0,
        expected_watts=0.001,
    ),
    DbmToWattsTestCase(
        name="43dbm_typical_gnb",
        power_dbm=43.0,
        expected_watts=19.952623149688797,  # 10^((43-30)/10) = 10^1.3
    ),
    DbmToWattsTestCase(
        name="26dbm_typical_ue",
        power_dbm=26.0,
        expected_watts=0.398107170553497,  # 10^((26-30)/10) = 10^-0.4
    ),
    DbmToWattsTestCase(
        name="negative_10dbm",
        power_dbm=-10.0,
        expected_watts=0.0001,  # 10^((-10-30)/10) = 10^-4
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_DBM_TO_WATTS,
    ids=[tc.name for tc in TEST_CASES_DBM_TO_WATTS],
)
def test_dbm_to_watts(test_case: DbmToWattsTestCase) -> None:
    """Test dbm_to_watts conversion."""
    result = dbm_to_watts(test_case.power_dbm)
    assert result == pytest.approx(test_case.expected_watts, rel=1e-6)


# ============================================================================
# build_ru_infos Tests
# ============================================================================


def _create_ru_prim(
    ru_id: int = 1,
    panel_type: int = 0,
    radiated_power: float = 43.0,
    carrier_freq: float = 3600.0,
    fft_size: int = 4096,
    subcarrier_spacing: RuScsSize = 30,
    positions: List[Float3] | None = None,
) -> RUPrim:
    """Create a RUPrim with the given parameters."""
    ru = RUPrim(
        id=ru_id,
        aerial_gnb_panel_type=panel_type,
        aerial_gnb_radiated_power=radiated_power,
        aerial_gnb_carrier_freq=carrier_freq,
        aerial_gnb_fft_size=fft_size,
        aerial_gnb_subcarrier_spacing=subcarrier_spacing,
    )
    if positions:
        ru.positions_cartesian = positions
    return ru


@dataclass
class BuildRuInfosTestCase:
    """Test case for build_ru_infos function."""

    name: str
    ru_prims: Dict[int, RUPrim]
    panel_id_to_idx: Dict[int, int]
    expected_success: bool
    expected_tx_count: int


TEST_CASES_BUILD_RU_INFOS = [
    BuildRuInfosTestCase(
        name="single_ru",
        ru_prims={
            1: _create_ru_prim(
                ru_id=1,
                panel_type=0,
                positions=[Float3(x=10.0, y=20.0, z=30.0)],
            ),
        },
        panel_id_to_idx={0: 0},
        expected_success=True,
        expected_tx_count=1,
    ),
    BuildRuInfosTestCase(
        name="multiple_rus",
        ru_prims={
            1: _create_ru_prim(
                ru_id=1,
                panel_type=0,
                positions=[Float3(x=10.0, y=20.0, z=30.0)],
            ),
            2: _create_ru_prim(
                ru_id=2,
                panel_type=1,
                positions=[Float3(x=40.0, y=50.0, z=60.0)],
            ),
        },
        panel_id_to_idx={0: 0, 1: 1},
        expected_success=True,
        expected_tx_count=2,
    ),
    BuildRuInfosTestCase(
        name="missing_panel_id",
        ru_prims={
            1: _create_ru_prim(
                ru_id=1,
                panel_type=999,  # Panel doesn't exist
                positions=[Float3(x=10.0, y=20.0, z=30.0)],
            ),
        },
        panel_id_to_idx={0: 0},
        expected_success=False,
        expected_tx_count=0,
    ),
    BuildRuInfosTestCase(
        name="no_position",
        ru_prims={
            1: _create_ru_prim(ru_id=1, panel_type=0),  # No position
        },
        panel_id_to_idx={0: 0},
        expected_success=False,
        expected_tx_count=0,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_BUILD_RU_INFOS,
    ids=[tc.name for tc in TEST_CASES_BUILD_RU_INFOS],
)
def test_build_ru_infos(test_case: BuildRuInfosTestCase) -> None:
    """Test build_ru_infos function."""
    # Create mock AntennaInfo with panels
    mock_antenna_info = MagicMock()
    mock_panels = [
        MagicMock()
        for _ in range(
            max(test_case.panel_id_to_idx.values()) + 1
            if test_case.panel_id_to_idx
            else 1
        )
    ]
    mock_antenna_info.panels = mock_panels

    # Mock build_ru_info to return a simple TXInfo
    with patch("aodt.ctx_builder.node_builder.build_ru_info") as mock_build_ru_info:
        mock_tx_info = MagicMock()
        mock_build_ru_info.return_value = (mock_tx_info, 0)

        result = build_ru_infos(
            test_case.ru_prims,
            mock_antenna_info,
            test_case.panel_id_to_idx,
            meters_per_unit=1.0,
        )

        if test_case.expected_success:
            assert isinstance(result, Success)
            tx_infos = result.value
            assert isinstance(tx_infos, list)
            assert len(tx_infos) == test_case.expected_tx_count
        else:
            assert isinstance(result, Failure)


def test_build_ru_infos_passes_fft_scs_from_ru() -> None:
    """FFT size and SCS are taken from RUPrim, with kHz converted to Hz."""
    ru_prims = {
        1: _create_ru_prim(
            ru_id=1,
            fft_size=256,
            subcarrier_spacing=60,
            positions=[Float3(x=10.0, y=20.0, z=30.0)],
        ),
    }
    mock_antenna_info = MagicMock()
    mock_antenna_info.panels = [MagicMock()]

    with patch("aodt.ctx_builder.node_builder.build_ru_info") as mock_build_ru_info:
        mock_tx_info = MagicMock()
        mock_build_ru_info.return_value = (mock_tx_info, 0)

        result = build_ru_infos(
            ru_prims,
            mock_antenna_info,
            {0: 0},
            meters_per_unit=1.0,
        )

    assert isinstance(result, Success)
    assert result.value == [mock_tx_info]
    mock_build_ru_info.assert_called_once()
    kwargs = mock_build_ru_info.call_args.kwargs
    assert kwargs["fft_size"] == 256
    assert kwargs["subcarrier_spacing_hz"] == pytest.approx(60000.0)


# ============================================================================
# build_ue_infos Tests
# ============================================================================


def test_build_ue_infos_not_implemented() -> None:
    """Test that build_ue_infos raises NotImplementedError."""
    ue_prims: Dict[int, UEPrim] = {1: UEPrim(id=1)}
    mock_antenna_info = MagicMock()
    panel_id_to_idx: Dict[int, int] = {0: 0}

    with pytest.raises(NotImplementedError, match="mobility model"):
        build_ue_infos(ue_prims, mock_antenna_info, panel_id_to_idx, 1.0)


# ============================================================================
# The configured RU height is the antenna panel centroid's, on both paths
# ============================================================================


def _one_element_panel() -> AntennaPanel:
    """Return a 1 x 1 single-polarized panel, enough for build_ru_info."""
    panel = AntennaPanel()
    panel.num_loc_antenna_horz = 1
    panel.num_loc_antenna_vert = 1
    return panel


@pytest.mark.parametrize(
    ("meters_per_unit", "height_m", "surface_z"),
    [(0.01, 2.5, 1234.5), (1.0, 30.0, 12.0), (0.01, 0.5, 0.0)],
    ids=["cm_map_2_5m", "m_map_30m", "cm_map_0_5m_ground"],
)
def test_ru_panel_centroid_at_the_configured_height_on_both_paths(
    meters_per_unit: float, height_m: float, surface_z: float
) -> None:
    """One RU built from a stage prim and from a configuration point agree.

    The stage path writes the prim translation the way the stage writer does
    (the cylinder centre, half the height above the mounting point) and
    builds the TXInfo from it as load_deployed_rus does; the configuration
    path builds it from the mounting point itself. Both put the antenna panel
    centroid at the mounting point plus the configured height.
    """
    x, y = 100.0, -250.0
    panel = _one_element_panel()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    prim = UsdGeom.Xform.Define(stage, "/RUs/ru_0001").GetPrim()
    prim.CreateAttribute("aerial:gnb:height", Sdf.ValueTypeNames.Double).Set(height_m)
    assert (
        _set_prim_translate(
            prim, ConfigPositions(id=1, position=CartesianPoint(x=x, y=y, z=surface_z))
        )
        == 0
    )
    translate = prim.GetAttribute("xformOp:translate").Get()
    stage_tx, ret = build_ru_info(
        tx_translation=EmFloat3(translate[0], translate[1], translate[2]),
        tx_panel=panel,
        tx_id=1,
        panel_id=0,
        height_from_cylinder_base_m=height_m,
        mech_azimuth_deg=0.0,
        mech_tilt_deg=0.0,
        subcarrier_spacing_hz=30000.0,
        fft_size=4096,
        radiated_power_w=1.0,
        meters_per_unit=meters_per_unit,
    )
    assert ret == 0 and stage_tx is not None

    ru = _create_ru_prim(positions=[Float3(x=x, y=y, z=surface_z)])
    ru.aerial_gnb_height = height_m
    result = build_ru_infos(
        {1: ru}, SimpleNamespace(panels=[panel]), {0: 0}, meters_per_unit
    )
    assert isinstance(result, Success)
    config_tx = result.value[0]

    expected_z = surface_z + height_m / meters_per_unit
    for tx in (stage_tx, config_tx):
        assert (tx.tx_center.x, tx.tx_center.y) == pytest.approx((x, y))
        assert tx.tx_center.z == pytest.approx(expected_z, rel=1e-6)
    assert (config_tx.tx_center.x, config_tx.tx_center.y, config_tx.tx_center.z) == (
        stage_tx.tx_center.x,
        stage_tx.tx_center.y,
        stage_tx.tx_center.z,
    )

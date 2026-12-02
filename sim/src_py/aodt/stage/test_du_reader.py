# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test stage read functionality."""

from typing import Callable, Optional, Any, List
import pytest
from pxr import Usd, Sdf, UsdGeom
from aodt.utils import Float3, U16Vec  # type: ignore[attr-defined]
from aodt.database import DUInfo  # type: ignore[attr-defined]
from aodt.stage.du_reader import (
    read_scs_from_stage,
    read_stage_du_info,
    fill_du_info_map,
)


def create_du_stage(
    du_configs: list[tuple[str, float]],
) -> Usd.Stage:
    """Create a temporary USD stage with DUs having specified subcarrier spacings."""
    stage = Usd.Stage.CreateInMemory()

    dus_path = Sdf.Path("/DUs")
    UsdGeom.Scope.Define(stage, dus_path)

    for du_name, scs in du_configs:
        du_path = dus_path.AppendChild(du_name)
        du_prim = UsdGeom.Scope.Define(stage, du_path)

        if not du_prim.GetPrim().HasAttribute("aerial:du:subcarrier_spacing"):
            du_prim.GetPrim().CreateAttribute(
                "aerial:du:subcarrier_spacing", Sdf.ValueTypeNames.Double
            ).Set(scs)

    return stage


def test_multiple_dus_same_spacing() -> None:
    """Test with multiple DUs having the same subcarrier spacing."""
    stage = create_du_stage([("DU1", 15.0), ("DU2", 15.0)])
    assert read_scs_from_stage(stage) == 15.0


def test_multiple_dus_different_spacing(caplog: pytest.LogCaptureFixture) -> None:
    """Test with multiple DUs having different subcarrier spacing."""
    stage = create_du_stage([("DU1", 15.0), ("DU2", 20.0)])
    result = read_scs_from_stage(stage)
    assert result == 20.0  # Should return max value

    warnings = [record for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) == 2
    assert "different subcarrier spacing" in warnings[0].message
    assert "using max 20.0khz" in warnings[1].message


def create_stage_zero_spacing() -> Usd.Stage:
    """Create stage with DU having zero spacing."""
    return create_du_stage([("DU1", 0.0)])


def create_stage_no_dus() -> Usd.Stage:
    """Create stage without /DUs prim."""
    return Usd.Stage.CreateInMemory()


def create_stage_empty_dus() -> Usd.Stage:
    """Create stage with empty /DUs prim."""
    stage = create_stage_no_dus()
    UsdGeom.Scope.Define(stage, Sdf.Path("/DUs"))
    return stage


def create_stage_no_attribute() -> Usd.Stage:
    """Create stage with DU missing the subcarrier spacing attribute."""
    stage = create_stage_empty_dus()
    UsdGeom.Scope.Define(stage, Sdf.Path("/DUs").AppendChild("DU1"))
    return stage


@pytest.mark.parametrize(
    "test_case",
    [
        pytest.param(create_stage_zero_spacing, id="zero_spacing"),
        pytest.param(create_stage_no_dus, id="no_dus_prim"),
        pytest.param(create_stage_empty_dus, id="empty_dus_prim"),
        pytest.param(create_stage_no_attribute, id="missing_attribute"),
    ],
)
def test_read_scs_from_stage(  # type: ignore
    test_case: Callable[[], Usd.Stage], caplog: pytest.LogCaptureFixture
) -> None:
    """Test cases that should return the default value of 30.0 with a warning."""
    stage = test_case()
    result = read_scs_from_stage(stage)
    assert result == 30.0  # Should return default value

    warnings = [record for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "defaulting to 30khz" in warnings[0].message


def create_prim_with_attributes(
    stage: Usd.Stage, prim_path: Sdf.Path, exclude_attr: Optional[str] = None
) -> Usd.Prim:
    """Create prim with attributes, and optionally exclude some attributes."""
    du_prim = UsdGeom.Scope.Define(stage, prim_path)

    # Adding attributes to the prim (skip the excluded attribute for testing error cases)
    if exclude_attr != "id":
        du_prim.GetPrim().CreateAttribute("aerial:du:id", Sdf.ValueTypeNames.Int).Set(1)
    if exclude_attr != "subcarrier_spacing":
        du_prim.GetPrim().CreateAttribute(
            "aerial:du:subcarrier_spacing", Sdf.ValueTypeNames.Float
        ).Set(15.0)
    if exclude_attr != "fft_size":
        du_prim.GetPrim().CreateAttribute(
            "aerial:du:fft_size", Sdf.ValueTypeNames.Int
        ).Set(1024)
    if exclude_attr != "num_antennas":
        du_prim.GetPrim().CreateAttribute(
            "aerial:du:num_antennas", Sdf.ValueTypeNames.Int
        ).Set(4)
    if exclude_attr != "reference_freq":
        du_prim.GetPrim().CreateAttribute(
            "aerial:du:reference_freq", Sdf.ValueTypeNames.Float
        ).Set(3600.0)
    if exclude_attr != "max_channel_bandwidth":
        du_prim.GetPrim().CreateAttribute(
            "aerial:du:max_channel_bandwidth", Sdf.ValueTypeNames.Float
        ).Set(20.0)
    if exclude_attr != "center":
        du_prim.GetPrim().CreateAttribute(
            "xformOp:translate", Sdf.ValueTypeNames.Double3
        ).Set((10.0, 20.0, 30.0))

    return du_prim


@pytest.mark.parametrize(
    "attribute_name, expected_value, actual_value_fn, exclude_attr",
    [
        ("id", 1, lambda du_info: du_info.id, None),
        (
            "subcarrier_spacing",
            15000.0,
            lambda du_info: du_info.subcarrier_spacing_hz,
            None,
        ),  # Converted to Hz
        ("fft_size", 1024, lambda du_info: du_info.fft_size, None),
        ("num_antennas", 4, lambda du_info: du_info.num_antennas, None),
        ("reference_freq", 3600.0, lambda du_info: du_info.reference_freq, None),
        (
            "max_channel_bandwidth",
            20.0,
            lambda du_info: du_info.max_channel_bandwidth,
            None,
        ),
        ("center", Float3(10.0, 20.0, 30.0), lambda du_info: du_info.center, None),
        # Error cases with excluded attributes
        ("id", None, lambda du_info: du_info.id, "id"),
        (
            "subcarrier_spacing",
            None,
            lambda du_info: du_info.subcarrier_spacing_hz,
            "subcarrier_spacing",
        ),
        ("fft_size", None, lambda du_info: du_info.fft_size, "fft_size"),
        ("num_antennas", None, lambda du_info: du_info.num_antennas, "num_antennas"),
        (
            "reference_freq",
            None,
            lambda du_info: du_info.reference_freq,
            "reference_freq",
        ),
        (
            "max_channel_bandwidth",
            None,
            lambda du_info: du_info.max_channel_bandwidth,
            "max_channel_bandwidth",
        ),
        ("center", None, lambda du_info: du_info.center, "center"),
    ],
)
def test_read_stage_du_info(  # type: ignore
    attribute_name: str,
    expected_value: Optional[Any],
    actual_value_fn: Callable[[DUInfo], Any],
    exclude_attr: Optional[str],
) -> None:
    """Test reading du info from stage including error conditions."""
    stage = Usd.Stage.CreateInMemory()
    create_prim_with_attributes(stage, Sdf.Path("/DU"), exclude_attr)

    du_info, err = read_stage_du_info(stage, Sdf.Path("/DU"))

    if exclude_attr:
        assert err != 0, f"Expected an error when {exclude_attr} attribute is missing"
    else:
        assert (
            err == 0
        ), f"Error getting DU info from stage for attribute: {attribute_name}"
        actual_value = actual_value_fn(du_info)
        assert (
            actual_value == expected_value
        ), f"Mismatch for {attribute_name}: {actual_value} != {expected_value}"


def test_fill_stage_du_info_map() -> None:
    """Test filling stage du info map."""
    stage = Usd.Stage.CreateInMemory()
    dus_path = Sdf.Path("/DUs")
    UsdGeom.Scope.Define(stage, dus_path)

    du1 = dus_path.AppendChild("DU1")
    du1_prim = create_prim_with_attributes(stage, du1, "id")
    du1_prim.GetPrim().CreateAttribute("aerial:du:id", Sdf.ValueTypeNames.Int).Set(1)

    du2 = dus_path.AppendChild("DU2")
    du2_prim = create_prim_with_attributes(stage, du2, "id")
    du2_prim.GetPrim().CreateAttribute("aerial:du:id", Sdf.ValueTypeNames.Int).Set(2)
    du_ids: List[int] = [1, 2, 1, 1, 2]  # 5 RUs mapping to 2 DUs
    du_info_map, error_code = fill_du_info_map(stage, du_ids)

    assert error_code == 0
    assert du_info_map is not None
    assert len(du_info_map) == 2
    assert 1 in du_info_map
    assert 2 in du_info_map
    assert du_info_map[1].id == 1
    assert du_info_map[2].id == 2
    assert du_info_map[1].ru_info_indices == U16Vec([0, 2, 3])
    assert du_info_map[2].ru_info_indices == U16Vec([1, 4])

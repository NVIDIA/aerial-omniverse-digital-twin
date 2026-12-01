# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test antenna panel/pattern conversion functions."""

from typing import List
import pytest
import aodt.connector.omni_messages as om
from aodt.emsolver import AntennaPattern as EMPattern  # type: ignore[attr-defined]
from aodt.emsolver import AntennaPanel as EMPanel  # type: ignore[attr-defined]
from aodt.utils import (  # type: ignore[attr-defined]
    DeviceComplex2DVec,
    DeviceComplexVec,
    DeviceComplex,
    StringVec,
    FloatVec,
    I32Vec,
    device_cf_vec_to_numpy,
)
from aodt.sim.antenna_converter import (
    to_asim_pattern,
    to_emsolver_panel,
    to_emsolver_pattern,
    to_emsolver_antenna_info,
)


def verify_emsolver_pattern(
    result: EMPattern, input_pattern: om.AntennaPattern
) -> None:
    """Verify emsolver pattern conversion."""
    assert input_pattern.pattern_type == result.pattern_type

    if input_pattern.ampls_theta_complex and input_pattern.ampls_theta_complex[0]:
        assert len(result.ampls_theta) == 1
        assert len(result.ampls_theta[0]) == len(input_pattern.ampls_theta_complex[0])
        for i, (real, imag) in enumerate(input_pattern.ampls_theta_complex[0]):
            assert result.ampls_theta[0][i] == DeviceComplex(real, imag)
    else:
        assert (
            len(result.ampls_theta) == 1 and result.ampls_theta[0] == DeviceComplexVec()
        )

    if input_pattern.ampls_phi_complex and input_pattern.ampls_phi_complex[0]:
        assert len(result.ampls_phi) == 1
        assert len(result.ampls_phi[0]) == len(input_pattern.ampls_phi_complex[0])
        for i, (real, imag) in enumerate(input_pattern.ampls_phi_complex[0]):
            assert result.ampls_phi[0][i] == DeviceComplex(real, imag)
    else:
        assert len(result.ampls_phi) == 1 and result.ampls_phi[0] == DeviceComplexVec()


def verify_emsolver_panel(result: EMPanel, input_panel: om.AntennaPanel) -> None:
    """Verify emsolver panel conversion."""
    assert result.panel_name == input_panel.name
    assert len(result.antenna_names) == len(input_panel.antenna_names)
    assert result.antenna_names == StringVec(input_panel.antenna_names)
    assert len(result.antenna_pattern_indices) == len(
        input_panel.antenna_pattern_indices
    )
    assert result.antenna_pattern_indices == I32Vec(input_panel.antenna_pattern_indices)
    assert len(result.frequencies) == len(input_panel.frequencies)
    assert result.frequencies[0] == input_panel.frequencies[0] * 1.0e6
    assert len(result.thetas) == len(input_panel.thetas)
    assert result.thetas == FloatVec(input_panel.thetas)
    assert len(result.phis) == len(input_panel.phis)
    assert result.phis == FloatVec(input_panel.phis)
    assert result.reference_freq == input_panel.reference_freq_mhz * 1.0e6
    assert result.dual_polarized == input_panel.dual_polarized
    assert result.num_loc_antenna_horz == input_panel.num_loc_antenna_horz
    assert result.num_loc_antenna_vert == input_panel.num_loc_antenna_vert
    assert result.antenna_spacing_horz == input_panel.antenna_spacing_horz_mm / 10.0
    assert result.antenna_spacing_vert == input_panel.antenna_spacing_vert_mm / 10.0
    assert (
        result.antenna_roll_angle_first_polz
        == input_panel.antenna_roll_angle_first_polz_rad
    )
    assert (
        result.antenna_roll_angle_second_polz
        == input_panel.antenna_roll_angle_second_polz_rad
    )


@pytest.mark.parametrize(
    "input_pattern",
    [
        om.AntennaPattern(
            pattern_type=2,
            ampls_theta_complex=[[(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]],
            ampls_phi_complex=[[(0.5, 0.5), (-0.5, 0.5), (0.0, -1.0)]],
        ),
        om.AntennaPattern(
            pattern_type=3, ampls_theta_complex=[[]], ampls_phi_complex=[[]]
        ),
    ],
)
def test_to_emsolver_pattern(input_pattern: om.AntennaPattern) -> None:
    """Test conversion from omni message antenna pattern to emsolver antenna pattern."""
    result = to_emsolver_pattern(input_pattern)
    verify_emsolver_pattern(result, input_pattern)


@pytest.mark.parametrize(
    "input_panel",
    [
        om.AntennaPanel(
            name="test",
            antenna_names=["ant1", "ant2"],
            antenna_pattern_indices=[0, 1],
            frequencies=[2400.0],
            thetas=[0.0, 45.0, 90.0],
            phis=[0.0, 180.0, 360.0],
            reference_freq_mhz=2400.0,
            dual_polarized=True,
            num_loc_antenna_horz=2,
            num_loc_antenna_vert=2,
            antenna_spacing_horz_mm=100.0,
            antenna_spacing_vert_mm=100.0,
            antenna_roll_angle_first_polz_rad=0.0,
            antenna_roll_angle_second_polz_rad=90.0,
        )
    ],
)
def test_to_emsolver_panel(input_panel: om.AntennaPanel) -> None:
    """Test conversion from omni message antenna panel to emsolver antenna panel."""
    result = to_emsolver_panel(input_panel)
    verify_emsolver_panel(result, input_panel)


def _round_to_decimals(value: float, decimals: int = 3) -> float:
    multiplier = 10.0**decimals
    return round(value * multiplier) / multiplier


@pytest.mark.parametrize(
    "input_pattern",
    [
        EMPattern(
            pattern_type=0,
            ampls_theta=DeviceComplex2DVec(
                [
                    DeviceComplexVec(
                        [
                            DeviceComplex(1.0, 0.0),
                            DeviceComplex(0.0, 1.0),
                            DeviceComplex(-1.0, 0.0),
                        ]
                    )
                ]
            ),
            ampls_phi=DeviceComplex2DVec(
                [
                    DeviceComplexVec(
                        [
                            DeviceComplex(0.5, 0.5),
                            DeviceComplex(-0.5, 0.5),
                            DeviceComplex(0.0, -1.0),
                        ]
                    )
                ]
            ),
        ),
        EMPattern(
            pattern_type=1,
            ampls_theta=DeviceComplex2DVec([]),
            ampls_phi=DeviceComplex2DVec([]),
        ),
    ],
)
def test_to_asim_pattern(input_pattern: EMPattern) -> None:  # type: ignore[misc]
    """Test conversion from emsolver pattern to omni message pattern."""
    result = to_asim_pattern(input_pattern)

    assert result.pattern_type == input_pattern.pattern_type

    if input_pattern.ampls_theta and input_pattern.ampls_theta[0]:
        assert len(result.ampls_theta_complex) == 1
        assert len(result.ampls_theta_complex[0]) == len(input_pattern.ampls_theta[0])
        np_theta = device_cf_vec_to_numpy(input_pattern.ampls_theta[0])
        for i, np_val in enumerate(np_theta):
            rounded_real = _round_to_decimals(float(np_val.real))
            rounded_imag = _round_to_decimals(float(np_val.imag))
            assert result.ampls_theta_complex[0][i] == (rounded_real, rounded_imag)
    else:
        assert not result.ampls_theta_complex or not result.ampls_theta_complex[0]

    if input_pattern.ampls_phi and input_pattern.ampls_phi[0]:
        assert len(result.ampls_phi_complex) == 1
        assert len(result.ampls_phi_complex[0]) == len(input_pattern.ampls_phi[0])
        np_phi = device_cf_vec_to_numpy(input_pattern.ampls_phi[0])
        for i, np_val in enumerate(np_phi):
            rounded_real = _round_to_decimals(float(np_val.real))
            rounded_imag = _round_to_decimals(float(np_val.imag))
            assert result.ampls_phi_complex[0][i] == (rounded_real, rounded_imag)
    else:
        assert not result.ampls_phi_complex or not result.ampls_phi_complex[0]


@pytest.mark.parametrize(
    "input_pattern",
    [
        om.AntennaPattern(
            pattern_type=1,
            ampls_theta_complex=[[(1.23456, -0.98765)]],
            ampls_phi_complex=[[(0.54321, 0.12345)]],
        )
    ],
)
def test_pattern_rounding(input_pattern: om.AntennaPattern) -> None:
    """Test rounding for amplitudes in omni message to emsolver antenna pattern."""
    result = to_emsolver_pattern(input_pattern)
    emsolver_to_asim = to_asim_pattern(result)

    assert emsolver_to_asim.ampls_theta_complex[0][0] == (
        _round_to_decimals(1.23456),
        _round_to_decimals(-0.98765),
    )
    assert emsolver_to_asim.ampls_phi_complex[0][0] == (
        _round_to_decimals(0.54321),
        _round_to_decimals(0.12345),
    )


@pytest.mark.parametrize(
    "input_panels,input_patterns",
    [
        (
            [
                om.AntennaPanel(
                    name="test",
                    antenna_names=["ant1", "ant2"],
                    antenna_pattern_indices=[0, 1],
                    frequencies=[2400.0],
                    thetas=[0.0, 45.0, 90.0],
                    phis=[0.0, 180.0, 360.0],
                    reference_freq_mhz=2400.0,
                    dual_polarized=True,
                    num_loc_antenna_horz=2,
                    num_loc_antenna_vert=2,
                    antenna_spacing_horz_mm=100.0,
                    antenna_spacing_vert_mm=100.0,
                    antenna_roll_angle_first_polz_rad=0.0,
                    antenna_roll_angle_second_polz_rad=90.0,
                )
            ],
            [
                om.AntennaPattern(
                    pattern_type=2,
                    ampls_theta_complex=[[(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]],
                    ampls_phi_complex=[[(0.5, 0.5), (-0.5, 0.5), (0.0, -1.0)]],
                ),
                om.AntennaPattern(
                    pattern_type=3, ampls_theta_complex=[[]], ampls_phi_complex=[[]]
                ),
            ],
        ),
        # Test case for empty input
        ([], []),
    ],
)
def test_to_emsolver_antenna_info(
    input_panels: List[om.AntennaPanel], input_patterns: List[om.AntennaPattern]
) -> None:
    """Test conversion from omni message antenna info to emsolver antenna info."""
    result, status = to_emsolver_antenna_info(input_panels, input_patterns)

    assert status == 0

    assert len(result.patterns) == len(input_patterns)
    for i, pattern in enumerate(input_patterns):
        verify_emsolver_pattern(result.patterns[i], pattern)

    assert len(result.panels) == len(input_panels)
    for i, panel in enumerate(input_panels):
        verify_emsolver_panel(result.panels[i], panel)


@pytest.mark.parametrize(
    "input_panels,input_patterns",
    [
        # Test case for mismatched pattern indices
        (
            [
                om.AntennaPanel(
                    name="test",
                    antenna_names=["ant1"],
                    antenna_pattern_indices=[5],  # Index out of range
                    frequencies=[2400.0],
                    thetas=[0.0],
                    phis=[0.0],
                    reference_freq_mhz=2400.0,
                    dual_polarized=True,
                    num_loc_antenna_horz=1,
                    num_loc_antenna_vert=1,
                    antenna_spacing_horz_mm=100.0,
                    antenna_spacing_vert_mm=100.0,
                    antenna_roll_angle_first_polz_rad=0.0,
                    antenna_roll_angle_second_polz_rad=90.0,
                )
            ],
            [],  # Empty patterns list
        ),
        # Test case for mismatched number of names and indices
        (
            [
                om.AntennaPanel(
                    name="test",
                    antenna_names=["ant1", "ant2"],
                    antenna_pattern_indices=[0],
                    frequencies=[2400.0],
                    thetas=[0.0],
                    phis=[0.0],
                    reference_freq_mhz=2400.0,
                    dual_polarized=True,
                    num_loc_antenna_horz=1,
                    num_loc_antenna_vert=1,
                    antenna_spacing_horz_mm=100.0,
                    antenna_spacing_vert_mm=100.0,
                    antenna_roll_angle_first_polz_rad=0.0,
                    antenna_roll_angle_second_polz_rad=90.0,
                )
            ],
            [],  # Empty patterns list
        ),
    ],
)
def test_to_emsolver_antenna_info_error_cases(
    input_panels: List[om.AntennaPanel], input_patterns: List[om.AntennaPattern]
) -> None:
    """Test error handling in antenna info conversion."""
    result, status = to_emsolver_antenna_info(input_panels, input_patterns)

    assert status == -1
    assert len(result.patterns) == 0
    assert len(result.panels) == 0

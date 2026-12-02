# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Antenna panel/pattern conversion functions."""

import logging
from typing import Tuple, List
import numpy as np
from aodt.emsolver import AntennaPanel as EMPanel  # type: ignore[attr-defined]
from aodt.emsolver import AntennaPattern as EMPattern  # type: ignore[attr-defined]
from aodt.emsolver import AntennaInfo, PanelVec, PatternVec  # type: ignore[attr-defined]
from aodt.utils import (  # type: ignore[attr-defined]
    DeviceComplex2DVec,
    DeviceComplexVec,
    StringVec,
    FloatVec,
    I32Vec,
    device_cf_vec_from_numpy,
    device_cf_vec_to_numpy,
)
import aodt.connector.omni_messages as om


def _convert_to_cuda_complex(tuple_list: List[Tuple[float, float]]) -> DeviceComplexVec:
    # If necessary squeeze any dimensions before the last 2
    # so array is of shape: (number of complex elements, 2), where the 2 is for (real, imag)
    array_2d = np.array(tuple_list, dtype=np.float32)
    if len(array_2d.shape) > 2:
        array_2d = array_2d.squeeze(axis=tuple(range(len(array_2d.shape) - 2)))
    complex_array = (array_2d[:, 0] + 1j * array_2d[:, 1]).astype(np.complex64)
    return device_cf_vec_from_numpy(complex_array)


def to_emsolver_pattern(pattern: om.AntennaPattern) -> EMPattern:
    """
    Convert an AsimPattern to EMSolverPattern format.

    Args:
        pattern: Source antenna pattern in Asim format

    Returns:
        Converted antenna pattern in EMSolver format
    """
    em_pattern = EMPattern(
        pattern_type=(
            pattern["pattern_type"]
            if isinstance(pattern, dict)
            else pattern.pattern_type
        ),
        ampls_theta=DeviceComplex2DVec([]),
        ampls_phi=DeviceComplex2DVec([]),
    )

    freq_idx = 0  # limit to one freq for now

    ampls_theta_complex = (
        pattern["ampls_theta_complex"]
        if isinstance(pattern, dict)
        else pattern.ampls_theta_complex
    )
    if ampls_theta_complex and ampls_theta_complex[freq_idx]:
        em_pattern.ampls_theta.append(
            _convert_to_cuda_complex(ampls_theta_complex[freq_idx])
        )
    else:
        em_pattern.ampls_theta.append(DeviceComplexVec())

    ampls_phi_complex = (
        pattern["ampls_phi_complex"]
        if isinstance(pattern, dict)
        else pattern.ampls_phi_complex
    )
    if ampls_phi_complex and ampls_phi_complex[freq_idx]:
        em_pattern.ampls_phi.append(
            _convert_to_cuda_complex(ampls_phi_complex[freq_idx])
        )
    else:
        em_pattern.ampls_phi.append(DeviceComplexVec())

    return em_pattern


def to_asim_pattern(pattern: EMPanel) -> om.AntennaPattern:
    """
    Convert an EMSolverPattern to AsimPattern format.

    Args:
        pattern: Source antenna pattern in EMSolver format

    Returns:
        Converted antenna pattern in Asim format
    """
    asim_pattern = om.AntennaPattern(
        pattern_type=pattern.pattern_type, ampls_theta_complex=[], ampls_phi_complex=[]
    )

    freq_idx = 0  # limit to one freq for now

    if pattern.ampls_theta:
        theta_complex = device_cf_vec_to_numpy(pattern.ampls_theta[freq_idx])
        real_imag = np.stack((theta_complex.real, theta_complex.imag), axis=1)
        rounded = [(round(float(x), 3), round(float(y), 3)) for x, y in real_imag]
        asim_pattern.ampls_theta_complex = [rounded]

    if pattern.ampls_phi:
        phi_complex = device_cf_vec_to_numpy(pattern.ampls_phi[freq_idx])
        real_imag = np.stack((phi_complex.real, phi_complex.imag), axis=1)
        rounded = [(round(float(x), 3), round(float(y), 3)) for x, y in real_imag]
        asim_pattern.ampls_phi_complex = [rounded]

    return asim_pattern


def to_emsolver_panel(panel: om.AntennaPanel) -> EMPanel:
    """
    Convert an AsimPanel to EMSolverPanel format.

    Args:
        panel: Source antenna panel in Asim format

    Returns:
        Converted antenna panel in EMSolver format
    """
    frequencies = panel["frequencies"] if isinstance(panel, dict) else panel.frequencies
    return EMPanel(
        panel_name=panel["name"] if isinstance(panel, dict) else panel.name,
        antenna_names=StringVec(
            panel["antenna_names"] if isinstance(panel, dict) else panel.antenna_names
        ),
        antenna_pattern_indices=I32Vec(
            panel["antenna_pattern_indices"]
            if isinstance(panel, dict)
            else panel.antenna_pattern_indices
        ),
        frequencies=FloatVec(
            [frequencies[0] * 1.0e6] if frequencies else []
        ),  # MHz to Hz
        thetas=FloatVec(
            panel["thetas"] if isinstance(panel, dict) else panel.thetas
        ),  # radians
        phis=FloatVec(
            panel["phis"] if isinstance(panel, dict) else panel.phis
        ),  # radians
        reference_freq=(
            panel["reference_freq_mhz"]
            if isinstance(panel, dict)
            else panel.reference_freq_mhz
        )
        * 1.0e6,  # MHz to Hz
        dual_polarized=(
            panel["dual_polarized"] if isinstance(panel, dict) else panel.dual_polarized
        ),
        num_loc_antenna_horz=(
            panel["num_loc_antenna_horz"]
            if isinstance(panel, dict)
            else panel.num_loc_antenna_horz
        ),
        num_loc_antenna_vert=(
            panel["num_loc_antenna_vert"]
            if isinstance(panel, dict)
            else panel.num_loc_antenna_vert
        ),
        antenna_spacing_horz=(
            panel["antenna_spacing_horz_mm"] / 10.0
            if isinstance(panel, dict)
            else panel.antenna_spacing_horz_mm / 10.0
        ),  # mm to cm
        antenna_spacing_vert=(
            panel["antenna_spacing_vert_mm"] / 10.0
            if isinstance(panel, dict)
            else panel.antenna_spacing_vert_mm / 10.0
        ),  # mm to cm
        antenna_roll_angle_first_polz=(
            panel["antenna_roll_angle_first_polz_rad"]
            if isinstance(panel, dict)
            else panel.antenna_roll_angle_first_polz_rad
        ),
        antenna_roll_angle_second_polz=(
            panel["antenna_roll_angle_second_polz_rad"]
            if isinstance(panel, dict)
            else panel.antenna_roll_angle_second_polz_rad
        ),
    )


def to_emsolver_antenna_info(
    panels: List[om.AntennaPanel], patterns: List[om.AntennaPattern]
) -> Tuple[AntennaInfo, int]:
    """Convert antenna panels and patterns to emsolver format, with validation.

    Args:
        panels: List of AntennaPanel objects to convert. Each panel contains metadata like
            antenna names, pattern indices, frequencies, etc.
        patterns: List of AntennaPattern objects to convert. These contain the actual
            antenna pattern data (theta/phi amplitudes).

    Returns:
        A tuple containing:
            - AntennaInfo: The converted antenna info object containing panels and patterns
                in emsolver format. Will be empty (default constructed) if conversion fails.
            - int: Status code, where:
                    0 = success
                    -1 = error (invalid pattern indices, mismatched antenna names, or other error)
    """
    try:
        num_patterns = len(patterns)
        for panel in panels:
            for pattern_idx in (
                panel["antenna_pattern_indices"]
                if isinstance(panel, dict)
                else panel.antenna_pattern_indices
            ):
                names_len = len(
                    panel["antenna_names"]
                    if isinstance(panel, dict)
                    else panel.antenna_names
                )
                indices_len = len(
                    panel["antenna_pattern_indices"]
                    if isinstance(panel, dict)
                    else panel.antenna_pattern_indices
                )
                panel_name = panel["name"] if isinstance(panel, dict) else panel.name
                if names_len != indices_len:
                    logging.error(
                        f"Mismatch in panel {panel_name}: "
                        f"Number of antenna names ({names_len}) "
                        f"does not match number of pattern indices ({indices_len})"
                    )
                    return AntennaInfo(), -1

                if pattern_idx >= num_patterns:
                    logging.error(
                        f"Invalid pattern index {pattern_idx} in panel {panel_name}. "
                        f"Only {num_patterns} patterns available."
                    )
                    return AntennaInfo(), -1

        ai = AntennaInfo()

        ai.patterns = PatternVec([EMPattern()] * num_patterns)
        for i, pattern in enumerate(patterns):
            ai.patterns[i] = to_emsolver_pattern(pattern)

        num_panels = len(panels)
        ai.panels = PanelVec([EMPanel()] * num_panels)
        for i, panel in enumerate(panels):
            ai.panels[i] = to_emsolver_panel(panel)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Unable to convert to emsolver antenna panels and patterns: {e}")
        return AntennaInfo(), -1

    return ai, 0

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin conversion layer: PanelPrim/AntennaPattern → om.AntennaPanel/om.AntennaPattern.

This module provides conversion from prim-based antenna structures to the
omni_messages format (om.AntennaPanel, om.AntennaPattern), enabling reuse
of the existing emsolver conversion functions in aodt.sim.antenna_converter.

Field names in PanelPrim are aligned with om.AntennaPanel, except:
- Roll angles use degrees in PanelPrim (*_degree) vs radians in om.AntennaPanel (*_rad)

The conversion is intentionally thin - just field mapping and degree→radian conversion.
"""

import math
from dataclasses import dataclass
from typing import Dict, List
import logging
import numpy as np
import aodt.connector.omni_messages as om
from aodt.fetcher.antenna_prim import AntennaPattern as PatternPrim
from aodt.fetcher.antenna_prim import PanelPrim
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.emsolver import AntennaInfo  # type: ignore[attr-defined]
from aodt.sim.antenna_converter import to_emsolver_antenna_info
from aodt.stage.antenna_reader import PatternIDAssigner, built_in_patterns


def _reorder_antenna_names(
    names: List[str],
    num_horizontal: int,
    num_vertical: int,
    dual_polarized: bool,
) -> List[str]:
    """Reorder antenna names from bottom-left to top-right.

    This matches the legacy behavior in read_antenna_panel() from antenna_reader.py.
    The emsolver expects elements in column-major order, starting from bottom-left.

    Args:
        names: Original list of antenna element names
        num_horizontal: Number of horizontal elements (columns)
        num_vertical: Number of vertical elements (rows)
        dual_polarized: Whether the panel is dual polarized

    Returns:
        Reordered list of antenna element names
    """
    pol_count = 2 if dual_polarized else 1
    expected_count = num_horizontal * num_vertical * pol_count

    # Resize to expected size if needed (legacy behavior)
    names_resized = list(names)
    if len(names_resized) != expected_count:
        names_resized = (names_resized * expected_count)[:expected_count]

    # Reshape to 3D: (row, col, pol)
    # pylint: disable-next=too-many-function-args
    names_3d = np.array(names_resized).reshape(num_vertical, num_horizontal, pol_count)

    # Reorder from bottom-left to top-right
    reordered: List[str] = []
    for col in range(num_horizontal):
        for row in reversed(range(num_vertical)):
            for dp in range(pol_count):
                reordered.append(str(names_3d[row, col, dp]))

    return reordered


def panel_prim_to_om(
    panel: PanelPrim,
    panel_name: str,
    antenna_pattern_indices: List[int],
) -> om.AntennaPanel:
    """Convert PanelPrim to om.AntennaPanel.

    Field names are aligned between PanelPrim and om.AntennaPanel, except:
    - Roll angles: degrees in PanelPrim, radians in om.AntennaPanel

    Args:
        panel: Source PanelPrim
        panel_name: Name for the panel
        antenna_pattern_indices: Pre-computed pattern indices for each antenna

    Returns:
        om.AntennaPanel with converted values
    """
    # Reorder antenna names (bottom-left to top-right)
    reordered_names = _reorder_antenna_names(
        panel.antenna_names,
        panel.num_loc_antenna_horz,
        panel.num_loc_antenna_vert,
        panel.dual_polarized,
    )

    # Convert roll angles: degrees → radians
    roll_first_rad = panel.antenna_roll_angle_first_polz_degree * math.pi / 180.0
    roll_second_rad = panel.antenna_roll_angle_second_polz_degree * math.pi / 180.0

    # Frequencies list (use reference_freq if not specified)
    frequencies = panel.frequencies if panel.frequencies else [panel.reference_freq_mhz]
    return om.AntennaPanel(
        name=panel_name,
        antenna_names=reordered_names,
        antenna_pattern_indices=antenna_pattern_indices,
        frequencies=frequencies,
        thetas=panel.thetas,
        phis=panel.phis,
        reference_freq_mhz=panel.reference_freq_mhz,
        dual_polarized=panel.dual_polarized,
        num_loc_antenna_horz=panel.num_loc_antenna_horz,
        num_loc_antenna_vert=panel.num_loc_antenna_vert,
        antenna_spacing_horz_mm=panel.antenna_spacing_horz_mm,
        antenna_spacing_vert_mm=panel.antenna_spacing_vert_mm,
        antenna_roll_angle_first_polz_rad=roll_first_rad,
        antenna_roll_angle_second_polz_rad=roll_second_rad,
    )


def pattern_prim_to_om(
    pattern: PatternPrim,
    pattern_type: int,
) -> om.AntennaPattern:
    """Convert PatternPrim to om.AntennaPattern.

    Field names are fully aligned between PatternPrim and om.AntennaPattern.

    Args:
        pattern: Source PatternPrim
        pattern_type: Assigned pattern type ID

    Returns:
        om.AntennaPattern with converted values
    """
    return om.AntennaPattern(
        name=pattern.name,
        pattern_type=pattern_type,
        ampls_theta_complex=pattern.ampls_theta_complex,
        ampls_phi_complex=pattern.ampls_phi_complex,
        thetas=pattern.thetas,
        phis=pattern.phis,
    )


@dataclass
class AntennaContext:
    """Result of antenna conversion to emsolver format."""

    antenna_info: AntennaInfo
    # Expose mappings for downstream use
    pattern_name_to_idx: Dict[str, int]
    panel_id_to_idx: Dict[int, int]
    panel_name_to_id: Dict[str, int]
    # # Intermediate om format for StartSimResult construction
    om_panels: List[om.AntennaPanel]
    om_patterns: List[om.AntennaPattern]


def convert_prims_to_antenna_info(  # noqa: C901
    panel_prims: Dict[int, PanelPrim],
    pattern_prims: Dict[str, PatternPrim],
) -> Result[AntennaContext]:
    """Convert prim-based antenna data to emsolver AntennaInfo.

    This function:
    1. Converts PanelPrim/PatternPrim → om.AntennaPanel/om.AntennaPattern
    2. Reuses to_emsolver_antenna_info() for the final conversion to emsolver format

    Args:
        panel_prims: Dictionary mapping panel ID to PanelPrim
        pattern_prims: Dictionary mapping pattern name to PatternPrim

    Returns:
        Result containing AntennaContext with:
            - antenna_info: emsolver AntennaInfo (panels + patterns)
            - pattern_name_to_idx: Maps pattern name → index in patterns list
            - panel_id_to_idx: Maps panel id → index in panels list
            - panel_name_to_id: Maps panel name → panel id
            - om_panels: Intermediate om.AntennaPanel list
            - om_patterns: Intermediate om.AntennaPattern list
    """
    try:
        id_assigner = PatternIDAssigner()
        builtin_patterns_set = set(built_in_patterns())

        # Collect all unique pattern names referenced by panels (in order)
        pattern_names_in_order: List[str] = []
        seen_patterns: set[str] = set()

        for panel in panel_prims.values():
            for name in panel.antenna_names:
                if name not in seen_patterns:
                    seen_patterns.add(name)
                    pattern_names_in_order.append(name)

        # Build om.AntennaPattern list and name-to-index mapping
        om_patterns: List[om.AntennaPattern] = []
        pattern_name_to_idx: Dict[str, int] = {}

        for pattern_name in pattern_names_in_order:
            pattern_type = id_assigner.get_id(pattern_name)

            if pattern_name in builtin_patterns_set:
                # Built-in patterns: create with just name and type
                om_pattern = om.AntennaPattern(
                    name=pattern_name,
                    pattern_type=pattern_type,
                )
            elif pattern_name in pattern_prims:
                # Custom pattern: convert from prim
                om_pattern = pattern_prim_to_om(
                    pattern_prims[pattern_name],
                    pattern_type,
                )
            else:
                logging.error(f"Pattern '{pattern_name}' not found and is not built-in")
                return Failure(-1)

            pattern_name_to_idx[pattern_name] = len(om_patterns)
            om_patterns.append(om_pattern)

        # Build om.AntennaPanel list
        om_panels: List[om.AntennaPanel] = []
        panel_id_to_idx: Dict[int, int] = {}
        panel_name_to_id: Dict[str, int] = {}

        # Sort by panel ID for deterministic order
        sorted_panel_ids = sorted(panel_prims.keys())

        for panel_id in sorted_panel_ids:
            panel_prim = panel_prims[panel_id]
            panel_name = f"panel_{panel_id:02d}"

            # reorder elements from bottom-left to top-right (row-major to col-major)
            reordered_names = _reorder_antenna_names(
                panel_prim.antenna_names,
                panel_prim.num_loc_antenna_horz,
                panel_prim.num_loc_antenna_vert,
                panel_prim.dual_polarized,
            )

            antenna_pattern_indices: List[int] = []
            for name in reordered_names:
                if name not in pattern_name_to_idx:
                    logging.error(f"Unknown pattern '{name}' in panel {panel_id}")
                    return Failure(-1)
                antenna_pattern_indices.append(pattern_name_to_idx[name])

            om_panel = panel_prim_to_om(panel_prim, panel_name, antenna_pattern_indices)

            panel_id_to_idx[panel_id] = len(om_panels)
            panel_name_to_id[panel_name] = panel_id
            om_panels.append(om_panel)

        # Use existing to_emsolver_antenna_info for final conversion
        antenna_info, status = to_emsolver_antenna_info(om_panels, om_patterns)
        if status != 0:
            logging.error("to_emsolver_antenna_info failed")
            return Failure(status)

        return Success(
            AntennaContext(
                antenna_info=antenna_info,
                pattern_name_to_idx=pattern_name_to_idx,
                panel_id_to_idx=panel_id_to_idx,
                panel_name_to_id=panel_name_to_id,
                om_panels=om_panels,
                om_patterns=om_patterns,
            )
        )

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to convert prims to antenna info: {e}")
        return Failure(-1)

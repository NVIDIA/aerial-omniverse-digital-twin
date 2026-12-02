# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Antenna stage read functionality."""

import logging
from typing import Optional, Tuple, List, Dict, Any
from pxr import Usd, Sdf
import numpy as np
import aodt.connector.omni_messages as om
from aodt.stage.prim_reader import (
    PrimAttrContainer,
    PrimContainer,
    read_prim_or_error,
    set_attr,
)


DEFAULT_THETA_RADS = np.linspace(0, np.pi, 181, endpoint=True, dtype=np.half)
DEFAULT_PHI_RADS = np.linspace(0, np.pi * 2, 361, endpoint=True, dtype=np.half)


def built_in_patterns() -> List[str]:
    """Return a list of default antenna pattern names."""
    return [
        "isotropic",
        "infinitesimal_dipole",
        "halfwave_dipole",
        "rec_microstrip_patch",
        "threeGPP_38901",
        "polarized_isotropic",
    ].copy()


class PatternIDAssigner:  # pylint: disable=too-few-public-methods
    """A class to manage and assign unique IDs to antenna patterns.

    This class maintains a mapping between pattern names and their unique IDs.
    Built-in patterns are assigned IDs starting from 0, while custom patterns
    are assigned IDs starting from 100.
    """

    def __init__(self) -> None:
        """Initialize the PatternIDAssigner with default patterns."""
        self._pattern_name_to_id: Dict[str, int] = {}
        self._current_id = 0
        default_patterns = built_in_patterns()
        for pattern in default_patterns:
            self._set_id(pattern)
        self._current_id = 100  # custom id starts from 100

    def _set_id(self, pattern_name: str) -> None:
        """Assign a new ID to the given pattern name."""
        self._pattern_name_to_id[pattern_name] = self._current_id
        self._current_id += 1

    def get_id(self, pattern_name: str) -> int:
        """Get the ID for a given pattern name."""
        if pattern_name not in self._pattern_name_to_id:
            self._set_id(pattern_name)
        return self._pattern_name_to_id[pattern_name]


def read_antenna_pattern(
    stage: Usd.Stage,
    panel_prim: Usd.Prim,  # pylint: disable=unused-argument
    antenna_name: str,
    id_assigner: PatternIDAssigner,
) -> Tuple[Optional[om.AntennaPattern], int]:
    """Read antenna pattern data from USD stage.

    Args:
        stage: USD stage containing the antenna pattern data
        panel_prim: USD primitive for the panel
        antenna_name: Name of the antenna pattern to read
        id_assigner: Pattern ID assignment manager

    Returns:
        Tuple containing:
            - om.AntennaPattern object if successful, None if failed
            - Status code (0 for success, -1 for failure)
    """
    pattern_prim = stage.GetPrimAtPath(f"/AntennaPatterns/{antenna_name}")
    ampls_theta_attr: Optional[Usd.Attribute] = None
    ampls_phi_attr: Optional[Usd.Attribute] = None
    theta_attr: Optional[Usd.Attribute] = None
    phi_attr: Optional[Usd.Attribute] = None
    if pattern_prim.IsValid():
        ampls_theta_attr = pattern_prim.GetAttribute("aerial:pattern:ampls_theta")
        ampls_phi_attr = pattern_prim.GetAttribute("aerial:pattern:ampls_phi")
    if panel_prim.IsValid():
        theta_attr = panel_prim.GetAttribute("aerial:panel:thetas")
        phi_attr = panel_prim.GetAttribute("aerial:panel:phis")
    if (
        not pattern_prim.IsValid()
        or not ampls_theta_attr
        or not ampls_phi_attr
        or not ampls_theta_attr.Get()
        or not ampls_phi_attr.Get()
    ):
        logging.error(
            f"Unable to find pattern prim or theta or phi ampls attributes for {antenna_name}"
        )
        return None, -1
    if (
        not panel_prim.IsValid()
        or not theta_attr
        or not phi_attr
        or not theta_attr.Get()
        or not phi_attr.Get()
    ):
        logging.error(
            f"Unable to find panel prim or theta or phi attributes for {antenna_name}"
        )
        return None, -1
    pattern = om.AntennaPattern(
        pattern_type=id_assigner.get_id(antenna_name),
        name=antenna_name,
        ampls_theta_complex=[[tuple(a) for a in ampls_theta_attr.Get()]],
        ampls_phi_complex=[[tuple(a) for a in ampls_phi_attr.Get()]],
        # Convert Vt.HalfArray to list so they can be pickled.
        thetas=list(theta_attr.Get()),
        phis=list(phi_attr.Get()),
    )
    return pattern, 0


def read_antenna_panel(  # noqa: C901
    panel_prim: Usd.Prim,
) -> Tuple[Optional[om.AntennaPanel], int]:
    """Read antenna panel data from USD primitive.

    Args:
        panel_prim: USD primitive containing panel data

    Returns:
        Tuple containing:
            - om.AntennaPanel object if successful, None if failed
            - Status code (0 for success, -1 for failure)
    """
    required_attrs: Dict[str, Any] = {  # type: ignore[explicit-any]
        "aerial:panel:antenna_elements": None,
        "aerial:panel:num_horizontal_elements": None,
        "aerial:panel:num_vertical_elements": None,
        "aerial:panel:dual_polarized": None,
        "aerial:panel:reference_freq": None,
        "aerial:panel:horizontal_spacing": None,
        "aerial:panel:vertical_spacing": None,
        "aerial:panel:roll_first_pol_element": None,
        "aerial:panel:roll_second_pol_element": None,
    }

    # required attributes
    for attr_name in required_attrs:
        attr = panel_prim.GetAttribute(attr_name)
        if not attr or not attr.IsValid():
            logging.error(f"Missing or invalid attribute: {attr_name}")
            return None, -1
        try:
            attr_value = attr.Get()
            if attr_value is None:
                logging.error(f"Failed to get value for attribute: {attr_name}")
                return None, -2
            required_attrs[attr_name] = attr_value
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Error getting value for {attr_name}: {e}")
            return None, -3

    elements_1d = list(required_attrs["aerial:panel:antenna_elements"])
    col_count = required_attrs["aerial:panel:num_horizontal_elements"]
    row_count = required_attrs["aerial:panel:num_vertical_elements"]
    dual_polarized = required_attrs["aerial:panel:dual_polarized"]
    pol_count = 2 if dual_polarized else 1

    elements_3d = np.resize(elements_1d, (row_count, col_count, pol_count))
    reordered_elements: List[str] = []

    # reorder elements from bottom-left to top-right
    for col in range(col_count):
        for row in reversed(range(row_count)):
            for dp in range(pol_count):
                reordered_elements.append(elements_3d[row, col, dp])

    # optional attributes
    thetas = []
    if panel_prim.HasAttribute("aerial:panel:thetas"):
        thetas_attr = panel_prim.GetAttribute("aerial:panel:thetas")
        if thetas_attr and thetas_attr.IsValid():
            thetas = list(thetas_attr.Get() or [])

    phis = []
    if panel_prim.HasAttribute("aerial:panel:phis"):
        phis_attr = panel_prim.GetAttribute("aerial:panel:phis")
        if phis_attr and phis_attr.IsValid():
            phis = list(phis_attr.Get() or [])

    first_pol_rads = (
        required_attrs["aerial:panel:roll_first_pol_element"] * np.pi / 180.0
    )
    second_pol_rads = (
        required_attrs["aerial:panel:roll_second_pol_element"] * np.pi / 180.0
    )
    panel = om.AntennaPanel(
        name=panel_prim.GetName(),
        antenna_names=reordered_elements,
        antenna_pattern_indices=[],
        frequencies=[required_attrs["aerial:panel:reference_freq"]],
        thetas=thetas,
        phis=phis,
        reference_freq_mhz=required_attrs["aerial:panel:reference_freq"],
        dual_polarized=dual_polarized,
        num_loc_antenna_horz=col_count,
        num_loc_antenna_vert=row_count,
        antenna_spacing_horz_mm=required_attrs["aerial:panel:horizontal_spacing"],
        antenna_spacing_vert_mm=required_attrs["aerial:panel:vertical_spacing"],
        antenna_roll_angle_first_polz_rad=first_pol_rads,
        antenna_roll_angle_second_polz_rad=second_pol_rads,
    )

    return panel, 0


# pylint: disable-next=too-many-return-statements
def read_antenna_panels_and_patterns(  # noqa: C901
    stage: Usd.Stage,
) -> Tuple[List[om.AntennaPanel], List[om.AntennaPattern], int]:
    """Read all antenna panels and their associated patterns from USD stage.

    Args:
        stage: USD stage containing antenna panels and patterns

    Returns:
        Tuple containing:
            - List of om.AntennaPanel objects
            - List of om.AntennaPattern objects
            - Status code (0 for success, negative for various failure modes)
    """
    panels: List[om.AntennaPanel] = []
    patterns: List[om.AntennaPattern] = []

    # only append unique patterns to info.patterns to avoid redundant patterns
    appended_patterns: List[str] = []
    id_assigner = PatternIDAssigner()
    default_patterns = built_in_patterns()

    patterns_prim = stage.GetPrimAtPath("/AntennaPatterns")
    panels_prim = stage.GetPrimAtPath("/Panels")
    if not patterns_prim or not patterns_prim.IsValid():
        logging.debug(
            "Assuming only built-in antenna patterns (no custom) because of "
            "missing or invalid /AntennaPatterns prim."
        )

    if not panels_prim or not panels_prim.IsValid():
        logging.error("Invalid or missing /Panels path")
        return [], [], -1

    for panel_prim in panels_prim.GetChildren():
        elements_attr = panel_prim.GetAttribute("aerial:panel:antenna_elements")
        try:
            if (
                not elements_attr
                or not elements_attr.IsValid()
                or not elements_attr.Get()
            ):
                logging.error(
                    f"Missing antenna elements for panel {panel_prim.GetName()}"
                )
                return [], [], -2
            antenna_names = list(elements_attr.Get())
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(
                f"Error reading antenna elements for panel {panel_prim.GetName()}: {e}"
            )
            return [], [], -3

        for antenna_name in antenna_names:
            if antenna_name in appended_patterns:
                continue

            pattern: Optional[om.AntennaPattern] = None
            ret = 0
            if antenna_name in default_patterns:
                pattern = om.AntennaPattern(
                    pattern_type=id_assigner.get_id(antenna_name), name=antenna_name
                )
            else:
                pattern, ret = read_antenna_pattern(
                    stage, panel_prim, antenna_name, id_assigner
                )

            if pattern is None or ret != 0:
                logging.error(f"Unable to read antenna pattern {antenna_name}: {ret}")
                return [], [], -4

            appended_patterns.append(antenna_name)
            patterns.append(pattern)

        panel, ret = read_antenna_panel(panel_prim)
        if panel is None or ret != 0:
            logging.error(f"Unable to read antenna panel {panel_prim.GetName()}: {ret}")
            return [], [], -5

        try:
            antenna_pattern_indices = [
                next(i for i, p in enumerate(patterns) if p.name == name)
                for name in panel.antenna_names
            ]
            panel.antenna_pattern_indices = antenna_pattern_indices
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(
                f"Error mapping antenna patterns to indices for panel {panel_prim.GetName()}: {e}"
            )
            return [], [], -6

        panels.append(panel)

    return panels, patterns, 0


def _read_panel_params(prim: Usd.Prim) -> Tuple[int, int, int, List[str], int]:
    """Set the antenna elements for a panel based on the number of elements and the panel type."""
    n_vert, ret = read_prim_or_error(
        prim, "aerial:panel:num_vertical_elements", dtype=int
    )
    if ret != 0:
        logging.error(
            f"Failed to read 'aerial:panel:num_vertical_elements' from {prim.GetPath()}"
        )
        return 0, 0, 0, [], -1
    n_horz, ret = read_prim_or_error(
        prim, "aerial:panel:num_horizontal_elements", dtype=int
    )
    if ret != 0:
        logging.error(
            f"Failed to read 'aerial:panel:num_horizontal_elements' from {prim.GetPath()}"
        )
        return 0, 0, 0, [], -2
    polarized, ret = read_prim_or_error(prim, "aerial:panel:dual_polarized", dtype=bool)
    if ret != 0:
        logging.error(
            f"Failed to read 'aerial:panel:dual_polarized' from {prim.GetPath()}"
        )
        return 0, 0, 0, [], -3
    n_pol = 2 if polarized else 1
    antenna_elements, ret = read_prim_or_error(
        prim, "aerial:panel:antenna_elements", dtype=list
    )
    if ret != 0:
        logging.error(
            f"Failed to read 'aerial:panel:antenna_elements' from {prim.GetPath()}"
        )
        return 0, 0, 0, [], -4
    return n_vert, n_horz, n_pol, antenna_elements, 0


def _check_and_set_antenna_elements(prim: Usd.Prim) -> bool:
    """Check if the antenna elements are valid and set them if required.

    Check whether the size in 'aerial:panel:antenna_elements' is consistent
    with the size in num_vertical_elements and num_horizontal_elements.
    If yes, return True.
    If not,
        if 'aerial:panel:antenna_elements' is a singleton,
            set the 'aerial:panel:antenna_elements' to the expected size.
        else:
            return False.
    Return True if successful.
    """
    n_vert, n_horz, n_pol, antenna_elements, ret = _read_panel_params(prim)
    if ret != 0:
        logging.error(f"Failed to read panel params for {prim.GetPath()}")
        return False

    polarized = bool(n_pol > 1)
    n_elements_expected = n_vert * n_horz * n_pol
    n_elements_true = len(antenna_elements)
    if n_elements_expected == 0 or n_elements_true == 0:
        logging.error(
            f"Panel {prim.GetPath()} has or expects 0 elements, "
            f"num_vertical_elements={n_vert} \n"
            f"num_horizontal_elements={n_horz} \n"
            f"dual_polarized={polarized} \n"
            f"length of antenna_elements={n_elements_true}"
        )
        return False

    if n_elements_expected != n_elements_true:
        panel_type = antenna_elements[0]
        if (
            n_elements_true == 1
        ):  # singleton 'aerial:panel:antenna_elements', augment to expected size
            if (
                set_attr(
                    prim.GetAttribute("aerial:panel:antenna_elements"),
                    [panel_type for _ in range(n_elements_expected)],
                )
                != 0
            ):
                logging.error(
                    f"Failed to set 'aerial:panel:antenna_elements' for panel {prim.GetPath()}"
                )
                return False
            logging.warning(
                f"Panel {prim.GetPath()} has {n_elements_true} elements, "
                f"expected {n_elements_expected} based on num_vertical_elements={n_vert}, "
                f"num_horizontal_elements={n_horz}, dual_polarized={polarized}. Setting "
                f"aerial:panel:antenna_elements to {panel_type} * {n_elements_expected}."
            )
        else:  # non-singleton 'aerial:panel:antenna_elements', cannot set to a different size
            logging.error(
                f"Panel {prim.GetPath()} has {n_elements_true} elements, "
                f"expected {n_elements_expected} based on num_vertical_elements={n_vert}, "
                f"num_horizontal_elements={n_horz}, dual_polarized={polarized}. "
                f"You can set 'aerial:panel:antenna_elements' to [{panel_type}] to "
                f"let the system scale the size to {n_elements_expected}."
            )
            return False

    return True


# pylint: disable-next=too-many-return-statements
def is_panels_valid(stage: Usd.Stage) -> bool:
    """Check if the panel prim is valid."""
    logging.debug("Checking if panel prims are valid...")

    panel_prims_container: Usd.Prim = stage.GetPrimAtPath("/Panels")
    if not panel_prims_container.IsValid():
        logging.error("'/Panels' prim is not valid.")
        return False
    panels = panel_prims_container.GetChildren()
    if len(panels) == 0:
        logging.error("Expect at least one panel under '/Panels'.")
        return False

    for prim in panels:
        if not prim.IsValid():
            logging.error(f"Panel prim {prim.GetPath()} is not valid.")
            return False

        if not _check_and_set_antenna_elements(prim):
            return False

    return True


PANEL_PRIM_CONTAINER = PrimContainer(
    type="Scope",
    attrs={
        "aerial:panel:antenna_elements": PrimAttrContainer(
            type=Sdf.ValueTypeNames.StringArray,
            default_value=["halfwave_dipole" for _ in range(4)],
            doc="The antenna elements in the panel.",
        ),
        "aerial:panel:dual_polarized": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Bool,
            default_value=True,
            doc="Whether the panel is dual polarized.",
        ),
        "aerial:panel:reference_freq": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=3600.0,
            doc="The reference frequency (MHz) of the panel.",
        ),
        "aerial:panel:horizontal_spacing": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=46.0,
            doc="The horizontal spacing (mm) between antenna elements.",
        ),
        "aerial:panel:vertical_spacing": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=46.0,
            doc="The vertical spacing (mm) between antenna elements.",
        ),
        "aerial:panel:num_horizontal_elements": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1,
            doc="The number of horizontal elements in the panel.",
        ),
        "aerial:panel:num_vertical_elements": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=2,
            doc="The number of vertical elements in the panel.",
        ),
        "aerial:panel:roll_first_pol_element": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=0.0,
            doc="The roll angle of the first polarization element.",
        ),
        "aerial:panel:roll_second_pol_element": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=90.0,
            doc="The roll angle of the second polarization element.",
        ),
        "aerial:panel:thetas": PrimAttrContainer(
            type=Sdf.ValueTypeNames.FloatArray,
            default_value=DEFAULT_THETA_RADS.tolist(),
            doc="The theta values for the antenna pattern.",
        ),
        "aerial:panel:phis": PrimAttrContainer(
            type=Sdf.ValueTypeNames.FloatArray,
            default_value=DEFAULT_PHI_RADS.tolist(),
            doc="The phi values for the antenna pattern.",
        ),
    },
)

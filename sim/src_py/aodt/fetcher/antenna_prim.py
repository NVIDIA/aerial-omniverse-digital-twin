# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Handler for AODT Antenna from parsing SimConfigContainer."""

import hashlib
import logging
import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Tuple, Optional, Set, cast
import numpy as np
from pydantic import Field, BaseModel, ValidationError, model_validator
from aodt.stage.antenna_reader import built_in_patterns
from aodt.fetcher.prim_base import (
    PrimBase,
    create_prim_from_asset_file,
    update_prims_from_update_groups,
)
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.fetcher.utils import read_file_content
from aodt.fetcher.sim_config_parser import SimConfigPanel, UpdateId


_AMPLE_HEADERS = ["EThetaReal", "EThetaImag", "EPhiReal", "EPhiImag"]

# Keep defaults aligned with legacy USD workflow (aodt.stage.antenna_reader):
# - theta: 0..pi inclusive, 181 samples
# - phi: 0..2pi inclusive, 361 samples
# Use float16 to match legacy rounding behavior as closely as possible.
_DEFAULT_THETAS_RADS: list[float] = np.linspace(
    0.0, np.pi, 181, endpoint=True, dtype=np.float16
).tolist()
_DEFAULT_PHIS_RADS: list[float] = np.linspace(
    0.0, np.pi * 2.0, 361, endpoint=True, dtype=np.float16
).tolist()


class PanelPrim(PrimBase):  # type: ignore[explicit-any]
    """Panel configuration.

    Field names are aligned with om.AntennaPanel for easy conversion,
    except roll angles which use degrees here (converted to radians in conversion).
    """

    id: int = Field(
        default=0,
        description="The id of the antenna panel.",
    )
    antenna_names: List[str] = Field(
        default=[],
        alias="aerial:panel:antenna_names",
        description="The antenna element names in the panel.",
    )
    dual_polarized: bool = Field(
        default=False,
        alias="aerial:panel:dual_polarized",
        description="Whether the panel is dual polarized.",
    )
    reference_freq_mhz: float = Field(
        default=3600.0,
        ge=500.0,
        le=500000.0,
        alias="aerial:panel:reference_freq_mhz",
        description="The reference frequency (MHz) of the panel.",
    )
    num_frequencies: int = Field(
        default=1,
        description="The number of frequencies for the antenna pattern.",
    )
    frequencies: List[float] = Field(
        default=[],
        description="The frequencies for the antenna pattern in MHz.",
    )  # can only have a single value for now
    antenna_spacing_horz_mm: float = Field(
        default=46.0,
        ge=0.0,
        le=1000.0,
        alias="aerial:panel:antenna_spacing_horz_mm",
        description="The horizontal spacing (mm) between antenna elements.",
    )
    antenna_spacing_vert_mm: float = Field(
        default=46.0,
        ge=0.0,
        le=1000.0,
        alias="aerial:panel:antenna_spacing_vert_mm",
        description="The vertical spacing (mm) between antenna elements.",
    )
    num_loc_antenna_horz: int = Field(
        default=1,
        ge=1,
        alias="aerial:panel:num_loc_antenna_horz",
        description="The number of horizontal antenna elements in the panel.",
    )
    num_loc_antenna_vert: int = Field(
        default=1,
        ge=1,
        alias="aerial:panel:num_loc_antenna_vert",
        description="The number of vertical antenna elements in the panel.",
    )
    antenna_roll_angle_first_polz_degree: float = Field(
        alias="aerial:panel:antenna_roll_angle_first_polz_degree",
        default=0.0,
        ge=-360.0,
        le=360.0,
        description="The roll angle (degrees) of the first polarization element.",
    )
    antenna_roll_angle_second_polz_degree: float = Field(
        alias="aerial:panel:antenna_roll_angle_second_polz_degree",
        default=90.0,
        ge=-360.0,
        le=360.0,
        description="The roll angle (degrees) of the second polarization element.",
    )
    thetas: List[float] = Field(
        alias="aerial:panel:thetas",
        default=[],
        description="The theta values (radians) for the antenna pattern.",
    )
    phis: List[float] = Field(
        alias="aerial:panel:phis",
        default=[],
        description="The phi values (radians) for the antenna pattern.",
    )

    # -------------------------------------------------------------------------
    # Cross-Field Validators
    # -------------------------------------------------------------------------
    @model_validator(mode="after")
    def validate_antenna_spacing(self) -> "PanelPrim":
        """Validate the antenna spacing for MIMO."""
        panel_size = self.num_loc_antenna_horz * self.num_loc_antenna_vert
        if panel_size == 1:  # no checking of spacing for SISO
            return self
        if self.antenna_spacing_horz_mm <= 0 or self.antenna_spacing_vert_mm <= 0:
            raise ValueError(
                "Antenna spacing must be greater than 0, but got "
                f"{self.antenna_spacing_horz_mm} and {self.antenna_spacing_vert_mm}."
            )
        return self


class AntennaPattern(BaseModel):  # type: ignore[explicit-any]
    """A data class to store the antenna pattern."""

    # The id will be assigned when serializing the antenna info.
    # Built-in patterns start from 0, custom patterns start
    # from 100 (see AntennaTypeAssigner).
    pattern_type: int | None = None
    name: str = ""
    ampls_theta_complex: List[List[Tuple[float, float]]] = Field(
        default=[[]]
    )  # list[freq_idx][phi_idx]
    ampls_phi_complex: List[List[Tuple[float, float]]] = Field(
        default=[[]]
    )  # list[freq_idx][phi_idx]

    thetas: List[float] = Field(default=[])  # in radians
    phis: List[float] = Field(default=[])  # in radians


def _split_line(line: str) -> List[str]:
    """Split a line by comma or whitespace."""
    return line.replace(",", " ").split()


def _parse_frequencies(value: str, panel_parameters: PanelPrim) -> None:
    num_freq = int(value)
    if num_freq != 1:
        raise ValueError(
            f"Only a single frequency value is supported at the moment, but got {num_freq}."
        )
    panel_parameters.num_frequencies = num_freq


def _parse_simple_panel_parameters(
    normalized_line_str: str, panel_parameters: PanelPrim
) -> None:
    param_actions = {
        "horizontalelements": lambda value: setattr(
            panel_parameters, "num_loc_antenna_horz", int(value)
        ),
        "verticalelements": lambda value: setattr(
            panel_parameters, "num_loc_antenna_vert", int(value)
        ),
        "dualpolarized": lambda value: setattr(
            panel_parameters,
            "dual_polarized",
            value.lower() == "true",
        ),
        "horizontalspacing": lambda value: setattr(
            panel_parameters, "antenna_spacing_horz_mm", float(value)
        ),
        "verticalspacing": lambda value: setattr(
            panel_parameters, "antenna_spacing_vert_mm", float(value)
        ),
        "rollanglefirstpolarization": lambda value: setattr(
            panel_parameters, "antenna_roll_angle_first_polz_degree", float(value)
        ),
        "rollanglesecondpolarization": lambda value: setattr(
            panel_parameters, "antenna_roll_angle_second_polz_degree", float(value)
        ),
        "frequencies": lambda value: _parse_frequencies(value, panel_parameters),
    }

    for start, action in param_actions.items():
        if normalized_line_str.startswith(start):
            line = _split_line(normalized_line_str)
            if len(line) < 2:
                continue
            value = line[1].strip().lower()
            action(value)  # type: ignore[no-untyped-call]
            return


@dataclass
class ResultParseMetadata:
    """Metadata parsed from the antenna pattern file."""

    thetas: List[float]
    phis: List[float]
    panel_parameters: Optional[PanelPrim]


def _parse_metadata(lines: List[str]) -> Result[ResultParseMetadata]:  # noqa: C901
    thetas, phis = [], []
    panel_parameters = None
    try:
        for line in lines:
            normalized_line = line.strip().lower()
            if normalized_line.startswith("thetas"):
                thetas = _parse_angles(normalized_line)
                if panel_parameters:
                    panel_parameters.thetas = thetas
            elif normalized_line.startswith("phis"):
                phis = _parse_angles(normalized_line)
                if panel_parameters:
                    panel_parameters.phis = phis
            elif normalized_line.startswith("[antenna panel parameters]"):
                panel_parameters = PanelPrim()
            elif (
                panel_parameters
            ):  # Per-Panel file must contain "[Antenna panel parameters]",
                # so panel_parameters is not None
                _parse_simple_panel_parameters(normalized_line, panel_parameters)
            elif (
                normalized_line == ""
            ):  # there's a line break after the end of panel/element params section
                break
    except ValidationError as e:
        logging.error(f"Pydantic validation error in parsing panel file metadata: {e}")
        return Failure(-1)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to parse panel file metadata: {e}")
        return Failure(-1)
    return Success(
        ResultParseMetadata(thetas=thetas, phis=phis, panel_parameters=panel_parameters)
    )


def _parse_angles(line: str) -> List[float]:
    parts = _split_line(line)
    # expected: ["thetas"/"phis", start, end, count]
    if len(parts) != 4:
        raise ValueError(f"Invalid angle definition: {line}. Expected 4 parts.")
    _, start, end, count = parts
    start_rad = np.deg2rad(float(start))
    end_rad = np.deg2rad(float(end))
    return cast(List[float], np.linspace(start_rad, end_rad, int(count)).tolist())


def _get_header_info(lines: List[str]) -> Result[Tuple[int, ...]]:
    try:
        required_header = [h.lower() for h in _AMPLE_HEADERS]
        for idx, line in enumerate(lines):
            normalized_line = re.sub(r"[ ,]", ",", line.strip().lower())
            headers_found = [
                h for h in normalized_line.split(",") if h
            ]  # drop empty tokens
            if not all(h in set(headers_found) for h in required_header):
                continue
            header_indices = tuple((headers_found.index(h) for h in required_header))
            if len(header_indices) != len(required_header):
                continue
            return Success((idx,) + header_indices)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to parse antenna pattern header: {e}")
        return Failure(-1)
    return Failure(-1)


def _get_half_at_idx(split_line: List[str], header_idx: int) -> float:
    """Get the half value at the given header index."""
    return float(split_line[header_idx])


# pylint: disable-next=too-many-branches
def _parse_antenna_patterns(  # noqa: C901
    lines: list[str],
    thetas: list[float],
    phis: list[float],
    append_row: bool,
    header_info: Tuple[int, ...],
    delimiter: str,
    file_path: str,
    panel_parameters: PanelPrim | None,
) -> Result[List[AntennaPattern]]:
    try:
        antenna_patterns: List[AntennaPattern] = []
        idx = -1
        antenna_idx = 1
        antenna_section_name = ""
        antenna_pattern: AntennaPattern | None = None
        pattern_started = False  # Only used for panel file, not pattern file.
        header_line_idx, e_theta_re_idx, e_theta_im_idx, e_phi_re_idx, e_phi_im_idx = (
            header_info
        )
        required_header = ",".join(_AMPLE_HEADERS)
        num_thetas, num_phis = len(thetas), len(phis)

        for line_str_raw in lines[(header_line_idx - 2) : :]:  # noqa: E203
            normalized_line_str = line_str_raw.strip().lower()
            split_line = normalized_line_str.split(delimiter)
            no_op = normalized_line_str == "" or (
                len(split_line) and split_line[0] in ["\n", "#", ""]
            )
            is_header = (
                required_header.replace(",", delimiter).lower() in normalized_line_str
            )
            if no_op or is_header:
                continue

            # The former condition is for per-panel format, the latter is per-element
            if ("[antenna" in normalized_line_str) or (
                panel_parameters is None and antenna_pattern is None
            ):
                if panel_parameters is not None and pattern_started:
                    raise ValueError(
                        f"Missing [End before {line_str_raw.strip()} "
                        f"in {file_path}. Previous section "
                        f"{antenna_section_name} was not closed."
                    )
                antenna_section_name = line_str_raw.strip()
                file_basename = os.path.splitext(os.path.basename(file_path))[0]
                if file_basename[0].isdigit():
                    # Pattern name used to create prims under /AntennaPatterns
                    # can't start with a numeric character.
                    file_basename = (
                        "pattern_" if panel_parameters is None else "panel_"
                    ) + file_basename
                antenna_pattern = AntennaPattern(
                    name=file_basename,
                    thetas=thetas,
                    phis=phis,
                )
                antenna_patterns.append(antenna_pattern)
                if panel_parameters:
                    antenna_pattern.name = antenna_pattern.name + f"_{antenna_idx}"
                    panel_parameters.antenna_names.append(antenna_pattern.name)
                    pattern_started = True
                continue
            if normalized_line_str.startswith("frequency"):
                if panel_parameters:
                    freq_val = float(
                        normalized_line_str.split(" ")[1]
                        if " " in normalized_line_str
                        else normalized_line_str.split(",")[1]
                    )
                    # CSV stores frequencies in Hz; convert to MHz for PanelPrim
                    freq_val_mhz = freq_val / 1.0e6
                    if (
                        not panel_parameters.frequencies
                        or freq_val_mhz not in panel_parameters.frequencies
                    ):
                        panel_parameters.frequencies.append(freq_val_mhz)
                    # Set reference_freq_mhz from the first CSV frequency
                    # (CSV has no separate reference frequency field)
                    panel_parameters.reference_freq_mhz = freq_val_mhz
                continue
            if "[end" in normalized_line_str:
                if panel_parameters is not None and not pattern_started:
                    raise ValueError(
                        f"[End with no open [Antenna section in {file_path}."
                    )
                if idx + 1 != num_thetas * num_phis:
                    raise ValueError(
                        f"The number of rows ({idx + 1}) in {antenna_section_name} "
                        f"does not match the number of thetas * number of phis "
                        f"({num_thetas} * {num_phis} = {num_thetas * num_phis})."
                    )
                if panel_parameters is not None:
                    pattern_started = False
                antenna_idx += 1
                idx = -1  # reset cursor for the next antenna
                continue

            idx += 1
            phi_idx = idx % num_phis

            if not antenna_pattern:  # No antenna pattern found, skip appending data.
                continue

            try:
                antenna_pattern.ampls_theta_complex[0].append(
                    (
                        _get_half_at_idx(split_line, e_theta_re_idx),
                        _get_half_at_idx(split_line, e_theta_im_idx),
                    )
                )
                antenna_pattern.ampls_phi_complex[0].append(
                    (
                        _get_half_at_idx(split_line, e_phi_re_idx),
                        _get_half_at_idx(split_line, e_phi_im_idx),
                    )
                )
            except Exception as e:
                raise ValueError(
                    f"Failed to read angles data [{line_str_raw}] for {antenna_section_name}. "
                    f"Received error: {e}"
                ) from e

            # If append_row is True, num_phis will be 360 for 1 degree spacing
            # but phi_n is less than phi_0 + 360.
            # We will look for phi_idx == 359 and append an extra row.
            if append_row and phi_idx == num_phis - 1:
                antenna_pattern.ampls_theta_complex[0].append(
                    antenna_pattern.ampls_theta_complex[0][idx - num_phis + 1]
                )
                antenna_pattern.ampls_phi_complex[0].append(
                    antenna_pattern.ampls_phi_complex[0][idx - num_phis + 1]
                )
        if panel_parameters is not None and pattern_started:
            raise ValueError(f"Missing [End for {antenna_section_name} in {file_path}.")
        return Success(antenna_patterns)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to parse antenna patterns: {e}")
        return Failure(-1)


class ImportType(Enum):
    """The purpose of the file import."""

    PANEL = "Panel"
    ELEMENT = "Element"


def _hash_pattern_complex_lists(
    ampls_theta: List[List[Tuple[float, float]]],
    ampls_phi: List[List[Tuple[float, float]]],
) -> str:
    """Create a hash of the antenna pattern complex amplitude lists."""

    def hash_numpy_half_list(data: List[List[Tuple[float, float]]]) -> bytes:
        """Hash a list of lists of numpy.half complex numbers."""
        hasher = hashlib.md5()
        for sublist in data:
            arr = np.array(
                sublist, dtype=np.complex64
            )  # Convert to complex64 for hashing
            hasher.update(arr.tobytes())
        return hasher.digest()

    theta_hash = hash_numpy_half_list(ampls_theta)
    phi_hash = hash_numpy_half_list(ampls_phi)
    combined_hash = hashlib.md5(theta_hash + phi_hash).hexdigest()
    return combined_hash


def _remove_last_suffix(s: str) -> str:
    """Remove any suffix after the last underscore from a string."""
    last_underscore_index = s.rfind("_")
    if last_underscore_index != -1:
        return s[:last_underscore_index]
    return s


def _deduplicate_antenna_patterns(
    patterns: List[AntennaPattern],
) -> Result[Tuple[List[str], List[AntennaPattern]]]:
    """Deduplicate antenna patterns based on complex amplitude lists.

    Returns:
        Tuple[List[str], List[AntennaPattern]]: A tuple containing:
            - A list of deduplicated AntennaPattern names where each element is
              the name the first unique pattern in the original `patterns` list.
            - A list of unique AntennaPattern objects.
    """
    unique_pattern_hash: Dict[str, str] = {}
    deduplicated_pattern_names: List[str] = []
    unique_patterns: List[AntennaPattern] = []

    try:
        for pattern in patterns:
            pattern_hash = _hash_pattern_complex_lists(
                pattern.ampls_theta_complex, pattern.ampls_phi_complex
            )

            if pattern_hash not in unique_pattern_hash:
                unique_pattern_hash[pattern_hash] = pattern.name
                unique_patterns.append(pattern)
                deduplicated_pattern_names.append(pattern.name)
            else:
                # Get the name of the first unique pattern and append it to the list.
                deduplicated_pattern_names.append(unique_pattern_hash[pattern_hash])

        if len(unique_patterns) == 1:
            # Remove the suffix from the single unique pattern, in which case
            # the original name will be like `panel_4TR_1`
            # and the simplified name will be `panel_4TR`.
            simplified_name = _remove_last_suffix(unique_patterns[0].name)
            unique_patterns[0].name = simplified_name
            for i, _ in enumerate(deduplicated_pattern_names):
                # Replace the pattern name with the simplified name.
                deduplicated_pattern_names[i] = simplified_name

        return Success((deduplicated_pattern_names, unique_patterns))
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to deduplicate antenna patterns: {e}")
        return Failure(-1)


def _validate_file(
    patterns: List[AntennaPattern],
    panel_parameters: Optional[PanelPrim],
    file_path: str,
    import_type: ImportType,
) -> None:
    num_antennas = (
        len(panel_parameters.antenna_names) if panel_parameters else len(patterns)
    )
    if num_antennas == 0:
        raise ValueError(f"No antenna elements were found from the file {file_path}")
    if panel_parameters:
        if (
            num_antennas
            != panel_parameters.num_loc_antenna_horz
            * panel_parameters.num_loc_antenna_vert
            * (2 if panel_parameters.dual_polarized else 1)
        ):
            raise ValueError(
                f"Number of antenna elements found ({num_antennas}) and "
                f"horizontal ({panel_parameters.num_loc_antenna_horz}), "
                f"vertical ({panel_parameters.num_loc_antenna_vert}) and "
                f"polarizations ({panel_parameters.dual_polarized}) "
                f"from the antenna panel file {file_path} do not match."
            )
        if not all(
            f == panel_parameters.frequencies[0] for f in panel_parameters.frequencies
        ):
            raise ValueError(
                f"All antennas should have the same frequency, "
                f"but got {panel_parameters.frequencies}."
            )
    elif num_antennas != 1:
        raise ValueError(
            f"Only one pattern is allowed in the pattern file {file_path}, "
            f"but received {num_antennas} patterns."
        )
    if import_type == ImportType.PANEL and not panel_parameters:
        raise ValueError(
            f'Error: panel parameters are missing from file "{file_path}" for panel file import.'
        )
    if import_type == ImportType.ELEMENT and panel_parameters:
        panel_dict = panel_parameters.__dict__
        # Remove the thetas and phis fields from the error message since they can grow large.
        del panel_dict["thetas"]
        del panel_dict["phis"]
        raise ValueError(
            f'Error: unexpected panel parameters found in "{file_path}" '
            f"for a single pattern import. Please remove them.\n\n"
            f"Panel parameters: {panel_dict}"
        )


@dataclass
class LoadAntennaPatternsResult:
    """Result of loading antenna patterns."""

    patterns: List[AntennaPattern]
    panel_parameters: Optional[PanelPrim]


def _load_antenna_patterns(  # pylint: disable=too-many-return-statements
    file_path: str, import_type: ImportType
) -> Result[LoadAntennaPatternsResult]:
    """Load the antenna pattern from a CSV or FFD file.

    Loads into a list of AntennaPatterns and optional panel parameters.

    Args:
        file_path (str): The path to the CSV or FFD file containing the antenna pattern data.
        import_type (ImportType): The purpose of the file import.

    Returns:
        A tuple where the first item is list of AntennaPatterns and the second item is an
        optional PanelParameters if the panel paramters are found in the file
        (determined by the line "#[Antenna panel parameters]").
    """
    append_row = False
    delimiter = "," if file_path.endswith(".csv") else " "
    required_header = ",".join(_AMPLE_HEADERS)

    lines = read_file_content(file_path)
    match _parse_metadata(lines):
        case Success(value=res_parse_metadata):
            pass
        case Failure(code=_):
            return Failure(-1)

    thetas = res_parse_metadata.thetas
    phis = res_parse_metadata.phis
    panel_parameters = res_parse_metadata.panel_parameters

    num_thetas, num_phis = len(thetas), len(phis)
    if num_thetas == 0 or num_phis == 0:
        logging.error(
            f"Missing thetas or phis parameters. Received {num_thetas} thetas and {num_phis} phis."
        )
        return Failure(-1)

    match _get_header_info(lines):
        case Success(value=header_info):
            pass
        case Failure(code=c):
            logging.error(
                f'Required header "{required_header}" is missing '
                f"from the antenna pattern file {file_path}."
            )
            return Failure(c)

    match _parse_antenna_patterns(
        lines,
        thetas,
        phis,
        append_row,
        header_info,
        delimiter,
        file_path,
        panel_parameters,
    ):
        case Success(value=antenna_patterns):
            pass
        case Failure(code=c):
            return Failure(c)

    if len(antenna_patterns) > 1:
        match _deduplicate_antenna_patterns(antenna_patterns):
            case Success(value=(deduplicated_pattern_names, unique_patterns)):
                if len(unique_patterns) != len(antenna_patterns):
                    if panel_parameters:
                        panel_parameters.antenna_names = deduplicated_pattern_names
                    antenna_patterns = unique_patterns
            case Failure(code=c):
                return Failure(c)

    try:
        _validate_file(antenna_patterns, panel_parameters, file_path, import_type)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to validate antenna patterns: {exc}")
        return Failure(-1)

    return Success(
        LoadAntennaPatternsResult(
            patterns=antenna_patterns, panel_parameters=panel_parameters
        )
    )


class AntennaParseResult(BaseModel):  # type: ignore[explicit-any]
    """Container for the antenna prims.

    patterns: A dictionary of customized patterns, indexed by the pattern name.
    panels: A dictionary of panels, indexed by the panel id.
    """

    patterns: Dict[str, AntennaPattern] = Field(default_factory=dict)
    panels: Dict[int, PanelPrim] = Field(default_factory=dict)


def _extract_patterns_from_antenna_names(  # noqa: C901
    apr: AntennaParseResult,
) -> Result[None]:
    extracted_patterns: Set[str] = set(built_in_patterns() + list(apr.patterns.keys()))
    parsed_pattern_files: Dict[str, str] = {}

    for panel_prim in apr.panels.values():
        for idx_element, antenna_name in enumerate(panel_prim.antenna_names):
            if not antenna_name.endswith(".csv") and not antenna_name.endswith(".ffd"):
                if antenna_name not in extracted_patterns:
                    logging.error(
                        f"Pattern {antenna_name} is not a built-in pattern and"
                        " is not a file path ending with .csv or .ffd."
                    )
                    return Failure(-1)
                continue

            if antenna_name in parsed_pattern_files:
                panel_prim.antenna_names[idx_element] = parsed_pattern_files[
                    antenna_name
                ]
                continue

            match _load_antenna_patterns(antenna_name, ImportType.ELEMENT):
                case Success(value=panel_and_pattern):
                    pass
                case Failure(code=c):
                    return Failure(c)

            if not panel_and_pattern.patterns:
                logging.error(
                    f"Load per-element pattern {antenna_name} results in empty patterns."
                )
                return Failure(-1)
            if len(panel_and_pattern.patterns) > 1:
                logging.error(
                    f"Load per-element pattern {antenna_name} results in multiple patterns."
                )
                return Failure(-1)

            new_pattern = panel_and_pattern.patterns[0]  # pattern extracted from file

            # Handle name collision
            if new_pattern.name in apr.patterns:
                existing_pattern = apr.patterns[new_pattern.name]
                new_hash = _hash_pattern_complex_lists(
                    new_pattern.ampls_theta_complex, new_pattern.ampls_phi_complex
                )
                existing_hash = _hash_pattern_complex_lists(
                    existing_pattern.ampls_theta_complex,
                    existing_pattern.ampls_phi_complex,
                )

                if new_hash != existing_hash:
                    # Rename
                    cnt = 2
                    base_name = new_pattern.name
                    while f"{base_name}_{cnt}" in apr.patterns:
                        cnt += 1
                    new_pattern.name = f"{base_name}_{cnt}"

            parsed_pattern_files[antenna_name] = (
                new_pattern.name
            )  # cache the pattern name
            panel_prim.antenna_names[idx_element] = (
                new_pattern.name
            )  # update the panel antenna names
            apr.patterns[new_pattern.name] = new_pattern
    return Success(None)


def _initialize_panel_pattern_dict(
    cfg_panel: SimConfigPanel,
) -> Result[AntennaParseResult]:
    apr = AntennaParseResult()
    # Create Panels
    for add_cfg in cfg_panel.add:
        panel_prim: Optional[PanelPrim] = None

        if (
            not add_cfg.panel_file
        ):  # no custommized panel file -> create from asset and update
            match create_prim_from_asset_file(PanelPrim, cfg_panel.default):
                case Success(value=panel_prim):
                    pass
                case Failure(code=c):
                    return Failure(c)
        else:  # load from custommized panel file
            match _load_antenna_patterns(add_cfg.panel_file, ImportType.PANEL):
                case Success(
                    value=LoadAntennaPatternsResult(
                        patterns=antenna_patterns, panel_parameters=panel_prim
                    )
                ):
                    for pattern in antenna_patterns:
                        if pattern.name in apr.patterns:
                            logging.warning(f"Pattern {pattern.name} already exists.")
                        apr.patterns[pattern.name] = pattern
                case Failure(code=c):
                    logging.error(
                        "Unexpected return pattern from _load_antenna_patterns."
                    )
                    return Failure(c)

        if not panel_prim:
            logging.error(f"Failed to create or load panel from {add_cfg.panel_file}.")
            return Failure(-1)
        panel_prim.id = add_cfg.id
        apr.panels[add_cfg.id] = panel_prim
    return Success(apr)


def _validate_panel_prim(
    panel_prim: PanelPrim, patterns: Dict[str, AntennaPattern]
) -> bool:
    """Validate the panel prim."""
    try:
        # validate the panel id
        if panel_prim.id <= 0:
            logging.error(f"Panel id {panel_prim.id} is not valid.")
            return False
        # Validate the size of the antenna names
        n_elements_expected = (
            panel_prim.num_loc_antenna_horz
            * panel_prim.num_loc_antenna_vert
            * (2 if panel_prim.dual_polarized else 1)
        )
        n_elements_true = len(panel_prim.antenna_names)
        if n_elements_expected != n_elements_true:
            logging.error(
                f"Panel {panel_prim.id} has {n_elements_true} antenna names "
                f"but expected {n_elements_expected} from \n"
                f"num_loc_antenna_horz: {panel_prim.num_loc_antenna_horz}, \n"
                f"num_loc_antenna_vert: {panel_prim.num_loc_antenna_vert}, \n"
                f"dual_polarized: {panel_prim.dual_polarized}."
            )
            return False

        # Validate all pattern in this panel are consistent with the panel thetas and phis
        len_panel_thetas = len(panel_prim.thetas)
        len_panel_phis = len(panel_prim.phis)
        built_in_patterns_set = set(built_in_patterns())

        for pattern_name in panel_prim.antenna_names:
            # Only check thetas and phis, since ampl must have the same size as thetas and phis
            if pattern_name in built_in_patterns_set:
                continue
            pattern = patterns[pattern_name]

            # Check length first
            len_pattern_thetas = len(pattern.thetas)
            len_pattern_phis = len(pattern.phis)
            if (
                len_pattern_thetas != len_panel_thetas
                or len_pattern_phis != len_panel_phis
            ):
                logging.error(
                    f"Wrong sizes of pattern {pattern_name} from panel {panel_prim.id}: "
                    f"pattern: len_thetas ({len_pattern_thetas}), len_phis ({len_pattern_phis}). "
                    f"panel: len_thetas ({len_panel_thetas}), len_phis ({len_panel_phis})."
                )
                return False

            # Check content consistency
            if not np.allclose(panel_prim.thetas, pattern.thetas) or not np.allclose(
                panel_prim.phis, pattern.phis
            ):
                logging.error(
                    f"Inconsistent theta/phi grid values for panel {panel_prim.id}. "
                    f"Pattern {pattern_name} differs from reference."
                )
                return False
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to validate panel {panel_prim.id}: {e}")
        return False
    return True


def _post_process_panel_prim(apr: AntennaParseResult) -> Result[None]:
    """Post-process the panel prim."""
    for panel_prim in apr.panels.values():
        try:
            # Augment to expected size if antenna_names is a singleton
            n_elements_expected = (
                panel_prim.num_loc_antenna_horz
                * panel_prim.num_loc_antenna_vert
                * (2 if panel_prim.dual_polarized else 1)
            )
            n_elements_true = len(panel_prim.antenna_names)
            if n_elements_expected != n_elements_true and n_elements_true == 1:
                panel_prim.antenna_names = [
                    panel_prim.antenna_names[0]
                ] * n_elements_expected
                logging.warning(
                    f"Panel {panel_prim.id} has 1 antenna name, "
                    f"but expected {n_elements_expected}. "
                    "Auto-scaled to the expected size."
                )

            # reset panel thetas/phis if customized pattern exists
            # Set the panel thetas/phis to the first customized pattern's thetas/phis
            built_in_patterns_set = set(built_in_patterns())
            for pattern_name in panel_prim.antenna_names:
                if pattern_name in built_in_patterns_set:
                    continue
                pattern = apr.patterns[pattern_name]
                panel_prim.thetas = pattern.thetas
                panel_prim.phis = pattern.phis
                break

            # Legacy behavior: panels always carry a theta/phi grid, even when all
            # elements are built-in patterns. If the panel still has no grid after
            # custom-pattern reconciliation, fill it with the legacy defaults.
            if not panel_prim.thetas:
                panel_prim.thetas = list(_DEFAULT_THETAS_RADS)
            if not panel_prim.phis:
                panel_prim.phis = list(_DEFAULT_PHIS_RADS)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Failed to post-process panel {panel_prim.id}: {e}")
            return Failure(-1)
    return Success(None)


def _validate_panel_freqs(panels: Dict[int, PanelPrim]) -> bool:
    """Validate the panel frequencies."""
    if len(panels) == 0:
        logging.error("At least one panel is required.")
        return False
    if len(panels) == 1:
        logging.warning("Only one panel added, skipping frequency validation.")
        return True
    first_panel_prim = next(iter(panels.values()))
    first_panel_id = first_panel_prim.id
    for panel_prim in panels.values():
        if panel_prim.reference_freq_mhz != first_panel_prim.reference_freq_mhz:
            logging.error(
                f"Inconsistent reference frequency. "
                f"Panel {panel_prim.id}: {panel_prim.reference_freq_mhz} MHz, "
                f"panel {first_panel_id}: {first_panel_prim.reference_freq_mhz} MHz."
            )
            return False
    return True


def deploy_antennas_and_patterns(  # pylint: disable=too-many-return-statements
    cfg_panel: SimConfigPanel,
) -> Result[AntennaParseResult]:
    """Deploy the antenna panels and patterns from the SimConfigPanel.

    Args:
        cfg_panel: The SimConfigPanel to deploy the antenna panels and patterns.

    Returns:
        Success with a dictionary of PanelPrims, indexed by the panel id, or Failure on error.
    """
    # Initialize panel pattern dict
    match _initialize_panel_pattern_dict(cfg_panel):
        case Success(value=apr):
            pass
        case Failure(code=c):
            return Failure(c)

    # Update Panels
    match update_prims_from_update_groups(
        cast(Dict[UpdateId, PanelPrim], apr.panels), cfg_panel.update
    ):
        case Success():
            pass
        case Failure(code=c):
            return Failure(c)

    # Generate patterns from antenna_names
    # PanelPrim.antenna_names might contain pattern file paths, parse them to res
    match _extract_patterns_from_antenna_names(apr):
        case Success():
            pass
        case Failure(code=c):
            return Failure(c)

    # Post-process panels
    match _post_process_panel_prim(apr):
        case Success():
            pass
        case Failure(code=c):
            return Failure(c)

    # Validate all panels
    for panel_prim in apr.panels.values():
        if not _validate_panel_prim(panel_prim, apr.patterns):
            return Failure(-1)
    if not _validate_panel_freqs(apr.panels):
        return Failure(-1)

    return Success(apr)

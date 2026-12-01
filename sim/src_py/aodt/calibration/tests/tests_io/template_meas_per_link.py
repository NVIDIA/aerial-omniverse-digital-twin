# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Per-link measurement CSV templates under tests/template_files/meas/.

Use this module to build MeasurementLink lists for I/O tests
instead of duplicating filenames (including the RU2/UE2 filename with a space).
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

from aodt.calibration.models import MeasurementLink

_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_MEAS_DIR = os.path.normpath(os.path.join(_DIR, "..", "template_files", "meas"))

_MEAS_TEMPLATE_FILES: Tuple[Tuple[Tuple[int, int], str], ...] = (
    ((1, 1), "meas_power_template_ru1_ue1.csv"),
    ((1, 2), "meas_power_template_ru1_ue2.csv"),
    ((2, 1), "meas_power_template_ru2_ue1.csv"),
    ((2, 2), "meas_power_template_ru2_ue2 .csv"),
)


def meas_template_abspath(filename: str) -> str:
    """Return an absolute path for a measurement template file."""
    return os.path.join(TEMPLATE_MEAS_DIR, filename)


def path_for_pair(ru_id: int, ue_id: int) -> str:
    """Return the template path for an RU/UE pair."""
    for (r, u), fn in _MEAS_TEMPLATE_FILES:
        if r == ru_id and u == ue_id:
            return meas_template_abspath(fn)
    raise KeyError(f"no template for RU={ru_id}, UE={ue_id}")


def per_link_template_paths_by_label() -> Dict[str, str]:
    """Keys like '(1,1)' -> absolute path."""
    return {
        f"({r},{u})": meas_template_abspath(fn) for (r, u), fn in _MEAS_TEMPLATE_FILES
    }


def first_pair_template_path() -> str:
    """Path for (RU=1, UE=1); default single-pair template."""
    return meas_template_abspath(_MEAS_TEMPLATE_FILES[0][1])


def build_per_link_measurement_list() -> list[MeasurementLink]:
    """All four (RU, UE) template links as MeasurementLink entries."""
    return [
        MeasurementLink(ru_id=r, ue_id=u, measurement_file=meas_template_abspath(fn))
        for (r, u), fn in _MEAS_TEMPLATE_FILES
    ]


def measurement_list_single_pair_ru1_ue1() -> list[MeasurementLink]:
    """Single-link list using only the (1,1) template file."""
    return [
        MeasurementLink(ru_id=1, ue_id=1, measurement_file=first_pair_template_path())
    ]


def all_templates_exist() -> bool:
    """Return whether all measurement template files are present."""
    for _, fn in _MEAS_TEMPLATE_FILES:
        if not os.path.isfile(meas_template_abspath(fn)):
            return False
    return True

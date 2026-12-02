# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Calibrated bundle layout: where each calibrated artifact lives.

This is the single source of truth for the ``Calibrated/`` tree the run
stages and publishes. The pipeline returns records (``CalibrationOutputs``);
only this side knows that a bundle, a folder or a file exists.

It is deliberately a leaf module — no adapter imports — so both the
writers (``aodt.calibration.adapters.output_materials``,
``aodt.calibration.export.output_writer``) and the config merge
(``aodt.calibration.sim_config_merge``) can address the same layout
without an import cycle.
"""

import json
import logging
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from aodt.calibration.cal_records import CalibrationParams


class CalibratedOutputTarget(Enum):
    """Supported calibrated output file targets."""

    MATERIAL_DEF = "MATERIAL_DEF"
    MATERIAL_ASSIGN = "MATERIAL_ASSIGN"
    VEGETATION_MATERIAL_DEF = "VEGETATION_MATERIAL_DEF"
    VEGETATION_MATERIAL_ASSIGN = "VEGETATION_MATERIAL_ASSIGN"
    CODEBOOK = "CODEBOOK"


def _calibrated_root_path(folder_key: str | Path) -> Path:
    """Return the calibrated bundle root, ``Calibrated/`` under the folder."""
    return Path(folder_key) / "Calibrated"


def derive_calibrated_file_path(
    target: CalibratedOutputTarget,
    folder_key: str | Path,
    entity_id: int | None = None,
) -> str:
    """Derive a calibrated output file path from the bundle root."""
    shared_dir = _calibrated_root_path(folder_key)
    material_dir = shared_dir / "Assets" / "Materials"
    vegetation_dir = shared_dir / "Assets" / "Vegetation"
    codebook_dir = shared_dir / "Codebooks"

    if target is CalibratedOutputTarget.MATERIAL_DEF:
        return str(material_dir / "materials_calibrated.json")
    if target is CalibratedOutputTarget.MATERIAL_ASSIGN:
        return str(material_dir / "association.json")
    if target is CalibratedOutputTarget.VEGETATION_MATERIAL_DEF:
        return str(vegetation_dir / "veg_materials_calibrated.json")
    if target is CalibratedOutputTarget.VEGETATION_MATERIAL_ASSIGN:
        return str(vegetation_dir / "association.json")
    if target is CalibratedOutputTarget.CODEBOOK:
        if entity_id is None:
            raise ValueError(
                "entity_id is required for codebook calibrated output paths"
            )
        return str(codebook_dir / f"RU_{entity_id}_codebook.csv")

    raise ValueError(f"Invalid calibrated output target: {target!r}")


def resolve_staging_dir(
    calib_params: "CalibrationParams",
    export_name: str,
) -> Optional[str]:
    """Read the run's local staging directory, warning when absent.

    Args:
        calib_params: Params the staging directory is read from.
        export_name: What the caller is exporting, named in the warning.

    Returns:
        The staging directory, or ``None`` (logged) when the params carry
        none.
    """
    staging_dir = str(calib_params.export.local_staging_dir or "")
    if not staging_dir:
        logging.warning(
            "%s: no staging directory on the params -- skipping write",
            export_name,
        )
        return None
    return staging_dir


def write_json(path: Path, document: object) -> None:
    """Serialize one document into the staging tree, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")

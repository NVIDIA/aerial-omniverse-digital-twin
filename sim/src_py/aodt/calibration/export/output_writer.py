# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persist the calibrated output records assembled at the seam.

The calibration core ends at trained state; the seam packs it via
``output_records`` into ``CalibrationOutputs``, and this module renders them
into the staging tree the S3 publish step uploads (layout: ``output_paths``).

- ``Calibrated/Assets/Materials|Vegetation/*.json`` — material/vegetation
  definitions and associations (``adapters.output.output_materials``),
- ``Calibrated/UE_gpx/*.gpx`` — UE trajectories recombined with the input
  mobility route (``adapters.output.gpx``),
- ``Calibrated/Codebooks/RU_*_codebook.csv`` — per-RU beamforming codebooks
  (``adapters.output.output_codebooks``).
"""

# The seam logs with %-style arguments; the shared .pylintrc checks {}-style.

import logging
from datetime import datetime
from typing import Dict, List, Optional

from mobility_model.utils import CoordinateTransformer
from aodt.calibration.adapters.gpx import build_gpx_trajectory_writer
from aodt.calibration.adapters.output_codebooks import build_codebook_writer
from aodt.calibration.adapters.output_materials import (
    build_materials_output_writer,
)
from aodt.mobility import ReadOnlyUserVec  # type: ignore[attr-defined]
from aodt.calibration.cal_records import CalibrationParams
from aodt.calibration.export.output_records import CalibrationOutputs

__all__ = ["write_calibration_outputs"]


def _log_written_summary(
    calib_params: CalibrationParams,
    written: Dict[str, List[str]],
) -> None:
    """Log what was staged and where it will be published."""
    total = sum(len(files) for files in written.values())
    if total == 0:
        logging.info("Calibrated outputs: nothing to write for this run")
        return

    display_root = str(calib_params.export.output_display_root or "")
    if not display_root:
        display_root = str(calib_params.export.local_staging_dir or "")

    logging.info("=" * 80)
    logging.info("CALIBRATED OUTPUTS (%s)", display_root)
    logging.info("=" * 80)
    for group, files in written.items():
        if not files:
            continue
        logging.info("  [%s]", group)
        for path in files:
            logging.info("    %s", path)
    logging.info("=" * 80)


def write_calibration_outputs(
    outputs: Optional[CalibrationOutputs],
    calib_params: CalibrationParams,
    mobility_users: Optional["ReadOnlyUserVec"],
    transformer: Optional[CoordinateTransformer],
    ue_gpx_times: Optional[Dict[int, List[datetime]]] = None,
) -> Dict[str, List[str]]:
    """Render and stage every calibrated category the run returned.

    ``None`` outputs (failed run, or a mode with no calibrated bundle)
    writes nothing. ``outputs`` = the assembled records; ``calib_params`` =
    the staging directory and publish target; ``mobility_users``,
    ``transformer`` and ``ue_gpx_times`` (input GPX timestamps per UE) =
    the GPX inputs. Returns artifact paths grouped by
    ``assets``/``association``/``gpx``/``beamforming``.
    """
    written: Dict[str, List[str]] = {
        "assets": [],
        "gpx": [],
        "beamforming": [],
        "association": [],
    }
    if outputs is None:
        return written

    try:
        if outputs.materials is not None or outputs.vegetation is not None:
            asset_writer = build_materials_output_writer(calib_params)
            asset_paths = asset_writer(outputs.materials, outputs.vegetation) or []
            written["assets"].extend(asset_paths)
            written["association"].extend(
                path for path in asset_paths if "association.json" in path
            )

        # Gated on the run's request, not on record count: an active-UEs run
        # with no learned records still renders the input trajectories.
        if outputs.ue_trajectories_active:
            gpx_writer = build_gpx_trajectory_writer(
                mobility_users,
                transformer,
                calib_params,
                ue_gpx_times,
            )
            written["gpx"].extend(gpx_writer(outputs.ue_trajectories) or [])
        else:
            logging.debug(
                "write_calibration_outputs: UEs inactive; skipping GPX export"
            )

        codebook_writer = build_codebook_writer(calib_params)
        written["beamforming"].extend(codebook_writer(outputs.codebooks) or [])
    except Exception as exc:
        # A failed write invalidates the whole run: a partial calibrated
        # bundle is not something the seam stages and publishes as if
        # complete, so this re-raises instead of logging and carrying on.
        logging.error("❌ Failed to write calibrated outputs: %s", exc)
        raise RuntimeError(f"Failed to write calibrated outputs: {exc}") from exc

    _log_written_summary(calib_params, written)
    return written

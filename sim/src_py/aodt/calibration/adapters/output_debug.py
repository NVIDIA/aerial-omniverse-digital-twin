# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writes calibration's diagnostic and control artifacts.

Renders RSRP series and failure records into the run's staging tree at
fixed names and locations.
"""

# The seam logs with %-style arguments; the shared .pylintrc checks {}-style.

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from aodt.calibration.adapters.output_upload import upload_calibration_output_to_s3
from aodt.calibration.beamforming_utils import _beam_name
from aodt.calibration.cal_records import CalibrationParams, DebugOutputWriter, JsonValue
from aodt.calibration.export.output_paths import resolve_staging_dir, write_json
from aodt.calibration import (  # type: ignore[attr-defined]
    ControlOutput,
    DebugOutput,
    RsrpSeries,
    calibration_total_epochs,
    trace_truncation_policy,
)

#: Staging layout the timeseries artifacts keep; the plotting commands the core
#: prints point at the same subfolder, so the two must agree.
_TIMESERIES_SUBDIR = "timeseries"

_INTERRUPT_FILENAME = "interrupt_record.json"

__all__ = ["build_debug_output_writer"]


def _rsrp_entry(
    series: RsrpSeries, beam_ids: Optional[Sequence[int]]
) -> Dict[str, JsonValue]:
    """Render one RU/UE/beam series as its JSON object.

    The record carries beam slots; ``beam_ids`` renders them as the campaign's
    beam ids, as the measurement files name them. A record without a beam
    (null or negative entry) keeps its value. ``beam_indices`` collapses to
    null for a record that carries no beams: the extractor drops the column
    rather than emit a run of nulls.

    ``indoor`` marks, per sample, a UE that was not compared at that time. A
    consumer comparing the two curves leaves those samples out. It is
    an added key: a reader of the four original keys parses the document
    unchanged.
    """
    return {
        "time_indices": list(series.time_indices),
        "target_rsrp": list(series.target_rsrp_dbm),
        "predicted_rsrp": list(series.predicted_rsrp_dbm),
        "beam_indices": (
            [
                slot if slot is None or slot < 0 else _beam_name(slot, beam_ids)
                for slot in series.beam_indices
            ]
            if series.beam_indices
            else None
        ),
        "indoor": list(series.indoor),
    }


def _rsrp_document(
    series: List[RsrpSeries],
    control: ControlOutput,
    beam_ids: Optional[Sequence[int]],
) -> Dict[str, JsonValue]:
    """Render the RSRP-versus-time document consumers already parse.

    ``metadata.truncation_policy`` names the per-pair path-cap ranking the
    calibration trace was forced to use. The simulation of the same scene keeps
    the policy the scene configures.
    """
    return {
        "metadata": {
            "active_groups": list(control.active_groups),
            "current_epoch": control.epochs_run,
            "truncation_policy": trace_truncation_policy(),
        },
        "rsrp_data": {
            str((entry.ue_id, entry.ru_id, entry.pair_idx)): _rsrp_entry(
                entry, beam_ids
            )
            for entry in series
        },
    }


def _write_rsrp_series(
    debug: DebugOutput,
    control: ControlOutput,
    staging_root: Path,
    beam_ids: Optional[Sequence[int]],
) -> Optional[str]:
    """Write the RSRP timeseries JSON, or nothing when no series were built."""
    series = debug.diagnostics.rsrp_series
    if not series:
        return None

    out_file = staging_root / _TIMESERIES_SUBDIR / "rsrp_vs_time_data.json"
    write_json(out_file, _rsrp_document(series, control, beam_ids))
    logging.info(f"RSRP JSON saved: {out_file}")
    return str(out_file)


def _write_interrupt_record(
    control: ControlOutput,
    staging_root: Path,
) -> Optional[str]:
    """Write the interrupt record, or nothing when the run was not cut short."""
    interrupt = control.interrupt
    if interrupt is None:
        return None

    out_file = staging_root / _INTERRUPT_FILENAME
    write_json(
        out_file,
        {
            "interrupted_at_epoch": interrupt.epoch,
            # Epoch budget is config, not outcome, so it comes from the
            # declared schedule rather than the control record.
            "total_epochs": int(calibration_total_epochs()),
            "reason": interrupt.reason,
            "loss": control.loss,
            "timestamp": interrupt.timestamp,
        },
    )
    logging.info(f"Interrupt record saved: {out_file}")
    return str(out_file)


def _publish_checkpoint(
    calib_params: CalibrationParams,
    staging_dir: str,
) -> None:
    """Pushes the staging tree after a checkpoint's diagnostics were written.

    Best effort: a failed push is reported and the run continues.
    """
    s3_cfg = calib_params.export.calibration_s3_config
    if s3_cfg is None:
        return

    s3_conn = calib_params.export.s3_access
    logging.info(
        "📤 Uploading RSRP timeseries outputs to %s ...",
        s3_cfg.folder_key,
    )
    # Mid-run checkpoint: merge into the prefix, never prune. The debug
    # staging lacks the calibrated tree, so pruning here would delete the
    # previously published output; only the final publish prunes.
    if (
        upload_calibration_output_to_s3(
            staging_dir, s3_cfg, s3_conn=s3_conn, prune=False
        )
        != 0
    ):
        logging.error("❌ RSRP timeseries S3 upload failed")


def build_debug_output_writer(
    calib_params: CalibrationParams,
) -> DebugOutputWriter:
    """Build the debug artifact writer carried on ``CalibrationParams``.

    Persists whichever records have an artifact today (RSRP timeseries,
    interrupt record) and publishes them; a failed push is logged, not fatal.
    """

    def _write(
        debug: DebugOutput,
        control: ControlOutput,
        beam_ids: Optional[Sequence[int]] = None,
    ) -> Optional[List[str]]:
        staging_dir = resolve_staging_dir(calib_params, "Debug output export")
        if staging_dir is None:
            return None

        staging_root = Path(staging_dir)
        written = [
            name
            for name in (
                _write_rsrp_series(debug, control, staging_root, beam_ids),
                _write_interrupt_record(control, staging_root),
            )
            if name is not None
        ]

        if written:
            _publish_checkpoint(calib_params, staging_dir)

        return written

    return _write

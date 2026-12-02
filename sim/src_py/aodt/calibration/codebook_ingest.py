# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Codebook ingestion: ``cal.beams.codebook`` locks the RU beams of the run.

Two functions, both pure with respect to the run:

* :func:`load_locked_codebook` reads one RU codebook CSV and validates it
  against the RU panel (elements, spacing, carrier, polarization). Returns the
  complex weights ``[B, H*V]`` in file order plus the ``Beam_idx -> slot`` map.
  Weights are used as given and must each have magnitude 1 (phase-only); the
  angle columns are indicative only and never read.
* :func:`scan_beam_ids` reads the beam-index column of every measurement file
  once and returns, per RU (the ``cal.measurements`` entry's ``ru_id``), how
  often each beam id occurs (``-1`` = no beam).
  The caller decides from it whether the codebook applies at all, which ids
  are unknown to the codebook, and how many rows carry no beam.
* The id-to-slot map is applied in memory at measurement parse time
  (``to_measured_links``); the files on disk are never rewritten. Ids the
  codebook lacks stop the run at the scan, and so does a measured row whose
  beam cell is empty or non-numeric in a beamed file (R9).

Rules: R1 field validation, R5 one panel and one carrier for every RU,
R6 single frequency, R7 polarization and port rolls match the panel and a dual-polarized
codebook carries the same weight on both ports of every element (the locked
rows are the spatial ``[B, H*V]`` half, the ports ride the solver's port
axis), R11 angles indicative, R12 weights as given with magnitude 1, R13 ids
remapped to slots, R14 no 1x1 panel.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import pandas as pd
import torch

from aodt.calibration.adapters.measurements import detect_csv_columns, parse_csv
from aodt.calibration.adapters.output_codebooks import parse_codebook_csv_with_weights
from aodt.calibration.models import MeasurementLink

_SPACING_REL_TOL = 1e-3
_FREQUENCY_REL_TOL = 1e-6
_WEIGHT_MAGNITUDE_TOL = 1e-2
_PORT_MATCH_TOL = 1e-6
_ROLL_TOL_DEG = 1e-3

__all__ = ["load_locked_codebook", "scan_beam_ids"]


def _panel_signature(  # type: ignore[explicit-any]
    panel: Any,
) -> Tuple[int, int, bool, float, float, float]:
    """Geometry and carrier of one RU panel, the fields a codebook must match.

    The port rolls are not part of it: RUs that learned different rolls share
    one codebook, each panel supplying its own rolls.
    """
    return (
        int(panel.num_loc_antenna_horz),
        int(panel.num_loc_antenna_vert),
        bool(panel.dual_polarized),
        float(panel.antenna_spacing_horz_mm),
        float(panel.antenna_spacing_vert_mm),
        float(panel.reference_freq_mhz),
    )


def _panel_rolls_deg(panel: Any) -> Tuple[float, float]:  # type: ignore[explicit-any]
    """Return the two port rolls of one RU panel, in degrees."""
    return (
        math.degrees(float(panel.antenna_roll_angle_first_polz_rad)),
        math.degrees(float(panel.antenna_roll_angle_second_polz_rad)),
    )


def _check_roll(
    codebook_deg: Tuple[float, float],
    panel_deg: Tuple[float, float],
    dual_pol: bool,
    path: str,
) -> None:
    """Log a codebook header roll that differs from the panel's, modulo 360 deg.

    The panel's rolls apply to the weights either way: the header roll is a
    label. A port whose header key is absent (NaN) is not compared. A
    single-polarized panel compares the first port only.
    """
    ports = 2 if dual_pol else 1
    if any(
        not math.isnan(cb) and abs((cb - panel + 180.0) % 360.0 - 180.0) > _ROLL_TOL_DEG
        for cb, panel in list(zip(codebook_deg, panel_deg))[:ports]
    ):
        logging.warning(
            f"[ROLL_MISMATCH] codebook {Path(path).name}: header roll "
            f"{codebook_deg[0]:g}/{codebook_deg[1]:g} deg differs from the panel's "
            f"{panel_deg[0]:g}/{panel_deg[1]:g} deg. The panel's rolls apply. Set "
            "RollAngleFirstPolarization and RollAngleSecondPolarization in the "
            "codebook header to the panel's antenna_roll_angle_first_polz_degree "
            "and antenna_roll_angle_second_polz_degree, or remove the two keys."
        )


def _check_rolls_against_panels(  # type: ignore[explicit-any]
    codebook: Any,
    panels: Sequence[Any],
    ru_panel_ids: Sequence[int],
    dual_pol: bool,
    path: str,
) -> None:
    """Compare the codebook header rolls with every distinct RU panel roll pair."""
    for panel_rolls in sorted({_panel_rolls_deg(panels[p]) for p in ru_panel_ids}):
        _check_roll(
            (codebook.roll_pol1_deg, codebook.roll_pol2_deg),
            panel_rolls,
            dual_pol,
            path,
        )


def _check(cond: bool, field: str, expected: object, got: object, path: str) -> None:
    if not cond:
        raise ValueError(
            f"codebook {path}: {field} mismatch, codebook={got!r} panel={expected!r}"
        )


def _check_frequency(codebook_hz: float, carrier_mhz: float, path: str) -> None:
    """Refuse a codebook whose Frequency_Hz is not the RU carrier.

    The RU carrier equals every panel reference frequency (the
    [FREQ_MISMATCH] pre-flight), so the panel's frequency is the carrier.
    """
    if not math.isclose(codebook_hz, carrier_mhz * 1e6, rel_tol=_FREQUENCY_REL_TOL):
        raise ValueError(
            f"[FREQ_MISMATCH] codebook {path} Frequency_Hz={codebook_hz:.1f}, "
            f"RU carrier and panel reference_freq_mhz={carrier_mhz:.6f} MHz"
        )


def load_locked_codebook(  # type: ignore[explicit-any]
    path: str,
    panels: Sequence[Any],
    ru_panel_ids: Iterable[int],
) -> Tuple[torch.Tensor, Dict[int, int]]:
    """Parse and validate one RU codebook against the RUs' shared panel.

    Args:
        path: Resolved local path of the codebook CSV.
        panels: The scene's antenna panels (``StartSimResult.panels``).
        ru_panel_ids: ``TXInfo.panel_id`` of every RU, an index into ``panels``.

    Returns:
        ``(weights, id_to_slot)``: complex64 ``[B, H*V]`` in file order and the
        ``Beam_idx -> row`` map.

    Raises:
        ValueError: any rule R1, R5, R6, R7, R14 violated; the message names
            the field and both values. ``[CODEBOOK_NOT_FOUND]`` when the CSV
            does not exist. ``[CODEBOOK_WEIGHT_MAGNITUDE]`` when a weight is
            not of magnitude 1, which includes an all-zero row.
    """
    ru_panel_ids = list(ru_panel_ids)
    if not ru_panel_ids:
        raise ValueError(f"codebook {path}: no RU in the scene to apply it to")
    signatures: Dict[Tuple[int, int, bool, float, float, float], List[int]] = {}
    for panel_id in ru_panel_ids:
        signatures.setdefault(_panel_signature(panels[panel_id]), []).append(panel_id)
    if len(signatures) > 1:
        raise ValueError(
            f"codebook {path}: one codebook needs one RU panel and one carrier, "
            f"but the RUs use {len(signatures)} distinct panels: "
            f"{dict(signatures)}"
        )
    n_hor, n_ver, dual_pol, sp_h_mm, sp_v_mm, freq_mhz = next(iter(signatures))
    if n_hor * n_ver == 1:
        raise ValueError(
            f"codebook {path}: the RU panel is a single element (1x1); a codebook "
            "cannot form a beam on it"
        )

    codebook, weights = parse_codebook_csv_with_weights(path)
    _check(
        codebook.dual_polarized == dual_pol,
        "DualPolarized",
        dual_pol,
        codebook.dual_polarized,
        path,
    )
    _check(codebook.n_hor == n_hor, "HorizontalElements", n_hor, codebook.n_hor, path)
    _check(codebook.n_ver == n_ver, "VerticalElements", n_ver, codebook.n_ver, path)
    _check_frequency(codebook.carrier_freq_hz, freq_mhz, path)
    for name, cb_mm, panel_mm in (
        ("HorizontalSpacing", codebook.spacing_h_mm, sp_h_mm),
        ("VerticalSpacing", codebook.spacing_v_mm, sp_v_mm),
    ):
        _check(
            math.isclose(cb_mm, panel_mm, rel_tol=_SPACING_REL_TOL),
            f"{name} (mm)",
            panel_mm,
            cb_mm,
            path,
        )
    if not torch.isfinite(weights).all():
        raise ValueError(f"codebook {path}: non-finite weight (NaN or inf)")
    magnitude = weights.abs()
    off = (magnitude - 1.0).abs() > _WEIGHT_MAGNITUDE_TOL
    if off.any():
        row = int(off.any(dim=1).nonzero()[0])
        raise ValueError(
            f"[CODEBOOK_WEIGHT_MAGNITUDE] codebook {path}: Beam_idx "
            f"{codebook.beams[row].beam_idx} has weight magnitudes from "
            f"{float(magnitude[row].min()):.4g} to {float(magnitude[row].max()):.4g}. "
            "Every weight must have magnitude 1 (phase-only): an all-zero row "
            "radiates nothing, and weights normalized to total power 1 read "
            "10*log10(N) dB too low."
        )
    if dual_pol:
        # The file lists both ports of every element, polarization fastest.
        # The forward applies one array factor to both ports, so the ports of
        # an element must agree and the spatial half is what gets locked.
        port_1, port_2 = weights[:, 0::2], weights[:, 1::2]
        differs = (port_1 - port_2).abs() > _PORT_MATCH_TOL
        if differs.any():
            row = int(differs.any(dim=1).nonzero()[0])
            raise ValueError(
                f"codebook {path}: the RU panel is dual-polarized; a dual-polarized "
                "codebook is accepted only when both ports of every element carry "
                f"the same weight (within {_PORT_MATCH_TOL:g}), but Beam_idx "
                f"{codebook.beams[row].beam_idx} differs between its ports"
            )
        weights = port_1
    _check_rolls_against_panels(codebook, panels, ru_panel_ids, dual_pol, path)
    id_to_slot = {int(beam.beam_idx): slot for slot, beam in enumerate(codebook.beams)}
    logging.info(
        f"codebook {Path(path).name}: {weights.shape[0]} beams x "
        f"{weights.shape[1]} elements, ids {sorted(id_to_slot)}"
    )
    return weights.to(torch.complex64), id_to_slot


def scan_beam_ids(
    measurements: Iterable[MeasurementLink],
) -> Dict[int, Counter[int]]:
    """Count the beam ids every RU reports across all measurement files.

    The RU of a file is the one its ``cal.measurements`` entry names, never
    the id in the file's header.

    Returns ``{ru_id: Counter}``; a file without a beam column counts every
    row under ``-1``, and so does a row without an RSRP value, which never
    reaches the training target. An RU present in the files always gets an
    entry, so "no beam information anywhere" is
    ``all(set(c) <= {-1} for c in result.values())``.

    Raises:
        ValueError: ``[BEAMS_EMPTY_CELL]`` when a measured row of a beamed file
            holds an empty or non-numeric beam cell. ``[BEAMS_NON_INTEGER_ID]``
            when a beam cell is a number with a fractional part or infinite.
    """
    counts: Dict[int, Counter[int]] = {}
    for entry in measurements:
        df = parse_csv(entry.measurement_file)
        if df is None:
            raise ValueError(f"cannot read measurement file {entry.measurement_file}")
        time_col, _, pci_columns = detect_csv_columns(df)
        label = (
            f"MEAS RU={entry.ru_id} UE={entry.ue_id} "
            f"file='{Path(entry.measurement_file).name}'"
        )
        for rsrp_col, _, beam_col in pci_columns:
            counter = counts.setdefault(int(entry.ru_id), Counter())
            if beam_col is None:
                counter[-1] += len(df)
                continue
            beam = pd.to_numeric(df[beam_col], errors="coerce")
            measured = pd.to_numeric(df[rsrp_col], errors="coerce").notna()
            empty = beam.isna() & measured
            if empty.any():
                row = empty.idxmax()
                time_value = df[time_col][row] if time_col is not None else row
                raise ValueError(
                    f"[BEAMS_EMPTY_CELL] {label} time {time_value}: beam column "
                    f"{beam_col} holds an empty or non-numeric cell "
                    f"({df[beam_col][row]!r}). A beamed file must carry a beam "
                    "index on every measured row: fix the measurement file."
                )
            fractional = beam.mod(1).ne(0) & beam.notna()
            if fractional.any():
                row = fractional.idxmax()
                time_value = df[time_col][row] if time_col is not None else row
                raise ValueError(
                    f"[BEAMS_NON_INTEGER_ID] {label} time {time_value}: beam "
                    f"column {beam_col} holds {df[beam_col][row]!r}, which is "
                    "not a whole number. A beam index names a codebook row: fix "
                    "the measurement file."
                )
            negative = beam < 0
            if negative.any():
                row = negative.idxmax()
                time_value = df[time_col][row] if time_col is not None else row
                raise ValueError(
                    f"[NEGATIVE_BEAMS] {label} time {time_value}: beam column "
                    f"{beam_col} holds {df[beam_col][row]!r}; leave the cell "
                    "empty for no beam"
                )
            # -1 is the internal no-beam sentinel; in a file no beam is empty.
            counter.update(int(v) for v in beam.fillna(-1).astype(int))
    return counts

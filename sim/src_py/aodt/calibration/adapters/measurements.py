# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reads per-link measurement CSVs into calibration's training input.

Detects the file dialect, validates that every file in a run shares one
schema, and resolves timestamps -- but does not interpret time; that is
the core's job.

Two guarantees the records carry: RSRP is null-free (unparseable rows are
dropped), and out-of-range RSRP raises rather than being silently clipped.
"""

import csv
import logging
import os
import re
from collections import Counter
from collections.abc import Hashable
from functools import partial
from re import IGNORECASE
from typing import Dict, List, Optional, Tuple, TypeAlias, TypedDict

import numpy as np
import pandas as pd

from aodt.calibration import MeasuredLink, MeasuredLinkSet  # type: ignore[attr-defined]
from aodt.calibration.models import MeasurementLink
from aodt.ctx_builder.node_builder import dbm_to_watts

#: A single parsed CSV cell; pandas hands back str/int/float indifferently.
CsvCellValue: TypeAlias = Hashable

# Accepted range of a per-RE RSRP sample, in dBm.
_RSRP_DBM_MIN = -160.0
_RSRP_DBM_MAX = -20.0
_CSV_MIN_DATA_ROWS = 1
# A link needs a valid RSRP on at least this fraction of the cal.timeline window.
_MIN_VALID_RSRP_FRACTION = 0.5

__all__ = [
    "CsvSignature",
    "detect_csv_columns",
    "extract_row_measurements",
    "parse_csv",
    "to_measured_links",
    "validate_csv_consistency",
]


class CsvSignature(TypedDict):
    """Schema summary for one measurement CSV."""

    file: str
    delimiter: str
    family: str
    has_beams: bool
    time_col: Optional[str]


def _csv_column_in_selected_set(col: str, selected_cols: set[str]) -> bool:
    """Return whether a CSV header belongs to the selected normalized columns."""
    return col.strip() in selected_cols


def _match_rsrp_column(col: str) -> tuple[int, str] | None:
    """Return the RU id and naming family for supported RSRP column names.

    Names match exactly, ignoring case and surrounding spaces.
    """
    patterns = (
        (r"^PCI_(\d+)_(?:max_)?rsrp$", "PCI_*"),
        (r"^Power_PCI_(\d+)$", "Power_PCI_*"),
        (r"^max_RSRP(\d+)(?:\[dBm\])?$", "max_RSRP*"),
    )
    for pattern, family in patterns:
        match = re.match(pattern, col.strip(), IGNORECASE)
        if match:
            return int(match.group(1)), family
    return None


def _matching_beam_column(
    columns: pd.Index,
    ru_id: int,
    family: str,
) -> Optional[str]:
    """Return the matching beam column for an RSRP column family."""
    beam_patterns = {
        "PCI_*": rf"^PCI_{ru_id}_beam(?:_idx)?$",
        "Power_PCI_*": rf"^beam_idx_PCI_{ru_id}$",
        "max_RSRP*": rf"^beam_idx{ru_id}$",
    }
    beam_pattern = beam_patterns[family]
    for bcol in columns:
        if not isinstance(bcol, str):
            continue
        if re.match(beam_pattern, bcol.strip(), IGNORECASE):
            return bcol
    return None


def _sniff_delimiter(filepath: str) -> str:
    """Return the detected delimiter for a CSV file."""
    with open(filepath, "r", encoding="utf-8-sig") as f:
        sample = f.read(4096)
    try:
        dialect = csv.Sniffer().sniff(sample)
        return dialect.delimiter
    except csv.Error:
        return ","


def _detect_naming_family(
    pci_columns: List[Tuple[str, int, Optional[str]]],
) -> str:
    """Classify which RSRP naming convention was detected."""
    for rsrp_col, _, _ in pci_columns:
        rsrp_match = _match_rsrp_column(rsrp_col)
        if rsrp_match is not None:
            _, family = rsrp_match
            return family
    return "none"


def _standardize_ue_id(  # pylint: disable=too-many-return-statements
    val: CsvCellValue,
) -> CsvCellValue:
    """Normalize a UE_id cell from the dialects seen in the wild to int.

    Only applies to files with their own UE column; per-link files get
    their UE identity from the ``cal.measurements`` entry instead.
    """
    if isinstance(val, str):
        match = re.search(r"tensor\(([-+]?\d*\.?\d+)", val)
        if match:
            num = float(match.group(1))
            if num.is_integer():
                return int(num)
            return num
        match2 = re.search(r"([-+]?\d+)", val)
        if match2:
            return int(match2.group(1))
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        # A fractional id names no UE: keep it so it never equals an entry id.
        return int(val) if val.is_integer() else val
    try:
        return int(str(val))
    except (ValueError, TypeError):
        return val


def parse_csv(
    filename: str,
) -> Optional[pd.DataFrame]:
    """Read a measurement CSV and clean its column names and text cells.

    Args:
        filename: Path to the CSV file.

    Returns:
        The cleaned DataFrame, or ``None`` when the file cannot be read.
    """
    try:
        delimiter = _sniff_delimiter(filename)
        df = pd.read_csv(
            filename,
            sep=delimiter,
            skipinitialspace=True,
        )
        for col in df.columns:
            df[col] = df[col].map(
                lambda value: value.strip() if isinstance(value, str) else value
            )
        df = df.replace("nan", np.nan)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error reading CSV file: {e}")
        return None

    df.columns = df.columns.str.strip()
    return df


def detect_csv_columns(  # noqa: C901
    df: pd.DataFrame,
) -> Tuple[
    Optional[str],
    Optional[str],
    List[Tuple[str, int, Optional[str]]],
]:
    """Detect the time, UE_id, RSRP and optional beam columns.

    Args:
        df: DataFrame whose column names are already stripped.

    Returns:
        ``(time_col_or_None, ue_id_col_or_None, pci_columns)`` where
        ``pci_columns`` is a list of ``(rsrp_col, ru_id, beam_col_or_None)``.
        ``time_col`` is None when the frame has no column literally named
        ``time``; callers must treat that as a fatal schema error.
    """
    # Columns only: the pre-flight passes a header-only frame (``nrows=0``),
    # which is ``df.empty`` but still carries every column name.
    if len(df.columns) == 0:
        logging.debug("DataFrame has no columns to detect")
        return None, None, []

    time_col = None
    for col in df.columns:
        if col.strip().lower() == "time":
            time_col = col
            break
    if time_col is None:
        logging.error(
            "No 'time' column found; columns are %s. A measurement CSV must "
            "name its time column 'time' -- guessing one silently mislabels "
            "an arbitrary column as the timeline.",
            list(df.columns),
        )

    ue_id_col = None
    for col in df.columns:
        if col.strip().lower() == "ue_id":
            ue_id_col = col
            break

    pci_columns: List[Tuple[str, int, Optional[str]]] = []
    for col in df.columns:
        rsrp_match = _match_rsrp_column(col)
        if rsrp_match is None:
            continue
        ru_id, family = rsrp_match
        beam_col = _matching_beam_column(df.columns, ru_id, family)
        pci_columns.append((col, ru_id, beam_col))

    return time_col, ue_id_col, pci_columns


def extract_row_measurements(
    row: pd.Series,
    pci_columns: List[Tuple[str, int, Optional[str]]],
    beam_idx_filter: int,
) -> List[Tuple[int, float, int]]:
    """Extract the valid ``(ru_id, rsrp, beam_idx)`` triples of one row.

    Skips entries whose RSRP or beam index is not a number; this is the gate
    that keeps NaN out of the training target.

    Args:
        row: A single DataFrame row.
        pci_columns: ``(rsrp_col, ru_id, beam_col_or_None)`` triples.
        beam_idx_filter: Keep only this beam; -1 means keep all.

    Returns:
        The accepted ``(ru_id, rsrp_val, beam_idx_val)`` entries.
    """
    measurements: List[Tuple[int, float, int]] = []
    for rsrp_col, ru_id, beam_col in pci_columns:
        rsrp_val = row[rsrp_col]
        if pd.isna(rsrp_val):
            continue
        if beam_col is not None:
            beam_val = row[beam_col]
            if pd.isna(beam_val):
                continue
            try:
                beam_idx_val = int(beam_val)
            except (ValueError, TypeError):
                logging.warning(
                    f"Non-numeric beam value '{beam_val}', skipping",
                )
                continue
        else:
            beam_idx_val = -1
        if beam_idx_filter not in (-1, beam_idx_val):
            continue
        measurements.append((ru_id, float(rsrp_val), beam_idx_val))
    return measurements


def _max_beam_idx_in_file(
    df: pd.DataFrame,
    pci_columns: List[Tuple[str, int, Optional[str]]],
) -> int:
    """Return the largest beam index anywhere in the file's beam columns.

    Sized off the whole column, not the accepted samples: a beam index seen
    on a row whose RSRP was dropped still widens the codebook.

    Args:
        df: The parsed file.
        pci_columns: ``(rsrp_col, ru_id, beam_col_or_None)`` triples.

    Returns:
        The max beam index, or -1 when the file carries no beam column.
    """
    beam_columns = [beam_col for _, _, beam_col in pci_columns if beam_col is not None]
    if not beam_columns:
        return -1

    max_beam_idx = -1
    for col in beam_columns:
        col_data = pd.to_numeric(df[col], errors="coerce")
        valid = col_data[~col_data.isna()]
        if len(valid) > 0:
            max_beam_idx = max(max_beam_idx, int(valid.max()))
    return max_beam_idx


def _gpx_errors(
    entry: MeasurementLink, full_df: pd.DataFrame, time_col: str, gpx_samples: int
) -> List[str]:
    """Check one raw file against its UE's GPX route of ``gpx_samples`` samples.

    The file has one row per GPX sample, NaN and empty cells included, and its
    time column names the GPX sample of each row: an integer in 0..N-1.
    """
    label = f"RU={entry.ru_id} UE={entry.ue_id} '{os.path.basename(entry.measurement_file)}'"
    errors: List[str] = []
    if len(full_df) != gpx_samples:
        errors.append(
            f"[MEAS_LENGTH] {label} has {len(full_df)} rows, the UE's GPX "
            f"trajectory has {gpx_samples} samples"
        )
    times_raw = full_df[time_col]
    times = pd.to_numeric(times_raw, errors="coerce")
    bad = ~np.isfinite(times) | (times % 1 != 0) | (times < 0) | (times >= gpx_samples)
    if bad.any():
        errors.append(
            f"[TIME_COL] {label} has {int(bad.sum())} time value(s) that are not "
            f"a GPX sample index 0..{gpx_samples - 1}: "
            f"{times_raw[bad].head(5).tolist()}"
        )
    return errors


def _id_errors(
    entry: MeasurementLink,
    pci_cols: List[Tuple[str, int, Optional[str]]],
    full_df: pd.DataFrame,
    ue_id_col: Optional[str],
) -> List[str]:
    """Check that a file's own RU and UE ids equal its cal.measurements entry.

    The RU id is the one in the first RSRP column's header; the UE id is the
    UE_id column's value, when the file has that column and it names one UE.
    """
    header_ru = pci_cols[0][1] if pci_cols else entry.ru_id
    header_ue: CsvCellValue = entry.ue_id
    if ue_id_col is not None:
        distinct = full_df[ue_id_col].dropna().map(_standardize_ue_id).unique()
        if len(distinct) == 1:
            header_ue = distinct[0]
    if header_ru == entry.ru_id and header_ue == entry.ue_id:
        return []
    shown_ue = header_ue if ue_id_col is not None else "none"
    return [
        f"[ID_MISMATCH] file='{os.path.basename(entry.measurement_file)}': "
        f"header RU {header_ru} / UE {shown_ue}, cal.measurements entry "
        f"RU {entry.ru_id} / UE {entry.ue_id}"
    ]


def _rsrp_text_errors(
    entry: MeasurementLink, delim: str, rsrp_cols: List[str], times: pd.Series
) -> List[str]:
    """Report RSRP cells that hold text other than a number.

    An empty cell or a literal NaN means no signal; anything else that is not
    a number ("-85 dBm", "N/A", "-85,3") is an input error.
    """
    if not rsrp_cols:
        return []
    raw = pd.read_csv(
        entry.measurement_file,
        usecols=partial(_csv_column_in_selected_set, selected_cols={rsrp_cols[0]}),
        dtype=str,
        keep_default_na=False,
        skipinitialspace=True,
        sep=delim,
    ).iloc[:, 0]
    text = raw.str.strip()
    no_signal = (text == "") | (text.str.lower() == "nan")
    bad = ~no_signal & pd.to_numeric(text, errors="coerce").isna()
    basename = os.path.basename(entry.measurement_file)
    return [
        f"[RSRP_NON_NUMERIC] file='{basename}' row {row + 1} (time "
        f"{times.iloc[row]}): '{raw.iloc[row]}' is not a number; leave the cell "
        "empty for no signal"
        for row in np.flatnonzero(bad.to_numpy())[:3]
    ]


def _coverage_errors(
    entry: MeasurementLink,
    full_df: pd.DataFrame,
    time_col: str,
    rsrp_cols: List[str],
    window: range,
) -> List[str]:
    """Check that a link has a valid RSRP on enough of the cal.timeline window."""
    if not rsrp_cols:
        return []
    times = pd.to_numeric(full_df[time_col], errors="coerce")
    rsrp = pd.to_numeric(full_df[rsrp_cols[0]], errors="coerce")
    valid = rsrp.notna() & times.isin(window)
    k = int(times[valid].nunique())
    n = len(window)
    if n == 0 or k / n >= _MIN_VALID_RSRP_FRACTION:
        return []
    return [
        f"[LINK_COVERAGE] RU={entry.ru_id} UE={entry.ue_id} "
        f"file='{os.path.basename(entry.measurement_file)}': {k}/{n} window "
        f"steps ({100 * k / n:.0f}%) have a valid RSRP, minimum "
        f"{_MIN_VALID_RSRP_FRACTION:.0%}"
    ]


def _entry_errors(
    sorted_pairs: list[MeasurementLink],
    gpx_samples_per_ue: Dict[int, int],
    time_window: range,
) -> List[str]:
    """Check the measured UEs' routes and the window, before any file is read.

    Every measured UE has a GPX route, and the cal.timeline window ends
    inside the route of each one.
    """
    measured = sorted({int(e.ue_id) for e in sorted_pairs})
    # The YAML check already refused a measured UE without gpx.src, so here
    # the mobility model returned no samples for the UE's route.
    errors = [
        f"[STATIC_UE] UE={ue_id} has no trajectory samples from the mobility "
        "model; calibration requires a GPX route with samples for every "
        "measured UE"
        for ue_id in measured
        if ue_id not in gpx_samples_per_ue
    ]
    if time_window:
        # The last sampled index, not cal.timeline.end: with step > 1 the
        # window can stop short of end.
        last = time_window[-1]
        errors += [
            f"[TIMELINE_RANGE] last timeline index {last} is past the route of UE "
            f"{ue_id} ({n} GPX samples, last index {n - 1})"
            for ue_id in measured
            for n in [gpx_samples_per_ue.get(ue_id)]
            if n is not None and last >= n
        ]
    return errors


def validate_csv_consistency(  # noqa: C901  # pylint: disable=too-many-branches,too-many-statements
    sorted_pairs: list[MeasurementLink],
    gpx_samples_per_ue: Dict[int, int],
    time_window: range,
) -> Tuple[int, Optional[str]]:
    """Validate that per-link measurement CSVs share one compatible schema.

    Args:
        sorted_pairs: Measurement entries whose files are checked.
        gpx_samples_per_ue: GPX sample count per UE id. Every measured UE
            must be listed, and each of its files must have exactly that many
            raw data rows, NaN and empty cells included.
        time_window: The cal.timeline window's time indices. Each link needs
            a valid RSRP on at least half of them.

    Returns:
        ``(0, None)`` on success, ``(-1, error_msg)`` on failure.
    """
    entry_errors = _entry_errors(sorted_pairs, gpx_samples_per_ue, time_window)
    if entry_errors:
        msg = "\n  ".join(entry_errors)
        logging.error(msg)
        return -1, msg

    errors: List[str] = []
    signatures: List[CsvSignature] = []

    for entry in sorted_pairs:
        fp = entry.measurement_file
        basename = os.path.basename(fp)

        if not os.path.isfile(fp):
            errors.append(f"[FILE] '{basename}' does not exist")
            continue

        try:
            # utf-8-sig: a UTF-8 file with a byte order mark is accepted.
            with open(fp, "r", encoding="utf-8-sig") as f:
                f.read()
        except UnicodeDecodeError:
            errors.append(
                f"[ENCODING] '{basename}' is not UTF-8; save the file as UTF-8"
            )
            continue

        delim = _sniff_delimiter(fp)

        try:
            hdr_df = pd.read_csv(
                fp,
                nrows=0,
                skipinitialspace=True,
                sep=delim,
            )
            hdr_df.columns = hdr_df.columns.str.strip()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            errors.append(f"[PARSE] '{basename}' header unreadable: {exc}")
            continue

        duped_cols = hdr_df.columns[hdr_df.columns.duplicated()].tolist()
        if duped_cols:
            errors.append(
                f"[DUPLICATE_COLS] '{basename}' has duplicate columns: {duped_cols}"
            )
            continue

        time_col, ue_id_col, pci_cols = detect_csv_columns(
            hdr_df,
        )
        if time_col is None:
            errors.append(f"[TIME_COL] '{basename}' has no 'time' column")
            continue
        if len(pci_cols) != 1:
            errors.append(
                f"[RSRP_COL] '{basename}' has {len(pci_cols)} RSRP columns "
                f"{[rc for rc, _, _ in pci_cols]}; a per-link file has exactly one "
                "(PCI_<ru>_rsrp, Power_PCI_<ru> or max_RSRP<ru>)"
            )
            continue
        family = _detect_naming_family(pci_cols)
        has_beams = any(bc is not None for _, _, bc in pci_cols)

        beam_cols = [bc for _, _, bc in pci_cols if bc is not None]
        rsrp_cols = [rc for rc, _, _ in pci_cols]
        data_cols: List[str] = []
        if time_col is not None:
            data_cols.append(time_col)
        if ue_id_col is not None:
            data_cols.append(ue_id_col)
        data_cols.extend(beam_cols)
        data_cols.extend(rsrp_cols)
        data_cols = list(dict.fromkeys(data_cols))
        wanted_cols = set(data_cols)

        try:
            full_df = pd.read_csv(
                fp,
                usecols=(
                    partial(
                        _csv_column_in_selected_set,
                        selected_cols=wanted_cols,
                    )
                    if wanted_cols
                    else None
                ),
                skipinitialspace=True,
                sep=delim,
            )
            full_df.columns = full_df.columns.str.strip()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            errors.append(f"[PARSE] '{basename}' data unreadable: {exc}")
            continue

        errors.extend(
            _gpx_errors(entry, full_df, time_col, gpx_samples_per_ue[int(entry.ue_id)])
            + _id_errors(entry, pci_cols, full_df, ue_id_col)
            + _rsrp_text_errors(entry, delim, rsrp_cols, full_df[time_col])
            + _coverage_errors(entry, full_df, time_col, rsrp_cols, time_window)
        )

        if len(full_df) < _CSV_MIN_DATA_ROWS:
            errors.append(
                f"[EMPTY_CSV] '{basename}' has 0 data rows (header-only file)"
            )
            continue

        neg_count = 0
        for bc in beam_cols:
            nums = pd.to_numeric(full_df[bc], errors="coerce")
            neg_count += int((nums < 0).sum())
        if neg_count > 0:
            errors.append(
                f"[NEGATIVE_BEAMS] '{basename}' has {neg_count} negative beam IDs"
            )

        for rc in rsrp_cols:
            nums = pd.to_numeric(full_df[rc], errors="coerce")
            valid_nums = nums[~nums.isna()]
            if len(valid_nums) == 0:
                continue
            col_min = float(valid_nums.min())
            col_max = float(valid_nums.max())
            if col_min < _RSRP_DBM_MIN or col_max > _RSRP_DBM_MAX:
                errors.append(
                    f"[RSRP_RANGE] '{basename}' column '{rc}': "
                    f"values [{col_min:.1f}, {col_max:.1f}] dBm, per-RE RSRP "
                    f"expected in [{_RSRP_DBM_MIN:g}, {_RSRP_DBM_MAX:g}] dBm"
                )

        dup_subset: List[str] = []
        if time_col is not None and time_col in full_df.columns:
            dup_subset.append(time_col)
        if ue_id_col is not None and ue_id_col in full_df.columns:
            dup_subset.append(ue_id_col)
        if dup_subset:
            dup_count = int(full_df.duplicated(subset=dup_subset).sum())
            if dup_count > 0:
                errors.append(
                    f"[DUPLICATE_TIMESTAMPS] '{basename}' has "
                    f"{dup_count} duplicate (time"
                    f"{', UE_id' if ue_id_col else ''}) rows"
                )

        signatures.append(
            {
                "file": basename,
                "delimiter": delim,
                "family": family,
                "has_beams": has_beams,
                "time_col": time_col,
            }
        )

    if signatures and all(not s["has_beams"] for s in signatures):
        logging.warning("This current calibration has no beams")

    if len(signatures) < 2:
        if errors:
            return (
                -1,
                "CSV consistency check FAILED:\n  " + "\n  ".join(errors),
            )
        return 0, None

    delimiters = {s["file"]: s["delimiter"] for s in signatures}
    unique_delims = set(delimiters.values())
    if len(unique_delims) > 1:
        parts = [f"'{f}' uses '{d}'" for f, d in delimiters.items()]
        errors.append("[DELIMITER] " + ", ".join(parts))

    families = {s["file"]: s["family"] for s in signatures}
    unique_fam = set(families.values()) - {"none"}
    if len(unique_fam) > 1:
        parts = [f"'{f}' uses {fam}" for f, fam in families.items() if fam != "none"]
        errors.append("[NAMING_FAMILY] " + ", ".join(parts))

    # Mixed with/without-beams across files in one run: already fatal here
    # (raised as ValueError by _parse_link_set), no separate fix needed.
    with_beams = [s["file"] for s in signatures if s["has_beams"]]
    without_beams = [s["file"] for s in signatures if not s["has_beams"]]
    if with_beams and without_beams:
        errors.append(
            f"Files with beams: " f"{with_beams}, files without: " f"{without_beams}"
        )

    # No check here for SCS/carrier frequency across RUs in the same run:
    # SCS isn't modeled in this Python module at all, and per-RU carrier
    # frequency is consumed correctly scoped to its own panel (see
    # beamforming_utils.py).

    time_cols = {s["file"]: s["time_col"] for s in signatures}
    unique_tcols = set(time_cols.values())
    if len(unique_tcols) > 1:
        parts = [f"'{f}' uses '{tc}'" for f, tc in time_cols.items()]
        errors.append("[TIME_COL] " + ", ".join(parts))

    if errors:
        msg = "CSV consistency check FAILED:\n  " + "\n  ".join(errors)
        logging.error(msg)
        return -1, msg

    return 0, None


def _parse_link(  # noqa: C901
    entry: MeasurementLink,
) -> Tuple[MeasuredLink, int]:
    """Parse one per-link measurement file into a record.

    Emits time values verbatim; resolving them against the run's time axis
    is the core's job.

    Args:
        entry: The ``cal.measurements`` entry naming the file, the RU and
            the UE it belongs to.

    Returns:
        The parsed record and the file's largest beam index (-1 when the file
        carries no beams).

    Raises:
        ValueError: If the file is missing, unreadable, empty, has no
            detectable time column, or carries no RSRP column.
    """
    filepath = entry.measurement_file
    basename = os.path.basename(filepath)
    label = f"MEAS RU={entry.ru_id} UE={entry.ue_id} file='{basename}'"

    if not os.path.isfile(filepath):
        raise ValueError(f"[FILE] {label} does not exist: {filepath}")

    df = parse_csv(filepath)
    if df is None:
        raise ValueError(f"[PARSE] {label} data unreadable: {filepath}")

    time_col, ue_id_col, pci_columns = detect_csv_columns(df)
    if time_col is None:
        raise ValueError(f"[TIME_COL] {label} has no detected time column")

    if not pci_columns:
        raise ValueError(f"[RSRP_COL] {label} has no RSRP column")

    # A per-link file measures one link: a UE_id column that names more than
    # one UE means this is a multi-UE export mistakenly used as a per-link
    # file. A single UE_id must equal entry.ue_id ([ID_MISMATCH] pre-flight).
    if ue_id_col is not None:
        distinct = df[ue_id_col].dropna().map(_standardize_ue_id).unique()
        if len(distinct) > 1:
            raise ValueError(
                f"[UE_ID_COL] {label} is a per-link file but has "
                f"{len(distinct)} distinct UE_id values: {list(distinct)}"
            )

    # A per-link file measures one link: one RSRP column, whose RU id equals
    # entry.ru_id ([ID_MISMATCH] pre-flight).
    if len(pci_columns) > 1:
        extra = [rsrp_col for rsrp_col, _, _ in pci_columns[1:]]
        raise ValueError(
            f"[RSRP_COL] {label} is a per-link file but has "
            f"{len(pci_columns)} RSRP columns: {extra}"
        )

    max_beam_idx = _max_beam_idx_in_file(df, pci_columns)
    for rsrp_col, _, _ in pci_columns:
        df[rsrp_col] = pd.to_numeric(df[rsrp_col], errors="coerce")

    timestamps: List[float] = []
    rsrp_linear: List[float] = []
    beam_indices: List[int] = []
    for _, row in df.iterrows():
        time_value = row[time_col]
        for _ru_id, rsrp_val, beam_val in extract_row_measurements(
            row,
            pci_columns,
            beam_idx_filter=-1,
        ):
            timestamps.append(float(time_value))
            rsrp_linear.append(dbm_to_watts(rsrp_val))
            beam_indices.append(beam_val)

    return (
        MeasuredLink(
            ru_id=entry.ru_id,
            ue_id=entry.ue_id,
            timestamps=timestamps,
            rsrp=rsrp_linear,
            beam_idx=beam_indices,
        ),
        max_beam_idx,
    )


def _map_locked_ids(
    parsed: List[MeasuredLink], locked_id_to_slot: Dict[int, int]
) -> List[MeasuredLink]:
    """Map campaign beam ids onto codebook row slots, no-beam rows pass."""

    def _slot(beam_id: int) -> int:
        if beam_id < 0:
            return beam_id
        if beam_id not in locked_id_to_slot:
            raise ValueError(
                f"[BEAMS_UNKNOWN_IDS] beam id {beam_id} in the measurements "
                f"is not in the ingested codebook "
                f"(ids {sorted(locked_id_to_slot)})"
            )
        return locked_id_to_slot[beam_id]

    return [
        MeasuredLink(
            ru_id=link.ru_id,
            ue_id=link.ue_id,
            timestamps=list(link.timestamps),
            rsrp=list(link.rsrp),
            beam_idx=[_slot(int(i)) for i in link.beam_idx],
        )
        for link in parsed
    ]


def to_measured_links(
    measurements: List[MeasurementLink],
    locked_num_beam_slots: Optional[int] = None,
    *,
    locked_id_to_slot: Optional[Dict[int, int]] = None,
    gpx_samples_per_ue: Dict[int, int],
    time_window: range,
) -> MeasuredLinkSet:
    """Read every per-link measurement file into calibration's records.

    Validates schema across all files first, so a run with mismatched
    files fails as a whole rather than importing fewer measurements.

    Args:
        measurements: The parsed ``cal.measurements`` entries.
        locked_num_beam_slots: Row count of an ingested codebook. Every RU
            then shares those rows, so the slot count is the codebook's and
            RUs may have measured different subsets of it.
        locked_id_to_slot: Campaign beam id to codebook row slot, applied to
            every link of an ingested codebook.
        gpx_samples_per_ue: GPX sample count per UE id. A measured UE missing
            from it stops the run with [STATIC_UE]; each file of a UE must
            have exactly that many raw rows before any row is dropped.
        time_window: The cal.timeline window's time indices; each link needs a
            valid RSRP on at least half of them ([LINK_COVERAGE]).

    Returns:
        The parsed links in ``(ru_id, ue_id)`` order, with the beam slot count
        and, for a learned codebook, the campaign id of every slot.

    Raises:
        ValueError: If the files disagree on schema, or any one of them
            cannot be parsed. A failed parse never reaches the core.
    """
    sorted_pairs = sorted(measurements, key=lambda entry: (entry.ru_id, entry.ue_id))

    consistency_status, consistency_msg = validate_csv_consistency(
        sorted_pairs, gpx_samples_per_ue, time_window
    )
    if consistency_status != 0:
        raise ValueError(consistency_msg or "CSV pre-flight check failed")

    parsed: List[MeasuredLink] = []
    max_beam_idx = -1
    for entry in sorted_pairs:
        link, link_max_beam = _parse_link(entry)
        parsed.append(link)
        max_beam_idx = max(max_beam_idx, link_max_beam)

    if locked_num_beam_slots is not None:
        # An ingested codebook is applied to every RU verbatim, nothing is
        # trained, so each RU may have measured its own subset of the rows.
        # The campaign's beam ids map onto codebook row slots here, in memory;
        # the measurement files and the config are never rewritten.
        if locked_id_to_slot is not None:
            parsed = _map_locked_ids(parsed, locked_id_to_slot)
            max_beam_idx = max(
                (int(i) for link in parsed for i in link.beam_idx), default=-1
            )
        if max_beam_idx >= locked_num_beam_slots:
            raise ValueError(
                f"beam index {max_beam_idx} exceeds the ingested codebook's "
                f"{locked_num_beam_slots} rows"
            )
        return MeasuredLinkSet(links=parsed, num_beam_slots=locked_num_beam_slots)

    # Learning path: measured beam ids are NAMES, not row indices. One global
    # map takes the union of every measured id (any values, any gaps) onto
    # dense slots 0..B-1: the same id on two RUs is the same slot, and a lone
    # beam numbered 76 occupies one slot instead of 77. Export renders the
    # original ids back through beam_ids.
    beam_ids = sorted({int(i) for link in parsed for i in link.beam_idx if int(i) >= 0})
    id_to_slot = {beam_id: slot for slot, beam_id in enumerate(beam_ids)}
    if beam_ids:
        counts = Counter(
            int(i) for link in parsed for i in link.beam_idx if int(i) >= 0
        )
        logging.info(
            f"beam-id map (campaign id -> learnable slot): {id_to_slot}; "
            f"samples per id: {dict(sorted(counts.items()))}"
        )
        singles = sorted(k for k, n in counts.items() if n == 1)
        if singles:
            logging.warning(
                f"beam ids {singles} appear in exactly one sample each: a "
                f"mistyped id trains and exports a phantom beam, check the "
                f"measurement files"
            )
    links = [
        MeasuredLink(
            ru_id=link.ru_id,
            ue_id=link.ue_id,
            timestamps=list(link.timestamps),
            rsrp=list(link.rsrp),
            beam_idx=[
                id_to_slot[int(i)] if int(i) >= 0 else int(i) for i in link.beam_idx
            ],
        )
        for link in parsed
    ]
    return MeasuredLinkSet(
        links=links,
        num_beam_slots=len(beam_ids),
        beam_ids=beam_ids,
    )

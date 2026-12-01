# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writer for the calibrated per-RU beamforming codebooks.

Renders and parses the ``[CODEBOOK]`` text format calibration and beam
ingestion share -- panel geometry, per-beam angles, complex weights, and
provenance (``WeightSource``). Render and parse are inverses.
"""

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple, TypeAlias

import torch

from aodt.calibration.cal_records import CalibrationParams
from aodt.calibration.export.output_paths import resolve_staging_dir
from aodt.calibration import Codebook, CodebookBeam, WeightSource  # type: ignore[attr-defined]

#: Staging layout the calibrated bundle advertises; beam ingestion and the S3
#: upload both address codebooks through this relative path.
_CODEBOOK_SUBDIR = ("Calibrated", "Codebooks")

#: Renders and persists calibration's codebook records, keyed by RU id, and
#: returns the written artifact names for the run's file registry. Returns
#: ``None`` when there is nothing to write to (no staging directory).
CodebookWriter: TypeAlias = Callable[[Dict[int, Codebook]], Optional[List[str]]]

#: Provenance the format carries as comment lines: a reader that only has the
#: file still learns whether the weights are the exact rows calibration used
#: or a reconstruction from angles.
_PROVENANCE_COMMENTS: Dict[WeightSource, Tuple[str, str, str]] = {
    WeightSource.EFFECTIVE: (
        "# Antenna weights: EXACT effective physical rows used by calibration",
        "# Source: model forward effective beam weights; no export-time"
        " regeneration",
        "# Tilt/Azimuth angles: W-effective beam directions used as metadata",
    ),
    WeightSource.CALCULATED: (
        "# Antenna weights: CALCULATED complex values as Ant_re/Ant_im pairs",
        "# Source: exp(-j*k*r) derived from calibrated tilt/azimuth angles",
        "# Tilt/Azimuth angles: NOMINAL from calibrated angle parameters",
    ),
}

#: Inverse of the provenance block. The first comment line is the only place
#: the format records how the weights were obtained, so it is the line a
#: reader has to recognize to get ``WeightSource`` back.
_WEIGHT_SOURCE_BY_PROVENANCE: Dict[str, WeightSource] = {
    comments[0]: weight_source
    for weight_source, comments in _PROVENANCE_COMMENTS.items()
}

#: A codebook authored outside calibration carries no provenance block. Its
#: weights are the exact rows the file states, which is what EFFECTIVE means.
_DEFAULT_WEIGHT_SOURCE = WeightSource.EFFECTIVE

#: Header keys a codebook must declare for the panel geometry to be complete.
#: The two roll keys are optional: a port whose key is absent is parsed as NaN
#: and takes the RU panel's roll, a stated roll must match the panel's.
_REQUIRED_HEADER_KEYS = (
    "HorizontalElements",
    "VerticalElements",
    "DualPolarized",
    "HorizontalSpacing",
    "VerticalSpacing",
    "Frequency_Hz",
)

__all__ = [
    "build_codebook_writer",
    "parse_codebook_csv",
    "parse_codebook_csv_with_weights",
    "render_codebook_csv",
]


def _parse_bool(value: str, key: str, path: str) -> bool:
    """Parse ``True`` / ``False`` exactly, the spelling the antenna panel files use."""
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"codebook CSV {path}: {key} must be True or False, got {value!r}")


def _num_antenna_columns(codebook: Codebook) -> int:
    """Return the antenna count the codebook's panel geometry implies."""
    return int(codebook.n_hor * codebook.n_ver * (2 if codebook.dual_polarized else 1))


def render_codebook_csv(codebook: Codebook) -> str:
    """Render one codebook record as ``[CODEBOOK]`` CSV text.

    Args:
        codebook: Calibrated codebook for a single RU.

    Returns:
        The complete file contents, newline-terminated.
    """
    lines: List[str] = [
        "[CODEBOOK]",
        "#Antenna spacings are in millimeters, roll angles are in degrees",
    ]
    lines.extend(_PROVENANCE_COMMENTS[codebook.weight_source])
    lines.extend(
        [
            f"HorizontalElements {codebook.n_hor}",
            f"VerticalElements {codebook.n_ver}",
            f"DualPolarized {codebook.dual_polarized}",
            f"HorizontalSpacing {codebook.spacing_h_mm:.6f}",
            f"VerticalSpacing {codebook.spacing_v_mm:.6f}",
            f"Frequency_Hz {codebook.carrier_freq_hz:.1f}",
            f"RollAngleFirstPolarization {codebook.roll_pol1_deg:.6f}",
            f"RollAngleSecondPolarization {codebook.roll_pol2_deg:.6f}",
            "",
        ]
    )

    n_codebook_ant = _num_antenna_columns(codebook)
    antenna_cols = ", ".join(f"Ant_re_{i}, Ant_im_{i}" for i in range(n_codebook_ant))
    lines.append(f"Beam_idx, Tilt_deg, Azimuth_deg, {antenna_cols}")

    for beam in codebook.beams:
        # Shortest exact text of each value: an ingested codebook must parse
        # back to the very rows the forward used, so weights carry no rounding.
        weights_csv = ", ".join(
            f"{weight.real!r}, {weight.imag!r}" for weight in beam.weights
        )
        lines.append(
            f"{beam.beam_idx}, {beam.tilt_deg:.6f}, "
            f"{beam.azimuth_deg:.6f}, {weights_csv}"
        )

    return "\n".join(lines) + "\n"


def _parse_header_kv(line: str) -> Tuple[str, str]:
    """Split a ``Key Value`` header line (single-space separator as written)."""
    parts = line.strip().split(None, 1)
    if len(parts) != 2:
        raise ValueError(f"malformed header line: {line!r}")
    return parts[0], parts[1]


def _parse_beam_row(line: str, ant_cols_expected: int) -> CodebookBeam:
    """Decode one ``Beam_idx, Tilt_deg, Azimuth_deg, Ant_*`` row.

    Args:
        line: Stripped beam row.
        ant_cols_expected: Antenna columns the ``Beam_idx`` header declared,
            or -1 when the file did not declare any.

    Returns:
        The beam the row describes.

    Raises:
        ValueError: On too few columns, an odd number of antenna columns, or
            a column count the header disagrees with.
    """
    parts = [c.strip() for c in line.split(",")]
    if len(parts) < 3:
        raise ValueError(f"beam row needs at least 3 columns: {line!r}")

    beam_idx = int(parts[0])
    if beam_idx < 0:
        raise ValueError(f"beam row {beam_idx}: Beam_idx must be >= 0")
    ant_vals = parts[3:]
    got_ant_cols = len(ant_vals)
    if got_ant_cols % 2 != 0:
        raise ValueError(
            f"beam row {beam_idx}: antenna columns ({got_ant_cols}) "
            f"must be even (re/im pairs)"
        )
    if ant_cols_expected >= 0 and got_ant_cols != ant_cols_expected:
        raise ValueError(
            f"beam row {beam_idx}: {got_ant_cols} antenna columns, "
            f"header declares {ant_cols_expected}"
        )

    return CodebookBeam(
        beam_idx=beam_idx,
        tilt_deg=float(parts[1]),
        azimuth_deg=float(parts[2]),
        weights=[
            complex(float(ant_vals[k]), float(ant_vals[k + 1]))
            for k in range(0, got_ant_cols, 2)
        ],
    )


def parse_codebook_csv(path: str) -> Codebook:  # noqa: C901
    """Read an ``RU_<id>_codebook.csv`` back into a codebook record.

    Args:
        path: Codebook CSV, either an exported one or one supplied to be
            ingested.

    Returns:
        The codebook the file describes, in file order.

    Raises:
        ValueError: ``[CODEBOOK_NOT_FOUND]`` when the CSV does not exist; on
            a malformed header, missing required header keys, or
            malformed beam rows. Also raised when the antenna columns
            disagree with the panel size the header declares, so a codebook
            that cannot match its panel fails before the sim starts.
    """
    csv_path = Path(path)
    if not csv_path.is_file():
        raise ValueError(f"[CODEBOOK_NOT_FOUND] codebook CSV not found: {path}")

    header: Dict[str, str] = {}
    beams: List[CodebookBeam] = []
    seen_beam_ids: Set[int] = set()
    weight_source = _DEFAULT_WEIGHT_SOURCE
    beam_header_seen = False
    ant_cols_expected: int = -1

    # utf-8-sig: a UTF-8 file with a byte order mark is accepted.
    with csv_path.open("r", encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("#"):
                weight_source = _WEIGHT_SOURCE_BY_PROVENANCE.get(line, weight_source)
                continue
            if not line or line == "[CODEBOOK]":
                continue
            if line.startswith("Beam_idx"):
                cols = [c.strip() for c in line.split(",")]
                ant_cols_expected = max(0, len(cols) - 3)
                beam_header_seen = True
                continue

            if not beam_header_seen:
                key, val = _parse_header_kv(line)
                if key in header:
                    raise ValueError(
                        f"codebook CSV {path} declares {key} more than once"
                    )
                header[key] = val
                continue

            beam = _parse_beam_row(line, ant_cols_expected)
            if beam.beam_idx in seen_beam_ids:
                raise ValueError(
                    f"codebook CSV {path} has duplicate Beam_idx {beam.beam_idx}"
                )
            seen_beam_ids.add(beam.beam_idx)
            beams.append(beam)

    missing = [k for k in _REQUIRED_HEADER_KEYS if k not in header]
    if missing:
        raise ValueError(f"codebook CSV {path} missing required header keys: {missing}")
    if not beams:
        raise ValueError(f"codebook CSV {path} has no beam rows")

    codebook = Codebook(
        n_hor=int(header["HorizontalElements"]),
        n_ver=int(header["VerticalElements"]),
        dual_polarized=_parse_bool(header["DualPolarized"], "DualPolarized", path),
        spacing_h_mm=float(header["HorizontalSpacing"]),
        spacing_v_mm=float(header["VerticalSpacing"]),
        carrier_freq_hz=float(header["Frequency_Hz"]),
        roll_pol1_deg=float(header.get("RollAngleFirstPolarization", "nan")),
        roll_pol2_deg=float(header.get("RollAngleSecondPolarization", "nan")),
        weight_source=weight_source,
        beams=beams,
    )

    n_antennas = _num_antenna_columns(codebook)
    if ant_cols_expected >= 0 and (ant_cols_expected // 2) != n_antennas:
        raise ValueError(
            f"codebook CSV {path}: Ant_* pair count {ant_cols_expected // 2} "
            f"!= H*V*(2 if dual_pol else 1) = {n_antennas} "
            f"(H={codebook.n_hor}, V={codebook.n_ver}, "
            f"dual_pol={codebook.dual_polarized})"
        )

    return codebook


def _weight_rows_by_beam_id(
    beams: List[CodebookBeam],
    weight_rows: List[List[complex]],
) -> List[List[complex]]:
    """Re-index weight rows by ``Beam_idx``, filling gaps with broadside rows.

    Args:
        beams: Beams in file order.
        weight_rows: Their weights, in the same order.

    Returns:
        One row per beam-id slot up to the largest declared id. Slots no beam
        claims hold unit broadside weights and stay unselected by
        beam-indexed replay data.

    Raises:
        ValueError: When two rows claim the same ``Beam_idx``, which would
            make the slot ambiguous.
    """
    seen_beam_ids: Set[int] = set()
    duplicate_beam_ids: Set[int] = set()
    for beam in beams:
        if beam.beam_idx in seen_beam_ids:
            duplicate_beam_ids.add(beam.beam_idx)
        seen_beam_ids.add(beam.beam_idx)
    if duplicate_beam_ids:
        duplicates = sorted(duplicate_beam_ids)
        raise ValueError(f"duplicate Beam_idx values in codebook CSV: {duplicates}")

    n_slots = max(seen_beam_ids) + 1
    n_weights = len(weight_rows[0])
    dense_rows = [[complex(1.0, 0.0)] * n_weights for _ in range(n_slots)]
    for beam, row_weights in zip(beams, weight_rows):
        dense_rows[beam.beam_idx] = row_weights
    return dense_rows


def parse_codebook_csv_with_weights(
    path: str,
    materialize_by_beam_id: bool = False,
) -> Tuple[Codebook, torch.Tensor]:
    """Read a codebook CSV and return the record plus its weights as a tensor.

    Args:
        path: Codebook CSV to read.
        materialize_by_beam_id: When True, index the returned tensor by
            ``Beam_idx`` rather than by file order, so beam-indexed replay
            data can address it directly.

    Returns:
        The parsed codebook and its per-beam complex antenna weights, shaped
        ``[N_beams, N_antennas]``, or ``[max(Beam_idx) + 1, N_antennas]``
        when materialized by beam id.

    Raises:
        ValueError: On the same input errors as ``parse_codebook_csv``
            (including a missing CSV), and on duplicate ``Beam_idx`` values
            when materializing.
    """
    codebook = parse_codebook_csv(path)
    weight_rows = [list(beam.weights) for beam in codebook.beams]

    if materialize_by_beam_id:
        weight_rows = _weight_rows_by_beam_id(codebook.beams, weight_rows)

    return codebook, torch.tensor(weight_rows, dtype=torch.complex64)


def _persist_codebooks(
    codebooks: Dict[int, Codebook],
    staging_dir: str,
) -> List[str]:
    """Write rendered codebooks into the calibrated staging tree.

    Args:
        codebooks: Calibrated codebook records keyed by RU id.
        staging_dir: Run staging root the core created for S3 upload.

    Returns:
        Absolute paths written, in RU-id iteration order.
    """
    codebook_dir = Path(staging_dir).joinpath(*_CODEBOOK_SUBDIR)
    codebook_dir.mkdir(parents=True, exist_ok=True)

    written: List[str] = []
    for ru_id, codebook in codebooks.items():
        out_file = codebook_dir / f"RU_{ru_id}_codebook.csv"
        out_file.write_text(render_codebook_csv(codebook), encoding="utf-8")
        written.append(str(out_file))
        logging.debug(
            f"  RU {ru_id}: {len(codebook.beams)} beam(s),"
            f" {codebook.weight_source.value} weights -> {out_file.name}",
        )

    logging.debug(f" Exported {len(written)} RU codebook(s) to {codebook_dir}")
    return written


def build_codebook_writer(calib_params: CalibrationParams) -> CodebookWriter:
    """Build the codebook writer callable carried on ``CalibrationParams``.

    Reads the staging directory off the params when invoked.

    Returns:
        Callable writing codebook records into the run staging tree.
        ``[]`` when there are no codebooks, ``None`` with no staging dir.
    """

    def _write(codebooks: Dict[int, Codebook]) -> Optional[List[str]]:
        if not codebooks:
            return []
        if calib_params.native.locked_codebook is not None:
            logging.info(
                "codebook ingested from cal.beams.codebook, nothing learned: "
                "no codebook is exported"
            )
            return []

        staging_dir = resolve_staging_dir(calib_params, "Codebook export")
        if staging_dir is None:
            return None

        return _persist_codebooks(codebooks, staging_dir)

    return _write

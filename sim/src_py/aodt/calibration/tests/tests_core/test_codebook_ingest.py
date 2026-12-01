# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rule matrix for codebook ingestion (rules R1 to R14, C-b, C-c).

Run (container, real bindings on PYTHONPATH):
    python -m pytest aodt/calibration/tests/tests_core/test_codebook_ingest.py -q
"""

import cmath
import logging
import math
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence, Tuple, cast

import numpy as np
import pytest
import torch

from aodt.calibration.adapters.measurements import to_measured_links
from aodt.calibration.adapters.output_codebooks import (
    build_codebook_writer,
    render_codebook_csv,
)
from aodt.calibration.beamforming_utils import generate_ru_codebook
from aodt.calibration.cal_manager import (
    _check_beam_column_contract,
    _ingest_codebook,
    require_one_frequency,
)
from aodt.calibration.cal_records import CalibrationParams
from aodt.calibration.codebook_ingest import (
    load_locked_codebook,
    scan_beam_ids,
)
from aodt.calibration.models import (
    CalBeamsCodebook,
    MeasurementLink,
    SimConfigCalibration,
)
from aodt.connector.omni_messages import StartSimResult
from aodt.calibration import CalibrationParamFacts, Codebook  # type: ignore[attr-defined]

FREQ_MHZ = 3619.0
WAVELENGTH_MM = 299_792_458.0 / (FREQ_MHZ * 1e6) * 1e3


def _panel(
    h: int = 2,
    v: int = 2,
    dual: bool = False,
    spacing_wl: float = 0.5,
    freq_mhz: float = FREQ_MHZ,
    roll_deg: Tuple[float, float] = (0.0, 90.0),
) -> SimpleNamespace:
    """One RU panel record with the fields the codebook is checked against."""
    return SimpleNamespace(
        antenna_roll_angle_first_polz_rad=math.radians(roll_deg[0]),
        antenna_roll_angle_second_polz_rad=math.radians(roll_deg[1]),
        # The exporter reads the native panel, whose rolls are in radians.
        antenna_roll_angle_first_polz=math.radians(roll_deg[0]),
        antenna_roll_angle_second_polz=math.radians(roll_deg[1]),
        num_loc_antenna_horz=h,
        num_loc_antenna_vert=v,
        dual_polarized=dual,
        antenna_spacing_horz_mm=spacing_wl * WAVELENGTH_MM,
        antenna_spacing_vert_mm=spacing_wl * WAVELENGTH_MM,
        reference_freq_mhz=freq_mhz,
        # The codebook export reads the same panel in wavelengths and Hz.
        antenna_spacing_horz=spacing_wl,
        antenna_spacing_vert=spacing_wl,
        reference_freq=freq_mhz * 1e6,
    )


def _unit_weight(beam: int, element: int, scale: float = 1.0) -> complex:
    """Phase-only weight of ``element`` in ``beam``, magnitude ``scale``."""
    return scale * cmath.exp(0.1j * beam * (element + 1))


def _codebook_csv(  # pylint: disable=too-many-arguments
    path: Path,
    beam_ids: Sequence[int] = (0, 1, 2, 3),
    h: int = 2,
    v: int = 2,
    dual: int = 0,
    spacing: float = 0.5,
    freq_hz: float = FREQ_MHZ * 1e6,
    n_cols: Optional[int] = None,
    weight_re: Optional[str] = None,
    *,
    weight_scale: float = 1.0,
    zero_beam: Optional[int] = None,
) -> str:
    """Write a codebook CSV in the parser's format and return its path.

    Weights are phase-only (magnitude ``weight_scale``, default 1) and the row
    of ``zero_beam`` is all zero.
    """
    n_cols = h * v if n_cols is None else n_cols
    ant_cols = ", ".join(f"Ant_re_{i}, Ant_im_{i}" for i in range(n_cols))
    lines = [
        "[CODEBOOK]",
        f"HorizontalElements {h}",
        f"VerticalElements {v}",
        f"DualPolarized {'True' if dual else 'False'}",
        f"HorizontalSpacing {spacing * WAVELENGTH_MM:.6f}",
        f"VerticalSpacing {spacing * WAVELENGTH_MM:.6f}",
        f"Frequency_Hz {freq_hz}",
        "",
        f"Beam_idx, Tilt_deg, Azimuth_deg, {ant_cols}",
    ]
    for b in beam_ids:
        scale = 0.0 if b == zero_beam else weight_scale
        weights = ", ".join(
            f"{weight_re or f'{w.real:.9f}'}, {w.imag:.9f}"
            for w in (_unit_weight(b, i, scale) for i in range(n_cols))
        )
        lines.append(f"{b}, 95.0, 0.0, {weights}")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _measurement_csv(
    path: Path,
    ru_id: int,
    beam_ids: Sequence[Optional[int]],
    beam_column: bool = True,
) -> str:
    """Write one per-link measurement CSV, one row per beam id, and return its path."""
    header = ["time", f"Power_PCI_{ru_id}"] + (
        [f"beam_idx_PCI_{ru_id}"] if beam_column else []
    )
    rows = [",".join(header)]
    for t, b in enumerate(beam_ids):
        cells = [str(t), "-70.0"] + (
            [str(b) if b is not None else ""] if beam_column else []
        )
        rows.append(",".join(cells))
    path.write_text("\n".join(rows) + "\n")
    return str(path)


# --- R1 / R5 / R6 / R7 / R14: errors name the field --------------------------

CASES: Dict[str, Any] = {  # type: ignore[explicit-any]
    "R1 HorizontalElements": ({"h": 4}, [_panel()], "HorizontalElements"),
    "R1 VerticalElements": ({"v": 1, "n_cols": 2}, [_panel()], "VerticalElements"),
    "R1 spacing": ({"spacing": 0.7}, [_panel()], "HorizontalSpacing"),
    "R1 columns": ({"n_cols": 3}, [_panel()], "pair count 3"),
    "R1 NaN": ({"weight_re": "nan"}, [_panel()], "NaN"),
    "R1 inf": ({"weight_re": "inf"}, [_panel()], "non-finite"),
    "R1 overflow": ({"weight_re": "1e39"}, [_panel()], "non-finite"),
    "R6 frequency": ({"freq_hz": 2.6e9}, [_panel()], "Frequency_Hz"),
    "R7 dual-pol codebook": ({"dual": 1, "n_cols": 8}, [_panel()], "DualPolarized"),
    "R7 dual-pol panel": ({}, [_panel(dual=True)], "DualPolarized"),
    "R7 dual-pol ports differ": (
        {"dual": 1, "n_cols": 8},
        [_panel(dual=True)],
        "dual-polarized",
    ),
    "R14 1x1 panel": ({}, [_panel(h=1, v=1)], "single element"),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_rule_matrix_errors(tmp_path: Path, name: str) -> None:
    """Every violated rule names its field in the error."""
    kwargs, panels, needle = CASES[name]
    path = _codebook_csv(tmp_path / "cb.csv", **kwargs)
    with pytest.raises(ValueError, match=needle):
        load_locked_codebook(path, panels, [0] * len(panels))


def test_r5_two_panels_or_carriers_refused(tmp_path: Path) -> None:
    """R5: RUs on distinct panels cannot share one codebook."""
    path = _codebook_csv(tmp_path / "cb.csv")
    panels = [_panel(), _panel(h=4)]
    with pytest.raises(ValueError, match="distinct panels"):
        load_locked_codebook(path, panels, [0, 1])
    panels = [_panel(), _panel(freq_mhz=2600.0)]
    with pytest.raises(ValueError, match="distinct panels"):
        load_locked_codebook(path, panels, [0, 1])


def test_missing_codebook_file_fails_labeled(tmp_path: Path) -> None:
    """A nonexistent codebook path raises the labeled ValueError, not OSError."""
    with pytest.raises(ValueError, match=r"\[CODEBOOK_NOT_FOUND\]"):
        load_locked_codebook(str(tmp_path / "missing.csv"), [_panel()], [0])


def test_duplicate_beam_idx_refused(tmp_path: Path) -> None:
    """A codebook with a repeated Beam_idx is refused."""
    path = _codebook_csv(tmp_path / "cb.csv", beam_ids=(0, 0))
    with pytest.raises(ValueError, match="duplicate Beam_idx"):
        load_locked_codebook(path, [_panel()], [0])


def test_codebook_with_byte_order_mark_loads(tmp_path: Path) -> None:
    """A codebook saved as UTF-8 with a byte order mark reads like one without."""
    path = tmp_path / "cb.csv"
    _codebook_csv(path)
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    weights, _ = load_locked_codebook(str(path), [_panel()], [0])
    assert weights.shape == (4, 4)


def test_repeated_header_key_refused(tmp_path: Path) -> None:
    """A header key given twice is refused instead of the last one winning."""
    path = tmp_path / "cb.csv"
    _codebook_csv(path)
    path.write_text(
        path.read_text().replace(
            "HorizontalElements 2", "HorizontalElements 4\nHorizontalElements 2"
        )
    )
    with pytest.raises(ValueError, match="HorizontalElements more than once"):
        load_locked_codebook(str(path), [_panel()], [0])


# --- happy path: weights as given (R12), ids -> slots (R13) -----------------


def test_weights_as_given_and_slot_map(tmp_path: Path) -> None:
    """R12/R13: weights come back verbatim, ids map to file-order slots."""
    path = _codebook_csv(tmp_path / "cb.csv", beam_ids=(344, 355))
    weights, id_to_slot = load_locked_codebook(path, [_panel(), _panel()], [0, 1])
    assert weights.shape == (2, 4) and weights.dtype == torch.complex64
    # first element of every beam is exp(j * 0.1 * id), untouched
    assert torch.isclose(
        weights[1, 0], torch.tensor(_unit_weight(355, 0), dtype=torch.complex64)
    )
    assert torch.allclose(weights.abs(), torch.ones(2, 4))
    assert id_to_slot == {344: 0, 355: 1}


# --- weights must be unit magnitude (phase-only) ----------------------------


def test_all_zero_row_refused(tmp_path: Path) -> None:
    """A beam of 0 + 0j weights radiates nothing: refused, not zero phase."""
    path = _codebook_csv(tmp_path / "cb.csv", beam_ids=(0, 1), zero_beam=1)
    with pytest.raises(ValueError, match=r"\[CODEBOOK_WEIGHT_MAGNITUDE\].*Beam_idx 1"):
        load_locked_codebook(path, [_panel()], [0])


def test_codebook_normalized_to_total_power_one_refused(tmp_path: Path) -> None:
    """Weights of 1/sqrt(N) pass every other check and would read 10*log10(N) dB low."""
    path = _codebook_csv(tmp_path / "cb.csv", weight_scale=0.5)  # N = 4
    with pytest.raises(ValueError, match=r"\[CODEBOOK_WEIGHT_MAGNITUDE\].*magnitude 1"):
        load_locked_codebook(path, [_panel()], [0])


# --- R4 / R8 / R9 / R13 on the measurement side ------------------------------


def test_scan_beam_ids_two_rus(tmp_path: Path) -> None:
    """scan_beam_ids counts every RU's ids across files."""
    f1 = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1, 5])
    f2 = _measurement_csv(tmp_path / "ru2.csv", 2, [2, 7])
    counts = scan_beam_ids([_link(1, f1), _link(2, f2)])
    assert counts[1] == Counter({0: 1, 1: 1, 5: 1})
    assert counts[2] == Counter({2: 1, 7: 1})


def test_scan_counts_unmeasured_blank_row_as_no_beam(tmp_path: Path) -> None:
    """A row without RSRP never reaches the training target: its blank beam is fine."""
    f = tmp_path / "ru1.csv"
    f.write_text("time,Power_PCI_1,beam_idx_PCI_1\n0,-70.0,4\n1,,\n", encoding="utf-8")
    assert scan_beam_ids([_link(1, str(f))]) == {1: Counter({4: 1, -1: 1})}


@pytest.mark.parametrize("cell", ["-1", "-3"])
def test_scan_refuses_negative_beam_ids(tmp_path: Path, cell: str) -> None:
    """A negative beam value is an error even on a row without RSRP."""
    f = tmp_path / "ru1.csv"
    f.write_text(
        f"time,Power_PCI_1,beam_idx_PCI_1\n0,-70.0,4\n1,,{cell}\n", encoding="utf-8"
    )
    with pytest.raises(
        ValueError, match=r"\[NEGATIVE_BEAMS\] MEAS RU=1 UE=1 .* time 1: beam column"
    ):
        scan_beam_ids([_link(1, str(f))])


def test_scan_no_beam_column_counts_as_minus_one(tmp_path: Path) -> None:
    """A file without a beam column counts every row under -1."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1, 2], beam_column=False)
    counts = scan_beam_ids([_link(1, f)])
    assert counts == {1: Counter({-1: 3})}
    assert all(set(c) <= {-1} for c in counts.values())  # the R8 predicate


def _link(ru_id: int, path: str) -> MeasurementLink:
    """One ``cal.measurements`` entry for UE 1."""
    return MeasurementLink(ru_id=ru_id, ue_id=1, measurement_file=path)


def _gpx(path: str) -> Dict[int, int]:
    """GPX sample count for UE 1: one sample per data row of ``path``."""
    return {1: len(Path(path).read_text(encoding="utf-8").splitlines()) - 1}


def _window(path: str) -> range:
    """Timeline window over every GPX sample of ``path``'s UE."""
    return range(_gpx(path)[1])


def test_locked_codebook_accepts_per_ru_subsets(tmp_path: Path) -> None:
    """A locked codebook fixes the slot count for every RU."""
    # Under a locked codebook every RU shares the same rows, so RUs that
    # measured different subsets are fine and the slot count is the codebook's.
    f1 = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1])
    f2 = _measurement_csv(tmp_path / "ru2.csv", 2, [0, 3])
    links = [_link(1, f1), _link(2, f2)]
    # Without a lock the learning path maps the id union densely instead of
    # refusing per-RU subsets: ids {0, 1} and {0, 3} become 3 shared slots.
    unlocked = to_measured_links(
        links, gpx_samples_per_ue=_gpx(f1), time_window=_window(f1)
    )
    assert unlocked.num_beam_slots == 3
    assert list(unlocked.beam_ids) == [0, 1, 3]
    parsed = to_measured_links(
        links,
        locked_num_beam_slots=4,
        gpx_samples_per_ue=_gpx(f1),
        time_window=_window(f1),
    )
    assert parsed.num_beam_slots == 4
    assert [list(link.beam_idx) for link in parsed.links] == [[0, 1], [0, 3]]
    with pytest.raises(ValueError, match="exceeds the ingested codebook"):
        to_measured_links(
            links,
            locked_num_beam_slots=3,
            gpx_samples_per_ue=_gpx(f1),
            time_window=_window(f1),
        )


def test_invalid_codebook_errors_before_r8(tmp_path: Path) -> None:
    """R14 fires before the R8 no-beam check."""
    # R14 must fire even when the measurements carry no beam column, instead
    # of the R8 "ignored" warning hiding a codebook that can never apply.
    codebook = _codebook_csv(tmp_path / "cb.csv")
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1], beam_column=False)
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=codebook)),
        measurements=[_link(1, f)],
    )
    ssr = SimpleNamespace(
        panels=[_panel(h=1, v=1)], ru_infos=[SimpleNamespace(panel_id=[0])]
    )
    facts = CalibrationParamFacts()
    with pytest.raises(ValueError, match="single element"):
        _ingest_codebook(
            cast(SimConfigCalibration, cal_cfg),
            cast(StartSimResult, ssr),
            CalibrationParams(native=facts),
        )


def test_unknown_measured_beam_id_fails_loud(tmp_path: Path) -> None:
    """A measured beam id outside the codebook voids the run."""
    # One good id (0) and one the codebook lacks (7): the ingest must raise
    # the labeled error instead of silently dropping the unexplained sample.
    codebook = _codebook_csv(tmp_path / "cb.csv")
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 7])
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=codebook)),
        measurements=[_link(1, f)],
    )
    ssr = SimpleNamespace(
        panels=[_panel(h=2, v=2)], ru_infos=[SimpleNamespace(panel_id=[0])]
    )
    facts = CalibrationParamFacts()
    with pytest.raises(ValueError, match=r"\[BEAMS_UNKNOWN_IDS\] RU 1.*\b7\b"):
        _ingest_codebook(
            cast(SimConfigCalibration, cal_cfg),
            cast(StartSimResult, ssr),
            CalibrationParams(native=facts),
        )


def test_unknown_id_message_names_the_entry_ru_not_the_header(tmp_path: Path) -> None:
    """The cal.measurements entry owns the RU id, the file header does not."""
    codebook = _codebook_csv(tmp_path / "cb.csv")
    # The header says PCI 1, the entry that points at this file says RU 2.
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 7])
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=codebook)),
        measurements=[_link(2, f)],
    )
    ssr = SimpleNamespace(panels=[_panel()], ru_infos=[SimpleNamespace(panel_id=[0])])
    facts = CalibrationParamFacts()
    with pytest.raises(ValueError, match=r"\[BEAMS_UNKNOWN_IDS\] RU 2\b.*\b7\b"):
        _ingest_codebook(
            cast(SimConfigCalibration, cal_cfg),
            cast(StartSimResult, ssr),
            CalibrationParams(native=facts),
        )


def test_old_format_boolean_is_refused(tmp_path: Path) -> None:
    """The retired 0/1 boolean form fails the parse with the labeled error."""
    path = tmp_path / "cb.csv"
    good = Path(_codebook_csv(tmp_path / "good.csv")).read_text(encoding="utf-8")
    path.write_text(
        good.replace("DualPolarized False", "DualPolarized 0"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="DualPolarized.*True.*False"):
        load_locked_codebook(str(path), [_panel()], [0])


def test_old_format_wavelength_spacing_is_refused(tmp_path: Path) -> None:
    """A wavelength-valued spacing (0.5) cannot pass as millimetres."""
    path = tmp_path / "cb.csv"
    good = Path(_codebook_csv(tmp_path / "good.csv")).read_text(encoding="utf-8")
    spacing_match = re.search(r"HorizontalSpacing ([0-9.]+)", good)
    assert spacing_match is not None
    old_mm = spacing_match.group(1)
    stale = good.replace(f"HorizontalSpacing {old_mm}", "HorizontalSpacing 0.5")
    stale = stale.replace(f"VerticalSpacing {old_mm}", "VerticalSpacing 0.5")
    path.write_text(stale, encoding="utf-8")
    with pytest.raises(ValueError, match="[Ss]pacing"):
        load_locked_codebook(str(path), [_panel()], [0])


def test_locked_parse_maps_campaign_ids_in_memory(tmp_path: Path) -> None:
    """Campaign ids map to codebook slots at parse, files stay untouched."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [344, 355])
    before = Path(f).read_text(encoding="utf-8")
    parsed = to_measured_links(
        [_link(1, f)],
        locked_num_beam_slots=2,
        locked_id_to_slot={344: 0, 355: 1},
        gpx_samples_per_ue=_gpx(f),
        time_window=_window(f),
    )
    assert list(parsed.links[0].beam_idx) == [0, 1]
    assert parsed.num_beam_slots == 2
    assert Path(f).read_text(encoding="utf-8") == before


def test_empty_beam_cell_fails_in_locked_ingest(tmp_path: Path) -> None:
    """R9: with an ingested codebook an empty beam cell is a hard input error."""
    # Silently dropping the row starves the link's timeline and kills the
    # run much later with a coverage error; the ingest must fail loud instead.
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [344, None])
    with pytest.raises(ValueError, match=r"\[BEAMS_EMPTY_CELL\].*time 1"):
        scan_beam_ids([_link(1, f)])
    codebook = _codebook_csv(tmp_path / "cb.csv", beam_ids=(344, 355))
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=codebook)),
        measurements=[_link(1, f)],
    )
    ssr = SimpleNamespace(panels=[_panel()], ru_infos=[SimpleNamespace(panel_id=[0])])
    facts = CalibrationParamFacts()
    with pytest.raises(ValueError, match=r"\[BEAMS_EMPTY_CELL\]"):
        _ingest_codebook(
            cast(SimConfigCalibration, cal_cfg),
            cast(StartSimResult, ssr),
            CalibrationParams(native=facts),
        )


def test_non_numeric_beam_cell_fails_in_locked_ingest(tmp_path: Path) -> None:
    """R9: a non-numeric beam cell is refused like an empty one."""
    f = tmp_path / "ru1.csv"
    f.write_text("time,Power_PCI_1,beam_idx_PCI_1\n0,-70.0,344\n1,-71.0,abc\n")
    with pytest.raises(ValueError, match=r"\[BEAMS_EMPTY_CELL\].*time 1.*'abc'"):
        scan_beam_ids([_link(1, str(f))])


@pytest.mark.parametrize("cell", ["6.9", "-2.5", "inf"])
def test_fractional_beam_id_refused_in_locked_ingest(tmp_path: Path, cell: str) -> None:
    """A beam cell that is not a whole number never truncates onto another row."""
    codebook = _codebook_csv(tmp_path / "cb.csv", beam_ids=(5, 6, 7))
    f = tmp_path / "ru1.csv"
    f.write_text(
        f"time,Power_PCI_1,beam_idx_PCI_1\n0,-70.0,5\n1,-71.0,{cell}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"\[BEAMS_NON_INTEGER_ID\].*time 1"):
        scan_beam_ids([_link(1, str(f))])
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=codebook)),
        measurements=[_link(1, str(f))],
    )
    ssr = SimpleNamespace(panels=[_panel()], ru_infos=[SimpleNamespace(panel_id=[0])])
    facts = CalibrationParamFacts()
    with pytest.raises(ValueError, match=r"\[BEAMS_NON_INTEGER_ID\]"):
        _ingest_codebook(
            cast(SimConfigCalibration, cal_cfg),
            cast(StartSimResult, ssr),
            CalibrationParams(native=facts),
        )


def test_whole_number_float_beam_id_is_accepted(tmp_path: Path) -> None:
    """A beam column read as floats (6.0) still names row 6."""
    f = tmp_path / "ru1.csv"
    f.write_text("time,Power_PCI_1,beam_idx_PCI_1\n0,-70.0,6.0\n1,,\n")
    assert scan_beam_ids([_link(1, str(f))]) == {1: Counter({6: 1, -1: 1})}


@pytest.mark.parametrize("path", ["", "   "])
def test_blank_codebook_path_refused_by_the_config(path: str) -> None:
    """A declared codebook with an empty or blank path is not silently dropped."""
    with pytest.raises(ValueError, match=r"\[CODEBOOK_PATH_EMPTY\]"):
        CalBeamsCodebook(path=path)


def test_empty_codebook_payload_refused_by_the_config() -> None:
    """``beams: {codebook: {}}`` declares a codebook without a path."""
    with pytest.raises(ValueError, match=r"\[CODEBOOK_PATH_EMPTY\]"):
        SimConfigCalibration(beams={"codebook": {}})  # type: ignore[arg-type]


@pytest.mark.parametrize("path", ["", "   "])
def test_ingest_refuses_blank_codebook_path(path: str) -> None:
    """The ingest does not skip a declared codebook whose path is blank."""
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=path)), measurements=[]
    )
    with pytest.raises(ValueError, match=r"\[CODEBOOK_PATH_EMPTY\]"):
        _ingest_codebook(
            cast(SimConfigCalibration, cal_cfg),
            cast(StartSimResult, SimpleNamespace(panels=[], ru_infos=[])),
            CalibrationParams(native=CalibrationParamFacts()),
        )


def test_empty_beam_cell_skipped_without_codebook(tmp_path: Path) -> None:
    """Without an ingested codebook the row is dropped at parse, as before."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [344, None, 355])
    parsed = to_measured_links(
        [_link(1, f)], gpx_samples_per_ue=_gpx(f), time_window=_window(f)
    )
    assert list(parsed.beam_ids) == [344, 355]
    assert len(parsed.links[0].beam_idx) == 2


def test_locked_parse_refuses_unknown_id(tmp_path: Path) -> None:
    """Defense in depth: an id past the ingest scan still fails loud."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [344, 7])
    with pytest.raises(ValueError, match=r"\[BEAMS_UNKNOWN_IDS\].*\b7\b"):
        to_measured_links(
            [_link(1, f)],
            locked_num_beam_slots=2,
            locked_id_to_slot={344: 0, 355: 1},
            gpx_samples_per_ue=_gpx(f),
            time_window=_window(f),
        )


def test_locked_parse_empty_map_refuses_every_id(tmp_path: Path) -> None:
    """An empty id map names no beam, so no measured id passes as a raw slot."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1])
    with pytest.raises(ValueError, match=r"\[BEAMS_UNKNOWN_IDS\]"):
        to_measured_links(
            [_link(1, f)],
            locked_num_beam_slots=2,
            locked_id_to_slot={},
            gpx_samples_per_ue=_gpx(f),
            time_window=_window(f),
        )


def test_ingest_leaves_config_and_files_untouched(tmp_path: Path) -> None:
    """A second ingest on the same config works: nothing persistent mutates."""
    codebook = _codebook_csv(tmp_path / "cb.csv")
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1])
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=codebook)),
        measurements=[_link(1, f)],
    )
    ssr = SimpleNamespace(panels=[_panel()], ru_infos=[SimpleNamespace(panel_id=[0])])
    before = Path(f).read_text(encoding="utf-8")
    for _ in range(2):
        facts = CalibrationParamFacts()
        params = CalibrationParams(native=facts)
        _ingest_codebook(
            cast(SimConfigCalibration, cal_cfg),
            cast(StartSimResult, ssr),
            params,
        )
        assert params.locked_beam_id_to_slot == {0: 0, 1: 1, 2: 2, 3: 3}
    assert cal_cfg.measurements[0].measurement_file == f
    assert Path(f).read_text(encoding="utf-8") == before
    # No remapped copy of the measurements lands in the staging directory.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cb.csv", "ru1.csv"]


def test_ingested_ids_map_to_slots_end_to_end(tmp_path: Path) -> None:
    """Non-identity ids land on file-order slots: codebook (7, 3), measured [3, 7]."""
    codebook = _codebook_csv(tmp_path / "cb.csv", beam_ids=(7, 3))
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [3, 7])
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=codebook)),
        measurements=[_link(1, f)],
    )
    ssr = SimpleNamespace(panels=[_panel()], ru_infos=[SimpleNamespace(panel_id=[0])])
    facts = CalibrationParamFacts()
    params = CalibrationParams(native=facts)
    _ingest_codebook(
        cast(SimConfigCalibration, cal_cfg), cast(StartSimResult, ssr), params
    )
    assert params.locked_beam_id_to_slot == {7: 0, 3: 1}
    assert facts.locked_codebook is not None
    # The call below is the one the calibration runner makes.
    parsed = to_measured_links(
        [_link(1, f)],
        int(facts.locked_codebook.shape[0]),
        locked_id_to_slot=params.locked_beam_id_to_slot,
        gpx_samples_per_ue=_gpx(f),
        time_window=_window(f),
    )
    assert list(parsed.links[0].beam_idx) == [1, 0]
    assert parsed.num_beam_slots == 2


def _ingest_with_targets(tmp_path: Path, on: Sequence[str]) -> CalibrationParamFacts:
    """Ingest a codebook with exactly the named cal.targets switched on."""
    codebook = _codebook_csv(tmp_path / "cb.csv")
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1])
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=codebook)),
        measurements=[_link(1, f)],
    )
    ssr = SimpleNamespace(panels=[_panel()], ru_infos=[SimpleNamespace(panel_id=[0])])
    facts = CalibrationParamFacts()
    targets = facts.targets
    for name in ("Materials", "VegMaterials", "RUs", "RUsBeams", "UEs"):
        setattr(targets, name, name in on)
    facts.targets = targets
    _ingest_codebook(
        cast(SimConfigCalibration, cal_cfg),
        cast(StartSimResult, ssr),
        CalibrationParams(native=facts),
    )
    return facts


def test_ingest_disables_only_rusbeams(tmp_path: Path) -> None:
    """R3: an ingested codebook turns off RUsBeams, RU training stays as set."""
    facts = _ingest_with_targets(tmp_path, ("RUs", "RUsBeams"))
    assert facts.targets.RUs
    assert not facts.targets.RUsBeams


def test_codebook_with_only_rusbeams_leaves_no_target(tmp_path: Path) -> None:
    """The codebook fixes the beams, so RUsBeams as the sole target is refused."""
    with pytest.raises(ValueError, match=r"\[BEAMS_NO_TARGET_LEFT\]") as excinfo:
        _ingest_with_targets(tmp_path, ("RUsBeams",))
    assert "Materials, VegMaterials, RUs or UEs" in str(excinfo.value)


def test_codebook_keeps_the_other_targets(tmp_path: Path) -> None:
    """A codebook plus another target runs on the other target."""
    facts = _ingest_with_targets(tmp_path, ("RUsBeams", "UEs"))
    assert facts.targets.UEs
    assert not facts.targets.RUsBeams


def test_second_ingest_clears_stale_locked_codebook(tmp_path: Path) -> None:
    """A re-run whose measurements lost their beam ids drops the old lock."""
    # native persists across RunCalibration calls in one server lifetime: if
    # the files at the same paths change to carry no beam index, the second
    # ingest must not leave the first run's weights locked.
    codebook = _codebook_csv(tmp_path / "cb.csv")
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1])
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=codebook)),
        measurements=[_link(1, f)],
    )
    ssr = SimpleNamespace(panels=[_panel()], ru_infos=[SimpleNamespace(panel_id=[0])])
    facts = CalibrationParamFacts()
    _ingest_codebook(
        cast(SimConfigCalibration, cal_cfg),
        cast(StartSimResult, ssr),
        CalibrationParams(native=facts),
    )
    assert facts.locked_codebook is not None
    _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1], beam_column=False)
    # The second run stops with [BEAMS_NO_COLUMNS], with the old lock dropped.
    with pytest.raises(ValueError, match=r"\[BEAMS_NO_COLUMNS\]"):
        _ingest_codebook(
            cast(SimConfigCalibration, cal_cfg),
            cast(StartSimResult, ssr),
            CalibrationParams(native=facts),
        )
    assert facts.locked_codebook is None


# --- C-c: no codebook export when ingested (R3) -----------------------------


def test_export_gate_when_locked(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """R3: nothing is exported when the codebook was ingested."""
    facts = CalibrationParamFacts()
    facts.locked_codebook = torch.ones((2, 4), dtype=torch.complex64)
    params = CalibrationParams(native=facts)
    writer = build_codebook_writer(params)
    fake = {1: object()}  # never rendered: the gate returns before touching it
    with caplog.at_level(logging.INFO):
        assert writer(fake) == []
    assert "no codebook is exported" in caplog.text
    assert not (tmp_path / "Calibrated").exists()


def test_facts_round_trip_locked_codebook() -> None:
    """The locked tensor crosses the facts record unchanged."""
    weights = torch.arange(8, dtype=torch.float32).reshape(2, 4).to(torch.complex64)
    facts = CalibrationParamFacts(locked_codebook=weights)
    assert torch.equal(facts.locked_codebook, weights)
    assert CalibrationParamFacts().locked_codebook is None
    assert isinstance(Codebook, type)  # the parser's record type is bound


# --- BEAM-D3: beam training needs a beam column ------------------------------


def _facts_training_beams() -> CalibrationParams:
    """Facts with cal.targets.RUsBeams true and no codebook."""
    facts = CalibrationParamFacts()
    targets = facts.targets
    targets.RUsBeams = True
    facts.targets = targets
    return CalibrationParams(native=facts)


def test_rus_beams_without_a_beam_column_is_refused(tmp_path: Path) -> None:
    """A beam-training run with no beam column names the target, the file and the fix."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1], beam_column=False)
    cal_cfg = SimpleNamespace(beams=None, measurements=[_link(1, f)])
    with pytest.raises(ValueError, match="BEAMS_NO_BEAM_COLUMN") as excinfo:
        _check_beam_column_contract(
            cast(SimConfigCalibration, cal_cfg), _facts_training_beams()
        )
    message = str(excinfo.value)
    assert "cal.targets.RUsBeams" in message
    assert "ru1.csv" in message
    assert "Add the beam column" in message
    for column in ("PCI_<ru>_beam", "beam_idx_PCI_<ru>", "beam_idx<ru>"):
        assert column in message


def test_rus_beams_with_a_beam_column_passes(tmp_path: Path) -> None:
    """A beam column on the measured rows is the contract; the run proceeds."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1, 3])
    cal_cfg = SimpleNamespace(beams=None, measurements=[_link(1, f)])
    _check_beam_column_contract(
        cast(SimConfigCalibration, cal_cfg), _facts_training_beams()
    )


def test_no_beam_column_passes_when_beams_are_not_trained(tmp_path: Path) -> None:
    """Single-element measurements without a beam column need no codebook."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1], beam_column=False)
    cal_cfg = SimpleNamespace(beams=None, measurements=[_link(1, f)])
    facts = CalibrationParamFacts()
    _check_beam_column_contract(
        cast(SimConfigCalibration, cal_cfg), CalibrationParams(native=facts)
    )


# --- BEAM-D5: beamformed measurements need a codebook or beam training -------


def test_beam_column_without_codebook_or_beam_training_is_refused(
    tmp_path: Path,
) -> None:
    """A beam column with no beam source names the RU, the file and both fixes."""
    f = _measurement_csv(tmp_path / "ru7.csv", 7, [0, 1, 3])
    cal_cfg = SimpleNamespace(beams=None, measurements=[_link(7, f)])
    facts = CalibrationParamFacts()
    with pytest.raises(ValueError, match="BEAMS_NO_CODEBOOK") as excinfo:
        _check_beam_column_contract(
            cast(SimConfigCalibration, cal_cfg), CalibrationParams(native=facts)
        )
    message = str(excinfo.value)
    assert "RU [7]" in message
    assert "ru7.csv" in message
    assert "cal.beams.codebook" in message
    assert "cal.targets.RUsBeams" in message


def test_beam_column_with_an_ingested_codebook_passes(tmp_path: Path) -> None:
    """An ingested codebook is the beam source; the contract holds."""
    f = _measurement_csv(tmp_path / "ru7.csv", 7, [0, 1, 3])
    cal_cfg = SimpleNamespace(beams=None, measurements=[_link(7, f)])
    facts = CalibrationParamFacts()
    facts.locked_codebook = torch.ones((4, 4), dtype=torch.complex64)
    _check_beam_column_contract(
        cast(SimConfigCalibration, cal_cfg), CalibrationParams(native=facts)
    )


# --- BEAM-D6: a learned dual-pol codebook re-ingests --------------------------


def _export_learned_dual_pol_codebook(
    tmp_path: Path, beam_ids: Sequence[int] = (344, 355)
) -> Tuple[str, SimpleNamespace, torch.Tensor]:
    """Export a 2x2 dual-pol codebook the way a beam-learning run does.

    Returns the CSV path, the panel, and the spatial ``[B, H*V]`` rows the
    forward used; the file carries both ports of every element.
    """
    panel = _panel(dual=True)
    spatial = torch.tensor(
        [[_unit_weight(b, i) for i in range(4)] for b in beam_ids],
        dtype=torch.complex64,
    )
    codebook = generate_ru_codebook(
        ru_id=1,
        panel=panel,
        ru_idx=0,
        ru_angles_np=np.zeros((1, len(beam_ids), 3)),
        effective_weights=spatial.numpy().astype(np.complex128),
        beam_ids=beam_ids,
    )
    assert codebook is not None
    path = tmp_path / "RU_1_codebook.csv"
    path.write_text(render_codebook_csv(codebook), encoding="utf-8")
    return str(path), panel, spatial


def _with_rolls(path: Path, first: float, second: float) -> None:
    text = path.read_text(encoding="utf-8")
    roll = f"\nRollAngleFirstPolarization {first}\nRollAngleSecondPolarization {second}"
    path.write_text(text.replace("\n\nBeam_idx", roll + "\n\nBeam_idx"), "utf-8")


def test_codebook_roll_mismatch_is_logged_and_the_panel_roll_applies(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A header roll other than the panel's logs a warning; single-pol checks port 1."""
    path = Path(_codebook_csv(tmp_path / "cb.csv"))
    _with_rolls(path, 45.0, 0.0)
    caplog.set_level(logging.WARNING)
    assert load_locked_codebook(str(path), [_panel()], [0])[0].shape == (4, 4)
    assert "[ROLL_MISMATCH] codebook cb.csv: header roll 45/0 deg" in caplog.text
    assert "antenna_roll_angle_second_polz_degree" in caplog.text
    caplog.clear()
    load_locked_codebook(str(path), [_panel(roll_deg=(45.0, 90.0))], [0])
    assert "[ROLL_MISMATCH]" not in caplog.text


def test_shared_codebook_accepts_panels_that_differ_only_in_roll(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two RUs whose calibrated panels differ only in roll share one codebook."""
    path = Path(_codebook_csv(tmp_path / "cb.csv"))
    panels = [_panel(), _panel(roll_deg=(5.0, 95.0))]
    caplog.set_level(logging.WARNING)
    assert load_locked_codebook(str(path), panels, [0, 1])[0].shape == (4, 4)
    assert "[ROLL_MISMATCH]" not in caplog.text
    _with_rolls(path, 0.0, 90.0)
    assert load_locked_codebook(str(path), panels, [0, 1])[0].shape == (4, 4)
    assert caplog.text.count("[ROLL_MISMATCH]") == 1
    assert "panel's 5/95 deg" in caplog.text


def test_absent_roll_keys_take_the_panel_roll(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A dual-pol codebook without roll keys ingests silently; a stated roll is logged."""
    path, panel, _ = _export_learned_dual_pol_codebook(tmp_path)
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    text = "\n".join(line for line in lines if not line.startswith("RollAngle")) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    caplog.set_level(logging.WARNING)
    assert load_locked_codebook(path, [panel], [0])[0].shape == (2, 4)
    assert "[ROLL_MISMATCH]" not in caplog.text
    _with_rolls(Path(path), 0.0, 0.0)
    assert load_locked_codebook(path, [panel], [0])[0].shape == (2, 4)
    assert "[ROLL_MISMATCH]" in caplog.text


def test_exported_codebook_reingests_against_the_calibrated_panel(
    tmp_path: Path,
) -> None:
    """Export with a learned roll, re-ingest against the calibrated panel's rolls."""
    codebook = generate_ru_codebook(
        ru_id=1,
        panel=_panel(dual=True, roll_deg=(10.0, 100.0)),
        ru_idx=0,
        ru_angles_np=np.full((1, 1, 3), math.radians(5.0)),
        effective_weights=np.ones((1, 4), dtype=np.complex128),
        beam_ids=[0],
    )
    assert codebook is not None
    path = tmp_path / "RU_1_codebook.csv"
    path.write_text(render_codebook_csv(codebook), encoding="utf-8")
    calibrated = _panel(dual=True, roll_deg=(15.0, 105.0))
    weights, _ = load_locked_codebook(str(path), [calibrated], [0])
    assert weights.shape == (1, 4)


def test_learned_dual_pol_codebook_round_trips(tmp_path: Path) -> None:
    """The dual-pol file calibration exports is accepted back, spatial rows verbatim."""
    path, panel, spatial = _export_learned_dual_pol_codebook(tmp_path)
    text = Path(path).read_text(encoding="utf-8")
    assert "DualPolarized True" in text and "Ant_re_7" in text
    weights, id_to_slot = load_locked_codebook(path, [panel], [0])
    assert weights.shape == (2, 4)
    assert torch.equal(weights, spatial)
    assert id_to_slot == {344: 0, 355: 1}


def test_dual_pol_codebook_with_differing_ports_refused(tmp_path: Path) -> None:
    """A dual-pol row whose two ports differ on one element stays refused."""
    path, panel, _ = _export_learned_dual_pol_codebook(tmp_path)
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    # Last row is Beam_idx 355: flip the sign of the second port of element 0
    # (Ant_re_1), magnitude stays 1 so only the port rule can refuse it.
    cells = lines[-1].split(", ")
    cells[5] = repr(-float(cells[5]))
    lines[-1] = ", ".join(cells)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"dual-polarized.*Beam_idx 355"):
        load_locked_codebook(path, [panel], [0])


@pytest.mark.parametrize("delta,accepted", [(1e-8, True), (5e-7, True), (1e-3, False)])
def test_dual_pol_ports_match_within_tolerance(
    tmp_path: Path, delta: float, accepted: bool
) -> None:
    """Ports differing by float rounding (<= 1e-6) are accepted, 1e-3 is refused."""
    path, panel, _ = _export_learned_dual_pol_codebook(tmp_path)
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    # Last row is Beam_idx 355: move the second port of element 0 (Ant_re_1).
    cells = lines[-1].split(", ")
    cells[5] = repr(float(cells[5]) + delta)
    lines[-1] = ", ".join(cells)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if accepted:
        weights, _ = load_locked_codebook(path, [panel], [0])
        assert weights.shape == (2, 4)
    else:
        with pytest.raises(ValueError, match=r"within 1e-06.*Beam_idx 355"):
            load_locked_codebook(path, [panel], [0])


def test_codebook_without_beam_columns_fails(tmp_path: Path) -> None:
    """A codebook with no beam column in any measurement file stops the run."""
    codebook = _codebook_csv(tmp_path / "cb.csv")
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1], beam_column=False)
    cal_cfg = SimpleNamespace(
        beams=SimpleNamespace(codebook=SimpleNamespace(path=codebook)),
        measurements=[_link(1, f)],
    )
    ssr = SimpleNamespace(panels=[_panel()], ru_infos=[SimpleNamespace(panel_id=[0])])
    facts = CalibrationParamFacts()
    with pytest.raises(ValueError, match=r"\[BEAMS_NO_COLUMNS\] cal.beams.codebook"):
        _ingest_codebook(
            cast(SimConfigCalibration, cal_cfg),
            cast(StartSimResult, ssr),
            CalibrationParams(native=facts),
        )


@pytest.mark.parametrize(
    "ru_panel_mhz,ue_panel_mhz,passes",
    [(3500.0, FREQ_MHZ, False), (FREQ_MHZ, 3500.0, False), (FREQ_MHZ, FREQ_MHZ, True)],
)
def test_carrier_and_panels_share_one_frequency(
    ru_panel_mhz: float, ue_panel_mhz: float, passes: bool
) -> None:
    """RU carrier, RU panel and UE panel frequencies must agree."""
    ssr = SimpleNamespace(
        panels=[_panel(freq_mhz=ru_panel_mhz), _panel(h=1, v=1, freq_mhz=ue_panel_mhz)],
        ru_infos=[SimpleNamespace(tx_id=1, panel_id=[0], carrier_freq=FREQ_MHZ * 1e6)],
        ue_infos=[SimpleNamespace(rx_id=1, panel_id=[1])],
    )
    if passes:
        require_one_frequency(cast(StartSimResult, ssr))
    else:
        with pytest.raises(ValueError, match=r"\[FREQ_MISMATCH\] RU 1 carrier="):
            require_one_frequency(cast(StartSimResult, ssr))


def test_codebook_frequency_must_match_the_carrier(tmp_path: Path) -> None:
    """A 3500 MHz codebook against a 3619 MHz carrier and panel stops the run."""
    path = _codebook_csv(tmp_path / "cb.csv", freq_hz=3500e6)
    with pytest.raises(ValueError, match=r"\[FREQ_MISMATCH\] codebook .*Frequency_Hz"):
        load_locked_codebook(path, [_panel()], [0])

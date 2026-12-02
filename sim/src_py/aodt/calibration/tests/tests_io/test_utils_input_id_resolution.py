# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for measurement-CSV column decoding and ID resolution."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

try:
    import pandas as pd
except ImportError as exc:
    pytest.skip(f"Missing dependency: {exc}", allow_module_level=True)

from aodt.calibration.adapters.measurements import (
    _detect_naming_family,
    _standardize_ue_id,
    detect_csv_columns,
    extract_row_measurements,
    to_measured_links,
    validate_csv_consistency,
)
from aodt.calibration.adapters.measurement_entries import log_calibration_input_sources
from aodt.calibration.models import MeasurementLink


class TestStandardizeUeId:
    """Tests for UE id normalization inputs."""

    def test_plain_int(self) -> None:
        """Preserve a plain integer UE id."""
        print("\n[_standardize_ue_id] plain int 42")
        result = _standardize_ue_id(42)
        print(f"  input=42  result={result}  type={type(result)}")
        assert result == 42
        assert isinstance(result, int)

    def test_plain_int_zero(self) -> None:
        """Preserve zero as a valid UE id."""
        print("\n[_standardize_ue_id] plain int 0")
        result = _standardize_ue_id(0)
        print(f"  input=0  result={result}")
        assert result == 0

    def test_negative_int(self) -> None:
        """Preserve negative integer UE ids."""
        print("\n[_standardize_ue_id] negative int -5")
        result = _standardize_ue_id(-5)
        print(f"  input=-5  result={result}")
        assert result == -5

    def test_string_digit(self) -> None:
        """Convert a digit string into an integer UE id."""
        print("\n[_standardize_ue_id] string '7'")
        result = _standardize_ue_id("7")
        print(f"  input='7'  result={result}  type={type(result)}")
        assert result == 7
        assert isinstance(result, int)

    def test_string_negative_digit(self) -> None:
        """Convert a negative digit string into an integer UE id."""
        print("\n[_standardize_ue_id] string '-3'")
        result = _standardize_ue_id("-3")
        print(f"  input='-3'  result={result}")
        assert result == -3

    def test_tensor_string_integer(self) -> None:
        """Convert a tensor-formatted integer string."""
        print("\n[_standardize_ue_id] tensor string 'tensor(5)'")
        result = _standardize_ue_id("tensor(5)")
        print(f"  input='tensor(5)'  result={result}  type={type(result)}")
        assert result == 5
        assert isinstance(result, int)

    def test_tensor_string_float_whole(self) -> None:
        """Convert a whole-valued tensor float string into an integer."""
        print("\n[_standardize_ue_id] tensor string 'tensor(3.0)'")
        result = _standardize_ue_id("tensor(3.0)")
        print(f"  input='tensor(3.0)'  result={result}  type={type(result)}")
        assert result == 3
        assert isinstance(result, int)

    def test_tensor_string_float_fractional(self) -> None:
        """Keep a fractional tensor float string as a float value."""
        print("\n[_standardize_ue_id] tensor string 'tensor(2.5)'")
        result = _standardize_ue_id("tensor(2.5)")
        print(f"  input='tensor(2.5)'  result={result}  type={type(result)}")
        assert result == 2.5
        assert isinstance(result, float)

    def test_tensor_string_negative(self) -> None:
        """Convert a negative tensor-formatted integer string."""
        print("\n[_standardize_ue_id] tensor string 'tensor(-1)'")
        result = _standardize_ue_id("tensor(-1)")
        print(f"  input='tensor(-1)'  result={result}")
        assert result == -1

    def test_float_input(self) -> None:
        """Convert a whole-valued float input into an integer."""
        print("\n[_standardize_ue_id] float 4.0")
        result = _standardize_ue_id(4.0)
        print(f"  input=4.0  result={result}  type={type(result)}")
        assert result == 4

    def test_none_returns_none(self) -> None:
        """Return None unchanged for absent UE ids."""
        print("\n[_standardize_ue_id] None input")
        result = _standardize_ue_id(None)
        print(f"  input=None  result={result}")
        assert result is None

    def test_non_numeric_string(self) -> None:
        """Preserve a non-numeric string UE id."""
        print("\n[_standardize_ue_id] non-numeric string 'abc'")
        result = _standardize_ue_id("abc")
        print(f"  input='abc'  result={result}")
        assert result == "abc"

    def test_string_with_embedded_digits(self) -> None:
        """Extract embedded digits from a UE id string."""
        print("\n[_standardize_ue_id] string 'ue_12_extra'")
        result = _standardize_ue_id("ue_12_extra")
        print(f"  input='ue_12_extra'  result={result}")
        assert result == 12


class TestDetectCsvColumns:
    """Tests for CSV measurement-column detection."""

    def test_legacy_pci_pattern(self) -> None:
        """Detect the PCI_X_max_rsrp and PCI_X_beam_idx pattern."""
        print("\n[detect_csv_columns] legacy PCI_X pattern")
        df = pd.DataFrame(
            {
                "time": [0.0, 1.0],
                "PCI_1_max_rsrp": [-80.0, -90.0],
                "PCI_1_beam_idx": [3, 5],
                "PCI_2_max_rsrp": [-85.0, -95.0],
                "PCI_2_beam_idx": [1, 2],
            }
        )
        time_col, ue_col, pci_cols = detect_csv_columns(df)
        print(f"  time_col={time_col}  ue_col={ue_col}  pci_cols={pci_cols}")
        assert time_col == "time"
        assert ue_col is None
        assert len(pci_cols) == 2
        ru_ids = {ru for _, ru, _ in pci_cols}
        print(f"  detected ru_ids={ru_ids}")
        assert ru_ids == {1, 2}
        for _, _, bcol in pci_cols:
            assert bcol is not None, "beam column should be detected"

    def test_power_pci_pattern(self) -> None:
        """Detect the Power_PCI_X and beam_idx_PCI_X pattern."""
        print("\n[detect_csv_columns] Power_PCI_X pattern")
        df = pd.DataFrame(
            {
                "time": [0.0],
                "Power_PCI_5": [-70.0],
                "beam_idx_PCI_5": [8],
            }
        )
        time_col, _, pci_cols = detect_csv_columns(df)
        print(f"  time_col={time_col}  pci_cols={pci_cols}")
        assert len(pci_cols) == 1
        assert pci_cols[0][1] == 5
        assert pci_cols[0][2] is not None

    def test_alt_rsrp_pattern(self) -> None:
        """Detect the max_RSRPX[dBm] and beam_idxX pattern."""
        print("\n[detect_csv_columns] max_RSRPX[dBm] pattern")
        df = pd.DataFrame(
            {
                "time": [0.0],
                "max_RSRP3[dBm]": [-60.0],
                "beam_idx3": [2],
            }
        )
        _, _, pci_cols = detect_csv_columns(df)
        print(f"  pci_cols={pci_cols}")
        assert len(pci_cols) == 1
        assert pci_cols[0][1] == 3
        assert pci_cols[0][2] == "beam_idx3"

    def test_ue_id_column_detected(self) -> None:
        """Detect an explicit UE_id column."""
        print("\n[detect_csv_columns] UE_id column present")
        df = pd.DataFrame(
            {
                "time": [0.0],
                "UE_id": [42],
                "PCI_1_rsrp": [-80.0],
                "PCI_1_beam_idx": [0],
            }
        )
        _, ue_col, _ = detect_csv_columns(df)
        print(f"  ue_col={ue_col}")
        assert ue_col == "UE_id"

    @pytest.mark.parametrize("name", ["unique_id", "queue_id", "ue_device_id"])
    def test_ue_id_needs_the_exact_name(self, name: str) -> None:
        """Only a column named ue_id (any case, spaces stripped) is the UE_id."""
        df = pd.DataFrame({"time": [0.0], name: [7], "PCI_1_rsrp": [-80.0]})
        _, ue_col, _ = detect_csv_columns(df)
        assert ue_col is None
        _, ue_col, _ = detect_csv_columns(df.rename(columns={name: " UE_ID "}))
        assert ue_col == " UE_ID "

    def test_rsrp_and_beam_columns_need_the_exact_name(self) -> None:
        """Suffixed names are not RSRP or beam columns; exact names still are."""
        df = pd.DataFrame(
            {
                "time": [0.0],
                "PCI_1_rsrp_std": [1.0],
                "PCI_2_rsrp": [-80.0],
                "PCI_2_beam_idx_old": [4],
                " pci_2_beam_idx ": [3],
            }
        )
        _, _, pci_cols = detect_csv_columns(df)
        assert pci_cols == [("PCI_2_rsrp", 2, " pci_2_beam_idx ")]

    def test_missing_time_column_is_not_guessed(self) -> None:
        """Report no time column rather than guessing the first one."""
        print("\n[detect_csv_columns] no 'time' column -> None")
        df = pd.DataFrame(
            {
                "timestamp_ms": [100, 200],
                "PCI_1_rsrp": [-80.0, -90.0],
            }
        )
        time_col, _, _ = detect_csv_columns(df)
        print(f"  time_col={time_col}  (should be None)")
        assert time_col is None

    def test_empty_dataframe(self) -> None:
        """Return empty column metadata for an empty DataFrame."""
        print("\n[detect_csv_columns] empty DataFrame")
        df = pd.DataFrame()
        time_col, ue_col, pci_cols = detect_csv_columns(df)
        print(f"  time_col={time_col}  ue_col={ue_col}  pci_cols={pci_cols}")
        assert time_col is None
        assert ue_col is None
        assert not pci_cols

    def test_no_rsrp_columns(self) -> None:
        """Return no PCI groups when no RSRP columns exist."""
        print("\n[detect_csv_columns] no RSRP columns")
        df = pd.DataFrame(
            {
                "time": [0.0],
                "random_data": [123],
            }
        )
        time_col, _, pci_cols = detect_csv_columns(df)
        print(f"  time_col={time_col}  pci_cols={pci_cols}")
        assert time_col == "time"
        assert not pci_cols

    def test_rsrp_without_beam_col(self) -> None:
        """Detect an RSRP column even without a matching beam column."""
        print("\n[detect_csv_columns] RSRP present, beam missing")
        df = pd.DataFrame(
            {
                "time": [0.0],
                "PCI_1_rsrp": [-80.0],
            }
        )
        _, _, pci_cols = detect_csv_columns(df)
        print(f"  pci_cols={pci_cols}")
        assert len(pci_cols) == 1
        assert pci_cols[0][2] is None, "beam_col should be None"


class TestExtractRowMeasurements:
    """Tests for extracting row-level RSRP measurements."""

    @pytest.fixture
    def sample_row_and_cols(
        self,
    ) -> tuple[
        pd.Series,
        list[tuple[str, int, str | None]],
    ]:
        """Return a synthetic row with two PCI columns."""
        df = pd.DataFrame(
            {
                "PCI_1_rsrp": [-80.0],
                "PCI_1_beam_idx": [3],
                "PCI_2_rsrp": [-90.0],
                "PCI_2_beam_idx": [7],
            }
        )
        pci_columns: list[tuple[str, int, str | None]] = [
            ("PCI_1_rsrp", 1, "PCI_1_beam_idx"),
            ("PCI_2_rsrp", 2, "PCI_2_beam_idx"),
        ]
        return df.iloc[0], pci_columns

    def test_no_filter_returns_all(
        self,
        sample_row_and_cols: tuple[
            pd.Series,
            list[tuple[str, int, str | None]],
        ],
    ) -> None:
        """Return all row measurements when no beam filter is active."""
        row, pci_cols = sample_row_and_cols
        print("\n[extract_row_measurements] no filter (beam_idx_filter=-1)")
        result = extract_row_measurements(row, pci_cols, beam_idx_filter=-1)
        print(f"  result={result}")
        assert len(result) == 2
        ru_ids = {r[0] for r in result}
        assert ru_ids == {1, 2}

    def test_filter_specific_beam(
        self,
        sample_row_and_cols: tuple[
            pd.Series,
            list[tuple[str, int, str | None]],
        ],
    ) -> None:
        """Return only measurements matching the requested beam."""
        row, pci_cols = sample_row_and_cols
        print("\n[extract_row_measurements] filter beam_idx=3")
        result = extract_row_measurements(row, pci_cols, beam_idx_filter=3)
        print(f"  result={result}")
        assert len(result) == 1
        assert result[0] == (1, -80.0, 3)

    def test_filter_nonexistent_beam(
        self,
        sample_row_and_cols: tuple[
            pd.Series,
            list[tuple[str, int, str | None]],
        ],
    ) -> None:
        """Return no measurements for a missing beam filter."""
        row, pci_cols = sample_row_and_cols
        print("\n[extract_row_measurements] filter beam_idx=99 -> empty")
        result = extract_row_measurements(row, pci_cols, beam_idx_filter=99)
        print(f"  result={result}")
        assert len(result) == 0

    def test_nan_rsrp_skipped(self) -> None:
        """Skip rows whose RSRP value is NaN."""
        print("\n[extract_row_measurements] NaN RSRP -> skipped")
        df = pd.DataFrame(
            {
                "PCI_1_rsrp": [float("nan")],
                "PCI_1_beam_idx": [3],
            }
        )
        pci_cols: list[tuple[str, int, str | None]] = [
            ("PCI_1_rsrp", 1, "PCI_1_beam_idx")
        ]
        result = extract_row_measurements(
            df.iloc[0],
            pci_cols,
            beam_idx_filter=-1,
        )
        print(f"  result={result}")
        assert len(result) == 0

    def test_nan_beam_skipped(self) -> None:
        """Skip rows whose beam value is NaN."""
        print("\n[extract_row_measurements] NaN beam -> skipped")
        df = pd.DataFrame(
            {
                "PCI_1_rsrp": [-80.0],
                "PCI_1_beam_idx": [float("nan")],
            }
        )
        pci_cols: list[tuple[str, int, str | None]] = [
            ("PCI_1_rsrp", 1, "PCI_1_beam_idx")
        ]
        result = extract_row_measurements(
            df.iloc[0],
            pci_cols,
            beam_idx_filter=-1,
        )
        print(f"  result={result}")
        assert len(result) == 0

    def test_no_beam_column_returns_minus_one(self) -> None:
        """Use beam index -1 when no beam column exists."""
        print("\n[extract_row_measurements] no beam column -> beam_idx=-1")
        df = pd.DataFrame({"PCI_1_rsrp": [-75.0]})
        pci_cols: list[tuple[str, int, str | None]] = [("PCI_1_rsrp", 1, None)]
        result = extract_row_measurements(
            df.iloc[0],
            pci_cols,
            beam_idx_filter=-1,
        )
        print(f"  result={result}")
        assert len(result) == 1
        assert result[0] == (1, -75.0, -1)

    def test_non_numeric_beam_skipped(self) -> None:
        """Skip rows whose beam value is non-numeric."""
        print("\n[extract_row_measurements] non-numeric beam 'abc' -> skipped")
        df = pd.DataFrame(
            {
                "PCI_1_rsrp": [-80.0],
                "PCI_1_beam_idx": ["abc"],
            }
        )
        pci_cols: list[tuple[str, int, str | None]] = [
            ("PCI_1_rsrp", 1, "PCI_1_beam_idx")
        ]
        result = extract_row_measurements(
            df.iloc[0],
            pci_cols,
            beam_idx_filter=-1,
        )
        print(f"  result={result}")
        assert len(result) == 0


class TestDetectNamingFamily:
    """Tests for detecting CSV naming families."""

    def test_legacy_pci_family(self) -> None:
        """Detect the legacy PCI_* naming family."""
        print("\n[_detect_naming_family] PCI_* family")
        pci_cols: list[tuple[str, int, str | None]] = [
            ("PCI_1_max_rsrp", 1, "PCI_1_beam_idx")
        ]
        result = _detect_naming_family(pci_cols)
        print(f"  result='{result}'")
        assert result == "PCI_*"

    def test_power_pci_family(self) -> None:
        """Detect the Power_PCI_* naming family."""
        print("\n[_detect_naming_family] Power_PCI_* family")
        pci_cols: list[tuple[str, int, str | None]] = [
            ("Power_PCI_3", 3, "beam_idx_PCI_3")
        ]
        result = _detect_naming_family(pci_cols)
        print(f"  result='{result}'")
        assert result == "Power_PCI_*"

    def test_alt_rsrp_family(self) -> None:
        """Detect the max_RSRP* naming family."""
        print("\n[_detect_naming_family] max_RSRP* family")
        pci_cols: list[tuple[str, int, str | None]] = [
            ("max_RSRP2[dBm]", 2, "beam_idx2")
        ]
        result = _detect_naming_family(pci_cols)
        print(f"  result='{result}'")
        assert result == "max_RSRP*"

    def test_empty_returns_none(self) -> None:
        """Return none for an empty PCI column list."""
        print("\n[_detect_naming_family] empty pci_cols -> 'none'")
        result = _detect_naming_family([])
        print(f"  result='{result}'")
        assert result == "none"

    def test_unrecognized_columns(self) -> None:
        """Return none for unrecognized signal columns."""
        print("\n[_detect_naming_family] unrecognized column names")
        pci_cols: list[tuple[str, int, str | None]] = [("signal_strength", 1, None)]
        result = _detect_naming_family(pci_cols)
        print(f"  result='{result}'")
        assert result == "none"


class TestDetectAndBuildIntegration:
    """Integration tests for CSV detection and time mapping."""

    def test_full_pipeline_legacy_format(self) -> None:
        """Validate the legacy DataFrame detection pipeline."""
        print("\n[integration] legacy format pipeline")
        df = pd.DataFrame(
            {
                "time": [0.0, 1.0, 2.0],
                "UE_id": [10, 10, 10],
                "PCI_1_rsrp": [-80.0, -85.0, -90.0],
                "PCI_1_beam_idx": [3, 5, 7],
            }
        )
        time_col, ue_col, pci_cols = detect_csv_columns(df)
        print(f"  time_col={time_col}  ue_col={ue_col}  pci_cols={pci_cols}")
        assert time_col == "time"
        assert ue_col == "UE_id"
        assert len(pci_cols) == 1

        measurements = extract_row_measurements(
            df.iloc[0],
            pci_cols,
            beam_idx_filter=-1,
        )
        print(f"  row 0 measurements={measurements}")
        assert len(measurements) == 1
        assert measurements[0] == (1, -80.0, 3)

    def test_multi_pci_columns_all_patterns(self) -> None:
        """Detect multiple PCI columns across mixed naming patterns."""
        print("\n[integration] mixed naming patterns")
        df = pd.DataFrame(
            {
                "time": [0.0],
                "PCI_1_rsrp": [-80.0],
                "PCI_1_beam_idx": [3],
                "Power_PCI_2": [-70.0],
                "beam_idx_PCI_2": [5],
            }
        )
        _, _, pci_cols = detect_csv_columns(df)
        ru_ids = sorted([ru for _, ru, _ in pci_cols])
        print(f"  detected ru_ids={ru_ids}  count={len(pci_cols)}")
        assert 1 in ru_ids
        assert 2 in ru_ids


class TestValidateCsvConsistency:
    """Integration tests for CSV schema preflight."""

    def test_headers_with_trailing_spaces_match_detected_columns(
        self, tmp_path: Path
    ) -> None:
        """Validate data reads when CSV headers are normalized by detection."""
        print("\n[validate_csv_consistency] trailing spaces in CSV headers")
        csv_path = tmp_path / "measurements.csv"
        csv_path.write_text(
            "time ,UE_id ,PCI_1_rsrp ,PCI_1_beam_idx \n" + "0.0,10,-80.0,3\n",
            encoding="utf-8",
        )
        measurements = [
            MeasurementLink(
                ru_id=1,
                ue_id=10,
                measurement_file=str(csv_path),
            )
        ]

        status, message = validate_csv_consistency(measurements, {10: 1}, range(1))

        print(f"  status={status}  message={message}")
        assert status == 0
        assert message is None

    def test_file_without_time_column_fails_preflight(self, tmp_path: Path) -> None:
        """A CSV with no 'time' column is rejected by the pre-flight check."""
        csv_path = tmp_path / "ru1_ue10.csv"
        csv_path.write_text("UE_id,PCI_1_rsrp\n10,-80.0\n", encoding="utf-8")
        measurements = [
            MeasurementLink(ru_id=1, ue_id=10, measurement_file=str(csv_path))
        ]

        status, message = validate_csv_consistency(measurements, {10: 1}, range(1))

        assert status == -1
        assert message is not None
        assert "[TIME_COL] 'ru1_ue10.csv' has no 'time' column" in message

    def test_fractional_ue_id_is_a_mismatch(self, tmp_path: Path) -> None:
        """A UE_id of 10.5 is not UE 10: the pre-flight reports [ID_MISMATCH]."""
        csv_path = tmp_path / "ru1_ue10.csv"
        csv_path.write_text("time,UE_id,PCI_1_rsrp\n0,10.5,-80.0\n", encoding="utf-8")
        measurements = [
            MeasurementLink(ru_id=1, ue_id=10, measurement_file=str(csv_path))
        ]

        status, message = validate_csv_consistency(measurements, {10: 1}, range(1))

        assert status == -1
        assert message is not None
        assert "[ID_MISMATCH]" in message and "UE 10.5" in message

    def test_rsrp_column_count_fails_preflight(self, tmp_path: Path) -> None:
        """A per-link file needs exactly one RSRP column, checked in pre-flight.

        A misspelled header leaves none and a multi-RU export has several;
        both stop the run here, before the beam checks read the file.
        """
        files = {
            "none.csv": "time,PCI_1_RSRP_dBm,PCI_1_beam\n0,-80.0,0\n",
            "two.csv": "time,PCI_1_rsrp,PCI_2_rsrp\n0,-80.0,-90.0\n",
        }
        measurements = []
        for ru_id, (name, text) in enumerate(files.items(), start=1):
            (tmp_path / name).write_text(text, encoding="utf-8")
            measurements.append(
                MeasurementLink(
                    ru_id=ru_id, ue_id=10, measurement_file=str(tmp_path / name)
                )
            )

        status, message = validate_csv_consistency(measurements, {10: 1}, range(1))

        assert status == -1
        assert message is not None
        assert "[RSRP_COL] 'none.csv' has 0 RSRP columns" in message
        assert "[RSRP_COL] 'two.csv' has 2 RSRP columns" in message

    def test_non_utf8_files_are_reported_as_encoding(self, tmp_path: Path) -> None:
        """UTF-16 and Latin-1 files get [ENCODING]; UTF-8 with a BOM passes."""
        text = "time,UE_id,PCI_1_rsrp\n0,10,-80.0\n"
        files = {
            "utf16.csv": text.encode("utf-16"),
            "latin1.csv": (text + "1,10,-81.0 é\n").encode("latin-1"),
            "bom.csv": text.encode("utf-8-sig"),
        }
        measurements = []
        for ru_id, (name, raw) in enumerate(files.items(), start=1):
            (tmp_path / name).write_bytes(
                raw.replace(b"PCI_1", f"PCI_{ru_id}".encode())
            )
            measurements.append(
                MeasurementLink(
                    ru_id=ru_id, ue_id=10, measurement_file=str(tmp_path / name)
                )
            )

        status, message = validate_csv_consistency(measurements, {10: 1}, range(1))

        assert status == -1
        assert message is not None
        for name in ("utf16.csv", "latin1.csv"):
            assert (
                f"[ENCODING] '{name}' is not UTF-8; save the file as UTF-8" in message
            )
        assert "bom.csv" not in message

    def test_parsed_links_report_per_file_samples(self, tmp_path: Path) -> None:
        """Each CSV contributes its own samples; counts are never stacked."""
        csv_1 = tmp_path / "ru1_ue10.csv"
        csv_2 = tmp_path / "ru2_ue10.csv"
        csv_3 = tmp_path / "ru3_ue11_short.csv"
        csv_1.write_text(
            "time,Power_PCI_1\n0,-80.0\n1,-81.0\n2,-82.0\n",
            encoding="utf-8",
        )
        csv_2.write_text(
            "time,Power_PCI_2\n0,-83.0\n1,-84.0\n2,-85.0\n",
            encoding="utf-8",
        )
        csv_3.write_text(
            "time,Power_PCI_3\n0,-86.0\n1,-87.0\n",
            encoding="utf-8",
        )
        measurements = [
            MeasurementLink(
                ru_id=1,
                ue_id=10,
                measurement_file=str(csv_1),
            ),
            MeasurementLink(
                ru_id=2,
                ue_id=10,
                measurement_file=str(csv_2),
            ),
            MeasurementLink(
                ru_id=3,
                ue_id=11,
                measurement_file=str(csv_3),
            ),
        ]

        link_set = to_measured_links(
            measurements, gpx_samples_per_ue={10: 3, 11: 2}, time_window=range(2)
        )

        # Each file contributes its own samples, verbatim and unstacked; UE 11
        # has a shorter GPX trajectory, so its file is shorter.
        assert [len(link.timestamps) for link in link_set.links] == [3, 3, 2]
        assert [link.timestamps for link in link_set.links] == [
            [0.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
            [0.0, 1.0],
        ]
        # RSRP is read in dBm and handed over as watts.
        assert list(link_set.links[0].rsrp) == pytest.approx(
            [1e-11, 10**-11.1, 10**-11.2]
        )
        assert link_set.links[0].ru_id == 1
        assert link_set.links[2].ru_id == 3

    def test_file_length_must_match_gpx_samples(self, tmp_path: Path) -> None:
        """Every file has one raw row per GPX sample, NaN and empty rows count."""
        short = tmp_path / "ru1_ue10_short.csv"
        long = tmp_path / "ru2_ue10_long.csv"
        exact = tmp_path / "ru3_ue10_exact.csv"
        short.write_text("time,Power_PCI_1\n0,-80.0\n1,-81.0\n", encoding="utf-8")
        long.write_text(
            "time,Power_PCI_2\n0,-80.0\n1,-81.0\n2,-82.0\n3,-83.0\n",
            encoding="utf-8",
        )
        exact.write_text("time,Power_PCI_3\n0,-80.0\n1,nan\n2,\n", encoding="utf-8")
        gpx_samples = {10: 3}

        with pytest.raises(ValueError) as excinfo:
            to_measured_links(
                [
                    MeasurementLink(ru_id=1, ue_id=10, measurement_file=str(short)),
                    MeasurementLink(ru_id=2, ue_id=10, measurement_file=str(long)),
                ],
                gpx_samples_per_ue=gpx_samples,
                time_window=range(3),
            )
        message = str(excinfo.value)
        assert (
            "[MEAS_LENGTH] RU=1 UE=10 'ru1_ue10_short.csv' has 2 rows, "
            "the UE's GPX trajectory has 3 samples" in message
        )
        assert (
            "[MEAS_LENGTH] RU=2 UE=10 'ru2_ue10_long.csv' has 4 rows, "
            "the UE's GPX trajectory has 3 samples" in message
        )

        link_set = to_measured_links(
            [MeasurementLink(ru_id=3, ue_id=10, measurement_file=str(exact))],
            gpx_samples_per_ue=gpx_samples,
            time_window=range(2),
        )
        # The NaN and empty RSRP rows count toward the length, then drop at parse.
        assert list(link_set.links[0].timestamps) == [0.0]

    @pytest.mark.parametrize("times", ["0,1.5,2", "0,1,3", "-1,1,2", "0,,2"], ids=str)
    def test_time_must_be_gpx_sample_index(self, tmp_path: Path, times: str) -> None:
        """Fractional, past-GPX, negative or empty time values stop the run."""
        bad = tmp_path / "ru1_ue10_bad_time.csv"
        rows = "".join(f"{t},-80.0\n" for t in times.split(","))
        bad.write_text("time,Power_PCI_1\n" + rows, encoding="utf-8")

        with pytest.raises(ValueError, match=r"\[TIME_COL\] RU=1 UE=10"):
            to_measured_links(
                [MeasurementLink(ru_id=1, ue_id=10, measurement_file=str(bad))],
                gpx_samples_per_ue={10: 3},
                time_window=range(3),
            )

    def test_measured_ue_without_gpx_fails(self, tmp_path: Path) -> None:
        """Every measured UE needs a GPX trajectory, all offenders in one error."""
        files = {}
        for ue_id in (10, 11, 12):
            path = tmp_path / f"ru1_ue{ue_id}.csv"
            path.write_text("time,Power_PCI_1\n0,-80.0\n", encoding="utf-8")
            files[ue_id] = path

        with pytest.raises(ValueError) as excinfo:
            to_measured_links(
                [
                    MeasurementLink(ru_id=1, ue_id=u, measurement_file=str(p))
                    for u, p in files.items()
                ],
                gpx_samples_per_ue={10: 1},
                time_window=range(1),
            )
        message = str(excinfo.value)
        for ue_id in (11, 12):
            assert (
                f"[STATIC_UE] UE={ue_id} has no trajectory samples from the "
                "mobility model; calibration requires a GPX route with samples "
                "for every measured UE" in message
            )
        assert "UE=10" not in message

    @pytest.mark.parametrize("valid,passes", [(49, False), (50, True)])
    def test_link_needs_valid_rsrp_on_half_the_window(
        self, tmp_path: Path, valid: int, passes: bool
    ) -> None:
        """49 of 100 window steps with a valid RSRP fail, 50 pass."""
        path = tmp_path / "ru1_ue10.csv"
        rows = "".join(f"{t},{'-80.0' if t < valid else ''}\n" for t in range(100))
        path.write_text("time,Power_PCI_1\n" + rows, encoding="utf-8")

        status, message = validate_csv_consistency(
            [MeasurementLink(ru_id=1, ue_id=10, measurement_file=str(path))],
            {10: 100},
            range(100),
        )

        if passes:
            assert status == 0, message
        else:
            assert message is not None
            assert (
                "[LINK_COVERAGE] RU=1 UE=10 file='ru1_ue10.csv': 49/100 window "
                "steps (49%) have a valid RSRP, minimum 50%" in message
            )

    @pytest.mark.parametrize(
        "rsrp,passes", [(-170.0, False), (-10.0, False), (-60.0, True)]
    )
    def test_rsrp_is_per_re_range(
        self, tmp_path: Path, rsrp: float, passes: bool
    ) -> None:
        """Per-RE RSRP outside [-160, -20] dBm stops the run."""
        path = tmp_path / "ru1_ue10.csv"
        path.write_text(f"time,Power_PCI_1\n0,{rsrp}\n", encoding="utf-8")

        status, message = validate_csv_consistency(
            [MeasurementLink(ru_id=1, ue_id=10, measurement_file=str(path))],
            {10: 1},
            range(1),
        )

        if passes:
            assert status == 0, message
        else:
            assert message is not None
            assert (
                f"[RSRP_RANGE] 'ru1_ue10.csv' column 'Power_PCI_1': values "
                f"[{rsrp:.1f}, {rsrp:.1f}] dBm, per-RE RSRP expected in "
                "[-160, -20] dBm" in message
            )

    def test_non_numeric_rsrp_cells_fail(self, tmp_path: Path) -> None:
        """Text RSRP cells stop the run; empty and NaN cells mean no signal."""
        path = tmp_path / "ru1_ue10.csv"
        cells = ["-80.0", "", "nan", "-85 dBm", "N/A", '"-85,3"']
        rows = "".join(f"{t},{c}\n" for t, c in enumerate(cells))
        path.write_text("time,Power_PCI_1\n" + rows, encoding="utf-8")

        status, message = validate_csv_consistency(
            [MeasurementLink(ru_id=1, ue_id=10, measurement_file=str(path))],
            {10: 6},
            range(1),
        )

        assert status == -1 and message is not None
        for row, value in ((4, "-85 dBm"), (5, "N/A"), (6, "-85,3")):
            assert (
                f"[RSRP_NON_NUMERIC] file='ru1_ue10.csv' row {row} (time {row - 1}): "
                f"'{value}' is not a number; leave the cell empty for no signal"
                in message
            )
        assert "row 2 " not in message and "row 3 " not in message

    def test_timeline_end_must_fit_every_route(self, tmp_path: Path) -> None:
        """cal.timeline.end past a measured UE's last GPX index stops the run."""
        links = []
        for ue_id, samples in ((10, 3), (11, 5), (12, 4)):
            path = tmp_path / f"ru1_ue{ue_id}.csv"
            rows = "".join(f"{t},-80.0\n" for t in range(samples))
            path.write_text("time,Power_PCI_1\n" + rows, encoding="utf-8")
            links.append(
                MeasurementLink(ru_id=1, ue_id=ue_id, measurement_file=str(path))
            )

        status, message = validate_csv_consistency(
            links, {10: 3, 11: 5, 12: 4}, range(0, 5)
        )

        assert status == -1 and message is not None
        assert (
            "[TIMELINE_RANGE] last timeline index 4 is past the route of UE 10 "
            "(3 GPX samples, last index 2)" in message
        )
        assert (
            "[TIMELINE_RANGE] last timeline index 4 is past the route of UE 12 "
            "(4 GPX samples, last index 3)" in message
        )
        assert "UE 11" not in message

    def test_stepped_timeline_checks_the_last_sampled_index(
        self, tmp_path: Path
    ) -> None:
        """With step 2 the window 0..4 samples index 4, 0..5 too: a 5-sample route fits."""
        path = tmp_path / "ru1_ue10.csv"
        rows = "".join(f"{t},-80.0\n" for t in range(5))
        path.write_text("time,Power_PCI_1\n" + rows, encoding="utf-8")
        links = [MeasurementLink(ru_id=1, ue_id=10, measurement_file=str(path))]

        status, message = validate_csv_consistency(links, {10: 5}, range(0, 6, 2))

        assert status == 0, message

    def test_file_ids_must_match_entry(self, tmp_path: Path) -> None:
        """Header RU and UE_id column must equal the entry's ids, all in one error."""
        wrong_ru = tmp_path / "wrong_ru.csv"
        wrong_ru.write_text("time,Power_PCI_2\n0,-80.0\n", encoding="utf-8")
        wrong_ue = tmp_path / "wrong_ue.csv"
        wrong_ue.write_text("time,UE_id,Power_PCI_3\n0,11,-80.0\n", encoding="utf-8")
        good = tmp_path / "good.csv"
        good.write_text("time,UE_id,Power_PCI_4\n0,10,-80.0\n", encoding="utf-8")

        status, message = validate_csv_consistency(
            [
                MeasurementLink(ru_id=1, ue_id=10, measurement_file=str(wrong_ru)),
                MeasurementLink(ru_id=3, ue_id=10, measurement_file=str(wrong_ue)),
                MeasurementLink(ru_id=4, ue_id=10, measurement_file=str(good)),
            ],
            {10: 1},
            range(1),
        )

        assert status == -1 and message is not None
        assert (
            "[ID_MISMATCH] file='wrong_ru.csv': header RU 2 / UE none, "
            "cal.measurements entry RU 1 / UE 10" in message
        )
        assert (
            "[ID_MISMATCH] file='wrong_ue.csv': header RU 3 / UE 11, "
            "cal.measurements entry RU 3 / UE 10" in message
        )
        assert "good.csv" not in message

    def test_time_gpx_sample_indices_pass(self, tmp_path: Path) -> None:
        """Times 0..N-1 are the GPX sample indices and pass."""
        good = tmp_path / "ru1_ue10_good_time.csv"
        good.write_text("time,Power_PCI_1\n0,-80.0\n1,-81.0\n2,-82.0\n", "utf-8")

        link_set = to_measured_links(
            [MeasurementLink(ru_id=1, ue_id=10, measurement_file=str(good))],
            gpx_samples_per_ue={10: 3},
            time_window=range(3),
        )
        assert list(link_set.links[0].timestamps) == [0.0, 1.0, 2.0]


def test_input_source_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An existing local file logs LOCAL, a missing one logs its S3 key."""
    local = tmp_path / "ru1_ue1.csv"
    local.write_text("time\n", encoding="utf-8")
    with caplog.at_level(logging.INFO):
        log_calibration_input_sources([str(local), "runs/m/ru2_ue1.csv"], "bucket")
    assert f"calibration input ru1_ue1.csv <- LOCAL {local}" in caplog.text
    assert (
        "calibration input ru2_ue1.csv <- S3 bucket/runs/m/ru2_ue1.csv" in caplog.text
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

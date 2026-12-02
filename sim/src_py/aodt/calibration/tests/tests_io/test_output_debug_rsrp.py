# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schema contract for the ``indoor`` marks of ``timeseries/rsrp_vs_time_data.json``.

The e2e overlap check leaves indoor-dropped samples out on both sides, so each
series carries one mark per sample. The mark is an added key: a reader of the
four original keys parses the document unchanged.
"""

import json
from pathlib import Path
from typing import Dict, List

from aodt.calibration import (  # type: ignore[attr-defined]
    ControlOutput,
    DebugOutput,
    Diagnostics,
    RsrpSeries,
)
from aodt.calibration.adapters.output_debug import _write_rsrp_series

_OLD_READER_KEYS = ("time_indices", "target_rsrp", "predicted_rsrp", "beam_indices")


def _write_file(tmp_path: Path, series: List[RsrpSeries]) -> Path:
    control = ControlOutput(
        status=0,
        loss=None,
        active_groups=[],
        is_training=False,
        epochs_run=0,
    )
    debug = DebugOutput(Diagnostics(rsrp_series=series))
    written = _write_rsrp_series(debug, control, tmp_path, None)

    assert written == str(tmp_path / "timeseries" / "rsrp_vs_time_data.json")
    return Path(written)


def _write(
    tmp_path: Path, series: List[RsrpSeries]
) -> Dict[str, Dict[str, List[float]]]:
    rsrp_data: Dict[str, Dict[str, List[float]]] = json.loads(
        _write_file(tmp_path, series).read_text(encoding="utf-8")
    )["rsrp_data"]
    return rsrp_data


def test_indoor_marks_land_one_per_sample(tmp_path: Path) -> None:
    """The marks are written aligned with the time axis."""
    series = RsrpSeries(
        ue_id=3,
        ru_id=1,
        pair_idx=0,
        time_indices=[10, 11, 12],
        target_rsrp_dbm=[-90.0, -91.0, -92.0],
        predicted_rsrp_dbm=[-90.0, -150.0, -150.0],
        indoor=[False, True, True],
    )
    entry = _write(tmp_path, [series])["(3, 1, 0)"]

    assert entry["indoor"] == [False, True, True]
    assert len(entry["indoor"]) == len(entry["time_indices"])


def test_unmarked_series_writes_an_empty_mark_list(tmp_path: Path) -> None:
    """A series built without marks writes an empty list, never a missing key."""
    series = RsrpSeries(
        ue_id=1,
        ru_id=1,
        pair_idx=0,
        time_indices=[0, 1],
        target_rsrp_dbm=[-80.0, -80.0],
        predicted_rsrp_dbm=[-80.5, -80.5],
    )
    entry = _write(tmp_path, [series])["(1, 1, 0)"]

    assert entry["indoor"] == []


def test_old_reader_keys_are_unchanged(tmp_path: Path) -> None:
    """A reader zipping the four original keys sees the same aligned columns."""
    series = RsrpSeries(
        ue_id=2,
        ru_id=1,
        pair_idx=0,
        time_indices=[0, 1],
        target_rsrp_dbm=[-80.0, -81.0],
        predicted_rsrp_dbm=[-150.0, -81.0],
        indoor=[True, False],
    )
    entry = _write(tmp_path, [series])["(2, 1, 0)"]

    assert set(_OLD_READER_KEYS) <= set(entry)
    assert set(entry) - set(_OLD_READER_KEYS) == {"indoor"}
    deltas = [
        abs(t - p)
        for t, p in zip(entry["target_rsrp"], entry["predicted_rsrp"])
        if t is not None and p is not None
    ]
    assert deltas == [70.0, 0.0]


def test_metadata_records_the_forced_truncation_policy(tmp_path: Path) -> None:
    """The run record states the path-cap ranking the trace was forced to use."""
    series = RsrpSeries(
        ue_id=1,
        ru_id=1,
        pair_idx=0,
        time_indices=[0],
        target_rsrp_dbm=[-80.0],
        predicted_rsrp_dbm=[-80.5],
    )
    metadata: Dict[str, str] = json.loads(
        _write_file(tmp_path, [series]).read_text(encoding="utf-8")
    )["metadata"]

    assert metadata["truncation_policy"] == "NonDiffuseFirst"

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense beam-id mapping on the learning path.

Measured beam ids are campaign names, not learnable row indices: one global
map takes the union of every measured id onto dense slots shared by all RUs,
and the export renders the original ids back.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pytest

from aodt.calibration.models import MeasurementLink
from aodt.calibration.adapters.measurements import to_measured_links
from aodt.calibration.beamforming_utils import _beam_name


def _measurement_csv(path: Path, ru_id: int, beam_ids: List[Optional[int]]) -> str:
    """One per-link CSV with one sample per entry of ``beam_ids``."""
    lines = [f"time,Power_PCI_{ru_id},beam_idx_PCI_{ru_id}"]
    for t, beam in enumerate(beam_ids):
        cell = "" if beam is None else str(beam)
        lines.append(f"{t},-80.0,{cell}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _link(ru_id: int, path: str) -> MeasurementLink:
    """One ``cal.measurements`` entry for UE 1."""
    return MeasurementLink(ru_id=ru_id, ue_id=1, measurement_file=path)


def _gpx(path: str) -> Dict[int, int]:
    """GPX sample count for UE 1: one sample per data row of ``path``."""
    return {1: len(Path(path).read_text(encoding="utf-8").splitlines()) - 1}


def _window(path: str) -> range:
    """Timeline window over every GPX sample of ``path``'s UE."""
    return range(_gpx(path)[1])


def test_sparse_ids_train_dense_slots(tmp_path: Path) -> None:
    """Ids 5, 23, 75 allocate 3 learnable rows, not 76."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [5, 23, 75])
    parsed = to_measured_links(
        [_link(1, f)], gpx_samples_per_ue=_gpx(f), time_window=_window(f)
    )
    assert parsed.num_beam_slots == 3
    assert list(parsed.beam_ids) == [5, 23, 75]
    assert list(parsed.links[0].beam_idx) == [0, 1, 2]


def test_single_high_id_trains_one_slot(tmp_path: Path) -> None:
    """One beam named 76 is one row, the former ceiling made 77."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [76, 76])
    parsed = to_measured_links(
        [_link(1, f)], gpx_samples_per_ue=_gpx(f), time_window=_window(f)
    )
    assert parsed.num_beam_slots == 1
    assert list(parsed.beam_ids) == [76]
    assert list(parsed.links[0].beam_idx) == [0, 0]


def test_shared_ids_share_slots_across_rus(tmp_path: Path) -> None:
    """The learnable codebook is shared: id 23 is one row for both RUs."""
    f1 = _measurement_csv(tmp_path / "ru1.csv", 1, [5, 23])
    f2 = _measurement_csv(tmp_path / "ru2.csv", 2, [23, 75])
    parsed = to_measured_links(
        [_link(1, f1), _link(2, f2)],
        gpx_samples_per_ue=_gpx(f1),
        time_window=_window(f1),
    )
    assert parsed.num_beam_slots == 3
    assert list(parsed.beam_ids) == [5, 23, 75]
    assert list(parsed.links[0].beam_idx) == [0, 1]
    assert list(parsed.links[1].beam_idx) == [1, 2]


def test_no_beam_rows_drop_before_the_map(tmp_path: Path) -> None:
    """A row with an empty beam cell drops at parse (R9), the map never sees it."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [5, None, 75])
    parsed = to_measured_links(
        [_link(1, f)], gpx_samples_per_ue=_gpx(f), time_window=_window(f)
    )
    assert parsed.num_beam_slots == 2
    assert list(parsed.beam_ids) == [5, 75]
    assert list(parsed.links[0].beam_idx) == [0, 1]


def test_dense_ids_map_to_themselves(tmp_path: Path) -> None:
    """Already-dense ids keep their values, beam_ids is the identity."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 1, 2])
    parsed = to_measured_links(
        [_link(1, f)], gpx_samples_per_ue=_gpx(f), time_window=_window(f)
    )
    assert parsed.num_beam_slots == 3
    assert list(parsed.beam_ids) == [0, 1, 2]
    assert list(parsed.links[0].beam_idx) == [0, 1, 2]


def test_locked_codebook_path_keeps_slots(tmp_path: Path) -> None:
    """An ingested codebook's slots pass through untouched, no mapping."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [0, 3])
    parsed = to_measured_links(
        [_link(1, f)],
        locked_num_beam_slots=4,
        gpx_samples_per_ue=_gpx(f),
        time_window=_window(f),
    )
    assert parsed.num_beam_slots == 4
    assert not list(parsed.beam_ids)
    assert list(parsed.links[0].beam_idx) == [0, 3]


@pytest.mark.parametrize(
    "slot,beam_ids,expected",
    [(0, None, 0), (2, [5, 23, 75], 75), (1, [5, 23, 75], 23)],
)
def test_beam_name_renders_campaign_ids(
    slot: int, beam_ids: Optional[Sequence[int]], expected: int
) -> None:
    """Export writes the campaign's id for a slot, identity without a map."""
    assert _beam_name(slot, beam_ids) == expected


def test_beam_name_refuses_slot_outside_map() -> None:
    """A slot past the map is a wiring bug and fails loud."""
    with pytest.raises(ValueError, match="outside the 3-entry beam-id map"):
        _beam_name(3, [5, 23, 75])


def test_union_map_is_logged_and_singletons_warned(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The map is visible in the log and a one-sample id draws a warning."""
    f = _measurement_csv(tmp_path / "ru1.csv", 1, [5, 5, 75])
    with caplog.at_level(logging.INFO):
        parsed = to_measured_links(
            [_link(1, f)], gpx_samples_per_ue=_gpx(f), time_window=_window(f)
        )
    assert parsed.num_beam_slots == 2
    assert "beam-id map" in caplog.text
    assert "{5: 0, 75: 1}" in caplog.text
    assert "beam ids [75] appear in exactly one sample" in caplog.text

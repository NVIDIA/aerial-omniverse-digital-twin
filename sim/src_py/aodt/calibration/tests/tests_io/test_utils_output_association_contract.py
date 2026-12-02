# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the association records (``output_records``).

The assemblers live in ``aodt.calibration.export.output_records``. For
materials, the association is keyed by raw per-prim hash
(``hashes_per_prim``), not the coarsened polygon bucket key: a polygon's
calibrated-material row is ``n_def_materials + arrival index``, and every prim
whose ``prim_material_tag`` lands on a calibrated row (``>= n_def_materials``)
gets its own entry, not one entry per bucket.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from typing import cast

import pytest
import torch

from aodt.calibration.export.calibrated_export import CalibrationResultProtocol
from aodt.calibration.export.output_paths import (
    CalibratedOutputTarget,
    derive_calibrated_file_path,
)
from aodt.calibration.export.output_records import (
    _assemble_material_associations,
    _assemble_vegetation_associations,
    _calibrated_material_key,
)


def generate_materials_association_json(
    model: CalibrationResultProtocol,
    output_dir: str,
    hashes_per_prim: "torch.Tensor | None",
) -> str | None:
    """Test shim: the JSON file writing moved to the asim_em seam.

    `_assemble_material_associations` returns the association dict.
    Re-create the file contract on top of it so the pinned assertions below keep gating the
    same end-to-end shape -- via ``derive_calibrated_file_path``, the same
    path logic the real writer uses, so the two cannot drift apart.
    """
    data = _assemble_material_associations(model, hashes_per_prim)
    if not data:
        return None
    out = Path(
        derive_calibrated_file_path(CalibratedOutputTarget.MATERIAL_ASSIGN, output_dir)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data), encoding="utf-8")
    return str(out)


def generate_vegetation_association_json(
    model: CalibrationResultProtocol, output_dir: str
) -> str | None:
    """Test shim, vegetation counterpart of the above (`_assemble_vegetation_associations`)."""
    data = _assemble_vegetation_associations(model)
    if not data:
        return None
    out = Path(
        derive_calibrated_file_path(
            CalibratedOutputTarget.VEGETATION_MATERIAL_ASSIGN, output_dir
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data), encoding="utf-8")
    return str(out)


@dataclass
class _MaterialsResultDouble:
    """CalibrationResult double carrying only the material association views.

    ``prim_tags[i]`` is ``prim_material_tag[i]``, the calibrated row for the
    prim whose raw hash is ``prim_hashes[i]`` -- the same index space as
    ``hashes_per_prim``.
    """

    prim_hashes: list[int] | None
    prim_tags: list[int] | None
    n_def_materials: int = 0
    #: Number of calibrated rows the run created (arrival order), independent
    #: of how many prims in this call actually touch each row.
    n_created: int = 0

    def __post_init__(self) -> None:
        tag_tensor = (
            torch.tensor(self.prim_tags, dtype=torch.int32)
            if self.prim_tags is not None
            else None
        )
        self.materials = SimpleNamespace(
            prim_material_tag=tag_tensor,
            n_def_materials=self.n_def_materials,
            adaptive_hash_rows={},
            polygon_hashes=[str(i) for i in range(self.n_created)],
        )

    @property
    def hashes_per_prim(self) -> "torch.Tensor | None":
        """Stage hashes as the scene adapter hands them to the exporter."""
        return (
            torch.tensor(self.prim_hashes, dtype=torch.int64)
            if self.prim_hashes is not None
            else None
        )


@dataclass
class _VegetationResultDouble:
    """CalibrationResult double carrying only the vegetation association view."""

    vegetation_hashes: list[str] | None

    def __post_init__(self) -> None:
        self.vegetation = SimpleNamespace(
            hashes=list(self.vegetation_hashes or []),
        )


def _make_materials_model(
    prim_hashes: list[int] | None,
    prim_tags: list[int] | None,
    n_def_materials: int = 0,
    n_created: int = 0,
) -> _MaterialsResultDouble:
    return _MaterialsResultDouble(
        prim_hashes=prim_hashes,
        prim_tags=prim_tags,
        n_def_materials=n_def_materials,
        n_created=n_created,
    )


def test_materials_association_single_polygon(tmp_path: str | Path) -> None:
    """Single hit prim produces one hash key -> calibrated_material_<1-based>."""
    model = _make_materials_model(prim_hashes=[42], prim_tags=[0], n_created=1)

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is not None

    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    assert data == {"42": "calibrated_material_1"}


def test_materials_association_multiple_polygons(tmp_path: str | Path) -> None:
    """Multiple prims map to 1-based rows by their own calibrated tag."""
    model = _make_materials_model(
        prim_hashes=[10, 20, 30],
        prim_tags=[0, 1, 2],
        n_created=3,
    )

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is not None

    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    assert len(data) == 3
    assert data["10"] == "calibrated_material_1"
    assert data["20"] == "calibrated_material_2"
    assert data["30"] == "calibrated_material_3"


def test_materials_association_offsets_by_asset_block(
    tmp_path: str | Path,
) -> None:
    """Created polygon rows start after the frozen asset material block."""
    model = _make_materials_model(
        prim_hashes=[10, 20],
        prim_tags=[2, 3],
        n_def_materials=2,
        n_created=2,
    )

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is not None

    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    assert data["10"] == "calibrated_material_3"
    assert data["20"] == "calibrated_material_4"


def test_materials_association_untouched_prims_excluded(
    tmp_path: str | Path,
) -> None:
    """Prims whose tag never reached a calibrated row are not exported."""
    model = _make_materials_model(
        prim_hashes=[10, 20, 30],
        prim_tags=[-1, 0, -1],
        n_def_materials=0,
        n_created=1,
    )

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is not None

    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    assert data == {"20": "calibrated_material_1"}


def test_materials_association_skips_raw_hash_zero(tmp_path: str | Path) -> None:
    """Raw hash 0 is never a real prim identity; mirrors the adaptive path."""
    model = _make_materials_model(
        prim_hashes=[0, 20],
        prim_tags=[0, 0],
        n_created=1,
    )

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is not None

    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    assert data == {"20": "calibrated_material_1"}


def test_materials_association_untouched_row_gets_zero_floor(
    tmp_path: str | Path,
) -> None:
    """A created row with no prim mapped to it still gets one lookup entry.

    Matches the adaptive path's guarantee: every trained row is reachable
    from at least one association key, using ``"0"`` as the placeholder.
    """
    model = _make_materials_model(
        prim_hashes=[10],
        prim_tags=[0],
        n_created=2,
    )

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is not None

    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    assert data == {
        "10": "calibrated_material_1",
        "0": "calibrated_material_2",
    }


def test_materials_association_line_count_equals_calibrated_prims(
    tmp_path: str | Path,
) -> None:
    """Line count == number of calibrated prim ids when every hash is unique.

    Unmapped prims (tag -1) and asset-row prims (tag < n_def_materials) do not
    count; every calibrated prim contributes exactly one line.
    """
    prim_hashes = [101, 102, 103, 104, 105, 106]
    prim_tags = [-1, 2, 3, 1, 2, 0]  # asset rows are 0..1 (n_def=2)
    model = _make_materials_model(
        prim_hashes=prim_hashes,
        prim_tags=prim_tags,
        n_def_materials=2,
        n_created=2,
    )

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is not None
    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    calibrated = [h for h, t in zip(prim_hashes, prim_tags) if t >= 2]
    assert len(calibrated) == 3
    assert len(data) == len(calibrated)
    assert set(data) == {str(h) for h in calibrated}
    assert data["102"] == "calibrated_material_3"
    assert data["103"] == "calibrated_material_4"
    assert data["105"] == "calibrated_material_3"


def test_materials_association_two_prims_same_hash_collapse(
    tmp_path: str | Path,
) -> None:
    """Two prims sharing one raw hash produce ONE line, not two.

    Keys are the hash identity the solver looks up; a duplicated hash is one
    identity. Line count is the number of DISTINCT calibrated hashes, which is
    <= the number of calibrated prim ids.
    """
    prim_hashes = [777, 777, 888]
    prim_tags = [0, 0, 1]
    model = _make_materials_model(
        prim_hashes=prim_hashes,
        prim_tags=prim_tags,
        n_created=2,
    )

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is not None
    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    assert len(data) == 2
    assert len(data) == len(set(prim_hashes))
    assert len(data) < len(prim_hashes)
    assert data == {"777": "calibrated_material_1", "888": "calibrated_material_2"}


def _association_markers(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if m.startswith("[MATERIALS ASSOCIATION] ")]


def test_materials_association_logs_gate_marker(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The prim-tag path logs the line counts the e2e gate reads back."""
    model = _make_materials_model(
        prim_hashes=[777, 777, 888, 0],
        prim_tags=[0, 0, 1, 1],
        n_created=3,
    )

    with caplog.at_level(logging.INFO):
        _assemble_material_associations(
            cast(CalibrationResultProtocol, model), model.hashes_per_prim
        )

    assert _association_markers(caplog) == [
        "[MATERIALS ASSOCIATION] lines=3 calibrated_prim_ids=3 distinct_hashes=2 "
        "duplicate_hash_prims=1 floor_rows=1"
    ]


def test_materials_association_adaptive_logs_gate_marker(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Adaptive rows log the same marker: lines from the rows, prims from the tags."""
    model = _make_materials_model(
        prim_hashes=[42, 42, 43, 7, 0, 99],
        prim_tags=[2, 2, 2, 3, 3, -1],
        n_def_materials=2,
        n_created=3,
    )
    model.materials.adaptive_hash_rows = {"42": 2, "43": 2, "7": 3, "0": 4}

    with caplog.at_level(logging.INFO):
        data = _assemble_material_associations(
            cast(CalibrationResultProtocol, model), model.hashes_per_prim
        )

    assert data == {
        "42": "calibrated_material_3",
        "43": "calibrated_material_3",
        "7": "calibrated_material_4",
        "0": "calibrated_material_5",
    }
    assert _association_markers(caplog) == [
        "[MATERIALS ASSOCIATION] lines=4 calibrated_prim_ids=4 distinct_hashes=3 "
        "duplicate_hash_prims=1 floor_rows=1"
    ]


def test_materials_association_empty_polygons(tmp_path: str | Path) -> None:
    """No prims returns None (nothing to export)."""
    model = _make_materials_model(prim_hashes=[], prim_tags=[])

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is None


def test_materials_association_no_polygons_attr(tmp_path: str | Path) -> None:
    """A result whose run created no polygons returns None.

    (The old missing-attribute case is unrepresentable now: the result
    protocol always carries ``prim_material_tag``; a polygon-free run serves
    ``None``.)
    """
    model = _make_materials_model(prim_hashes=None, prim_tags=None)

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is None


def test_vegetation_association_single_tree(tmp_path: str | Path) -> None:
    """Single bucket maps its hash key -> veg_hash_<hash>."""
    model = _VegetationResultDouble(vegetation_hashes=["100"])

    out = generate_vegetation_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
    )

    assert out is not None

    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    assert data == {"100": "veg_hash_100"}


def test_vegetation_association_multiple_trees(tmp_path: str | Path) -> None:
    """Multiple buckets each produce their own hash entry."""
    model = _VegetationResultDouble(vegetation_hashes=["5", "12", "999"])

    out = generate_vegetation_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
    )

    assert out is not None

    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    assert len(data) == 3
    assert data["5"] == "veg_hash_5"
    assert data["12"] == "veg_hash_12"
    assert data["999"] == "veg_hash_999"


def test_vegetation_association_empty(tmp_path: str | Path) -> None:
    """Empty vegetation dict returns None."""
    model = _VegetationResultDouble(vegetation_hashes=[])

    out = generate_vegetation_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
    )

    assert out is None


def test_vegetation_association_no_attr(tmp_path: str | Path) -> None:
    """A result whose run created no vegetation returns None.

    (Missing-attribute case unrepresentable — see the materials case.)
    """
    model = _VegetationResultDouble(vegetation_hashes=None)

    out = generate_vegetation_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
    )

    assert out is None


def test_materials_association_keys_are_unsigned_uint64(
    tmp_path: str | Path,
) -> None:
    """A raw hash at or above 2**63 is written as its unsigned decimal.

    The stage primvar is ``uint64[]`` and the solver looks the key up as an
    unsigned int; the hash reaches the writer as int64 (negative), and a
    negative key never matches.
    """
    raw = 11037382769919516870  # a real GlobalSurfaceHash, >= 2**63
    as_int64 = raw - 2**64  # what torch.int64 carries for it
    assert as_int64 < 0
    model = _make_materials_model(prim_hashes=[as_int64], prim_tags=[0], n_created=1)

    out = generate_materials_association_json(
        cast(CalibrationResultProtocol, model),
        str(tmp_path),
        model.hashes_per_prim,
    )

    assert out is not None
    with open(out, encoding="utf-8") as f:
        data = json.load(f)

    assert data == {str(raw): "calibrated_material_1"}
    assert all(int(key) >= 0 for key in data)


def test_vegetation_association_renders_high_hash_unsigned() -> None:
    """A TreeHash >= 2**63 arrives as a negative int64 and must export unsigned."""
    raw = 1 << 63
    model = _VegetationResultDouble(vegetation_hashes=[str(raw - (1 << 64))])

    data = _assemble_vegetation_associations(cast(CalibrationResultProtocol, model))

    assert data == {str(raw): f"veg_hash_{raw}"}
    assert all(int(key) >= 0 for key in data)


def test_calibrated_material_key_is_one_based() -> None:
    """Key helper converts the 0-based material row to a 1-based string."""
    assert _calibrated_material_key(0) == "calibrated_material_1"
    assert _calibrated_material_key(4) == "calibrated_material_5"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

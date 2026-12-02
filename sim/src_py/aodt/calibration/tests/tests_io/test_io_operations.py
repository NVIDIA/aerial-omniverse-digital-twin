# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GPX export, CSV import, and pattern import."""

# pylint: disable=too-many-lines

import logging
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from xml.etree.ElementTree import parse as parse_xml

import pandas as pd
import pytest
import torch

from aodt.calibration.adapters import gpx as gpx_adapter
from aodt.calibration.adapters.gpx import build_gpx_trajectory_writer
from aodt.calibration.adapters.measurement_entries import read_gpx_times
from aodt.calibration.export import output_paths
from aodt.calibration.export import output_records
from aodt.calibration.export.output_records import CalibrationOutputs
from aodt.calibration.export.output_writer import write_calibration_outputs
from aodt.calibration import Codebook, CodebookBeam, WeightSource  # type: ignore[attr-defined]
from aodt.calibration.export.calibrated_export import (
    _calibrated_ue_gpx_relative_path,
    get_calibrated_angle_export_rows,
)

from aodt.calibration.cal_records import CalibrationParams
from aodt.calibration.adapters.measurements import (
    detect_csv_columns,
    extract_row_measurements,
    parse_csv,
    to_measured_links,
)
from aodt.calibration.tests.tests_io import template_meas_per_link as tpl

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

_MATERIAL_PARAM_INDICES = {
    "eps": 0,
    "sigma": 1,
    "thickness": 2,
    "roughness_rms": 3,
    "scattering_coeff": 4,
    "k_xpol": 5,
    "exponent_alpha_r": 6,
    "exponent_alpha_i": 7,
    "lambda_r": 8,
}

TEMPLATE_GPX = os.path.join(
    _THIS_DIR,
    "..",
    "template_files",
    "gpx_with_angles.gpx",
)
TEMPLATE_MEAS_CSV = os.path.join(
    _THIS_DIR, "..", "template_files", "meas_power_template.csv"
)

TEMPLATE_MEAS_CSV_NO_BEAMS = os.path.join(
    _THIS_DIR, "..", "campaigns", "ks_2", "MeasuredData_template_format.csv"
)

if TYPE_CHECKING:
    from mobility_model.utils import CoordinateTransformer
    from aodt.calibration.export.calibrated_export import CalibrationResultProtocol
    from aodt.mobility import ReadOnlyUserVec, User  # type: ignore[attr-defined]


TEMPLATE_PATTERN_CSV = os.path.join(
    _THIS_DIR, "..", "template_files", "pattern_template.csv"
)

TEMPLATE_PATTERN_FFD = os.path.join(
    _THIS_DIR,
    "..",
    "campaigns",
    "exportfield_0.ffd",
)


def _make_codebook() -> Codebook:
    """Build a minimal single-beam codebook record for export doubles."""
    return Codebook(
        n_hor=1,
        n_ver=1,
        dual_polarized=False,
        spacing_h_mm=42.827494,
        spacing_v_mm=42.827494,
        carrier_freq_hz=3.5e9,
        roll_pol1_deg=0.0,
        roll_pol2_deg=90.0,
        weight_source=WeightSource.CALCULATED,
        beams=[
            CodebookBeam(beam_idx=0, tilt_deg=0.0, azimuth_deg=0.0, weights=[1 + 0j])
        ],
    )


@dataclass
class _CodebookModel:  # pylint: disable=too-many-instance-attributes
    """Minimal CalibrationResult double (codebooks patched at the seam)."""

    active_groups: tuple[str, ...] = ()
    materials: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(has_active=False)
    )
    vegetation: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(has_active=False)
    )
    radio: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(
            ue_ids=[],
            ue_angles=None,
            ue_rot_offsets={},
            time_axis=None,
            indoor_ue_ids=[],
        )
    )
    calib_params: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(native=SimpleNamespace(targets=None))
    )


def _staging_params(staging_dir: str) -> SimpleNamespace:
    """Minimal params double carrying only the seam writer's output config."""
    return SimpleNamespace(
        native=SimpleNamespace(locked_codebook=None),
        export=SimpleNamespace(
            calibration_s3_config=None,
            s3_access=None,
            output_display_root="",
            local_staging_dir=staging_dir,
        ),
    )


@dataclass
class _GpxTransformer:
    """Minimal coordinate transformer for GPX export tests."""

    # 1.0 => meters_per_unit of 1.0 in the seam writer's elevation scaling.
    scale_factor: float = 1.0

    def ov2geo(
        self,
        x_coord: float,
        y_coord: float,
    ) -> tuple[float, float]:
        """Return deterministic latitude/longitude values."""
        return 40.0 + x_coord, -74.0 + y_coord


@dataclass
class _GpxModel:
    """Minimal CalibrationResult double for GPX angle-source logging.

    Result half: the attrs ``_collect_ue_trajectory_angles`` reads. Params
    half: the ``calib_params`` the seam's GPX writer consumes.
    """

    staging_dir: str = ""

    def __post_init__(self) -> None:
        staging_dir = self.staging_dir
        samples = [
            SimpleNamespace(
                point=SimpleNamespace(x=0.0, y=0.0, z=1.0),
                orientation=SimpleNamespace(x=1.0, y=0.0),
                mech_tilt_deg=10.0,
                azimuth_offset_rad=math.radians(20.0),
            ),
            SimpleNamespace(
                point=SimpleNamespace(x=1.0, y=1.0, z=2.0),
                orientation=SimpleNamespace(x=1.0, y=0.0),
                mech_tilt_deg=11.0,
                azimuth_offset_rad=math.radians(21.0),
            ),
            SimpleNamespace(
                point=SimpleNamespace(x=2.0, y=2.0, z=3.0),
                orientation=SimpleNamespace(x=1.0, y=0.0),
                mech_tilt_deg=12.0,
                azimuth_offset_rad=math.radians(22.0),
            ),
        ]
        mobility_users = [
            SimpleNamespace(
                user_id=7,
                flattened_samples=samples,
            )
        ]
        self.calib_params = SimpleNamespace(
            mobility_users=mobility_users,
            native=SimpleNamespace(targets=SimpleNamespace(UEs=True)),
            export=SimpleNamespace(local_staging_dir=staging_dir),
        )
        self.radio = SimpleNamespace(
            ue_ids=[7],
            ue_angles=torch.tensor(
                [
                    [
                        [0.0, 0.10, 0.20],
                        [0.0, 0.30, 0.40],
                    ]
                ],
                dtype=torch.float32,
            ),
            ue_rot_offsets={},
            indoor_ue_ids=[],
            time_axis=None,
        )


@dataclass
class _GpxNoSampleModel(_GpxModel):
    """GPX model with a UE but no samples to export."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.calib_params.mobility_users[0].flattened_samples = []


@dataclass
class _CalibratedAssetsModel:  # pylint: disable=too-many-instance-attributes
    """Minimal CalibrationResult double carrying material/vegetation views."""

    MATERIAL_ROW = [1.5, 2.25, 3.125, 0.5, 0.75, 0.125, 4.0, 5.5, 0.25]
    VEGETATION_ROW = [0.5, 0.25, 0.125, 0.0625, 0.75, 0.375, 0.1875]
    VEGETATION_COLUMNS = {
        "itu_A": 0,
        "itu_B": 1,
        "itu_C": 2,
        "itu_E": 3,
        "itu_G": 4,
        "scattering_power_factor": 5,
        "k_xpol_veg": 6,
    }

    staging_dir: str

    def __post_init__(self) -> None:
        staging_dir = self.staging_dir
        # Polygon hashes in arrival order; the exported material id is the
        # row N_def_materials + arrival index (frozen asset rows lead the
        # [M, P] tensor). The double has one parameter row and
        # N_def_materials = 0, so its row — and exported id — is 0.
        self.materials = SimpleNamespace(
            polygon_hashes=["42"],
            n_def_materials=0,
            rows=torch.tensor([self.MATERIAL_ROW], dtype=torch.float32),
            param_indices=_MATERIAL_PARAM_INDICES,
            adaptive_hash_rows={},
            has_active=True,
            # One hit prim, raw hash "42", calibrated onto row 0 -- same
            # prim the pinned association JSON below keys by.
            prim_material_tag=torch.tensor([0], dtype=torch.int32),
        )
        self.hashes_per_prim = torch.tensor([42], dtype=torch.int64)
        # One vegetation bucket. Calibrated vegetation tags continue the
        # asset's own id range: minted tag = base + list_idx, base =
        # max(asset ids) + 1 = 4.
        self.vegetation = SimpleNamespace(
            hashes=["77"],
            rows=torch.tensor([self.VEGETATION_ROW], dtype=torch.float32),
            param_indices=self.VEGETATION_COLUMNS,
            has_params=True,
            minted_tag_base=4,
            n_asset_materials=1,
            has_active=True,
        )
        self.active_groups: tuple[str, ...] = (
            "material_lambertian",
            "vegetation",
        )
        self.radio = SimpleNamespace(
            ue_ids=[],
            ue_angles=None,
            ue_rot_offsets={},
            indoor_ue_ids=[],
            time_axis=None,
        )
        self.calib_params = SimpleNamespace(
            native=SimpleNamespace(targets=None),
            export=SimpleNamespace(
                calibration_s3_config=None,
                s3_access=None,
                output_display_root="",
                local_staging_dir=staging_dir,
            ),
        )


def test_derive_calibrated_file_path_contracts(tmp_path: Path) -> None:
    """Derived calibrated output paths must match the bundle layout.

    The layout lives in ``aodt.calibration.export.output_paths``.
    """
    derive_path = output_paths.derive_calibrated_file_path
    target = output_paths.CalibratedOutputTarget

    material_def_path = (
        tmp_path / "Calibrated" / "Assets" / "Materials" / "materials_calibrated.json"
    )
    material_assign_path = (
        tmp_path / "Calibrated" / "Assets" / "Materials" / "association.json"
    )
    vegetation_material_path = (
        tmp_path
        / "Calibrated"
        / "Assets"
        / "Vegetation"
        / "veg_materials_calibrated.json"
    )
    vegetation_assign_path = (
        tmp_path / "Calibrated" / "Assets" / "Vegetation" / "association.json"
    )
    codebook_path = tmp_path / "Calibrated" / "Codebooks" / "RU_3_codebook.csv"

    assert derive_path(target.MATERIAL_DEF, tmp_path) == str(material_def_path)
    assert derive_path(target.MATERIAL_ASSIGN, tmp_path) == str(material_assign_path)
    assert derive_path(target.VEGETATION_MATERIAL_DEF, tmp_path) == str(
        vegetation_material_path
    )
    assert derive_path(target.VEGETATION_MATERIAL_ASSIGN, tmp_path) == str(
        vegetation_assign_path
    )
    assert derive_path(target.CODEBOOK, tmp_path, entity_id=3) == str(codebook_path)


def _write_gpx_for(model: "_GpxModel") -> list[str]:
    """Collect the model's angle records and write them with the seam writer.

    Mirrors the production sequence: the core returns
    ``CalibrationOutputs.ue_trajectories``, the seam's GPX writer recombines
    them with the mobility trajectory and persists the documents.
    """
    records = output_records._collect_ue_trajectory_angles(  # pylint: disable=protected-access
        cast("CalibrationResultProtocol", model),
    )
    writer = build_gpx_trajectory_writer(
        cast("ReadOnlyUserVec", model.calib_params.mobility_users),
        cast("CoordinateTransformer", _GpxTransformer()),
        cast("CalibrationParams", model.calib_params),
    )
    return writer(records) or []


def test_gpx_write_path_matches_prim_relative_path(tmp_path: Path) -> None:
    """Seam write location must match the path the calibrated prim advertises.

    The export builder reports ``UEPrim.gpx_config.src`` so the calibrated sim
    config can point at the track; the seam decides where the file actually
    lands. A drift between the two leaves the YAML pointing at nothing.
    """
    written = _write_gpx_for(_GpxModel(str(tmp_path)))

    assert len(written) == 1
    relative = Path(written[0]).relative_to(tmp_path)
    advertised = _calibrated_ue_gpx_relative_path(7)

    assert str(relative) == advertised


def test_rot_angle_per_time_gpx_writes_absolute_angles_like_learned() -> None:
    """The rot_angle_per_time branch writes the same absolute GPX angles.

    rot_angle_per_time holds the forward base (heading plus input GPX
    azimuth, prim tilt in the tilt), so its GPX must equal the learned branch
    with a zero correction: the input tilt and azimuth, re-readable as base.
    """
    heading = math.radians(30.0)
    input_azimuth = math.radians(15.0)
    world = heading + input_azimuth
    sample = SimpleNamespace(
        point=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        orientation=SimpleNamespace(x=math.cos(world), y=math.sin(world), z=0.0),
        mech_tilt_deg=7.0,
        azimuth_offset_rad=input_azimuth,
    )
    user = SimpleNamespace(user_id=3, flattened_samples=[sample])
    learned = output_records.UETrajectoryAngles(
        ue_id=3, learned_tilt_rad=[0.0], learned_azimuth_rad=[0.0]
    )
    base = output_records.UETrajectoryAngles(
        ue_id=3,
        offset_tilt_rad={0: math.radians(-5.0)},
        offset_azimuth_rad={0: world},
    )

    def _angles(record: output_records.UETrajectoryAngles) -> tuple[float, float]:
        document = gpx_adapter._build_ue_track(  # pylint: disable=protected-access
            cast("User", user),
            record,
            cast("CoordinateTransformer", _GpxTransformer()),
            1.0,
        )
        assert document is not None
        tilt = re.search(r"<ue_tilt>([^<]+)</ue_tilt>", document.xml)
        azimuth = re.search(r"<ue_azimuth>([^<]+)</ue_azimuth>", document.xml)
        assert tilt is not None and azimuth is not None
        return float(tilt.group(1)), float(azimuth.group(1))

    assert _angles(base) == pytest.approx(_angles(learned))
    assert _angles(base) == pytest.approx((7.0, 15.0))


def test_derive_calibrated_file_path_under_folder_named_calibrated() -> None:
    """A cal.output.folder_key ending in Calibrated still gets the bundle below it.

    The upload puts the staged Calibrated/ tree under the folder key, so the
    calibrated YAML must name the material files at the same nested key.
    """
    target = output_paths.CalibratedOutputTarget.MATERIAL_DEF
    assert output_paths.derive_calibrated_file_path(target, "runs/a/Calibrated/") == (
        "runs/a/Calibrated/Calibrated/Assets/Materials/materials_calibrated.json"
    )


def test_calibrated_gpx_keeps_the_input_timestamps(tmp_path: Path) -> None:
    """The calibrated GPX re-reads with the input route's timestamps."""
    samples = [
        SimpleNamespace(
            point=SimpleNamespace(x=float(i), y=0.0, z=0.0),
            orientation=SimpleNamespace(x=1.0, y=0.0, z=0.0),
            mech_tilt_deg=0.0,
            azimuth_offset_rad=0.0,
        )
        for i in range(3)
    ]
    user = SimpleNamespace(user_id=4, flattened_samples=samples)
    times = [datetime(2026, 1, 1, 0, 0, s, tzinfo=timezone.utc) for s in (0, 5, 7)]
    params = SimpleNamespace(
        export=SimpleNamespace(local_staging_dir=str(tmp_path)),
    )
    writer = build_gpx_trajectory_writer(
        cast("ReadOnlyUserVec", [user]),
        cast("CoordinateTransformer", _GpxTransformer()),
        cast("CalibrationParams", params),
        {4: times},
    )
    written = writer({}) or []
    assert len(written) == 1
    assert read_gpx_times(written[0]) == times


def test_derive_calibrated_file_path_requires_entity_id(tmp_path: Path) -> None:
    """Entity-specific calibrated paths must require an entity id."""
    with pytest.raises(ValueError, match="entity_id is required"):
        output_paths.derive_calibrated_file_path(
            output_paths.CalibratedOutputTarget.CODEBOOK, tmp_path
        )


def test_generate_gpx_logs_actual_angle_source_counts(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """GPX logging should summarize actual per-point angle sources."""
    caplog.set_level(logging.DEBUG)

    generated = _write_gpx_for(_GpxModel(str(tmp_path)))

    assert generated == [
        str(tmp_path / "Calibrated" / "UE_gpx" / "ue_7_trajectory.gpx")
    ]
    assert (
        "UE 7 GPX angle sources: learned=2, rot_angle_per_time=0, sample_attrs=1"
        in caplog.text
    )
    assert "<ue_azimuth>22.000000</ue_azimuth>" in Path(generated[0]).read_text(
        encoding="utf-8"
    )


def test_generate_gpx_learned_points_keep_the_input_extension(
    tmp_path: Path,
) -> None:
    """A learned sample writes its whole correction on top of the input GPX angles.

    The forward composes each sample as input GPX angle plus learned value
    and the exported prim tilt is the input, so the written tilt is
    ``learned + sample.mech_tilt_deg`` and the written azimuth is
    ``learned + sample.azimuth_offset_rad``. Points outside the learned set
    keep their input angles verbatim.
    """
    model = _GpxModel(str(tmp_path))
    generated = _write_gpx_for(model)
    text = Path(generated[0]).read_text(encoding="utf-8")

    # The record carries the tensor's float32 values, so the expectations are
    # built from the same values rather than from the literals.
    learned_tilt = model.radio.ue_angles[0, :, 1].tolist()
    learned_azimuth = model.radio.ue_angles[0, :, 2].tolist()
    samples = model.calib_params.mobility_users[0].flattened_samples
    for idx in range(2):
        tilt_deg = math.degrees(learned_tilt[idx]) + samples[idx].mech_tilt_deg
        azi_deg = math.degrees(learned_azimuth[idx] + samples[idx].azimuth_offset_rad)
        assert f"<ue_tilt>{tilt_deg:.6f}</ue_tilt>" in text
        assert f"<ue_azimuth>{azi_deg:.6f}</ue_azimuth>" in text
    assert "<ue_tilt>12.000000</ue_tilt>" in text
    assert "<ue_azimuth>22.000000</ue_azimuth>" in text


@dataclass
class _GpxWindowModel(_GpxModel):
    """GPX model with a 20-sample track trained on samples 5..9 only.

    Input GPX tilt 0 on every sample. The learned tilt rows cover 0..9 (the
    core sizes the series as ``max(time_axis) + 1``); only 5..9 are in the
    trained window.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.calib_params.native.targets = SimpleNamespace(UEs=True, RUs=False)
        self.calib_params.mobility_users[0].flattened_samples = [
            SimpleNamespace(
                point=SimpleNamespace(x=float(t), y=0.0, z=1.0),
                orientation=SimpleNamespace(x=1.0, y=0.0),
                mech_tilt_deg=0.0,
                azimuth_offset_rad=0.0,
            )
            for t in range(20)
        ]
        learned = torch.zeros((1, 10, 3), dtype=torch.float32)
        learned[0, :, 1] = torch.tensor([0.01 * (t + 1) for t in range(10)])
        self.radio = SimpleNamespace(
            ru_ids=[],
            ru_panel_ids=[],
            ru_angles=None,
            ue_ids=[7],
            ue_panel_ids=[0],
            ue_num_polz=[1],
            ue_angles=learned,
            ue_rot_offsets={},
            indoor_ue_ids=[],
            time_axis=torch.tensor([5, 6, 7, 8, 9]),
        )


def test_frozen_trackpoints_read_back_as_the_input(tmp_path: Path) -> None:
    """Prim plus GPX is the forward on trained samples and the input elsewhere.

    The exported prim tilt is the input (10 deg). A trained sample's GPX
    tilt is the whole learned correction plus the input GPX tilt, so its
    read-back is the forward's tilt; a sample outside the trained window
    keeps its input GPX tilt (0) and reads back as exactly the input.
    """
    model = _GpxWindowModel(str(tmp_path))
    rows = get_calibrated_angle_export_rows(
        cast("CalibrationResultProtocol", model),
        cast("CalibrationParams", model.calib_params),
        [],
        [
            SimpleNamespace(
                rx_id=7,
                panel_id=[0],
                antenna_rotation_angles=[SimpleNamespace(x=0.0, y=0.0, z=0.0)],
            )
        ],
        ue_input_mech_tilt_deg={7: 10.0},
    )
    assert rows is not None
    prim_tilt_deg = rows["ue"][0][3]
    assert prim_tilt_deg == pytest.approx(10.0)

    text = Path(_write_gpx_for(model)[0]).read_text(encoding="utf-8")
    gpx_tilts = [float(v) for v in re.findall(r"<ue_tilt>([^<]+)</ue_tilt>", text)]
    assert len(gpx_tilts) == 20
    learned = model.radio.ue_angles[0, :, 1].tolist()
    for t, gpx_tilt_deg in enumerate(gpx_tilts):
        read_back = prim_tilt_deg + gpx_tilt_deg
        if 5 <= t <= 9:
            assert read_back == pytest.approx(10.0 + math.degrees(learned[t]))
        else:
            assert read_back == pytest.approx(10.0)


@dataclass
class _GpxIndoorModel(_GpxModel):
    """GPX model whose one UE lost every link to the indoor filter."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.radio.indoor_ue_ids = [7]


def test_indoor_dropped_ue_has_no_record_and_echoes_its_input_track(
    tmp_path: Path,
) -> None:
    """A UE the indoor filter emptied gets no angle record: GPX = input angles.

    The learned tensor still holds the UE's untrained row; the record
    collector skips the UE, so every trackpoint carries the sample's own
    mechanical tilt and azimuth offset.
    """
    model = _GpxIndoorModel(str(tmp_path))
    records = output_records._collect_ue_trajectory_angles(  # pylint: disable=protected-access
        cast("CalibrationResultProtocol", model),
    )
    assert not records

    text = Path(_write_gpx_for(model)[0]).read_text(encoding="utf-8")
    samples = model.calib_params.mobility_users[0].flattened_samples
    for sample in samples:
        assert f"<ue_tilt>{sample.mech_tilt_deg:.6f}</ue_tilt>" in text
        azi_deg = math.degrees(sample.azimuth_offset_rad)
        assert f"<ue_azimuth>{azi_deg:.6f}</ue_azimuth>" in text


def test_generate_gpx_without_valid_samples_does_not_create_directory(
    tmp_path: Path,
) -> None:
    """Skipped GPX exports must not leave an empty UE_gpx directory."""
    generated = _write_gpx_for(_GpxNoSampleModel(str(tmp_path)))

    assert not generated
    assert not (tmp_path / "Calibrated" / "UE_gpx").exists()


def test_collect_calibration_outputs_assembles_codebooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Collection must return the codebook records; the seam writes the CSVs."""
    model = _CodebookModel()
    assemble_calls: list[object] = []

    def _fake_assemble(
        assembled_model: object, beam_ids: object = None
    ) -> dict[int, Codebook]:
        del beam_ids
        assemble_calls.append(assembled_model)
        return {1: _make_codebook()}

    monkeypatch.setattr(
        output_records,
        "assemble_calibrated_codebooks",
        _fake_assemble,
    )

    outputs = output_records.collect_calibration_outputs(
        cast("CalibrationResultProtocol", model),
        cast("CalibrationParams", model.calib_params),
    )

    assert len(assemble_calls) == 1 and assemble_calls[0] is model
    assert set(outputs.codebooks) == {1}
    assert outputs.materials is None
    assert outputs.vegetation is None

    written = write_calibration_outputs(
        outputs,
        cast("CalibrationParams", _staging_params(str(tmp_path))),
        None,
        None,
    )

    expected_calibrated_dir = os.path.join(str(tmp_path), "Calibrated")
    assert written["beamforming"] == [
        os.path.join(expected_calibrated_dir, "Codebooks", "RU_1_codebook.csv"),
    ]


def test_write_calibration_outputs_no_records_leaves_no_calibrated_tree(
    tmp_path: Path,
) -> None:
    """Writing an empty record set must not leave an empty Calibrated tree."""
    written = write_calibration_outputs(
        CalibrationOutputs(ue_trajectories_active=True),
        cast("CalibrationParams", _staging_params(str(tmp_path))),
        None,
        None,
    )

    assert not written["assets"]
    assert not written["gpx"]
    assert not written["beamforming"]
    assert not (tmp_path / "Calibrated").exists()


def test_write_calibration_outputs_none_writes_nothing(tmp_path: Path) -> None:
    """A failed run returns no records; the seam then writes nothing."""
    written = write_calibration_outputs(
        None,
        cast("CalibrationParams", _staging_params(str(tmp_path))),
        None,
        None,
    )

    assert all(files == [] for files in written.values())
    assert not (tmp_path / "Calibrated").exists()


_EXPECTED_MATERIALS_JSON = """{
  "calibrated_material_1": {
    "a": {
      "value": 1.5,
      "displayName": "ITU-R P.2040 a"
    },
    "b": {
      "value": 0.0,
      "displayName": "ITU-R P.2040 b"
    },
    "c": {
      "value": 2.25,
      "displayName": "ITU-R P.2040 c"
    },
    "d": {
      "value": 0.0,
      "displayName": "ITU-R P.2040 d"
    },
    "thickness": {
      "value": 3.125,
      "displayName": "Thickness"
    },
    "roughness_rms": {
      "value": 0.5,
      "displayName": "RMS Roughness"
    },
    "scattering_coeff": {
      "value": 0.75,
      "displayName": "Scattering Coefficient"
    },
    "k_xpol": {
      "value": 0.125,
      "displayName": "Scattering Cross-/Col-pol Power Ratio"
    },
    "exponent_alpha_r": {
      "value": 4.0,
      "displayName": "Backward Scattering Lobe Exponent"
    },
    "exponent_alpha_i": {
      "value": 5.5,
      "displayName": "Forward Scattering Lobe Exponent"
    },
    "lambda_r": {
      "value": 0.25,
      "displayName": "Forward Scattering Lobe/Total Power Ratio"
    },
    "id": {
      "value": 0,
      "displayName": "ID",
      "doc": "Identification number for the calibrated material"
    }
  }
}"""

_EXPECTED_MATERIALS_ASSOCIATION_JSON = """{
  "42": "calibrated_material_1"
}"""

_EXPECTED_VEGETATION_JSON = """{
  "veg_hash_77": {
    "A": {
      "value": 0.5,
      "displayName": "ITU-R P.833-10 A"
    },
    "B": {
      "value": 0.25,
      "displayName": "ITU-R P.833-10 B"
    },
    "C": {
      "value": 0.125,
      "displayName": "ITU-R P.833-10 C"
    },
    "E": {
      "value": 0.0625,
      "displayName": "ITU-R P.833-10 E"
    },
    "G": {
      "value": 0.75,
      "displayName": "ITU-R P.833-10 G"
    },
    "scattering_power_factor": {
      "value": 0.375,
      "displayName": "Scattering power factor"
    },
    "k_xpol": {
      "value": 0.1875,
      "displayName": "Scattering Cross-/Col-pol Power Ratio"
    },
    "id": {
      "value": 4,
      "displayName": "ID",
      "doc": "Identification number for the calibrated vegetation material"
    },
    "tree_hash": {
      "value": 77,
      "displayName": "Tree Hash",
      "doc": "Coarsened primvars:TreeHash bucket key (shared by all instances in this bucket)"
    }
  }
}"""

_EXPECTED_VEGETATION_ASSOCIATION_JSON = """{
  "77": "veg_hash_77"
}"""


def test_calibrated_assets_match_published_json_schema(tmp_path: Path) -> None:
    """Emitted calibrated asset JSON must match the schema byte for byte.

    The scene consumer reads these documents back by attribute name, so the
    expected documents are spelled out here: any change to the writer's
    decoration, ordering or numeric rendering fails loudly instead of
    silently reshaping the calibrated bundle.
    """
    model = _CalibratedAssetsModel(str(tmp_path))

    outputs = output_records.collect_calibration_outputs(
        cast("CalibrationResultProtocol", model),
        cast("CalibrationParams", model.calib_params),
        model.hashes_per_prim,
    )
    written = write_calibration_outputs(
        outputs,
        cast("CalibrationParams", model.calib_params),
        None,
        None,
    )["assets"]

    assets_dir = tmp_path / "Calibrated" / "Assets"
    materials_json = assets_dir / "Materials" / "materials_calibrated.json"
    materials_association = assets_dir / "Materials" / "association.json"
    vegetation_json = assets_dir / "Vegetation" / "veg_materials_calibrated.json"
    vegetation_association = assets_dir / "Vegetation" / "association.json"

    assert written == [
        str(materials_json),
        str(materials_association),
        str(vegetation_json),
        str(vegetation_association),
    ]
    assert materials_json.read_text(encoding="utf-8") == _EXPECTED_MATERIALS_JSON
    assert (
        materials_association.read_text(encoding="utf-8")
        == _EXPECTED_MATERIALS_ASSOCIATION_JSON
    )
    assert vegetation_json.read_text(encoding="utf-8") == _EXPECTED_VEGETATION_JSON
    assert (
        vegetation_association.read_text(encoding="utf-8")
        == _EXPECTED_VEGETATION_ASSOCIATION_JSON
    )


def test_collect_calibration_outputs_gates_on_execution_mode(
    tmp_path: Path,
) -> None:
    """A run whose mode optimized nothing returns (and writes) no assets."""
    model = _CalibratedAssetsModel(str(tmp_path))
    model.active_groups = ()

    outputs = output_records.collect_calibration_outputs(
        cast("CalibrationResultProtocol", model),
        cast("CalibrationParams", model.calib_params),
        model.hashes_per_prim,
    )

    assert outputs.materials is None
    assert outputs.vegetation is None
    assert outputs.materials is None
    assert outputs.vegetation is None

    written = write_calibration_outputs(
        outputs,
        cast("CalibrationParams", model.calib_params),
        None,
        None,
    )

    assert not written["assets"]
    assert not (tmp_path / "Calibrated" / "Assets").exists()


def test_collect_calibration_outputs_assembles_materials_for_directional_group(
    tmp_path: Path,
) -> None:
    """Directional-only material calibration must still assemble materials.

    ``material_lambertian`` and ``material_directional`` are two distinct
    canonical groups; gating materials assembly on only the first silently
    drops materials output for a directional-only run.
    """
    model = _CalibratedAssetsModel(str(tmp_path))
    model.active_groups = ("material_directional",)

    outputs = output_records.collect_calibration_outputs(
        cast("CalibrationResultProtocol", model),
        cast("CalibrationParams", model.calib_params),
        model.hashes_per_prim,
    )

    assert outputs.materials is not None
    assert outputs.vegetation is None


def test_write_calibration_outputs_relays_association_paths(
    tmp_path: Path,
) -> None:
    """Association artifacts must reach both the asset and association groups."""
    model = _CalibratedAssetsModel(str(tmp_path))

    outputs = output_records.collect_calibration_outputs(
        cast("CalibrationResultProtocol", model),
        cast("CalibrationParams", model.calib_params),
        model.hashes_per_prim,
    )
    written = write_calibration_outputs(
        outputs,
        cast("CalibrationParams", model.calib_params),
        None,
        None,
    )

    assets_dir = tmp_path / "Calibrated" / "Assets"
    assert written["association"] == [
        str(assets_dir / "Materials" / "association.json"),
        str(assets_dir / "Vegetation" / "association.json"),
    ]
    assert len(written["assets"]) == 4
    assert outputs.materials is not None
    assert outputs.vegetation is not None
    assert outputs.materials.associations == {"42": "calibrated_material_1"}
    assert outputs.vegetation.associations == {"77": "veg_hash_77"}


def test_template_per_link_measurement_list_build() -> None:
    """Build per-link measurement entries and verify template paths."""
    print("\n" + "=" * 80)
    print("TEMPLATE PER-LINK MEASUREMENT LIST")
    print("=" * 80)
    print(f"  dir = {tpl.TEMPLATE_MEAS_DIR}")

    if not tpl.all_templates_exist():
        pytest.skip("one or more template CSVs missing under template_files/meas")

    entries = tpl.build_per_link_measurement_list()
    assert len(entries) == 4, f"expected 4 template links, got {len(entries)}"

    expected_pairs = {(1, 1), (1, 2), (2, 1), (2, 2)}
    assert {(e.ru_id, e.ue_id) for e in entries} == expected_pairs

    for e in entries:
        assert e.measurement_file == tpl.path_for_pair(e.ru_id, e.ue_id)
        assert os.path.isfile(
            e.measurement_file
        ), f"missing file for RU={e.ru_id} UE={e.ue_id}: {e.measurement_file}"

    print("\n  per-link files + power preview (dBm), first 5 rows")
    for e in sorted(entries, key=lambda x: (x.ru_id, x.ue_id)):
        fp = e.measurement_file
        print(f"\n    RU={e.ru_id} UE={e.ue_id}  exists={os.path.isfile(fp)}")
        print(f"    path: {fp}")
        df = parse_csv(fp)
        assert df is not None
        cols = list(df.columns)
        tcol = next(
            (c for c in cols if str(c).strip().lower() == "time"),
            None,
        )
        pwr_cols = [c for c in cols if "power" in c.lower() or "rsrp" in c.lower()]
        beam_col = next((c for c in cols if "beam" in c.lower()), None)
        preview_cols = [
            c for c in [tcol] + pwr_cols + ([beam_col] if beam_col else []) if c
        ]
        print(f"    rows={len(df)}  columns={cols}")
        if preview_cols:
            print(df[preview_cols].head(5).to_string(index=False))

    print("\n" + "=" * 80)
    print("TEMPLATE PER-LINK MEASUREMENT LIST OK")
    print("=" * 80)


def test_gpx_export() -> None:
    """Test GPX file parsing and basic structure validation."""
    print("\n" + "=" * 80)
    print("GPX EXPORT TEST")
    print("=" * 80)
    print(f"\nReading GPX from: {TEMPLATE_GPX}")
    print(f"File exists: {os.path.isfile(TEMPLATE_GPX)}")

    if not os.path.isfile(TEMPLATE_GPX):
        pytest.skip("GPX template not found")

    tree = parse_xml(TEMPLATE_GPX)
    root = tree.getroot()

    ns = {"gpx": "http://www.topografix.com/GPX/1/1"}

    tracks = root.findall(".//gpx:trk", ns)
    print(f"\nNumber of tracks: {len(tracks)}")

    for trk in tracks:
        name = trk.find("gpx:name", ns)
        track_name = name.text if name is not None else "Unnamed"
        segments = trk.findall(".//gpx:trkseg", ns)

        print(f"\nTrack: {track_name}")
        print(f"  Segments: {len(segments)}")

        for seg_idx, seg in enumerate(segments):
            points = seg.findall("gpx:trkpt", ns)
            print(f"  Segment {seg_idx}: {len(points)} points")

            if len(points) > 0:
                pt = points[0]
                lat = pt.get("lat")
                lon = pt.get("lon")
                ele = pt.find("gpx:ele", ns)
                extensions = pt.find("gpx:extensions", ns)

                print(
                    f"    First point: lat={lat}, lon={lon}, "
                    f"ele={ele.text if ele is not None else 'N/A'}"
                )

                if extensions is not None:
                    angles = extensions.find(".//angles")
                    if angles is not None:
                        ue_tilt = angles.find("ue_tilt")
                        ue_azimuth = angles.find("ue_azimuth")
                        tilt_text = ue_tilt.text if ue_tilt is not None else "N/A"
                        azimuth_text = (
                            ue_azimuth.text if ue_azimuth is not None else "N/A"
                        )
                        print(
                            "    Angles: " f"tilt={tilt_text}, azimuth={azimuth_text}"
                        )

    assert len(tracks) >= 1, f"Expected at least 1 track in GPX, got {len(tracks)}"
    all_points = root.findall(".//gpx:trkpt", ns)
    assert (
        len(all_points) >= 1
    ), f"Expected at least 1 track point, got {len(all_points)}"
    first_pt = all_points[0]
    assert first_pt.get("lat") is not None, "First track point missing 'lat' attribute"
    assert first_pt.get("lon") is not None, "First track point missing 'lon' attribute"

    print("\n" + "=" * 80)
    print("GPX EXPORT TEST PASSED")
    print("=" * 80)


def _assert_per_pair_columns(
    df: pd.DataFrame,
) -> tuple[str, list[tuple[str, int, str | None]], str]:
    print("\n" + "-" * 60)
    print("TEST: detect_csv_columns")
    print("-" * 60)

    time_col, ue_id_col, pci_columns = detect_csv_columns(df)

    print(f"  time_col     = '{time_col}'")
    print(f"  ue_id_col    = {ue_id_col}  (expected: None for per-pair)")
    print(f"  pci_columns  = {pci_columns}")

    assert (
        ue_id_col is None
    ), f"Expected ue_id_col=None for per-pair CSV, got '{ue_id_col}'"
    assert len(pci_columns) >= 1, "Expected at least 1 PCI column group"
    rsrp_col, detected_ru_id, beam_col = pci_columns[0]
    print(
        f"  -> rsrp_col='{rsrp_col}', ru_id={detected_ru_id}, " f"beam_col='{beam_col}'"
    )
    assert (
        detected_ru_id == 1
    ), f"Expected ru_id=1 from Power_PCI_1, got {detected_ru_id}"
    assert beam_col is not None, "Expected beam_col to be detected for beam_idx_PCI_1"
    print("  PASS")
    assert time_col is not None
    return time_col, pci_columns, beam_col


def test_parse_csv_strips_text_cells_without_dtype_selector(
    tmp_path: Path,
) -> None:
    """CSV parsing should clean text cells without dtype selector strings."""
    csv_path = tmp_path / "measurements.csv"
    csv_path.write_text(
        "time,UE_id,Power_PCI_1,beam_idx_PCI_1\n" + "0, ue_1 , -80.0 , 3\n",
        encoding="utf-8",
    )

    df = parse_csv(str(csv_path))

    assert df is not None
    assert df.loc[0, "UE_id"] == "ue_1"


def _assert_timestamps_verbatim(df: pd.DataFrame, time_col: str) -> None:
    """Verify the seam emits the file's own time values, untouched.

    The seam hands timestamps over as measured; the pipeline resolves them
    against the run's time axis.
    """
    print("\n" + "-" * 60)
    print("TEST: seam emits raw timestamps")
    print("-" * 60)

    link_set = to_measured_links(
        tpl.measurement_list_single_pair_ru1_ue1(),
        gpx_samples_per_ue={1: len(df)},
        time_window=range(len(df)),
    )
    assert len(link_set.links) == 1
    timestamps = link_set.links[0].timestamps
    expected = [float(v) for v in df[time_col].tolist()]

    print(f"  {len(timestamps)} timestamps, first few: {timestamps[:5]}")
    assert (
        timestamps == expected
    ), "seam must not reindex, sort or dedupe the file's time values"
    print("  PASS")


def _assert_row_measurements(
    df: pd.DataFrame,
    pci_columns: list[tuple[str, int, str | None]],
    beam_col: str,
    beam_to_filter: int,
) -> None:
    print("\n" + "-" * 60)
    print("TEST: extract_row_measurements")
    print("-" * 60)

    for col, _, _ in pci_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"  beam_to_filter = {beam_to_filter}")
    for row_idx in range(len(df)):
        row = df.iloc[row_idx]
        meas = extract_row_measurements(
            row, pci_columns, beam_idx_filter=beam_to_filter
        )
        raw_beam = row[beam_col]
        expected = 1 if beam_to_filter == -1 or int(raw_beam) == beam_to_filter else 0
        assert (
            len(meas) == expected
        ), f"Row {row_idx}: expected {expected} measurements, got {len(meas)}"
        row_status = f"  -> {meas[0]}" if meas else "  -> filtered out"
        print(
            f"  Row {row_idx}: beam_in_csv={int(row[beam_col])}, "
            f"measurements={len(meas)} {row_status}"
        )
    print("  PASS")


def test_calibration_settings_no_ue_gpx_mapping() -> None:
    """Verify that calibration settings expose no retired trajectory aliases."""
    scenario = CalibrationParams()
    assert not hasattr(scenario, "ue_gpx_mapping")
    assert not hasattr(scenario, "gpx_mapping")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

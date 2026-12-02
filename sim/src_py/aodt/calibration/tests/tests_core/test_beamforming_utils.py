# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for beamforming codebook export, import, and validation behavior."""

from dataclasses import dataclass
from pathlib import Path
import math
import warnings

import numpy as np
import numpy.typing as npt
import pytest
import torch

from aodt.calibration.adapters.output_codebooks import (
    build_codebook_writer,
    parse_codebook_csv_with_weights,
    render_codebook_csv,
)
from aodt.calibration.beamforming_utils import (
    generate_ru_codebook,
    panel_geometry_from_panel,
    validate_codebook,
)
from aodt.calibration import PanelGeometry  # type: ignore[attr-defined]
from aodt.emsolver import AntennaPanel  # type: ignore[attr-defined]
from aodt.calibration import SPEED_OF_LIGHT  # type: ignore[attr-defined]
from aodt.calibration.cal_records import CalibrationExportSettings, CalibrationParams
from aodt.calibration import Codebook, CodebookBeam, WeightSource  # type: ignore[attr-defined]


@dataclass(frozen=True)
class _AntennaPanelRecord:  # pylint: disable=too-many-instance-attributes
    """Panel geometry record exposing the codebook export API surface."""

    num_loc_antenna_horz: int
    num_loc_antenna_vert: int
    dual_polarized: bool
    antenna_spacing_horz: float
    antenna_spacing_vert: float
    reference_freq: float
    antenna_roll_angle_first_polz: float = 0.0
    antenna_roll_angle_second_polz: float = math.pi / 2


@pytest.mark.parametrize("dual_pol, expected_polz", [(False, 1), (True, 2)])
def test_panel_geometry_uses_native_record(dual_pol: bool, expected_polz: int) -> None:
    """Panel geometry uses native record."""
    panel = AntennaPanel()
    panel.num_loc_antenna_horz = 3
    panel.num_loc_antenna_vert = 2
    panel.dual_polarized = dual_pol
    # Catalog convention: spacings are WAVELENGTHS at reference_freq.
    panel.antenna_spacing_horz = 0.4
    panel.antenna_spacing_vert = 0.7
    panel.reference_freq = 3.5e9

    geometry = panel_geometry_from_panel(panel)

    assert isinstance(geometry, PanelGeometry)
    assert geometry.n_horz_antennas == 3
    assert geometry.n_vert_antennas == 2
    assert geometry.n_polz == expected_polz
    assert geometry.n_tot_antennas == 6 * expected_polz
    assert geometry.numSpatialElements() == 6
    assert geometry.horz_spacing == 0.4
    assert geometry.vert_spacing == 0.7
    assert geometry.carrier_freq == 3.5e9


def _steering_weights(
    theta_deg: float,
    phi_deg: float,
    ny: int,
    nz: int,
    spacing_y: float,
    spacing_z: float,
    wavelength: float,
) -> npt.NDArray[np.complex128]:
    """Compute steering weights for direction-inference parity checks."""
    k = 2 * np.pi / wavelength
    theta_r = np.deg2rad(theta_deg)
    phi_r = np.deg2rad(phi_deg)
    w = np.empty(ny * nz, dtype=np.complex128)
    for idx in range(ny * nz):
        hor = idx // nz
        ver = idx % nz
        y = (hor - (ny - 1) / 2.0) * spacing_y * wavelength
        z = (ver - (nz - 1) / 2.0) * spacing_z * wavelength
        phase = -k * (y * np.sin(theta_r) * np.sin(phi_r) + z * np.cos(theta_r))
        w[idx] = np.exp(1j * phase)
    return w


def _assert_codebooks_equal(actual: Codebook, expected: Codebook) -> None:
    """Field-wise codebook equality (the native record binds no __eq__)."""
    for name in (
        "n_hor",
        "n_ver",
        "dual_polarized",
        "spacing_h_mm",
        "spacing_v_mm",
        "carrier_freq_hz",
        "roll_pol1_deg",
        "roll_pol2_deg",
        "weight_source",
    ):
        assert getattr(actual, name) == getattr(expected, name), name
    assert len(actual.beams) == len(expected.beams)
    for got, want in zip(actual.beams, expected.beams):
        assert got.beam_idx == want.beam_idx
        assert got.tilt_deg == want.tilt_deg
        assert got.azimuth_deg == want.azimuth_deg
        assert list(got.weights) == list(want.weights)


def test_generate_ru_codebook_fallback_without_beam_angles() -> None:
    """When beam_angles is None, falls back to ru_angles_np columns 1-2."""
    panel = _AntennaPanelRecord(
        num_loc_antenna_horz=1,
        num_loc_antenna_vert=2,
        dual_polarized=False,
        antenna_spacing_horz=0.5,
        antenna_spacing_vert=0.5,
        reference_freq=3.619e9,
    )

    ru_angles = np.array(
        [[[0.0, np.deg2rad(30.0), np.deg2rad(5.0)]]],
        dtype=np.float64,
    )

    def calculate_weights_fn(
        theta_target_deg: float,
        phi_target_deg: float,
        ny: int,
        nz: int,
        spacing_y: float,
        spacing_z: float,
        wavelength: float,
    ) -> npt.NDArray[np.complex128]:
        _ = (
            theta_target_deg,
            phi_target_deg,
            spacing_y,
            spacing_z,
            wavelength,
        )
        return np.ones(ny * nz, dtype=np.complex128)

    codebook = generate_ru_codebook(
        ru_id=1,
        panel=panel,
        ru_idx=0,
        ru_angles_np=ru_angles,
        calculate_weights_fn=calculate_weights_fn,
        beam_angles=None,
    )

    assert codebook is not None
    assert codebook.weight_source == WeightSource.CALCULATED
    assert codebook.beams[0].tilt_deg == pytest.approx(30.0)
    assert codebook.beams[0].azimuth_deg == pytest.approx(5.0)


def test_generate_ru_codebook_exports_the_calibrated_panel_roll() -> None:
    """The learned RU roll moves both panel ports: 0/90 deg plus 30 deg."""
    panel = _AntennaPanelRecord(
        num_loc_antenna_horz=1,
        num_loc_antenna_vert=2,
        dual_polarized=True,
        antenna_spacing_horz=0.5,
        antenna_spacing_vert=0.5,
        reference_freq=3.619e9,
    )

    ru_angles = np.array(
        [[[np.deg2rad(30.0), np.deg2rad(20.0), np.deg2rad(10.0)]]],
        dtype=np.float64,
    )

    def calculate_weights_fn(
        theta_target_deg: float,
        phi_target_deg: float,
        ny: int,
        nz: int,
        spacing_y: float,
        spacing_z: float,
        wavelength: float,
    ) -> npt.NDArray[np.complex128]:
        _ = (
            theta_target_deg,
            phi_target_deg,
            spacing_y,
            spacing_z,
            wavelength,
        )
        return np.ones(ny * nz, dtype=np.complex128)

    codebook = generate_ru_codebook(
        ru_id=1,
        panel=panel,
        ru_idx=0,
        ru_angles_np=ru_angles,
        calculate_weights_fn=calculate_weights_fn,
    )

    assert codebook is not None
    csv_text = render_codebook_csv(codebook)
    assert "RollAngleFirstPolarization 30.000000" in csv_text
    assert "RollAngleSecondPolarization 120.000000" in csv_text


def _persist_through_seam(
    staging_dir: Path,
    codebooks: dict[int, Codebook],
) -> list[str]:
    """Write codebooks with the seam writer built from run params."""
    params = CalibrationParams(
        export=CalibrationExportSettings(local_staging_dir=str(staging_dir))
    )
    written = build_codebook_writer(params)(codebooks)
    assert written is not None
    return written


def test_codebook_writer_renders_dual_polarized_csv(tmp_path: Path) -> None:
    """A dual-polarized codebook must render the exact [CODEBOOK] CSV bytes."""
    codebook = Codebook(
        n_hor=1,
        n_ver=2,
        dual_polarized=True,
        spacing_h_mm=41.419240,
        spacing_v_mm=62.128860,
        carrier_freq_hz=3.619e9,
        roll_pol1_deg=-15.0,
        roll_pol2_deg=75.0,
        weight_source=WeightSource.EFFECTIVE,
        beams=[
            CodebookBeam(
                beam_idx=0,
                tilt_deg=30.0,
                azimuth_deg=5.0,
                weights=[1 + 0j, 1j, -1 + 0j, complex(0.0, -1.0)],
            ),
            CodebookBeam(
                beam_idx=6,
                tilt_deg=60.25,
                azimuth_deg=-12.5,
                weights=[0.25 + 0.5j, -0.75 + 0j, 0.125j, 1 + 0j],
            ),
        ],
    )

    written = _persist_through_seam(tmp_path, {7: codebook})

    assert written == [str(tmp_path / "Calibrated" / "Codebooks" / "RU_7_codebook.csv")]
    assert Path(written[0]).read_text(encoding="utf-8") == (
        "[CODEBOOK]\n"
        "#Antenna spacings are in millimeters, roll angles are in degrees\n"
        "# Antenna weights: EXACT effective physical rows used by calibration\n"
        "# Source: model forward effective beam weights;"
        " no export-time regeneration\n"
        "# Tilt/Azimuth angles: W-effective beam directions used as metadata\n"
        "HorizontalElements 1\n"
        "VerticalElements 2\n"
        "DualPolarized True\n"
        "HorizontalSpacing 41.419240\n"
        "VerticalSpacing 62.128860\n"
        "Frequency_Hz 3619000000.0\n"
        "RollAngleFirstPolarization -15.000000\n"
        "RollAngleSecondPolarization 75.000000\n"
        "\n"
        "Beam_idx, Tilt_deg, Azimuth_deg, Ant_re_0, Ant_im_0, Ant_re_1,"
        " Ant_im_1, Ant_re_2, Ant_im_2, Ant_re_3, Ant_im_3\n"
        "0, 30.000000, 5.000000, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0\n"
        "6, 60.250000, -12.500000, 0.25, 0.5, -0.75, 0.0, 0.0, 0.125, 1.0, 0.0\n"
    )


@pytest.mark.parametrize(
    ("weight_source", "provenance"),
    [
        (
            WeightSource.EFFECTIVE,
            (
                "# Antenna weights: EXACT effective physical rows used by"
                " calibration",
                "# Source: model forward effective beam weights; no export-time"
                " regeneration",
                "# Tilt/Azimuth angles: W-effective beam directions used as"
                " metadata",
            ),
        ),
        (
            WeightSource.CALCULATED,
            (
                "# Antenna weights: CALCULATED complex values as Ant_re/Ant_im"
                " pairs",
                "# Source: exp(-j*k*r) derived from calibrated tilt/azimuth angles",
                "# Tilt/Azimuth angles: NOMINAL from calibrated angle parameters",
            ),
        ),
    ],
)
def test_codebook_writer_keeps_weight_source_provenance(  # type: ignore[misc]
    tmp_path: Path,
    weight_source: WeightSource,
    provenance: tuple[str, str, str],
) -> None:
    """Each weight provenance keeps its own comment block in the CSV."""
    codebook = Codebook(
        n_hor=1,
        n_ver=2,
        dual_polarized=False,
        spacing_h_mm=41.419240,
        spacing_v_mm=41.419240,
        carrier_freq_hz=3.619e9,
        roll_pol1_deg=-45.0,
        roll_pol2_deg=45.0,
        weight_source=weight_source,
        beams=[
            CodebookBeam(
                beam_idx=0,
                tilt_deg=30.0,
                azimuth_deg=0.0,
                weights=[1 + 0j, 1j],
            ),
        ],
    )

    written = _persist_through_seam(tmp_path, {3: codebook})

    assert Path(written[0]).read_text(encoding="utf-8") == (
        "\n".join(
            [
                "[CODEBOOK]",
                "#Antenna spacings are in millimeters, roll angles are in degrees",
                *provenance,
                "HorizontalElements 1",
                "VerticalElements 2",
                "DualPolarized False",
                "HorizontalSpacing 41.419240",
                "VerticalSpacing 41.419240",
                "Frequency_Hz 3619000000.0",
                "RollAngleFirstPolarization -45.000000",
                "RollAngleSecondPolarization 45.000000",
                "",
                "Beam_idx, Tilt_deg, Azimuth_deg, Ant_re_0, Ant_im_0,"
                " Ant_re_1, Ant_im_1",
                "0, 30.000000, 0.000000, 1.0, 0.0, 0.0, 1.0",
            ]
        )
        + "\n"
    )


def test_render_and_parse_round_trip_the_whole_record(tmp_path: Path) -> None:
    """Rendering a codebook and parsing it back must return the same record.

    Every value is exact in the six decimals the format writes, so a surviving
    difference is a dropped field and not a rounding artifact. Non-monotonic
    beam ids pin file order, which beam-indexed replay data depends on.
    """
    codebook = Codebook(
        n_hor=2,
        n_ver=2,
        dual_polarized=True,
        spacing_h_mm=41.419240,
        spacing_v_mm=62.128860,
        carrier_freq_hz=3.619e9,
        roll_pol1_deg=-15.0,
        roll_pol2_deg=75.0,
        weight_source=WeightSource.CALCULATED,
        beams=[
            CodebookBeam(
                beam_idx=0,
                tilt_deg=30.0,
                azimuth_deg=5.0,
                weights=[
                    1 + 0j,
                    0.5 - 0.25j,
                    -0.75 + 0.125j,
                    0 - 1j,
                    0.0625 + 0.5j,
                    -1 + 0j,
                    0.25 + 0.25j,
                    0 + 0.75j,
                ],
            ),
            CodebookBeam(
                beam_idx=3,
                tilt_deg=60.25,
                azimuth_deg=-12.5,
                weights=[
                    -0.5 + 0.5j,
                    0.125 - 0.125j,
                    1 + 0j,
                    0.75 + 0.0625j,
                    -0.25 - 0.5j,
                    0 + 1j,
                    0.5 + 0j,
                    -0.0625 + 0.25j,
                ],
            ),
            CodebookBeam(
                beam_idx=7,
                tilt_deg=125.5,
                azimuth_deg=180.0,
                weights=[
                    0.25 - 0.75j,
                    -1 + 0.5j,
                    0 + 0.125j,
                    0.5 + 0.5j,
                    -0.125 - 0.25j,
                    0.75 + 0j,
                    1 - 0.0625j,
                    -0.5 + 1j,
                ],
            ),
        ],
    )

    written = _persist_through_seam(tmp_path, {9: codebook})
    parsed, weights = parse_codebook_csv_with_weights(written[0])

    assert [beam.beam_idx for beam in parsed.beams] == [0, 3, 7]
    assert parsed.weight_source == WeightSource.CALCULATED
    _assert_codebooks_equal(parsed, codebook)
    np.testing.assert_array_equal(
        weights.numpy(),
        np.array([beam.weights for beam in codebook.beams], dtype=np.complex64),
    )


def test_exported_weights_parse_back_bit_identical(tmp_path: Path) -> None:
    """Forward weights are complex64; the CSV must carry them without loss.

    Phase-only float32 weights are not exact in six decimals, so a fixed
    six-decimal render moves an ingested codebook off the rows the forward used.
    """
    phases = torch.linspace(0.1, 6.0, 4, dtype=torch.float32)
    forward_rows = torch.exp(torch.complex(torch.zeros_like(phases), -phases))
    codebook = Codebook(
        n_hor=1,
        n_ver=4,
        dual_polarized=False,
        spacing_h_mm=41.419240,
        spacing_v_mm=41.419240,
        carrier_freq_hz=3.619e9,
        roll_pol1_deg=0.0,
        roll_pol2_deg=90.0,
        weight_source=WeightSource.EFFECTIVE,
        beams=[
            CodebookBeam(
                beam_idx=0,
                tilt_deg=90.0,
                azimuth_deg=0.0,
                weights=forward_rows.numpy().astype(np.complex128).tolist(),
            ),
        ],
    )

    written = _persist_through_seam(tmp_path, {1: codebook})
    _, weights = parse_codebook_csv_with_weights(written[0])

    assert torch.equal(weights[0], forward_rows)


def test_codebook_writer_without_staging_dir_writes_nothing() -> None:
    """No staging directory means no place to write and nothing exported."""
    writer = build_codebook_writer(CalibrationParams())

    assert writer({}) == []
    assert (
        writer(
            {
                1: Codebook(
                    n_hor=1,
                    n_ver=2,
                    dual_polarized=False,
                    spacing_h_mm=41.419240,
                    spacing_v_mm=41.419240,
                    carrier_freq_hz=3.619e9,
                    roll_pol1_deg=-45.0,
                    roll_pol2_deg=45.0,
                    weight_source=WeightSource.CALCULATED,
                    beams=[],
                )
            }
        )
        is None
    )


def test_generated_codebook_round_trips_through_the_parser(tmp_path: Path) -> None:
    """The record the core builds must survive rendering and re-parsing."""
    panel = _AntennaPanelRecord(
        num_loc_antenna_horz=1,
        num_loc_antenna_vert=4,
        dual_polarized=False,
        antenna_spacing_horz=0.5,
        antenna_spacing_vert=0.5,
        reference_freq=3.619e9,
    )
    ru_angles = np.array(
        [[[0.0, np.deg2rad(30.0), np.deg2rad(10.0)]]],
        dtype=np.float64,
    )

    def calculate_weights_fn(
        theta_target_deg: float,
        phi_target_deg: float,
        ny: int,
        nz: int,
        spacing_y: float,
        spacing_z: float,
        wavelength: float,
    ) -> npt.NDArray[np.complex128]:
        return _steering_weights(
            theta_target_deg,
            phi_target_deg,
            ny,
            nz,
            spacing_y,
            spacing_z,
            wavelength,
        )

    codebook = generate_ru_codebook(
        ru_id=4,
        panel=panel,
        ru_idx=0,
        ru_angles_np=ru_angles,
        calculate_weights_fn=calculate_weights_fn,
    )

    assert codebook is not None
    written = _persist_through_seam(tmp_path, {4: codebook})

    parsed, weights = parse_codebook_csv_with_weights(written[0])

    assert parsed.n_hor == codebook.n_hor
    assert parsed.n_ver == codebook.n_ver
    assert parsed.dual_polarized == codebook.dual_polarized
    assert parsed.carrier_freq_hz == pytest.approx(codebook.carrier_freq_hz)
    assert [
        (beam.beam_idx, beam.tilt_deg, beam.azimuth_deg) for beam in parsed.beams
    ] == [(0, 30.0, 10.0)]
    np.testing.assert_allclose(
        weights[0].numpy(),
        np.array(codebook.beams[0].weights),
        atol=1e-5,
    )


def test_validate_codebook_warns_on_angle_weight_direction_mismatch() -> None:
    """Validate codebook angles against weight-derived directions."""
    ny, nz = 1, 4
    spacing_y, spacing_z = 0.5, 0.5
    freq = 3.619e9
    wavelength = SPEED_OF_LIGHT / freq

    steering = _steering_weights(
        60.0,
        0.0,
        ny,
        nz,
        spacing_y,
        spacing_z,
        wavelength,
    )
    cb = Codebook(
        n_hor=ny,
        n_ver=nz,
        dual_polarized=False,
        spacing_h_mm=spacing_y * wavelength * 1e3,
        spacing_v_mm=spacing_z * wavelength * 1e3,
        carrier_freq_hz=freq,
        roll_pol1_deg=-45.0,
        roll_pol2_deg=45.0,
        weight_source=WeightSource.EFFECTIVE,
        beams=[
            CodebookBeam(
                beam_idx=0,
                tilt_deg=30.0,
                azimuth_deg=0.0,
                weights=steering.tolist(),
            )
        ],
    )
    weights = torch.tensor(np.array([steering]), dtype=torch.complex64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_codebook(
            cb,
            weights,
            max_beam_from_rsrp=0,
            n_panel_antennas=ny * nz,
            n_horz_antennas=ny,
            n_vert_antennas=nz,
            horz_spacing=spacing_y,
            vert_spacing=spacing_z,
            frequency_hz=freq,
        )
    assert any("beam angles disagree" in str(w.message) for w in caught)


def test_parse_codebook_weights_can_materialize_sparse_beam_ids(
    tmp_path: Path,
) -> None:
    """Replay import maps sparse Beam_idx values to tensor rows."""
    csv_path = tmp_path / "RU_1_codebook.csv"
    csv_path.write_text(
        "\n".join(
            [
                "[CODEBOOK]",
                "HorizontalElements 1",
                "VerticalElements 2",
                "DualPolarized False",
                "HorizontalSpacing 41.419240",
                "VerticalSpacing 41.419240",
                "Frequency_Hz 3619000000.0",
                (
                    "Beam_idx, Tilt_deg, Azimuth_deg, "
                    "Ant_re_0, Ant_im_0, Ant_re_1, Ant_im_1"
                ),
                "0, 30.0, 0.0, 1.0, 0.0, 0.0, 1.0",
                "6, 60.0, 0.0, 0.0, 1.0, -1.0, 0.0",
            ]
        )
    )

    cb, weights = parse_codebook_csv_with_weights(
        str(csv_path),
        materialize_by_beam_id=True,
    )

    assert [beam.beam_idx for beam in cb.beams] == [0, 6]
    assert weights.shape == (7, 2)
    np.testing.assert_allclose(
        weights[0].numpy(),
        np.array([1.0 + 0.0j, 0.0 + 1.0j]),
    )
    np.testing.assert_allclose(
        weights[6].numpy(),
        np.array([0.0 + 1.0j, -1.0 + 0.0j]),
    )
    np.testing.assert_allclose(
        weights[1].numpy(),
        np.array([1.0 + 0.0j, 1.0 + 0.0j]),
    )


def test_parse_codebook_materialize_rejects_duplicate_beam_ids(
    tmp_path: Path,
) -> None:
    """Materialized import rejects duplicate Beam_idx rows."""
    csv_path = tmp_path / "RU_1_codebook.csv"
    csv_path.write_text(
        "\n".join(
            [
                "[CODEBOOK]",
                "HorizontalElements 1",
                "VerticalElements 2",
                "DualPolarized False",
                "HorizontalSpacing 41.419240",
                "VerticalSpacing 41.419240",
                "Frequency_Hz 3619000000.0",
                (
                    "Beam_idx, Tilt_deg, Azimuth_deg, "
                    "Ant_re_0, Ant_im_0, Ant_re_1, Ant_im_1"
                ),
                "0, 30.0, 0.0, 1.0, 0.0, 0.0, 1.0",
                "0, 60.0, 0.0, 0.0, 1.0, -1.0, 0.0",
            ]
        )
    )

    with pytest.raises(ValueError, match=r"duplicate Beam_idx 0\b"):
        parse_codebook_csv_with_weights(
            str(csv_path),
            materialize_by_beam_id=True,
        )

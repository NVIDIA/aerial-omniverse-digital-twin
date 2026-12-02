# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Beamforming array geometry, codebook generation, and validation helpers."""
# pylint: disable=too-many-lines
from __future__ import annotations

import logging
import math
import warnings
from typing import Dict, Optional, Protocol, Tuple, Union, Sequence

import numpy as np
import numpy.typing as npt
import torch

from aodt.calibration import SPEED_OF_LIGHT  # type: ignore[attr-defined]

from aodt.calibration import PanelGeometry  # type: ignore[attr-defined]
from aodt.emsolver import AntennaPanel  # type: ignore[attr-defined]
from aodt.calibration import Codebook, CodebookBeam, WeightSource  # type: ignore[attr-defined]


__all__ = [
    "rectangular_array_locations",
    "compute_beamforming_weights",
    "calculate_beamforming_weights_legacy",
    "infer_beam_direction_from_weights",
    "infer_beam_direction_fallback",
    "PanelGeometry",
    "panel_geometry_from_panel",
    "generate_ru_codebook",
    "validate_codebook_panel_metadata",
    "validate_codebook",
]


class _CalculateWeightsFn(Protocol):  # pylint: disable=too-few-public-methods
    def __call__(
        self,
        theta_target_deg: float,
        phi_target_deg: float,
        ny: int,
        nz: int,
        spacing_y: float,
        spacing_z: float,
        wavelength: float,
    ) -> npt.NDArray[np.complex128]: ...


def panel_geometry_from_panel(panel: AntennaPanel) -> PanelGeometry:
    """Extract the shared antenna panel geometry fields."""
    # carrier_freq is read per-Panel (per RU/UE), correctly scoped: two RUs
    # with different reference_freq each get their own correct wavelength.
    # No cross-RU frequency/SCS consistency check exists, but nothing
    # downstream assumes a shared frequency grid, so none is needed here.
    return PanelGeometry(
        n_horz_antennas=panel.num_loc_antenna_horz,
        n_vert_antennas=panel.num_loc_antenna_vert,
        n_polz=2 if panel.dual_polarized else 1,
        horz_spacing=panel.antenna_spacing_horz,
        vert_spacing=panel.antenna_spacing_vert,
        carrier_freq=panel.reference_freq,
    )


def rectangular_array_locations(
    ny: int,
    nz: int,
    spacing_y: float,
    spacing_z: float,
    wavelength: float,
    center_at_origin: bool = True,
) -> torch.Tensor:
    """Generate locations for a rectangular antenna array in the yz-plane.

    Parameters
    ----------
    ny : int
        Number of antenna elements along y-axis (horizontal).
    nz : int
        Number of antenna elements along z-axis (vertical).
    spacing_y : float
        Element spacing along y-axis in wavelengths.
    spacing_z : float
        Element spacing along z-axis in wavelengths.
    wavelength : float
        Operating wavelength in meters.
    center_at_origin : bool, default=True
        If True, center the array at (0, 0, 0).
        If False, first element is at origin.

    Returns
    -------
    torch.Tensor
        Locations in meters with shape ``[ny * nz, 3]``. All x-coordinates
        are zero.

    Notes
    -----
    Locations use vertical-index-first ordering:
    ``flat_idx = ver_idx + hor_idx * nz``.
    """
    n_antennas = ny * nz
    antenna_locations = torch.zeros(n_antennas, 3, dtype=torch.float32)

    dy_meters = spacing_y * wavelength
    dz_meters = spacing_z * wavelength

    idx = 0
    for hor_idx in range(ny):
        for ver_idx in range(nz):
            if center_at_origin:
                y_pos = (hor_idx - (ny - 1) / 2.0) * dy_meters
                z_pos = (ver_idx - (nz - 1) / 2.0) * dz_meters
            else:
                y_pos = hor_idx * dy_meters
                z_pos = ver_idx * dz_meters

            antenna_locations[idx] = torch.tensor([0.0, y_pos, z_pos])
            idx += 1

    return antenna_locations


def compute_beamforming_weights(
    antenna_locations: torch.Tensor, steering_angles: torch.Tensor, wavelength: float
) -> torch.Tensor:
    """Compute beamforming weights for arbitrary antenna array geometries.

    Parameters
    ----------
    antenna_locations : torch.Tensor
        3D coordinates of antenna elements relative to array center.
        Shape: [n_antennas, 3] where each row is (x, y, z) in meters.
    steering_angles : torch.Tensor
        Beam steering directions as (theta, phi) pairs.
        Shape: [N_beams, 2] where each row is (theta, phi) in radians.
        - theta: elevation angle (0 = zenith, pi/2 = horizon)
        - phi: azimuth angle
    wavelength : float
        Operating wavelength in meters.

    Returns
    -------
    torch.Tensor
        Complex beamforming weights with shape [N_beams, n_antennas].
        Each weight has unit magnitude: |w| = 1.

    Mathematical Formulation
    ------------------------
    For beam ``m`` with direction ``(theta_m, phi_m)`` and antenna ``n`` at
    position ``p_n``:

    Wave vector:
        ``k_m = (2*pi/lambda) * [sin(theta_m)cos(phi_m),
        sin(theta_m)sin(phi_m), cos(theta_m)]``

    Beamforming weight:
        ``w_{m,n} = exp(-j * k_m . p_n)``
    """
    if antenna_locations.ndim != 2 or antenna_locations.shape[1] != 3:
        raise ValueError(
            f"antenna_locations must be [n_antennas, 3], got {antenna_locations.shape}"
        )
    if steering_angles.ndim != 2 or steering_angles.shape[1] != 2:
        raise ValueError(
            f"steering_angles must be [N_beams, 2], got {steering_angles.shape}"
        )
    if wavelength <= 0:
        raise ValueError(f"wavelength must be positive, got {wavelength}")

    theta = steering_angles[:, 0]  # [N_beams]
    phi = steering_angles[:, 1]  # [N_beams]

    k = 2 * np.pi / wavelength
    wave_vectors = k * torch.stack(
        [
            torch.sin(theta) * torch.cos(phi),  # k_x
            torch.sin(theta) * torch.sin(phi),  # k_y
            torch.cos(theta),  # k_z
        ],
        dim=-1,
    )  # [N_beams, 3]

    wave_vectors = wave_vectors.to(antenna_locations.dtype)

    phase_shifts = torch.matmul(wave_vectors, antenna_locations.T)

    weights = torch.exp(-1j * phase_shifts)

    return weights


def calculate_beamforming_weights_legacy(
    theta_target_deg: float,
    phi_target_deg: float,
    ny: int,
    nz: int,
    spacing_y: float,
    spacing_z: float,
    wavelength: float,
) -> npt.NDArray[np.complex128]:
    """Compute weights for one beam on a rectangular antenna array.

    Parameters
    ----------
    theta_target_deg : float
        Target elevation angle in degrees (0=zenith, 90=horizon)
    phi_target_deg : float
        Target azimuth angle in degrees
    ny : int
        Number of elements along y-axis (horizontal)
    nz : int
        Number of elements along z-axis (vertical)
    spacing_y : float
        Element spacing along y in wavelengths
    spacing_z : float
        Element spacing along z in wavelengths
    wavelength : float
        Wavelength in meters

    Returns
    -------
    np.ndarray
        Complex weights with shape ``(ny * nz,)`` in vertical-index-first
        order.
    """
    antenna_locs = rectangular_array_locations(
        ny=ny,
        nz=nz,
        spacing_y=spacing_y,
        spacing_z=spacing_z,
        wavelength=wavelength,
        center_at_origin=True,
    )

    steering_angles = torch.tensor(
        [[np.deg2rad(theta_target_deg), np.deg2rad(phi_target_deg)]],
        dtype=torch.float32,
    )

    weights_torch = compute_beamforming_weights(
        antenna_locs, steering_angles, wavelength
    )

    weights_np = weights_torch[0].cpu().numpy()
    return weights_np.astype(np.complex128)


def infer_beam_direction_from_weights(
    weights_complex: Union[npt.NDArray[np.complex128], torch.Tensor],
    ny: int,
    nz: int,
    spacing_y: float,
    spacing_z: float,
    wavelength: float,
) -> Tuple[float, float]:
    """Infer steering direction from complex beamforming weights.

    Fits phase gradients with least squares.

    Args:
        weights_complex: Complex weights with shape ``[ny * nz]``.
        ny: Number of elements along y-axis (horizontal)
        nz: Number of elements along z-axis (vertical)
        spacing_y: Element spacing along y in wavelengths
        spacing_z: Element spacing along z in wavelengths
        wavelength: Wavelength in meters

    Returns:
        Inferred ``(elevation, azimuth)`` angles in degrees.

    Note:
        For ``w = exp(-j * k * (y*dy*sin(θ)*sin(φ) + z*dz*cos(θ)))``,
        the fit uses phase gradients along the y and z axes.

        Limitations:
        - For a 1D vertical array (``ny=1``), azimuth is returned as 0°.
        - For a 1D horizontal array (``nz=1``), elevation is unreliable.
        - For 2D arrays, azimuth is limited to [-90°, 90°] by arcsine
          ambiguity.
    """
    if hasattr(weights_complex, "detach"):
        weights_np = weights_complex.detach().cpu().numpy()
    else:
        weights_np = np.array(weights_complex)

    phases = np.angle(weights_np)

    # Flat index is row-major over [ny, nz]: hor = flat // nz, ver = flat % nz.
    # This module builds that layout, so it owns the mapping.
    # Phase wrapping breaks gradient fitting. Unwrap in array coordinates.
    phases_2d = phases[: ny * nz].reshape(ny, nz)

    phases_unwrapped_2d = np.unwrap(np.unwrap(phases_2d, axis=0), axis=1)

    k = 2 * np.pi / wavelength

    # Phase model: φ(y,z) = -k * (y*dy*sin(θ)*sin(φ) + z*dz*cos(θ))
    # Unknowns: a = sin(θ)*sin(φ), b = cos(θ)

    hor_idx, ver_idx = np.divmod(np.arange(ny * nz), nz)
    b_vec = phases_unwrapped_2d.ravel()  # Unwrapped phases

    y_pos = (hor_idx - (ny - 1) / 2.0) * spacing_y * wavelength
    z_pos = (ver_idx - (nz - 1) / 2.0) * spacing_z * wavelength

    # Columns: coefficients for sin(θ)*sin(φ) and cos(θ).
    design_matrix = np.column_stack((-k * y_pos, -k * z_pos))

    try:
        x, *_ = np.linalg.lstsq(design_matrix, b_vec, rcond=None)
        sin_theta_sin_phi = x[0]
        cos_theta = x[1]
    except np.linalg.LinAlgError:
        logging.warning("Least-squares failed, using phase difference method")
        return infer_beam_direction_fallback(
            phases, ny, nz, spacing_y, spacing_z, wavelength, k
        )

    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    theta_rad = np.arccos(cos_theta)
    theta_deg = np.rad2deg(theta_rad)

    sin_theta = np.sin(theta_rad)
    if abs(sin_theta) > 1e-6:  # Azimuth is undefined at zenith and nadir.
        sin_phi = sin_theta_sin_phi / sin_theta
        sin_phi = np.clip(sin_phi, -1.0, 1.0)
        phi_rad = np.arcsin(sin_phi)
        phi_deg = np.rad2deg(phi_rad)
    else:
        phi_deg = 0.0

    return theta_deg, phi_deg


def infer_beam_direction_fallback(
    phases: npt.NDArray[np.float64],
    ny: int,
    nz: int,
    spacing_y: float,
    spacing_z: float,
    wavelength: float,
    k: float,
) -> Tuple[float, float]:
    """Infer direction from adjacent antenna phase differences."""
    if ny >= 2:
        phase_diff_y = phases[nz] - phases[0]  # First antenna of col 1 - first of col 0
        phase_diff_y = np.angle(np.exp(1j * phase_diff_y))
        phase_grad_y = phase_diff_y / (spacing_y * wavelength)
    else:
        phase_grad_y = 0.0

    if nz >= 2:
        phase_diff_z = phases[1] - phases[0]
        phase_diff_z = np.angle(np.exp(1j * phase_diff_z))
        phase_grad_z = phase_diff_z / (spacing_z * wavelength)
    else:
        phase_grad_z = 0.0

    cos_theta = -phase_grad_z / k
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta_rad = np.arccos(cos_theta)
    theta_deg = np.rad2deg(theta_rad)

    sin_theta = np.sin(theta_rad)
    if abs(sin_theta) > 1e-6:
        sin_theta_sin_phi = -phase_grad_y / k
        sin_phi = sin_theta_sin_phi / sin_theta
        sin_phi = np.clip(sin_phi, -1.0, 1.0)
        phi_rad = np.arcsin(sin_phi)
        phi_deg = np.rad2deg(phi_rad)
    else:
        phi_deg = 0.0

    return theta_deg, phi_deg


def _spatial_weights_for_inference(
    weights_complex: Union[npt.NDArray[np.complex128], torch.Tensor],
    spatial_n_ant: int,
) -> npt.NDArray[np.complex128]:
    weights_np = np.asarray(weights_complex, dtype=np.complex128).reshape(-1)
    if weights_np.size == spatial_n_ant:
        return weights_np
    if weights_np.size == spatial_n_ant * 2:
        return weights_np[0::2]
    return weights_np


def _weights_for_codebook_columns(
    weights_complex: Union[npt.NDArray[np.complex128], torch.Tensor],
    spatial_n_ant: int,
    dual_pol: bool,
    ru_id: int,
    beam_idx: int,
) -> npt.NDArray[np.complex128]:
    weights_np = np.asarray(weights_complex, dtype=np.complex128).reshape(-1)
    expected_n_ant = spatial_n_ant * (2 if dual_pol else 1)

    if weights_np.size == expected_n_ant:
        return weights_np
    if dual_pol and weights_np.size == spatial_n_ant:
        # Internal antenna ordering keeps polarization as the fastest index.
        return np.repeat(weights_np, 2)

    raise ValueError(
        f"RU {ru_id} beam {beam_idx}: codebook weight count {weights_np.size} "
        f"does not match expected antenna count {expected_n_ant}"
    )


def _beam_name(slot: int, beam_ids: Optional[Sequence[int]]) -> int:
    """Return the campaign's id for a learnable slot; identity without a map."""
    if beam_ids is None:
        return slot
    if slot < 0 or slot >= len(beam_ids):
        raise ValueError(
            f"beam slot {slot} outside the {len(beam_ids)}-entry beam-id map"
        )
    return int(beam_ids[slot])


def generate_ru_codebook(  # noqa: C901
    ru_id: int,
    panel: AntennaPanel,
    ru_idx: int,
    ru_angles_np: npt.NDArray[np.float64],
    calculate_weights_fn: Optional[_CalculateWeightsFn] = None,
    beam_angles: Optional[
        Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
    ] = None,
    effective_weights: Optional[npt.NDArray[np.complex128]] = None,
    effective_alive_mask: Optional[npt.NDArray[np.bool_]] = None,
    effective_beam_angles: Optional[
        Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
    ] = None,
    beam_ids: Optional[Sequence[int]] = None,
) -> Optional[Codebook]:
    """Build one RU codebook from calibrated directions and weights.

    Output includes panel geometry, per-beam angles and antenna weights, and
    ``WeightSource`` provenance. Weight inputs have this precedence:

    - ``effective_weights`` rows are serialized directly and filtered by
      ``effective_alive_mask``.
    - Otherwise, ``calculate_weights_fn`` generates weights from calibrated
      directions.

    Args:
        ru_id: RU identifier
        panel: Native panel record with geometry (num_loc_antenna_horz/vert,
               antenna_spacing_horz/vert, dual_polarized, reference_freq)
        ru_idx: Index of this RU in ru_angles_np's first dimension
        ru_angles_np: Calibrated angles with shape [num_rus, num_beams, 3]
                      where axis-2 is (roll, tilt, azimuth) in radians
        calculate_weights_fn: Callable(theta_target_deg, phi_target_deg, ny, nz,
                              spacing_y, spacing_z, wavelength) -> np.ndarray.
                              Required for generated weights.
        beam_angles: Optional tuple ``(theta_rad, phi_rad)`` each
                     ``[N_rus, N_beams]``. These override ``ru_angles_np``
                     tilt and azimuth values where applicable.
        effective_weights: Effective physical beam rows with shape
                           ``[num_beams, n_ant]``.
        effective_alive_mask: Optional boolean mask selecting exportable rows
                              from ``effective_weights``.
        effective_beam_angles: Optional tuple ``(theta_eff_rad, phi_eff_rad)``
                               used as exported tilt and azimuth metadata.

    Returns:
        Panel metadata, beam angles, and antenna weights. Returns ``None`` for
        a 1x1 panel or when no beam is exportable.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    panel_geometry = panel_geometry_from_panel(panel)
    n_hor = panel_geometry.n_horz_antennas
    n_ver = panel_geometry.n_vert_antennas
    dual_pol = panel_geometry.n_polz == 2
    spacing_h = panel_geometry.horz_spacing
    spacing_v = panel_geometry.vert_spacing

    if n_hor == 1 and n_ver == 1:
        logging.info(
            f"RU {ru_id}: 1×1 panel (single antenna) — beamforming disabled, "
            f"skipping codebook export"
        )
        return None

    if spacing_h <= 0.0:
        spacing_h = 0.5
        logging.warning(
            f"RU {ru_id}: HorizontalSpacing is 0, using default 0.5 wavelengths"
        )
    if spacing_v <= 0.0:
        spacing_v = 0.5
        logging.warning(
            f"RU {ru_id}: VerticalSpacing is 0, using default 0.5 wavelengths"
        )

    carrier_freq = panel_geometry.carrier_freq
    wavelength = SPEED_OF_LIGHT / carrier_freq

    num_beams = ru_angles_np.shape[1]

    # The learned RU roll is an offset that moves both ports of the panel, so
    # the header carries the calibrated panel's port rolls.
    calibrated_roll_deg = math.degrees(ru_angles_np[ru_idx, 0, 0])
    angle_1_deg = (
        math.degrees(panel.antenna_roll_angle_first_polz) + calibrated_roll_deg
    )
    angle_2_deg = (
        math.degrees(panel.antenna_roll_angle_second_polz) + calibrated_roll_deg
    )

    if beam_angles is not None:
        beam_theta_rad, beam_phi_rad = beam_angles
        logging.debug(
            f"  RU {ru_id}: using beam solid angle directions "
            f"(theta shape={list(beam_theta_rad.shape)}, "
            f"phi shape={list(beam_phi_rad.shape)})"
        )

    use_effective_weights = effective_weights is not None

    if use_effective_weights:
        effective_weights_np = np.asarray(effective_weights, dtype=np.complex128)
        if effective_weights_np.ndim != 2:
            raise ValueError(
                f"RU {ru_id}: effective_weights must be 2D "
                f"[num_beams, n_ant], got shape {effective_weights_np.shape}"
            )
        if effective_weights_np.shape[0] != num_beams:
            raise ValueError(
                f"RU {ru_id}: effective_weights beam count "
                f"{effective_weights_np.shape[0]} != ru_angles beam count {num_beams}"
            )

        if effective_alive_mask is None:
            alive_beams = np.ones(num_beams, dtype=bool)
        else:
            alive_beams = np.asarray(effective_alive_mask, dtype=bool).reshape(-1)
            if alive_beams.shape[0] != num_beams:
                raise ValueError(
                    f"RU {ru_id}: effective_alive_mask length "
                    f"{alive_beams.shape[0]} != beam count {num_beams}"
                )

        if effective_beam_angles is not None:
            theta_eff_rad, phi_eff_rad = effective_beam_angles
            theta_eff_rad = np.asarray(theta_eff_rad, dtype=np.float64).reshape(-1)
            phi_eff_rad = np.asarray(phi_eff_rad, dtype=np.float64).reshape(-1)
            if theta_eff_rad.shape[0] != num_beams or phi_eff_rad.shape[0] != num_beams:
                raise ValueError(
                    f"RU {ru_id}: effective_beam_angles length must match "
                    f"beam count {num_beams}"
                )

        n_active = int(alive_beams.sum())
        alive_ids = np.where(alive_beams)[0].tolist()
        logging.debug(
            f"  RU {ru_id}: {n_active}/{num_beams} effective beams active {alive_ids}"
        )
        if n_active == 0:
            logging.warning(
                f"RU {ru_id}: no active effective beams out of {num_beams}; "
                "skipping codebook export"
            )
            return None

        spatial_n_ant = n_hor * n_ver
        beam_entries = []
        for beam_idx in range(num_beams):
            if not alive_beams[beam_idx]:
                logging.debug(f"    Beam {beam_idx}: DEAD — skipped (no data)")
                continue

            if effective_beam_angles is not None:
                tilt_deg = math.degrees(float(theta_eff_rad[beam_idx]))
                azimuth_deg = math.degrees(float(phi_eff_rad[beam_idx]))
            elif beam_angles is not None:
                tilt_deg = math.degrees(float(beam_theta_rad[ru_idx, beam_idx]))
                azimuth_deg = math.degrees(float(beam_phi_rad[ru_idx, beam_idx]))
            else:
                tilt_deg = math.degrees(float(ru_angles_np[ru_idx, beam_idx, 1]))
                azimuth_deg = math.degrees(float(ru_angles_np[ru_idx, beam_idx, 2]))

            codebook_weights = _weights_for_codebook_columns(
                effective_weights_np[beam_idx, :],
                spatial_n_ant,
                dual_pol,
                ru_id,
                beam_idx,
            )
            beam_entries.append(
                (
                    _beam_name(beam_idx, beam_ids),
                    tilt_deg,
                    azimuth_deg,
                    codebook_weights,
                )
            )
            logging.debug(
                f"    Beam {beam_idx}: exported exact effective weights "
                f"θ_eff={tilt_deg:.2f}° φ_eff={azimuth_deg:.2f}°"
            )

        logging.debug(
            f"  RU {ru_id}: exported {n_active} exact effective beams "
            f"({num_beams - n_active} dead beams excluded)"
        )
    else:
        beam_entries = []
        for beam_idx in range(num_beams):
            if beam_angles is not None:
                tilt_rad = beam_theta_rad[ru_idx, beam_idx]
                azimuth_rad = beam_phi_rad[ru_idx, beam_idx]
            else:
                tilt_rad = ru_angles_np[ru_idx, beam_idx, 1]
                azimuth_rad = ru_angles_np[ru_idx, beam_idx, 2]
            tilt_deg = math.degrees(tilt_rad)
            azimuth_deg = math.degrees(azimuth_rad)

            if calculate_weights_fn is None:
                raise ValueError(
                    "calculate_weights_fn is required when effective_weights is None"
                )
            weights_complex = calculate_weights_fn(
                theta_target_deg=tilt_deg,
                phi_target_deg=azimuth_deg,
                ny=n_hor,
                nz=n_ver,
                spacing_y=spacing_h,
                spacing_z=spacing_v,
                wavelength=wavelength,
            )

            codebook_weights = _weights_for_codebook_columns(
                weights_complex,
                n_hor * n_ver,
                dual_pol,
                ru_id,
                beam_idx,
            )
            beam_entries.append(
                (
                    _beam_name(beam_idx, beam_ids),
                    tilt_deg,
                    azimuth_deg,
                    codebook_weights,
                )
            )

    # Direct per-beam exports require unique beam directions.
    if not use_effective_weights:
        seen_positions: Dict[Tuple[float, float], int] = {}
        for entry in beam_entries:
            key = (round(entry[1], 2), round(entry[2], 2))
            if key in seen_positions:
                raise RuntimeError(
                    f"RU {ru_id}: Beam {entry[0]} duplicates Beam {seen_positions[key]} "
                    f"at (tilt={entry[1]:.2f}, azimuth={entry[2]:.2f}). "
                    f"Codebook export aborted."
                )
            seen_positions[key] = entry[0]

    weight_source = (
        WeightSource.EFFECTIVE if use_effective_weights else WeightSource.CALCULATED
    )

    logging.debug(
        f"  Generated codebook record for RU {ru_id} ({num_beams} beams, "
        f"{n_hor}x{n_ver} array, weights={weight_source.value})"
    )
    return Codebook(
        n_hor=n_hor,
        n_ver=n_ver,
        dual_polarized=dual_pol,
        # The file states the pitch in millimetres, as the antenna panel files do.
        spacing_h_mm=spacing_h * wavelength * 1e3,
        spacing_v_mm=spacing_v * wavelength * 1e3,
        carrier_freq_hz=carrier_freq,
        roll_pol1_deg=angle_1_deg,
        roll_pol2_deg=angle_2_deg,
        weight_source=weight_source,
        beams=[
            CodebookBeam(
                beam_idx=beam_idx,
                tilt_deg=tilt_deg,
                azimuth_deg=azimuth_deg,
                weights=weights_complex.tolist(),
            )
            for beam_idx, tilt_deg, azimuth_deg, weights_complex in beam_entries
        ],
    )


def _codebook_num_antennas(cb: Codebook) -> int:
    """Return the antenna count the codebook's panel geometry implies."""
    return int(cb.n_hor * cb.n_ver * (2 if cb.dual_polarized else 1))


def validate_codebook_panel_metadata(
    cb: Codebook,
    *,
    n_panel_antennas: int,
    n_horz_antennas: int,
    n_vert_antennas: int,
    horz_spacing: float,
    vert_spacing: float,
    frequency_hz: float,
) -> None:
    """Validate codebook panel metadata against the active RU panel."""
    panel_elements = n_horz_antennas * n_vert_antennas
    if panel_elements <= 0 or n_panel_antennas % panel_elements != 0:
        raise RuntimeError(
            f"Invalid panel dimensions: {n_panel_antennas} antennas cannot be "
            f"factored as {n_horz_antennas} x {n_vert_antennas} x polarization"
        )

    expected_pol_count = n_panel_antennas // panel_elements
    csv_pol_count = 2 if cb.dual_polarized else 1
    cb_num_antennas = _codebook_num_antennas(cb)

    if cb_num_antennas != n_panel_antennas:
        raise RuntimeError(
            f"Codebook antenna count mismatch: CSV declares {cb_num_antennas} "
            f"antennas, but panel has {n_panel_antennas}"
        )

    if cb.n_hor != n_horz_antennas:
        raise RuntimeError(
            f"Codebook horizontal element mismatch: CSV declares {cb.n_hor}, "
            f"but panel has {n_horz_antennas}"
        )

    if cb.n_ver != n_vert_antennas:
        raise RuntimeError(
            f"Codebook vertical element mismatch: CSV declares {cb.n_ver}, "
            f"but panel has {n_vert_antennas}"
        )

    if csv_pol_count != expected_pol_count:
        raise RuntimeError(
            f"Codebook polarization mismatch: CSV declares {csv_pol_count}, "
            f"but panel has {expected_pol_count}"
        )

    wavelength_mm = SPEED_OF_LIGHT / frequency_hz * 1e3
    cb_h_wl = cb.spacing_h_mm / wavelength_mm
    cb_v_wl = cb.spacing_v_mm / wavelength_mm
    if abs(cb_h_wl - horz_spacing) > 1e-6:
        raise RuntimeError(
            f"Codebook horizontal spacing mismatch: CSV declares "
            f"{cb.spacing_h_mm} mm ({cb_h_wl:.6f} wavelengths), but panel has "
            f"{horz_spacing} wavelengths"
        )

    if abs(cb_v_wl - vert_spacing) > 1e-6:
        raise RuntimeError(
            f"Codebook vertical spacing mismatch: CSV declares "
            f"{cb.spacing_v_mm} mm ({cb_v_wl:.6f} wavelengths), but panel has "
            f"{vert_spacing} wavelengths"
        )

    cb_frequency_mhz = cb.carrier_freq_hz / 1e6
    panel_frequency_mhz = frequency_hz / 1e6
    if abs(cb_frequency_mhz - panel_frequency_mhz) > 1e-3:
        raise RuntimeError(
            f"Codebook frequency mismatch: CSV declares {cb_frequency_mhz} MHz, "
            f"but panel has {panel_frequency_mhz} MHz"
        )


def validate_codebook(  # noqa: C901
    cb: Codebook,
    weights: torch.Tensor,
    max_beam_from_rsrp: int,
    n_panel_antennas: int,
    n_horz_antennas: int,
    n_vert_antennas: int,
    horz_spacing: float,
    vert_spacing: float,
    frequency_hz: float,
) -> None:
    """Sanity-check a parsed codebook against run-time expectations.

    Raises ``RuntimeError`` on hard mismatches; issues ``warnings.warn``
    for soft anomalies (non-unit weight magnitudes or angle/weight drift).
    """
    expected_beam_slots = max_beam_from_rsrp + 1
    if weights.ndim != 2:
        raise RuntimeError(
            f"Codebook weights must be a 2-D [n_beams, n_antennas] tensor, "
            f"got shape {tuple(weights.shape)}"
        )
    if weights.shape[1] != n_panel_antennas:
        raise RuntimeError(
            f"Codebook weights antenna count mismatch: weights has "
            f"{weights.shape[1]} columns but panel has {n_panel_antennas}"
        )
    beam_ids = [beam.beam_idx for beam in cb.beams]
    if max(beam_ids) > max_beam_from_rsrp:
        raise RuntimeError(
            f"Codebook beam id mismatch: CSV max beam id {max(beam_ids)} "
            f"exceeds RSRP max beam id {max_beam_from_rsrp} "
            f"(max_beam_from_rsrp={max_beam_from_rsrp})"
        )
    if weights.shape[0] < expected_beam_slots:
        raise RuntimeError(
            f"Codebook weight tensor is compacted: weights has {weights.shape[0]} "
            f"rows but RSRP data requires {expected_beam_slots} beam-id slots. "
            "Materialize CSV weights by Beam_idx before replay."
        )

    cb_num_antennas = _codebook_num_antennas(cb)
    if cb_num_antennas != n_panel_antennas:
        raise RuntimeError(
            f"Codebook antenna count mismatch: CSV declares {cb_num_antennas} "
            f"antennas, but panel has {n_panel_antennas}"
        )

    validate_codebook_panel_metadata(
        cb,
        n_panel_antennas=n_panel_antennas,
        n_horz_antennas=n_horz_antennas,
        n_vert_antennas=n_vert_antennas,
        horz_spacing=horz_spacing,
        vert_spacing=vert_spacing,
        frequency_hz=frequency_hz,
    )

    if not torch.allclose(weights.abs(), torch.ones_like(weights.real), atol=1e-4):
        max_dev = (weights.abs() - 1.0).abs().max().item()
        warnings.warn(
            f"Codebook weights deviate from unit magnitude "
            f"(max |w|-1 = {max_dev:.6f}).",
            stacklevel=2,
        )

    spatial_n_ant = n_horz_antennas * n_vert_antennas
    wavelength = SPEED_OF_LIGHT / frequency_hz
    direction_tolerance_deg = 2.0
    direction_mismatches = []

    def _wrapped_diff_deg(a: float, b: float) -> float:
        return abs((a - b + 180.0) % 360.0 - 180.0)

    compare_theta = n_vert_antennas > 1
    compare_phi = n_horz_antennas > 1
    for row_idx, beam in enumerate(cb.beams):
        beam_idx = beam.beam_idx
        tilt_deg = beam.tilt_deg
        azimuth_deg = beam.azimuth_deg
        weight_row_idx = beam_idx if beam_idx < weights.shape[0] else row_idx
        row_magnitudes = weights[weight_row_idx].abs()
        mag_min = row_magnitudes.min().item()
        mag_max = row_magnitudes.max().item()
        try:
            inferred_tilt_deg, inferred_azimuth_deg = infer_beam_direction_from_weights(
                _spatial_weights_for_inference(weights[weight_row_idx], spatial_n_ant),
                n_horz_antennas,
                n_vert_antennas,
                horz_spacing,
                vert_spacing,
                wavelength,
            )
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:
            direction_mismatches.append(
                f"beam {beam_idx}: could not infer direction ({exc})"
            )
            continue

        theta_err = abs(inferred_tilt_deg - tilt_deg)
        phi_err = _wrapped_diff_deg(inferred_azimuth_deg, azimuth_deg)
        logging.info(
            f"[BF_INGEST] Beam {beam_idx}: CSV θ={tilt_deg:.2f}° "
            f"φ={azimuth_deg:.2f}° | inferred θ={inferred_tilt_deg:.2f}° "
            f"φ={inferred_azimuth_deg:.2f}° | err θ={theta_err:.2f}° "
            f"φ={phi_err:.2f}° | |w|=[{mag_min:.3f}, {mag_max:.3f}]"
        )
        checks = []
        if compare_theta and theta_err > direction_tolerance_deg:
            checks.append(
                f"tilt CSV={tilt_deg:.2f}°, inferred={inferred_tilt_deg:.2f}°"
            )
        if compare_phi and phi_err > direction_tolerance_deg:
            checks.append(
                f"azimuth CSV={azimuth_deg:.2f}°, inferred={inferred_azimuth_deg:.2f}°"
            )
        if checks:
            direction_mismatches.append(f"beam {beam_idx}: " + "; ".join(checks))

    if direction_mismatches:
        warnings.warn(
            "Codebook beam angles disagree with imported antenna-weight directions "
            f"(tolerance={direction_tolerance_deg:.1f}°): "
            + " | ".join(direction_mismatches[:3]),
            stacklevel=2,
        )

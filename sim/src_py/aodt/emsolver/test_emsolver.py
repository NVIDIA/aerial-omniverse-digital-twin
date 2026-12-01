# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EM solver tests."""

# pylint: disable=C0302

import math
from math import cos, sin, pi, log10
from typing import Dict, Union
import cupy as cp
import numpy as np
import numpy.typing as npt
import pytest

from aodt.utils import (  # type: ignore[attr-defined]
    I32Vec,
    U32Vec,
    StringVec,
    DeviceComplexVec,
    DeviceComplex2DVec,
    FloatVec,
    Float3Vec,
    IntPairVec,
    Float3,
    IPtrVec,
    U32VecVec,
)

from aodt.emsolver import (  # type: ignore[attr-defined]
    supported_cuda_architectures,
    build_ue_info,
    TXInfo,
    RXInfo,
    TXInfoVec,
    RXInfoVec,
    AntennaInfo,
    GeometryInfo,
    RTConfig,
    AerialEMSolver,
    EMDiffuseType,
    AntennaType,
    AntennaPanel,
    AntennaPattern,
    PatternVec,
    RayPathVec,
    Matrix4x4,
    PanelVec,
    CIRResultVec,
    CIRResult,
    MultiTimeStepCIRResult,
    BuildingEdgeVec,
    apply_tx_power,
)


def default_rt_config() -> RTConfig:
    """Generate default ray tracing config.

    Returns:
        RTConfig: Ray tracing config
    """
    rt_cfg = RTConfig()
    rt_cfg.num_rays_in_thousands = 100
    rt_cfg.max_num_bounces = 3
    rt_cfg.use_only_first_antenna_pair = False
    rt_cfg.write_cfr_results = True
    rt_cfg.write_tau_mins = False
    rt_cfg.simulate_ran = False
    rt_cfg.em_diffuse_type = EMDiffuseType.LAMBERTIAN
    rt_cfg.rx_sphere_radius_cm = 200.0  # cm
    rt_cfg.max_num_paths_per_ant_pair = 500
    rt_cfg.copy_ray_paths_to_host = True
    return rt_cfg


def get_xform(
    mech_azimuth_rads: float, mech_tilt_rads: float, translation: Float3
) -> npt.NDArray[np.float32]:
    """Generate rotation transform matrix.

    Args:
        mech_azimuth_rads (float): Mechanical azimuth in radians
        mech_tilt_rads (float): Mechanical tilt in radians
        translation (Float3): (x, y, z) translation in centimeters

    Returns:
        npt.NDArray[np.float32]: Rotation transform matrix
    """
    cos_alpha = cos(mech_azimuth_rads)
    sin_alpha = sin(mech_azimuth_rads)
    cos_beta = cos(mech_tilt_rads)
    sin_beta = sin(mech_tilt_rads)

    xform = np.array(
        [
            [cos_alpha * cos_beta, -sin_alpha, cos_alpha * sin_beta, translation.x],
            [sin_alpha * cos_beta, cos_alpha, sin_alpha * sin_beta, translation.y],
            [-sin_beta, 0.0, cos_beta, translation.z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return xform


def default_rx_info(
    height_cm: float,
    link_distance_cm: float,
    mech_tilt_rads: float,
    mech_azimuth_rads: float,
    antenna_roll_angle_first_polz: float,
    antenna_roll_angle_second_polz: float,
) -> RXInfoVec:
    """Create default receiver infos.

    Args:
        height_cm (float): receiver height in cm
        link_distance_cm (float): distance between transmitter and receiver in cm
        mech_tilt_rads (float): mechanical tilt of receiver antenna panel in radians
        mech_azimuth_rads (float): mechanical azimuth of receiver antenna panel in radians
        antenna_roll_angle_first_polz (float): antenna roll angle for first polarization
        antenna_roll_angle_second_polz (float): antenna
        roll angle for second polarization (unused if single polarization antenna)

    Returns:
        List[RXInfo]: list of receiver infos
    """
    num_rxs = 1
    rx_info = [RXInfo() for _ in range(num_rxs)]
    rx0 = rx_info[0]
    rx0.rx_id = 1
    rx0.rx_center = Float3(link_distance_cm, 0.0, height_cm)
    trx = Matrix4x4()
    trx.m = get_xform(mech_azimuth_rads, mech_tilt_rads, rx0.rx_center)
    rx0.t_rx = trx

    rx0.panel_id = I32Vec([0])
    rx0.radiated_power_w = 1
    rx0.antenna_names = StringVec(["infinitesimal_dipole", "infinitesimal_dipole"])
    rx0.antenna_pattern_indices = I32Vec([0, 0])
    rx0.dual_polarized_antenna = True
    rx0.antenna_rotation_angles = Float3Vec(
        [
            Float3(antenna_roll_angle_first_polz, mech_tilt_rads, mech_azimuth_rads),
            Float3(antenna_roll_angle_second_polz, mech_tilt_rads, mech_azimuth_rads),
        ]
    )
    rx0.num_loc_antenna_horz = 1
    rx0.num_loc_antenna_vert = 1
    rx0.loc_antenna = Float3Vec([rx0.rx_center])
    rx0.ij_antenna = IntPairVec([(0, 0)])

    return RXInfoVec(rx_info)


def default_rx_panel(
    freq: float,
    antenna_roll_angle_first_polz: float,
    antenna_roll_angle_second_polz: float,
) -> AntennaPanel:
    """Create default receiver antenna panel.

    Args:
        freq (float): frequency of antenna in Hz
        antenna_roll_angle_first_polz (float): antenna roll angle for first polarization
        antenna_roll_angle_second_polz (float): antenna
        roll angle for second polarization (unused if single polarization antenna)

    Returns:
        emsolver_bindings.AntennaPanel: emsolver_bindings::AntennaPanel
    """
    rx_panel = AntennaPanel()
    rx_panel.panel_name = "panel_01"
    rx_panel.antenna_names = StringVec(["infinitesimal_dipole", "infinitesimal_dipole"])
    rx_panel.antenna_pattern_indices = I32Vec([0, 0])
    rx_panel.frequencies = FloatVec([freq])
    rx_panel.thetas = FloatVec([])
    rx_panel.phis = FloatVec([])
    rx_panel.reference_freq = freq
    rx_panel.dual_polarized = True
    rx_panel.num_loc_antenna_horz = 1
    rx_panel.num_loc_antenna_vert = 1
    rx_panel.antenna_spacing_horz = 0.0
    rx_panel.antenna_spacing_vert = 0.0
    rx_panel.antenna_roll_angle_first_polz = antenna_roll_angle_first_polz
    rx_panel.antenna_roll_angle_second_polz = antenna_roll_angle_second_polz
    return rx_panel


def default_tx_panel(
    freq: float,
    antenna_roll_angle_first_polz: float,
    antenna_roll_angle_second_polz: float,
    dual_polarized: bool,
) -> AntennaPanel:
    """Create default transmitter antenna panel.

    Args:
        freq (float): antenna frequency in Hz
        antenna_roll_angle_first_polz (float): antenna roll angle for first polarization
        antenna_roll_angle_second_polz (float): antenna
        roll angle for second polarization (unused if single polarization antenna)
        dual_polarized (bool): whether or not the antenna is dual-polarized

    Returns:
        emsolver_bindings.AntennaPanel: emsolver_bindings::AntennaPanel
    """
    tx_panel = AntennaPanel()
    tx_panel.panel_name = "panel_02"
    tx_panel.antenna_names = (
        StringVec(["infinitesimal_dipole", "infinitesimal_dipole"])
        if dual_polarized
        else StringVec(["infinitesimal_dipole"])
    )
    tx_panel.antenna_pattern_indices = I32Vec([0, 0])
    tx_panel.frequencies = FloatVec([freq])
    tx_panel.thetas = FloatVec([])
    tx_panel.phis = FloatVec([])
    tx_panel.reference_freq = freq
    tx_panel.dual_polarized = dual_polarized
    tx_panel.num_loc_antenna_horz = 1
    tx_panel.num_loc_antenna_vert = 1
    tx_panel.antenna_spacing_horz = 0.0
    tx_panel.antenna_spacing_vert = 0.0
    tx_panel.antenna_roll_angle_first_polz = antenna_roll_angle_first_polz
    tx_panel.antenna_roll_angle_second_polz = antenna_roll_angle_second_polz
    return tx_panel


def default_tx_info(
    height_cm: float,
    mech_azimuth_rads: float,
    mech_tilt_rads: float,
    antenna_roll_angle_first_polz: float,
    antenna_roll_angle_second_polz: float,
    freq: float,
) -> TXInfoVec:
    """Create default transmit info.

    Args:
        height_cm (float): transmitter height in cm
        mech_azimuth_rads (float): transmitter mechanical azimuth in radians
        mech_tilt_rads (float): transmitter mechanical tilt in radians
        antenna_roll_angle_first_polz (float): antenna roll angle for first polarization
        antenna_roll_angle_second_polz (float): antenna
        roll angle for second polarization (unused if single polarization antenna)
        freq (float): transmitter and antenna frequency in hertz

    Returns:
        List[TXInfo]: list of transmitter infos
    """
    num_txs = 1
    tx_info = [TXInfo() for _ in range(num_txs)]
    tx0 = tx_info[0]
    tx0.tx_id = 1
    tx0.tx_center = Float3(0.0, 0.0, height_cm)
    ttx = Matrix4x4()
    ttx.m = get_xform(mech_azimuth_rads, mech_tilt_rads, tx0.tx_center)
    tx0.t_tx = ttx

    tx0.panel_id = I32Vec([1])
    tx0.height = 0.0
    tx0.mech_azimuth_deg = 0.0
    tx0.mech_tilt_deg = 0.0
    tx0.carrier_freq = freq
    tx0.carrier_bandwidth = 100 * 1e6
    tx0.subcarrier_spacing_hz = 30 * 1e3
    tx0.fft_size = 4096
    tx0.radiated_power_w = 1  # Total radiated power across all antennas
    tx0.antenna_names = StringVec(["infinitesimal_dipole", "infinitesimal_dipole"])
    tx0.antenna_pattern_indices = I32Vec([0, 0])
    tx0.dual_polarized_antenna = True
    tx0.antenna_rotation_angles = Float3Vec(
        [
            Float3(antenna_roll_angle_first_polz, mech_tilt_rads, mech_azimuth_rads),
            Float3(antenna_roll_angle_second_polz, mech_tilt_rads, mech_azimuth_rads),
        ]
    )
    tx0.num_loc_antenna_horz = 1
    tx0.num_loc_antenna_vert = 1
    tx0.loc_antenna = Float3Vec([tx0.tx_center])
    tx0.ij_antenna = IntPairVec([(0, 0)])

    return TXInfoVec(tx_info)


def default_pattern(antenna_type: AntennaType) -> AntennaPattern:
    """Create default antenna pattern.

    Args:
        AntennaType (AntennaType): emsolver_bindings::AntennaType

    Returns:
        emsolver_bindings.AntennaPattern: emsolver_bindings::AntennaPattern
    """
    pattern0 = AntennaPattern()
    pattern0.pattern_type = antenna_type
    pattern0.ampls_theta = DeviceComplex2DVec([])
    pattern0.ampls_phi = DeviceComplex2DVec([])
    return pattern0


def test_emsolver_supported_cuda_architecutres() -> None:
    """Test EM solver supported cuda architectures."""
    arches = supported_cuda_architectures()
    assert isinstance(arches, U32Vec)
    assert arches, "Supported CUDA architectures list is empty"
    assert all(
        arch >= 80 for arch in arches
    ), f"All architectures must be >= 80, got: {arches}"


def test_emsolver_free_space() -> None:
    """Test EM solver in free space for one time sample."""
    samples_per_slot = 1
    link_distance_cm = 1e3 * 100.0
    freq = 1.0 * 1e9
    height_cm = 500.0
    antenna_roll_angle_first_polz = 0.0
    antenna_roll_angle_second_polz = pi / 2
    mech_azimuth_rads = 0.0
    mech_tilt_rads = 0.0

    rt_cfg = default_rt_config()
    rx_info = default_rx_info(
        height_cm,
        link_distance_cm,
        mech_tilt_rads,
        mech_azimuth_rads,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
    )
    tx_info = default_tx_info(
        height_cm,
        mech_azimuth_rads,
        mech_tilt_rads,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
        freq,
    )
    rx_panel = default_rx_panel(
        freq, antenna_roll_angle_first_polz, antenna_roll_angle_second_polz
    )
    tx_panel = default_tx_panel(
        freq,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
        dual_polarized=True,
    )
    antenna_info = AntennaInfo()
    antenna_info.panels = PanelVec([rx_panel, tx_panel])
    pattern0 = default_pattern(AntennaType.INFINITESIMAL_DIPOLE)
    antenna_info.patterns = PatternVec([pattern0])
    geometry_info = GeometryInfo()

    stream = cp.cuda.Stream()
    solver = AerialEMSolver(
        tx_info, rx_info, antenna_info, geometry_info, rt_cfg, stream.ptr
    )
    solver.register_py_logger()

    tx_indices = U32Vec([0])
    rx_indices = U32VecVec([[0]])
    d_cfrs = IPtrVec([0 for _ in tx_indices])
    d_tau_mins = IPtrVec([0 for _ in tx_indices])
    d_cir_results = MultiTimeStepCIRResult()

    assert (
        solver.allocate_device_mem_for_results(
            tx_info,
            rx_info,
            tx_indices,
            rx_indices,
            rt_cfg,
            samples_per_slot,
            d_cfrs,
            d_tau_mins,
            d_cir_results,
        )
        == 0
    )
    for x in d_cfrs:
        assert x != 0  # cfr device pointers should not be null
    for y in d_tau_mins:
        assert y == 0  # rt config.calculate_tau_mins = False, so these are null

    ray_paths = RayPathVec([])
    assert (
        solver.run_em_solver(
            0,
            tx_info,
            rx_info,
            antenna_info,
            geometry_info,
            tx_indices,
            rx_indices,
            rt_cfg,
            0,
            samples_per_slot,
            ray_paths,
            d_cfrs,
            d_tau_mins,
            CIRResultVec([]),
        )
        == 0
    )

    # copy results from device to host
    num_rx = 1
    num_tx = 1
    rx_ants_incl_pol = 2
    tx_ants_incl_pol = 2
    exp_cfrs_per_tx = (
        tx_info[0].fft_size * rx_ants_incl_pol * tx_ants_incl_pol * num_tx * num_rx
    )
    h_cfrs = DeviceComplex2DVec([DeviceComplexVec()] * len(d_cfrs))
    d2h_ret = solver.copy_results_from_device_to_host(
        tx_indices,
        rx_indices,
        rt_cfg,
        samples_per_slot,
        d_cfrs,
        h_cfrs,
    )
    assert d2h_ret == exp_cfrs_per_tx
    assert isinstance(h_cfrs, DeviceComplex2DVec)
    assert len(h_cfrs) == 1
    assert len(h_cfrs[0]) == exp_cfrs_per_tx

    # Check FS path loss. The solver returns a unit-power channel (1 W per
    # element and polarization): the taps carry the antenna gains only, the
    # transmit power is the caller's step (apply_tx_power).
    tx_power_and_ant_gain_dbw = 10 * log10(1.5) * 2
    assert -10 * log10(
        abs(ray_paths[0].cir_ampl[0]) ** 2
    ) + tx_power_and_ant_gain_dbw == pytest.approx(92.448, abs=1e-3)
    assert -10 * log10(
        abs(ray_paths[0].cir_ampl[3]) ** 2
    ) + tx_power_and_ant_gain_dbw == pytest.approx(92.448, abs=1e-3)
    assert abs(ray_paths[0].cir_ampl[0]) == pytest.approx(abs(ray_paths[0].cir_ampl[3]))

    # Cross-polar leakage floor, stated at the per-port amplitude of the
    # 1 W / 2-port panel and read on the unit-power taps.
    eps = 1.0e-19 / math.sqrt(
        tx_info[0].radiated_power_w / len(tx_info[0].antenna_names)
    )
    assert abs(ray_paths[0].cir_ampl[1]) == pytest.approx(0, abs=eps)
    assert abs(ray_paths[0].cir_ampl[2]) == pytest.approx(0, abs=eps)

    # Check delay
    speed_of_light_cm_per_second = 299792458
    assert ray_paths[0].cir_delay * speed_of_light_cm_per_second == pytest.approx(
        link_distance_cm * 1e-2, abs=1e-4
    )

    # The transmit power step gives the taps the RU's power, sqrt(P / elements
    # / polarizations) (1 element, 2 polarizations here), and the path loss then
    # reads with the power term, as the taps did before the contract change.
    factor = math.sqrt(tx_info[0].radiated_power_w / len(tx_info[0].loc_antenna) / 2)
    unit_delay = ray_paths[0].cir_delay
    scaled = apply_tx_power(
        tx_info,
        rx_info,
        tx_indices,
        rx_indices,
        rt_cfg,
        0,
        samples_per_slot,
        FloatVec([factor]),
        ray_paths,
        d_cfrs,
        CIRResultVec([]),
        stream.ptr,
    )
    assert scaled == exp_cfrs_per_tx + 4 * len(ray_paths)
    tx_power_dbw = 10 * log10(
        tx_info[0].radiated_power_w / len(tx_info[0].antenna_names)
    )
    for k in (0, 3):
        assert -10 * log10(
            abs(ray_paths[0].cir_ampl[k]) ** 2
        ) + tx_power_dbw + tx_power_and_ant_gain_dbw == pytest.approx(92.448, abs=1e-3)
    assert ray_paths[0].cir_delay == unit_delay

    assert (
        solver.deallocate_device_mem_for_results(
            rt_cfg, d_cfrs, d_tau_mins, d_cir_results
        )
        == 0
    )

    # explicitly destroy the emsolver so it can finish all stream operations
    # otherwise there is a race condition if the garbage collector destroys the cuda stream while
    # the emsolver is still using it.
    del solver
    stream.synchronize()


def test_allocate_grows_empty_iptr_vecs() -> None:
    """Empty IPtrVecs grow to one slot per selected RU after allocate."""
    samples_per_slot = 1
    link_distance_cm = 1e3 * 100.0
    freq = 1.0 * 1e9
    height_cm = 500.0
    antenna_roll_angle_first_polz = 0.0
    antenna_roll_angle_second_polz = pi / 2
    mech_azimuth_rads = 0.0
    mech_tilt_rads = 0.0

    rt_cfg = default_rt_config()
    rx_info = default_rx_info(
        height_cm,
        link_distance_cm,
        mech_tilt_rads,
        mech_azimuth_rads,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
    )
    tx_info = default_tx_info(
        height_cm,
        mech_azimuth_rads,
        mech_tilt_rads,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
        freq,
    )
    rx_panel = default_rx_panel(
        freq, antenna_roll_angle_first_polz, antenna_roll_angle_second_polz
    )
    tx_panel = default_tx_panel(
        freq,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
        dual_polarized=True,
    )
    antenna_info = AntennaInfo()
    antenna_info.panels = PanelVec([rx_panel, tx_panel])
    pattern0 = default_pattern(AntennaType.INFINITESIMAL_DIPOLE)
    antenna_info.patterns = PatternVec([pattern0])
    geometry_info = GeometryInfo()

    stream = cp.cuda.Stream()
    solver = AerialEMSolver(
        tx_info, rx_info, antenna_info, geometry_info, rt_cfg, stream.ptr
    )
    solver.register_py_logger()

    tx_indices = U32Vec([0])
    rx_indices = U32VecVec([[0]])
    d_cfrs = IPtrVec([])
    d_tau_mins = IPtrVec([])
    d_cir_results = MultiTimeStepCIRResult()

    assert (
        solver.allocate_device_mem_for_results(
            tx_info,
            rx_info,
            tx_indices,
            rx_indices,
            rt_cfg,
            samples_per_slot,
            d_cfrs,
            d_tau_mins,
            d_cir_results,
        )
        == 0
    )
    assert len(d_cfrs) == len(tx_indices)
    assert len(d_tau_mins) == len(tx_indices)
    for x in d_cfrs:
        assert x != 0  # cfr device pointers should not be null
    for y in d_tau_mins:
        assert y == 0  # write_tau_mins is False, so these stay null

    assert (
        solver.deallocate_device_mem_for_results(
            rt_cfg, d_cfrs, d_tau_mins, d_cir_results
        )
        == 0
    )

    del solver
    stream.synchronize()


def test_emsolver_antenna_rotations() -> None:
    """Test EM solver for multiple time samples with rotated antenna."""
    samples_per_slot = 1
    link_distance_cm = 1e3 * 100.0
    freq = 1.0 * 1e9
    height_cm = 500.0
    antenna_roll_angle_first_polz = 0.0
    antenna_roll_angle_second_polz = pi / 2
    mech_azimuth_rx = pi
    mech_azimuth_rads = 0.0
    mech_tilt_rads = 0.0

    rt_cfg = default_rt_config()
    rx_info = default_rx_info(
        height_cm,
        link_distance_cm,
        mech_tilt_rads,
        mech_azimuth_rx,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
    )
    tx_info = default_tx_info(
        height_cm,
        mech_azimuth_rads,
        mech_tilt_rads,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
        freq,
    )
    rx_panel = default_rx_panel(
        freq, antenna_roll_angle_first_polz, antenna_roll_angle_second_polz
    )
    tx_panel = default_tx_panel(
        freq,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
        dual_polarized=True,
    )
    antenna_info = AntennaInfo()
    antenna_info.panels = PanelVec([rx_panel, tx_panel])
    pattern0 = default_pattern(AntennaType.INFINITESIMAL_DIPOLE)
    antenna_info.patterns = PatternVec([pattern0])
    geometry_info = GeometryInfo()

    stream = cp.cuda.Stream()
    solver = AerialEMSolver(
        tx_info, rx_info, antenna_info, geometry_info, rt_cfg, stream.ptr
    )
    solver.register_py_logger()

    num_samples = 8
    rx_pow = np.zeros((num_samples, 4), dtype=np.float32)
    rx_arg = np.zeros((num_samples, 4), dtype=np.float32)

    for time_idx in range(num_samples):
        # Rotate the roll angle of tx antenna (first polarization)
        tx_info[0].antenna_rotation_angles[0].x = time_idx * math.pi / 4

        tx_indices = U32Vec([0])
        rx_indices = U32VecVec([[0]])
        d_cfrs = IPtrVec([0 for _ in tx_indices])
        d_tau_mins = IPtrVec([0 for _ in tx_indices])
        d_cir_results = MultiTimeStepCIRResult()

        assert (
            solver.allocate_device_mem_for_results(
                tx_info,
                rx_info,
                tx_indices,
                rx_indices,
                rt_cfg,
                samples_per_slot,
                d_cfrs,
                d_tau_mins,
                d_cir_results,
            )
            == 0
        )
        for x in d_cfrs:
            assert x != 0  # cfr device pointers should not be null
        for y in d_tau_mins:
            assert y == 0  # rt config.calculate_tau_mins = False, so these are null

        ray_paths = RayPathVec([])
        assert (
            solver.run_em_solver(
                0,
                tx_info,
                rx_info,
                antenna_info,
                geometry_info,
                tx_indices,
                rx_indices,
                rt_cfg,
                0,
                samples_per_slot,
                ray_paths,
                d_cfrs,
                d_tau_mins,
                CIRResultVec([]),
            )
            == 0
        )

        # Populate rx_pow and rx_arg with the results
        rx_pow[time_idx] = [
            np.abs(ray_paths[0].cir_ampl[0]) ** 2,
            np.abs(ray_paths[0].cir_ampl[1]) ** 2,
            np.abs(ray_paths[0].cir_ampl[2]) ** 2,
            np.abs(ray_paths[0].cir_ampl[3]) ** 2,
        ]
        rx_arg[time_idx] = [
            np.angle(ray_paths[0].cir_ampl[0]),
            np.angle(ray_paths[0].cir_ampl[1]),
            np.angle(ray_paths[0].cir_ampl[2]),
            np.angle(ray_paths[0].cir_ampl[3]),
        ]

        assert (
            solver.deallocate_device_mem_for_results(
                rt_cfg, d_cfrs, d_tau_mins, d_cir_results
            )
            == 0
        )

    # Check polarization loss factor
    eps5 = 1e-5

    rx_pow_copol = rx_pow[0][0]
    assert math.isclose(rx_pow[0][2] / rx_pow_copol, 0, abs_tol=eps5)

    assert math.isclose(rx_pow[1][0] / rx_pow_copol, 0.5, abs_tol=eps5)
    assert math.isclose(rx_pow[1][2] / rx_pow_copol, 0.5, abs_tol=eps5)

    assert math.isclose(rx_pow[2][0] / rx_pow_copol, 0, abs_tol=eps5)
    assert math.isclose(rx_pow[2][2] / rx_pow_copol, 1.0, abs_tol=eps5)

    assert math.isclose(rx_pow[3][0] / rx_pow_copol, 0.5, abs_tol=eps5)
    assert math.isclose(rx_pow[3][2] / rx_pow_copol, 0.5, abs_tol=eps5)

    assert math.isclose(rx_pow[4][0] / rx_pow_copol, 1.0, abs_tol=eps5)
    assert math.isclose(rx_pow[4][2] / rx_pow_copol, 0, abs_tol=eps5)

    assert math.isclose(rx_pow[5][0] / rx_pow_copol, 0.5, abs_tol=eps5)
    assert math.isclose(rx_pow[5][2] / rx_pow_copol, 0.5, abs_tol=eps5)

    assert math.isclose(rx_pow[6][0] / rx_pow_copol, 0, abs_tol=eps5)
    assert math.isclose(rx_pow[6][2] / rx_pow_copol, 1.0, abs_tol=eps5)

    assert math.isclose(rx_pow[7][0] / rx_pow_copol, 0.5, abs_tol=eps5)
    assert math.isclose(rx_pow[7][2] / rx_pow_copol, 0.5, abs_tol=eps5)

    del solver
    stream.synchronize()


# test jagged rx_indices = [[1,2,3], [0,2]]
def test_emsolver_jagged_rx_indices() -> None:
    """Test EM solver with 2 RUs and 4 UEs using jagged rx_indices."""
    samples_per_slot = 1
    link_distance_cm = 1e3 * 100.0
    freq = 1.0 * 1e9
    height_cm = 500.0
    antenna_roll_angle_first_polz = 0.0
    antenna_roll_angle_second_polz = pi / 2
    mech_azimuth_rads = 0.0
    mech_tilt_rads = 0.0

    rt_cfg = default_rt_config()
    rt_cfg.write_cfr_results = True
    rt_cfg.write_cir_results = True
    rt_cfg.write_tau_mins = True

    # Create 2 TXs (RUs) - reuse default and add second TX
    tx_info = default_tx_info(
        height_cm,
        mech_azimuth_rads,
        mech_tilt_rads,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
        freq,
    )
    tx1 = tx_info[0]  # Copy first TX
    tx1.tx_id = 1
    tx1.tx_center = Float3(500.0, 0.0, height_cm)  # Different position
    tx1.loc_antenna = Float3Vec([tx1.tx_center])
    tx_info.append(tx1)

    # Create 4 RXs (UEs) - reuse default and add more
    rx_info = default_rx_info(
        height_cm,
        link_distance_cm,
        mech_tilt_rads,
        mech_azimuth_rads,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
    )
    rx_info[0].rx_id = 0
    for rx_idx in range(1, 4):
        rx = rx_info[0]  # Copy first RX
        rx.rx_id = rx_idx
        rx.rx_center = Float3(
            link_distance_cm + rx_idx * 200.0,
            (rx_idx - 1.5) * 100.0,
            height_cm,
        )
        rx.loc_antenna = Float3Vec([rx.rx_center])
        rx_info.append(rx)

    # Setup antenna info
    rx_panel = default_rx_panel(
        freq, antenna_roll_angle_first_polz, antenna_roll_angle_second_polz
    )
    tx_panel = default_tx_panel(
        freq,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
        dual_polarized=True,
    )
    antenna_info = AntennaInfo()
    antenna_info.panels = PanelVec([rx_panel, tx_panel])
    pattern0 = default_pattern(AntennaType.INFINITESIMAL_DIPOLE)
    antenna_info.patterns = PatternVec([pattern0])
    geometry_info = GeometryInfo()

    stream = cp.cuda.Stream()
    solver = AerialEMSolver(
        tx_info, rx_info, antenna_info, geometry_info, rt_cfg, stream.ptr
    )
    solver.register_py_logger()

    # tx_indices = [0, 1] - both RUs
    # rx_indices = [[1,2,3], [0,2]] - RU0 serves UEs 1,2,3; RU1 serves UEs 0,2
    tx_indices = U32Vec([0, 1])
    rx_indices = U32VecVec([[1, 2, 3], [0, 2]])

    # Verify the structure
    assert len(tx_indices) == 2
    assert len(rx_indices) == 2
    assert len(rx_indices[0]) == 3  # RU0 serves 3 UEs
    assert len(rx_indices[1]) == 2  # RU1 serves 2 UEs

    d_cfrs = IPtrVec([0 for _ in tx_indices])
    d_tau_mins = IPtrVec([0 for _ in tx_indices])
    d_cir_results = MultiTimeStepCIRResult()

    assert (
        solver.allocate_device_mem_for_results(
            tx_info,
            rx_info,
            tx_indices,
            rx_indices,
            rt_cfg,
            samples_per_slot,
            d_cfrs,
            d_tau_mins,
            d_cir_results,
        )
        == 0
    )

    # Verify CFR device pointers are allocated
    for x in d_cfrs:
        assert x != 0, "CFR device pointers should not be null"

    ray_paths = RayPathVec([])
    assert (
        solver.run_em_solver(
            0,
            tx_info,
            rx_info,
            antenna_info,
            geometry_info,
            tx_indices,
            rx_indices,
            rt_cfg,
            0,
            samples_per_slot,
            ray_paths,
            d_cfrs,
            d_tau_mins,
            d_cir_results[0],
        )
        == 0
    )

    # Copy results from device to host
    h_cfrs = DeviceComplex2DVec([DeviceComplexVec()] * len(d_cfrs))
    d2h_ret = solver.copy_results_from_device_to_host(
        tx_indices,
        rx_indices,
        rt_cfg,
        samples_per_slot,
        d_cfrs,
        h_cfrs,
    )
    assert d2h_ret > 0, "Should have copied some CFR data"
    assert isinstance(h_cfrs, DeviceComplex2DVec)
    assert len(h_cfrs) == 2, "Should have results for 2 TXs"

    # Verify we got ray paths (in free space, we should have direct paths)
    assert len(ray_paths) > 0, "Should have at least some ray paths"

    assert (
        solver.deallocate_device_mem_for_results(
            rt_cfg, d_cfrs, d_tau_mins, d_cir_results
        )
        == 0
    )

    del solver
    stream.synchronize()


def test_rt_config_copy_constructor() -> None:
    """Test raytracing config copy constructor."""
    rt = default_rt_config()
    rt_copy = RTConfig(rt)

    assert rt_copy == rt
    assert rt.simulate_ran is False
    assert rt_copy.simulate_ran is False

    # confirm it was indeed copied and not just reference to original
    rt_copy.max_num_bounces += 1
    assert rt_copy != rt
    assert rt.simulate_ran is False
    assert rt_copy.simulate_ran is False


def _null_cir_result(num_taps: int = 1) -> CIRResult:
    """Build a CIRResult whose device pointers are all null."""
    return CIRResult(
        cir_values_ptr=0,
        cir_delays_ptr=0,
        angles_of_departure_ptr=0,
        angles_of_arrival_ptr=0,
        num_rx=1,
        num_samples=1,
        num_tx_horz=1,
        num_tx_vert=1,
        num_tx_pol=1,
        num_rx_horz=1,
        num_rx_vert=1,
        num_rx_pol=1,
        num_taps=num_taps,
    )


def test_cir_result_has_angles_false_for_null_pointers() -> None:
    """Null angle pointers report has_angles() false without touching CUDA."""
    cir = _null_cir_result()
    assert cir.has_angles() is False


def test_cir_result_angles_to_numpy_raises_when_absent() -> None:
    """angles_to_numpy raises before cudaMemcpy when angles were not allocated."""
    cir = _null_cir_result()
    with pytest.raises(ValueError, match="CIR angles are unavailable"):
        cir.angles_to_numpy()


def _check_cir_result_to_numpy(num_rx_pol: int, num_tx_pol: int) -> None:
    """Fill exact-size device buffers, then check what to_numpy hands back.

    The value array has nine extents, the delay and angle arrays only seven
    (no polarization). Both element counts and both shapes are checked, and
    the contents are compared with a direct device-to-host copy of each
    buffer.
    """
    num_rx, num_samples = 2, 3
    num_rx_horz, num_rx_vert = 2, 2
    num_tx_horz, num_tx_vert = 2, 1
    num_taps = 5

    value_shape = (
        num_rx,
        num_samples,
        num_rx_horz,
        num_rx_vert,
        num_rx_pol,
        num_tx_horz,
        num_tx_vert,
        num_tx_pol,
        num_taps,
    )
    delay_shape = (
        num_rx,
        num_samples,
        num_rx_horz,
        num_rx_vert,
        num_tx_horz,
        num_tx_vert,
        num_taps,
    )
    value_size = int(np.prod(value_shape))
    delay_size = int(np.prod(delay_shape))

    ramp = np.arange(value_size, dtype=np.float32)
    h_values = (ramp + 1j * (ramp + 0.5)).astype(np.complex64)
    h_delays = (1000.0 + np.arange(delay_size)).astype(np.float32)
    h_aod = (10.0 + np.arange(2 * delay_size)).astype(np.float32)
    h_aoa = (5000.0 + np.arange(2 * delay_size)).astype(np.float32)

    d_values = cp.asarray(h_values)
    d_delays = cp.asarray(h_delays)
    d_aod = cp.asarray(h_aod)
    d_aoa = cp.asarray(h_aoa)

    cir = CIRResult(
        cir_values_ptr=int(d_values.data.ptr),
        cir_delays_ptr=int(d_delays.data.ptr),
        angles_of_departure_ptr=int(d_aod.data.ptr),
        angles_of_arrival_ptr=int(d_aoa.data.ptr),
        num_rx=num_rx,
        num_samples=num_samples,
        num_tx_horz=num_tx_horz,
        num_tx_vert=num_tx_vert,
        num_tx_pol=num_tx_pol,
        num_rx_horz=num_rx_horz,
        num_rx_vert=num_rx_vert,
        num_rx_pol=num_rx_pol,
        num_taps=num_taps,
    )
    assert cir.cir_value_size() == value_size
    assert cir.cir_delay_size() == delay_size
    assert cir.angle_of_departure_size() == delay_size
    assert cir.angle_of_arrival_size() == delay_size

    values, delays = cir.to_numpy()

    assert values.shape == value_shape
    assert values.size == cir.cir_value_size()
    assert values.tobytes() == cp.asnumpy(d_values).tobytes()

    assert delays.shape == delay_shape
    assert delays.size == cir.cir_delay_size()
    assert delays.tobytes() == cp.asnumpy(d_delays).tobytes()

    assert cir.has_angles() is True
    aod, aoa = cir.angles_to_numpy()
    angle_shape = delay_shape + (2,)
    assert aod.shape == angle_shape
    assert aoa.shape == angle_shape
    assert aod.size == 2 * cir.angle_of_departure_size()
    assert aoa.size == 2 * cir.angle_of_arrival_size()
    assert aod.tobytes() == cp.asnumpy(d_aod).tobytes()
    assert aoa.tobytes() == cp.asnumpy(d_aoa).tobytes()


def test_cir_result_to_numpy_dual_polarized_panels() -> None:
    """Two rx and two tx polarizations: delays are a quarter of the values."""
    _check_cir_result_to_numpy(num_rx_pol=2, num_tx_pol=2)


def test_cir_result_to_numpy_single_polarized_panels() -> None:
    """One polarization each way: values and delays hold the same count."""
    _check_cir_result_to_numpy(num_rx_pol=1, num_tx_pol=1)


def test_cir_result_to_numpy_no_taps_and_no_angles() -> None:
    """No taps and null pointers: both arrays come back empty, angles refused."""
    cir = _null_cir_result(num_taps=0)

    assert cir.has_angles() is False
    assert cir.cir_value_size() == 0
    assert cir.cir_delay_size() == 0

    values, delays = cir.to_numpy()

    assert values.shape == (1, 1, 1, 1, 1, 1, 1, 1, 0)
    assert delays.shape == (1, 1, 1, 1, 1, 1, 0)
    assert values.size == 0
    assert delays.size == 0

    with pytest.raises(ValueError, match="CIR angles are unavailable"):
        cir.angles_to_numpy()


def test_multi_time_step_cir_result_has_angles_false_by_default() -> None:
    """An empty MultiTimeStepCIRResult has no angle buffers."""
    result = MultiTimeStepCIRResult()
    assert result.has_angles is False


def test_build_ue_info() -> None:
    """Test build UE information function."""
    point = Float3(100.0, 200.0, 0.0)
    orientation = Float3(0.5, 0.5, 1.0 / math.sqrt(2))
    test_params: Dict[str, Union[int, float]] = {
        "user_id": 1,
        "user_height_m": 1.7,
        "user_mech_tilt_deg": 30.0,
        "radiated_power_w": 1.0,
        "rx_panel_id": 0,
        "meters_per_unit": 0.02,
    }

    test_panel = AntennaPanel(
        panel_name="panel",
        antenna_names=StringVec(["ant1", "ant2"]),
        antenna_pattern_indices=I32Vec([0, 1]),
        frequencies=FloatVec(),
        thetas=FloatVec(),
        phis=FloatVec(),
        reference_freq=28e9,
        dual_polarized=True,
        num_loc_antenna_horz=2,
        num_loc_antenna_vert=2,
        antenna_spacing_horz=0.5,
        antenna_spacing_vert=0.5,
        antenna_roll_angle_first_polz=0.0,
        antenna_roll_angle_second_polz=math.pi / 2,
    )

    rx_info, error_code = build_ue_info(
        user_id=int(test_params["user_id"]),
        point=point,
        orientation=orientation,
        user_height_m=test_params["user_height_m"],
        user_mech_tilt_deg=test_params["user_mech_tilt_deg"],
        radiated_power_w=test_params["radiated_power_w"],
        rx_panel=test_panel,
        rx_panel_id=int(test_params["rx_panel_id"]),
        meters_per_unit=float(test_params["meters_per_unit"]),
        velocity_3d=Float3(0.0, 0.0, 0.0),
    )

    assert error_code == 0, "Function should return success code"
    assert rx_info is not None, "RXInfo should not be None"

    assert rx_info.rx_id == test_params["user_id"]
    assert rx_info.radiated_power_w == test_params["radiated_power_w"]
    assert rx_info.panel_id == I32Vec([test_params["rx_panel_id"]])

    assert rx_info.antenna_names == test_panel.antenna_names
    assert rx_info.antenna_pattern_indices == test_panel.antenna_pattern_indices
    assert rx_info.num_loc_antenna_horz == test_panel.num_loc_antenna_horz
    assert rx_info.num_loc_antenna_vert == test_panel.num_loc_antenna_vert
    assert rx_info.dual_polarized_antenna == test_panel.dual_polarized

    assert rx_info.t_rx is not None
    assert len(rx_info.t_rx.m) == 4
    assert all(len(row) == 4 for row in rx_info.t_rx.m)

    expected_z = point.z + test_params["user_height_m"] / test_params["meters_per_unit"]
    assert math.isclose(rx_info.rx_center.z, expected_z, rel_tol=1e-5)

    expected_num_antennas = (
        test_panel.num_loc_antenna_horz * test_panel.num_loc_antenna_vert
    )
    assert len(rx_info.loc_antenna) == expected_num_antennas
    assert len(rx_info.ij_antenna) == expected_num_antennas

    assert len(rx_info.antenna_rotation_angles) == 2

    expected_el_rads = math.pi / 4
    expected_az_rads = math.pi / 4
    for i, rot_angle in enumerate(rx_info.antenna_rotation_angles):
        expected_roll = (
            test_panel.antenna_roll_angle_first_polz
            if i == 0
            else test_panel.antenna_roll_angle_second_polz
        )
        assert math.isclose(
            rot_angle.x, expected_roll, rel_tol=1e-5
        ), f"Roll angle mismatch for polarization {i}"

        # Mechanical tilt should be -elevation + user_mech_tilt
        mt = test_params["user_mech_tilt_deg"]
        expected_mech_tilt = -expected_el_rads + math.radians(mt)

        assert math.isclose(
            rot_angle.y, expected_mech_tilt, rel_tol=1e-5
        ), f"Mechanical tilt mismatch: got {rot_angle.y}, expected {expected_mech_tilt}"

        assert math.isclose(
            rot_angle.z, expected_az_rads, rel_tol=1e-5
        ), f"Azimuth mismatch: got {rot_angle.z}, expected {expected_az_rads}"

    # The center of the antenna array should be at rx_center
    antenna_positions = np.array([[ant.x, ant.y, ant.z] for ant in rx_info.loc_antenna])
    center = np.mean(antenna_positions, axis=0)

    assert math.isclose(center[0], rx_info.rx_center.x, rel_tol=1e-5)
    assert math.isclose(center[1], rx_info.rx_center.y, rel_tol=1e-5)
    assert math.isclose(center[2], rx_info.rx_center.z, rel_tol=1e-5)


def test_build_ue_info_exceeds_max_antennas() -> None:
    """Test build_ue_info returns error when antenna count exceeds maximum."""
    point = Float3(100.0, 200.0, 0.0)
    orientation = Float3(0.0, 0.0, 1.0)

    test_panel = AntennaPanel(
        panel_name="panel_has_more_than_64_antennas",
        antenna_names=StringVec(["ant1", "ant2"]),
        antenna_pattern_indices=I32Vec([0, 1]),
        frequencies=FloatVec(),
        thetas=FloatVec(),
        phis=FloatVec(),
        reference_freq=28e9,
        dual_polarized=True,
        num_loc_antenna_horz=8,
        num_loc_antenna_vert=8,
        antenna_spacing_horz=0.5,
        antenna_spacing_vert=0.5,
        antenna_roll_angle_first_polz=0.0,
        antenna_roll_angle_second_polz=math.pi / 2,
    )

    rx_info, error_code = build_ue_info(
        user_id=1,
        point=point,
        orientation=orientation,
        user_height_m=1.7,
        user_mech_tilt_deg=0.0,
        radiated_power_w=1.0,
        rx_panel=test_panel,
        rx_panel_id=0,
        meters_per_unit=0.02,
        velocity_3d=Float3(0.0, 0.0, 0.0),
    )

    assert error_code < 0, f"Expected error code < 0, but got {error_code}"
    assert rx_info.rx_id == 0, "Expected empty RXInfo"
    assert len(rx_info.loc_antenna) == 0, "Expected empty antenna array"


def test_get_building_edges_empty_geometry() -> None:
    """Verify get_building_edges is exposed and returns an empty vector."""
    freq = 3.5e9
    antenna_roll_angle_first_polz = 0.0
    antenna_roll_angle_second_polz = pi / 2
    mech_tilt_rads = 0.0
    mech_azimuth_rads = 0.0
    height_cm = 1000.0
    link_distance_cm = 1000.0

    rt_cfg = default_rt_config()
    rx_info = default_rx_info(
        height_cm,
        link_distance_cm,
        mech_tilt_rads,
        mech_azimuth_rads,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
    )
    tx_info = default_tx_info(
        height_cm,
        mech_azimuth_rads,
        mech_tilt_rads,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
        freq,
    )

    rx_panel = default_rx_panel(
        freq, antenna_roll_angle_first_polz, antenna_roll_angle_second_polz
    )
    tx_panel = default_tx_panel(
        freq,
        antenna_roll_angle_first_polz,
        antenna_roll_angle_second_polz,
        dual_polarized=True,
    )

    antenna_info = AntennaInfo()
    antenna_info.panels = PanelVec([rx_panel, tx_panel])
    antenna_info.patterns = PatternVec(
        [default_pattern(AntennaType.INFINITESIMAL_DIPOLE)]
    )

    geometry_info = GeometryInfo()
    stream = cp.cuda.Stream()
    solver = AerialEMSolver(
        tx_info, rx_info, antenna_info, geometry_info, rt_cfg, stream.ptr
    )

    edges = solver.get_building_edges()

    assert isinstance(edges, BuildingEdgeVec)
    assert len(edges) == 0

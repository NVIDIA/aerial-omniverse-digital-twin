# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a run says when the per-antenna-pair path cap cuts records.

The cap is the one budget of the product that silently changes the
channel: the solve returns 0 and the outputs stay consistent on the kept
set, so the only way a caller learns that records were dropped is the
line the library writes.  These checks run a real solve whose cap binds
and read that line back through the python logger the client registers,
so they cover the path the product actually uses -- the callback, the
level and the text -- and not just the library's own account of it.

The cap counts in a different unit per mode: the pooled scope cuts per
(receiver, antenna pair), fast mode cuts per receiver on the centre paths
every pair shares.  Each mode's receipt has to name its own unit, so a
reader of the log knows what was weighed against what.

Two departures from the shipped configuration, both deliberate: the cap
is 1 or 2 instead of 1000, because the cap binding is the subject and a
scene that binds a cap of 1000 would be a product-scale run; and the
element is the infinitesimal dipole of the scene builders beside this
file instead of the shipped half-wave dipole, because the receipt text
does not depend on the element and the small scenes stay readable on
their own.
"""

# The scene builders below repeat the shape of the ones beside them: each
# file has to be readable on its own, and a shared fixture would tie the
# scene of one check to the scene of another.
# pylint: disable=duplicate-code

import json
import logging
import re
from math import cos, pi, sin
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cupy as cp
import numpy as np
import numpy.typing as npt
import pytest

from aodt.utils import (  # type: ignore[attr-defined]
    Float3,
    Float3Vec,
    FloatVec,
    I32Vec,
    IPtrVec,
    IntPairVec,
    StringVec,
    U32Vec,
    U32VecVec,
)
from aodt.emsolver import (  # type: ignore[attr-defined]
    AerialEMSolver,
    AntennaInfo,
    AntennaPanel,
    AntennaPattern,
    AntennaType,
    CIRResultVec,
    EMDiffuseType,
    EMMaterial,
    EMTruncationScope,
    GeometryInfo,
    MaterialMap,
    Matrix4x4,
    Mesh,
    MeshVec,
    MultiTimeStepCIRResult,
    PanelVec,
    PatternVec,
    RayPathVec,
    RTConfig,
    RXInfo,
    RXInfoVec,
    TXInfo,
    TXInfoVec,
)

# The shipped link geometry, in the centimetre units the solver reads at
# the default meters_per_unit: a 100 m link with a wall beside it, so the
# trace finds a line of sight, its reflection and the scattered records
# the wall's roughness raises.
FREQ_HZ = 3.6e9
LINK_CM = 10000.0
HEIGHT_CM = 500.0
WALL_Y_CM = 3000.0
WALL_TOP_CM = 1500.0
# The shipped panel shape: two elements side by side, dual polarised, at
# half a wavelength, so a solve has four antenna pairs rather than one and
# the two truncation scopes are told apart by what they count.
ELEMENTS = 2
SPACING_CM = 4.163784
SUMMARY = "[truncation-summary]"
RECEIPT = "path truncation BINDING at"
POOLED_UNIT = "(rx, antenna-pair)s exceed"
COMMON_SET_SITE = "(CommonSet):"
BOUND_AT = re.compile(r"bound in this call at (\d+) receiver\(s\)")


def _asset(tails: Tuple[str, ...], name: str) -> Optional[Path]:
    """Return an asset of the source tree by walking up from this file."""
    for parent in Path(__file__).resolve().parents:
        for tail in tails:
            candidate = parent / tail / name
            if candidate.is_file():
                return candidate
    return None


def _shipped_material(material: str) -> EMMaterial:
    """Return one material of the asset pack, read from the pack itself.

    The values a check runs at have to be the ones the product ships --
    the cross-polarisation ratio, the roughness and the scattering
    coefficient of zero that puts the roughness fallback in charge -- so
    they are read from the material file rather than written out here.
    """
    path = _asset(("tests/s3_test_data/assets",), "materials.json")
    if path is None:
        pytest.skip("the material asset pack is not part of an installed package")
    row: Dict[str, Dict[str, float]] = json.loads(path.read_text(encoding="utf-8"))[
        material
    ]
    return EMMaterial(
        a=row["a"]["value"],
        b=row["b"]["value"],
        c=row["c"]["value"],
        d=row["d"]["value"],
        roughness_rms=row["roughness_rms"]["value"],
        k_xpol=row["k_xpol"]["value"],
        scattering_coeff=row["scattering_coeff"]["value"],
        exponent_alpha_R=int(row["exponent_alpha_r"]["value"]),
        exponent_alpha_I=int(row["exponent_alpha_i"]["value"]),
        lambda_R=row["lambda_r"]["value"],
        thickness_m=row["thickness"]["value"],
    )


def _xform(translation: Float3) -> npt.NDArray[np.float32]:
    """Return the panel transform of an upright, unrotated panel."""
    return np.array(
        [
            [cos(0.0), -sin(0.0), 0.0, translation.x],
            [sin(0.0), cos(0.0), 0.0, translation.y],
            [0.0, 0.0, 1.0, translation.z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _elements(center: Float3) -> Float3Vec:
    """Return the element positions of a panel centred on the given point."""
    first = center.y - 0.5 * SPACING_CM * (ELEMENTS - 1)
    return Float3Vec(
        [
            Float3(center.x, first + index * SPACING_CM, center.z)
            for index in range(ELEMENTS)
        ]
    )


def _panel(name: str) -> AntennaPanel:
    """Return a single-element dual-polarised panel at the link frequency."""
    panel = AntennaPanel()
    panel.panel_name = name
    panel.antenna_names = StringVec(["infinitesimal_dipole"] * 2 * ELEMENTS)
    panel.antenna_pattern_indices = I32Vec([0] * 2 * ELEMENTS)
    panel.frequencies = FloatVec([FREQ_HZ])
    panel.thetas = FloatVec([])
    panel.phis = FloatVec([])
    panel.reference_freq = FREQ_HZ
    panel.dual_polarized = True
    panel.num_loc_antenna_horz = ELEMENTS
    panel.num_loc_antenna_vert = 1
    panel.antenna_spacing_horz = SPACING_CM
    panel.antenna_spacing_vert = 0.0
    panel.antenna_roll_angle_first_polz = 0.0
    panel.antenna_roll_angle_second_polz = pi / 2
    return panel


def _transmitter() -> TXInfoVec:
    """Return the one transmitter of the scene."""
    tx0 = TXInfo()
    tx0.tx_id = 1
    tx0.tx_center = Float3(0.0, 0.0, HEIGHT_CM)
    xform = Matrix4x4()
    xform.m = _xform(tx0.tx_center)
    tx0.t_tx = xform
    tx0.panel_id = I32Vec([1])
    tx0.height = 0.0
    tx0.mech_azimuth_deg = 0.0
    tx0.mech_tilt_deg = 0.0
    tx0.carrier_freq = FREQ_HZ
    tx0.carrier_bandwidth = 100 * 1e6
    tx0.subcarrier_spacing_hz = 30 * 1e3
    tx0.fft_size = 64
    tx0.radiated_power_w = 1
    tx0.antenna_names = StringVec(["infinitesimal_dipole"] * 2 * ELEMENTS)
    tx0.antenna_pattern_indices = I32Vec([0] * 2 * ELEMENTS)
    tx0.dual_polarized_antenna = True
    tx0.antenna_rotation_angles = Float3Vec(
        [Float3(0.0, 0.0, 0.0), Float3(pi / 2, 0.0, 0.0)] * ELEMENTS
    )
    tx0.num_loc_antenna_horz = ELEMENTS
    tx0.num_loc_antenna_vert = 1
    tx0.loc_antenna = _elements(tx0.tx_center)
    tx0.ij_antenna = IntPairVec([(index, 0) for index in range(ELEMENTS)])
    return TXInfoVec([tx0])


def _receiver() -> RXInfoVec:
    """Return the one receiver of the scene."""
    rx0 = RXInfo()
    rx0.rx_id = 1
    rx0.rx_center = Float3(LINK_CM, 0.0, HEIGHT_CM)
    xform = Matrix4x4()
    xform.m = _xform(rx0.rx_center)
    rx0.t_rx = xform
    rx0.panel_id = I32Vec([0])
    rx0.radiated_power_w = 1
    rx0.antenna_names = StringVec(["infinitesimal_dipole"] * 2 * ELEMENTS)
    rx0.antenna_pattern_indices = I32Vec([0] * 2 * ELEMENTS)
    rx0.dual_polarized_antenna = True
    rx0.antenna_rotation_angles = Float3Vec(
        [Float3(0.0, 0.0, 0.0), Float3(pi / 2, 0.0, 0.0)] * ELEMENTS
    )
    rx0.num_loc_antenna_horz = ELEMENTS
    rx0.num_loc_antenna_vert = 1
    rx0.loc_antenna = _elements(rx0.rx_center)
    rx0.ij_antenna = IntPairVec([(index, 0) for index in range(ELEMENTS)])
    return RXInfoVec([rx0])


def _geometry() -> GeometryInfo:
    """Return the scene: one wall of the asset pack's concrete beside the link."""
    wall = Mesh()
    corner_a = Float3(-LINK_CM, WALL_Y_CM, 0.0)
    corner_b = Float3(-LINK_CM, WALL_Y_CM, WALL_TOP_CM)
    corner_c = Float3(2.0 * LINK_CM, WALL_Y_CM, WALL_TOP_CM)
    corner_d = Float3(2.0 * LINK_CM, WALL_Y_CM, 0.0)
    wall.mesh_vertices = Float3Vec(
        [corner_a, corner_d, corner_b, corner_b, corner_d, corner_c]
    )
    wall.triangle_material_ids = I32Vec([0, 0])
    wall.is_diffusion = True
    wall.is_diffraction = True
    wall.is_transmission = False

    materials = MaterialMap()
    materials["concrete"] = (0, _shipped_material("concrete"))

    geometry = GeometryInfo()
    geometry.building_mesh = MeshVec([wall])
    geometry.material_dict = materials
    return geometry


def _config(fast_mode: bool, scope: EMTruncationScope, cap: int) -> RTConfig:
    """Return the shipped configuration with the cap lowered until it binds.

    Everything but the cap is what the product runs: 500 thousand rays,
    the 2 m receiver sphere, the Lambertian diffuse model and the default
    ranking.  The cap is the subject of the check, so it is set low enough
    that the trace of this small scene overruns it.
    """
    cfg = RTConfig()
    cfg.num_rays_in_thousands = 500
    cfg.max_num_bounces = 5
    cfg.rx_sphere_radius_cm = 200.0
    cfg.em_diffuse_type = EMDiffuseType.LAMBERTIAN
    cfg.use_only_first_antenna_pair = False
    cfg.write_cfr_results = True
    cfg.write_cir_results = False
    cfg.write_tau_mins = False
    cfg.write_cir_angles = False
    cfg.copy_ray_paths_to_host = True
    cfg.fast_mode = fast_mode
    cfg.truncation_scope = scope
    cfg.max_num_paths_per_ant_pair = cap
    return cfg


def _solve(cfg: RTConfig) -> int:
    """Run one solve of the scene and return the number of kept records."""
    tx_info = _transmitter()
    rx_info = _receiver()
    antenna_info = AntennaInfo()
    antenna_info.panels = PanelVec([_panel("panel_rx"), _panel("panel_tx")])
    pattern = AntennaPattern()
    pattern.pattern_type = AntennaType.INFINITESIMAL_DIPOLE
    antenna_info.patterns = PatternVec([pattern])
    geometry_info = _geometry()

    stream = cp.cuda.Stream()
    solver = AerialEMSolver(
        tx_info, rx_info, antenna_info, geometry_info, cfg, stream.ptr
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
            cfg,
            1,
            d_cfrs,
            d_tau_mins,
            d_cir_results,
        )
        == 0
    )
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
            cfg,
            0,
            1,
            ray_paths,
            d_cfrs,
            d_tau_mins,
            CIRResultVec([]),
        )
        == 0
    )
    kept = len(ray_paths)
    assert (
        solver.deallocate_device_mem_for_results(cfg, d_cfrs, d_tau_mins, d_cir_results)
        == 0
    )
    del solver
    stream.synchronize()
    return kept


def _lines(records: List[logging.LogRecord], needle: str) -> List[logging.LogRecord]:
    """Return the solver log records whose message carries the needle."""
    return [r for r in records if needle in r.getMessage()]


def _receipts(
    caplog: pytest.LogCaptureFixture,
    fast_mode: bool,
    scope: EMTruncationScope,
    cap: int,
) -> List[str]:
    """Run one binding solve and return its per-site receipt lines."""
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="emsolver"):
        _solve(_config(fast_mode=fast_mode, scope=scope, cap=cap))
    return [r.getMessage() for r in _lines(caplog.records, RECEIPT)]


def test_a_binding_cap_closes_the_call_with_a_loud_summary(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A cap that costs the link non-diffuse power says so at WARNING.

    The summary closes every call the cap bound, names how many receivers
    it bound at and echoes the cap in force, and its level follows what
    the cut gave up: with the cap at one record the wall reflection is
    dropped beside the line of sight, worth far more than a thousandth of
    the retained power, so the line has to arrive at WARNING.
    """
    with caplog.at_level(logging.DEBUG, logger="emsolver"):
        kept = _solve(
            _config(fast_mode=True, scope=EMTruncationScope.COMMON_SET, cap=1)
        )
    assert kept > 0

    summaries = _lines(caplog.records, SUMMARY)
    assert len(summaries) == 1, f"{len(summaries)} summary lines, expected one"
    summary = summaries[0]
    assert summary.levelno == logging.WARNING, (
        "the summary of a cut that dropped non-diffuse power arrived at "
        f"{logging.getLevelName(summary.levelno)}"
    )
    match = BOUND_AT.search(summary.getMessage())
    assert match is not None, summary.getMessage()
    assert int(match.group(1)) > 0, "the summary bound at no receiver"
    assert "max_num_paths_per_ant_pair=1" in summary.getMessage()


def test_the_pooled_receipt_counts_in_receiver_antenna_pairs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The pooled scope names the unit it cuts in: one per antenna pair."""
    receipts = _receipts(caplog, False, EMTruncationScope.POOLED, cap=2)
    assert receipts, "the cap bound but wrote no receipt"
    assert all(POOLED_UNIT in line for line in receipts), receipts[0][:200]
    assert not any(COMMON_SET_SITE in line for line in receipts), receipts[0][:200]


def test_the_common_set_receipt_names_its_scope(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The common-set scope names itself in the site of every receipt."""
    receipts = _receipts(caplog, False, EMTruncationScope.COMMON_SET, cap=2)
    assert receipts, "the cap bound but wrote no receipt"
    assert all(COMMON_SET_SITE in line for line in receipts), receipts[0][:200]
    assert not any(POOLED_UNIT in line for line in receipts), receipts[0][:200]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "fast mode caps the centre paths every antenna pair shares, so its "
        "unit is the receiver, but its receipts carry the pooled wording "
        "with a count of one: measured on this scene, 'per-pass truncation: "
        "1 (rx, antenna-pair)s exceed', the same words a pooled cut over one "
        "pair writes. Until the text names the unit a reader cannot tell the "
        "two apart"
    ),
)
def test_the_fast_mode_receipt_names_the_unit_it_counts_in(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fast mode's receipts name the unit fast mode cuts in.

    Fast mode truncates on the centre paths every antenna pair shares, so
    what it cuts per is the receiver and never the antenna pair.  A
    receipt that says otherwise misdescribes what was weighed against
    what, which is the whole purpose of the line.
    """
    receipts = _receipts(caplog, True, EMTruncationScope.COMMON_SET, cap=2)
    assert receipts, "the cap bound but wrote no receipt"
    # Two conditions, not one: a receipt that gained the common-set site
    # but kept the pooled count would still name the wrong unit.
    assert not any(POOLED_UNIT in line for line in receipts), receipts[0][:200]
    assert all(COMMON_SET_SITE in line for line in receipts), receipts[0][:200]

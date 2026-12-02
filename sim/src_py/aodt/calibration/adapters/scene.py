# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Converts asim_em producer messages into calibration scene-input records.

Unpacks ``StartSimResult`` into the decomposed inputs the native pipeline
entry takes; panels and patterns are pre-converted, meshes are collapsed
into columnar arrays.
"""

import logging
from typing import List, NamedTuple, Optional

import numpy as np
import torch

from aodt.connector.omni_messages import StartSimResult
from aodt.emsolver import AntennaPanel  # type: ignore[attr-defined]
from aodt.emsolver import AntennaPattern  # type: ignore[attr-defined]
from aodt.emsolver import EMDiffuseType  # type: ignore[attr-defined]
from aodt.emsolver import PanelVec  # type: ignore[attr-defined]
from aodt.emsolver import PatternVec  # type: ignore[attr-defined]
from aodt.emsolver import RXInfo  # type: ignore[attr-defined]
from aodt.emsolver import TXInfo  # type: ignore[attr-defined]
from aodt.emsolver import ScattererInfo  # type: ignore[attr-defined]


def to_num_emitted_rays_in_thousands(ssr: StartSimResult) -> Optional[int]:
    """Read the run's launch-ray count (Scenario ``sim:em:rays``), if any.

    ``None`` when the producer didn't supply a count. Required by the
    core; ``cal_runner`` raises before the entry is reached if missing.
    """
    rt_config = getattr(ssr, "rt_config", None)
    rays_k = getattr(rt_config, "num_rays_in_thousands", None)
    return int(rays_k) if rays_k is not None else None


class SceneInputArgs(NamedTuple):
    """The pipeline entry's scene arguments, as one return value.

    Named fields keep ``panels``/``patterns`` and ``ru_infos``/``ue_infos``
    pairs from silently swapping at the call site.
    """

    panels: List[AntennaPanel]
    patterns: List[AntennaPattern]
    ru_infos: List[TXInfo]
    ue_infos: List[RXInfo]
    hashes_per_prim: torch.Tensor
    scatterer_timeline: List[List[ScattererInfo]]


_ROLL_TOLERANCE_RAD = np.deg2rad(1e-3)

# Same text as the native trace entry's own check, so the two guards read as
# one rule wherever the failure surfaces.
FAST_MODE_ERROR = (
    "cal: rt fast_mode is enabled, calibration cannot run in fast mode. Fast "
    "mode traces centre paths and steers per element pair analytically; "
    "calibration needs the per-path geometry of every traced path. Set "
    "fast_mode to false."
)

# Same text as the native trace entry's own check. Calibration models one
# diffuse lobe, the Lambertian one; a scene traced with the directional lobe
# does not match that model.
DIFFUSE_TYPE_ERROR = (
    "cal: directional diffuse scattering (lambertian_mode=false) is not "
    "supported by calibration; only the Lambertian diffuse lobe is "
    "calibrated. Set sim:em:diffuse_type to Lambertian."
)

# Builtin radiation patterns calibration evaluates, spelled as the core spells
# them. Isotropic is out of scope: the model rotates and contracts a polarized
# field, which an isotropic end cannot carry. Any other panel name is a custom
# pattern with its own radiation-pattern table.
_POLARIZED_BUILTIN_PATTERNS = (
    "polarized_isotropic",
    "infinitesimal_dipole",
    "halfwave_dipole",
    "rec_microstrip_patch",
    "threegpp_38901",
)


def _unsupported_pattern_error(name: str, why: str) -> str:
    """Build the message in the core's own shape, so both guards read as one."""
    accepted = " ".join(_POLARIZED_BUILTIN_PATTERNS)
    return (
        f"cal: antenna pattern '{name}' {why}. Isotropic antennas are out of "
        f"scope for calibration. Accepted: {accepted} or a custom pattern "
        "with a radiation-pattern table."
    )


def _check_panel_pattern(panel: AntennaPanel) -> None:
    """Rejects a panel whose first antenna name means isotropic.

    RU and UE infos copy their panel's names, so the panels are the one place
    the rule needs checking before the core. An unknown entity name against a
    builtin panel is the core's own check.
    """
    names = list(panel.antenna_names)
    if not names:
        raise ValueError(
            _unsupported_pattern_error(
                "",
                f"is missing on panel '{panel.panel_name}' "
                "(no antenna name means isotropic)",
            )
        )
    if names[0].lower().replace(" ", "_").replace("-", "_") == "isotropic":
        raise ValueError(
            _unsupported_pattern_error(
                names[0], f"is isotropic on panel '{panel.panel_name}'"
            )
        )


def _check_second_port_roll(ru: TXInfo) -> None:
    """Rejects a dual-polarized RU whose second port is not a quarter turn on.

    The calibrated-panel export writes port 2 a quarter turn after port 1, so
    any other second roll would be exported against the wrong polarization
    without an error.
    """
    angles = list(ru.antenna_rotation_angles)
    if not ru.dual_polarized_antenna or len(angles) < 2:
        return
    first, second = angles[0].x, angles[1].x
    # Wrap the difference into [-pi, pi) around +pi/2 before comparing.
    off_quarter_turn = (second - first - np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
    if abs(off_quarter_turn) > _ROLL_TOLERANCE_RAD:
        raise ValueError(
            f"cal: RU {ru.tx_id} second polarization roll must be the first "
            f"plus 90 degrees, got {np.rad2deg(first):.1f} and "
            f"{np.rad2deg(second):.1f}"
        )


def check_scene_config(ssr: StartSimResult, em_panels: PanelVec) -> None:
    """Refuse a scene configuration calibration does not support.

    Raises ``ValueError`` when the RT config enables fast mode or a
    non-Lambertian diffuse lobe, a panel's first antenna is isotropic or
    unnamed, the RUs disagree on ``fft_size`` or a dual-polarized RU's second
    port roll is not the first plus 90 degrees.
    """
    rt_config = ssr.rt_config
    if rt_config is not None and rt_config.fast_mode:
        raise ValueError(FAST_MODE_ERROR)
    if rt_config is not None and rt_config.em_diffuse_type != EMDiffuseType.LAMBERTIAN:
        raise ValueError(DIFFUSE_TYPE_ERROR)
    for panel in em_panels:
        _check_panel_pattern(panel)
    ru_infos = list(ssr.ru_infos or [])
    # One frequency grid serves every RU, so they must agree on fft_size.
    if len({ru.fft_size for ru in ru_infos}) > 1:
        sizes = ", ".join(f"RU {ru.tx_id}: {ru.fft_size}" for ru in ru_infos)
        raise ValueError(f"cal: all RUs must share one fft_size, got {sizes}")
    for ru in ru_infos:
        _check_second_port_roll(ru)


def to_antenna_and_geometry_inputs(
    ssr: StartSimResult,
    em_panels: PanelVec,
    em_patterns: PatternVec,
    scatterer_timeline: Optional[list[list[ScattererInfo]]] = None,
) -> Optional[SceneInputArgs]:
    """Unpacks a StartSimResult into the core's decomposed scene arguments.

    ``em_panels``/``em_patterns`` are pre-converted once per run. Returns
    ``None`` (logged) when the stage geometry is missing, and raises
    ``ValueError`` on a configuration ``check_scene_config`` refuses or when
    cars come with more than one reference car mesh.
    """
    geometry_info = ssr.geometry_info
    if geometry_info is None:
        logging.error(
            "start_sim_result.geometry_info is None; "
            "the core reads material_dict / meters_per_unit off it"
        )
        return None

    check_scene_config(ssr, em_panels)

    hashes_per_prim = ssr.list_of_hashes
    if scatterer_timeline and len(geometry_info.scatterer_mesh) != 1:
        raise ValueError("cal: car ingestion requires one reference car mesh")

    ru_infos = list(ssr.ru_infos or [])

    return SceneInputArgs(
        panels=list(em_panels),
        patterns=list(em_patterns),
        ru_infos=ru_infos,
        ue_infos=list(ssr.ue_infos or []),
        # Only what the core cannot read off the ``GeometryInfo`` the entry
        # already receives alongside it: the stage hashes and the car poses.
        # pybind's run_calibration_pipeline takes hashes_per_prim as a
        # torch.Tensor, not a numpy array -- the producer emits int64.
        hashes_per_prim=torch.from_numpy(
            np.ascontiguousarray(
                hashes_per_prim
                if hashes_per_prim is not None
                else np.empty(0, dtype=np.int64)
            )
        ),
        scatterer_timeline=scatterer_timeline or [],
    )

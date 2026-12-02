# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibrated prim-container assembly — at the seam.

Assembles the calibrated prim container from the C++ ``CalibrationResult``
(status, loss, calibrated-state views) plus the seam's own boundary inputs
(the emsolver TXInfo/RXInfo/AntennaPanel ``ru_infos``/``ue_infos``/``panels``
arguments). Builds final simulation prims directly. A missing TXInfo/RXInfo
is a wiring bug and raises.
"""

# The seam logs with %-style arguments; the shared .pylintrc checks {}-style.

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Dict,
    Iterable,
    Mapping,
    Protocol,
    Sequence,
    TypeVar,
)

import numpy as np

from aodt.calibration.adapters.prims import FetcherPrimContainer
from aodt.calibration.export.time_axis import select_active_timesteps
from aodt.fetcher.antenna_prim import PanelPrim
from aodt.fetcher.node_prim import RUPrim, UEPrim
from aodt.fetcher.sim_config_parser import GPXConfig
from aodt.fetcher.utils import Float3

from aodt.calibration import SPEED_OF_LIGHT  # type: ignore[attr-defined]

if TYPE_CHECKING:
    import torch

    from aodt.emsolver import (  # type: ignore[attr-defined]
        AntennaPanel,
        RXInfo,
        TXInfo,
    )
    from aodt.calibration.cal_records import CalibrationParams


_T = TypeVar("_T")


class MaterialStateProtocol(Protocol):
    """Static surface of the bound C++ ``MaterialState``."""

    @property
    def has_active(self) -> bool:
        """Whether any polygon row was trainable this run."""

    @property
    def rows(self) -> "torch.Tensor | None":
        """Material parameter rows."""

    @property
    def param_indices(self) -> "Mapping[str, int]":
        """Material parameter name-to-index map."""

    @property
    def n_def_materials(self) -> int:
        """Number of default materials."""

    @property
    def polygon_hashes(self) -> "Sequence[str]":
        """Polygon catalog keys, in row order."""

    @property
    def adaptive_hash_rows(self) -> "Mapping[str, int]":
        """Polygon hash to material row, empty when the result carries none."""

    @property
    def prim_material_tag(self) -> "torch.Tensor | None":
        """Per-prim material row, int32 (-1 = none)."""


class VegetationStateProtocol(Protocol):
    """Static surface of the bound C++ ``VegetationState``."""

    @property
    def has_active(self) -> bool:
        """Whether any vegetation row was trainable this run."""

    @property
    def rows(self) -> "torch.Tensor | None":
        """Vegetation parameter rows."""

    @property
    def has_params(self) -> bool:
        """Whether vegetation parameters are present."""

    @property
    def param_indices(self) -> "Mapping[str, int]":
        """Vegetation parameter name-to-index map."""

    @property
    def hashes(self) -> "Sequence[str]":
        """Vegetation keys, list_idx order."""

    @property
    def minted_tag_base(self) -> int:
        """Base tag id for minted vegetation materials."""

    @property
    def n_asset_materials(self) -> int:
        """Number of vegetation asset materials."""


class RadioStateProtocol(Protocol):
    """Static surface of the bound C++ ``RadioState``."""

    @property
    def ru_angles(self) -> "torch.Tensor | None":
        """RU angles."""

    @property
    def ue_angles(self) -> "torch.Tensor | None":
        """UE angles."""

    @property
    def time_axis(self) -> "torch.Tensor | None":
        """Calibration time axis."""

    @property
    def ru_ids(self) -> "Sequence[int]":
        """RU entity ids."""

    @property
    def ue_ids(self) -> "Sequence[int]":
        """UE entity ids."""

    @property
    def ru_panel_ids(self) -> "Sequence[int]":
        """RU panel ids."""

    @property
    def ue_panel_ids(self) -> "Sequence[int]":
        """UE panel ids."""

    @property
    def ue_num_polz(self) -> "Sequence[int]":
        """UE polarization counts."""

    @property
    def ue_rot_offsets(
        self,
    ) -> "Mapping[int, Mapping[int, Sequence[float]]]":
        """UE rotation offsets by RU id and UE id."""

    @property
    def indoor_ue_ids(self) -> "Sequence[int]":
        """UE ids that were not trained."""


class CodebookStateProtocol(Protocol):
    """Static surface of the bound C++ ``CodebookState``."""

    @property
    def panels(self) -> "Mapping[int, AntennaPanel]":
        """Calibration panels by panel id."""

    @property
    def effective_beam_weights(self) -> "torch.Tensor | None":
        """Effective beam weights."""

    @property
    def effective_beam_alive_mask(self) -> "torch.Tensor | None":
        """Effective beam alive mask."""

    @property
    def effective_beam_theta(self) -> "torch.Tensor | None":
        """Effective beam theta angles."""

    @property
    def effective_beam_phi(self) -> "torch.Tensor | None":
        """Effective beam phi angles."""


class CalibrationResultProtocol(Protocol):
    """Static surface of the bound C++ ``CalibrationResult``.

    The one contract the seam's output assembly reads; the runtime object is
    ``aodt.calibration.CalibrationResult``. The trained state lives in the
    four blocks below, not as flat attributes.
    """

    @property
    def status(self) -> int:
        """Calibration status code."""

    @property
    def final_loss(self) -> "float | None":
        """Final calibration loss."""

    @property
    def calibrated_outputs_ready(self) -> bool:
        """Whether calibrated outputs are ready."""

    @property
    def active_groups(self) -> "Sequence[str]":
        """Active calibration groups."""

    @property
    def materials(self) -> MaterialStateProtocol:
        """Trained material state."""

    @property
    def vegetation(self) -> VegetationStateProtocol:
        """Trained vegetation state."""

    @property
    def radio(self) -> RadioStateProtocol:
        """Per-entity angle state."""

    @property
    def codebook(self) -> CodebookStateProtocol:
        """Beam / codebook state."""


def _calibrated_ue_gpx_relative_path(entity_id: int) -> str:
    """Return the run-relative GPX path produced by GPX export (relative to the output root)."""
    return (Path("Calibrated") / "UE_gpx" / f"ue_{entity_id}_trajectory.gpx").as_posix()


def _wrap_degrees_0_360(angle_deg: float) -> float:
    """Normalize an azimuth-like angle into [0, 360)."""
    wrapped = float(angle_deg) % 360.0
    if math.isclose(wrapped, 360.0):
        return 0.0
    return wrapped


def _as_sequence(value: "Iterable[_T] | None") -> "list[_T]":
    """Return a best-effort list for Python and pybind vector payloads."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        return list(value)
    except TypeError:
        return []


def _panel_id_from_name(panel_name: "str | None") -> int:
    """Extract integer id from panel names like panel_03."""
    if not panel_name:
        return -1
    try:
        return int(panel_name.split("_")[1])
    except (IndexError, ValueError):
        return -1


def _scene_panel_id(input_panels: "Iterable[AntennaPanel]", panel_index: int) -> int:
    """Return the id of the scene panel at ``panel_index`` (RXInfo.panel_id).

    The scene panel list is sorted by id and each panel is named
    ``panel_<id>``; the SimConfig panel fields take the id, not the index.
    """
    panels = _as_sequence(input_panels)
    panel_id = -1
    if 0 <= panel_index < len(panels):
        panel_id = _panel_id_from_name(panels[panel_index].panel_name)
    if panel_id < 0:
        raise ValueError(f"No named scene panel at index {panel_index}")
    return panel_id


def _watts_to_dbm(watts: "int | float") -> float:
    """Convert watts to dBm."""
    watts_f = float(watts)
    return round(10.0 * math.log10(watts_f / 1.0e-3), 4)


def _mhz_from_frequency(value: "int | float") -> float:
    """Return frequency in MHz for Hz or MHz input values."""
    freq = float(value)
    if freq > 500000.0:
        # Hz values arrive as float32, where 3619 MHz reads back as
        # 3619000064 Hz. The shortest decimal of that float32 is the
        # configured value, and the panel loader compares frequencies exactly.
        if float(np.float32(freq)) == freq:
            freq = float(str(np.float32(freq)))
        return freq / 1.0e6
    return freq


def _is_target_active(
    calib_params: "CalibrationParams | None",
    entity_type: str,
) -> bool:
    """Check whether angle calibration is ON for the given entity type.

    Defaults to True when the calibration target flag is unavailable.
    """
    calibration_target = (
        calib_params.native.targets if calib_params is not None else None
    )
    if calibration_target is None:
        return True
    return bool(getattr(calibration_target, entity_type, True))


def _input_info(infos: "Iterable[_T]", id_attr: str, label: str, entity_id: int) -> _T:
    """Return the info whose ``id_attr`` equals ``entity_id``; missing = wiring bug."""
    for info in _as_sequence(infos):
        if int(getattr(info, id_attr)) == entity_id:
            return info
    raise ValueError(f"No {label} found for {entity_id}")


def _base_angles_deg_by_ru_id(
    ru_infos: "Iterable[TXInfo]",
) -> "Dict[int, tuple[float, float, float]]":
    """Return configured RU (roll, tilt, azimuth) in DEGREES, keyed by RU id.

    Read straight off the seam's own boundary records.
    """
    by_id: "Dict[int, tuple[float, float, float]]" = {}
    for ru_info in _as_sequence(ru_infos):
        rot_angles = _as_sequence(getattr(ru_info, "antenna_rotation_angles", None))
        roll_deg = (
            math.degrees(float(getattr(rot_angles[0], "x", 0.0))) if rot_angles else 0.0
        )
        by_id[int(ru_info.tx_id)] = (
            roll_deg,
            float(getattr(ru_info, "mech_tilt_deg", 0.0)),
            float(getattr(ru_info, "mech_azimuth_deg", 0.0)),
        )
    return by_id


def _port1_roll_offset_deg(ru_info: "TXInfo") -> float:
    """Return the second port's roll minus the first port's roll, in DEGREES.

    A dual-polarized RU whose record carries one rotation angle per port
    sets its own second roll; every other RU has port 1 a quarter turn after
    port 0. This is the port-1 roll the forward applies.
    """
    rot_angles = _as_sequence(getattr(ru_info, "antenna_rotation_angles", None))
    if bool(getattr(ru_info, "dual_polarized_antenna", False)) and len(rot_angles) > 1:
        return math.degrees(float(rot_angles[1].x) - float(rot_angles[0].x))
    return 90.0


def _base_angles_deg_by_ue_id(
    ue_infos: "Iterable[RXInfo]",
) -> "Dict[int, tuple[float, float, float]]":
    """Return configured UE (roll, tilt, azimuth) in DEGREES, keyed by UE id.

    All three angles come from ``antenna_rotation_angles[0]`` (x/y/z radians).
    """
    by_id: "Dict[int, tuple[float, float, float]]" = {}
    for ue_info in _as_sequence(ue_infos):
        rot_angles = _as_sequence(getattr(ue_info, "antenna_rotation_angles", None))
        if not rot_angles:
            by_id[int(ue_info.rx_id)] = (0.0, 0.0, 0.0)
            continue
        first = rot_angles[0]
        by_id[int(ue_info.rx_id)] = (
            math.degrees(float(getattr(first, "x", 0.0))),
            math.degrees(float(getattr(first, "y", 0.0))),
            math.degrees(float(getattr(first, "z", 0.0))),
        )
    return by_id


def _input_panel_index_by_entity_id(
    infos: "Iterable[_T]", id_attr: str
) -> "Dict[int, int]":
    """Return the scene input panel index per entity, keyed by entity id.

    ``panel_id[0]`` of a TXInfo/RXInfo is the index, in the scene panel list,
    of the panel the core clones a per-entity panel from. An empty list means
    index 0, as the core reads it.
    """
    by_id: "Dict[int, int]" = {}
    for info in _as_sequence(infos):
        panel_ids = _as_sequence(getattr(info, "panel_id", None))
        by_id[int(getattr(info, id_attr))] = int(panel_ids[0]) if panel_ids else 0
    return by_id


def _ru_values_trained(
    result: "CalibrationResultProtocol",
    calib_params: "CalibrationParams | None",
) -> bool:
    """Whether the run learned an RU value.

    True when an RU angle or beam group was active, or when the RU angle
    tensor of an active RUs target carries a non-zero roll offset. A run that
    learned no RU value keeps the submitted RU panels: no per-RU panel is
    minted and the RU prims point at their input panels.
    """
    if not _as_sequence(result.radio.ru_ids):
        return False
    if {"ru_angles", "ru_beams"} & set(result.active_groups):
        return True
    if not _is_target_active(calib_params, "RUs"):
        return False
    ru_tensor = result.radio.ru_angles
    return ru_tensor is not None and bool((ru_tensor[:, 0, 0] != 0).any())


def _refuse_ue_panel_roll_spread(
    ue_rows: "list[tuple[int, int, float, float, float]]",
) -> None:
    """Refuse trained UEs that share one exported panel but not one roll.

    The simulation holds one panel type for all UEs and the forward learns
    one roll per input panel, so UEs sharing an exported panel carry the
    same learned roll by construction. A spread means the forward and the
    export disagree on the roll's shape: a bug, not a value to average.
    """
    rows_by_panel: "Dict[int, list[tuple[int, float]]]" = {}
    for ue_id, panel_id, roll_deg, _, _ in ue_rows:
        rows_by_panel.setdefault(panel_id, []).append((ue_id, roll_deg))
    for panel_id, rows in rows_by_panel.items():
        first = rows[0][1]
        rolls = [first + ((r - first + 180.0) % 360.0 - 180.0) for _, r in rows]
        if max(rolls) - min(rolls) > _PANEL_ROLL_TOLERANCE_DEG:
            raise ValueError(
                f"UE panel {panel_id}: learned rolls differ across the UEs "
                "sharing it, "
                + ", ".join(
                    f"UE {ue_id} {r:.6f} deg" for (ue_id, _), r in zip(rows, rolls)
                )
                + "; the forward learns one roll per input panel"
            )


def _input_panel(
    input_panels: "Iterable[AntennaPanel]",
    result: "CalibrationResultProtocol",
    panel_id: int,
) -> "tuple[AntennaPanel, bool]":
    """Return baseline panel metadata from scene inputs or runtime panels.

    The second tuple element is True when the panel came from scene inputs.
    """
    for panel in _as_sequence(input_panels):
        if _panel_id_from_name(panel.panel_name) == panel_id:
            return panel, True
    runtime_panels = result.codebook.panels or {}
    runtime = runtime_panels.get(panel_id)
    if runtime is not None:
        return runtime, False
    raise ValueError(f"No AntennaPanel found for panel {panel_id}")


def _panel_frequency_mhz_values(
    panel: "AntennaPanel",
) -> "tuple[float, list[float]]":
    """Return panel reference and list frequencies in MHz."""
    reference_mhz = _mhz_from_frequency(panel.reference_freq)
    raw_frequencies = _as_sequence(panel.frequencies)
    frequencies = [_mhz_from_frequency(freq) for freq in raw_frequencies]
    return reference_mhz, frequencies


def _spacing_mm_from_panel(
    panel: "AntennaPanel",
    attr_native: str,
    reference_mhz: float,
    *,
    from_scene_inputs: bool,
) -> float:
    """Return spacing in mm from the panel's native spacing unit.

    The unit is cm for scene-input panels, wavelengths for runtime panel views.
    """
    spacing_native = float(getattr(panel, attr_native))
    if from_scene_inputs:
        return spacing_native * 10.0

    wavelength_mm = SPEED_OF_LIGHT * 1000.0 / (reference_mhz * 1.0e6)
    return float(spacing_native * wavelength_mm)


_PANEL_ROLL_TOLERANCE_DEG = 1e-6  # float roundtrip noise, not a real difference


def _raise_on_panel_roll_mismatch(
    panel_id: int,
    prev_entity_id: int,
    prev_panel: "PanelPrim",
    new_entity_id: int,
    new_panel: "PanelPrim",
) -> None:
    """Reject two entities sharing panel_id with different calibrated roll.

    A shared panel_id is normal catalog reuse when the roll matches: both
    entities left it un-learned, or learned the identical value. A roll
    mismatch means the two entities were independently learned and cannot
    legitimately share one panel_id -- calibration mints a new panel_id per
    learned entity, so a collision with differing roll is an allocation
    bug, not benign reuse.
    """
    if (
        abs(
            prev_panel.antenna_roll_angle_first_polz_degree
            - new_panel.antenna_roll_angle_first_polz_degree
        )
        <= _PANEL_ROLL_TOLERANCE_DEG
        and abs(
            prev_panel.antenna_roll_angle_second_polz_degree
            - new_panel.antenna_roll_angle_second_polz_degree
        )
        <= _PANEL_ROLL_TOLERANCE_DEG
    ):
        return
    raise ValueError(
        f"build_calibrated_sim_prim_container: panel_id {panel_id} is shared "
        f"by entity {prev_entity_id} "
        f"(roll {prev_panel.antenna_roll_angle_first_polz_degree}/"
        f"{prev_panel.antenna_roll_angle_second_polz_degree}) "
        f"and entity {new_entity_id} "
        f"(roll {new_panel.antenna_roll_angle_first_polz_degree}/"
        f"{new_panel.antenna_roll_angle_second_polz_degree}) "
        "with different calibrated roll -- two independently learned "
        "entities cannot share one panel id"
    )


def _register_entity_panel(
    panel_prims: "dict[int, PanelPrim]",
    panel_owner: "dict[int, int]",
    panel_id: int,
    entity_id: int,
    new_panel: PanelPrim,
) -> None:
    """Record an entity's minted panel, refusing a roll mismatch on a shared id."""
    if panel_id in panel_prims:
        _raise_on_panel_roll_mismatch(
            panel_id,
            panel_owner[panel_id],
            panel_prims[panel_id],
            entity_id,
            new_panel,
        )
    panel_prims[panel_id] = new_panel
    panel_owner[panel_id] = entity_id


def _panel_prim_from_input(
    input_panels: "Iterable[AntennaPanel]",
    result: "CalibrationResultProtocol",
    panel_id: int,
    first_pol_roll_deg: float,
    second_pol_roll_deg: float,
) -> PanelPrim:
    """Build a PanelPrim from input metadata plus calibrated roll."""
    panel, from_scene_inputs = _input_panel(input_panels, result, panel_id)
    reference_mhz, frequencies = _panel_frequency_mhz_values(panel)
    antenna_names = [str(name) for name in _as_sequence(panel.antenna_names)]
    thetas = [float(theta) for theta in _as_sequence(panel.thetas)]
    phis = [float(phi) for phi in _as_sequence(panel.phis)]

    return PanelPrim(
        id=panel_id,
        antenna_names=antenna_names,
        dual_polarized=bool(panel.dual_polarized),
        reference_freq_mhz=reference_mhz,
        frequencies=frequencies,
        num_frequencies=len(frequencies),
        antenna_spacing_horz_mm=_spacing_mm_from_panel(
            panel,
            "antenna_spacing_horz",
            reference_mhz,
            from_scene_inputs=from_scene_inputs,
        ),
        antenna_spacing_vert_mm=_spacing_mm_from_panel(
            panel,
            "antenna_spacing_vert",
            reference_mhz,
            from_scene_inputs=from_scene_inputs,
        ),
        num_loc_antenna_horz=int(panel.num_loc_antenna_horz),
        num_loc_antenna_vert=int(panel.num_loc_antenna_vert),
        antenna_roll_angle_first_polz_degree=first_pol_roll_deg,
        antenna_roll_angle_second_polz_degree=second_pol_roll_deg,
        thetas=thetas,
        phis=phis,
    )


def _input_mech_tilt_deg(
    ue_input_mech_tilt_deg: "Mapping[int, float] | None", ue_id: int
) -> float:
    """Return the input ``aerial_ue_mech_tilt`` an uncalibrated UE exports.

    The RXInfo tilt is the input tilt minus the trajectory elevation, so
    writing it back would make a re-run subtract the elevation twice.
    """
    if ue_input_mech_tilt_deg is None or ue_id not in ue_input_mech_tilt_deg:
        raise ValueError(f"UE {ue_id}: no input mech tilt to export")
    return float(ue_input_mech_tilt_deg[ue_id])


# pylint: disable-next=too-many-branches
def get_calibrated_angle_export_rows(
    result: "CalibrationResultProtocol",
    calib_params: "CalibrationParams | None",
    ru_infos: "Iterable[TXInfo]",
    ue_infos: "Iterable[RXInfo]",
    ue_input_mech_tilt_deg: "Mapping[int, float] | None" = None,
) -> "dict[str, list[tuple[int, int, float, float, float]]] | None":
    """Calibrated roll/tilt/azimuth in degrees per RU and UE.

    When calibration is OFF for an entity type, returns the original YAML
    input values (pure passthrough). When ON, the learned offset from the
    core is added onto the configured base orientation read off
    ``ru_infos``/``ue_infos`` for RU angles and UE roll; the UE tilt is the
    input mechanical tilt in both cases, the learned per-sample correction
    rides in the GPX (see the UE branch). ``ue_input_mech_tilt_deg`` is each
    UE's input ``aerial_ue_mech_tilt`` by id.

    Returns:
        dict with keys 'ru' and 'ue', each a list of
        (entity_id, panel_id, roll_deg, tilt_deg, azimuth_deg), or None when
        a required angle tensor is unavailable. The panel id of a passthrough
        entity is its input panel's scene index, the clone id otherwise.
    """
    ru_calibrated = _is_target_active(calib_params, "RUs")
    ue_calibrated = _is_target_active(calib_params, "UEs")

    ru_tensor: "torch.Tensor | None" = result.radio.ru_angles if ru_calibrated else None
    ue_tensor: "torch.Tensor | None" = result.radio.ue_angles if ue_calibrated else None
    if ru_calibrated and ru_tensor is None:
        return None
    if ue_calibrated and ue_tensor is None:
        return None

    ru_base = _base_angles_deg_by_ru_id(ru_infos)
    ue_base = _base_angles_deg_by_ue_id(ue_infos)

    # A run that learned no RU value keeps the submitted RU panels: its RU
    # rows carry the input panel's scene index, like a passthrough UE row.
    ru_trained = _ru_values_trained(result, calib_params)
    ru_input_panel = _input_panel_index_by_entity_id(ru_infos, "tx_id")
    ru_rows: "list[tuple[int, int, float, float, float]]" = []
    for i, ru_id in enumerate(result.radio.ru_ids):
        clone_panel_id = int(result.radio.ru_panel_ids[i])
        ru_panel_id = (
            clone_panel_id
            if ru_trained
            else ru_input_panel.get(int(ru_id), clone_panel_id)
        )
        base_roll_deg, base_tilt_deg, base_azimuth_deg = ru_base.get(
            int(ru_id), (0.0, 0.0, 0.0)
        )
        if ru_calibrated:
            if ru_tensor is None:
                return None
            # The learned tensor is an additive offset on the entity base
            # orientation (the forward adds it onto the raypath base), so
            # export base + offset: the aerial_gnb_* fields keep absolute
            # semantics in both the calibrated and passthrough branches.
            ru_rows.append(
                (
                    int(ru_id),
                    ru_panel_id,
                    base_roll_deg + math.degrees(ru_tensor[i, 0, 0].item()),
                    base_tilt_deg + math.degrees(ru_tensor[i, 0, 1].item()),
                    base_azimuth_deg + math.degrees(ru_tensor[i, 0, 2].item()),
                )
            )
        else:
            ru_rows.append(
                (
                    int(ru_id),
                    ru_panel_id,
                    base_roll_deg,
                    base_tilt_deg,
                    base_azimuth_deg,
                )
            )

    # All UEs of a scene must carry one panel type, so UEs sharing an input
    # panel share the exported panel: the input panel itself (its scene
    # index here, its id once the prim is built) when UEs are passthrough,
    # the first clone id minted for that input panel when UEs are
    # calibrated.
    ue_input_panel = _input_panel_index_by_entity_id(ue_infos, "rx_id")
    shared_ue_panel: "Dict[int, int]" = {}
    ue_rows: "list[tuple[int, int, float, float, float]]" = []
    trained_ue_ids: "set[int]" = set()
    indoor_ue_ids = {int(ue_id) for ue_id in result.radio.indoor_ue_ids}
    for i, ue_id in enumerate(result.radio.ue_ids):
        clone_panel_id = int(result.radio.ue_panel_ids[i])
        input_panel_id = ue_input_panel.get(int(ue_id), clone_panel_id)
        # A UE that was not trained is exported as its input, like a UE of an
        # inactive target.
        ue_trained = ue_calibrated and int(ue_id) not in indoor_ue_ids
        ue_panel_id = (
            shared_ue_panel.setdefault(input_panel_id, clone_panel_id)
            if ue_trained
            else input_panel_id
        )
        ue_base_roll_deg, _ue_base_tilt_deg, _ue_base_az_deg = ue_base.get(
            int(ue_id), (0.0, 0.0, 0.0)
        )
        if ue_trained:
            if ue_tensor is None:
                return None
            trained_ue_ids.add(int(ue_id))
            # Rows are absolute-time aligned; restrict stats to the active
            # calibration timesteps so init-valued rows outside the window
            # never enter the exported means.
            ue_angle_series = select_active_timesteps(
                ue_tensor[i, :, :], result.radio.time_axis
            )
            # The learned UE tilt is a per-sample correction on the trajectory
            # base, which carries the input mechanical tilt. The prim keeps
            # that input and the GPX carries the whole correction on the
            # trained samples (adapters.gpx), so the simulator's prim tilt
            # plus GPX tilt is the forward's tilt there and exactly the input
            # on every sample outside the trained window. Roll stays an
            # offset on the base.
            tilt_deg = _input_mech_tilt_deg(ue_input_mech_tilt_deg, int(ue_id))
            roll_deg = ue_base_roll_deg + math.degrees(ue_angle_series[0, 0].item())
            # The GPX carries the heading, so the exported azimuth is 0.
            az_deg = 0.0
            ue_rows.append(
                (
                    int(ue_id),
                    ue_panel_id,
                    roll_deg,
                    tilt_deg,
                    az_deg,
                )
            )
        else:
            ue_rows.append(
                (
                    int(ue_id),
                    ue_panel_id,
                    ue_base_roll_deg,
                    _input_mech_tilt_deg(ue_input_mech_tilt_deg, int(ue_id)),
                    0.0,  # The GPX carries the heading, so the azimuth is 0.
                )
            )
    if trained_ue_ids:
        _refuse_ue_panel_roll_spread(
            [row for row in ue_rows if row[0] in trained_ue_ids]
        )

    return {"ru": ru_rows, "ue": ue_rows}


def build_calibrated_sim_prim_container(
    result: "CalibrationResultProtocol",
    calib_params: "CalibrationParams | None",
    ru_infos: "Iterable[TXInfo]",
    ue_infos: "Iterable[RXInfo]",
    input_panels: "Iterable[AntennaPanel]",
    meters_per_unit: float,
    ue_input_mech_tilt_deg: "Mapping[int, float] | None" = None,
) -> "FetcherPrimContainer | None":
    """
    Build calibrated RU/UE mechanical angles and per-entity panel roll.

    ``meters_per_unit`` is the scene's scale factor, read from the start-sim
    geometry by the caller; it is an input to the run, not a trained output.
    ``ue_input_mech_tilt_deg`` is each UE's input ``aerial_ue_mech_tilt`` by
    id, required for every UE the run does not calibrate.

    Returns:
        FetcherPrimContainer with ru_prims, ue_prims, and panel_prims
        populated, or None if batchified angle tensors are unavailable.
    """
    rows = get_calibrated_angle_export_rows(
        result, calib_params, ru_infos, ue_infos, ue_input_mech_tilt_deg
    )
    if rows is None:
        return None

    ru_prims: "dict[int, RUPrim]" = {}
    ru_panel_prims: "dict[int, PanelPrim]" = {}
    ru_panel_owner: "dict[int, int]" = {}
    ru_trained = _ru_values_trained(result, calib_params)
    for entity_id, panel_id, roll_deg, tilt_deg, az_deg in rows["ru"]:
        if not ru_trained:
            # Passthrough: the row carries the input panel's scene index and
            # the RU keeps that panel, which the submitted scene already
            # carries.
            panel_id = _scene_panel_id(input_panels, panel_id)
        # The mechanical tilt is a signed rotation about the panel's
        # horizontal axis and the prim schema takes [0, 360]: wrapping keeps
        # the orientation (350 is a 10 degree uptilt), a fold onto [0, 180]
        # would turn it into a downtilt.
        output_tilt_deg = _wrap_degrees_0_360(tilt_deg)
        output_az_deg = _wrap_degrees_0_360(az_deg)
        ru_info = _input_info(ru_infos, "tx_id", "TXInfo for RU", entity_id)
        center = ru_info.tx_center
        ru_power_dbm = _watts_to_dbm(float(ru_info.radiated_power_w))
        ru_carrier_mhz = _mhz_from_frequency(float(ru_info.carrier_freq))
        aerial_gnb_height = float(ru_info.height)
        z_offset = (aerial_gnb_height / 2.0) / meters_per_unit
        ru_position = Float3(
            x=round(float(center.x), 4),
            y=round(float(center.y), 4),
            z=round(float(center.z) - z_offset, 4),
        )
        ru_prims[entity_id] = RUPrim(
            id=entity_id,
            positions_cartesian=[ru_position],
            height_m=aerial_gnb_height,
            aerial_gnb_height=aerial_gnb_height,
            height=aerial_gnb_height,
            aerial_gnb_panel_type=panel_id,
            aerial_gnb_radiated_power=ru_power_dbm,
            aerial_gnb_carrier_freq=ru_carrier_mhz,
            aerial_gnb_mech_azimuth=output_az_deg,
            aerial_gnb_mech_tilt=output_tilt_deg,
        )
        if not ru_trained:
            continue

        # The RU base roll is the first port's roll (the panel's
        # antenna_roll_angle_first_polz, which the forward and the simulator
        # both read). The learned roll moves both ports, so the second port
        # keeps its own distance from the first.
        first_pol_roll_deg = roll_deg
        second_pol_roll_deg = roll_deg + _port1_roll_offset_deg(ru_info)
        new_ru_panel = _panel_prim_from_input(
            input_panels,
            result,
            panel_id,
            first_pol_roll_deg,
            second_pol_roll_deg,
        )
        _register_entity_panel(
            ru_panel_prims, ru_panel_owner, panel_id, entity_id, new_ru_panel
        )

    ue_prims: "dict[int, UEPrim]" = {}
    ue_panel_prims: "dict[int, PanelPrim]" = {}
    ue_panel_owner: "dict[int, int]" = {}
    # GPX files are exported only for an active UEs target. An empty src
    # tells the SimConfig merge to keep the submitted trajectory source.
    ues_active = _is_target_active(calib_params, "UEs")
    ue_num_polz_by_id = {
        int(ue_id): int(result.radio.ue_num_polz[i])
        for i, ue_id in enumerate(result.radio.ue_ids)
        if i < len(result.radio.ue_num_polz)
    }
    indoor_ue_ids = {int(ue_id) for ue_id in result.radio.indoor_ue_ids}
    for row in rows["ue"]:
        entity_id, panel_id, roll_deg, tilt_deg, az_deg = row
        # Passthrough: an inactive UEs target, or a UE that was not trained.
        # Its row carries the input panel's scene index and its input angles.
        ue_passthrough = not ues_active or entity_id in indoor_ue_ids
        if ue_passthrough:
            panel_id = _scene_panel_id(input_panels, panel_id)
        # The prim tilt is the input tilt (the GPX carries the learned
        # correction): wrap it into the schema's [0, 360) like the azimuth. A
        # fold onto [0, 180] would turn a 350 degree uptilt into a downtilt.
        output_tilt_deg = _wrap_degrees_0_360(tilt_deg)
        output_az_deg = _wrap_degrees_0_360(az_deg)
        _input_info(ue_infos, "rx_id", "RXInfo for UE", entity_id)
        ue_prims[entity_id] = UEPrim(
            id=entity_id,
            aerial_ue_panel_type=panel_id,
            gpx_config=GPXConfig(
                src=_calibrated_ue_gpx_relative_path(entity_id) if ues_active else "",
                use_pathfinding=False,
            ),
            aerial_ue_initial_mech_azimuth=output_az_deg,
            aerial_ue_mech_tilt=output_tilt_deg,
        )
        if ue_passthrough:
            # The passthrough UE keeps its input panel, which the submitted
            # scene already carries: nothing to mint.
            continue

        ue_dual_polarized = bool(ue_num_polz_by_id.get(entity_id, 1) > 1)
        second_pol_roll_deg = roll_deg + 90.0 if ue_dual_polarized else roll_deg
        new_ue_panel = _panel_prim_from_input(
            input_panels,
            result,
            panel_id,
            roll_deg,
            second_pol_roll_deg,
        )
        _register_entity_panel(
            ue_panel_prims, ue_panel_owner, panel_id, entity_id, new_ue_panel
        )

    panel_prims = dict(ru_panel_prims)
    for pid, ue_panel in ue_panel_prims.items():
        if pid in panel_prims:
            _raise_on_panel_roll_mismatch(
                pid,
                ru_panel_owner[pid],
                panel_prims[pid],
                ue_panel_owner[pid],
                ue_panel,
            )
            logging.warning(
                "build_calibrated_sim_prim_container: panel_id "
                f"{pid} appears in both RU and UE panels; keeping RU entry"
            )
        else:
            panel_prims[pid] = ue_panel

    return FetcherPrimContainer(
        ru_prims=ru_prims,
        ue_prims=ue_prims,
        panel_prims=panel_prims,
    )


def log_calibrated_prim_container_debug(
    spc: "FetcherPrimContainer | None",
) -> None:
    """Log calibrated prim dictionaries for output debugging.

    The container is built here, so its recap log lives next to the build.
    """
    if spc is None:
        logging.debug("[CALIBRATED PRIMS] container=None")
        return

    for name in ("ru_prims", "ue_prims", "panel_prims"):
        prims = getattr(spc, name)
        logging.debug(
            "[CALIBRATED PRIMS] %s=%s keys=%s values=%r",
            name,
            len(prims),
            sorted(prims.keys()),
            prims,
        )


__all__ = [
    "build_calibrated_sim_prim_container",
    "get_calibrated_angle_export_rows",
    "log_calibrated_prim_container_debug",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assemble the calibrated output records a run produced — at the seam.

Everything below reads the core's C++ ``CalibrationResult`` views plus the
run's ``CalibrationParams`` the seam already owns. Packing, categories and
the export contract are seam-owned; ``aodt.calibration.export.output_writer``
renders these records into the staging tree.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Sequence,
    Dict,
    List,
    Optional,
    Tuple,
)

import torch

from aodt.calibration import Codebook  # type: ignore[attr-defined]
from aodt.calibration.export.codebook_export import assemble_calibrated_codebooks

if TYPE_CHECKING:
    from aodt.calibration.cal_records import CalibrationParams
    from aodt.calibration.export.calibrated_export import CalibrationResultProtocol


@dataclass
class UETrajectoryAngles:
    """Calibration's per-UE, per-timestep angle contribution to GPX export.

    Everything else in the GPX echoes the seam-owned input mobility trajectory.
    ``learned_*`` lists are absolute-time aligned (list index == raw time id),
    their azimuth already heading-relative; ``offset_*`` azimuth is absolute,
    subtracted seam-side. ``estimated_indices`` of ``None`` estimates all.
    """

    ue_id: int
    learned_tilt_rad: Optional[List[float]] = None
    learned_azimuth_rad: Optional[List[float]] = None
    offset_tilt_rad: Dict[int, float] = field(default_factory=dict)
    offset_azimuth_rad: Dict[int, float] = field(default_factory=dict)
    estimated_indices: Optional[set[int]] = None


@dataclass(frozen=True)
class MaterialsOutput:
    """Calibrated EM materials and the polygons that carry them.

    ``definitions`` maps a calibrated material name to its parameter values
    (``a``/``b``/``c``/``d``, roughness, cross-polarization,
    scattering, thickness). Presentation metadata the output schema carries
    per attribute — display names and docs — belongs to the writer, not here.
    """

    definitions: Dict[str, Dict[str, float]] = field(default_factory=dict)
    ids: Dict[str, int] = field(default_factory=dict)
    associations: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class VegetationOutput:
    """Calibrated vegetation materials and the tree hashes that carry them.

    ``associations`` maps ``str(tree_id)`` to the ``definitions`` key for that
    tree, mirroring the lookup the scene consumer performs.
    """

    definitions: Dict[str, Dict[str, float]] = field(default_factory=dict)
    associations: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CalibrationOutputs:
    """Every calibrated category a run produced, as pure records.

    Assembled from the core's result. Associations stay with their material
    records. File structuring belongs to output_writer.
    """

    materials: Optional[MaterialsOutput] = None
    vegetation: Optional[VegetationOutput] = None
    ue_trajectories: Dict[int, UETrajectoryAngles] = field(default_factory=dict)
    codebooks: Dict[int, Codebook] = field(default_factory=dict)
    #: True when the run's mode asked for the UE-trajectory category at all;
    #: distinguishes "UEs inactive — write no GPX" from "UEs active but no
    #: learned records — the writer still renders the input trajectories".
    ue_trajectories_active: bool = False


def collect_calibration_outputs(
    result: "CalibrationResultProtocol",
    calib_params: "CalibrationParams | None",
    hashes_per_prim: "torch.Tensor | None" = None,
    beam_ids: Optional[Sequence[int]] = None,
) -> CalibrationOutputs:
    """Assemble every calibrated category the run produced, as records.

    Per-category gating: execution-mode group bits for materials/vegetation,
    the requested ``calibration_target.UEs`` for trajectories, ``ru_beams``
    inside codebook assembly.
    Reads only the result's views — names no file. Emits
    requested-but-missing warnings; returns ``CalibrationOutputs`` with empty
    categories staying empty.
    """
    active_groups = set(result.active_groups)
    materials_optimized = bool(
        active_groups & {"material_lambertian", "material_directional"}
    )
    vegetation_optimized = "vegetation" in active_groups

    materials = (
        assemble_materials_output(result, hashes_per_prim)
        if materials_optimized
        else None
    )
    vegetation = assemble_vegetation_output(result) if vegetation_optimized else None
    # UE trajectories: same request gate the GPX export had — an absent
    # calibration_target keeps the category active, matching the old
    # writer-dispatch behaviour.
    calibration_target = (
        calib_params.native.targets if calib_params is not None else None
    )
    ues_active = calibration_target is None or bool(
        getattr(calibration_target, "UEs", True)
    )
    ue_trajectories: Dict[int, UETrajectoryAngles] = {}
    if ues_active:
        ue_trajectories = _collect_ue_trajectory_angles(result)
    else:
        logging.debug(
            "collect_calibration_outputs: UEs inactive; no trajectory records"
        )

    # Codebook assembly is the seam's (aodt.calibration.export.codebook_export):
    # it reads the result's beam-state views directly. Kept outside the
    # guard: a result missing that state is a wiring bug and must fail
    # fast, exactly as before.
    codebooks: Dict[int, Codebook] = assemble_calibrated_codebooks(
        result, beam_ids=beam_ids
    )

    outputs = CalibrationOutputs(
        materials=materials,
        vegetation=vegetation,
        ue_trajectories=ue_trajectories,
        codebooks=codebooks,
        ue_trajectories_active=ues_active,
    )
    warn_missing_requested_outputs(result, calib_params, outputs)
    return outputs


def _calibrated_material_key(
    list_idx: int,
) -> str:
    """Compute a unique material key for a calibrated polygon.

    Returns ``calibrated_material_{list_idx}`` (1-based), the name
    ``materials_calibrated.json`` uses. The same key is the association value
    in ``association.json`` so both files agree on the string the aodt reader
    looks up.
    """
    return f"calibrated_material_{list_idx + 1}"


#: Material parameters the calibrated schema renames to a schema symbol;
#: every other parameter keeps its own name as the attribute key.
_ITU_KEY_MAP = {
    "eps": "a",
    "sigma": "c",
}


def assemble_materials_output(
    result: "CalibrationResultProtocol",
    hashes_per_prim: "torch.Tensor | None",
) -> Optional[MaterialsOutput]:
    """Assemble calibrated building/terrain materials as a record.

    Every polygon contributes one calibrated material carrying its values
    (``a``/``b``/``c``/``d``, roughness, cross-polarization,
    scattering, thickness), its calibrated tag, plus the polygon-hash
    associations that point at those materials. ``b`` and ``d`` are fixed by
    the training config and travel next to ``eps``/``sigma``. Raises when the
    parameter layout cannot be read: a broken assembly fails the run rather
    than silently omitting the materials category.
    """
    b_output = 0.0
    d_output = 0.0

    definitions: Dict[str, Dict[str, float]] = {}
    ids: Dict[str, int] = {}

    current_vals = result.materials.rows
    if current_vals is None:
        raise ValueError("material rows are unavailable on the result")
    param_indices = dict(result.materials.param_indices)
    lambda_r_idx = param_indices.get("lambda_r")
    if not isinstance(lambda_r_idx, int):
        raise TypeError("lambda_r parameter index must be an integer")

    # One calibrated material per polygon, in the result's row order.
    n_def_materials = int(result.materials.n_def_materials)
    for arrival_idx, _polygon_hash in enumerate(result.materials.polygon_hashes):
        poly_idx = n_def_materials + arrival_idx
        material_name = _calibrated_material_key(poly_idx)

        row = current_vals[poly_idx]
        material_values: Dict[str, float] = {}

        for param_name, p_idx in param_indices.items():
            if p_idx > lambda_r_idx:
                continue

            val = row[p_idx]
            out_key = _ITU_KEY_MAP.get(param_name, param_name)
            material_values[out_key] = float(
                val.item() if torch.is_tensor(val) else val
            )

            if param_name == "eps":
                material_values["b"] = b_output
            elif param_name == "sigma":
                material_values["d"] = d_output

        definitions[material_name] = material_values
        ids[material_name] = int(poly_idx)

    return MaterialsOutput(
        definitions=definitions,
        ids=ids,
        associations=_assemble_material_associations(result, hashes_per_prim),
    )


def assemble_vegetation_output(
    result: "CalibrationResultProtocol",
) -> Optional[VegetationOutput]:
    """
    Assemble calibrated vegetation materials as a record.

    Every vegetation hash contributes one calibrated material named
    ``veg_hash_<tree_hash>``, carrying its coefficients, its
    scattering terms and a calibrated tag that continues the
    asset's own vegetation id range, plus the tree-hash associations that
    point at those materials.

    Parameters
    ----------
    result : CalibrationResult
        The core's calibrated-state views.

    Returns
    -------
    Optional[VegetationOutput]
        Calibrated vegetation materials, or *None* when the run carries no
        vegetation or its parameter layout cannot be read.
    """
    if int(result.vegetation.n_asset_materials) == 0:
        logging.warning(
            "No vegetation materials found in model, skipping vegetation materials export"
        )
        return None

    try:
        definitions: Dict[str, Dict[str, float]] = {}

        current_veg_values = result.vegetation.rows
        if not result.vegetation.has_params or current_veg_values is None:
            logging.error(
                "vegetation parameter dictionary is unavailable",
            )
            return None
        veg_param_indices = dict(result.vegetation.param_indices)

        veg_base = int(result.vegetation.minted_tag_base)
        if veg_base < 0:
            raise ValueError("veg_minted_tag_base is unavailable on the result")

        for list_idx, veg_hash in enumerate(result.vegetation.hashes):
            material_name = f"veg_hash_{_unsigned_hash_key(int(veg_hash))}"
            new_tag = veg_base + list_idx

            # Keep coefficient symbols aligned with
            # exported material names.
            # pylint: disable=invalid-name
            vp = veg_param_indices
            itu_A_idx = vp["itu_A"]  # noqa: N806
            itu_B_idx = vp["itu_B"]  # noqa: N806
            itu_C_idx = vp["itu_C"]  # noqa: N806
            itu_E_idx = vp["itu_E"]  # noqa: N806
            itu_G_idx = vp["itu_G"]  # noqa: N806
            # pylint: enable=invalid-name
            scatt_idx = vp["scattering_power_factor"]
            k_xpol_idx = vp["k_xpol_veg"]

            cv = current_veg_values
            definitions[material_name] = {
                "A": float(cv[list_idx, itu_A_idx].item()),
                "B": float(cv[list_idx, itu_B_idx].item()),
                "C": float(cv[list_idx, itu_C_idx].item()),
                "E": float(cv[list_idx, itu_E_idx].item()),
                "G": float(cv[list_idx, itu_G_idx].item()),
                "scattering_power_factor": float(cv[list_idx, scatt_idx].item()),
                "k_xpol": float(cv[list_idx, k_xpol_idx].item()),
                # The tag is an integer identity; ``definitions`` is
                # float-valued, so the writer restores the int on render.
                "id": float(new_tag),
            }

        return VegetationOutput(
            definitions=definitions,
            associations=_assemble_vegetation_associations(result),
        )

    except Exception as e:
        logging.error(
            f"Error assembling calibrated vegetation materials: {e}",
        )
        raise


def _collect_ue_trajectory_angles(
    result: "CalibrationResultProtocol",
) -> Dict[int, UETrajectoryAngles]:
    """Assemble calibration's per-UE angle records for GPX export.

    Pulls the learned angle tensor rows (absolute-time aligned), the
    ``rot_angle_per_time`` offsets and the estimated time indices for
    every UE entity. These records are the whole of calibration's
    contribution to the exported GPX; the seam writer recombines them with
    the mobility trajectory it owns.

    Returns one record per UE entity, keyed by UE id.
    """
    _ta = result.radio.time_axis
    time_axis_values = [int(t) for t in _ta.tolist()] if _ta is not None else None
    estimated_indices = set(time_axis_values) if time_axis_values is not None else None

    records: Dict[int, UETrajectoryAngles] = {}
    ue_angles = result.radio.ue_angles
    all_offsets = result.radio.ue_rot_offsets
    indoor_ue_ids = {int(ue_id) for ue_id in result.radio.indoor_ue_ids}
    for list_idx, ue_id in enumerate(result.radio.ue_ids):
        ue_id = int(ue_id)
        if ue_id in indoor_ue_ids:
            # Not trained: no record, and the GPX echoes the input trajectory.
            continue
        offsets = all_offsets.get(ue_id, {})

        learned_ue_angles = None
        try:
            if ue_angles is None:
                raise TypeError("UE angle tensor unavailable on the result")
            learned_ue_angles = ue_angles[list_idx, :, :]
        except (
            AttributeError,
            TypeError,
            IndexError,
            RuntimeError,
        ) as exc:
            logging.warning(
                f"UE {ue_id}: learned angle tensor unavailable"
                f" for GPX residual export ({exc})",
            )

        learned_tilt_rad: Optional[List[float]] = None
        learned_azimuth_rad: Optional[List[float]] = None
        if learned_ue_angles is not None:
            # Rows are absolute-time aligned: the GPX writer indexes them by
            # raw time id and reads only the estimated ones.
            learned_tilt_rad = [float(v) for v in learned_ue_angles[:, 1].tolist()]
            learned_azimuth_rad = [float(v) for v in learned_ue_angles[:, 2].tolist()]

        records[ue_id] = UETrajectoryAngles(
            ue_id=int(ue_id),
            learned_tilt_rad=learned_tilt_rad,
            learned_azimuth_rad=learned_azimuth_rad,
            offset_tilt_rad={int(t): float(vec[1]) for t, vec in offsets.items()},
            offset_azimuth_rad={int(t): float(vec[2]) for t, vec in offsets.items()},
            estimated_indices=estimated_indices,
        )
    return records


#: ``primvars:GlobalSurfaceHash`` is ``uint64[]`` in the stage and the solver
#: reads it as unsigned Python ints. The scene hashes reach this module as
#: int64 (torch has no uint64), so any hash at or above 2**63 arrives
#: negative and has to be rendered back to its unsigned value or the solver
#: never finds the key.
_UINT64_MASK = 0xFFFFFFFFFFFFFFFF


def _unsigned_hash_key(value: int) -> str:
    """Render a raw surface hash as the unsigned decimal the solver looks up."""
    return str(int(value) & _UINT64_MASK)


def _touched_prims(
    result: "CalibrationResultProtocol",
    hashes_per_prim: "torch.Tensor | None",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Raw hashes and material rows of the prims that carry a calibrated material.

    Prims with raw hash ``0`` are left out. Returns ``None`` when the result
    carries no prim tags or no hashes were given.
    """
    tag = result.materials.prim_material_tag
    if tag is None or hashes_per_prim is None or tag.numel() == 0:
        return None

    # prim_material_tag is GPU-resident (it stays on the training device);
    # hashes_per_prim is a plain CPU array from the Python caller.
    # Move both to CPU before indexing so the mask lines up with either.
    tag = tag.cpu()
    hashes = hashes_per_prim.cpu()[: tag.numel()]
    mask = (tag >= int(result.materials.n_def_materials)) & (hashes != 0)
    return hashes[mask], tag[mask]


def _log_association_marker(
    lines: int, calibrated_prims: int, distinct_hashes: int, floor_rows: int
) -> None:
    """Log the line counts of ``association.json``."""
    logging.info(
        "[MATERIALS ASSOCIATION] lines=%d calibrated_prim_ids=%d "
        "distinct_hashes=%d duplicate_hash_prims=%d floor_rows=%d",
        lines,
        calibrated_prims,
        distinct_hashes,
        calibrated_prims - distinct_hashes,
        floor_rows,
    )


def _assemble_material_associations(
    result: "CalibrationResultProtocol",
    hashes_per_prim: "torch.Tensor | None",
) -> Dict[str, str]:
    """Map raw per-prim surface hashes to the calibrated material.

    The aodt consumer (``_read_material_assignments``) looks up each
    **value** in the materials dict loaded from ``materials_calibrated.json``.
    The solver resolves surfaces by the raw, unmasked
    ``primvars:GlobalSurfaceHash``, so keys here are per-prim raw hashes
    (``hashes_per_prim``), one entry per prim that carries a calibrated
    material. Raw hash ``0`` is never a real prim identity and is skipped.
    Every calibrated material keeps at least one entry: a material no raw hash
    points at gets the single ``"0"`` placeholder key, which at most one
    material may hold.

    Logs the ``[MATERIALS ASSOCIATION]`` line counts of ``association.json``.
    """
    adaptive_rows = getattr(result.materials, "adaptive_hash_rows", {})
    touched = _touched_prims(result, hashes_per_prim)
    if adaptive_rows:
        association = {
            _unsigned_hash_key(int(key)): _calibrated_material_key(row)
            for key, row in adaptive_rows.items()
        }
        if touched is not None:
            prim_hashes = touched[0].tolist()
            _log_association_marker(
                len(association),
                len(prim_hashes),
                len(set(prim_hashes)),
                int("0" in association),
            )
        return association

    if touched is None:
        logging.info("No polygons found — skipping materials association generation")
        return {}

    touched_hashes, touched_rows = touched
    n_def_materials = int(result.materials.n_def_materials)

    association_data: Dict[str, str] = {
        _unsigned_hash_key(h): _calibrated_material_key(int(r))
        for h, r in zip(touched_hashes.tolist(), touched_rows.tolist())
    }

    covered_rows = set(touched_rows.tolist())
    floor_rows = 0
    for arrival_idx in range(len(result.materials.polygon_hashes)):
        row = n_def_materials + arrival_idx
        if row in covered_rows:
            continue
        if "0" in association_data:
            raise ValueError(
                "materials association: raw hash zero cannot encode "
                "multiple trained rows"
            )
        association_data["0"] = _calibrated_material_key(row)
        floor_rows += 1

    # One line per distinct calibrated hash, plus the placeholder. Two prims
    # sharing a hash collapse to one line.
    calibrated_prims = touched_hashes.numel()
    distinct_hashes = len(set(touched_hashes.tolist()))
    if len(association_data) != distinct_hashes + floor_rows:
        raise ValueError(
            "materials association: line count "
            f"{len(association_data)} != distinct calibrated hashes "
            f"{distinct_hashes} + floor rows {floor_rows}"
        )
    _log_association_marker(
        len(association_data), calibrated_prims, distinct_hashes, floor_rows
    )

    return association_data


def _assemble_vegetation_associations(
    result: "CalibrationResultProtocol",
) -> Dict[str, str]:
    """Map vegetation hashes to the calibrated material that carries them.

    The aodt consumer (``_read_material_assignments``) looks up each
    **value** in the vegetation materials dict loaded from
    ``veg_materials_calibrated.json``. Therefore:

    - Keys are ``str(tree_id)``, the decimal ``primvars:TreeHash``.
    - Values are ``veg_hash_<tree_id>`` strings.

    Returns an empty dict when the run holds no vegetation.
    """
    if len(result.vegetation.hashes) == 0:
        logging.info(
            "No vegetation objects found — skipping vegetation association generation"
        )
        return {}

    association_data: Dict[str, str] = {}
    for veg_id in result.vegetation.hashes:
        hash_key = _unsigned_hash_key(int(veg_id))
        association_data[hash_key] = f"veg_hash_{hash_key}"

    return association_data


def warn_missing_requested_outputs(
    result: "CalibrationResultProtocol",
    calib_params: "CalibrationParams | None",
    outputs: CalibrationOutputs,
) -> None:
    """Warn when YAML-requested calibrated outputs were skipped at runtime.

    The comparison is between what the run REQUESTED (``cal.targets``) and
    what the assembly PRODUCED, both available here.
    """
    calibration_target = (
        calib_params.native.targets if calib_params is not None else None
    )
    if calibration_target is None:
        return

    active_groups = set(result.active_groups)

    expected_outputs = [
        (
            "Materials",
            "material_lambertian",
            bool(getattr(calibration_target, "Materials", False)),
            outputs.materials is not None,
        ),
        (
            "VegMaterials",
            "vegetation",
            bool(getattr(calibration_target, "VegMaterials", False)),
            outputs.vegetation is not None,
        ),
        (
            "UEs",
            "ue_angles",
            bool(getattr(calibration_target, "UEs", False)),
            outputs.ue_trajectories_active,
        ),
        (
            "RUsBeams",
            "ru_beams",
            bool(getattr(calibration_target, "RUsBeams", False)),
            bool(outputs.codebooks),
        ),
    ]

    for target_name, group_name, requested, generated in expected_outputs:
        if not requested or generated:
            continue
        if target_name == "Materials" and not result.materials.has_active:
            logging.warning(
                "Requested calibrated output for Materials, but no record was "
                "produced because there were no interactions from active polygons. "
                "Active calibration groups: %s",
                sorted(active_groups),
            )
            continue
        if target_name == "VegMaterials" and not result.vegetation.has_active:
            logging.warning(
                "Requested calibrated output for VegMaterials, but no record was "
                "produced because there were no interactions from active vegetation. "
                "Active calibration groups: %s",
                sorted(active_groups),
            )
            continue

        runtime_state = (
            "runtime group is active"
            if group_name in active_groups
            else "runtime group was disabled or inactive"
        )

        logging.warning(
            "Requested calibrated output for %s, but no matching record was "
            "produced (%s). Active groups at output: %s",
            target_name,
            runtime_state,
            sorted(active_groups),
        )

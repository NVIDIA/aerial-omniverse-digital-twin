# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Post-calibration SimConfig merge."""

import copy
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import (
    Dict,
    List,
    Set,
)

from aodt.fetcher.antenna_prim import PanelPrim
from aodt.fetcher.node_prim import (
    RUPrim,
    UEPrim,
)
from aodt.fetcher.prim_base import PrimBase
from aodt.fetcher.sim_config_parser import (
    AddPanel,
    SimConfigContainer,
    UpdateAttrGroup,
)
from aodt.utils.return_wrapper import Failure, Result, Success
from aodt.calibration.adapters.prims import FetcherPrimContainer
from aodt.calibration.export.output_paths import (
    derive_calibrated_file_path,
    CalibratedOutputTarget,
)
from aodt.fetcher.s3_handler import (
    normalize_s3_dir_prefix,
)
from aodt.calibration.adapters.helper_panel import (
    build_panel_inverse_maps,
    restore_panel_prim_antenna_names,
    build_panel_merge_hints,
)
from aodt.connector.omni_messages import StartSimResult


_CalPrim = RUPrim | UEPrim | PanelPrim


@dataclass(frozen=True)
class PrimUpdateSchema:
    """AllowList of YAML-emittable fields for one prim section."""

    section_name: str
    prim_cls: type[PrimBase]
    allowed_fields: frozenset[str]


_RU_ALLOWED = frozenset(
    {
        "aerial_gnb_panel_type",
        "aerial_gnb_mech_azimuth",
        "aerial_gnb_mech_tilt",
    }
)

_UE_ALLOWED = frozenset(
    {
        "aerial_ue_panel_type",
        "aerial_ue_initial_mech_azimuth",
        "aerial_ue_mech_tilt",
    }
)

_PANEL_ALLOWED = frozenset(
    {
        "antenna_names",
        "dual_polarized",
        "reference_freq_mhz",
        "num_frequencies",
        "frequencies",
        "antenna_spacing_horz_mm",
        "antenna_spacing_vert_mm",
        "num_loc_antenna_horz",
        "num_loc_antenna_vert",
        "antenna_roll_angle_first_polz_degree",
        "antenna_roll_angle_second_polz_degree",
    }
)

RU_UPDATE_SCHEMA = PrimUpdateSchema(
    section_name="RUs",
    prim_cls=RUPrim,
    allowed_fields=_RU_ALLOWED,
)
UE_UPDATE_SCHEMA = PrimUpdateSchema(
    section_name="UEs",
    prim_cls=UEPrim,
    allowed_fields=_UE_ALLOWED,
)
PANEL_UPDATE_SCHEMA = PrimUpdateSchema(
    section_name="Panels",
    prim_cls=PanelPrim,
    allowed_fields=_PANEL_ALLOWED,
)


def _build_update_group_from_prim(
    prim: _CalPrim,
    schema: PrimUpdateSchema,
) -> UpdateAttrGroup:
    """Dump allowListed fields from a calibration prim into one update group."""
    fields = set(schema.allowed_fields)
    attrs = prim.model_dump(include=fields, by_alias=False)
    return UpdateAttrGroup(ids=[prim.id], attributes=attrs)


def _append_calibration_update_groups(
    target_updates: List[UpdateAttrGroup],
    prims: Mapping[int, _CalPrim],
    schema: PrimUpdateSchema,
) -> None:
    """Give each calibrated prim one single-id update group at the end.

    The group holds the attributes the prim gets from the explicit groups that
    list it, applied in list order, with the calibrated values on top. The prim
    leaves those groups, so every attribute has one value for the prim and the
    prim appears in no other explicit group. Groups apply in list order, so the
    calibrated group sits last. A key that a later wildcard group sets stays
    with that wildcard group, so its value keeps winning as it did in the
    submitted run. Wildcard groups are left unchanged.
    """
    for prim_id in sorted(prims):
        calibrated = _build_update_group_from_prim(prims[prim_id], schema).attributes
        own: Dict[str, object] = {}
        for group in target_updates:
            if not _group_applies_to(group, prim_id):
                continue
            for key, value in group.attributes.items():
                if _is_wildcard(group):
                    own.pop(key, None)
                else:
                    own[key] = value
        remaining: List[UpdateAttrGroup] = []
        for group in target_updates:
            others = [gid for gid in group.ids if str(gid) != str(prim_id)]
            if _is_wildcard(group) or len(others) == len(group.ids):
                remaining.append(group)
            elif others:
                remaining.append(
                    UpdateAttrGroup(ids=others, attributes=dict(group.attributes))
                )
        remaining.append(
            UpdateAttrGroup(ids=[prim_id], attributes={**own, **calibrated})
        )
        target_updates[:] = remaining


def _is_wildcard(group: UpdateAttrGroup) -> bool:
    """Return True when an update group sets attributes on every prim."""
    return bool(group.ids) and group.ids[0] == "*"


def _group_applies_to(group: UpdateAttrGroup, prim_id: int) -> bool:
    """Return True when an update group sets attributes on the prim with this id."""
    if not group.ids:
        return False
    if group.ids[0] == "*":
        return True
    return any(str(group_id) == str(prim_id) for group_id in group.ids)


def _validate_cal_prim_ues(
    ue_ids_sim_cfg: Set[int], cal_ues: Dict[int, UEPrim]
) -> bool:
    """Validate the calibrated UE records."""
    for p_id, ue in cal_ues.items():
        if ue.positions_cartesian or ue.waypoints_cartesian:
            logging.error(f"Calibrated UE {ue.id} must use its trajectory file only.")
            return False
        if p_id != ue.id:
            logging.error(
                f"Calibrated UE dict key {p_id} does not match prim.id={ue.id}."
            )
            return False
        if ue.id not in ue_ids_sim_cfg:
            logging.error(
                f"UE {ue.id} from calibration is not present in submitted sim.UEs.add; "
                "calibration can only update existing UEs"
            )
            return False

    return True


def _validate_cal_prim_rus(
    ru_ids_sim_cfg: Set[int], cal_rus: Dict[int, RUPrim]
) -> bool:
    """Validate the calibrated RU records."""
    for p_id, ru in cal_rus.items():
        if p_id != ru.id:
            logging.error(
                f"Calibrated RU dict key {p_id} does not match prim.id={ru.id}."
            )
            return False
        if ru.id not in ru_ids_sim_cfg:
            logging.error(
                f"RU {ru.id} from calibration is not present in submitted sim.RUs.add; "
                "calibration can only update existing RUs"
            )
            return False
    return True


def _validate_cal_prim_panels(
    panel_ids_sim_cfg: Set[int], cal_panels: Dict[int, PanelPrim]
) -> bool:
    """Validate the calibrated Panel records."""
    for p_id, panel in cal_panels.items():
        if p_id != panel.id:
            logging.error(
                f"Calibrated Panel {panel.id} has id={p_id}, "
                f"but reported id={panel.id} in the dict."
            )
            return False
        if panel.id in panel_ids_sim_cfg:
            logging.error(
                f"Calibration updated Panel {panel.id} "
                "which is present in submitted sim.Panels.add; "
                "calibration can only create new Panels"
            )
            return False
    return True


def validate_calibration_prim_contract(
    sim_cfg: SimConfigContainer,
    cal_prims_for_merge: FetcherPrimContainer,
) -> bool:
    """Validate calibrated prims before building the calibrated SimConfig.

    - UEs: dict key == ``UEPrim.id``, and id must already exist in ``sim.UEs.add``
    - RUs: dict key == ``RUPrim.id``, and id must already exist in ``sim.RUs.add``
    - Panels: dict key == ``PanelPrim.id``, and id must NOT exist in ``sim.Panels.add``
    """
    submitted_ue_ids = {n.id for n in sim_cfg.sim.UEs.add}
    submitted_ru_ids = {n.id for n in sim_cfg.sim.RUs.add}
    submitted_panel_ids = {p.id for p in sim_cfg.sim.Panels.add}

    if not _validate_cal_prim_ues(submitted_ue_ids, cal_prims_for_merge.ue_prims):
        return False

    if not _validate_cal_prim_rus(submitted_ru_ids, cal_prims_for_merge.ru_prims):
        return False

    if not _validate_cal_prim_panels(
        submitted_panel_ids, cal_prims_for_merge.panel_prims
    ):
        return False

    return True


def _merge_calibrated_panels(
    ssr: StartSimResult,
    merged: SimConfigContainer,
    panels: dict[int, PanelPrim],
) -> Result[None]:
    """Merge the calibrated Panels into the submitted SimConfig.

    I1: only add new Panels; I2: no update for panel-file based Panels.
    """
    if not panels:
        return Success(None)
    match build_panel_inverse_maps(ssr, merged):
        case Success(value=panel_inverse_maps):
            pass
        case _:
            return Failure(-1)

    match restore_panel_prim_antenna_names(panels, panel_inverse_maps):
        case Success(None):
            pass
        case _:
            return Failure(-1)

    match build_panel_merge_hints(panels, panel_inverse_maps):
        case Success(value=panel_merge_hints):
            panel_file_by_panel_id = panel_merge_hints.panel_file_by_panel_id
        case _:
            return Failure(-1)

    calibrated_panel_ids = {p.id for p in panels.values()}
    for p in panels.values():
        panel_file = ""
        if p.id in panel_file_by_panel_id:
            panel_file = panel_file_by_panel_id[p.id]
            calibrated_panel_ids.remove(p.id)
        merged.sim.Panels.add.append(AddPanel(id=p.id, panel_file=panel_file))

    try:
        _append_calibration_update_groups(
            merged.sim.Panels.update,
            {p.id: p for p in panels.values() if p.id in calibrated_panel_ids},
            PANEL_UPDATE_SCHEMA,
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to merge calibrated panels: {e}")
        return Failure(-1)

    return Success(None)


def _merge_calibrated_rus(
    merged: SimConfigContainer,
    rus: dict[int, RUPrim],
) -> Result[None]:
    """Merge the calibrated RUs into the submitted SimConfig.

    I1: only update existing RUs.
    """
    if not rus:
        return Success(None)
    try:
        _append_calibration_update_groups(merged.sim.RUs.update, rus, RU_UPDATE_SCHEMA)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to merge calibrated RUs: {e}")
        return Failure(-1)
    return Success(None)


def _merge_calibrated_ues(
    merged: SimConfigContainer,
    ues: dict[int, UEPrim],
) -> Result[None]:
    """Merge the calibrated UEs into the submitted SimConfig.

    I1: only update existing UEs. A prim with an empty GPX source (UEs not
    trained, no trajectory exported) keeps the submitted ``gpx.src``.
    """
    if not ues:
        return Success(None)

    try:
        for ue_add in merged.sim.UEs.add:
            ue_id = ue_add.id
            if ue_id not in ues or not ue_add.gpx.src:
                continue
            calibrated_src = ues[ue_id].gpx_config.src
            if calibrated_src:
                ue_add.gpx.src = calibrated_src

        _append_calibration_update_groups(merged.sim.UEs.update, ues, UE_UPDATE_SCHEMA)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to merge calibrated UEs: {e}")
        return Failure(-1)
    return Success(None)


def _merge_calibrated_materials(
    merged: SimConfigContainer,
    dir_for_cal: str,
) -> Result[None]:
    """Merge the calibrated materials into the submitted SimConfig."""
    cal_cfg = merged.cal
    if not cal_cfg:
        logging.error("Unexpected missed calibration config in submitted SimConfig.")
        return Failure(-1)
    targets = cal_cfg.targets

    for target in [
        CalibratedOutputTarget.MATERIAL_DEF,
        CalibratedOutputTarget.MATERIAL_ASSIGN,
        CalibratedOutputTarget.VEGETATION_MATERIAL_DEF,
        CalibratedOutputTarget.VEGETATION_MATERIAL_ASSIGN,
    ]:
        match target:
            case CalibratedOutputTarget.MATERIAL_DEF:
                if not targets.Materials:
                    continue
                t_field = merged.sim.Materials.calibration.definition
            case CalibratedOutputTarget.MATERIAL_ASSIGN:
                if not targets.Materials:
                    continue
                t_field = merged.sim.Materials.calibration.assignment
            case CalibratedOutputTarget.VEGETATION_MATERIAL_DEF:
                if not targets.VegMaterials:
                    continue
                t_field = merged.sim.VegetationMaterials.calibration.definition
            case CalibratedOutputTarget.VEGETATION_MATERIAL_ASSIGN:
                if not targets.VegMaterials:
                    continue
                t_field = merged.sim.VegetationMaterials.calibration.assignment
            case _:
                logging.error(f"Unexpected invalid target: {target}")
                return Failure(-1)

        try:
            cfp = derive_calibrated_file_path(target, dir_for_cal)
            t_field.append(cfp)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Failed to derive calibrated file path for {target}: {e}")
            return Failure(-1)

        if len(t_field) > 1:
            # The files are read in list order and, for an assignment, the
            # later file wins for a hash present in several files, so the
            # calibrated file listed last takes precedence.
            logging.info(
                f"Calibration listed its {target.value} file after "
                f"{len(t_field) - 1} file(s) already in the submitted config; "
                "the files are read in list order and the calibrated file, "
                "listed last, wins where they overlap."
            )

    return Success(None)


def build_calibrated_sim_config(
    ssr: StartSimResult,
    sim_cfg_submitted: SimConfigContainer,
    cal_prims: FetcherPrimContainer,
) -> Result[SimConfigContainer]:
    """Build a calibrated SimConfig from the submitted SimConfig and calibration prims."""
    s_cfg = copy.deepcopy(sim_cfg_submitted)
    if not s_cfg.cal:
        logging.error("Unexpected missed calibration config in submitted SimConfig.")
        return Failure(-1)

    n_dir_key = normalize_s3_dir_prefix(s_cfg.cal.output.folder_key)
    dir_for_cal = n_dir_key

    match _merge_calibrated_panels(ssr, s_cfg, cal_prims.panel_prims):
        case Success():
            pass
        case _:
            return Failure(-1)

    match _merge_calibrated_materials(s_cfg, dir_for_cal):
        case Success():
            pass
        case _:
            return Failure(-1)

    match _merge_calibrated_ues(s_cfg, cal_prims.ue_prims):
        case Success():
            pass
        case _:
            return Failure(-1)

    match _merge_calibrated_rus(s_cfg, cal_prims.ru_prims):
        case Success():
            pass
        case _:
            return Failure(-1)

    return Success(s_cfg)

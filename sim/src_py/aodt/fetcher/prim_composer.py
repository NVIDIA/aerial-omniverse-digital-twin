# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The 2nd layer of the configuration parser.

This layer is responsible for parsing the SimConfigContainer to SimPrimContainer object.
"""

from dataclasses import dataclass
import logging
from typing import Dict, TypeVar
from aodt.fetcher.sim_config_parser import SimConfigContainer
from aodt.fetcher.scenario_prim import (
    ScenarioPrim,
    create_scenario_prim,
    validate_scenario,
)
from aodt.fetcher.node_prim import (
    RUPrim,
    UEPrim,
    deploy_nodes_from_sim_config,
    validate_node_prims,
)
from aodt.fetcher.prim_base import create_prim_from_asset_file
from aodt.fetcher.antenna_prim import (
    deploy_antennas_and_patterns,
    PanelPrim,
    AntennaPattern,
)
from aodt.fetcher.material_prim import (
    BldgMaterial,
    VegetationMaterial,
    create_material_prim_dict,
    BldgMaterialContainer,
    VegetationMaterialContainer,
)
from aodt.fetcher.world_prim import (
    WorldPrim,
    activate_interiors_for_indoor_users,
    build_world_prim,
    log_cartesian_extents,
    set_world_rf_properties,
)
from aodt.fetcher.scatterer_prim import ScattererPrim, build_scatterer_prim_template
from aodt.utils.return_wrapper import Result, Success, Failure


@dataclass
class SimPrimContainer:  # pylint: disable=too-many-instance-attributes
    """Container for the prims in the scene."""

    world_prim: WorldPrim
    scenario_prim: ScenarioPrim
    ru_prims: Dict[int, RUPrim]
    ue_prims: Dict[int, UEPrim]
    procedural_ue_prim: UEPrim  # template for procedural UEs
    panel_prims: Dict[int, PanelPrim]
    pattern_prims: Dict[str, AntennaPattern]
    material_container: BldgMaterialContainer
    vegetation_material_container: VegetationMaterialContainer
    scatterer_prim: ScattererPrim  # template for scatterers


K = TypeVar("K")
V = TypeVar("V")


def _sorted_dict_by_key(data: Dict[K, V]) -> Dict[K, V]:
    """Return a new dict sorted by key for deterministic iteration."""
    sorted_items = sorted(
        data.items(),
        key=lambda item: item[0],  # type: ignore[arg-type,return-value]
    )
    return dict(sorted_items)


def _cross_validate_ru_panels(
    ru_prims: Dict[int, RUPrim],
    panel_prims: Dict[int, PanelPrim],
) -> bool:
    """Cross validate the RU and panel prims."""
    errors = ""
    for ru_id, ru_prim in ru_prims.items():
        panel_id = ru_prim.aerial_gnb_panel_type
        if panel_id not in panel_prims:
            errors += f"RU {ru_id} has invalid panel_id: {panel_id}. "
            errors += f"Available panel IDs: {sorted(panel_prims.keys())}\n"
            break
        panel_prim = panel_prims[panel_id]
        if ru_prim.aerial_gnb_carrier_freq != panel_prim.reference_freq_mhz:
            errors += (
                f"Inconsistent carrier frequency for RU {ru_id}. "
                f"RU {ru_id}: {ru_prim.aerial_gnb_carrier_freq} MHz, "
                f"panel {panel_id}: {panel_prim.reference_freq_mhz} MHz.\n"
            )
            break
    if errors:
        logging.error(f"Invalid RU and panel cross validation: {errors}")
        return False
    return True


def _validate_calibration_config(  # noqa: C901
    prim_container: SimPrimContainer, cfg: SimConfigContainer
) -> bool:
    """Validate calibration configuration."""
    errors = ""
    if not cfg.cal:  # SIM mode, no calibration configuration
        return True

    # Scenario validation
    logging.info("Calibration configuration detected, entering calibration mode.")
    scenario = prim_container.scenario_prim
    if scenario.sim_num_procedural_ues > 0:
        errors += "Calibration mode requires no procedural UEs.\n"
    if scenario.sim_batches != 1:
        errors += (
            f"[BATCHES] calibration requires sim_batches: 1 (got "
            f"{scenario.sim_batches}); every GPX trackpoint is one sample and one "
            "measurement row.\n"
        )

    # UEs must be provided with GPX file
    for ue_id, ue_prim in prim_container.ue_prims.items():
        if not ue_prim.gpx_config.src:
            logging.warning(
                f"UE {ue_id} has no GPX file and will be skipped for calibration."
            )
            continue

    # validate calibration configuration
    #
    # CalTargets moved into the native core in this MR and now reaches Python as
    # a pybind11 type, not a dataclass, so dataclasses.fields() raised
    # "must be called with a dataclass type or instance" on EVERY calibration
    # run, before any physics. Count the public flags off the object itself:
    # that works for the dataclass and the binding alike, and a target added on
    # either side is counted without editing this file.
    targets = cfg.cal.targets
    cnt_targets = sum(
        1
        for name in dir(targets)
        if not name.startswith("_") and getattr(targets, name, False)
    )
    if cnt_targets == 0:
        errors += (
            "[TARGETS_EMPTY] no cal.targets entry is true: calibration has "
            "nothing to train. A cal.beams.codebook alone trains nothing, the "
            "ingested beams are fixed.\n"
        )
    vegetation = cfg.gis.vegetation
    has_vegetation = vegetation.active and bool(
        vegetation.geojson or vegetation.tree_instancer.instances
    )
    if getattr(targets, "VegMaterials", False) and not has_vegetation:
        errors += (
            "[TARGETS_VEG] cal.targets.VegMaterials is true but the scene has no "
            "vegetation (gis.vegetation inactive or without geojson).\n"
        )
    if not cfg.cal.measurements:
        errors += "No calibration measurements provided.\n"

    # Timeline window. The tracer consumes these as range() arguments, which
    # reports neither the offending value nor the config field it came from.
    if cfg.cal.timeline.step <= 0:
        errors += f"cal.timeline.step must be > 0, got {cfg.cal.timeline.step}.\n"
    if cfg.cal.timeline.start < 0:
        errors += f"cal.timeline.start must be >= 0, got {cfg.cal.timeline.start}.\n"
    # A negative end is the "absent" sentinel the time axis falls back on.
    end = cfg.cal.timeline.end
    if end is not None and 0 <= end < cfg.cal.timeline.start:
        errors += (
            f"cal.timeline.end ({end}) is below cal.timeline.start "
            f"({cfg.cal.timeline.start}).\n"
        )

    if errors:
        logging.error(f"Invalid calibration configuration: {errors}")
        return False
    return True


def _cross_validate_ue_panels(prim_container: SimPrimContainer) -> bool:
    """Validate that all UEs share a single panel type.

    Includes manual UEs from YAML and, when procedural UEs are enabled,
    the procedural UE template loaded from the asset file.
    """
    errors = ""
    ue_panel_type = {x.aerial_ue_panel_type for x in prim_container.ue_prims.values()}
    if prim_container.scenario_prim.sim_num_procedural_ues > 0:
        ue_panel_type.add(prim_container.procedural_ue_prim.aerial_ue_panel_type)

    if len(ue_panel_type) > 1:
        errors += (
            "All UEs must have the same panel type. "
            f"Detected unique panel IDs: {sorted(ue_panel_type)}. Please check"
            " manual UE from YAML and procedural UE from asset file \n."
        )

    if errors:
        logging.error(f"Invalid UE panel type configuration: {errors}")
        return False
    return True


# pylint: disable-next=too-many-branches
def _validate_prim_container(prim_container: SimPrimContainer) -> bool:  # noqa: C901
    """Validate the prim container."""
    errors = ""
    if not prim_container.ru_prims:
        errors += "No RUs provided.\n"
    if not prim_container.ue_prims:
        if prim_container.scenario_prim.sim_num_procedural_ues <= 0:
            errors += "No manual UEs provided and 0 procedural UE is configured in scenario.\n"
    if not prim_container.panel_prims:
        errors += "No panels provided.\n"
    if not prim_container.material_container.materials:
        errors += "No materials provided.\n"

    if not validate_scenario(prim_container.scenario_prim):
        errors += "Invalid scenario prim.\n"

    if not validate_node_prims(prim_container.ru_prims, prim_container.ue_prims):
        errors += "Invalid node prims.\n"

    # Validate panel ID references after postprocessing (Scenario fallback)
    scenario = prim_container.scenario_prim
    panel_ids = set(prim_container.panel_prims.keys())
    if scenario.sim_gnb_panel_type <= 0 or scenario.sim_gnb_panel_type not in panel_ids:
        errors += (
            "Scenario sim_gnb_panel_type is invalid or not found in Panels: "
            f"{scenario.sim_gnb_panel_type}. Available panel IDs: {sorted(panel_ids)}\n"
        )
    if scenario.sim_ue_panel_type <= 0 or scenario.sim_ue_panel_type not in panel_ids:
        errors += (
            "Scenario sim_ue_panel_type is invalid or not found in Panels: "
            f"{scenario.sim_ue_panel_type}. Available panel IDs: {sorted(panel_ids)}\n"
        )

    for ru_id, ru_prim in prim_container.ru_prims.items():
        if (
            ru_prim.aerial_gnb_panel_type <= 0
            or ru_prim.aerial_gnb_panel_type not in panel_ids
        ):
            errors += (
                f"RU {ru_id} has invalid aerial_gnb_panel_type: {ru_prim.aerial_gnb_panel_type}. "
                f"Available panel IDs: {sorted(panel_ids)}\n"
            )
            break

    for ue_id, ue_prim in prim_container.ue_prims.items():
        if (
            ue_prim.aerial_ue_panel_type <= 0
            or ue_prim.aerial_ue_panel_type not in panel_ids
        ):
            errors += (
                f"UE {ue_id} has invalid aerial_ue_panel_type: {ue_prim.aerial_ue_panel_type}. "
                f"Available panel IDs: {sorted(panel_ids)}\n"
            )
            break

    proc_panel = prim_container.procedural_ue_prim.aerial_ue_panel_type
    if proc_panel <= 0 or proc_panel not in panel_ids:
        errors += (
            f"Procedural UE template has invalid aerial_ue_panel_type: {proc_panel}. "
            f"Available panel IDs: {sorted(panel_ids)}\n"
        )

    if not _cross_validate_ru_panels(
        prim_container.ru_prims, prim_container.panel_prims
    ):
        errors += "Invalid RU and panel cross validation.\n"

    if not _cross_validate_ue_panels(prim_container):
        errors += "Invalid UE panel cross validation.\n"

    if errors:
        logging.error(f"Invalid simulation configuration: {errors}")
        return False
    return True


def count_3d_manual_users(ue_prims: Dict[int, UEPrim]) -> int:
    """Count the manual users placed by 3-D waypoints (indoor or flying).

    A GPX user is not a manual user and is not counted.
    """
    return sum(
        1
        for ue_prim in ue_prims.values()
        if not ue_prim.gpx_config.src
        and ue_prim.waypoints_cartesian
        and ue_prim.wp_dim == 3
    )


def _postprocess_prim_container(prim_container: SimPrimContainer) -> None:
    """Postprocess the prim container across all prims."""
    scenario = prim_container.scenario_prim
    scenario.sim_num_users = (
        len(prim_container.ue_prims) + scenario.sim_num_procedural_ues
    )

    # Scenario-default panel fallback:
    # - RU/UE panel_type == 0 means "unset" and should inherit the Scenario default.
    for ru_id, ru_prim in prim_container.ru_prims.items():
        if ru_prim.aerial_gnb_panel_type == 0:
            logging.warning(
                f"No panel set in YAML for RU {ru_id}, using default type "
                f"{scenario.sim_gnb_panel_type} from Scenario."
            )
            ru_prim.aerial_gnb_panel_type = scenario.sim_gnb_panel_type

    for ue_id, ue_prim in prim_container.ue_prims.items():
        if ue_prim.aerial_ue_panel_type == 0:
            logging.warning(
                f"No panel set in YAML for UE {ue_id}, using default type "
                f"{scenario.sim_ue_panel_type} from Scenario."
            )
            ue_prim.aerial_ue_panel_type = scenario.sim_ue_panel_type

    # Procedural UE template also participates in Scenario-default fallback.
    # (assets/ue.json intentionally uses 0 as "unset")
    if prim_container.procedural_ue_prim.aerial_ue_panel_type == 0:
        logging.warning(
            f"No panel set in UE asset for procedural UE template, using default type "
            f"{scenario.sim_ue_panel_type} from Scenario."
        )
        prim_container.procedural_ue_prim.aerial_ue_panel_type = (
            scenario.sim_ue_panel_type
        )


# pylint: disable-next=too-many-return-statements
def build_prim_container(cfg: SimConfigContainer) -> Result[SimPrimContainer]:
    """Build the SimPrimContainer from the SimConfigContainer (parsed YAML file)."""
    match build_world_prim(cfg.gis):
        case Success(value=world_prim):
            pass
        case Failure(code=c):
            return Failure(c)

    # Before the RU and UE points are read, so it is printed even when one
    # of them is refused.
    log_cartesian_extents(world_prim, cfg.sim.RUs, cfg.sim.UEs, cfg.gis)

    match set_world_rf_properties(world_prim, cfg.sim):
        case Failure(code=c):
            return Failure(c)

    match create_scenario_prim(cfg.sim.Scenario):
        case Success(value=scenario_prim):
            pass
        case Failure(code=c):
            return Failure(c)

    match deploy_antennas_and_patterns(cfg.sim.Panels):
        case Success(value=panel_pattern_result):
            panel_prims = panel_pattern_result.panels
            pattern_prims = panel_pattern_result.patterns
        case Failure(code=c):
            return Failure(c)

    match create_material_prim_dict(
        cfg.sim.Materials, BldgMaterial, BldgMaterialContainer
    ):
        case Success(value=material_container):
            pass
        case Failure(code=c):
            return Failure(c)

    match create_material_prim_dict(
        cfg.sim.VegetationMaterials, VegetationMaterial, VegetationMaterialContainer
    ):
        case Success(value=vegetation_material_container):
            pass
        case Failure(code=c):
            return Failure(c)

    match deploy_nodes_from_sim_config(RUPrim, cfg.sim.RUs, world_prim):
        case Success(value=ru_prims):
            pass
        case Failure(code=c):
            return Failure(c)

    match deploy_nodes_from_sim_config(
        UEPrim, cfg.sim.UEs, world_prim, ue_gpx_only=bool(cfg.cal)
    ):
        case Success(value=ue_prims):
            pass
        case Failure(code=c):
            return Failure(c)

    # Indoor users need the interiors: both signals are known here, before
    # the geometry is read for the solver.
    match activate_interiors_for_indoor_users(
        world_prim,
        cfg.sim,
        scenario_prim.sim_perc_indoor_procedural_ues,
        scenario_prim.sim_num_procedural_ues,
        count_3d_manual_users(ue_prims),
    ):
        case Failure(code=c):
            return Failure(c)

    # create a template for procedural UEs used in mobility builder
    match create_prim_from_asset_file(UEPrim, cfg.sim.UEs.default):
        case Success(value=procedural_ue_prim):
            pass
        case Failure(code=c):
            return Failure(c)

    # create a template for scatterers used in geometry builder
    match build_scatterer_prim_template(cfg.sim.Scatterers):
        case Success(value=scatterer_prim):
            pass
        case Failure(code=c):
            return Failure(c)

    # sort the dicts by key for deterministic iteration
    prim_container = SimPrimContainer(
        world_prim=world_prim,
        scenario_prim=scenario_prim,
        ru_prims=_sorted_dict_by_key(ru_prims),
        ue_prims=_sorted_dict_by_key(ue_prims),
        procedural_ue_prim=procedural_ue_prim,
        panel_prims=_sorted_dict_by_key(panel_prims),
        pattern_prims=_sorted_dict_by_key(pattern_prims),
        material_container=material_container,
        vegetation_material_container=vegetation_material_container,
        scatterer_prim=scatterer_prim,
    )

    _postprocess_prim_container(prim_container)

    if not _validate_prim_container(prim_container):
        return Failure(-1)

    if not _validate_calibration_config(prim_container, cfg):
        return Failure(-1)

    return Success(prim_container)

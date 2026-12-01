# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario stage read functionality."""

# pylint: disable=too-many-lines

import logging
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np
from numpy.typing import ArrayLike
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom

from mobility_model.adapters.aodt import MobilityParams
from mobility_model.utils import CoordinateTransformer
from aodt.database import Scenario  # type: ignore[attr-defined]
from aodt.emsolver import (  # type: ignore[attr-defined]
    EMDiffractionCoefficient,
    EMDiffuseType,
    EMTruncationPolicy,
    EMVegetationModel,
    RTConfig,
)
from aodt.mobility import MobilityConfig  # type: ignore[attr-defined]
from aodt.stage.du_reader import read_scs_from_stage
from aodt.stage.prim_reader import (
    PrimAttrContainer,
    PrimContainer,
    get_or_create_attribute_from_prim,
    read_attribute_with_default_value,
    read_optional_attribute,
    read_prim_with_default,
    set_attr,
)


def read_scenarios(stage: Usd.Stage) -> List[Scenario]:
    """
    Read scenario information from a USD stage.

    Args:
        stage: The USD stage to read from

    Returns:
        List of Scenario objects
    """
    scenarios: List[Scenario] = []

    # Get the scenario prim
    node = stage.GetPrimAtPath(Sdf.Path("/Scenario"))
    if not node:
        logging.error("Did not find /Scenario prim in stage.")
        return scenarios

    # Create a new scenario with values read from the prim
    scenario = Scenario(
        default_ue_panel=read_prim_with_default(node, "sim:ue:panel_type", str),
        default_ru_panel=read_prim_with_default(node, "sim:gnb:panel_type", str),
        num_emitted_rays_in_thousands=read_prim_with_default(node, "sim:em:rays", int),
        num_scene_interactions_per_ray=read_prim_with_default(
            node, "sim:em:interactions", int
        ),
        rx_sphere_radius_m=read_prim_with_default(node, "sim:em:sphere_radius", float),
        diffuse_type=read_prim_with_default(node, "sim:em:diffuse_type", int),
        max_paths_per_ru_ue_pair=read_prim_with_default(
            node, "pathViz:maxNumPaths", int
        ),
        ray_sparsity=read_prim_with_default(node, "pathViz:raysSparsity", int),
        num_batches=read_prim_with_default(node, "sim:batches", int),
        slots_per_batch=read_prim_with_default(node, "sim:slots_per_batch", int),
        symbols_per_slot=read_prim_with_default(node, "sim:samples_per_slot", int),
        duration=read_prim_with_default(node, "sim:duration", float),
        interval=read_prim_with_default(node, "sim:interval", float),
        enable_wideband_cfrs=read_prim_with_default(node, "sim:enable_wideband", bool),
        num_ues=read_prim_with_default(node, "sim:num_users", int),
        percentage_indoor_ues=read_prim_with_default(
            node, "sim:perc_indoor_procedural_ues", float
        ),
        ue_height=read_prim_with_default(node, "sim:ue:height", float),
        ue_min_speed=read_prim_with_default(node, "sim:ueMinSpeed", float),
        ue_max_speed=read_prim_with_default(node, "sim:ueMaxSpeed", float),
        is_seeded=read_prim_with_default(node, "sim:is_seeded", bool),
        seed=read_prim_with_default(node, "sim:seed", int),
    )

    scenarios.append(scenario)
    return scenarios


def _read_vram_budget_bytes(node: Usd.Prim, default_value: int) -> int:
    """
    Read the solver vRAM planning budget from a scenario prim.

    Optional and quiet when absent: a stage that does not carry the attribute
    keeps the built-in 0 (automatic sizing), which is what every stage did
    before this was readable here.

    A value that is not readable as an integer, and a negative one, fall back
    to automatic sizing with a warning.  The configuration-file path rejects
    a negative budget outright instead: a file is validated once before the
    run starts, while a scenario is authored live and every other numeric
    attribute read here also falls back to its default rather than stopping
    the scenario from loading.

    Args:
        node: The scenario prim to read from
        default_value: Budget used when the attribute is absent or unusable

    Returns:
        The budget in bytes, 0 meaning automatic sizing
    """
    try:
        vram_budget_bytes = (
            read_optional_attribute(
                node, "sim:em:vram_budget_bytes", "vram budget", int, required=False
            )
            or default_value
        )
    except (TypeError, ValueError) as exc:
        logging.warning(
            f"Could not read the vram budget in the scenario ({exc}): "
            "using automatic sizing instead."
        )
        vram_budget_bytes = default_value
    if vram_budget_bytes < 0:
        logging.warning(
            f"Negative vram budget ({vram_budget_bytes} B) in the scenario: "
            "using automatic sizing instead."
        )
        vram_budget_bytes = default_value
    if vram_budget_bytes > 0:
        logging.info(
            f"Solver vRAM budget set to {vram_budget_bytes} B; the solver "
            "reports the trace pass plan it fits into that budget."
        )
    return vram_budget_bytes


def _read_fast_mode(node: Usd.Prim, default_value: bool) -> bool:
    """
    Read the EM solver fast mode flag from a scenario prim.

    The configuration-file path hands this flag to the solver, the stage path
    built its RTConfig without it, so a scenario played from a stage always ran
    the full trace whatever the scenario said.  Optional and quiet when absent,
    like the vRAM budget: a stage that does not carry the attribute keeps the
    shipped default (on).  A value authored as text is read the way it was
    written, because bool("false") is True and would keep the approximation on
    where the author asked for the full trace.

    Args:
        node: The scenario prim to read from
        default_value: Mode used when the attribute is absent

    Returns:
        True when the scenario asks for fast mode
    """
    fast_mode = default_value
    fast_mode_attr = node.GetAttribute("sim:em:fast_mode")
    raw_fast_mode = fast_mode_attr.Get() if fast_mode_attr else None
    if raw_fast_mode is not None:
        if isinstance(raw_fast_mode, str):
            fast_mode = raw_fast_mode.strip().lower() in ("1", "true", "yes", "on")
        else:
            fast_mode = bool(raw_fast_mode)
    return fast_mode


def _read_bounded_float(
    node: Usd.Prim,
    attr_name: str,
    label: str,
    default_value: float,
    lowest: float,
    highest: float,
    allow_zero: bool = False,
) -> float:
    """Read an optional float attribute the solver refuses outside a range.

    Optional and quiet when absent, like the vRAM budget and fast mode: a
    stage that does not carry the attribute keeps the solver's own default.
    A value that is not readable as a number, and one outside the range the
    solver accepts, fall back to that default with a warning rather than
    letting the solver refuse the scenario at construction.

    Args:
        node: The scenario prim to read from
        attr_name: Name of the attribute on the prim
        label: Human-readable name for the log lines
        default_value: Value used when the attribute is absent or unusable
        lowest: Smallest value the solver accepts
        highest: Largest value the solver accepts
        allow_zero: Whether 0 is accepted beside the range, as the caps of
            the range-dependent detector windows accept it for "the fixed
            window of every earlier release"

    Returns:
        The value to hand to the solver
    """
    try:
        value = read_optional_attribute(node, attr_name, label, float, required=False)
    except (TypeError, ValueError) as exc:
        logging.warning(
            f"Could not read the {label} in the scenario ({exc}): "
            f"using {default_value} instead."
        )
        return default_value
    if value is None:
        return default_value
    if allow_zero and value == 0.0:
        return value
    if not lowest <= value <= highest:
        prefix = "0 or " if allow_zero else ""
        logging.warning(
            f"The {label} in the scenario ({value}) is outside "
            f"{prefix}[{lowest}, {highest}]: using {default_value} instead."
        )
        return default_value
    return value


def _read_binary_switch(
    node: Usd.Prim, attr_name: str, label: str, default_value: int
) -> int:
    """Read an optional attribute the solver accepts as 0 or 1 only.

    Optional and quiet when absent.  A value that is neither, and one that
    is not readable as a whole number, fall back to the default with a
    warning, as every other switch read here does.

    Args:
        node: The scenario prim to read from
        attr_name: Name of the attribute on the prim
        label: Human-readable name for the log lines
        default_value: Value used when the attribute is absent or unusable

    Returns:
        The value to hand to the solver
    """
    try:
        value = read_optional_attribute(node, attr_name, label, int, required=False)
    except (TypeError, ValueError) as exc:
        logging.warning(
            f"Could not read the {label} in the scenario ({exc}): "
            f"using {default_value} instead."
        )
        return default_value
    if value is None:
        return default_value
    if value not in (0, 1):
        logging.warning(
            f"The {label} in the scenario ({value}) is neither 0 nor 1: "
            f"using {default_value} instead."
        )
        return default_value
    return value


def _read_bounded_int(
    node: Usd.Prim,
    attr_name: str,
    label: str,
    default_value: int,
    lowest: int,
    highest: int,
) -> int:
    """Read an optional whole-number attribute the solver bounds.

    Optional and quiet when absent, like every other attribute read here.
    A value outside the range the solver accepts, and one that is not
    readable as a whole number, fall back to the default with a warning
    rather than letting the solver refuse the scenario at construction.

    Args:
        node: The scenario prim to read from
        attr_name: Name of the attribute on the prim
        label: Human-readable name for the log lines
        default_value: Value used when the attribute is absent or unusable
        lowest: Smallest value the solver accepts
        highest: Largest value the solver accepts

    Returns:
        The value to hand to the solver
    """
    try:
        value = read_optional_attribute(node, attr_name, label, int, required=False)
    except (TypeError, ValueError) as exc:
        logging.warning(
            f"Could not read the {label} in the scenario ({exc}): "
            f"using {default_value} instead."
        )
        return default_value
    if value is None:
        return default_value
    if not lowest <= value <= highest:
        logging.warning(
            f"The {label} in the scenario ({value}) is outside "
            f"[{lowest}, {highest}]: using {default_value} instead."
        )
        return default_value
    return value


def _party_wall_rule_needs_the_tolerance(
    inside_guard: int, contact_tol_cm: float
) -> int:
    """Return an inside-building state the contact tolerance supports.

    The party-wall rule reads two walls within the contact tolerance as
    one, so the solver refuses the pair when the rule is asked for and the
    tolerance is 0.  A scenario that turns the tolerance off keeps that
    choice and the rule steps down to the plain guard, with a warning, the
    way every other value the solver would refuse is handled here.

    Args:
        inside_guard: Inside-building state the scenario asked for
        contact_tol_cm: Contact tolerance the scenario asked for

    Returns:
        The inside-building state to hand to the solver
    """
    if inside_guard == 2 and contact_tol_cm == 0.0:
        logging.warning(
            "The inside-building state in the scenario (2, a wall drawn "
            "twice read as one) needs a building contact tolerance above "
            "0: using 1 instead."
        )
        return 1
    return inside_guard


def _iterate_truncation_policy() -> Iterator[EMTruncationPolicy]:
    """Yield the ranking orders the solver knows (pybind enums are not iterable)."""
    for _, member in EMTruncationPolicy.__members__.items():
        yield member


def _read_truncation_policy(node: Usd.Prim, default_value: int) -> int:
    """Read the order in which candidate paths are admitted at a binding cap.

    Optional and quiet when absent.  A value that is not one of the three
    the solver knows falls back to the default with a warning, the way every
    other enum-valued scenario attribute read here does.

    Args:
        node: The scenario prim to read from
        default_value: Order used when the attribute is absent or unusable

    Returns:
        The enum value to hand to the solver
    """
    try:
        policy = read_optional_attribute(
            node, "sim:em:truncation_policy", "path ranking", int, required=False
        )
    except (TypeError, ValueError) as exc:
        logging.warning(
            f"Could not read the path ranking in the scenario ({exc}): "
            f"using {default_value} instead."
        )
        return default_value
    if policy is None:
        return default_value
    if policy not in [member.value for member in _iterate_truncation_policy()]:
        logging.warning(
            f"Unknown path ranking in the scenario ({policy}): "
            f"using {default_value} instead."
        )
        return default_value
    return policy


def read_rt_config(stage: Usd.Stage) -> RTConfig:
    """
    Read RT configuration from USD stage.

    Args:
        stage: USD stage to read from
    Returns:
        RTConfig object with the configuration
    """
    default_rays = 500
    default_interactions = 3
    default_sphere_radius_m = 2.0
    default_diffuse_type = EMDiffuseType.LAMBERTIAN
    default_max_num_paths_per_ant_pair = 1000
    default_vegetation_model = EMVegetationModel.ITU_R
    default_vram_budget_bytes = 0  # 0 = automatic sizing, the built-in default
    default_fast_mode = True  # the shipped default: fast mode, centres traced
    # The ones the solver freezes at construction; defaults are its own.
    default_edge_min_dihedral_deg = 5.0
    default_edge_capsule_radius_cm = 200.0
    default_edge_capsule_radius_max_cm = 500.0
    default_rx_sphere_radius_max_cm = 500.0
    default_aimed_los_rays = 1
    default_relaunch_election = 1
    default_scatter_first_reflections = 1
    default_building_contact_tol_cm = 20.0
    default_building_inside_guard = 2
    default_truncation_policy = EMTruncationPolicy.STRONGEST_POWER.value
    default_keller_exact_children = 1
    default_diffraction_coefficient = EMDiffractionCoefficient.EXACT_WEIGHTS.value
    default_diffuse_after_reflections = -1

    node = stage.GetPrimAtPath(Sdf.Path("/Scenario"))
    if not node:
        logging.error("Could not find /Scenario prim")
        return RTConfig(
            max_num_bounces=default_interactions,
            em_diffuse_type=default_diffuse_type,
            use_only_first_antenna_pair=False,
            write_tau_mins=False,
            write_cfr_results=False,
            num_rays_in_thousands=default_rays,
            rx_sphere_radius_cm=default_sphere_radius_m * 100,  # convert to centimeters
            simulate_ran=False,
            max_num_paths_per_ant_pair=default_max_num_paths_per_ant_pair,
            em_vegetation_model=default_vegetation_model,
            write_cir_results=False,
            write_cir_angles=False,
            copy_ray_paths_to_host=False,
            fast_mode=default_fast_mode,
        )

    num_rays_in_thousands = read_attribute_with_default_value(
        node, "sim:em:rays", default_rays, display_unit="in thousands"
    )

    max_interactions = read_attribute_with_default_value(
        node, "sim:em:interactions", default_interactions
    )

    rx_sphere_radius_meter = read_attribute_with_default_value(
        node,
        "sim:em:sphere_radius",
        default_sphere_radius_m,
        conversion_factor=100,
        display_unit="centimeters",
    )

    diffuse_type = read_attribute_with_default_value(
        node, "sim:em:diffuse_type", default_diffuse_type.value
    )

    max_num_paths_per_ant_pair = read_attribute_with_default_value(
        node, "sim:em:max_num_paths_per_ant_pair", default_max_num_paths_per_ant_pair
    )

    vram_budget_bytes = _read_vram_budget_bytes(node, default_vram_budget_bytes)

    fast_mode = _read_fast_mode(node, default_fast_mode)

    edge_min_dihedral_deg = _read_bounded_float(
        node,
        "sim:em:edge_min_dihedral_deg",
        "edge fold threshold",
        default_edge_min_dihedral_deg,
        1.0,
        89.0,
    )

    edge_capsule_radius_cm = _read_bounded_float(
        node,
        "sim:em:edge_capsule_radius_cm",
        "edge detector radius",
        default_edge_capsule_radius_cm,
        10.0,
        2000.0,
    )

    edge_capsule_radius_max_cm = _read_bounded_float(
        node,
        "sim:em:edge_capsule_radius_max_cm",
        "edge detector window cap",
        default_edge_capsule_radius_max_cm,
        10.0,
        2000.0,
        allow_zero=True,
    )

    rx_sphere_radius_max_cm = _read_bounded_float(
        node,
        "sim:em:rx_sphere_radius_max_cm",
        "receiver detector window cap",
        default_rx_sphere_radius_max_cm,
        10.0,
        500.0,
        allow_zero=True,
    )

    aimed_los_rays = _read_binary_switch(
        node,
        "sim:em:aimed_los_rays",
        "aimed line-of-sight probe",
        default_aimed_los_rays,
    )

    relaunch_election = _read_binary_switch(
        node,
        "sim:em:relaunch_election",
        "relaunch election",
        default_relaunch_election,
    )

    scatter_first_reflections = _read_bounded_int(
        node,
        "sim:em:scatter_first_reflections",
        "scatter-first depth",
        default_scatter_first_reflections,
        -1,
        5,  # the solver's MAX_NUM_BOUNCES - 1: the chain carries them
    )

    building_contact_tol_cm = _read_bounded_float(
        node,
        "sim:em:building_contact_tol_cm",
        "building contact tolerance",
        default_building_contact_tol_cm,
        1.0,
        100.0,
        allow_zero=True,
    )

    building_inside_guard = _party_wall_rule_needs_the_tolerance(
        _read_bounded_int(
            node,
            "sim:em:building_inside_guard",
            "inside-building state",
            default_building_inside_guard,
            0,
            2,
        ),
        building_contact_tol_cm,
    )

    truncation_policy = _read_truncation_policy(node, default_truncation_policy)

    keller_exact_children = _read_binary_switch(
        node,
        "sim:em:keller_exact_children",
        "exact diffraction children",
        default_keller_exact_children,
    )

    diffraction_coefficient = _read_binary_switch(
        node,
        "sim:em:diffraction_coefficient",
        "diffraction coefficient",
        default_diffraction_coefficient,
    )

    diffuse_after_reflections = _read_bounded_int(
        node,
        "sim:em:diffuse_after_reflections",
        "diffuse termination depth",
        default_diffuse_after_reflections,
        -1,
        5,  # the solver's MAX_NUM_BOUNCES - 1: the chain carries them
    )

    # pybind11 enums are not iterable so write a wrapper for it
    def iterate_diffuse_type_enum(enum_type: EMDiffuseType) -> EMDiffuseType:
        for _, member in enum_type.__members__.items():
            yield member

    if diffuse_type not in [e.value for e in iterate_diffuse_type_enum(EMDiffuseType)]:
        raise ValueError(
            f"Invalid diffuse_type value: {diffuse_type}. "
            f"Must be one of {[e.value for e in iterate_diffuse_type_enum(EMDiffuseType)]}"
        )

    vegetation_model = default_vegetation_model.value

    # pybind11 enums are not iterable so write a wrapper for it
    def iterate_vegetation_model_enum(
        enum_type: EMVegetationModel,
    ) -> EMVegetationModel:
        for _, member in enum_type.__members__.items():
            yield member

    if vegetation_model not in [
        e.value for e in iterate_vegetation_model_enum(EMVegetationModel)
    ]:
        raise ValueError(
            f"Invalid vegetation_model value: {vegetation_model}. "
            f"Must be one of {[e.value for e in iterate_vegetation_model_enum(EMVegetationModel)]}"
        )

    rt_config = RTConfig(
        max_num_bounces=max_interactions,
        em_diffuse_type=EMDiffuseType(diffuse_type),
        use_only_first_antenna_pair=False,
        write_tau_mins=False,
        write_cfr_results=True,
        num_rays_in_thousands=num_rays_in_thousands,
        rx_sphere_radius_cm=rx_sphere_radius_meter * 100,  # convert to centimeters
        simulate_ran=False,
        max_num_paths_per_ant_pair=max_num_paths_per_ant_pair,
        em_vegetation_model=EMVegetationModel(vegetation_model),
        write_cir_results=False,
        # The simulation path never reads the angle buffers; off saves their
        # share of every tap's result reservation.
        write_cir_angles=False,
        copy_ray_paths_to_host=False,
        fast_mode=fast_mode,
        vram_budget_bytes=vram_budget_bytes,
    )
    # Not constructor arguments: the argument list is frozen for the replay
    # dumps, and the bindings expose these for assignment.
    rt_config.edge_min_dihedral_deg = edge_min_dihedral_deg
    rt_config.edge_capsule_radius_cm = edge_capsule_radius_cm
    rt_config.edge_capsule_radius_max_cm = edge_capsule_radius_max_cm
    rt_config.rx_sphere_radius_max_cm = rx_sphere_radius_max_cm
    rt_config.aimed_los_rays = aimed_los_rays
    rt_config.relaunch_election = relaunch_election
    rt_config.scatter_first_reflections = scatter_first_reflections
    rt_config.building_contact_tol_cm = building_contact_tol_cm
    rt_config.building_inside_guard = building_inside_guard
    rt_config.truncation_policy = EMTruncationPolicy(truncation_policy)
    rt_config.keller_exact_children = keller_exact_children
    rt_config.diffraction_coefficient = EMDiffractionCoefficient(
        diffraction_coefficient
    )
    rt_config.diffuse_after_reflections = diffuse_after_reflections
    return rt_config


def read_is_mobility_seeded(stage: Usd.Stage) -> bool:
    """Read if mobility is seeded flag from stage."""
    node = stage.GetPrimAtPath(Sdf.Path("/Scenario"))
    if not node:
        logging.error("Did not find /Scenario prim in stage.")
        return False

    ret: bool = read_prim_with_default(node, "sim:is_seeded", bool)
    return ret


def read_enable_wideband(stage: Usd.Stage) -> bool:
    """Read enable wideband simulation flag from stage."""
    node = stage.GetPrimAtPath(Sdf.Path("/Scenario"))
    if not node:
        logging.error("Did not find /Scenario prim in stage.")
        return False

    ret: bool = read_prim_with_default(node, "sim:enable_wideband", bool)
    return ret


def trimesh_from_arrays(
    vertices: ArrayLike,
    face_indices: ArrayLike,
    local_to_world: Optional[Gf.Matrix4d] = None,
) -> trimesh.Trimesh:
    """Build the trimesh of a mesh prim from its points and face vertex indices.

    ``vertices`` and ``face_indices`` are the prim's ``points`` and
    ``faceVertexIndices`` as read from the stage; ``local_to_world`` (None or
    the identity for none) is baked into the vertices.  This is the mesh
    ``read_trimesh_from_prim`` returns, built from arrays a reader already
    holds so that the stage is not read a second time.
    """
    vertices = np.array(vertices)
    face_indices = np.array(face_indices).reshape(-1, 3)

    if (
        local_to_world is not None
        and len(vertices) > 0
        and local_to_world != Gf.Matrix4d(1.0)
    ):
        homo = np.column_stack([vertices, np.ones(len(vertices))])
        world = (homo @ np.array(local_to_world)).astype(vertices.dtype)
        vertices = world[:, :3]

    return trimesh.Trimesh(vertices, face_indices, process=False)


def read_trimesh_from_prim(
    prim: Usd.Prim,
    apply_world_xform: bool = True,
    xform_cache: Optional[UsdGeom.XformCache] = None,
) -> Optional[trimesh.Trimesh]:
    """Read trimesh from USD prim, baking the local-to-world xform by default.

    Without ``apply_world_xform`` any ancestor ``xformOp:translate`` is silently
    dropped, which collapses per-tile meshes onto the OV origin.
    """
    if not prim.IsValid():
        logging.error("Did not find prim in stage.")
        return None
    vertices = read_prim_with_default(prim, "points", list)
    face_indices = read_prim_with_default(prim, "faceVertexIndices", list)
    local_to_world = None
    if apply_world_xform:
        cache = xform_cache or UsdGeom.XformCache()
        local_to_world = cache.GetLocalToWorldTransform(prim)
    return trimesh_from_arrays(
        np.array(vertices), np.array(face_indices), local_to_world
    )


# pylint: disable-next=too-many-branches
def read_mobility_params(stage: Usd.Stage) -> MobilityParams:  # noqa: C901
    """
    Read mobility parameters from USD stage.

    Args:
        stage: The USD stage to read from

    Returns:
        MobilityParams object containing all mobility parameters
    """
    cfg = MobilityConfig()

    node = stage.GetPrimAtPath("/Scenario")
    if not node:
        logging.error("Did not find /Scenario prim in stage.")
        return MobilityParams.from_mcfg(cfg)

    cfg.duration = read_prim_with_default(node, "sim:duration", float)
    cfg.interval = read_prim_with_default(node, "sim:interval", float)
    cfg.users = read_prim_with_default(node, "sim:num_procedural_ues", int)
    cfg.percentage_indoor_users = read_prim_with_default(
        node, "sim:perc_indoor_procedural_ues", float
    )
    cfg.batches = read_prim_with_default(node, "sim:batches", int)
    cfg.slots_per_batch = read_prim_with_default(node, "sim:slots_per_batch", int)
    cfg.samples_per_slot = read_prim_with_default(node, "sim:samples_per_slot", int)
    cfg.speed.x = read_prim_with_default(node, "sim:ueMinSpeed", float)
    cfg.speed.y = read_prim_with_default(node, "sim:ueMaxSpeed", float)
    cfg.is_seeded = read_prim_with_default(node, "sim:is_seeded", bool)
    cfg.seed = read_prim_with_default(node, "sim:seed", int)
    cfg.panel_gnb = read_prim_with_default(node, "sim:gnb:panel_type", str)
    cfg.panel_ue = read_prim_with_default(node, "sim:ue:panel_type", str)
    cfg.height_ue = read_prim_with_default(node, "sim:ue:height", float)
    cfg.scale = UsdGeom.GetStageMetersPerUnit(stage)
    cfg.scale = 1.0 / cfg.scale

    if cfg.batches <= 0:
        cfg.batches = 1
        logging.warning(
            f"Did not find attribute sim:batches, so setting to default value of {cfg.batches}"
        )

    no_duration_interval = cfg.duration == 0 or cfg.interval == 0
    cfg.slot_symbol_mode = no_duration_interval

    if no_duration_interval:
        logging.info(
            "Did not find attributes sim:duration/sim:interval with "
            "a positive value so using slot/symbol instead"
        )

        if cfg.samples_per_slot == 0:
            cfg.samples_per_slot = 1
        if cfg.slots_per_batch == 0:
            cfg.slots_per_batch = 1

        scs_khz = read_scs_from_stage(stage)

        subframe_time_in_seconds = 1.0e-3
        slots_per_subframe = scs_khz / 15
        slot_time_in_seconds = subframe_time_in_seconds / slots_per_subframe

        cfg.duration = cfg.slots_per_batch * slot_time_in_seconds
        cfg.interval = slot_time_in_seconds / cfg.samples_per_slot
    else:
        logging.info(
            "Found attributes sim:duration/sim:interval so using default value of 1 sample per slot"
        )
        cfg.samples_per_slot = 1
        cfg.slots_per_batch = 0

    logging.debug(f"Read mobility config from stage: {cfg}")

    # Create mobility parameters from mobility configuration
    params = MobilityParams.from_mcfg(cfg)

    # Determine urban mobility settings
    params.enable_urban_mobility = read_prim_with_default(
        node, "um:enable_urban_mobility", bool
    )
    params.enable_dynamic_scattering = read_prim_with_default(
        node, "sim:enable_dynamic_scattering", bool
    )
    params.num_sumo_vehicles = read_prim_with_default(node, "um:num_vehicles", int)
    if params.enable_urban_mobility:
        # Only pedestrian users in urban mobility
        params.num_procedural_outdoor_2d_users = 0
    else:
        # No SUMO pedestrians when urban mobility is disabled
        params.num_sumo_pedestrians = 0

    # Map bundle directory: holds (or receives) the map-level OSM data for SUMO
    stage_path = Path(str(stage.GetRootLayer().identifier))
    params.osm_cache_dir = stage_path.parent if stage_path.is_file() else None

    node = stage.GetPrimAtPath("/World/ground_plane")
    if not node:
        logging.error("Did not find /World/ground_plane prim in stage.")
        return params

    params.coordinate_transformer = CoordinateTransformer(
        center_lat=round(read_prim_with_default(node, "asim:center_lat", float), 5),
        center_lon=round(read_prim_with_default(node, "asim:center_lon", float), 5),
        crs=read_prim_with_default(node, "asim:crs", str),
        meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
    )

    # Extract ground plane mesh
    terrain_mesh = read_trimesh_from_prim(node)
    if terrain_mesh is None:
        logging.error(
            "Failed to read terrain mesh from /World/ground_plane prim in stage."
        )
        return params
    # The ground plane is the whole terrain here (no interior floors), so it
    # is also the ground outdoor actors stand on; no separate ground mesh.
    params.terrain_mesh = [terrain_mesh]
    # Map extent for the SUMO OSM cache; best effort, SUMO falls back to
    # per-spawn-zone downloads when it is unknown.
    bounds = terrain_mesh.bounds
    if bounds is not None:
        params.map_extent = params.coordinate_transformer.ov_box_to_geo_extent(
            bounds[0, 0], bounds[0, 1], bounds[1, 0], bounds[1, 1]
        )

    node = stage.GetPrimAtPath("/World/buildings/exterior")
    if not node:
        logging.error("Did not find /World/buildings/exterior prim in stage.")
        return params

    for building in node.GetChildren():
        building_mesh = read_trimesh_from_prim(building)
        if building_mesh is None:
            logging.error(
                "Failed to read building mesh from /World/buildings/exterior prim in stage."
            )
            return params
        params.building_meshes.append(building_mesh)

    return params


def _update_panel_type_to_ru_ue(
    stage: Usd.Stage, scenario: Usd.Prim, attr_name: str
) -> int:
    """Update the default panel type for all UEs/RUs.

    Args:
        stage: The USD stage to read from
        scenario: The USD prim to read from
        attr_name: update "aerial:gnb:panel_type" for "/RUs" or "aerial:ue:panel_type" for "/UEs"

    Returns:
        int: 0 on success, -1 on failure
    """
    logging.debug("Updating RU/UE's panel type from /Scenario setup")
    panel_attr: Usd.Attribute = scenario.GetAttribute(attr_name)
    prim_path = "/RUs" if attr_name == "sim:gnb:panel_type" else "/UEs"
    attr_name_converted = (
        "aerial:gnb:panel_type"
        if attr_name == "sim:gnb:panel_type"
        else "aerial:ue:panel_type"
    )
    panel_type = panel_attr.Get()
    if not panel_type:
        panel_type = ""
    prim_container = stage.GetPrimAtPath(prim_path)
    if not prim_container.IsValid():
        logging.error(
            f"Did not find {prim_path} prim in stage during updating panel type."
        )
        return -1

    try:
        for prim in prim_container.GetChildren():
            prim.GetAttribute(attr_name_converted).Set(panel_type)
    except Exception:  # pylint: disable=broad-exception-caught
        logging.error(
            f"Failed to get attribute '{attr_name_converted}' from '{prim_path}'."
        )
        return -1
    return 0


def _update_height_to_ue_z_translate(
    stage: Usd.Stage, scenario: Usd.Prim, attr_name: str
) -> int:
    """Use ue height in /Scenario to update UE's height and z translate."""
    logging.debug("Updating UE's height and z translate from /Scenario setup")
    height_attr: Usd.Attribute = scenario.GetAttribute(attr_name)
    height_meters = height_attr.Get()
    stage_unit = UsdGeom.GetStageMetersPerUnit(stage)
    new_height = height_meters / stage_unit

    ues_prim = stage.GetPrimAtPath("/UEs")
    if not ues_prim.IsValid():
        logging.error("Did not find '/UEs' prim in stage during updating UE's height.")
        return -1

    for ue_prim in ues_prim.GetChildren():
        capsule = UsdGeom.Capsule(ue_prim)
        try:
            previous_height = capsule.GetHeightAttr().Get()
            translate = ue_prim.GetAttribute("xformOp:translate").Get(0.0)

            # Prevent UE from floating above or being buried into the ground due to new height
            z_offset = (new_height - previous_height) / 2.0
            if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:
                new_translate = Gf.Vec3d(
                    translate[0], translate[1] + z_offset, translate[2]
                )
            else:
                new_translate = Gf.Vec3d(
                    translate[0], translate[1], translate[2] + z_offset
                )
            ue_prim.GetAttribute("xformOp:translate").Set(new_translate, 0.0)
            capsule.GetHeightAttr().Set(new_height)
        except (AttributeError, RuntimeError, TypeError, ValueError) as e:
            logging.error(
                f"Failed to update '{ue_prim.GetPath()}' from /Scenario: {e}. "
                "Please make sure UE is a capsule with attributes 'height' and 'xformOp:translate'."
            )
            return -1
    return 0


def _update_radius_to_ue_z_translate(
    stage: Usd.Stage, scenario: Usd.Prim, attr_name: str
) -> int:
    """Use ue radius in /Scenario to update UE's radius and z translate."""
    logging.debug("Updating UE's radius and z translate from /Scenario setup")
    sphere_radius_attr: Usd.Attribute = scenario.GetAttribute(attr_name)
    radius_meters = sphere_radius_attr.Get()
    stage_unit = UsdGeom.GetStageMetersPerUnit(stage)
    new_radius = radius_meters / stage_unit

    ues_prim = stage.GetPrimAtPath("/UEs")
    if not ues_prim.IsValid():
        logging.error("Did not find '/UEs' prim in stage during updating UE's radius.")
        return -1

    for ue_prim in ues_prim.GetChildren():
        capsule = UsdGeom.Capsule(ue_prim)
        try:
            previous_radius = capsule.GetRadiusAttr().Get()
            translate = ue_prim.GetAttribute("xformOp:translate").Get(0.0)

            # Prevent UE from floating above or being buried into the ground due to new radius
            z_offset = new_radius - previous_radius
            if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:
                new_translate = Gf.Vec3d(
                    translate[0], translate[1] + z_offset, translate[2]
                )
            else:
                new_translate = Gf.Vec3d(
                    translate[0], translate[1], translate[2] + z_offset
                )
            ue_prim.GetAttribute("xformOp:translate").Set(new_translate, 0.0)
            capsule.GetRadiusAttr().Set(new_radius)

        except (AttributeError, RuntimeError, TypeError, ValueError) as e:
            logging.error(
                f"Failed to update radius and z translate from /Scenario for "
                f"{ue_prim.GetPath()}: {e}. "
                "Please make sure UE is a capsule with attributes 'radius' and 'xformOp:translate'."
            )
            return -1

    return 0


def update_ue_ru_from_scenario(
    stage: Usd.Stage, attr_name_list: Optional[List[str]] = None
) -> int:
    """Update UEs/RUs to be consistent with the settings in /Scenario.

    Args:
        stage: The USD stage to read from
        attr_name_list: List of attributes to update. Default is all attributes.

    Returns:
        int: 0 on success, -1 on failure
    """
    if attr_name_list is None:
        attr_name_list = [
            "sim:ue:height",
            "sim:ue:radius",
            "sim:gnb:panel_type",
            "sim:ue:panel_type",
        ]
    scenario = stage.GetPrimAtPath("/Scenario")

    if scenario.IsValid():
        for attr_name in attr_name_list:
            ret = 0
            if attr_name == "sim:ue:height":
                ret = _update_height_to_ue_z_translate(stage, scenario, attr_name)
            elif attr_name == "sim:ue:radius":
                ret = _update_radius_to_ue_z_translate(stage, scenario, attr_name)
            elif attr_name in ["sim:gnb:panel_type", "sim:ue:panel_type"]:
                ret = _update_panel_type_to_ru_ue(stage, scenario, attr_name)
            else:
                pass
            if ret != 0:
                logging.error(f"Failed to update {attr_name} from /Scenario")
                return -1
    else:
        logging.error(
            "No '/Scenario' found in the stage, "
            "'/Scenario' is required for a valid simulation, "
            "please check the database content"
        )
        return -1

    return 0


def read_enable_dynamic_scattering(stage: Usd.Stage) -> bool:
    """Read enable dynamic scattering flag from stage."""
    node = stage.GetPrimAtPath(Sdf.Path("/Scenario"))
    if not node:
        logging.error("Did not find /Scenario prim in stage.")
        return False

    ret: bool = read_prim_with_default(node, "sim:enable_dynamic_scattering", bool)
    return ret


def _is_urban_mobility_config_valid(scenario_prim: Usd.Prim) -> bool:
    """Check if the urban mobility configuration is valid."""
    enable_urban_mobility_attr = scenario_prim.GetAttribute("um:enable_urban_mobility")
    enable_enable_dynamic_scattering = scenario_prim.GetAttribute(
        "sim:enable_dynamic_scattering"
    )
    num_vehicles = scenario_prim.GetAttribute("um:num_vehicles")

    if enable_enable_dynamic_scattering.IsValid():
        if enable_enable_dynamic_scattering.Get() and (
            not enable_urban_mobility_attr.IsValid()
            or not enable_urban_mobility_attr.Get()
        ):
            logging.error(
                "'um:enable_urban_mobility' is required for'sim:enable_dynamic_scattering'."
            )
            return False

    if num_vehicles.IsValid():
        if num_vehicles.Get() and (
            not enable_enable_dynamic_scattering.IsValid()
            or not enable_enable_dynamic_scattering.Get()
        ):
            logging.error(
                "'sim:enable_dynamic_scattering' is required for 'um:num_vehicles'."
            )
            return False

    return True


def _validate_sim_num_users(scenario_prim: Usd.Prim) -> int:
    """Set 'sim:num_users' as 'sim:num_procedural_ues' + num_manual_ues."""
    stage = scenario_prim.GetStage()
    num_procedural_ues = get_or_create_attribute_from_prim(
        scenario_prim, "sim:num_procedural_ues", int
    )
    num_users = get_or_create_attribute_from_prim(scenario_prim, "sim:num_users", int)

    try:
        manual_ues = [
            prim
            for prim in stage.GetPrimAtPath("/UEs").GetChildren()
            if prim.GetAttribute("aerial:ue:manual").Get()
        ]
        n_manual_ues = len(manual_ues)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"'/UEs' prim is not valid: {e}")
        return -1

    num_users.Set(num_procedural_ues.Get() + n_manual_ues)
    return 0


def _validate_mobility_params(  # noqa: C901 # pylint: disable=too-many-return-statements
    scenario_prim: Usd.Prim,
) -> int:
    try:
        sim_mode = scenario_prim.GetAttribute("sim:simulation_mode").Get()
        if sim_mode == 1:
            logging.info(
                "'sim:simulation_mode' is 1, using slot/symbol mode."
                "setting 'sim:duration' to 0, 'sim:interval' to 0"
            )
            if set_attr(scenario_prim.GetAttribute("sim:duration"), 0) != 0:
                logging.error("Failed to set 'sim:duration' to 0")
                return -1
            if set_attr(scenario_prim.GetAttribute("sim:interval"), 0) != 0:
                logging.error("Failed to set 'sim:interval' to 0")
                return -1
        else:
            logging.info(
                "'sim:simulation_mode' is 0, using duration/interval mode."
                "setting 'sim:slots_per_batch' to 0, 'sim:samples_per_slot' to 1"
            )
            if set_attr(scenario_prim.GetAttribute("sim:slots_per_batch"), 0) != 0:
                logging.error("Failed to set 'sim:slots_per_batch' to 0")
                return -1
            if set_attr(scenario_prim.GetAttribute("sim:samples_per_slot"), 1) != 0:
                logging.error("Failed to set 'sim:samples_per_slot' to 1")
                return -1
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to read attributes in /Scenario: {e}")
        return -1

    return 0


def is_scenario_valid(stage: Usd.Stage) -> bool:
    """Check if the scenario is valid."""
    logging.debug("Checking if scenario is valid...")
    scenario_prim = stage.GetPrimAtPath("/Scenario")
    if not scenario_prim.IsValid():
        logging.error("'/Scenario' prim is not valid.")
        return False

    if not _is_urban_mobility_config_valid(scenario_prim):
        logging.error("Urban mobility configuration is not valid.")
        return False

    if _validate_sim_num_users(scenario_prim) != 0:
        logging.error("Failed to validate number of users.")
        return False

    if _validate_mobility_params(scenario_prim) != 0:
        logging.error("Failed to validate mobility parameters.")
        return False

    return True


SCENARIO_PRIM_CONTAINER = PrimContainer(
    type="Scenario",
    attrs={
        "pathViz:enableTemperatureColor": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Bool,
            default_value=True,
            doc="Indicates whether the rays need to be colored based on their power.",
        ),
        "pathViz:maxDynamicRangeDB": PrimAttrContainer(
            type=Sdf.ValueTypeNames.UInt,
            default_value=200,
            doc="The power range (dB) that should be considered for the visualization of the rays.",
        ),
        "pathViz:maxNumPaths": PrimAttrContainer(
            type=Sdf.ValueTypeNames.UInt,
            default_value=1000,
            doc="The number of visualized rays per RU-UE pair.",
        ),
        "pathViz:raysSparsity": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1,
            doc="Controls the number of time steps to skip loading ray paths from the database.",
        ),
        "pathViz:raysWidth": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=8.0,
            doc="The diameter of the ray curve on the map.",
        ),
        "sim:batches": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1,
            doc="The number of UE redrop events during the simulation.",
        ),
        "sim:channel_model_3gpp:enabled": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Bool,
            default_value=False,
            doc="Enables the 3GPP channel model for the simulation.",
        ),
        "sim:channel_model_3gpp:intersite_distance_m": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=200.0,
            doc="The distance between the centers of two adjacent hexagonal cells.",
        ),
        "sim:channel_model_3gpp:min_ru_ue_distance_m": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=10.0,
            doc="The minimum distance between a RU and a UE.",
        ),
        "sim:channel_model_3gpp:num_cells": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1,
            doc="The number of hexagonal cells to be generated in the simulation.",
        ),
        "sim:channel_model_3gpp:o2i_building_penetration": PrimAttrContainer(
            type=Sdf.ValueTypeNames.String,
            default_value="Low Loss",
            doc="The loss of signal strength that occurs when a wireless signal "
            "travels from an outdoor environment into an indoor space.",
        ),
        "sim:channel_model_3gpp:o2i_car_penetration": PrimAttrContainer(
            type=Sdf.ValueTypeNames.String,
            default_value="Basic Loss",
            doc="The loss of signal strength that occurs when a wireless signal "
            "travels from an outdoor environment into a car.",
        ),
        "sim:channel_model_3gpp:path_loss_equation": PrimAttrContainer(
            type=Sdf.ValueTypeNames.String,
            default_value="Standard",
            doc="Defines how the strength of a radio signal decreases over distance.",
        ),
        "sim:channel_model_3gpp:path_loss_shadowing_enabled": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Bool,
            default_value=True,
            doc="Enable random variation in received signal power.",
        ),
        "sim:channel_model_3gpp:scenario": PrimAttrContainer(
            type=Sdf.ValueTypeNames.String,
            default_value="UMi - Street Canyon",
            doc="The scenario for the channel model calibration.",
        ),
        "sim:duration": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=1.0,
            doc="Duration of the simulation in seconds.",
        ),
        "sim:em:diffuse_type": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1,
            doc="Indicates how a surface scatters light.",
        ),
        "sim:em:vram_budget_bytes": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int64,
            default_value=0,
            doc="The amount of GPU memory, in bytes, the EM solver plans its "
            "trace passes to fit into; 0 lets it size them itself.",
        ),
        "sim:em:fast_mode": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Bool,
            default_value=True,
            doc="Indicates whether the EM solver derives the per-antenna-pair "
            "records from paths traced to the receiver centres (the default) "
            "instead of tracing every antenna pair.",
        ),
        "sim:em:edge_capsule_radius_cm": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=200.0,
            doc="The radius of the detector cylinder around every diffracting "
            "edge chain, in centimeters.",
        ),
        "sim:em:edge_capsule_radius_max_cm": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=500.0,
            doc="The largest radius that detector cylinder may reach as it "
            "grows with range, in centimeters; 0 keeps the fixed radius.",
        ),
        "sim:em:edge_min_dihedral_deg": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=5.0,
            doc="The smallest angle between two faces, in degrees, that makes "
            "their shared edge a diffracting edge.",
        ),
        "sim:em:interactions": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=5,
            doc="The total number of admissible scattering events along any of the traced rays.",
        ),
        "sim:em:max_num_paths_per_ant_pair": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1000,
            doc="The maximum number of strongest paths retained per RU-UE antenna pair.",
        ),
        "sim:em:truncation_policy": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=2,
            doc="The order in which candidate paths are admitted when the "
            "per-antenna-pair cap binds; 2, strongest power, is the "
            "solver's own default.",
        ),
        "sim:em:rx_sphere_radius_max_cm": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=500.0,
            doc="The largest radius the receiver detector may reach as it "
            "grows with range, in centimeters; 0 keeps the fixed sphere.",
        ),
        "sim:em:aimed_los_rays": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1,
            doc="Whether one line-of-sight probe per receiver is cast beside "
            "the ray lattice.",
        ),
        "sim:em:relaunch_election": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1,
            doc="Whether one exact relaunch is solved per discovered "
            "interaction chain and receiver instead of one per crossing.",
        ),
        "sim:em:scatter_first_reflections": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1,
            doc="How many specular reflections may follow the diffuse "
            "scatter that starts a chain; 0 leaves the class out.",
        ),
        "sim:em:building_contact_tol_cm": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=20.0,
            doc="The distance, in centimeters, within which two building "
            "surfaces are read as touching; 0 turns the guard off.",
        ),
        "sim:em:building_inside_guard": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=2,
            doc="What a ray that crossed a wall does with the faces of "
            "other buildings until it leaves the one it entered.",
        ),
        "sim:em:keller_exact_children": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1,
            doc="Whether the exact diffraction paths toward the receivers are "
            "solved at every diffraction record beside the sampled fan.",
        ),
        "sim:em:diffraction_coefficient": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=1,
            doc="The wedge diffraction coefficient of every diffraction "
            "record; 1, exact weights, is the solver's own default.",
        ),
        "sim:em:diffuse_after_reflections": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=-1,
            doc="How many specular reflections may come before the diffuse "
            "scatter that ends a chain; -1 is any depth.",
        ),
        "sim:em:rays": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=500,
            doc="The number of emitted rays at a given RU.",
        ),
        "sim:em:sphere_radius": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=2.0,
            doc="The radius of the spheres at the UEs' position for ray tracing.",
        ),
        "sim:ue:radius": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=0.5,
            doc="The width of the UE capsule, which will be applied to all UEs in the scene.",
        ),
        "sim:enable_wideband": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Bool,
            default_value=False,
            doc="Indicates whether channel frequency responses are also going to be generated.",
        ),
        "sim:gnb:panel_type": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Token,
            default_value="panel_02",
            doc="The antenna array associated by default to any RU in the simulation.",
        ),
        "sim:interval": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=1.0,
            doc="The sampling period with which the radio environment is to be sampled.",
        ),
        "sim:is_seeded": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Bool,
            default_value=False,
            doc="Indicates whether the random number generators are seeded.",
        ),
        "sim:seed": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=0,
            doc="The seed for the random number generators.",
        ),
        "sim:mobility": PrimAttrContainer(
            type=Sdf.ValueTypeNames.UInt, default_value=0, doc=""
        ),
        "sim:num_procedural_ues": PrimAttrContainer(
            type=Sdf.ValueTypeNames.UInt,
            default_value=0,
            doc="The number of procedural UEs that will be present during the simulation.",
        ),
        "sim:num_users": PrimAttrContainer(
            type=Sdf.ValueTypeNames.UInt, default_value=0, doc=""
        ),
        "sim:pause": PrimAttrContainer(
            type=Sdf.ValueTypeNames.UInt, default_value=0, doc=""
        ),
        "sim:perc_indoor_procedural_ues": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=0.0,
            doc="The percentage of indoor procedural UEs.",
        ),
        "sim:play": PrimAttrContainer(
            type=Sdf.ValueTypeNames.UInt, default_value=0, doc=""
        ),
        "sim:samples_per_slot": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=0,
            doc="The number of samples to consider in a given slot.",
        ),
        "sim:simulation_mode": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=0,
            doc="0 for duration/interval mode, 1 for slot/symbol mode",
        ),
        "sim:slots_per_batch": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=0,
            doc="The number of slots to simulate for every batch in the simulation.",
        ),
        "sim:stop": PrimAttrContainer(
            type=Sdf.ValueTypeNames.UInt, default_value=1, doc=""
        ),
        "sim:ue:batch_drop_radius": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=10.0,
            doc="",
        ),
        "sim:ue:height": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=1.5,
            doc="The height of the UE capsule.",
        ),
        "sim:ue:panel_type": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Token,
            default_value="panel_01",
            doc="The antenna array associated by default to any UE in the simulation.",
        ),
        "sim:ueMaxSpeed": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=2.5,
            doc="The maximum speed of the UEs in the simulation.",
        ),
        "sim:ueMinSpeed": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Float,
            default_value=1.5,
            doc="The minimum speed of the UEs during the simulation.",
        ),
        "sim:enable_dynamic_scattering": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Bool,
            default_value=False,
            doc="Enables dynamic scattering.",
        ),
        "um:enable_urban_mobility": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Bool,
            default_value=False,
            doc="Enables geospatially informed mobility instead of a procedural mobility model.",
        ),
        "um:num_vehicles": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=0,
            doc="Max Number of Vehicles",
        ),
        "sim:ue:gpx_file_paths": PrimAttrContainer(
            type=Sdf.ValueTypeNames.StringArray,
            default_value=[],
            doc="The GPX file paths to be used for the UEs' mobility.",
        ),
        "update_id": PrimAttrContainer(
            type=Sdf.ValueTypeNames.Int,
            default_value=0,
            doc="The random sequence number for live session sync.",
        ),
    },
)

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Material prim definitions for YAML-first workflow."""

import logging
from typing import Dict, List, Set, cast, TypeVar, Type
from pydantic import Field
from aodt.fetcher.sim_config_parser import SimConfigMaterial, UpdateId
from aodt.fetcher.prim_base import (
    PrimBase,
    create_prim_from_dict,
    update_prims_from_update_groups,
)
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.stage.gis_reader import load_json_file


class MaterialPrim(PrimBase):  # type: ignore[explicit-any]
    """Material configuration."""

    id: int = Field(
        default=0,
        ge=0,
        description="Identification number for the material",
    )
    k_xpol: float = Field(
        default=0.1, ge=0.0, le=1.0, description="Scattering Cross-/Col-pol Power Ratio"
    )


class BldgMaterial(MaterialPrim):  # type: ignore[explicit-any]
    """Building material."""

    a: float = Field(default=5.24, description="ITU-R P2040 a parameter")
    b: float = Field(default=0.0, description="ITU-R P2040 b parameter")
    c: float = Field(default=0.0462, description="ITU-R P2040 c parameter")
    d: float = Field(default=0.7822, description="ITU-R P2040 d parameter")
    exponent_alpha_i: int = Field(
        default=10, description="Backward Scattering Lobe Exponent"
    )
    exponent_alpha_r: int = Field(
        default=10, description="Forward Scattering Lobe Exponent"
    )
    lambda_r: float = Field(
        default=1.0, description="Forward Scattering Lobe/Total Power Ratio"
    )
    roughness_rms: float = Field(default=0.01, description="RMS Roughness")
    scattering_coeff: float = Field(default=0.0, description="Scattering Coefficient")
    thickness: float = Field(default=0.25, ge=0.001, le=1000.0, description="Thickness")


class VegetationMaterial(MaterialPrim):  # type: ignore[explicit-any]
    """Vegetation material."""

    A: float = Field(default=0.25, description="ITU-R P.833-10 A")
    B: float = Field(default=0.39, description="ITU-R P.833-10 B")
    C: float = Field(default=0.25, description="ITU-R P.833-10 C")
    E: float = Field(default=0.01, description="ITU-R P.833-10 E")
    G: float = Field(default=0.05, description="ITU-R P.833-10 G")
    scattering_power_factor: float = Field(
        default=0.75, description="Scattering Power Factor"
    )


class MaterialContainer(PrimBase):  # type: ignore[explicit-any]
    """Container for materials.

    - assignments: <GlobalHash, MaterialName> mapping.
    """

    assignments: Dict[int, int] = Field(default_factory=dict)


class BldgMaterialContainer(MaterialContainer):  # type: ignore[explicit-any]
    """Container for building materials."""

    materials: Dict[str, BldgMaterial] = Field(default_factory=dict)


class VegetationMaterialContainer(MaterialContainer):  # type: ignore[explicit-any]
    """Container for vegetation materials."""

    materials: Dict[str, VegetationMaterial] = Field(default_factory=dict)


T = TypeVar("T", bound=MaterialPrim)
M = TypeVar("M", bound=MaterialContainer)


def _load_materials_from_asset(
    cls: Type[T], asset: str, id_start: int
) -> Result[Dict[str, T]]:
    try:
        raw_materials = load_json_file(asset)
        if not raw_materials:
            logging.error(f"Failed to load materials from asset: {asset}")
            return Failure(-1)

        if not isinstance(raw_materials, dict):
            logging.error(f"Raw materials is not a dictionary: {raw_materials}")
            return Failure(-1)

        idx = id_start  # to assign unique ids to the materials across multiple assets

        materials: Dict[str, T] = {}
        for name, data in raw_materials.items():
            match create_prim_from_dict(cls, data):
                case Success(value=material_prim):
                    material_prim.id = idx
                    materials[name] = material_prim
                    idx += 1
                case Failure(code=c):
                    logging.error(
                        f"Failed to create {cls.__name__} for material '{name}': {c}"
                    )
                    return Failure(-1)

        return Success(materials)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to load materials from asset: {e}")
        return Failure(-1)


def _merge_definitions(
    materials_all: Dict[str, T],
    new_materials: Dict[str, T],
    asset: str,
    section: str,
) -> None:
    """Merge one definition file into the materials loaded before it.

    Ids are positions in load order. A name no earlier file defines takes the
    next id, so without a reused name the ids are exactly the positions they
    always were. A name an earlier file already defines is replaced by this
    file's definition and keeps the earlier id: the ids stay unique and run
    from 0 to the number of materials minus one, and an assignment that names
    the material gets the later definition. This is the rule the calibration
    merge states for the files it lists last ("the calibrated file, listed
    last, wins where they overlap"): a second vegetation calibration names its
    materials after the same vegetation hashes as the first.

    Args:
        materials_all: Materials loaded so far by name, updated in place.
        new_materials: The materials of one file, in file order.
        asset: The file, used in the log line.
        section: Name of the YAML section, used in the log line.
    """
    redefined: List[str] = []
    for name, material in new_materials.items():
        earlier = materials_all.get(name)
        if earlier is None:
            material.id = len(materials_all)
        else:
            material.id = earlier.id
            redefined.append(name)
        materials_all[name] = material
    if redefined:
        logging.info(
            f"{section} definition file {asset} redefines {len(redefined)} "
            f"material(s) of an earlier file, each under its earlier id: "
            f"{', '.join(redefined)}."
        )


def _read_material_assignments(
    material_cfg: SimConfigMaterial,
    materials: Dict[str, T],
    section: str = "sim.Materials",
) -> Result[Dict[int, int]]:
    """Read the assignment files listed in ``calibration.assignment``.

    Each file is a JSON object ``{"<GlobalSurfaceHash>": "<material name>"}``.
    A name must be one of the loaded materials (the ``default`` file or a
    ``calibration.definition`` file); an unknown name is an error. The files
    are applied in list order, so for a hash present in several files the
    later file wins. With a single file the result is that file's mapping.

    Args:
        material_cfg: The ``sim.Materials`` or ``sim.VegetationMaterials`` section.
        materials: Loaded materials by name; ids are their positions in load order.
        section: Name of the YAML section, used in the log line.

    Returns:
        Success with the mapping hash -> material id, Failure on an unreadable
        file or an unknown material name.
    """
    try:
        assignment: Dict[int, int] = {}
        overridden: Set[int] = set()
        file_summaries: List[str] = []

        for assignment_json in material_cfg.calibration.assignment:
            assignments = load_json_file(assignment_json)
            if not isinstance(assignments, dict):
                logging.error(
                    f"Failed to load assignments from asset: {assignment_json}"
                )
                return Failure(-1)
            file_assignment: Dict[int, int] = {}
            for tri_hash, material_name in assignments.items():
                if material_name not in materials:
                    logging.error(
                        f"Assignment {tri_hash} in {assignment_json} "
                        f"references unknown material '{material_name}'."
                    )
                    return Failure(-1)
                file_assignment[int(tri_hash)] = materials[material_name].id
            # A hash set by an earlier file and set again here: this file wins.
            overridden.update(file_assignment.keys() & assignment.keys())
            assignment.update(file_assignment)
            file_summaries.append(f"{assignment_json} ({len(file_assignment)} entries)")

        if file_summaries:
            logging.info(
                f"{section} assignment files, applied in list order "
                f"(a later file wins for a hash it shares with an earlier one): "
                f"{'; '.join(file_summaries)}. "
                f"Hashes overridden by a later file: {len(overridden)}, "
                f"hashes assigned: {len(assignment)}."
            )
        return Success(assignment)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to read material assignments: {e}")
        return Failure(-1)


def create_material_prim_dict(
    material_cfg: SimConfigMaterial,
    material_cls: Type[T],
    material_container_cls: Type[M],
) -> Result[M]:
    """Create a dictionary of MaterialPrim from a list of SimConfigMaterial.

    The ``default`` file is loaded first, then the ``calibration.definition``
    files in list order. A material's id is its position in that load order.
    A name that a later file defines again replaces the earlier definition
    and keeps the earlier id (see ``_merge_definitions``), so the ids stay
    unique whatever the files share.
    """
    try:
        materials_all: Dict[str, T] = {}
        section = (
            "sim.VegetationMaterials"
            if issubclass(material_cls, VegetationMaterial)
            else "sim.Materials"
        )

        for asset in [material_cfg.default] + material_cfg.calibration.definition:
            match _load_materials_from_asset(
                material_cls, asset, id_start=len(materials_all)
            ):
                case Success(value=new_materials):
                    _merge_definitions(materials_all, new_materials, asset, section)
                case Failure(code=_):
                    logging.error(f"Failed to load materials from asset '{asset}'")
                    return Failure(-1)

        update_res = update_prims_from_update_groups(
            cast(Dict[UpdateId, T], materials_all),
            material_cfg.update,
        )
        match update_res:
            case Success(value=None):
                pass
            case Failure(code=c):
                return Failure(c)

        match _read_material_assignments(material_cfg, materials_all, section):
            case Success(value=assignment):
                return Success(
                    material_container_cls(
                        materials=materials_all, assignments=assignment
                    )
                )
            case Failure(code=c):
                return Failure(c)

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to create MaterialPrimDict: {e}")
        return Failure(-1)

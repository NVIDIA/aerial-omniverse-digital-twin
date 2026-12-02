# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AODT material builder for PlaySimContext."""

from typing import Dict
import logging

from aodt.fetcher.material_prim import BldgMaterial, VegetationMaterial
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.emsolver import (  # type: ignore[attr-defined]
    EMMaterial,
    MaterialMap,
    EMVegetationMaterial_ITUR,
    VegetationMaterialITURMap,
)


def build_material_map(material_prims: Dict[str, BldgMaterial]) -> Result[MaterialMap]:
    """Build a MaterialMap from a dict of BldgMaterial."""
    material_dict = MaterialMap()
    id_name_map: Dict[int, str] = {}
    cnt_materials = 0

    for material_name, material_prim in material_prims.items():
        if material_prim.scattering_coeff < 0:
            logging.error(f"Material {material_name} has negative parameters.")
            return Failure(-1)

        if material_prim.id in id_name_map:
            logging.error(
                f"Material {material_name} and {id_name_map[material_prim.id]} "
                f"have the same id: {material_prim.id}."
            )
            return Failure(-1)

        id_name_map[material_prim.id] = material_name

        em_material = EMMaterial(
            a=material_prim.a,
            b=material_prim.b,
            c=material_prim.c,
            d=material_prim.d,
            roughness_rms=float(material_prim.roughness_rms),
            k_xpol=float(material_prim.k_xpol),
            scattering_coeff=float(material_prim.scattering_coeff),
            exponent_alpha_R=int(material_prim.exponent_alpha_r),
            exponent_alpha_I=int(material_prim.exponent_alpha_i),
            lambda_R=float(material_prim.lambda_r),
            thickness_m=float(material_prim.thickness),
        )

        # The material ids must be unique so only insert if not already there
        if material_name not in material_dict:
            material_dict[material_name] = (material_prim.id, em_material)
            cnt_materials += 1

    logging.debug(f"Found {cnt_materials} unique materials")
    return Success(material_dict)


def build_vegetation_material_map(
    material_prims: Dict[str, VegetationMaterial],
) -> Result[VegetationMaterialITURMap]:
    """Build a VegetationMaterialITURMap from a dict of VegetationMaterial."""
    material_dict = VegetationMaterialITURMap()
    id_name_map: Dict[int, str] = {}
    cnt_vegetation_materials = 0

    for material_name, material_prim in material_prims.items():
        if material_prim.scattering_power_factor < 0 or material_prim.k_xpol < 0:
            logging.error(
                f"Vegetation material {material_name} has negative parameters."
            )
            return Failure(-1)

        if material_prim.id in id_name_map:
            logging.error(
                f"Vegetation material {material_name} and {id_name_map[material_prim.id]} "
                f"have the same id: {material_prim.id}."
            )
            return Failure(-1)

        id_name_map[material_prim.id] = material_name

        em_material = EMVegetationMaterial_ITUR(
            A=material_prim.A,
            B=material_prim.B,
            C=material_prim.C,
            E=material_prim.E,
            G=material_prim.G,
            scattering_power_factor=float(material_prim.scattering_power_factor),
            k_xpol=float(material_prim.k_xpol),
        )

        # The material ids must be unique so only insert if not already there
        if material_name not in material_dict:
            material_dict[material_name] = (material_prim.id, em_material)
            cnt_vegetation_materials += 1

    logging.debug(f"Found {cnt_vegetation_materials} unique vegetation materials")
    return Success(material_dict)

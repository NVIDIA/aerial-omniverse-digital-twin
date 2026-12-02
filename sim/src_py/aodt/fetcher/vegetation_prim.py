# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Handler for vegetation prim from parsing SimConfigContainer."""

import logging
from typing import List
from pydantic import Field, BaseModel
from pxr import Usd
from aodt.fetcher.prim_base import (
    PrimBase,
    create_prim_from_asset_file,
    UsdGeometryDescription,
    resolve_geometry_path,
)
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.fetcher.sim_config_parser import SimConfigGis
from aodt.stage.gis_reader import (
    ConfigVegContainer,
    import_geojson,
    add_veg_to_stage,
)


class VegetationRFProperties(BaseModel):  # type: ignore[explicit-any]
    """RF properties for vegetation."""

    aerial_rf_mesh: bool = Field(default=True)
    aerial_rf_diffuse: bool = Field(default=True)
    aerial_rf_ds: float = Field(default=4.0)
    aerial_rf_transmission: bool = Field(default=True)


class VegetationMaterials(BaseModel):  # type: ignore[explicit-any]
    """Material configuration for vegetation."""

    material_tag: List[int] = Field(default_factory=list)
    surface_tag: List[int] = Field(default_factory=list)


class VegetationPrim(PrimBase):  # type: ignore[explicit-any]
    """Vegetation configuration."""

    name: str = Field(default="")
    type: str = Field(default="vegetation")
    geometry: UsdGeometryDescription = Field(default_factory=UsdGeometryDescription)
    rf_properties: VegetationRFProperties = Field(
        default_factory=VegetationRFProperties
    )
    materials: VegetationMaterials = Field(default_factory=VegetationMaterials)


# pylint: disable-next=too-many-return-statements
def deploy_vegetation(stage: Usd.Stage, gis_cfg: SimConfigGis) -> Result[None]:
    """Deploy the vegetation to the stage."""
    veg_config = gis_cfg.vegetation
    if not veg_config.active:
        logging.warning("Vegetation is not active, skipping deployment")
        return Success(None)

    if len(veg_config.vegetation_asset_path) != 1:
        n_asset_paths = len(veg_config.vegetation_asset_path)
        logging.error(
            f"Only one vegetation asset path is supported, {n_asset_paths} paths provided."
        )
        return Failure(-1)

    veg_asset = veg_config.vegetation_asset_path[0]
    try:
        match create_prim_from_asset_file(VegetationPrim, veg_asset):
            case Success(value=veg_prim):
                pass
            case Failure(code=c):
                return Failure(c)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to import vegetation asset from {veg_asset}: {e}")
        return Failure(-1)

    config_veg_container = ConfigVegContainer(
        geojson=gis_cfg.vegetation.geojson,
        vegetation_asset_path=[
            resolve_geometry_path(veg_asset, veg_prim.geometry.asset)
        ],
        tree_instancer=gis_cfg.vegetation.tree_instancer,
        active=gis_cfg.vegetation.active,
    )
    if import_geojson(config_veg_container) != 0:
        return Failure(-1)

    rf_properties = {
        "AerialRFMesh": veg_prim.rf_properties.aerial_rf_mesh,
        "AerialRFDiffuse": veg_prim.rf_properties.aerial_rf_diffuse,
        "AerialRFdS": veg_prim.rf_properties.aerial_rf_ds,
        "AerialRFTransmission": veg_prim.rf_properties.aerial_rf_transmission,
    }
    if add_veg_to_stage(stage, config_veg_container, rf_properties) != 0:
        return Failure(-1)

    return Success(None)

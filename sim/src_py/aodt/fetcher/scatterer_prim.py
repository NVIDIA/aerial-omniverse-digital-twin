# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Handler for AODT Scatterer from parsing SimConfigContainer."""

from typing import List
import logging
from pydantic import Field, BaseModel
from aodt.fetcher.sim_config_parser import SimConfigBase
from aodt.fetcher.prim_base import (
    PrimBase,
    create_prim_from_asset_file,
    UsdGeometryDescription,
    resolve_geometry_path,
)
from aodt.utils.return_wrapper import Result, Success, Failure


class ScattererRFProperties(BaseModel):  # type: ignore[explicit-any]
    """RF properties for scatterer."""

    aerial_rf_mesh: bool = Field(default=True)
    aerial_rf_diffuse: bool = Field(default=True)
    aerial_rf_ds: float = Field(default=0.4)


class ScattererMaterials(BaseModel):  # type: ignore[explicit-any]
    """Material configuration for scatterer."""

    material_tag: List[int] = Field(default_factory=list)
    surface_tag: List[int] = Field(default_factory=list)


class ScattererPrim(PrimBase):  # type: ignore[explicit-any]
    """Scatterer configuration."""

    name: str = Field(default="")
    type: str = Field(default="vehicle")
    geometry: UsdGeometryDescription = Field(default_factory=UsdGeometryDescription)
    rf_properties: ScattererRFProperties = Field(default_factory=ScattererRFProperties)
    materials: ScattererMaterials = Field(default_factory=ScattererMaterials)


def build_scatterer_prim_template(
    scatterer_cfg: SimConfigBase,
) -> Result[ScattererPrim]:
    """Build a scatterer prim template from a scatterer configuration."""
    try:
        match create_prim_from_asset_file(ScattererPrim, scatterer_cfg.default):
            case Success(value=scatterer_prim):
                pass
            case Failure(code=c):
                return Failure(c)
        scatterer_prim.geometry.asset = resolve_geometry_path(
            scatterer_cfg.default, scatterer_prim.geometry.asset
        )
        return Success(scatterer_prim)

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to build scatterer prim template: {e}")
        return Failure(-1)

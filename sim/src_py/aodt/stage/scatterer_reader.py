# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scatterer stage read functionality."""

from typing import List, Tuple, Dict, Union, TypeAlias
import logging
import numpy as np
from pxr import Usd, UsdGeom, Sdf, Gf, Vt
from aodt.mobility import (  # type: ignore[attr-defined]
    Sample2DVec,
    MobilityState,
    ScattererVec,
)
from aodt.database import DBSettings  # type: ignore[attr-defined]
from aodt.stage.db_reader import (
    AssetInfoContainer,
    get_asset_info,
)


SCATTERER_TYPES_AND_CONFIG: Dict[str, Dict[str, str]] = {
    "vehicles": {
        "asset_path": "",
        "point_instancer_path": "/World/scatterers/vehicles/vehicles_point_instancer",
        "model_name": "car_small",
        "proto_path": "/World/scatterers/vehicles/vehicles_point_instancer/vehicles_proto",
    }
}


ScattererDataValue: TypeAlias = Union[str, float, int]


def _clean_scatterer_data(
    stage: Usd.Stage,
) -> Tuple[Dict[str, Dict[str, ScattererDataValue]], int]:
    """
    Get scatterer_data as a Dict and remove existing scatterer point instancers (if any).

    Does NOT create any new prims or instancers.

    Args:
        stage: USD stage

    Returns:
        Tuple[Dict[str, Dict[str, ScattererDataValue]], int]: Scatterer data
        int: Error code (0 for success, negative for errors)
    """
    scatterer_types = SCATTERER_TYPES_AND_CONFIG
    scatterer_data: Dict[str, Dict[str, ScattererDataValue]] = {}

    # Validate stage
    if not stage:
        logging.error("Invalid stage provided to clean_scatterer_data")
        return {}, -1

    for scatterer_type, scatterer_config in scatterer_types.items():
        try:
            # Use default values for scatterer config
            scatterer_point_instancer_path = scatterer_config["point_instancer_path"]
            scatterer_proto_path = scatterer_config["proto_path"]
            scatterer_point_instancer_prim = stage.GetPrimAtPath(
                scatterer_point_instancer_path
            )

            model_name = scatterer_config.get("model_name", "car_small")
            model_prim_path = f"{scatterer_proto_path}/{model_name}"
            model_prim = stage.GetPrimAtPath(model_prim_path)

            if not model_prim.IsValid():
                logging.warning(
                    f"Model prim not found at {model_prim_path} for scatterer {scatterer_type}"
                )
                continue

            # Safely get attributes with fallback values
            rf_mesh_attr = model_prim.GetAttribute("AerialRFMesh")
            rf_diffuse_attr = model_prim.GetAttribute("AerialRFDiffuse")
            rf_s_attr = model_prim.GetAttribute("AerialRFdS")
            surface_materials_attr = model_prim.GetAttribute("primvars:MaterialTag")
            surface_tags_attr = model_prim.GetAttribute("primvars:SurfaceTag")

            # Store the scatterer data with safe attribute access
            try:
                scatterer_data[scatterer_type] = {
                    "rfMesh": rf_mesh_attr.Get(),
                    "rfDiffuse": rf_diffuse_attr.Get(),
                    "rfS": rf_s_attr.Get(),
                    "surface_materials": surface_materials_attr.Get(),
                    "surface_tags": surface_tags_attr.Get(),
                }
            except Exception as e:  # pylint: disable=broad-exception-caught
                logging.error(f"Error storing scatterer data for {scatterer_type}: {e}")
                return {}, -1

            # Remove the point instancer if it exists
            if scatterer_point_instancer_prim.IsValid():
                stage.RemovePrim(scatterer_point_instancer_path)

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Error processing scatterer {scatterer_type}: {e}")
            return {}, -1

    return scatterer_data, 0


def _verify_asset(stage: Usd.Stage, asset_path: str) -> bool:
    """Verify that the asset exists, can be opened, and contains the required RF attributes."""
    # Required set of attributes and their expected Sdf type names
    required_attrs: dict[str, object] = {
        "AerialRFMesh": Sdf.ValueTypeNames.Bool,
        "AerialRFDiffuse": Sdf.ValueTypeNames.Bool,
        "AerialRFdS": Sdf.ValueTypeNames.Float,
        "primvars:MaterialTag": Sdf.ValueTypeNames.IntArray,
        "primvars:SurfaceTag": Sdf.ValueTypeNames.IntArray,
    }

    if not asset_path:
        logging.error("Empty asset path supplied to verify_asset")
        return False

    asset_prim = stage.GetPrimAtPath(asset_path)
    if not asset_prim.IsValid():
        logging.error(f"Failed to open asset at '{asset_path}' - prim not found")
        return False

    # Check if asset has any children
    children = list(asset_prim.GetChildren())
    if not children:
        logging.error(f"Asset at '{asset_path}' has no children")
        return False

    # Look for mesh prims with required attributes
    for prim in children:
        if prim.IsA(UsdGeom.Mesh):
            all_attrs_exist = all(
                prim.HasAttribute(attr_name) for attr_name in required_attrs
            )
            if all_attrs_exist:
                return True
            logging.error(
                f"Asset at '{asset_path}' is missing one or more required RF attributes"
            )
            return False

    logging.error(
        f"Asset at '{asset_path}' contains no valid mesh prims with required RF attributes"
    )
    return False


def _create_scatterer_point_instancers(
    stage: Usd.Stage, scatterer_data: Dict[str, Dict[str, ScattererDataValue]]
) -> Tuple[List[Usd.Prim], int]:
    """
    Create point instancers for all scatterer types defined in SCATTERER_TYPES_AND_CONFIG.

    Each scatterer type gets its own point instancer with the appropriate asset and configuration.

    Args:
        stage: USD stage
        scatterer_data: Scatterer data

    Returns:
        Tuple[List[Usd.Prim], int]: List of point instancers
        int: Error code (0 for success, negative for errors)
    """
    scatterer_types = SCATTERER_TYPES_AND_CONFIG
    scatterer_instancers: List[Usd.Prim] = []

    if not stage:
        logging.error("Invalid stage provided to create_scatterer_point_instancers")
        return [], -1

    for scatterer, scatterer_config in scatterer_types.items():
        try:
            point_instancer_path = scatterer_config["point_instancer_path"]
            scatterer_proto_path = scatterer_config["proto_path"]

            # Create the instancer and the scatterer proto, removed before in _clean_scatterer_data
            point_instancer_prim = UsdGeom.PointInstancer.Define(
                stage, point_instancer_path
            )
            scatterer_proto_prim = stage.DefinePrim(scatterer_proto_path, "Xform")

            asset_path = scatterer_config["asset_path"]
            if not asset_path:
                logging.error(f"No asset path configured for scatterer {scatterer}")
                return [], -1

            scatterer_proto_prim.GetReferences().ClearReferences()
            scatterer_proto_prim.GetReferences().AddReference(asset_path)

            model_name = scatterer_config.get("model_name", "car_small")
            model_prim_path = f"{scatterer_proto_path}/{model_name}"
            model_prim = stage.OverridePrim(model_prim_path)

            if not _verify_asset(stage, scatterer_proto_path):
                logging.error(f"Invalid scatterer asset at path {scatterer_proto_path}")
                return [], -1

            # Set previously stored attributes or fallback to asset defaults
            scatterer_attrs = scatterer_data.get(scatterer, {})
            rf_mesh = scatterer_attrs.get(
                "rfMesh", model_prim.GetAttribute("AerialRFMesh").Get()
            )
            rf_diffuse = scatterer_attrs.get(
                "rfDiffuse", model_prim.GetAttribute("AerialRFDiffuse").Get()
            )
            rf_s = scatterer_attrs.get(
                "rfS", model_prim.GetAttribute("AerialRFdS").Get()
            )
            mat_tags = scatterer_attrs.get(
                "surface_materials",
                model_prim.GetAttribute("primvars:MaterialTag").Get(),
            )
            surf_tags = scatterer_attrs.get(
                "surface_tags", model_prim.GetAttribute("primvars:SurfaceTag").Get()
            )

            try:
                model_prim.GetAttribute("AerialRFMesh").Set(rf_mesh)
                model_prim.GetAttribute("AerialRFDiffuse").Set(rf_diffuse)
                model_prim.GetAttribute("AerialRFdS").Set(rf_s)
                model_prim.GetAttribute("primvars:MaterialTag").Set(mat_tags)
                model_prim.GetAttribute("primvars:SurfaceTag").Set(surf_tags)
            except Exception as attr_error:  # pylint: disable=broad-exception-caught
                logging.error(
                    f"Failed to set attributes for scatterer {scatterer}: {attr_error}"
                )
                return [], -1

            point_instancer_prim.GetPrototypesRel().SetTargets(
                [scatterer_proto_prim.GetPath()]
            )
            scatterer_instancers.append(point_instancer_prim)

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(
                f"Error creating scatterer point instancer for {scatterer}: {e}"
            )
            return [], -1

    return scatterer_instancers, 0


def create_init_scatterer_prim(stage: Usd.Stage, db: DBSettings) -> int:
    """
    Create the initial scatterer prim for reading mesh.

    Args:
        stage: USD stage
        db: Database settings

    Returns:
        int: Error code (0 for success, negative for errors)
    """
    scatterer_dict = SCATTERER_TYPES_AND_CONFIG
    asset_info_container: AssetInfoContainer = get_asset_info(db)
    vehicle_asset_path = asset_info_container.vehicle_asset_path
    if not vehicle_asset_path:
        logging.error(f"Vehicle asset path not found in db_info of '{db.name}'")
        return -1

    SCATTERER_TYPES_AND_CONFIG["vehicles"]["asset_path"] = vehicle_asset_path

    for _, scatterer_config in scatterer_dict.items():
        # Create the point instancer prim and the scatterer proto prim if they don't exist
        asset_path = vehicle_asset_path
        scatterer_point_instancer_prim_path = scatterer_config["point_instancer_path"]
        scatterer_proto_path = scatterer_config["proto_path"]
        scatterer_proto_prim = stage.GetPrimAtPath(scatterer_proto_path)

        if not scatterer_proto_prim.IsValid():
            UsdGeom.PointInstancer.Define(stage, scatterer_point_instancer_prim_path)
            scatterer_proto_prim = stage.DefinePrim(scatterer_proto_path, "Xform")
            refs = scatterer_proto_prim.GetReferences()
            refs.ClearReferences()
            refs.AddReference(asset_path)

    return 0


# pylint: disable-next=too-many-return-statements, too-many-branches
def deploy_scatterers_to_stage(  # noqa: C901
    mstate: MobilityState, db: DBSettings, stage: Usd.Stage
) -> int:
    """Deploy scatterers to the stage.

    Copied from UI.

    Args:
        mstate: Mobility state
        db: Database settings
        stage: USD stage

    Returns:
        int: Error code (0 for success, negative for errors)
    """
    scatterers: ScattererVec = mstate.mobility_scatterers

    if len(scatterers) == 0:
        logging.info("No scatterers to deploy, skipping scatterer deployment")
        return 0

    if create_init_scatterer_prim(stage, db) != 0:
        logging.error("Failed to create scatterer prim for reading mesh")
        return -1

    all_actor_positions: List[List[List[float]]] = []
    all_actor_orientations: List[List[Gf.Quath]] = []

    scatterer_data, ret = _clean_scatterer_data(stage)
    if ret != 0:
        logging.error("Failed to clean scatterer data")
        return -1

    for (
        scatterer
    ) in scatterers:  # "for route_positions, route_orientations in rows" in UI
        route_positions_batched: List[List[Tuple[float, float, float]]] = []
        route_orientations_batched: List[List[Tuple[float, float, float]]] = []
        batch_samples: Sample2DVec = scatterer.batch_samples
        for sample_per_batch in batch_samples:
            route_positions_batched.append(
                [
                    tuple([sample.point.x, sample.point.y, sample.point.z])
                    for sample in sample_per_batch
                ]
            )
            route_orientations_batched.append(
                [
                    tuple(
                        [
                            sample.orientation.x,
                            sample.orientation.y,
                            sample.orientation.z,
                        ]
                    )
                    for sample in sample_per_batch
                ]
            )

        if not route_positions_batched or not route_orientations_batched:
            logging.error(
                f"Scatterer {scatterer.sID} has no route positions or orientations."
            )
            return -1

        for route_positions, route_orientations in zip(
            route_positions_batched, route_orientations_batched
        ):
            actor_positions = []
            actor_orientations = []

            # Process all batches for this scatterer
            for pos, ori in zip(route_positions, route_orientations):
                # Convert the orientation from the database to a quaternion for the point instancer
                rot = (
                    Gf.Rotation(Gf.Vec3d(1, 0, 0), ori[0])
                    * Gf.Rotation(Gf.Vec3d(0, 1, 0), ori[1])
                    * Gf.Rotation(Gf.Vec3d(0, 0, 1), -ori[2])
                )
                quat = rot.GetQuat()

                actor_positions.append([pos[0], pos[1], pos[2]])
                actor_orientations.append(
                    Gf.Quath(
                        float(quat.GetReal()),
                        float(quat.GetImaginary()[0]),
                        float(quat.GetImaginary()[1]),
                        float(quat.GetImaginary()[2]),
                    )
                )

            all_actor_positions.append(actor_positions)
            all_actor_orientations.append(actor_orientations)

    # Swap axes to make the data compatible with the instancer (timesteps, actors, axes)
    all_actor_positions_array = np.array(all_actor_positions).swapaxes(0, 1)
    all_actor_orientations_array = np.array(all_actor_orientations).swapaxes(0, 1)
    if not all_actor_positions_array.size or not all_actor_orientations_array.size:
        logging.error("Invalid scatterer data - empty arrays")
        return -1

    instancers, ret = _create_scatterer_point_instancers(stage, scatterer_data)
    if ret != 0:
        logging.error("Failed to create scatterer point instancers")
        return -1

    for instancer in instancers:
        for i in range(all_actor_positions_array.shape[0]):
            try:
                # Set the positions, orientations, and proto indices for the instancer
                instancer.GetPositionsAttr().Set(
                    all_actor_positions_array[i].astype(np.float32), float(i)
                )
                instancer.GetOrientationsAttr().Set(
                    Vt.QuathArray(all_actor_orientations_array[i].tolist()), float(i)
                )
                instancer.GetProtoIndicesAttr().Set(
                    [0] * all_actor_positions_array.shape[1], float(i)
                )

            except Exception as e:  # pylint: disable=broad-exception-caught
                logging.error(f"Failed to set instancer attributes at time {i}: {e}")
                del all_actor_positions_array
                del all_actor_orientations_array
                del all_actor_positions
                del all_actor_orientations
                return -1

    # Refresh the point instancers to make sure the scatterers are visible
    scatterer_types = SCATTERER_TYPES_AND_CONFIG
    for _, scatterer_config in scatterer_types.items():
        pi_prim = stage.GetPrimAtPath(scatterer_config["point_instancer_path"])
        pi_prim.SetActive(False)
        pi_prim.SetActive(True)

    return 0

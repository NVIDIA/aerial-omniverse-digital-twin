# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Functionality to read and manipulate stage related to GIS pipeline."""

from dataclasses import dataclass, field, fields
import logging
import json
import math
import os
from typing import (
    Dict,
    Any,
    Tuple,
    List,
    Union,
    get_type_hints,
    get_origin,
    get_args,
    cast,
)
import boto3
from omegaconf import OmegaConf
from pxr import Usd, UsdGeom, Gf, Sdf


@dataclass
class VegPropertyContainer:
    """Vegetation property container per tree."""

    translate_units: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale_factor: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    elevation_meters: float = 0.0
    orientation: float = 0.0
    prototype_name: str = ""
    global_surface_hash: int = 0


@dataclass
class PrototypeTemplate:  # pylint: disable=too-many-instance-attributes
    """Prototype template for the vegetation."""

    prototype_prim_name: str = ""
    prototype_asset_path: str = ""
    trunk_radius_meters: float = 0.0
    trunk_height_meters: float = 0.0
    canopy_radius_meters: float = 0.0
    canopy_height_meters: float = 0.0
    total_height_meters: float = 0.0
    index_in_instancer: int = -1  # -1 means not in any instancer


@dataclass
class TreeInstancerContainer:
    """Tree instancer container per tree instancer.

    Attributes:
        instancer_id: The instancer id. Only 1 Instancer with multiple prototypes.
        prototype_templates: <prototype_template_name, PrototypeTemplate>
        instances: The instances of the instancer.
    """

    instancer_id: str = ""
    prototype_templates: Dict[str, PrototypeTemplate] = field(default_factory=dict)
    instances: List[VegPropertyContainer] = field(default_factory=list)


@dataclass
class ConfigVegContainer:
    """Config container for the Vegetation.

    Attributes:
        geojson: str (optional). The geojson file for the vegetation.
        vegetation_asset_path: List[str] (optional). The paths to the vegetation assets.
        tree_instancer: TreeInstancerContainer (optional). The tree instancer container.
        active: bool (optional). Whether the vegetation is active, by default is False.
    """

    geojson: List[str] = field(default_factory=list)
    vegetation_asset_path: List[str] = field(default_factory=list)
    tree_instancer: TreeInstancerContainer = field(
        default_factory=TreeInstancerContainer
    )
    active: bool = False


@dataclass
class SCGisContainer:
    """Config container SimConfig:GIS.

    Attributes:
        vegetation: ConfigVegContainer. The vegetation configuration.
    """

    vegetation: ConfigVegContainer = field(default_factory=ConfigVegContainer)


@dataclass
class SceneContainer:
    """Config container for the Scene.

    Attributes:
        scene_url: str. The path to the scene file (.usd).
    """

    scene_url: str = ""


def parse_sim_config_gis(  # type: ignore[explicit-any]
    data_gis: Dict[str, Any],
) -> Tuple[SCGisContainer, int]:
    """Parse the 'gis' section in --sim-config."""
    try:
        # Create a configuration object based on the dataclass schema
        schema = OmegaConf.structured(SCGisContainer)
        # Create a configuration object from the dictionary
        dict_conf = OmegaConf.create(data_gis)
        # Merge the dictionary's values into the schema
        # Values from dict_conf will overwrite the defaults in schema
        merged_conf = OmegaConf.merge(schema, dict_conf)
        # Convert the final OmegaConf object into a pure dataclass instance
        final_config = cast(SCGisContainer, OmegaConf.to_object(merged_conf))

        logging.info(f"vegetation imported: {final_config.vegetation.active}")

        return final_config, 0
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error parsing gis section from --sim-config: {e}")
        return SCGisContainer(), -1


def _validate_property_container(vpc: VegPropertyContainer) -> bool:
    """Dynamically validate the fields of a VegPropertyContainer instance."""
    type_hints = get_type_hints(VegPropertyContainer)
    for container_field in fields(VegPropertyContainer):
        name = container_field.name
        expected_type = type_hints[name]
        value = getattr(vpc, name)

        origin = get_origin(expected_type)
        if origin is tuple:  # Handle Tuple[float, float, float]
            args = get_args(expected_type)
            if not isinstance(value, tuple) or len(value) != len(args):
                logging.error(
                    f"'{name}' must be a tuple of length {len(args)}, "
                    f"but got {type(value)} with length {len(value)}"
                )
                return False
            # Check that all elements in the tuple are numbers (int or float)
            if not all(isinstance(item, (int, float)) for item in value):
                logging.error(
                    f"All items in '{name}' must be numbers, "
                    f"but got types {[type(item) for item in value]}"
                )
                return False
        # Handle simple types like float
        elif not isinstance(value, expected_type):
            logging.error(
                f"'{name}' must be of type {expected_type.__name__}, but got {type(value).__name__}"
            )
            return False

    return True


def _parse_veg_feature(  # type: ignore[explicit-any]
    feature: Dict[str, Any],
) -> Tuple[VegPropertyContainer, int]:
    """Parse a single GeoJSON feature to return a VegPropertyContainer and prototype_prim_name.

    Attributes:
        feature: Dict[str, Any]. Data read from geoJSON file.
        return: Tuple[VegPropertyContainer, int]:
            VegPropertyContainer,
            error code -1 if failed, 0 if successful.
    """
    if not feature:
        return VegPropertyContainer(), -1

    properties: Dict[str, Any] = feature.get(  # type: ignore[explicit-any]
        "properties", {}
    )
    try:
        vpc = VegPropertyContainer(
            translate_units=(
                float(properties["x"]),
                float(properties["y"]),
                float(properties["z"]),
            ),
            scale_factor=(
                float(properties["scale_3d"][0]),
                float(properties["scale_3d"][1]),
                float(properties["scale_3d"][2]),
            ),
            elevation_meters=float(properties["elevation_meters"]),
            orientation=float(properties["orientation"]),
            prototype_name=str(properties["prototype_prim"]),
            global_surface_hash=int(properties.get("GlobalSurfaceHash", 0)),
        )
    except KeyError as e:
        logging.error(f"missing key in properties: {e}")
        return VegPropertyContainer(), -1
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"failed to parse properties for feature: {e}")
        return VegPropertyContainer(), -1

    if not _validate_property_container(vpc):
        return VegPropertyContainer(), -1

    return vpc, 0


def _validate_prototype_template(pt: PrototypeTemplate) -> bool:
    """Dynamically validate the fields of a PrototypeTemplate instance."""
    type_hints = get_type_hints(PrototypeTemplate)
    for container_field in fields(PrototypeTemplate):
        name = container_field.name
        expected_type = type_hints[name]
        value = getattr(pt, name)

        is_correct_type = False
        if expected_type is float:
            if isinstance(value, (int, float)):
                is_correct_type = True
        elif isinstance(value, expected_type):
            is_correct_type = True

        if not is_correct_type:
            logging.error(
                f"'{name}' must be of type {expected_type.__name__}, but got {type(value).__name__}"
            )
            return False

    return True


def _parse_prototype_template(
    templates: List[Dict[str, Union[str, int, float]]],
) -> Tuple[Dict[str, PrototypeTemplate], int]:
    """Parse a list of prototype templates into a Dict of PrototypeTemplate.

    Attributes:
        templates: List[Dict[str, Union[str, int, float]]]. Data read from geoJSON file.
        return: Tuple[Dict[str, PrototypeTemplate], int].
            <prototype_template_prim_name, PrototypeTemplate>
            error code: 0 if successful, -1 if not.
    """
    if not templates:
        return {}, -1

    all_prototype_templates: Dict[str, PrototypeTemplate] = (
        {}
    )  # <prototype_template_prim_name, PrototypeTemplate>

    for idx, template in enumerate(templates):
        try:
            prototype_template = PrototypeTemplate(
                prototype_prim_name=str(template["prototype_prim_name"]),
                prototype_asset_path=str(template["prototype_asset_path"]),
                trunk_radius_meters=float(template["trunk_radius_meters"]),
                trunk_height_meters=float(template["trunk_height_meters"]),
                canopy_radius_meters=float(template["canopy_radius_meters"]),
                canopy_height_meters=float(template["canopy_height_meters"]),
                total_height_meters=float(template["total_height_meters"]),
                index_in_instancer=int(idx),
            )
            if not _validate_prototype_template(prototype_template):
                return {}, -1
            if prototype_template.prototype_prim_name in all_prototype_templates:
                logging.error(
                    f"duplicate prototype prim name: {prototype_template.prototype_prim_name}"
                )
                return {}, -1
            all_prototype_templates[prototype_template.prototype_prim_name] = (
                prototype_template
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"failed to parse prototype template: {e}")
            return {}, -1

    return all_prototype_templates, 0


def resolve_asset_path(path: str) -> str:
    """Resolve an asset path against AODT_ASSETS_ROOT if the path is relative.

    If AODT_ASSETS_ROOT is set in the environment and *path* is not an absolute
    filesystem path or an omniverse:// URL, the path is joined with that root.
    This allows asset paths in YAML configs to be written as bare relative paths
    (e.g. ``Users/cicduser/assets_1_5/du.json``) and resolved at runtime.
    """
    if not path or path.startswith("omniverse://") or os.path.isabs(path):
        return path
    root = os.environ.get("AODT_ASSETS_ROOT", "")
    if root:
        return os.path.join(root, path)
    return path


def load_json_file(file_path: str) -> Dict[str, Any] | None:  # type: ignore[explicit-any]
    """Load a JSON file from the given path."""
    file_path = resolve_asset_path(file_path)
    try:
        if file_path.startswith("s3://"):
            path = file_path[len("s3://") :]
            bucket, _, key = path.partition("/")
            s3 = boto3.client("s3")
            content = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
            geojson_data = json.loads(content.decode("utf-8"))
        else:
            with open(file_path, "r", encoding="utf-8") as f:
                geojson_data = json.load(f)

        return cast(Dict[str, Any], geojson_data)  # type: ignore[explicit-any]

    except FileNotFoundError:
        logging.error(f"JSON file not found at: {file_path}")
        return None
    except json.JSONDecodeError:
        logging.error(f"Error decoding GeoJSON file: {file_path}")
        return None
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"An unexpected error occurred while reading {file_path}: {e}")
        return None


def _clear_existing_veg_on_stage(stage: Usd.Stage, instancer_path: Sdf.Path) -> int:
    try:
        instancer = stage.GetPrimAtPath(instancer_path)
        if not instancer or not instancer.IsValid():
            return 0

        pi = UsdGeom.PointInstancer(instancer)
        proto_rel = pi.GetPrototypesRel()
        proto_paths = list(proto_rel.GetTargets())

        # 1) Break the relationship first
        proto_rel.ClearTargets(True)

        # 2) Remove prototype prims (no need to delete their children)
        for p in proto_paths:
            prim = stage.GetPrimAtPath(p)
            if prim and prim.IsValid():
                stage.RemovePrim(p)

        # 3) Clear instance data to avoid stale arrays
        pi.GetProtoIndicesAttr().Clear()
        pi.GetPositionsAttr().Clear()
        pi.GetScalesAttr().Clear()
        pi.GetOrientationsAttr().Clear()

        return 0
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"failed to clear existing vegetation on stage: {e}")
        return -1


def import_geojson(  # noqa: C901  # pylint: disable=too-many-return-statements
    veg_config: ConfigVegContainer,
) -> int:
    """Import the geojson file to update the ConfigVegContainer within veg_config."""
    if not veg_config.active:
        return 0

    if not veg_config.geojson:
        logging.error("One geojson file must be provided for vegetation in gis")
        return -1

    geojson_data = load_json_file(veg_config.geojson[0])
    if not geojson_data:  # error is logged in load_json_file
        return -1

    try:
        features = geojson_data["features"]
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"failed to get features from geojson: {e}")
        return -1

    templates = geojson_data.get("metadata", {}).get("templates", [])
    if not templates:
        templates = geojson_data.get("templates", [])

    all_prototype_templates, ret = _parse_prototype_template(templates)
    if ret != 0:
        logging.error("Failed to parse prototype templates")
        return -1

    veg_config.tree_instancer.prototype_templates = all_prototype_templates
    veg_config.tree_instancer.instances = []

    for feature in features:
        try:
            vpc, ret = _parse_veg_feature(feature)
            if ret != 0:
                logging.error(f"failed to parse vegetation feature: {feature}")
                return -1

            veg_config.tree_instancer.instances.append(vpc)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"failed to parse vegetation feature: {e}")
            return -1

    return 0


def add_veg_to_stage(  # noqa: C901  # pylint: disable=too-many-return-statements
    stage: Usd.Stage,
    veg_config: ConfigVegContainer,
    rf_properties: Dict[str, float | bool] | None = None,
) -> int:
    """Add the vegetation to the stage."""
    if not veg_config.active:
        return 0

    # step 2: create the unique tree PointInstancer with hardcoded name
    instancer_path = Sdf.Path("/World/vegetation/TreeInstancer")
    if _clear_existing_veg_on_stage(stage, instancer_path) != 0:
        return -1
    instancer = UsdGeom.PointInstancer.Define(stage, instancer_path)

    # get meters per unit for pivot compensation
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    tree_instancer = veg_config.tree_instancer

    proto_indices = []
    positions = []
    scales = []
    orientations = []
    veg_global_surface_hashes = []

    rf_map = rf_properties if rf_properties else {}
    if len(veg_config.vegetation_asset_path) != 1:
        logging.error(
            f"Only one vegetation asset path is supported, "
            f"{len(veg_config.vegetation_asset_path)} paths provided."
        )
        return -1
    veg_asset_path = veg_config.vegetation_asset_path[0]

    # step 3-1: add prototypes to the tree PointInstancer
    for prototype_template in tree_instancer.prototype_templates.values():
        try:
            tree_proto_path = instancer_path.AppendPath(
                prototype_template.prototype_prim_name
            )
            tree_proto_prim = stage.DefinePrim(tree_proto_path, "Xform")
            tree_proto_prim.GetReferences().AddReference(veg_asset_path)
            canopy_cylinder = tree_proto_prim.GetChild("canopyCylinder")
            if not canopy_cylinder or not canopy_cylinder.IsValid():
                logging.error(
                    f"Geometry asset {veg_asset_path}"
                    " must contain a canopyCylinder prim"
                )
                return -1
            for attr_name, attr_value in rf_map.items():
                if not canopy_cylinder.HasAttribute(attr_name):
                    logging.error(
                        f"Geometry asset {veg_asset_path}"
                        f" must contain a {attr_name} attribute for canopyCylinder"
                    )
                    return -1
                canopy_cylinder.GetAttribute(attr_name).Set(attr_value)

            instancer.GetPrototypesRel().AddTarget(tree_proto_path)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"failed to add prototype to tree PointInstancer: {e}")
            return -1

    all_prototype_templates = tree_instancer.prototype_templates
    # step 4: traverse the features and add the instances to the tree PointInstancer
    for instance in tree_instancer.instances:
        try:
            prototype_template = all_prototype_templates[instance.prototype_name]
            proto_indices.append(prototype_template.index_in_instancer)
            veg_global_surface_hashes.append(instance.global_surface_hash)

            # Adjust Z position to account for pivot at top of trunk
            trunk_height_meters = prototype_template.trunk_height_meters
            scale_z = instance.scale_factor[2]
            z_offset = trunk_height_meters / meters_per_unit * scale_z

            original_pos = instance.translate_units
            adjusted_pos = (
                original_pos[0],
                original_pos[1],
                original_pos[2] + z_offset,
            )
            positions.append(adjusted_pos)

            scales.append(instance.scale_factor)

            # Convert orientation from degrees to a quaternion for Z-axis rotation
            angle_rad = math.radians(instance.orientation)
            w = math.cos(angle_rad / 2.0)
            z = math.sin(angle_rad / 2.0)
            quat = Gf.Quatf(w, 0, 0, z)
            orientations.append(Gf.Quath(quat))

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"failed to add instance to tree PointInstancer: {e}")
            return -1

    instancer.GetPositionsAttr().Set(positions)
    instancer.GetScalesAttr().Set(scales)
    instancer.GetOrientationsAttr().Set(orientations)
    instancer.GetProtoIndicesAttr().Set(proto_indices)
    instancer.GetPrim().CreateAttribute(
        "vegetation:MaterialHash", Sdf.ValueTypeNames.UInt64Array
    ).Set(
        veg_global_surface_hashes
    )  # parallel to positions, len == N

    return 0

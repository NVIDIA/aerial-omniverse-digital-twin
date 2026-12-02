# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# pylint: disable=too-many-lines

"""Functionality to read stage from database."""

from __future__ import annotations

import base64
import io
import time
import pickle
from dataclasses import dataclass, fields, field
from textwrap import dedent
from typing import Dict, List, Tuple, Any, TypeVar, Union
import logging
import numpy as np
import numpy.typing as npt
import tzlocal
from clickhouse_driver import Client
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, Vt
from aodt.database import (  # type: ignore[attr-defined]
    clear_table,
    DBInfo,
    create_database_and_tables,
    DBInfoVec,
    insert_db_info,
    DBSettings,
    read_db_info,
)
from aodt.stage.world_reader import get_bldg_parent_prim_paths
from aodt.stage.gis_reader import resolve_asset_path
from aodt.connector.live_session import check_file_exists

BUILDING_PREFIX = "/World/buildings/"

BUILDING_SURFACE_MATERIAL_ATTRIBUTES = ["primvars:MaterialTag", "primvars:SurfaceTag"]

# Aerial-specific properties for building prims to
# # be stored in the DB. The rest of the attributes will be omitted in
# serialization, otherwise it can be a large amount of data for buildings.
PRESERVED_BUILDING_ATTRIBUTES = [
    "AerialRFDiffuse",
    "AerialRFDiffraction",
    "AerialRFdS",
    "AerialRFTransmission",
    "AerialRFMesh",
] + BUILDING_SURFACE_MATERIAL_ATTRIBUTES


@dataclass
class DBInfoContainer:
    """Database information container.

    Attributes:
        scene_url: URL of the scene
        scene_timestamp: Timestamp when the scene was saved
        author: Author of the database entry
        notes: Additional notes about the database entry
    """

    scene_url: str = ""
    scene_timestamp: str = ""
    author: str = ""
    notes: str = ""


@dataclass
class AssetInfoContainer:
    """Asset information container.

    Attributes:
        du_asset_path: Path to the DU asset
        ru_asset_path: Path to the RU asset
        ue_asset_path: Path to the UE asset
        vehicle_asset_path: Path to the Vehicle asset
        material_asset_path: Path to the Material asset
        vegetation_asset_path: Paths to the Vegetation asset
        vegetation_material_asset_path: Path to the Vegetation Material asset
    """

    du_asset_path: str = ""
    ru_asset_path: str = ""
    ue_asset_path: str = ""
    vehicle_asset_path: str = ""
    material_asset_path: str = ""
    vegetation_asset_path: List[str] = field(default_factory=list)
    vegetation_material_asset_path: str = ""


def configure_clickhouse_log_level(level: int = logging.INFO) -> None:
    """
    Configure the logging level for the clickhouse-driver Python client.

    Args:
        level: The logging level constant (logging.DEBUG, logging.INFO, etc.)
               Default is logging.INFO
    """
    logging.getLogger("clickhouse_driver").setLevel(level)


def chunk_data(data: str, chunk_size: int) -> List[str]:
    """Split serialized prims into smaller chunks.

    Args:
        data: String to be chunked
        chunk_size: Size of each chunk

    Returns:
        List of string chunks of specified size
    """
    return [
        data[i : (i + chunk_size)]  # noqa: E203
        for i in range(0, len(data), chunk_size)
    ]


def _get_all_veg_prims(stage: Usd.Stage) -> List[str]:
    # add vegetation instancers, e.g., "/World/vegetation/TreeInstancer_1" and their prototypes
    veg_prim_paths_to_save: List[str] = []
    veg = stage.GetPrimAtPath("/World/vegetation")
    if not veg.IsValid():
        logging.warning("No vegetation found in the stage")
        return []
    for tree_instancer in veg.GetChildren():
        if tree_instancer.IsValid():
            veg_prim_paths_to_save.append(tree_instancer.GetPath().pathString)
            prototypes = tree_instancer.GetChildren()
            if not prototypes:
                logging.warning(
                    f"No prototypes found for tree instancer {tree_instancer.GetPath().pathString}"
                )
                continue
            prototype_path = (
                prototypes[0].GetPath().pathString
            )  # only support 1 prototype
            veg_prim_paths_to_save.append(prototype_path)
    return veg_prim_paths_to_save


def _get_all_prims(stage: Usd.Stage) -> List[Usd.Prim]:
    """Return all prims on stage that should be saved in DB.

    Args:
        stage: USD stage to get prims from

    Returns:
        List of USD prims that should be saved
    """
    prims: List[Usd.Prim] = []

    single_prim_paths = [
        "/Scenario",
        "/World/spawn_zone",
        "/Materials/standard",  # add reference to standard to avoid adding reference on children
        "/World/scatterers/vehicles/vehicles_point_instancer",
        "/World/scatterers/vehicles/vehicles_point_instancer/vehicles_proto",
    ]
    single_prim_paths.extend(_get_all_veg_prims(stage))

    for prim_path in single_prim_paths:
        prim = stage.GetPrimAtPath(prim_path)
        if prim.IsValid():
            prims.append(prim)

    building_prim_paths = []
    bldg_root_prim = stage.GetPrimAtPath("/World/buildings")
    if bldg_root_prim.IsValid():
        building_prim_paths = get_bldg_parent_prim_paths(
            stage.GetPrimAtPath("/World/buildings")
        )
    parent_prim_paths = [
        "/UEs",
        "/RUs",
        "/DUs",
        "/Panels",
        "/AntennaPatterns",
        "/Materials/standard",
        "/Materials/vegetation",
        "/runtime",
        "/World/scatterers",
    ] + building_prim_paths

    for parent_prim_path in parent_prim_paths:
        parent_prim = stage.GetPrimAtPath(parent_prim_path)
        if parent_prim.IsValid():
            for prim in parent_prim.GetAllChildren():
                prims.append(prim)
        else:
            if parent_prim_path == "/AntennaPatterns":
                logging.info(
                    "Assuming only built-in antenna patterns (no custom) "
                    "because of missing or invalid /AntennaPatterns prim."
                )
            else:
                logging.warning(f"Prim path: {parent_prim_path} is missing or invalid.")
    return prims


def _get_prim_asset_paths(prim: Usd.Prim) -> List[str]:
    """Get all asset paths referenced by a prim.

    Args:
        prim: USD prim to get asset paths from

    Returns:
        List of asset paths referenced by the prim
    """
    return [
        prim_spec.layer.realPath
        for prim_spec in prim.GetPrimStack()
        if prim_spec.layer.realPath.endswith(".usda")
    ]


T = TypeVar("T")


def _remove_duplicates(  # type: ignore[explicit-any]
    ilist: Union[List[T], npt.NDArray[Any]],
) -> List[T]:
    """Create a new list without duplicates while preserving the original order."""
    seen = set()
    result: list[T] = []
    if isinstance(ilist, np.ndarray):
        ilist = ilist.tolist()
    for x in ilist:
        if x not in seen:
            seen.add(x)
            result.append(x)
    return result


def has_changes_in_edit_layer(stage: Usd.Stage, prim: Usd.Prim) -> bool:
    """Check if a prim has changes in editing layer, could be live session or root layer.

    Args:
        stage: USD stage containing the prim
        prim: Prim to check for changes

    Returns:
        True if prim has changes in edit layer, False otherwise
    """
    prim_path = prim.GetPath().pathString
    edit_target = stage.GetEditTarget()
    # The edit layer may be in the live session.
    layer = edit_target.GetLayer()

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return False

    # Check if the prim spec exists in the current edit layer
    prim_spec = layer.GetPrimAtPath(prim_path)
    return bool(prim_spec)


def _get_material_per_surface_list(prim: Usd.Prim) -> list[int]:
    """Return a material value per surface from the deduplicated surface list."""
    surface_list = list(prim.GetAttribute("primvars:SurfaceTag").Get())
    unique_surface_list: list[int] = _remove_duplicates(surface_list)
    material_list: list[int] = list(prim.GetAttribute("primvars:MaterialTag").Get())
    material_per_surface: list[int] = []
    for surface_val in unique_surface_list:
        surface_idx = surface_list.index(surface_val)
        material_per_surface.append(material_list[surface_idx])
    return material_per_surface


# Globals a serialized prim list may reference. Anything else (os.system,
# subprocess, builtins.eval, ...) is rejected so that db_content from an
# untrusted database cannot execute code while being deserialized.
_ALLOWED_PICKLE_GLOBALS = {
    ("builtins", "complex"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "bytearray"),
    ("builtins", "slice"),
    ("collections", "OrderedDict"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy._core.numeric", "_frombuffer"),
    ("pxr.Sdf", "AssetPath"),
}


_PRIM_ATTRIBUTE_KEYS = frozenset({"name", "type_name", "custom", "timed", "value"})


class _PrimUnpickler(pickle.Unpickler):
    """Unpickler restricted to the types produced by `_serialize_prim`."""

    def find_class(self, module: str, name: str) -> Any:  # type: ignore[explicit-any]
        if (module, name) in _ALLOWED_PICKLE_GLOBALS:
            return super().find_class(module, name)
        if module == "numpy" and name.startswith(("float", "int", "uint", "bool")):
            # Scalar and dtype classes such as numpy.float32.
            return super().find_class(module, name)
        if module == "pxr.Gf" and name[:1].isupper():
            # Gf value types (Vec3f, Matrix4d, ...) are plain data holders.
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Disallowed global in db_content: {module}.{name}"
        )


def load_serialized_prims(  # type: ignore[explicit-any]
    serialized_prims: str,
) -> List[Dict[str, Any]]:
    """Deserialize and shape-check the base64-encoded prim list in db_content.

    Every record is validated here so that a malformed entry is rejected before
    the caller removes anything from the stage.
    """
    raw = base64.b64decode(serialized_prims.encode("utf-8"))
    prim_dicts = _PrimUnpickler(io.BytesIO(raw)).load()
    if not isinstance(prim_dicts, list):
        raise pickle.UnpicklingError("db_content is not a list of prim dictionaries")
    for prim_dict in prim_dicts:
        if not (
            isinstance(prim_dict, dict)
            and isinstance(prim_dict.get("path"), str)
            and isinstance(prim_dict.get("type_name"), str)
            and isinstance(prim_dict.get("asset_paths"), list)
            and isinstance(prim_dict.get("attributes"), list)
            and all(
                isinstance(attr, dict) and _PRIM_ATTRIBUTE_KEYS <= attr.keys()
                for attr in prim_dict["attributes"]
            )
        ):
            raise pickle.UnpicklingError("db_content holds a malformed prim record")
    return prim_dicts


def _serialize_prim(prim: Usd.Prim) -> Dict[str, Any]:  # type: ignore[explicit-any]
    """Create a dictionary of user-modifiable attributes for the given prim.

    Args:
        prim: USD prim to serialize

    Returns:
        Dictionary containing serialized prim data
    """
    prim_path = prim.GetPath().pathString
    attributes: List[Dict[str, Any]] = []  # type: ignore[explicit-any]

    for attr in prim.GetAttributes():
        is_timed = bool(attr.GetTimeSamples())
        name = attr.GetName()
        value = [attr.Get(i) for i in attr.GetTimeSamples()] if is_timed else attr.Get()
        if value is None:
            continue
        if attr.GetTypeName().isArray:
            # https://docs.omniverse.nvidia.com/dev-guide/latest/programmer_ref/usd/data-types/convert-vtarray-numpy.html
            value = np.array(value)  # VtArray can't be serialized

        # Only store aerial properties from buildings, otherwise it can be a large amount of data.
        if prim_path.startswith(BUILDING_PREFIX):
            if name not in PRESERVED_BUILDING_ATTRIBUTES:
                continue
            # It's safe to remove duplicate values from the surface list but not the material list.
            # A surface can have only one material but a material can belong to multiple surfaces.
            # Removing the duplicate surface tags allows the data size to be smaller for buildings.
            if name == "primvars:SurfaceTag" and isinstance(value, (list, np.ndarray)):
                value = _remove_duplicates(value)
            if name == "primvars:MaterialTag" and isinstance(value, (list, np.ndarray)):
                value = _get_material_per_surface_list(prim)

        attr_type_name = (
            attr.GetTypeName().aliasesAsStrings[0]
            if attr.GetTypeName().aliasesAsStrings
            else attr.GetTypeName().type.typeName
        )
        if attr_type_name == "quatf":
            # Gf.Quatf cannot be picked, so store the complex number in a tuple
            quat = attr.Get()
            if isinstance(quat, Gf.Quatf):
                value = (quat.real, quat.imaginary)
            else:
                logging.warning(
                    f"Expected Quatf for attribute {name}, got {type(quat)}"
                )
                continue
        attr_dict = {
            "name": name,
            # Sdf.ValueTypeNames.Find(type_name) returns the attr type
            "type_name": attr_type_name,
            "custom": attr.IsCustom(),
            "timed": is_timed,
            "value": value,
        }
        attributes.append(attr_dict)

    return {
        "path": prim_path,
        "asset_paths": _get_prim_asset_paths(prim),
        "type_name": prim.GetTypeName(),
        "attributes": attributes,
    }


# pylint: disable-next=too-many-branches
def _deserialize_prim(  # type: ignore[explicit-any] # noqa: C901
    stage: Usd.Stage, prim_dict: Dict[str, Any]
) -> int:
    """Deserialize a prim dictionary and create/update the prim on stage.

    Args:
        stage: USD stage to create/update prim on
        prim_dict: Dictionary containing serialized prim data

    Returns:
        0 on success, negative values on various error conditions
    """
    prim_path = prim_dict["path"]
    prim_type_name = prim_dict["type_name"]
    prim = stage.GetPrimAtPath(prim_path)
    # Avoid creating buildings since the building geometries are stored on stage, not in the DB.
    if not prim.IsValid():
        if not prim_path.startswith(BUILDING_PREFIX):
            prim = stage.DefinePrim(prim_path, prim_type_name)
        else:
            logging.warning(
                f"The building {prim_path} no longer exists in the map. "
                "It may have been removed. Please regenerate the source database "
                "to ensure the building data is up to date."
            )
            return 0
    prim.SetActive(True)

    for attr in prim_dict["attributes"]:
        name = attr["name"]
        value = attr["value"]
        type_name = Sdf.ValueTypeNames.Find(attr["type_name"])
        timed = attr["timed"]

        if (
            name is None
            or value is None
            or (isinstance(value, np.ndarray) and not value.size)
        ):
            continue

        # Special treatment for surface and material tags to make the serialized data more compact.
        if (
            prim_path.startswith(BUILDING_PREFIX)
            and name in BUILDING_SURFACE_MATERIAL_ATTRIBUTES
        ):
            continue

        attribute = prim.CreateAttribute(name, type_name, attr["custom"])
        try:
            if timed:
                for time_idx, val in enumerate(value):
                    attribute.Set(val, time_idx)
            else:
                if type_name == "quatf":
                    # Restore the complex value for Gf.Quatf from the tuple
                    value = Gf.Quatf(value[0], value[1])
                attribute.Set(value)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(
                f"Unable to set attribute {name} with value {value} of "
                f"type {type(value)} on {prim_path}: {e}"
            )
            return -1

    if prim_path.startswith(BUILDING_PREFIX):
        if _update_building_materials(prim, prim_dict) != 0:
            logging.error("Error when updating building materials")
            return -2

    # Get all existing references in the composition stack (including inherited)
    existing_asset_paths = set(_get_prim_asset_paths(prim))

    for asset_path in prim_dict["asset_paths"]:
        # Skip if reference already exists in the composition
        if asset_path in existing_asset_paths:
            logging.debug(
                f"Skipping duplicate reference '{asset_path}' for prim '{prim_path}' "
                f"(already exists in composition)"
            )
            continue

        if not check_file_exists(asset_path):
            logging.warning(
                f"Skipping non-existent reference '{asset_path}' for prim '{prim_path}' "
            )
            continue

        logging.debug(f"Adding reference '{asset_path}' to prim '{prim_path}'")
        prim.GetReferences().AddReference(asset_path)

    return 0


def _update_building_materials(  # type: ignore[explicit-any]
    prim: Usd.Prim, prim_dict: Dict[str, Any]
) -> int:
    """Restore surface materials after `_remove_duplicates` was applied during serialization.

    Args:
        prim: USD prim to update materials for
        prim_dict: Dictionary containing serialized prim data including material attributes

    Returns:
        0 on success, -1 if required attributes are missing
    """
    unique_surface_list = next(
        (
            attr["value"]
            for attr in prim_dict["attributes"]
            if attr["name"] == "primvars:SurfaceTag"
        ),
        None,
    )
    unique_material_list = next(
        (
            attr["value"]
            for attr in prim_dict["attributes"]
            if attr["name"] == "primvars:MaterialTag"
        ),
        None,
    )
    if unique_surface_list is None or unique_material_list is None:
        logging.error(
            f"Cannot deserialize material tags on building {prim_dict['path']} "
            "due to incomplete attributes from the DB"
        )
        return -1

    surface_to_material: Dict[Any, Any] = {}  # type: ignore[explicit-any]
    for surface, material in zip(unique_surface_list, unique_material_list):
        surface_to_material[surface] = material
    material_list = prim.GetAttribute("primvars:MaterialTag").Get()
    surface_list = prim.GetAttribute("primvars:SurfaceTag").Get()
    material_list = np.array([surface_to_material[surface] for surface in surface_list])
    prim.GetAttribute("primvars:MaterialTag").Set(Vt.IntArray.FromNumpy(material_list))

    return 0


def _execute_db_query(db: DBSettings, query: str) -> Any:  # type: ignore[explicit-any]
    """Execute query after establishing new Clickhouse connection.

    Args:
        db: Database settings
        query: SQL query to execute

    Returns:
        List of tuples containing query results
    """
    try:
        with Client(host=db.address, database=db.name, port=db.port) as client:
            return client.execute(query)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(
            dedent(
                f"""
                Failed to execute database query:\n{query}
                Error: {e}
                """
            )
        )
        return []


def _update_db_content_in_chunks(client: Client, db_name: str, content: str) -> None:
    """Update db_content column with large content by splitting it into chunks.

    Args:
        client: ClickHouse client instance
        db_name: Name of the database
        content: Content string to write to db_content column
    """
    # Add the column db_content if it doesn't exist
    client.execute(
        f"""
        ALTER TABLE {db_name}.db_info
        ADD COLUMN IF NOT EXISTS db_content String;
        """
    )

    # Then clear existing content
    client.execute(
        f"""
        ALTER TABLE {db_name}.db_info
        UPDATE db_content = ''
        WHERE 1=1;
        """
    )

    # Then overwrite db_content in chunks
    # To accommodate for max_query_size:
    # https://clickhouse.com/docs/en/operations/db/db#max_query_size
    query_chunk_size = 200000
    for chunk in chunk_data(content, query_chunk_size):
        client.execute(
            f"""
            ALTER TABLE {db_name}.db_info
            UPDATE db_content = concat(db_content, '{chunk}')
            WHERE 1=1;
            """
        )


def copy_db_content(source_db: DBSettings, target_db: DBSettings) -> int:
    """Copy db_content from source database's db_info table to target database.

    Args:
        source_db: Source database settings
        target_db: Target database settings
    """
    try:
        # First, read the content from source database
        source_content = _execute_db_query(
            source_db,
            f"""
            SELECT db_content
            FROM {source_db.name}.db_info
            WHERE db_content != '';
            """,
        )

        if not source_content:
            logging.info("No content found in source database to copy")
            return -1

        clear_existing_sim_result(target_db)

        for content in source_content:
            with Client(
                host=target_db.address, database=target_db.name, port=target_db.port
            ) as client:
                _update_db_content_in_chunks(client, target_db.name, content[0])

        logging.info(
            f"Successfully copied {len(source_content)} "
            f"records from {source_db.name} to {target_db.name}"
        )

        return 0

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(
            f"""
            Failed to copy database content from {source_db.name} to {target_db.name}
            Error: {e}
            """
        )
        return -2


def check_db_exists(db: DBSettings) -> bool:
    """Check if database name exists in list of databases.

    Args:
        db: Database settings to check

    Returns:
        True if database exists, False otherwise
    """
    default_db_settings = DBSettings(address=db.address, name="default", port=db.port)
    return (
        len(
            _execute_db_query(
                default_db_settings,
                f"""
                SELECT SCHEMA_NAME
                FROM INFORMATION_SCHEMA.SCHEMATA
                WHERE SCHEMA_NAME = '{db.name}';
                """,
            )
        )
        > 0
    )


def get_db_count(db: DBSettings) -> int:
    """Return the number of databases in the host.

    Args:
        db: Database settings

    Returns:
        Number of databases that contain a db_info table
    """
    return int(
        _execute_db_query(
            db,
            """
        SELECT COUNT(DISTINCT database)
        FROM system.tables
        WHERE database IN (
            SELECT database
            FROM system.tables
            WHERE name = 'db_info'
        )
        """,
        )[0][0]
    )


def _get_db_tables(db: DBSettings) -> List[Tuple[str, str, int, int]]:
    """Get information about tables in the database.

    Args:
        db: Database settings

    Returns:
        List of tuples containing (table_name, modification_time, total_rows, total_bytes)
    """
    res = _execute_db_query(
        db,
        f"""
        SELECT name, toDateTime(metadata_modification_time, '{tzlocal.get_localzone()}'),
            total_rows, total_bytes
        FROM system.tables
        WHERE database = '{db.name}'
        """,
    )
    return List[Tuple[str, str, int, int]](res)


def get_db_info(db: DBSettings) -> DBInfoContainer:
    """Return the DB info of the chosen DB."""
    rows: list[tuple[str, str, str, str]] = _execute_db_query(
        db,
        f"SELECT scene_url, scene_timestamp, db_author, db_notes FROM {db.name}.db_info",
    )
    if len(rows) == 0:
        return DBInfoContainer()
    return DBInfoContainer(*rows[0])


def read_db_info_table(db: DBSettings) -> Tuple[DBInfo, int]:
    """Read the db_info table from the database."""
    try:
        dbi_list = read_db_info(db)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"read_db_info failed for {db.name}: {e}")
        return DBInfo(), -1

    if dbi_list is None or len(dbi_list) == 0:
        logging.error(f"Failed to read database info from {db.name}")
        return DBInfo(), -2

    return dbi_list[0], 0


def get_asset_info(db: DBSettings) -> AssetInfoContainer:
    """Return the asset paths of the chosen DB."""
    table_desc_info: list[tuple[str, str, str]] = _execute_db_query(
        db,
        f"DESC {db.name}.db_info",
    )
    db_info_columns = {row[0] for row in table_desc_info}
    asset_info_fields = {field.name for field in fields(AssetInfoContainer)}

    select_columns = db_info_columns.intersection(asset_info_fields)
    select_columns_list = sorted(list(select_columns))
    select_columns_str = ", ".join(select_columns_list)

    rows = _execute_db_query(
        db,
        f"SELECT {select_columns_str} FROM {db.name}.db_info",
    )
    if not rows:
        return AssetInfoContainer()

    asset_info_container = AssetInfoContainer()
    row_values = rows[0]

    for idx, column_name in enumerate(select_columns_list):
        value = row_values[idx]
        if column_name == "vegetation_asset_path":
            if isinstance(value, (list, tuple)):
                setattr(asset_info_container, column_name, list(value))
            elif value:
                setattr(asset_info_container, column_name, [str(value)])
        elif hasattr(asset_info_container, column_name):
            setattr(asset_info_container, column_name, value)

    return asset_info_container


def clear_existing_sim_result(db: DBSettings) -> None:
    """Clear existing serialized prims in db_content."""
    _execute_db_query(
        db,
        f"""
        ALTER TABLE {db.name}.db_info
        UPDATE db_content = ''
        WHERE 1=1;
    """,
    )


def _set_prim_attributes_order(stage: Usd.Stage) -> int:
    """Set the order of the prim attributes.

    Args:
        stage: Usd.Stage
    """
    try:
        scenario = stage.GetPrimAtPath("/Scenario")
        if (
            scenario.HasAttribute("um:enable_urban_mobility")
            and scenario.HasAttribute("sim:enable_dynamic_scattering")
            and scenario.HasAttribute("um:num_vehicles")
        ):
            order_subset = [
                "um:enable_urban_mobility",
                "sim:enable_dynamic_scattering",
                "um:num_vehicles",
            ]
            scenario.SetPropertyOrder(order_subset)
    except (Tf.ErrorException, RuntimeError, AttributeError, ValueError) as e:
        logging.error(f"Failed to set prim attributes order: {e}")
        return -1
    return 0


def _check_db_content_integrity(db: DBSettings, ending_str: str) -> bool:
    """Check if the db_content ends with the ending_str as integrity check.

    Args:
        db: Database settings to check
        ending_str: The ending string to check

    Returns:
        True if the db_content ends with the ending_str, False otherwise
    """
    has_column = (
        len(
            _execute_db_query(
                db,
                f"""
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = '{db.name}'
                AND table_name = 'db_info'
                AND column_name = 'db_content';
                """,
            )
        )
        > 0
    )
    if not has_column:
        return False

    db_content = _get_serialized_prims(db)

    return db_content.endswith(ending_str)


def save_db_content_guaranteed(
    db: DBSettings, serialized_prims: str, num_check_saved: int
) -> int:
    """Save serialized_prims to db_content with guaranteed integrity.

    Args:
        db: Database settings
        serialized_prims: Content string to save
        num_check_saved: Number of checks to save the content
    """
    try:
        with Client(host=db.address, database=db.name, port=db.port) as client:
            _update_db_content_in_chunks(client, db.name, serialized_prims)

        for k_try in range(num_check_saved):
            # use the last 10 characters to check the integrity
            if _check_db_content_integrity(db, serialized_prims[-10:]):
                break
            logging.debug(f"db_content pending to be saved after {k_try+1}th check")
            time.sleep(2)
        else:  # executes only when loop *did not* break
            if num_check_saved > 0:
                logging.error(
                    f"db_content is not saved after {num_check_saved} checks. "
                    "Please check the database connection and try again."
                )
                return -1

        return 0

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Clickhouse client error: {e}")
        return -1


def save_stage_to_db(
    db: DBSettings, stage: Usd.Stage | None = None, num_check_saved: int = 0
) -> int:
    """Save stage prims to database.

    Args:
        db: Database settings
        stage: USD stage to save. If None, the stage url is read from the database.

    Returns:
        0 on success, -1 on failure
    """
    if stage is None:
        db_info = read_db_info(db)
        if db_info is None or len(db_info) == 0:
            logging.error(f"Failed to read database info from {db.name}")
            return -1

        stage = Usd.Stage.Open(resolve_asset_path(db_info[0].scene_url))
        if stage is None:
            logging.error(
                f"Unable to open stage from URL '{db_info[0].scene_url}' stored in DB"
            )
            return -1

    if _set_prim_attributes_order(stage) != 0:
        return -1

    prim_dicts: List[Dict[str, Any]] = []  # type: ignore[explicit-any]
    for prim in _get_all_prims(stage):
        # Only serialize buildings with changes in the live session layer.
        if prim.GetPath().pathString.startswith(
            BUILDING_PREFIX
        ) and not has_changes_in_edit_layer(stage, prim):
            continue
        prim_dict = _serialize_prim(prim)
        prim_dicts.append(prim_dict)

    serialized_prims = base64.b64encode(
        pickle.dumps(prim_dicts, protocol=pickle.HIGHEST_PROTOCOL)
    ).decode("utf-8")

    return save_db_content_guaranteed(db, serialized_prims, num_check_saved)


def db_has_sim_results(db: DBSettings) -> bool:
    """Check if the database contains serialized mobility or sim result.

    Args:
        db: Database settings to check

    Returns:
        True if database contains simulation results, False otherwise
    """
    has_column = (
        len(
            _execute_db_query(
                db,
                f"""
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = '{db.name}'
                AND table_name = 'db_info'
                AND column_name = 'db_content';
                """,
            )
        )
        > 0
    )
    if not has_column:
        return False

    return (
        len(
            _execute_db_query(
                db,
                f"""
                SELECT 1
                FROM {db.name}.db_info
                WHERE db_content IS NOT NULL
                AND db_content != '';
                """,
            )
        )
        > 0
    )


def _get_serialized_prims(db: DBSettings) -> str:
    """Retrieve the serialized prims string from the database.

    Args:
        db: Database settings to query

    Returns:
        Serialized prims string from the database, or empty string if none exists
    """
    serialized_prims = ""
    if db_has_sim_results(db):
        serialized_prims = _execute_db_query(
            db,
            f"""
            SELECT db_content from {db.name}.db_info
            LIMIT 1;
            """,
        )[0][0]
    return serialized_prims


def _restore_point_instancers_and_prototypes(stage: Usd.Stage) -> int:
    """Restore point instancers and relate them to the prototypes on stage.

    _deserialize_prim does not restore point instancers and relate them to the prototypes,
    so we need to do it manually here.
    Args:
        stage: USD stage to restore point instancers to

    Returns:
        0 on success, -1 on failure
    """
    all_prims_on_stage = stage.Traverse()
    point_instancers_to_process = [
        prim for prim in all_prims_on_stage if prim.IsA(UsdGeom.PointInstancer)
    ]

    for instancer_prim in point_instancers_to_process:
        try:
            pi = UsdGeom.PointInstancer(instancer_prim)

            # The serialization logic saves prototypes as direct children of the instancer.
            # We find them here and reconnect the relationship.
            prototype_prims = instancer_prim.GetChildren()

            if not prototype_prims:
                logging.warning(
                    f"PointInstancer at {instancer_prim.GetPath()} has no prototype to restore."
                )
                continue

            # Collect all valid prototype paths from its children.
            # SetTargets expects Sdf.Path objects, not strings.
            prototype_paths = [p.GetPath() for p in prototype_prims if p.IsValid()]

            # Use SetTargets for a clean, idempotent operation. This replaces any
            # existing targets with the definitive list of children prototypes.
            pi.GetPrototypesRel().SetTargets(prototype_paths)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Failed to restore point instancer and prototypes: {e}")
            return -1
    return 0


def restore_stage_from_db(stage: Usd.Stage, db: DBSettings) -> int:
    """Clear existing prims from stage and restore prims from the database.

    This function cannot be run in the background thread because
    the removal or creation of prims in the background can
    stall the program indefinitely without any warnings or errors.

    Args:
        stage: USD stage to restore prims to
        db: Database settings containing the prims to restore

    Returns:
        0 on success, -1 if no simulation results available, -2 if deserialization fails
    """
    serialized_prims = _get_serialized_prims(db)
    if not serialized_prims:
        logging.error(f"Simulation result is not available in the database '{db.name}'")
        return -1

    try:
        prim_dicts = load_serialized_prims(serialized_prims)
    except (pickle.PickleError, ValueError, EOFError, AttributeError) as e:
        logging.error(f"Failed to unpickle serialized prims: {e}")
        return -1

    for prim in _get_all_prims(stage):
        path = prim.GetPath().pathString
        # Avoid deleting buildings since the building geometries are stored on stage, not in the DB.
        if path.startswith(BUILDING_PREFIX):
            continue
        stage.RemovePrim(path)

    for prim_dict in prim_dicts:
        if _deserialize_prim(stage, prim_dict) != 0:
            return -2

    # Restore point instancers and relate them to the prototypes on stage.
    if _restore_point_instancers_and_prototypes(stage) != 0:
        return -1

    return 0


def copy_database(source_db: str, target_db: str, db: DBSettings) -> None:
    """Copy all tables from one database to another.

    Args:
        source_db: Source database name
        target_db: Target database name
        db: Database settings
    """
    _execute_db_query(db, f"CREATE DATABASE IF NOT EXISTS {target_db};")

    # Get list of tables in the source database
    tables = _execute_db_query(db, f"SHOW TABLES FROM {source_db}")

    # Iterate through tables and copy the structure and data over
    for table in tables:
        table_name = table[0]
        _execute_db_query(db, f"DROP TABLE IF EXISTS {target_db}.{table_name};")
        _execute_db_query(
            db, f"CREATE TABLE {target_db}.{table_name} AS {source_db}.{table_name};"
        )
        _execute_db_query(
            db,
            f"INSERT INTO {target_db}.{table_name} SELECT * FROM {source_db}.{table_name};",
        )

    logging.info(
        f"The database '{target_db}' has been successfully copied from '{source_db}'."
    )


def setup_database(
    db_settings: DBSettings,
    db_info: DBInfo,
    restore_session_from_db: bool,
    restore_session_db_name: str,
) -> int:
    """Set up database with tables and initial records for db_info.

    Args:
        db_settings: Database settings
        db_info: DBInfo to insert
        restore_session_from_db: Whether to restore session from database
        restore_session_db_name: Name of the database to restore session from
    """
    logging.info(f"Connecting to clickhouse @ {db_settings.address}:{db_settings.port}")
    if create_database_and_tables(db_settings) != 0:
        logging.error("Error creating clickhouse database and tables.")
        logging.error(
            "Error with clickhouse database.\n"
            "Please check that clickhouse is running with 'clickhouse status'.\n"
            "If no server is running, you can start one with 'clickhouse start'."
        )
        return -1

    logging.debug(f"Setting database name to {db_settings.name}")

    # need db_info to restore the session from database so do not overwrite it unless
    # the destination database is different from the one we will be restoring from.
    if not restore_session_from_db or restore_session_db_name != db_settings.name:
        logging.info(f"Resetting db_info record in {db_settings.name}.")
        db_records = DBInfoVec([db_info])
        if clear_table(db_settings, "db_info") != 0:
            return -2

        if insert_db_info(db_settings, db_records) != 0:
            return -3

    return 0

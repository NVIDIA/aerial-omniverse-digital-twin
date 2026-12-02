# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prim read functionality."""

from __future__ import annotations
from typing import Tuple, TypeVar, Optional, Dict, Union, List, TypeAlias, Any, Callable
from dataclasses import dataclass
import logging
from pxr import Usd, Vt, Gf, Sdf

T = TypeVar("T", int, float, bool)

PrimAttrValueUnion: TypeAlias = Union[
    int, float, bool, str, List[float], List[int], List[str]
]


@dataclass(frozen=True)
class PrimAttrContainer:
    """A formalized container for a USD prim attribute."""

    type: Sdf.ValueTypeName
    default_value: PrimAttrValueUnion
    doc: str


@dataclass(frozen=True)
class PrimContainer:
    """An asset container for a USD prim."""

    type: str
    attrs: Dict[str, PrimAttrContainer]


def set_attr(attr: Usd.Attribute, value: Any) -> int:  # type: ignore[explicit-any]
    """Safely set a USD attribute, logging if the attribute is invalid."""
    if not attr or not attr.IsValid():
        logging.error("Invalid USD attribute; value not set.")
        return -1
    try:
        attr.Set(value)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to set attribute {attr.GetName()}: {e}")
        return -1
    return 0


def recursively_collect_prim_by_rule(
    prim_start: Usd.Prim, collect_rule: Callable[[Usd.Prim], bool]
) -> Optional[List[Usd.Prim]]:
    """Recursive function to get the children of a prim by a rule.

    Args:
        prim_start: Start prim
        collect_rule: boolean function, return True if the prim should be collected, False otherwise

    Returns:
        Optional[Usd.Prim]: The prim that matches the rule, or None on error
    """
    if not prim_start or not prim_start.IsValid():
        logging.error(f"Invalid prim during collection: {prim_start}")
        return None

    # End rule: if the prim matches the rule, return it
    if collect_rule(prim_start):
        return [prim_start]

    prims = []

    for child in prim_start.GetAllChildren():
        # if child matches the rule, collect it, and no children should be collected
        if collect_rule(child):
            prims.append(child)
        else:
            child_result = recursively_collect_prim_by_rule(child, collect_rule)
            if child_result is None:
                return None
            prims.extend(child_result)

    return prims


def read_attribute_with_default_value(
    node: Usd.Prim,
    attr_name: str,
    default_value: T,
    conversion_factor: float = 1.0,
    display_unit: str = "",
) -> T:
    """
    Read an attribute from a USD prim with default value handling.

    Args:
        node: USD prim to read from
        attr_name: Name of the attribute
        default_value: Default value if attribute doesn't exist or is invalid
        conversion_factor: Optional factor to multiply the value by
        display_unit: Optional unit string for logging

    Returns:
        The attribute value or default value
    """
    attr = node.GetAttribute(attr_name)
    value = default_value
    valid = False

    if attr:
        raw_value = attr.Get()
        if raw_value is not None:
            value = type(default_value)(raw_value)
            valid = True

    # prepare display value (apply conversion if needed)
    display_value = value * conversion_factor if conversion_factor != 1.0 else value

    if valid:
        logging.debug(
            f"Found attribute {attr_name} (value="
            f"{display_value}{' ' + display_unit if display_unit else ''})"
        )
    else:
        logging.warning(
            f"Did not find attribute {attr_name} so setting to default "
            f"{display_value}{' ' + display_unit if display_unit else ''}"
        )

    return value


U = TypeVar("U", int, float, str, bool, Vt.Vec3fArray, Vt.IntArray, Gf.Vec3d)


def get_or_create_attribute_from_prim(
    prim: Usd.Prim, attribute_name: str, dtype: type[U]
) -> Usd.Attribute:
    """Get an attribute from a USD prim, or create it if it doesn't exist."""
    attr = prim.GetAttribute(attribute_name)
    if not attr:
        attr = prim.CreateAttribute(attribute_name, dtype)

    value = read_prim_with_default(prim, attribute_name, dtype)
    attr.Set(value)
    return attr


# pylint: disable-next=too-many-return-statements
def read_prim_with_default(prim: Usd.Prim, attribute_name: str, dtype: type[U]) -> U:
    """
    Read a USD prim attribute with a default value if the attribute doesn't exist.

    Args:
        prim: The USD prim to read from
        attribute_name: Name of the attribute to read
        dtype: The expected type of the attribute (str, int, float, etc.)

    Returns:
        The attribute value, or a default value if the attribute doesn't exist
    """
    default_val = dtype()
    attr = prim.GetAttribute(attribute_name)

    if not attr:
        logging.warning(
            f"Could not read attribute {attribute_name} from prim {prim.GetName()} "
            f"so setting to value {default_val}"
        )
        return default_val

    value = attr.Get()

    if value is None:
        logging.warning(
            f"Attribute {attribute_name} exists for prim {prim.GetName()} but has no value, "
            f"so setting to default: {default_val}"
        )
        return default_val

    try:
        return dtype(value)

    except (ValueError, TypeError) as e:
        logging.error(
            f"Error converting value for {attribute_name}: {e}, "
            f"so setting to default: {default_val}"
        )
        return default_val


def read_prim_or_error(
    prim: Usd.Prim, attribute_name: str, dtype: type[U]
) -> Tuple[U, int]:
    """Read an attribute from a USD prim or return an error.

    Args:
        prim (Usd.Prim): The USD prim containing the attribute.
        attribute_name (str): The name of the attribute to read.
        dtype (Type[T]): The expected data type of the attribute.

    Returns:
        Tuple[T, int]: A tuple containing the attribute value and
            an error code (0 if successful, -1 if not).
    """
    attr = prim.GetAttribute(attribute_name)
    if not attr:
        logging.error(
            f"Could not read attribute {attribute_name} from {prim.GetName()}"
        )
        return dtype(), -1

    value = attr.Get()

    if value is None:
        logging.error(
            f"Attribute {attribute_name} exists for prim {prim.GetName()} but has no value"
        )
        return dtype(), -1

    try:
        return dtype(value), 0

    except (ValueError, TypeError) as e:
        logging.error(f"Error converting value for {attribute_name}: {e}")
        return dtype(), -1


V = TypeVar("V", float, int, bool)


def read_optional_attribute(
    prim: Usd.Prim, token: str, log_token: str, dtype: type[V], required: bool = True
) -> Optional[V]:
    """
    Get attribute value from USD prim.

    Args:
        material: USD prim containing the attribute
        token: Attribute name
        log_token: Human-readable name for logging
        required: Whether the attribute is required

    Returns:
        Attribute value if found and valid, None otherwise
    """
    name = prim.GetName()

    attr = prim.GetAttribute(token)
    if attr:
        val = attr.Get()
        if val is not None:
            return dtype(val)

    if required:
        logging.error(f"Could not find/read {log_token} value of: {name}")

    return None


def apply_rule_to_attribute(
    prim: Usd.Prim, attribute_name: str, rule: Callable[[Usd.Prim, str], None]
) -> int:
    """
    Update an attribute with a rule.

    The rule will be called with a try-except block.

    Args:
        prim: The USD prim to update
        attribute_name: The name of the attribute to update
        rule[prim, attribute_name] -> None
    """
    if not prim or not prim.IsValid():
        logging.error(f"Invalid prim: {prim}")
        return -1
    try:
        rule(prim, attribute_name)
    except (TypeError, RuntimeError, ValueError, KeyError) as e:
        logging.error(
            f"Failed to apply rule to '{attribute_name}' for {prim.GetPath()}: {e}"
        )
        return -1
    return 0


def save_prim_to_usda(  # type: ignore[explicit-any]
    prim_name: str,
    prim_type: str,
    attrs: Dict[str, Tuple[Sdf.ValueTypeNames, bool, Any]],
    asset_path: str,
) -> None:
    """Save a prim to a usda file.

    Args:
        prim_name: name of the prim
        prim_type: type of the prim
        attrs: attributes to add to the prim
        asset_path: path to the usda file
    """
    # Create a separate stage for the ue_test.usda file
    stage = Usd.Stage.CreateNew(asset_path)

    # Set layer metadata
    layer = stage.GetRootLayer()
    layer.customLayerData = {"omni_layer": {"authoring_layer": asset_path}}

    # Create the UE prim
    prim = stage.DefinePrim(f"/{prim_name}", prim_type)
    stage.SetDefaultPrim(prim)

    # Add attributes from ue_0001_attrs
    for attr_name, (type_name, is_time_sampled, value) in attrs.items():
        attr = prim.CreateAttribute(attr_name, type_name)
        if is_time_sampled:
            for t_idx, t_val in enumerate(value):
                attr.Set(t_val, t_idx)
        else:
            attr.Set(value)

    # Save the stage
    stage.Save()


def create_prim_in_stage_from_usda(
    stage: Usd.Stage, prim_path: str, asset_path: str
) -> Usd.Prim | None:
    """Create a new prim in stage from a .usda file, and set the reference to the .usda file.

    Args:
        stage: Usd.Stage
        prim_path: target prim path to create in stage
        asset_path: Path to the .usda file

    Returns:
        Usd.Prim | None: the created prim, None if failed
    """
    if not asset_path.endswith(".usda"):
        logging.error(f"Asset file {asset_path} is not a .usda file")
        return None

    try:
        new_prim = stage.DefinePrim(
            prim_path
        )  # no need to first create a parent prim, Usd.Stage.DefinePrim support auto parenting
        new_prim.GetReferences().AddReference(asset_path)
        return new_prim

    except (RuntimeError, OSError, IOError) as e:
        logging.error(f"Failed to create prim from asset file {asset_path}: {str(e)}")
        return None


def create_prim_in_stage_from_prim_container(
    stage: Usd.Stage, prim_path: str, prim_container: PrimContainer
) -> Usd.Prim | None:
    """Create a new prim in stage from a prim container.

    Args:
        stage: Usd.Stage
        prim_path: target prim path to create in stage
        prim_container: PrimContainer

    Returns:
        Usd.Prim | None: the created prim, None if failed
    """
    try:
        new_prim = stage.DefinePrim(
            prim_path, prim_container.type
        )  # no need to first create a parent prim, Usd.Stage.DefinePrim support auto parenting
        for attr_name, attr_container in prim_container.attrs.items():
            attr = new_prim.CreateAttribute(
                attr_name, attr_container.type, True
            )  # custom=True
            attr.Set(attr_container.default_value)
        return new_prim

    except (RuntimeError, OSError, IOError) as e:
        logging.error(f"Failed to create prim for {prim_path}: {str(e)}")
        return None

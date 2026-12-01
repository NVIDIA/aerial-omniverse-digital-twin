# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Container utilities for prim-like configuration objects."""

import logging
from typing import Dict, Mapping, Type, TypeVar, List, Collection
from pathlib import Path
from pydantic import BaseModel, ConfigDict, ValidationError, Field
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.fetcher.sim_config_parser import UpdateAttrGroup, UpdateId
from aodt.stage.gis_reader import load_json_file

T = TypeVar("T", bound="PrimBase")

# =============================================================================
# Base Model
# =============================================================================


class PrimBase(BaseModel):  # type: ignore[explicit-any]
    """Base class for Prim in parsing SimConfig to PrimContainer."""

    model_config = ConfigDict(
        # Allow population by field name OR alias (for colon-prefixed YAML keys)
        populate_by_name=True,
        # Validate on attribute assignment (runtime safety)
        validate_assignment=True,
        # Ignore extra fields from YAML/JSON (forward compatibility)
        extra="ignore",
        # Allow arbitrary types for C++ bindings (Float3, etc.)
        arbitrary_types_allowed=True,
    )


class UsdGeometryDescription(PrimBase):  # type: ignore[explicit-any]
    """Description for USD geometry."""

    asset: str = Field(default="")


def _flatten_dict_from_asset(data: Dict[str, object]) -> Dict[str, object]:
    """Flatten a dictionary from an asset.

    In JSON asset file, each entry is a dict with a 'value' key.
    """
    flat_data = {}
    for k, v in data.items():
        if isinstance(v, dict) and "value" in v:
            flat_data[k] = v["value"]
        else:
            flat_data[k] = v
    return flat_data


def create_prim_from_dict(cls: Type[T], data: Dict[str, object]) -> Result[T]:
    """Create a prim from a dictionary."""
    try:
        prim = cls.model_validate(_flatten_dict_from_asset(data))
        return Success(prim)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to create {cls.__name__}: {e}")
        return Failure(-1)


def create_prim_from_asset_file(cls: Type[T], asset_path: str) -> Result[T]:
    """Create a prim from an asset file."""
    try:
        data = load_json_file(asset_path)
        if not data:
            logging.error(f"Failed to load asset file: {asset_path}")
            return Failure(-1)
        return create_prim_from_dict(cls, data)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to create {cls.__name__}: {e}")
        return Failure(-1)


def update_prim_from_dict(prim: T, attrs: Mapping[str, object]) -> Result[None]:
    """Update a prim from a dictionary."""
    try:
        errors = ""
        # Check for unknown fields first
        for key in attrs:
            if key not in type(prim).model_fields:
                errors += f"Unknown field {key!r} for {type(prim).__name__}\n "

        if errors:
            logging.error(f"Failed to update {type(prim).__name__}: {errors}")
            return Failure(-1)

        # Batch update strategy to avoid intermediate validation errors
        try:
            # 1. Export current state to dict
            new_data = prim.model_dump()
            # 2. Apply updates
            new_data.update(attrs)
            # 3. Validate and create new instance
            # This ensures all validators (including multi-field ones) run on the final state
            new_prim = type(prim).model_validate(new_data)

            # Apply changes to original instance by updating __dict__
            # This bypasses per-field validation which might fail on intermediate states
            prim.__dict__.update(new_prim.__dict__)

            return Success(None)

        except ValidationError as e:
            logging.error(f"Validation error for {type(prim).__name__}: {e}")
            return Failure(-1)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(
                f"Unexpected error during update for {type(prim).__name__}: {e}"
            )
            return Failure(-1)

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Unexpected error for {type(prim).__name__}: {e}")
        return Failure(-1)


def update_prims_from_update_groups(
    prims: Dict[UpdateId, T],
    update_groups: List[UpdateAttrGroup],
    *,
    ignore_ids: Collection[UpdateId] | None = None,
) -> Result[None]:
    """Update a list of prims from a list of update groups."""
    for update_cfg in update_groups:
        try:
            ids_to_ignore = set(ignore_ids or [])
            if update_cfg.ids and update_cfg.ids[0] == "*":
                ids = list(prims.keys())
            else:
                ids = list(id_val for id_val in update_cfg.ids)

            for prim_id in ids:
                if prim_id in ids_to_ignore:
                    continue
                if prim_id not in prims:
                    logging.error(
                        f"{type(prims).__name__} {prim_id} to update is not added."
                    )
                    return Failure(-1)

                match update_prim_from_dict(prims[prim_id], update_cfg.attributes):
                    case Success():
                        pass
                    case Failure(code=c):
                        return Failure(c)

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Failed to update prims from update groups: {e}")
            return Failure(-1)

    return Success(None)


def prim_to_dict(prim: T) -> Dict[str, object]:
    """Convert a prim to a dictionary."""
    return prim.model_dump()


def resolve_geometry_path(asset_json_path: str, geometry_filename: str) -> str:
    """Resolve a geometry filename to a full path in the same directory as its JSON file.

    Args:
        asset_json_path: Path to the JSON file that references the geometry
        geometry_filename: The geometry filename from the JSON (geometry.asset field)

    Returns:
        Full path to geometry file, or empty string if geometry_filename is empty
    """
    if not geometry_filename:
        return ""
    try:
        return str(Path(asset_json_path).parent / Path(geometry_filename).name)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(
            f"Failed to resolve geometry path '{geometry_filename}'"
            f" from JSON file '{asset_json_path}': {e}"
        )
        return ""

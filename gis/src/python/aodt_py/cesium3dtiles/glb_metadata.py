# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inject EXT_mesh_features + EXT_structural_metadata into a GLB.

Adds a property table with building_id (STRING), building_name (STRING),
and GlobalSurfaceHash (variable-length UINT64 array) per building.
"""

from __future__ import annotations

import logging
import struct
from pathlib import Path

import numpy as np

from .glb_to_b3dm import (
    _build_glb,
    _decode_mago_filenames,
    _match_features_batch,
    _parse_glb,
    _read_accessor_vec3,
)

logger = logging.getLogger(__name__)


def _align(offset: int, alignment: int = 8) -> int:
    """Round *offset* up to the next multiple of *alignment*."""
    return (offset + alignment - 1) & ~(alignment - 1)


def _pack_string_property(strings: list[str]) -> tuple[bytes, bytes]:
    """Pack a list of strings into (values_bytes, offsets_bytes).

    offsets_bytes contains ``len(strings) + 1`` little-endian uint32 values
    representing byte offsets into the values buffer.
    """
    encoded = [s.encode("utf-8") for s in strings]
    offsets = [0]
    for e in encoded:
        offsets.append(offsets[-1] + len(e))
    values = b"".join(encoded)
    offsets_bytes = struct.pack(f"<{len(offsets)}I", *offsets)
    return values, offsets_bytes


def _pack_uint64_varlen_array(arrays: list[list[int]]) -> tuple[bytes, bytes]:
    """Pack variable-length uint64 arrays into (values_bytes, offsets_bytes).

    offsets_bytes contains ``len(arrays) + 1`` little-endian uint32 values
    representing element offsets into the values buffer.
    """
    offsets = [0]
    all_vals: list[int] = []
    for arr in arrays:
        all_vals.extend(arr)
        offsets.append(offsets[-1] + len(arr))
    values = np.array(all_vals, dtype=np.uint64).tobytes() if all_vals else b""
    offsets_bytes = struct.pack(f"<{len(offsets)}I", *offsets)
    return values, offsets_bytes


def _add_buffer_view(
    gltf: dict,
    binary: bytearray,
    data: bytes,
    *,
    alignment: int = 8,
) -> int:
    """Append *data* to *binary* (with alignment padding) and register a
    new bufferView in *gltf*.  Returns the bufferView index."""
    pad = (_align(len(binary), alignment) - len(binary)) % alignment
    binary.extend(b"\x00" * pad)
    offset = len(binary)
    binary.extend(data)
    views = gltf.setdefault("bufferViews", [])
    idx = len(views)
    views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
    return idx


def inject_structural_metadata(
    glb_path: Path,
    output_path: Path,
    building_features: list[dict],
) -> None:
    """Read *glb_path*, inject EXT_structural_metadata, write to *output_path*.

    Uses KDTree matching to assign per-vertex feature IDs based on
    centroids in *building_features*.

    Parameters
    ----------
    glb_path : Path
        Input GLB (produced by mago-3d-tiler).
    output_path : Path
        Output GLB (may be the same as *glb_path* for in-place update).
    building_features : list[dict]
        Per-building dicts with keys ``building_id``, ``building_name``,
        ``centroid``, and ``global_surface_hash``.
    """
    with open(glb_path, "rb") as f:
        glb_data = f.read()

    gltf, binary_data = _parse_glb(glb_data)
    binary = bytearray(binary_data)

    if not building_features:
        out = _build_glb(gltf, bytes(binary))
        with open(output_path, "wb") as f:
            f.write(out)
        return

    local_feature_order: list[int] = []
    source_to_local: dict[int, int] = {}
    accessors = gltf.setdefault("accessors", [])

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            pos_idx = attrs.get("POSITION")
            if pos_idx is None:
                continue
            positions = _read_accessor_vec3(gltf, bytes(binary), int(pos_idx))
            if not positions:
                continue

            pos_np = np.array(positions, dtype=np.float64)
            src_indices = _match_features_batch(pos_np, building_features)

            feature_ids = np.empty(len(positions), dtype=np.uint32)
            for i, src_idx in enumerate(src_indices):
                src_idx = int(src_idx)
                if src_idx not in source_to_local:
                    source_to_local[src_idx] = len(local_feature_order)
                    local_feature_order.append(src_idx)
                feature_ids[i] = source_to_local[src_idx]

            bv_idx = _add_buffer_view(gltf, binary, feature_ids.tobytes(), alignment=4)
            acc_idx = len(accessors)
            accessors.append({
                "bufferView": bv_idx,
                "componentType": 5125,
                "count": len(feature_ids),
                "type": "SCALAR",
                "min": [int(feature_ids.min())],
                "max": [int(feature_ids.max())],
            })
            attrs["_FEATURE_ID_0"] = acc_idx
            attrs.pop("_BATCHID", None)

            prim.setdefault("extensions", {})["EXT_mesh_features"] = {
                "featureIds": [{
                    "featureCount": len(local_feature_order),
                    "attribute": 0,
                    "propertyTable": 0,
                }],
            }

    if not local_feature_order:
        out = _build_glb(gltf, bytes(binary))
        with open(output_path, "wb") as f:
            f.write(out)
        return

    batch_count = len(local_feature_order)

    bid_strings = [str(building_features[i]["building_id"]) for i in local_feature_order]
    bname_strings = [str(building_features[i]["building_name"]) for i in local_feature_order]
    gsh_arrays = [building_features[i].get("global_surface_hash", []) for i in local_feature_order]

    bid_vals, bid_offsets = _pack_string_property(bid_strings)
    bname_vals, bname_offsets = _pack_string_property(bname_strings)
    gsh_vals, gsh_offsets = _pack_uint64_varlen_array(gsh_arrays)

    bv_bid_vals = _add_buffer_view(gltf, binary, bid_vals, alignment=1)
    bv_bid_off = _add_buffer_view(gltf, binary, bid_offsets, alignment=4)
    bv_bname_vals = _add_buffer_view(gltf, binary, bname_vals, alignment=1)
    bv_bname_off = _add_buffer_view(gltf, binary, bname_offsets, alignment=4)
    bv_gsh_vals = _add_buffer_view(gltf, binary, gsh_vals, alignment=8)
    bv_gsh_off = _add_buffer_view(gltf, binary, gsh_offsets, alignment=4)

    has_mesh_part = any(
        building_features[i].get("mesh_part") for i in local_feature_order
    )

    schema_props: dict = {
        "building_id": {"type": "STRING"},
        "building_name": {"type": "STRING"},
        "GlobalSurfaceHash": {
            "type": "SCALAR",
            "componentType": "UINT64",
            "array": True,
        },
    }
    table_props: dict = {
        "building_id": {
            "values": bv_bid_vals,
            "stringOffsets": bv_bid_off,
            "stringOffsetType": "UINT32",
        },
        "building_name": {
            "values": bv_bname_vals,
            "stringOffsets": bv_bname_off,
            "stringOffsetType": "UINT32",
        },
        "GlobalSurfaceHash": {
            "values": bv_gsh_vals,
            "arrayOffsets": bv_gsh_off,
            "arrayOffsetType": "UINT32",
        },
    }

    if has_mesh_part:
        mp_strings = [
            building_features[i].get("mesh_part", "") for i in local_feature_order
        ]
        mp_vals, mp_offsets = _pack_string_property(mp_strings)
        bv_mp_vals = _add_buffer_view(gltf, binary, mp_vals, alignment=1)
        bv_mp_off = _add_buffer_view(gltf, binary, mp_offsets, alignment=4)
        schema_props["mesh_part"] = {"type": "STRING"}
        table_props["mesh_part"] = {
            "values": bv_mp_vals,
            "stringOffsets": bv_mp_off,
            "stringOffsetType": "UINT32",
        }

    gltf.setdefault("extensions", {})["EXT_structural_metadata"] = {
        "schema": {
            "classes": {
                "building": {
                    "properties": schema_props,
                },
            },
        },
        "propertyTables": [{
            "class": "building",
            "count": batch_count,
            "properties": table_props,
        }],
    }

    used = gltf.setdefault("extensionsUsed", [])
    for ext in ("EXT_mesh_features", "EXT_structural_metadata"):
        if ext not in used:
            used.append(ext)

    gltf.setdefault("buffers", [{"byteLength": 0}])[0]["byteLength"] = len(binary)
    out = _build_glb(gltf, bytes(binary))
    with open(output_path, "wb") as f:
        f.write(out)

    logger.info(
        "Injected structural metadata: %d features, %d total GlobalSurfaceHash values",
        batch_count,
        sum(len(a) for a in gsh_arrays),
    )


def enrich_mago_metadata(
    glb_path: Path,
    building_index: dict,
) -> set[str]:
    """Enrich Mago's ``EXT_structural_metadata`` with building attributes.

    Reads ``FileName`` from Mago's property table, looks up each filename
    in *building_index*, and replaces the property table with
    ``building_id``, ``building_name``, and ``GlobalSurfaceHash``.

    Keeps Mago's ``_FEATURE_ID_0`` vertex attribute and
    ``EXT_mesh_features`` primitive extensions intact.

    Returns the set of ``FileName`` values found in this tile.
    """
    with open(glb_path, "rb") as f:
        glb_data = f.read()

    gltf, binary_data = _parse_glb(glb_data)
    binary = bytearray(binary_data)

    filenames = _decode_mago_filenames(gltf, binary)
    if not filenames:
        return set()

    bid_strings = []
    bname_strings = []
    gsh_arrays = []
    for fn in filenames:
        entry = building_index.get(fn, {})
        bid_strings.append(str(entry.get("building_id", fn)))
        bname_strings.append(str(entry.get("building_name", fn)))
        gsh_arrays.append(entry.get("global_surface_hash", []))

    batch_count = len(filenames)

    bid_vals, bid_offsets = _pack_string_property(bid_strings)
    bname_vals, bname_offsets = _pack_string_property(bname_strings)
    gsh_vals, gsh_offsets = _pack_uint64_varlen_array(gsh_arrays)

    bv_bid_vals = _add_buffer_view(gltf, binary, bid_vals, alignment=1)
    bv_bid_off = _add_buffer_view(gltf, binary, bid_offsets, alignment=4)
    bv_bname_vals = _add_buffer_view(gltf, binary, bname_vals, alignment=1)
    bv_bname_off = _add_buffer_view(gltf, binary, bname_offsets, alignment=4)
    bv_gsh_vals = _add_buffer_view(gltf, binary, gsh_vals, alignment=8)
    bv_gsh_off = _add_buffer_view(gltf, binary, gsh_offsets, alignment=4)

    schema_props: dict = {
        "building_id": {"type": "STRING"},
        "building_name": {"type": "STRING"},
        "GlobalSurfaceHash": {
            "type": "SCALAR",
            "componentType": "UINT64",
            "array": True,
        },
    }
    table_props: dict = {
        "building_id": {
            "values": bv_bid_vals,
            "stringOffsets": bv_bid_off,
            "stringOffsetType": "UINT32",
        },
        "building_name": {
            "values": bv_bname_vals,
            "stringOffsets": bv_bname_off,
            "stringOffsetType": "UINT32",
        },
        "GlobalSurfaceHash": {
            "values": bv_gsh_vals,
            "arrayOffsets": bv_gsh_off,
            "arrayOffsetType": "UINT32",
        },
    }

    gltf.setdefault("extensions", {})["EXT_structural_metadata"] = {
        "schema": {
            "classes": {
                "building": {
                    "properties": schema_props,
                },
            },
        },
        "propertyTables": [{
            "class": "building",
            "count": batch_count,
            "properties": table_props,
        }],
    }

    used = gltf.setdefault("extensionsUsed", [])
    for ext in ("EXT_mesh_features", "EXT_structural_metadata"):
        if ext not in used:
            used.append(ext)

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            mf = prim.get("extensions", {}).get("EXT_mesh_features")
            if mf and "featureIds" in mf:
                for fid_entry in mf["featureIds"]:
                    fid_entry["featureCount"] = batch_count
                    fid_entry["propertyTable"] = 0

    gltf.setdefault("buffers", [{"byteLength": 0}])[0]["byteLength"] = len(binary)
    out = _build_glb(gltf, bytes(binary))
    with open(glb_path, "wb") as f:
        f.write(out)
    '''
    logger.info(
        "Enriched Mago metadata: %d buildings in %s",
        batch_count, glb_path.name,
    )
    '''
    return set(filenames)

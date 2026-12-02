# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


def surface_hash_batch_string(values) -> str:
    """Return one feature's GlobalSurfaceHash keys as one decimal string.

    The keys are 64-bit integers, most of them above 2**53. A browser
    parses a JSON number as a double, so a key written as a JSON number
    is rounded and no longer matches its material assignment. The keys
    are therefore written as one comma-joined string of decimal digits
    per feature, e.g. ``"18446708889337462785,7"``; that is also the
    smallest form for a browser to hold. *values* may be a list of ints,
    a list of decimal strings, or an already joined string. None or an
    empty list gives ``""``.
    """
    if values is None:
        return ""
    if isinstance(values, str):
        values = [v for v in values.split(",") if v.strip()]
    return ",".join(str(int(v)) for v in values)


def read_glb(glb_path: Path) -> bytes:
    """Return the raw bytes of a GLB file."""
    with open(glb_path, "rb") as f:
        return f.read()


def _parse_glb(glb_data: bytes) -> tuple[dict, bytes]:
    """Parse GLB bytes into a glTF JSON dict and BIN chunk."""
    chunk_length = struct.unpack("<I", glb_data[12:16])[0]
    json_data = glb_data[20 : 20 + chunk_length].decode("utf-8")
    gltf = json.loads(json_data)
    bin_chunk_start = 20 + chunk_length + 8
    bin_chunk_len = struct.unpack("<I", glb_data[20 + chunk_length : bin_chunk_start - 4])[0]
    binary = glb_data[bin_chunk_start : bin_chunk_start + bin_chunk_len]
    return gltf, binary


def _build_glb(gltf: dict, binary_data: bytes) -> bytes:
    """Pack a glTF dict and BIN payload into GLB 2.0 bytes."""
    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    padding = (4 - len(new_json) % 4) % 4
    new_json += b" " * padding
    out = bytearray()
    out.extend(b"glTF")
    out.extend(struct.pack("<I", 2))
    out.extend(struct.pack("<I", 12 + 8 + len(new_json) + 8 + len(binary_data)))
    out.extend(struct.pack("<I", len(new_json)))
    out.extend(b"JSON")
    out.extend(new_json)
    out.extend(struct.pack("<I", len(binary_data)))
    out.extend(b"BIN\x00")
    out.extend(binary_data)
    return bytes(out)


def _remove_ext_ref(container: dict, ext_name: str) -> None:
    """Drop *ext_name* from a glTF object's ``extensions`` dict."""
    exts = container.get("extensions")
    if not isinstance(exts, dict):
        return
    if ext_name in exts:
        exts.pop(ext_name, None)
    if not exts:
        container.pop("extensions", None)


def _strip_feature_extensions(gltf: dict) -> None:
    """Remove glTF feature-id extensions so Cesium uses only ``_BATCHID``."""
    # Strip glTF feature-id extensions so Cesium sees only the B3DM
    # batch-table path (_BATCHID). Mixing both produces duplicate
    # shader symbols such as featureId_0.
    feature_exts = (
        "EXT_mesh_features",
        "EXT_feature_metadata",
        "EXT_structural_metadata",
    )

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            for ext in feature_exts:
                _remove_ext_ref(prim, ext)
            # Drop FEATURE_ID_* attributes; batch-table ids stay on _BATCHID.
            attrs = prim.get("attributes")
            if isinstance(attrs, dict):
                for key in list(attrs.keys()):
                    if str(key).startswith("_FEATURE_ID_") or str(key).startswith("FEATURE_ID_"):
                        attrs.pop(key, None)

    # Also drop top-level extension payloads/usages.
    top_exts = gltf.get("extensions")
    if isinstance(top_exts, dict):
        for ext in feature_exts:
            top_exts.pop(ext, None)
        if not top_exts:
            gltf.pop("extensions", None)

    for key in ("extensionsUsed", "extensionsRequired"):
        vals = gltf.get(key)
        if isinstance(vals, list):
            gltf[key] = [v for v in vals if v not in feature_exts]
            if not gltf[key]:
                gltf.pop(key, None)


def _read_accessor_vec3(gltf: dict, binary: bytes, accessor_idx: int) -> list[tuple[float, float, float]]:
    """Read FLOAT VEC3 accessor values from the BIN chunk."""
    accessor = gltf["accessors"][accessor_idx]
    if accessor.get("type") != "VEC3" or accessor.get("componentType") != 5126:
        return []
    view = gltf["bufferViews"][accessor["bufferView"]]
    count = int(accessor["count"])
    stride = int(view.get("byteStride", 12))
    base = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    out: list[tuple[float, float, float]] = []
    for i in range(count):
        pos = base + i * stride
        out.append(struct.unpack_from("<fff", binary, pos))
    return out


def _read_accessor_scalars(gltf: dict, binary: bytes, accessor_idx: int) -> list[int]:
    """Read SCALAR accessor values (u8/u16/u32) from the BIN chunk."""
    accessor = gltf["accessors"][accessor_idx]
    if accessor.get("type") != "SCALAR":
        return []
    view = gltf["bufferViews"][accessor["bufferView"]]
    comp = accessor["componentType"]
    fmt_map = {5121: ("B", 1), 5123: ("H", 2), 5125: ("I", 4)}
    if comp not in fmt_map:
        return []
    fmt, comp_size = fmt_map[comp]
    count = int(accessor["count"])
    base = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    stride = int(view.get("byteStride", comp_size))
    out: list[int] = []
    for i in range(count):
        pos = base + i * stride
        out.append(struct.unpack_from("<" + fmt, binary, pos)[0])
    return out


def _decode_mago_filenames(gltf: dict, binary: bytes) -> list[str]:
    """Decode ``FileName`` strings from Mago's ``EXT_structural_metadata``."""
    ext_meta = gltf.get("extensions", {}).get("EXT_structural_metadata", {})
    tables = ext_meta.get("propertyTables", [])
    if not tables:
        return []

    table = tables[0]
    count = table.get("count", 0)
    props = table.get("properties", {})
    fn_prop = props.get("FileName")
    if not fn_prop or count == 0:
        return []

    bv_vals = gltf["bufferViews"][fn_prop["values"]]
    raw_vals = binary[bv_vals["byteOffset"]: bv_vals["byteOffset"] + bv_vals["byteLength"]]

    bv_off = gltf["bufferViews"][fn_prop["stringOffsets"]]
    raw_off = binary[bv_off["byteOffset"]: bv_off["byteOffset"] + bv_off["byteLength"]]

    n_offsets = count + 1
    offsets = struct.unpack(f"<{n_offsets}I", raw_off[:n_offsets * 4])
    return [raw_vals[offsets[i]:offsets[i + 1]].decode("utf-8") for i in range(count)]


def decode_filenames_from_glb(glb_path: Path) -> set[str]:
    """Read a Mago-produced GLB and return the set of ``FileName`` values."""
    with open(glb_path, "rb") as f:
        data = f.read()
    if data[:4] != b"glTF":
        return set()
    gltf, binary = _parse_glb(data)
    return set(_decode_mago_filenames(gltf, binary))


def _match_features_batch(
    positions: np.ndarray,
    features: list[dict],
) -> np.ndarray:
    """Nearest-centroid feature index for each vertex position."""
    centroids = np.array([f["centroid"] for f in features], dtype=np.float64)
    tree = cKDTree(centroids)
    _, indices = tree.query(positions)
    return indices.astype(np.int32)


def _inject_batch_ids_from_features(
    gltf: dict,
    binary: bytes,
    fallback_batch_features: list[dict] | None,
) -> tuple[dict, bytes, dict]:
    """Add ``_BATCHID`` from nearest features and return a compact batch table."""
    if not fallback_batch_features:
        return gltf, binary, {}

    local_feature_order: list[int] = []
    source_to_local: dict[int, int] = {}
    binary_out = bytearray(binary)
    accessors = gltf.setdefault("accessors", [])
    views = gltf.setdefault("bufferViews", [])
    buffers = gltf.setdefault("buffers", [{"byteLength": len(binary_out)}])

    batch_accessor_by_pos_accessor: dict[int, int] = {}
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            pos_accessor_idx = attrs.get("POSITION")
            if pos_accessor_idx is None:
                continue
            pos_accessor_idx = int(pos_accessor_idx)
            if pos_accessor_idx in batch_accessor_by_pos_accessor:
                attrs["_BATCHID"] = batch_accessor_by_pos_accessor[pos_accessor_idx]
                continue

            positions = _read_accessor_vec3(gltf, bytes(binary_out), pos_accessor_idx)
            if not positions:
                continue

            logger.info("Batch ID injection: %d vertices × %d features (KDTree)",
                        len(positions), len(fallback_batch_features))
            pos_np = np.array(positions, dtype=np.float64)
            src_indices = _match_features_batch(pos_np, fallback_batch_features)

            batch_ids = np.empty(len(positions), dtype=np.uint32)
            for i, src_idx in enumerate(src_indices):
                src_idx = int(src_idx)
                if src_idx not in source_to_local:
                    source_to_local[src_idx] = len(local_feature_order)
                    local_feature_order.append(src_idx)
                batch_ids[i] = source_to_local[src_idx]

            vert_count = len(batch_ids)
            byte_offset = len(binary_out)
            binary_out.extend(batch_ids.tobytes())

            view_idx = len(views)
            views.append(
                {
                    "buffer": 0,
                    "byteOffset": byte_offset,
                    "byteLength": vert_count * 4,
                }
            )
            acc_idx = len(accessors)
            accessors.append(
                {
                    "bufferView": view_idx,
                    "componentType": 5125,
                    "count": vert_count,
                    "type": "SCALAR",
                    "min": [int(batch_ids.min())],
                    "max": [int(batch_ids.max())],
                }
            )
            attrs["_BATCHID"] = acc_idx
            batch_accessor_by_pos_accessor[pos_accessor_idx] = acc_idx

    buffers[0]["byteLength"] = len(binary_out)

    if not local_feature_order:
        return gltf, bytes(binary_out), {}
    batch_table: dict = {
        "building_id": [str(fallback_batch_features[i]["building_id"]) for i in local_feature_order],
        "building_name": [str(fallback_batch_features[i]["building_name"]) for i in local_feature_order],
    }
    gsh_values = [fallback_batch_features[i].get("global_surface_hash", []) for i in local_feature_order]
    if any(gsh_values):
        batch_table["GlobalSurfaceHash"] = gsh_values
    return gltf, bytes(binary_out), batch_table


def _extract_batch_table(gltf: dict, binary: bytes) -> tuple[int, dict]:
    """Build a B3DM batch table from ``_BATCHID`` and glTF extras."""
    batch_ids: list[int] = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            bid_acc = attrs.get("_BATCHID")
            if bid_acc is None:
                continue
            batch_ids.extend(_read_accessor_scalars(gltf, binary, int(bid_acc)))

    if not batch_ids:
        return 0, {}

    batch_length = int(max(batch_ids)) + 1
    extras = gltf.get("extras", {})
    aodt_table = extras.get("aodt_batch_table", {}) if isinstance(extras, dict) else {}
    ids = aodt_table.get("building_id", [])
    names = aodt_table.get("building_name", [])
    # Legacy extras hold int lists, current ones joined strings.
    gsh = aodt_table.get("GlobalSurfaceHash", [])
    if not isinstance(ids, list):
        ids = []
    if not isinstance(names, list):
        names = []
    if not isinstance(gsh, list):
        gsh = []

    out_ids: list[str] = []
    out_names: list[str] = []
    out_gsh: list[str] = []
    for i in range(batch_length):
        out_ids.append(str(ids[i]) if i < len(ids) else str(i))
        out_names.append(str(names[i]) if i < len(names) else out_ids[-1])
        out_gsh.append(surface_hash_batch_string(gsh[i]) if i < len(gsh) else "")
    result: dict = {"building_id": out_ids, "building_name": out_names}
    if any(out_gsh):
        result["GlobalSurfaceHash"] = out_gsh
    return batch_length, result


def write_b3dm(path: Path, glb_data: bytes, rtc_center: list[float], batch_table: dict | None = None) -> None:
    """Write a B3DM wrapping *glb_data* with RTC_CENTER and optional batch table."""
    batch_table = batch_table or {}
    batch_length = 0
    if "building_id" in batch_table:
        batch_length = max(batch_length, len(batch_table["building_id"]))
    if "building_name" in batch_table:
        batch_length = max(batch_length, len(batch_table["building_name"]))
    feature_json = (
        f'{{"BATCH_LENGTH":{batch_length},"RTC_CENTER":[{rtc_center[0]},{rtc_center[1]},{rtc_center[2]}]}}'
    ).encode("utf-8")
    pad = (8 - len(feature_json) % 8) % 8
    feature_json += b" " * pad

    gsh = batch_table.get("GlobalSurfaceHash")
    if gsh is not None:
        joined = [surface_hash_batch_string(v) for v in gsh]
        batch_table = {**batch_table, "GlobalSurfaceHash": joined}
    batch_json = json.dumps(batch_table, separators=(",", ":")).encode("utf-8") if batch_table else b""
    batch_pad = (8 - len(batch_json) % 8) % 8 if batch_json else 0
    batch_json += b" " * batch_pad

    byte_length = 28 + len(feature_json) + len(batch_json) + len(glb_data)
    with open(path, "wb") as f:
        f.write(b"b3dm")
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<I", byte_length))
        f.write(struct.pack("<I", len(feature_json)))
        f.write(struct.pack("<I", 0))
        f.write(struct.pack("<I", len(batch_json)))
        f.write(struct.pack("<I", 0))
        f.write(feature_json)
        f.write(batch_json)
        f.write(glb_data)


def convert(
    glb_path: Path,
    b3dm_path: Path,
    fallback_batch_features: list[dict] | None = None,
    building_index: dict | None = None,
) -> list[float]:
    """Wrap a GLB into a B3DM with batch-table metadata.

    World placement is left to the GLB's own node hierarchy (mago emits an
    ECEF translation in the root node and an ENU rotation/translation in the
    next node).  ``RTC_CENTER`` is therefore always ``[0, 0, 0]``: combining
    a non-zero RTC_CENTER with non-identity node transforms is mathematically
    incorrect for B3DM and was the cause of layer-misalignment bugs.
    """
    glb_data = read_glb(glb_path)
    gltf, binary = _parse_glb(glb_data)

    if building_index:
        filenames = _decode_mago_filenames(gltf, binary)
        for mesh in gltf.get("meshes", []):
            for prim in mesh.get("primitives", []):
                attrs = prim.get("attributes", {})
                fid = attrs.pop("_FEATURE_ID_0", None)
                if fid is not None:
                    attrs["_BATCHID"] = fid
        _strip_feature_extensions(gltf)
        ids = []
        names = []
        gsh: list[list[int]] = []
        for fn in filenames:
            entry = building_index.get(fn, {})
            ids.append(str(entry.get("building_id", fn)))
            names.append(str(entry.get("building_name", fn)))
            gsh.append(entry.get("global_surface_hash", []))
        batch_table: dict = {"building_id": ids, "building_name": names}
        if any(gsh):
            batch_table["GlobalSurfaceHash"] = gsh
    else:
        _strip_feature_extensions(gltf)
        _batch_length, batch_table = _extract_batch_table(gltf, binary)
        if not batch_table and fallback_batch_features:
            gltf, binary, batch_table = _inject_batch_ids_from_features(
                gltf, binary, fallback_batch_features,
            )

    rtc_center = [0.0, 0.0, 0.0]
    out_glb = _build_glb(gltf, binary)
    write_b3dm(b3dm_path, out_glb, rtc_center, batch_table=batch_table)
    return rtc_center

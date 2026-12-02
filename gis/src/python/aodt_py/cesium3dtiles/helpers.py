# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .._subprocess import run as _run_cmd

from pxr import Usd, UsdGeom

from ..utils import assert_local_frame

logger = logging.getLogger(__name__)

from .glb_to_b3dm import convert as glb_to_b3dm_convert
from .glb_metadata import inject_structural_metadata
from .usd_to_gltf import (
    BakedMesh,
    export_to_gltf,
    chunk_to_gltf,
    export_per_building_gltfs,
    chunk_per_building_gltfs,
    features_from_baked_meshes,
)


def _extract_georef(usd_path: Path) -> tuple[str | None, float | None, float | None, str | None, float]:
    """Read georef metadata from a USD file.

    Returns ``(crs, lat, lon, vertical_datum, center_z)``.
    ``center_z`` is the Z offset (metres) that was subtracted from all
    vertices during scene centering.  Cesium/QM exports must add it
    back so that heights are absolute (ellipsoidal).
    """
    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        raise RuntimeError(f"Failed to open USD: {usd_path}")
    prim = stage.GetPrimAtPath("/World")
    if not prim or not prim.IsValid() or not prim.HasAttribute("asim:crs"):
        fallback = stage.GetPrimAtPath("/World/ground_plane")
        if fallback and fallback.IsValid() and fallback.HasAttribute("asim:crs"):
            prim = fallback
    if not prim or not prim.IsValid():
        raise RuntimeError("Missing /World and /World/ground_plane")
    crs = prim.GetAttribute("asim:crs").Get() if prim.HasAttribute("asim:crs") else None
    if crs is not None:
        from ..crs import normalize_crs, require_projected
        crs = normalize_crs(crs, name="asim:crs")
        require_projected(crs, name="asim:crs")
    lat = prim.GetAttribute("asim:center_lat").Get() if prim.HasAttribute("asim:center_lat") else None
    lon = prim.GetAttribute("asim:center_lon").Get() if prim.HasAttribute("asim:center_lon") else None
    vdatum = prim.GetAttribute("asim:vertical_datum").Get() if prim.HasAttribute("asim:vertical_datum") else None
    center_z = float(prim.GetAttribute("asim:center_z").Get()) if prim.HasAttribute("asim:center_z") else 0.0
    return crs, lat, lon, vdatum, center_z


def _local_tmerc_proj(lon: float, lat: float) -> str:
    """Proj4 transverse Mercator centered at ``(lon, lat)`` on WGS84.

    ``+datum=WGS84`` (not ``+ellps``) so transformations to real CRSs get
    the proper datum shift instead of a ballpark op.
    """
    return (
        f"+proj=tmerc +lat_0={lat} +lon_0={lon} +k=1 +x_0=0 +y_0=0 "
        "+datum=WGS84 +units=m +no_defs +type=crs"
    )


def _build_mago_cmd(
    gltf_dir: Path,
    out_dir: Path,
    mago_jar: str,
    *,
    crs: str | None,
    lat: float | None,
    lon: float | None,
    vertical_datum: str | None = None,
    max_lod: int = 0,
) -> list[str]:
    """Java command line for mago-3d-tiler with CRS and geoid flags."""
    import platform
    java_flags: list[str] = []
    # Mago 1.15.4 bundles only linux/x64 LWJGL natives. On ARM64 the container
    # pre-extracts arm64 .so files to /opt/lwjgl-arm64-natives at build time;
    # point the JVM there so Assimp/LWJGL can load them.
    if platform.machine() == "aarch64":
        java_flags.append("-Djava.library.path=/opt/lwjgl-arm64-natives")
    cmd = [
        "java",
        *java_flags,
        "-jar",
        mago_jar,
        "-input",
        str(gltf_dir),
        "-inputType",
        "gltf",
        "-output",
        str(out_dir),
        "-ot",
        "b3dm",
        "-tv",
        "1.1",
        "-xl",
        str(max_lod),
    ]
    # Vertices are already reprojected into the anchor-centred tmerc on our
    # side — mago only ever sees that trivial CRS.
    if lat is not None and lon is not None:
        logger.debug("Cesium3DTiles CRS: anchor-centred tmerc")
        # proj4j (mago) rejects the pyproj-only +type=crs token.
        proj = re.sub(r"\s+", " ",
                      _local_tmerc_proj(lon, lat).replace("+type=crs", "")).strip()
        cmd.extend(["-p", proj])
    else:
        raise ValueError(
            "Cesium 3D Tiles export requires asim:center_lat/asim:center_lon "
            "on the USD (found asim:crs but no anchor); vertices cannot be "
            "reprojected without an anchor"
        )

    from ..crs import UNKNOWN_VERTICAL_DATUM

    if vertical_datum and vertical_datum not in ("ellipsoid", UNKNOWN_VERTICAL_DATUM):
        if vertical_datum.lower() == "egm96":
            cmd.extend(["-ge", "EGM96"])
        else:
            cmd.extend(["-ge", vertical_datum])
        logger.info("Cesium3DTiles geoid: %s", vertical_datum)

    return cmd


# ---------------------------------------------------------------------------
# Instanced vegetation helpers (pure-Python EXT_mesh_gpu_instancing)
# ---------------------------------------------------------------------------

def _enu_to_ecef_matrix(lat: float, lon: float, height: float = 0.0) -> list[float]:
    """Compute a column-major 4x4 ENU-to-ECEF matrix at *(lat, lon, height)*.

    The returned 16-element list is suitable for a 3D Tiles ``transform``.
    *height* is ellipsoidal height in metres.
    """
    import math

    import pyproj

    ecef_crs = pyproj.CRS("EPSG:4978")
    geo_crs = pyproj.CRS("EPSG:4979")
    to_ecef = pyproj.Transformer.from_crs(geo_crs, ecef_crs, always_xy=True)
    ox, oy, oz = to_ecef.transform(lon, lat, height)

    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    sin_lat = math.sin(lat_r)
    cos_lat = math.cos(lat_r)
    sin_lon = math.sin(lon_r)
    cos_lon = math.cos(lon_r)

    # ENU basis vectors in ECEF (columns of the rotation matrix)
    # East
    ex, ey, ez = -sin_lon, cos_lon, 0.0
    # North
    nx, ny, nz = -sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat
    # Up
    ux, uy, uz = cos_lat * cos_lon, cos_lat * sin_lon, sin_lat

    # Column-major 4x4 (as required by 3D Tiles spec)
    return [
        ex, ey, ez, 0.0,
        nx, ny, nz, 0.0,
        ux, uy, uz, 0.0,
        ox, oy, oz, 1.0,
    ]


@dataclass
class _ProtoPrimitive:
    """One named sub-mesh of a PointInstancer prototype."""
    name: str
    verts: "np.ndarray"    # (V, 3) float32, Y-up metres
    normals: "np.ndarray"  # (V, 3) float32, Y-up
    indices: "np.ndarray"  # (F,) int32, triangle indices (0-based within this primitive)


def _compute_smooth_normals(
    verts: "np.ndarray",
    indices: "np.ndarray",
) -> "np.ndarray":
    """Compute per-vertex smooth normals by averaging incident face normals."""
    import numpy as np

    tris = indices.reshape(-1, 3)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    normals = np.zeros_like(verts, dtype=np.float64)
    for i in range(3):
        np.add.at(normals, tris[:, i], face_normals)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(lengths, 1e-8)
    return normals.astype(np.float32)


def _extract_or_compute_normals(
    mesh: "UsdGeom.Mesh",
    verts_yup: "np.ndarray",
    tri_indices: "np.ndarray",
    up_axis,
) -> "np.ndarray":
    """Try to read normals from USD; fall back to computed smooth normals.

    *verts_yup* and *tri_indices* are already in glTF Y-up space.
    """
    import numpy as np

    nrm_attr = mesh.GetNormalsAttr()
    nrm_data = nrm_attr.Get() if nrm_attr else None

    if nrm_data and len(nrm_data) == verts_yup.shape[0]:
        n = np.array(nrm_data, dtype=np.float64)
        if up_axis == UsdGeom.Tokens.z:
            n = n[:, [0, 2, 1]]
            n[:, 2] *= -1
        lengths = np.linalg.norm(n, axis=1, keepdims=True)
        n /= np.maximum(lengths, 1e-8)
        return n.astype(np.float32)

    return _compute_smooth_normals(verts_yup, tri_indices)


def _extract_prototype_primitives(
    stage: Usd.Stage,
    instancer_path: str,
) -> list[_ProtoPrimitive]:
    """Collect each visible prototype mesh as a separate primitive.

    Returns a list of ``_ProtoPrimitive`` in glTF Y-up metres.
    """
    import numpy as np
    from .usd_to_gltf import _triangulate_faces

    prim = stage.GetPrimAtPath(instancer_path)
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.PointInstancer):
        return []

    instancer = UsdGeom.PointInstancer(prim)
    proto_targets = instancer.GetPrototypesRel().GetTargets()
    if not proto_targets:
        return []

    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    up_axis = UsdGeom.GetStageUpAxis(stage)

    primitives: list[_ProtoPrimitive] = []
    for proto_path in proto_targets:
        proto_prim = stage.GetPrimAtPath(proto_path)
        if not proto_prim:
            continue
        for desc in Usd.PrimRange(proto_prim):
            if not desc.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(desc)
            if mesh.ComputeVisibility(Usd.TimeCode.Default()) == UsdGeom.Tokens.invisible:
                continue
            pts = mesh.GetPointsAttr().Get()
            cts = mesh.GetFaceVertexCountsAttr().Get()
            idx = mesh.GetFaceVertexIndicesAttr().Get()
            if not pts or not cts or not idx:
                continue

            v = np.array(pts, dtype=np.float64) * mpu
            if up_axis == UsdGeom.Tokens.z:
                v = v[:, [0, 2, 1]]
                v[:, 2] *= -1

            tri = _triangulate_faces(
                np.array(cts, dtype=np.int32),
                np.array(idx, dtype=np.int32),
                0,
            )

            nrm = _extract_or_compute_normals(mesh, v, tri, up_axis)

            assert_local_frame(v, what=f"prototype verts {desc.GetPath()}")
            primitives.append(_ProtoPrimitive(
                name=desc.GetName(),
                verts=v.astype(np.float32),
                normals=nrm,
                indices=tri.astype(np.int32),
            ))

    return primitives


def _write_instanced_glb(
    output_path: Path,
    primitives: list[_ProtoPrimitive],
    translations: "np.ndarray",
    scales: "np.ndarray",
) -> None:
    """Write a binary GLB with ``EXT_mesh_gpu_instancing``.

    Each ``_ProtoPrimitive`` becomes a separate glTF primitive with its
    own material and vertex normals.  ``EXT_mesh_features`` +
    ``EXT_structural_metadata`` attach a ``mesh_part`` STRING property
    per primitive, matching the baked vegetation path.

    Parameters
    ----------
    primitives : list of prototype sub-meshes
    translations : (N, 3) float32 — per-instance translation (Y-up, tile-local)
    scales : (N, 3) float32 — per-instance scale
    """
    import struct

    import numpy as np

    def _pad4(b: bytes) -> bytes:
        r = len(b) % 4
        return b + b"\x00" * (4 - r) if r else b

    buffer_parts: list[bytes] = []
    buffer_views: list[dict] = []
    accessors: list[dict] = []
    gltf_primitives: list[dict] = []
    materials: list[dict] = []
    offset = 0

    for pi, prim in enumerate(primitives):
        vb = _pad4(prim.verts.astype(np.float32).tobytes())
        nb = _pad4(prim.normals.astype(np.float32).tobytes())
        ib = _pad4(prim.indices.astype(np.uint32).tobytes())
        fid = _pad4(np.full(prim.verts.shape[0], pi, dtype=np.uint32).tobytes())

        bv_verts = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(vb)})
        offset += len(vb)

        bv_norms = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(nb)})
        offset += len(nb)

        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(ib)})
        offset += len(ib)

        bv_fid = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(fid)})
        offset += len(fid)

        acc_pos = len(accessors)
        accessors.append({
            "bufferView": bv_verts,
            "componentType": 5126,
            "count": int(prim.verts.shape[0]),
            "type": "VEC3",
            "max": prim.verts.max(axis=0).tolist(),
            "min": prim.verts.min(axis=0).tolist(),
        })

        acc_nrm = len(accessors)
        accessors.append({
            "bufferView": bv_norms,
            "componentType": 5126,
            "count": int(prim.normals.shape[0]),
            "type": "VEC3",
        })

        acc_idx = len(accessors)
        accessors.append({
            "bufferView": bv_idx,
            "componentType": 5125,
            "count": int(prim.indices.shape[0]),
            "type": "SCALAR",
        })

        acc_fid = len(accessors)
        accessors.append({
            "bufferView": bv_fid,
            "componentType": 5125,
            "count": int(prim.verts.shape[0]),
            "type": "SCALAR",
            "min": [pi],
            "max": [pi],
        })

        gltf_primitives.append({
            "attributes": {
                "POSITION": acc_pos,
                "NORMAL": acc_nrm,
                "_FEATURE_ID_0": acc_fid,
            },
            "indices": acc_idx,
            "material": pi,
            "extensions": {
                "EXT_mesh_features": {
                    "featureIds": [{
                        "featureCount": len(primitives),
                        "attribute": 0,
                        "propertyTable": 0,
                    }],
                },
            },
        })

        materials.append({
            "name": prim.name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
        })

        buffer_parts.append(vb)
        buffer_parts.append(nb)
        buffer_parts.append(ib)
        buffer_parts.append(fid)

    # Instance data
    trans_bytes = _pad4(translations.astype(np.float32).tobytes())
    scale_bytes = _pad4(scales.astype(np.float32).tobytes())
    n_instances = translations.shape[0]

    bv_trans = len(buffer_views)
    buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(trans_bytes)})
    offset += len(trans_bytes)

    bv_scale = len(buffer_views)
    buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(scale_bytes)})
    offset += len(scale_bytes)

    acc_trans = len(accessors)
    accessors.append({
        "bufferView": bv_trans,
        "componentType": 5126,
        "count": n_instances,
        "type": "VEC3",
        "max": translations.max(axis=0).tolist(),
        "min": translations.min(axis=0).tolist(),
    })

    acc_scale = len(accessors)
    accessors.append({
        "bufferView": bv_scale,
        "componentType": 5126,
        "count": n_instances,
        "type": "VEC3",
        "max": scales.max(axis=0).tolist(),
        "min": scales.min(axis=0).tolist(),
    })

    buffer_parts.append(trans_bytes)
    buffer_parts.append(scale_bytes)

    # --- property table (EXT_structural_metadata) ---
    # Match the baked path's "building" class: building_id, building_name,
    # GlobalSurfaceHash, mesh_part.
    part_count = len(primitives)

    def _pack_strings(strings: list[str]) -> tuple[bytes, bytes]:
        encoded = [s.encode("utf-8") for s in strings]
        offsets = [0]
        for e in encoded:
            offsets.append(offsets[-1] + len(e))
        values = b"".join(encoded)
        offsets_bytes = struct.pack(f"<{len(offsets)}I", *offsets)
        return values, offsets_bytes

    def _add_buf(data: bytes, alignment: int = 4) -> int:
        nonlocal offset
        aligned = (offset + alignment - 1) & ~(alignment - 1)
        pad = aligned - offset
        if pad:
            buffer_parts.append(b"\x00" * pad)
            offset = aligned
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
        buffer_parts.append(data)
        offset += len(data)
        return bv_idx

    bid_strings = [p.name for p in primitives]
    bname_strings = [p.name for p in primitives]
    mp_strings = [p.name for p in primitives]

    bid_vals, bid_off = _pack_strings(bid_strings)
    bname_vals, bname_off = _pack_strings(bname_strings)
    mp_vals, mp_off = _pack_strings(mp_strings)

    # GlobalSurfaceHash: empty arrays for each feature
    gsh_off_list = [0] * (part_count + 1)
    gsh_vals = b""
    gsh_off_bytes = struct.pack(f"<{len(gsh_off_list)}I", *gsh_off_list)

    bv_bid_vals = _add_buf(bid_vals, 1)
    bv_bid_off = _add_buf(bid_off, 4)
    bv_bname_vals = _add_buf(bname_vals, 1)
    bv_bname_off = _add_buf(bname_off, 4)
    if gsh_vals:
        bv_gsh_vals = _add_buf(gsh_vals, 8)
    else:
        bv_gsh_vals = _add_buf(b"\x00" * 8, 8)
    bv_gsh_off = _add_buf(gsh_off_bytes, 4)
    bv_mp_vals = _add_buf(mp_vals, 1)
    bv_mp_off = _add_buf(mp_off, 4)

    buf = b"".join(buffer_parts)

    gltf = {
        "asset": {"version": "2.0"},
        "extensionsUsed": [
            "EXT_mesh_gpu_instancing",
            "EXT_mesh_features",
            "EXT_structural_metadata",
        ],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {
                "mesh": 0,
                "extensions": {
                    "EXT_mesh_gpu_instancing": {
                        "attributes": {
                            "TRANSLATION": acc_trans,
                            "SCALE": acc_scale,
                        },
                    },
                },
            },
        ],
        "meshes": [{"primitives": gltf_primitives}],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(buf)}],
        "materials": materials,
        "extensions": {
            "EXT_structural_metadata": {
                "schema": {
                    "classes": {
                        "building": {
                            "properties": {
                                "building_id": {"type": "STRING"},
                                "building_name": {"type": "STRING"},
                                "GlobalSurfaceHash": {
                                    "type": "SCALAR",
                                    "componentType": "UINT64",
                                    "array": True,
                                },
                                "mesh_part": {"type": "STRING"},
                            },
                        },
                    },
                },
                "propertyTables": [{
                    "class": "building",
                    "count": part_count,
                    "properties": {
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
                        "mesh_part": {
                            "values": bv_mp_vals,
                            "stringOffsets": bv_mp_off,
                            "stringOffsetType": "UINT32",
                        },
                    },
                }],
            },
        },
    }

    gltf_json = json.dumps(gltf).encode("utf-8")
    json_pad = (4 - len(gltf_json) % 4) % 4
    gltf_json += b" " * json_pad

    total = 12 + 8 + len(gltf_json) + 8 + len(buf)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(gltf_json), 0x4E4F534A))
        f.write(gltf_json)
        f.write(struct.pack("<II", len(buf), 0x004E4942))
        f.write(buf)


def _layer_prims(stage: Usd.Stage, layer_kind: str) -> list[str]:
    """USD prim paths for a layer (ground_plane, exterior, or interior)."""
    if layer_kind == "ground_plane":
        single = "/World/ground_plane"
        tail = "ground_plane"
    elif layer_kind == "exterior":
        single = "/World/buildings/exterior"
        tail = "buildings/exterior"
    else:
        single = "/World/buildings/interior"
        tail = "buildings/interior"

    if stage.GetPrimAtPath(single).IsValid():
        return [single]

    world = stage.GetPrimAtPath("/World")
    if not world or not world.IsValid():
        return []
    out = []
    for child in world.GetChildren():
        p = f"{child.GetPath()}/{tail}"
        if stage.GetPrimAtPath(p).IsValid():
            out.append(p)
    return out


def _run_mago_tiler(
    gltf_dir: Path,
    out_dir: Path,
    mago_jar: str,
    *,
    crs: str | None,
    lat: float | None,
    lon: float | None,
    vertical_datum: str | None = None,
    max_lod: int = 0,
) -> None:
    """Run mago-3d-tiler and raise on non-zero exit."""
    cmd = _build_mago_cmd(
        gltf_dir, out_dir, mago_jar,
        crs=crs, lat=lat, lon=lon, vertical_datum=vertical_datum,
        max_lod=max_lod,
    )
    result = _run_cmd(cmd, label="mago-3d-tiler")
    if result.returncode != 0:
        tail = "\n".join((result.stdout + "\n" + result.stderr).splitlines()[-30:]).strip()
        raise RuntimeError(
            f"mago-3d-tiler failed (exit {result.returncode})"
            + (f":\n{tail}" if tail else "")
        )


def _draco_compress_single_glb(glb_path: Path) -> bool:
    """Draco-compress mesh geometry in a single GLB, preserving all
    glTF extensions (EXT_mesh_features, EXT_structural_metadata) and
    custom vertex attributes (_FEATURE_ID_0).

    Uses ``DracoPy`` with ``preserve_order=True`` so per-vertex
    attribute arrays (like feature IDs) remain index-aligned after
    compression.  Only POSITION and face indices are Draco-encoded;
    NORMAL, _FEATURE_ID_0, and property-table buffer views are kept
    as uncompressed data alongside the Draco buffer.
    """
    import copy

    import DracoPy  # type: ignore[import-untyped]
    import numpy as np

    from .glb_to_b3dm import _build_glb, _parse_glb, _read_accessor_scalars, _read_accessor_vec3

    with open(glb_path, "rb") as f:
        glb_data = f.read()

    gltf, old_binary = _parse_glb(glb_data)

    declared_len = int(gltf.get("buffers", [{}])[0].get("byteLength", 0))
    if declared_len and declared_len > len(old_binary):
        raise ValueError(
            f"GLB declared buffer byteLength {declared_len} > BIN chunk "
            f"length {len(old_binary)}; refusing to repack corrupt input"
        )
    for bv_idx, bv in enumerate(gltf.get("bufferViews", [])):
        bv_end = bv.get("byteOffset", 0) + bv["byteLength"]
        if bv_end > len(old_binary):
            raise ValueError(
                f"GLB bufferView {bv_idx} ends at {bv_end}, beyond BIN "
                f"chunk ({len(old_binary)}); refusing to repack corrupt input"
            )

    old_accessors = copy.deepcopy(gltf.get("accessors", []))
    old_views = copy.deepcopy(gltf.get("bufferViews", []))

    # -- Identify buffer views consumed by POSITION / index accessors ------
    draco_bv_set: set[int] = set()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            for key in ("POSITION",):
                acc_idx = attrs.get(key)
                if acc_idx is not None:
                    bv = old_accessors[acc_idx].get("bufferView")
                    if bv is not None:
                        draco_bv_set.add(bv)
            idx_idx = prim.get("indices")
            if idx_idx is not None:
                bv = old_accessors[idx_idx].get("bufferView")
                if bv is not None:
                    draco_bv_set.add(bv)

    if not draco_bv_set:
        return False

    new_binary = bytearray()
    new_views: list[dict] = []
    old_bv_to_new: dict[int, int] = {}
    manually_set_accs: set[int] = set()

    # -- 1. Copy non-mesh buffer views (metadata, _FEATURE_ID_0, etc.) -----
    for old_bv_idx, bv in enumerate(old_views):
        if old_bv_idx in draco_bv_set:
            continue
        data = old_binary[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
        pad = (4 - len(new_binary) % 4) % 4 if new_binary else 0
        new_binary.extend(b"\x00" * pad)
        off = len(new_binary)
        new_binary.extend(data)
        new_bv_idx = len(new_views)
        old_bv_to_new[old_bv_idx] = new_bv_idx
        new_bv = {k: v for k, v in bv.items() if k != "byteOffset"}
        new_bv["byteOffset"] = off
        new_views.append(new_bv)

    # -- 2. Extract attributes that share buffer views with POSITION -------
    #    (e.g. interleaved NORMAL) — write them as standalone buffer views.
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            for attr_name, acc_idx in list(attrs.items()):
                if attr_name == "POSITION":
                    continue
                acc_idx = int(acc_idx)
                bv_idx = old_accessors[acc_idx].get("bufferView")
                if bv_idx is None or bv_idx not in draco_bv_set:
                    continue
                acc = old_accessors[acc_idx]
                if acc.get("type") == "VEC3" and acc.get("componentType") == 5126:
                    vals = _read_accessor_vec3(gltf, old_binary, acc_idx)
                    if vals:
                        raw = np.array(vals, dtype=np.float32).tobytes()
                        pad = (4 - len(new_binary) % 4) % 4 if new_binary else 0
                        new_binary.extend(b"\x00" * pad)
                        off = len(new_binary)
                        new_binary.extend(raw)
                        nbv = len(new_views)
                        new_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
                        gltf["accessors"][acc_idx]["bufferView"] = nbv
                        gltf["accessors"][acc_idx]["byteOffset"] = 0
                        gltf["accessors"][acc_idx].pop("byteStride", None)
                        manually_set_accs.add(acc_idx)

    # -- 3. Draco-encode each mesh primitive --------------------------------
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            pos_acc_idx = attrs.get("POSITION")
            if pos_acc_idx is None:
                continue
            pos_acc_idx = int(pos_acc_idx)

            positions = _read_accessor_vec3(gltf, old_binary, pos_acc_idx)
            if not positions:
                continue
            assert_local_frame(
                np.asarray(positions, dtype=np.float64),
                what=f"draco positions accessor {pos_acc_idx}",
            )
            pos_np = np.array(positions, dtype=np.float32)

            idx_acc_idx = prim.get("indices")
            faces = None
            if idx_acc_idx is not None:
                idx_acc_idx = int(idx_acc_idx)
                indices = _read_accessor_scalars(gltf, old_binary, idx_acc_idx)
                if indices:
                    faces = np.array(indices, dtype=np.uint32).reshape(-1, 3)

            draco_bytes = DracoPy.encode(
                pos_np,
                faces=faces,
                preserve_order=True,
                quantization_bits=14,
                compression_level=7,
            )

            pad = (4 - len(new_binary) % 4) % 4 if new_binary else 0
            new_binary.extend(b"\x00" * pad)
            draco_off = len(new_binary)
            new_binary.extend(draco_bytes)

            draco_bv = len(new_views)
            new_views.append({"buffer": 0, "byteOffset": draco_off, "byteLength": len(draco_bytes)})

            gltf["accessors"][pos_acc_idx]["bufferView"] = draco_bv
            gltf["accessors"][pos_acc_idx]["byteOffset"] = 0
            manually_set_accs.add(pos_acc_idx)

            if idx_acc_idx is not None:
                gltf["accessors"][idx_acc_idx]["bufferView"] = draco_bv
                gltf["accessors"][idx_acc_idx]["byteOffset"] = 0
                manually_set_accs.add(idx_acc_idx)

            prim.setdefault("extensions", {})["KHR_draco_mesh_compression"] = {
                "bufferView": draco_bv,
                "attributes": {"POSITION": 0},
            }

    # -- 4. Remap remaining accessor bufferView references -----------------
    for acc_idx, acc in enumerate(gltf.get("accessors", [])):
        if acc_idx in manually_set_accs:
            continue
        old_bv = acc.get("bufferView")
        if old_bv is not None and old_bv in old_bv_to_new:
            acc["bufferView"] = old_bv_to_new[old_bv]

    # -- 5. Remap property-table bufferView references ---------------------
    ext_meta = gltf.get("extensions", {}).get("EXT_structural_metadata", {})
    for pt in ext_meta.get("propertyTables", []):
        for prop in pt.get("properties", {}).values():
            for key in ("values", "stringOffsets", "arrayOffsets"):
                if key in prop and prop[key] in old_bv_to_new:
                    prop[key] = old_bv_to_new[prop[key]]

    # -- 6. Finalize -------------------------------------------------------
    gltf["bufferViews"] = new_views
    for key in ("extensionsUsed", "extensionsRequired"):
        vals = gltf.setdefault(key, [])
        if "KHR_draco_mesh_compression" not in vals:
            vals.append("KHR_draco_mesh_compression")
    gltf.setdefault("buffers", [{"byteLength": 0}])[0]["byteLength"] = len(new_binary)

    out = _build_glb(gltf, bytes(new_binary))
    with open(glb_path, "wb") as f:
        f.write(out)
    return True


def _draco_compress_glbs(layer_dir: Path) -> None:
    """Apply Draco mesh compression to all GLB files in *layer_dir*.

    Uses ``DracoPy`` (``pip install DracoPy``) to Draco-encode mesh
    positions and face indices while preserving all glTF extensions
    (EXT_mesh_features, EXT_structural_metadata) and custom vertex
    attributes (_FEATURE_ID_0) intact.
    """
    glbs = list(layer_dir.rglob("*.glb"))
    if not glbs:
        return

    try:
        import DracoPy  # type: ignore[import-untyped]  # noqa: F401
    except ImportError:
        logger.warning(
            "Draco compression skipped: pip install DracoPy"
        )
        return

    total_before = 0
    total_after = 0
    failed = 0
    for glb in glbs:
        before = glb.stat().st_size
        total_before += before
        try:
            if _draco_compress_single_glb(glb):
                total_after += glb.stat().st_size
            else:
                total_after += before
        except Exception as exc:
            logger.warning("Draco compression failed for %s: %s", glb.name, exc)
            total_after += before
            failed += 1
    _ratio = (1 - total_after / total_before) * 100 if total_before else 0
    '''
    logger.info(
        "Draco compression (DracoPy): %d GLBs, "
        "%.1f MB → %.1f MB (%.0f%% reduction)%s",
        len(glbs),
        total_before / 1_048_576,
        total_after / 1_048_576,
        ratio,
        f" ({failed} failed)" if failed else "",
    )
    '''

def _convert_layer_glb_to_b3dm(
    layer_dir: Path,
    fallback_batch_features: list[dict] | None = None,
) -> None:
    """Convert a layer's GLB tiles to B3DM and rewrite tileset URIs."""
    converted_uris: set[str] = set()
    failed_conversions: set[str] = set()
    glbs = list(layer_dir.rglob("*.glb"))
    logger.info("GLB→B3DM: %d tile(s) in %s", len(glbs), layer_dir)
    for idx, glb in enumerate(glbs, 1):
        b3dm = glb.with_suffix(".b3dm")
        rel_glb = str(glb.relative_to(layer_dir)).replace("\\", "/")
        logger.debug("GLB→B3DM: [%d/%d] %s", idx, len(glbs), rel_glb)
        try:
            with open(glb, "rb") as f:
                magic = f.read(4)
            if magic == b"b3dm":
                shutil.copyfile(glb, b3dm)
                glb.unlink(missing_ok=True)
                converted_uris.add(rel_glb)
                continue
            if magic != b"glTF":
                logger.warning("Skipping non-GLB tile payload: %s", glb)
                continue
            glb_to_b3dm_convert(
                glb, b3dm,
                fallback_batch_features=fallback_batch_features,
            )
            glb.unlink(missing_ok=True)
            converted_uris.add(rel_glb)
        except Exception as exc:
            logger.warning("Failed GLB→B3DM for %s: %s", glb, exc)
            failed_conversions.add(rel_glb)
    if failed_conversions:
        raise RuntimeError(
            f"GLB→B3DM conversion failed for {len(failed_conversions)} tile(s): "
            + ", ".join(sorted(failed_conversions))
        )
    tileset = layer_dir / "tileset.json"
    if tileset.exists() and converted_uris:
        with open(tileset, "r") as f:
            data = json.load(f)

        def rewrite(node: dict) -> None:
            """Replace converted .glb content URIs with .b3dm."""
            if "content" in node and "uri" in node["content"]:
                uri = node["content"]["uri"]
                if uri in converted_uris and uri.endswith(".glb"):
                    node["content"]["uri"] = uri[:-4] + ".b3dm"
            for child in node.get("children", []):
                rewrite(child)

        if "root" in data:
            rewrite(data["root"])

        gltf_ext = "3DTILES_content_gltf"
        eu = data.get("extensionsUsed")
        if isinstance(eu, list) and gltf_ext in eu:
            eu.remove(gltf_ext)
            if not eu:
                del data["extensionsUsed"]
        er = data.get("extensionsRequired")
        if isinstance(er, list) and gltf_ext in er:
            er.remove(gltf_ext)
            if not er:
                del data["extensionsRequired"]
        exts = data.get("extensions")
        if isinstance(exts, dict) and gltf_ext in exts:
            del exts[gltf_ext]
            if not exts:
                del data["extensions"]

        with open(tileset, "w") as f:
            json.dump(data, f, indent=2)

    for b3dm in layer_dir.rglob("*.b3dm"):
        try:
            with open(b3dm, "rb") as f:
                magic = f.read(4)
            if magic == b"b3dm":
                continue
            if magic != b"glTF":
                logger.warning("Unexpected .b3dm payload (not b3dm/glTF): %s", b3dm)
                continue
            with tempfile.TemporaryDirectory(prefix="aodt_b3dm_repack_") as td:
                tdp = Path(td)
                tmp_glb = tdp / "payload.glb"
                tmp_b3dm = tdp / "payload.b3dm"
                shutil.copyfile(b3dm, tmp_glb)
                glb_to_b3dm_convert(tmp_glb, tmp_b3dm)
                shutil.copyfile(tmp_b3dm, b3dm)
        except Exception as exc:
            logger.warning("Failed .b3dm repack for %s: %s", b3dm, exc)


def _convert_layer_glb_to_metadata(
    layer_dir: Path,
    building_features: list[dict] | None = None,
) -> None:
    """Rename .b3dm → .glb, inject metadata if features given, update tileset URIs."""
    for b3dm_file in layer_dir.rglob("*.b3dm"):
        try:
            with open(b3dm_file, "rb") as f:
                magic = f.read(4)
            if magic == b"glTF":
                renamed = b3dm_file.with_suffix(".glb")
                b3dm_file.rename(renamed)
        except OSError:
            pass

    if building_features:
        for glb_file in layer_dir.rglob("*.glb"):
            inject_structural_metadata(glb_file, glb_file, building_features)

    tileset = layer_dir / "tileset.json"
    if tileset.exists():
        with open(tileset, "r") as f:
            data = json.load(f)

        def rewrite(node: dict) -> None:
            """Replace .b3dm content URIs with .glb."""
            if "content" in node and "uri" in node["content"]:
                uri = node["content"]["uri"]
                if uri.endswith(".b3dm"):
                    node["content"]["uri"] = uri[:-5] + ".glb"
            for child in node.get("children", []):
                rewrite(child)

        if "root" in data:
            rewrite(data["root"])
        with open(tileset, "w") as f:
            json.dump(data, f, indent=2)


def _gzip_compress_tiles(output_dir: Path) -> None:
    """Gzip-compress all tile payloads in-place for static hosting (S3, etc.).

    Files keep their original extension (.glb, .b3dm, .json) so CesiumJS
    can request them by name.  The hosting layer must set
    ``Content-Encoding: gzip`` on each object for transparent decompression.
    """
    import gzip as _gzip

    extensions = (".glb", ".b3dm", ".json")
    targets = [p for ext in extensions for p in output_dir.rglob(f"*{ext}")]
    if not targets:
        return

    total_before = 0
    total_after = 0
    for path in targets:
        try:
            raw = path.read_bytes()
            if raw[:2] == b"\x1f\x8b":
                continue
            compressed = _gzip.compress(raw, compresslevel=9)
            path.write_bytes(compressed)
            total_before += len(raw)
            total_after += len(compressed)
        except OSError as exc:
            logger.warning("Gzip compression failed for %s: %s", path, exc)

    if total_before:
        ratio = (1 - total_after / total_before) * 100
        logger.info(
            "Gzip pre-compression: %d files, %.1f MB → %.1f MB (%.0f%% reduction)",
            len(targets),
            total_before / 1_048_576,
            total_after / 1_048_576,
            ratio,
        )


def _prefix_tile_uris(node: dict, prefix: str) -> None:
    """Recursively prefix all content URIs in a tileset tree with *prefix*."""
    content = node.get("content", {})
    uri = content.get("uri")
    if uri:
        content["uri"] = f"{prefix}/{uri}"
    for child in node.get("children", []):
        _prefix_tile_uris(child, prefix)


def _compute_union_bounding_volume(
    tilesets: list[dict],
) -> dict:
    """Compute a ``region`` bounding volume that is the union of all
    per-chunk tileset regions.  Falls back to a large box if no region
    volumes are found.
    """
    regions: list[list[float]] = []
    for ts in tilesets:
        bv = ts.get("root", {}).get("boundingVolume", {})
        r = bv.get("region")
        if r and len(r) == 6:
            regions.append(r)

    if not regions:
        return {"box": [0, 0, 0, 1e7, 0, 0, 0, 1e7, 0, 0, 0, 1e7]}

    union = [
        min(r[0] for r in regions),
        min(r[1] for r in regions),
        max(r[2] for r in regions),
        max(r[3] for r in regions),
        min(r[4] for r in regions),
        max(r[5] for r in regions),
    ]
    return {"region": union}


def _write_inlined_tileset(
    parent_dir: Path,
    child_names: list[str],
    *,
    version: str = "1.0",
) -> None:
    """Write ``parent_dir/tileset.json`` by inlining each child's tile tree.

    Content URIs are prefixed with the child directory name so they
    resolve relative to *parent_dir*.
    """
    children = []
    all_tilesets: list[dict] = []

    for name in child_names:
        ts_path = parent_dir / name / "tileset.json"
        if not ts_path.exists():
            continue
        with open(ts_path) as f:
            ts_data = json.load(f)
        all_tilesets.append(ts_data)
        root_node = ts_data.get("root", {})
        _prefix_tile_uris(root_node, name)
        children.append(root_node)

    if not children:
        return

    union_bv = _compute_union_bounding_volume(all_tilesets)

    tileset = {
        "asset": {"version": version},
        "geometricError": 1e5,
        "root": {
            "boundingVolume": union_bv,
            "geometricError": 1e5,
            "refine": "ADD",
            "children": children,
        },
    }
    with open(parent_dir / "tileset.json", "w") as f:
        json.dump(tileset, f, indent=2)
    logger.info(
        "Cesium3DTiles: wrote tileset at %s (%d children inlined)",
        parent_dir / "tileset.json", len(children),
    )


def _patch_missing_buildings(
    tile_dir: Path,
    building_index: dict,
    missing: set[str],
    *,
    b3dm: bool,
) -> None:
    """Create minimal tiles for buildings that Mago dropped."""
    import struct

    import numpy as np

    from .glb_to_b3dm import _build_glb, write_b3dm
    from .glb_metadata import (
        _add_buffer_view,
        _pack_string_property,
        _pack_uint64_varlen_array,
    )

    tileset_path = tile_dir / "tileset.json"
    if not tileset_path.exists():
        logger.warning("Cannot patch: no tileset.json in %s", tile_dir)
        return

    with open(tileset_path) as f:
        tileset = json.load(f)

    patched = 0
    for filename in sorted(missing):
        entry = building_index.get(filename, {})
        bid = str(entry.get("building_id", filename))
        bname = str(entry.get("building_name", filename))
        gsh = entry.get("global_surface_hash", [])

        verts = np.zeros((3, 3), dtype=np.float32)
        indices = np.array([0, 1, 2], dtype=np.uint32)
        fid_data = np.zeros(3, dtype=np.uint32)

        vert_bytes = verts.tobytes()
        idx_bytes = indices.tobytes()
        fid_bytes = fid_data.tobytes()
        binary = bytearray(vert_bytes + idx_bytes + fid_bytes)

        gltf: dict = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "_FEATURE_ID_0": 2},
                "indices": 1,
                "extensions": {
                    "EXT_mesh_features": {
                        "featureIds": [{
                            "featureCount": 1,
                            "attribute": 0,
                            "propertyTable": 0,
                        }],
                    },
                },
            }]}],
            "accessors": [
                {
                    "bufferView": 0, "componentType": 5126, "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0],
                },
                {
                    "bufferView": 1, "componentType": 5125, "count": 3,
                    "type": "SCALAR",
                },
                {
                    "bufferView": 2, "componentType": 5125, "count": 3,
                    "type": "SCALAR", "min": [0], "max": [0],
                },
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(vert_bytes)},
                {"buffer": 0, "byteOffset": len(vert_bytes), "byteLength": len(idx_bytes)},
                {"buffer": 0, "byteOffset": len(vert_bytes) + len(idx_bytes), "byteLength": len(fid_bytes)},
            ],
            "buffers": [{"byteLength": len(binary)}],
        }

        bid_vals, bid_off = _pack_string_property([bid])
        bname_vals, bname_off = _pack_string_property([bname])
        gsh_vals_bytes, gsh_off_bytes = _pack_uint64_varlen_array([gsh])

        bv_bid_vals = _add_buffer_view(gltf, binary, bid_vals, alignment=1)
        bv_bid_off = _add_buffer_view(gltf, binary, bid_off, alignment=4)
        bv_bname_vals = _add_buffer_view(gltf, binary, bname_vals, alignment=1)
        bv_bname_off = _add_buffer_view(gltf, binary, bname_off, alignment=4)
        bv_gsh_vals = _add_buffer_view(gltf, binary, gsh_vals_bytes, alignment=8)
        bv_gsh_off = _add_buffer_view(gltf, binary, gsh_off_bytes, alignment=4)

        gltf["extensionsUsed"] = ["EXT_mesh_features", "EXT_structural_metadata"]
        gltf["extensions"] = {
            "EXT_structural_metadata": {
                "schema": {
                    "classes": {
                        "building": {
                            "properties": {
                                "building_id": {"type": "STRING"},
                                "building_name": {"type": "STRING"},
                                "GlobalSurfaceHash": {
                                    "type": "SCALAR",
                                    "componentType": "UINT64",
                                    "array": True,
                                },
                            },
                        },
                    },
                },
                "propertyTables": [{
                    "class": "building",
                    "count": 1,
                    "properties": {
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
                    },
                }],
            },
        }
        gltf["buffers"][0]["byteLength"] = len(binary)

        stem = filename.replace(".gltf", "").replace(".glb", "")

        if b3dm:
            attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
            fid_val = attrs.pop("_FEATURE_ID_0", None)
            if fid_val is not None:
                attrs["_BATCHID"] = fid_val
            prim_exts = gltf["meshes"][0]["primitives"][0].get("extensions", {})
            prim_exts.pop("EXT_mesh_features", None)
            if not prim_exts:
                gltf["meshes"][0]["primitives"][0].pop("extensions", None)
            gltf.pop("extensions", None)
            gltf.pop("extensionsUsed", None)

            patch_table: dict = {"building_id": [bid], "building_name": [bname]}
            if gsh:
                patch_table["GlobalSurfaceHash"] = [gsh]

            out_path = tile_dir / f"patch_{stem}.b3dm"
            glb_bytes = _build_glb(gltf, bytes(binary))
            write_b3dm(out_path, glb_bytes, [0.0, 0.0, 0.0], batch_table=patch_table)
            content_uri = f"patch_{stem}.b3dm"
        else:
            out_path = tile_dir / f"patch_{stem}.glb"
            glb_bytes = _build_glb(gltf, bytes(binary))
            with open(out_path, "wb") as f:
                f.write(glb_bytes)
            content_uri = f"patch_{stem}.glb"

        root = tileset.get("root", {})
        bv = root.get("boundingVolume", {})
        root.setdefault("children", []).append({
            "boundingVolume": bv,
            "geometricError": 0,
            "content": {"uri": content_uri},
        })
        patched += 1

    with open(tileset_path, "w") as f:
        json.dump(tileset, f, indent=2)

    logger.warning(
        "Patched %d missing building(s): %s",
        patched, ", ".join(sorted(missing)),
    )


def _enrich_and_patch_tiles(
    tile_dir: Path,
    building_index: dict,
    *,
    b3dm: bool,
) -> None:
    """Enrich Mago output with building attributes and patch any drops.

    Single-pass over all GLBs: decode ``FileName`` for tracking, then
    enrich (GLB) or convert (B3DM).  After all tiles are processed,
    any buildings missing from Mago's output are patched inline.
    """
    from .glb_metadata import enrich_mago_metadata
    from .glb_to_b3dm import convert as glb_to_b3dm_convert, decode_filenames_from_glb

    glbs = list(tile_dir.rglob("*.glb"))
    for b3dm_file in tile_dir.rglob("*.b3dm"):
        try:
            with open(b3dm_file, "rb") as f:
                magic = f.read(4)
            if magic == b"glTF":
                renamed = b3dm_file.with_suffix(".glb")
                b3dm_file.rename(renamed)
                glbs.append(renamed)
        except OSError:
            pass

    logger.debug("Enrich+patch: %d tile(s) in %s", len(glbs), tile_dir)

    seen_filenames: set[str] = set()
    converted_uris: set[str] = set()

    for glb in glbs:
        rel_glb = str(glb.relative_to(tile_dir)).replace("\\", "/")
        try:
            with open(glb, "rb") as f:
                magic = f.read(4)
            if magic != b"glTF":
                logger.warning("Skipping non-GLB tile payload: %s", glb)
                continue

            filenames = decode_filenames_from_glb(glb)
            seen_filenames.update(filenames)

            if b3dm:
                b3dm_path = glb.with_suffix(".b3dm")
                glb_to_b3dm_convert(glb, b3dm_path, building_index=building_index)
                glb.unlink(missing_ok=True)
                converted_uris.add(rel_glb)
            else:
                enrich_mago_metadata(glb, building_index)
        except Exception as exc:
            logger.warning("Failed enrichment for %s: %s", glb, exc)

    expected = set(building_index.keys())
    missing = expected - seen_filenames
    if missing:
        logger.warning(
            "Enrich+patch: %d/%d buildings missing from Mago output, patching...",
            len(missing), len(expected),
        )
        _patch_missing_buildings(tile_dir, building_index, missing, b3dm=b3dm)
    else:
        logger.debug("Enrich+patch: all %d buildings accounted for", len(expected))

    tileset = tile_dir / "tileset.json"
    if tileset.exists():
        with open(tileset, "r") as f:
            data = json.load(f)

        if b3dm and converted_uris:
            def rewrite_b3dm(node: dict) -> None:
                """Replace converted .glb content URIs with .b3dm."""
                if "content" in node and "uri" in node["content"]:
                    uri = node["content"]["uri"]
                    if uri in converted_uris and uri.endswith(".glb"):
                        node["content"]["uri"] = uri[:-4] + ".b3dm"
                for child in node.get("children", []):
                    rewrite_b3dm(child)

            if "root" in data:
                rewrite_b3dm(data["root"])

            gltf_ext = "3DTILES_content_gltf"
            for key in ("extensionsUsed", "extensionsRequired"):
                vals = data.get(key)
                if isinstance(vals, list) and gltf_ext in vals:
                    vals.remove(gltf_ext)
                    if not vals:
                        del data[key]
            exts = data.get("extensions")
            if isinstance(exts, dict) and gltf_ext in exts:
                del exts[gltf_ext]
                if not exts:
                    del data["extensions"]
        elif not b3dm:
            def rewrite_glb(node: dict) -> None:
                """Replace .b3dm content URIs with .glb."""
                if "content" in node and "uri" in node["content"]:
                    uri = node["content"]["uri"]
                    if uri.endswith(".b3dm"):
                        node["content"]["uri"] = uri[:-5] + ".glb"
                for child in node.get("children", []):
                    rewrite_glb(child)

            if "root" in data:
                rewrite_glb(data["root"])

        with open(tileset, "w") as f:
            json.dump(data, f, indent=2)


def _postprocess_tiles(
    tile_dir: Path,
    *,
    b3dm: bool,
    draco: bool,
    building_index: dict | None = None,
    batch_features: list[dict] | None = None,
) -> None:
    """Run b3dm conversion or GLB URI fixup + optional Draco on *tile_dir*.

    When *building_index* is provided (per-building pipeline), enrichment
    uses Mago's ``FileName`` property to look up attributes.  Missing
    buildings are patched inline.

    When *batch_features* is provided (e.g. baked vegetation), KDTree-based
    metadata injection is used.
    """
    if building_index:
        _enrich_and_patch_tiles(tile_dir, building_index, b3dm=b3dm)
        if not b3dm and draco:
            _draco_compress_glbs(tile_dir)
        return

    if b3dm:
        _convert_layer_glb_to_b3dm(tile_dir, fallback_batch_features=batch_features)
    else:
        _convert_layer_glb_to_metadata(tile_dir, building_features=batch_features)
        if draco:
            _draco_compress_glbs(tile_dir)


def _run_mago_tiler_per_chunk(
    chunk_dirs: list[Path],
    chunk_names: list[str],
    layer_out: Path,
    mago_jar: str,
    *,
    crs: str | None,
    lat: float | None,
    lon: float | None,
    vertical_datum: str | None = None,
    max_lod: int = 0,
    max_workers: int = 4,
) -> None:
    """Run Mago independently for each chunk, placing output into
    ``layer_out/<chunk_name>/``.  Uses a thread pool for parallelism.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _run_one(chunk_dir: Path, chunk_name: str) -> str:
        out = layer_out / chunk_name
        out.mkdir(parents=True, exist_ok=True)
        _run_mago_tiler(
            chunk_dir, out, mago_jar=mago_jar,
            crs=crs, lat=lat, lon=lon, vertical_datum=vertical_datum,
            max_lod=max_lod,
        )
        return chunk_name

    logger.info(
        "Cesium3DTiles: running mago per-chunk (%d chunks, %d workers)...",
        len(chunk_dirs), min(max_workers, len(chunk_dirs)),
    )

    with ThreadPoolExecutor(max_workers=min(max_workers, len(chunk_dirs))) as pool:
        futures = {
            pool.submit(_run_one, d, n): n
            for d, n in zip(chunk_dirs, chunk_names)
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
                logger.debug("Cesium3DTiles: chunk '%s' — mago done", name)
            except Exception as exc:
                logger.error("Cesium3DTiles: chunk '%s' — mago failed: %s", name, exc)
                raise


def _write_combined_tileset(
    output_dir: Path,
    layers: list[str],
    *,
    version: str = "1.0",
) -> None:
    """Write the top-level tileset.json by inlining all layer tile trees."""
    _write_inlined_tileset(output_dir, layers, version=version)


# ---------------------------------------------------------------------------
# Diagnostic report
# ---------------------------------------------------------------------------

_deferred_report_lines: list[tuple[int, str]] = []


def _report_building_counts(
    stage: Usd.Stage,
    output_dir: Path,
    layers: list[str],
    prim_sets: list[list[str] | None],
    exported_layers: list[str],
    *,
    chunk_size: float | None = None,
) -> None:
    """Collect diagnostic data comparing USD source to tileset output.

    Lines are buffered into ``_deferred_report_lines`` so that
    ``flush_diagnostic_report()`` can print them at the very end of the
    pipeline, after all exports (including quantized-mesh) have finished.
    """
    import struct

    lines = _deferred_report_lines
    INFO = logging.INFO
    WARN = logging.WARNING

    def _tileset_max_depth(node: dict, depth: int = 0) -> int:
        children = node.get("children", [])
        if not children:
            return depth
        return max(_tileset_max_depth(c, depth + 1) for c in children)

    lines.append((INFO, "=" * 52))
    lines.append((INFO, "3D Tiles Diagnostic Report"))
    lines.append((INFO, "Chunk size: %s" % (
        f"{chunk_size:.0f} m" if chunk_size else "disabled",
    )))
    lines.append((INFO, "=" * 52))

    ts_path = output_dir / "tileset.json"
    ts_data: dict | None = None
    if ts_path.exists():
        with open(ts_path) as f:
            ts_data = json.load(f)

    for layer_name, only_prim in zip(layers, prim_sets):
        if layer_name not in exported_layers:
            continue

        usd_meshes = 0
        usd_verts = 0
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            p = str(prim.GetPath())
            if only_prim is not None:
                if not any(p == op or p.startswith(op + "/") for op in only_prim):
                    continue
            pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if pts:
                usd_meshes += 1
                usd_verts += len(pts)

        layer_dir = output_dir / layer_name
        glb_prims = 0
        glb_verts = 0
        glb_count = 0
        disk_bytes = 0
        for tile_path in layer_dir.rglob("*"):
            if tile_path.suffix not in (".glb", ".b3dm"):
                continue
            try:
                file_size = tile_path.stat().st_size
                disk_bytes += file_size
                with open(tile_path, "rb") as f:
                    data = f.read()
                glb_data = None
                if data[:4] == b"glTF":
                    glb_data = data
                elif data[:4] == b"b3dm" and len(data) >= 28:
                    ft_j = struct.unpack_from("<I", data, 12)[0]
                    ft_b = struct.unpack_from("<I", data, 16)[0]
                    bt_j = struct.unpack_from("<I", data, 20)[0]
                    bt_b = struct.unpack_from("<I", data, 24)[0]
                    off = 28 + ft_j + ft_b + bt_j + bt_b
                    if off < len(data) and data[off:off + 4] == b"glTF":
                        glb_data = data[off:]
                if not glb_data or len(glb_data) < 20:
                    continue
                json_len = struct.unpack_from("<I", glb_data, 12)[0]
                gltf = json.loads(glb_data[20:20 + json_len])
                glb_count += 1
                for m in gltf.get("meshes", []):
                    for pr in m.get("primitives", []):
                        glb_prims += 1
                        pos_idx = pr.get("attributes", {}).get("POSITION")
                        if pos_idx is not None:
                            accs = gltf.get("accessors", [])
                            if pos_idx < len(accs):
                                glb_verts += accs[pos_idx].get("count", 0)
            except Exception:
                continue

        tile_uris = 0
        tree_depth = 0
        if ts_data and "root" in ts_data:
            def _walk(node: dict) -> None:
                nonlocal tile_uris
                c = node.get("content", {})
                uri = c.get("uri", "")
                if uri and not uri.endswith("tileset.json") and f"{layer_name}/" in uri:
                    tile_uris += 1
                for child in node.get("children", []):
                    _walk(child)
            _walk(ts_data["root"])
            tree_depth = _tileset_max_depth(ts_data["root"])

        if disk_bytes >= 1_048_576:
            size_str = f"{disk_bytes / 1_048_576:.1f} MB"
        else:
            size_str = f"{disk_bytes / 1024:.0f} KB"

        lines.append((INFO, "  [%s] USD input:  %d meshes (%d verts)" % (layer_name, usd_meshes, usd_verts)))
        lines.append((INFO, "  [%s] Tile output: %d mesh prims (%d verts) in %d tile files" % (layer_name, glb_prims, glb_verts, glb_count)))
        lines.append((INFO, "  [%s] Tileset URIs: %d | Tree depth: %d | Disk size: %s" % (layer_name, tile_uris, tree_depth, size_str)))

        is_chunked = chunk_size is not None and chunk_size > 0
        if glb_verts >= usd_verts:
            if is_chunked:
                lines.append((INFO, "  [%s] Result: %d mesh prims from %d USD meshes in %d chunks (all geometry preserved, %.1fx vertex expansion from LOD)." % (
                    layer_name, glb_prims, usd_meshes, glb_count, glb_verts / usd_verts if usd_verts else 0)))
            elif glb_prims >= usd_meshes:
                lines.append((INFO, "  [%s] Result: All %d buildings preserved (%.1fx vertex expansion from LOD)." % (
                    layer_name, usd_meshes, glb_verts / usd_verts if usd_verts else 0)))
            else:
                lines.append((INFO, "  [%s] Result: %d mesh prims from %d USD meshes (Mago merged meshes; all geometry preserved, %.1fx vertex expansion from LOD)." % (
                    layer_name, glb_prims, usd_meshes, glb_verts / usd_verts if usd_verts else 0)))
        else:
            lines.append((WARN, "  [%s] GEOMETRY LOSS: output has %d verts vs %d input verts (%.0f%% retained)." % (
                layer_name, glb_verts, usd_verts, 100.0 * glb_verts / usd_verts if usd_verts else 0)))

    lines.append((INFO, "=" * 52))


def flush_diagnostic_report() -> None:
    """Log all deferred diagnostic lines and clear the buffer.

    Call this at the very end of the pipeline so the report is the last
    block of output, easy to find in long logs.
    """
    for level, msg in _deferred_report_lines:
        logger.log(level, msg)
    _deferred_report_lines.clear()


# ---------------------------------------------------------------------------
# Instanced vegetation export (pure-Python EXT_mesh_gpu_instancing)
# ---------------------------------------------------------------------------

def _instance_translations_enu(
    xy_local: np.ndarray,
    z: np.ndarray,
    anchor_x: float,
    anchor_y: float,
    crs: str,
) -> tuple[np.ndarray, list[float], np.ndarray, np.ndarray]:
    """Exact per-instance ECEF placement for one instanced-veg chunk.

    Returns ``(translations_yup, transform, lon, lat)`` where *transform* is
    the column-major 4x4 ENU→ECEF matrix at the chunk's ECEF centroid, and
    *lon*/*lat* are per-instance geographic degrees for bounding regions.
    """
    import numpy as np

    from ..crs import get_transformer

    to_geo = get_transformer(crs, "EPSG:4326")
    to_ecef = get_transformer("EPSG:4979", "EPSG:4978")
    to_geodetic = get_transformer("EPSG:4978", "EPSG:4979")

    lon, lat = to_geo.transform(
        anchor_x + np.asarray(xy_local[:, 0], dtype=np.float64),
        anchor_y + np.asarray(xy_local[:, 1], dtype=np.float64),
    )
    ecef = np.column_stack(to_ecef.transform(lon, lat, z))
    origin = ecef.mean(axis=0)
    c_lon, c_lat, c_h = to_geodetic.transform(*origin)
    transform = _enu_to_ecef_matrix(float(c_lat), float(c_lon), float(c_h))

    m = np.asarray(transform, dtype=np.float64).reshape(4, 4).T
    rel_enu = (ecef - m[:3, 3]) @ m[:3, :3]
    translations_yup = np.column_stack([
        rel_enu[:, 0], rel_enu[:, 2], -rel_enu[:, 1],
    ])
    return translations_yup, transform, np.asarray(lon), np.asarray(lat)


def _export_instanced_vegetation(
    stage: Usd.Stage,
    instancer_path: str,
    layer: str,
    layer_tmp: Path,
    layer_out: Path,
    *,
    crs: str | None,
    lat: float | None,
    lon: float | None,
    chunk_size: float = 500.0,
    center_z: float = 0.0,
    **_kwargs,
) -> bool:
    """Export a PointInstancer as instanced 3D Tiles (no Mago).

    Extracts the prototype mesh, spatially chunks instances, writes
    GLBs with ``EXT_mesh_gpu_instancing``, and produces a tileset.json
    with per-chunk ECEF transforms.

    Returns True if at least one chunk was written.
    """
    import numpy as np
    import pyproj

    prim = stage.GetPrimAtPath(instancer_path)
    if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.PointInstancer):
        return False

    proto_prims = _extract_prototype_primitives(stage, instancer_path)
    if not proto_prims:
        logger.warning("Instanced veg: no prototype meshes for '%s'", layer)
        return False

    logger.info(
        "Instanced veg: prototype has %d primitive(s): %s",
        len(proto_prims), [p.name for p in proto_prims],
    )

    instancer = UsdGeom.PointInstancer(prim)
    positions = instancer.GetPositionsAttr().Get()
    if not positions:
        return False

    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    scales_attr = instancer.GetScalesAttr().Get()
    up_axis = UsdGeom.GetStageUpAxis(stage)
    if up_axis not in (UsdGeom.Tokens.z, UsdGeom.Tokens.y):
        raise ValueError(f"Instanced veg: unsupported stage up axis {up_axis!r}")

    n = len(positions)
    pos_scene = np.empty((n, 3), dtype=np.float64)
    inst_scales = np.ones((n, 3), dtype=np.float32)

    for i, p in enumerate(positions):
        pos_scene[i] = [float(p[0]) * mpu, float(p[1]) * mpu, float(p[2]) * mpu]
        if scales_attr and i < len(scales_attr):
            s = scales_attr[i]
            inst_scales[i] = [float(s[0]), float(s[1]), float(s[2])]

    if up_axis == UsdGeom.Tokens.y:
        # Y-up stage (x, up, -north) -> Z-up scene frame (east, north, up),
        # the inverse of the Z-up -> glTF swap applied to mesh vertices.
        pos_scene = np.column_stack([pos_scene[:, 0], -pos_scene[:, 2], pos_scene[:, 1]])

    if center_z:
        pos_scene[:, 2] += center_z

    if lat is None or lon is None:
        logger.warning("Instanced veg: no lat/lon, cannot compute ECEF transforms")
        return False

    # Resolve the horizontal CRS (compound-safe); fall back to a local
    # transverse Mercator when the stage carries no CRS.
    from ..crs import get_transformer

    if crs:
        proj_crs = pyproj.CRS(crs)
        if proj_crs.is_compound and proj_crs.sub_crs_list:
            proj_crs = proj_crs.sub_crs_list[0]
    else:
        proj_crs = pyproj.CRS(_local_tmerc_proj(lon, lat))
    crs_h = proj_crs.to_wkt()

    anchor_geo_to_proj = get_transformer("EPSG:4326", crs_h)
    anchor_x, anchor_y = anchor_geo_to_proj.transform(lon, lat)

    # --- Spatial chunking ---
    xs = pos_scene[:, 0]
    ys = pos_scene[:, 1]
    bbox_min_x, bbox_min_y = float(xs.min()), float(ys.min())

    cells: dict[tuple[int, int], list[int]] = {}
    for idx in range(n):
        col = int((pos_scene[idx, 0] - bbox_min_x) / chunk_size)
        row = int((pos_scene[idx, 1] - bbox_min_y) / chunk_size)
        cells.setdefault((col, row), []).append(idx)

    logger.info(
        "Instanced veg: %d instances -> %d chunks (%.0f m)",
        n, len(cells), chunk_size,
    )

    layer_out.mkdir(parents=True, exist_ok=True)
    chunk_names: list[str] = []
    chunk_tilesets: list[dict] = []

    for (col, row), indices in cells.items():
        chunk_name = f"chunk_{col}_{row}"
        chunk_dir = layer_out / chunk_name
        chunk_dir.mkdir(parents=True, exist_ok=True)

        chunk_pos = pos_scene[indices]
        chunk_scales = inst_scales[indices]

        # Exact per-instance geodesy: chunk transform sits at the ECEF
        # centroid, translations are ENU offsets rotated by its basis.
        translations_local, transform, inst_lon, inst_lat = _instance_translations_enu(
            chunk_pos[:, :2], chunk_pos[:, 2], anchor_x, anchor_y, crs_h,
        )
        assert_local_frame(
            translations_local, what=f"instance translations {chunk_name}"
        )
        translations_local = translations_local.astype(np.float32)

        # Scales: the prototype is already in glTF Y-up, so we need to
        # match the axis swap for scale as well.
        if up_axis == UsdGeom.Tokens.z:
            scales_local = np.column_stack([
                chunk_scales[:, 0],
                chunk_scales[:, 2],
                chunk_scales[:, 1],
            ]).astype(np.float32)
        else:
            scales_local = chunk_scales.astype(np.float32)

        glb_path = chunk_dir / "content.glb"
        _write_instanced_glb(
            glb_path, proto_prims,
            translations_local, scales_local,
        )

        # Bounding region (lon/lat radians + height range)
        region = [
            float(np.radians(np.min(inst_lon))),
            float(np.radians(np.min(inst_lat))),
            float(np.radians(np.max(inst_lon))),
            float(np.radians(np.max(inst_lat))),
            float(chunk_pos[:, 2].min()),
            float(chunk_pos[:, 2].max()) + 20.0,  # headroom for tree height
        ]

        chunk_ts = {
            "asset": {"version": "1.1"},
            "geometricError": 1e5,
            "root": {
                "boundingVolume": {"region": region},
                "geometricError": 1e5,
                "refine": "ADD",
                "transform": transform,
                "content": {"uri": "content.glb"},
            },
        }
        with open(chunk_dir / "tileset.json", "w") as f:
            json.dump(chunk_ts, f, indent=2)

        chunk_names.append(chunk_name)
        chunk_tilesets.append(chunk_ts)

    if not chunk_names:
        return False

    _write_inlined_tileset(layer_out, chunk_names, version="1.1")

    logger.info(
        "Instanced veg: wrote %d chunk(s) for '%s'",
        len(chunk_names), layer,
    )
    return True


# ---------------------------------------------------------------------------
# Baked-mesh vegetation (cesium3dtiles_veg_instanced=false)
# ---------------------------------------------------------------------------

def _export_baked_vegetation(
    baked: list[BakedMesh],
    layer: str,
    layer_tmp: Path,
    layer_out: Path,
    input_usd: Path,
    *,
    mago_jar: str,
    crs: str | None,
    lat: float | None,
    lon: float | None,
    vertical_datum: str | None,
    b3dm: bool,
    draco: bool,
    chunk_size: float | None,
    use_chunking: bool,
    ts_version: str,
    max_lod: int = 0,
) -> None:
    """Export vegetation as baked meshes (used when instancing is off)."""
    parts_groups: dict[str, list[BakedMesh]] = {}
    for m in baked:
        key = m.mesh_part or "_default"
        parts_groups.setdefault(key, []).append(m)

    has_mesh_parts = len(parts_groups) > 1 or (
        len(parts_groups) == 1 and "_default" not in parts_groups
    )

    if has_mesh_parts:
        part_names: list[str] = []
        for part_name, part_meshes in sorted(parts_groups.items()):
            part_tmp = layer_tmp / part_name
            part_tmp.mkdir(parents=True, exist_ok=True)
            part_out = layer_out / part_name
            part_out.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Cesium3DTiles: layer '%s' / part '%s' — %d meshes",
                layer, part_name, len(part_meshes),
            )
            part_features = features_from_baked_meshes(part_meshes)

            if use_chunking:
                n_chunks = chunk_to_gltf(part_meshes, part_tmp, chunk_size=chunk_size)
                if n_chunks == 0:
                    continue

                chunk_gltfs = sorted(part_tmp.glob("chunk_*.gltf"))
                chunk_dirs: list[Path] = []
                chunk_names: list[str] = []
                for gf in chunk_gltfs:
                    cname = gf.stem
                    chunk_input = part_tmp / cname
                    chunk_input.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(gf, chunk_input / gf.name)
                    bin_file = gf.with_suffix(".bin")
                    if bin_file.exists():
                        shutil.copy2(bin_file, chunk_input / bin_file.name)
                    chunk_dirs.append(chunk_input)
                    chunk_names.append(cname)

                _run_mago_tiler_per_chunk(
                    chunk_dirs, chunk_names, part_out, mago_jar,
                    crs=crs, lat=lat, lon=lon, vertical_datum=vertical_datum,
                    max_lod=max_lod,
                )
                for cn in chunk_names:
                    _postprocess_tiles(
                        part_out / cn,
                        b3dm=b3dm, draco=draco,
                        batch_features=part_features,
                    )
                _write_inlined_tileset(part_out, chunk_names, version=ts_version)
            else:
                part_gltf = part_tmp / f"{part_name}.gltf"
                export_to_gltf(part_meshes, part_gltf)
                logger.info(
                    "Cesium3DTiles: layer '%s' / part '%s' — running mago tiler...",
                    layer, part_name,
                )
                _run_mago_tiler(
                    part_tmp, part_out, mago_jar=mago_jar,
                    crs=crs, lat=lat, lon=lon, vertical_datum=vertical_datum,
                    max_lod=max_lod,
                )
                _postprocess_tiles(
                    part_out,
                    b3dm=b3dm, draco=draco,
                    batch_features=part_features,
                )
            part_names.append(part_name)

        if part_names:
            _write_inlined_tileset(layer_out, part_names, version=ts_version)
    else:
        all_features = features_from_baked_meshes(baked)
        if use_chunking:
            logger.info(
                "Cesium3DTiles: layer '%s' — chunking instancer (%.0f m)...",
                layer, chunk_size,
            )
            n_chunks = chunk_to_gltf(baked, layer_tmp, chunk_size=chunk_size)
            if n_chunks == 0:
                return

            chunk_gltfs = sorted(layer_tmp.glob("chunk_*.gltf"))
            chunk_dirs_: list[Path] = []
            chunk_names_: list[str] = []
            for gf in chunk_gltfs:
                cname = gf.stem
                chunk_input = layer_tmp / cname
                chunk_input.mkdir(parents=True, exist_ok=True)
                shutil.copy2(gf, chunk_input / gf.name)
                bin_file = gf.with_suffix(".bin")
                if bin_file.exists():
                    shutil.copy2(bin_file, chunk_input / bin_file.name)
                chunk_dirs_.append(chunk_input)
                chunk_names_.append(cname)

            _run_mago_tiler_per_chunk(
                chunk_dirs_, chunk_names_, layer_out, mago_jar,
                crs=crs, lat=lat, lon=lon, vertical_datum=vertical_datum,
                max_lod=max_lod,
            )
            for cn in chunk_names_:
                _postprocess_tiles(
                    layer_out / cn,
                    b3dm=b3dm, draco=draco,
                    batch_features=all_features,
                )
            _write_inlined_tileset(layer_out, chunk_names_, version=ts_version)
        else:
            gltf = layer_tmp / f"{input_usd.stem}_{layer}.gltf"
            export_to_gltf(baked, gltf)
            logger.info("Cesium3DTiles: layer '%s' — running mago tiler...", layer)
            _run_mago_tiler(
                layer_tmp, layer_out, mago_jar=mago_jar,
                crs=crs, lat=lat, lon=lon, vertical_datum=vertical_datum,
                max_lod=max_lod,
            )
            _postprocess_tiles(
                layer_out,
                b3dm=b3dm, draco=draco,
                batch_features=all_features,
            )


# ---------------------------------------------------------------------------
# Main export entry point
# ---------------------------------------------------------------------------

def export_usd_to_cesium3dtiles(
    input_usd: str | Path,
    output_dir: str | Path,
    *,
    split_layers: bool = True,
    b3dm: bool = False,
    draco: bool = True,
    gzip: bool = True,
    mago_jar: str = "/opt/mago-3d-tiler.jar",
    chunk_size: float | None = None,
    veg_instanced: bool = True,
    max_lod: int = 0,
) -> None:
    """Export *input_usd* as Cesium 3D Tiles under *output_dir*."""
    input_usd = Path(input_usd)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    crs, lat, lon, vertical_datum, center_z = _extract_georef(input_usd)
    if lat is None or lon is None:
        raise RuntimeError(
            "Missing georeferencing in USD (asim:center_lat, asim:center_lon). "
            "Cesium export requires scene center metadata."
        )
    if crs is None:
        raise RuntimeError(
            "Missing scene CRS in USD (asim:crs). "
            "Cesium export requires the projected scene CRS."
        )
    from ..crs import get_transformer, horizontal_crs
    anchor_x, anchor_y = get_transformer(
        "EPSG:4326", horizontal_crs(crs),
    ).transform(lon, lat)
    georef = (crs, float(anchor_x), float(anchor_y), float(lon), float(lat))
    if center_z:
        logger.info("Cesium3DTiles: Z offset from USD = %.3f m (will restore for globe placement)", center_z)

    stage = Usd.Stage.Open(str(input_usd))
    if not stage:
        raise RuntimeError(f"Failed to open USD: {input_usd}")

    if not split_layers:
        layers = ["content"]
        prim_sets: list[list[str] | None] = [None]
    else:
        layers = ["ground_plane", "exterior", "interior"]
        prim_sets = [_layer_prims(stage, "ground_plane"), _layer_prims(stage, "exterior"), _layer_prims(stage, "interior")]

    with tempfile.TemporaryDirectory(prefix="cesium3d_") as td:
        tmp = Path(td)
        exported_layers: list[str] = []
        for layer, only_prim in zip(layers, prim_sets):
            if split_layers and not only_prim:
                continue

            use_chunking = chunk_size is not None and chunk_size > 0
            layer_out = output_dir / layer
            layer_out.mkdir(parents=True, exist_ok=True)
            layer_tmp = tmp / layer
            layer_tmp.mkdir(parents=True, exist_ok=True)
            _prim_filter = only_prim if split_layers else None
            ts_version = "1.1" if not b3dm else "1.0"
            is_per_building = split_layers and layer in ("exterior", "interior")

            baked = BakedMesh.from_meshes(
                stage, only_prim=only_prim, georef=georef,
            )

            if center_z:
                for bm in baked:
                    bm.verts[:, 2] += center_z

            if is_per_building:
                # --- Per-building pipeline (exterior) ---
                if use_chunking:
                    logger.info(
                        "Cesium3DTiles: layer '%s' — per-building chunking (%.0f m)...",
                        layer, chunk_size,
                    )
                    chunk_names, chunk_dirs, chunk_indices = chunk_per_building_gltfs(
                        baked, layer_tmp, chunk_size=chunk_size,
                    )
                    if not chunk_names:
                        logger.info("Cesium3DTiles: layer '%s' — no meshes, skipping", layer)
                        continue

                    _run_mago_tiler_per_chunk(
                        chunk_dirs, chunk_names, layer_out, mago_jar,
                        crs=crs, lat=lat, lon=lon, vertical_datum=vertical_datum,
                        max_lod=max_lod,
                    )
                    for cn in chunk_names:
                        _postprocess_tiles(
                            layer_out / cn,
                            b3dm=b3dm, draco=draco,
                            building_index=chunk_indices[cn],
                        )
                    _write_inlined_tileset(layer_out, chunk_names, version=ts_version)
                else:
                    logger.debug("Cesium3DTiles: layer '%s' — per-building glTF export...", layer)
                    building_index = export_per_building_gltfs(baked, layer_tmp)
                    if not building_index:
                        logger.info("Cesium3DTiles: layer '%s' — no meshes, skipping", layer)
                        continue
                    logger.info("Cesium3DTiles: layer '%s' — running mago tiler...", layer)
                    _run_mago_tiler(
                        layer_tmp, layer_out, mago_jar=mago_jar,
                        crs=crs, lat=lat, lon=lon, vertical_datum=vertical_datum,
                        max_lod=max_lod,
                    )
                    _postprocess_tiles(
                        layer_out,
                        b3dm=b3dm, draco=draco,
                        building_index=building_index,
                    )
            else:
                # --- Merged pipeline (ground_plane, interior, content) ---
                if use_chunking:
                    logger.info(
                        "Cesium3DTiles: layer '%s' — chunking to glTF (%.0f m)...",
                        layer, chunk_size,
                    )
                    n_chunks = chunk_to_gltf(baked, layer_tmp, chunk_size=chunk_size)
                    if n_chunks == 0:
                        logger.info("Cesium3DTiles: layer '%s' — no meshes, skipping", layer)
                        continue

                    chunk_gltfs = sorted(layer_tmp.glob("chunk_*.gltf"))
                    chunk_dirs_merged: list[Path] = []
                    chunk_names_merged: list[str] = []
                    for gf in chunk_gltfs:
                        name = gf.stem
                        chunk_input = layer_tmp / name
                        chunk_input.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(gf, chunk_input / gf.name)
                        bin_file = gf.with_suffix(".bin")
                        if bin_file.exists():
                            shutil.copy2(bin_file, chunk_input / bin_file.name)
                        chunk_dirs_merged.append(chunk_input)
                        chunk_names_merged.append(name)

                    _run_mago_tiler_per_chunk(
                        chunk_dirs_merged, chunk_names_merged, layer_out, mago_jar,
                        crs=crs, lat=lat, lon=lon, vertical_datum=vertical_datum,
                        max_lod=max_lod,
                    )
                    for cn in chunk_names_merged:
                        _postprocess_tiles(
                            layer_out / cn,
                            b3dm=b3dm, draco=draco,
                        )
                    _write_inlined_tileset(layer_out, chunk_names_merged, version=ts_version)
                else:
                    logger.info("Cesium3DTiles: layer '%s' — converting to glTF...", layer)
                    gltf = layer_tmp / f"{input_usd.stem}_{layer}.gltf"
                    ok = export_to_gltf(baked, gltf)
                    if not ok:
                        logger.info("Cesium3DTiles: layer '%s' — no meshes, skipping", layer)
                        continue
                    logger.info("Cesium3DTiles: layer '%s' — running mago tiler...", layer)
                    _run_mago_tiler(
                        layer_tmp, layer_out, mago_jar=mago_jar,
                        crs=crs, lat=lat, lon=lon, vertical_datum=vertical_datum,
                        max_lod=max_lod,
                    )
                    _postprocess_tiles(
                        layer_out,
                        b3dm=b3dm, draco=draco,
                    )

            if b3dm and draco:
                logger.warning(
                    "Cesium3DTiles: layer '%s' — Draco compression is not "
                    "supported with b3dm=true", layer,
                )
            logger.info("Cesium3DTiles: layer '%s' — done", layer)
            exported_layers.append(layer)

        # --- PointInstancer layers (vegetation, etc.) ---
        use_chunking = chunk_size is not None and chunk_size > 0
        if split_layers:
            for prim in stage.Traverse():
                if not prim.IsA(UsdGeom.PointInstancer):
                    continue
                instancer_path = str(prim.GetPath())
                parent_path = str(prim.GetParent().GetPath()) if prim.GetParent() else ""
                layer = parent_path.rsplit("/", 1)[-1] if "/" in parent_path else "instances"

                layer_tmp = tmp / layer
                layer_tmp.mkdir(parents=True, exist_ok=True)
                layer_out = output_dir / layer
                layer_out.mkdir(parents=True, exist_ok=True)
                ts_version = "1.1" if not b3dm else "1.0"

                if veg_instanced:
                    ok = _export_instanced_vegetation(
                        stage, instancer_path, layer, layer_tmp, layer_out,
                        crs=crs, lat=lat, lon=lon,
                        chunk_size=chunk_size or 500.0,
                        center_z=center_z,
                    )
                    if ok:
                        logger.info("Cesium3DTiles: layer '%s' — done (instanced)", layer)
                        exported_layers.append(layer)
                    else:
                        logger.info("Cesium3DTiles: layer '%s' — instanced export produced nothing, skipping", layer)
                else:
                    logger.info("Cesium3DTiles: layer '%s' — baking instancer to glTF...", layer)
                    baked = BakedMesh.from_point_instancer(
                        stage, instancer_path, georef=georef,
                    )
                    if not baked:
                        logger.info("Cesium3DTiles: layer '%s' — no instances, skipping", layer)
                        continue

                    if center_z:
                        for bm in baked:
                            bm.verts[:, 2] += center_z

                    _export_baked_vegetation(
                        baked, layer, layer_tmp, layer_out, input_usd,
                        mago_jar=mago_jar, crs=crs, lat=lat, lon=lon,
                        vertical_datum=vertical_datum, b3dm=b3dm, draco=draco,
                        chunk_size=chunk_size, use_chunking=use_chunking,
                        ts_version=ts_version, max_lod=max_lod,
                    )
                    logger.info("Cesium3DTiles: layer '%s' — done (baked)", layer)
                    exported_layers.append(layer)

        _write_combined_tileset(
            output_dir, exported_layers,
            version="1.1" if not b3dm else "1.0",
        )

    _report_building_counts(
        stage, output_dir, layers, prim_sets, exported_layers,
        chunk_size=chunk_size,
    )

    if gzip:
        logger.info("Cesium3DTiles: applying gzip pre-compression for static hosting...")
        _gzip_compress_tiles(output_dir)

    logger.info(
        "Cesium3DTiles done — CRS=%s  anchor=(%.6f, %.6f)  center_z=%.3f m  "
        "See _debug_georef.log next to USD for full details.",
        crs, lat, lon, center_z,
    )


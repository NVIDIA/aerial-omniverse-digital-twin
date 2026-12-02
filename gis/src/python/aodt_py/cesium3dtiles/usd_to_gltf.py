# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

from .glb_to_b3dm import surface_hash_batch_string
from ..utils import assert_local_frame

logger = logging.getLogger(__name__)


def _prim_matches_filter(
    prim_path_str: str,
    only_prim: str | list[str] | None = None,
    exclude_prim: str | None = None,
) -> bool:
    """True if *prim_path_str* is included by *only_prim* and not *exclude_prim*."""
    if only_prim is not None:
        prims = only_prim if isinstance(only_prim, list) else [only_prim]
        included = any(prim_path_str == p or prim_path_str.startswith(p + "/") for p in prims)
        if exclude_prim is not None:
            excluded = prim_path_str == exclude_prim or prim_path_str.startswith(exclude_prim + "/")
            return included and not excluded
        return included
    if exclude_prim is not None:
        return prim_path_str != exclude_prim and not prim_path_str.startswith(exclude_prim + "/")
    return True


def _triangulate_faces(
    counts: np.ndarray,
    indices: np.ndarray,
    base_idx: int,
) -> np.ndarray:
    """Fan-triangulate USD face counts/indices, offset by *base_idx*."""
    tri_list: list[int] = []
    face_ptr = 0
    for c in counts:
        if c < 3:
            face_ptr += c
            continue
        v0 = int(indices[face_ptr]) + base_idx
        for i in range(1, c - 1):
            tri_list.extend([
                v0,
                int(indices[face_ptr + i]) + base_idx,
                int(indices[face_ptr + i + 1]) + base_idx,
            ])
        face_ptr += c
    return np.array(tri_list, dtype=np.uint32)


def _quat_to_rotation_matrix(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _collect_meshes(
    stage: Usd.Stage,
    only_prim: str | list[str] | None = None,
    exclude_prim: str | None = None,
) -> list[tuple]:
    """Collect mesh data from the stage.

    Returns a list of (points, counts, indices, world_xform, path, name, gsh)
    tuples where *gsh* is the GlobalSurfaceHash int list (may be empty).
    """
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    meshes: list[tuple] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path_str = str(prim.GetPath())
        if not _prim_matches_filter(path_str, only_prim=only_prim, exclude_prim=exclude_prim):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not (points and counts and indices):
            continue
        gsh_attr = prim.GetAttribute("primvars:GlobalSurfaceHash")
        gsh = [int(v) for v in gsh_attr.Get()] if gsh_attr and gsh_attr.IsValid() and gsh_attr.Get() else []
        meshes.append((
            points, counts, indices,
            xform_cache.GetLocalToWorldTransform(prim),
            path_str, prim.GetName(), gsh,
        ))
    return meshes


def _transform_mesh_verts(
    points, world_xform, meters_per_unit: float,
) -> np.ndarray:
    """Transform raw USD points to scene-centred metre coordinates."""
    pts = np.array(points, dtype=np.float64)
    mat = np.array(world_xform).reshape(4, 4).T
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    transformed = np.hstack((pts, ones)) @ mat
    transformed = transformed[:, :3] * meters_per_unit
    return transformed


def reproject_to_anchor_tmerc(
    xy: np.ndarray,
    scene_crs: str,
    anchor_x: float,
    anchor_y: float,
    anchor_lon: float,
    anchor_lat: float,
    *,
    chunk: int = 250_000,
    workers: int | None = None,
) -> np.ndarray:
    """Reproject anchor-local XY metres (*scene_crs*) into a WGS-84
    transverse Mercator centred on the anchor.

    Returns ``(N, 2)`` metres relative to the anchor.  All datum shifts and
    grid corrections are applied by PROJ here so that mago-3d-tiler only ever
    sees the trivial centred tmerc.
    """
    import os
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import pyproj

    from ..crs import get_transformer, horizontal_crs
    from .helpers import _local_tmerc_proj

    src = horizontal_crs(scene_crs)
    dst = _local_tmerc_proj(anchor_lon, anchor_lat)
    tx = get_transformer(src, dst)

    xy = np.asarray(xy, dtype=np.float64)
    n = xy.shape[0]
    if n == 0:
        return xy.copy()
    xs = xy[:, 0] + anchor_x
    ys = xy[:, 1] + anchor_y

    if n <= chunk:
        ox, oy = tx.transform(xs, ys)
        return np.column_stack([ox, oy])

    local = threading.local()

    def _work(sl: slice) -> np.ndarray:
        t = getattr(local, "tx", None)
        if t is None:
            t = local.tx = pyproj.Transformer.from_crs(src, dst, always_xy=True)
        ox, oy = t.transform(xs[sl], ys[sl])
        return np.column_stack([ox, oy])

    slices = [slice(i, min(i + chunk, n)) for i in range(0, n, chunk)]
    nw = workers or min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=nw) as ex:
        parts = list(ex.map(_work, slices))
    return np.concatenate(parts)


def _reproject_verts_inplace(
    verts_list: list[np.ndarray],
    georef: tuple[str, float, float, float, float] | None,
) -> None:
    """Reproject the XY of every vertex array in *verts_list* in one batch."""
    if georef is None or not verts_list:
        return
    counts = [v.shape[0] for v in verts_list]
    all_xy = np.vstack([v[:, :2] for v in verts_list])
    reproj = reproject_to_anchor_tmerc(all_xy, *georef)
    off = 0
    for v, c in zip(verts_list, counts):
        v[:, :2] = reproj[off:off + c]
        off += c


def _write_gltf(
    output_path: Path,
    all_verts: np.ndarray,
    all_indices: np.ndarray,
    *,
    extras: dict | None = None,
) -> None:
    """Write a single-mesh glTF + sidecar .bin file."""
    vertices_bytes = all_verts.tobytes()
    indices_bytes = all_indices.tobytes()
    bin_path = output_path.with_suffix(".bin")
    with open(bin_path, "wb") as f:
        f.write(vertices_bytes)
        f.write(indices_bytes)

    vert_max = all_verts.max(axis=0).tolist()
    vert_min = all_verts.min(axis=0).tolist()

    gltf: dict = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(all_verts.shape[0]),
                "type": "VEC3",
                "max": vert_max,
                "min": vert_min,
            },
            {
                "bufferView": 1,
                "componentType": 5125,
                "count": int(all_indices.shape[0]),
                "type": "SCALAR",
            },
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(vertices_bytes)},
            {"buffer": 0, "byteOffset": len(vertices_bytes), "byteLength": len(indices_bytes)},
        ],
        "buffers": [{"byteLength": len(vertices_bytes) + len(indices_bytes), "uri": bin_path.name}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}}],
    }
    if extras:
        gltf["extras"] = extras
    with open(output_path, "w") as f:
        json.dump(gltf, f, indent=2)


def _compute_grid_cell(
    centroid_x: float, centroid_y: float,
    bbox_min_x: float, bbox_min_y: float,
    cell_size: float,
) -> tuple[int, int]:
    """Return (col, row) grid cell index for a centroid."""
    col = int((centroid_x - bbox_min_x) / cell_size)
    row = int((centroid_y - bbox_min_y) / cell_size)
    return col, row


# ---------------------------------------------------------------------------
# BakedMesh — unified intermediate representation
# ---------------------------------------------------------------------------

@dataclass
class BakedMesh:
    """Transformed mesh ready for glTF export.

    Constructed from either USD mesh prims (``from_meshes``) or baked
    PointInstancer instances (``from_point_instancer``).  Consumed by
    ``export_to_gltf`` and ``chunk_to_gltf``.
    """
    verts: np.ndarray       # (N, 3) float32, scene-centered metres
    indices: np.ndarray     # (M,) uint32, 0-based triangle indices
    path: str               # USD prim path
    name: str               # prim name
    centroid_x: float
    centroid_y: float
    gsh: list[int]          # GlobalSurfaceHash values (may be empty)
    mesh_part: str = ""     # prototype mesh name (e.g. "trunk", "canopyCylinder")

    @staticmethod
    def from_meshes(
        stage: Usd.Stage,
        only_prim: str | list[str] | None = None,
        exclude_prim: str | None = None,
        georef: tuple[str, float, float, float, float] | None = None,
    ) -> list[BakedMesh]:
        """Collect USD mesh prims, transform to anchor-tmerc metres."""
        meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
        raw = _collect_meshes(stage, only_prim=only_prim, exclude_prim=exclude_prim)
        verts_list = [
            _transform_mesh_verts(points, world_xform, meters_per_unit)
            for points, counts, indices, world_xform, path, name, gsh in raw
        ]
        _reproject_verts_inplace(verts_list, georef)
        result: list[BakedMesh] = []
        for (points, counts, indices, world_xform, path, name, gsh), verts in zip(raw, verts_list):
            counts_np = np.array(counts, dtype=np.int32)
            indices_np = np.array(indices, dtype=np.int32)
            tri_indices = _triangulate_faces(counts_np, indices_np, 0)
            assert_local_frame(verts, what=f"baked mesh verts {path}")
            result.append(BakedMesh(
                verts=verts.astype(np.float32),
                indices=tri_indices,
                path=path,
                name=name,
                centroid_x=float(verts[:, 0].mean()),
                centroid_y=float(verts[:, 1].mean()),
                gsh=gsh,
            ))
        return result

    @staticmethod
    def from_point_instancer(
        stage: Usd.Stage,
        instancer_path: str,
        georef: tuple[str, float, float, float, float] | None = None,
    ) -> list[BakedMesh]:
        """Bake each PointInstancer instance into individual BakedMeshes."""
        prim = stage.GetPrimAtPath(instancer_path)
        if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.PointInstancer):
            return []

        instancer = UsdGeom.PointInstancer(prim)
        positions = instancer.GetPositionsAttr().Get()
        proto_indices_attr = instancer.GetProtoIndicesAttr().Get()
        if not positions or not proto_indices_attr:
            return []

        orientations = instancer.GetOrientationsAttr().Get()
        scales_attr = instancer.GetScalesAttr().Get()

        proto_targets = instancer.GetPrototypesRel().GetTargets()
        if not proto_targets:
            return []

        meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))

        proto_geom: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, str]]] = {}
        for proto_idx, proto_path in enumerate(proto_targets):
            proto_prim = stage.GetPrimAtPath(proto_path)
            if not proto_prim:
                continue
            meshes = []
            for desc in Usd.PrimRange(proto_prim):
                if not desc.IsA(UsdGeom.Mesh):
                    continue
                mesh = UsdGeom.Mesh(desc)
                vis = mesh.ComputeVisibility(Usd.TimeCode.Default())
                if vis == UsdGeom.Tokens.invisible:
                    continue
                pts = mesh.GetPointsAttr().Get()
                cts = mesh.GetFaceVertexCountsAttr().Get()
                idx = mesh.GetFaceVertexIndicesAttr().Get()
                if pts and cts and idx:
                    meshes.append((
                        np.array(pts, dtype=np.float64),
                        np.array(cts, dtype=np.int32),
                        np.array(idx, dtype=np.int32),
                        desc.GetName(),
                    ))
            proto_geom[proto_idx] = meshes

        parent_path = str(prim.GetParent().GetPath()) if prim.GetParent() else ""
        layer_name = parent_path.rsplit("/", 1)[-1] if "/" in parent_path else "instances"

        verts_list: list[np.ndarray] = []
        metas: list[tuple[np.ndarray, str, str]] = []
        for i, pi in enumerate(proto_indices_attr):
            pi = int(pi)
            if pi not in proto_geom:
                continue
            pos = np.array([float(positions[i][0]), float(positions[i][1]), float(positions[i][2])])

            rot_mat = np.eye(3, dtype=np.float64)
            if orientations and i < len(orientations):
                q = orientations[i]
                rot_mat = _quat_to_rotation_matrix(
                    float(q.GetReal()),
                    float(q.GetImaginary()[0]),
                    float(q.GetImaginary()[1]),
                    float(q.GetImaginary()[2]),
                )

            scale = np.ones(3, dtype=np.float64)
            if scales_attr and i < len(scales_attr):
                s = scales_attr[i]
                scale = np.array([float(s[0]), float(s[1]), float(s[2])])

            for pts, cts, idx, mesh_name in proto_geom[pi]:
                transformed = (pts * scale) @ rot_mat.T + pos
                transformed *= meters_per_unit
                verts_list.append(transformed)
                metas.append((_triangulate_faces(cts, idx, 0), f"{layer_name}_{i}_{mesh_name}", mesh_name))

        _reproject_verts_inplace(verts_list, georef)

        result: list[BakedMesh] = []
        for transformed, (tri_indices, instance_name, mesh_name) in zip(verts_list, metas):
            assert_local_frame(
                transformed, what=f"instancer verts {instancer_path}/{instance_name}"
            )
            result.append(BakedMesh(
                verts=transformed.astype(np.float32),
                indices=tri_indices,
                path=f"{instancer_path}/{instance_name}",
                name=instance_name,
                centroid_x=float(transformed[:, 0].mean()),
                centroid_y=float(transformed[:, 1].mean()),
                gsh=[],
                mesh_part=mesh_name,
            ))

        return result


# ---------------------------------------------------------------------------
# Generic export functions (work on list[BakedMesh] from any source)
# ---------------------------------------------------------------------------

def _build_batch_table(meshes: list[BakedMesh]) -> dict:
    """Batch-table dict of building_id, name, and optional GlobalSurfaceHash."""
    feature_ids = [m.path for m in meshes]
    feature_names = [m.name for m in meshes]
    # Joined decimal strings: a 64-bit key does not survive a JSON number.
    feature_gsh = [surface_hash_batch_string(m.gsh) for m in meshes]
    batch_table: dict = {
        "building_id": feature_ids,
        "building_name": feature_names,
    }
    if any(feature_gsh):
        batch_table["GlobalSurfaceHash"] = feature_gsh
    return batch_table


def features_from_baked_meshes(meshes: list[BakedMesh]) -> list[dict]:
    """Build feature dicts (with centroid) for KDTree-based metadata injection."""
    return [
        {
            "building_id": m.path,
            "building_name": m.name,
            "centroid": (m.centroid_x, m.centroid_y, float(m.verts[:, 2].mean())),
            "global_surface_hash": m.gsh,
            "mesh_part": m.mesh_part,
        }
        for m in meshes
    ]


def export_to_gltf(
    meshes: list[BakedMesh],
    output_path: Path,
) -> bool:
    """Write all *meshes* into a single glTF file with batch table."""
    if not meshes:
        return False

    vert_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    vert_offset = 0
    for m in meshes:
        vert_chunks.append(m.verts)
        idx_chunks.append(m.indices + vert_offset)
        vert_offset += m.verts.shape[0]

    all_verts = np.concatenate(vert_chunks, axis=0).astype(np.float32)
    assert_local_frame(all_verts, what=f"gltf verts {output_path}")
    all_indices = np.concatenate(idx_chunks, axis=0)
    logger.info("glTF export: %d meshes, %d vertices, %d indices",
                len(meshes), all_verts.shape[0], all_indices.shape[0])

    _write_gltf(output_path, all_verts, all_indices, extras={
        "aodt_batch_table": _build_batch_table(meshes),
    })
    return True


def chunk_to_gltf(
    meshes: list[BakedMesh],
    output_dir: Path,
    chunk_size: float = 500.0,
) -> int:
    """Write *meshes* into spatially-chunked glTF files.

    Each mesh is assigned to a grid cell based on its centroid.
    Returns the number of glTF files written.
    """
    if not meshes:
        return 0

    logger.info(
        "chunk_to_gltf: %d meshes (%d total vertices)",
        len(meshes),
        sum(m.verts.shape[0] for m in meshes),
    )

    xs = [m.centroid_x for m in meshes]
    ys = [m.centroid_y for m in meshes]
    bbox_min_x, bbox_min_y = min(xs), min(ys)

    cells: dict[tuple[int, int], list[int]] = {}
    for idx, m in enumerate(meshes):
        cell = _compute_grid_cell(m.centroid_x, m.centroid_y, bbox_min_x, bbox_min_y, chunk_size)
        cells.setdefault(cell, []).append(idx)

    cell_sizes = [len(v) for v in cells.values()]
    logger.info(
        "chunk_to_gltf: %d meshes -> %d cells (%.0f m), "
        "min %d / max %d / avg %.1f meshes per cell",
        len(meshes), len(cells), chunk_size,
        min(cell_sizes), max(cell_sizes), sum(cell_sizes) / len(cell_sizes),
    )

    written = 0
    for (col, row), mesh_indices in cells.items():
        vert_chunks: list[np.ndarray] = []
        idx_chunks: list[np.ndarray] = []
        cell_meshes: list[BakedMesh] = []
        vert_offset = 0

        for mi in mesh_indices:
            m = meshes[mi]
            vert_chunks.append(m.verts)
            idx_chunks.append(m.indices + vert_offset)
            vert_offset += m.verts.shape[0]
            cell_meshes.append(m)

        if not vert_chunks:
            continue

        all_verts = np.concatenate(vert_chunks, axis=0).astype(np.float32)
        assert_local_frame(all_verts, what=f"gltf chunk {col}_{row} verts")
        all_indices = np.concatenate(idx_chunks, axis=0)
        out_path = output_dir / f"chunk_{col}_{row}.gltf"
        _write_gltf(out_path, all_verts, all_indices, extras={
            "aodt_batch_table": _build_batch_table(cell_meshes),
        })
        written += 1

    logger.info("chunk_to_gltf: wrote %d chunk files", written)
    return written


def _sanitize_filename(name: str) -> str:
    """Convert a prim name to a filesystem-safe filename stem."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name) or "building"


def _write_building_index(output_dir: Path, index: dict) -> Path:
    """Write ``.buildings.json`` mapping filename to attributes."""
    path = output_dir / ".buildings.json"
    with open(path, "w") as f:
        json.dump(index, f, indent=2)
    return path


def export_per_building_gltfs(
    meshes: list[BakedMesh],
    output_dir: Path,
) -> dict:
    """Write one glTF per ``BakedMesh`` and a ``.buildings.json`` index.

    Returns the building index mapping ``{filename: {building_id, building_name, global_surface_hash}}``.
    """
    if not meshes:
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)

    building_index: dict = {}
    used_stems: dict[str, int] = {}

    for m in meshes:
        stem = _sanitize_filename(m.name)
        count = used_stems.get(stem, 0)
        unique_stem = f"{stem}_{count}" if count else stem
        used_stems[stem] = count + 1

        filename = f"{unique_stem}.gltf"
        _write_gltf(output_dir / filename, m.verts, m.indices)

        building_index[filename] = {
            "building_id": m.path,
            "building_name": m.name,
            "global_surface_hash": m.gsh,
        }

    _write_building_index(output_dir, building_index)
    logger.debug(
        "Per-building glTF export: %d buildings to %s",
        len(meshes), output_dir,
    )
    return building_index


def chunk_per_building_gltfs(
    meshes: list[BakedMesh],
    output_dir: Path,
    chunk_size: float = 500.0,
) -> tuple[list[str], list[Path], dict[str, dict]]:
    """Spatially chunk meshes and write per-building glTFs per chunk.

    Returns ``(chunk_names, chunk_dirs, {chunk_name: building_index})``.
    """
    if not meshes:
        return [], [], {}

    xs = [m.centroid_x for m in meshes]
    ys = [m.centroid_y for m in meshes]
    bbox_min_x, bbox_min_y = min(xs), min(ys)

    cells: dict[tuple[int, int], list[int]] = {}
    for idx, m in enumerate(meshes):
        cell = _compute_grid_cell(m.centroid_x, m.centroid_y, bbox_min_x, bbox_min_y, chunk_size)
        cells.setdefault(cell, []).append(idx)

    chunk_names: list[str] = []
    chunk_dirs: list[Path] = []
    chunk_indices: dict[str, dict] = {}

    for (col, row), mesh_indices in cells.items():
        name = f"chunk_{col}_{row}"
        chunk_dir = output_dir / name
        cell_meshes = [meshes[i] for i in mesh_indices]
        building_index = export_per_building_gltfs(cell_meshes, chunk_dir)
        chunk_names.append(name)
        chunk_dirs.append(chunk_dir)
        chunk_indices[name] = building_index

    logger.info(
        "chunk_per_building_gltfs: %d meshes -> %d chunks (%.0f m), %d total buildings",
        len(meshes), len(chunk_names), chunk_size,
        sum(len(v) for v in chunk_indices.values()),
    )
    return chunk_names, chunk_dirs, chunk_indices


# ---------------------------------------------------------------------------
# Backward-compatible wrappers (used by existing tests and external callers)
# ---------------------------------------------------------------------------

def export_mesh_to_gltf(
    stage: Usd.Stage,
    output_path: Path,
    only_prim: str | list[str] | None = None,
    exclude_prim: str | None = None,
    georef: tuple[str, float, float, float, float] | None = None,
) -> bool:
    """Export USD mesh prims to a single glTF at *output_path*."""
    meshes = BakedMesh.from_meshes(stage, only_prim=only_prim,
                                   exclude_prim=exclude_prim,
                                   georef=georef)
    return export_to_gltf(meshes, output_path)


def chunk_meshes_to_gltf(
    stage: Usd.Stage,
    output_dir: Path,
    only_prim: str | list[str] | None = None,
    exclude_prim: str | None = None,
    chunk_size: float = 500.0,
    georef: tuple[str, float, float, float, float] | None = None,
) -> int:
    """Export USD mesh prims as spatially chunked glTF files under *output_dir*."""
    meshes = BakedMesh.from_meshes(stage, only_prim=only_prim,
                                   exclude_prim=exclude_prim,
                                   georef=georef)
    return chunk_to_gltf(meshes, output_dir, chunk_size=chunk_size)


def export_instancer_to_gltf(
    stage: Usd.Stage,
    output_path: Path,
    instancer_path: str,
    georef: tuple[str, float, float, float, float] | None = None,
) -> bool:
    """Bake a PointInstancer to a single glTF at *output_path*."""
    meshes = BakedMesh.from_point_instancer(stage, instancer_path, georef=georef)
    return export_to_gltf(meshes, output_path)

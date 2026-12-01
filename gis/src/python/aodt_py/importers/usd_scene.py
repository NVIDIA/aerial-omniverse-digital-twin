# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import buildings and terrain from existing USD files.

Traverses all Mesh prims, classifies each as terrain or building using
name/path heuristics and ObjectType attributes, then returns the
appropriate data structures for SceneBuilder.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from ..crs import UNKNOWN_VERTICAL_DATUM, named_vertical_crs
from ..mesh_utils import cleanup_simple
from ..scene_data import BuildingCollection, BuildingMesh, LayerFrame, TerrainMesh

logger = logging.getLogger(__name__)

_TERRAIN_KEYWORDS = ("terrain", "ground_plane", "ground plane", "ground", "plane")
_TERRAIN_OBJECT_TYPES = {"terrain", "ground", "groundsurface", "ground_plane"}
_MOBILITY_KEYWORDS = ("mobility", "mobility_domain")
_SKIP_PATH_KEYWORDS = ("interior",)
# Building ground patches: copies of the terrain the pipeline rebuilds, so a
# re-import leaves them out instead of merging them into the terrain.
_GROUND_PATCH_SCOPE = "ground_patches"


def _classify_mesh(prim, name: str) -> str:
    """Classify a mesh prim as 'terrain', 'mobility', 'interior', 'visual',
    'ground_patch', or 'building'."""
    name_lower = name.lower()
    path_lower = str(prim.GetPath()).lower()

    # The textured render copy of a building (pre-gate, pre-slice geometry
    # under /visual) shares the simulation prim's name; it must never replace
    # the simulation exterior under /World.
    if path_lower.startswith("/visual/") or "/visual/" in path_lower:
        return "visual"

    for kw in _SKIP_PATH_KEYWORDS:
        if kw in path_lower:
            return "interior"

    if _GROUND_PATCH_SCOPE in path_lower.split("/")[:-1]:
        return "ground_patch"

    for kw in _MOBILITY_KEYWORDS:
        if kw in name_lower or kw in path_lower:
            return "mobility"

    for kw in _TERRAIN_KEYWORDS:
        if kw in name_lower or kw in path_lower:
            return "terrain"

    if prim.HasAttribute("ObjectType"):
        obj_type = prim.GetAttribute("ObjectType").Get()
        if obj_type and str(obj_type).lower() in _TERRAIN_OBJECT_TYPES:
            return "terrain"

    return "building"


def _is_aodt_stage(stage) -> bool:
    """Return True if *stage* was produced by the AODT pipeline."""
    custom = stage.GetRootLayer().customLayerData
    return "gis:version" in custom


def _read_vertical_datum(stage) -> str | None:
    """Read ``asim:vertical_datum`` from ``/World`` (fallback ``/World/ground_plane``).

    ``"unknown"`` (an export whose heights are tied to no datum) reads as None.
    """
    prim = stage.GetPrimAtPath("/World")
    if not prim or not prim.IsValid() or not prim.HasAttribute("asim:vertical_datum"):
        fallback = stage.GetPrimAtPath("/World/ground_plane")
        if fallback and fallback.IsValid():
            prim = fallback
    if not prim or not prim.IsValid() or not prim.HasAttribute("asim:vertical_datum"):
        return None
    value = prim.GetAttribute("asim:vertical_datum").Get()
    if not value or str(value) == UNKNOWN_VERTICAL_DATUM:
        return None
    return str(value)


def _extract_meshes(
    files: list[str],
    terrain_included: bool,
    cleanup: str = "auto",
):
    """Extract building and terrain meshes from USD files.

    *cleanup* controls whether ``cleanup_simple`` runs on each mesh:

    * ``"auto"``   – skip if the USD has AODT metadata (``gis:version``),
                     run otherwise.  This avoids losing triangles to float32
                     precision when re-importing our own output.
    * ``"always"`` – always run (safe for untrusted / external inputs).
    * ``"never"``  – never run (caller guarantees clean input).
    """
    from pxr import Usd, UsdGeom

    buildings: dict[str, dict] = {}
    terrain: dict[str, dict] = {}
    vertical_crs: str | None = None
    # (file, asim:vertical_datum or None when the file has none,
    #  recognised vertical CRS or None)
    datums: list[tuple[str, str | None, str | None]] = []

    for filepath in files:
        stage = Usd.Stage.Open(str(filepath))
        meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
        logger.info("Stage metersPerUnit: %.4f", meters_per_unit)

        run_cleanup = (
            cleanup == "always"
            or (cleanup == "auto" and not _is_aodt_stage(stage))
        )
        if not run_cleanup:
            logger.info("Skipping cleanup_simple (AODT-produced USD detected)")

        datum = _read_vertical_datum(stage)
        if datum is not None:
            try:
                file_vcrs = named_vertical_crs(datum)
            except ValueError:
                file_vcrs = None
                logger.warning(
                    "Unrecognized asim:vertical_datum %r in %s — treating as "
                    "unknown", datum, filepath,
                )
            datums.append((str(filepath), datum, file_vcrs))
            if vertical_crs is None:
                vertical_crs = file_vcrs
        else:
            datums.append((str(filepath), None, None))

        xform_cache = UsdGeom.XformCache()
        visual_skipped = 0

        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue

            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            idx = mesh.GetFaceVertexIndicesAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            name = prim.GetName()

            if pts is None or idx is None:
                continue

            vertices = np.array(pts, dtype=np.float64)
            indices = np.array(idx, dtype=np.uint32)

            # Apply world transform to get all meshes in the same space
            world_xform = xform_cache.GetLocalToWorldTransform(prim)
            mat = np.array(world_xform, dtype=np.float64).reshape(4, 4).T
            if not np.allclose(mat, np.eye(4)):
                ones = np.ones((vertices.shape[0], 1), dtype=np.float64)
                hom = np.hstack((vertices, ones))
                vertices = np.ascontiguousarray((hom @ mat.T)[:, :3])
                logger.debug("Applied world transform to %s", prim.GetPath())

            # Normalize to meters so all pipeline thresholds work correctly
            if abs(meters_per_unit - 1.0) > 1e-6:
                vertices = np.ascontiguousarray(vertices * meters_per_unit)

            if counts is not None and not (np.array(counts) == 3).all():
                logger.info("Skipping %s: contains non-triangles", prim.GetPath())
                continue

            if run_cleanup:
                vertices, indices = cleanup_simple(vertices, indices)
                if vertices.size == 0 or indices.size == 0:
                    logger.info("Skipping %s: empty after cleanup", prim.GetPath())
                    continue

            entry = {"vertices": vertices, "indices": indices}

            # Carry over SurfaceTag if present
            pvapi = UsdGeom.PrimvarsAPI(prim)
            st_pv = pvapi.GetPrimvar("SurfaceTag")
            if st_pv and st_pv.HasValue():
                entry["surface_tags"] = np.array(st_pv.Get(), dtype=np.int32)

            mesh_type = _classify_mesh(prim, name)
            if mesh_type in ("interior", "mobility", "visual", "ground_patch"):
                logger.debug("Skipping %s prim: %s", mesh_type, prim.GetPath())
                visual_skipped += mesh_type == "visual"
                continue
            if mesh_type == "terrain":
                if terrain_included:
                    terrain[name] = entry
                else:
                    logger.debug("Skipping terrain prim (terrain_included=False): %s",
                                 prim.GetPath())
                continue
            buildings[name] = entry

        if visual_skipped:
            # Path-based rule: exact for render copies the AODT exporters write
            # under /visual, but it would also drop real buildings that a
            # third-party file keeps under a scope named "visual".
            logger.warning("Skipped %d mesh prim(s) under a 'visual' scope in %s "
                           "(treated as render copies, not imported)", visual_skipped, filepath)

    _check_one_vertical_datum(datums)
    return buildings, terrain, vertical_crs


def _check_one_vertical_datum(datums) -> None:
    """Raise ValueError when the merged files declare different vertical
    datums, or when some declare one and others none: the merged layers
    carry one datum, so the height conversion would use the wrong grid for
    some of them."""
    if any(raw is None for _, raw, _ in datums) and any(
        raw is not None for _, raw, _ in datums
    ):
        raise ValueError(
            "USD inputs mix files with and without asim:vertical_datum: "
            + ", ".join(
                f"{f}={raw!r}" if raw is not None else f"{f}=(not declared)"
                for f, raw, _ in datums
            )
            + " — declare the same datum on every file or import them"
            " separately"
        )
    keys = {(vcrs if vcrs is not None else raw.strip().lower())
            for _, raw, vcrs in datums if raw is not None}
    if len(keys) > 1:
        raise ValueError(
            "USD inputs declare different asim:vertical_datum values: "
            + ", ".join(f"{f}={raw!r}" for f, raw, _ in datums)
            + " — convert them to one datum or import them separately"
        )


class UsdBuildingImporter:
    """Import building meshes from USD files, skipping terrain, interiors, and mobility prims."""

    def run(
        self,
        *,
        files: list[str],
        terrain_included: bool = False,
        cleanup: str = "auto",
        **kwargs,
    ) -> BuildingCollection:
        """Extract building Mesh prims from *files* and return a BuildingCollection."""
        buildings_raw, _, vertical_crs = _extract_meshes(
            files, terrain_included, cleanup=cleanup,
        )

        collection = BuildingCollection()
        for name, entry in buildings_raw.items():
            collection.add(BuildingMesh(
                name=name,
                vertices=entry["vertices"],
                indices=entry["indices"],
                surface_tags=entry.get("surface_tags"),
            ))
        collection.frame = LayerFrame.LOCAL
        collection.source_crs = None
        collection.vertical_crs = vertical_crs
        collection.heights_absolute = True

        logger.info("USD: imported %d buildings", len(collection))
        return collection


class UsdTerrainImporter:
    """Import terrain meshes from USD files using name/path and ObjectType heuristics."""

    def run(
        self,
        *,
        files: list[str],
        terrain_included: bool = True,
        cleanup: str = "auto",
        **kwargs,
    ) -> TerrainMesh:
        """Extract terrain Mesh prims from *files* and return a combined TerrainMesh."""
        _, terrain_raw, vertical_crs = _extract_meshes(
            files, terrain_included=True, cleanup=cleanup,
        )

        if not terrain_raw:
            logger.warning("USD: no terrain meshes found")
            return TerrainMesh(
                vertices=np.empty((0, 3), dtype=np.float64),
                indices=np.empty(0, dtype=np.uint32),
                frame=LayerFrame.LOCAL,
                source_crs=None,
                vertical_crs=vertical_crs,
            )

        if len(terrain_raw) > 1:
            names = list(terrain_raw.keys())
            logger.warning(
                "Multiple terrain meshes detected: %s. Combining them.", names
            )

        all_verts: list[np.ndarray] = []
        all_idx: list[np.ndarray] = []
        offset = 0
        for name, entry in terrain_raw.items():
            all_verts.append(entry["vertices"])
            all_idx.append(entry["indices"] + offset)
            offset += entry["vertices"].shape[0]

        # USD terrain is already in the anchor-local frame.
        mesh = TerrainMesh(
            vertices=np.concatenate(all_verts),
            indices=np.concatenate(all_idx),
            frame=LayerFrame.LOCAL,
            source_crs=None,
            vertical_crs=vertical_crs,
        )
        logger.info("USD: imported terrain (%d verts, %d tris)",
                     mesh.vertex_count, mesh.triangle_count)
        return mesh

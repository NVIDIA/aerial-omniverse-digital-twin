# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import terrain from CityGML files (TINRelief / ReliefFeature)."""

from __future__ import annotations

import logging

import numpy as np

from ..crs import vertical_crs_of
from ..scene_data import LayerFrame, TerrainMesh
from .gml_cache import (
    gml_axis_swap,
    load_citygml,
    require_same_gml_crs,
    resolve_gml_crs,
)

logger = logging.getLogger(__name__)


def _terrain_kinds() -> tuple:
    import pycitygml

    return (pycitygml.TINRelief, pycitygml.ReliefFeature)


class GmlTerrainImporter:
    """Extract terrain meshes from CityGML files.

    Vertices are returned in the native CRS of the source files (or
    ``crs`` when overridden). Without a CRS the layer is anchor-local.
    """

    def run(
        self,
        *,
        files: list[str],
        crs: str | None = None,
        **kwargs,
    ) -> TerrainMesh:
        """Load TINRelief / ReliefFeature terrain from CityGML *files*."""
        import triangulation_tools

        all_vertices: list[np.ndarray] = []
        all_indices: list[np.ndarray] = []
        offset = 0
        resolved_crs: str | None = None
        first_file = None

        for file_path in files:
            logger.info("Loading CityGML terrain: %s", file_path)
            data = load_citygml(file_path)
            file_crs = resolve_gml_crs(data, crs, file_path=file_path)
            # One mesh carries one source CRS: every file must resolve to
            # the first file's.
            if first_file is None:
                first_file, resolved_crs = file_path, file_crs
            else:
                require_same_gml_crs((first_file, resolved_crs),
                                     (file_path, file_crs))
            # One axis-order decision per file, shared with the other
            # CityGML layer importer.
            swap = (gml_axis_swap(file_path, file_crs)
                    if file_crs is not None else False)

            for name, structure in data.items():
                if structure["kind"] not in _terrain_kinds():
                    continue

                vertices = structure["polygon_vertices"].copy()
                if swap:
                    vertices[:, [0, 1]] = vertices[:, [1, 0]]
                indices = np.arange(vertices.shape[0], dtype=np.uint32)

                triangles, _ = triangulation_tools.triangulateMulti(
                    vertices,
                    indices,
                    structure["polygon_rings"],
                    structure["polygon_indices"],
                )

                all_vertices.append(vertices)
                all_indices.append(triangles + offset)
                offset += vertices.shape[0]
                logger.info("Found terrain mesh: %s (%d verts)", name, vertices.shape[0])

        frame = LayerFrame.SOURCE if resolved_crs else LayerFrame.LOCAL
        vertical_crs = vertical_crs_of(resolved_crs)

        if not all_vertices:
            logger.warning("No terrain found in GML files")
            return TerrainMesh(
                vertices=np.empty((0, 3), dtype=np.float64),
                indices=np.empty(0, dtype=np.uint32),
                frame=frame,
                source_crs=resolved_crs,
                vertical_crs=vertical_crs,
            )

        return TerrainMesh(
            vertices=np.concatenate(all_vertices),
            indices=np.concatenate(all_indices),
            frame=frame,
            source_crs=resolved_crs,
            vertical_crs=vertical_crs,
        )

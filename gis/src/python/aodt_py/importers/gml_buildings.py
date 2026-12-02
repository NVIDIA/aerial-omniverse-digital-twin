# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import buildings from CityGML files."""

from __future__ import annotations

import logging

import numpy as np

from ..crs import vertical_crs_of
from ..scene_data import BuildingCollection, BuildingMesh, LayerFrame
from .gml_cache import (
    gml_axis_swap,
    load_citygml,
    require_same_gml_crs,
    resolve_gml_crs,
)

logger = logging.getLogger(__name__)


class GmlBuildingImporter:
    """Parse CityGML files and extract building meshes.

    Vertices are returned in the native CRS of the source files (or
    ``crs`` when overridden). CRS reprojection happens later in
    ``normalize()``. Without a CRS the layer is anchor-local (legacy
    non-georeferenced behaviour).
    """

    def run(
        self,
        *,
        files: list[str],
        crs: str | None = None,
        **kwargs,
    ) -> BuildingCollection:
        """Load building meshes from CityGML *files*."""
        import triangulation_tools

        collection = BuildingCollection()
        resolved_crs: str | None = None
        first_file = None

        for file_path in files:
            logger.info("Loading CityGML: %s", file_path)
            data = load_citygml(file_path)
            file_crs = resolve_gml_crs(data, crs, file_path=file_path)
            # One layer carries one source CRS: every file must resolve
            # to the first file's.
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
                if structure["kind"] in _terrain_kinds():
                    continue

                vertices = structure["polygon_vertices"].copy()
                if swap:
                    vertices[:, [0, 1]] = vertices[:, [1, 0]]
                indices = np.arange(vertices.shape[0], dtype=np.uint32)

                triangles, polygon_index = triangulation_tools.triangulateMulti(
                    vertices,
                    indices,
                    structure["polygon_rings"],
                    structure["polygon_indices"],
                )

                polygon_tag = structure["polygon_SurfaceTag"]
                surface_tags = polygon_tag[polygon_index].copy()

                polygon_uv = structure.get("polygon_uv")
                uv = polygon_uv.reshape((-1, 2)) if polygon_uv is not None else None

                textures_raw = structure.get("textures")
                tex_index = structure.get("polygon_texture_index")

                building = BuildingMesh(
                    name=name,
                    vertices=vertices,
                    indices=triangles,
                    surface_tags=surface_tags,
                    polygon_uv=uv,
                    polygon_index=polygon_index,
                    textures=textures_raw,
                    texture_index=tex_index,
                )
                collection.add(building)

        collection.frame = LayerFrame.SOURCE if resolved_crs else LayerFrame.LOCAL
        collection.source_crs = resolved_crs
        collection.vertical_crs = vertical_crs_of(resolved_crs)
        collection.heights_absolute = True

        logger.info("Parsed %d buildings from %d file(s)", len(collection), len(files))
        return collection


def _terrain_kinds() -> tuple:
    import pycitygml

    return (pycitygml.TINRelief, pycitygml.ReliefFeature)

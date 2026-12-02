# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import terrain by fetching AWS Terrarium DEM tiles.

Terrarium heights are EGM96 orthometric (``vertical_crs="EPSG:5773"``)
and tile mosaics are written in EPSG:3857, the native tile grid.
"""

from __future__ import annotations

import logging
import pathlib
import shutil
import tempfile
from typing import Optional

from .geotiff_terrain import GeoTiffTerrainImporter
from .terrarium_geotiff_source import fetch_terrarium_mosaic
from ..scene_data import LayerFrame, TerrainMesh

logger = logging.getLogger(__name__)


class TerrariumTerrainImporter:
    """Fetch a Terrarium DEM mosaic for *bounds* and import as a TerrainMesh.

    Keyword args accepted by ``run()``:
        bounds:              ``(min_lon, min_lat, max_lon, max_lat)`` WGS-84.
        zoom:                Terrarium tile zoom (default 12, ~38 m/px at
                             the equator; z14 ≈ 9.6 m).
        max_resolution:      Downsample to this pixel size in metres.

    Exposes ``_temp_dir`` so ``SceneBuilder._track_temp`` can clean the
    tile cache and ``SceneBuilder.import_terrain`` can hash the tiles.
    """

    _temp_dir: Optional[str] = None

    def run(
        self,
        *,
        bounds: tuple[float, float, float, float],
        zoom: int = 12,
        max_resolution: Optional[float] = None,
        **_kwargs,
    ) -> TerrainMesh:
        """Fetch a Terrarium DEM mosaic for *bounds* and return a triangulated TerrainMesh."""
        self._temp_dir = tempfile.mkdtemp(prefix="aodt_terrarium_")
        try:
            mosaic_path = pathlib.Path(self._temp_dir) / "mosaic.tif"
            logger.info("Terrarium: fetching DEM mosaic for bounds=%s at zoom=%d",
                        bounds, zoom)
            fetch_terrarium_mosaic(bounds, zoom, mosaic_path)

            mesh = GeoTiffTerrainImporter().run(
                files=[str(mosaic_path)],
                max_resolution=max_resolution,
                source_crs="EPSG:3857",
            )
            mesh.frame = LayerFrame.SOURCE
            mesh.source_crs = "EPSG:3857"
            mesh.vertical_crs = "EPSG:5773"
            return mesh
        except Exception:
            if self._temp_dir:
                shutil.rmtree(self._temp_dir, ignore_errors=True)
                self._temp_dir = None
            raise

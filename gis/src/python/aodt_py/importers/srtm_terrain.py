# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import terrain from Mapzen Skadi SRTM tiles (EGM96)."""

from __future__ import annotations

import logging
import pathlib
import shutil
import tempfile
from typing import Optional

from .geotiff_terrain import GeoTiffTerrainImporter
from .srtm_geotiff_source import fetch_srtm_mosaic
from ..scene_data import LayerFrame, TerrainMesh

logger = logging.getLogger(__name__)


class SrtmTerrainImporter:
    """Fetch Mapzen Skadi SRTM tiles for *bounds* and import as a TerrainMesh."""

    _temp_dir: Optional[str] = None

    def run(
        self,
        *,
        bounds: tuple[float, float, float, float],
        max_resolution: Optional[float] = None,
        **_kwargs,
    ) -> TerrainMesh:
        """Download a Skadi mosaic and convert it to a triangulated TerrainMesh."""
        self._temp_dir = tempfile.mkdtemp(prefix="aodt_srtm_")
        try:
            mosaic_path = pathlib.Path(self._temp_dir) / "mosaic.tif"
            logger.info("SRTM: fetching Skadi mosaic for bounds=%s", bounds)
            fetch_srtm_mosaic(bounds, mosaic_path)

            mesh = GeoTiffTerrainImporter().run(
                files=[str(mosaic_path)],
                max_resolution=max_resolution,
                source_crs="EPSG:4326",
            )
            mesh.frame = LayerFrame.SOURCE
            mesh.source_crs = "EPSG:4326"
            mesh.vertical_crs = "EPSG:5773"
            return mesh
        except Exception:
            if self._temp_dir:
                shutil.rmtree(self._temp_dir, ignore_errors=True)
                self._temp_dir = None
            raise

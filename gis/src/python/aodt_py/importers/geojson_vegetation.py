# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import vegetation points from a GeoJSON file."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pyproj

from ..crs import crs_from_srsname, get_transformer
from ..scene_data import InstanceLayer

logger = logging.getLogger(__name__)

# OGC CRS84 (lon/lat WGS-84) in its URN and URL spellings.
_CRS84 = re.compile(r"(?:^|[:/])CRS84$", re.IGNORECASE)


class GeoJsonVegetationImporter:
    """Import vegetation instance points from GeoJSON Point features."""

    def run(
        self,
        *,
        file: str,
        default_scale: float = 1.0,
        **_kwargs,
    ) -> InstanceLayer:
        """Read Point features from a GeoJSON file.

        Parameters
        ----------
        file : str
            Path to the GeoJSON file.
        default_scale : float
            Uniform scale applied to every instance (default 1.0).
        """
        path = Path(file)
        if not path.exists():
            raise FileNotFoundError(f"GeoJSON file not found: {file}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        features = data.get("features", [])
        if not features:
            logger.warning("No features in %s", file)
            return InstanceLayer(
                positions_geo=np.empty((0, 2), dtype=np.float64),
                usd_path="/World/vegetation",
                source_crs="EPSG:4326",
            )

        crs = "EPSG:4326"
        crs_block = data.get("crs")
        if crs_block and isinstance(crs_block, dict):
            crs_name = (crs_block.get("properties") or {}).get("name")
            if crs_name:
                if _CRS84.search(str(crs_name)):
                    crs = "EPSG:4326"
                else:
                    parsed = crs_from_srsname(crs_name)
                    if parsed is None:
                        raise ValueError(
                            f"GeoJSON {file} declares crs {crs_name!r}, "
                            "which is not a recognised EPSG name; reproject "
                            "the file to EPSG:4326 or use an EPSG URN"
                        )
                    crs = parsed

        lons: list[float] = []
        lats: list[float] = []
        skipped = 0

        for feature in features:
            geom = feature.get("geometry")
            if not geom or geom.get("type") != "Point":
                skipped += 1
                continue
            coords = geom.get("coordinates")
            if not coords or len(coords) < 2:
                skipped += 1
                continue
            lons.append(float(coords[0]))
            lats.append(float(coords[1]))

        n = len(lons)
        if n == 0:
            logger.warning("No valid Point features in %s", file)
            return InstanceLayer(
                positions_geo=np.empty((0, 2), dtype=np.float64),
                usd_path="/World/vegetation",
                source_crs=crs,
            )

        positions_geo = np.column_stack([lons, lats])
        if not pyproj.CRS(crs).equals(4326):
            tx = get_transformer(crs, "EPSG:4326")
            positions_geo[:, 0], positions_geo[:, 1] = tx.transform(
                positions_geo[:, 0], positions_geo[:, 1],
            )
        scales = np.full((n, 3), default_scale, dtype=np.float64)

        logger.info(
            "Vegetation GeoJSON: %d points imported (%d skipped) from %s",
            n, skipped, file,
        )

        return InstanceLayer(
            positions_geo=positions_geo,
            usd_path="/World/vegetation",
            scales=scales,
            source_crs=crs,
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export Cesium 3D Tiles from an existing USD scene."""

from __future__ import annotations

import logging
from pathlib import Path

from ..cesium3dtiles import export_usd_to_cesium3dtiles

logger = logging.getLogger(__name__)


class Cesium3dtilesExporter:
    """Write Cesium 3D Tiles from a previously exported USD."""

    def export(self, scene, path: str, **kwargs) -> None:
        """Write 3D Tiles under *path*; requires kwargs ``source_usd``."""
        source_usd = kwargs.get("source_usd")
        if not source_usd:
            raise ValueError(
                "Cesium3dtilesExporter requires 'source_usd' in kwargs. "
                "Export USD first, then export cesium3dtiles."
            )
        output_dir = Path(path)
        output_dir.mkdir(parents=True, exist_ok=True)

        export_usd_to_cesium3dtiles(
            source_usd,
            output_dir,
            split_layers=kwargs.get("split_layers", True),
            b3dm=kwargs.get("b3dm", False),
            draco=kwargs.get("draco", True),
            gzip=kwargs.get("gzip", True),
            mago_jar=kwargs.get("mago_jar", "/opt/mago-3d-tiler.jar"),
            chunk_size=kwargs.get("chunk_size"),
            veg_instanced=kwargs.get("veg_instanced", True),
            max_lod=kwargs.get("max_lod", 0),
        )
        logger.info("Exported Cesium 3D Tiles: %s", output_dir)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pxr import Usd, Sdf, Vt, Gf

GIS_METADATA_SCHEMA_DEFINITION = [
    {
        "name": "gis:dateOfCreation",
        "type": Sdf.ValueTypeNames.String,
        "description": "ISO 8601 datetime string of creation (e.g., '2023-10-26T10:00:00Z').",
        "required": True
    },
    {
        "name": "gis:pipelineParams",
        "type": Sdf.ValueTypeNames.String,
        "description": "The command or process used to generate this USD scene.",
        "required": False
    },
    {
        "name": "gis:mapCRS",
        "type": Sdf.ValueTypeNames.String,
        "description": "Coordinate Reference System definition.",
        "required": True
    },
    {
        "name": "gis:version",
        "type": Sdf.ValueTypeNames.String,
        "description": "Version of the asim_gis codebase.",
        "default": "Unknown"
    },
    {
        "name": "gis:worldChecksum",
        "type": Sdf.ValueTypeNames.String,
        "description": "Checksum of the world prim.",
        "default": "Unknown"
    },
    {
        "name": "gis:inputHash",
        "type": Sdf.ValueTypeNames.String,
        "description": "Stable fingerprint of job parameters and source-file bytes.",
        "required": False
    },
    {
        "name": "gis:inputHashRecipe",
        "type": Sdf.ValueTypeNames.String,
        "description": "Version of the input-hash recipe (bump when normalization changes).",
        "required": False
    },
    {
        "name": "gis:codeVersion",
        "type": Sdf.ValueTypeNames.String,
        "description": "JSON map of versions of libraries that influence the output (aodt, pyproj, proj, gdal, rasterio, usd, python).",
        "required": False
    }
]
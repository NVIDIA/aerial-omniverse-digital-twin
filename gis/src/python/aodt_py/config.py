# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

version = "1.6.0"

_gis_root = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)

_default_drive = (
    os.path.join(_gis_root, "data")
    if os.path.isfile(os.path.join(_gis_root, "pyproject.toml"))
    else "/src/aodt_gis/data"
)
drive = os.environ.get("AODT_GIS_DATA", _default_drive)

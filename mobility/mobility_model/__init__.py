# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""mobility_model — standalone mobility model.

The public API is intentionally small::

    from mobility_model import MobilityParams, MobilityManager

    mp = MobilityParams(...)
    users, scatterers = MobilityManager(mp).generate_mobility()

`generate_mobility` runs the whole engine pipeline and returns a list of `MobilityUser`
sorted by `user_id` and a list of `MobilityScatterer`. Generation failures raise
`MobilityError`.

Each actor owns a list of `Batch` records holding plain float64 numpy arrays:
`samples` with the `SMP` column layout, and `waypoints` / `trajectories` with
the `WP` column layout.
"""

from mobility_model.config import (
    GPXMobilityRequest,
    GetOSMError,
    MobilityError,
    MobilityParams,
)
from mobility_model.engines.gpx.gpx_engine import parse_gpx
from mobility_model.manager import MobilityManager
from mobility_model.model import (
    SMP,
    WP,
    Batch,
    EngineOutput,
    MobilityScatterer,
    MobilityUser,
)
from mobility_model.spawn import SpawnZone

__version__ = "0.1.0"

__all__: list[str] = [
    "SMP",
    "WP",
    "Batch",
    "EngineOutput",
    "GPXMobilityRequest",
    "GetOSMError",
    "MobilityError",
    "MobilityManager",
    "MobilityParams",
    "MobilityScatterer",
    "MobilityUser",
    "SpawnZone",
    "__version__",
    "parse_gpx",
]

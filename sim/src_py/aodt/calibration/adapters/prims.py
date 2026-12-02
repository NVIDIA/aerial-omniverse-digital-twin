# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Final simulation prim container and publication-path preparation."""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict

from aodt.fetcher.antenna_prim import PanelPrim
from aodt.fetcher.node_prim import RUPrim, UEPrim
from aodt.fetcher.sim_config_parser import GPXConfig


def _published_gpx_src(relative_path: str, output_key: str) -> str:
    """Prefix a run-relative GPX path with the publish folder key."""
    key = str(output_key).strip("/")
    if not key or not relative_path:
        return relative_path
    return f"{key}/{relative_path}"


@dataclass
class FetcherPrimContainer:
    """Calibration output expressed in fetcher prim types."""

    ru_prims: Dict[int, RUPrim] = field(default_factory=dict)
    ue_prims: Dict[int, UEPrim] = field(default_factory=dict)
    panel_prims: Dict[int, PanelPrim] = field(default_factory=dict)


def prepare_prims_for_publish(
    container: FetcherPrimContainer,
    output_key: str = "",
) -> FetcherPrimContainer:
    """Prefix trajectory paths without changing the source prims."""
    published = deepcopy(container)
    for ue in published.ue_prims.values():
        ue.gpx_config = GPXConfig(
            src=_published_gpx_src(ue.gpx_config.src, output_key),
            use_pathfinding=ue.gpx_config.use_pathfinding,
        )
    return published

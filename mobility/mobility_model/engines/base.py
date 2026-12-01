# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mobility engine base class."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from mobility_model.config import MobilityParams
from mobility_model.model import EngineOutput


class MobilityEngine(ABC):
    """Protocol for mobility engines.

    Engines ingest MobilityParams and produce MobilityUsers, MobilityScatterers, or both.
    """

    def __init__(self, params: MobilityParams) -> None:
        """Initialize the engine with configuration."""
        self._params = params
        # Start positions (x, y, z in stage units) of the users placed by the
        # engines run before this one, one array per batch. The pipeline sets
        # it; an engine that places procedural actors keeps their starts clear
        # of these positions.
        self.placed_starts: list[NDArray[np.float64]] = []

    @abstractmethod
    def run(self) -> EngineOutput:
        """Run the mobility engine.

        Returns:
            EngineOutput containing procedural and manual MobilityUsers and MobilityScatterers.
            Return empty lists if engine doesn't produce that type.
        """
        ...

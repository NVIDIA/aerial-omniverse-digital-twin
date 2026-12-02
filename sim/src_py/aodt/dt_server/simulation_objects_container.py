# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Container for simulation objects used by Digital Twin server."""

from dataclasses import dataclass
from typing import Optional
from aodt.mobility import (  # type: ignore[attr-defined]
    MobilityState,
)
from aodt.connector.omni_messages import StartSimResult
from aodt.connector.sim_state import SimulationState
from aodt.calibration.models import SimConfigCalibration
from aodt.fetcher.sim_config_parser import SimConfigContainer


@dataclass
class SimulationObjectsContainer:
    """Container to hold simulation objects for Digital Twin server."""

    simulation_state: SimulationState
    start_sim_result: StartSimResult
    mobility_state: MobilityState
    cal_config: Optional[SimConfigCalibration] = None
    sim_cfg_submitted: Optional[SimConfigContainer] = None

# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test simulation state machine."""

from dataclasses import dataclass
import pytest
from aodt.connector.sim_state import SimState, SimTrigger, SimulationState


@dataclass
class TransitionTestCase:
    """Simulation state transition test case."""

    initial_state: SimState = SimState.INIT
    trigger: SimTrigger = SimTrigger.SIM_MOBILITY
    expected_state: SimState = SimState.INIT
    expected_time_idx: int = 0
    expected_transition: bool = False
    description: str = ""


TRANSITION_TEST_CASES = [
    TransitionTestCase(
        initial_state=SimState.INIT,
        trigger=SimTrigger.SIM_MOBILITY,
        expected_state=SimState.MOBILITY_AVAILABLE,
        expected_time_idx=0,
        expected_transition=True,
        description="Init to mobility available transition",
    ),
    TransitionTestCase(
        initial_state=SimState.MOBILITY_AVAILABLE,
        trigger=SimTrigger.SIM_PLAY,
        expected_state=SimState.ONGOING_SIM,
        expected_time_idx=0,
        expected_transition=True,
        description="Mobility available to ongoing sim transition",
    ),
    TransitionTestCase(
        initial_state=SimState.MOBILITY_AVAILABLE,
        trigger=SimTrigger.SIM_MOBILITY,
        expected_state=SimState.MOBILITY_AVAILABLE,
        expected_time_idx=0,
        expected_transition=False,
        description="Mobility available reset on SIM_MOBILITY",
    ),
    TransitionTestCase(
        initial_state=SimState.ONGOING_SIM,
        trigger=SimTrigger.SIM_PAUSE,
        expected_state=SimState.PAUSED_SIM,
        expected_time_idx=0,
        expected_transition=True,
        description="Ongoing sim to paused transition",
    ),
    TransitionTestCase(
        initial_state=SimState.ONGOING_SIM,
        trigger=SimTrigger.SIM_STOP,
        expected_state=SimState.MOBILITY_AVAILABLE,
        expected_time_idx=0,
        expected_transition=True,
        description="Ongoing sim to mobility available on stop",
    ),
    TransitionTestCase(
        initial_state=SimState.PAUSED_SIM,
        trigger=SimTrigger.SIM_PLAY,
        expected_state=SimState.ONGOING_SIM,
        expected_time_idx=0,
        expected_transition=True,
        description="Paused to ongoing sim transition",
    ),
    TransitionTestCase(
        initial_state=SimState.PAUSED_SIM,
        trigger=SimTrigger.SIM_STOP,
        expected_state=SimState.MOBILITY_AVAILABLE,
        expected_time_idx=0,
        expected_transition=True,
        description="Paused to mobility available on stop",
    ),
]


@pytest.mark.parametrize(
    "test_case", TRANSITION_TEST_CASES, ids=lambda x: x.description
)
def test_state_transitions(test_case: TransitionTestCase) -> None:
    """Test state transitions."""
    simulation = SimulationState()
    # pylint: disable-next=protected-access
    simulation._state = test_case.initial_state.value
    assert simulation.consume(test_case.trigger) == test_case.expected_transition

    assert simulation.get_state() == test_case.expected_state
    assert simulation.get_time_idx() == test_case.expected_time_idx

    simulation.increment_time_idx()
    assert simulation.get_time_idx() == test_case.expected_time_idx + 1

    simulation.reset_time_idx()
    assert simulation.get_time_idx() == 0

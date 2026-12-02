# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simulation state machine."""

from enum import Enum, auto
from multiprocessing.managers import BaseManager
import multiprocessing as mp


class SimState(Enum):
    """
    States for the simulation state machine.

    Tracking current simulation state, which is changed based on triggers, i.e. SimTrigger.
    """

    INIT = 0
    MOBILITY_AVAILABLE = auto()
    ONGOING_SIM = auto()
    PAUSED_SIM = auto()


class SimTrigger(Enum):
    """
    Trigger events for the simulation state machine.

    These triggers come from messages from another application, e.g. a user interface,
    and trigger transitions in the state machine, i.e. SimState, to start, play, pause,
    stop, and calculate mobility.
    """

    SIM_PLAY = 0
    SIM_PAUSE = auto()
    SIM_STOP = auto()
    SIM_MOBILITY = auto()


class SimulationState:
    """Thread and process-safe state container for simulation state management."""

    def __init__(self) -> None:
        """Initialize simulation state container with default values."""
        self._time_idx: int = 0
        self._progress: float = 0.0
        self._state: int = SimState.INIT.value
        self._lock = mp.Lock()

    def set_progress(self, progress: float) -> None:
        """Set the simulation progress in a thread-safe manner."""
        with self._lock:
            self._progress = progress

    def get_progress(self) -> float:
        """Get the simulation progress in a thread-safe manner."""
        with self._lock:
            # Get progress with some reasonable precision
            return round(self._progress, 5)

    def increment_time_idx(self) -> None:
        """Increment the simulation time index in a thread-safe manner."""
        with self._lock:
            self._time_idx += 1

    def reset_time_idx(self) -> None:
        """Reset the simulation time index to 0 in a thread-safe manner."""
        with self._lock:
            self._time_idx = 0

    def get_time_idx(self) -> int:
        """Get the current simulation time index."""
        with self._lock:
            return self._time_idx

    def get_state(self) -> SimState:
        """Get the current simulation state."""
        with self._lock:
            return SimState(self._state)

    def consume(self, input_trigger: SimTrigger) -> bool:  # noqa: C901
        """
        Process a trigger and transition the state machine if appropriate.

        Args:
            input_trigger: The trigger event to process

        Returns:
            bool: True if the state changed as a result of the trigger, False otherwise
        """
        with self._lock:
            current_state = SimState(self._state)

            if current_state == SimState.INIT:
                if input_trigger == SimTrigger.SIM_MOBILITY:
                    self._state = SimState.MOBILITY_AVAILABLE.value
                    self._time_idx = 0
            elif current_state == SimState.MOBILITY_AVAILABLE:
                if input_trigger == SimTrigger.SIM_PLAY:
                    self._state = SimState.ONGOING_SIM.value
                elif input_trigger == SimTrigger.SIM_MOBILITY:
                    self._time_idx = 0
            elif current_state == SimState.ONGOING_SIM:
                if input_trigger == SimTrigger.SIM_PAUSE:
                    self._state = SimState.PAUSED_SIM.value
                elif input_trigger == SimTrigger.SIM_STOP:
                    self._state = SimState.MOBILITY_AVAILABLE.value
                    self._time_idx = 0
            elif current_state == SimState.PAUSED_SIM:
                if input_trigger == SimTrigger.SIM_PLAY:
                    self._state = SimState.ONGOING_SIM.value
                elif input_trigger == SimTrigger.SIM_STOP:
                    self._state = SimState.MOBILITY_AVAILABLE.value
                    self._time_idx = 0

            transitioned = current_state != SimState(self._state)
            return transitioned


class SimulationManager:
    """Manager class for handling the lifecycle of shared simulation state."""

    def __init__(self) -> None:
        """Initialize the simulation manager and create shared state."""
        BaseManager.register("StateManager", SimulationState)
        self._base_manager: BaseManager = BaseManager()
        self._base_manager.start()  # pylint: disable=consider-using-with
        self._state_manager: SimulationState = (
            # pylint: disable-next=no-member
            self._base_manager.StateManager()  # type: ignore[attr-defined]
        )

    def cleanup(self) -> None:
        """
        Clean up manager resources.

        Shuts down the BaseManager and removes references to it.
        Should be called when the manager is no longer needed.
        """
        if hasattr(self, "_base_manager"):
            self._base_manager.shutdown()
            delattr(self, "_base_manager")

    def __del__(self) -> None:
        """
        Ensure cleanup of resources.

        Note: This is a backup cleanup mechanism and shouldn't be relied upon.
        Explicit cleanup() calls are preferred.
        """
        self.cleanup()

    @property
    def state(self) -> SimulationState:
        """Get the shared simulation state instance."""
        return self._state_manager

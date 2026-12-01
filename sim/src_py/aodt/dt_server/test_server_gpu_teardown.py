# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103
"""Scenario cleanup must hand the allocator caches back to the driver.

Regression guard for
``calibration/documentation_v1/bugs/actual_Reports/
REPORT_GPU_MEMORY_NOT_RELEASED_ACROSS_DT_PHASES.md``. Two properties, and the
second is the one that is easy to break by moving a line:

1. a scenario reload releases the caches at all;
2. it releases them *after* the scenario references are dropped -- while the
   previous phase's objects are still reachable their memory is live, not
   cached, and the trim reclaims nothing.

Run:
    pytest src_py/aodt/dt_server/test_server_gpu_teardown.py -v
"""
from __future__ import annotations

# pylint: disable=protected-access
# The recorder stubs stand in for release_torch_cupy_cached_device_memory and must keep its
# signature; they do not all need its argument.
# pylint: disable=unused-argument

from typing import List

import pytest

from aodt.connector.omni_messages import StartSimResult
from aodt.connector.sim_state import SimulationState
from aodt.dt_server import server as server_module
from aodt.dt_server.server import DigitalTwinServerWorker
from aodt.mobility import MobilityState  # type: ignore[attr-defined]
from aodt.utils import Float3Vec, Int3Vec  # type: ignore[attr-defined]


@pytest.fixture(name="worker")
def _worker() -> DigitalTwinServerWorker:
    return DigitalTwinServerWorker()


def _mark_scenario_loaded(worker: DigitalTwinServerWorker) -> None:
    """Give the worker the state a loaded scenario leaves behind."""
    worker.start_sim_result = StartSimResult()
    worker.simulation_state = SimulationState()
    worker.mobility_state = MobilityState(Float3Vec([]), Int3Vec([]), Int3Vec([]))


def test_scenario_cleanup_releases_cached_memory(
    worker: DigitalTwinServerWorker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reload with a scenario loaded trims the caches exactly once."""
    calls: List[str] = []

    def _record(label: str) -> int:
        calls.append(label)
        return 0

    monkeypatch.setattr(
        server_module, "release_torch_cupy_cached_device_memory", _record
    )
    _mark_scenario_loaded(worker)

    worker._cleanup_existing_scenario()

    assert calls == ["Scenario cleanup"]


def test_scenario_cleanup_releases_after_references_are_dropped(
    worker: DigitalTwinServerWorker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Order matters: live references pin memory the trim cannot reclaim."""
    all_references_cleared: List[bool] = []

    def _observe(label: str) -> int:
        all_references_cleared.append(
            worker.play_sim_ctx is None
            and worker.simulation_state is None
            and worker.start_sim_result is None
            and worker.mobility_state is None
        )
        return 0

    monkeypatch.setattr(
        server_module, "release_torch_cupy_cached_device_memory", _observe
    )
    _mark_scenario_loaded(worker)

    worker._cleanup_existing_scenario()

    assert all_references_cleared == [True]


def test_no_release_when_no_scenario_was_loaded(
    worker: DigitalTwinServerWorker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first Start must not touch the GPU on a process that never used it."""
    calls: List[str] = []

    def _record(label: str) -> int:
        calls.append(label)
        return 0

    monkeypatch.setattr(
        server_module, "release_torch_cupy_cached_device_memory", _record
    )

    worker._cleanup_existing_scenario()

    assert not calls

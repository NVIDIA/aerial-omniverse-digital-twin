# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""The on-demand server states the ray tracing mode a run resolved to.

The two modes produce different records, and a request that says nothing
about the mode takes it from the scenario asset.  The simulation path
logs the mode it resolved at INFO from its setup function; the server
has to reach that same function on its start path, with the state it
loaded and nothing else, so a started server states its mode in its log
without anyone reading the asset back.  A server that prepared a context
of its own would keep the records and lose the line.  The start path is
driven here with the setup function stood in, so no device is needed.
"""

# pylint: disable=protected-access

import inspect
import re
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import pytest

from aodt.connector.omni_messages import StartSimResult
from aodt.connector.sim_state import SimulationState
from aodt.dt_server import server as dt_server
from aodt.dt_server.server import DigitalTwinServerWorker
from aodt.sim.sim_handler import _describe_em_mode, prepare_play_sim_context

Call = Dict[str, object]


def _loaded_worker() -> DigitalTwinServerWorker:
    """Return a worker holding the state a loaded scenario leaves behind.

    The mobility state is a stand-in with two sentinel members: the binding
    hands out a fresh wrapper on every read of the real one, so only a
    stand-in lets the check say the setup saw the very objects the server holds.
    """
    worker = DigitalTwinServerWorker()
    worker.start_sim_result = StartSimResult()
    worker.simulation_state = SimulationState()
    worker.mobility_state = SimpleNamespace(
        mobility_users=object(), mobility_scatterers=object()
    )
    return worker


def _context_with_batches(batches: int) -> SimpleNamespace:
    """Return the least a prepared context has to carry for the start path."""
    return SimpleNamespace(
        progress=SimpleNamespace(tp=SimpleNamespace(batches=batches))
    )


def _stand_in_setup(
    monkeypatch: pytest.MonkeyPatch,
    calls: List[Call],
    context: Optional[SimpleNamespace],
    ret: int,
) -> None:
    """Replace the shared setup function with one that records its call."""

    def _setup(**kwargs: object) -> Tuple[Optional[SimpleNamespace], int]:
        calls.append(dict(kwargs))
        return context, ret

    monkeypatch.setattr(dt_server, "prepare_play_sim_context", _setup)


def test_the_server_start_path_prepares_its_run_through_the_shared_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The start path calls the shared setup with the server's own state and keeps its context."""
    worker = _loaded_worker()
    calls: List[Call] = []
    context = _context_with_batches(1)
    _stand_in_setup(monkeypatch, calls, context, 0)

    assert worker._prepare_play_sim_context_for_start() is None

    kept: object = worker.play_sim_ctx
    assert kept is context
    assert len(calls) == 1, "the shared setup has to be reached exactly once"
    call = calls[0]
    assert set(call) == {"ss", "ssr", "users", "scatterers"}
    assert call["ss"] is worker.simulation_state
    assert call["ssr"] is worker.start_sim_result
    assert worker.mobility_state is not None
    assert call["users"] is worker.mobility_state.mobility_users
    assert call["scatterers"] is worker.mobility_state.mobility_scatterers


def test_a_setup_that_fails_is_reported_and_leaves_no_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A setup that returns an error code becomes a failed start reply, with the code."""
    worker = _loaded_worker()
    _stand_in_setup(monkeypatch, [], None, -7)

    reply = worker._prepare_play_sim_context_for_start()

    assert reply is not None and reply.success is False
    assert "-7" in reply.message
    assert worker.play_sim_ctx is None


def test_a_context_without_batches_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prepared context with nothing to run is refused rather than started."""
    worker = _loaded_worker()
    _stand_in_setup(monkeypatch, [], _context_with_batches(0), 0)

    reply = worker._prepare_play_sim_context_for_start()

    assert reply is not None and reply.success is False
    assert "No batches" in reply.message


def test_the_shared_setup_logs_the_resolved_mode_at_info() -> None:
    """The shared setup logs the mode from the configuration the solver was handed.

    The setup itself needs a database and a device, so its source is read:
    the INFO line is emitted from the configuration, not from the scenario key.
    """
    setup = inspect.getsource(prepare_play_sim_context)
    assert re.search(
        r"logging\.info\(\s*_describe_em_mode\(\s*bool\(rt_config\.fast_mode\)", setup
    ), "the shared setup function no longer logs the resolved mode at INFO"
    assert _describe_em_mode(True, 1) != _describe_em_mode(False, 1)


def test_the_server_raypath_rows_follow_the_resolved_mode() -> None:
    """The rows the server writes per path are chosen from the resolved mode.

    Fast mode writes one centre row per path and link; the choice has to
    be read from the configuration copy the solver ran with, so a mode
    resolved from the asset and a mode requested explicitly land on the
    same row rule.

    Plumbing check: the worker's SOURCE is read, not its behaviour (the
    row writer needs a database and a finished solve), so it pins the
    call site as written.
    """
    source = inspect.getsource(dt_server.DigitalTwinServerWorker)
    assert re.search(
        r"raypath_rows_for\(\s*bool\(rt_config_copy\.fast_mode\)", source
    ), "the server does not choose its path rows from the resolved mode"

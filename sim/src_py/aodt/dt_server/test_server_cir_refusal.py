# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""A CIR reservation the library refuses is refused loudly and grants nothing.

The on-demand server hands every CIR result reservation to the EM library,
whose admission weighs it against the device it shares and answers with a
code instead of memory when it does not fit.  The server's side of that
contract is checked here without a device: the reply says the call failed
and names the cause and the levers, the refusal registers no allocation a
client could later free, nothing is deallocated (nothing was granted), and
two requests refused side by side leave the registry as empty as one.  The
host-resident lever is named only when the library in use can take it.
"""

# pylint: disable=protected-access

import logging
import threading
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import pytest

from aodt.connector.omni_messages import StartSimResult
from aodt.dt_server import server as dt_server
from aodt.dt_server.server import DigitalTwinServerWorker
from aodt.dt_server.service_pb2 import (
    REMOTE,
    CIRResultsAllocReply,
    CIRResultsAllocRequest,
)
from aodt.emsolver import RTConfig, RXInfo, TXInfo  # type: ignore[attr-defined]


class _Solver:
    """Stand-in for the EM library's reservation entry points.

    The side-by-side check calls it from two handler threads at once, and
    an increment is a read and a write that another thread can come
    between, so both counters count under a lock of their own.
    """

    def __init__(self, ret: int, error: Optional[Exception] = None) -> None:
        self.ret = ret
        self.error = error
        self.allocations = 0
        self.deallocations = 0
        self.keywords: list[dict[str, object]] = []
        self.gate: Optional[threading.Barrier] = None
        self._count_lock = threading.Lock()

    def allocate_device_mem_for_results(self, *_args: object, **kwargs: object) -> int:
        """Refuse like an admission that found no room, or fail like a broken library."""
        with self._count_lock:
            self.allocations += 1
            self.keywords.append(dict(kwargs))
        if self.gate is not None:
            self.gate.wait(timeout=10.0)
        if self.error is not None:
            raise self.error
        return self.ret

    def deallocate_device_mem_for_results(self, *_args: object) -> None:
        """Count what the server frees; a refusal must free nothing."""
        with self._count_lock:
            self.deallocations += 1


def _worker_with(solver: _Solver) -> DigitalTwinServerWorker:
    """Return a worker with a loaded scenario of one RU and one UE on the given library."""
    worker = DigitalTwinServerWorker()
    ssr = StartSimResult()
    ssr.rt_config = RTConfig()
    ssr.ru_infos = [TXInfo()]
    ssr.ue_infos = [RXInfo()]
    ssr.opt_in_db_tables = ["cirs"]
    worker.start_sim_result = ssr
    worker.play_sim_ctx = SimpleNamespace(  # type: ignore[assignment]
        progress=SimpleNamespace(tp=SimpleNamespace(samples_per_slot=1)),
        runtime=SimpleNamespace(solver=solver),
    )
    worker.transport_mode = REMOTE
    return worker


def _request(allow_host_resident_results: bool = False) -> CIRResultsAllocRequest:
    """Return a one time step, one RU, one UE reservation request."""
    request = CIRResultsAllocRequest()
    request.ru_indices_per_ts.add().values.append(0)
    request.ue_indices_per_ts.add().lists.add().values.append(0)
    request.is_full_antenna_pair = True
    request.allow_host_resident_results = allow_host_resident_results
    return request


def _allocate(
    worker: DigitalTwinServerWorker, allow_host_resident_results: bool = False
) -> CIRResultsAllocReply:
    return worker.AllocateCIRResultsMemory(
        _request(allow_host_resident_results), mock.MagicMock()
    )


@pytest.fixture(name="library_host_backs")
def _library_host_backs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Say the EM library under test has the result admission."""
    monkeypatch.setattr(dt_server, "_em_library_host_backs_results", lambda: True)


@pytest.mark.usefixtures("library_host_backs")
def test_a_refused_reservation_is_reported_and_grants_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The reply fails, names the cause and the levers, and nothing is registered or freed."""
    solver = _Solver(ret=-2)
    worker = _worker_with(solver)

    with caplog.at_level(logging.ERROR):
        reply = _allocate(worker)

    assert reply.success is False
    assert "failed with code -2" in reply.message
    assert "refused before any memory is granted" in reply.message
    assert "Levers" in reply.message and "path cap" in reply.message
    assert not worker._cir_allocations, "a refusal must register no allocation"
    assert (solver.allocations, solver.deallocations) == (1, 0)
    assert any(
        record.levelno == logging.ERROR and "refused" in record.getMessage()
        for record in caplog.records
    ), "the refusal has to reach the log at ERROR"


@pytest.mark.parametrize("capable", [True, False])
def test_the_host_resident_lever_is_named_only_when_the_library_can_take_it(
    capable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A library without the admission is not offered a lever it does not have."""
    monkeypatch.setattr(dt_server, "_em_library_host_backs_results", lambda: capable)
    worker = _worker_with(_Solver(ret=-2))

    reply = _allocate(worker)

    assert reply.success is False
    assert ("allow_host_resident_results true" in reply.message) is capable


@pytest.mark.parametrize(
    "asked,capable,granted",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_host_residency_is_asked_for_by_its_own_argument(
    asked: bool, capable: bool, granted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library is told about host residency by name, never through the allocator.

    allow_host_resident_results is passed true exactly when the server
    grants the option, together with the stream-ordered allocator that
    placement needs; every other request asks for cudaMalloc and device
    memory only.
    """
    monkeypatch.setattr(dt_server, "_em_library_host_backs_results", lambda: capable)
    solver = _Solver(ret=-2)
    worker = _worker_with(solver)

    _allocate(worker, allow_host_resident_results=asked)

    assert solver.keywords == [
        {"use_async_alloc": granted, "allow_host_resident_results": granted}
    ]


@pytest.mark.usefixtures("library_host_backs")
def test_a_library_error_is_carried_back_and_grants_nothing() -> None:
    """A library that raises is reported with its own words; nothing is registered or freed."""
    solver = _Solver(ret=0, error=RuntimeError("no room on the device"))
    worker = _worker_with(solver)

    reply = _allocate(worker)

    assert reply.success is False
    assert "no room on the device" in reply.message
    assert not worker._cir_allocations
    assert (solver.allocations, solver.deallocations) == (1, 0)


@pytest.mark.usefixtures("library_host_backs")
def test_two_refused_reservations_side_by_side_leave_the_registry_empty() -> None:
    """Two requests refused while both are inside the handler register nothing."""
    solver = _Solver(ret=-2)
    solver.gate = threading.Barrier(2)
    worker = _worker_with(solver)
    replies: list[CIRResultsAllocReply] = []
    lock = threading.Lock()

    def _call() -> None:
        reply = _allocate(worker)
        with lock:
            replies.append(reply)

    threads = [threading.Thread(target=_call) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)

    assert len(replies) == 2 and all(reply.success is False for reply in replies)
    assert not worker._cir_allocations
    assert (solver.allocations, solver.deallocations) == (2, 0)

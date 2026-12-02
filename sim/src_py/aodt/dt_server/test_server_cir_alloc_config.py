# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The on-demand CIR allocation reads the request, not the run.

The simulation path builds its RTConfig with the CIR angle buffers off (it
never reads them); the on-demand allocation is their one consumer and must
keep deciding per request, without touching the run's configuration. The
same handler picks the allocator, which decides whether a reservation the
device cannot admit is refused or placed host-resident, and asks the EM
library through its C-linkage capability function whether it can place one
there at all.
"""

# pylint: disable=protected-access

import ctypes
import logging
from types import SimpleNamespace
from typing import Callable, Iterator

import pytest

from aodt.dt_server import server as dt_server
from aodt.dt_server.server import (
    _host_resident_grant_for,
    _library_places_results_host_resident,
    _rt_config_for_cir_allocation,
)
from aodt.dt_server.service_pb2 import LOCAL_IPC, REMOTE, CIRResultsAllocRequest
from aodt.emsolver import RTConfig  # type: ignore[attr-defined]


@pytest.fixture(name="library_host_backs")
def _library_host_backs(monkeypatch: pytest.MonkeyPatch) -> Callable[[bool], None]:
    """Say whether the EM library under test has the result admission."""

    def _set(capable: bool) -> None:
        monkeypatch.setattr(
            dt_server, "_em_library_host_backs_results", lambda: capable
        )

    return _set


@pytest.mark.parametrize(
    "transport_mode,ucx_active,backend",
    [
        (LOCAL_IPC, False, "local memory handles"),
        (REMOTE, False, "remote gRPC"),
        (REMOTE, True, "remote UCX"),
    ],
)
def test_a_request_that_says_nothing_allocates_as_it_did_before(
    transport_mode: int,
    ucx_active: bool,
    backend: str,
    library_host_backs: Callable[[bool], None],
) -> None:
    """Every backend keeps cudaMalloc, silently, when the option is unset."""
    library_host_backs(True)

    request = CIRResultsAllocRequest()

    assert _host_resident_grant_for(
        request.allow_host_resident_results, transport_mode, ucx_active
    ) == (False, ""), backend


def test_only_the_grpc_remote_backend_honours_the_option(
    library_host_backs: Callable[[bool], None],
) -> None:
    """The stream-ordered allocator is asked for on that backend alone."""
    library_host_backs(True)

    assert _host_resident_grant_for(True, REMOTE, False) == (True, "")


@pytest.mark.parametrize(
    "transport_mode,ucx_active,expected_reason",
    [
        (LOCAL_IPC, False, "memory-handle transport"),
        (LOCAL_IPC, True, "memory-handle transport"),
        (REMOTE, True, "UCX sender"),
    ],
)
def test_the_other_backends_ignore_the_option_and_say_why(
    transport_mode: int,
    ucx_active: bool,
    expected_reason: str,
    library_host_backs: Callable[[bool], None],
) -> None:
    """Host-resident memory is neither exportable nor sendable there.

    The local transport shares result buffers through CUDA memory handles,
    which managed memory cannot export; the UCX sender declares what it
    sends as plain device memory. Both keep cudaMalloc and the caller is
    told which one refused the option.
    """
    library_host_backs(True)

    use_async_alloc, reason = _host_resident_grant_for(True, transport_mode, ucx_active)

    assert use_async_alloc is False
    assert "option ignored" in reason
    assert expected_reason in reason


def test_a_library_without_the_result_admission_cannot_honour_the_option(
    library_host_backs: Callable[[bool], None],
) -> None:
    """An older EM library places every grant in device memory.

    It takes the same allocator flag, so granting the option against it
    would change the allocator and nothing else. The option is refused
    instead, and the caller is told the library is the reason.
    """
    library_host_backs(False)

    use_async_alloc, reason = _host_resident_grant_for(True, REMOTE, False)

    assert use_async_alloc is False
    assert "no result-buffer admission" in reason


_PROBE_NAME = "aerial_emsolver_supports_host_resident_results"
# The C++ symbol the server used to look up before the capability function.
_OLD_MANGLED_NAME = "_Z28resultAdmissionHeadroomBytesmm"


class _Probe:  # pylint: disable=too-few-public-methods
    """Stand-in for the library's capability function as ctypes returns it."""

    def __init__(self, answer: int) -> None:
        self.answer = answer
        self.calls = 0
        self.restype: object = None
        self.argtypes: object = None

    def __call__(self) -> int:
        self.calls += 1
        return self.answer


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_a_library_that_answers_yes_grants_the_capability(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The function is called once, as a plain C function returning an int."""
    probe = _Probe(1)
    library = SimpleNamespace(**{_PROBE_NAME: probe})

    with caplog.at_level(logging.WARNING):
        assert _library_places_results_host_resident(library, "libfake.so") is True

    assert probe.calls == 1
    assert probe.restype is ctypes.c_int
    assert isinstance(probe.argtypes, list) and not probe.argtypes
    assert not _warnings(caplog)


@pytest.mark.parametrize(
    "exports",
    [{}, {_OLD_MANGLED_NAME: lambda *_args: 0}],
    ids=["nothing", "only the old C++ symbol"],
)
def test_a_library_without_the_function_refuses_with_one_warning(
    exports: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    """No capability function, no capability: the old C++ symbol does not count."""
    library = SimpleNamespace(**exports)

    with caplog.at_level(logging.WARNING):
        assert _library_places_results_host_resident(library, "libfake.so") is False

    messages = _warnings(caplog)
    assert len(messages) == 1
    assert _PROBE_NAME in messages[0] and "libfake.so" in messages[0]


@pytest.mark.parametrize("answer", [0, 2, -1])
def test_a_library_that_does_not_answer_one_refuses(
    answer: int, caplog: pytest.LogCaptureFixture
) -> None:
    """Only an answer of 1 grants the option."""
    library = SimpleNamespace(**{_PROBE_NAME: _Probe(answer)})

    with caplog.at_level(logging.WARNING):
        assert _library_places_results_host_resident(library, "libfake.so") is False

    messages = _warnings(caplog)
    assert len(messages) == 1 and _PROBE_NAME in messages[0]


@pytest.fixture(name="fresh_probe")
def _fresh_probe() -> Iterator[None]:
    """Forget the cached answer before and after the test."""
    dt_server._em_library_host_backs_results.cache_clear()
    yield
    dt_server._em_library_host_backs_results.cache_clear()


@pytest.mark.usefixtures("fresh_probe")
@pytest.mark.parametrize(
    "exports,expected",
    [
        ({_PROBE_NAME: _Probe(1)}, (True, "")),
        ({_OLD_MANGLED_NAME: lambda *_args: 0}, (False, "no result-buffer admission")),
    ],
    ids=["capability function", "only the old C++ symbol"],
)
def test_the_server_asks_the_opened_library(
    exports: dict[str, object],
    expected: tuple[bool, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grant follows what the opened library says, through its C function."""
    opened: list[str] = []

    def _open(name: str) -> SimpleNamespace:
        opened.append(name)
        return SimpleNamespace(**exports)

    monkeypatch.setattr(dt_server, "_em_library_candidates", lambda: ["libfake.so"])
    monkeypatch.setattr(ctypes, "CDLL", _open)

    granted, reason = _host_resident_grant_for(True, REMOTE, False)

    assert opened == ["libfake.so"]
    assert granted is expected[0]
    assert expected[1] in reason


@pytest.mark.usefixtures("fresh_probe")
def test_a_library_that_cannot_be_opened_refuses_with_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No library to ask, no capability."""

    def _open(name: str) -> SimpleNamespace:
        raise OSError(f"{name}: cannot open shared object file")

    monkeypatch.setattr(
        dt_server, "_em_library_candidates", lambda: ["liba.so", "libb.so"]
    )
    monkeypatch.setattr(ctypes, "CDLL", _open)

    with caplog.at_level(logging.WARNING):
        assert dt_server._em_library_host_backs_results() is False

    messages = _warnings(caplog)
    assert len(messages) == 1 and _PROBE_NAME in messages[0]


@pytest.mark.parametrize("requested", [True, False])
def test_cir_allocation_config_takes_the_angle_flag_from_the_request(
    requested: bool,
) -> None:
    """The copy carries the request's flag; the run's RTConfig stays off."""
    base = RTConfig()
    base.write_cir_angles = False
    base.fast_mode = True

    copy = _rt_config_for_cir_allocation(
        base,
        write_cir_angles=requested,
        is_full_antenna_pair=True,
        copy_ray_paths_to_host=False,
    )

    assert copy.write_cir_angles is requested
    assert base.write_cir_angles is False
    assert copy.fast_mode is True  # the rest of the run's configuration is kept
    assert copy.write_cir_results is True
    assert copy.write_cfr_results is False
    assert copy.use_only_first_antenna_pair is False
    assert copy.copy_ray_paths_to_host is False

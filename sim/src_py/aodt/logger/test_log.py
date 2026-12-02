# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test logger functionality."""

import logging
import logging.handlers
import threading
from typing import Generator
import pytest
from aodt.logger.log import (
    SOLVER_LOGGER_NAME,
    SolverLogRelay,
    start_solver_log_relay,
    stop_solver_log_relay,
    setup_colored_logger,
    setup_colored_log_level,
    setup_worker_process_logging,
    setup_log_callback,
    teardown_log_callbacks,
    teardown_colored_logger,
    WorkerLogHandler,
    VERBOSE,
)
from aodt.logger import register_py_logger, deregister_py_logger  # type: ignore[attr-defined]


@pytest.fixture(autouse=True)
def restore_logger() -> Generator[None, None, None]:
    """Save and restore logger state for all tests."""
    logger = logging.getLogger()
    # Save original state
    original_level = logger.level
    original_handlers = logger.handlers.copy()

    yield

    # Restore original state in case other
    # subsequent tests rely on the logger
    teardown_colored_logger(logger)
    logger.setLevel(original_level)
    logger.handlers = original_handlers


def test_setup_colored_logger() -> None:
    """Test colored logger setup."""
    logger = logging.getLogger("test_logger")

    assert len(logger.handlers) == 0
    setup_colored_logger(logger, VERBOSE)

    assert len(logger.handlers) == 2
    assert logger.level == VERBOSE

    assert logger.handlers[0].level == VERBOSE  # stdout handler
    assert logger.handlers[1].level == logging.ERROR  # stderr handler


def test_setup_worker_process_logging_installs_handlers_when_none() -> None:
    """A fresh worker (forkserver/spawn) gets the console handlers and the level."""
    root = logging.getLogger()
    root.handlers = []

    setup_worker_process_logging(logging.INFO)

    assert root.level == logging.INFO
    assert len(root.handlers) == 2
    assert root.handlers[0].level == logging.INFO  # stdout handler
    assert root.handlers[1].level == logging.ERROR  # stderr handler


def test_setup_worker_process_logging_keeps_inherited_handlers() -> None:
    """A forked worker that inherited handlers only gets its level synced."""
    root = logging.getLogger()
    inherited = logging.NullHandler()
    root.handlers = [inherited]

    setup_worker_process_logging(logging.DEBUG)

    assert root.level == logging.DEBUG
    assert root.handlers == [inherited]


def test_setup_colored_log_level() -> None:
    """Test log level setup with string inputs."""
    assert setup_colored_log_level("debug") == 0
    assert setup_colored_log_level("info") == 0
    assert setup_colored_log_level("warning") == 0
    assert setup_colored_log_level("error") == 0
    assert setup_colored_log_level("verbose") == 0

    assert setup_colored_log_level("invalid_level") == 1


def test_register_py_logger() -> None:
    """Test C++ logger registration."""
    register_py_logger(logging.INFO)
    register_py_logger(logging.DEBUG)
    register_py_logger(VERBOSE)

    deregister_py_logger()


def test_verbose_level() -> None:
    """Test custom VERBOSE level."""
    logger = logging.getLogger("test_verbose")
    setup_colored_logger(logger, VERBOSE)

    assert VERBOSE < logging.DEBUG
    assert logger.level == VERBOSE


def test_worker_log_callback() -> None:
    """Test worker log callback setup, functionality and teardown."""
    logger = logging.getLogger("test_worker")
    captured_logs = []

    def mock_callback(level: str, message: str) -> int:
        captured_logs.append((level, message))
        return 0

    setup_log_callback(logger, mock_callback)

    assert len([h for h in logger.handlers if isinstance(h, logging.Handler)]) == 1

    logger.info("info message")
    assert len(captured_logs) == 0

    logger.warning("warning message")
    assert len(captured_logs) == 1
    assert captured_logs[0][0] == "warning"
    assert "warning message" in captured_logs[0][1]

    logger.error("error message")
    assert len(captured_logs) == 2
    assert captured_logs[1][0] == "error"
    assert "error message" in captured_logs[1][1]

    teardown_log_callbacks(logger)
    assert len([h for h in logger.handlers if isinstance(h, WorkerLogHandler)]) == 0

    # verify logging no longer captures after teardown
    logger.warning("post-teardown warning")
    logger.error("post-teardown error")
    assert len(captured_logs) == 2  # count should not increase


def test_teardown_colored_logger() -> None:
    """Test logger teardown functionality."""
    logger = logging.getLogger("test_teardown")

    setup_colored_logger(logger, logging.DEBUG)
    initial_handler_count = len(logger.handlers)
    assert initial_handler_count > 0

    def mock_callback(_level: str, _message: str) -> int:
        return 0

    setup_log_callback(logger, mock_callback)
    assert len(logger.handlers) == initial_handler_count + 1

    teardown_colored_logger(logger)
    assert len(logger.handlers) == 0


def test_log_levels_mapping() -> None:
    """Test log level string to int mapping."""
    logger = logging.getLogger("test_levels")

    levels = {
        "verbose": VERBOSE,
        "debug": logging.DEBUG,
        "info": logging.INFO,
        "warning": logging.WARN,
        "error": logging.ERROR,
        "fatal": logging.FATAL,
    }

    for level_str, level_int in levels.items():
        setup_colored_log_level(level_str)
        assert logger.getEffectiveLevel() == level_int


class _CaptureHandler(logging.Handler):
    """Keeps every record it gets and the name of the thread it got it on."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self.threads: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.threads.append(threading.current_thread().name)


def test_solver_log_relay_hands_records_to_the_root_handlers_in_order() -> None:
    """Records logged on the solver logger reach the root handlers unchanged, in order.

    The formatting and writing happen on the relay thread, not on the
    logging thread; after stop() the logger propagates directly again.
    """
    root = logging.getLogger()
    capture = _CaptureHandler()
    root.addHandler(capture)
    old_level = root.level
    root.setLevel(logging.DEBUG)
    relay = SolverLogRelay()
    try:
        solver = logging.getLogger(SOLVER_LOGGER_NAME)
        for i in range(300):
            solver.log(logging.INFO, f"receipt {i}")  # preformatted, as the solver does
        solver.log(logging.WARNING, "a warning")
        solver.log(logging.DEBUG, "a debug line")
        relay.stop()
        messages = [r.getMessage() for r in capture.records]
        assert messages == [f"receipt {i}" for i in range(300)] + [
            "a warning",
            "a debug line",
        ]
        assert [r.levelno for r in capture.records[-2:]] == [
            logging.WARNING,
            logging.DEBUG,
        ]
        assert all(r.name == SOLVER_LOGGER_NAME for r in capture.records)
        assert set(capture.threads) == {"emsolver-log-relay"}
        solver.info("direct")
        assert capture.records[-1].getMessage() == "direct"
        assert capture.threads[-1] == threading.current_thread().name
    finally:
        relay.stop()
        root.removeHandler(capture)
        root.setLevel(old_level)


def test_solver_log_relay_starts_once_and_stops_cleanly() -> None:
    """start_solver_log_relay is idempotent; stop_solver_log_relay detaches the logger."""
    solver = logging.getLogger(SOLVER_LOGGER_NAME)
    first = start_solver_log_relay()
    assert start_solver_log_relay() is first
    assert not solver.propagate
    stop_solver_log_relay()
    assert solver.propagate
    assert not any(
        isinstance(h, logging.handlers.QueueHandler) for h in solver.handlers
    )
    stop_solver_log_relay()  # a second stop is harmless


class _RaisingHandler(logging.Handler):
    """A root handler that raises on one message and records the rest."""

    def __init__(self, bad: str) -> None:
        """Record every message that is not the one to raise on."""
        super().__init__()
        self.bad = bad
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Raise on the chosen message, keep the others."""
        message = record.getMessage()
        if message == self.bad:
            raise RuntimeError("handler is broken")
        self.messages.append(message)


def test_solver_log_relay_keeps_going_when_a_root_handler_raises(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One record a root handler cannot take does not cost the later ones."""
    root = logging.getLogger()
    handler = _RaisingHandler("bad")
    root.addHandler(handler)
    old_level = root.level
    root.setLevel(logging.DEBUG)
    relay = SolverLogRelay()
    try:
        solver = logging.getLogger(SOLVER_LOGGER_NAME)
        solver.info("first")
        solver.info("bad")
        solver.info("second")
        relay.stop()
        assert handler.messages == ["first", "second"]
        assert "Logging error in the solver log relay" in capsys.readouterr().err
    finally:
        relay.stop()
        root.removeHandler(handler)
        root.setLevel(old_level)


def test_solver_log_relay_writes_what_is_queued_when_its_thread_is_gone() -> None:
    """A relay whose thread has ended still flushes its queue on stop()."""
    root = logging.getLogger()
    capture = _CaptureHandler()
    root.addHandler(capture)
    old_level = root.level
    root.setLevel(logging.DEBUG)
    relay = SolverLogRelay()
    try:
        # pylint: disable-next=protected-access
        relay._queue.put(relay._STOP)
        # pylint: disable-next=protected-access
        relay._thread.join(timeout=5.0)
        # pylint: disable-next=protected-access
        assert not relay._thread.is_alive()
        solver = logging.getLogger(SOLVER_LOGGER_NAME)
        solver.info("queued with no thread to take it")
        assert not capture.records
        relay.stop()
        assert [r.getMessage() for r in capture.records] == [
            "queued with no thread to take it"
        ]
    finally:
        relay.stop()
        root.removeHandler(capture)
        root.setLevel(old_level)

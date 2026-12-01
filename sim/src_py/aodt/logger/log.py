# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Logging helper functions."""

import atexit
import logging
import logging.handlers
import multiprocessing as mp
import os
import queue
import sys
import threading
import traceback
from typing import Callable, Optional

from aodt.logger import register_py_logger, deregister_py_logger  # type: ignore[attr-defined]
from ..utils.log_interceptor import install_spawned_process_interceptor, set_error_queue

VERBOSE = 5  # Custom VERBOSE level below DEBUG
logging.addLevelName(VERBOSE, "VERBOSE")

# The logger the solver library's log callback writes to (see register_py_logger)
SOLVER_LOGGER_NAME = "emsolver"


class _RecordQueueHandler(logging.handlers.QueueHandler):
    """A QueueHandler that queues the record untouched: nothing is formatted here."""

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        """Return the record as it is; the relay thread formats it through the root handlers."""
        return record


class SolverLogRelay:  # pylint: disable=too-few-public-methods
    """Take the solver library's log records off the thread that runs the solver.

    The solver logs through ``logging.getLogger("emsolver")`` from inside
    ``run_em_solver``, on the calling thread - at 1 RU x 1 110 UE about
    1 100 lines per symbol, one per receiver.  With the usual handlers each
    line is formatted and written to stdout right there, inside the solver
    call.  The relay gives that logger a queue handler that stores the
    record as it is and a daemon thread that hands every record to the root
    logger's handlers: the lines keep their level, look as before and reach
    every handler on the root, also ones attached later, in order.  ``stop``
    drains the queue and hands the logger back to direct handling; it also
    runs at interpreter exit.  A forked child gets the logger back in its
    direct form at once, since the relay thread does not fork with it.

    A record is written a moment after the solver logs it.  If the process
    dies without unwinding - the library aborts, or the process is killed -
    the records still in the queue are lost, where direct handling would
    have written them.  A handler that raises is reported on stderr, as
    ``logging.Handler.handleError`` does, and the relay carries on.
    """

    _STOP = object()

    def __init__(self) -> None:
        """Attach the queue handler to the solver logger and start draining it."""
        self._queue: "queue.SimpleQueue[object]" = queue.SimpleQueue()
        self._handler = _RecordQueueHandler(self._queue)
        self._logger = logging.getLogger(SOLVER_LOGGER_NAME)
        self._logger.addHandler(self._handler)
        self._logger.propagate = False
        self._thread = threading.Thread(
            target=self._drain, name="emsolver-log-relay", daemon=True
        )
        self._thread.start()
        os.register_at_fork(after_in_child=self._detach)
        atexit.register(self.stop)

    def _drain(self) -> None:
        while True:
            record = self._queue.get()
            if record is self._STOP:
                return
            self._handle(record)

    @staticmethod
    def _handle(record: object) -> None:
        """Hand one record to the root logger, surviving a handler that raises."""
        if not isinstance(record, logging.LogRecord):
            return
        try:
            logging.getLogger().handle(record)
        except Exception:  # pylint: disable=broad-except
            # What a handler does with its own errors is its business; the
            # relay has to keep running, so this is reported the way
            # logging.Handler.handleError reports one and then dropped.
            if logging.raiseExceptions and sys.stderr is not None:
                sys.stderr.write("--- Logging error in the solver log relay ---\n")
                traceback.print_exc(file=sys.stderr)

    def _detach(self) -> None:
        """Hand the solver logger back to direct handling."""
        self._logger.removeHandler(self._handler)
        self._logger.propagate = True

    def stop(self) -> None:
        """Flush the queued records, stop the relay thread and detach."""
        if self._thread.is_alive():
            self._queue.put(self._STOP)
            self._thread.join()
        self._detach()
        # The thread is gone, by stop or by an error no handler survived:
        # write what is left here so no record is dropped silently.
        while True:
            try:
                record = self._queue.get_nowait()
            except queue.Empty:
                return
            if record is not self._STOP:
                self._handle(record)


_solver_log_relay: Optional[SolverLogRelay] = None


def start_solver_log_relay() -> SolverLogRelay:
    """Start the relay of the solver's log records, once per process."""
    global _solver_log_relay  # pylint: disable=global-statement
    if _solver_log_relay is None:
        _solver_log_relay = SolverLogRelay()
    return _solver_log_relay


def stop_solver_log_relay() -> None:
    """Flush and stop the relay, if one runs."""
    global _solver_log_relay  # pylint: disable=global-statement
    if _solver_log_relay is not None:
        _solver_log_relay.stop()
        _solver_log_relay = None


class Colors:  # pylint: disable=too-few-public-methods
    """ANSI escape sequences for console colors."""

    RESET = "\033[0m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    GRAY = "\033[37m"


class ColoredFormatter(logging.Formatter):
    """
    A custom formatter for logging that adds colors to the output.

    Attributes:
        COLORS (dict[int, str]): Mapping of logging levels to ANSI color codes
    """

    COLORS: dict[int, str] = {
        VERBOSE: Colors.GRAY,
        logging.DEBUG: Colors.BLUE,
        logging.INFO: Colors.GREEN,
        logging.WARNING: Colors.YELLOW,
        logging.ERROR: Colors.RED,
        logging.FATAL: Colors.MAGENTA,
    }

    def format(self, record: logging.LogRecord) -> str:
        """
        Format the log record with colored output.

        Args:
            record: The log record to format

        Returns:
            The formatted log message with colored level name
        """
        # make a copy to prevent modifying the original record
        if not hasattr(record, "_formatted_levelname"):
            color = self.COLORS.get(record.levelno, Colors.RESET)
            # pylint: disable-next=protected-access
            record._formatted_levelname = record.levelname
            record.levelname = f"{color}{record.levelname}{Colors.RESET}"

        formatted_message = super().format(record)

        if hasattr(record, "_formatted_levelname"):
            # pylint: disable-next=protected-access
            record.levelname = record._formatted_levelname
            # pylint: disable-next=protected-access
            delattr(record, "_formatted_levelname")

        return formatted_message


def _add_console_handlers(logger: logging.Logger, level: int) -> None:
    """Attach the colored stdout (up to WARNING) and stderr (ERROR+) handlers."""
    formatter = ColoredFormatter(
        "[%(asctime)s.%(msecs)03d][%(levelname)s]: %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(level)
    stdout_handler.setFormatter(formatter)
    stdout_handler.addFilter(lambda record: record.levelno <= logging.WARNING)

    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setLevel(logging.ERROR)
    stderr_handler.setFormatter(formatter)

    logger.addHandler(stdout_handler)
    logger.addHandler(stderr_handler)


def setup_worker_process_logging(level: int) -> None:
    """Configure logging inside a process-pool worker.

    A worker started with the "forkserver" or "spawn" start method begins with
    Python's default logging: no handlers and level WARNING, so its INFO lines
    would be dropped. This installs the same console handlers and format the
    parent uses and sets the parent's level. A worker that already has root
    handlers (the "fork" start method inherits them) only gets its level set.

    Args:
        level: Logging level of the parent process' root logger
    """
    root = logging.getLogger()
    root.setLevel(level)
    if root.handlers:
        return
    _add_console_handlers(root, level)


def setup_colored_logger(
    logger: logging.Logger,
    level: int,
    error_queue: Optional[mp.Queue] = None,  # type: ignore[type-arg]
) -> None:
    """Set up colored and timestamped logger.

    Args:
        logger: Logger instance to configure
        level: Logging level
        error_queue: Error queue to use for spawned processes
    """
    logger.setLevel(level)

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    _add_console_handlers(logger, level)

    # Suppress asyncio debug logs that include `Using selector: EpollSelector` messages
    asyncio_logger = logging.getLogger("asyncio")
    asyncio_logger.setLevel(logging.WARNING)

    register_py_logger(level)
    start_solver_log_relay()

    if error_queue is not None:
        install_spawned_process_interceptor()
        set_error_queue(error_queue)


def teardown_colored_logger(logger: logging.Logger) -> None:
    """Teardown logging configuration, flushing the solver's queued log records first."""
    stop_solver_log_relay()
    deregister_py_logger()
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    logging.shutdown()


def setup_colored_log_level(level: str) -> int:
    """
    Convert string log level to LogLevel enum.

    Args:
        level: String representation of log level

    Returns:
        0 if success, < 0 otherwise
    """
    lut: dict[str, int] = {
        "fatal": logging.FATAL,
        "error": logging.ERROR,
        "warning": logging.WARN,
        "info": logging.INFO,
        "debug": logging.DEBUG,
        "verbose": VERBOSE,
    }
    logging_level = lut.get(level.lower())
    if logging_level is None:
        logging.error(f"Unrecognized log level: {level}")
        return 1

    logging.debug(f"Setting log level to {level}")
    setup_colored_logger(logging.getLogger(), logging_level)
    return 0


def update_log_level(logger: logging.Logger, level: int) -> None:
    """
    Update the log level for an existing logger and synchronize omni client log level.

    Args:
        logger: Logger instance to update
        level: New logging level
    """
    logger.setLevel(level)
    # Re-register the Python logger with the new level
    register_py_logger(level)


class WorkerLogHandler(logging.Handler):
    """Custom logging handler that forwards messages to a callback."""

    def __init__(self, callback: Callable[[str, str], int]) -> None:
        """Initialize the handler with the callback.

        Args:
            callback: Function to call when emitting a log record
        """
        super().__init__()
        self.callback = callback

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record by calling the callback.

        Args:
            record: The log record to emit
        """
        level = record.levelname.lower()
        self.callback(level, self.format(record))


def setup_log_callback(
    logger: logging.Logger, callback: Callable[[str, str], int]
) -> None:
    """Set up callback to send logs to."""
    handler = WorkerLogHandler(callback)
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


def teardown_log_callbacks(logger: logging.Logger) -> None:
    """Remove any WorkerLogHandler instances from the logger.

    Args:
        logger: Logger instance to clean up
    """
    for handler in list(logger.handlers):
        if isinstance(handler, WorkerLogHandler):
            logger.removeHandler(handler)

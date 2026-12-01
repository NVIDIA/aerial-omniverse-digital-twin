# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Log interceptor for capturing all log messages and sending errors to the UI.

This module provides a comprehensive logging interceptor that can capture
log messages from both Python and C++ components and send error messages
to the UI via the state machine.
"""

import asyncio
import logging
import multiprocessing as mp
import sys
import threading
import time
import traceback
from typing import Optional, Callable
from dataclasses import dataclass

from ..connector import omni_messages as om


@dataclass
class LogRecord:
    """Structured log record for error tracking."""

    level: str
    message: str
    module: str
    function: str
    line: int
    exception_info: Optional[str] = None


# Global queue for passing error messages from spawned processes to main process
_error_queue: Optional[mp.Queue] = None  # type: ignore[type-arg]


def set_error_queue(queue: mp.Queue) -> None:  # type: ignore[type-arg]
    """Set the global error queue for spawned processes."""
    global _error_queue  # pylint: disable=global-statement
    _error_queue = queue


def get_error_queue() -> Optional[mp.Queue]:  # type: ignore[type-arg]
    """Get the global error queue."""
    return _error_queue


def process_error_queue(send_message_func: Callable[[om.MessageBase], None]) -> None:
    """Process error messages from the queue and send them to the UI."""
    if _error_queue is None:
        return

    try:
        while True:
            error_msg = _error_queue.get()
            asyncio.run(send_message_func(error_msg))  # type: ignore[func-returns-value, arg-type]
    except RuntimeError as e:
        sys.stderr.write(f"Error processing error queue: {e}\n")


def start_error_queue_processor(
    send_message_func: Callable[[om.MessageBase], None], interval: float = 0.1
) -> None:
    """Start a background thread to process error messages from the queue."""

    def queue_processor() -> None:
        while True:
            try:
                process_error_queue(send_message_func)
                time.sleep(interval)
            except RuntimeError as e:
                sys.stderr.write(f"Error in queue processor: {e}\n")
                time.sleep(interval)

    thread = threading.Thread(target=queue_processor, daemon=True)
    thread.start()


class SpawnedProcessLogInterceptor(logging.Handler):
    """Log interceptor for spawned processes that can't use async functions."""

    def __init__(self) -> None:
        """Initialize the spawned process log interceptor."""
        super().__init__()
        self._enabled = True
        self._min_level = logging.ERROR

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record - this is called for every log message."""
        if not self._enabled or record.levelno < self._min_level:
            return

        # Create structured log record
        log_record = LogRecord(
            level=record.levelname,
            message=record.getMessage(),
            module=record.module,
            function=record.funcName,
            line=record.lineno,
            exception_info=self._get_exception_info(record),
        )

        # Determine if this is an error that should be sent to UI
        if self._should_send_error(log_record):
            error_queue = get_error_queue()
            if error_queue is not None:
                try:
                    error_queue.put(
                        om.ErrorMessage(
                            error_message=log_record.message,
                            error_details=self._format_error_details(log_record),
                            severity=log_record.level.lower(),
                        )
                    )
                except (mp.queues.Full, RuntimeError) as e:  # type: ignore[attr-defined]
                    # Fallback to stderr if queue operation fails
                    sys.stderr.write(f"Failed to send error to queue: {e}\n")
                    sys.stderr.write(f"Original error: {log_record.message}\n")
            else:
                # Fallback to stderr if no error queue is available
                sys.stderr.write(
                    f"Error queue not available. Error: {log_record.message}\n"
                )

    def _get_exception_info(self, record: logging.LogRecord) -> Optional[str]:
        """Extract exception information from log record."""
        if record.exc_info:
            return "".join(traceback.format_exception(*record.exc_info))
        return None

    def _should_send_error(self, log_record: LogRecord) -> bool:
        """Determine if this log record should be sent to the UI."""
        # Always send ERROR and CRITICAL messages
        if log_record.level in ("ERROR", "CRITICAL"):
            return True

        # Send WARNING messages that contain error-like content
        if log_record.level == "WARNING":
            error_keywords = [
                "error",
                "failed",
                "failure",
                "exception",
                "invalid",
                "missing",
            ]
            message_lower = log_record.message.lower()
            return any(keyword in message_lower for keyword in error_keywords)

        return False

    def _format_error_details(self, log_record: LogRecord) -> str:
        """Format error details for UI display."""
        details = [
            f"Location: {log_record.module}.{log_record.function}:{log_record.line}"
        ]
        if log_record.exception_info:
            details.append(f"Exception:\n{log_record.exception_info}")
        return "\n".join(details)


def install_spawned_process_interceptor() -> None:
    """Install the log interceptor for spawned processes."""
    root_logger = logging.getLogger()
    logging.info("Installing spawned process interceptor")

    # Check if we already have a spawned process interceptor
    for handler in root_logger.handlers:
        if isinstance(handler, SpawnedProcessLogInterceptor):
            logging.info("Spawned process interceptor already installed")
            return

    # # Install the spawned process interceptor
    interceptor = SpawnedProcessLogInterceptor()
    root_logger.addHandler(interceptor)

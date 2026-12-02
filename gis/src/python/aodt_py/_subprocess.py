# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import subprocess
import threading
from typing import Sequence

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 30 * 60


def _stream_pipe(pipe, log_fn, captured: list[str]) -> None:
    """Read lines from *pipe*, log each via *log_fn*, and append them to *captured*."""
    try:
        for line in pipe:
            line = line.rstrip("\n")
            log_fn(line)
            captured.append(line)
    except Exception as exc:
        logger.warning("Error streaming pipe: %s", exc, exc_info=True)


def run(
    cmd: str | Sequence[str],
    *,
    label: str = "subprocess",
    timeout: int | None = _DEFAULT_TIMEOUT,
    shell: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run *cmd*, log stdout/stderr, and return a completed process."""
    logger.debug("[%s] %s", label, cmd if isinstance(cmd, str) else " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        shell=shell,
    )
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    stdout_thread = threading.Thread(
        target=_stream_pipe,
        args=(proc.stdout, lambda line: logger.debug("[%s:stdout] %s", label, line), stdout_lines),
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=_stream_pipe,
        args=(proc.stderr, lambda line: logger.debug("[%s:stderr] %s", label, line), stderr_lines),
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise RuntimeError(
            f"[{label}] timed out after {timeout}s. "
            f"Command: {cmd}"
        )
    stdout_thread.join(timeout=5)
    stderr_thread.join(timeout=5)
    return subprocess.CompletedProcess(
        args=cmd,
        returncode=proc.returncode,
        stdout="\n".join(stdout_lines),
        stderr="\n".join(stderr_lines),
    )

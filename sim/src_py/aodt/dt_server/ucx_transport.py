# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
UCX data transport for GPU buffer transfers between server and remote clients.

Uses a thin C++ wrapper (ucx_transport_native.cpp) around the raw UCP API
for wire-level compatibility with the C++ client. This avoids ucxx/ucp-py's
internal handshake protocol that is incompatible with raw UCP endpoints.

Supports high-performance data movement over:
  - NVLink / PCIe P2P  (same node, different GPU)
  - RDMA / InfiniBand   (different nodes)
  - TCP                  (fallback)
"""

import ctypes
import functools
import logging
import os
import time
import threading
from pathlib import Path
from typing import Tuple

import cupy as cp


def _load_native_lib() -> ctypes.CDLL:
    """Load the native UCX transport shared library (built by CMake)."""
    src_dir = Path(__file__).parent
    lib_path = src_dir / "libucx_transport.so"

    if not lib_path.exists():
        raise RuntimeError(
            f"UCX transport library not found at {lib_path}. "
            "Build the project with CMake first."
        )

    return ctypes.CDLL(str(lib_path))


@functools.cache
def _get_lib() -> ctypes.CDLL:
    """Load and return the native UCX library (lazy, so import works without .so)."""
    lib = _load_native_lib()
    lib.ucx_server_start.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ucx_server_start.restype = ctypes.c_int
    lib.ucx_server_get_port.argtypes = []
    lib.ucx_server_get_port.restype = ctypes.c_int
    lib.ucx_server_progress.argtypes = []
    lib.ucx_server_progress.restype = None
    lib.ucx_server_has_client.argtypes = []
    lib.ucx_server_has_client.restype = ctypes.c_int
    lib.ucx_server_tag_send.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_uint64,
    ]
    lib.ucx_server_tag_send.restype = ctypes.c_int
    lib.ucx_server_stop.argtypes = []
    lib.ucx_server_stop.restype = None
    lib.ucx_server_poll_event.argtypes = []
    lib.ucx_server_poll_event.restype = ctypes.c_int
    return lib


class UCXTransport:
    """Server-side UCX transport using native C wrapper for C++ client compatibility."""

    def __init__(self, cuda_device_id: int | None = None) -> None:
        """Initialize UCX transport state."""
        self._host: str = ""
        self._port: int = 0
        self._started = False
        if cuda_device_id is None:
            cuda_device_id = int(os.environ.get("AODT_CUDA_DEVICE", "0"))
        self._cuda_device_id = cuda_device_id
        self._progress_thread: threading.Thread | None = None
        self._running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start_listener(self, host: str = "0.0.0.0", port: int = 0) -> Tuple[str, int]:
        """Start UCX listener for incoming client connections.

        Returns:
            (host, port) the listener is bound to.
        """
        if self._started:
            return (self._host, self._port)

        lib = _get_lib()
        ret = lib.ucx_server_start(host.encode(), port)
        if ret != 0:
            raise RuntimeError(f"ucx_server_start failed: {ret}")

        self._port = lib.ucx_server_get_port()
        self._host = host
        self._started = True
        self._running = True
        self._progress_thread = threading.Thread(
            target=self._progress_loop, daemon=True, name="ucx-progress"
        )
        self._progress_thread.start()
        logging.info(
            f"UCX listener started on {self._host}:{self._port} "
            f"(progress thread, device {self._cuda_device_id})"
        )
        return (self._host, self._port)

    def _progress_loop(self) -> None:
        """Dedicated progress thread: set CUDA context once, then drive UCX progress.

        Required so UCX cuda_ipc teardown runs on a thread with a valid context.
        """
        cp.cuda.runtime.setDevice(self._cuda_device_id)
        lib = _get_lib()
        while self._running:
            lib.ucx_server_progress()
            ev = lib.ucx_server_poll_event()
            if ev == 1:
                logging.info("UCX: client disconnected")
            elif ev == 2:
                logging.warning("UCX: endpoint error (see stderr for details)")
            time.sleep(0.001)

    # ------------------------------------------------------------------
    # Data transfer
    # ------------------------------------------------------------------

    def send_gpu_buffer(self, gpu_ptr: int, nbytes: int, tag: int) -> None:
        """Send a GPU buffer to a connected client via UCX tag send.

        The progress thread accepts connections and drives progress; this thread
        only posts the send and drives progress until it completes (in native code).
        """
        lib = _get_lib()
        if not lib.ucx_server_has_client():
            raise RuntimeError(
                "No UCX client connected; ensure client called Connect() before Start()"
            )
        ret = lib.ucx_server_tag_send(gpu_ptr, nbytes, tag)
        if ret != 0:
            raise RuntimeError(f"UCX tag send failed: {ret}")

        logging.debug(f"UCX: sent {nbytes} bytes with tag {tag}")

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Stop the progress thread and release all UCX resources."""
        self._running = False
        if self._progress_thread is not None:
            self._progress_thread.join(timeout=5.0)
            self._progress_thread = None
        if self._started:
            _get_lib().ucx_server_stop()
        self._started = False
        logging.info("UCX transport shut down")

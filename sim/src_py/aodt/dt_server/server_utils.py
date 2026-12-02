# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Server utilities and data structures.

This module contains helper functions, utilities, and data structures
used by the Digital Twin gRPC server.
"""

import logging
import queue
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

from aodt.emsolver import (  # type: ignore[attr-defined]
    RTConfig,
    CIRResult,
    CIRResultVec,
    MultiTimeStepCIRResult,
)
from aodt.dt_server.service_pb2 import ServerLogMessage


class GrpcLogHandler(logging.Handler):
    """Logging handler that fans out log records to subscriber queues for gRPC streaming.

    The subscriber list is guarded by the handler's own ``self.lock`` (created
    by ``logging.Handler``) rather than a private lock. The logging module
    re-initializes that lock in a forked child, so a child process whose first
    action is a log call cannot inherit it in a held state.
    """

    def __init__(self) -> None:
        """Initialize subscriber queue state."""
        super().__init__()
        self._queues: list[queue.Queue[ServerLogMessage]] = []

    def add_subscriber(self) -> queue.Queue[ServerLogMessage]:
        """Add a log stream subscriber and return its message queue."""
        q: queue.Queue[ServerLogMessage] = queue.Queue(maxsize=4096)
        self.acquire()
        try:
            self._queues.append(q)
        finally:
            self.release()
        return q

    def remove_subscriber(self, q: queue.Queue[ServerLogMessage]) -> None:
        """Remove a log stream subscriber queue if present."""
        self.acquire()
        try:
            self._queues.remove(q)
        except ValueError:
            pass
        finally:
            self.release()

    def emit(self, record: logging.LogRecord) -> None:
        """Fan out a log record to all active subscribers."""
        ts = (
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(record.created))
            + f".{int(record.msecs):03d}"
        )
        msg = ServerLogMessage(
            timestamp=ts,
            level=record.levelname,
            message=record.getMessage(),
            module=record.module,
        )
        # Handler.handle() already holds self.lock (an RLock) around emit();
        # re-acquiring here keeps direct emit() callers safe too.
        self.acquire()
        try:
            for q in self._queues:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass
        finally:
            self.release()


@dataclass
class CIRBatchAllocation:  # pylint: disable=too-many-instance-attributes,too-many-public-methods
    """
    Represents a batch CIR memory allocation on the GPU.

    Wraps a MultiTimeStepCIRResult from the EM solver which contains:
    - Contiguous GPU buffers for values and delays
    - All offset metadata (time step offsets, RU offsets)
    - 2D CIRResult structure for accessing individual results

    This class adds IPC handles, server-specific metadata, and index mappings
    for convenient access by actual slot/timestep and RU indices.

    Attributes:
        multi_ts_result: The EM solver's batch allocation (owns the GPU memory).
        ru_indices_per_ts: RU indices for each time step position.
        ue_indices_per_ts: UE indices per RU for each time step position.
        is_full_antenna_pair: Whether full antenna pair mode is used.
        rt_config_copy: Copy of the RTConfig used for allocation.
        values_ipc_handle: IPC handle for the values buffer.
        delays_ipc_handle: IPC handle for the delays buffer.
        angles_of_departure_ipc_handle: IPC handle for the AOD buffer.
        angles_of_arrival_ipc_handle: IPC handle for the AOA buffer.
        temporal_indices: Actual slot/timestep indices (set after get_cirs is called).
    """

    # The EM solver's batch result (has all offsets, cir_results, buffer ptrs)
    multi_ts_result: MultiTimeStepCIRResult

    # Server-specific metadata (indexed by position)
    ru_indices_per_ts: List[List[int]]  # [ts_pos][ru_pos] -> ru_idx
    ue_indices_per_ts: List[List[List[int]]]  # [ts_pos][ru_pos][ue_pos] -> ue_idx
    is_full_antenna_pair: bool
    rt_config_copy: RTConfig
    values_ipc_handle: bytes
    delays_ipc_handle: bytes
    angles_of_departure_ipc_handle: bytes
    angles_of_arrival_ipc_handle: bytes

    # Index mapping: actual slot/timestep indices -> position
    # Set when get_cirs is called (e.g., SlotIndices([3, 7]) -> [3, 7])
    temporal_indices: List[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Initialize temporal_indices to sequential positions if not set."""
        if self.temporal_indices is None:
            # Default: position == temporal index (0, 1, 2, ...)
            self.temporal_indices = list(range(self.multi_ts_result.num_time_steps))
        # Build reverse mapping caches
        self._slot_to_pos: Dict[int, int] = {}
        self._ru_to_pos_per_ts: List[Dict[int, int]] = []
        self._rebuild_mappings()

    def _rebuild_mappings(self) -> None:
        """Rebuild internal mapping caches."""
        # slot/timestep index -> position
        self._slot_to_pos = {
            slot: pos for pos, slot in enumerate(self.temporal_indices)
        }
        # For each ts_pos: ru_idx -> ru_pos
        self._ru_to_pos_per_ts = []
        for ru_indices in self.ru_indices_per_ts:
            self._ru_to_pos_per_ts.append(
                {ru: pos for pos, ru in enumerate(ru_indices)}
            )

    def set_temporal_indices(self, indices: List[int]) -> None:
        """Set the actual temporal indices after get_cirs is called."""
        self.temporal_indices = indices
        self._rebuild_mappings()

    # === Position lookup methods ===

    def slot_to_pos(self, slot_idx: int) -> int:
        """Convert actual slot/timestep index to position."""
        if slot_idx not in self._slot_to_pos:
            raise KeyError(
                f"Slot {slot_idx} not in allocation. Available: {self.temporal_indices}"
            )
        return int(self._slot_to_pos[slot_idx])

    def ru_to_pos(self, ts_pos: int, ru_idx: int) -> int:
        """Convert RU index to position within a time step."""
        if ts_pos >= len(self._ru_to_pos_per_ts):
            raise KeyError(f"Time step position {ts_pos} out of range")
        if ru_idx not in self._ru_to_pos_per_ts[ts_pos]:
            available = self.ru_indices_per_ts[ts_pos]
            raise KeyError(
                f"RU {ru_idx} not in time step {ts_pos}. Available: {available}"
            )
        return int(self._ru_to_pos_per_ts[ts_pos][ru_idx])

    def has_slot(self, slot_idx: int) -> bool:
        """Check if a slot/timestep index exists in the allocation."""
        return slot_idx in self._slot_to_pos

    def has_ru(self, slot_idx: int, ru_idx: int) -> bool:
        """Check if an RU exists for a given slot."""
        if not self.has_slot(slot_idx):
            return False
        ts_pos = self._slot_to_pos[slot_idx]
        return ru_idx in self._ru_to_pos_per_ts[ts_pos]

    # === Convenience properties delegating to multi_ts_result ===

    @property
    def num_time_steps(self) -> int:
        """Return the number of allocated time steps."""
        return int(self.multi_ts_result.num_time_steps)

    @property
    def total_values_bytes(self) -> int:
        """Return the total size of the values buffer in bytes."""
        return int(self.multi_ts_result.total_values_bytes)

    @property
    def total_delays_bytes(self) -> int:
        """Return the total size of the delays buffer in bytes."""
        return int(self.multi_ts_result.total_delays_bytes)

    @property
    def total_angles_of_departure_bytes(self) -> int:
        """Return the total size of the angles-of-departure buffer in bytes."""
        return int(self.multi_ts_result.total_angles_of_departure_bytes)

    @property
    def total_angles_of_arrival_bytes(self) -> int:
        """Return the total size of the angles-of-arrival buffer in bytes."""
        return int(self.multi_ts_result.total_angles_of_arrival_bytes)

    @property
    def values_base_ptr(self) -> int:
        """Return the base device pointer for the values buffer."""
        return int(self.multi_ts_result.get_values_buffer_ptr())

    @property
    def delays_base_ptr(self) -> int:
        """Return the base device pointer for the delays buffer."""
        return int(self.multi_ts_result.get_delays_buffer_ptr())

    @property
    def angles_of_departure_base_ptr(self) -> int:
        """Return the base device pointer for the angles-of-departure buffer."""
        return int(self.multi_ts_result.get_angles_of_departure_buffer_ptr())

    @property
    def angles_of_arrival_base_ptr(self) -> int:
        """Return the base device pointer for the angles-of-arrival buffer."""
        return int(self.multi_ts_result.get_angles_of_arrival_buffer_ptr())

    # === Access by position (internal use) ===

    def get_cir_result(self, ts_pos: int, ru_pos: int) -> CIRResult:
        """Get the CIRResult for a specific (ts_pos, ru_pos)."""
        return self.multi_ts_result.get_cir_result(ts_pos, ru_pos)

    def get_num_rus(self, ts_pos: int) -> int:
        """Get the number of RUs for a specific time step position."""
        return int(self.multi_ts_result.get_num_rus(ts_pos))

    def get_values_offset(self, ts_pos: int, ru_pos: int) -> int:
        """Get element offset for values at (ts_pos, ru_pos)."""
        return int(self.multi_ts_result.get_values_offset(ts_pos, ru_pos))

    def get_delays_offset(self, ts_pos: int, ru_pos: int) -> int:
        """Get element offset for delays at (ts_pos, ru_pos)."""
        return int(self.multi_ts_result.get_delays_offset(ts_pos, ru_pos))

    def get_cir_results_for_time_step(self, ts_pos: int) -> CIRResultVec:
        """Get CIRResultVec for a specific time step position (for run_em_solver)."""
        return CIRResultVec(self.multi_ts_result[ts_pos])

    # === Access by actual slot/RU indices (user-facing) ===

    def get_cir_result_by_slot(self, slot_idx: int, ru_idx: int) -> CIRResult:
        """Get the CIRResult for a specific (slot, ru) by actual indices."""
        ts_pos = self.slot_to_pos(slot_idx)
        ru_pos = self.ru_to_pos(ts_pos, ru_idx)
        return self.get_cir_result(ts_pos, ru_pos)

    def get_values_offset_by_slot(self, slot_idx: int, ru_idx: int) -> int:
        """Get element offset for values at (slot, ru) by actual indices."""
        ts_pos = self.slot_to_pos(slot_idx)
        ru_pos = self.ru_to_pos(ts_pos, ru_idx)
        return self.get_values_offset(ts_pos, ru_pos)

    def get_delays_offset_by_slot(self, slot_idx: int, ru_idx: int) -> int:
        """Get element offset for delays at (slot, ru) by actual indices."""
        ts_pos = self.slot_to_pos(slot_idx)
        ru_pos = self.ru_to_pos(ts_pos, ru_idx)
        return self.get_delays_offset(ts_pos, ru_pos)

    def get_ru_indices_for_slot(self, slot_idx: int) -> List[int]:
        """Get RU indices for a specific slot."""
        ts_pos = self.slot_to_pos(slot_idx)
        return self.ru_indices_per_ts[ts_pos]

    def get_ue_indices_for_slot(self, slot_idx: int, ru_idx: int) -> List[int]:
        """Get UE indices for a specific (slot, ru)."""
        ts_pos = self.slot_to_pos(slot_idx)
        ru_pos = self.ru_to_pos(ts_pos, ru_idx)
        return self.ue_indices_per_ts[ts_pos][ru_pos]


@dataclass
class CFRAllocation:
    """
    Represents a Channel Frequency Response (CFR) memory allocation on the GPU.

    This is a per-RU allocation used for channel matrix computation.

    Attributes:
        device_ptr: Raw GPU device pointer for deallocation.
        memory_size: Size of the allocation in bytes.
        shape: Shape of the allocated tensor.
        ru_idx: RU index this allocation is for.
        ue_indices: UE indices for this RU.
        is_full_antenna_pair: Whether full antenna pair mode is used.
    """

    device_ptr: int
    memory_size: int
    shape: Tuple[int, ...]
    ru_idx: int
    ue_indices: List[int]
    is_full_antenna_pair: bool

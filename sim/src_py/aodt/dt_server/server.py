# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""gRPC server for Digital Twin control.

Replaces handler_play_sim to wait for gRPC commands from the C++ client.
"""

# pylint: disable=too-many-lines

import ctypes
import functools
import gc
import logging
import os
import queue
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from concurrent import futures
from typing import Generator, Optional, List

import grpc
import numpy as np
import cupy as cp

from aodt.dt_server import service_pb2_grpc
from aodt.dt_server.ucx_transport import UCXTransport
from aodt.database import (  # type: ignore[attr-defined]
    clear_table,
    clear_raytracing_results,
    clear_sim_results_from_db,
    DBSettings,
)
from aodt.database.db_worker import (
    RayInsertArgs,
    raypath_rows_for,
)
from aodt.sim.scatterer_reader import update_scatterer_info
from aodt.sim.sim_handler import (
    apply_tx_power_to_call,
    _extract_opt_in_tables,
    _extract_opt_in_tables_options,
    _should_emsolver_copy_ray_paths_to_host,
    PlaySimContext,
    validate_play_sim_inputs,
    prepare_play_sim_context,
    iter_simulation_loop,
    finalize_simulation,
    cleanup_play_sim_context,
)
from aodt.sim.sim_headless import fetch_sim_context_from_configs
from aodt.dt_server.simulation_objects_container import SimulationObjectsContainer
from aodt.calibration.cal_runner import run_calibration_progress_steps
from aodt.connector.sim_state import SimTrigger
from aodt.emsolver import (  # type: ignore[attr-defined]
    TXInfoVec,
    RXInfoVec,
    RayPathVec,
    RTConfig,
    CIRResult,
    CIRResultVec,
    MultiTimeStepCIRResult,
)
from aodt.stage.ue_reader import update_ue_info
from aodt.utils import (  # type: ignore[attr-defined]
    IPtrVec,
    U32Vec,
    U32VecVec,
    U32Vec3D,
)
from aodt.utils.cuda_checks import check_nvml_health
from aodt.sim.time_sample import (
    calculate_time_idx,
    TimeParams,
)
from aodt.mobility import (  # type: ignore[attr-defined]
    MobilityState,
    ReadOnlyUserVec,
)
from aodt.connector.omni_messages import (
    StartSimResult,
)
from aodt.connector.sim_state import (
    SimulationState,
)
from aodt.dt_server.service_pb2 import (
    StartRequest,
    StartReply,
    ScenarioStatusRequest,
    ScenarioStatusReply,
    RunFullSimulationRequest,
    RunFullSimulationProgress,
    RunCalibrationRequest,
    RunCalibrationProgress,
    RUPositionRequest,
    RUPositionReply,
    UEPositionRequest,
    UEPositionReply,
    ChannelMatrixAllocRequest,
    ChannelMatrixAllocReply,
    ChannelMatrixDeallocRequest,
    ChannelMatrixRequest,
    ChannelMatrixReply,
    CIRResultsAllocRequest,
    CIRResultsAllocReply,
    CIRResultsDeallocRequest,
    CIRResultsRequest,
    CIRResultsProgress,
    StatusReply,
    DataTransportRequest,
    DataTransportReply,
    DataTransferPullRequest,
    DataTransferPullReply,
    DataTransferChunk,
    ConnectRequest,
    ConnectReply,
    DisconnectRequest,
    DisconnectReply,
    ExportResultsRequest,
    ExportResultsProgress,
    ClearExportedResultsRequest,
    CancelSimulationRequest,
    CancelSimulationReply,
    StreamLogsRequest,
    ServerLogMessage,
    PrepareMapRequest,
    PrepareMapProgress,
)
from aodt.dt_server.service_pb2 import (
    GRPC,
    LOCAL_IPC,
    REMOTE,
    UCX,
)
from aodt.dt_server.server_utils import (
    CFRAllocation,
    CIRBatchAllocation,
    GrpcLogHandler,
)
from aodt.dt_server.prepare_map_handler import handle_prepare_map
from aodt.dt_server.grpc_data_transfer import resolve_transfer_buffer, stream_gpu_buffer
from aodt.database.parquet_export_worker import ParquetExportWorker, ExportSummary
from aodt.utils.gpu_memory import release_torch_cupy_cached_device_memory
from aodt.utils.return_wrapper import Result, Success, Failure


def _grpc_sim_error(
    error_msg: str,
    completed: int = 0,
    total: int = 0,
    elapsed: float = 0.0,
) -> RunFullSimulationProgress:
    """Create a RunFullSimulationProgress error reply for streaming."""
    pct = (completed / total * 100.0) if total > 0 else 0.0
    return RunFullSimulationProgress(
        percent_complete=pct,
        time_steps_completed=completed,
        total_time_steps=total,
        elapsed_seconds=elapsed,
        stage="error",
        success=False,
        message=error_msg,
    )


def _grpc_calibration_error(
    error_msg: str,
    elapsed: float = 0.0,
) -> RunCalibrationProgress:
    """Create a RunCalibrationProgress error reply for streaming."""
    return RunCalibrationProgress(
        percent_complete=0.0,
        elapsed_seconds=elapsed,
        stage="error",
        success=False,
        message=error_msg,
    )


def _grpc_cir_error(
    error_msg: str,
    current: int = 0,
    total: int = 0,
    elapsed_ms: float = 0.0,
) -> CIRResultsProgress:
    """Create a CIRResultsProgress error reply for streaming."""
    return CIRResultsProgress(
        percent_complete=0.0,
        current_index=current,
        total_indices=total,
        computed_temporal_indices=[],
        elapsed_ms=elapsed_ms,
        stage="error",
        success=False,
        message=error_msg,
    )


def _rt_config_for_cir_allocation(
    base: RTConfig,
    write_cir_angles: bool,
    is_full_antenna_pair: bool,
    copy_ray_paths_to_host: bool,
) -> RTConfig:
    """Return the copy of the run's RTConfig one on-demand CIR allocation uses.

    The request decides the angle buffers: this allocation is their one
    consumer, so the flag comes from the request whatever the run's RTConfig
    carries (the simulation path runs with them off).  The base is not
    modified.
    """
    rt_config_copy = RTConfig(base)
    rt_config_copy.simulate_ran = False
    rt_config_copy.write_cir_results = True
    rt_config_copy.write_cfr_results = False
    rt_config_copy.use_only_first_antenna_pair = not is_full_antenna_pair
    rt_config_copy.write_cir_angles = write_cir_angles
    rt_config_copy.copy_ray_paths_to_host = copy_ray_paths_to_host
    return rt_config_copy


# cudaMemoryTypeManaged. A host-resident result grant is managed memory, a
# device grant is not, so the pointer itself states the placement.
_CUDA_MEMORY_TYPE_MANAGED = 3

# The placement is the EM library's decision, not the server's: when the
# server passes allow_host_resident_results, its result admission weighs a
# reservation against the device it has to share and host-backs what it
# cannot admit. A library built before that admission has no such path, so
# the option must not be granted against it. The library states the
# capability through this C-linkage function, the only supported way to ask
# (aerial_emsolver_api.h); its C++ symbols are not an interface.
_HOST_RESIDENT_PROBE = "aerial_emsolver_supports_host_resident_results"
_EM_LIBRARY_SONAME = "libaerial_emsolver.so"


def _em_library_candidates() -> List[str]:
    """Return the EM library paths to try, the loaded package copy first."""
    candidates = []
    package = sys.modules.get("aodt.emsolver")
    package_file = getattr(package, "__file__", None)
    if package_file:
        candidates.append(
            os.path.join(os.path.dirname(package_file), _EM_LIBRARY_SONAME)
        )
    candidates.append(_EM_LIBRARY_SONAME)
    return candidates


def _library_places_results_host_resident(library: object, name: str) -> bool:
    """Return whether an opened EM library says it can place results host-resident.

    Ask the library's capability function. A library that does not export
    it predates the capability, and one that answers anything but 1 does
    not have it: both refuse the option with one warning naming the
    function, so a missing or changed capability is never granted.
    """
    probe = getattr(library, _HOST_RESIDENT_PROBE, None)
    if probe is None:
        logging.warning(
            f"The EM library {name} does not export {_HOST_RESIDENT_PROBE}(): "
            "host-resident CIR results are unavailable with it"
        )
        return False
    try:
        probe.restype = ctypes.c_int
        probe.argtypes = []
        answer = int(probe())
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(
            f"The EM library {name} could not answer {_HOST_RESIDENT_PROBE}() "
            f"({e}): host-resident CIR results are unavailable with it"
        )
        return False
    if answer != 1:
        logging.warning(
            f"The EM library {name} answers {answer} from "
            f"{_HOST_RESIDENT_PROBE}(): host-resident CIR results are "
            "unavailable with it"
        )
        return False
    return True


@functools.lru_cache(maxsize=1)
def _em_library_host_backs_results() -> bool:
    """Return whether the EM library in use can place results host-resident.

    Read the capability off the library instead of assuming it: open the
    library and ask its C-linkage capability function. A library that
    cannot be opened, lacks the function or answers no refuses the option
    rather than granting it silently.
    """
    for name in _em_library_candidates():
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        return _library_places_results_host_resident(library, name)
    logging.warning(
        f"Could not open the EM library to ask {_HOST_RESIDENT_PROBE}(): "
        "host-resident CIR results are unavailable"
    )
    return False


def _host_resident_grant_for(
    asked: bool, transport_mode: int, ucx_active: bool
) -> tuple[bool, str]:
    """Return whether this CIR allocation may be host-resident, and why not when asked.

    First value: pass allow_host_resident_results to the EM library, with
    the stream-ordered allocator that placement needs; its result admission
    then host-backs a reservation it cannot fit on the device instead of
    refusing it. Host-resident memory can neither be exported as a CUDA
    memory handle nor be described to the UCX sender, which declares what it
    sends as plain device memory. So the option is granted only for a
    request that asked for it, on the streamed remote transport with the
    gRPC sender, and against a library that has the admission. Every other
    case keeps today's cudaMalloc, device memory only, and carries the
    reason back to the caller.
    """
    if not asked:
        return False, ""
    if transport_mode != REMOTE:
        return False, (
            "option ignored: the local memory-handle transport shares these "
            "buffers through CUDA memory handles, which only device memory "
            "can export"
        )
    if ucx_active:
        return False, (
            "option ignored: the UCX sender declares what it sends as plain "
            "device memory and cannot carry host-resident results"
        )
    if not _em_library_host_backs_results():
        return False, (
            "option had no effect: this EM library has no result-buffer "
            "admission, so every result grant stays in device memory"
        )
    return True, ""


def _results_are_host_resident(multi_ts_result: MultiTimeStepCIRResult) -> bool:
    """Return whether the EM library placed any CIR result buffer host-resident.

    The library states the placement in its log and exposes no accessor for
    it, so read it off the pointers it returned: a host-resident grant is
    managed memory, a device grant is not. The four buffers are granted
    together but routed one at a time, so any managed buffer makes the
    allocation host-resident. An allocation with no buffer at all counts as
    device-resident.
    """
    try:
        for get_buffer_ptr in (
            multi_ts_result.get_values_buffer_ptr,
            multi_ts_result.get_delays_buffer_ptr,
            multi_ts_result.get_angles_of_departure_buffer_ptr,
            multi_ts_result.get_angles_of_arrival_buffer_ptr,
        ):
            buffer_ptr = int(get_buffer_ptr())
            if buffer_ptr == 0:
                continue
            attributes = cp.cuda.runtime.pointerGetAttributes(buffer_ptr)
            if int(attributes.type) == _CUDA_MEMORY_TYPE_MANAGED:
                return True
        return False
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(f"Could not read the placement of the CIR result buffers: {e}")
        return False


def _cir_allocation_size_bytes(allocation: CIRBatchAllocation) -> int:
    """Return total bytes owned by a CIR batch allocation."""
    return (
        allocation.total_values_bytes
        + allocation.total_delays_bytes
        + allocation.total_angles_of_departure_bytes
        + allocation.total_angles_of_arrival_bytes
    )


def _has_cir_angles(multi_ts_result: MultiTimeStepCIRResult) -> Result[bool]:
    """Return whether both CIR angle buffers were allocated.

    Presence requires both device pointers and both byte totals. Absence
    requires all four to be empty. Any mixed state is an allocation bug.
    """
    try:
        present = (
            int(multi_ts_result.get_angles_of_departure_buffer_ptr()) != 0,
            int(multi_ts_result.get_angles_of_arrival_buffer_ptr()) != 0,
            int(multi_ts_result.total_angles_of_departure_bytes) > 0,
            int(multi_ts_result.total_angles_of_arrival_bytes) > 0,
        )
        if all(present):
            return Success(True)
        if not any(present):
            return Success(False)
        logging.error(
            "CIR angle allocation is in a mixed state (partial allocation): "
            f"aod_ptr_set={present[0]}, aoa_ptr_set={present[1]}, "
            f"aod_bytes_set={present[2]}, aoa_bytes_set={present[3]}"
        )
        return Failure(-1)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Unexpected error in checking CIR angles allocation: {e}")
    return Failure(-1)


# pylint: disable-next=too-many-instance-attributes,too-many-public-methods
class DigitalTwinServerWorker(
    service_pb2_grpc.DTWorkerServicer,  # type: ignore[misc]
):
    """gRPC service implementation for Digital Twin control."""

    def __init__(
        self, cuda_device_id: int = 0, log_handler: Optional[GrpcLogHandler] = None
    ) -> None:
        """Initialize with simulation objects.

        Args:
            cuda_device_id: CUDA device id for UCX progress thread (must match
                the device used for GPU buffers). Default 0.
        """
        # Simulation objects (loaded dynamically via Start)
        self.simulation_state: Optional[SimulationState] = None
        self.start_sim_result: Optional[StartSimResult] = None
        self.mobility_state: Optional[MobilityState] = None
        self.sim_objects_container: Optional[SimulationObjectsContainer] = None
        self.cal_config: object | None = None

        self.is_running = True

        # PlaySimContext for full simulation support
        self.play_sim_ctx: Optional[PlaySimContext] = None

        # Data transport mode
        self.transport_mode: int = LOCAL_IPC
        self.ucx_transport: Optional[UCXTransport] = None
        self._cuda_device_id = cuda_device_id
        self._server_hostname: str = (
            os.environ.get("AODT_UCX_HOST") or self._get_host_ip()
        )
        self._server_gpu_uuid: bytes = self._get_gpu_uuid(self._cuda_device_id)

        # Single-client enforcement
        self._client_lock = threading.Lock()
        self._active_client_id: Optional[str] = None

        # Memory management for client-owned GPU memory
        # Channel Frequency Response (CFR) allocations
        self._cfr_allocations: dict[str, CFRAllocation] = {}
        # CIR batch allocations
        self._cir_allocations: dict[str, CIRBatchAllocation] = {}

        # Cancellation flag for streaming RPCs (thread-safe)
        self._cancel_event = threading.Event()

        # Log handler for StreamLogs RPC
        self._log_handler = log_handler

    @staticmethod
    def _get_host_ip() -> str:
        """Get the routable IP address of this host."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return str(ip)
        except Exception:  # pylint: disable=broad-exception-caught
            return str(socket.gethostbyname(socket.gethostname()))

    @staticmethod
    def _get_gpu_uuid(cuda_device_id: int) -> bytes:
        """Get the UUID of the given CUDA device as raw bytes."""
        try:
            props = cp.cuda.runtime.getDeviceProperties(cuda_device_id)
            return bytes(props["uuid"])
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.warning(f"Could not retrieve GPU UUID: {e}")
            return b""

    def Connect(  # noqa: N802
        self,
        request: ConnectRequest,
        context: grpc.ServicerContext,
    ) -> ConnectReply:
        """Acquire the single-client lock.

        Rejected if another client is active unless force=True, which kicks out
        the existing client.
        """
        with self._client_lock:
            if self._active_client_id is not None:
                if not request.force:
                    return ConnectReply(
                        success=False,
                        message="Server busy: another client is already connected. "
                        "Only one client is allowed at a time. "
                        "Set force=True when creating the client to cancel "
                        "any ongoing server work and kick out the existing "
                        "client: aodt_client.DigitalTwinClient(server_address, "
                        "force=True).",
                    )
                logging.warning(
                    f"Force-connecting: kicking out existing client "
                    f"{self._active_client_id}"
                )
                # Stop any in-flight simulation/export before tearing down state.
                self._cancel_streaming()
                time.sleep(0.5)
                self._active_client_id = None
                self._cleanup_existing_scenario()
                self._cleanup_transport()

            client_id = str(uuid.uuid4())
            self._active_client_id = client_id

        logging.info(f"Client connected: {client_id}")
        return ConnectReply(success=True, client_id=client_id)

    def Disconnect(  # noqa: N802
        self,
        request: DisconnectRequest,
        context: grpc.ServicerContext,
    ) -> DisconnectReply:
        """Release the single-client lock and clean up server state.

        Only succeeds if the request's client_id matches the active session.
        """
        with self._client_lock:
            if self._active_client_id is None:
                return DisconnectReply(success=False, message="No active client")
            if request.client_id and request.client_id != self._active_client_id:
                logging.warning(
                    f"Disconnect ignored: client_id mismatch "
                    f"(request={request.client_id}, "
                    f"active={self._active_client_id})"
                )
                return DisconnectReply(
                    success=False,
                    message="Client ID mismatch — session belongs to another client",
                )
            logging.info(f"Client disconnecting: {self._active_client_id}")
            self._active_client_id = None

        self._cleanup_existing_scenario()
        self._cleanup_transport()
        return DisconnectReply(success=True, message="Disconnected")

    def NegotiateDataTransport(  # noqa: N802
        self,
        request: DataTransportRequest,
        context: grpc.ServicerContext,
    ) -> DataTransportReply:
        """Negotiate data transport mode based on co-location detection."""
        client_hostname = request.client_hostname
        client_gpu_uuid = bytes(request.client_gpu_uuid)

        logging.info(
            f"NegotiateDataTransport: client_host={client_hostname}, "
            f"server_host={self._server_hostname}"
        )

        reply = DataTransportReply()
        reply.success = True
        reply.server_hostname = self._server_hostname
        # NOTE: In multi-node deployments, this is the worker's GPU UUID,
        # which will almost certainly differ from the client's GPU.
        # Co-location (LOCAL_IPC) only applies when client and worker share
        # the same host AND the same GPU.
        reply.server_gpu_uuid = self._server_gpu_uuid

        has_client_gpu = len(client_gpu_uuid) > 0

        force_remote = self._env_truthy("AODT_FORCE_REMOTE")
        force_ucx = self._env_truthy("AODT_FORCE_UCX")

        # Prefer CUDA IPC only for a co-located CUDA client. Force flags let us
        # exercise remote paths even when CUDA IPC would normally be selected.
        if force_remote or force_ucx:
            self.transport_mode = REMOTE
            reason = "AODT_FORCE_UCX" if force_ucx else "AODT_FORCE_REMOTE"
            logging.info(f"NegotiateDataTransport: {reason} set, forcing REMOTE")
        elif (
            client_hostname == self._server_hostname
            and has_client_gpu
            and client_gpu_uuid == self._server_gpu_uuid
            and self._server_gpu_uuid != b""
        ):
            self.transport_mode = LOCAL_IPC
        else:
            if client_hostname == self._server_hostname and has_client_gpu:
                logging.info(
                    "NegotiateDataTransport: same host but different GPU "
                    "(CUDA IPC needs the same device) - using REMOTE"
                )
            self.transport_mode = REMOTE

        self._finalize_transport_reply(reply, force_ucx)
        return reply

    def _finalize_transport_reply(
        self,
        reply: DataTransportReply,
        force_ucx: bool,
    ) -> None:
        """Populate reply fields after the transport mode has been selected."""
        reply.mode = self.transport_mode

        if self.transport_mode == REMOTE:
            if not self._configure_remote_transfer(reply, force_ucx):
                return
            if reply.remote_transfer_protocol == UCX:
                mode_str = "REMOTE (ucx)"
            else:
                mode_str = "REMOTE (grpc)"
        elif self.transport_mode == LOCAL_IPC:
            mode_str = "LOCAL_IPC (cuda_ipc)"
        else:
            reply.success = False
            reply.message = f"Invalid transport mode: {self.transport_mode}"
            logging.error(f"NegotiateDataTransport failed: {reply.message}")
            return

        reply.message = f"Transport mode: {mode_str}"
        logging.info(f"NegotiateDataTransport result: mode={mode_str}")

    def _configure_remote_transfer(
        self,
        reply: DataTransportReply,
        force_ucx: bool,
    ) -> bool:
        """Select the remote protocol and populate protocol-specific reply fields."""
        # Remote transfers use gRPC by default. UCX is available only when
        # explicitly requested, or via the legacy AODT_FORCE_UCX shortcut.
        remote_transport_env = self._remote_transport_env()
        if force_ucx or remote_transport_env == "ucx":
            remote_transfer_protocol = UCX
        elif remote_transport_env in ("", "grpc"):
            remote_transfer_protocol = GRPC
        else:
            reply.success = False
            reply.message = (
                "Unsupported remote transfer protocol "
                f"{remote_transport_env!r}. Use 'grpc' or 'ucx'."
            )
            logging.error(f"NegotiateDataTransport failed: {reply.message}")
            return False

        reply.remote_transfer_protocol = remote_transfer_protocol
        if remote_transfer_protocol == GRPC:
            return True

        try:
            if self.ucx_transport is None:
                self.ucx_transport = UCXTransport(cuda_device_id=self._cuda_device_id)
            _, port = self.ucx_transport.start_listener(
                port=int(os.environ.get("AODT_UCX_PORT") or 0)
            )
            reply.ucx_host = self._server_hostname
            reply.ucx_port = port
            return True
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"UCX transport failed to start: {e}")
            self._cleanup_transport()
            self.transport_mode = LOCAL_IPC
            with self._client_lock:
                self._active_client_id = None
            reply.success = False
            reply.message = (
                f"UCX transport failed to start: {e}. "
                "Server has been reset to disconnected state. "
                "Please retry."
            )
            return False

    def _cancel_streaming(self) -> None:
        """Signal any in-flight streaming RPC to stop."""
        self._cancel_event.set()
        if self.play_sim_ctx is not None:
            self.play_sim_ctx.ss.consume(SimTrigger.SIM_STOP)

    @staticmethod
    def _env_truthy(name: str) -> bool:
        return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")

    def _transport_name(self) -> str:
        """Return the transport this session negotiated, for a log line."""
        if self.transport_mode != REMOTE:
            return "LOCAL_IPC"
        return "REMOTE (ucx)" if self.ucx_transport is not None else "REMOTE (grpc)"

    @staticmethod
    def _remote_transport_env() -> str:
        return os.environ.get("AODT_REMOTE_TRANSPORT", "grpc").strip().lower()

    # pylint: disable-next=too-many-branches
    def _cleanup_existing_scenario(self) -> None:  # noqa: C901
        """Clean up existing scenario objects before loading a new one."""
        has_loaded_scenario = (
            self.play_sim_ctx is not None
            or self.start_sim_result is not None
            or self.sim_objects_container is not None
        )
        if has_loaded_scenario:
            logging.warning(
                "Existing scenario detected - cleaning up before loading new scenario"
            )
            if self.start_sim_result:
                logging.info(
                    "Previous scenario had: "
                    f"{len(self.start_sim_result.ru_infos)} RUs, "
                    f"{len(self.start_sim_result.ue_infos)} UEs"
                )
            logging.info("Cleaning up existing scenario objects")

            # Clean up any existing GPU memory allocations (channel matrix)
            if self._cfr_allocations:
                logging.info(
                    f"Cleaning up {len(self._cfr_allocations)} existing CFR allocations"
                )
                for _handle_key, alloc in list(self._cfr_allocations.items()):
                    try:
                        cp.cuda.runtime.free(alloc.device_ptr)
                        logging.debug(f"Freed GPU memory: {alloc.memory_size} bytes")
                    except Exception as e:  # pylint: disable=broad-exception-caught
                        logging.warning(f"Error freeing GPU memory during cleanup: {e}")
                self._cfr_allocations.clear()
                logging.info("All CFR allocations cleaned up")

            # Clean up CIR batch allocations
            if self._cir_allocations and self.play_sim_ctx is not None:
                logging.info(
                    f"Cleaning up {len(self._cir_allocations)} existing CIR batch allocations"
                )
                for _handle_key, cir_alloc in list(self._cir_allocations.items()):
                    try:
                        d_cfrs = IPtrVec([])
                        d_tau_mins = IPtrVec([])
                        self.play_sim_ctx.runtime.solver.deallocate_device_mem_for_results(
                            cir_alloc.rt_config_copy,
                            d_cfrs,
                            d_tau_mins,
                            cir_alloc.multi_ts_result,
                        )
                        logging.debug(
                            f"Freed CIR batch: "
                            f"{_cir_allocation_size_bytes(cir_alloc)} bytes"
                        )
                    except Exception as e:  # pylint: disable=broad-exception-caught
                        logging.warning(
                            f"Error freeing CIR batch memory during cleanup: {e}"
                        )
                self._cir_allocations.clear()
                logging.info("All CIR batch allocations cleaned up")

            # Clean up PlaySimContext (handles solver, stream, db_worker, etc.)
            if self.play_sim_ctx is not None:
                try:
                    cleanup_play_sim_context(self.play_sim_ctx, 0)
                    logging.info("PlaySimContext cleaned up")
                except Exception as e:  # pylint: disable=broad-exception-caught
                    logging.warning(f"Error cleaning up PlaySimContext: {e}")

        # Always clear scenario references
        self.play_sim_ctx = None
        self.simulation_state = None
        self.start_sim_result = None
        self.mobility_state = None
        self._cancel_event.clear()

        if has_loaded_scenario:
            # Only after the references above are gone: torch and CuPy hold
            # freed blocks in a process-local cache, so the previous phase's
            # footprint still counts as used against cudaMemGetInfo -- which is
            # what the RAN memory guard and the EM solver's pool sizing read.
            # A calibration scenario reaches this point with no PlaySimContext
            # to clean up (Start returns early for it), so this is the only
            # teardown hook it has.
            release_torch_cupy_cached_device_memory("Scenario cleanup")

        logging.info("Existing scenario cleanup completed")

    def _cleanup_transport(self) -> None:
        """Reset transport state so the next client gets a fresh negotiation.

        Called on client disconnect only, NOT on scenario reload.
        """
        if self.ucx_transport is not None:
            try:
                self.ucx_transport.shutdown()
            except Exception as e:  # pylint: disable=broad-exception-caught
                logging.warning(f"Error shutting down UCX transport: {e}")
            self.ucx_transport = None
        self.transport_mode = LOCAL_IPC

    @staticmethod
    def _start_error(error_msg: str) -> StartReply:
        """Create a failed Start reply and log the error."""
        logging.error(error_msg)
        response = StartReply()
        response.success = False
        response.message = error_msg
        return response

    def _start_success_reply(self) -> StartReply:
        """Create a successful Start reply for a loaded simulation scenario."""
        assert self.start_sim_result is not None
        assert self.play_sim_ctx is not None

        response = StartReply()
        response.success = True
        response.message = "Scenario loaded successfully"
        response.num_rus = len(self.start_sim_result.ru_infos)
        response.num_ues = len(self.start_sim_result.ue_infos)
        response.total_batches = self.play_sim_ctx.progress.tp.batches

        # Set temporal mode field
        if self.play_sim_ctx.progress.tp.slot_symbol_mode:
            response.slots_per_batch = self.play_sim_ctx.progress.tp.slots_per_batch
            logging.info(
                "New scenario loaded successfully: "
                f"{response.num_rus} RUs, {response.num_ues} UEs, "
                f"{response.total_batches} batches, "
                f"{response.slots_per_batch} slots per batch"
            )
        else:
            response.time_steps_per_batch = self.play_sim_ctx.progress.tp.num_time_steps
            logging.info(
                "New scenario loaded successfully: "
                f"{response.num_rus} RUs, {response.num_ues} UEs, "
                f"{response.total_batches} batches, "
                f"{response.time_steps_per_batch} time steps per batch"
            )

        return response

    def _start_calibration_success_reply(self) -> StartReply:
        """Create a successful Start reply for a loaded calibration scenario."""
        assert self.start_sim_result is not None
        logging.info("Calibration scenario loaded successfully from container")
        response = StartReply()
        response.success = True
        response.message = "Calibration scenario loaded successfully"
        response.num_rus = len(self.start_sim_result.ru_infos)
        response.num_ues = len(self.start_sim_result.ue_infos)
        response.total_batches = 0
        return response

    def _bind_sim_objects_container(
        self, container: SimulationObjectsContainer
    ) -> None:
        """Store parsed simulation objects on this worker."""
        self.sim_objects_container = container
        self.simulation_state = container.simulation_state
        self.start_sim_result = container.start_sim_result
        self.mobility_state = container.mobility_state
        self.cal_config = container.cal_config

    def _clear_start_sim_results(self) -> StartReply | None:
        """Clear prior simulation results for the scenario database."""
        assert self.start_sim_result is not None
        if (
            clear_sim_results_from_db(
                DBSettings(
                    address=self.start_sim_result.db_host,
                    name=self.start_sim_result.sim_id,
                    port=self.start_sim_result.db_port,
                )
            )
            == 0
        ):
            return None
        return self._start_error(
            "Failed to clear sim results from db: "
            + f"host={self.start_sim_result.db_host}, "
            + f"name={self.start_sim_result.sim_id}, "
            + f"port={self.start_sim_result.db_port}"
        )

    def _prepare_play_sim_context_for_start(self) -> StartReply | None:
        """Prepare play-simulation state for a non-calibration scenario."""
        assert self.simulation_state is not None
        assert self.start_sim_result is not None
        assert self.mobility_state is not None

        self.play_sim_ctx, ret = prepare_play_sim_context(
            ss=self.simulation_state,
            ssr=self.start_sim_result,
            users=self.mobility_state.mobility_users,
            scatterers=self.mobility_state.mobility_scatterers,
        )
        if ret != 0 or self.play_sim_ctx is None:
            return self._start_error(
                f"Error: Failed to prepare simulation context: {ret}"
            )
        if self.play_sim_ctx.progress.tp.batches == 0:
            return self._start_error("Error: No batches defined in the scenario")
        return None

    # pylint: disable-next=too-many-return-statements
    def Start(  # noqa: N802
        self, request: StartRequest, context: grpc.ServicerContext
    ) -> StartReply:
        """Start a new scenario with YAML configuration.

        Uses database settings and live session configured at server startup.
        Only requires YAML configuration for the scenario.

        If a scenario is already loaded, it will be automatically cleaned up
        (including GPU memory allocations) before loading the new scenario.
        """
        logging.info("Starting new scenario")

        try:
            # Clean up any existing scenario first
            self._cleanup_existing_scenario()

            # Create container to hold simulation objects
            container, ret = fetch_sim_context_from_configs(request.yaml_config)

            if ret != 0 or container is None:
                error_msg = "Error: Failed to load scenario from YAML."
                return self._start_error(error_msg)

            self._bind_sim_objects_container(container)

            assert self.start_sim_result is not None
            ret = validate_play_sim_inputs(self.start_sim_result)
            if ret != 0:
                return self._start_error(
                    f"Error: Failed to validate simulation inputs: {ret}"
                )

            if self.cal_config is not None:
                # Calibration reuses the parsed SimulationObjectsContainer
                # directly in RunCalibration. It does not need the
                # simulation-only PlaySimContext/DB-result cleanup below.
                return self._start_calibration_success_reply()

            clear_error = self._clear_start_sim_results()
            if clear_error is not None:
                return clear_error

            prepare_error = self._prepare_play_sim_context_for_start()
            if prepare_error is not None:
                return prepare_error

            logging.info("Scenario loaded successfully from container")
            return self._start_success_reply()

        except Exception as e:  # pylint: disable=broad-exception-caught
            error_msg = f"Error: Failed to start scenario: {str(e)}"
            return self._start_error(error_msg)

    def GetScenarioStatus(  # noqa: N802
        self, request: ScenarioStatusRequest, context: grpc.ServicerContext
    ) -> ScenarioStatusReply:
        """Get current scenario status."""
        logging.info("Getting scenario status")

        response = ScenarioStatusReply()

        if self.start_sim_result is not None:
            response.scenario_loaded = True
            response.message = "Scenario loaded and ready"
            response.num_rus = (
                len(self.start_sim_result.ru_infos) if self.start_sim_result else 0
            )
            response.num_ues = (
                len(self.start_sim_result.ue_infos) if self.start_sim_result else 0
            )
            if self.cal_config is not None:
                response.total_batches = 0
                response.allocated_memory_blocks = len(self._cfr_allocations) + len(
                    self._cir_allocations
                )
                logging.info(
                    f"Scenario status: {response.num_rus} RUs, "
                    f"{response.num_ues} UEs, calibration mode"
                )
                return response

            if self.play_sim_ctx is None:
                response.scenario_loaded = False
                response.message = (
                    "Scenario state is incomplete: simulation context is missing."
                )
                logging.error(response.message)
                return response

            response.total_batches = self.play_sim_ctx.progress.tp.batches

            # Set temporal mode field
            if self.play_sim_ctx.progress.tp.slot_symbol_mode:
                response.slots_per_batch = self.play_sim_ctx.progress.tp.slots_per_batch
            else:
                response.time_steps_per_batch = (
                    self.play_sim_ctx.progress.tp.num_time_steps
                )

            response.allocated_memory_blocks = len(self._cfr_allocations) + len(
                self._cir_allocations
            )

            logging.info(
                f"Scenario status: {response.num_rus} RUs, {response.num_ues} UEs, "
                f"{len(self._cfr_allocations)} CFR + {len(self._cir_allocations)} CIR allocations"
            )
        else:
            response.scenario_loaded = False
            response.message = "No scenario loaded. Call Start to load a scenario."
            response.num_rus = 0
            response.num_ues = 0
            response.total_batches = 0
            response.allocated_memory_blocks = len(self._cfr_allocations) + len(
                self._cir_allocations
            )

            logging.info("No scenario currently loaded")

        return response

    def CancelSimulation(  # noqa: N802
        self,
        request: CancelSimulationRequest,
        context: grpc.ServicerContext,
    ) -> CancelSimulationReply:
        """Cancel any in-progress streaming operation.

        Sets the cancellation flag checked by RunFullSimulation,
        GetChannelImpulseResponse, and ExportResults. Also triggers
        SIM_STOP on the state machine for RunFullSimulation's loop.
        """
        reason = request.reason or "No reason provided"
        logging.info(f"CancelSimulation requested: {reason}")

        self._cancel_streaming()

        return CancelSimulationReply(
            success=True,
            message=f"Cancellation requested: {reason}",
        )

    def StreamLogs(  # noqa: N802
        self,
        request: StreamLogsRequest,
        context: grpc.ServicerContext,
    ) -> Generator[ServerLogMessage, None, None]:
        """Stream server log messages to the client in real time.

        The client subscribes and receives log lines as they are produced.
        The min_level field acts as a client-side filter (cannot go below
        the server's configured --log level).
        """
        if self._log_handler is None:
            logging.warning("StreamLogs called but no log handler is installed")
            return

        min_level_str = request.min_level.upper() if request.min_level else "INFO"
        min_level = getattr(logging, min_level_str, logging.INFO)
        logging.info(f"StreamLogs subscriber connected (min_level={min_level_str})")

        q = self._log_handler.add_subscriber()
        try:
            while context.is_active():
                try:
                    msg = q.get(timeout=0.5)
                    msg_level = getattr(logging, msg.level.upper(), 0)
                    if msg_level >= min_level:
                        yield msg
                except queue.Empty:
                    continue
        finally:
            self._log_handler.remove_subscriber(q)
            logging.info("StreamLogs subscriber disconnected")

    def _full_simulation_preflight_error(
        self,
    ) -> Optional[RunFullSimulationProgress]:
        """Return a full-simulation preflight error if the scenario cannot run."""
        # Full simulation requires play_sim_ctx, which is prepared during Start.
        if self.play_sim_ctx is None:
            # Calibration scenarios use RunCalibration and cannot run here.
            if self.cal_config is not None:
                error_msg = (
                    "Error: The loaded YAML scenario contains calibration "
                    "config. For a calibration run, please call "
                    "run_calibration. For a simulation run, please remove the "
                    "calibration config and call run_full_simulation."
                )
                logging.error(error_msg)
                return _grpc_sim_error(error_msg)

            error_msg = (
                "Error: No scenario loaded. Call Start to load a scenario first."
            )
            logging.error(error_msg)
            return _grpc_sim_error(error_msg)

        return None

    def _cancelled_full_simulation_progress(
        self,
        total_steps: int,
        start_time: float,
    ) -> Optional[RunFullSimulationProgress]:
        """Create cancellation progress if the active full simulation was cancelled."""
        if not self._cancel_event.is_set():
            return None

        assert self.play_sim_ctx is not None
        completed = self.play_sim_ctx.progress.completed_time_steps
        elapsed = time.time() - start_time
        logging.info(
            f"Simulation cancelled after {completed}/{total_steps} "
            f"time steps ({elapsed:.2f}s)"
        )
        return RunFullSimulationProgress(
            percent_complete=(
                (completed / total_steps * 100.0) if total_steps > 0 else 0.0
            ),
            time_steps_completed=completed,
            total_time_steps=total_steps,
            elapsed_seconds=elapsed,
            stage="cancelled",
            success=False,
            message=f"Simulation cancelled after {completed}/{total_steps} time steps",
        )

    def RunFullSimulation(  # noqa: N802
        self,
        request: RunFullSimulationRequest,
        context: grpc.ServicerContext,
    ) -> Generator[RunFullSimulationProgress, None, None]:
        """Run the full simulation loop (all batches, all time steps).

        Server-side streaming RPC: yields RunFullSimulationProgress messages
        to report percentage-based progress during the simulation.

        Uses iter_simulation_loop to drive the loop and yield progress after
        each time step when a percentage threshold or time interval is crossed.
        """
        logging.info("Running full simulation")

        # Check if scenario is loaded
        preflight_error = self._full_simulation_preflight_error()
        if preflight_error is not None:
            yield preflight_error
            return
        assert self.play_sim_ctx is not None  # Help mypy understand the type narrowing

        # Clear previous raytracing results (CIRs, CFRs, raypaths) to avoid duplicates on re-runs
        logging.info("Clearing previous raytracing results from database")
        ret = clear_raytracing_results(self.play_sim_ctx.db.db_settings)
        if ret != 0:
            logging.warning(
                f"Failed to clear raytracing results: {ret} (continuing anyway)"
            )

        # Reset simulation state for consecutive runs
        self.play_sim_ctx.ss.reset_time_idx()  # to deprecate once we deprecate SimulationState
        self.play_sim_ctx.progress.completed_time_steps = 0
        self._cancel_event.clear()
        logging.info("Simulation state reset for new run")

        total_steps = self.play_sim_ctx.progress.tp.num_time_steps
        start_time = time.time()

        try:
            logging.info(f"Starting simulation loop: {total_steps} time steps")
            self.play_sim_ctx.ss.consume(SimTrigger.SIM_PLAY)

            # Emit initial "started" message
            yield RunFullSimulationProgress(
                percent_complete=0.0,
                time_steps_completed=0,
                total_time_steps=total_steps,
                elapsed_seconds=0.0,
                stage="started",
                success=False,
                message=f"Simulation started: {total_steps} time steps",
            )

            last_reported_bucket = 0
            last_progress_time = start_time
            progress_time_interval = 10.0  # seconds between time-based updates

            for ret, completed, _total in iter_simulation_loop(self.play_sim_ctx):
                if ret != 0:
                    error_msg = f"Error: Simulation loop failed with code {ret}"
                    logging.error(error_msg)
                    yield _grpc_sim_error(
                        error_msg,
                        completed=completed,
                        total=total_steps,
                        elapsed=time.time() - start_time,
                    )
                    return

                pct = (completed / total_steps) * 100.0 if total_steps > 0 else 0.0
                now = time.time()

                # Hybrid reporting: yield when crossing a 10% threshold OR every 10 seconds
                bucket = int(pct // 10)
                crossed_bucket = bucket > last_reported_bucket
                time_elapsed = (now - last_progress_time) >= progress_time_interval

                if crossed_bucket or time_elapsed:
                    last_reported_bucket = bucket
                    last_progress_time = now
                    yield RunFullSimulationProgress(
                        percent_complete=pct,
                        time_steps_completed=completed,
                        total_time_steps=total_steps,
                        elapsed_seconds=now - start_time,
                        stage="running",
                        success=False,
                        message=f"Running: {completed}/{total_steps} time steps ({pct:.1f}%)",
                    )

            # Check if the loop exited due to cancellation
            cancellation_progress = self._cancelled_full_simulation_progress(
                total_steps=total_steps,
                start_time=start_time,
            )
            if cancellation_progress is not None:
                yield cancellation_progress
                return

            # Finalize simulation (write final results to DB)
            logging.info("Finalizing simulation and writing results to DB")
            ret = finalize_simulation(self.play_sim_ctx)
            if ret != 0:
                error_msg = f"Error: Simulation finalization failed with code {ret}"
                logging.error(error_msg)
                yield _grpc_sim_error(
                    error_msg,
                    completed=total_steps,
                    total=total_steps,
                    elapsed=time.time() - start_time,
                )
                return

            elapsed = time.time() - start_time
            logging.info(
                f"Full simulation completed: {total_steps} time steps in {elapsed:.2f} seconds"
            )

            # Final completion message
            yield RunFullSimulationProgress(
                percent_complete=100.0,
                time_steps_completed=total_steps,
                total_time_steps=total_steps,
                elapsed_seconds=elapsed,
                stage="completed",
                success=True,
                message=(
                    "Full simulation completed successfully: "
                    f"{total_steps} time steps in {elapsed:.2f} seconds"
                ),
            )

        except Exception as e:  # pylint: disable=broad-exception-caught
            error_msg = f"Error: Simulation failed with exception: {str(e)}"
            logging.error(error_msg)
            completed = (
                self.play_sim_ctx.progress.completed_time_steps
                if self.play_sim_ctx
                else 0
            )
            yield _grpc_sim_error(
                error_msg,
                completed=completed,
                total=total_steps,
                elapsed=time.time() - start_time,
            )
            return
        finally:
            # Trim the allocator caches, not the live scenario: the loaded
            # PlaySimContext and its solver survive this (the run is re-playable)
            # and only unused cached blocks go back to the driver. Without this a
            # simulation's cache makes the next calibration derive its ray-slot
            # budget from a GPU that looks smaller than it is.
            release_torch_cupy_cached_device_memory("Simulation teardown")

    def RunCalibration(  # noqa: N802
        self,
        request: RunCalibrationRequest,
        context: grpc.ServicerContext,
    ) -> Generator[RunCalibrationProgress, None, None]:
        """Run calibration setup and stream coarse progress updates."""
        logging.info("Running calibration")

        if self.sim_objects_container is None or self.start_sim_result is None:
            error_msg = (
                "Error: No scenario loaded. Call Start to load a calibration "
                "scenario first."
            )
            logging.error(error_msg)
            yield _grpc_calibration_error(error_msg)
            return

        if self.cal_config is None:
            error_msg = (
                "Error: The loaded YAML scenario does not contain "
                "calibration config. For a simulation run, please call "
                "RunFullSimulation. For a calibration run, please add the "
                "calibration config and call RunCalibration."
            )
            logging.error(error_msg)
            yield _grpc_calibration_error(error_msg)
            return

        start_time = time.time()
        try:
            for event in run_calibration_progress_steps(self.sim_objects_container):
                elapsed = time.time() - start_time
                yield RunCalibrationProgress(
                    percent_complete=event.percent_complete,
                    elapsed_seconds=elapsed,
                    stage=event.stage,
                    success=event.success,
                    message=event.message,
                )
                if event.stage == "error":
                    return
        except Exception as e:  # pylint: disable=broad-exception-caught
            error_msg = f"Error: Calibration failed with exception: {str(e)}"
            logging.error(error_msg)
            yield _grpc_calibration_error(
                error_msg,
                elapsed=time.time() - start_time,
            )
            return

    def _check_scenario_loaded(self, context: grpc.ServicerContext) -> None:
        """Check if scenario is loaded and return error if not."""
        if self.play_sim_ctx is None or self.start_sim_result is None:
            error_msg = (
                "Error: No scenario loaded. Please call Start to load a scenario first."
            )
            logging.error(error_msg)
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, error_msg)

    def GetRUPositions(  # noqa: N802
        self, request: RUPositionRequest, context: grpc.ServicerContext
    ) -> RUPositionReply:
        """Get RU positions (static infrastructure)."""
        logging.info("Getting RU positions")

        # Check if scenario is loaded
        self._check_scenario_loaded(context)
        assert self.start_sim_result is not None

        # Get RU positions
        positions_data = self._get_ru_positions()

        # Create response
        response = RUPositionReply()

        # Convert numpy array to Position3D messages
        num_positions = positions_data.shape[0]

        for i in range(num_positions):
            pos = response.positions.add()  # Add a new Position3D message
            pos.x = float(positions_data[i][0])
            pos.y = float(positions_data[i][1])
            pos.z = float(positions_data[i][2])

        response.count = num_positions

        logging.info(f"GetRUPositions completed, returned {num_positions} positions")
        return response

    # pylint: disable-next=too-many-return-statements
    def GetUEPositions(  # noqa: C901,N802
        self, request: UEPositionRequest, context: grpc.ServicerContext
    ) -> UEPositionReply:
        """Get UE positions for a specific batch and temporal index."""
        # Check if scenario is loaded
        self._check_scenario_loaded(context)
        assert self.play_sim_ctx is not None
        assert self.start_sim_result is not None
        assert self.play_sim_ctx.progress.tp is not None

        # Determine which temporal index field is set
        temporal_field = request.WhichOneof("temporal_index")
        if temporal_field is None:
            error_msg = (
                "Error: No temporal index provided "
                "(must set either slot_index or time_step_index)"
            )
            logging.error(error_msg)
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, error_msg)
            return UEPositionReply()

        # Validate temporal mode consistency
        is_slot_mode_request = temporal_field == "slot_index"
        if is_slot_mode_request != self.play_sim_ctx.progress.tp.slot_symbol_mode:
            if is_slot_mode_request:
                error_msg = (
                    "Error: Scenario is configured for Duration/Interval mode (Mode 2), "
                    "but request uses slot_index (Mode 1). Use time_step_index instead."
                )
            else:
                error_msg = (
                    "Error: Scenario is configured for Slot/Symbols mode (Mode 1), "
                    "but request uses time_step_index (Mode 2). Use slot_index instead."
                )
            logging.error(error_msg)
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, error_msg)
            return UEPositionReply()

        # Extract and validate temporal index
        if temporal_field == "slot_index":
            temporal_idx = request.slot_index
            mode_name = "slot"
            # Validate slot_index against slots_per_batch
            if temporal_idx >= self.play_sim_ctx.progress.tp.slots_per_batch:
                error_msg = (
                    f"Error: Invalid slot index {temporal_idx}. Totally "
                    f"{self.play_sim_ctx.progress.tp.slots_per_batch} "
                    "slots defined in the scenario."
                )
                logging.error(error_msg)
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, error_msg)
                return UEPositionReply()
        else:  # temporal_field == 'time_step_index'
            temporal_idx = request.time_step_index
            mode_name = "time_step"
            # Validate time_step_index against total time steps
            if (
                temporal_idx
                >= self.play_sim_ctx.progress.tp.num_time_steps
                // self.play_sim_ctx.progress.tp.batches
            ):
                total_time_steps = (
                    self.play_sim_ctx.progress.tp.num_time_steps
                    // self.play_sim_ctx.progress.tp.batches
                )
                error_msg = (
                    f"Error: Invalid time step index {temporal_idx}. Totally "
                    f"{total_time_steps} time steps defined in the scenario."
                )
                logging.error(error_msg)
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, error_msg)
                return UEPositionReply()

        logging.info(
            f"Getting UE positions for batch {request.batch_index}, {mode_name} {temporal_idx}"
        )

        # Validate batch index
        if request.batch_index >= self.play_sim_ctx.progress.tp.batches:
            error_msg = (
                f"Error: Invalid batch index {request.batch_index}. Totally "
                f"{self.play_sim_ctx.progress.tp.batches} batches defined "
                "in the scenario."
            )
            logging.error(error_msg)
            response = UEPositionReply()
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, error_msg)
            return response

        # Get UE positions using temporal index
        if not self.mobility_state:
            error_msg = (
                "Error: No mobility state. Please call Start to load a scenario first."
            )
            logging.error(error_msg)
            context.abort(grpc.StatusCode.INTERNAL, error_msg)
            return UEPositionReply()
        try:
            positions_data = self._get_ue_positions(
                request.batch_index, temporal_idx, self.mobility_state.mobility_users
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Error getting UE positions: {e}")
            context.abort(grpc.StatusCode.INTERNAL, f"Internal server error: {str(e)}")

        # Create response
        response = UEPositionReply()

        # Convert numpy array to Position3D messages
        num_positions = positions_data.shape[0]

        for i in range(num_positions):
            pos = response.positions.add()  # Add a new Position3D message
            pos.x = float(positions_data[i][0])
            pos.y = float(positions_data[i][1])
            pos.z = float(positions_data[i][2])

        response.count = num_positions

        logging.info(f"GetUEPositions completed, returned {num_positions} positions")
        return response

    # pylint: disable-next=too-many-branches
    def AllocateChannelMatrixMemory(  # noqa: C901,N802
        self, request: ChannelMatrixAllocRequest, context: grpc.ServicerContext
    ) -> ChannelMatrixAllocReply:
        """Allocate GPU memory for channel matrix and return IPC handle."""
        logging.info("Allocating channel matrix memory")
        logging.info(f"RU indices: {list(request.ru_indices)}")
        ue_indices_per_ru = [list(ue_list.values) for ue_list in request.ue_indices]
        logging.info(f"UE indices per RU: {ue_indices_per_ru}")
        logging.info(f"Full antenna pairs: {request.is_full_antenna_pair}")

        # Check if scenario is loaded
        self._check_scenario_loaded(context)
        assert self.play_sim_ctx is not None
        assert self.start_sim_result is not None
        assert self.play_sim_ctx.progress.tp is not None

        # Validate indices
        max_ru_idx = len(self.start_sim_result.ru_infos)
        max_ue_idx = len(self.start_sim_result.ue_infos)

        for ru_idx in request.ru_indices:
            if ru_idx >= max_ru_idx:
                error_msg = (
                    f"Error: Invalid RU index {ru_idx}. Totally {max_ru_idx} "
                    "RUs defined in the scenario."
                )
                logging.error(error_msg)
                response = ChannelMatrixAllocReply()
                response.success = False
                response.message = error_msg
                return response

        for i, ue_list in enumerate(request.ue_indices):
            for ue_idx in ue_list.values:
                if ue_idx >= max_ue_idx:
                    error_msg = (
                        f"Error: Invalid UE index {ue_idx} for RU "
                        f"{request.ru_indices[i]}. Totally {max_ue_idx} "
                        "UEs defined in the scenario."
                    )
                    logging.error(error_msg)
                    response = ChannelMatrixAllocReply()
                    response.success = False
                    response.message = error_msg
                    return response

        try:
            # Calculate matrix dimensions based on parameters
            num_rus = len(request.ru_indices)

            fft_size = self.start_sim_result.ru_infos[0].fft_size
            symbols = self.play_sim_ctx.progress.tp.samples_per_slot

            # Lists to store all allocated memory information
            all_ipc_handles = []
            all_shapes = []
            all_allocation_keys = []
            total_memory_allocated = 0

            # Allocate one memory block per RU
            for i, ru_idx in enumerate(request.ru_indices):
                # Get the number of UEs for this specific RU
                num_ues_for_this_ru = len(request.ue_indices[i].values)
                ru = self.start_sim_result.ru_infos[ru_idx]
                if request.is_full_antenna_pair:
                    ru_ant = len(ru.loc_antenna)
                else:
                    ru_ant = 1
                if ru.dual_polarized_antenna:
                    ru_ant *= 2

                ue = self.start_sim_result.ue_infos[0]
                if request.is_full_antenna_pair:
                    ue_ant = len(ue.loc_antenna)
                else:
                    ue_ant = 1
                if ue.dual_polarized_antenna:
                    ue_ant *= 2

                # Channel matrix dimensions as numpy-style shape
                shape = (num_ues_for_this_ru, symbols, fft_size, ue_ant, ru_ant)
                total_elements = int(np.prod(shape))

                logging.info(
                    f"Allocating channel matrix for RU {ru_idx}, shape: {shape}"
                )
                logging.info(f"Total elements: {total_elements}")

                # Calculate memory size needed (complex64 = 8 bytes per element)
                memory_size = (
                    total_elements * 8
                )  # complex64 = float32 + float32 = 4 + 4 bytes

                # Allocate GPU memory for this RU
                device_ptr = cp.cuda.runtime.malloc(memory_size)

                logging.info(
                    f"Allocated GPU memory for RU {ru_idx}: {memory_size} bytes "
                    f"at device pointer: 0x{device_ptr:x}"
                )

                if self.transport_mode == LOCAL_IPC:
                    ipc_handle = cp.cuda.runtime.ipcGetMemHandle(device_ptr)
                    handle_key = bytes(ipc_handle).hex()
                else:
                    ipc_handle = None
                    handle_key = f"remote_{ru_idx}_{device_ptr:x}"

                self._cfr_allocations[handle_key] = CFRAllocation(
                    device_ptr=device_ptr,
                    memory_size=memory_size,
                    shape=shape,
                    ru_idx=ru_idx,
                    ue_indices=list(request.ue_indices[i].values),
                    is_full_antenna_pair=request.is_full_antenna_pair,
                )

                all_ipc_handles.append(
                    bytes(ipc_handle) if ipc_handle is not None else b""
                )
                all_shapes.append(shape)
                all_allocation_keys.append(handle_key)
                total_memory_allocated += memory_size

            response = ChannelMatrixAllocReply()
            response.success = True
            total_ues = sum(len(ue_list.values) for ue_list in request.ue_indices)
            response.message = (
                f"Allocated {len(all_ipc_handles)} memory blocks for "
                f"{num_rus} RUs with total {total_ues} UE connections "
                f"(total: {total_memory_allocated} bytes)"
            )
            response.transport_mode = self.transport_mode
            for key in all_allocation_keys:
                response.allocation_keys.append(key)

            for ipc_handle in all_ipc_handles:
                response.ipc_handles.append(ipc_handle)

            for shape in all_shapes:
                shape_proto = response.shapes.add()
                for dim in shape:
                    shape_proto.dimensions.append(dim)
                shape_proto.total_elements = int(np.prod(shape))
                shape_proto.dtype = "complex64"
                response.buffer_sizes.append(int(np.prod(shape)) * 8)

            logging.info(
                f"Memory allocation successful for {len(all_ipc_handles)} RUs, "
                f"total memory: {total_memory_allocated} bytes"
            )
            return response

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Error allocating channel matrix memory: {e}")
            response = ChannelMatrixAllocReply()
            response.success = False
            response.message = f"Memory allocation failed: {str(e)}"
            return response

    def DeallocateChannelMatrixMemory(  # noqa: N802
        self, request: ChannelMatrixDeallocRequest, context: grpc.ServicerContext
    ) -> StatusReply:
        """Deallocate GPU memory for channel matrix."""
        logging.info("Deallocating channel matrix memory")

        try:
            # Deallocate all memory blocks in the list
            total_freed = 0
            freed_count = 0
            errors = []

            for ipc_handle in request.ipc_handles:
                handle_key = bytes(ipc_handle).hex()

                if handle_key in self._cfr_allocations:
                    # Get the allocation info before removing it
                    alloc = self._cfr_allocations[handle_key]

                    # Explicitly free GPU memory using CUDA runtime API
                    try:
                        # Free the GPU memory directly using CUDA runtime
                        cp.cuda.runtime.free(alloc.device_ptr)

                        # Remove reference from our tracking
                        del self._cfr_allocations[handle_key]

                        total_freed += alloc.memory_size
                        freed_count += 1

                        logging.info(
                            f"GPU memory freed for RU {alloc.ru_idx}: "
                            f"{alloc.memory_size} bytes at 0x{alloc.device_ptr:x}, "
                            f"handle: {handle_key[:16]}..."
                        )

                    # Keep freeing remaining handles even if one CUDA free fails.
                    # pylint: disable-next=broad-exception-caught
                    except Exception as free_error:
                        error_msg = (
                            f"Error: Error freeing memory for RU {alloc.ru_idx}: "
                            f"{free_error}"
                        )
                        logging.error(error_msg)
                        errors.append(error_msg)

                        # Still remove from tracking even if cleanup failed
                        if handle_key in self._cfr_allocations:
                            del self._cfr_allocations[handle_key]
                else:
                    error_msg = f"Error: Memory handle not found: {handle_key[:16]}..."
                    logging.warning(error_msg)
                    errors.append(error_msg)

            # Prepare response
            response = StatusReply()

            if freed_count > 0:
                response.success = True
                if errors:
                    response.message = (
                        f"Deallocated {freed_count} memory blocks "
                        f"({total_freed} bytes) with {len(errors)} errors: "
                        f"{'; '.join(errors)}"
                    )
                else:
                    response.message = (
                        f"Successfully deallocated {freed_count} memory blocks "
                        f"({total_freed} bytes)"
                    )
                logging.info(response.message)
            else:
                response.success = False
                response.message = (
                    "Failed to deallocate any memory blocks. Errors: "
                    f"{'; '.join(errors)}"
                )
                logging.error(response.message)

            return response

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Error deallocating memory: {e}")
            response = StatusReply()
            response.success = False
            response.message = f"Deallocation failed: {str(e)}"
            return response

    # pylint: disable-next=too-many-return-statements,too-many-branches,too-many-statements
    def GetChannelMatrix(  # noqa: C901,N802
        self, request: ChannelMatrixRequest, context: grpc.ServicerContext
    ) -> ChannelMatrixReply:
        """Compute channel matrix into pre-allocated GPU memory."""
        assert self.play_sim_ctx is not None
        assert self.start_sim_result is not None
        assert self.play_sim_ctx.progress.tp is not None

        # Determine which temporal index field is set
        temporal_field = request.WhichOneof("temporal_index")
        if temporal_field is None:
            error_msg = (
                "Error: No temporal index provided "
                "(must set either slot_index or time_step_index)"
            )
            logging.error(error_msg)
            response = ChannelMatrixReply()
            response.success = False
            response.message = error_msg
            return response

        # Validate temporal mode consistency (check before branching)
        is_slot_mode_request = temporal_field == "slot_index"
        if is_slot_mode_request != self.play_sim_ctx.progress.tp.slot_symbol_mode:
            if is_slot_mode_request:
                error_msg = (
                    "Error: Scenario is configured for Duration/Interval mode (Mode 2), "
                    "but request uses slot_index (Mode 1). Use time_step_index instead."
                )
            else:
                error_msg = (
                    "Error: Scenario is configured for Slot/Symbols mode (Mode 1), "
                    "but request uses time_step_index (Mode 2). Use slot_index instead."
                )
            logging.error(error_msg)
            response = ChannelMatrixReply()
            response.success = False
            response.message = error_msg
            return response

        # Extract and validate temporal index
        if temporal_field == "slot_index":
            temporal_idx = request.slot_index
            mode_name = "slot"
            # Validate slot_index against slots_per_batch
            if temporal_idx >= self.play_sim_ctx.progress.tp.slots_per_batch:
                error_msg = (
                    f"Error: Invalid slot index {temporal_idx}. Totally "
                    f"{self.play_sim_ctx.progress.tp.slots_per_batch} "
                    "slots defined in the scenario."
                )
                logging.error(error_msg)
                response = ChannelMatrixReply()
                response.success = False
                response.message = error_msg
                return response
        else:  # temporal_field == 'time_step_index'
            temporal_idx = request.time_step_index
            mode_name = "time_step"
            # Validate time_step_index against total time steps
            if (
                temporal_idx
                >= self.play_sim_ctx.progress.tp.num_time_steps
                // self.play_sim_ctx.progress.tp.batches
            ):
                total_time_steps = (
                    self.play_sim_ctx.progress.tp.num_time_steps
                    // self.play_sim_ctx.progress.tp.batches
                )
                error_msg = (
                    f"Error: Invalid time step index {temporal_idx}. Totally "
                    f"{total_time_steps} time steps defined in the scenario."
                )
                logging.error(error_msg)
                response = ChannelMatrixReply()
                response.success = False
                response.message = error_msg
                return response

        logging.info(f"Computing channel matrix for {mode_name} {temporal_idx}")
        logging.info(f"RU indices: {list(request.ru_indices)}")
        ue_indices_per_ru = [list(ue_list.values) for ue_list in request.ue_indices]
        logging.info(f"UE indices per RU: {ue_indices_per_ru}")
        logging.info(f"Full antenna pairs: {request.is_full_antenna_pair}")
        logging.info(f"Using {len(request.ipc_handles)} pre-allocated memory blocks")

        # Validate indices and parameters
        max_ru_idx = len(self.start_sim_result.ru_infos)
        max_ue_idx = len(self.start_sim_result.ue_infos)

        for ru_idx in request.ru_indices:
            if ru_idx >= max_ru_idx:
                error_msg = (
                    f"Error: Invalid RU index {ru_idx}. Totally {max_ru_idx} "
                    "RUs defined in the scenario."
                )
                logging.error(error_msg)
                response = ChannelMatrixReply()
                response.success = False
                response.message = error_msg
                return response

        for i, ue_list in enumerate(request.ue_indices):
            for ue_idx in ue_list.values:
                if ue_idx >= max_ue_idx:
                    error_msg = (
                        f"Error: Invalid UE index {ue_idx} for RU "
                        f"{request.ru_indices[i]}. Totally {max_ue_idx} "
                        "UEs defined in the scenario."
                    )
                    logging.error(error_msg)
                    response = ChannelMatrixReply()
                    response.success = False
                    response.message = error_msg
                    return response

        if request.batch_index >= self.play_sim_ctx.progress.tp.batches:
            error_msg = (
                f"Error: Invalid batch index {request.batch_index}. Totally "
                f"{self.play_sim_ctx.progress.tp.batches} batches defined "
                "in the scenario."
            )
            logging.error(error_msg)
            response = ChannelMatrixReply()
            response.success = False
            response.message = error_msg
            return response

        try:
            device_ptrs = []
            d_tau_mins_ptrs = []
            matched_allocs: list[CFRAllocation] = []

            if self.transport_mode != LOCAL_IPC:
                for i, ru_idx_req in enumerate(request.ru_indices):
                    found = None
                    for alloc in self._cfr_allocations.values():
                        if alloc.ru_idx == ru_idx_req:
                            found = alloc
                            break
                    if found is None:
                        raise ValueError(
                            f"Pre-allocated memory not found for RU {ru_idx_req}"
                        )
                    device_ptrs.append(found.device_ptr)
                    d_tau_mins_ptrs.append(0)
                    matched_allocs.append(found)
            else:
                for i, ipc_handle in enumerate(request.ipc_handles):
                    handle_key = bytes(ipc_handle).hex()
                    if handle_key not in self._cfr_allocations:
                        raise ValueError(
                            f"Pre-allocated memory not found for handle {i}: {handle_key[:16]}..."
                        )
                    alloc = self._cfr_allocations[handle_key]
                    device_ptrs.append(alloc.device_ptr)
                    d_tau_mins_ptrs.append(0)
                    matched_allocs.append(alloc)

            start_time = time.time()

            ret = self._get_channel_matrix(
                request.batch_index,
                temporal_idx,
                request.ru_indices,
                ue_indices_per_ru,
                request.is_full_antenna_pair,
                device_ptrs,
                d_tau_mins_ptrs,
            )

            processing_time = (time.time() - start_time) * 1000  # ms

            if ret != 0:
                error_msg = f"channel matrix computation failed (code {ret})"
                logging.error(error_msg)
                response = ChannelMatrixReply()
                response.processing_time_ms = processing_time
                response.success = False
                response.message = error_msg
                return response

            response = ChannelMatrixReply()
            response.processing_time_ms = processing_time
            response.success = True
            total_ues = sum(len(ue_list.values) for ue_list in request.ue_indices)
            response.message = (
                f"Channel matrix computed into {len(device_ptrs)} "
                f"pre-allocated memory blocks for {len(request.ru_indices)} RUs "
                f"with total {total_ues} UE connections"
            )

            for alloc in matched_allocs:
                shape_proto = response.shape.add()
                for dim in alloc.shape:
                    shape_proto.dimensions.append(dim)
                shape_proto.total_elements = int(np.prod(alloc.shape))
                shape_proto.dtype = "complex64"

            logging.info(
                f"GetChannelMatrix completed in {processing_time:.2f}ms for "
                f"{len(device_ptrs)} RU memory blocks"
            )
            return response

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Error computing channel matrix: {e}")
            response = ChannelMatrixReply()
            response.processing_time_ms = 0
            response.success = False
            response.message = f"Channel matrix computation failed: {str(e)}"
            return response

    def _dealloc_cir_results_memory(
        self, rt_config: RTConfig, multi_ts_result: MultiTimeStepCIRResult
    ) -> int:
        """Deallocate GPU memory for CIR results."""
        if not self.play_sim_ctx:
            logging.error("Unexpected error: play_sim_ctx not initialized")
            return -1
        try:
            self.play_sim_ctx.runtime.solver.deallocate_device_mem_for_results(
                rt_config, IPtrVec([]), IPtrVec([]), multi_ts_result
            )
            return 0
        except Exception as da_err:  # pylint: disable=broad-exception-caught
            logging.error(f"CIR results memory deallocation failed: {da_err}")
            return -1

    # pylint: disable-next=R0914,R0911,R0912,R0915
    def AllocateCIRResultsMemory(  # noqa: C901,N802
        self, request: CIRResultsAllocRequest, context: grpc.ServicerContext
    ) -> CIRResultsAllocReply:
        """Allocate GPU memory for CIR results (batch style).

        Allocates GPU memory for all time steps. Each time step can have
        different RU/UE configurations (variable sizes per time step).
        """
        # Parse per-time-step RU/UE indices from request
        num_time_steps = len(request.ru_indices_per_ts)
        if num_time_steps == 0:
            return CIRResultsAllocReply(
                success=False,
                message="Error: No time steps specified (ru_indices_per_ts is empty)",
            )

        # Parse the nested protobuf structure
        ru_indices_per_ts: List[List[int]] = []
        ue_indices_per_ts: List[List[List[int]]] = []

        for ts_idx, ru_list in enumerate(request.ru_indices_per_ts):
            ru_indices_per_ts.append(list(ru_list.values))

        for ts_idx, ue_list_list in enumerate(request.ue_indices_per_ts):
            ts_ue_indices = []
            for ue_list in ue_list_list.lists:
                ts_ue_indices.append(list(ue_list.values))
            ue_indices_per_ts.append(ts_ue_indices)

        if len(ue_indices_per_ts) != num_time_steps:
            return CIRResultsAllocReply(
                success=False,
                message=(
                    f"Error: ru_indices_per_ts has {num_time_steps} time steps "
                    f"but ue_indices_per_ts has {len(ue_indices_per_ts)}"
                ),
            )

        logging.info(
            f"Allocating CIR batch memory for {num_time_steps} time steps (variable config)"
        )
        for ts_idx in range(num_time_steps):
            logging.info(
                f"  Time step {ts_idx}: RUs={ru_indices_per_ts[ts_idx]}, "
                f"UEs per RU={ue_indices_per_ts[ts_idx]}"
            )
        logging.info(f"Full antenna pairs: {request.is_full_antenna_pair}")

        assert self.play_sim_ctx is not None
        assert self.start_sim_result is not None
        assert self.play_sim_ctx.progress.tp is not None
        assert self.play_sim_ctx.runtime.solver is not None
        assert self.start_sim_result.rt_config is not None

        # Validate indices for all time steps
        max_ru_idx = len(self.start_sim_result.ru_infos)
        max_ue_idx = len(self.start_sim_result.ue_infos)

        for ts_idx in range(num_time_steps):
            ru_list = ru_indices_per_ts[ts_idx]
            ue_list_per_ru = ue_indices_per_ts[ts_idx]

            for ru_idx in ru_list:
                if ru_idx >= max_ru_idx:
                    error_msg = (
                        f"Error: Invalid RU index {ru_idx} at time step {ts_idx}. "
                        f"Max RU index is {max_ru_idx - 1}."
                    )
                    logging.error(error_msg)
                    return CIRResultsAllocReply(success=False, message=error_msg)

            for ru_pos, ue_list in enumerate(ue_list_per_ru):
                for ue_idx in ue_list:
                    if ue_idx >= max_ue_idx:
                        ru_idx = ru_list[ru_pos] if ru_pos < len(ru_list) else -1
                        error_msg = (
                            f"Error: Invalid UE index {ue_idx} for RU {ru_idx} "
                            f"at time step {ts_idx}. "
                            f"Max UE index is {max_ue_idx - 1}."
                        )
                        logging.error(error_msg)
                        return CIRResultsAllocReply(success=False, message=error_msg)

        try:
            symbols = self.play_sim_ctx.progress.tp.samples_per_slot

            _, write_cirs_to_db, write_raypaths_to_db = _extract_opt_in_tables(
                self.start_sim_result.opt_in_db_tables
            )
            rt_config_copy = _rt_config_for_cir_allocation(
                self.start_sim_result.rt_config,
                write_cir_angles=request.write_cir_angles,
                is_full_antenna_pair=request.is_full_antenna_pair,
                copy_ray_paths_to_host=_should_emsolver_copy_ray_paths_to_host(
                    write_cirs_to_db, write_raypaths_to_db
                ),
            )
            ucx_active = self.ucx_transport is not None
            host_resident_allowed, host_resident_note = _host_resident_grant_for(
                request.allow_host_resident_results,
                self.transport_mode,
                ucx_active,
            )

            # Prepare output vectors for EM library
            d_cfrs = IPtrVec([])
            d_tau_mins = IPtrVec([])
            multi_ts_result = MultiTimeStepCIRResult()

            # Single EM call with per-time-step RU/UE indices
            logging.info(
                f"Calling EM library to allocate CIR memory for {num_time_steps} time steps"
            )

            try:
                ret = self.play_sim_ctx.runtime.solver.allocate_device_mem_for_results(
                    TXInfoVec(self.start_sim_result.ru_infos),
                    RXInfoVec(self.start_sim_result.ue_infos),
                    U32VecVec(ru_indices_per_ts),  # Per-time-step RU indices (2D)
                    U32Vec3D(ue_indices_per_ts),  # Per-time-step UE indices (3D)
                    rt_config_copy,
                    symbols,
                    d_cfrs,
                    d_tau_mins,
                    multi_ts_result,
                    num_time_steps,
                    # Host residency is its own argument; the allocator flag
                    # only picks the allocator. Host-resident placement needs
                    # the stream-ordered one; every other case keeps
                    # cudaMalloc, the memory CUDA memory handles export.
                    use_async_alloc=host_resident_allowed,
                    allow_host_resident_results=host_resident_allowed,
                )
            except Exception as e:  # pylint: disable=broad-exception-caught
                error_msg = f"Exception in allocate_device_mem_for_results: {str(e)}"
                logging.error(error_msg)
                return CIRResultsAllocReply(
                    success=False, message=f"Error: {error_msg}"
                )

            if ret != 0:
                error_msg = (
                    f"Error: EM library CIR allocation failed with code {ret}. "
                    "The server log names the cause; a reservation that does "
                    "not fit the device next to the working set is refused "
                    "before any memory is granted. Levers: fewer receivers, "
                    "time steps or symbols per allocation, a smaller path cap "
                    "per antenna pair, write_cir_angles false"
                )
                if _host_resident_grant_for(True, self.transport_mode, ucx_active)[0]:
                    error_msg += (
                        ", or allow_host_resident_results true to accept "
                        "host-resident results instead of the refusal"
                    )
                logging.error(error_msg)
                return CIRResultsAllocReply(success=False, message=error_msg)

            logging.info(
                f"EM library allocated batch: {multi_ts_result.num_time_steps} time steps, "
                f"{_cir_allocation_size_bytes(multi_ts_result)} bytes"
            )
            host_resident = host_resident_allowed and _results_are_host_resident(
                multi_ts_result
            )
            if host_resident_allowed and not host_resident:
                # The library took the option and still granted device
                # memory: the reservation fit the device next to the working
                # set, so there was nothing to host-back.
                host_resident_note = (
                    "option had no effect on this allocation: the reservation "
                    "was admitted to the device"
                )
            placement = "host-resident" if host_resident else "device-resident"
            note = f"; {host_resident_note}" if host_resident_note else ""
            logging.info(
                f"CIR result buffers are {placement} "
                f"(allow_host_resident_results="
                f"{request.allow_host_resident_results}, transport "
                f"{self._transport_name()}{note})"
            )

            match _has_cir_angles(multi_ts_result):
                case Success(value=has_angles):
                    pass
                case _:
                    err_msg = "Unexpected error in checking CIR angle allocation"
                    logging.error(err_msg)
                    if (
                        self._dealloc_cir_results_memory(
                            rt_config_copy, multi_ts_result
                        )
                        != 0
                    ):
                        err_msg += " and CIR results memory deallocation failed"
                    return CIRResultsAllocReply(success=False, message=err_msg)

            if has_angles != request.write_cir_angles:
                error_msg = (
                    "CIR angle allocation mismatch: requested write_cir_angles="
                    f"{request.write_cir_angles} but allocated has_angles={has_angles}"
                )
                logging.error(error_msg)
                if (
                    self._dealloc_cir_results_memory(rt_config_copy, multi_ts_result)
                    != 0
                ):
                    error_msg += " and CIR results memory deallocation failed"
                return CIRResultsAllocReply(success=False, message=error_msg)

            if self.transport_mode == LOCAL_IPC:
                values_ipc_handle = bytes(
                    cp.cuda.runtime.ipcGetMemHandle(
                        multi_ts_result.get_values_buffer_ptr()
                    )
                )
                delays_ipc_handle = bytes(
                    cp.cuda.runtime.ipcGetMemHandle(
                        multi_ts_result.get_delays_buffer_ptr()
                    )
                )
                if has_angles:
                    angles_of_departure_ipc_handle = bytes(
                        cp.cuda.runtime.ipcGetMemHandle(
                            multi_ts_result.get_angles_of_departure_buffer_ptr()
                        )
                    )
                    angles_of_arrival_ipc_handle = bytes(
                        cp.cuda.runtime.ipcGetMemHandle(
                            multi_ts_result.get_angles_of_arrival_buffer_ptr()
                        )
                    )
                else:
                    angles_of_departure_ipc_handle = b""
                    angles_of_arrival_ipc_handle = b""
                buffer_handle_key = values_ipc_handle.hex()
            else:
                values_ipc_handle = b""
                delays_ipc_handle = b""
                angles_of_departure_ipc_handle = b""
                angles_of_arrival_ipc_handle = b""
                buffer_handle_key = (
                    f"remote_cir_{multi_ts_result.get_values_buffer_ptr():x}"
                )

            allocation = CIRBatchAllocation(
                multi_ts_result=multi_ts_result,
                ru_indices_per_ts=ru_indices_per_ts,
                ue_indices_per_ts=ue_indices_per_ts,
                is_full_antenna_pair=request.is_full_antenna_pair,
                rt_config_copy=rt_config_copy,
                values_ipc_handle=values_ipc_handle,
                delays_ipc_handle=delays_ipc_handle,
                angles_of_departure_ipc_handle=angles_of_departure_ipc_handle,
                angles_of_arrival_ipc_handle=angles_of_arrival_ipc_handle,
            )
            self._cir_allocations[buffer_handle_key] = allocation

            # Create response using data from multi_ts_result
            response = CIRResultsAllocReply()
            response.success = True
            total_bytes = (
                allocation.total_values_bytes
                + allocation.total_delays_bytes
                + allocation.total_angles_of_departure_bytes
                + allocation.total_angles_of_arrival_bytes
            )
            response.host_resident = host_resident
            # A request that did not ask for the option reads exactly the
            # message it read before; the placement is added only for the
            # request that asked.
            message = (
                f"Allocated CIR batch memory for {num_time_steps} time steps "
                f"(total: {total_bytes} bytes)"
            )
            if request.allow_host_resident_results:
                message += f"; results are {placement}{note}"
            response.message = message

            # Single IPC handles for the buffer
            response.values_ipc_handle = values_ipc_handle
            response.delays_ipc_handle = delays_ipc_handle
            response.angles_of_departure_ipc_handle = angles_of_departure_ipc_handle
            response.angles_of_arrival_ipc_handle = angles_of_arrival_ipc_handle

            # Angle buffers are stored by the solver as float2* (one entry per
            # delay element), but are exposed to Python/client consumers as
            # float32[..., 2] arrays where the final axis is
            # [azimuth, zenith]. Convert offsets from float2 elements to
            # float32 scalar elements accordingly.
            angle_components_per_entry = 2

            def angle_scalar_offset(float2_element_offset: int) -> int:
                return int(float2_element_offset) * angle_components_per_entry

            # Per-time-step shapes (built from CIRResult objects in multi_ts_result)
            for ts_idx in range(num_time_steps):
                values_shape_list = response.values_shapes_per_ts.add()
                delays_shape_list = response.delays_shapes_per_ts.add()
                if has_angles:
                    angles_of_departure_shape_list = (
                        response.angles_of_departure_shapes_per_ts.add()
                    )
                    angles_of_arrival_shape_list = (
                        response.angles_of_arrival_shapes_per_ts.add()
                    )

                for ru_pos in range(allocation.get_num_rus(ts_idx)):
                    cir = allocation.get_cir_result(ts_idx, ru_pos)

                    # Values shape
                    values_shape = (
                        cir.num_rx,
                        cir.num_samples,
                        cir.num_rx_horz,
                        cir.num_rx_vert,
                        cir.num_rx_pol,
                        cir.num_tx_horz,
                        cir.num_tx_vert,
                        cir.num_tx_pol,
                        cir.num_taps,
                    )
                    shape_proto = values_shape_list.shapes.add()
                    for dim in values_shape:
                        shape_proto.dimensions.append(dim)
                    shape_proto.total_elements = int(np.prod(values_shape))
                    shape_proto.dtype = "complex64"

                    # Delays shape
                    delays_shape = (
                        cir.num_rx,
                        cir.num_samples,
                        cir.num_rx_horz,
                        cir.num_rx_vert,
                        cir.num_tx_horz,
                        cir.num_tx_vert,
                        cir.num_taps,
                    )
                    shape_proto = delays_shape_list.shapes.add()
                    for dim in delays_shape:
                        shape_proto.dimensions.append(dim)
                    shape_proto.total_elements = int(np.prod(delays_shape))
                    shape_proto.dtype = "float32"

                    if has_angles:
                        angle_shape = delays_shape + (angle_components_per_entry,)
                        shape_proto = angles_of_departure_shape_list.shapes.add()
                        for dim in angle_shape:
                            shape_proto.dimensions.append(dim)
                        shape_proto.total_elements = int(np.prod(angle_shape))
                        shape_proto.dtype = "float32"

                        shape_proto = angles_of_arrival_shape_list.shapes.add()
                        for dim in angle_shape:
                            shape_proto.dimensions.append(dim)
                        shape_proto.total_elements = int(np.prod(angle_shape))
                        shape_proto.dtype = "float32"

            # Per-time-step offset metadata (from multi_ts_result)
            for offset in multi_ts_result.values_time_step_offsets:
                response.values_time_step_offsets.append(offset)
            for offset in multi_ts_result.delays_time_step_offsets:
                response.delays_time_step_offsets.append(offset)
            if has_angles:
                for (
                    aod_offset_float2
                ) in multi_ts_result.angles_of_departure_time_step_offsets:
                    response.angles_of_departure_time_step_offsets.append(
                        angle_scalar_offset(aod_offset_float2)
                    )
                for (
                    aoa_offset_float2
                ) in multi_ts_result.angles_of_arrival_time_step_offsets:
                    response.angles_of_arrival_time_step_offsets.append(
                        angle_scalar_offset(aoa_offset_float2)
                    )

            for ts_offsets in multi_ts_result.values_ru_offsets:
                offset_list = response.values_ru_offsets_per_ts.add()
                for offset in ts_offsets:
                    offset_list.values.append(offset)

            for ts_offsets in multi_ts_result.delays_ru_offsets:
                offset_list = response.delays_ru_offsets_per_ts.add()
                for offset in ts_offsets:
                    offset_list.values.append(offset)
            if has_angles:
                for ts_offsets in multi_ts_result.angles_of_departure_ru_offsets:
                    aod_offset_list = (
                        response.angles_of_departure_ru_offsets_per_ts.add()
                    )
                    for aod_offset_float2 in ts_offsets:
                        aod_offset_list.values.append(
                            angle_scalar_offset(aod_offset_float2)
                        )
                for ts_offsets in multi_ts_result.angles_of_arrival_ru_offsets:
                    aoa_offset_list = response.angles_of_arrival_ru_offsets_per_ts.add()
                    for aoa_offset_float2 in ts_offsets:
                        aoa_offset_list.values.append(
                            angle_scalar_offset(aoa_offset_float2)
                        )

            response.total_values_bytes = allocation.total_values_bytes
            response.total_delays_bytes = allocation.total_delays_bytes
            response.total_angles_of_departure_bytes = (
                allocation.total_angles_of_departure_bytes
            )
            response.total_angles_of_arrival_bytes = (
                allocation.total_angles_of_arrival_bytes
            )
            response.num_time_steps = num_time_steps
            response.is_full_antenna_pair = request.is_full_antenna_pair
            response.transport_mode = self.transport_mode
            response.allocation_key = buffer_handle_key

            # Echo back config
            for ru_list in ru_indices_per_ts:
                ru_proto = response.ru_indices_per_ts.add()
                for ru_idx in ru_list:
                    ru_proto.values.append(ru_idx)

            for ue_list_per_ru in ue_indices_per_ts:
                ue_list_list_proto = response.ue_indices_per_ts.add()
                for ue_list in ue_list_per_ru:
                    ue_proto = ue_list_list_proto.lists.add()
                    for ue_idx in ue_list:
                        ue_proto.values.append(ue_idx)

            logging.info(
                f"CIR batch allocation successful: {num_time_steps} ts, total: {total_bytes} bytes"
            )
            return response

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Error allocating CIR memory: {e}")
            response = CIRResultsAllocReply()
            response.success = False
            response.message = f"CIR memory allocation failed: {str(e)}"
            return response

    def DeallocateCIRResultsMemory(  # noqa: N802
        self, request: CIRResultsDeallocRequest, context: grpc.ServicerContext
    ) -> StatusReply:
        """Deallocate GPU memory for CIR batch allocation."""
        logging.info("Deallocating CIR batch memory")

        assert self.play_sim_ctx is not None
        assert self.play_sim_ctx.runtime.solver is not None

        try:
            alloc, buffer_handle_key = self._find_cir_allocation_with_key(
                request.values_ipc_handle, request.allocation_key
            )
            if alloc is None or buffer_handle_key is None:
                error_msg = "Error: CIR batch allocation not found"
                logging.warning(error_msg)
                return StatusReply(success=False, message=error_msg)
            total_freed = (
                alloc.total_values_bytes
                + alloc.total_delays_bytes
                + alloc.total_angles_of_departure_bytes
                + alloc.total_angles_of_arrival_bytes
            )
            num_time_steps = alloc.num_time_steps
            errors = []

            # Deallocate using EM library (pass MultiTimeStepCIRResult directly)
            try:
                d_cfrs = IPtrVec([])
                d_tau_mins = IPtrVec([])

                self.play_sim_ctx.runtime.solver.deallocate_device_mem_for_results(
                    alloc.rt_config_copy, d_cfrs, d_tau_mins, alloc.multi_ts_result
                )

                logging.info("EM library deallocated CIR batch memory")

            except Exception as em_error:  # pylint: disable=broad-exception-caught
                error_msg = f"Error: Batch EM library deallocation failed: {em_error}"
                logging.error(error_msg)
                errors.append(error_msg)

            # Remove from memory tracking
            del self._cir_allocations[buffer_handle_key]

            # Prepare response
            response = StatusReply()

            if errors:
                response.success = False
                response.message = f"Deallocation failed: {'; '.join(errors)}"
                logging.error(response.message)
            else:
                response.success = True
                response.message = (
                    "Successfully deallocated CIR batch memory: "
                    f"{num_time_steps} time steps ({total_freed} bytes)"
                )
                logging.info(response.message)

            return response

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Error deallocating CIR memory: {e}")
            response = StatusReply()
            response.success = False
            response.message = f"CIR deallocation failed: {str(e)}"
            return response

    # pylint: disable-next=too-many-return-statements,too-many-branches
    def GetChannelImpulseResponse(  # noqa: C901,N802
        self, request: CIRResultsRequest, context: grpc.ServicerContext
    ) -> Generator[CIRResultsProgress, None, None]:
        """Compute CIR (Channel Impulse Response) into pre-allocated batch memory.

        Server-side streaming RPC: yields CIRResultsProgress messages
        to report percentage-based progress during CIR computation.
        """
        assert self.play_sim_ctx is not None
        assert self.start_sim_result is not None
        assert self.play_sim_ctx.progress.tp is not None

        alloc = self._find_cir_allocation(
            request.values_ipc_handle, request.allocation_key
        )
        if alloc is None:
            error_msg = "Error: CIR batch allocation not found"
            logging.error(error_msg)
            yield _grpc_cir_error(error_msg)
            return

        # Determine temporal indices based on configured mode
        temporal_field = request.WhichOneof("temporal_index")

        if temporal_field is None:
            error_msg = "Error: No temporal index provided"
            logging.error(error_msg)
            yield _grpc_cir_error(error_msg)
            return

        # Validate mode consistency
        is_slot_mode_request = temporal_field in ("slot_index", "slot_indices")

        if is_slot_mode_request and not self.play_sim_ctx.progress.tp.slot_symbol_mode:
            error_msg = (
                "Error: Scenario is configured for Duration/Interval mode (Mode 2), "
                "but request uses slot indices (Mode 1). Use time_step indices instead."
            )
            logging.error(error_msg)
            yield _grpc_cir_error(error_msg)
            return

        if not is_slot_mode_request and self.play_sim_ctx.progress.tp.slot_symbol_mode:
            error_msg = (
                "Error: Scenario is configured for Slot/Symbols mode (Mode 1), "
                "but request uses time_step indices (Mode 2). Use slot indices instead."
            )
            logging.error(error_msg)
            yield _grpc_cir_error(error_msg)
            return

        # Extract temporal indices (single or multiple)
        if temporal_field == "slot_index":
            temporal_indices = [request.slot_index]
            mode_name = "slot"
        elif temporal_field == "slot_indices":
            temporal_indices = list(request.slot_indices.values)
            mode_name = "slot"
        elif temporal_field == "time_step_index":
            temporal_indices = [request.time_step_index]
            mode_name = "time_step"
        else:  # time_step_indices
            temporal_indices = list(request.time_step_indices.values)
            mode_name = "time_step"

        logging.info(
            f"Computing CIR for {len(temporal_indices)} {mode_name}(s): {temporal_indices}"
        )
        logging.info(f"Buffer has {alloc.num_time_steps} time step slots")

        total_temporal_indices = len(temporal_indices)

        # Validate: number of requested slots must not exceed allocation capacity
        if total_temporal_indices > alloc.num_time_steps:
            error_msg = (
                f"Error: Requested {total_temporal_indices} slots {temporal_indices} "
                f"but buffer only has {alloc.num_time_steps} time step slots"
            )
            logging.error(error_msg)
            yield _grpc_cir_error(error_msg, total=total_temporal_indices)
            return

        if request.batch_index >= self.play_sim_ctx.progress.tp.batches:
            error_msg = (
                f"Error: Invalid batch index {request.batch_index}. Totally "
                f"{self.play_sim_ctx.progress.tp.batches} batches defined "
                "in the scenario."
            )
            logging.error(error_msg)
            yield _grpc_cir_error(error_msg, total=total_temporal_indices)
            return

        try:
            start_time = time.time()
            computed_indices: list[int] = []

            # Store the temporal indices mapping in the allocation
            alloc.set_temporal_indices(temporal_indices)

            # Emit initial "started" message
            yield CIRResultsProgress(
                percent_complete=0.0,
                current_index=0,
                total_indices=total_temporal_indices,
                computed_temporal_indices=[],
                elapsed_ms=0.0,
                stage="started",
                success=False,
                message=f"CIR computation started: {total_temporal_indices} temporal indices",
            )

            last_reported_bucket = 0
            last_progress_time = start_time
            progress_time_interval = 10.0  # seconds between time-based updates

            # Process each temporal index sequentially
            # ts_pos = position in buffer (0, 1, 2, ...)
            # slot_idx = actual slot/timestep index (e.g., 3, 7, ...)
            for ts_pos, slot_idx in enumerate(temporal_indices):
                if self._cancel_event.is_set():
                    elapsed_ms = (time.time() - start_time) * 1000
                    logging.info(
                        f"CIR computation cancelled after {ts_pos}/{total_temporal_indices} indices"
                    )
                    yield CIRResultsProgress(
                        percent_complete=(ts_pos / total_temporal_indices) * 100.0,
                        current_index=ts_pos,
                        total_indices=total_temporal_indices,
                        computed_temporal_indices=computed_indices,
                        elapsed_ms=elapsed_ms,
                        stage="cancelled",
                        success=False,
                        message=(
                            f"CIR computation cancelled after {ts_pos}/"
                            f"{total_temporal_indices} indices"
                        ),
                    )
                    return

                # Get per-time-step configuration using position
                ru_indices = alloc.ru_indices_per_ts[ts_pos]
                ue_indices = (
                    alloc.ue_indices_per_ts[ts_pos]
                    if ts_pos < len(alloc.ue_indices_per_ts)
                    else []
                )

                # Get CIRResult objects for this time step position
                cir_results_vec = alloc.get_cir_results_for_time_step(ts_pos)

                # Compute CIR for this time step (pass actual slot_idx for scenario lookup)
                ret = self._get_cirs(
                    request.batch_index,
                    slot_idx,  # actual slot/timestep index for scenario data
                    ru_indices,
                    ue_indices,
                    list(cir_results_vec),  # Pass as list of CIRResult
                    alloc.rt_config_copy,
                )

                if ret == 0:
                    computed_indices.append(slot_idx)  # track actual index
                else:
                    logging.error(
                        f"_get_cirs failed for slot {slot_idx} (pos {ts_pos}) with code {ret}"
                    )

                # Hybrid reporting: yield when crossing a 10% threshold OR every 10 seconds
                pct = ((ts_pos + 1) / total_temporal_indices) * 100.0
                now = time.time()
                bucket = int(pct // 10)
                crossed_bucket = bucket > last_reported_bucket
                time_elapsed = (now - last_progress_time) >= progress_time_interval

                if crossed_bucket or time_elapsed:
                    last_reported_bucket = bucket
                    last_progress_time = now
                    elapsed_ms = (now - start_time) * 1000
                    yield CIRResultsProgress(
                        percent_complete=pct,
                        current_index=ts_pos + 1,
                        total_indices=total_temporal_indices,
                        computed_temporal_indices=computed_indices,
                        elapsed_ms=elapsed_ms,
                        stage="computing",
                        success=False,
                        message=(
                            f"Computing: {ts_pos + 1}/{total_temporal_indices} "
                            f"temporal indices ({pct:.1f}%)"
                        ),
                    )

            processing_time = (time.time() - start_time) * 1000  # ms

            all_success = len(computed_indices) == total_temporal_indices
            msg = (
                f"CIR computed for {len(computed_indices)}/"
                f"{total_temporal_indices} time steps in {processing_time:.2f}ms"
            )
            logging.info(msg)

            # Final completion message
            yield CIRResultsProgress(
                percent_complete=100.0,
                current_index=total_temporal_indices,
                total_indices=total_temporal_indices,
                computed_temporal_indices=computed_indices,
                elapsed_ms=processing_time,
                stage="completed",
                success=all_success,
                message=msg,
            )

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Error computing CIR: {e}")
            traceback.print_exc()
            yield _grpc_cir_error(
                f"CIR computation failed: {str(e)}",
                total=total_temporal_indices,
                elapsed_ms=(time.time() - start_time) * 1000,
            )

    def RequestDataTransfer(  # noqa: N802
        self, request: DataTransferPullRequest, context: grpc.ServicerContext
    ) -> DataTransferPullReply:
        """Pull-based data transfer: client requests server to send a buffer via UCX."""
        alloc_key = request.allocation_key
        buffer_type = request.buffer_type
        tag = request.tag

        logging.info(
            f"RequestDataTransfer: key={alloc_key}, type={buffer_type}, tag={tag}"
        )

        try:
            if self.ucx_transport is None:
                return DataTransferPullReply(
                    success=False, message="UCX transport not initialized"
                )

            ptr, nbytes = resolve_transfer_buffer(
                self._cir_allocations,
                self._cfr_allocations,
                alloc_key,
                buffer_type,
            )
            self.ucx_transport.send_gpu_buffer(ptr, nbytes, tag)
            return DataTransferPullReply(success=True, size_bytes=nbytes)

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"RequestDataTransfer failed: {e}")
            return DataTransferPullReply(success=False, message=str(e))

    def StreamDataTransfer(  # noqa: N802
        self,
        request: DataTransferPullRequest,
        context: grpc.ServicerContext,
    ) -> Generator[DataTransferChunk, None, None]:
        """Stream a server GPU buffer to the client over gRPC in bounded chunks."""
        alloc_key = request.allocation_key
        buffer_type = request.buffer_type
        logging.info(f"StreamDataTransfer: key={alloc_key}, type={buffer_type}")

        try:
            ptr, nbytes = resolve_transfer_buffer(
                self._cir_allocations,
                self._cfr_allocations,
                alloc_key,
                buffer_type,
            )
            logging.info(
                f"Streaming {nbytes} bytes for {buffer_type} via gRPC "
                f"(chunk_size configured by AODT_GRPC_TRANSFER_CHUNK_BYTES)"
            )
            yield from stream_gpu_buffer(ptr, nbytes, buffer_type, context, owner=self)

        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"StreamDataTransfer failed: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))

    # ==== Allocation helpers ====

    def _find_cir_allocation(
        self, values_ipc_handle: bytes, allocation_key: str = ""
    ) -> Optional[CIRBatchAllocation]:
        """Find a CIR allocation by IPC handle or allocation key."""
        alloc, _ = self._find_cir_allocation_with_key(values_ipc_handle, allocation_key)
        return alloc

    def _find_cir_allocation_with_key(
        self, values_ipc_handle: bytes, allocation_key: str = ""
    ) -> tuple[Optional[CIRBatchAllocation], Optional[str]]:
        """Find allocation and its key. Returns (alloc, key) or (None, None).

        LOCAL_IPC: looks up by IPC handle hex.
        REMOTE:    looks up by allocation_key (returned from AllocateCIRResultsMemory).
        """
        if allocation_key and allocation_key in self._cir_allocations:
            return (self._cir_allocations[allocation_key], allocation_key)
        handle_key = bytes(values_ipc_handle).hex()
        if handle_key in self._cir_allocations:
            return (self._cir_allocations[handle_key], handle_key)
        return (None, None)

    # ==== Digital Twin Simulation Functions ====

    def _get_ru_positions(self) -> np.ndarray:  # type: ignore[type-arg]
        """Get RU positions."""
        logging.info("Getting RU positions")
        assert self.start_sim_result is not None
        assert self.start_sim_result.mobility_config is not None

        rus = self.start_sim_result.ru_infos
        positions = np.zeros((len(rus), 3), dtype=np.float32)
        meters_per_unit = 1.0 / self.start_sim_result.mobility_config.scale
        for i, ru in enumerate(rus):
            positions[i][0] = ru.tx_center.x * meters_per_unit
            positions[i][1] = ru.tx_center.y * meters_per_unit
            positions[i][2] = ru.tx_center.z * meters_per_unit
        return positions

    def _get_ue_positions(
        self, batch_index: int, temporal_index: int, users: ReadOnlyUserVec
    ) -> np.ndarray:  # type: ignore[type-arg]
        """Get UE positions for a specific temporal index.

        Args:
            batch_index: Batch index
            temporal_index: Temporal index (slot_index or time_step_index depending on mode)
            users: User vector

        Returns:
            np.ndarray: Array of user positions [num_users x 3]
        """
        logging.info(f"Getting UE positions for temporal index {temporal_index}")
        assert self.play_sim_ctx is not None
        assert self.play_sim_ctx.progress.tp is not None
        assert self.start_sim_result is not None
        assert self.start_sim_result.mobility_config is not None
        assert self.mobility_state is not None

        if self.play_sim_ctx.progress.tp.slot_symbol_mode:
            time_idx = calculate_time_idx(
                self.play_sim_ctx.progress.tp,
                batch_index,
                slot=temporal_index,
                symbol=0,
            )
        else:
            time_idx = calculate_time_idx(
                self.play_sim_ctx.progress.tp, batch_index, time_step=temporal_index
            )

        meters_per_unit = 1.0 / self.start_sim_result.mobility_config.scale

        num_users = len(users)
        positions = np.zeros((num_users, 3), dtype=np.float32)
        for i in range(num_users):
            user = users[i]
            positions[i][0] = user.flattened_samples[time_idx].point.x * meters_per_unit
            positions[i][1] = user.flattened_samples[time_idx].point.y * meters_per_unit
            positions[i][2] = user.flattened_samples[time_idx].point.z * meters_per_unit
        return positions

    def _get_channel_matrix(
        self,
        batch_index: int,
        temporal_index: int,
        ru_indices: List[int],
        ue_indices_per_ru: List[List[int]],
        is_full_antenna_pair: bool,
        d_cfrs_list: List[int],
        d_tau_mins_list: List[int],
    ) -> int:
        """Compute channel matrix and return GPU IPC handle.

        Args:
            batch_index: Batch index.
            temporal_index: Temporal index.
            ru_indices: List of RU indices.
            ue_indices_per_ru: List of UE indices per RU.
            is_full_antenna_pair: Whether to use full antenna pairs
            d_cfrs_list: List of device pointers for channel frequency response
            d_tau_mins_list: List of device pointers for tau mins
        """
        logging.info(f"Computing channel matrix for temporal index {temporal_index}")

        assert self.play_sim_ctx is not None
        assert self.start_sim_result is not None
        assert self.play_sim_ctx.progress.tp is not None
        assert self.play_sim_ctx.antenna_info is not None
        assert self.play_sim_ctx.runtime.solver is not None
        assert self.play_sim_ctx.runtime.stream is not None
        assert self.start_sim_result.mobility_config is not None
        assert self.mobility_state is not None

        users = self.mobility_state.mobility_users
        scatterers = self.mobility_state.mobility_scatterers
        antenna_info = self.play_sim_ctx.antenna_info
        meters_per_unit = 1.0 / self.start_sim_result.mobility_config.scale

        selected_rus = list(ru_indices)
        selected_ues = [list(ue_list) for ue_list in ue_indices_per_ru]

        rt_config_copy = RTConfig(self.start_sim_result.rt_config)
        rt_config_copy.write_tau_mins = False  # !! Not implemented yet
        rt_config_copy.write_cir_results = False
        rt_config_copy.write_cfr_results = True
        rt_config_copy.use_only_first_antenna_pair = not is_full_antenna_pair
        rt_config_copy.copy_ray_paths_to_host = False

        # Build time indices based on temporal mode
        time_indices = []
        if self.play_sim_ctx.progress.tp.slot_symbol_mode:
            # Mode 1: Loop over all symbols in the slot
            for symbol_idx in range(self.play_sim_ctx.progress.tp.samples_per_slot):
                time_indices.append(
                    calculate_time_idx(
                        self.play_sim_ctx.progress.tp,
                        batch_index,
                        slot=temporal_index,
                        symbol=symbol_idx,
                    )
                )
        else:
            # Mode 2: Single time step, no symbols
            time_indices.append(
                calculate_time_idx(
                    self.play_sim_ctx.progress.tp, batch_index, time_step=temporal_index
                )
            )

        for tp_time_idx in time_indices:
            if self.play_sim_ctx.progress.tp.slot_symbol_mode:
                symbol_idx = time_indices.index(tp_time_idx)
                logging.info(
                    f"Computing channel matrix for batch {batch_index}, "
                    f"slot {temporal_index}, symbol {symbol_idx}"
                )
            else:
                symbol_idx = 0  # not used for duration/interval mode, set to 0 for EM
                logging.info(
                    f"Computing channel matrix for batch {batch_index}, time step {temporal_index}"
                )

            ue_info_at_curr_time, ret = update_ue_info(
                tp_time_idx, users, antenna_info.panels, meters_per_unit
            )
            if ret != 0:
                logging.error(f"update_ue_info returned {ret}")
                return ret

            scatterer_info_at_curr_time, ret = update_scatterer_info(
                tp_time_idx, scatterers, meters_per_unit
            )
            if ret != 0:
                logging.error(f"update_scatterer_info returned {ret}")
                return ret
            self.start_sim_result.geometry_info.scatterer_info = (  # type: ignore[union-attr]
                scatterer_info_at_curr_time
            )

            raypaths = RayPathVec([])
            d_cir_results_list = CIRResultVec([])
            tx_infos = TXInfoVec(self.start_sim_result.ru_infos)
            rx_infos = RXInfoVec(ue_info_at_curr_time)
            sel_rus = U32Vec(selected_rus)
            sel_ues = U32VecVec(selected_ues)
            d_cfrs = IPtrVec(d_cfrs_list)
            ret = self.play_sim_ctx.runtime.solver.run_em_solver(
                tp_time_idx,
                tx_infos,
                rx_infos,
                antenna_info,
                self.start_sim_result.geometry_info,
                sel_rus,
                sel_ues,
                rt_config_copy,
                symbol_idx,
                self.play_sim_ctx.progress.tp.samples_per_slot,
                raypaths,
                d_cfrs,
                IPtrVec(d_tau_mins_list),
                d_cir_results_list,
            )
            if ret != 0:
                logging.error(f"error in run_em_solver: {ret}")
                return ret  # type: ignore[no-any-return]

            # The solver returns a unit-power channel: the RU transmit power
            # is applied to this call's CFR column before the buffers are
            # handed out.
            ret = apply_tx_power_to_call(
                stream_ptr=self.play_sim_ctx.runtime.stream.ptr,
                tx_infos=tx_infos,
                rx_infos=rx_infos,
                sel_rus=sel_rus,
                sel_ues=sel_ues,
                rt_config=rt_config_copy,
                symbol_idx=symbol_idx,
                symbols_per_slot=self.play_sim_ctx.progress.tp.samples_per_slot,
                raypaths=raypaths,
                d_cfrs=d_cfrs,
                d_cir_results=d_cir_results_list,
            )
            if ret != 0:
                return ret

        self.play_sim_ctx.runtime.stream.synchronize()

        return 0

    def _get_cirs(
        self,
        batch_index: int,
        temporal_index: int,
        ru_indices: List[int],
        ue_indices_per_ru: List[List[int]],
        cir_results: List[CIRResult],
        rt_config: RTConfig,
    ) -> int:
        """Compute CIR (Channel Impulse Response) and store in GPU memory.

        Args:
            batch_index: Batch index.
            temporal_index: Temporal index.
            ru_indices: List of RU indices.
            ue_indices_per_ru: List of UE indices per RU.
            cir_results: List of CIRResult objects (one per RU)
            rt_config: RTConfig for the EM solver
        """
        logging.info(f"Computing CIR for temporal index {temporal_index}")

        assert self.play_sim_ctx is not None
        assert self.start_sim_result is not None
        assert self.play_sim_ctx.progress.tp is not None
        assert self.play_sim_ctx.antenna_info is not None
        assert self.play_sim_ctx.runtime.solver is not None
        assert self.play_sim_ctx.runtime.stream is not None
        assert self.start_sim_result.mobility_config is not None
        assert self.mobility_state is not None

        users = self.mobility_state.mobility_users
        scatterers = self.mobility_state.mobility_scatterers
        antenna_info = self.play_sim_ctx.antenna_info

        meters_per_unit = 1.0 / self.start_sim_result.mobility_config.scale

        selected_rus = list(ru_indices)
        selected_ues = [list(ue_list) for ue_list in ue_indices_per_ru]

        # Build time indices based on temporal mode
        time_indices = []
        if self.play_sim_ctx.progress.tp.slot_symbol_mode:
            # Mode 1: Loop over all symbols in the slot
            for symbol_idx in range(self.play_sim_ctx.progress.tp.samples_per_slot):
                time_indices.append(
                    calculate_time_idx(
                        self.play_sim_ctx.progress.tp,
                        batch_index,
                        slot=temporal_index,
                        symbol=symbol_idx,
                    )
                )
        else:
            # Mode 2: Single time step, no symbols
            time_indices.append(
                calculate_time_idx(
                    self.play_sim_ctx.progress.tp, batch_index, time_step=temporal_index
                )
            )

        for tp_time_idx in time_indices:
            if self.play_sim_ctx.progress.tp.slot_symbol_mode:
                symbol_idx = time_indices.index(tp_time_idx)
                logging.info(
                    f"Computing CIR for batch {batch_index}, "
                    f"slot {temporal_index}, symbol {symbol_idx}"
                )
            else:
                symbol_idx = 0  # not used for duration/interval mode, set to 0 for EM
                logging.info(
                    f"Computing CIR for batch {batch_index}, time step {temporal_index}"
                )

            ue_info_at_curr_time, ret = update_ue_info(
                tp_time_idx, users, antenna_info.panels, meters_per_unit
            )
            if ret != 0:
                logging.error(f"update_ue_info returned {ret}")
                return ret

            scatterer_info_at_curr_time, ret = update_scatterer_info(
                tp_time_idx, scatterers, meters_per_unit
            )
            if ret != 0:
                logging.error(f"update_scatterer_info returned {ret}")
                return ret
            self.start_sim_result.geometry_info.scatterer_info = (  # type: ignore[union-attr]
                scatterer_info_at_curr_time
            )

            raypaths = RayPathVec([])
            d_cfrs_list = [0]  # Not used for CIR computation
            d_tau_mins_list = [0]  # Not used for CIR computation

            tx_infos = TXInfoVec(self.start_sim_result.ru_infos)
            rx_infos = RXInfoVec(ue_info_at_curr_time)
            sel_rus = U32Vec(selected_rus)
            sel_ues = U32VecVec(selected_ues)
            d_cfrs = IPtrVec(d_cfrs_list)
            d_cir_results = CIRResultVec(cir_results)
            ret = self.play_sim_ctx.runtime.solver.run_em_solver(
                tp_time_idx,
                tx_infos,
                rx_infos,
                antenna_info,
                self.start_sim_result.geometry_info,
                sel_rus,
                sel_ues,
                rt_config,
                symbol_idx,
                self.play_sim_ctx.progress.tp.samples_per_slot,
                raypaths,
                d_cfrs,
                IPtrVec(d_tau_mins_list),
                d_cir_results,
            )
            if ret != 0:
                logging.error(f"error in run_em_solver for CIR: {ret}")
                return ret  # type: ignore[no-any-return]

            # The solver returns a unit-power channel: the RU transmit power
            # is applied to this call's CIR column and ray paths before the
            # transfer and the database write read them.
            ret = apply_tx_power_to_call(
                stream_ptr=self.play_sim_ctx.runtime.stream.ptr,
                tx_infos=tx_infos,
                rx_infos=rx_infos,
                sel_rus=sel_rus,
                sel_ues=sel_ues,
                rt_config=rt_config,
                symbol_idx=symbol_idx,
                symbols_per_slot=self.play_sim_ctx.progress.tp.samples_per_slot,
                raypaths=raypaths,
                d_cfrs=d_cfrs,
                d_cir_results=d_cir_results,
            )
            if ret != 0:
                return ret

            self.play_sim_ctx.runtime.stream.synchronize()

            # Write EM results to database (rays and CIRs)
            ret = self._write_em_results_to_db(
                raypaths=raypaths,
                selected_rus=selected_rus,
                selected_ues=selected_ues,
                tp_time_idx=tp_time_idx,
                rt_config_copy=rt_config,
            )
            if ret != 0:
                logging.error(f"_write_em_results_to_db returned {ret}")
                return ret

        return 0

    def _update_user_positions(self) -> np.ndarray:  # type: ignore[type-arg]
        """Update user positions based on mobility model."""
        logging.info("Updating user positions")

        if self.mobility_state:
            users = self.mobility_state.mobility_users
            # Dummy: return current user positions
            num_users = len(users) if hasattr(users, "__len__") else 3
            positions = np.random.rand(num_users * 3).astype(
                np.float32
            )  # x,y,z for each user
            return positions

        return np.array([0.0, 0.0, 0.0], dtype=np.float32)

    def _write_em_results_to_db(
        self,
        raypaths: RayPathVec,
        selected_rus: List[int],
        selected_ues: List[List[int]],
        tp_time_idx: int,
        rt_config_copy: RTConfig,
    ) -> int:
        """Write EM solver results to database.

        Args:
            raypaths: Ray path results from EM solver
            selected_rus: Selected RU indices
            selected_ues: Selected UE indices per RU
            tp_time_idx: Time index
            rt_config_copy: Ray tracing config used for computation

        Returns:
            int: Return code (0 for success, non-zero for failure)
        """
        if self.start_sim_result is None:
            logging.error("start_sim_result is None")
            return -1

        # Extract write flags from opt_in_db_tables
        write_cfrs, write_cirs, write_raypaths = _extract_opt_in_tables(
            self.start_sim_result.opt_in_db_tables
        )
        logging.debug(
            f"opt in db tables: {list(self.start_sim_result.opt_in_db_tables)}"
        )

        assert self.play_sim_ctx is not None
        if (write_cirs or write_raypaths) and not self.play_sim_ctx.db.db_worker:
            logging.error("No db_worker available, cannot write CIRs or raypaths")
            return -1

        if write_cfrs:
            logging.warning("write_cfrs is not implemented for dt server mode yet")

        if write_cirs or write_raypaths:
            # We need opt_in_tables_options to determine insert_only_first_antenna_pair
            opt_in_tables_options, ret = _extract_opt_in_tables_options(
                self.start_sim_result.opt_in_tables_options
            )
            if ret != 0:
                logging.error(f"Failed to extract opt_in_tables_options: {ret}")
                return ret

            only_first_pair, only_centre_records = raypath_rows_for(
                bool(rt_config_copy.fast_mode), opt_in_tables_options
            )
            try:
                ray_task_args = RayInsertArgs(
                    db_settings=self.play_sim_ctx.db.db_settings,
                    ray_paths=raypaths,
                    selected_rus=U32Vec(selected_rus),
                    selected_ues=U32VecVec(selected_ues),
                    time_idx=tp_time_idx,
                    use_first_antenna_pair=rt_config_copy.use_only_first_antenna_pair,
                    write_cirs=write_cirs,
                    write_raypaths=write_raypaths,
                    insert_only_first_antenna_pair=only_first_pair,
                    insert_only_centre_records=only_centre_records,
                )
                assert self.play_sim_ctx.db.db_worker is not None
                self.play_sim_ctx.db.db_worker.submit_ray_insert(ray_task_args)
                logging.debug(f"Submitted ray insert for tp_time_idx {tp_time_idx}")
            except Exception as e:  # pylint: disable=broad-exception-caught
                logging.warning(f"Failed to insert rays to database: {e}")
                return -1

        return 0

    def _export_error(self, msg: str) -> ExportResultsProgress:
        return ExportResultsProgress(stage="error", success=False, message=msg)

    def _export_progress(
        self,
        summary: ExportSummary,
        total: int,
        start: float,
    ) -> ExportResultsProgress:
        completed = summary.success_count + summary.failed_count
        return ExportResultsProgress(
            percent_complete=completed / total * 100.0 if total else 0.0,
            files_exported=summary.success_count,
            total_files=total,
            total_rows=summary.total_rows,
            elapsed_seconds=time.time() - start,
            stage="exporting",
            success=False,
            message=f"Exported {completed}/{total} files",
        )

    # pylint: disable-next=too-many-branches
    def _resolve_time_indices(  # noqa: C901
        self,
        request: ExportResultsRequest,
        tp: TimeParams,
    ) -> Optional[List[int]]:
        """Convert temporal_index oneof to a sorted list of time_idx values.

        Returns None if no filter is set (export all), or raises ValueError
        on mode mismatch / empty resolution.
        """
        temporal_field = request.WhichOneof("temporal_index")
        if temporal_field is None:
            return None

        batch_index = request.batch_index
        is_slot = temporal_field == "slot_indices"

        if is_slot and not tp.slot_symbol_mode:
            raise ValueError(
                "Scenario uses Duration/Interval mode but request uses slot_indices."
            )
        if not is_slot and tp.slot_symbol_mode:
            raise ValueError(
                "Scenario uses Slot/Symbols mode but request uses time_step_indices."
            )

        time_indices: List[int] = []
        if is_slot:
            for slot_idx in request.slot_indices.values:
                for sym in range(tp.samples_per_slot):
                    tidx = calculate_time_idx(
                        tp, batch_index, slot=slot_idx, symbol=sym
                    )
                    if tidx >= 0:
                        time_indices.append(tidx)
        else:
            for ts_idx in request.time_step_indices.values:
                tidx = calculate_time_idx(tp, batch_index, time_step=ts_idx)
                if tidx >= 0:
                    time_indices.append(tidx)

        if not time_indices:
            raise ValueError("No valid time indices resolved from temporal_index.")

        time_indices.sort()
        return time_indices

    # pylint: disable-next=too-many-return-statements,too-many-branches
    def ExportResults(  # noqa: C901,N802
        self,
        request: ExportResultsRequest,
        context: grpc.ServicerContext,
    ) -> Generator[ExportResultsProgress, None, None]:
        """Export result data to Parquet files on S3."""
        logging.info("ExportResults RPC called")

        if self.play_sim_ctx is None or self.start_sim_result is None:
            yield self._export_error("No scenario loaded. Call Start first.")
            return

        parquet_config = self.start_sim_result.parquet_export_config
        if parquet_config is None:
            yield self._export_error(
                "No parquet_export section in scenario YAML config."
            )
            return

        if request.tables:
            tables = list(request.tables)
        elif self.start_sim_result.opt_in_db_tables:
            tables = list(self.start_sim_result.opt_in_db_tables)
        else:
            tables = []

        if not tables:
            yield self._export_error(
                "No tables to export (none in request and none in opt_in_db_tables)."
            )
            return

        try:
            time_indices = self._resolve_time_indices(
                request, self.play_sim_ctx.progress.tp
            )
        except ValueError as e:
            yield self._export_error(str(e))
            return

        db_settings = self.play_sim_ctx.db.db_settings
        try:
            worker = ParquetExportWorker(
                config=parquet_config, db_settings=db_settings, tables=tables
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            yield self._export_error(f"Failed to create ParquetExportWorker: {e}")
            return

        start_time = time.time()

        # Drain pending async DB writes before exporting
        if self.play_sim_ctx.db.db_worker:
            self.play_sim_ctx.db.db_worker.join_all()

        # Early exit if tables are empty (e.g. already exported and cleared).
        # Must check before delete_exported_files to avoid wiping S3 files
        # when there's nothing to re-export.
        if not worker.has_exportable_data(tables, time_indices=time_indices):
            yield ExportResultsProgress(
                percent_complete=100.0,
                files_exported=0,
                total_files=0,
                total_rows=0,
                elapsed_seconds=time.time() - start_time,
                stage="completed",
                success=True,
                message="No data to export (ClickHouse tables are empty).",
            )
            return

        yield ExportResultsProgress(
            percent_complete=0.0,
            stage="started",
            success=False,
            message=f"Export started: {len(tables)} tables"
            + (f", {len(time_indices)} time indices" if time_indices else ", all data"),
        )

        try:
            deleted = worker.delete_exported_files(tables=tables)
            if deleted < 0:
                logging.warning(
                    "Failed to delete existing exported files, continuing anyway"
                )

            total_tasks = worker.export_tables(tables=tables, time_indices=time_indices)
            if total_tasks == 0:
                yield ExportResultsProgress(
                    percent_complete=100.0,
                    files_exported=0,
                    total_files=0,
                    total_rows=0,
                    elapsed_seconds=time.time() - start_time,
                    stage="completed",
                    success=True,
                    message="No data to export (tables are empty for the requested range).",
                )
                return

            while (summary := worker.wait_next()) is not None:
                if self._cancel_event.is_set():
                    elapsed = time.time() - start_time
                    logging.info(f"Export cancelled after {elapsed:.2f}s")
                    worker.shutdown()
                    yield ExportResultsProgress(
                        percent_complete=0.0,
                        elapsed_seconds=elapsed,
                        stage="cancelled",
                        success=False,
                        message=f"Export cancelled after {elapsed:.2f}s",
                    )
                    return
                yield self._export_progress(summary, total_tasks, start_time)

            summary = worker.get_summary()
            elapsed = time.time() - start_time
            if summary.failed_count == 0:
                # Only truncate when the full table was exported (time_indices
                # is None). Partial exports leave unexported rows behind, so
                # TRUNCATE would destroy data that wasn't exported to S3.
                cleanup_msg = ""
                if worker.config.clear_db_on_export_complete and time_indices is None:
                    for t in tables:
                        ret = clear_table(db_settings, t)
                        if ret != 0:
                            logging.error(f"Failed to clear table {t} after export")
                            cleanup_msg = (
                                f" (warning: failed to clear table {t} from ClickHouse)"
                            )
                            break
                    else:
                        logging.info(
                            f"Cleared {len(tables)} ClickHouse tables after export"
                        )
                yield ExportResultsProgress(
                    percent_complete=100.0,
                    files_exported=summary.success_count,
                    total_files=summary.total_files,
                    total_rows=summary.total_rows,
                    elapsed_seconds=elapsed,
                    stage="completed",
                    success=True,
                    message=f"Export completed: {summary.success_count} files, "
                    f"{summary.total_rows} rows in {elapsed:.2f}s" + cleanup_msg,
                )
            else:
                yield ExportResultsProgress(
                    percent_complete=100.0,
                    files_exported=summary.success_count,
                    total_files=summary.total_files,
                    total_rows=summary.total_rows,
                    elapsed_seconds=elapsed,
                    stage="error",
                    success=False,
                    message=f"Export completed with errors: {summary.failed_count} failed, "
                    f"{summary.success_count} succeeded. "
                    f"Failed files: {summary.failed_files}",
                )
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"ExportResults failed: {e}")
            yield self._export_error(f"Export failed: {e}")
        finally:
            worker.shutdown()

    # pylint: disable-next=too-many-branches
    def ClearExportedResults(  # noqa: C901,N802
        self,
        request: ClearExportedResultsRequest,
        context: grpc.ServicerContext,
    ) -> StatusReply:
        """Clear result data from ClickHouse and/or exported Parquet files from S3."""
        logging.info("ClearExportedResults RPC called")

        if self.play_sim_ctx is None or self.start_sim_result is None:
            return StatusReply(
                success=False, message="No scenario loaded. Call Start first."
            )

        if not request.clear_database and not request.clear_exported_files:
            return StatusReply(
                success=True,
                message="Nothing to clear (both clear_database and clear_exported_files are false)",
            )

        messages: List[str] = []
        db_settings = self.play_sim_ctx.db.db_settings

        if request.clear_database:
            # Drain pending async DB writes before truncating
            if self.play_sim_ctx.db.db_worker:
                self.play_sim_ctx.db.db_worker.join_all()
            ret = clear_sim_results_from_db(db_settings)
            if ret != 0:
                return StatusReply(
                    success=False,
                    message=f"Failed to clear database results (code {ret})",
                )
            messages.append("Cleared simulation results from database")

        if request.clear_exported_files:
            parquet_config = self.start_sim_result.parquet_export_config
            if parquet_config is None:
                messages.append("No parquet config, skipped S3 cleanup")
            else:
                try:
                    tables = (
                        list(self.start_sim_result.opt_in_db_tables)
                        if self.start_sim_result.opt_in_db_tables
                        else []
                    )
                    worker = ParquetExportWorker(
                        config=parquet_config, db_settings=db_settings, tables=tables
                    )
                    deleted = worker.cleanup_previous_run()
                    worker.shutdown()
                    if deleted < 0:
                        return StatusReply(
                            success=False,
                            message="Failed to cleanup exported files from S3",
                        )
                    messages.append(f"Deleted {deleted} S3 files")
                except Exception as e:  # pylint: disable=broad-exception-caught
                    return StatusReply(
                        success=False, message=f"Failed to cleanup S3: {e}"
                    )

        summary = "; ".join(messages) if messages else "Cleared"
        logging.info(f"ClearExportedResults: {summary}")
        return StatusReply(success=True, message=summary)

    def PrepareMap(  # noqa: N802
        self,
        request: PrepareMapRequest,
        context: grpc.ServicerContext,
    ) -> Generator[PrepareMapProgress, None, None]:
        """Prepare a GIS map (OSM or GML) via Temporal workflow.

        Does NOT require a loaded scenario.
        Streams heartbeat messages while the workflow runs.
        """
        yield from handle_prepare_map(request, context)

    def shutdown(self) -> None:
        """Gracefully shutdown the server and cleanup remaining GPU memory."""
        self.is_running = False
        logging.info("Digital Twin gRPC Server shutting down")

        if self.ucx_transport is not None:
            self.ucx_transport.shutdown()
            self.ucx_transport = None

        self._cleanup_existing_scenario()

        # Cleanup any remaining CFR allocations
        if self._cfr_allocations:
            logging.info(
                f"Cleaning up {len(self._cfr_allocations)} remaining CFR allocations"
            )
            for _handle_key, alloc in list(self._cfr_allocations.items()):
                try:
                    cp.cuda.runtime.free(alloc.device_ptr)
                    logging.debug(f"Freed CFR: {alloc.memory_size} bytes")
                except Exception as e:  # pylint: disable=broad-exception-caught
                    logging.warning(f"Error freeing CFR: {e}")
            self._cfr_allocations.clear()

        # Cleanup any remaining CIR batch allocations
        if self._cir_allocations and self.play_sim_ctx is not None:
            logging.info(
                f"Cleaning up {len(self._cir_allocations)} remaining CIR batch allocations"
            )
            for _handle_key, cir_alloc in list(self._cir_allocations.items()):
                try:
                    d_cfrs = IPtrVec([])
                    d_tau_mins = IPtrVec([])
                    self.play_sim_ctx.runtime.solver.deallocate_device_mem_for_results(
                        cir_alloc.rt_config_copy,
                        d_cfrs,
                        d_tau_mins,
                        cir_alloc.multi_ts_result,
                    )
                    logging.debug(
                        f"Freed CIR batch: "
                        f"{_cir_allocation_size_bytes(cir_alloc)} bytes"
                    )
                except Exception as e:  # pylint: disable=broad-exception-caught
                    logging.warning(f"Error freeing CIR batch: {e}")
            self._cir_allocations.clear()

        logging.info("Digital Twin gRPC Server shutdown complete")


def start_grpc_server(
    port: str,
    max_workers: int = 10,
    cuda_device_id: int = 0,
) -> int:
    """Start the gRPC server with dynamic scenario loading via Start.

    Args:
        port: gRPC server port
        max_workers: Maximum thread pool workers
        cuda_device_id: CUDA device id for UCX progress thread (default 0)

    Returns:
        int: Return code (0 = success)
    """
    logging.info("Starting Digital Twin gRPC Server")

    # Install log handler for StreamLogs RPC on the root logger
    log_handler = GrpcLogHandler()
    log_handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s.%(msecs)03d][%(levelname)s]: %(message)s",
            "%Y-%m-%d %H:%M:%S",
        )
    )
    logging.getLogger().addHandler(log_handler)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))

    # Create service instance with log handler
    service_instance = DigitalTwinServerWorker(
        cuda_device_id=cuda_device_id, log_handler=log_handler
    )

    service_pb2_grpc.add_DTWorkerServicer_to_server(service_instance, server)
    bound_port = server.add_insecure_port(f"[::]:{port}")
    if bound_port == 0:
        raise RuntimeError(
            f"gRPC server failed to bind to port {port} (port in use or permission denied)"
        )

    logging.info(f"Starting Digital Twin gRPC Server on port {port}")
    server.start()

    logging.info("Digital Twin server is ready to receive commands...")
    logging.info("Waiting for gRPC messages from C++ client...")
    logging.info("Press Ctrl+C to stop the server")

    # Restore default signal handler to ensure KeyboardInterrupt is raised
    # sim.py has a custom handler for SIGINT for async events
    signal.signal(signal.SIGINT, signal.default_int_handler)

    _gpu_check_interval = 30.0
    _gpu_health_failed = False

    # Check GPU health immediately before entering the loop so the server
    # doesn't accept work while already unhealthy.
    if check_nvml_health("gRPC server startup", device_id=cuda_device_id) != 0:
        logging.error(
            "GPU health check failed at startup — exiting so Docker can restart the container"
        )
        _gpu_health_failed = True

    last_gpu_check = time.monotonic()

    try:
        while not _gpu_health_failed:
            time.sleep(_gpu_check_interval / 6)  # ~5 s ticks; check every 30 s
            now = time.monotonic()
            if now - last_gpu_check >= _gpu_check_interval:
                if (
                    check_nvml_health("gRPC server main loop", device_id=cuda_device_id)
                    != 0
                ):
                    logging.error(
                        "GPU health check failed — exiting so Docker can restart the container"
                    )
                    _gpu_health_failed = True
                    break
                last_gpu_check = now
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.stop(grace=5).wait()
        logging.info("Server stopped")
        if not _gpu_health_failed:
            # Skip CUDA-dependent cleanup when the GPU is lost — it can hang.
            service_instance.shutdown()
        logging.getLogger().removeHandler(log_handler)
        gc.collect()

    if _gpu_health_failed:
        return 1

    return 0  # Success return code for handler_play_sim


def handle_dt_server_grpc(port: str, cuda_device_id: int = 0) -> int:
    """
    Handle the DT server gRPC requests.

    Args:
        port: gRPC server port
        cuda_device_id: CUDA device id for UCX progress thread (default 0)

    Returns:
        int: Return code (0 = success)
    """
    logging.info("=== Starting Digital Twin gRPC Control Mode ===")
    logging.info("Replacing normal simulation with gRPC server...")

    return start_grpc_server(port=port, cuda_device_id=cuda_device_id)


if __name__ == "__main__":
    _log_level = getattr(
        logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO
    )
    logging.basicConfig(level=_log_level)

    sys.exit(start_grpc_server(port="50051"))

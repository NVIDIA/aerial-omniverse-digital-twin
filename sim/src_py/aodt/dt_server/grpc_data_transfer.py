# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""gRPC bulk data transfer helpers for the Digital Twin server."""

import logging
import os
from collections.abc import Generator, Mapping

import grpc
import cupy as cp

from aodt.dt_server.server_utils import CFRAllocation, CIRBatchAllocation
from aodt.dt_server.service_pb2 import DataTransferChunk


def resolve_transfer_buffer(
    cir_allocations: Mapping[str, CIRBatchAllocation],
    cfr_allocations: Mapping[str, CFRAllocation],
    alloc_key: str,
    buffer_type: str,
) -> tuple[int, int]:
    """Resolve a server-side GPU allocation into (device_ptr, nbytes)."""
    if alloc_key in cir_allocations:
        alloc = cir_allocations[alloc_key]
        match buffer_type:
            case "values":
                return alloc.values_base_ptr, alloc.total_values_bytes
            case "delays":
                return alloc.delays_base_ptr, alloc.total_delays_bytes
            case "angles_of_departure":
                if alloc.total_angles_of_departure_bytes == 0:
                    raise ValueError("CIR angles are unavailable for this allocation")
                return (
                    alloc.angles_of_departure_base_ptr,
                    alloc.total_angles_of_departure_bytes,
                )
            case "angles_of_arrival":
                if alloc.total_angles_of_arrival_bytes == 0:
                    raise ValueError("CIR angles are unavailable for this allocation")
                return (
                    alloc.angles_of_arrival_base_ptr,
                    alloc.total_angles_of_arrival_bytes,
                )
            case _:
                raise ValueError(
                    f"Unknown buffer_type '{buffer_type}' for CIR allocation"
                )

    if alloc_key in cfr_allocations:
        cfr = cfr_allocations[alloc_key]
        return cfr.device_ptr, cfr.memory_size

    raise KeyError(f"Allocation key not found: {alloc_key}")


def grpc_transfer_chunk_size() -> int:
    """Return the configured gRPC transfer chunk size in bytes."""
    chunk_size_env = os.environ.get("AODT_GRPC_TRANSFER_CHUNK_BYTES", "").strip()
    if chunk_size_env:
        try:
            chunk_size = int(chunk_size_env)
            if chunk_size > 0:
                return chunk_size
        except ValueError:
            logging.warning(
                f"Invalid AODT_GRPC_TRANSFER_CHUNK_BYTES={chunk_size_env!r}; using default"
            )
    # A chunk travels as one gRPC message. The Digital Twin channels accept
    # 64 MiB (kGrpcMaxReceiveMessageBytes in the client header), so the
    # 16 MiB default fits with margin. A reader that keeps gRPC's stock
    # 4 MiB receive limit must either raise its limit or set
    # AODT_GRPC_TRANSFER_CHUNK_BYTES below 4 MiB.
    default_chunk_size = 16 * 1024 * 1024  # 16 MiB
    logging.info(f"Using default gRPC transfer chunk size: {default_chunk_size} bytes")
    return default_chunk_size


def stream_gpu_buffer(
    ptr: int,
    nbytes: int,
    buffer_type: str,
    context: grpc.ServicerContext,
    owner: object,
    chunk_size: int | None = None,
) -> Generator[DataTransferChunk, None, None]:
    """Stream a GPU buffer to the client over gRPC in bounded chunks."""
    if chunk_size is None:
        chunk_size = grpc_transfer_chunk_size()

    if nbytes == 0:
        yield DataTransferChunk(
            offset=0,
            total_size=0,
            buffer_type=buffer_type,
            eof=True,
            message="empty buffer",
        )
        return

    device_mem = cp.cuda.UnownedMemory(ptr, nbytes, owner)
    device_ptr = cp.cuda.MemoryPointer(device_mem, 0)
    device_bytes = cp.ndarray((nbytes,), cp.uint8, device_ptr)

    offset = 0
    while offset < nbytes:
        if hasattr(context, "is_active") and not context.is_active():
            logging.info("StreamDataTransfer cancelled by client")
            return

        end = min(offset + chunk_size, nbytes)
        # Copy this GPU slice to host via CuPy's get(), then serialize the
        # resulting CPU NumPy array into protobuf bytes below.
        host_chunk = device_bytes[offset:end].get()
        yield DataTransferChunk(
            data=host_chunk.tobytes(),
            offset=offset,
            total_size=nbytes,
            buffer_type=buffer_type,
            eof=(end == nbytes),
        )
        offset = end

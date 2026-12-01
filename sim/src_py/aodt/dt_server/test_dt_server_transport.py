# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for NegotiateDataTransport (co-location detection and AODT_FORCE_UCX)."""

# pylint: disable=too-few-public-methods

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import cast, Optional
from unittest import mock

import pytest

from aodt.dt_server.grpc_data_transfer import (
    grpc_transfer_chunk_size,
    resolve_transfer_buffer,
)
from aodt.dt_server.server_utils import CFRAllocation, CIRBatchAllocation
from aodt.dt_server.service_pb2 import (
    GRPC,
    LOCAL_IPC,
    REMOTE,
    UCX,
    DataTransferPullRequest,
    DataTransportRequest,
    DataTransportReply,
)
from aodt.dt_server.server import DigitalTwinServerWorker, _has_cir_angles
from aodt.emsolver import (  # type: ignore[attr-defined]
    MultiTimeStepCIRResult,
    RTConfig,
)
from aodt.utils.return_wrapper import Success


def _make_request(
    client_hostname: str,
    client_gpu_uuid: bytes = b"",
) -> DataTransportRequest:
    req = DataTransportRequest()
    req.client_hostname = client_hostname
    req.client_gpu_uuid = client_gpu_uuid
    return req


def _reply_mode(reply: DataTransportReply) -> int:
    return int(reply.mode)


def _set_worker_transport_identity(
    worker: DigitalTwinServerWorker,
    hostname: str = "10.0.0.1",
    gpu_uuid: bytes = b"uuid-16-bytes!!!!",
) -> None:
    """Override detected transport identity for deterministic negotiation tests."""
    setattr(worker, "_server_hostname", hostname)
    setattr(worker, "_server_gpu_uuid", gpu_uuid)


class TestNegotiateDataTransport:
    """Unit tests for NegotiateDataTransport RPC behavior."""

    def test_same_host_with_gpu_returns_local_ipc(self) -> None:
        """Same hostname and client has GPU -> LOCAL_IPC."""
        worker = DigitalTwinServerWorker()
        _set_worker_transport_identity(worker)
        mock_ctx = mock.MagicMock()

        req = _make_request("10.0.0.1", b"uuid-16-bytes!!!!")
        with mock.patch.dict(
            os.environ,
            {"AODT_FORCE_UCX": "", "AODT_REMOTE_TRANSPORT": ""},
            clear=False,
        ):
            reply = worker.NegotiateDataTransport(req, mock_ctx)

        assert reply.success is True
        assert _reply_mode(reply) == LOCAL_IPC
        assert worker.transport_mode == LOCAL_IPC
        assert reply.ucx_host == ""
        assert reply.ucx_port == 0

    def test_same_host_different_gpu_returns_remote(self) -> None:
        """Same hostname but a different GPU UUID -> REMOTE (no CUDA IPC)."""
        worker = DigitalTwinServerWorker()
        _set_worker_transport_identity(worker)
        mock_ctx = mock.MagicMock()

        req = _make_request("10.0.0.1", b"other-gpu-uuid!!!")
        with mock.patch.dict(
            os.environ,
            {"AODT_FORCE_UCX": "", "AODT_REMOTE_TRANSPORT": ""},
            clear=False,
        ):
            reply = worker.NegotiateDataTransport(req, mock_ctx)

        assert reply.success is True
        assert _reply_mode(reply) == REMOTE

    def test_different_host_returns_remote_grpc(self) -> None:
        """Different hostname -> REMOTE with gRPC bulk transport by default."""
        worker = DigitalTwinServerWorker()
        _set_worker_transport_identity(worker)
        worker.ucx_transport = mock.MagicMock()
        mock_ctx = mock.MagicMock()

        req = _make_request("10.0.0.2", b"uuid-16-bytes!!!!")
        with mock.patch.dict(
            os.environ,
            {"AODT_FORCE_UCX": "", "AODT_REMOTE_TRANSPORT": ""},
            clear=False,
        ):
            reply = worker.NegotiateDataTransport(req, mock_ctx)

        assert reply.success is True
        assert _reply_mode(reply) == REMOTE
        assert worker.transport_mode == REMOTE
        assert reply.remote_transfer_protocol == GRPC
        assert reply.ucx_host == ""
        assert reply.ucx_port == 0
        worker.ucx_transport.start_listener.assert_not_called()

    def test_same_host_no_client_gpu_returns_remote_grpc(self) -> None:
        """Same host but client reports no GPU (empty uuid) -> REMOTE gRPC."""
        worker = DigitalTwinServerWorker()
        _set_worker_transport_identity(worker)
        worker.ucx_transport = mock.MagicMock()
        mock_ctx = mock.MagicMock()

        req = _make_request("10.0.0.1", b"")  # no client GPU
        with mock.patch.dict(
            os.environ,
            {"AODT_FORCE_UCX": "", "AODT_REMOTE_TRANSPORT": ""},
            clear=False,
        ):
            reply = worker.NegotiateDataTransport(req, mock_ctx)

        assert reply.success is True
        assert _reply_mode(reply) == REMOTE
        assert worker.transport_mode == REMOTE
        assert reply.remote_transfer_protocol == GRPC
        assert reply.ucx_host == ""
        assert reply.ucx_port == 0
        worker.ucx_transport.start_listener.assert_not_called()

    @pytest.mark.parametrize("value", ["1", "true", "yes", "TRUE", " 1 "])
    def test_force_ucx_env_returns_remote(self, value: str) -> None:
        """AODT_FORCE_UCX set (1/true/yes) -> REMOTE regardless of hostname/UUID."""
        worker = DigitalTwinServerWorker()
        _set_worker_transport_identity(worker)
        worker.ucx_transport = mock.MagicMock()
        worker.ucx_transport.start_listener.return_value = ("10.0.0.1", 12345)
        mock_ctx = mock.MagicMock()

        req = _make_request(
            "10.0.0.1",
            b"uuid-16-bytes!!!!",
        )  # would be LOCAL_IPC without env
        with mock.patch.dict(os.environ, {"AODT_FORCE_UCX": value}, clear=False):
            reply = worker.NegotiateDataTransport(req, mock_ctx)

        assert reply.success is True
        assert _reply_mode(reply) == REMOTE
        assert worker.transport_mode == REMOTE
        assert reply.remote_transfer_protocol == UCX
        assert reply.ucx_host == "10.0.0.1"
        assert reply.ucx_port == 12345
        worker.ucx_transport.start_listener.assert_called_once()

    def test_empty_ucx_port_env_falls_back_to_ephemeral(self) -> None:
        """AODT_UCX_PORT set but empty (e.g. `export AODT_UCX_PORT=`) -> port 0."""
        worker = DigitalTwinServerWorker()
        _set_worker_transport_identity(worker)
        worker.ucx_transport = mock.MagicMock()
        worker.ucx_transport.start_listener.return_value = ("10.0.0.1", 12345)
        mock_ctx = mock.MagicMock()

        req = _make_request("10.0.0.1", b"uuid-16-bytes!!!!")
        with mock.patch.dict(
            os.environ, {"AODT_FORCE_UCX": "1", "AODT_UCX_PORT": ""}, clear=False
        ):
            reply = worker.NegotiateDataTransport(req, mock_ctx)

        assert reply.success is True
        assert reply.remote_transfer_protocol == UCX
        worker.ucx_transport.start_listener.assert_called_once_with(port=0)

    def test_force_remote_env_returns_remote_grpc(self) -> None:
        """AODT_FORCE_REMOTE set -> REMOTE with gRPC backend by default."""
        worker = DigitalTwinServerWorker()
        _set_worker_transport_identity(worker)
        worker.ucx_transport = mock.MagicMock()
        mock_ctx = mock.MagicMock()

        req = _make_request(
            "10.0.0.1", b"uuid-16-bytes!!!!"
        )  # would be LOCAL_IPC without env
        with mock.patch.dict(os.environ, {"AODT_FORCE_REMOTE": "1"}, clear=False):
            reply = worker.NegotiateDataTransport(req, mock_ctx)

        assert reply.success is True
        assert _reply_mode(reply) == REMOTE
        assert worker.transport_mode == REMOTE
        assert reply.remote_transfer_protocol == GRPC
        assert reply.ucx_host == ""
        assert reply.ucx_port == 0
        worker.ucx_transport.start_listener.assert_not_called()

    def test_remote_transport_ucx_env_uses_ucx_when_remote(self) -> None:
        """AODT_REMOTE_TRANSPORT=ucx uses UCX backend for remote transfers."""
        worker = DigitalTwinServerWorker()
        _set_worker_transport_identity(worker)
        worker.ucx_transport = mock.MagicMock()
        worker.ucx_transport.start_listener.return_value = ("10.0.0.1", 23456)
        mock_ctx = mock.MagicMock()

        req = _make_request("10.0.0.2", b"uuid-16-bytes!!!!")
        with mock.patch.dict(
            os.environ,
            {"AODT_REMOTE_TRANSPORT": "ucx"},
            clear=False,
        ):
            reply = worker.NegotiateDataTransport(req, mock_ctx)

        assert reply.success is True
        assert _reply_mode(reply) == REMOTE
        assert worker.transport_mode == REMOTE
        assert reply.remote_transfer_protocol == UCX
        assert reply.ucx_host == "10.0.0.1"
        assert reply.ucx_port == 23456
        worker.ucx_transport.start_listener.assert_called_once()

    def test_invalid_remote_transport_env_returns_error(self) -> None:
        """Unknown AODT_REMOTE_TRANSPORT values should fail negotiation."""
        worker = DigitalTwinServerWorker()
        _set_worker_transport_identity(worker)
        worker.ucx_transport = mock.MagicMock()
        mock_ctx = mock.MagicMock()

        req = _make_request("10.0.0.2", b"uuid-16-bytes!!!!")
        with mock.patch.dict(
            os.environ,
            {"AODT_REMOTE_TRANSPORT": "rdma"},
            clear=False,
        ):
            reply = worker.NegotiateDataTransport(req, mock_ctx)

        assert reply.success is False
        assert "Unsupported remote transfer protocol" in reply.message
        worker.ucx_transport.start_listener.assert_not_called()

    def test_force_ucx_unset_same_host_stays_local_ipc(self) -> None:
        """AODT_FORCE_UCX unset/empty -> same host + GPU still LOCAL_IPC."""
        worker = DigitalTwinServerWorker()
        _set_worker_transport_identity(worker)
        mock_ctx = mock.MagicMock()

        req = _make_request("10.0.0.1", b"uuid-16-bytes!!!!")
        with mock.patch.dict(
            os.environ,
            {"AODT_FORCE_UCX": "", "AODT_REMOTE_TRANSPORT": ""},
            clear=False,
        ):
            reply = worker.NegotiateDataTransport(req, mock_ctx)

        assert reply.success is True
        assert _reply_mode(reply) == LOCAL_IPC
        assert worker.transport_mode == LOCAL_IPC


class TestGrpcStreamDataTransfer:
    """Unit tests for chunked gRPC transfer without requiring CUDA."""

    def test_stream_data_transfer_chunks_gpu_buffer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stream a fake GPU buffer as bounded gRPC chunks."""
        worker = DigitalTwinServerWorker()
        payload = b"abcdefghij"

        class FakeHostChunk:
            """Host-side fake chunk returned from a GPU copy."""

            def __init__(self, data: bytes) -> None:
                self._data = data

            def tobytes(self) -> bytes:
                """Return the chunk bytes."""
                return self._data

        class FakeDeviceSlice:
            """Fake GPU slice with a CuPy-like get method."""

            def __init__(self, data: bytes) -> None:
                self._data = data

            def get(self) -> FakeHostChunk:
                """Copy the fake GPU slice to host."""
                return FakeHostChunk(self._data)

        class FakeDeviceBytes:
            """Fake one-dimensional GPU byte array."""

            def __init__(self, data: bytes) -> None:
                self._data = data

            def __getitem__(self, item: object) -> FakeDeviceSlice:
                assert isinstance(item, slice)
                return FakeDeviceSlice(self._data[item])

        class FakeCuda:
            """Fake cp.cuda namespace."""

            class UnownedMemory:
                """Fake unowned device memory wrapper."""

                def __init__(self, ptr: int, nbytes: int, owner: object) -> None:
                    self.ptr = ptr
                    self.nbytes = nbytes
                    self.owner = owner

            class MemoryPointer:
                """Fake device memory pointer."""

                def __init__(self, mem: object, offset: int) -> None:
                    self.mem = mem
                    self.offset = offset

        class FakeCupy:
            """Fake CuPy module subset used by stream_gpu_buffer."""

            cuda = FakeCuda
            uint8: object = object()

            @staticmethod
            def ndarray(
                shape: tuple[int, ...],
                dtype: object,
                memptr: object,
            ) -> FakeDeviceBytes:
                """Build a fake GPU byte array."""
                assert shape == (len(payload),)
                assert dtype is FakeCupy.uint8
                assert memptr is not None
                return FakeDeviceBytes(payload)

        monkeypatch.setattr("aodt.dt_server.grpc_data_transfer.cp", FakeCupy)
        monkeypatch.setenv("AODT_GRPC_TRANSFER_CHUNK_BYTES", "4")
        monkeypatch.setattr(
            "aodt.dt_server.server.resolve_transfer_buffer",
            lambda cir_allocs, cfr_allocs, key, typ: (123, len(payload)),
        )

        pull_req = DataTransferPullRequest(
            allocation_key="alloc",
            buffer_type="values",
        )
        ctx = mock.MagicMock()
        ctx.is_active.return_value = True

        chunks = list(worker.StreamDataTransfer(pull_req, ctx))

        assert [chunk.offset for chunk in chunks] == [0, 4, 8]
        assert [bytes(chunk.data) for chunk in chunks] == [
            b"abcd",
            b"efgh",
            b"ij",
        ]
        assert [chunk.eof for chunk in chunks] == [False, False, True]
        assert all(chunk.total_size == len(payload) for chunk in chunks)


@dataclass
class _CirBufferLayout:  # pylint: disable=too-many-instance-attributes
    """Pointer and size fields to inject into a CIRBatchAllocation fixture."""

    values_base_ptr: int = 0
    total_values_bytes: int = 0
    delays_base_ptr: int = 0
    total_delays_bytes: int = 0
    angles_of_departure_base_ptr: int = 0
    total_angles_of_departure_bytes: int = 0
    angles_of_arrival_base_ptr: int = 0
    total_angles_of_arrival_bytes: int = 0


def _make_cir_batch_allocation(layout: _CirBufferLayout) -> CIRBatchAllocation:
    """Build a CIRBatchAllocation whose buffer properties match `layout`."""
    multi_ts = mock.MagicMock()
    multi_ts.num_time_steps = 1
    multi_ts.get_values_buffer_ptr.return_value = layout.values_base_ptr
    multi_ts.total_values_bytes = layout.total_values_bytes
    multi_ts.get_delays_buffer_ptr.return_value = layout.delays_base_ptr
    multi_ts.total_delays_bytes = layout.total_delays_bytes
    multi_ts.get_angles_of_departure_buffer_ptr.return_value = (
        layout.angles_of_departure_base_ptr
    )
    multi_ts.total_angles_of_departure_bytes = layout.total_angles_of_departure_bytes
    multi_ts.get_angles_of_arrival_buffer_ptr.return_value = (
        layout.angles_of_arrival_base_ptr
    )
    multi_ts.total_angles_of_arrival_bytes = layout.total_angles_of_arrival_bytes
    return CIRBatchAllocation(
        multi_ts_result=cast(MultiTimeStepCIRResult, multi_ts),
        ru_indices_per_ts=[[]],
        ue_indices_per_ts=[[]],
        is_full_antenna_pair=False,
        rt_config_copy=RTConfig(),
        values_ipc_handle=b"",
        delays_ipc_handle=b"",
        angles_of_departure_ipc_handle=b"",
        angles_of_arrival_ipc_handle=b"",
    )


def _cir_allocations(layout: _CirBufferLayout) -> dict[str, CIRBatchAllocation]:
    """Wrap a CIR batch fixture as a transfer-allocation map."""
    return {"k": _make_cir_batch_allocation(layout)}


def _empty_cfr_allocations() -> dict[str, CFRAllocation]:
    """Return an empty CFR allocation map with a concrete value type."""
    return {}


@dataclass
class ResolveAngleTransferTestCase:
    """Test case for rejecting zero-byte CIR angle pulls."""

    name: str
    buffer_type: str


TEST_CASES_ZERO_ANGLE_TRANSFER = [
    ResolveAngleTransferTestCase(
        name="departure",
        buffer_type="angles_of_departure",
    ),
    ResolveAngleTransferTestCase(
        name="arrival",
        buffer_type="angles_of_arrival",
    ),
]


class TestResolveTransferBuffer:
    """Unit tests for CIR/CFR transfer buffer resolution."""

    def test_values_buffer_resolves_pointer_and_size(self) -> None:
        """Value pulls return the stored pointer and byte count."""
        layout = _CirBufferLayout(values_base_ptr=0x1000, total_values_bytes=32)
        ptr, nbytes = resolve_transfer_buffer(
            _cir_allocations(layout),
            _empty_cfr_allocations(),
            "k",
            "values",
        )
        assert ptr == 0x1000
        assert nbytes == 32

    @pytest.mark.parametrize(
        "test_case",
        TEST_CASES_ZERO_ANGLE_TRANSFER,
        ids=[tc.name for tc in TEST_CASES_ZERO_ANGLE_TRANSFER],
    )
    def test_zero_total_angle_pull_is_rejected(
        self, test_case: ResolveAngleTransferTestCase
    ) -> None:
        """Explicit angle pulls fail when the allocation has no angle buffers."""
        with pytest.raises(ValueError, match="CIR angles are unavailable"):
            resolve_transfer_buffer(
                _cir_allocations(_CirBufferLayout()),
                _empty_cfr_allocations(),
                "k",
                test_case.buffer_type,
            )


class TestHasCirAngles:
    """Unit tests for the DT-server CIR angle-presence helper."""

    def test_empty_multi_ts_result_has_no_angles(self) -> None:
        """A default MultiTimeStepCIRResult is a valid angle-absent allocation."""
        result = _has_cir_angles(MultiTimeStepCIRResult())
        assert isinstance(result, Success)
        assert result.value is False


# A chunk travels as one gRPC message, so the receive limit of the channel
# that reads it has to cover the chunk plus the message header. The header
# of a transfer chunk is a few dozen bytes; 64 KiB of margin keeps this
# check independent of the field layout.
_TRANSFER_CHUNK_HEADER_MARGIN_BYTES = 64 * 1024

# gRPC's own default receive limit, the one a channel built with stock
# arguments carries.
_GRPC_DEFAULT_MAX_RECEIVE_MESSAGE_BYTES = 4 * 1024 * 1024


def _client_header_path() -> Optional[Path]:
    """Return the client header of this checkout, if it is one."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "client" / "src" / "client.h"
        if candidate.is_file():
            return candidate
    return None


def _client_max_receive_message_bytes(header: Path) -> int:
    """Return the receive limit every Digital Twin channel is built with."""
    match = re.search(
        r"kGrpcMaxReceiveMessageBytes\s*=\s*([0-9*\s]+);", header.read_text()
    )
    assert match is not None, "client.h no longer names kGrpcMaxReceiveMessageBytes"
    limit = 1
    for factor in match.group(1).split("*"):
        limit *= int(factor.strip())
    return limit


def test_a_stock_reader_sets_the_chunk_below_its_receive_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reader that keeps gRPC's stock limit sets the chunk below it.

    The server picks the chunk size and the reader sets the limit on what
    it accepts; a chunk above that limit is rejected on arrival. The
    default chunk is sized for the Digital Twin channels and is larger
    than gRPC's own 4 MiB limit on purpose, so a reader that keeps the
    stock limit either raises it or sets AODT_GRPC_TRANSFER_CHUNK_BYTES
    below 4 MiB. Both halves are checked: the default does not fit the
    stock limit, and a chunk set below it does.
    """
    monkeypatch.delenv("AODT_GRPC_TRANSFER_CHUNK_BYTES", raising=False)
    assert (
        grpc_transfer_chunk_size() + _TRANSFER_CHUNK_HEADER_MARGIN_BYTES
        > _GRPC_DEFAULT_MAX_RECEIVE_MESSAGE_BYTES
    )

    monkeypatch.setenv("AODT_GRPC_TRANSFER_CHUNK_BYTES", str(3 * 1024 * 1024))
    assert (
        grpc_transfer_chunk_size() + _TRANSFER_CHUNK_HEADER_MARGIN_BYTES
        <= _GRPC_DEFAULT_MAX_RECEIVE_MESSAGE_BYTES
    )


def test_the_client_receive_limit_covers_the_default_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Digital Twin clients leave room to raise the chunk size.

    They raise their receive limit well above the default chunk, which is
    what makes AODT_GRPC_TRANSFER_CHUNK_BYTES usable upwards. Keep the two
    defaults consistent when either of them moves.
    """
    monkeypatch.delenv("AODT_GRPC_TRANSFER_CHUNK_BYTES", raising=False)
    header = _client_header_path()
    if header is None:
        pytest.skip("client/src/client.h is not part of this installation")

    assert (
        grpc_transfer_chunk_size() + _TRANSFER_CHUNK_HEADER_MARGIN_BYTES
        <= _client_max_receive_message_bytes(header)
    )

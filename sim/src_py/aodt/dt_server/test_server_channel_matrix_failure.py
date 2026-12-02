# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""A failed channel matrix computation is reported as a failure.

GetChannelMatrix runs the solver through the server's internal call,
which answers with a code: 0 when the channel matrix was written into the
pre-allocated memory, anything else when it was not.  The reply has to
carry that answer.  Checked here without a device: the internal call is
replaced by one that returns a fixed code, and the reply says success
only for 0, names the code otherwise, and fills the processing time in
both cases.
"""

# pylint: disable=protected-access

import logging
from types import SimpleNamespace
from unittest import mock

import pytest

from aodt.connector.omni_messages import StartSimResult
from aodt.dt_server.server import DigitalTwinServerWorker
from aodt.dt_server.server_utils import CFRAllocation
from aodt.dt_server.service_pb2 import (
    REMOTE,
    ChannelMatrixReply,
    ChannelMatrixRequest,
)
from aodt.emsolver import RXInfo, TXInfo  # type: ignore[attr-defined]


def _worker() -> DigitalTwinServerWorker:
    """Return a worker with one RU, one UE, one slot and its CFR memory."""
    worker = DigitalTwinServerWorker()
    ssr = StartSimResult()
    ssr.ru_infos = [TXInfo()]
    ssr.ue_infos = [RXInfo()]
    worker.start_sim_result = ssr
    worker.play_sim_ctx = SimpleNamespace(  # type: ignore[assignment]
        progress=SimpleNamespace(
            tp=SimpleNamespace(
                slot_symbol_mode=True,
                slots_per_batch=1,
                num_time_steps=1,
                batches=1,
            )
        ),
    )
    worker.transport_mode = REMOTE
    worker._cfr_allocations["ru0"] = CFRAllocation(
        device_ptr=0x1000,
        memory_size=64,
        shape=(1, 1, 8),
        ru_idx=0,
        ue_indices=[0],
        is_full_antenna_pair=True,
    )
    return worker


def _request() -> ChannelMatrixRequest:
    """Return a slot 0, batch 0 request for RU 0 and UE 0."""
    request = ChannelMatrixRequest()
    request.batch_index = 0
    request.slot_index = 0
    request.ru_indices.append(0)
    request.ue_indices.add().values.append(0)
    request.is_full_antenna_pair = True
    return request


def _get_channel_matrix(
    worker: DigitalTwinServerWorker, ret: int, monkeypatch: pytest.MonkeyPatch
) -> ChannelMatrixReply:
    """Call the handler with the internal call replaced by one returning ret."""
    monkeypatch.setattr(worker, "_get_channel_matrix", lambda *_args: ret)
    return worker.GetChannelMatrix(_request(), mock.MagicMock())


def test_a_failed_internal_call_is_reported(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A nonzero code gives a failed reply that names it, logged at ERROR."""
    worker = _worker()

    with caplog.at_level(logging.ERROR):
        reply = _get_channel_matrix(worker, -1, monkeypatch)

    assert reply.success is False
    assert reply.message == "channel matrix computation failed (code -1)"
    assert reply.processing_time_ms >= 0.0
    assert not reply.shape, "a failed call describes no output"
    assert any(
        record.levelno == logging.ERROR
        and "channel matrix computation failed (code -1)" in record.getMessage()
        for record in caplog.records
    ), "the failure has to reach the log at ERROR"


def test_a_successful_internal_call_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zero code gives a successful reply with the output's shape."""
    worker = _worker()

    reply = _get_channel_matrix(worker, 0, monkeypatch)

    assert reply.success is True
    assert reply.processing_time_ms >= 0.0
    assert len(reply.shape) == 1
    assert list(reply.shape[0].dimensions) == [1, 1, 8]

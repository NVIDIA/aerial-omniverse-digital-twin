# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retry policy of ``fetch_with_retry`` against the public OSM servers."""

from __future__ import annotations

import pytest
import requests

from aodt_py.downloaders import base


class _Resp:
    def __init__(self, status: int, content: bytes = b"ok") -> None:
        self.status_code = status
        self.content = content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self  # type: ignore[assignment]
            raise err


def _serve(monkeypatch, outcomes):
    """Answer successive GETs from ``outcomes`` (responses or exceptions); record sleeps."""
    calls: list[str] = []
    sleeps: list[float] = []

    def fake_get(url, timeout, headers):
        calls.append(url)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(base.time, "sleep", lambda s: sleeps.append(s))
    return calls, sleeps


def test_client_error_is_not_retried(monkeypatch):
    calls, sleeps = _serve(monkeypatch, [_Resp(406)])
    with pytest.raises(RuntimeError, match="HTTP 406"):
        base.fetch_with_retry("https://x/api/map", max_retries=3)
    assert len(calls) == 1
    assert sleeps == []


def test_rate_limit_waits_at_least_the_minimum(monkeypatch):
    calls, sleeps = _serve(monkeypatch, [_Resp(429), _Resp(200, b"data")])
    assert base.fetch_with_retry("https://x/api/map", max_retries=3) == b"data"
    assert len(calls) == 2
    assert sleeps == [base.MIN_RETRY_WAIT_S]


def test_server_errors_and_network_errors_are_retried(monkeypatch):
    calls, sleeps = _serve(
        monkeypatch,
        [_Resp(502), requests.ConnectionError("refused"), _Resp(200, b"data")],
    )
    assert base.fetch_with_retry("https://x/api/map", max_retries=3) == b"data"
    assert len(calls) == 3
    assert sleeps == [base.MIN_RETRY_WAIT_S, base.MIN_RETRY_WAIT_S]


def test_gives_up_after_max_retries(monkeypatch):
    calls, sleeps = _serve(monkeypatch, [_Resp(429), _Resp(429), _Resp(429)])
    with pytest.raises(RuntimeError, match="HTTP 429"):
        base.fetch_with_retry("https://x/api/map", max_retries=3)
    assert len(calls) == 3
    assert len(sleeps) == 2


def test_backoff_grows_past_the_minimum(monkeypatch):
    calls, sleeps = _serve(monkeypatch, [_Resp(503), _Resp(503), _Resp(200)])
    base.fetch_with_retry("https://x/api/map", max_retries=3, backoff_base=8.0)
    assert sleeps == [base.MIN_RETRY_WAIT_S, 64.0]

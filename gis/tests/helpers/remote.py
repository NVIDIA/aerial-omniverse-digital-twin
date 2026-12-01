# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify Overpass / Terrarium failures that tests may skip."""

from __future__ import annotations

_RETRYABLE_REMOTE_MSG = (
    "timeout",
    "timed out",
    "connection refused",
    "connection reset",
    "connection aborted",
    "network is unreachable",
    "name or service not known",
    "temporary failure in name resolution",
    "max retries exceeded",
    "failed to resolve",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "too many requests",
    "internal server error",
    "server error",
    "http error 408",
    "http error 429",
    "http error 500",
    "http error 502",
    "http error 503",
    "http error 504",
    "overpass",
    "terrarium",
)


def is_retryable_remote_error(exc: BaseException) -> bool:
    """True when a remote OSM/DEM fetch failed for a retryable outage.

    Missing ``osm_file`` and other local API/contract errors are not skipped.
    """
    msg = str(exc).lower()
    if "requires osm_file" in msg:
        return False
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("timeout", "connection", "urlerror")):
        return True
    return any(tok in msg for tok in _RETRYABLE_REMOTE_MSG)

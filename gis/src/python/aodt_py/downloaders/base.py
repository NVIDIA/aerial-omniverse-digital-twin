# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base downloader with retry logic and file caching."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class Downloader(Protocol):
    """Protocol for external data downloaders."""

    def download(
        self,
        bounds: tuple[float, float, float, float],
        output_path: Path,
    ) -> Path:
        """Fetch data for *bounds* and write to *output_path*.

        Returns the path to the downloaded file.  If the file already
        exists and caching is enabled, the download is skipped.
        """
        ...


# Shortest pause before retrying a failed request. The public Overpass
# servers ban clients that retry into a 429 faster than this, and ask for
# the same restraint after a 5xx.
MIN_RETRY_WAIT_S = 30.0


def _is_retryable(exc: Exception) -> bool:
    """Whether a failed request may succeed on a retry.

    Rate limiting (429) and server-side errors (5xx) are transient; any
    other client error (400 bad request, 406 client banned, ...) is not and
    retrying it only hurts: Overpass bans clients that repeat them.
    """
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if status is None:
        return True
    return status == 429 or status >= 500


def fetch_with_retry(
    url: str,
    *,
    max_retries: int = 3,
    backoff_base: float = 2.0,
    timeout: int = 120,
    data: bytes | None = None,
    min_retry_wait: float = MIN_RETRY_WAIT_S,
) -> bytes:
    """HTTP GET/POST with exponential-backoff retry.

    Parameters
    ----------
    url : str
        The URL to fetch.
    max_retries : int
        Total number of attempts.
    backoff_base : float
        Multiplier for exponential wait between retries.
    timeout : int
        Request timeout in seconds.
    data : bytes, optional
        If provided, a POST request is made with this body.
    min_retry_wait : float
        Shortest wait between attempts, in seconds.

    Returns
    -------
    bytes
        Response content.
    """
    import requests

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            if data is not None:
                resp = requests.post(
                    url, data=data, timeout=timeout,
                    headers={"User-Agent": "aodt-gis-downloader"},
                )
            else:
                resp = requests.get(
                    url, timeout=timeout,
                    headers={"User-Agent": "aodt-gis-downloader"},
                )
            resp.raise_for_status()
            return resp.content
        except Exception as exc:
            last_exc = exc
            if not _is_retryable(exc):
                logger.error("Download failed and will not be retried: %s", exc)
                break
            if attempt < max_retries:
                wait = max(min_retry_wait, backoff_base ** attempt)
                logger.warning(
                    "Download attempt %d/%d failed (%s). Retrying in %.1fs...",
                    attempt, max_retries, exc, wait,
                )
                time.sleep(wait)
            else:
                logger.error(
                    "Download failed after %d attempts: %s", max_retries, exc,
                )
    raise RuntimeError(f"Download failed: {last_exc}") from last_exc

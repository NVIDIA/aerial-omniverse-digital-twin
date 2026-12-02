# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download OSM data via the Overpass XAPI-compatible endpoint."""

from __future__ import annotations

import logging
from pathlib import Path

from .base import fetch_with_retry

logger = logging.getLogger(__name__)

OVERPASS_SERVERS = [
    "https://overpass-api.de",
    "https://overpass.kumi.systems",
]

XAPI_MAP_PATH = "/api/map?bbox={min_lon},{min_lat},{max_lon},{max_lat}"


class OverpassDownloader:
    """Fetch raw OSM XML for a bounding box and save as ``.osm``.

    Uses the XAPI-compatible ``/api/map`` endpoint, which returns all OSM
    elements in the bounding box.
    """

    def __init__(
        self,
        *,
        server: str | None = None,
        max_retries: int = 3,
        timeout: int = 120,
        cache: bool = True,
    ) -> None:
        self.server = server or OVERPASS_SERVERS[0]
        self.max_retries = max_retries
        self.timeout = timeout
        self.cache = cache

    def download(
        self,
        bounds: tuple[float, float, float, float],
        output_path: Path,
    ) -> Path:
        """Download OSM data for *bounds* and save to *output_path*.

        Parameters
        ----------
        bounds : tuple
            ``(minLon, minLat, maxLon, maxLat)`` in WGS-84.
        output_path : Path
            Destination file path (typically ``*.osm``).

        Returns
        -------
        Path
            The path to the saved ``.osm`` file.
        """
        output_path = Path(output_path)

        if self.cache and output_path.exists() and output_path.stat().st_size > 0:
            logger.info("OSM file already cached: %s", output_path)
            return output_path

        output_path.parent.mkdir(parents=True, exist_ok=True)

        min_lon, min_lat, max_lon, max_lat = bounds
        url = self.server + XAPI_MAP_PATH.format(
            min_lon=min_lon, min_lat=min_lat,
            max_lon=max_lon, max_lat=max_lat,
        )

        logger.info(
            "Downloading OSM data: bounds=(%.6f, %.6f, %.6f, %.6f) \u2192 %s",
            min_lon, min_lat, max_lon, max_lat, output_path,
        )

        content = self._fetch_with_fallback(url, bounds)

        output_path.write_bytes(content)
        size_kb = len(content) / 1024
        logger.info("OSM download complete: %.1f KB \u2192 %s", size_kb, output_path)
        return output_path

    def _fetch_with_fallback(
        self,
        primary_url: str,
        bounds: tuple[float, float, float, float],
    ) -> bytes:
        """Try the primary server, fall back to alternates on failure."""
        try:
            return fetch_with_retry(
                primary_url,
                max_retries=self.max_retries,
                timeout=self.timeout,
            )
        except RuntimeError:
            pass

        min_lon, min_lat, max_lon, max_lat = bounds
        for server in OVERPASS_SERVERS:
            if server == self.server:
                continue
            fallback_url = server + XAPI_MAP_PATH.format(
                min_lon=min_lon, min_lat=min_lat,
                max_lon=max_lon, max_lat=max_lat,
            )
            logger.info("Trying fallback server: %s", server)
            try:
                return fetch_with_retry(
                    fallback_url,
                    max_retries=2,
                    timeout=self.timeout,
                )
            except RuntimeError:
                continue

        raise RuntimeError(
            f"All Overpass servers failed for bounds "
            f"({min_lon}, {min_lat}, {max_lon}, {max_lat})"
        )

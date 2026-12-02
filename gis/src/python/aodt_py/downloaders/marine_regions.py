# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download marine water polygons from the Marine Regions WFS.

Uses the ``MarineRegions:eez_iho`` layer (EEZ x IHO Sea Areas intersection)
to retrieve coastline-bounded marine water polygons for vegetation exclusion
in coastal scenes.  Inland water bodies (lakes, rivers) are NOT covered by
this source — those come from ``map.osm`` parsing.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from urllib.parse import urlencode

from shapely.geometry import MultiPolygon, Polygon, box as shp_box, shape

from .base import fetch_with_retry

logger = logging.getLogger(__name__)

WFS_ENDPOINT = "https://geo.vliz.be/geoserver/MarineRegions/wfs"
WFS_LAYER = "MarineRegions:eez_iho"

_MAX_BBOX_COVERAGE = 0.90


def download_marine_water(
    bounds: tuple[float, float, float, float],
    *,
    cache_path: Path | None = None,
    timeout: int = 60,
    max_retries: int = 2,
) -> list[Polygon] | None:
    """Fetch marine water polygons from the Marine Regions WFS.

    Parameters
    ----------
    bounds
        ``(minLon, minLat, maxLon, maxLat)`` in WGS-84.
    cache_path
        Optional path to cache the raw GeoJSON response.
    timeout
        HTTP request timeout in seconds.
    max_retries
        Number of retry attempts on failure.

    Returns
    -------
    list[Polygon] | None
        Marine water polygons clipped to *bounds*, or ``None`` on failure
        (so the pipeline can proceed with ``map.osm`` water only).
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists() and cache_path.stat().st_size > 0:
            logger.debug("Marine water cache hit: %s", cache_path)
            try:
                data = json.loads(cache_path.read_text())
                return _parse_geojson_features(data, bounds)
            except Exception:
                logger.warning("Cached marine water JSON invalid, re-downloading")

    min_lon, min_lat, max_lon, max_lat = bounds

    params = {
        "service": "WFS",
        "version": "1.0.0",
        "request": "GetFeature",
        "typeName": WFS_LAYER,
        "outputFormat": "application/json",
        "bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}",
    }
    url = WFS_ENDPOINT + "?" + urlencode(params)

    logger.debug(
        "Downloading marine water polygons from Marine Regions WFS: "
        "bounds=(%.6f, %.6f, %.6f, %.6f)",
        min_lon, min_lat, max_lon, max_lat,
    )

    try:
        raw = fetch_with_retry(url, max_retries=max_retries, timeout=timeout)
    except RuntimeError as exc:
        logger.warning("Marine Regions WFS request failed: %s", exc)
        return None

    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning("Marine Regions response is not valid JSON: %s", exc)
        return None

    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(raw)
        except OSError:
            pass

    polys = _parse_geojson_features(data, bounds)
    logger.debug(
        "Marine water polygons: %d feature(s) clipped to scene bbox", len(polys),
    )
    return polys if polys else None


def _parse_geojson_features(
    data: dict,
    bounds: tuple[float, float, float, float],
) -> list[Polygon]:
    """Extract polygons from a GeoJSON FeatureCollection, clip to *bounds*."""
    min_lon, min_lat, max_lon, max_lat = bounds
    bbox_poly = shp_box(min_lon, min_lat, max_lon, max_lat)
    bbox_area = bbox_poly.area

    clipped: list[Polygon] = []
    dropped = 0

    for feature in data.get("features", []):
        geom = feature.get("geometry")
        if not geom:
            continue
        try:
            poly = shape(geom)
        except Exception:
            continue
        if poly.is_empty:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
            if poly.is_empty:
                continue

        try:
            clipped_geom = poly.intersection(bbox_poly)
        except Exception:
            continue
        if clipped_geom.is_empty:
            continue
        if not clipped_geom.is_valid:
            clipped_geom = clipped_geom.buffer(0)
        if clipped_geom.is_empty:
            continue

        parts = (
            list(clipped_geom.geoms)
            if isinstance(clipped_geom, MultiPolygon)
            else [clipped_geom]
        )
        for part in parts:
            if not isinstance(part, Polygon) or part.is_empty:
                continue
            if bbox_area > 0 and part.area / bbox_area > _MAX_BBOX_COVERAGE:
                dropped += 1
                continue
            clipped.append(part)

        name = (feature.get("properties") or {}).get("marregion", "")
        if name:
            part_count = len([p for p in parts if isinstance(p, Polygon) and not p.is_empty])
            if part_count > 0:
                logger.debug("  Marine region: %s (%d polygon(s) after clip)", name, part_count)

    if dropped:
        logger.debug(
            "Dropped %d marine polygon(s) covering >%.0f%% of bbox",
            dropped, _MAX_BBOX_COVERAGE * 100,
        )

    return clipped

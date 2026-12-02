# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download water polygons from ESA WorldCover 10m land cover.

Reads the ``permanent water bodies`` class (code 80) from Cloud
Optimized GeoTIFFs hosted on AWS S3.  Only the scene bbox window is
fetched — no full tile download.

This source is **independent of OpenStreetMap** and fills gaps where
OSM volunteers have not mapped water bodies (harbor basins, coastal
inlets, small ponds).  It supplements both ``map.osm`` parsed water
and Marine Regions marine polygons.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
from shapely.geometry import MultiPolygon, Polygon, box as shp_box

logger = logging.getLogger(__name__)

_S3_BASE = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
    "/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)
_S3_BASE_V100 = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
    "/v100/2020/map/ESA_WorldCover_10m_2020_v100_{tile}_Map.tif"
)

WATER_CLASS = 80
_TILE_SIZE_DEG = 3
_MAX_BBOX_COVERAGE = 0.90


def _tile_name(lat: float, lon: float) -> str:
    """Return ESA WorldCover tile name for the 3x3° tile containing *(lat, lon)*.

    Tile names encode the lower-left corner of the 3° grid cell.
    """
    lat_floor = int(math.floor(lat / _TILE_SIZE_DEG) * _TILE_SIZE_DEG)
    lon_floor = int(math.floor(lon / _TILE_SIZE_DEG) * _TILE_SIZE_DEG)

    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"{ns}{abs(lat_floor):02d}{ew}{abs(lon_floor):03d}"


def download_worldcover_water(
    bounds: tuple[float, float, float, float],
    *,
    cache_path: Path | None = None,
    timeout: int = 30,
) -> list[Polygon] | None:
    """Fetch water polygons from ESA WorldCover for *bounds*.

    Parameters
    ----------
    bounds
        ``(minLon, minLat, maxLon, maxLat)`` in WGS-84.
    cache_path
        Optional path to cache the polygonized GeoJSON.
    timeout
        ``GDAL_HTTP_TIMEOUT`` for the COG read (seconds).

    Returns
    -------
    list[Polygon] | None
        Water polygons clipped to *bounds*, or ``None`` on failure.
    """
    import json

    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists() and cache_path.stat().st_size > 0:
            logger.debug("WorldCover water cache hit: %s", cache_path)
            try:
                data = json.loads(cache_path.read_text())
                return _parse_cached(data, bounds)
            except Exception:
                logger.warning("Cached WorldCover JSON invalid, re-downloading")

    min_lon, min_lat, max_lon, max_lat = bounds
    center_lat = (min_lat + max_lat) / 2.0
    center_lon = (min_lon + max_lon) / 2.0
    tile = _tile_name(center_lat, center_lon)

    logger.debug(
        "Downloading ESA WorldCover water (tile %s): "
        "bounds=(%.6f, %.6f, %.6f, %.6f)",
        tile, min_lon, min_lat, max_lon, max_lat,
    )

    polys = None
    for url_tpl in (_S3_BASE, _S3_BASE_V100):
        url = url_tpl.format(tile=tile)
        try:
            polys = _read_water_from_cog(url, bounds, timeout=timeout)
            break
        except Exception as exc:
            logger.debug("WorldCover tile %s at %s failed: %s", tile, url, exc)

    if polys is None:
        logger.warning("ESA WorldCover: could not read tile %s", tile)
        return None

    logger.debug(
        "ESA WorldCover water: %d polygon(s) covering scene bbox", len(polys),
    )

    if cache_path is not None and polys:
        _write_cache(cache_path, polys)

    return polys if polys else None


def _read_water_from_cog(
    url: str,
    bounds: tuple[float, float, float, float],
    timeout: int = 30,
) -> list[Polygon]:
    """Read water class from a COG URL, polygonize, and clip to *bounds*."""
    import os
    os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
    import rasterio
    import rasterio.session
    from rasterio.windows import from_bounds
    from rasterio.features import shapes as rio_shapes

    min_lon, min_lat, max_lon, max_lat = bounds
    bbox_poly = shp_box(min_lon, min_lat, max_lon, max_lat)
    bbox_area = bbox_poly.area

    env_opts = {
        "GDAL_HTTP_TIMEOUT": str(timeout),
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "AWS_NO_SIGN_REQUEST": "YES",
    }

    with rasterio.Env(session=rasterio.session.DummySession(), **env_opts):
        with rasterio.open(url) as src:
            window = from_bounds(min_lon, min_lat, max_lon, max_lat,
                                 transform=src.transform)
            data = src.read(1, window=window)
            win_transform = src.window_transform(window)

    water_mask = (data == WATER_CLASS).astype(np.uint8)
    water_pixels = int(water_mask.sum())
    total_pixels = int(data.size)

    if water_pixels == 0:
        logger.debug("  WorldCover: no water pixels in bbox")
        return []

    logger.debug(
        "  WorldCover: %d/%d pixels classified as water (%.1f%%)",
        water_pixels, total_pixels, 100 * water_pixels / total_pixels,
    )

    polys: list[Polygon] = []
    for geom, val in rio_shapes(water_mask, mask=water_mask == 1,
                                transform=win_transform):
        if val != 1:
            continue
        from shapely.geometry import shape
        p = shape(geom)
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty:
            continue
        try:
            clipped = p.intersection(bbox_poly)
        except Exception:
            continue
        if clipped.is_empty:
            continue

        parts = (
            list(clipped.geoms) if isinstance(clipped, MultiPolygon) else [clipped]
        )
        for part in parts:
            if not isinstance(part, Polygon) or part.is_empty:
                continue
            if bbox_area > 0 and part.area / bbox_area > _MAX_BBOX_COVERAGE:
                continue
            polys.append(part)

    return polys


def _write_cache(cache_path: Path, polys: list[Polygon]) -> None:
    """Cache polygons as a simple GeoJSON FeatureCollection."""
    import json
    from shapely.geometry import mapping

    features = [
        {
            "type": "Feature",
            "properties": {"source": "ESA_WorldCover"},
            "geometry": mapping(p),
        }
        for p in polys
    ]
    geojson = {"type": "FeatureCollection", "features": features}
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(geojson))
    except OSError:
        pass


def _parse_cached(
    data: dict,
    bounds: tuple[float, float, float, float],
) -> list[Polygon]:
    """Reload polygons from a cached GeoJSON."""
    from shapely.geometry import shape

    min_lon, min_lat, max_lon, max_lat = bounds
    bbox_poly = shp_box(min_lon, min_lat, max_lon, max_lat)

    polys: list[Polygon] = []
    for feat in data.get("features", []):
        geom = feat.get("geometry")
        if not geom:
            continue
        try:
            p = shape(geom)
        except Exception:
            continue
        if p.is_empty:
            continue
        if not p.is_valid:
            p = p.buffer(0)
        try:
            clipped = p.intersection(bbox_poly)
        except Exception:
            continue
        if clipped.is_empty:
            continue
        if isinstance(clipped, MultiPolygon):
            polys.extend(g for g in clipped.geoms
                         if isinstance(g, Polygon) and not g.is_empty)
        elif isinstance(clipped, Polygon):
            polys.append(clipped)
    return polys

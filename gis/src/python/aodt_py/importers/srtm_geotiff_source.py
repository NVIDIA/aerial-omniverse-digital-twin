# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch Mapzen Skadi SRTM (.hgt.gz) tiles and build a GeoTIFF mosaic."""

from __future__ import annotations

import gzip
import math
from pathlib import Path

import numpy as np
import requests

from .terrarium_geotiff_source import create_geotiff, merge_geotiffs

_SKADI_BASE = "https://s3.amazonaws.com/elevation-tiles-prod/skadi"
_SRTM_VOID = -32768


def skadi_tile_name(lat: int, lon: int) -> str:
    """Return the Skadi HGT tile name for a 1° cell (e.g. ``N37W122``)."""
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{ns}{abs(lat):02d}{ew}{abs(lon):03d}"


def skadi_tile_bounds(lat: int, lon: int) -> tuple[float, float, float, float]:
    """Return WGS-84 ``(west, south, east, north)`` bounds of a 1° Skadi tile."""
    return float(lon), float(lat), float(lon + 1), float(lat + 1)


def get_skadi_tiles_for_bbox(
    min_lon: float, min_lat: float, max_lon: float, max_lat: float,
) -> list[tuple[str, int, int]]:
    """Return ``(name, lat, lon)`` for every 1° Skadi tile overlapping the bbox."""
    lat_min = int(math.floor(min_lat))
    lat_max = int(math.ceil(max_lat)) - 1
    lon_min = int(math.floor(min_lon))
    lon_max = int(math.ceil(max_lon)) - 1
    tiles: list[tuple[str, int, int]] = []
    for lat in range(lat_min, lat_max + 1):
        for lon in range(lon_min, lon_max + 1):
            tiles.append((skadi_tile_name(lat, lon), lat, lon))
    return tiles


def _decode_hgt(data: bytes) -> np.ndarray:
    """Decode big-endian int16 HGT bytes into a square float32 grid (voids as NaN)."""
    samples = len(data) // 2
    side = int(round(math.sqrt(samples)))
    if side * side != samples:
        raise ValueError(f"Invalid HGT size: {samples} samples")
    raw = np.frombuffer(data, dtype=">i2").reshape(side, side)
    elev = raw.astype(np.float32)
    elev[raw == _SRTM_VOID] = np.nan
    return elev


def fetch_skadi_tile(name: str) -> np.ndarray:
    """Download and decode a gzipped Skadi ``.hgt`` tile to a float32 elevation array."""
    band = name[:3]
    url = f"{_SKADI_BASE}/{band}/{name}.hgt.gz"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return _decode_hgt(gzip.decompress(response.content))


def fetch_srtm_mosaic(
    bounds: tuple[float, float, float, float],
    output_path: Path,
) -> Path:
    """Download Skadi tiles covering *bounds* and merge them into a GeoTIFF."""
    min_lon, min_lat, max_lon, max_lat = bounds
    tiles = get_skadi_tiles_for_bbox(min_lon, min_lat, max_lon, max_lat)
    if not tiles:
        raise ValueError("No Skadi tiles found for bounds")
    tile_paths: list[Path] = []
    tile_dir = output_path.parent
    tile_dir.mkdir(parents=True, exist_ok=True)
    for name, lat, lon in tiles:
        elevation = fetch_skadi_tile(name)
        p = tile_dir / f"tile_{name}.tif"
        create_geotiff(elevation, skadi_tile_bounds(lat, lon), p)
        tile_paths.append(p)
    merge_geotiffs(tile_paths, output_path)
    return output_path

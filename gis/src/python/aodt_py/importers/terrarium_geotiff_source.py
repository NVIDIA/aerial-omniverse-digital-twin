# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch AWS Terrarium tiles and build a GeoTIFF mosaic."""

from __future__ import annotations

import math
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.crs import CRS
from rasterio.merge import merge as rasterio_merge
from rasterio.transform import from_bounds


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    """Convert WGS-84 lon/lat to Web Mercator ``(x, y)`` tile indices at *zoom*."""
    n = 2.0 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def get_tiles_for_bbox(
    min_lon: float, min_lat: float, max_lon: float, max_lat: float, zoom: int
) -> list[tuple[int, int]]:
    """Return ``(x, y)`` Terrarium tile indices covering the bbox at *zoom*."""
    x_min, y_max = lonlat_to_tile(min_lon, min_lat, zoom)
    x_max, y_min = lonlat_to_tile(max_lon, max_lat, zoom)
    return [(x, y) for x in range(x_min, x_max + 1) for y in range(y_min, y_max + 1)]


def tile_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """Return WGS-84 ``(west, south, east, north)`` bounds of a Web Mercator tile."""
    n = 2.0 ** z
    lon_west = x / n * 360.0 - 180.0
    lon_east = (x + 1) / n * 360.0 - 180.0
    lat_rad_north = math.atan(math.sinh(math.pi * (1 - 2 * y / n)))
    lat_rad_south = math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n)))
    lat_north = math.degrees(lat_rad_north)
    lat_south = math.degrees(lat_rad_south)
    return lon_west, lat_south, lon_east, lat_north


_WEBMERC_R = 6378137.0


def tile_bounds_3857(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """Return EPSG:3857 ``(west, south, east, north)`` bounds of a tile.

    The tile grid is linear in Web Mercator, so these bounds are exact.
    """
    n = 2.0 ** z
    span = 2.0 * math.pi * _WEBMERC_R / n
    west = -math.pi * _WEBMERC_R + x * span
    east = west + span
    north = math.pi * _WEBMERC_R - y * span
    south = north - span
    return west, south, east, north


def fetch_terrarium_tile(z: int, x: int, y: int) -> np.ndarray:
    """Download a Terrarium PNG and decode RGB to a float32 EGM96 elevation array."""
    url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    img = Image.open(BytesIO(response.content))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img_array = np.array(img)
    if img_array.ndim != 3 or img_array.shape[2] < 3:
        raise ValueError(
            f"Terrarium tile z={z} x={x} y={y} returned invalid image "
            f"(shape={img_array.shape}): {url}"
        )
    r = img_array[:, :, 0].astype(np.float32)
    g = img_array[:, :, 1].astype(np.float32)
    b = img_array[:, :, 2].astype(np.float32)
    return (r * 256.0 + g + b / 256.0) - 32768.0


def create_geotiff(
    elevation: np.ndarray,
    bounds: tuple[float, float, float, float],
    output_path: Path,
    *,
    epsg: int = 4326,
) -> None:
    """Write an elevation array as a GeoTIFF covering *bounds* in CRS *epsg*."""
    west, south, east, north = bounds
    height, width = elevation.shape
    transform = from_bounds(west, south, east, north, width, height)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=rasterio.float32,
        crs=CRS.from_epsg(epsg),
        transform=transform,
        compress="lzw",
        tiled=True,
        nodata=-9999,
    ) as dst:
        dst.write(elevation.astype(rasterio.float32), 1)


def merge_geotiffs(input_files: list[Path], output_path: Path) -> None:
    """Mosaic *input_files* into a single GeoTIFF at *output_path*."""
    if not input_files:
        raise ValueError("input_files must contain at least one file")
    with ExitStack() as stack:
        srcs = [stack.enter_context(rasterio.open(p)) for p in input_files]
        mosaic, out_transform = rasterio_merge(srcs)
        out_meta = srcs[0].meta.copy()
        out_meta.update(
            {
                "driver": "GTiff",
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": out_transform,
                "compress": "lzw",
                "tiled": True,
            }
        )
        with rasterio.open(output_path, "w", **out_meta) as dest:
            dest.write(mosaic)


def fetch_terrarium_mosaic(
    bounds: tuple[float, float, float, float],
    zoom: int,
    output_path: Path,
) -> Path:
    """Download Terrarium tiles covering *bounds* at *zoom* and merge into a GeoTIFF."""
    min_lon, min_lat, max_lon, max_lat = bounds
    tiles = get_tiles_for_bbox(min_lon, min_lat, max_lon, max_lat, zoom)
    if not tiles:
        raise ValueError("No Terrarium tiles found for bounds")
    tile_paths: list[Path] = []
    tile_dir = output_path.parent
    tile_dir.mkdir(parents=True, exist_ok=True)
    for x, y in tiles:
        elevation = fetch_terrarium_tile(zoom, x, y)
        p = tile_dir / f"tile_{zoom}_{x}_{y}.tif"
        create_geotiff(elevation, tile_bounds_3857(zoom, x, y), p, epsg=3857)
        tile_paths.append(p)
    merge_geotiffs(tile_paths, output_path)
    return output_path

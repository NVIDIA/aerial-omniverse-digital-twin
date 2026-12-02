# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import terrain from GeoTIFF (DEM / elevation raster) via rasterio."""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.fill import fillnodata

from ..scene_data import TerrainMesh

logger = logging.getLogger(__name__)


def _sanitize_elevation(data: np.ndarray, nodata: float | None) -> np.ndarray:
    """Replace nodata/outliers and clamp to a robust percentile range."""
    out = np.asarray(data, dtype=np.float64).copy()
    invalid = ~np.isfinite(out)
    if nodata is not None:
        invalid |= (out == nodata)
    # Common DEM corruption/sentinel patterns.
    invalid |= (out < -1e4)
    invalid |= (out > 1e6)

    valid = out[~invalid]
    fill = float(np.median(valid)) if valid.size else 0.0
    out[invalid] = fill

    p1, p99 = np.percentile(out, [1.0, 99.0])
    margin = max(50.0, (p99 - p1) * 0.5)
    z_min, z_max = p1 - margin, p99 + margin
    np.clip(out, z_min, z_max, out=out)
    return out


def _build_grid_mesh(
    xs: np.ndarray,
    ys: np.ndarray,
    elevation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a triangulated mesh from a regular grid of elevations.

    Args:
        xs: 1-D array of X coordinates for each column.
        ys: 1-D array of Y coordinates for each row.
        elevation: 2-D array (rows, cols) of Z values.

    Returns:
        vertices (N, 3) float64, indices (M,) uint32
    """
    rows, cols = elevation.shape
    xx, yy = np.meshgrid(xs, ys)
    vertices = np.column_stack((
        xx.ravel(),
        yy.ravel(),
        elevation.ravel(),
    )).astype(np.float64)

    # Two triangles per grid cell:
    #   row_idx * cols + col_idx  =>  vertex index
    r = np.arange(rows - 1)
    c = np.arange(cols - 1)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    rr = rr.ravel()
    cc = cc.ravel()

    tl = rr * cols + cc
    tr = tl + 1
    bl = tl + cols
    br = bl + 1

    tri1 = np.column_stack((tl, bl, tr))
    tri2 = np.column_stack((tr, bl, br))
    indices = np.concatenate((tri1, tri2), axis=0).ravel().astype(np.uint32)

    return vertices, indices


def _pixel_size_meters(
    crs,
    transform,
    width: int,
    height: int,
    res_x: float,
    res_y: float,
) -> tuple[float, float]:
    """Return pixel width and height in metres, measured geodesically at the
    raster centre (projected units such as Web Mercator are not ground metres)."""
    if crs is None:
        return res_x, res_y

    import pyproj

    src_crs = pyproj.CRS(crs)

    center_col = width / 2.0
    center_row = height / 2.0
    cx = transform.c + (center_col + 0.5) * transform.a
    cy = transform.f + (center_row + 0.5) * transform.e

    # Pixel size is intrinsic to the projection: transform to the raster's own
    # geographic base CRS (same datum, pure inverse projection — no grids, no
    # ballpark ops) and measure geodesics on that CRS's ellipsoid.
    e = src_crs.ellipsoid
    geod = (
        pyproj.Geod(a=e.semi_major_metre, rf=e.inverse_flattening)
        if e is not None
        else pyproj.Geod(ellps="WGS84")
    )

    if src_crs.is_geographic:
        lon0, lat0 = cx, cy
        lon1, lat1 = cx + res_x, cy
        lon2, lat2 = cx, cy + res_y
    else:
        geodetic = src_crs.geodetic_crs or pyproj.CRS.from_epsg(4326)
        to_geodetic = pyproj.Transformer.from_crs(src_crs, geodetic, always_xy=True)
        lon0, lat0 = to_geodetic.transform(cx, cy)
        lon1, lat1 = to_geodetic.transform(cx + res_x, cy)
        lon2, lat2 = to_geodetic.transform(cx, cy + res_y)

    _, _, ew_dist = geod.inv(lon0, lat0, lon1, lat1)
    _, _, ns_dist = geod.inv(lon0, lat0, lon2, lat2)
    if not (math.isfinite(ew_dist) and math.isfinite(ns_dist)):
        raise ValueError(
            f"Could not measure pixel size for CRS {src_crs.to_string()!r} "
            f"at raster centre ({cx}, {cy})"
        )
    return abs(ew_dist), abs(ns_dist)


class GeoTiffTerrainImporter:
    """Reads a GeoTIFF DEM and returns a triangulated TerrainMesh.

    Keyword args accepted by ``run()``:
        files:          List with a single GeoTIFF path.
        max_resolution: Target pixel size in meters.  If the raster is
                        finer, it is downsampled (bilinear).  ``None``
                        keeps native resolution.
        bbox:           Optional (west, south, east, north) in the
                        raster's native CRS to read only a window.
        source_crs:     Override the raster's declared CRS.
    """

    def run(
        self,
        *,
        files: list[str],
        max_resolution: Optional[float] = None,
        bbox: Optional[tuple[float, float, float, float]] = None,
        source_crs: Optional[str] = None,
        **_kwargs,
    ) -> TerrainMesh:
        """Read a GeoTIFF DEM and return a triangulated :class:`TerrainMesh`."""
        if not files:
            raise ValueError("GeoTIFF importer requires at least one file")
        path = files[0]
        if len(files) > 1:
            logger.warning("GeoTIFF importer uses only the first file; ignoring %d extra", len(files) - 1)

        with rasterio.open(path) as src:
            crs = src.crs
            effective_crs_str = source_crs or (str(crs) if crs else None)
            if effective_crs_str is None:
                raise ValueError(
                    f"GeoTIFF '{path}' has no CRS tag and no source CRS was "
                    "given, so its coordinates cannot be placed: pass "
                    "terrain_epsg (--terrain_epsg, or --terrain-epsg for "
                    "cli_aodt_usd) with the EPSG code of the raster"
                )
            if source_crs is not None:
                logger.info("GeoTIFF: using explicit source CRS %s (overriding %s)", source_crs, crs)
            native_res_x = abs(src.transform.a)
            native_res_y = abs(src.transform.e)
            logger.info("GeoTIFF: %s (%dx%d, res %.4f x %.4f, CRS %s)",
                        path, src.width, src.height,
                        native_res_x, native_res_y, crs)

            window = None
            if bbox is not None:
                from rasterio.windows import from_bounds
                window = from_bounds(*bbox, transform=src.transform)
                logger.debug("GeoTIFF: windowed read bbox %s", bbox)

            if window is not None:
                base_h = int(window.height)
                base_w = int(window.width)
                res_transform = src.window_transform(window)
            else:
                base_h = src.height
                base_w = src.width
                res_transform = src.transform

            res_m_x, res_m_y = _pixel_size_meters(
                effective_crs_str, res_transform, base_w, base_h, native_res_x, native_res_y,
            )

            if max_resolution is not None and max_resolution > max(res_m_x, res_m_y):
                factor_x = max_resolution / res_m_x
                factor_y = max_resolution / res_m_y
                out_h = max(1, math.ceil(base_h / factor_y))
                out_w = max(1, math.ceil(base_w / factor_x))
                logger.debug(
                    "GeoTIFF: downsampling %dx%d -> %dx%d "
                    "(native %.2fm x %.2fm, target %.1fm)",
                    base_w, base_h, out_w, out_h, res_m_x, res_m_y, max_resolution,
                )
            else:
                out_h = None
                out_w = None

            read_kwargs: dict = {"indexes": 1, "window": window}
            if out_h is not None:
                read_kwargs["out_shape"] = (out_h, out_w)
                read_kwargs["resampling"] = Resampling.bilinear

            elevation = src.read(**read_kwargs).astype(np.float64)

            # Resolve the actual transform for the pixels we read
            if window is not None:
                read_transform = src.window_transform(window)
            else:
                read_transform = src.transform

            if out_h is not None:
                actual_res_x = (read_transform.a * base_w) / elevation.shape[1]
                actual_res_y = abs(read_transform.e * base_h) / elevation.shape[0]
                from rasterio.transform import from_origin
                read_transform = from_origin(
                    read_transform.c,
                    read_transform.f,
                    actual_res_x,
                    abs(actual_res_y),
                )
            else:
                actual_res_x = abs(read_transform.a)
                actual_res_y = abs(read_transform.e)

            nodata = src.nodata

        rows, cols = elevation.shape
        logger.info("GeoTIFF: read %d x %d pixels (res %.4f x %.4f)",
                    cols, rows, actual_res_x, actual_res_y)

        # Fill nodata holes with inverse-distance interpolation, then sanitize outliers.
        invalid_mask = ~np.isfinite(elevation)
        if nodata is not None:
            invalid_mask |= (elevation == nodata)
        invalid_mask |= (elevation < -1e4)
        invalid_mask |= (elevation > 1e6)
        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            valid_mask = (~invalid_mask).astype(np.uint8)
            if int(valid_mask.sum()) > 0:
                fillnodata(elevation, mask=valid_mask, max_search_distance=100)
            logger.debug("GeoTIFF: interpolated %d invalid/nodata pixels", invalid_count)

        elevation = _sanitize_elevation(elevation, nodata)

        # Build pixel-center coordinates
        xs = np.array([read_transform.c + (col + 0.5) * read_transform.a for col in range(cols)])
        ys = np.array([read_transform.f + (row + 0.5) * read_transform.e for row in range(rows)])

        vertices, indices = _build_grid_mesh(xs, ys, elevation)
        logger.info("GeoTIFF: mesh %d verts, %d tris", vertices.shape[0], indices.shape[0] // 3)

        logger.debug("GeoTIFF: vertex extent: "
                     "X [%.2f, %.2f]  Y [%.2f, %.2f]  Z [%.2f, %.2f]",
                     vertices[:, 0].min(), vertices[:, 0].max(),
                     vertices[:, 1].min(), vertices[:, 1].max(),
                     vertices[:, 2].min(), vertices[:, 2].max())

        from ..crs import vertical_crs_of
        from ..scene_data import LayerFrame

        return TerrainMesh(
            vertices=vertices,
            indices=indices,
            frame=LayerFrame.SOURCE,
            source_crs=effective_crs_str,
            vertical_crs=vertical_crs_of(effective_crs_str),
        )

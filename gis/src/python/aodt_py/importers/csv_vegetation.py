# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import vegetation points from a CSV file."""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np
import pyproj

from ..crs import get_transformer
from ..scene_data import InstanceLayer

logger = logging.getLogger(__name__)

_LON_ALIASES = ("lon", "longitude", "lng", "x", "easting", "e")
_LAT_ALIASES = ("lat", "latitude", "y", "northing", "n")
_SCALE_ALIASES = ("scale", "scale_3d")
_ORIENTATION_ALIASES = ("orientation", "rotation", "heading", "yaw")


def _normalize_header(name: str) -> str:
    """Strip, lowercase, and drop a BOM from a CSV header name."""
    return name.strip().lower().lstrip("\ufeff")


def _find_column(headers: list[str], aliases: tuple[str, ...], explicit: str | None) -> str | None:
    """Resolve a CSV column by explicit name, else the first matching alias."""
    if explicit is not None:
        normalized = {_normalize_header(h): h for h in headers}
        key = _normalize_header(explicit)
        if key not in normalized:
            raise ValueError(
                f"Column {explicit!r} not found in CSV header: {headers}"
            )
        return normalized[key]

    normalized = {_normalize_header(h): h for h in headers}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


def _parse_float(value: str | None) -> float | None:
    """Parse *value* as float, returning None for blank or invalid input."""
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


class CsvVegetationImporter:
    """Import vegetation instance points from a CSV of coordinate columns."""

    def run(
        self,
        *,
        file: str,
        lon_col: str | None = None,
        lat_col: str | None = None,
        source_crs: str = "EPSG:4326",
        default_scale: float = 1.0,
        delimiter: str | None = None,
        **_kwargs,
    ) -> InstanceLayer:
        """Read vegetation point coordinates from a CSV file.

        Parameters
        ----------
        file:
            Path to the CSV file.
        lon_col, lat_col:
            Explicit column names for the X and Y source coordinates.
            Header matching is case-insensitive.  When omitted, common
            aliases are matched case-insensitively (``lon``/``longitude``/
            ``lng``/``x``/``easting`` and ``lat``/``latitude``/``y``/
            ``northing``).
        source_crs:
            CRS of the coordinate columns (default ``EPSG:4326``).
        default_scale:
            Uniform scale applied when the CSV has no per-row scale column.
        delimiter:
            Field delimiter.  When ``None``, ``csv.Sniffer`` is used.
        """
        path = Path(file)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {file}")

        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            sample = fh.read(4096)
            fh.seek(0)
            if delimiter is None:
                try:
                    delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
                except csv.Error:
                    delimiter = ","

            reader = csv.DictReader(fh, delimiter=delimiter)
            if reader.fieldnames is None:
                raise ValueError(f"CSV file has no header row: {file}")

            headers = list(reader.fieldnames)
            x_col = _find_column(headers, _LON_ALIASES, lon_col)
            y_col = _find_column(headers, _LAT_ALIASES, lat_col)
            if x_col is None or y_col is None:
                raise ValueError(
                    f"Could not detect coordinate columns in {file!r}. "
                    f"Header: {headers}. Pass lon_col/lat_col explicitly."
                )

            scale_col = _find_column(headers, _SCALE_ALIASES, None)
            orient_col = _find_column(headers, _ORIENTATION_ALIASES, None)

            xs: list[float] = []
            ys: list[float] = []
            scales: list[float] = []
            orientations: list[float] = []
            skipped = 0

            for row in reader:
                x = _parse_float(row.get(x_col))
                y = _parse_float(row.get(y_col))
                if x is None or y is None:
                    skipped += 1
                    continue

                xs.append(x)
                ys.append(y)

                if scale_col is not None:
                    scale_val = _parse_float(row.get(scale_col))
                    scales.append(scale_val if scale_val is not None else default_scale)
                else:
                    scales.append(default_scale)
                if orient_col is not None:
                    orient_val = _parse_float(row.get(orient_col))
                    orientations.append(0.0 if orient_val is None else orient_val)

        n = len(xs)
        if n == 0:
            logger.warning("No valid vegetation rows in %s", file)
            return InstanceLayer(
                positions_geo=np.empty((0, 2), dtype=np.float64),
                usd_path="/World/vegetation",
                source_crs=source_crs,
            )

        positions_geo = np.column_stack([xs, ys])
        if not pyproj.CRS(source_crs).equals(4326):
            tx = get_transformer(source_crs, "EPSG:4326")
            positions_geo[:, 0], positions_geo[:, 1] = tx.transform(
                positions_geo[:, 0], positions_geo[:, 1],
            )

        scale_array = np.column_stack([scales, scales, scales]).astype(np.float64)

        orient_array: np.ndarray | None = None
        if orient_col is not None:
            orient_array = np.array(orientations, dtype=np.float64)

        logger.info(
            "Vegetation CSV: %d points imported (%d skipped) from %s",
            n, skipped, file,
        )

        return InstanceLayer(
            positions_geo=positions_geo,
            usd_path="/World/vegetation",
            scales=scale_array,
            orientations=orient_array,
            source_crs=source_crs,
        )

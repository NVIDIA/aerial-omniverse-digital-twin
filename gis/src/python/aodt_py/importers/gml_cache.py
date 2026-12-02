# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cached CityGML loading: each file is parsed at most once per change."""

from __future__ import annotations

import functools
import logging
import pathlib
import re
from typing import List, Tuple, Union

import numpy as np

from ..crs import (
    crs_from_srsname,
    detect_axis_swap,
    normalize_crs,
    transform_bounds_wgs84,
)

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=32)
def _load_citygml_lru(path: str, mtime_ns: int, size: int) -> dict:
    import pycitygml

    return pycitygml.load_city_gml_non_triangulated(path)


def load_citygml(path) -> dict:
    """Parse *path* via ``pycitygml``, cached on (resolved path, mtime, size)."""
    resolved = pathlib.Path(path).resolve()
    stat = resolved.stat()
    return _load_citygml_lru(str(resolved), stat.st_mtime_ns, stat.st_size)


def gml_axis_swap(path, crs: str) -> bool:
    """Axis-order decision for one CityGML file, shared by every layer.

    The columns 0/1 swap is decided once per file from the vertices of
    ALL its structures (buildings and terrain together), so the building
    and terrain importers can never read the same file in opposite axis
    orders. Cached on (resolved path, mtime, size, crs).
    """
    resolved = pathlib.Path(path).resolve()
    stat = resolved.stat()
    return _gml_axis_swap_lru(str(resolved), stat.st_mtime_ns, stat.st_size,
                              str(crs))




#: Vertices taken from each structure for the axis-order sample (first and
#: last): the decision needs a spread of points, not every vertex of the file.
_AXIS_SAMPLE_ROWS_PER_STRUCTURE = 2


def _axis_order_sample(data: dict) -> tuple[np.ndarray, int]:
    """A bounded (N, 2) sample of vertices across the file's structures.

    Two rows per structure, so a file with thousands of large polygons is
    never copied whole; :func:`detect_axis_swap` trims further to 64 rows.
    Returns the sample and the number of structures it came from.
    """
    rows = []
    count = 0
    for s in data.values():
        verts = s.get("polygon_vertices")
        if verts is None:
            continue
        arr = np.asarray(verts)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
            continue
        count += 1
        picks = (0,) if arr.shape[0] == 1 else (0, arr.shape[0] - 1)
        for i in picks[:_AXIS_SAMPLE_ROWS_PER_STRUCTURE]:
            rows.append((float(arr[i, 0]), float(arr[i, 1])))
    if not rows:
        return np.empty((0, 2)), 0
    return np.asarray(rows, dtype=np.float64), count


@functools.lru_cache(maxsize=64)
def _gml_axis_swap_lru(path: str, mtime_ns: int, size: int, crs: str) -> bool:
    data = load_citygml(path)
    pts, count = _axis_order_sample(data)
    swap = detect_axis_swap(pts, crs)
    logger.info("Axis order for %s (%s): swap=%s from %d sampled vertices of %d "
                "structures", path, crs, swap, len(pts), count)
    return swap


def _structure_is_terrain(structure: dict) -> bool:
    import pycitygml

    return structure["kind"] in (pycitygml.TINRelief, pycitygml.ReliefFeature)


def resolve_gml_crs(data: dict, crs: str | None, file_path=None) -> str | None:
    """Resolve the effective CRS for one parsed file.

    *crs* (an explicit override) wins over the file's ``srs`` declaration;
    a mismatch is logged. Returns ``None`` when neither is available.
    """
    detected = None
    for structure in data.values():
        detected = crs_from_srsname(structure["srs"] if "srs" in structure else "")
        if detected is not None:
            break
    if detected is None and file_path is not None:
        detected = _crs_from_file_header(file_path)
        if detected is not None:
            logger.info(
                "CRS %s read from srsName header of %s", detected, file_path
            )
    if crs is None:
        return detected
    import pyproj
    if detected is not None and not pyproj.CRS(crs).equals(pyproj.CRS(detected)):
        logger.warning(
            "CityGML CRS override %s differs from file srsName %s — using override",
            crs, detected,
        )
    return crs


def require_same_gml_crs(first, current) -> None:
    """Raise ``ValueError`` unless two CityGML files resolved to one CRS.

    *first* and *current* are ``(file_path, crs)`` pairs, ``crs`` as
    returned by :func:`resolve_gml_crs` (``None``: the file has no CRS).
    An importer returns one layer with one source CRS, so a file in
    another CRS (or without a CRS next to one with a CRS) would be
    placed as if it were in the first file's CRS.
    """
    (first_path, first_crs), (path, crs) = first, current
    if first_crs is None and crs is None:
        return
    if first_crs is not None and crs is not None:
        import pyproj

        if pyproj.CRS(first_crs).equals(pyproj.CRS(crs)):
            return
    raise ValueError(
        "CityGML inputs resolve to different CRSs: "
        f"{first_path}={first_crs or 'no CRS'}, {path}={crs or 'no CRS'}"
        " — import them separately or pass one crs for all files"
    )


# XML allows both quote styles around an attribute value.
_SRSNAME_RE = re.compile(r"""srsName\s*=\s*(?:"([^"]+)"|'([^']+)')""")


def _crs_from_file_header(file_path) -> str | None:
    """Scan the first 256 KiB of *file_path* for a ``srsName`` attribute.

    Fallback for when the parsed structures carry no ``srs`` (e.g. a parser
    that never propagates the Envelope ``srsName``).
    """
    try:
        with open(file_path, encoding="utf-8", errors="ignore") as f:
            head = f.read(256 * 1024)
    except OSError:
        return None
    m = _SRSNAME_RE.search(head)
    if not m:
        return None
    return crs_from_srsname(m.group(1) or m.group(2))


def _detect_file_crs(file_path) -> str | None:
    """CRS declared by *file_path*: first structure srs, else the header."""
    try:
        data = load_citygml(file_path)
    except Exception as exc:
        logger.warning("Could not read CRS from %s: %s", file_path, exc)
        data = None
    if data is not None:
        for structure in data.values():
            crs = crs_from_srsname(structure["srs"] if "srs" in structure else "")
            if crs is not None:
                return crs
    crs = _crs_from_file_header(file_path)
    if crs is not None:
        logger.info("CRS %s read from srsName header of %s", crs, file_path)
    return crs


def detect_gml_crs(files) -> str | None:
    """Return the single CRS declared by *files*.

    Raises ``ValueError`` when the inputs declare different CRSs, or when
    some files declare a CRS and others none — mixing them in one job
    would silently misplace part of the geometry. ``None`` when no file
    declares a CRS.
    """
    per_file = [(f, _detect_file_crs(f)) for f in files]
    detected = [(f, c) for f, c in per_file if c is not None]
    if not detected:
        return None
    missing = [str(f) for f, c in per_file if c is None]
    if missing:
        raise ValueError(
            "CityGML inputs mix files with and without a CRS: no srsName in "
            + ", ".join(missing)
            + "; "
            + ", ".join(f"{f}={c}" for f, c in detected)
            + " — pass epsg_in if all files share one CRS"
        )
    import pyproj

    first = detected[0][1]
    distinct = [first]
    for _, crs in detected[1:]:
        if not any(pyproj.CRS(crs).equals(pyproj.CRS(d)) for d in distinct):
            distinct.append(crs)
    if len(distinct) > 1:
        raise ValueError(
            "CityGML inputs declare different CRSs: "
            + ", ".join(
                f"{f}={c}" for f, c in detected
            )
            + " — split them into separate jobs or pass epsg_in to override"
        )
    return first


def find_citygml_bounds_geographic(
    file_paths: List[Union[pathlib.Path, str]],
    crs: Union[int, str],
    margin_meters: float = None,
) -> Tuple[Union[float, None], Union[float, None], Union[float, None], Union[float, None]]:
    """Return a padded WGS-84 (minLon, minLat, maxLon, maxLat) CityGML envelope."""
    all_vertices_list = []
    processed_any_file = False

    for file_path in file_paths:
        try:
            data = load_citygml(file_path)
        except Exception as e:
            logger.warning("Error loading CityGML file %s: %s. Skipping.", file_path, e)
            continue
        processed_any_file = True
        for structure in data.values():
            if _structure_is_terrain(structure):
                continue
            if ('polygon_vertices' in structure and
                isinstance(structure['polygon_vertices'], np.ndarray) and
                structure['polygon_vertices'].size > 0):
                all_vertices_list.append(structure['polygon_vertices'])
            elif ('vertices' in structure and
                isinstance(structure['vertices'], np.ndarray) and
                structure['vertices'].size > 0):
                all_vertices_list.append(structure['vertices'])

    if not processed_any_file or not all_vertices_list:
        return None, None, None, None

    combined_vertices = np.concatenate(all_vertices_list, axis=0)
    min_coords = np.min(combined_vertices, axis=0)
    max_coords = np.max(combined_vertices, axis=0)

    in_crs_str = normalize_crs(crs, name="epsg_in")
    if detect_axis_swap(combined_vertices, in_crs_str):
        lo = (min_coords[1], min_coords[0])
        hi = (max_coords[1], max_coords[0])
    else:
        lo = (min_coords[0], min_coords[1])
        hi = (max_coords[0], max_coords[1])
    minLon, minLat, maxLon, maxLat = transform_bounds_wgs84(
        (lo[0], lo[1], hi[0], hi[1]), in_crs_str,
    )

    if minLat > maxLat:
        minLat, maxLat = maxLat, minLat
    # minLon > maxLon is a box crossing the antimeridian (it runs east from
    # minLon across 180 to maxLon): keep that order, do not swap.

    if margin_meters is not None:
        from ..utils import expand_bounds_m
        return expand_bounds_m((minLon, minLat, maxLon, maxLat), margin_meters)

    lat_margin = (maxLat - minLat) * 0.05
    lon_margin = ((maxLon - minLon) % 360.0) * 0.05
    return (
        minLon - lon_margin,
        minLat - lat_margin,
        maxLon + lon_margin,
        maxLat + lat_margin,
    )

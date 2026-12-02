# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and stage user-provided OSM inputs (``.osm`` / ``.pbf``).

When ``osm_file`` is set, Overpass is skipped.  Inputs are clipped to the
job bbox and written as ``map.osm`` for building import / ``osm_geometry``.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path

logger = logging.getLogger(__name__)

_EXTENT_EPS = 1e-7
_ALLOWED_SUFFIXES = (".osm", ".pbf", ".osm.pbf")


def _import_osmium():
    """Import pyosmium, raising ValueError if the package is missing."""
    try:
        import osmium
    except ImportError as exc:
        raise ValueError(
            "OSM .pbf support requires the 'osmium' package (pyosmium)."
        ) from exc
    return osmium


def _normalized_suffix(path: Path) -> str:
    """Return a lowercase suffix, treating ``.osm.pbf`` as a single extension."""
    name = path.name.lower()
    if name.endswith(".osm.pbf"):
        return ".osm.pbf"
    return path.suffix.lower()


def _is_pbf(path: Path) -> bool:
    """True if *path* is a ``.pbf`` or ``.osm.pbf`` file."""
    return _normalized_suffix(path) in (".pbf", ".osm.pbf")


def _is_osm_xml(path: Path) -> bool:
    """True if *path* is an ``.osm`` XML file."""
    return _normalized_suffix(path) == ".osm"


def validate_osm_file_path(osm_file: str | Path) -> Path:
    """Check that *osm_file* exists, is non-empty, and has a supported suffix."""
    path = Path(osm_file)
    if not path.is_file():
        raise ValueError(f"OSM input file not found: {path}")
    if path.stat().st_size <= 0:
        raise ValueError(f"OSM input file is empty: {path}")
    suffix = _normalized_suffix(path)
    if suffix not in _ALLOWED_SUFFIXES:
        raise ValueError(
            f"OSM input must be .osm, .pbf, or .osm.pbf; got '{path.name}'"
        )
    return path.resolve()


def _extent_from_osm_xml(path: Path) -> tuple[float, float, float, float]:
    """Return ``(minLon, minLat, maxLon, maxLat)`` from OSM XML."""
    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid OSM XML in '{path}': {exc}") from exc

    root = tree.getroot()
    bounds_el = root.find("bounds")
    if bounds_el is not None:
        try:
            return (
                float(bounds_el.attrib["minlon"]),
                float(bounds_el.attrib["minlat"]),
                float(bounds_el.attrib["maxlon"]),
                float(bounds_el.attrib["maxlat"]),
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"OSM <bounds> in '{path}' is incomplete or invalid: {exc}"
            ) from exc

    min_lon = min_lat = float("inf")
    max_lon = max_lat = float("-inf")
    found = False
    for node in root.iter("node"):
        try:
            lon = float(node.attrib["lon"])
            lat = float(node.attrib["lat"])
        except (KeyError, ValueError):
            continue
        found = True
        min_lon = min(min_lon, lon)
        max_lon = max(max_lon, lon)
        min_lat = min(min_lat, lat)
        max_lat = max(max_lat, lat)

    if not found:
        raise ValueError(
            f"OSM file '{path}' has no <bounds> and no nodes with coordinates"
        )
    return (min_lon, min_lat, max_lon, max_lat)


def _extent_from_pbf(path: Path) -> tuple[float, float, float, float]:
    """Return ``(minLon, minLat, maxLon, maxLat)`` by scanning PBF nodes.

    Header bboxes (e.g. Geofabrik) can understate the true extent.
    """
    osmium = _import_osmium()

    min_lon = min_lat = float("inf")
    max_lon = max_lat = float("-inf")
    found = False

    class _ExtentHandler(osmium.SimpleHandler):
        """Osmium handler that accumulates the lon/lat extent of PBF nodes."""

        def node(self, n):  # noqa: N802 — osmium callback
            """Update the running extent from a valid node location."""
            nonlocal min_lon, min_lat, max_lon, max_lat, found
            if not n.location.valid():
                return
            lon = float(n.location.lon)
            lat = float(n.location.lat)
            found = True
            min_lon = min(min_lon, lon)
            max_lon = max(max_lon, lon)
            min_lat = min(min_lat, lat)
            max_lat = max(max_lat, lat)

    try:
        _ExtentHandler().apply_file(str(path), locations=False)
    except Exception as exc:
        raise ValueError(f"Failed to read PBF '{path}': {exc}") from exc

    if not found:
        raise ValueError(f"PBF file '{path}' contains no nodes with coordinates")
    return (min_lon, min_lat, max_lon, max_lat)


def read_osm_extent(path: Path) -> tuple[float, float, float, float]:
    """Return ``(minLon, minLat, maxLon, maxLat)`` for an OSM/PBF file."""
    if _is_pbf(path):
        return _extent_from_pbf(path)
    if _is_osm_xml(path):
        return _extent_from_osm_xml(path)
    raise ValueError(f"Unsupported OSM input format: {path}")


def assert_covers_bounds(
    file_extent: tuple[float, float, float, float],
    bounds: tuple[float, float, float, float],
    *,
    path: Path | None = None,
) -> None:
    """Require *bounds* ⊆ *file_extent* (containment only)."""
    f_min_lon, f_min_lat, f_max_lon, f_max_lat = file_extent
    b_min_lon, b_min_lat, b_max_lon, b_max_lat = bounds
    eps = _EXTENT_EPS
    if (
        b_min_lon + eps < f_min_lon
        or b_min_lat + eps < f_min_lat
        or b_max_lon - eps > f_max_lon
        or b_max_lat - eps > f_max_lat
    ):
        where = f" '{path}'" if path is not None else ""
        raise ValueError(
            f"OSM input{where} does not fully cover the requested bbox. "
            f"file_extent=({f_min_lon}, {f_min_lat}, {f_max_lon}, {f_max_lat}), "
            f"coords=({b_min_lon}, {b_min_lat}, {b_max_lon}, {b_max_lat})"
        )


def _node_in_bounds(
    lon: float,
    lat: float,
    bounds: tuple[float, float, float, float],
) -> bool:
    """True if (*lon*, *lat*) lies inside *bounds* (inclusive)."""
    min_lon, min_lat, max_lon, max_lat = bounds
    return min_lon <= lon <= max_lon and min_lat <= lat <= max_lat


def _clip_osm_to_xml(
    src_path: Path,
    osm_path: Path,
    bounds: tuple[float, float, float, float],
) -> Path:
    """Clip *src_path* to *bounds* and write OSM XML via ForwardReferenceWriter."""
    osmium = _import_osmium()

    osm_path = Path(osm_path)
    osm_path.parent.mkdir(parents=True, exist_ok=True)
    if osm_path.exists():
        osm_path.unlink()

    min_lon, min_lat, max_lon, max_lat = bounds
    try:
        with osmium.ForwardReferenceWriter(
            str(osm_path), str(src_path), overwrite=True,
        ) as writer:
            for obj in osmium.FileProcessor(str(src_path), osmium.osm.NODE):
                if not obj.location.valid():
                    continue
                if _node_in_bounds(obj.location.lon, obj.location.lat, bounds):
                    writer.add_node(obj)
    except Exception as exc:
        if osm_path.exists():
            osm_path.unlink(missing_ok=True)
        raise ValueError(
            f"Failed to clip OSM input '{src_path}' to bbox "
            f"({min_lon}, {min_lat}, {max_lon}, {max_lat}): {exc}"
        ) from exc

    if not osm_path.is_file() or osm_path.stat().st_size <= 0:
        raise ValueError(
            f"OSM bbox extract produced an empty file for bounds "
            f"({min_lon}, {min_lat}, {max_lon}, {max_lat}): {osm_path}"
        )

    logger.info(
        "Clipped OSM input %s → %s (bbox=(%.6f, %.6f, %.6f, %.6f), %.1f KB)",
        src_path, osm_path, min_lon, min_lat, max_lon, max_lat,
        osm_path.stat().st_size / 1024.0,
    )
    return osm_path


def convert_pbf_to_osm(
    pbf_path: Path,
    osm_path: Path,
    bounds: tuple[float, float, float, float] | None = None,
) -> Path:
    """Convert PBF to OSM XML.  When *bounds* is set, clip to that bbox."""
    if bounds is not None:
        return _clip_osm_to_xml(pbf_path, osm_path, bounds)

    osmium = _import_osmium()
    osm_path = Path(osm_path)
    osm_path.parent.mkdir(parents=True, exist_ok=True)
    if osm_path.exists():
        osm_path.unlink()

    try:
        with osmium.SimpleWriter(str(osm_path), overwrite=True) as writer:
            for obj in osmium.FileProcessor(str(pbf_path)):
                writer.add(obj)
    except Exception as exc:
        if osm_path.exists():
            osm_path.unlink(missing_ok=True)
        raise ValueError(
            f"Failed to convert PBF '{pbf_path}' to OSM XML: {exc}"
        ) from exc

    if not osm_path.is_file() or osm_path.stat().st_size <= 0:
        raise ValueError(f"PBF conversion produced an empty file: {osm_path}")

    logger.info("Converted PBF %s → %s", pbf_path, osm_path)
    return osm_path


def prepare_user_osm(
    osm_file: str | Path,
    bounds: tuple[float, float, float, float],
    output_dir: Path,
) -> Path:
    """Validate *osm_file*, require coverage of *bounds*, clip to ``map.osm``.

    Raises ``ValueError`` on validation / coverage / clip failure (no Overpass
    fallback).
    """
    src = validate_osm_file_path(osm_file)
    extent = read_osm_extent(src)
    assert_covers_bounds(extent, bounds, path=src)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / "map.osm"
    _clip_osm_to_xml(src, dest, bounds)
    return dest


def collect_osm_file_validation_errors(
    osm_file: str | Path,
    bounds: tuple[float, float, float, float] | None = None,
) -> list[str]:
    """Config-time path/format/coverage checks (no conversion)."""
    errors: list[str] = []
    try:
        path = validate_osm_file_path(osm_file)
    except ValueError as exc:
        errors.append(str(exc))
        return errors

    if bounds is None:
        return errors

    try:
        extent = read_osm_extent(path)
        assert_covers_bounds(extent, bounds, path=path)
    except ValueError as exc:
        errors.append(str(exc))
    return errors

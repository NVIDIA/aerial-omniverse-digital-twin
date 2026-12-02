# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic OSM XML parser for extracting polygons and tree positions by tag."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

logger = logging.getLogger(__name__)

ROAD_WIDTHS: dict[str, float] = {
    "motorway": 12.0,
    "motorway_link": 10.0,
    "trunk": 10.0,
    "trunk_link": 8.0,
    "primary": 8.0,
    "primary_link": 7.0,
    "secondary": 7.0,
    "secondary_link": 6.0,
    "tertiary": 6.0,
    "tertiary_link": 5.0,
    "residential": 5.0,
    "living_street": 4.0,
    "service": 3.5,
    "unclassified": 5.0,
    "footway": 2.0,
    "path": 1.5,
    "pedestrian": 3.0,
    "steps": 2.0,
    "cycleway": 2.5,
    "track": 3.0,
}

RAIL_WIDTHS: dict[str, float] = {
    "rail": 8.0,
    "light_rail": 6.0,
    "tram": 5.0,
    "subway": 6.0,
    "narrow_gauge": 5.0,
    "monorail": 4.0,
}


def parse_osm_polygons(
    osm_file: str,
    tags: dict[str, list[str] | None],
    *,
    buffer_m: float = 0.0,
    default_road_buffer_m: float = 4.0,
) -> list[Polygon]:
    """Extract polygons from an OSM XML file matching *tags*.

    Parameters
    ----------
    osm_file:
        Path to ``.osm`` XML file.
    tags:
        Tag filter.  Keys are OSM tag keys; values are either a list of
        accepted tag values or ``None`` to accept any value.
        Example: ``{"building": None, "highway": ["primary", "secondary"]}``
    buffer_m:
        Fixed buffer (metres) applied to every resulting polygon.
    default_road_buffer_m:
        Half-width buffer for ``highway`` ways that lack a ``width`` tag
        and are not in :data:`ROAD_WIDTHS`.

    Returns
    -------
    list[Polygon]
        Polygons in lon/lat (EPSG:4326).
    """
    path = Path(osm_file)
    if not path.exists():
        raise FileNotFoundError(f"OSM file not found: {osm_file}")

    tree = ET.parse(path)
    root = tree.getroot()

    nodes = _parse_nodes(root)
    ways = _parse_ways(root)
    relations = _parse_relations(root)

    polygons: list[Polygon] = []

    for way_id, way in ways.items():
        matched_key = _match_tags(way["tags"], tags)
        if matched_key is None:
            continue
        coords = _resolve_way_coords(way["node_ids"], nodes)
        if len(coords) < 2:
            continue
        poly = _way_to_polygon(
            coords, way["tags"], matched_key, default_road_buffer_m,
        )
        if poly is not None and not poly.is_empty:
            polygons.append(poly)

    for rel_id, rel in relations.items():
        matched_key = _match_tags(rel["tags"], tags)
        if matched_key is None:
            continue
        poly = _relation_to_polygon(rel, ways, nodes)
        if poly is not None and not poly.is_empty:
            polygons.append(poly)

    if buffer_m > 0 and polygons:
        polygons = [p.buffer(buffer_m) for p in polygons]
    logger.debug(
        "OSM parser: %d polygons extracted from %s (tags=%s)",
        len(polygons), osm_file, list(tags.keys()),
    )
    return polygons


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_nodes(root: ET.Element) -> dict[int, tuple[float, float]]:
    """Map OSM node IDs to (lon, lat) from XML."""
    nodes: dict[int, tuple[float, float]] = {}
    for elem in root.iter("node"):
        nid = int(elem.attrib["id"])
        lon = float(elem.attrib["lon"])
        lat = float(elem.attrib["lat"])
        nodes[nid] = (lon, lat)
    return nodes


def _parse_ways(root: ET.Element) -> dict[int, dict]:
    """Map OSM way IDs to node refs and tags from XML."""
    ways: dict[int, dict] = {}
    for elem in root.iter("way"):
        wid = int(elem.attrib["id"])
        node_ids = [int(nd.attrib["ref"]) for nd in elem.iter("nd")]
        w_tags = {
            t.attrib["k"]: t.attrib["v"]
            for t in elem.iter("tag")
        }
        ways[wid] = {"node_ids": node_ids, "tags": w_tags}
    return ways


def _parse_relations(root: ET.Element) -> dict[int, dict]:
    """Map OSM relation IDs to members and tags from XML."""
    relations: dict[int, dict] = {}
    for elem in root.iter("relation"):
        rid = int(elem.attrib["id"])
        members = []
        for m in elem.iter("member"):
            members.append({
                "type": m.attrib.get("type"),
                "ref": int(m.attrib["ref"]),
                "role": m.attrib.get("role", ""),
            })
        r_tags = {
            t.attrib["k"]: t.attrib["v"]
            for t in elem.iter("tag")
        }
        relations[rid] = {"members": members, "tags": r_tags}
    return relations


def _match_tags(
    element_tags: dict[str, str],
    filter_tags: dict[str, list[str] | None],
) -> str | None:
    """Return the first matching filter key, or None."""
    for key, accepted in filter_tags.items():
        if key in element_tags:
            if accepted is None or element_tags[key] in accepted:
                return key
    return None


def _resolve_way_coords(
    node_ids: list[int],
    nodes: dict[int, tuple[float, float]],
) -> list[tuple[float, float]]:
    """Look up (lon, lat) for each known node ID in a way."""
    coords = []
    for nid in node_ids:
        if nid in nodes:
            coords.append(nodes[nid])
    return coords


def _way_to_polygon(
    coords: list[tuple[float, float]],
    way_tags: dict[str, str],
    matched_key: str,
    default_road_buffer_m: float,
) -> Polygon | None:
    """Buffer a linear way or close a ring into a polygon."""
    is_closed = len(coords) >= 4 and coords[0] == coords[-1]

    if matched_key in ("highway", "railway") or (not is_closed and len(coords) >= 2):
        type_val = way_tags.get(matched_key, "")
        width_tag = way_tags.get("width")
        widths = RAIL_WIDTHS if matched_key == "railway" else ROAD_WIDTHS
        if width_tag:
            try:
                half_w = float(width_tag.replace("m", "").strip()) / 2.0
            except ValueError:
                half_w = widths.get(type_val, default_road_buffer_m)
        else:
            half_w = widths.get(type_val, default_road_buffer_m)

        line = LineString(coords)
        buf = _buffer_degrees(line, half_w)
        return buf if buf and not buf.is_empty else None

    if is_closed:
        try:
            poly = Polygon(coords)
            return poly if poly.is_valid else poly.buffer(0)
        except Exception:
            return None

    return None


def _relation_to_polygon(
    rel: dict,
    ways: dict[int, dict],
    nodes: dict[int, tuple[float, float]],
) -> Polygon | None:
    """Build a polygon from a relation's outer/inner way rings."""
    outers: list[list[tuple[float, float]]] = []
    inners: list[list[tuple[float, float]]] = []

    for m in rel["members"]:
        if m["type"] != "way":
            continue
        way = ways.get(m["ref"])
        if way is None:
            continue
        coords = _resolve_way_coords(way["node_ids"], nodes)
        if len(coords) < 3:
            continue

        if m["role"] == "inner":
            inners.append(coords)
        else:
            outers.append(coords)

    if not outers:
        return None

    merged_outer = _merge_rings(outers)
    if merged_outer is None or len(merged_outer) < 4:
        return None

    merged_inners = []
    for ring_coords in inners:
        if len(ring_coords) >= 4 and ring_coords[0] == ring_coords[-1]:
            merged_inners.append(ring_coords)

    try:
        poly = Polygon(merged_outer, merged_inners)
        return poly if poly.is_valid else poly.buffer(0)
    except Exception:
        return None


def _merge_rings(
    rings: list[list[tuple[float, float]]],
) -> list[tuple[float, float]] | None:
    """Attempt to merge ordered ring segments into one closed ring."""
    if len(rings) == 1:
        return rings[0]

    merged = list(rings[0])
    remaining = list(rings[1:])
    max_iters = len(remaining) * 2

    for _ in range(max_iters):
        if not remaining:
            break
        found = False
        for i, seg in enumerate(remaining):
            if merged[-1] == seg[0]:
                merged.extend(seg[1:])
                remaining.pop(i)
                found = True
                break
            elif merged[-1] == seg[-1]:
                merged.extend(reversed(seg[:-1]))
                remaining.pop(i)
                found = True
                break
        if not found:
            break

    if merged and merged[0] != merged[-1]:
        merged.append(merged[0])
    return merged if len(merged) >= 4 else None


def _buffer_degrees(geom, metres: float):
    """Approximate buffer in degrees (~1 degree ≈ 111320m at equator).

    Good enough for road half-widths at typical urban latitudes.
    """
    deg = metres / 111_320.0
    return geom.buffer(deg)


# ---------------------------------------------------------------------------
# Tree extraction
# ---------------------------------------------------------------------------

def parse_osm_tree_positions(
    osm_file: str,
    *,
    tree_row_spacing_m: float = 8.0,
) -> list[tuple[float, float, float | None]]:
    """Extract individual tree positions from an OSM XML file.

    Parses ``natural=tree`` nodes (exact trunk positions) and
    ``natural=tree_row`` ways (interpolated at *tree_row_spacing_m*
    intervals).

    Returns
    -------
    list[tuple[float, float, float | None]]
        Each entry is ``(lon, lat, height_m)`` where *height_m* is
        ``None`` when the OSM element has no ``height`` tag.
    """
    path = Path(osm_file)
    if not path.exists():
        raise FileNotFoundError(f"OSM file not found: {osm_file}")

    tree = ET.parse(path)
    root = tree.getroot()

    nodes = _parse_nodes(root)
    result: list[tuple[float, float, float | None]] = []

    for elem in root.iter("node"):
        elem_tags = {t.attrib["k"]: t.attrib["v"] for t in elem.iter("tag")}
        if elem_tags.get("natural") != "tree":
            continue
        lon = float(elem.attrib["lon"])
        lat = float(elem.attrib["lat"])
        height = _parse_height(elem_tags.get("height"))
        result.append((lon, lat, height))

    spacing_deg = tree_row_spacing_m / 111_320.0
    ways = _parse_ways(root)
    for way in ways.values():
        if way["tags"].get("natural") != "tree_row":
            continue
        coords = _resolve_way_coords(way["node_ids"], nodes)
        if len(coords) < 2:
            continue
        height = _parse_height(way["tags"].get("height"))
        positions = _interpolate_line(coords, spacing_deg)
        for lon, lat in positions:
            result.append((lon, lat, height))

    logger.info("OSM tree parser: %d tree positions from %s", len(result), osm_file)
    return result


def _parse_height(raw: str | None) -> float | None:
    """Try to extract a numeric height in metres from an OSM height tag."""
    if raw is None:
        return None
    cleaned = raw.strip().lower().replace("m", "").replace(",", ".").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _interpolate_line(
    coords: list[tuple[float, float]],
    spacing: float,
) -> list[tuple[float, float]]:
    """Place points along a polyline at approximately *spacing* intervals.

    Always includes the first and last coordinate.
    """
    import math

    if not coords:
        return []
    result = [coords[0]]
    accum = 0.0
    for i in range(1, len(coords)):
        x0, y0 = coords[i - 1]
        x1, y1 = coords[i]
        dx, dy = x1 - x0, y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len == 0:
            continue
        ux, uy = dx / seg_len, dy / seg_len
        pos = spacing - accum
        while pos <= seg_len:
            result.append((x0 + ux * pos, y0 + uy * pos))
            pos += spacing
        accum = seg_len - (pos - spacing)
    if coords[-1] != result[-1]:
        result.append(coords[-1])
    return result

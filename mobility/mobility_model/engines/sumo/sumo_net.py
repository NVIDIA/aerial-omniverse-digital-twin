# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SUMO road network."""

from __future__ import annotations
import sys
import subprocess
import logging
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as eTree
import fcntl
import gzip
import json
from typing import Iterator
import urllib.error
import urllib.parse
import urllib.request

from mobility_model.engines.sumo.sumo_config import SumoTools, SumoMobilityJobPaths
from mobility_model.config import MobilityError

_OVERPASS_URL = "https://www.overpass-api.de/api/interpreter"
_USER_AGENT = "aodt/1.5"

# Path to a local OSM extract (plain or gzip-compressed) to use instead of
# querying Overpass. It must cover the requested bounding box; it is still
# clipped to that box.
OSM_SOURCE_FILE_ENV = "AODT_SUMO_OSM_SOURCE_FILE"

# OSM data for the whole loaded map, kept next to the map so that every spawn
# zone is clipped from it locally instead of being fetched from Overpass.
# Map bundles built by the GIS pipeline ship this file; otherwise it is
# downloaded once for the map extent and reused from then on.
MAP_OSM_FILENAME = "map.osm"
# Coverage of MAP_OSM_FILENAME, written beside it after a download (Overpass
# interpreter output carries no <bounds> element) or a merge of bundled files:
# one box as a flat [west, south, east, north] list, or, when the data was cut
# from several boxes that need not tile their envelope, {"extent": envelope,
# "coverage": [box, ...]}.
MAP_OSM_EXTENT_FILENAME = "map.osm.extent.json"
# Lock file serialising updates of MAP_OSM_FILENAME between processes that
# share the same cache directory.
_MAP_OSM_LOCK_FILENAME = "map.osm.lock"
# A map bundle may carry its OSM data under another name instead: one file
# (plain, compressed or PBF) or several per-tile extracts anywhere below the
# map directory. When MAP_OSM_FILENAME is absent they are merged into it once.
_BUNDLED_OSM_SUFFIXES = (".osm", ".osm.gz", ".osm.bz2", ".osm.pbf", ".pbf")
_BUNDLED_OSM_SINGLE_NAMES = ("map.osm.gz", "map.osm.bz2", "map.osm.pbf", "map.pbf")
# A spawn zone may poke a few metres past the map edge (ground-plane and
# spawn-ring rounding); treat the map OSM as covering it within this margin.
_BBOX_COVER_TOL_DEG = 0.0005
# Largest area a single Overpass query may cover (roughly 100 km x 100 km).
_MAX_OVERPASS_AREA_DEG = 1.0
# How much of the end of a downloaded file is searched for an Overpass error
# remark; Overpass appends it after the (partial) data, just before </osm>.
_OSM_TAIL_SCAN_BYTES = 64 * 1024

# Overpass HTTP statuses that mean "try again later": 429 Too Many Requests
# (the client's rate limit is exhausted), 502 Bad Gateway (the front-end proxy
# got no valid reply from the interpreter), 503 Service Unavailable (the server
# is overloaded or restarting), 504 Gateway Timeout (the interpreter did not
# answer the proxy in time). Anything else is a real error and is not retried.
_OVERPASS_RETRY_CODES = (429, 502, 503, 504)

BBox = tuple[float, float, float, float]  # (west, south, east, north)

# netconvert options handed to osmBuild. Any --netconvert-options value
# replaces osmBuild's own defaults, so those come first, unchanged.
#
# The pedestrian options complete what osmBuild's --pedestrians switch
# (--sidewalks.guess --crossings.guess) leaves out. By default sidewalks are
# guessed from the edge speed and skipped above 50 km/h, and crossings are
# only guessed across roads that have sidewalks and are at or below that
# speed. Roads without a maxspeed tag carry the typemap defaults (tertiary
# 80 km/h, primary and secondary 100 km/h), so in a city most through roads
# get neither sidewalks nor crossings; pedestrians then cross their junctions
# on the walking area, where SUMO vehicles do not interact with them. Guessing
# sidewalks from permissions gives every road that admits pedestrians a
# sidewalk (and removes them from its driving lanes), and the raised threshold
# lets the crossings be guessed across those roads too.
_NETCONVERT_OPTIONS = [
    "--geometry.remove",
    "--roundabouts.guess",
    "--ramps.guess",
    "--junctions.join",
    "--tls.guess-signals",
    "--tls.discard-simple",
    "--tls.join",
    "--output.original-names",
    "--junctions.corner-detail",
    "5",
    "--output.street-names",
    "--sidewalks.guess.from-permissions",
    "--crossings.guess.speed-threshold",
    "27.78",
]
# Written next to the network with the options it was built with, so that a
# network cached from a build with different options is rebuilt.
_NET_BUILD_OPTIONS_SUFFIX = ".build.json"


def _bbox_area_deg(bbox: BBox) -> float:
    west, south, east, north = bbox
    return (east - west) * (north - south)


class _OverpassResponseError(Exception):
    """The Overpass server answered, but not with usable OSM data."""


def _check_osm_file(osm_path: Path) -> None:
    """Raise ``_OverpassResponseError`` unless ``osm_path`` holds usable OSM data.

    Overpass reports query timeouts and memory exhaustion with HTTP 200 and an
    ``<osm>`` document whose only content is a ``<remark>`` describing the
    error, or, when the limit was hit mid-output, partial data followed by that
    remark. A successful HTTP exchange alone therefore does not mean the data
    arrived. The head of the file is parsed up to the first node/way/relation
    and the tail is searched for a remark, which keeps this cheap on large
    files.
    """
    is_gzip = osm_path.suffix == ".gz"
    opener = gzip.open if is_gzip else open
    try:
        size = osm_path.stat().st_size
        if size == 0:
            raise _OverpassResponseError("empty response")
        with opener(osm_path, "rb") as f:
            for _, elem in eTree.iterparse(f, events=("end",)):
                if elem.tag == "remark":
                    raise _OverpassResponseError((elem.text or "").strip() or "<remark/>")
                if elem.tag in ("node", "way", "relation"):
                    break
        if not is_gzip:
            with open(osm_path, "rb") as f:
                f.seek(max(0, size - _OSM_TAIL_SCAN_BYTES))
                tail = f.read()
            start = tail.find(b"<remark")
            if start != -1:
                end = tail.find(b"</remark>", start)
                raw_remark = tail[start : end if end != -1 else None]
                remark = raw_remark.split(b">", 1)[-1].decode("utf-8", errors="replace")
                raise _OverpassResponseError(remark.strip() or "<remark/>")
    except (OSError, eTree.ParseError) as exc:
        raise _OverpassResponseError(f"malformed OSM data: {exc}") from exc


def _fetch_osm_from_overpass(
    bbox: tuple[float, float, float, float],
    osm_bbox_path: Path,
    retries: int = 4,
    delay: float = 30.0,
    max_delay: float = 60.0,
) -> None:
    """Fetch OSM data directly from the Overpass API with proper headers.

    Only rate limiting (429), server overload (502, 503), gateway timeouts
    (504) and empty results are retried, after at least ``delay`` seconds:
    the public Overpass servers ban clients that retry faster, and other HTTP
    errors (406 means the client is already banned) do not go away on retry.
    """
    west, south, east, north = bbox
    area_deg = _bbox_area_deg(bbox)
    if area_deg > _MAX_OVERPASS_AREA_DEG:
        raise MobilityError(
            f"Bounding box area ({area_deg:.2f} deg²) exceeds "
            f"maximum ({_MAX_OVERPASS_AREA_DEG} deg²). "
            "Please reduce the requested area."
        )
    query = (
        f"[out:xml][timeout:240];"
        f"(node({south},{west},{north},{east});"
        f"way({south},{west},{north},{east});"
        f"relation({south},{west},{north},{east}););"
        f"(._;>;);out body;"
    )
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
    headers = {
        "User-Agent": _USER_AGENT,
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept-Encoding": "gzip",
    }

    exc: Exception | None = None
    for i in range(1, retries + 1):
        try:
            logging.debug(f"Attempt {i}/{retries} to fetch OSM data from Overpass")
            req = urllib.request.Request(_OVERPASS_URL, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=300) as resp:
                # Stream to disk: a city-sized extract does not need to be
                # held in memory, let alone twice (compressed and inflated).
                body = resp
                if resp.headers.get("Content-Encoding") == "gzip":
                    body = gzip.GzipFile(fileobj=resp)
                with open(osm_bbox_path, "wb") as out:
                    shutil.copyfileobj(body, out)
            _check_osm_file(osm_bbox_path)
            return
        except _OverpassResponseError as e:
            # Timeouts and memory limits arrive as HTTP 200 with an error
            # remark; they are as transient as a 504.
            exc = e
            osm_bbox_path.unlink(missing_ok=True)
            logging.warning(f"Overpass returned no data ({e}), retrying...")
            time.sleep(delay)
            delay = min(delay * 2, max_delay)
        except urllib.error.HTTPError as e:
            exc = e
            # Rate limiting and overload ("all query workers are busy" arrives
            # as a 502) are transient and may be retried.
            if e.code in _OVERPASS_RETRY_CODES:
                logging.warning(f"Overpass API busy (HTTP {e.code}), retrying...")
                time.sleep(delay)
                delay = min(delay * 2, max_delay)
            else:
                raise MobilityError(
                    f"Overpass API error (HTTP {e.code}): "
                    f"{e.read().decode('utf-8', errors='ignore')}"
                ) from e
        except (urllib.error.URLError, OSError) as e:
            exc = e
            logging.warning(f"Network error: {e}, retrying...")
            time.sleep(delay)
            delay = min(delay * 2, max_delay)

    raise MobilityError(f"Error fetching OSM data from Overpass: {exc}") from exc


def _copy_osm_from_file(source: Path, osm_path: Path) -> None:
    """Copy a local OSM extract (plain or gzip-compressed) to ``osm_path``."""
    if not source.is_file():
        raise MobilityError(f"{OSM_SOURCE_FILE_ENV} does not exist: {source}")
    opener = gzip.open if source.suffix == ".gz" else open
    try:
        with opener(source, "rb") as src, open(osm_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    except OSError as exc:
        raise MobilityError(f"Error reading OSM source file {source}: {exc}") from exc


def _call_sumo_osm_build_tool(
    sumo_build_osm_tool: Path, output_dir: Path, osm_bbox_path: Path
) -> None:
    """Build OSM data into SUMO network using SUMO's osmBuild.py script."""
    cmd_str = [
        sys.executable,
        str(sumo_build_osm_tool),
        "--output-directory",
        str(output_dir),
        "--osm-file",
        str(osm_bbox_path),
        "--vehicle-classes",
        "all",
        "--pedestrians",
        # the value starts with "--", so it has to be attached with "="
        "--netconvert-options=" + ",".join(_NETCONVERT_OPTIONS),
    ]

    try:
        subprocess.run(cmd_str, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise MobilityError(f"Error building OSM data: {e}") from e


def _run_osmium(*args: str) -> str:
    """Run an ``osmium`` subcommand and return its stdout.

    Raises ``MobilityError`` when the tool is missing or the command fails.
    """
    cmd = ["osmium", *args]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        detail = (e.stderr or "").strip() or str(e)
        raise MobilityError(f"'osmium {args[0]}' failed: {detail}") from e
    except OSError as e:
        raise MobilityError(
            "Could not run 'osmium'. Install osmium-tool (e.g. 'apt-get install "
            f"osmium-tool') and ensure it is on PATH: {e}"
        ) from e
    return result.stdout


def _net_build_options_path(sumo_net_file_path: Path) -> Path:
    """The file next to the network that records the netconvert options it was built with."""
    return sumo_net_file_path.with_name(sumo_net_file_path.name + _NET_BUILD_OPTIONS_SUFFIX)


def _built_with_current_options(sumo_net_file_path: Path) -> bool:
    """Whether the existing network was built with the current netconvert options."""
    try:
        recorded = json.loads(_net_build_options_path(sumo_net_file_path).read_text())
    except (OSError, ValueError):
        return False
    return bool(recorded == _NETCONVERT_OPTIONS)


def _clip_osm_by_bbox(
    input_path: Path,
    output_path: Path,
    bbox: tuple[float, float, float, float],
) -> None:
    """Clip OSM data to the specified bounding box."""
    bbox_str = ",".join(map(str, bbox))
    _run_osmium(
        "extract", "--bbox", bbox_str, "-o", str(output_path), str(input_path), "--overwrite"
    )
    _enforce_exact_bbox_inplace(output_path, bbox)


def _classify_node(
    node: eTree.Element,
    bbox: tuple[float, float, float, float],
) -> bool:
    """Return True if ``node`` is invalid/out-of-bbox and should be removed."""
    west, south, east, north = bbox
    raw_lat = node.get("lat")
    raw_lon = node.get("lon")
    try:
        lat = float(raw_lat or "")
        lon = float(raw_lon or "")
    except ValueError:
        logging.warning(
            "Dropping OSM node with invalid coordinates: id=%r lat=%r lon=%r",
            node.get("id") or "",
            raw_lat,
            raw_lon,
        )
        return True
    return not (south <= lat <= north and west <= lon <= east)


def _trim_or_drop_way(way: eTree.Element, bad_node_ids: set[str]) -> str:
    """Trim a contiguous bbox-bad prefix/suffix; return 'kept'/'trimmed'/'drop'.

    Returns 'drop' when interior nodes are bad or fewer than 2 valid nodes
    remain, so callers can remove the way from the tree.
    """
    nds = way.findall("nd")
    bad_idx = [i for i, nd in enumerate(nds) if (nd.get("ref") or "") in bad_node_ids]
    if not bad_idx:
        return "kept"
    n = len(nds)
    kept_count = n - len(bad_idx)
    is_prefix = bad_idx == list(range(0, len(bad_idx)))
    is_suffix = bad_idx == list(range(n - len(bad_idx), n))
    if kept_count < 2 or not (is_prefix or is_suffix):
        return "drop"
    for i in bad_idx:
        way.remove(nds[i])
    return "trimmed"


def _relation_refs_bad(
    rel: eTree.Element,
    bad_node_ids: set[str],
    bad_way_ids: set[str],
    bad_rel_ids: set[str],
) -> bool:
    """Return True if any member references a removed node/way/relation."""
    for m in rel.findall("member"):
        ref = m.get("ref") or ""
        mtype = m.get("type") or ""
        if (
            (mtype == "node" and ref in bad_node_ids)
            or (mtype == "way" and ref in bad_way_ids)
            or (mtype == "relation" and ref in bad_rel_ids)
        ):
            return True
    return False


def _cascade_remove_relations(
    root: eTree.Element,
    bad_node_ids: set[str],
    bad_way_ids: set[str],
) -> tuple[int, int]:
    """Drop relations transitively until a full pass removes none."""
    bad_rel_ids: set[str] = set()
    r_total = r_dropped = 0
    first_pass = True
    while True:
        pass_dropped = 0
        for rel in list(root.findall("relation")):
            if first_pass:
                r_total += 1
            if _relation_refs_bad(rel, bad_node_ids, bad_way_ids, bad_rel_ids):
                bad_rel_ids.add(rel.get("id") or "")
                root.remove(rel)
                pass_dropped += 1
        r_dropped += pass_dropped
        first_pass = False
        if pass_dropped == 0:
            break
    return r_total, r_dropped


def _enforce_exact_bbox_inplace(
    path: Path,
    bbox: tuple[float, float, float, float],
) -> None:
    """Drop any geometry outside ``bbox`` from an OSM file in-place."""
    try:
        tree = eTree.parse(path)
    except eTree.ParseError as exc:
        raise MobilityError(f"Could not parse clipped OSM file {path}: {exc}") from exc

    root = tree.getroot()

    bad_node_ids: set[str] = set()
    n_total = n_dropped = 0
    for node in list(root.findall("node")):
        n_total += 1
        if _classify_node(node, bbox):
            bad_node_ids.add(node.get("id") or "")
            root.remove(node)
            n_dropped += 1

    bad_way_ids: set[str] = set()
    w_total = w_dropped = w_trimmed = 0
    for way in list(root.findall("way")):
        w_total += 1
        result = _trim_or_drop_way(way, bad_node_ids)
        if result == "drop":
            bad_way_ids.add(way.get("id") or "")
            root.remove(way)
            w_dropped += 1
        elif result == "trimmed":
            w_trimmed += 1

    r_total, r_dropped = _cascade_remove_relations(root, bad_node_ids, bad_way_ids)

    tree.write(path, xml_declaration=True, encoding="UTF-8")

    if n_dropped or w_dropped or w_trimmed or r_dropped:
        logging.debug(
            "Enforced exact OSM bbox: nodes %d/%d dropped, "
            "ways %d/%d dropped, %d trimmed, relations %d/%d dropped",
            n_dropped,
            n_total,
            w_dropped,
            w_total,
            w_trimmed,
            r_dropped,
            r_total,
        )


_SAME_BBOX_TOL_DEG = 0.0005  # netconvert rounds the boundary it records


def _bbox_covers(outer: BBox, inner: BBox, tol: float = _BBOX_COVER_TOL_DEG) -> bool:
    """True if ``outer`` contains ``inner``, allowing ``tol`` degrees of slack."""
    return (
        outer[0] - tol <= inner[0]
        and outer[1] - tol <= inner[1]
        and outer[2] + tol >= inner[2]
        and outer[3] + tol >= inner[3]
    )


def _boxes_cover(boxes: list[BBox], inner: BBox, tol: float = _BBOX_COVER_TOL_DEG) -> bool:
    """True if the union of ``boxes`` contains ``inner``, allowing ``tol`` degrees of slack.

    ``inner`` is cut by each box in turn (each cut leaves at most four
    rectangles); it is covered when nothing remains. The boxes need not tile
    their envelope, so a spawn zone in a gap between them is not covered.
    """
    remaining = [inner]
    for west, south, east, north in boxes:
        west, south, east, north = west - tol, south - tol, east + tol, north + tol
        left: list[BBox] = []
        for r_west, r_south, r_east, r_north in remaining:
            if east <= r_west or west >= r_east or north <= r_south or south >= r_north:
                left.append((r_west, r_south, r_east, r_north))
                continue
            if r_west < west:
                left.append((r_west, r_south, west, r_north))
            if east < r_east:
                left.append((east, r_south, r_east, r_north))
            mid_west, mid_east = max(r_west, west), min(r_east, east)
            if r_south < south:
                left.append((mid_west, r_south, mid_east, south))
            if north < r_north:
                left.append((mid_west, north, mid_east, r_north))
        remaining = left
        if not remaining:
            return True
    return not remaining


def _bbox_union(*boxes: BBox) -> BBox:
    """Smallest bbox containing all ``boxes``."""
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _same_bbox(a: BBox, b: BBox, tol: float = _SAME_BBOX_TOL_DEG) -> bool:
    """True if the two bounding boxes agree within ``tol`` degrees on every side."""
    return all(abs(x - y) < tol for x, y in zip(a, b))


def _osm_extent_sidecar(osm_path: Path) -> Path:
    """The file next to an OSM file that records the extent it was requested for."""
    return osm_path.with_name(osm_path.name + ".extent.json")


def _record_osm_extent(osm_path: Path, extent: BBox) -> None:
    """Write the extent sidecar of ``osm_path``."""
    _osm_extent_sidecar(osm_path).write_text(
        json.dumps(list(_exact_bbox(extent))), encoding="utf-8"
    )


def _exact_bbox(bbox: BBox) -> BBox:
    """``bbox`` as plain floats, the form the extent sidecar records and compares."""
    west, south, east, north = (float(v) for v in bbox)
    return (west, south, east, north)


def _recorded_osm_extent(osm_path: Path) -> BBox | None:
    """The extent recorded in the sidecar of ``osm_path``, or None without a readable one."""
    sidecar = _osm_extent_sidecar(osm_path)
    if not sidecar.is_file():
        return None
    try:
        return _exact_bbox(json.loads(sidecar.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as exc:
        logging.warning(f"Ignoring unreadable OSM extent sidecar {sidecar}: {exc}")
        return None


def _read_extent_sidecar(sidecar: Path) -> list[BBox] | None:
    """Coverage boxes stored in an extent sidecar (either of its two forms)."""
    try:
        stored = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logging.warning(f"Ignoring unreadable OSM extent sidecar {sidecar}: {exc}")
        return None
    raw_boxes = stored.get("coverage") if isinstance(stored, dict) else [stored]
    boxes = [_as_bbox(b) for b in raw_boxes] if isinstance(raw_boxes, list) else []
    if not boxes or any(b is None for b in boxes):
        logging.warning(f"Ignoring OSM extent sidecar {sidecar} with no valid boxes")
        return None
    return [b for b in boxes if b is not None]


def _write_extent_sidecar(sidecar: Path, coverage: list[BBox]) -> None:
    """Store ``coverage``: a flat box when it is one, else envelope plus boxes."""
    if len(coverage) == 1:
        sidecar.write_text(json.dumps(list(coverage[0])), encoding="utf-8")
        return
    stored = {"extent": list(_bbox_union(*coverage)), "coverage": [list(b) for b in coverage]}
    sidecar.write_text(json.dumps(stored), encoding="utf-8")


def _osm_file_coverage(osm_path: Path) -> list[BBox] | None:
    """Boxes an OSM file was cut for, or None if unknown.

    Read from the extent sidecar written after a download, merge or clip, else from
    the file's ``<bounds>`` header (present in XAPI ``/api/map`` output, which
    is what the GIS pipeline stores). Data outside the header (nodes
    completing ways that cross the edge) does not count as coverage.
    """
    sidecar = _osm_extent_sidecar(osm_path)
    if sidecar.is_file():
        coverage = _read_extent_sidecar(sidecar)
        if coverage is not None:
            return coverage

    opener = gzip.open if osm_path.suffix == ".gz" else open
    try:
        with opener(osm_path, "rb") as f:
            for _, elem in eTree.iterparse(f, events=("start",)):
                if elem.tag == "bounds":
                    keys = ("minlon", "minlat", "maxlon", "maxlat")
                    west, south, east, north = (float(elem.get(k, "")) for k in keys)
                    return [(west, south, east, north)]
                if elem.tag in ("node", "way", "relation"):
                    break
    except (OSError, eTree.ParseError, ValueError) as exc:
        logging.warning(f"Could not read extent of OSM file {osm_path}: {exc}")
    return None


def _osm_file_extent(osm_path: Path) -> BBox | None:
    """Envelope of :func:`_osm_file_coverage`, or None if unknown."""
    coverage = _osm_file_coverage(osm_path)
    return _bbox_union(*coverage) if coverage else None


def _fetch_map_osm(extent: BBox, map_osm_path: Path) -> None:
    """Download OSM data for ``extent`` into ``map_osm_path`` plus its extent sidecar.

    Stage both files before publishing them. Keep a link to the previous map
    until its new sidecar is published, so a failed update preserves the old
    map and extent for later runs. The caller holds the cache lock.
    """
    map_osm_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = _osm_extent_sidecar(map_osm_path)
    with tempfile.TemporaryDirectory(
        dir=map_osm_path.parent, prefix=map_osm_path.name + "."
    ) as tmp_dir:
        tmp_path = Path(tmp_dir) / map_osm_path.name
        tmp_sidecar = Path(tmp_dir) / sidecar.name
        previous_map = Path(tmp_dir) / "previous.osm"
        _fetch_osm_from_overpass(extent, tmp_path)
        _write_extent_sidecar(tmp_sidecar, [extent])
        if map_osm_path.exists():
            os.link(map_osm_path, previous_map)
        os.replace(tmp_path, map_osm_path)
        try:
            os.replace(tmp_sidecar, sidecar)
        except OSError:
            if previous_map.exists():
                os.replace(previous_map, map_osm_path)
            else:
                map_osm_path.unlink(missing_ok=True)
            raise
    logging.info(f"Stored OSM data for map extent {extent} at {map_osm_path}")


def _is_bundled_osm_name(name: str) -> bool:
    return name.lower().endswith(_BUNDLED_OSM_SUFFIXES) and not name.lower().endswith(".raw.osm")


def _find_bundled_osm(map_dir: Path) -> list[Path]:
    """OSM files a map bundle carries under names other than MAP_OSM_FILENAME.

    A single ``map.osm.gz`` / ``map.osm.bz2`` / ``map.osm.pbf`` / ``map.pbf``
    beside the stage wins; otherwise every OSM or PBF file below ``map_dir``
    (per-tile extracts, for instance) is returned in path order. Staging
    directories of a cache update in progress are skipped.
    """
    if not map_dir.is_dir():
        return []
    for name in _BUNDLED_OSM_SINGLE_NAMES:
        if (map_dir / name).is_file():
            return [map_dir / name]
    found: list[Path] = []
    for path in sorted(map_dir.rglob("*")):
        parts = path.relative_to(map_dir).parts
        if any(part.startswith(MAP_OSM_FILENAME + ".") for part in parts[:-1]):
            continue
        if path.name == MAP_OSM_FILENAME or not _is_bundled_osm_name(path.name):
            continue
        if path.is_file():
            found.append(path)
    return found


def _as_bbox(value: object) -> BBox | None:
    """``value`` as a (west, south, east, north) box, or None if it is not one."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        west, south, east, north = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if not -180.0 <= west <= east <= 180.0:
        return None
    if not -90.0 <= south <= north <= 90.0:
        return None
    return (west, south, east, north)


def _osmium_fileinfo(path: Path) -> dict[str, object]:
    """Parsed ``osmium fileinfo --json`` output (header only; the data is not read)."""
    try:
        info = json.loads(_run_osmium("fileinfo", "--json", str(path)))
    except ValueError as exc:
        raise MobilityError(f"Unreadable osmium fileinfo output for {path}: {exc}") from exc
    return info if isinstance(info, dict) else {}


def _osm_header_extent(path: Path) -> BBox | None:
    """Union of the bounding boxes declared in an OSM file's header, or None."""
    header = _osmium_fileinfo(path).get("header")
    raw_boxes = header.get("boxes") if isinstance(header, dict) else None
    if not isinstance(raw_boxes, list) or not raw_boxes:
        return None
    boxes = [_as_bbox(b) for b in raw_boxes]
    if any(b is None for b in boxes):
        return None
    return _bbox_union(*(b for b in boxes if b is not None))


def _bundled_osm_coverage(sources: list[Path]) -> list[BBox] | None:
    """Boxes the bundled OSM files declare they were cut for, or None.

    The header boxes (``osmium extract`` and the XAPI ``/api/map`` endpoint
    both write one) are kept apart because tiles need not fill their
    envelope. None as soon as one file declares no box: the data's own
    bounding box is no substitute, since nodes kept for ways that cross the
    cut edge reach past the area that was actually extracted.
    """
    boxes: list[BBox] = []
    for src in sources:
        try:
            box = _osm_header_extent(src)
        except MobilityError as exc:
            logging.warning(f"Could not read the header of bundled OSM file {src}: {exc}")
            box = None
        if box is None:
            return None
        boxes.append(box)
    return boxes


def _stage_bundled_osm(sources: list[Path], map_osm_path: Path) -> None:
    """Merge the bundle's OSM files into ``map_osm_path`` plus its extent sidecar.

    Every file is sorted with ``osmium`` (clipping requires ordered input)
    and several are merged. When a file declares no coverage the result is
    published without a sidecar and is then trusted as covering any spawn
    zone, like a shipped ``map.osm`` without a ``<bounds>`` header. The
    caller holds the cache lock and has checked that ``map_osm_path`` is
    absent, so there is no previous map to preserve.
    """
    sidecar = map_osm_path.with_name(map_osm_path.name + ".extent.json")
    with tempfile.TemporaryDirectory(
        dir=map_osm_path.parent, prefix=map_osm_path.name + "."
    ) as tmp_dir:
        tmp_path = Path(tmp_dir) / map_osm_path.name
        if len(sources) == 1:
            _run_osmium("sort", str(sources[0]), "-o", str(tmp_path))
        else:
            sorted_paths: list[str] = []
            for i, src in enumerate(sources):
                sorted_path = Path(tmp_dir) / f"{i}.osm.pbf"
                _run_osmium("sort", str(src), "-o", str(sorted_path))
                sorted_paths.append(str(sorted_path))
            _run_osmium("merge", *sorted_paths, "-o", str(tmp_path))
        coverage = _bundled_osm_coverage(sources)
        tmp_sidecar = Path(tmp_dir) / sidecar.name
        if coverage is not None:
            _write_extent_sidecar(tmp_sidecar, coverage)
        # A sidecar left behind by an earlier map must not describe this one.
        sidecar.unlink(missing_ok=True)
        os.replace(tmp_path, map_osm_path)
        if coverage is None:
            logging.warning(
                f"Bundled OSM data merged into {map_osm_path} declares no extent; "
                "assuming it covers every spawn zone of this map"
            )
            return
        try:
            os.replace(tmp_sidecar, sidecar)
        except OSError:
            map_osm_path.unlink(missing_ok=True)
            raise
    logging.info(
        f"Merged {len(sources)} bundled OSM file(s) into {map_osm_path} "
        f"(extent {_bbox_union(*coverage)}, {len(coverage)} coverage box(es))"
    )


@contextmanager
def _map_osm_lock(map_osm_path: Path) -> Iterator[None]:
    """Hold an exclusive inter-process lock on the map OSM cache."""
    map_osm_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = map_osm_path.with_name(_MAP_OSM_LOCK_FILENAME)
    with open(lock_path, "a", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _existing_map_osm(map_osm_path: Path, bbox: BBox) -> tuple[Path | None, BBox | None]:
    """Inspect the cached map OSM file.

    Returns ``(path, extent)`` when the file's coverage boxes contain ``bbox``
    (``extent``, their envelope, is None if the file carries no extent and is
    trusted as is), ``(None, extent)`` when it is sound but does not cover
    ``bbox``, and ``(None, None)`` when there is no usable file. A file that
    holds no OSM data (for instance a cached Overpass error) is deleted
    together with its sidecar so it is never reused.
    """
    if not map_osm_path.is_file():
        return None, None
    try:
        _check_osm_file(map_osm_path)
    except _OverpassResponseError as exc:
        logging.warning(f"Discarding unusable map OSM file {map_osm_path}: {exc}")
        map_osm_path.unlink(missing_ok=True)
        _osm_extent_sidecar(map_osm_path).unlink(missing_ok=True)
        return None, None

    coverage = _osm_file_coverage(map_osm_path)
    if coverage is None:
        logging.warning(
            f"Map OSM file {map_osm_path} has no known extent; assuming it covers the spawn zone"
        )
        return map_osm_path, None
    existing_extent = _bbox_union(*coverage)
    if _boxes_cover(coverage, bbox):
        logging.info(f"Using map OSM data from {map_osm_path}")
        return map_osm_path, existing_extent
    logging.info(
        f"Map OSM data at {map_osm_path} (extent {existing_extent}) does not "
        f"cover the spawn zone bbox {bbox}"
    )
    return None, existing_extent


def _resolve_map_osm(
    bbox: BBox,
    osm_cache_dir: Path | None,
    map_extent: BBox | None,
) -> Path | None:
    """Return a map-level OSM file covering ``bbox``, downloading it if needed.

    Prefers the ``map.osm`` already in ``osm_cache_dir`` (shipped with the map
    bundle or stored by an earlier run). When it is absent but the bundle
    carries OSM data under other names (see :func:`_find_bundled_osm`), those
    files are merged into it once. When the result is still missing or too
    small and the map extent is known, one download covering the map, the
    previous file and ``bbox`` replaces it. Returns None when no map-level
    source is available or the map-level download is not possible (area over
    the Overpass limit, network or server failure, or a cache directory that
    cannot be written), in which case the caller falls back to a per-bbox
    download.
    """
    if osm_cache_dir is None:
        return None
    map_osm_path = Path(osm_cache_dir) / MAP_OSM_FILENAME
    try:
        return _resolve_map_osm_in_cache(bbox, map_osm_path, map_extent)
    except OSError as exc:
        logging.warning(
            f"Could not use the OSM cache in {osm_cache_dir} ({exc}); "
            "fetching OSM data for the spawn zone instead"
        )
        return None


def _resolve_map_osm_in_cache(
    bbox: BBox,
    map_osm_path: Path,
    map_extent: BBox | None,
) -> Path | None:
    """Body of :func:`_resolve_map_osm`; may raise ``OSError`` on cache I/O."""
    usable, existing_extent = _existing_map_osm(map_osm_path, bbox)
    if usable is not None:
        return usable
    bundled = [] if map_osm_path.exists() else _find_bundled_osm(map_osm_path.parent)
    if map_extent is None and not bundled:
        return None

    with _map_osm_lock(map_osm_path):
        # Another process may have completed the merge or download while we waited.
        usable, existing_extent = _existing_map_osm(map_osm_path, bbox)
        if usable is None and bundled and not map_osm_path.exists():
            usable, existing_extent = _merge_bundled_into_cache(bundled, map_osm_path, bbox)
        if usable is not None or map_extent is None:
            return usable
        return _download_map_into_cache(bbox, map_osm_path, map_extent, existing_extent)


def _merge_bundled_into_cache(
    bundled: list[Path], map_osm_path: Path, bbox: BBox
) -> tuple[Path | None, BBox | None]:
    """Stage the bundle's OSM files as the map OSM and inspect the result for ``bbox``.

    ``(None, None)`` when the merge fails; the caller then continues as if
    the bundle carried no OSM data. The caller holds the cache lock.
    """
    try:
        _stage_bundled_osm(bundled, map_osm_path)
    except MobilityError as exc:
        logging.warning(f"Could not merge the map's bundled OSM data ({exc})")
        return None, None
    return _existing_map_osm(map_osm_path, bbox)


def _download_map_into_cache(
    bbox: BBox,
    map_osm_path: Path,
    map_extent: BBox,
    existing_extent: BBox | None,
) -> Path | None:
    """Download one file covering the map, ``bbox`` and the previous file's extent.

    None when the download is not possible (area over the Overpass limit,
    network or server failure); the caller then fetches ``bbox`` on its own.
    The caller holds the cache lock.
    """
    boxes = [map_extent, bbox]
    if existing_extent is not None:
        boxes.append(existing_extent)
    extent = _bbox_union(*boxes)
    area_deg = _bbox_area_deg(extent)
    if area_deg > _MAX_OVERPASS_AREA_DEG:
        logging.warning(
            f"Map extent {extent} ({area_deg:.2f} deg²) exceeds the Overpass "
            f"limit of {_MAX_OVERPASS_AREA_DEG} deg²; fetching OSM data per "
            "spawn zone instead"
        )
        return None
    try:
        _fetch_map_osm(extent, map_osm_path)
    except MobilityError as exc:
        logging.warning(
            f"Could not download OSM data for the map extent ({exc}); "
            "fetching OSM data for the spawn zone instead"
        )
        return None
    return map_osm_path


def _no_osm_source_message(osm_cache_dir: Path | None, cause: Exception) -> str:
    """Error text naming the offline ways to supply OSM data when Overpass failed."""
    cause_text = cause.message if isinstance(cause, MobilityError) else str(cause)
    if osm_cache_dir is not None:
        offline = (
            f"ship the map's OSM data as {Path(osm_cache_dir) / MAP_OSM_FILENAME} "
            f"(any .osm or .pbf file below {osm_cache_dir} is merged into it), or set "
            f"{OSM_SOURCE_FILE_ENV} to"
        )
    else:
        offline = f"set {OSM_SOURCE_FILE_ENV} to"
    return (
        "Could not obtain OSM road data for the spawn zone from Overpass. To run "
        f"without Overpass, {offline} a local OSM extract covering the spawn zone. "
        f"Cause: {cause_text}"
    )


def _get_osm(
    bbox: BBox,
    osm_bbox_path: Path,
    osm_cache_dir: Path | None = None,
    map_extent: BBox | None = None,
) -> None:
    """Write the OSM data for ``bbox`` to ``osm_bbox_path``.

    Sources, in order: the file named by ``AODT_SUMO_OSM_SOURCE_FILE``; the
    map-level ``map.osm`` in ``osm_cache_dir`` (merged from the bundle's
    other OSM files or downloaded once for ``map_extent`` when absent); a
    per-bbox Overpass download. Whatever the source, the result is clipped
    to ``bbox``. When the last resort fails too, the error says where OSM
    data can be supplied offline.
    """
    raw_osm_path = osm_bbox_path.with_suffix(".raw.osm")
    try:
        source_file = os.environ.get(OSM_SOURCE_FILE_ENV)
        if source_file:
            _copy_osm_from_file(Path(source_file), raw_osm_path)
            source_path = raw_osm_path
        else:
            map_osm_path = _resolve_map_osm(bbox, osm_cache_dir, map_extent)
            if map_osm_path is not None:
                source_path = map_osm_path
            else:
                try:
                    _fetch_osm_from_overpass(bbox, raw_osm_path)
                except MobilityError as exc:
                    raise MobilityError(_no_osm_source_message(osm_cache_dir, exc)) from exc
                source_path = raw_osm_path

        if not source_path.exists():
            raise MobilityError("Failed to obtain OSM data")

        _clip_osm_by_bbox(source_path, osm_bbox_path, bbox)
        _record_osm_extent(osm_bbox_path, bbox)
    finally:
        raw_osm_path.unlink(missing_ok=True)

    logging.info("Successfully obtained OSM data")


def _build_osm(
    sumo_build_osm_tool: Path,
    sumo_net_file_path: Path,
    output_dir: Path,
    osm_bbox_path: Path,
) -> None:
    """Build OSM data into SUMO network using SUMO's osmBuild.py script."""
    _call_sumo_osm_build_tool(sumo_build_osm_tool, output_dir, osm_bbox_path)

    # Check if road network file was built successfully
    if not sumo_net_file_path.exists():
        raise MobilityError(
            "Network file not created. OSM file likely doesn't contain any "
            "urban data. Please check the spawn zone size."
        )
    _net_build_options_path(sumo_net_file_path).write_text(json.dumps(_NETCONVERT_OPTIONS))

    logging.info("Successfully built SUMO network from OSM data")


def _same_bbox_as_existing_net(
    bbox: tuple[float, float, float, float], sumo_net_file_path: Path
) -> bool:
    """Check if the existing SUMO network has the same bounding box as requested."""
    tree = eTree.parse(sumo_net_file_path)
    root = tree.getroot()

    location = root.find("location")
    if location is None:
        logging.debug("Could not find location tag in existing SUMO network")
        return False

    orig_boundary = location.get("origBoundary")
    if orig_boundary is None:
        logging.debug("Could not find origBoundary in location tag")
        return False

    orig_boundary_floats = tuple(map(float, orig_boundary.split(",")))
    if len(orig_boundary_floats) != 4:
        return False
    return _same_bbox(orig_boundary_floats, bbox)


def _needs_regeneration(
    bbox: tuple[float, float, float, float],
    sumo_net_file_path: Path,
    osm_bbox_path: Path,
) -> bool:
    """Determine if the SUMO network needs to be regenerated.

    A network for ``bbox`` built with the current options is reused as it is;
    SUMO runs on the network alone. Otherwise whatever cannot be reused is
    removed. The OSM extract only depends on the bounding box, so it is kept
    when its extent record says it was clipped to exactly ``bbox``, or, when it
    has no record, when a network built from it for ``bbox`` exists. In that
    case it gets the record, so a rebuild that stops after the network is
    removed can still be retried from the extract; the source it was taken
    from may no longer be reachable. An extract recorded for another bounding
    box is never reused, whatever network sits next to it.
    """
    net_for_bbox = sumo_net_file_path.exists() and _same_bbox_as_existing_net(
        bbox, sumo_net_file_path
    )
    if net_for_bbox and _built_with_current_options(sumo_net_file_path):
        return False

    recorded_extent = _recorded_osm_extent(osm_bbox_path) if osm_bbox_path.exists() else None
    extract_for_bbox = osm_bbox_path.exists() and (
        recorded_extent == _exact_bbox(bbox) or (recorded_extent is None and net_for_bbox)
    )
    if extract_for_bbox and recorded_extent is None:
        _record_osm_extent(osm_bbox_path, bbox)

    sumo_net_file_path.unlink(missing_ok=True)
    _net_build_options_path(sumo_net_file_path).unlink(missing_ok=True)
    if not extract_for_bbox:
        osm_bbox_path.unlink(missing_ok=True)
        _osm_extent_sidecar(osm_bbox_path).unlink(missing_ok=True)
    return True


def generate_net(
    bbox: BBox,
    job_paths: SumoMobilityJobPaths,
    sumo_tools: SumoTools,
    osm_cache_dir: Path | None = None,
    map_extent: BBox | None = None,
) -> None:
    """Generate SUMO network from OSM data within the specified bounding box.

    ``osm_cache_dir`` is the directory holding (or receiving) the loaded
    map's ``map.osm`` and ``map_extent`` its geographic extent; see
    :func:`_get_osm` for how they are used.
    """
    if _needs_regeneration(bbox, job_paths.sumo_net_file_path, job_paths.osm_bbox_path):
        if job_paths.osm_bbox_path.exists():
            logging.info("Rebuilding the SUMO network from the existing OSM extract.")
        else:
            _get_osm(
                bbox=bbox,
                osm_bbox_path=job_paths.osm_bbox_path,
                osm_cache_dir=osm_cache_dir,
                map_extent=map_extent,
            )
        _build_osm(
            sumo_build_osm_tool=sumo_tools.osm_build,
            sumo_net_file_path=job_paths.sumo_net_file_path,
            output_dir=job_paths.mobility_job_dir_path,
            osm_bbox_path=job_paths.osm_bbox_path,
        )
    else:
        logging.info("Found existing SUMO network for this bounding box.")

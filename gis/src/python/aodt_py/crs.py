# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CRS input validation and canonicalization."""

from __future__ import annotations

import functools
import logging
import re
import warnings
from numbers import Integral

import pyproj
from pyproj.exceptions import CRSError

logger = logging.getLogger(__name__)

_PROJ_HINT = re.compile(r"^(\+init=|\+proj=|proj=)", re.IGNORECASE)
_WKT_HINT = re.compile(
    r"^(GEOGCS|PROJCS|COMPD_CS|GEOCCS|VERT_CS|GEOGCRS|PROJCRS|"
    r"COMPOUNDCRS|BOUNDCRS|VERTCRS|ENGCRS)\s*\[",
    re.IGNORECASE,
)
_EPSG_PREFIX = re.compile(r"^EPSG\s*:\s*", re.IGNORECASE)
_ELLPS_WGS84 = re.compile(r"\+ellps=WGS84\b")
_DATUM_PARAMS = ("+datum=", "+towgs84=", "+nadgrids=")
_datum_logged: set[str] = set()


def horizontal_crs(crs) -> pyproj.CRS:
    """Return the horizontal sub-CRS of *crs* (compound-safe)."""
    crs = pyproj.CRS.from_user_input(crs)
    if crs.is_compound and crs.sub_crs_list:
        return crs.sub_crs_list[0]
    return crs


def normalize_crs(value: int | str, *, name: str = "crs") -> str:
    """Validate *value* and return a canonical CRS string.

    Accepted forms:

    * EPSG code as ``int`` or digit string (``6697``, ``"6697"``)
    * Authority string (``"EPSG:6697"``, ``"epsg:6697"``); stacked
      prefixes (``"EPSG:EPSG:6697"``) are collapsed
    * PROJ string (``"+proj=utm +zone=54 ..."``)
    * WKT

    EPSG-like inputs are stored as ``EPSG:<code>``. PROJ and WKT are
    stored as the stripped original string after pyproj accepts them.
    """
    candidate = _coerce_crs_candidate(value, name=name)
    if (
        _PROJ_HINT.match(candidate)
        and _ELLPS_WGS84.search(candidate)
        and not any(tag in candidate for tag in _DATUM_PARAMS)
    ):
        # A bare ``+ellps=WGS84`` is an unknown datum to PROJ: transforms
        # to real WGS-84 CRSs degrade to a ballpark geographic offset.
        fixed = _ELLPS_WGS84.sub("+datum=WGS84", candidate)
        if candidate not in _datum_logged:
            _datum_logged.add(candidate)
            logger.info(
                "normalize_crs: %r has +ellps=WGS84 without a datum — "
                "using +datum=WGS84", candidate,
            )
        candidate = fixed
    try:
        pyproj.CRS.from_user_input(candidate)
    except CRSError as exc:
        raise ValueError(
            f"Invalid {name}: {value!r} is not a recognized CRS "
            f"(EPSG code, EPSG:code, or PROJ/WKT). {exc}"
        ) from exc
    return candidate


def _coerce_crs_candidate(value: object, *, name: str) -> str:
    """Normalize *value* to an EPSG/PROJ/WKT string before pyproj validation."""
    if value is None or isinstance(value, bool):
        raise ValueError(
            f"{name} must be an EPSG code, authority string, or PROJ/WKT, "
            f"got {value!r}"
        )
    if isinstance(value, Integral):
        code = int(value)
        if code <= 0:
            raise ValueError(
                f"{name} EPSG code must be a positive integer, got {value!r}"
            )
        return f"EPSG:{code}"
    if not isinstance(value, str):
        raise TypeError(
            f"{name} must be an int or str, got {type(value).__name__}"
        )

    text = value.strip()
    if not text:
        raise ValueError(f"{name} must be a non-empty CRS string")
    if _PROJ_HINT.match(text) or _WKT_HINT.match(text):
        return text
    if text.isdigit():
        return f"EPSG:{int(text)}"

    rest = text
    saw_epsg = False
    while True:
        match = _EPSG_PREFIX.match(rest)
        if not match:
            break
        saw_epsg = True
        rest = rest[match.end():].strip()
    if saw_epsg:
        if not rest:
            raise ValueError(f"{name} has an empty EPSG code: {value!r}")
        if rest.isdigit():
            return f"EPSG:{int(rest)}"
        if _PROJ_HINT.match(rest) or _WKT_HINT.match(rest):
            return rest
        return f"EPSG:{rest}"
    return text


# ---------------------------------------------------------------------------
# Transformers and CRS introspection
# ---------------------------------------------------------------------------

def _canonical(value) -> str:
    """Canonicalize *value* (str, int, or pyproj.CRS) for cache keys."""
    if isinstance(value, pyproj.CRS):
        return value.srs
    return normalize_crs(value)


def get_transformer(src, dst, *, vertical: bool = False) -> pyproj.Transformer:
    """Return a cached ``pyproj.Transformer`` from *src* to *dst*.

    With ``vertical=True`` the operation must be grid-accurate: PROJ's
    ``only_best`` is requested and a ballpark/unknown-accuracy result is a
    hard error (a missing geoid grid must not silently degrade to identity).
    """
    src_c, dst_c = _canonical(src), _canonical(dst)
    return _get_transformer_cached(src_c, dst_c, vertical)


@functools.lru_cache(maxsize=64)
def _get_transformer_cached(src: str, dst: str, vertical: bool) -> pyproj.Transformer:
    if vertical:
        return _grid_accurate_transformer(src, dst)
    tx = pyproj.Transformer.from_crs(src, dst, always_xy=True)
    description = tx.description or ""
    logger.info(
        "Transformer %s -> %s: %s (accuracy=%s)", src, dst, description, tx.accuracy,
    )
    if "ballpark" in description.lower():
        raise RuntimeError(
            f"Ballpark (low-accuracy) transformation {src} -> {dst}: "
            f"{description}. The source CRS has no usable datum (e.g. a PROJ "
            f"string with +ellps but no +datum/+towgs84) or PROJ lacks the "
            f"operation; fix the CRS definition or install the PROJ grid."
        )
    return tx


def _grid_accurate_transformer(src: str, dst: str) -> pyproj.Transformer:
    """Return the best non-ballpark operation *src* -> *dst*, or raise.

    ``only_best`` alone is not sufficient: with no grid on disk and no
    network PROJ still returns a ballpark vertical operation, and with the
    grid present the multi-candidate transformer reports no description or
    accuracy. ``TransformerGroup`` exposes both conditions explicitly.
    """
    from pyproj.transformer import TransformerGroup

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        group = TransformerGroup(src, dst, always_xy=True, allow_ballpark=False)
    if not group.best_available or not group.transformers:
        missing = ", ".join(
            g.url or g.short_name
            for op in group.unavailable_operations for g in op.grids if not g.available
        )
        raise RuntimeError(
            f"No grid-accurate vertical transformation {src} -> {dst}"
            + (f" (missing grid: {missing})" if missing else " (only ballpark operations exist)")
            + ". Install the PROJ geoid grid or enable PROJ_NETWORK."
        )
    tx = group.transformers[0]
    logger.info("Vertical transformer %s -> %s: %s", src, dst, tx.description)
    return tx


def require_projected(crs_str, *, name: str = "crs") -> None:
    """Raise ValueError unless *crs_str* is projected (compound: check the
    horizontal part).

    Geographic, geocentric and engineering CRSs are all rejected: the
    scene code treats the CRS as a planar XY frame in metres.
    """
    crs = pyproj.CRS(normalize_crs(crs_str, name=name))
    check = crs.sub_crs_list[0] if crs.is_compound and crs.sub_crs_list else crs
    if not check.is_projected:
        kind = (check.type_name or "non-projected").lower()
        raise ValueError(f"{name} must be a projected CRS, got {kind} {crs_str!r}")


def to_xy_order(crs_str) -> bool:
    """True when the authority axis order is northing/latitude first."""
    crs = pyproj.CRS(crs_str)
    if crs.is_compound and crs.sub_crs_list:
        crs = crs.sub_crs_list[0]
    axis_info = crs.axis_info
    if not axis_info:
        return False
    direction = (axis_info[0].direction or "").lower()
    return direction == "north"


def detect_axis_swap(sample_xy, crs_str) -> bool:
    """True when columns 0/1 of *sample_xy* must be swapped to get x, y order.

    Real-world data (CityGML in particular) routinely ignores the authority
    axis order, so the ordering is decided empirically: whichever order
    reprojects into the CRS ``area_of_use`` wins. Ties (or unusable samples)
    fall back to the authority order from :func:`to_xy_order`.
    """
    import numpy as np

    authority = to_xy_order(crs_str)
    pts = np.asarray(sample_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 2:
        logger.info(
            "detect_axis_swap %s: no usable sample — authority order %s",
            crs_str, authority,
        )
        return authority
    if pts.shape[0] > 64:
        idx = np.unique(np.r_[0, pts.shape[0] - 1,
                              np.linspace(0, pts.shape[0] - 1, 64).astype(np.int64)])
        pts = pts[idx]
    pts = pts[:, :2]

    horiz = horizontal_crs(crs_str)
    try:
        tx = get_transformer(horiz, "EPSG:4326")
        lons_a, lats_a = (np.asarray(a, dtype=np.float64)
                          for a in tx.transform(pts[:, 0], pts[:, 1]))
        lons_s, lats_s = (np.asarray(a, dtype=np.float64)
                          for a in tx.transform(pts[:, 1], pts[:, 0]))
    except Exception:
        logger.info(
            "detect_axis_swap %s: transform failed — authority order %s",
            crs_str, authority, exc_info=True,
        )
        return authority

    aou = horiz.area_of_use

    def _score(lons: np.ndarray, lats: np.ndarray) -> float:
        ok = np.isfinite(lons) & np.isfinite(lats)
        if aou is not None:
            ok &= ((lons >= aou.west - 1.0) & (lons <= aou.east + 1.0)
                   & (lats >= aou.south - 1.0) & (lats <= aou.north + 1.0))
        else:
            ok &= (np.abs(lats) <= 90.0) & (np.abs(lons) <= 180.0)
        return float(np.count_nonzero(ok)) / lats.size

    score_as, score_sw = _score(lons_a, lats_a), _score(lons_s, lats_s)
    if score_as > score_sw:
        chosen, rule = False, f"data (score {score_as:.2f} vs {score_sw:.2f})"
    elif score_sw > score_as:
        chosen, rule = True, f"data (score {score_sw:.2f} vs {score_as:.2f})"
    else:
        chosen, rule = authority, f"authority order (tie {score_as:.2f})"
    if chosen != authority:
        logger.warning(
            "detect_axis_swap %s: data axis order contradicts the authority "
            "order — swapping columns 0/1 (authority said %s; %s)",
            crs_str, "swap" if authority else "no swap", rule,
        )
    else:
        logger.info("detect_axis_swap %s: swap=%s decided by %s",
                    crs_str, chosen, rule)
    return chosen


def vertical_crs_of(crs_str) -> str | None:
    """Return ``"EPSG:<code>"`` of the vertical sub-CRS of a compound CRS."""
    if not crs_str:
        return None
    try:
        crs = pyproj.CRS(crs_str)
        if not crs.is_compound or len(crs.sub_crs_list) < 2:
            return None
        code = crs.sub_crs_list[1].to_epsg()
        return f"EPSG:{code}" if code is not None else None
    except Exception:
        logger.debug("Failed to derive vertical CRS from %r", crs_str, exc_info=True)
        return None


# asim:vertical_datum of an export whose heights are tied to no vertical
# datum (a layer of unknown datum, or buildings grounded on a synthetic
# plane). Written so that every export states its datum; readers treat it
# as no datum.
UNKNOWN_VERTICAL_DATUM = "unknown"


def exported_vertical_datum(frame_datum) -> str:
    """asim:vertical_datum value for a scene frame's ``vertical_datum``."""
    return UNKNOWN_VERTICAL_DATUM if frame_datum is None else str(frame_datum)


def named_vertical_crs(name) -> str:
    """Map a vertical-datum name to ``"EPSG:<code>"`` or ``"ellipsoid"``."""
    text = str(name).strip()
    lowered = text.lower()
    if lowered == "ellipsoid":
        return "ellipsoid"
    named = {"egm96": 5773, "egm2008": 3855}
    if lowered in named:
        return f"EPSG:{named[lowered]}"
    if re.match(r"^epsg:\d+$", lowered):
        code = lowered.split(":", 1)[1]
        crs = pyproj.CRS(f"EPSG:{code}")
        if crs.is_vertical:
            return f"EPSG:{code}"
    raise ValueError(
        f"Unknown vertical datum {name!r} — expected 'ellipsoid', 'egm96', "
        "'egm2008', or 'EPSG:<vertical code>'"
    )


def utm_crs_for(lon: float, lat: float, datum_crs_str) -> str:
    """Return ``"EPSG:<code>"`` of the UTM CRS at (*lon*, *lat*) for the datum.

    For a compound CRS (e.g. ``EPSG:6697`` or ``EPSG:6668+6695``) the datum
    is read from its horizontal component; PROJ's datum accessor is defined
    for single CRSs only and may return nothing for the compound itself.
    """
    datum_name = None
    try:
        crs = pyproj.CRS(datum_crs_str)
        if crs.is_compound and crs.sub_crs_list:
            crs = crs.sub_crs_list[0]
        datum_name = crs.datum.name
    except Exception:
        logger.debug("Could not read datum name from %r", datum_crs_str, exc_info=True)
    if datum_name:
        aoi = pyproj.aoi.AreaOfInterest(lon, lat, lon, lat)
        for info in pyproj.database.query_utm_crs_info(
            datum_name=datum_name, area_of_interest=aoi,
        ):
            return f"EPSG:{info.code}"
        # The database datum name does not always match the CRS datum name;
        # filter candidates by their own datum instead.
        for info in pyproj.database.query_utm_crs_info(area_of_interest=aoi):
            try:
                if pyproj.CRS(f"EPSG:{info.code}").datum.name == datum_name:
                    return f"EPSG:{info.code}"
            except Exception:
                continue
    return f"EPSG:{convert_wgs_to_utm_code(lon, lat)}"


def convert_wgs_to_utm_code(lon: float, lat: float) -> int:
    """Return the WGS-84 UTM EPSG code covering (*lon*, *lat*)."""
    zone = min(max(int((lon + 180.0) // 6.0), 0), 59) + 1
    return (32600 if lat >= 0 else 32700) + zone


_URN_EPSG = re.compile(r"EPSG:(?::)?(\d+)", re.IGNORECASE)
_OGC_HTTP = re.compile(r"opengis\.net/def/crs/EPSG/\d+/(\d+)", re.IGNORECASE)


def crs_from_srsname(srs: str) -> str | None:
    """Parse a CityGML/GeoJSON srsName into a canonical CRS string.

    Handles ``"EPSG:6697"``, ``"urn:ogc:def:crs:EPSG::6697"``, compound URNs
    like ``"urn:ogc:def:crs,crs:EPSG::6668,crs:EPSG::6695"`` (returned as
    ``"EPSG:6668+6695"``), and ``"http://www.opengis.net/def/crs/EPSG/0/6697"``.
    Returns ``None`` when unparseable.
    """
    if not srs or not isinstance(srs, str):
        return None
    text = srs.strip()
    if not text:
        return None

    http = _OGC_HTTP.search(text)
    if http:
        return f"EPSG:{http.group(1)}"

    codes = _URN_EPSG.findall(text)
    if not codes:
        return None
    if len(codes) == 1:
        return f"EPSG:{codes[0]}"
    compound = "EPSG:" + "+".join(codes)
    try:
        pyproj.CRS(compound)
    except CRSError:
        return None
    return compound


def transform_bounds_wgs84(
    bounds_xy: tuple[float, float, float, float],
    crs_str,
) -> tuple[float, float, float, float]:
    """Transform ``(minX, minY, maxX, maxY)`` in *crs_str* to WGS-84 bounds."""
    tx = get_transformer(crs_str, "EPSG:4326")
    min_x, min_y, max_x, max_y = bounds_xy
    try:
        west, south, east, north = tx.transform_bounds(
            min_x, min_y, max_x, max_y, densify_pts=21,
        )
    except Exception:
        xs = [min_x, min_x, max_x, max_x]
        ys = [min_y, max_y, min_y, max_y]
        lons, lats = tx.transform(xs, ys)
        west, south, east, north = min(lons), min(lats), max(lons), max(lats)
    return (west, south, east, north)

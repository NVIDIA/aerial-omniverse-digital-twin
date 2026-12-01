# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import buildings from OpenStreetMap via the osm3d C++ module."""

from __future__ import annotations

import logging

import pyproj

from ..mesh_utils import BUILDING_WELD_TOL_M
from ..scene_data import BuildingCollection, LayerFrame

logger = logging.getLogger(__name__)


def _wgs84_tmerc_crs(origin_lat: float, origin_lon: float) -> str:
    """Return a WGS84 transverse Mercator PROJ string centered on the origin."""
    return (
        f"+proj=tmerc +lat_0={origin_lat} +lon_0={origin_lon} "
        f"+k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )


def _filter_to_bounds(
    collection: BuildingCollection,
    bounds: tuple[float, float, float, float],
    to_local: pyproj.Transformer,
) -> BuildingCollection:
    """Drop buildings whose footprint AABB lies entirely outside *bounds*.

    OSM clips keep complete ways that cross the bbox edge, so the staged
    file can still contain shells kilometres away. Interiors and mobility
    must not run on those leaked features.
    """
    min_lon, min_lat, max_lon, max_lat = bounds
    corner_lons = [min_lon, max_lon, min_lon, max_lon]
    corner_lats = [min_lat, min_lat, max_lat, max_lat]
    xs, ys = to_local.transform(corner_lons, corner_lats)
    rect_min_x, rect_max_x = min(xs), max(xs)
    rect_min_y, rect_max_y = min(ys), max(ys)

    kept = BuildingCollection()
    dropped = 0
    for building in collection:
        lower, upper = building.lower, building.upper
        if (
            upper[0] < rect_min_x or lower[0] > rect_max_x
            or upper[1] < rect_min_y or lower[1] > rect_max_y
        ):
            dropped += 1
            continue
        kept.add(building)
    if dropped:
        logger.info(
            "OSM import: dropped %d building(s) entirely outside the "
            "requested bounds (kept %d; clipped OSM inputs retain complete "
            "boundary-crossing features).",
            dropped, len(kept),
        )
    return kept


class Osm3dBuildingImporter:
    """Load OSM/PBF buildings in-process via ``osm3d``.

    Vertices from C++ are (lon, lat, z). This importer projects to a local
    WGS84 transverse Mercator centered on the AOI, then unions ``building:part``
    prisms that share an OSM outline into watertight shells.
    """

    def run(
        self,
        *,
        bounds: tuple[float, float, float, float],
        osm_file: str | None = None,
        weld_tol_m: float = BUILDING_WELD_TOL_M,
    ) -> BuildingCollection:
        """Import OSM buildings in *bounds* from *osm_file*."""
        if not osm_file:
            raise ValueError(
                "Osm3dBuildingImporter requires osm_file "
                "(staged .osm / .pbf from the OSM job)"
            )

        import osm3d

        from ..building_part_compose import compose_osm_buildings

        min_lon, min_lat, max_lon, max_lat = bounds
        origin_lat = 0.5 * (min_lat + max_lat)
        origin_lon = 0.5 * (min_lon + max_lon)
        crs = _wgs84_tmerc_crs(origin_lat, origin_lon)
        to_local = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)

        raw = osm3d.load_osm(osm_file)

        self._georef = {
            "center_lat": origin_lat,
            "center_lon": origin_lon,
            "origin_lat": origin_lat,
            "origin_lon": origin_lon,
            "crs": crs,
        }

        collection = compose_osm_buildings(raw, to_local, weld_tol_m=weld_tol_m)
        collection = _filter_to_bounds(collection, bounds, to_local)
        collection.frame = LayerFrame.SCENE
        collection.source_crs = crs
        collection.vertical_crs = None
        collection.heights_absolute = False
        logger.info(
            "OSM (osm3d, composed): imported %d watertight shells",
            len(collection),
        )
        return collection

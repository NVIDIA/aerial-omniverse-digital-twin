# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SceneBuilder — orchestrates import, normalization, harmonization, and export."""

from __future__ import annotations

import logging
import os
import pathlib
import shutil
from typing import Any, Optional, Protocol, runtime_checkable

from .scene_data import (
    BuildingCollection,
    GroundPatchMesh,
    InteriorMesh,
    LayerFrame,
    MobilityMesh,
    SceneFrame,
    SceneBounds,
    TerrainMesh,
    InstanceLayer,
    Prototype,
    VegetationLayer,
)
from .source_registry import SourceRegistry
from .vegetation_bounds import filter_vegetation_to_bounds, resolve_vegetation_bounds_wgs84

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocols for pluggable components
# ---------------------------------------------------------------------------

@runtime_checkable
class TerrainImporter(Protocol):
    """Plugin that loads terrain into a :class:`TerrainMesh`."""

    def run(self, **kwargs) -> TerrainMesh:
        """Import terrain and return the resulting mesh."""
        ...


@runtime_checkable
class BuildingImporter(Protocol):
    """Plugin that loads buildings into a :class:`BuildingCollection`."""

    def run(self, **kwargs) -> BuildingCollection:
        """Import buildings and return the resulting collection."""
        ...


@runtime_checkable
class Harmonizer(Protocol):
    """Plugin that adjusts scene layers so they sit together (e.g. terraform)."""

    requires: tuple[str, ...]

    def run(self, scene: "SceneBuilder", **config) -> None:
        """Apply this harmonizer to *scene* in place."""
        ...


@runtime_checkable
class Exporter(Protocol):
    """Plugin that writes a :class:`SceneBuilder` to an on-disk format."""

    def export(self, scene: "SceneBuilder", path: str, **kwargs) -> None:
        """Write *scene* to *path*."""
        ...


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_terrain_importers: dict[str, type] = {}
_building_importers: dict[str, type] = {}
_vegetation_importers: dict[str, type] = {}
_harmonizers: list[type] = []
_exporters: dict[str, type] = {}


def _register_builtins() -> None:
    """Register built-in importers, harmonizers, and exporters."""
    from .importers.gml_buildings import GmlBuildingImporter
    from .importers.gml_terrain import GmlTerrainImporter
    from .importers.osm3d_buildings import Osm3dBuildingImporter
    from .importers.usd_scene import UsdBuildingImporter, UsdTerrainImporter
    from .importers.geotiff_terrain import GeoTiffTerrainImporter
    from .importers.terrarium_terrain import TerrariumTerrainImporter
    from .importers.srtm_terrain import SrtmTerrainImporter
    from .importers.csv_vegetation import CsvVegetationImporter
    from .importers.geojson_vegetation import GeoJsonVegetationImporter
    from .importers.procedural_vegetation import ProceduralVegetationImporter
    from .harmonizers.terrain_buildings import TerrainBuildingHarmonizer
    from .exporters.aodt_usd_exporter import AodtUsdExporter
    from .exporters.cesium3dtiles_exporter import Cesium3dtilesExporter
    from .exporters.quantizedmesh import QuantizedMeshExporter
    from .exporters.tiled_usd_exporter import TiledUsdExporter

    _terrain_importers.setdefault("gml", GmlTerrainImporter)
    _terrain_importers.setdefault("usd", UsdTerrainImporter)
    _terrain_importers.setdefault("geotiff", GeoTiffTerrainImporter)
    _terrain_importers.setdefault("terrarium", TerrariumTerrainImporter)
    _terrain_importers.setdefault("srtm", SrtmTerrainImporter)
    _building_importers.setdefault("gml", GmlBuildingImporter)
    _building_importers.setdefault("osm", Osm3dBuildingImporter)
    _building_importers.setdefault("osm3d", Osm3dBuildingImporter)
    _building_importers.setdefault("usd", UsdBuildingImporter)
    _vegetation_importers.setdefault("geojson", GeoJsonVegetationImporter)
    _vegetation_importers.setdefault("csv", CsvVegetationImporter)
    _vegetation_importers.setdefault("procedural", ProceduralVegetationImporter)

    if TerrainBuildingHarmonizer not in _harmonizers:
        _harmonizers.append(TerrainBuildingHarmonizer)

    _exporters.setdefault("usd", AodtUsdExporter)
    _exporters.setdefault("tiled-usd", TiledUsdExporter)
    _exporters.setdefault("cesium3dtiles", Cesium3dtilesExporter)
    _exporters.setdefault("quantizedmesh", QuantizedMeshExporter)


# ---------------------------------------------------------------------------
# SceneBuilder
# ---------------------------------------------------------------------------

class SceneBuilder:
    """In-memory GIS scene: import, normalize, harmonize, and export layers."""

    def __init__(self) -> None:
        _register_builtins()

        self.terrain: Optional[TerrainMesh] = None
        self.terrain_unclipped: Optional[TerrainMesh] = None
        self.terrain_clip_box: Optional[tuple[float, float, float, float]] = None
        self.buildings: Optional[BuildingCollection] = None
        self.interiors: Optional[dict[str, InteriorMesh]] = None
        self.ground_patches: Optional[dict[str, GroundPatchMesh]] = None
        self.mobility: Optional[MobilityMesh] = None
        self.vegetation: Optional[InstanceLayer] = None
        self.bounds: Optional[SceneBounds] = None
        self.frame: Optional[SceneFrame] = None
        self.default_source_crs: Optional[str] = None
        self.default_vertical_crs: Optional[str] = None
        self.meters_per_unit: float = 0.01
        self._temp_dirs: list[str] = []
        self._download_extent: Optional[tuple[float, float, float, float]] = None
        self._download_extent_used: bool = False
        self._osm_file: Optional[str] = None
        self.sources: SourceRegistry = SourceRegistry()
        self.debug: bool = False

    # -- CRS ----------------------------------------------------------------

    def set_scene_crs(self, crs: int | str) -> None:
        """Set the scene CRS (EPSG code, ``EPSG:code``, PROJ, or WKT)."""
        from .crs import normalize_crs, require_projected

        if self.frame is None:
            self.frame = SceneFrame()
        self.frame.scene_crs = normalize_crs(crs, name="crs")
        require_projected(self.frame.scene_crs, name="crs")

    def set_scene_anchor(self, lat: float, lon: float) -> None:
        """Set the explicit WGS-84 scene origin (latitude, longitude)."""
        if self.frame is None:
            self.frame = SceneFrame()
        self.frame.anchor_lat = float(lat)
        self.frame.anchor_lon = float(lon)
        self.frame.anchor_explicit = True

    def set_crs(
        self,
        epsg_in: int | str,
        epsg_out: int | str | None = None,
    ) -> None:
        """Set the default source CRS and optional output (scene) CRS.

        *epsg_in* is applied as ``source_crs`` to every already-imported
        layer with ``frame == SOURCE`` and no detected CRS, and is stored
        for layers imported later. *epsg_out* (or *epsg_in* when omitted)
        becomes ``frame.scene_crs`` and must be projected.
        """
        from .crs import normalize_crs, require_projected

        if self.frame is None:
            self.frame = SceneFrame()
        source_crs = normalize_crs(epsg_in, name="epsg_in")
        self.default_source_crs = source_crs
        for name, layer in (
            ("buildings", self.buildings),
            ("terrain", self.terrain),
            ("vegetation", self.vegetation),
        ):
            if (
                layer is not None
                and getattr(layer, "frame", LayerFrame.LOCAL) == LayerFrame.SOURCE
                and getattr(layer, "source_crs", None) is None
            ):
                layer.source_crs = source_crs
                logger.info("Layer %s: source_crs set to %s", name, source_crs)
        if epsg_out is None or (isinstance(epsg_out, str) and not epsg_out.strip()):
            self.frame.scene_crs = source_crs
        else:
            self.frame.scene_crs = normalize_crs(epsg_out, name="epsg_out")
        require_projected(self.frame.scene_crs, name="epsg_out")

    def set_vertical_datum(self, datum: str) -> None:
        """Set the default vertical datum for height interpretation.

        *datum* is ``"ellipsoid"``, a named geoid (``"egm96"``,
        ``"egm2008"``), or ``"EPSG:<code>"``.  Layers that already carry a
        ``vertical_crs`` are left untouched (logged); layers without one
        — present and future — are filled with it.
        """
        from .crs import named_vertical_crs

        v = named_vertical_crs(datum)
        self.default_vertical_crs = v
        for name, layer in (
            ("buildings", self.buildings),
            ("terrain", self.terrain),
            ("vegetation", self.vegetation),
        ):
            if layer is None:
                continue
            if getattr(layer, "vertical_crs", None) is None:
                layer.vertical_crs = v
                logger.info("Layer %s: vertical_crs set to %s", name, v)
            else:
                logger.info(
                    "Layer %s: vertical_crs already %s — not overridden",
                    name, layer.vertical_crs,
                )

    def set_units(self, units: str) -> None:
        """Set the scene linear units.

        Parameters
        ----------
        units : str
            ``"cm"`` for centimetres (``meters_per_unit = 0.01``) or
            ``"m"`` for metres (``meters_per_unit = 1.0``).
        """
        if units == "cm":
            self.meters_per_unit = 0.01
        elif units == "m":
            self.meters_per_unit = 1.0
        else:
            raise ValueError(f"Unknown units {units!r}, expected 'cm' or 'm'")

    # -- Download extent ----------------------------------------------------

    def set_download_extent(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
    ) -> None:
        """Explicitly set the geographic extent used for downloads and
        procedural generation.

        Parameters are WGS-84 ``(minLon, minLat, maxLon, maxLat)``.
        """
        if self._download_extent_used:
            logger.warning(
                "download_extent was already consumed by a download/generation "
                "step. Changing it now may cause inconsistencies with "
                "previously fetched data."
            )
        self._download_extent = (
            float(min_lon), float(min_lat), float(max_lon), float(max_lat),
        )
        logger.info("Download extent set explicitly: %s", self._download_extent)

    @property
    def download_extent(self) -> tuple[float, float, float, float]:
        """Geographic extent ``(minLon, minLat, maxLon, maxLat)`` used for
        fetching external data and procedural generation.

        If not set explicitly via :meth:`set_download_extent`, it is
        auto-derived from imported layers the first time it is read.
        """
        if self._download_extent is None:
            self._download_extent = self._derive_download_extent()
            logger.info(
                "Download extent auto-derived from imported layers: %s",
                self._download_extent,
            )
        self._download_extent_used = True
        return self._download_extent

    def _derive_download_extent(
        self,
    ) -> tuple[float, float, float, float]:
        """Compute a WGS-84 bounding box from all imported layers."""
        import numpy as np

        min_lon = np.inf
        min_lat = np.inf
        max_lon = -np.inf
        max_lat = -np.inf
        has_data = False

        if self.buildings is not None and len(self.buildings) > 0:
            b = self.building_bounds_geographic()
            min_lon, min_lat = min(min_lon, b[0]), min(min_lat, b[1])
            max_lon, max_lat = max(max_lon, b[2]), max(max_lat, b[3])
            has_data = True

        if self.vegetation is not None and not self.vegetation.is_empty:
            lons = self.vegetation.positions_geo[:, 0]
            lats = self.vegetation.positions_geo[:, 1]
            min_lon, min_lat = min(min_lon, lons.min()), min(min_lat, lats.min())
            max_lon, max_lat = max(max_lon, lons.max()), max(max_lat, lats.max())
            has_data = True

        if not has_data:
            raise ValueError(
                "Cannot derive download_extent — no buildings or vegetation "
                "imported. Call set_download_extent() explicitly or import "
                "data first."
            )

        return (float(min_lon), float(min_lat), float(max_lon), float(max_lat))

    # -- OSM file ------------------------------------------------------------

    @property
    def osm_file(self) -> Optional[str]:
        """Path to a pre-downloaded ``.osm`` file, or *None*."""
        return self._osm_file

    @osm_file.setter
    def osm_file(self, path: Optional[str]) -> None:
        """Set or clear the path to a pre-downloaded ``.osm`` file."""
        self._osm_file = str(path) if path is not None else None

    # -- Geographic helpers --------------------------------------------------

    def _resolve_anchor_xy(self) -> None:
        """Project ``anchor_lat``/``anchor_lon`` into scene CRS when needed."""
        frame = self.frame
        if (
            frame is None
            or frame.scene_crs is None
            or frame.anchor_lat is None
            or frame.anchor_lon is None
        ):
            return
        if frame.anchor_x is not None and frame.anchor_y is not None:
            return
        from .crs import get_transformer

        tx = get_transformer("EPSG:4326", frame.scene_crs)
        x, y = tx.transform(frame.anchor_lon, frame.anchor_lat)
        frame.anchor_x, frame.anchor_y = float(x), float(y)

    def layer_bounds_wgs84(self, layer) -> tuple[float, float, float, float]:
        """Return WGS-84 (minLon, minLat, maxLon, maxLat) for *layer*.

        Handles all layer frames: SOURCE bounds are transformed from
        ``source_crs``, SCENE from ``frame.scene_crs``, LOCAL by shifting
        through the resolved anchor first.
        """
        from .crs import transform_bounds_wgs84

        frame = getattr(layer, "frame", LayerFrame.LOCAL)
        if frame == LayerFrame.SOURCE:
            crs_str = getattr(layer, "source_crs", None)
            if crs_str is None:
                crs_str = self.default_source_crs
            if crs_str is None:
                raise ValueError(
                    "Layer has no source_crs — cannot compute geographic bounds."
                )
        else:
            crs_str = self.frame.scene_crs if self.frame else None
            if crs_str is None:
                raise ValueError(
                    "No scene CRS — cannot compute geographic bounds. "
                    "Call set_scene_crs() or import from a georeferenced source."
                )

        lo = layer.bounds_lower[:2].astype(float)
        hi = layer.bounds_upper[:2].astype(float)
        if frame == LayerFrame.LOCAL:
            self._resolve_anchor_xy()
            if self.frame.anchor_x is None or self.frame.anchor_y is None:
                raise ValueError(
                    "Anchor is not resolved — cannot compute geographic bounds."
                )
            lo = lo + (self.frame.anchor_x, self.frame.anchor_y)
            hi = hi + (self.frame.anchor_x, self.frame.anchor_y)
        return transform_bounds_wgs84(
            (lo[0], lo[1], hi[0], hi[1]), crs_str,
        )

    def building_bounds_geographic(self) -> tuple[float, float, float, float]:
        """Return WGS-84 (minLon, minLat, maxLon, maxLat) covering all
        imported buildings.
        """
        if self.buildings is None or len(self.buildings) == 0:
            raise ValueError("No buildings imported — call import_buildings() first")
        return self.layer_bounds_wgs84(self.buildings)

    def _building_footprints_wgs84(self) -> list:
        """Return building footprints as Shapely polygons in WGS-84.

        Each building mesh is projected from its current frame to WGS-84,
        then a 2-D convex hull of the XY vertices is computed.
        """
        if self.buildings is None or len(self.buildings) == 0:
            return []

        import numpy as np
        import shapely
        from shapely.geometry import MultiPoint

        from .footprints import footprint_polygon

        frame = self.buildings.frame
        if frame == LayerFrame.SOURCE:
            crs_str = self.buildings.source_crs or self.default_source_crs
        else:
            crs_str = self.frame.scene_crs if self.frame else None
        if crs_str is None:
            return []

        from .crs import get_transformer

        transformer = get_transformer(crs_str, "EPSG:4326")
        is_local = frame == LayerFrame.LOCAL
        if is_local:
            self._resolve_anchor_xy()
            ax = self.frame.anchor_x or 0.0
            ay = self.frame.anchor_y or 0.0
        else:
            ax = ay = 0.0

        polys = []
        for bm in self.buildings:
            verts = bm.vertices
            if verts.size == 0:
                continue
            poly = footprint_polygon(verts, bm.indices)
            if poly is None:
                poly = MultiPoint(verts[:, :2].tolist()).convex_hull
            if poly.is_empty or poly.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            polys.append(shapely.transform(
                poly,
                lambda c: np.column_stack(
                    transformer.transform(c[:, 0] + ax, c[:, 1] + ay)
                ),
            ))

        logger.info("Extracted %d building footprints for vegetation exclusion", len(polys))
        return polys

    # -- Import -------------------------------------------------------------

    def import_terrain(
        self,
        source: str = "terrarium",
        *,
        margin: float | None = None,
        **kwargs,
    ) -> None:
        """Import terrain from *source*.

        Parameters
        ----------
        source : str
            Terrain source name (``"terrarium"``, ``"srtm"``, ``"gml"``,
            ``"geotiff"``, ``"usd"``).
        margin : float, optional
            When set, terrain download bounds are derived automatically
            from the imported buildings (expanded by *margin* metres).
            Requires ``import_buildings`` to have been called first.
        **kwargs
            Forwarded to the terrain importer's ``run()`` method.
        """
        cls = _terrain_importers.get(source)
        if cls is None:
            raise ValueError(
                f"Unknown terrain source '{source}'. "
                f"Available: {list(_terrain_importers)}"
            )

        if margin is not None and "bounds" not in kwargs:
            from .utils import expand_bounds_m
            kwargs["bounds"] = expand_bounds_m(self.download_extent, margin)
            logger.info(
                "Terrain bounds from download_extent (margin=%.0fm): %s",
                margin, kwargs["bounds"],
            )

        if source == "gml" and "crs" not in kwargs and self.default_source_crs:
            kwargs["crs"] = self.default_source_crs

        importer = cls()
        self.terrain = importer.run(**kwargs)

        if self.terrain is not None and self.terrain.vertical_crs is None \
                and self.default_vertical_crs is not None:
            self.terrain.vertical_crs = self.default_vertical_crs
            logger.info(
                "Terrain: vertical_crs set to %s", self.default_vertical_crs,
            )

        self._capture_georef(importer)
        self._track_temp(importer)
        self._hash_dem_tiles(importer, source)

        logger.info(
            "Imported terrain (%s): %d verts, %d tris",
            source, self.terrain.vertex_count, self.terrain.triangle_count,
        )

    def import_buildings(self, source: str = "osm", **kwargs) -> None:
        """Import buildings from *source* (``osm``, ``gml``, ``usd``, …)."""
        cls = _building_importers.get(source)
        if cls is None:
            raise ValueError(
                f"Unknown building source '{source}'. "
                f"Available: {list(_building_importers)}"
            )

        if source in ("osm", "osm3d") and "osm_file" not in kwargs and self._osm_file:
            kwargs["osm_file"] = self._osm_file
        if source == "gml" and "crs" not in kwargs and self.default_source_crs:
            kwargs["crs"] = self.default_source_crs

        importer = cls()
        self.buildings = importer.run(**kwargs)

        if self.buildings is not None and self.buildings.vertical_crs is None \
                and self.default_vertical_crs is not None:
            self.buildings.vertical_crs = self.default_vertical_crs
            logger.info(
                "Buildings: vertical_crs set to %s", self.default_vertical_crs,
            )

        self._capture_georef(importer)
        self._track_temp(importer)

        logger.info(
            "Imported buildings (%s): %d buildings", source, len(self.buildings),
        )

    def import_vegetation(self, source: str = "geojson", **kwargs) -> None:
        """Import vegetation from *source* (``geojson``, ``csv``, ``procedural``)."""
        cls = _vegetation_importers.get(source)
        if cls is None:
            raise ValueError(
                f"Unknown vegetation source '{source}'. "
                f"Available: {list(_vegetation_importers)}"
            )

        if source == "procedural":
            if "osm_file" not in kwargs and self._osm_file:
                kwargs["osm_file"] = self._osm_file
            if "bounds" not in kwargs:
                kwargs["bounds"] = self.download_extent
            if "extra_building_polys" not in kwargs and self.buildings is not None:
                kwargs["extra_building_polys"] = self._building_footprints_wgs84()
            if "extra_water_polys" not in kwargs:
                kwargs["extra_water_polys"] = self._download_water_polys()
            if (
                "work_crs" not in kwargs
                and self.frame is not None
                and self.frame.scene_crs
            ):
                kwargs["work_crs"] = self.frame.scene_crs
            if "debug" not in kwargs:
                kwargs["debug"] = self.debug
        else:
            clip_bounds = kwargs.pop("bounds", None)

        importer = cls()
        self.vegetation = importer.run(**kwargs)

        if source in ("geojson", "csv"):
            bounds = resolve_vegetation_bounds_wgs84(self, clip_bounds)
            if bounds is not None:
                removed = filter_vegetation_to_bounds(self.vegetation, bounds)
                if removed:
                    logger.info(
                        "Filtered %d vegetation instances outside scene bounds "
                        "(minLon=%.6f, minLat=%.6f, maxLon=%.6f, maxLat=%.6f)",
                        removed, *bounds,
                    )
            else:
                logger.warning(
                    "No scene bounds available — vegetation was not clipped to "
                    "the map extent"
                )

        if self.vegetation.prototype is None:
            default_usda = str(
                pathlib.Path(__file__).parent / "assets" / "street_tree.usda"
            )
            self.vegetation.prototype = Prototype.from_usda(
                "street_tree", default_usda, object_type="vegetation",
            )

        logger.info(
            "Imported vegetation (%s): %d instances", source, self.vegetation.count,
        )

    def _download_water_polys(self) -> list | None:
        """Fetch supplemental water polygons from external sources.

        Combines Marine Regions WFS (ocean/EEZ) and ESA WorldCover
        (satellite-derived 10 m land cover) to supplement the
        ``map.osm``-parsed inland water features.  Returns ``None``
        on failure so the pipeline proceeds with ``map.osm`` only.
        """
        try:
            bounds = self.download_extent
        except ValueError:
            return None

        from pathlib import Path

        combined: list = []

        # --- Marine Regions (ocean / EEZ) ---
        mr_cache = None
        if self.debug and self._osm_file:
            mr_cache = Path(self._osm_file).with_suffix(".marine_water.json")
        try:
            from .downloaders.marine_regions import download_marine_water
            mr = download_marine_water(bounds, cache_path=mr_cache)
            if mr:
                combined.extend(mr)
        except Exception as exc:
            logger.warning("Marine Regions WFS failed (%s)", exc)

        # --- ESA WorldCover (satellite-derived water) ---
        wc_cache = None
        if self.debug and self._osm_file:
            wc_cache = Path(self._osm_file).with_suffix(".worldcover_water.json")
        try:
            from .downloaders.worldcover import download_worldcover_water
            wc = download_worldcover_water(bounds, cache_path=wc_cache)
            if wc:
                combined.extend(wc)
        except Exception as exc:
            logger.warning("ESA WorldCover water failed (%s)", exc)

        return combined if combined else None

    @staticmethod
    def _sphere_to_wgs84_crs(crs: str) -> str | None:
        """If *crs* is a spherical tmerc, return the WGS84 ellipsoid variant."""
        if not crs or "+proj=tmerc" not in crs:
            return None
        is_sphere = (
            ("+a=6378137" in crs and "+b=6378137" in crs)
            or "+R=6378137" in crs
        )
        if not is_sphere:
            return None
        import re
        k_m = re.search(r"\+k_?0?=(\S+)", crs)
        if k_m is None or float(k_m.group(1)) != 1.0:
            return None
        wgs = re.sub(r"\+[abR]=6378137\b", "", crs)
        wgs = re.sub(r"\s+", " ", wgs).strip()
        wgs += " +datum=WGS84"
        return wgs

    def _capture_georef(self, importer) -> None:
        """Copy the suggested scene CRS / anchor from an OSM importer."""
        georef = getattr(importer, "_georef", None)
        if not georef:
            return
        raw_crs = georef.get("crs")
        wgs84_crs = self._sphere_to_wgs84_crs(raw_crs) if raw_crs else None
        scene_crs = wgs84_crs or raw_crs
        if wgs84_crs:
            logger.info(
                "Sphere CRS detected — scene CRS set to WGS84 variant "
                "for reprojection",
            )
        if self.frame is None:
            self.frame = SceneFrame()
        if self.frame.scene_crs is None and scene_crs:
            self.frame.scene_crs = scene_crs
        if not self.frame.anchor_explicit:
            if self.frame.anchor_lat is None and georef.get("center_lat") is not None:
                self.frame.anchor_lat = float(georef["center_lat"])
            if self.frame.anchor_lon is None and georef.get("center_lon") is not None:
                self.frame.anchor_lon = float(georef["center_lon"])

    def _track_temp(self, importer) -> None:
        """Remember temp directories created by importers for cleanup."""
        temp_usd = getattr(importer, "_temp_usd", None)
        if temp_usd:
            d = os.path.dirname(temp_usd)
            if d and d not in self._temp_dirs:
                self._temp_dirs.append(d)
        temp_dir = getattr(importer, "_temp_dir", None)
        if temp_dir and temp_dir not in self._temp_dirs:
            self._temp_dirs.append(temp_dir)

    def _hash_dem_tiles(self, importer, origin: str) -> None:
        """Register downloaded DEM tiles from *importer* in the source registry."""
        tile_dir = getattr(importer, "_temp_dir", None)
        if not tile_dir:
            return
        try:
            self.sources.add_glob(
                "terrain_tile", tile_dir, "tile_*.tif", origin=origin,
            )
        except OSError as exc:
            logger.warning("Could not hash %s tiles in '%s': %s",
                           origin, tile_dir, exc)

    # -- Validate -----------------------------------------------------------

    def validate(self) -> None:
        """Raise if the scene has no buildings, terrain, or vegetation to export."""
        has_buildings = self.buildings is not None and len(self.buildings) > 0
        has_terrain = self.terrain is not None and not self.terrain.is_empty
        has_vegetation = self.vegetation is not None and not self.vegetation.is_empty

        if not (has_buildings or has_terrain or has_vegetation):
            raise ValueError(
                "Nothing to export — no buildings, terrain, or vegetation imported."
            )

        if self.buildings is not None and len(self.buildings) == 0 and has_terrain:
            logger.warning(
                "Building collection is empty — proceeding without buildings."
            )

        logger.info("Validation passed")

    # -- Normalize ----------------------------------------------------------

    def normalize(self, skip_clip: bool = False, terrain_clip_margin: float | None = None,
                  qm_terrain_padding: float = 0.0) -> None:
        """Reproject, center, and optionally clip layers into the scene frame."""
        from .normalizer import normalize_scene
        normalize_scene(self, skip_clip=skip_clip, terrain_clip_margin=terrain_clip_margin,
                        qm_terrain_padding=qm_terrain_padding)

    # -- Harmonize ----------------------------------------------------------

    def harmonize(self, **config) -> None:
        """Run registered harmonizers whose required layers are present."""
        for harmonizer_cls in _harmonizers:
            h = harmonizer_cls()
            required = set(h.requires)
            present = set()
            if self.terrain is not None:
                present.add("terrain")
            if self.buildings is not None:
                present.add("buildings")
            if required <= present:
                logger.info("Running harmonizer: %s", harmonizer_cls.__name__)
                h.run(self, **config)
            else:
                logger.debug(
                    "Skipping %s (needs %s, have %s)",
                    harmonizer_cls.__name__, required, present,
                )

    def place_vegetation_on_terrain(self) -> None:
        """Re-sample vegetation Z values from the current terrain mesh.

        Call after harmonize() when terraform is enabled, so that
        vegetation sits on the post-terraform terrain rather than the
        pre-terraform surface.
        """
        from .normalizer import _place_vegetation_on_terrain
        _place_vegetation_on_terrain(self)

    # -- Export contract ----------------------------------------------------

    def clean_building_shells(self, weld_tol_m: float | None = None) -> dict[str, int]:
        """Bring every exterior shell under the geometric export contract.

        Runs :func:`aodt_py.shell_gate.gate_shell` over buildings that no
        importer has already gated (compose marks its shells), so GML, USD
        and fallback geometry get the same weld / repair / coplanar
        re-triangulation / validation as OSM. Call after ``normalize()`` so
        tolerances are in metres. Returns per-status counts.
        """
        from .shell_gate import SOURCE_WELD_TOL_M, clean_building_collection

        if self.buildings is None or len(self.buildings) == 0:
            return {}
        return clean_building_collection(
            self.buildings,
            weld_tol_m=SOURCE_WELD_TOL_M if weld_tol_m is None else float(weld_tol_m),
        )

    # -- Derived layers -----------------------------------------------------

    def build_interiors(self) -> None:
        """Z-slice building meshes at floor intervals and generate interior volumes.

        Modifies each building's exterior geometry (adds cut edges at floor
        levels) and produces interior meshes stored in self.interiors.
        """
        from .generators.interiors import generate_interiors
        self.interiors = generate_interiors(self)

    def generate_mobility(self, **kwargs) -> None:
        """Generate the mobility-domain mesh from buildings and terrain."""
        from .generators.mobility import generate_mobility
        self.mobility = generate_mobility(self, **kwargs)

    def build_ground_patches(self) -> None:
        """Build the keyed ground patch under every building.

        Each patch is a new mesh: the terrain triangles inside the
        building's footprint, intersected with it in 2-D and lifted 2 mm.
        The terrain mesh and the buildings (bottom caps included) are not
        changed. Run after the mobility domain, which reads the caps, and
        before the export. See ``generators/ground_patches.py``.
        """
        from .generators.ground_patches import generate_ground_patches
        self.ground_patches = generate_ground_patches(self)

    def compute_global_hashes(self) -> None:
        """Compute per-triangle GlobalSurfaceHash for every building.

        Each hash is a location-only uint64 produced by Morton-encoding
        the triangle centroid's lat/lon on an octahedron map
        (``latlon2octahedronindex``).  No normals or surface type are
        encoded.  Requires a resolved SceneFrame (call ``normalize()``
        first). Interior slabs and ground patches get no per-face hash
        here: the exporter writes the reserved class keys
        ``INTERIOR_FLOOR_HASH`` and ``BUILDING_GROUND_HASH`` on them;
        terrain keeps hash ``0``.
        """
        import numpy as np
        from .octahedronindex import latlon2octahedronindex

        if self.buildings is None or len(self.buildings) == 0:
            return
        if self.frame is None:
            raise ValueError(
                "SceneFrame is not set — call normalize() before "
                "compute_global_hashes()"
            )

        count = 0
        for b in self.buildings:
            tri = b.indices.reshape(-1, 3)
            centroids = (
                b.vertices[tri[:, 0]]
                + b.vertices[tri[:, 1]]
                + b.vertices[tri[:, 2]]
            ) / 3.0
            lons, lats = self.frame.to_geo(centroids[:, 0], centroids[:, 1])
            b.global_surface_hash = latlon2octahedronindex(lats, lons)
            count += 1

        logger.info("Computed GlobalSurfaceHash for %d buildings", count)

        self._compute_vegetation_hashes()

    def _compute_vegetation_hashes(self) -> None:
        """Assign GlobalSurfaceHash values to vegetation instances from lat/lon."""
        if self.vegetation is None or self.vegetation.is_empty:
            return
        if self.frame is None:
            return

        from .octahedronindex import latlon2octahedronindex

        lons = self.vegetation.positions_geo[:, 0]
        lats = self.vegetation.positions_geo[:, 1]
        self.vegetation.global_surface_hash = latlon2octahedronindex(lats, lons)
        logger.info("Computed GlobalSurfaceHash for %d vegetation instances",
                     self.vegetation.count)

    # -- Export -------------------------------------------------------------

    def export(self, path: str, units: str = "m", fmt: str = "usd", **kwargs) -> None:
        """Write the scene to *path* using export format *fmt*."""
        self.set_units(units)
        cls = _exporters.get(fmt)
        if cls is None:
            raise ValueError(
                f"Unknown export format '{fmt}'. Available: {list(_exporters)}"
            )
        exporter = cls()
        exporter.export(self, path, units=units, **kwargs)
        self._cleanup_temp()

        logger.info("Exported scene to %s", path)

    def _cleanup_temp(self) -> None:
        """Delete temporary directories created during import."""
        for d in self._temp_dirs:
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
        self._temp_dirs.clear()

    # -- Class-level registration -------------------------------------------

    @classmethod
    def register_source(cls, layer: str, name: str, importer_cls: type) -> None:
        """Register a terrain or building importer under *name*."""
        if layer == "terrain":
            _terrain_importers[name] = importer_cls
        elif layer == "buildings":
            _building_importers[name] = importer_cls
        else:
            raise ValueError(f"Unknown layer type: {layer}")

    @classmethod
    def register_harmonizer(cls, harmonizer_cls: type) -> None:
        """Register a harmonizer class if it is not already registered."""
        if harmonizer_cls not in _harmonizers:
            _harmonizers.append(harmonizer_cls)

    @classmethod
    def register_exporter(cls, name: str, exporter_cls: type) -> None:
        """Register an exporter class under format name *name*."""
        _exporters[name] = exporter_cls

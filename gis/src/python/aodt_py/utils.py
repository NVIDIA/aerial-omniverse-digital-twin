# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
import hashlib
import json
import logging
import pathlib
from typing import List, Tuple, Union

import numpy as np
import pyproj
from pxr import Usd, UsdGeom, UsdShade, Vt, Sdf

from .material_defaults import default_material_map


def ov2geo(
    x: float,
    y: float,
    scene_crs: str,
    anchor_x: float,
    anchor_y: float,
) -> Tuple[float, float]:
    """Convert local scene coordinates to geographic (lat, lon).

    Parameters
    ----------
    x, y : float
        Local (scene-centred) position.
    scene_crs : str
        CRS string of the projected coordinate system (e.g. ``"EPSG:32654"``).
    anchor_x, anchor_y : float
        Projected-CRS coordinates of the scene origin.

    Returns
    -------
    (lat, lon) in WGS-84 degrees.
    """
    proj_x = x + anchor_x
    proj_y = y + anchor_y
    out_crs = pyproj.CRS(scene_crs)
    geo_crs = pyproj.CRS.from_epsg(4326)
    transformer = pyproj.Transformer.from_crs(out_crs, geo_crs, always_xy=True)
    lon, lat = transformer.transform(proj_x, proj_y)
    return lat, lon


def geo2ov(
    lat: float,
    lon: float,
    scene_crs: str,
    anchor_x: float,
    anchor_y: float,
) -> Tuple[float, float]:
    """Convert geographic (lat, lon) to local scene coordinates.

    Parameters
    ----------
    lat, lon : float
        WGS-84 position in degrees.
    scene_crs : str
        CRS string of the projected coordinate system (e.g. ``"EPSG:32654"``).
    anchor_x, anchor_y : float
        Projected-CRS coordinates of the scene origin.

    Returns
    -------
    (x, y) local scene coordinates.
    """
    geo_crs = pyproj.CRS.from_epsg(4326)
    out_crs = pyproj.CRS(scene_crs)
    transformer = pyproj.Transformer.from_crs(geo_crs, out_crs, always_xy=True)
    proj_x, proj_y = transformer.transform(lon, lat)
    return proj_x - anchor_x, proj_y - anchor_y


def convert_wgs_to_utm(lon: float, lat: float):
    """Return the EPSG code string for the UTM zone covering (*lon*, *lat*)."""
    utm_band = str((math.floor((lon + 180) / 6) % 60) + 1)
    if len(utm_band) == 1:
        utm_band = '0' + utm_band
    if lat >= 0:
        return '326' + utm_band
    return '327' + utm_band


def find_citygml_bounds_geographic(
    file_paths: List[Union[pathlib.Path, str]],
    crs: Union[int, str],
    margin_meters: float = None
) -> Tuple[Union[float, None], Union[float, None], Union[float, None], Union[float, None]]:
    """Return a padded WGS-84 (minLon, minLat, maxLon, maxLat) CityGML envelope."""
    from .importers.gml_cache import find_citygml_bounds_geographic as _impl
    return _impl(file_paths, crs, margin_meters)


def add_attribute_if_not_present(prim, name, type, value, doc, display_name=None):
    """Create *name* on *prim* if missing, then set *value* when provided."""
    attr = prim.GetAttribute(name)
    if not attr.IsValid():
        attr = prim.CreateAttribute(name, type)
        if doc is not None:
            attr.SetDocumentation(doc)
        if display_name is not None:
            attr.SetDisplayName(display_name)
    if value is not None:
        attr.Set(value)
    return attr


def _convert_vt_to_np(array: Vt.IntArray) -> np.ndarray:
    """Convert a USD ``Vt.IntArray`` to a NumPy array."""
    return np.array(array)


def _convert_np_to_vt(array: np.ndarray) -> Vt.IntArray:
    """Convert a NumPy integer array to a USD ``Vt.IntArray``."""
    return Vt.IntArray.FromNumpy(array)


def _material_tag_from_surface_tag(surface_tag):
    """Map SurfaceTag IDs to default MaterialTag IDs."""
    material_tag_np = _convert_vt_to_np(surface_tag)
    for row in default_material_map:
        st_id = row[0]
        default_material = row[2]
        material_tag_np[material_tag_np == st_id] = default_material
    return _convert_np_to_vt(material_tag_np)


def add_default_materials_to_stage(stage):
    """Fill MaterialTag from SurfaceTag and bind a fallback UsdPreviewSurface."""
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            SurfaceTag = UsdGeom.PrimvarsAPI(prim).GetPrimvar("SurfaceTag")
            MaterialTag = UsdGeom.PrimvarsAPI(prim).GetPrimvar("MaterialTag")
            if SurfaceTag and MaterialTag:
                try:
                    MaterialTag.Set(_material_tag_from_surface_tag(SurfaceTag.Get()))
                except Exception:
                    pass

    fallback_path = "/Materials/DefaultMaterial"
    parent = Sdf.Path(fallback_path).GetParentPath()
    if parent != Sdf.Path.emptyPath and not stage.GetPrimAtPath(parent).IsValid():
        stage.DefinePrim(parent, "Scope")

    mat_prim = stage.GetPrimAtPath(fallback_path)
    if not mat_prim or not mat_prim.IsValid():
        material = UsdShade.Material.Define(stage, Sdf.Path(fallback_path))
        shader = UsdShade.Shader.Define(stage, Sdf.Path(fallback_path).AppendChild("Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.347, 0.339, 0.339))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        fallback_material = material
    else:
        fallback_material = UsdShade.Material(mat_prim)

    for prim in stage.Traverse():
        try:
            mb = UsdShade.MaterialBindingAPI(prim)
            db = mb.GetDirectBinding()
            if not db:
                continue
            prim_path = prim.GetPath()
            if not prim_path.HasPrefix(Sdf.Path("/World/buildings")):
                continue
            mat_path = db.GetMaterialPath()
            s = mat_path.pathString if isinstance(mat_path, Sdf.Path) else (mat_path or "")
            if not s or s == "<>" or not Sdf.Path.IsValidPathString(s) or not stage.GetPrimAtPath(mat_path).IsValid():
                mb.Bind(fallback_material)
        except Exception:
            pass

    stage.GetRootLayer().Save()


def bb_area(minLon, maxLon, minLat, maxLat):
    """Return the WGS-84 bounding-box area in square kilometres."""
    geod = pyproj.Geod(ellps="WGS84")
    lons = [minLon, minLon, maxLon, maxLon, minLon]
    lats = [minLat, maxLat, maxLat, minLat, minLat]
    area_m2, _ = geod.polygon_area_perimeter(lons, lats)
    return abs(area_m2) / 1_000_000


def get_world_checksum(stage):
    """Return a SHA-256 of mesh geometry under ``/World`` (excluding the root)."""
    geometry_data = {}
    for prim in stage.Traverse():
        if prim.GetPath().HasPrefix("/World") and prim.GetPath() != "/World":
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                prim_path = str(prim.GetPath())
                points = mesh.GetPointsAttr().Get()
                faces = mesh.GetFaceVertexIndicesAttr().Get()
                face_counts = mesh.GetFaceVertexCountsAttr().Get()
                geometry_data[prim_path] = {
                    'points': str(points) if points else None,
                    'faces': str(faces) if faces else None,
                    'face_counts': str(face_counts) if face_counts else None,
                    'vertex_count': len(points) if points else 0,
                    'face_count': len(faces) // 3 if faces else 0
                }
    geo_json = json.dumps(geometry_data, sort_keys=True)
    return hashlib.sha256(geo_json.encode()).hexdigest()


LOCAL_FRAME_LIMIT_M = 1.0e5


def assert_local_frame(
    arr,
    *,
    what: str,
    meters_per_unit: float = 1.0,
    limit_m: float = LOCAL_FRAME_LIMIT_M,
) -> None:
    """Raise ValueError if *arr* (N,3) holds non-finite values or |xyz| >=
    *limit_m* — i.e. positions that are still in an absolute projected frame
    (anchor not subtracted)."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return
    if not np.isfinite(arr).all():
        raise ValueError(
            f"{what}: non-finite coordinates before float32 cast"
        )
    max_abs_m = float(np.abs(arr).max()) * meters_per_unit
    if max_abs_m >= limit_m:
        raise ValueError(
            f"{what}: max |xyz| {max_abs_m:.0f} m >= {limit_m:.0f} m — "
            "positions look like an absolute projected frame "
            "(scene anchor not subtracted)"
        )


def expand_bounds_m(
    bounds: tuple[float, float, float, float],
    padding_m: float,
) -> tuple[float, float, float, float]:
    """Expand WGS-84 (minLon, minLat, maxLon, maxLat) bounds by *padding_m* metres.

    Both padded longitudes are wrapped back into [-180, 180]. When the
    padding crosses the antimeridian the result has minLon > maxLon (the
    box runs east from minLon across 180 to maxLon). Bounds whose padding
    stays inside [-180, 180] are not affected by the wrap.
    """
    min_lon, min_lat, max_lon, max_lat = bounds
    geod = pyproj.Geod(ellps="WGS84")
    lon_c = 0.5 * (min_lon + max_lon)
    lat_c = 0.5 * (min_lat + max_lat)
    _, lat2, _ = geod.fwd(lon_c, lat_c, 0.0, padding_m)
    lon2, _, _ = geod.fwd(lon_c, lat_c, 90.0, padding_m)
    dlat = abs(lat2 - lat_c)
    dlon = abs(((lon2 - lon_c + 180.0) % 360.0) - 180.0)
    west = min_lon - dlon
    east = max_lon + dlon
    if west < -180.0:
        west += 360.0
    if east > 180.0:
        east -= 360.0
    return (west, min_lat - dlat, east, max_lat + dlat)

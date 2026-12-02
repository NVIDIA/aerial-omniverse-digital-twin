# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""World stage read functionality."""

from __future__ import annotations
from typing import Tuple, Optional, List, Dict, Any, Union, Set
import logging
from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray
from pxr import Usd, UsdGeom, Sdf, Vt, Gf
from mobility_model.utils import CoordinateTransformer
from aodt.stage.prim_reader import read_prim_or_error
from aodt.utils import (  # type: ignore[attr-defined]
    Int3Vec,
    Float3Vec,
    numpy_to_float3_vec,
    numpy_to_int3_vec,
)


@dataclass
class CartesianPoint:
    """Represents a point in the Cartesian coordinate system."""

    x: float
    y: float
    z: float


@dataclass
class GeoPoint:
    """Represents a point in the Geographic coordinate system."""

    lat: float
    lon: float


Point = Union[CartesianPoint, GeoPoint]


def read_mobility_triangles_and_vertices(
    stage: Usd.Stage,
) -> Tuple[Int3Vec, Int3Vec, Float3Vec, int]:
    """
    Read mobility mesh data from USD stage.

    Returns (outdoor_triangles, indoor_triangles, vertices, error_code)
            where error_code is 0 on success, < 0 on failure.
    """
    xcache = UsdGeom.XformCache()
    node = stage.GetPrimAtPath(Sdf.Path("/World/mobility_domain"))
    if not node:
        logging.error("Could not find mobility domain node")
        return Int3Vec(), Int3Vec(), Float3Vec(), -1

    xform = xcache.GetLocalToWorldTransform(node).GetTranspose()

    points, err = read_prim_or_error(node, "points", Vt.Vec3fArray)
    if err != 0:
        return Int3Vec(), Int3Vec(), Float3Vec(), err

    indices, err = read_prim_or_error(node, "faceVertexIndices", Vt.IntArray)
    if err != 0:
        return Int3Vec(), Int3Vec(), Float3Vec(), err

    counts, err = read_prim_or_error(node, "faceVertexCounts", Vt.IntArray)
    if err != 0:
        return Int3Vec(), Int3Vec(), Float3Vec(), err

    if not all(count == 3 for count in counts):
        idx = next(i for i, count in enumerate(counts) if count != 3)
        logging.error(
            f"Mobility mesh element {idx} is not a triangle (has vertex count != 3)"
        )
        return Int3Vec(), Int3Vec(), Float3Vec(), -1

    triangles = np.array(indices).reshape(-1, 3)

    mobility_indices = None
    if mobility_attr := node.GetAttribute("primvars:MobilityType"):
        mobility_indices = mobility_attr.Get()

    if mobility_indices is not None:
        mobility_indices = np.array(mobility_indices)
        num_indoor_triangles = np.sum(mobility_indices)
        num_outdoor_triangles = len(mobility_indices) - num_indoor_triangles

        # use boolean indexing for separation in numpy
        indoor_mask = mobility_indices == 1
        triangles_indoor = triangles[indoor_mask]
        triangles_outdoor = triangles[~indoor_mask]
    else:
        # if no mobility indices, treat all as outdoor
        logging.debug("primvars:MobilityType not found: assuming all outdoor triangles")
        triangles_indoor = np.zeros((0, 3), dtype=np.int32)
        triangles_outdoor = triangles
        num_indoor_triangles = 0
        num_outdoor_triangles = len(triangles)
        mobility_indices = np.zeros(len(triangles), dtype=np.int32)

    logging.debug(
        f"Num indoor triangles: {num_indoor_triangles}, "
        f"Num outdoor triangles: {num_outdoor_triangles}, "
        f"Num mobility types: {len(mobility_indices)}"
    )

    points_array = np.array(points, dtype=np.float32)
    homogeneous_points = np.column_stack(
        [points_array, np.ones(len(points_array), dtype=np.float32)]
    )
    transformed_points = (xform @ homogeneous_points.T).T[:, :3].astype(np.float32)

    return (
        numpy_to_int3_vec(triangles_outdoor),
        numpy_to_int3_vec(triangles_indoor),
        numpy_to_float3_vec(transformed_points),
        0,
    )


def get_coordinate_transformer(
    stage: Usd.Stage,
) -> Tuple[Optional[CoordinateTransformer], int]:
    """Get the coordinate transformer from the ground plane prim.

    Args:
        stage: Usd.Stage

    Returns:
        CoordinateTransformer on success, None on failure, int: 0 on success, -1 on failure
    """
    # Get the coordinate transformer from the ground plane prim, preparing for
    ground_plane_prim = stage.GetPrimAtPath("/World/ground_plane")
    if not ground_plane_prim.IsValid():
        logging.error(
            "'/World/ground_plane' not found in stage, please check the USD map"
        )
        return None, -1

    asim_crs = ground_plane_prim.GetAttribute("asim:crs")
    asim_center_lat = ground_plane_prim.GetAttribute("asim:center_lat")
    asim_center_lon = ground_plane_prim.GetAttribute("asim:center_lon")

    if asim_crs.IsValid() and asim_center_lat.IsValid() and asim_center_lon.IsValid():
        logging.debug(
            "Prim '/World/ground_plane' with 'asim:crs', 'asim:center_lat', and 'asim:center_lon',"
            "the USD map is georeferenced."
        )
        crs, ret = read_prim_or_error(
            prim=ground_plane_prim, attribute_name="asim:crs", dtype=str
        )
        if ret != 0:
            logging.error("Failed to read 'asim:crs' from '/World/ground_plane'")
            return None, -1
        center_lat, ret = read_prim_or_error(
            prim=ground_plane_prim, attribute_name="asim:center_lat", dtype=float
        )
        if ret != 0:
            logging.error("Failed to read 'asim:center_lat' from '/World/ground_plane'")
            return None, -1
        center_lon, ret = read_prim_or_error(
            prim=ground_plane_prim, attribute_name="asim:center_lon", dtype=float
        )
        if ret != 0:
            logging.error("Failed to read 'asim:center_lon' from '/World/ground_plane'")
            return None, -1

        coordinate_transformer = CoordinateTransformer(
            crs=crs,
            center_lat=center_lat,
            center_lon=center_lon,
            meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
        )
        return coordinate_transformer, 0

    logging.debug(
        "Prim '/World/ground_plane' does not have 'asim:crs', 'asim:center_lat', "
        "or 'asim:center_lon', the USD map is not georeferenced."
    )
    return None, 0


def normalize_point_to_cartesian(
    stage: Usd.Stage,
    point: Point,
    coordinate_transformer: Optional[CoordinateTransformer],
    require_z: bool,
) -> Tuple[CartesianPoint, int]:
    """Normalize the point to Cartesian coordinates with unit into USD units."""
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    if isinstance(point, GeoPoint):
        if coordinate_transformer is None:
            logging.error(
                "The map is not georeferenced, but the point is in geographic coordinates"
            )
            return CartesianPoint(x=0.0, y=0.0, z=0.0), -1
        x, y = coordinate_transformer.geo2ov(
            point.lat, point.lon
        )  # already in USD units
        if require_z:
            res_z = get_z_from_x_y(stage=stage, x=x, y=y)
            if res_z.error_code < 0:
                logging.error(f"Failed to get z from x ({x}) and y ({y})")
                return CartesianPoint(x=0.0, y=0.0, z=0.0), -1
            z = res_z.z
        else:
            z = 0.0
        point2ret = CartesianPoint(x=x, y=y, z=z)
    else:
        point2ret = CartesianPoint(
            x=point.x / meters_per_unit,
            y=point.y / meters_per_unit,
            z=point.z / meters_per_unit,
        )

    return point2ret, 0


def get_bldg_parent_prim_paths(bldg_root_prim: Usd.Prim) -> list[str]:
    """Get all building parent prim paths from stage."""
    if not bldg_root_prim.IsValid():
        logging.error("An invalid building root prim is provided to retrieve buildings")
        return []
    stage = bldg_root_prim.GetStage()
    bldg_root_prim_path = bldg_root_prim.GetPath().pathString
    suffixes = ["exterior", "interior"]
    res: list[str] = []
    for suffix in suffixes:
        bldg_path = f"{bldg_root_prim_path}/{suffix}"
        if stage.GetPrimAtPath(bldg_path).IsValid():
            res.append(bldg_path)
    if not res:
        res.append(bldg_root_prim_path)
    return res


def get_all_building_prims(bldg_root_prim: Usd.Prim) -> list[Usd.Prim]:
    """Return a list of valid building paths from stage."""
    buildings = []
    if not bldg_root_prim.IsValid():
        logging.error("An invalid building root prim is provided to retrieve buildings")
        return []
    stage = bldg_root_prim.GetStage()
    parent_prim_paths = get_bldg_parent_prim_paths(bldg_root_prim)
    for parent_path in parent_prim_paths:
        if stage.GetPrimAtPath(parent_path).IsValid():
            buildings.extend(stage.GetPrimAtPath(parent_path).GetChildren())
    return buildings


def _ray_triangle_intersection(
    ray_origin: Gf.Vec3f,
    ray_direction: Gf.Vec3f,
    v0: Gf.Vec3f,
    v1: Gf.Vec3f,
    v2: Gf.Vec3f,
) -> Tuple[bool, float, Optional[Gf.Vec3f]]:
    """
    Möller-Trumbore ray-triangle intersection algorithm.

    Args:
        ray_origin (Gf.Vec3f): Origin of the ray.
        ray_direction (Gf.Vec3f): Direction of the ray.
        v0 (Gf.Vec3f): First vertex of the triangle.
        v1 (Gf.Vec3f): Second vertex of the triangle.
        v2 (Gf.Vec3f): Third vertex of the triangle.
    Returns:
        Tuple[bool, float, Optional[Gf.Vec3f]]: (intersects, distance, intersection_point) tuple.
    """
    epsilon = 1e-6
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = Gf.Cross(ray_direction, edge2)
    a = Gf.Dot(edge1, h)

    if -epsilon < a < epsilon:
        return False, 0.0, None  # Ray is parallel to triangle

    f = 1.0 / a
    s = ray_origin - v0
    u = f * Gf.Dot(s, h)

    if u < 0.0 or u > 1.0:
        return False, 0.0, None

    q = Gf.Cross(s, edge1)
    v = f * Gf.Dot(ray_direction, q)

    if v < 0.0 or u + v > 1.0:
        return False, 0.0, None

    # at this stage we can compute t to find out where the intersection point is on the line
    t = f * Gf.Dot(edge2, q)

    if t > epsilon:  # ray intersection
        intersection_point = ray_origin + ray_direction * t
        return True, t, intersection_point
    # this is a line intersection but not a ray intersection
    return False, 0.0, None


def _cross_f32(a: NDArray[np.float32], b: NDArray[np.float32]) -> NDArray[np.float32]:
    """``Gf.Cross`` on float32 vectors, component by component in the same order."""
    return np.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        axis=-1,
    )


def _dot_f32(a: NDArray[np.float32], b: NDArray[np.float32]) -> NDArray[np.float32]:
    """``Gf.Dot`` on float32 vectors: the three products summed left to right."""
    dot: NDArray[np.float32] = (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[
        ..., 2
    ] * b[..., 2]
    return dot


def _ray_triangles_min_distance(
    ray_origin: NDArray[np.float32],
    ray_direction: NDArray[np.float32],
    v0: NDArray[np.float32],
    v1: NDArray[np.float32],
    v2: NDArray[np.float32],
) -> Optional[float]:
    """Return the nearest ``_ray_triangle_intersection`` distance over many triangles.

    The same formula with the same epsilon, float32 vector arithmetic and
    float64 scalar arithmetic as the scalar function, evaluated for all the
    triangles at once.  Returns the smallest distance of the triangles the
    ray hits, or None when it hits none.
    """
    epsilon = 1e-6
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = _cross_f32(ray_direction, edge2)
    a = _dot_f32(edge1, h).astype(np.float64)
    s = ray_origin - v0
    q = _cross_f32(s, edge1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        f = 1.0 / a
        u = f * _dot_f32(s, h).astype(np.float64)
        v = f * _dot_f32(ray_direction, q).astype(np.float64)
        t = f * _dot_f32(edge2, q).astype(np.float64)
        hit = ~((-epsilon < a) & (a < epsilon))  # not parallel to the triangle
        hit &= ~((u < 0.0) | (u > 1.0))
        hit &= ~((v < 0.0) | (u + v > 1.0))
        hit &= t > epsilon  # a ray intersection, not only a line intersection
    if not hit.any():
        return None
    return float(t[hit].min())


def _hit_z(ray_origin: NDArray[np.float32], distance: float) -> float:
    """Return the float32 z of ``ray_origin + ray_direction * distance`` for the downward ray."""
    return float(ray_origin[2] + np.float32(-distance))


def _world_points_f32(
    local_to_world: Gf.Matrix4d, points: NDArray[np.float32]
) -> NDArray[np.float32]:
    """``Gf.Vec3f(local_to_world.Transform(p))`` for every point.

    Row vector times matrix in float64, summed left to right, projected by
    the fourth component and rounded to float32, as ``GfMatrix4d::Transform``
    does it.
    """
    m = np.array(local_to_world, dtype=np.float64)
    p = points.astype(np.float64)
    cols = [
        ((p[:, 0] * m[0, j] + p[:, 1] * m[1, j]) + p[:, 2] * m[2, j]) + m[3, j]
        for j in range(4)
    ]
    with np.errstate(divide="ignore"):
        inv = np.where(cols[3] != 0.0, 1.0 / cols[3], 1.0)
    return np.stack((inv * cols[0], inv * cols[1], inv * cols[2]), axis=1).astype(
        np.float32
    )


def _fan_triangle_indices(
    face_vertex_indices: NDArray[np.int64], face_vertex_counts: NDArray[np.int64]
) -> Tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Return the vertex indices of every face's fan triangles (faces under 3 vertices skipped)."""
    counts = face_vertex_counts
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    n_tri = np.where(counts >= 3, counts - 2, 0)
    face_of_tri = np.repeat(np.arange(len(counts)), n_tri)
    first_tri = np.concatenate(([0], np.cumsum(n_tri)[:-1]))
    k = np.arange(int(n_tri.sum())) - first_tri[face_of_tri]
    base = starts[face_of_tri]
    return (
        face_vertex_indices[base],
        face_vertex_indices[base + 1 + k],
        face_vertex_indices[base + 2 + k],
    )


Footprint = Tuple[float, float, float, float]
Triangles = Tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]


def _prim_footprint(
    bbox_cache: UsdGeom.BBoxCache, prim: Usd.Prim
) -> Optional[Footprint]:
    """Return (min x, min y, max x, max y) of the prim's aligned world bound, None if empty."""
    bbox = bbox_cache.ComputeWorldBound(prim)
    if bbox.GetRange().IsEmpty():
        return None
    # NOTE: For some prims (notably meshes under transformed parents), `bbox.GetRange()`
    # can be in the bbox's local space with the transform stored separately in
    # `bbox.GetMatrix()`. Use an aligned world-space AABB for the XY footprint check.
    aligned_range = bbox.ComputeAlignedRange()
    if aligned_range.IsEmpty():
        return None
    min_corner = aligned_range.GetMin()
    max_corner = aligned_range.GetMax()
    return (min_corner[0], min_corner[1], max_corner[0], max_corner[1])


def _prim_triangles(
    xform_cache: UsdGeom.XformCache, prim: Usd.Prim
) -> Optional[Triangles]:
    """Return the world-space vertices of the prim's fan triangles, None without a mesh to hit."""
    if not prim.IsA(UsdGeom.Mesh) or "/interior/" in prim.GetPath().pathString:
        return None
    mesh = UsdGeom.Mesh(prim)
    points_attr = mesh.GetPointsAttr()
    indices_attr = mesh.GetFaceVertexIndicesAttr()
    counts_attr = mesh.GetFaceVertexCountsAttr()
    if not (
        points_attr.HasValue() and indices_attr.HasValue() and counts_attr.HasValue()
    ):
        return None
    points = points_attr.Get()
    face_vertex_indices = indices_attr.Get()
    face_vertex_counts = counts_attr.Get()
    if not points or not face_vertex_indices or not face_vertex_counts:
        return None
    world_points = _world_points_f32(
        xform_cache.GetLocalToWorldTransform(prim), np.asarray(points, dtype=np.float32)
    )
    i0, i1, i2 = _fan_triangle_indices(
        np.asarray(face_vertex_indices, dtype=np.int64),
        np.asarray(face_vertex_counts, dtype=np.int64),
    )
    return world_points[i0], world_points[i1], world_points[i2]


def _is_rf_mesh(prim: Usd.Prim) -> bool:
    """Return whether the mesh reader hands this prim to the solver.

    Two attributes decide it, and the mesh reader reads both: ``AerialRFMesh``
    has to be there and true, and ``aerialVisibility``, when it is authored,
    must not be false.  A prim that fails either test has no geometry in the
    traced scene, so nothing can stand on its roof.
    """
    if (
        prim.HasAttribute("aerialVisibility")
        and prim.GetAttribute("aerialVisibility").Get() is False
    ):
        return False
    return prim.HasAttribute("AerialRFMesh") and bool(
        prim.GetAttribute("AerialRFMesh").Get()
    )


class DownwardProjectionCache:
    """What ``get_z_from_x_y`` reads from the stage, kept for a batch of points.

    Per building or terrain prim: the aligned world bound, and, once a point
    falls inside its footprint, the world-space triangles.  Per building root:
    the building prims the solver reads as meshes.  Reading a prim once instead
    of once per point is the whole gain; the projection itself is unchanged.
    Use one cache for a batch of points against a stage that does not change
    in between; ``get_z_from_x_y`` makes a throwaway one when none is given.
    """

    def __init__(self) -> None:
        """Create an empty cache with its own USD transform and bound caches."""
        self._xform_cache = UsdGeom.XformCache()
        self._bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), includedPurposes=[UsdGeom.Tokens.default_]
        )
        self._footprints: Dict[str, Optional[Footprint]] = {}
        self._triangles: Dict[str, Optional[Triangles]] = {}
        self._rf_buildings: Dict[str, List[Usd.Prim]] = {}

    def footprint(self, prim: Usd.Prim) -> Optional[Footprint]:
        """Return the aligned world xy bound of the prim (see ``_prim_footprint``)."""
        key = prim.GetPath().pathString
        if key not in self._footprints:
            self._footprints[key] = _prim_footprint(self._bbox_cache, prim)
        return self._footprints[key]

    def triangles(self, prim: Usd.Prim) -> Optional[Triangles]:
        """Return the world-space fan triangles of the prim (see ``_prim_triangles``)."""
        key = prim.GetPath().pathString
        if key not in self._triangles:
            self._triangles[key] = _prim_triangles(self._xform_cache, prim)
        return self._triangles[key]

    def rf_buildings(self, bldg_root_prim: Usd.Prim) -> List[Usd.Prim]:
        """Return the building prims under the root the solver reads as meshes.

        A node placed in two dimensions takes its height from what is under
        it, and the height it needs is the one of the scene the solver
        traces, so this applies the mesh reader's rule (see ``_is_rf_mesh``)
        rather than only asking whether the RF attribute is there.
        """
        key = bldg_root_prim.GetPath().pathString
        if key not in self._rf_buildings:
            self._rf_buildings[key] = [
                prim
                for prim in get_all_building_prims(bldg_root_prim)
                if _is_rf_mesh(prim)
            ]
        return self._rf_buildings[key]


def _downward_projection(
    cache: DownwardProjectionCache,
    prim: Usd.Prim,
    ray_origin: NDArray[np.float32],
    ray_direction: NDArray[np.float32],
) -> Optional[float]:
    """Return the distance to the nearest triangle of the prim the ray hits, None if none.

    A prim whose aligned world bound does not contain the ray's (x, y) is not
    read at all; a prim that is not a mesh, is an interior mesh or has no
    points, indices or counts is never hit.
    """
    footprint = cache.footprint(prim)
    if footprint is None:
        return None
    min_x, min_y, max_x, max_y = footprint
    # The bound is float64 and the ray origin float32.  Take the origin's x and
    # y as Python floats so the test is decided in float64: comparing a float64
    # bound against an np.float32 would be decided in float32 instead, and a
    # point on the float32-rounded edge of a bound would change side.
    x, y = float(ray_origin[0]), float(ray_origin[1])
    if not (min_x <= x <= max_x and min_y <= y <= max_y):
        return None
    triangles = cache.triangles(prim)
    if triangles is None:
        return None
    return _ray_triangles_min_distance(ray_origin, ray_direction, *triangles)


@dataclass
class GetZFromXYResult:
    """Result of the roof z-value calculation."""

    z: float
    found_building: bool
    error_code: int


def get_z_from_x_y(  # noqa: C901  # pylint: disable=too-many-return-statements
    stage: Usd.Stage,
    x: float,
    y: float,
    tiles: Optional[Set[str]] = None,
    include_buildings: bool = True,
    cache: Optional[DownwardProjectionCache] = None,
) -> GetZFromXYResult:
    """Calculate the z-value for a given x, y coordinate by ray-casting downward.

    Supports two USD map formats:
    - AODT 1.4 and earlier: '/World/buildings' and '/World/ground_plane' at top level
    - AODT 1.5 and later: Multiple tiles under '/World/tile_xxxxx', each with
      'buildings' and 'ground_plane' children

    Args:
        stage: The USD stage to query.
        x: The x-coordinate in USD units.
        y: The y-coordinate in USD units.
        tiles: The tiles to consider. Default to be empty for 1.4 (no tiles).
        include_buildings: If True (default), return roof z when a building is
            hit at (x, y); fall back to terrain otherwise. If False, return
            terrain-only z and never report a building hit.
        cache: Prim data already read for earlier points of the same batch;
            None reads the prims this point needs and discards them.
    Returns:
        GetZFromXYResult containing:
        - z: The z-value (roof height if building found, terrain otherwise)
        - found_building: True if a building was hit
        - error_code: 0 on success, -1 on failure
    """
    if not stage:
        logging.error("Invalid stage provided to get_z_from_x_y")
        return GetZFromXYResult(z=0.0, found_building=False, error_code=-1)
    cache = cache if cache is not None else DownwardProjectionCache()

    if (
        stage.GetPrimAtPath("/World/buildings").IsValid()
        and stage.GetPrimAtPath("/World/ground_plane").IsValid()
    ):
        # AODT 1.4 and earlier USD map
        res = get_z_from_x_y_per_tile(
            stage.GetPrimAtPath("/World/buildings"),
            stage.GetPrimAtPath("/World/ground_plane"),
            x,
            y,
            include_buildings=include_buildings,
            cache=cache,
        )
        if res.error_code != 0:
            logging.error("Failed to calculate z-value for a given x, y coordinate")
            return GetZFromXYResult(z=0.0, found_building=False, error_code=-1)
        return res

    # AODT 1.5 and later USD map, i.e., composed of multiple tiles
    world_prim = stage.GetPrimAtPath("/World")
    if not world_prim.IsValid():
        logging.error("USD expected '/World' prim not found.")
        return GetZFromXYResult(z=0.0, found_building=False, error_code=-1)

    largest_z = -float("inf")
    found_building = False
    any_tile_matched = False

    try:
        for tile_prim in world_prim.GetChildren():
            if not tile_prim.IsValid():
                logging.error("USD map contains an invalid prim under '/World'")
                return GetZFromXYResult(z=0.0, found_building=False, error_code=-1)

            tile_name = tile_prim.GetPath().pathString.split("/")[-1]
            if tiles and tile_name not in tiles:
                continue

            tile_path = tile_prim.GetPath().pathString
            bldg_root_prim = stage.GetPrimAtPath(f"{tile_path}/buildings")
            ground_plane_prim = stage.GetPrimAtPath(f"{tile_path}/ground_plane")

            # Skip non-tile children (no buildings or ground_plane)
            if not bldg_root_prim.IsValid() or not ground_plane_prim.IsValid():
                continue

            res = get_z_from_x_y_per_tile(
                bldg_root_prim,
                ground_plane_prim,
                x,
                y,
                include_buildings=include_buildings,
                cache=cache,
            )
            if res.error_code != 0:  # Point not within this tile's bounds
                continue

            any_tile_matched = True
            largest_z = max(largest_z, res.z)
            found_building = found_building or res.found_building

    except Exception:  # pylint: disable=broad-exception-caught
        logging.error("Failed to calculate z-value for a given x, y coordinate")
        return GetZFromXYResult(z=0.0, found_building=False, error_code=-1)

    if not any_tile_matched:
        logging.error(f"Point ({x}, {y}) is not within any tile's ground plane bounds")
        return GetZFromXYResult(z=0.0, found_building=False, error_code=-1)

    return GetZFromXYResult(z=largest_z, found_building=found_building, error_code=0)


def get_z_from_x_y_per_tile(
    bldg_root_prim: Usd.Prim,
    ground_plane_prim: Usd.Prim,
    x: float,
    y: float,
    include_buildings: bool = True,
    cache: Optional[DownwardProjectionCache] = None,
) -> GetZFromXYResult:
    """Calculate the z-value for a given x, y coordinate.

    A ray is cast straight down from 1000 m above (x, y), in float32 like the
    stage's points.  The terrain must be hit, else the point is outside the
    tile; the nearest hit over the ``AerialRFMesh`` buildings, if any, is the
    roof.  The z is the float32 z of the hit point.

    Args:
        bldg_root_prim (Usd.Prim): The building root prim to get the z-value from.
        ground_plane_prim (Usd.Prim): The ground plane prim to get the z-value from.
        x (float): The x-coordinate.
        y (float): The y-coordinate.
        include_buildings (bool): If True (default), return roof z when a building
            is hit at (x, y); fall back to terrain otherwise. If False, return
            terrain-only z and never report a building hit.
        cache: Prim data already read for earlier points (see ``get_z_from_x_y``).

    Returns:
        GetZFromXYResult: Result of the z-value calculation.
    """
    if not bldg_root_prim.IsValid() or not ground_plane_prim.IsValid():
        logging.error(
            "Invalid bldg root or ground plane prim provided to get_z_from_x_y"
        )
        return GetZFromXYResult(z=0.0, found_building=False, error_code=-1)
    cache = cache if cache is not None else DownwardProjectionCache()

    stage = bldg_root_prim.GetStage()
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)

    # Start ray from high above (1000m), pointing straight down
    ray_origin = np.array([x, y, 1000 / meters_per_unit], dtype=np.float32)
    ray_direction = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    # First project to terrain to test if the point is out of bounds
    terrain_distance = _downward_projection(
        cache, ground_plane_prim, ray_origin, ray_direction
    )
    if terrain_distance is None:
        return GetZFromXYResult(z=0.0, found_building=False, error_code=-1)

    if not include_buildings:
        return GetZFromXYResult(
            z=_hit_z(ray_origin, terrain_distance), found_building=False, error_code=0
        )

    closest_distance: Optional[float] = None
    for prim in cache.rf_buildings(bldg_root_prim):
        distance = _downward_projection(cache, prim, ray_origin, ray_direction)
        if distance is not None and (
            closest_distance is None or distance < closest_distance
        ):
            closest_distance = distance

    if closest_distance is not None:
        return GetZFromXYResult(
            z=_hit_z(ray_origin, closest_distance), found_building=True, error_code=0
        )

    # If no building found, return the z-value of the terrain
    return GetZFromXYResult(
        z=_hit_z(ray_origin, terrain_distance), found_building=False, error_code=0
    )


@dataclass
class ConfigSpawnZone:
    """Configuration for the spawn zone."""

    asset: str = ""
    position: Point = field(default_factory=lambda: CartesianPoint(x=0.0, y=0.0, z=0.0))
    active: bool = False


def construct_config_spawn_zone(  # type: ignore[explicit-any]
    asset: str,
    add_dict_data: List[Dict[str, Any]],
) -> Tuple[ConfigSpawnZone, int]:
    """Construct the configuration for the spawn zone."""
    if not add_dict_data:
        logging.warning(
            "'add' is empty for '/World/spawn_zone', skipped adding spawn zone"
        )
        return ConfigSpawnZone(), 0

    if not isinstance(add_dict_data, list):
        logging.error(
            "'add' must be a non-empty list if provided for '/World/spawn_zone'"
        )
        return ConfigSpawnZone(), -1

    position = add_dict_data[0].get("position", {})
    if not isinstance(position, dict):
        logging.error(f"position for spawn zone must be a dict, got {type(position)}")
        return ConfigSpawnZone(), -1

    if not isinstance(asset, str):
        logging.error(f"asset for spawn zone must be a str, got {type(asset)}")
        return ConfigSpawnZone(), -1

    if "lat" in position and "lon" in position:
        position = GeoPoint(lat=position["lat"], lon=position["lon"])
    elif "x" in position and "y" in position and "z" in position:
        position = CartesianPoint(x=position["x"], y=position["y"], z=position["z"])
    else:
        logging.error(
            f"position for spawn zone must be a dict with keys ('lat' and 'lon') "
            f"or ('x' and 'y' and 'z'), got {position.keys()}"
        )
        return ConfigSpawnZone(), -1

    return (
        ConfigSpawnZone(
            asset=asset,
            position=position,
            active=True,
        ),
        0,
    )


def _get_points_from_prim_on_xy_plane(prim: Usd.Prim) -> list[Gf.Vec3f]:
    """Get the 4 corner points of a xform prim on the XY plane in the world space."""
    stage_units = UsdGeom.GetStageMetersPerUnit(prim.GetStage())

    half_size_x = 50 / stage_units
    half_size_y = 50 / stage_units
    return [
        Gf.Vec3f(-half_size_x, -half_size_y, 0),
        Gf.Vec3f(+half_size_x, -half_size_y, 0),
        Gf.Vec3f(+half_size_x, +half_size_y, 0),
        Gf.Vec3f(-half_size_x, +half_size_y, 0),
    ]


def _create_spawn_zone_prim(
    stage: Usd.Stage,
    position: tuple[float, float, float],
    scale: tuple[float, float, float] | None = None,
) -> Usd.Prim | None:
    """Create a spawn zone plane prim at the given translate position."""
    spawn_zone_path = "/World/spawn_zone"
    spawn_zone_mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(spawn_zone_path))
    spawn_zone_prim = spawn_zone_mesh.GetPrim()

    if not spawn_zone_prim:
        logging.error(f"Could not define spawn zone prim at path {spawn_zone_path}")
        return None

    spawn_zone_prim.GetAttribute("purpose").Set(UsdGeom.Tokens.guide)
    channel_model_3gpp_enabled = (
        stage.GetPrimAtPath("/Scenario")
        .GetAttribute("sim:channel_model_3gpp:enabled")
        .Get()
    )
    # Make the plane slightly above the hexagons' z-value
    # (specified in scenario_property_widget.py) so it can be seen
    z_value = 0.03 if channel_model_3gpp_enabled else position[2]
    translate = Gf.Vec3d(position[0], position[1], z_value)
    xformable = UsdGeom.Xformable(spawn_zone_prim)

    # Create the transform operations. Set order explicitly later.
    translate_op = xformable.AddTranslateOp()
    rotate_op = xformable.AddRotateXYZOp()
    scale_op = xformable.AddScaleOp()

    # Explicitly set the transform operation order to ensure consistent behavior.
    # The correct order is [translate, rotate, scale], which results in an
    # effective application of Scale -> Rotate -> Translate on the geometry.
    xformable.SetXformOpOrder([translate_op, rotate_op, scale_op])

    # Set the values for the operations
    translate_op.Set(translate)
    rotate_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))
    scale_op.Set(scale if scale else Gf.Vec3d(1.0, 1.0, 1.0))

    points = _get_points_from_prim_on_xy_plane(spawn_zone_prim)
    spawn_zone_mesh.GetPointsAttr().Set(points)
    spawn_zone_mesh.GetFaceVertexCountsAttr().Set([len(points)])
    spawn_zone_mesh.GetFaceVertexIndicesAttr().Set(list(range(len(points))))

    spawn_zone_mesh = UsdGeom.Mesh.Get(stage, spawn_zone_path)
    spawn_zone_mesh.CreateDisplayColorAttr().Set(
        Vt.Vec3fArray([Gf.Vec3f(0.0, 1.0, 0.0)])
    )
    if channel_model_3gpp_enabled:
        spawn_zone_mesh.GetDisplayOpacityAttr().Set([0.4])

    return spawn_zone_prim


def create_spawn_zone_prim_to_stage(
    stage: Usd.Stage,
    config: ConfigSpawnZone,
    coordinate_transformer: Optional[CoordinateTransformer],
) -> int:
    """Add the spawn zone prim to the stage."""
    spawn_zone_path = "/World/spawn_zone"
    stage.RemovePrim(spawn_zone_path)

    position_in_cartesian, ret = normalize_point_to_cartesian(
        stage, config.position, coordinate_transformer, require_z=False
    )
    if ret != 0:
        logging.error(
            "Failed to normalize spawn zone position to Cartesian coordinates."
        )
        return -1

    position = (
        position_in_cartesian.x,
        position_in_cartesian.y,
        position_in_cartesian.z,
    )
    spawn_zone_prim = _create_spawn_zone_prim(stage, position)
    if spawn_zone_prim is None:
        logging.error("Spawn zone adding from DB failed, aborting draw.")
        return -1

    return 0

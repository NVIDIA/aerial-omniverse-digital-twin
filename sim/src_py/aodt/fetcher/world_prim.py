# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Handler for AODT GIS from parsing SimConfigContainer."""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, cast
from pxr import Usd, UsdGeom
from mobility_model.utils import CoordinateTransformer
from aodt.stage.world_reader import get_z_from_x_y, DownwardProjectionCache
from aodt.stage.gis_reader import resolve_asset_path
from aodt.fetcher.utils import Float3
from aodt.utils.return_wrapper import Result, Success, Failure
from aodt.fetcher.sim_config_parser import (
    SimConfigGis,
    SimConfigNode,
    PosCoordinate,
    SimConfigSim,
    UpdateAttrGroup,
)
from aodt.fetcher.vegetation_prim import deploy_vegetation


@dataclass
class BoundingBoxWindow:
    """Bounding box window for a compute node.

    Args:
        tiles: Set of tile names included in the window
    """

    tiles: Set[str]


@dataclass(frozen=True)
class MapFootprint:
    """Horizontal box of the window tiles' ground planes, in stage units.

    A cartesian configuration point (metres, divided by the stage's
    ``meters_per_unit``) must lie inside it; see ``proj_point_to_cartesian``.
    """

    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def contains(self, x: float, y: float) -> bool:
        """Whether the stage point (x, y) lies inside the box, edges included."""
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y

    def describe_m(self, meters_per_unit: float) -> str:
        """Describe the box in metres, as the start-up messages print it."""
        mpu = meters_per_unit
        return (
            f"x [{self.min_x * mpu:.2f}, {self.max_x * mpu:.2f}] m, "
            f"y [{self.min_y * mpu:.2f}, {self.max_y * mpu:.2f}] m "
            f"({(self.max_x - self.min_x) * mpu:.2f} m x "
            f"{(self.max_y - self.min_y) * mpu:.2f} m)"
        )


@dataclass(frozen=True)
class GroundBounds:
    """Axis-aligned world bounds of the window tiles' ground planes, stage units."""

    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float

    @property
    def footprint(self) -> MapFootprint:
        """The horizontal part of the bounds."""
        return MapFootprint(self.min_x, self.min_y, self.max_x, self.max_y)


@dataclass
class WorldPrim:
    """World prim for the scene."""

    coordinate_transformer: CoordinateTransformer
    stage: Usd.Stage
    meters_per_unit: float
    bbox_window: BoundingBoxWindow
    spawn_zone: List[Float3] = field(default_factory=list)
    # Bounds of the window tiles' ground planes; None when no tile has one
    # (the cartesian points are then not checked against the map).
    ground_bounds: Optional[GroundBounds] = None

    @property
    def footprint(self) -> Optional[MapFootprint]:
        """The map footprint the cartesian configuration points must lie in."""
        return self.ground_bounds.footprint if self.ground_bounds else None


RFAttrValue = bool | float


def get_validated_point_dim(point: Dict[str, float]) -> Result[int]:
    """Get the dimension of a point."""
    dim = len(point)
    if dim not in (2, 3):
        logging.error(f"Point dimension must be 2 or 3, got {dim}")
        return Failure(-1)
    is_geo = any((k in point) for k in ("lat", "lon", "alt"))
    is_cartesian = any((k in point) for k in ("x", "y", "z"))
    if is_geo and is_cartesian:
        logging.error(
            f"Point {point} cannot have both `lat`/`lon`/`alt` and `x`/`y`/`z` keys"
        )
        return Failure(-1)
    if dim == 2:
        if is_geo and not all((k in point) for k in ("lat", "lon")):
            logging.error(f"2D geo point {point} must have `lat` and `lon` keys")
            return Failure(-1)
        if is_cartesian and not all((k in point) for k in ("x", "y")):
            logging.error(f"2D cartesian point {point} must have `x` and `y` keys")
            return Failure(-1)

    return Success(dim)


def config_xy_to_stage(
    point: Dict[str, float],
    coordinate_transformer: CoordinateTransformer,
    meters_per_unit: float,
) -> Tuple[float, float]:
    """Stage x, y of a configuration point.

    ``x``/``y`` are metres, like every length of the configuration, and are
    divided by the stage's ``meters_per_unit``; ``lat``/``lon`` go through the
    map's projection. This is the one conversion of a configuration point to
    stage units (``proj_point_to_cartesian`` and the calibration car
    generation both use it). Raises KeyError when the point has neither pair.
    """
    x = point.get("x", None)
    y = point.get("y", None)
    if x is None or y is None:
        return coordinate_transformer.geo2ov(point["lat"], point["lon"])
    return x / meters_per_unit, y / meters_per_unit


def _outside_footprint_message(
    what: str, x_m: float, y_m: float, footprint: MapFootprint, meters_per_unit: float
) -> str:
    """Compose the start-up refusal of a cartesian point outside the map."""
    return (
        f"{what}: cartesian coordinates are metres, and x = {x_m:g} m, "
        f"y = {y_m:g} m lies outside the map footprint "
        f"{footprint.describe_m(meters_per_unit)}. A file written in stage units "
        "(the convention before cartesian coordinates became metres) needs every "
        f"cartesian x, y and z divided by {1.0 / meters_per_unit:g} "
        f"(1 / meters_per_unit of this map)."
    )


# pylint: disable-next=too-many-return-statements,too-many-branches
def proj_point_to_cartesian(  # noqa: C901
    point: Dict[str, float],
    world_prim: WorldPrim,
    dim: int,
    include_buildings_for_2d: bool = True,
    projection_cache: Optional[DownwardProjectionCache] = None,
    *,
    stage_units: bool = False,
    label: str = "",
) -> Result[Float3]:
    """Project a prevalidated point to Cartesian Float3 in stage units.

    Callers must first validate point key sets and dimensional consistency with
    ``node_prim._validate_points``. With valid input, dim=2 projects {x, y} or
    {lat, lon} to the map surface. Dim=3 keeps {x, y, z} (z is the absolute
    vertical coordinate of the stage frame), or converts {lat, lon, alt} to
    terrain-only z plus alt (metres above the terrain) in stage units.

    Cartesian x, y and z of a configuration are metres: they are divided by
    the stage's ``meters_per_unit`` here, the one place a configuration point
    becomes stage units (``config_xy_to_stage``), and x, y must lie inside
    the map footprint; a point outside is refused with an ERROR that names the
    unit, the footprint in metres and the value. ``stage_units=True`` is for an
    internal caller whose x, y are stage units already (not read from a
    file); it skips the conversion and the footprint check. ``label`` names
    the point in the messages (e.g. "RU 3 position.pos").
    ``projection_cache`` carries the stage data read for earlier points of the
    same batch; a caller projecting many points passes one cache for all.
    """
    match get_validated_point_dim(point):
        case Success(value=vdim):
            pass
        case _:
            return Failure(-1)
    if vdim != dim:
        logging.error(f"Point {point} has {vdim} keys but expected {dim}")
        return Failure(-1)

    mpu = world_prim.meters_per_unit
    x = point.get("x", None)
    y = point.get("y", None)
    cartesian = x is not None and y is not None
    if not cartesian:  # geo coordinates must have lat and lon
        lat = point.get("lat", None)
        lon = point.get("lon", None)
        if lat is None or lon is None:
            logging.error(
                f"Point {point} is missing required keys for its coordinate type"
            )
            return Failure(-1)
    if not (cartesian and stage_units):
        x, y = config_xy_to_stage(point, world_prim.coordinate_transformer, mpu)
    assert x is not None and y is not None
    footprint = world_prim.footprint
    if cartesian and not stage_units and footprint and not footprint.contains(x, y):
        logging.error(
            _outside_footprint_message(
                label or f"Point {point}", point["x"], point["y"], footprint, mpu
            )
        )
        return Failure(-1)

    try:
        match dim:
            case 3:
                match "alt" in point:  # geo vs cartesian
                    case False:  # cartesian, z must be provided for 3D
                        z = point["z"] if stage_units else point["z"] / mpu
                        return Success(Float3(x=x, y=y, z=z))
                    case True:  # geo, z is from terrain + alt converted to stage units
                        include_bldg = False
                        z_offset = point["alt"] / world_prim.meters_per_unit
            case 2:
                # 2D points: z is always obtained from projection downwards to first hit
                include_bldg = include_buildings_for_2d
                z_offset = 0.0
            case _:
                logging.error(f"Invalid dimension {dim} for point {point}")
                return Failure(-1)

        z_result = get_z_from_x_y(
            world_prim.stage,
            x,
            y,
            world_prim.bbox_window.tiles,
            include_buildings=include_bldg,
            cache=projection_cache,
        )
        if z_result.error_code != 0:
            logging.error(f"Failed to get terrain z-value for point {point}")
            return Failure(-1)
        z = z_result.z + z_offset
        return Success(Float3(x=x, y=y, z=z))

    except KeyError as ke:
        logging.error(
            f"Point {point} is missing required key for dimension {dim}: {ke}"
        )
        return Failure(-1)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Unexpected error when processing point {point}: {e}")
        return Failure(-1)


def _build_coordinate_transformer(stage: Usd.Stage) -> Result[CoordinateTransformer]:
    """Build the coordinate transformer for from USD World."""
    attr_map = {"asim:crs": "", "asim:center_lat": 0.0, "asim:center_lon": 0.0}
    world = stage.GetPrimAtPath("/World")
    if not world.IsValid():
        logging.error("USD map must have a '/World' prim for georeferencing")
        return Failure(-1)
    for attr_name in attr_map:
        try:
            attr_map[attr_name] = world.GetAttribute(attr_name).Get()
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(
                f"The '/World' prim is missing the '{attr_name}' attribute: {e}"
            )
            return Failure(-1)
    return Success(
        CoordinateTransformer(
            crs=cast(str, attr_map["asim:crs"]),
            center_lat=cast(float, attr_map["asim:center_lat"]),
            center_lon=cast(float, attr_map["asim:center_lon"]),
            meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
        )
    )


def query_bbox_window_tiles(  # pylint: disable=unused-argument
    stage: Usd.Stage, bbox_window_points: List[PosCoordinate]
) -> Result[BoundingBoxWindow]:
    """Query the tiles within the bounding box window from postGIS service."""
    # Next step: implement this function. Now as a dummy function to return all tiles.
    bbox_window_tiles: Set[str] = set()
    try:
        world = stage.GetPrimAtPath("/World")
        for prim in world.GetChildren():
            if not prim.IsValid():
                continue
            tile_name = prim.GetPath().pathString.split("/")[-1]
            if not tile_name.startswith("tile_"):
                continue
            bbox_window_tiles.add(tile_name)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to query bbox window tiles: {e}")
        return Failure(-1)
    logging.info(f"Bbox window tiles: {bbox_window_tiles}")
    return Success(BoundingBoxWindow(tiles=bbox_window_tiles))


def read_ground_bounds(stage: Usd.Stage, tiles: Set[str]) -> Result[GroundBounds]:
    """World bounds of the ``ground_plane`` prims of the given tiles.

    A tile without a ground plane, or with an empty one, is skipped with a
    WARNING. Returns Failure(-1) with an ERROR when the stage has no /World,
    and Failure(-2) without one when no tile has a ground plane: the callers
    decide what that means (the spawn-zone fallback refuses, the footprint
    check is skipped).
    """
    world_in_usd = stage.GetPrimAtPath("/World")
    if not world_in_usd.IsValid():
        logging.error("World prim '/World' not found in USD map")
        return Failure(-1)

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), includedPurposes=[UsdGeom.Tokens.default_]
    )

    min_x, min_y, min_z = float("inf"), float("inf"), float("inf")
    max_x, max_y, max_z = float("-inf"), float("-inf"), float("-inf")
    found_ground_plane = False

    for tile_prim in world_in_usd.GetChildren():
        if not tile_prim.IsValid():
            continue
        tile_name = tile_prim.GetPath().pathString.split("/")[-1]
        if tile_name not in tiles:
            continue

        ground_plane_prim = tile_prim.GetPrimAtPath("ground_plane")
        if not ground_plane_prim.IsValid():
            logging.warning(f"Ground plane prim not found for tile '{tile_name}'")
            continue

        bbox = bbox_cache.ComputeWorldBound(ground_plane_prim)
        bbox_range = bbox.GetRange()
        if bbox_range.IsEmpty():
            logging.warning(
                f"Empty bounding box for ground plane in tile '{tile_name}'"
            )
            continue

        aligned_range = bbox.ComputeAlignedRange()
        if aligned_range.IsEmpty():
            logging.warning(
                f"Empty aligned bounding box for ground plane in tile '{tile_name}'"
            )
            continue
        tile_min = aligned_range.GetMin()
        tile_max = aligned_range.GetMax()

        min_x = min(min_x, tile_min[0])
        min_y = min(min_y, tile_min[1])
        min_z = min(min_z, tile_min[2])
        max_x = max(max_x, tile_max[0])
        max_y = max(max_y, tile_max[1])
        max_z = max(max_z, tile_max[2])
        found_ground_plane = True

    if not found_ground_plane:
        return Failure(-2)
    return Success(GroundBounds(min_x, min_y, min_z, max_x, max_y, max_z))


def _cartesian_extent(name: str, points: List[PosCoordinate]) -> str:
    """Describe one entity class's part of the start-up coordinates line."""
    cartesian = [p for p in points if "x" in p and "y" in p]
    if not cartesian:
        return f"{name} none"
    xs = [p["x"] for p in cartesian]
    ys = [p["y"] for p in cartesian]
    zs = [p["z"] for p in cartesian if "z" in p]
    text = (
        f"{name} {len(cartesian)} point(s), x [{min(xs):.2f}, {max(xs):.2f}] m, "
        f"y [{min(ys):.2f}, {max(ys):.2f}] m"
    )
    if zs:
        text += f", z [{min(zs):.2f}, {max(zs):.2f}] m"
    return text


def log_cartesian_extents(
    world_prim: WorldPrim,
    ru_cfg: SimConfigNode,
    ue_cfg: SimConfigNode,
    gis_cfg: SimConfigGis,
) -> None:
    """Log, at start-up and always, the cartesian coordinates read as metres.

    One INFO line: the extents in metres of the cartesian RU positions, UE
    waypoints and spawn-zone points of the configuration (or "none"), and
    the map footprint in metres, so that a file whose numbers are in another
    unit shows up next to the map it is placed on.
    """
    parts = [
        _cartesian_extent(
            "RU positions", [a.position.pos for a in ru_cfg.add if a.position.pos]
        ),
        _cartesian_extent(
            "UE waypoints", [w.pos for a in ue_cfg.add for w in a.waypoints]
        ),
        _cartesian_extent("spawn zone", list(gis_cfg.spawn_zone.points_ccw)),
    ]
    footprint = world_prim.footprint
    footprint_text = (
        footprint.describe_m(world_prim.meters_per_unit)
        if footprint
        else "unknown (no ground_plane in the window tiles)"
    )
    logging.info(
        f"Cartesian configuration coordinates are metres: {'; '.join(parts)}. "
        f"Map footprint {footprint_text}."
    )


# pylint: disable-next=too-many-return-statements
def build_world_prim(gis_cfg: SimConfigGis) -> Result[WorldPrim]:
    """Build the world prim for the scene.

    The ground bounds of the window tiles give the map footprint, which the
    cartesian spawn-zone points here and the RU / UE points later are
    checked against.
    """
    scene_url = gis_cfg.scene.scene_url
    if not scene_url:
        return Failure(-1)
    try:
        stage: Usd.Stage = Usd.Stage.Open(resolve_asset_path(scene_url))
        match query_bbox_window_tiles(stage, gis_cfg.bbox_window):
            case Success(value=bbox_window):
                pass
            case Failure(code=c):
                return Failure(c)
        meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
        match _build_coordinate_transformer(stage):
            case Success(value=ct):
                world = WorldPrim(
                    coordinate_transformer=ct,
                    meters_per_unit=meters_per_unit,
                    stage=stage,
                    bbox_window=bbox_window,
                )
                match read_ground_bounds(stage, bbox_window.tiles):
                    case Success(value=bounds):
                        world.ground_bounds = bounds
                    case Failure():
                        logging.warning(
                            "No ground_plane prim in the window tiles: cartesian "
                            "configuration points cannot be checked against the "
                            "map footprint."
                        )
                # Build spawn zone as a list of Float3
                for index, point in enumerate(gis_cfg.spawn_zone.points_ccw):
                    match proj_point_to_cartesian(
                        point,
                        world,
                        dim=2,
                        label=f"gis.spawn_zone.points_ccw[{index}]",
                    ):
                        case Success(value=p):
                            world.spawn_zone.append(p)
                        case Failure(code=c):
                            return Failure(c)

                match deploy_vegetation(stage, gis_cfg):
                    case Success():
                        pass
                    case Failure(code=c):
                        return Failure(c)

                return Success(world)
            case Failure(code=c):
                return Failure(c)

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to build World from USD map {scene_url}: {e}")
        return Failure(-1)


def _get_tile_root_paths(stage: Usd.Stage) -> Result[List[str]]:
    """Get the prim paths for the tiles in the world."""
    world = stage.GetPrimAtPath("/World")
    if not world.IsValid():
        logging.error("USD map must have a '/World' prim for georeferencing")
        return Failure(-1)
    tile_prim_paths = []
    for prim in world.GetChildren():
        if not prim.IsValid():
            continue
        prim_path_full = prim.GetPath().pathString
        if prim_path_full.split("/")[-1].startswith("tile_"):
            tile_prim_paths.append(prim_path_full)
    return Success(tile_prim_paths)


def _set_rf_attr(prim: Usd.Prim, attrs: Dict[str, RFAttrValue]) -> Result[bool]:
    """Set the RF attributes of one building prim.

    Only an RF mesh -- a UsdGeom.Mesh that carries ``AerialRFMesh`` -- is
    updated; any other prim is left unchanged and reported to the caller,
    which counts them for its update group.

    Returns:
        Success(True) when the attributes were set, Success(False) when the
        prim is not an RF mesh and was left unchanged, Failure on an error
    """
    try:
        if not (
            prim.IsValid()
            and prim.IsA(UsdGeom.Mesh)
            and prim.HasAttribute("AerialRFMesh")
        ):
            return Success(False)
        for attr in attrs:
            prim.GetAttribute(attr).Set(attrs[attr])
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(
            f"Failed to set attributes {attrs} for prim {prim.GetPath().pathString}: {e}"
        )
        return Failure(-1)
    return Success(True)


def _set_rf_attr_for_all(
    stage: Usd.Stage,
    tile_root_paths: List[str],
    attrs: Dict[str, RFAttrValue],
    suffix: str,
) -> Result[List[str]]:
    """Set the RF attributes for all the buildings in the path.

    Returns:
        Success with the paths of the prims left unchanged because they are
        not RF meshes, Failure on an error
    """
    skipped: List[str] = []
    for tile_path in tile_root_paths:
        bldg_root_path = tile_path.rstrip("/") + f"/buildings/{suffix}"
        bldg_root_prim = stage.GetPrimAtPath(bldg_root_path)
        if not bldg_root_prim.IsValid():
            logging.error(f"Building root prim {bldg_root_path} is not valid")
            return Failure(-1)

        for bldg_prim in bldg_root_prim.GetChildren():
            match _set_rf_attr(bldg_prim, attrs):
                case Success(value=False):
                    skipped.append(bldg_prim.GetPath().pathString)
                case Failure(code=c):
                    return Failure(c)

    return Success(skipped)


def _set_rf_per_bldg(
    stage: Usd.Stage,
    prim_path_candidates: List[str],
    bldg_id: str,
    bldg_suffix: str,
    attrs: Dict[str, RFAttrValue],
) -> Result[List[str]]:
    """Set the RF attributes of one building id in every tile that has it.

    Returns:
        Success with the paths of the prims left unchanged because they are
        not RF meshes, Failure on an error or when no tile has the id
    """
    bldg_updated = False
    skipped: List[str] = []
    for prim_path in prim_path_candidates:
        if stage.GetPrimAtPath(prim_path).IsValid():
            match _set_rf_attr(stage.GetPrimAtPath(prim_path), attrs):
                case Failure(code=c):
                    return Failure(c)
                case Success(value=False):
                    skipped.append(prim_path)
                    bldg_updated = True
                case Success():
                    bldg_updated = True
    if not bldg_updated:
        logging.error(f"Bldg {bldg_id} not found in any tile for `{bldg_suffix}`")
        return Failure(-1)

    return Success(skipped)


def _apply_bldg_update_group(
    stage: Usd.Stage,
    tile_root_paths: List[str],
    update_group: UpdateAttrGroup,
    bldg_suffix: str,
) -> Result[List[str]]:
    """Apply one BldgExterior or BldgInterior update group to the map.

    Returns:
        Success with the paths of the prims the group names or covers that
        were left unchanged because they are not RF meshes, Failure on an
        error
    """
    skipped: List[str] = []
    for bldg_id in update_group.ids:
        if bldg_id == "*":  # wildcard for all
            result = _set_rf_attr_for_all(
                stage, tile_root_paths, update_group.attributes, bldg_suffix
            )
        else:
            result = _set_rf_per_bldg(
                stage=stage,
                prim_path_candidates=[
                    tp + f"/buildings/{bldg_suffix}/{bldg_id}" for tp in tile_root_paths
                ],
                bldg_id=str(bldg_id),
                bldg_suffix=bldg_suffix,
                attrs=update_group.attributes,
            )
        match result:
            case Success(value=paths):
                skipped.extend(paths)
            case Failure(code=c):
                return Failure(c)
    return Success(skipped)


def set_world_rf_properties(world: WorldPrim, sim_cfg: SimConfigSim) -> Result[None]:
    """Set the RF properties for the world, i.e., bldg, terrain.

    A building prim an update names or covers but that is not an RF mesh (a
    UsdGeom.Mesh carrying ``AerialRFMesh``) is left unchanged, as before; each
    update group that leaves such prims behind logs one WARNING with their
    count and the first path, never one line per prim.
    """
    stage = world.stage
    if not stage:
        logging.error("USD map stage is not valid")
        return Failure(-1)

    match _get_tile_root_paths(stage):
        case Success(value=tile_root_paths):
            pass
        case Failure(code=c):
            return Failure(c)

    for bldg_suffix, cfg in (
        ("exterior", sim_cfg.BldgExterior),
        ("interior", sim_cfg.BldgInterior),
    ):
        section = f"sim.Bldg{bldg_suffix.capitalize()}"
        for group_index, update_group in enumerate(cfg.update):
            match _apply_bldg_update_group(
                stage, tile_root_paths, update_group, bldg_suffix
            ):
                case Success(value=skipped) if skipped:
                    logging.warning(
                        f"{section} update group {group_index} left {len(skipped)} "
                        "building prim(s) unchanged: they are not RF meshes (a "
                        f"mesh carrying AerialRFMesh). First: {skipped[0]}"
                    )
                case Success():
                    pass
                case Failure(code=c):
                    return Failure(c)

    return Success(None)


def config_sets_interior_rf_mesh(sim_cfg: SimConfigSim) -> bool:
    """Whether a ``sim.BldgInterior`` update group sets ``AerialRFMesh``.

    Such a setting, true or false and for any ids, decides the interiors
    itself: the automatic activation for indoor users then does nothing.
    """
    return any(
        "AerialRFMesh" in group.attributes for group in sim_cfg.BldgInterior.update
    )


def _indoor_user_reasons(
    perc_indoor_procedural_ues: float,
    num_procedural_ues: int,
    num_3d_manual_ues: int,
) -> List[str]:
    """Name the signals that say the run has indoor users, if any."""
    reasons: List[str] = []
    if perc_indoor_procedural_ues > 0.0 and num_procedural_ues > 0:
        reasons.append(
            f"{perc_indoor_procedural_ues:g} % of procedural users are indoor"
        )
    if num_3d_manual_ues > 0:
        reasons.append(f"{num_3d_manual_ues} manual user(s) carry 3-D waypoints")
    return reasons


def _activate_inactive_interiors(
    stage: Usd.Stage, tile_root_paths: List[str]
) -> Result[int]:
    """Set ``AerialRFMesh`` true on every interior RF mesh that has it false.

    ``AerialRFTransmission`` and the other RF attributes are left as the
    map has them. A tile without an interior scope is skipped.

    Returns:
        Success with the number of prims activated, Failure on an error
    """
    activated = 0
    for tile_path in tile_root_paths:
        root = stage.GetPrimAtPath(tile_path.rstrip("/") + "/buildings/interior")
        if not root.IsValid():
            continue
        for prim in root.GetChildren():
            if not (prim.IsA(UsdGeom.Mesh) and prim.HasAttribute("AerialRFMesh")):
                continue
            attr = prim.GetAttribute("AerialRFMesh")
            if attr.Get():
                continue
            try:
                attr.Set(True)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logging.error(
                    f"Failed to activate interior prim {prim.GetPath().pathString} "
                    f"for RF: {e}"
                )
                return Failure(-1)
            activated += 1
    return Success(activated)


def activate_interiors_for_indoor_users(
    world: WorldPrim,
    sim_cfg: SimConfigSim,
    perc_indoor_procedural_ues: float,
    num_procedural_ues: int,
    num_3d_manual_ues: int,
) -> Result[int]:
    """Activate the RF-inactive interior prims when the run has indoor users.

    A run has indoor users when the scenario places a share of its
    procedural users indoors (``sim:perc_indoor_procedural_ues`` > 0 with
    procedural users) or when a manual user carries 3-D waypoints (the way
    to place an indoor or a flying user). Both are known before the
    geometry is read. Every interior RF mesh with ``AerialRFMesh`` false
    then gets ``AerialRFMesh`` true, and one INFO line names the signal.

    A ``sim.BldgInterior`` update group that sets ``AerialRFMesh`` wins:
    nothing is changed and nothing is logged. ``AerialRFTransmission`` is
    never changed here.

    Args:
        world: The world prim whose stage is updated
        sim_cfg: The sim section of the configuration
        perc_indoor_procedural_ues: Scenario share of indoor procedural users, %
        num_procedural_ues: Scenario number of procedural users
        num_3d_manual_ues: Number of manual users with 3-D waypoints

    Returns:
        Success with the number of prims activated (0 when there is no indoor
        user, the configuration decides, or no interior prim is inactive),
        Failure on an error
    """
    if config_sets_interior_rf_mesh(sim_cfg):
        return Success(0)
    reasons = _indoor_user_reasons(
        perc_indoor_procedural_ues, num_procedural_ues, num_3d_manual_ues
    )
    if not reasons:
        return Success(0)
    stage = world.stage
    if not stage:
        logging.error("USD map stage is not valid")
        return Failure(-1)
    match _get_tile_root_paths(stage):
        case Success(value=tile_root_paths):
            pass
        case Failure(code=c):
            return Failure(c)
    match _activate_inactive_interiors(stage, tile_root_paths):
        case Success(value=activated):
            pass
        case Failure(code=c):
            return Failure(c)
    if activated:
        logging.info(
            f"interior prims activated for RF: {'; '.join(reasons)} "
            f"({activated} prims; a sim.BldgInterior AerialRFMesh setting "
            "overrides this)"
        )
    return Success(activated)

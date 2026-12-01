# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RRT accelerated with NVIDIA Warp."""

from __future__ import annotations
from dataclasses import dataclass, replace
import math
import numpy as np
from numpy.typing import NDArray
import warp as wp
import scipy
import scipy.sparse
import scipy.sparse.csgraph
import scipy.spatial

from mobility_model.model import WP
from mobility_model.spawn import SpawnZone
from mobility_model.config import MobilityError

# How many nodes may accumulate outside the nearest-neighbor tree before it is
# rebuilt (~16 iterations at batch size 128). In between, the newer nodes are
# brute-forced and merged by min, so lookups stay exact.
_NN_DELTA_MAX = 2048
# edges per node of the connectivity graph of ``RRTSolver.connected_points``
_CONNECTIVITY_NEIGHBOURS = 8
# The indoor point test asks whether an actor's body is inside a building
# shell at this fraction of point_clearance above the floor (1.75 m at the
# default 5 m clearance): chest height, above any sub-metre object a point
# may stand under and well below the lowest ceiling.
_INDOOR_BODY_HEIGHT_FRACTION = 0.35


# Data Classes
@dataclass
class RRTConfig:
    """RRT tuning parameters."""

    max_iterations: int = 500
    batch_size: int = 128
    path_clearance: float = 150.0
    point_clearance: float = 500.0
    z_offset: float = 500.0
    raycast_dist: float = 100000.0
    # added to raycast_dist by the vertical clearance rays, to ensure a hit
    raycast_overshoot: float = 1000.0
    terrain_tolerance_height: float = 50.0
    ground_offset: float = 0.0
    goal_reach_tolerance: float = 150.0
    step_size: float = 200.0
    goal_sample_bias: float = 0.45
    smoothing_max_skip: int = 5
    n_outdoor_point_samples: int = 2048
    n_indoor_point_samples: int = 204800

    def for_scale(self, scale: float) -> RRTConfig:
        """Return a copy with every distance field scaled.

        The defaults are tuned for scale=100 (stage units per metre, i.e.
        centimetres), so each distance means the same metres on every map.
        """
        s = scale / 100.0
        return replace(
            self,
            path_clearance=self.path_clearance * s,
            point_clearance=self.point_clearance * s,
            z_offset=self.z_offset * s,
            raycast_overshoot=self.raycast_overshoot * s,
            step_size=self.step_size * s,
            goal_reach_tolerance=self.goal_reach_tolerance * s,
            terrain_tolerance_height=self.terrain_tolerance_height * s,
            ground_offset=self.ground_offset * s,
            raycast_dist=self.raycast_dist * s,
        )


# Kernels
@wp.kernel
def _batch_project_points_to_terrain_kernel(
    points: wp.array(dtype=wp.vec3),
    terrain_mesh_id: wp.uint64,
    z_offset: wp.float32,
    max_dist: wp.float32,
    # output
    zs: wp.array(dtype=wp.float32),
) -> None:
    """
    Project points onto terrain, starting from approximate z level.

    Args:
        points: Points to project onto terrain.
        terrain_mesh_id: ID of the terrain mesh.
        z_offset: Offset to add to the point's z value.
        max_dist: Maximum distance to search for terrain.
        zs: Output array containing the projected z values.
    """
    tid = wp.tid()
    point = points[tid]

    # Start slightly above the reference z (parent's height)
    origin = wp.vec3(point.x, point.y, point.z + z_offset)
    down = wp.vec3(0.0, 0.0, -1.0)

    terrain_query = wp.mesh_query_ray(terrain_mesh_id, origin, down, max_dist)
    if terrain_query.result:
        zs[tid] = origin.z - terrain_query.t
    else:
        # set to NaN to indicate no hit
        zs[tid] = math.nan


@wp.kernel
def _batch_check_outdoor_points_2d_kernel(
    points: wp.array(dtype=wp.vec3),
    terrain_mesh_id: wp.uint64,
    buildings_mesh_id: wp.uint64,
    point_clearance: wp.float32,
    raycast_dist: wp.float32,
    raycast_overshoot: wp.float32,
    # output
    is_clear: wp.array(dtype=wp.int32),
) -> None:
    """
    Check if 2D points are clear of collisions.

    Raycasts are done in all four cardinal directions
    to ensure clearance from buildings.

    Args:
        points: 2D points to check for clearance.
        terrain_mesh_id: ID of the terrain mesh.
        buildings_mesh_id: ID of the buildings mesh.
        point_clearance: Minimum clearance distance from buildings.
        raycast_dist: Maximum distance to search for collisions.
        raycast_overshoot: Added to raycast_dist by the vertical rays, to ensure a hit.
        is_clear: Output array indicating if each point is clear (1) or not (0).
    """
    tid = wp.tid()
    point = points[tid]

    # check clearance right, left, forward, and back
    directions = wp.matrix_from_rows(
        wp.vec2(1.0, 0.0),
        wp.vec2(0.0, 1.0),
    )
    for i in range(2):
        dx = directions[i, 0]
        dy = directions[i, 1]
        d_pos = wp.vec3(dx, dy, 0.0)
        d_neg = wp.vec3(-dx, -dy, 0.0)
        if wp.mesh_query_ray(buildings_mesh_id, point, d_pos, point_clearance).result:
            is_clear[tid] = 0
            return
        if wp.mesh_query_ray(buildings_mesh_id, point, d_neg, point_clearance).result:
            is_clear[tid] = 0
            return

    # check to ensure we are not inside a building
    up = wp.vec3(0.0, 0.0, 1.0)
    max_dist = raycast_dist + raycast_overshoot  # overshoot to ensure hit
    if wp.mesh_query_ray(buildings_mesh_id, point, up, max_dist).result:
        is_clear[tid] = 0
        return

    # check in case point is under terrain
    down = wp.vec3(0.0, 0.0, -1.0)
    if not wp.mesh_query_ray(terrain_mesh_id, point, down, max_dist).result:
        is_clear[tid] = 0
        return

    # check to ensure we are not on top of a building
    if wp.mesh_query_ray(buildings_mesh_id, point, down, max_dist).result:
        is_clear[tid] = 0
        return

    is_clear[tid] = 1


@wp.kernel
def _batch_check_outdoor_points_3d_kernel(
    points: wp.array(dtype=wp.vec3),
    buildings_mesh_id: wp.uint64,
    terrain_mesh_id: wp.uint64,
    point_clearance: wp.float32,
    raycast_dist: wp.float32,
    raycast_overshoot: wp.float32,
    # output
    is_clear: wp.array(dtype=wp.int32),
) -> None:
    """
    Check if 3D points are clear of collisions.

    Raycasts are done in all six cardinal directions
    to ensure clearance from buildings and terrain.

    Args:
        points: 3D points to check for clearance.
        buildings_mesh_id: ID of the buildings mesh.
        terrain_mesh_id: ID of the terrain mesh.
        point_clearance: Minimum clearance distance from buildings and terrain.
        raycast_dist: Maximum distance to search for collisions.
        raycast_overshoot: Added to raycast_dist by the vertical rays, to ensure a hit.
        is_clear: Output array indicating if each point is clear (1) or not (0).
    """
    tid = wp.tid()
    point = points[tid]

    # check clearance right, left, forward, and back
    directions = wp.matrix_from_rows(
        wp.vec2(1.0, 0.0),
        wp.vec2(0.0, 1.0),
    )
    for i in range(2):
        dx = directions[i, 0]
        dy = directions[i, 1]
        d_pos = wp.vec3(dx, dy, 0.0)
        d_neg = wp.vec3(-dx, -dy, 0.0)
        if wp.mesh_query_ray(buildings_mesh_id, point, d_pos, point_clearance).result:
            is_clear[tid] = 0
            return
        if wp.mesh_query_ray(buildings_mesh_id, point, d_neg, point_clearance).result:
            is_clear[tid] = 0
            return
        if wp.mesh_query_ray(terrain_mesh_id, point, d_pos, point_clearance).result:
            is_clear[tid] = 0
            return
        if wp.mesh_query_ray(terrain_mesh_id, point, d_neg, point_clearance).result:
            is_clear[tid] = 0
            return

    # check clearance down
    down = wp.vec3(0.0, 0.0, -1.0)
    if wp.mesh_query_ray(buildings_mesh_id, point, down, point_clearance).result:
        is_clear[tid] = 0
        return
    if wp.mesh_query_ray(terrain_mesh_id, point, down, point_clearance).result:
        is_clear[tid] = 0
        return

    # check to ensure we are not inside a building
    up = wp.vec3(0.0, 0.0, 1.0)
    max_dist = raycast_dist + raycast_overshoot  # overshoot to ensure hit
    if wp.mesh_query_ray(buildings_mesh_id, point, up, max_dist).result:
        is_clear[tid] = 0
        return

    is_clear[tid] = 1


@wp.kernel
def _batch_check_indoor_points_2d_kernel(
    points: wp.array(dtype=wp.vec3),
    terrain_mesh_id: wp.uint64,
    buildings_mesh_id: wp.uint64,
    point_clearance: wp.float32,
    raycast_dist: wp.float32,
    raycast_overshoot: wp.float32,
    # output
    is_clear: wp.array(dtype=wp.int32),
) -> None:
    """
    Check if 2D points are clear of collisions.

    Raycasts are done in all four cardinal directions
    to ensure clearance from buildings.

    Args:
        points: 2D points to check for clearance.
        terrain_mesh_id: ID of the terrain mesh.
        buildings_mesh_id: ID of the buildings mesh.
        point_clearance: Minimum clearance distance from buildings.
        raycast_dist: Maximum distance to search for collisions.
        raycast_overshoot: Added to raycast_dist by the vertical rays, to ensure a hit.
        is_clear: Output array indicating if each point is clear (1) or not (0).
    """
    tid = wp.tid()
    point = points[tid]

    # check clearance right, left, forward, and back
    directions = wp.matrix_from_rows(
        wp.vec2(1.0, 0.0),
        wp.vec2(0.0, 1.0),
    )
    for i in range(2):
        dx = directions[i, 0]
        dy = directions[i, 1]
        d_pos = wp.vec3(dx, dy, 0.0)
        d_neg = wp.vec3(-dx, -dy, 0.0)
        if wp.mesh_query_ray(buildings_mesh_id, point, d_pos, point_clearance).result:
            is_clear[tid] = 0
            return
        if wp.mesh_query_ray(buildings_mesh_id, point, d_neg, point_clearance).result:
            is_clear[tid] = 0
            return

    # check clearance down
    down = wp.vec3(0.0, 0.0, -1.0)
    if wp.mesh_query_ray(buildings_mesh_id, point, down, point_clearance).result:
        is_clear[tid] = 0
        return

    # check in case point is under terrain
    max_dist = raycast_dist + raycast_overshoot  # overshoot to ensure hit
    if not wp.mesh_query_ray(terrain_mesh_id, point, down, max_dist).result:
        is_clear[tid] = 0
        return

    # check to ensure we are inside a building (ray up must hit building)
    up = wp.vec3(0.0, 0.0, 1.0)
    indoor_origin = point + up * wp.max(point_clearance * 0.001, 0.0001)
    if not wp.mesh_query_ray(buildings_mesh_id, indoor_origin, up, max_dist).result:
        is_clear[tid] = 0
        return

    # A building face overhead is not enough: a point under an overhang, a
    # deck or a raised slab has one too and stands in the open. The body of
    # an actor standing on the point must lie inside a building shell, which
    # the generalized winding number of the buildings mesh decides (negative
    # sign is inside), also for a shell that is not perfectly closed.
    body = point + up * (point_clearance * _INDOOR_BODY_HEIGHT_FRACTION)
    enclosure = wp.mesh_query_point_sign_winding_number(buildings_mesh_id, body, max_dist, 2.0, 0.5)
    if not enclosure.result or enclosure.sign >= 0.0:
        is_clear[tid] = 0
        return

    is_clear[tid] = 1


@wp.kernel
def _batch_check_indoor_points_3d_kernel(
    points: wp.array(dtype=wp.vec3),
    buildings_mesh_id: wp.uint64,
    terrain_mesh_id: wp.uint64,
    point_clearance: wp.float32,
    raycast_dist: wp.float32,
    raycast_overshoot: wp.float32,
    # output
    is_clear: wp.array(dtype=wp.int32),
) -> None:
    """
    Check if 3D points are clear of collisions.

    Raycasts are done in all six cardinal directions
    to ensure clearance from buildings and terrain.

    Args:
        points: 3D points to check for clearance.
        buildings_mesh_id: ID of the buildings mesh.
        terrain_mesh_id: ID of the terrain mesh.
        point_clearance: Minimum clearance distance from buildings and terrain.
        raycast_dist: Maximum distance to search for collisions.
        raycast_overshoot: Added to raycast_dist by the vertical rays, to ensure a hit.
        is_clear: Output array indicating if each point is clear (1) or not (0).
    """
    tid = wp.tid()
    point = points[tid]

    # check clearance right, left, forward, and back
    directions = wp.matrix_from_rows(
        wp.vec2(1.0, 0.0),
        wp.vec2(0.0, 1.0),
    )
    for i in range(2):
        dx = directions[i, 0]
        dy = directions[i, 1]
        d_pos = wp.vec3(dx, dy, 0.0)
        d_neg = wp.vec3(-dx, -dy, 0.0)
        if not wp.mesh_query_ray(buildings_mesh_id, point, d_pos, point_clearance).result:
            is_clear[tid] = 0
            return
        if not wp.mesh_query_ray(buildings_mesh_id, point, d_neg, point_clearance).result:
            is_clear[tid] = 0
            return
        if not wp.mesh_query_ray(terrain_mesh_id, point, d_pos, point_clearance).result:
            is_clear[tid] = 0
            return
        if not wp.mesh_query_ray(terrain_mesh_id, point, d_neg, point_clearance).result:
            is_clear[tid] = 0
            return

    # check clearance down
    down = wp.vec3(0.0, 0.0, -1.0)
    if not wp.mesh_query_ray(buildings_mesh_id, point, down, point_clearance).result:
        is_clear[tid] = 0
        return
    if not wp.mesh_query_ray(terrain_mesh_id, point, down, point_clearance).result:
        is_clear[tid] = 0
        return

    # check to ensure we are inside a building
    up = wp.vec3(0.0, 0.0, 1.0)
    max_dist = raycast_dist + raycast_overshoot  # overshoot to ensure hit
    if not wp.mesh_query_ray(buildings_mesh_id, point, up, max_dist).result:
        is_clear[tid] = 0
        return

    is_clear[tid] = 1


@wp.kernel
def _batch_check_inside_building_kernel(
    points: wp.array(dtype=wp.vec3),
    buildings_mesh_id: wp.uint64,
    raycast_dist: wp.float32,
    raycast_overshoot: wp.float32,
    # output
    inside: wp.array(dtype=wp.int32),
) -> None:
    """
    Flag the points from which a ray straight up hits a building.

    This is the inside test of the outdoor checks above, on its own: 1 when
    the ray hits the buildings mesh (the point is inside a closed shell, or
    under an overhang), 0 otherwise.

    Args:
        points: Points to test.
        buildings_mesh_id: ID of the buildings mesh.
        raycast_dist: Maximum distance to search for collisions.
        raycast_overshoot: Added to raycast_dist by the vertical ray, to ensure a hit.
        inside: Output array, 1 where the ray up hits a building, else 0.
    """
    tid = wp.tid()
    up = wp.vec3(0.0, 0.0, 1.0)
    max_dist = raycast_dist + raycast_overshoot  # overshoot to ensure hit
    if wp.mesh_query_ray(buildings_mesh_id, points[tid], up, max_dist).result:
        inside[tid] = 1
    else:
        inside[tid] = 0


@wp.kernel
def _batch_check_clear_path_kernel(  # noqa: C901
    starts: wp.array(dtype=wp.vec3),
    ends: wp.array(dtype=wp.vec3),
    buildings_mesh_id: wp.uint64,
    terrain_mesh_id: wp.uint64,
    path_clearance: wp.float32,
    ground_clearance: wp.float32,
    require_indoor: wp.bool,
    indoor_raycast_dist: wp.float32,
    indoor_sample_spacing: wp.float32,
    # output
    is_clear: wp.array(dtype=wp.int32),
) -> None:
    """
    Check if 3D paths are clear of collisions.

    Initially checks if a path is clear between 2 points.
    Then, additional rays (left, right, up) are cast from the center ray to ensure there is
    enough room for an actor to pass through.

    For 2D paths, ground_clearance lifts the ray origins above terrain to avoid
    self-intersection on undulating surfaces while still detecting real obstacles.

    Args:
        starts: Starting points of the paths.
        ends: Ending points of the paths.
        buildings_mesh_id: ID of the buildings mesh.
        terrain_mesh_id: ID of the terrain mesh.
        path_clearance: Minimum clearance required for an actor to pass through.
        ground_clearance: Z offset applied to ray origins (0.0 for 3D, >0 for 2D).
        require_indoor: Require a building overhead and, with a ground_clearance
            above zero, a floor within ground_clearance under the complete segment.
        indoor_raycast_dist: Maximum upward distance to a building surface.
        indoor_sample_spacing: Maximum spacing between the coverage and floor probes.
            Every uncovered or floorless stretch of the segment at least this
            long holds a probe and fails the check; a shorter one, narrower
            than an actor, can fall between two probes.
        is_clear: Output array indicating if each path is clear (1) or not (0).
    """
    tid = wp.tid()
    s = starts[tid]
    e = ends[tid]
    origin = wp.vec3(s.x, s.y, s.z + ground_clearance)
    target = wp.vec3(e.x, e.y, e.z + ground_clearance)

    path_vec = target - origin
    path_length = wp.length(path_vec)

    if require_indoor:
        # Endpoints alone cannot detect a shortcut across an open courtyard,
        # over a stair opening, or through an atrium where this level has no
        # slab under a roof that is still overhead. The probes are at most
        # indoor_sample_spacing apart, so an uncovered or floorless stretch of
        # that length or more always contains one.
        count = wp.max(1, int(wp.ceil(path_length / indoor_sample_spacing)))
        up = wp.vec3(0.0, 0.0, 1.0)
        down = wp.vec3(0.0, 0.0, -1.0)
        for i in range(count + 1):
            position = wp.lerp(s, e, float(i) / float(count))
            probe = position + up * (indoor_sample_spacing * 0.001)
            if not wp.mesh_query_ray(buildings_mesh_id, probe, up, indoor_raycast_dist).result:
                is_clear[tid] = 0
                return
            # the floor must lie within ground_clearance under the segment
            if ground_clearance > 0.0:
                foot = position + up * ground_clearance
                if not wp.mesh_query_ray(
                    terrain_mesh_id, foot, down, 2.0 * ground_clearance
                ).result:
                    is_clear[tid] = 0
                    return

    if path_length < 1e-6:
        is_clear[tid] = 1
        return

    direction = path_vec / path_length

    # center ray
    if wp.mesh_query_ray(buildings_mesh_id, origin, direction, path_length).result:
        is_clear[tid] = 0
        return
    if wp.mesh_query_ray(terrain_mesh_id, origin, direction, path_length).result:
        is_clear[tid] = 0
        return

    # cast ray from left and right of the origin towards the goal to
    # ensure there is enough room for actor to pass through (bundle of rays approach)
    right_2d = wp.vec2(direction.y, -direction.x)
    right_2d_len = wp.length(right_2d)
    if right_2d_len > 1e-6:
        right_2d = right_2d / right_2d_len

    left_offset = wp.vec3(-right_2d[0], -right_2d[1], 0.0) * path_clearance
    right_offset = wp.vec3(right_2d[0], right_2d[1], 0.0) * path_clearance
    left_origin = origin + left_offset
    if wp.mesh_query_ray(buildings_mesh_id, left_origin, direction, path_length, -1).result:
        is_clear[tid] = 0
        return
    if wp.mesh_query_ray(terrain_mesh_id, left_origin, direction, path_length, -1).result:
        is_clear[tid] = 0
        return

    right_origin = origin + right_offset
    if wp.mesh_query_ray(buildings_mesh_id, right_origin, direction, path_length, -1).result:
        is_clear[tid] = 0
        return
    if wp.mesh_query_ray(terrain_mesh_id, right_origin, direction, path_length, -1).result:
        is_clear[tid] = 0
        return

    # cast ray from above the origin towards the goal to
    # ensure there is enough room for actor to pass through
    up_offset = wp.vec3(0.0, 0.0, 1.0) * path_clearance
    up_origin = origin + up_offset
    if wp.mesh_query_ray(buildings_mesh_id, up_origin, direction, path_length, -1).result:
        is_clear[tid] = 0
        return
    if wp.mesh_query_ray(terrain_mesh_id, up_origin, direction, path_length).result:
        is_clear[tid] = 0
        return

    is_clear[tid] = 1


# Helpers
def _project_points_to_terrain(
    points: NDArray[np.float64],
    terrain_mesh_id: int,
    z_offset: float,
    max_dist: float,
    ground_offset: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    points_wp = wp.array(points.astype(np.float32), dtype=wp.vec3)
    zs_proj = wp.zeros(len(points), dtype=wp.float32)
    wp.launch(
        _batch_project_points_to_terrain_kernel,
        dim=len(points),
        inputs=[
            points_wp,
            terrain_mesh_id,
            z_offset,
            max_dist,
            zs_proj,
        ],
    )
    zs = zs_proj.numpy()
    hit_mask = ~np.isnan(zs)
    return np.column_stack((points[:, 0], points[:, 1], zs + ground_offset)), hit_mask


def sample_2d_outdoor_points(
    n_samples: int,
    buildings_mesh_id: int,
    terrain_mesh_id: int,
    spawn_zone: SpawnZone,
    point_clearance: float,
    z_offset: float,
    raycast_dist: float,
    ground_offset: float,
    rng: np.random.Generator,
    raycast_overshoot: float = RRTConfig.raycast_overshoot,
) -> NDArray[np.float64]:
    """Sample 2D outdoor points on terrain, clear of buildings."""
    random_points = spawn_zone.sample(n_samples=n_samples)
    proj_points, hit_mask = _project_points_to_terrain(
        points=random_points,
        terrain_mesh_id=terrain_mesh_id,
        z_offset=z_offset,
        max_dist=raycast_dist,
        ground_offset=ground_offset,
    )
    proj_points = proj_points[hit_mask]
    num_valid_pts = len(proj_points)
    if num_valid_pts == 0:
        raise MobilityError(
            "sample_2d_outdoor_points error: No collision-free points found within bounds."
        )
    is_clear = wp.zeros(num_valid_pts, dtype=wp.int32)
    points_wp = wp.array(proj_points.astype(np.float32), dtype=wp.vec3)
    wp.launch(
        _batch_check_outdoor_points_2d_kernel,
        dim=num_valid_pts,
        inputs=[
            points_wp,
            terrain_mesh_id,
            buildings_mesh_id,
            point_clearance,
            raycast_dist,
            raycast_overshoot,
            is_clear,
        ],
    )
    clear_mask = is_clear.numpy() == 1
    all_points = proj_points[clear_mask]
    if len(all_points) == 0:
        raise MobilityError(
            "sample_2d_outdoor_points error: No collision-free points found within bounds."
        )

    return all_points[rng.choice(len(all_points), n_samples, replace=True)]


def sample_2d_indoor_points(
    n_samples: int,
    buildings_mesh_id: int,
    terrain_mesh_id: int,
    spawn_zone: SpawnZone,
    point_clearance: float,
    z_offset: float,
    raycast_dist: float,
    ground_offset: float,
    rng: np.random.Generator,
    raycast_overshoot: float = RRTConfig.raycast_overshoot,
) -> NDArray[np.float64]:
    """Sample 2D indoor points on terrain, inside buildings."""
    random_points = spawn_zone.sample(n_samples=n_samples)
    proj_points, hit_mask = _project_points_to_terrain(
        points=random_points,
        terrain_mesh_id=terrain_mesh_id,
        z_offset=z_offset,
        max_dist=raycast_dist,
        ground_offset=ground_offset,
    )
    proj_points = proj_points[hit_mask]
    num_valid_pts = len(proj_points)
    if num_valid_pts == 0:
        raise MobilityError(
            "sample_2d_indoor_points error: No collision-free points found within bounds."
        )
    is_clear = wp.zeros(num_valid_pts, dtype=wp.int32)
    points_wp = wp.array(proj_points.astype(np.float32), dtype=wp.vec3)
    wp.launch(
        _batch_check_indoor_points_2d_kernel,
        dim=num_valid_pts,
        inputs=[
            points_wp,
            terrain_mesh_id,
            buildings_mesh_id,
            point_clearance,
            raycast_dist,
            raycast_overshoot,
            is_clear,
        ],
    )
    clear_mask = is_clear.numpy() == 1
    all_points = proj_points[clear_mask]
    if len(all_points) == 0:
        raise MobilityError(
            "sample_2d_indoor_points error: No collision-free points found within bounds."
        )

    return all_points[rng.choice(len(all_points), n_samples, replace=True)]


def sample_3d_outdoor_points(
    n_samples: int,
    buildings_mesh_id: int,
    terrain_mesh_id: int,
    spawn_zone: SpawnZone,
    point_clearance: float,
    raycast_dist: float,
    rng: np.random.Generator,
    raycast_overshoot: float = RRTConfig.raycast_overshoot,
) -> NDArray[np.float64]:
    """Sample 3D outdoor points, clear of buildings."""
    random_points = spawn_zone.sample(n_samples=n_samples)
    is_clear = wp.zeros(n_samples, dtype=wp.int32)
    points_wp = wp.array(random_points.astype(np.float32), dtype=wp.vec3)
    wp.launch(
        _batch_check_outdoor_points_3d_kernel,
        dim=n_samples,
        inputs=[
            points_wp,
            buildings_mesh_id,
            terrain_mesh_id,
            point_clearance,
            raycast_dist,
            raycast_overshoot,
            is_clear,
        ],
    )
    clear_mask = is_clear.numpy() == 1
    all_points = random_points[clear_mask]
    if len(all_points) == 0:
        raise MobilityError(
            "sample_3d_outdoor_points error: No collision-free points found within bounds."
        )
    return all_points[rng.choice(len(all_points), n_samples, replace=True)]


def reconstruct_path(
    nodes: list[NDArray[np.float64]],
    parents: dict[int, int],
    end_idx: int,
) -> list[NDArray[np.float64]]:
    """
    Reconstruct path from RRT nodes and parent indices.

    Args:
        nodes: List of RRT nodes.
        parents: Dictionary mapping node indices to their parent indices.
        end_idx: Index of the end node.

    Returns:
        path: List of waypoints representing the reconstructed path.
    """
    path = []
    idx = end_idx
    while idx >= 0:
        path.append(nodes[idx].copy())
        idx = parents[idx]
    path.reverse()
    return path


def _nearest_over_union(
    random_points: NDArray[np.float64],
    nodes: NDArray[np.float32],
    n_total_nodes: int,
    nn_tree: scipy.spatial.cKDTree,
    tree_n: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64], scipy.spatial.cKDTree, int]:
    """Nearest node per query point, over the tree plus the not-yet-indexed delta.

    The tree covers ``nodes[:tree_n]`` and is only rebuilt once the delta of
    newer nodes exceeds ``_NN_DELTA_MAX``; the delta is brute-forced and the
    two results merged by min, so lookups stay exact and every node is
    findable in the iteration after it is added. Returns the possibly-rebuilt
    tree and its coverage alongside the distances and indices.
    """
    if n_total_nodes - tree_n > _NN_DELTA_MAX:
        tree_n = n_total_nodes
        nn_tree = scipy.spatial.cKDTree(nodes[:tree_n])
    dists, nearest_node_indices = nn_tree.query(random_points, k=1)
    if n_total_nodes > tree_n:
        delta = nodes[tree_n:n_total_nodes]
        pts32 = random_points.astype(np.float32)
        delta_d2 = (
            (pts32**2).sum(axis=1)[:, np.newaxis]
            + (delta**2).sum(axis=1)[np.newaxis, :]
            - 2.0 * (pts32 @ delta.T)
        )
        delta_idx = delta_d2.argmin(axis=1)
        delta_dists = np.sqrt(np.maximum(delta_d2[np.arange(len(pts32)), delta_idx], 0.0))
        closer = delta_dists < dists
        dists = np.where(closer, delta_dists, dists)
        nearest_node_indices = np.where(closer, tree_n + delta_idx, nearest_node_indices)
    return dists, nearest_node_indices, nn_tree, tree_n


def _rrt_iteration(
    nearest_nodes: NDArray[np.float64],
    new_nodes: NDArray[np.float64],
    total_samples: int,
    buildings_mesh_id: wp.uint64,
    terrain_mesh_id: wp.uint64,
    path_clearance: float,
    ground_clearance: float = 0.0,
    require_indoor: bool = False,
    indoor_raycast_dist: float = RRTConfig.raycast_dist + RRTConfig.raycast_overshoot,
    indoor_sample_spacing: float = RRTConfig.terrain_tolerance_height,
) -> NDArray[np.bool_]:
    """
    Perform a single RRT iteration to check path clearance.

    Args:
        nearest_nodes: Nearest existing nodes in the RRT.
        new_nodes: New candidate nodes to be added to the RRT.
        total_samples: Total number of samples to check.
        buildings_mesh_id: ID of the buildings mesh.
        terrain_mesh_id: ID of the terrain mesh.
        path_clearance: Minimum clearance required for an actor to pass through.
        ground_clearance: Z offset for ray origins (0.0 for 3D, >0 for 2D).
        require_indoor: Reject edges that cross uncovered space.
        indoor_raycast_dist: Maximum upward distance to a building surface.
        indoor_sample_spacing: Maximum spacing between building coverage probes.

    Returns:
        clear_mask: Boolean array indicating which new nodes have clear paths.
    """
    starts = wp.array(nearest_nodes.astype(np.float32), dtype=wp.vec3)
    ends = wp.array(new_nodes.astype(np.float32), dtype=wp.vec3)
    is_clear = wp.zeros(total_samples, dtype=wp.int32)
    wp.launch(
        _batch_check_clear_path_kernel,
        dim=total_samples,
        inputs=[
            starts,
            ends,
            buildings_mesh_id,
            terrain_mesh_id,
            path_clearance,
            ground_clearance,
            require_indoor,
            indoor_raycast_dist,
            indoor_sample_spacing,
            is_clear,
        ],
    )
    return is_clear.numpy() == 1


def _assemble_path(
    waypoints: NDArray[np.float64],
    all_sub_paths: list[list[NDArray[np.float64]]],
    speed_bounds: tuple[float, float] | None = None,
    hold_waypoint_speeds: bool = False,
) -> NDArray[np.float64]:
    """Stitch the per-leg sub-paths into the (N, 8) path ``waypoint_rrt`` returns.

    Each leg's speed is its routed length over the time the straight leg takes
    at the waypoint's speed, so a leg that detours around a building is walked
    faster than the waypoint's speed. ``speed_bounds`` (min, max), in stage
    units per second, keeps every moving leg within those speeds; the actor
    then reaches the leg's goal later than the straight-line time. A waypoint
    speed outside the bounds widens them for its own leg, so an authored speed
    is never raised or cut. ``hold_waypoint_speeds`` walks every moving leg at
    exactly its waypoint's speed instead, whatever the detour and the bounds:
    a detour only delays the arrival. Legs of speed 0 stay 0.
    """
    waypoint_starts = waypoints[:-1, WP.XYZ]
    waypoint_goals = waypoints[1:, WP.XYZ]
    waypoint_stops = waypoints[:-1, WP.STOP]
    waypoint_speeds = waypoints[:-1, WP.SPEED]
    waypoint_azi_offs = waypoints[:-1, WP.AZI_OFFSET]
    waypoint_mech_tilts = waypoints[:-1, WP.MECH_TILT]

    sub_path_distances = np.array(
        [np.linalg.norm(np.diff(np.array(sp), axis=0), axis=1).sum() for sp in all_sub_paths]
    )
    safe_speeds = np.where(waypoint_speeds > 0.0, waypoint_speeds, 1e-6)
    time_to_goal_points = np.where(
        waypoint_speeds > 0.0,
        np.linalg.norm(waypoint_goals - waypoint_starts, axis=1) / safe_speeds,
        0.0,
    )
    safe_time = np.where(time_to_goal_points > 0.0, time_to_goal_points, 1e-6)
    sub_path_speeds = np.where(time_to_goal_points > 0.0, sub_path_distances / safe_time, 0.0)
    if speed_bounds is not None:
        leg_min = np.minimum(speed_bounds[0], waypoint_speeds)
        leg_max = np.maximum(speed_bounds[1], waypoint_speeds)
        sub_path_speeds = np.where(
            sub_path_speeds > 0.0, np.clip(sub_path_speeds, leg_min, leg_max), 0.0
        )
    if hold_waypoint_speeds:
        sub_path_speeds = np.where(sub_path_speeds > 0.0, waypoint_speeds, 0.0)

    # trim last point from each sub-path (avoids duplicates when stitching)
    trimmed = [np.array(sp[:-1]) for sp in all_sub_paths]
    lengths = np.array([len(t) for t in trimmed])
    all_points = np.vstack(trimmed)
    n_pts = len(all_points)

    path = np.full((n_pts + 1, waypoints.shape[1]), -1.0)  # +1 for final waypoint
    # xyz
    path[:n_pts, WP.XYZ] = all_points
    # per-sub-path start offsets
    offsets = np.concatenate([[0], np.cumsum(lengths[:-1])])
    # id: -1 everywhere except first point of each sub-path gets the waypoint's id
    path[offsets, 0] = waypoints[:-1, WP.ID]
    # stop_sec: 0 everywhere except first point of each sub-path
    path[:n_pts, WP.STOP] = 0.0
    path[offsets, WP.STOP] = waypoint_stops
    # speed: repeat each sub-path's computed speed across its points
    path[:n_pts, WP.SPEED] = np.repeat(sub_path_speeds, lengths)
    # azimuth: repeat from parent waypoint
    path[:n_pts, WP.AZI_OFFSET] = np.repeat(waypoint_azi_offs, lengths)
    # mechanical tilt: repeat from parent waypoint
    path[:n_pts, WP.MECH_TILT] = np.repeat(waypoint_mech_tilts, lengths)
    # final waypoint
    path[-1] = waypoints[-1]
    return path


def _route_ending_at(
    waypoints: NDArray[np.float64], leg: int, end: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the waypoints of a route that ends on leg ``leg`` at ``end`` instead of its goal.

    The waypoints up to the goal of that leg are kept; the goal's row takes
    ``end`` as its position and a speed of 0, so the actor stands there for
    the rest of the duration (``sample_trajectory`` holds a route at its last
    row). The leg itself keeps its speed.
    """
    route = waypoints[: leg + 2].copy()
    route[-1, WP.XYZ] = end
    route[-1, WP.SPEED] = 0.0
    return route


class RRTSolver:
    """RRT solver."""

    def __init__(
        self,
        is_3d: bool,
        terrain_mesh_id: int,
        buildings_mesh_id: int,
        rrt_cfg: RRTConfig,
        rng: np.random.Generator,
        global_spawn_zone: SpawnZone | None = None,
        require_indoor: bool = False,
        speed_bounds: tuple[float, float] | None = None,
    ):
        """Initialize RRT solver, optionally preserving indoor floors and coverage.

        ``speed_bounds`` (min, max), in stage units per second, bounds the
        speed of every moving leg of the paths ``waypoint_rrt`` returns; None
        leaves leg speeds unbounded.
        """
        self._is_3d = is_3d
        self._speed_bounds = speed_bounds
        self._buildings_mesh_id = buildings_mesh_id
        self._terrain_mesh_id = terrain_mesh_id
        self._global_spawn_zone = global_spawn_zone
        self._rrt_cfg = rrt_cfg
        self._rng = rng
        self._ground_clearance = 0.0 if is_3d else rrt_cfg.terrain_tolerance_height
        self._require_indoor = require_indoor
        self._indoor_raycast_dist = rrt_cfg.raycast_dist + rrt_cfg.raycast_overshoot
        # Coverage probes along a route segment detect every uncovered stretch
        # at least one spacing long. Bounding the spacing by the path clearance
        # keeps any opening wide enough for an actor from falling between two
        # probes, whatever the terrain tolerance is.
        self._indoor_sample_spacing = max(
            min(rrt_cfg.terrain_tolerance_height, rrt_cfg.path_clearance), 0.0001
        )

    @property
    def require_indoor(self) -> bool:
        """Whether this solver keeps its actors inside the buildings."""
        return self._require_indoor

    def local_indoor_points(
        self, start: NDArray[np.float64], radius: float, n_samples: int
    ) -> NDArray[np.float64]:
        """Indoor clear points on the floor of ``start``, within ``radius`` of it in x, y.

        The indoor point sampler is run over a square of that radius around
        the start, with z drawn just above the start's floor so the terrain
        projection lands on that floor wherever the square still covers it.
        Points that land on another floor are dropped. Returns the distinct
        points, possibly none; the random draws come from the solver's rng.

        Args:
            start: The point on the floor, shape (3,).
            radius: Half the side of the square, in stage units.
            n_samples: How many points to draw before the clearance checks.
        """
        tol = self._rrt_cfg.terrain_tolerance_height
        corners = np.array(
            [
                [start[0] - radius, start[1] - radius],
                [start[0] + radius, start[1] - radius],
                [start[0] + radius, start[1] + radius],
                [start[0] - radius, start[1] + radius],
            ]
        )
        zone = SpawnZone.from_vertices(
            corners, z_bounds=(start[2] + 0.1 * tol, start[2] + tol), rng=self._rng
        )
        try:
            points = sample_2d_indoor_points(
                n_samples=n_samples,
                buildings_mesh_id=self._buildings_mesh_id,
                terrain_mesh_id=self._terrain_mesh_id,
                spawn_zone=zone,
                point_clearance=self._rrt_cfg.point_clearance,
                z_offset=0.0,
                raycast_dist=self._rrt_cfg.raycast_dist,
                ground_offset=self._rrt_cfg.ground_offset,
                raycast_overshoot=self._rrt_cfg.raycast_overshoot,
                rng=self._rng,
            )
        except MobilityError:
            return np.empty((0, 3), dtype=np.float64)
        points = np.unique(points, axis=0)
        return points[np.abs(points[:, 2] - start[2]) <= tol]

    @property
    def terrain_tolerance_height(self) -> float:
        """How far in z a 2D step may leave the terrain under its parent, in stage units."""
        return self._rrt_cfg.terrain_tolerance_height

    def waypoint_rrt(
        self,
        waypoints: NDArray[np.float64],
        local_spawn_zone: SpawnZone | None = None,
        smooth: bool = True,
        any_valid_path: bool = False,
        goal_bias: float | None = None,
        project_waypoints: bool = True,
        hold_waypoint_speeds: bool = False,
    ) -> NDArray[np.float64]:
        """
        RRT pathfinding algorithm given a list of waypoints.

        Args:
            waypoints: List of waypoints representing the path.
            local_spawn_zone: Spawn zone to use for RRT. If None, use the global spawn zone.
            default_speed: Default speed to use if waypoint speed is 0.
            smooth: Whether to smooth the path.
            any_valid_path: Whether to return any valid path.
            goal_bias: Override for goal sample bias. None uses config default.
            project_waypoints: Whether a 2D solver projects the waypoints onto the
                terrain first. False takes their z as they are, for waypoints
                placed already (by the method ``project_waypoints``). Indoor
                solvers always preserve validated floor heights.
            hold_waypoint_speeds: Whether each moving leg is walked at exactly
                its waypoint's speed, a detour taking longer, instead of the
                straight-line time spread over the detour within the solver's
                speed bounds. For authored speeds that must not change.

        Returns:
            path: Numpy array of shape (N, 8) representing the found path. Empty if no path found.
        """
        if self._require_indoor and not np.all(self.inside_buildings(waypoints[:, WP.XYZ])):
            return np.empty((0, waypoints.shape[1]))
        if len(waypoints) < 2:
            return waypoints

        if not self._is_3d and project_waypoints and not self._require_indoor:
            waypoints = self._project_waypoints(waypoints)

        spawn_zone = local_spawn_zone if local_spawn_zone else self._global_spawn_zone
        if spawn_zone is None:
            raise MobilityError(
                "RRTSolver.waypoint_rrt error: No spawn zone provided for RRT sampling."
            )

        waypoint_starts = waypoints[:-1, WP.XYZ]
        waypoint_goals = waypoints[1:, WP.XYZ]
        waypoint_speeds = waypoints[:-1, WP.SPEED]

        waypoint_starts_wp = wp.array(waypoint_starts.astype(np.float32), dtype=wp.vec3)
        waypoint_goals_wp = wp.array(waypoint_goals.astype(np.float32), dtype=wp.vec3)
        num_waypoint_pairs = len(waypoint_starts)
        is_clear = wp.zeros(num_waypoint_pairs, dtype=wp.int32)
        wp.launch(
            _batch_check_clear_path_kernel,
            dim=num_waypoint_pairs,
            inputs=[
                waypoint_starts_wp,
                waypoint_goals_wp,
                self._buildings_mesh_id,
                self._terrain_mesh_id,
                self._rrt_cfg.path_clearance,
                self._ground_clearance,
                self._require_indoor,
                self._indoor_raycast_dist,
                self._indoor_sample_spacing,
                is_clear,
            ],
        )
        clear_mask = is_clear.numpy() == 1

        all_sub_paths = []
        for i in range(len(waypoint_starts)):
            if waypoint_speeds[i] <= 0.0:
                sub_path = [waypoint_starts[i], waypoint_starts[i]]
            elif clear_mask[i]:
                sub_path = [waypoint_starts[i], waypoint_goals[i]]
            else:
                sub_path = self._rrt(
                    start=waypoint_starts[i],
                    goal=waypoint_goals[i],
                    spawn_zone=spawn_zone,
                    smooth=smooth,
                    any_valid_path=any_valid_path,
                    goal_bias=goal_bias,
                )
                if sub_path is None or len(sub_path) == 0:
                    return np.empty((0, waypoints.shape[1]))
                if not self._reaches(sub_path, waypoint_goals[i]):
                    # ``any_valid_path``: the tree never reached this goal and
                    # the sub-path ends at its farthest node. The route ends
                    # there, with the actor standing; joining that node to the
                    # next waypoint would be a leg no clearance check has seen.
                    all_sub_paths.append(sub_path)
                    return _assemble_path(
                        _route_ending_at(waypoints, i, np.asarray(sub_path[-1])),
                        all_sub_paths,
                        self._speed_bounds,
                        hold_waypoint_speeds,
                    )
            all_sub_paths.append(sub_path)
        return _assemble_path(waypoints, all_sub_paths, self._speed_bounds, hold_waypoint_speeds)

    @staticmethod
    def _reaches(sub_path: list[NDArray[np.float64]], goal: NDArray[np.float64]) -> bool:
        """Whether a sub-path of ``_rrt`` ends at its goal.

        A sub-path that reached the goal ends with the goal itself, appended
        once the connection to it was found clear. The fallback of
        ``any_valid_path`` ends at the tree's farthest node instead, which
        can lie within the reach tolerance of the goal while the connection
        to it is blocked (a wall between them), so the tolerance does not
        decide this: only the goal itself does.
        """
        return bool(
            np.allclose(np.asarray(sub_path[-1], dtype=np.float64), goal, rtol=0.0, atol=1e-3)
        )

    @staticmethod
    def pairs_are_static(waypoints: NDArray[np.float64]) -> bool:
        """Whether ``waypoint_rrt`` would keep the actor in place on every leg.

        With two or more waypoints whose legs all have speed <= 0, waypoint_rrt
        neither checks the legs nor samples: it projects the waypoints and
        stands still at each of them.  Such sets can be handled together
        (see ``static_waypoint_paths``) without touching the random draws.
        """
        return len(waypoints) >= 2 and bool(np.all(waypoints[:-1, WP.SPEED] <= 0.0))

    def static_waypoint_paths(
        self, waypoints_list: list[NDArray[np.float64]], project_waypoints: bool = True
    ) -> list[NDArray[np.float64]]:
        """``waypoint_rrt`` for waypoint sets that ``pairs_are_static``, in one launch.

        The waypoints of all the sets are projected to the terrain together
        (one launch instead of one per set; the projection of a point does
        not depend on the batch it is in), then each set becomes the path
        waypoint_rrt builds for legs of speed <= 0.  With
        ``project_waypoints`` False the sets keep their z, as in
        ``waypoint_rrt``.  An indoor solver keeps every z and, as in
        ``waypoint_rrt``, returns an empty path for a set with a waypoint
        outside the buildings.
        """
        if len(waypoints_list) == 0:
            return []
        counts = [len(w) for w in waypoints_list]
        if self._require_indoor:
            inside = self.inside_buildings(np.vstack(waypoints_list)[:, WP.XYZ])
            keep = [bool(np.all(m)) for m in np.split(inside, np.cumsum(counts)[:-1])]
        else:
            keep = [True] * len(waypoints_list)
        if not self._is_3d and project_waypoints and not self._require_indoor:
            projected = self._project_waypoints(np.vstack(waypoints_list))
            waypoints_list = np.split(projected, np.cumsum(counts)[:-1])
        return [
            (
                _assemble_path(w, [[w[i, WP.XYZ], w[i, WP.XYZ]] for i in range(len(w) - 1)])
                if ok
                else np.empty((0, w.shape[1]))
            )
            for w, ok in zip(waypoints_list, keep)
        ]

    def project_waypoints(
        self, waypoints: NDArray[np.float64], surface_z: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the waypoints projected as a 2D ``waypoint_rrt`` does, some placed already.

        Every waypoint is projected onto the terrain exactly as
        ``waypoint_rrt`` projects it; then each waypoint whose ``surface_z``
        is not NaN takes that z instead (a manual waypoint placed on a roof,
        see ``outdoor_surface``).  x and y never change.

        Args:
            waypoints: Waypoints, shape (n, 8).
            surface_z: One z per waypoint, NaN where the terrain z stands.

        Returns:
            A copy of the waypoints with the new z.
        """
        projected = self._project_waypoints(waypoints)
        placed = ~np.isnan(surface_z)
        projected[placed, WP.Z] = surface_z[placed]
        return projected

    def outdoor_surface(
        self, points: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Return the outdoor surface under each point: its z, and whether it is a building.

        One ray straight down per point, the ray of the terrain projection
        (from ``raycast_dist`` above the point, ``2 * raycast_dist`` long),
        cast against the terrain mesh and against the buildings mesh (the
        exterior walls and roofs); the higher hit wins.  A point whose x, y
        lies in a building footprint gets its roof; elsewhere, a courtyard
        included, it gets the terrain, the z the terrain projection gives.
        The terrain mesh also holds the interior floors, which lie under
        their roof, so they never win against it.

        Args:
            points: Points, shape (n, 3); only x and y decide the result, z
                places the start of the ray.

        Returns:
            (z, on_building): the surface z (NaN where the terrain is not hit:
            the point is off the map) and True where it is a building's.
        """
        z_offset = self._rrt_cfg.raycast_dist
        max_dist = self._rrt_cfg.raycast_dist * 2.0
        terrain_xyz, terrain_hit = _project_points_to_terrain(
            points=points,
            terrain_mesh_id=self._terrain_mesh_id,
            z_offset=z_offset,
            max_dist=max_dist,
            ground_offset=self._rrt_cfg.ground_offset,
        )
        building_xyz, building_hit = _project_points_to_terrain(
            points=points,
            terrain_mesh_id=self._buildings_mesh_id,
            z_offset=z_offset,
            max_dist=max_dist,
            ground_offset=self._rrt_cfg.ground_offset,
        )
        terrain_z = terrain_xyz[:, 2]
        building_z = building_xyz[:, 2]
        on_building = terrain_hit & building_hit
        on_building[on_building] = building_z[on_building] > terrain_z[on_building]
        return np.where(on_building, building_z, terrain_z), on_building

    def connected_points(
        self,
        start: NDArray[np.float64],
        points: NDArray[np.float64],
        neighbours: int = _CONNECTIVITY_NEIGHBOURS,
    ) -> NDArray[np.bool_]:
        """Which of ``points`` a chain of clear straight legs joins to ``start``.

        A nearest-neighbour graph over ``start`` and ``points`` (``neighbours``
        edges per node), every edge checked with the clearance kernel of the
        RRT legs (``path_clearance`` to the sides and above, the terrain rays
        of a 2D solver lifted by its ground clearance); the connected
        component of ``start`` is the answer.  It is conservative: a point
        that is joined is reachable by the RRT, a point that is not may still
        be (through a gap no straight leg between sampled points threads),
        which is why the callers keep a fallback.

        A 2D solver first projects ``start`` onto the terrain, as
        ``waypoint_rrt`` projects a waypoint; the points are expected on the
        surface already (the clear points of the samplers are).  A start that
        misses the terrain joins nothing.

        Args:
            start: One point, shape (3,) (x, y decide it in 2D).
            points: Candidate points, shape (n, 3).

        Returns:
            One bool per point: True where it lies in the start's component.
        """
        if len(points) == 0:
            return np.zeros(0, dtype=bool)
        start = np.asarray(start, dtype=np.float64).reshape(1, 3)
        if not self._is_3d and not self._require_indoor:
            start, hit = _project_points_to_terrain(
                points=start,
                terrain_mesh_id=self._terrain_mesh_id,
                z_offset=self._rrt_cfg.raycast_dist,
                max_dist=self._rrt_cfg.raycast_dist * 2.0,
                ground_offset=self._rrt_cfg.ground_offset,
            )
            if not hit[0]:
                return np.zeros(len(points), dtype=bool)
        nodes = np.vstack([start, np.asarray(points, dtype=np.float64)])
        k = min(neighbours + 1, len(nodes))
        _, nearest = scipy.spatial.cKDTree(nodes).query(nodes, k=k)
        nearest = np.atleast_2d(nearest)
        src = np.repeat(np.arange(len(nodes)), nearest.shape[1])
        dst = nearest.ravel()
        keep = src < dst  # each undirected edge once, no self loops
        src, dst = src[keep], dst[keep]
        if len(src) == 0:
            return np.zeros(len(points), dtype=bool)
        clear = _rrt_iteration(
            nearest_nodes=nodes[src],
            new_nodes=nodes[dst],
            total_samples=len(src),
            buildings_mesh_id=self._buildings_mesh_id,
            terrain_mesh_id=self._terrain_mesh_id,
            path_clearance=self._rrt_cfg.path_clearance,
            ground_clearance=self._ground_clearance,
            require_indoor=self._require_indoor,
            indoor_raycast_dist=self._indoor_raycast_dist,
            indoor_sample_spacing=self._indoor_sample_spacing,
        )
        graph = scipy.sparse.coo_matrix(
            (np.ones(int(clear.sum())), (src[clear], dst[clear])), shape=(len(nodes), len(nodes))
        )
        _, labels = scipy.sparse.csgraph.connected_components(graph, directed=False)
        return np.asarray(labels[1:] == labels[0], dtype=bool)

    def inside_buildings(self, points: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Whether a ray straight up from each point hits a building.

        The inside test of the outdoor point checks, alone: True for a point
        inside a closed building shell (or under an overhang).

        Args:
            points: Points, shape (n, 3).

        Returns:
            One bool per point.
        """
        if len(points) == 0:
            return np.zeros(0, dtype=bool)
        if self._require_indoor:
            points = points.copy()
            points[:, 2] += self._indoor_sample_spacing * 0.001
        inside = wp.zeros(len(points), dtype=wp.int32)
        wp.launch(
            _batch_check_inside_building_kernel,
            dim=len(points),
            inputs=[
                wp.array(points.astype(np.float32), dtype=wp.vec3),
                self._buildings_mesh_id,
                self._rrt_cfg.raycast_dist,
                self._rrt_cfg.raycast_overshoot,
                inside,
            ],
        )
        return inside.numpy() == 1

    def _project_waypoints(self, waypoints: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a copy of the waypoints with their xyz projected onto the terrain."""
        projected_xyz, hit_mask = _project_points_to_terrain(
            points=waypoints[:, WP.XYZ],
            terrain_mesh_id=self._terrain_mesh_id,
            z_offset=self._rrt_cfg.raycast_dist,
            max_dist=self._rrt_cfg.raycast_dist * 2.0,
            ground_offset=self._rrt_cfg.ground_offset,
        )
        if not np.all(hit_mask):
            raise MobilityError(
                "RRTSolver.waypoint_rrt error: "
                "One or more waypoints are outside the terrain bounds."
            )
        waypoints = waypoints.copy()
        waypoints[:, WP.XYZ] = projected_xyz
        return waypoints

    def _rrt(
        self,
        start: NDArray[np.float64],
        goal: NDArray[np.float64],
        spawn_zone: SpawnZone,
        smooth: bool = True,
        any_valid_path: bool = False,
        goal_bias: float | None = None,
    ) -> NDArray[np.float64]:
        """
        RRT pathfinding algorithm given a start and end point.

        Args:
            start: Starting point.
            goal: Ending point.
            spawn_zone: Spawn zone to use for RRT.
            smooth: Whether to smooth the path.
            any_valid_path: Whether to return any valid path.
            goal_bias: Override for goal sample bias. None uses config default.
        Returns:
            path: Numpy array of shape (N, 8) representing the found path. Empty if no path found.
        """
        capacity = self._rrt_cfg.max_iterations * self._rrt_cfg.batch_size + 1
        nodes = np.zeros((capacity, 3), dtype=np.float32)
        parent_indices = np.full(capacity, -1, dtype=np.int32)
        nodes[0] = start
        n_total_nodes = 1
        # Nearest-neighbor state: a tree over nodes[:tree_n] that is only
        # rebuilt once the buffer of newer nodes grows past _NN_DELTA_MAX;
        # in between, the delta is brute-forced and merged by min, so every
        # node is findable in the iteration after it is added. Rebuilding
        # per iteration instead is what made the solver O(n^2)-ish.
        nn_tree = scipy.spatial.cKDTree(nodes[:1])
        tree_n = 1
        for i in range(self._rrt_cfg.max_iterations):
            random_points = spawn_zone.sample(
                n_samples=self._rrt_cfg.batch_size,
            )

            effective_bias = goal_bias if goal_bias is not None else self._rrt_cfg.goal_sample_bias
            iter_bias = min(
                0.8,
                effective_bias + i / self._rrt_cfg.max_iterations * effective_bias,
            )
            num_goal_points = int(iter_bias * self._rrt_cfg.batch_size)
            goal_indices = self._rng.choice(self._rrt_cfg.batch_size, num_goal_points, replace=True)
            random_points[goal_indices] = goal.astype(np.float32)

            dists, nearest_node_indices, nn_tree, tree_n = _nearest_over_union(
                random_points, nodes, n_total_nodes, nn_tree, tree_n
            )
            dists = np.maximum(dists, 1e-6)[:, np.newaxis]
            nearest_nodes = nodes[nearest_node_indices]
            directions = (random_points - nearest_nodes) / dists
            new_nodes = nearest_nodes + directions * np.minimum(dists, self._rrt_cfg.step_size)

            num_valid_pts = self._rrt_cfg.batch_size
            if not self._is_3d:
                ref_pts = np.column_stack([new_nodes[:, 0], new_nodes[:, 1], nearest_nodes[:, 2]])
                new_nodes, hit_mask = _project_points_to_terrain(
                    points=ref_pts,
                    terrain_mesh_id=self._terrain_mesh_id,
                    z_offset=self._rrt_cfg.terrain_tolerance_height,
                    max_dist=self._rrt_cfg.terrain_tolerance_height * 2.0,
                    ground_offset=self._rrt_cfg.ground_offset,
                )
                new_nodes = new_nodes[hit_mask]
                nearest_nodes = nearest_nodes[hit_mask]
                nearest_node_indices = nearest_node_indices[hit_mask]
                num_valid_pts = len(new_nodes)

            if num_valid_pts == 0:
                continue

            clear_mask = _rrt_iteration(
                nearest_nodes=nearest_nodes,
                new_nodes=new_nodes,
                total_samples=num_valid_pts,
                buildings_mesh_id=self._buildings_mesh_id,
                terrain_mesh_id=self._terrain_mesh_id,
                path_clearance=self._rrt_cfg.path_clearance,
                ground_clearance=self._ground_clearance,
                require_indoor=self._require_indoor,
                indoor_raycast_dist=self._indoor_raycast_dist,
                indoor_sample_spacing=self._indoor_sample_spacing,
            )
            valid_indices = np.where(clear_mask)[0]
            valid_new_nodes = new_nodes[valid_indices]
            valid_parent_indices = nearest_node_indices[valid_indices]
            n_new_nodes = valid_new_nodes.shape[0]

            it_start_idx = n_total_nodes
            it_end_idx = it_start_idx + n_new_nodes

            nodes[it_start_idx:it_end_idx] = valid_new_nodes
            parent_indices[it_start_idx:it_end_idx] = valid_parent_indices

            dists_to_goal = np.linalg.norm(valid_new_nodes - goal, axis=1)
            goal_reached = dists_to_goal <= self._rrt_cfg.goal_reach_tolerance

            if self._require_indoor and np.any(goal_reached):
                candidates = np.flatnonzero(goal_reached)
                goal_reached[candidates] = _rrt_iteration(
                    nearest_nodes=valid_new_nodes[candidates],
                    new_nodes=np.repeat(goal[None, :], len(candidates), axis=0),
                    total_samples=len(candidates),
                    buildings_mesh_id=self._buildings_mesh_id,
                    terrain_mesh_id=self._terrain_mesh_id,
                    path_clearance=self._rrt_cfg.path_clearance,
                    ground_clearance=self._ground_clearance,
                    require_indoor=True,
                    indoor_raycast_dist=self._indoor_raycast_dist,
                    indoor_sample_spacing=self._indoor_sample_spacing,
                )

            if np.any(goal_reached):
                final_idx = it_start_idx + np.argmax(goal_reached)
                path = reconstruct_path(nodes, parent_indices, final_idx)
                path.append(goal.astype(np.float64))
                if smooth:
                    return self._smooth_path(path)
                return path

            n_total_nodes += n_new_nodes

        if any_valid_path:
            valid_indices = np.where(parent_indices >= 0)[0]
            if valid_indices.size == 0:
                return []
            dists_from_start = np.linalg.norm(nodes[valid_indices] - start, axis=1)
            farthest_idx = valid_indices[np.argmax(dists_from_start)]
            path = reconstruct_path(nodes, parent_indices, farthest_idx)
            if smooth:
                return self._smooth_path(path)
            return path

        return []

    def _smooth_path(self, path: list[NDArray[np.float64]]) -> list[NDArray[np.float64]]:
        """
        Smooth a path by removing unnecessary waypoints.

        Args:
            path: List of waypoints representing the path.

        Returns:
            smoothed_path: List of waypoints representing the smoothed path.
        """
        path = np.array(path)
        if len(path) <= 2:
            return path
        smoothed_path = [path[0]]
        i = 0
        while i < len(path) - 1:
            # Only check next max_skip points, not all remaining
            max_check = min(i + self._rrt_cfg.smoothing_max_skip, len(path))
            remaining_indices = np.arange(i + 1, max_check)

            if len(remaining_indices) == 0:
                break

            remaining_points = path[remaining_indices]
            num_remaining_points = len(remaining_points)
            current_point = path[i]
            starts = wp.array(
                np.column_stack(
                    (
                        np.full(num_remaining_points, current_point[0]).astype(np.float32),
                        np.full(num_remaining_points, current_point[1]).astype(np.float32),
                        np.full(num_remaining_points, current_point[2]).astype(np.float32),
                    )
                ),
                dtype=wp.vec3,
            )
            ends = wp.array(remaining_points.astype(np.float32), dtype=wp.vec3)
            is_clear = wp.zeros(num_remaining_points, dtype=wp.int32)

            wp.launch(
                _batch_check_clear_path_kernel,
                dim=num_remaining_points,
                inputs=[
                    starts,
                    ends,
                    self._buildings_mesh_id,
                    self._terrain_mesh_id,
                    self._rrt_cfg.path_clearance,
                    self._ground_clearance,
                    self._require_indoor,
                    self._indoor_raycast_dist,
                    self._indoor_sample_spacing,
                    is_clear,
                ],
            )

            clear_mask = is_clear.numpy() == 1
            if not np.any(clear_mask):
                smoothed_path.append(path[i + 1])
                i += 1
            else:
                valid_indices = np.where(clear_mask)[0]
                skip_to = valid_indices[-1]  # Furthest valid point
                smoothed_path.append(remaining_points[skip_to])
                i += skip_to + 1

        return smoothed_path

    def set_spawn_zone(self, spawn_zone: SpawnZone):
        """Set the global spawn zone for RRT sampling."""
        self._global_spawn_zone = spawn_zone

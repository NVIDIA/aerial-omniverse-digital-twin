# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terrain terraforming primitives used by TerrainBuildingHarmonizer."""

import logging

import numpy as np
import scipy.sparse

from .mesh_utils import cleanup_simple, combine_meshes

logger = logging.getLogger(__name__)


def _points_in_triangle(points_xy, tri_xy, eps=1e-9):
    """
    Check if 2D points are inside a 2D triangle using barycentric coordinates.

    Args:
        points_xy: (N, 2) array of 2D points
        tri_xy: (3, 2) array of triangle vertices
        eps: small epsilon for numerical stability

    Returns:
        (N,) boolean array indicating if each point is inside the triangle
    """
    a = tri_xy[0]
    b = tri_xy[1]
    c = tri_xy[2]
    v0 = (b - a)[None, :]
    v1 = (c - a)[None, :]
    v2 = points_xy - a[None, :]
    denom = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    denom = np.where(np.abs(denom) < eps, np.where(denom < 0, -eps, eps), denom)
    u = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / denom
    v = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / denom
    return (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)


def _dist_points_to_segment(points_xy, a_xy, b_xy):
    """
    Compute distance from 2D points to a 2D line segment.

    Args:
        points_xy: (N, 2) array of 2D points
        a_xy: (2,) start of line segment
        b_xy: (2,) end of line segment

    Returns:
        (N,) array of distances
    """
    ab = b_xy - a_xy
    ab2 = ab[0] * ab[0] + ab[1] * ab[1]
    if ab2 <= 1e-12:
        diff = points_xy - a_xy[None, :]
        return np.sqrt(np.sum(diff * diff, axis=1))
    ap = points_xy - a_xy[None, :]
    t = (ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / ab2
    t = np.clip(t, 0.0, 1.0)
    proj = a_xy[None, :] + t[:, None] * ab[None, :]
    d = points_xy - proj
    return np.sqrt(np.sum(d * d, axis=1))


_CHUNK_ELEMS = 10_000_000


def _region_candidates(Vxy, tri_xy, expand):
    """Indices of *Vxy* inside the footprint AABB expanded by *expand*."""
    min_xy = tri_xy.reshape(-1, 2).min(axis=0) - expand
    max_xy = tri_xy.reshape(-1, 2).max(axis=0) + expand
    return np.where(
        (Vxy[:, 0] >= min_xy[0]) & (Vxy[:, 0] <= max_xy[0])
        & (Vxy[:, 1] >= min_xy[1]) & (Vxy[:, 1] <= max_xy[1])
    )[0]


def _inside_any_triangle(P, tri_xy, eps=1e-9):
    """(C, 2) points vs (T, 3, 2) triangles -> (C,) inside-any mask."""
    inside_any = np.zeros(P.shape[0], dtype=bool)
    if P.shape[0] == 0 or tri_xy.shape[0] == 0:
        return inside_any
    a = tri_xy[:, 0]
    v0 = tri_xy[:, 1] - a
    v1 = tri_xy[:, 2] - a
    denom = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    denom = np.where(np.abs(denom) < eps, np.where(denom < 0, -eps, eps), denom)
    per = max(1, _CHUNK_ELEMS // P.shape[0])
    for s in range(0, tri_xy.shape[0], per):
        v2 = P[:, None, :] - a[None, s:s + per, :]
        u = ((v2[..., 0] * v1[None, s:s + per, 1]
              - v2[..., 1] * v1[None, s:s + per, 0]) / denom[None, s:s + per])
        v = ((v0[None, s:s + per, 0] * v2[..., 1]
              - v0[None, s:s + per, 1] * v2[..., 0]) / denom[None, s:s + per])
        inside_any |= ((u >= -1e-7) & (v >= -1e-7)
                       & (u + v <= 1 + 1e-7)).any(axis=1)
    return inside_any


def _dist_points_to_segments(P, a, b):
    """(C, 2) points vs (T,) segments a->b -> (C, T) distances."""
    ab = b - a
    ab2 = np.einsum("ij,ij->i", ab, ab)
    safe = np.where(ab2 <= 1e-12, 1.0, ab2)
    t = np.einsum("ctj,tj->ct", P[:, None, :] - a[None, :, :], ab) / safe
    t = np.clip(t, 0.0, 1.0)
    t = np.where(ab2[None, :] <= 1e-12, 0.0, t)
    proj = a[None, :, :] + t[..., None] * ab[None, :, :]
    d = P[:, None, :] - proj
    return np.sqrt(np.sum(d * d, axis=2))


def _near_any_triangle_edge(P, tri_xy, r):
    """(C, 2) points vs (T, 3, 2) triangles -> (C,) near-any-edge mask."""
    near_any = np.zeros(P.shape[0], dtype=bool)
    if P.shape[0] == 0 or tri_xy.shape[0] == 0:
        return near_any
    per = max(1, _CHUNK_ELEMS // (3 * P.shape[0]))
    for s in range(0, tri_xy.shape[0], per):
        t = tri_xy[s:s + per]
        d = np.minimum.reduce([
            _dist_points_to_segments(P, t[:, 0], t[:, 1]),
            _dist_points_to_segments(P, t[:, 1], t[:, 2]),
            _dist_points_to_segments(P, t[:, 2], t[:, 0]),
        ])
        near_any |= (d <= r).any(axis=1)
    return near_any


def compute_within_radius_mask_for_footprints(vertices, footprint_regions, radius):
    """
    Compute mask of vertices within radius of building footprints.
    Uses building footprint triangles from regions.

    Args:
        vertices: (N, 3) terrain vertices
        footprint_regions: List of dicts with 'triangles' key
        radius: Distance threshold in meters

    Returns:
        (N,) boolean mask where True = within radius of footprints
    """
    if radius is None or radius <= 0.0 or not footprint_regions:
        return np.zeros(vertices.shape[0], dtype=bool)

    Vxy = vertices[:, :2]
    within = np.zeros(vertices.shape[0], dtype=bool)
    r = float(radius)

    for region in footprint_regions:
        tris = region.get('triangles')
        if tris is None or len(tris) == 0:
            continue

        try:
            tri_xy = tris.reshape(-1, 3, 3)[:, :, :2]
        except Exception:
            continue

        cand_idx = _region_candidates(Vxy, tri_xy, r)
        if cand_idx.size == 0:
            continue
        P = Vxy[cand_idx]
        mask_local = (
            _inside_any_triangle(P, tri_xy)
            | _near_any_triangle_edge(P, tri_xy, r)
        )
        if mask_local.any():
            within[cand_idx[mask_local]] = True

    return within


def _split_far_faces_at_near_boundary(far_vertices, far_indices, near_vertices, near_indices, tol=0.001):
    """
    Split the far faces at the vertices the near refinement put on their edges.

    Refining the near region on its own also splits the edges it shares with
    far faces; a far face that keeps such an edge whole leaves a T-junction
    (a crack) in the merged mesh. Each far face with near-boundary vertices
    strictly inside its boundary edges is replaced by a fan around its
    centroid through its corners and those vertices, in boundary order, so
    the faces keep their plane and winding and both sides share every
    boundary vertex. Other faces are unchanged.

    Args:
        far_vertices, far_indices: far region mesh
        near_vertices, near_indices: refined near region mesh
        tol: distance under which a vertex lies on an edge (the weld
            tolerance of cleanup_simple)

    Returns:
        (vertices, indices) of the far region
    """
    from scipy.spatial import cKDTree

    far_faces = far_indices.reshape(-1, 3)
    near_faces = near_indices.reshape(-1, 3)
    if far_faces.shape[0] == 0 or near_faces.shape[0] == 0:
        return far_vertices, far_indices

    def _edges(faces):
        # (F, 3, 2): edge k of a face runs from corner k to corner k + 1.
        return np.stack([faces, np.roll(faces, -1, axis=1)], axis=2)

    def _boundary(edges):
        key = np.sort(edges.reshape(-1, 2), axis=1)
        _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        return (counts[inv.reshape(-1)] == 1).reshape(edges.shape[:2])

    near_edges = _edges(near_faces)
    near_pts = near_vertices[np.unique(near_edges[_boundary(near_edges)])]
    far_edges = _edges(far_faces)
    far_boundary = _boundary(far_edges)
    if near_pts.shape[0] == 0 or not far_boundary.any():
        return far_vertices, far_indices

    tree = cKDTree(near_pts)
    out_vertices = [far_vertices]
    n_vertices = far_vertices.shape[0]
    split = []
    fans = []
    for f in np.where(far_boundary.any(axis=1))[0]:
        ring = []
        for k in range(3):
            a, b = far_edges[f, k]
            ring.append(int(a))
            if not far_boundary[f, k]:
                continue
            pa, pb = far_vertices[a], far_vertices[b]
            ab = pb - pa
            length = float(np.linalg.norm(ab))
            if length <= 2.0 * tol:
                continue
            cand = near_pts[tree.query_ball_point(0.5 * (pa + pb), 0.5 * length + tol)]
            if cand.shape[0] == 0:
                continue
            t = (cand - pa) @ ab / (length * length)
            off = np.linalg.norm(cand - (pa + t[:, None] * ab), axis=1)
            inner = (off <= tol) & (t * length > tol) & ((1.0 - t) * length > tol)
            for p in cand[inner][np.argsort(t[inner])]:
                out_vertices.append(p[None, :])
                ring.append(n_vertices)
                n_vertices += 1
        if len(ring) == 3:
            continue
        out_vertices.append(far_vertices[far_faces[f]].mean(axis=0)[None, :])
        centre = n_vertices
        n_vertices += 1
        split.append(f)
        fans += [[centre, ring[i], ring[(i + 1) % len(ring)]] for i in range(len(ring))]

    if not split:
        return far_vertices, far_indices
    keep = np.ones(far_faces.shape[0], dtype=bool)
    keep[split] = False
    faces = np.vstack([far_faces[keep], np.asarray(fans, dtype=far_faces.dtype)])
    logger.info("Split %d far faces at %d near-boundary vertices",
                len(split), n_vertices - far_vertices.shape[0] - len(split))
    return np.vstack(out_vertices), faces.reshape(-1).astype(far_indices.dtype, copy=False)


def apply_terraforming(terrain_vertices, terrain_indices, regions, pad_radius=2.0, pre_tessellate_length=2.0,
                       adaptive_bands=False, near_radius=1.5, near_tessellation_threshold=5.0, far_tessellation_threshold=100.0):
    """
    Conform terrain to building base elevations with optional adaptive tessellation.

    Args:
        terrain_vertices: (N, 3) terrain vertex array
        terrain_indices: (M,) terrain index array
        regions: List of building footprint regions
        pad_radius: Padding around building footprints
        pre_tessellate_length: Edge length for uniform pre-refinement (0 to skip, ignored if adaptive_bands=True)
        adaptive_bands: Enable distance-based adaptive tessellation
        near_radius: Radius around buildings for fine tessellation
        near_tessellation_threshold: Edge length near buildings
        far_tessellation_threshold: Edge length far from buildings

    Returns:
        modified_vertices: (N', 3) modified terrain vertices
        modified_indices: (M',) modified terrain indices
    """
    # Adaptive bands OR uniform pre-tessellation
    if adaptive_bands:
        import tessellation_tools

        logger.info("Applying adaptive tessellation (near: %sm, far: %sm)...",
                    near_tessellation_threshold, far_tessellation_threshold)

        # Coarse tessellation first
        nav_vertices, nav_indices = tessellation_tools.tessellateMesh(
            terrain_vertices, terrain_indices, far_tessellation_threshold
        )
        logger.info("Coarse tessellation: %d triangles", nav_indices.size // 3)

        # Compute near mask around building footprints
        near_vertex_mask = compute_within_radius_mask_for_footprints(
            nav_vertices, regions, near_radius
        )

        if near_vertex_mask.any():
            logger.info("Near vertices: %d / %d",
                        int(near_vertex_mask.sum()), nav_vertices.shape[0])

            # Split faces into near/far sets
            faces = nav_indices.reshape(-1, 3)
            near_face_mask = near_vertex_mask[faces].any(axis=1)
            far_face_mask = ~near_face_mask

            indices_near = faces[near_face_mask].reshape(-1)
            indices_far = faces[far_face_mask].reshape(-1)

            logger.info("Candidate near faces: %d, far faces: %d",
                        indices_near.size // 3, indices_far.size // 3)

            # Refine near region further
            near_vertices_sub, near_indices_sub = cleanup_simple(nav_vertices, indices_near)
            near_vertices_refined, near_indices_refined = tessellation_tools.tessellateMesh(
                near_vertices_sub, near_indices_sub, near_tessellation_threshold
            )
            logger.info("Refined near region: %d triangles", near_indices_refined.size // 3)

            # Keep far region as coarse, but split the far faces at the
            # vertices the near refinement put on the edges they share, so
            # the merge leaves no T-junction on the near/far boundary.
            far_vertices_sub, far_indices_sub = cleanup_simple(nav_vertices, indices_far)
            far_vertices_sub, far_indices_sub = _split_far_faces_at_near_boundary(
                far_vertices_sub, far_indices_sub, near_vertices_refined, near_indices_refined
            )

            # Merge back
            terrain_vertices, terrain_indices = combine_meshes(
                [near_vertices_refined, far_vertices_sub], [near_indices_refined, far_indices_sub]
            )
            terrain_vertices, terrain_indices = cleanup_simple(terrain_vertices, terrain_indices)
            logger.info("Merged terrain: %d vertices, %d triangles",
                        len(terrain_vertices), terrain_indices.size // 3)
        else:
            logger.info("No vertices near footprints; keeping coarse mesh")
            terrain_vertices, terrain_indices = nav_vertices, nav_indices

    elif pre_tessellate_length and pre_tessellate_length > 0:
        # Uniform pre-refinement
        try:
            import tessellation_tools

            logger.info("Pre-tessellating terrain (edge length: %s stage units)...",
                        pre_tessellate_length)
            v_refined, i_refined = tessellation_tools.tessellateMesh(
                terrain_vertices, terrain_indices, float(pre_tessellate_length)
            )
            terrain_vertices, terrain_indices = v_refined, i_refined
            logger.info("After tessellation: %d vertices, %d triangles",
                        len(terrain_vertices), len(terrain_indices) // 3)
        except Exception as e:
            logger.warning("Pre-tessellation failed: %s", e)

    if not regions:
        return terrain_vertices, terrain_indices

    tv = terrain_vertices.copy()
    modified_count = 0

    for region in regions:
        tris = region.get('triangles')
        base_z = region.get('base_z')
        if tris is None or len(tris) == 0:
            continue

        try:
            tri_xy = tris.reshape(-1, 3, 3)[:, :, :2]
        except Exception:
            continue

        expand = float(max(pad_radius, 0.0))
        cand_idx = _region_candidates(tv[:, :2], tri_xy, expand)

        if cand_idx.size == 0:
            continue

        P = tv[cand_idx, :2]
        inside_or_near = _inside_any_triangle(P, tri_xy)
        if expand > 0.0:
            inside_or_near |= _near_any_triangle_edge(P, tri_xy, expand)

        if inside_or_near.any():
            tv[cand_idx[inside_or_near], 2] = base_z
            modified_count += inside_or_near.sum()

    logger.info("Modified %d terrain vertices across %d regions",
                modified_count, len(regions))
    return tv, terrain_indices


def compute_protected_mask(vertices, regions, pad_radius=2.0):
    """
    Compute mask of vertices that should not be smoothed (inside/near buildings).

    Args:
        vertices: (N, 3) terrain vertices
        regions: List of building footprint regions
        pad_radius: Padding around building footprints

    Returns:
        (N,) boolean mask where True = protected (don't smooth)
    """
    if not regions:
        return np.zeros(vertices.shape[0], dtype=bool)

    mask = np.zeros(vertices.shape[0], dtype=bool)
    Vxy = vertices[:, :2]

    for region in regions:
        tris = region.get('triangles')
        if tris is None or len(tris) == 0:
            continue

        try:
            tri_xy = tris.reshape(-1, 3, 3)[:, :, :2]
        except Exception:
            continue

        expand = float(max(pad_radius, 0.0))
        cand_idx = _region_candidates(Vxy, tri_xy, expand)

        if cand_idx.size == 0:
            continue

        P = Vxy[cand_idx]
        inside_or_near = _inside_any_triangle(P, tri_xy)
        if expand > 0.0:
            inside_or_near |= _near_any_triangle_edge(P, tri_xy, expand)

        if inside_or_near.any():
            mask[cand_idx[inside_or_near]] = True

    return mask


def smooth_building_base_heights(regions, merge_distance=2.0, influence_radius=100.0, sigma=30.0, iterations=4):
    """
    Smooth building base_z values using distance-weighted influence.
    Buildings very close together get merged to same height.

    Args:
        regions: List of dicts with 'triangles' and 'base_z' keys
        merge_distance: Distance (stage units) within which buildings merge to same height
        influence_radius: Maximum distance for influence (stage units)
        sigma: Gaussian falloff parameter (stage units)
        iterations: Number of smoothing iterations

    Returns:
        Modified regions list with smoothed base_z values
    """
    if not regions or len(regions) < 2:
        return regions

    centroids = []
    base_z_values = []
    for region in regions:
        tris = region.get('triangles')
        if tris is None or len(tris) == 0:
            centroids.append(None)
            base_z_values.append(region.get('base_z', 0.0))
            continue
        centroid_xy = tris.reshape(-1, 3)[:, :2].mean(axis=0)
        centroids.append(centroid_xy)
        base_z_values.append(region['base_z'])

    base_z_values = np.array(base_z_values, dtype=np.float64)
    original_base_z = base_z_values.copy()
    n = len(regions)

    sigma_sq_2 = 2.0 * sigma * sigma

    # Centroids are fixed across iterations; build the influence-radius
    # neighbour map once (planar XY distance between footprint centroids).
    from scipy.spatial import cKDTree

    valid = np.array([i for i, c in enumerate(centroids) if c is not None])
    cpts = np.array([centroids[i] for i in valid])
    tree = cKDTree(cpts)
    balls = tree.query_ball_point(cpts, r=influence_radius)
    neighbours: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for pos, i in enumerate(valid):
        js = np.array([p for p in balls[pos] if valid[p] != i], dtype=np.int64)
        if js.size:
            neighbours[i] = (valid[js], np.linalg.norm(cpts[pos] - cpts[js], axis=1))

    for iteration in range(iterations):
        new_base_z = base_z_values.copy()

        for i, (neighbor_indices, distances) in neighbours.items():

            # Check for merge group (very close neighbors)
            merge_mask = distances <= merge_distance
            if merge_mask.any():
                merge_group = neighbor_indices[merge_mask]
                merge_group = np.append(merge_group, i)
                merge_heights = base_z_values[merge_group]
                merged_height = np.mean(merge_heights)

                if iteration == 0 and len(merge_group) > 1:
                    height_range = merge_heights.max() - merge_heights.min()
                    if height_range > 5.0:
                        logger.debug("Merging %d buildings: height range %.1f -> %.1f",
                                     len(merge_group), height_range, merged_height)

                new_base_z[i] = merged_height
            else:
                # Weighted averaging by distance
                weights = np.exp(-distances * distances / sigma_sq_2)
                weights_sum = weights.sum()

                if weights_sum > 1e-10:
                    weighted_avg = np.sum(weights * base_z_values[neighbor_indices]) / weights_sum
                    # Blend with current value for stability
                    new_base_z[i] = 0.5 * base_z_values[i] + 0.5 * weighted_avg

        base_z_values = new_base_z

    # Update regions with smoothed values and compute statistics
    adjusted_regions = []
    total_change = 0.0
    max_change = 0.0
    num_significant_changes = 0

    for i, region in enumerate(regions):
        adjusted_region = region.copy()
        adjusted_region['base_z'] = float(base_z_values[i])
        adjusted_regions.append(adjusted_region)

        change = abs(base_z_values[i] - original_base_z[i])
        total_change += change
        max_change = max(max_change, change)
        if change > 1.0:
            num_significant_changes += 1

    avg_change = total_change / n if n > 0 else 0.0
    logger.info("Base height smoothing: %d iterations, %d/%d buildings changed >1 unit",
                iterations, num_significant_changes, n)
    logger.info("  Average change: %.2f units, max change: %.2f units", avg_change, max_change)
    logger.info("  Final height range: %.2f to %.2f",
                base_z_values.min(), base_z_values.max())

    return adjusted_regions


def compute_within_radius_mask(vertices, regions, radius):
    """
    Compute mask of vertices within radius of any building footprint.

    Args:
        vertices: (N, 3) terrain vertices
        regions: List of building footprint regions
        radius: Maximum distance from buildings (0 or None = all vertices)

    Returns:
        (N,) boolean mask where True = within radius
    """
    if radius is None or radius <= 0.0 or not regions:
        return np.ones(vertices.shape[0], dtype=bool)

    Vxy = vertices[:, :2]
    within = np.zeros(vertices.shape[0], dtype=bool)
    r = float(radius)

    for region in regions:
        tris = region.get('triangles')
        if tris is None or len(tris) == 0:
            continue

        try:
            tri_xy = tris.reshape(-1, 3, 3)[:, :, :2]
        except Exception:
            continue

        cand_idx = _region_candidates(Vxy, tri_xy, r)

        if cand_idx.size == 0:
            continue

        P = Vxy[cand_idx]
        near_any = _near_any_triangle_edge(P, tri_xy, r)

        if near_any.any():
            within[cand_idx[near_any]] = True

    return within


def laplacian_smooth_z(vertices, indices, protected_mask, iterations=6, lam=0.5, active_mask=None):
    """
    Apply Laplacian smoothing to terrain Z values.

    Args:
        vertices: (N, 3) terrain vertices
        indices: (M,) terrain indices
        protected_mask: (N,) boolean mask of vertices to protect from smoothing
        iterations: Number of smoothing iterations
        lam: Relaxation factor (0..1), higher = more smoothing
        active_mask: Optional (N,) boolean mask to limit smoothing region

    Returns:
        (N, 3) smoothed vertices
    """
    vertices = vertices.copy()
    num_vertices = vertices.shape[0]
    tri = np.asarray(indices).reshape(-1, 3)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    rows = np.concatenate([a, a, b, b, c, c])
    cols = np.concatenate([b, c, a, c, a, b])
    adjacency = scipy.sparse.csr_matrix(
        (np.ones(rows.size), (rows, cols)), shape=(num_vertices, num_vertices),
    )
    adjacency.data[:] = 1.0
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    has_neighbors = degree > 0
    degree[~has_neighbors] = 1.0
    averaging = scipy.sparse.diags(1.0 / degree) @ adjacency

    z = vertices[:, 2].copy()

    # Determine movable vertices
    if active_mask is None:
        movable = ~protected_mask
    else:
        movable = (~protected_mask) & active_mask
    movable = movable & has_neighbors

    movable_count = int(movable.sum())

    for _ in range(max(0, int(iterations))):
        avg = averaging @ z
        z[movable] = (1.0 - lam) * z[movable] + lam * avg[movable]

    vertices[:, 2] = z
    logger.info("Smoothed %d vertices over %d iterations", movable_count, iterations)
    return vertices

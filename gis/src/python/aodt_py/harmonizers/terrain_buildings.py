# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harmonize terrain and buildings: terraform, smooth, adjust heights."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..scene_builder import SceneBuilder

logger = logging.getLogger(__name__)

# Median |surveyed base − terrain| above which grounding logs a WARNING:
# the DEM and the building source disagree (typically the SRTM/Terrarium
# rooftop bias in dense cities).
GROUNDING_DISAGREEMENT_WARN_M = 3.0

# Terrain spread (max - min over the four footprint box corners) above
# which grounding logs a WARNING naming the building: the base is set at
# the lowest terrain under the footprint, so on such a footprint the
# uphill part of the base is buried in the terrain.
GROUNDING_SPREAD_WARN_M = 0.5

# Buildings named individually in that WARNING; the rest are counted.
GROUNDING_SPREAD_MAX_NAMED = 20


class TerrainBuildingHarmonizer:
    """Ground buildings onto terrain; optionally terraform and smooth."""

    requires = ("terrain", "buildings")

    def run(self, scene: "SceneBuilder", **config) -> None:
        """Apply this harmonizer to *scene* in place."""
        terraform = config.get("terraform", False)
        ground = config.get("ground_buildings", "auto")

        # "auto" and "always" ground every building; "never" is the opt-out.
        if ground != "never" and scene.buildings is not None:
            _ground_buildings(scene)
        elif ground == "never":
            logger.info("Building grounding skipped (ground_buildings=never)")

        if terraform and scene.terrain is not None and not scene.terrain.is_empty:
            _terraform(scene, config, ground)


def footprint_probe_xy(
    vertices: np.ndarray, indices: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(corners (4, 2), probe (P, 2))`` for grounding a building.

    *probe* holds the XY points where the terrain is sampled under the
    base footprint: the vertices and the triangle centroids of the bottom
    cap (convex hull of the XY projection when the mesh has none). Roof
    overhangs and upper-floor setbacks are not part of the footprint.
    *corners* are the corners of the footprint's XY box, used only to
    measure the terrain spread.
    """
    from ..footprints import footprint_triangles

    fp_tris, _ = footprint_triangles(vertices, indices)
    if fp_tris.shape[0] > 0:
        fp_xy = fp_tris[:, :, :2]
        probe = np.unique(
            np.vstack([fp_xy.reshape(-1, 2), fp_xy.mean(axis=1)]), axis=0,
        )
    else:
        probe = np.unique(
            np.asarray(vertices, dtype=np.float64)[:, :2], axis=0,
        )
    xy_min = probe.min(axis=0)
    xy_max = probe.max(axis=0)
    corners = np.array(
        [
            [xy_min[0], xy_min[1]],
            [xy_max[0], xy_min[1]],
            [xy_max[0], xy_max[1]],
            [xy_min[0], xy_max[1]],
        ],
        dtype=np.float64,
    )
    return corners, probe


def lowest_terrain_under_footprint(
    sampler, vertices: np.ndarray, indices: np.ndarray | None,
) -> tuple[float, float]:
    """Return ``(height, spread)``: the lowest terrain height under the
    base footprint of a building and the terrain spread (max - min) over
    its footprint box corners.

    This is the grounding rule: the base goes to *height*, so no part of
    it floats above the ground (on a slope the uphill side is buried, as
    a real building is). The accuracy check uses the same function.
    """
    corners, probe = footprint_probe_xy(vertices, indices)
    sampled = sampler.sample(np.vstack([corners, probe]))
    return (
        float(sampled[4:].min()),
        float(sampled[:4].max() - sampled[:4].min()),
    )


def _ground_buildings(scene: "SceneBuilder") -> None:
    """Offset each building so its base sits at Z=0 (flat) or at the lowest terrain
    height under its footprint."""
    if scene.buildings is None:
        return

    from ..terrain_sampler import TerrainSampler

    has_terrain = (
        scene.terrain is not None
        and not scene.terrain.is_empty
        and scene.terrain.indices.size >= 3
    )

    sampler = (
        TerrainSampler(scene.terrain.vertices, scene.terrain.indices)
        if has_terrain else None
    )

    z_offs: list[float] = []
    spread_names: list[str] = []
    spread_values: list[float] = []
    for b in scene.buildings:
        if b.vertices.size == 0:
            # No geometry (e.g. a CityGML building with attributes only):
            # nothing to place, and no footprint to sample the terrain under.
            continue
        if sampler is not None:
            th, spread = lowest_terrain_under_footprint(
                sampler, b.vertices, b.indices
            )
            if spread > GROUNDING_SPREAD_WARN_M:
                spread_names.append(b.name)
                spread_values.append(spread)
            z_off = b.lower[2] - th
            z_offs.append(z_off)
        else:
            z_off = b.lower[2]

        b.vertices[:, 2] -= z_off

    if spread_names:
        _warn_terrain_spread(spread_names, spread_values, len(scene.buildings))

    # The base-vs-terrain offset is only meaningful for sources with absolute
    # heights (GML, USD); extruded footprints (OSM) start at z=0 by construction.
    if z_offs and scene.buildings.heights_absolute:
        z_arr = np.asarray(z_offs)
        med = float(np.median(z_arr))
        p90 = float(np.percentile(np.abs(z_arr), 90))
        if abs(med) > GROUNDING_DISAGREEMENT_WARN_M:
            logger.warning(
                "Grounded %d buildings onto terrain: surveyed bases sit median "
                "%+.1f m relative to the terrain (p90 |Δ| %.1f m). The DEM and "
                "the building source disagree — for SRTM-derived DEMs (Terrarium "
                "outside national DTM coverage) this is the rooftop bias; "
                "absolute building elevations are shifted by that amount.",
                len(z_offs), med, p90,
            )
        else:
            logger.info(
                "Grounded %d buildings onto terrain (source bases vs terrain: "
                "median %+.1f m, p90 |Δ| %.1f m)",
                len(z_offs), med, p90,
            )
    else:
        logger.info("Grounded %d buildings onto %s", len(scene.buildings),
                    "terrain" if z_offs else "z=0")


def _warn_terrain_spread(
    names: list[str], spreads: list[float], n_buildings: int,
) -> None:
    """Log the buildings whose footprint box spans more terrain relief than
    :data:`GROUNDING_SPREAD_WARN_M`: one WARNING per building up to
    :data:`GROUNDING_SPREAD_MAX_NAMED`, then one summary WARNING."""
    order = np.argsort(np.asarray(spreads))[::-1]
    for i in order[:GROUNDING_SPREAD_MAX_NAMED]:
        logger.warning(
            "Building %s: terrain under its footprint box spans %.2f m "
            "(corners max - min); its base is grounded at the lowest "
            "terrain under the footprint, so the uphill part is buried",
            names[i], spreads[i],
        )
    rest = [names[i] for i in order[GROUNDING_SPREAD_MAX_NAMED:]]
    logger.warning(
        "Grounding: %d of %d buildings have a footprint terrain spread "
        "above %.1f m (max %.2f m)%s",
        len(names), n_buildings, GROUNDING_SPREAD_WARN_M,
        float(np.max(spreads)),
        f"; {len(rest)} not named above (DEBUG lists them)" if rest else "",
    )
    if rest:
        logger.debug("Grounding: further buildings with spread: %s",
                     ", ".join(rest))


def _reduce_base_height(t_z: np.ndarray, method: str) -> float:
    if method == "min":
        return float(np.min(t_z))
    if method == "max":
        return float(np.max(t_z))
    if method == "top10":
        return float(np.percentile(t_z, 90))
    if method == "bottom10":
        return float(np.percentile(t_z, 10))
    return float(np.mean(t_z))


def _extract_footprints(scene: "SceneBuilder", terrain_vertices, indices=None, method="max"):
    """Extract building footprints and base heights from in-memory data."""
    from ..footprints import footprint_triangles
    from ..terrain_sampler import TerrainSampler

    regions = []
    n_buildings = 0
    n_fallback = 0
    sampler = None
    for b in scene.buildings:
        try:
            n_buildings += 1
            fp_tris, used_fallback = footprint_triangles(b.vertices, b.indices)
            n_fallback += int(used_fallback)
            if fp_tris.size == 0:
                continue

            min_z = float(b.vertices[:, 2].min())
            fp_xy = fp_tris.reshape(-1, 3)[:, :2]
            min_xy = fp_xy.min(axis=0)
            max_xy = fp_xy.max(axis=0)

            t_xy = terrain_vertices[:, :2]
            mask = (
                (t_xy[:, 0] >= min_xy[0]) & (t_xy[:, 0] <= max_xy[0])
                & (t_xy[:, 1] >= min_xy[1]) & (t_xy[:, 1] <= max_xy[1])
            )
            t_z = terrain_vertices[mask, 2]

            if t_z.size > 0:
                base_z = _reduce_base_height(t_z, method)
            else:
                if sampler is None:
                    sampler = (
                        TerrainSampler(terrain_vertices, indices)
                        if terrain_vertices is not None
                        and len(terrain_vertices) > 0
                        and indices is not None
                        and len(indices) > 0
                        else False
                    )
                if sampler:
                    fp_verts = fp_tris.reshape(-1, 3)[:, :2]
                    centroid = fp_verts.mean(axis=0, keepdims=True)
                    samples = sampler.sample(np.vstack([fp_verts, centroid]))
                    base_z = _reduce_base_height(samples, method)
                else:
                    base_z = min_z

            regions.append({
                "name": b.name,
                "triangles": fp_tris,
                "base_z": base_z,
                "original_min_z": min_z,
            })
        except Exception as e:
            logger.warning("Could not extract footprint for %s: %s", b.name, e)

    if n_fallback:
        logger.info(
            "%d/%d buildings had no bottom cap; used convex hull",
            n_fallback, n_buildings,
        )

    return regions


def _terraform(scene: "SceneBuilder", config: dict, ground: str) -> None:
    """Conform terrain to building base elevations and smooth."""
    from ..terraform_terrain import (
        apply_terraforming,
        compute_protected_mask,
        compute_within_radius_mask,
        laplacian_smooth_z,
        smooth_building_base_heights,
    )

    use_unclipped = (
        scene.terrain_unclipped is not None
        and not scene.terrain_unclipped.is_empty
        and scene.terrain_clip_box is not None
    )
    terrain = scene.terrain_unclipped if use_unclipped else scene.terrain

    pad_radius = config.get("pad_radius", 8.0)
    pre_tess = config.get("pre_tessellation_length", 4.0)
    smooth = config.get("terraform_smooth", False)
    smooth_iters = config.get("terraform_smooth_iters", 8)
    smooth_lam = config.get("terraform_smooth_lambda", 0.6)
    smooth_radius = config.get("terraform_smooth_radius", 0.0)
    base_method = config.get("building_base_method", "max")
    merge_dist = config.get("base_merge_distance", 175.0)
    influence_radius = config.get("base_influence_radius", 140.0)
    influence_sigma = config.get("base_influence_sigma", 80.0)
    base_smooth_iters = config.get("base_smooth_iters", 1)
    pre_smooth = config.get("pre_smooth_terrain", True)
    pre_smooth_iters_val = config.get("pre_smooth_iters", 2)
    pre_smooth_lam = config.get("pre_smooth_lambda", 0.5)
    adaptive_bands = config.get("adaptive_bands", False)
    near_radius = config.get("near_radius", 1.5)
    near_tessellation_threshold = config.get("near_tessellation_threshold", 5.0)
    far_tessellation_threshold = config.get("far_tessellation_threshold", 100.0)

    tv = terrain.vertices
    ti = terrain.indices
    original_tv = tv.copy()
    original_ti = ti.copy()

    # Pre-smooth a copy used only to sample building base heights. The
    # terrain mesh that is later terraformed is left unsmoothed here.
    tv_sampling = tv
    if pre_smooth and pre_smooth_iters_val > 0:
        logger.info("Pre-smoothing terrain")
        no_prot = np.zeros(tv.shape[0], dtype=bool)
        all_active = np.ones(tv.shape[0], dtype=bool)
        tv_sampling = laplacian_smooth_z(
            tv, ti, no_prot,
            iterations=pre_smooth_iters_val, lam=pre_smooth_lam,
            active_mask=all_active,
        )

    regions = _extract_footprints(scene, tv_sampling, ti, method=base_method)
    logger.info("Extracted %d building footprints", len(regions))

    if not regions:
        terrain.vertices = tv
        return

    regions = smooth_building_base_heights(
        regions,
        merge_distance=merge_dist,
        influence_radius=influence_radius,
        sigma=influence_sigma,
        iterations=base_smooth_iters,
    )

    tv, ti = apply_terraforming(
        tv, ti, regions,
        pad_radius=pad_radius,
        pre_tessellate_length=pre_tess,
        adaptive_bands=adaptive_bands,
        near_radius=near_radius,
        near_tessellation_threshold=near_tessellation_threshold,
        far_tessellation_threshold=far_tessellation_threshold,
    )

    if smooth:
        protected = compute_protected_mask(tv, regions, pad_radius=pad_radius)
        active = compute_within_radius_mask(tv, regions, radius=smooth_radius)
        tv = laplacian_smooth_z(
            tv, ti, protected,
            iterations=smooth_iters, lam=smooth_lam,
            active_mask=active,
        )

    if tv.size == 0 or ti.size == 0:
        logger.warning(
            "Terraforming produced empty terrain mesh; restoring original imported terrain."
        )
        terrain.vertices = original_tv
        terrain.indices = original_ti
    else:
        terrain.vertices = tv
        terrain.indices = ti

    if use_unclipped:
        from ..normalizer import clip_terrain_to_box
        scene.terrain = clip_terrain_to_box(
            scene.terrain_unclipped, scene.terrain_clip_box,
        )

    if ground == "never":
        logger.info(
            "Terraformed terrain; building Z left unchanged "
            "(ground_buildings=never)"
        )
        return

    # Adjust building Z to match terraformed terrain
    name_to_region = {r["name"]: r for r in regions if r.get("name")}
    adjusted = 0
    for b in scene.buildings:
        region = name_to_region.get(b.name)
        if region is None:
            continue
        delta = region.get("base_z", 0) - region.get("original_min_z", 0)
        if abs(delta) > 0.001:
            b.vertices[:, 2] += delta
            adjusted += 1

    logger.info("Terraformed terrain, adjusted %d buildings", adjusted)

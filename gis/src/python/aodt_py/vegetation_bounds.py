# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Filter vegetation instances to a WGS-84 scene bounding box."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from .scene_data import InstanceLayer

if TYPE_CHECKING:
    from .scene_builder import SceneBuilder

logger = logging.getLogger(__name__)

BoundsWgs84 = tuple[float, float, float, float]


def normalize_bounds_wgs84(bounds: BoundsWgs84) -> BoundsWgs84:
    """Return ``(minLon, minLat, maxLon, maxLat)`` with each axis ordered."""
    min_lon, min_lat, max_lon, max_lat = bounds
    if min_lon > max_lon:
        min_lon, max_lon = max_lon, min_lon
    if min_lat > max_lat:
        min_lat, max_lat = max_lat, min_lat
    return (min_lon, min_lat, max_lon, max_lat)


def resolve_vegetation_bounds_wgs84(
    scene: "SceneBuilder",
    explicit: BoundsWgs84 | None = None,
) -> BoundsWgs84 | None:
    """Return ``(minLon, minLat, maxLon, maxLat)`` for vegetation clipping."""
    if explicit is not None:
        return normalize_bounds_wgs84(explicit)
    if scene._download_extent is not None:
        return normalize_bounds_wgs84(scene._download_extent)
    if scene.buildings is not None and len(scene.buildings) > 0:
        try:
            return normalize_bounds_wgs84(scene.building_bounds_geographic())
        except ValueError as exc:
            logger.debug("Could not derive vegetation bounds from buildings: %s", exc)
    return None


def filter_vegetation_to_bounds(
    layer: InstanceLayer,
    bounds: BoundsWgs84,
) -> int:
    """Drop instances outside *bounds* (WGS-84). Returns the removed count."""
    if layer.is_empty:
        return 0

    min_lon, min_lat, max_lon, max_lat = normalize_bounds_wgs84(bounds)
    lons = layer.positions_geo[:, 0]
    lats = layer.positions_geo[:, 1]

    mask = (
        (lons >= min_lon) & (lons <= max_lon)
        & (lats >= min_lat) & (lats <= max_lat)
    )
    removed = int((~mask).sum())
    if removed == 0:
        return 0

    _apply_vegetation_mask(layer, mask)
    return removed


def _subset_instance_layer(layer: InstanceLayer, mask: np.ndarray) -> InstanceLayer:
    """Return a new :class:`InstanceLayer` with only instances where *mask* is True."""
    return InstanceLayer(
        positions_geo=layer.positions_geo[mask],
        usd_path=layer.usd_path,
        positions_local=(
            layer.positions_local[mask] if layer.positions_local is not None else None
        ),
        scales=layer.scales[mask] if layer.scales is not None else None,
        orientations=(
            layer.orientations[mask] if layer.orientations is not None else None
        ),
        global_surface_hash=(
            layer.global_surface_hash[mask]
            if layer.global_surface_hash is not None else None
        ),
        prototype=layer.prototype,
        frame=layer.frame,
        source_crs=layer.source_crs,
        vertical_crs=layer.vertical_crs,
        attributes={key: values[mask] for key, values in layer.attributes.items()},
    )


def _apply_vegetation_mask(layer: InstanceLayer, mask: np.ndarray) -> None:
    """Keep only instances where *mask* is True, mutating *layer* in place."""
    sub = _subset_instance_layer(layer, mask)
    layer.positions_geo = sub.positions_geo
    layer.positions_local = sub.positions_local
    layer.scales = sub.scales
    layer.orientations = sub.orientations
    layer.global_surface_hash = sub.global_surface_hash
    layer.attributes = sub.attributes

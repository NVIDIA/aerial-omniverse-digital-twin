# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export vegetation data from a SceneBuilder to AODT GeoJSON.

Notes on units
--------------
All linear values in the per-feature ``properties`` block (``x``, ``y``, ``z``,
and ``elevation_meters``) are emitted in **scene units**, not metres.  The
top-level ``meters_per_unit`` and ``metadata.scene_units`` fields declare what
a scene unit means (e.g. ``0.01`` -> centimetres). ``elevation_meters`` is
the property name consumed by ``aodt.stage.gis_reader``; its value is still
in scene units when ``meters_per_unit != 1.0``.

Prototype prim names
--------------------
The producer side of the pipeline tends to use snake_case identifiers for
prototypes (e.g. ``street_tree``).  The downstream USD/AODT convention is
CamelCase prim names (e.g. ``StreetTree``).  This exporter normalises the
prototype name once and uses the same exact string for both
``metadata.templates[].prototype_prim_name`` and every feature's
``properties.prototype_prim``; an explicit invariant check guards against
regressions.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..scene_builder import SceneBuilder

logger = logging.getLogger(__name__)


def _to_prim_name(name: str) -> str:
    """Normalise a snake_case identifier to CamelCase USD prim name.

    e.g. ``"street_tree"`` -> ``"StreetTree"``.  If the input is already
    CamelCase (no underscores), it is returned with its first letter
    capitalised.
    """
    return "".join(part[:1].upper() + part[1:] for part in name.split("_") if part)


def _linear_unit_label(meters_per_unit: float) -> str:
    """Best-effort human-readable label for ``meters_per_unit``."""
    if abs(meters_per_unit - 1.0) < 1e-9:
        return "meters"
    if abs(meters_per_unit - 0.01) < 1e-9:
        return "centimeters"
    return f"{meters_per_unit} meters"


def export_vegetation_geojson(scene: "SceneBuilder", path: str) -> None:
    """Write vegetation instances as an AODT-enriched GeoJSON file.

    Reads from ``scene.vegetation`` (a ``VegetationLayer``) and
    ``scene.frame`` (georef metadata).  Must be called after
    ``normalize()`` and ``compute_global_hashes()``.
    """
    veg = scene.vegetation
    if veg is None or veg.is_empty:
        logger.warning("No vegetation data to export — skipping GeoJSON")
        return

    if veg.positions_local is None:
        logger.warning("Vegetation has no local positions — call normalize() first")
        return

    frame = scene.frame
    n = veg.count

    lon_lat = _compute_geographic_positions(veg, frame)

    mpu = scene.meters_per_unit
    scaler = 1.0 / mpu

    proto = veg.prototype
    raw_proto_name = proto.name if proto else "unknown"
    prim_name = _to_prim_name(raw_proto_name)
    obj_type = veg.object_type

    features = []
    for i in range(n):
        lon, lat = float(lon_lat[i, 0]), float(lon_lat[i, 1])
        local = veg.positions_local[i]
        x_scene = float(local[0]) * scaler
        y_scene = float(local[1]) * scaler
        z_scene = float(local[2]) * scaler

        props: dict = {
            "instancer_id": f"{prim_name}Instancer",
            "object_type": obj_type,
            "instance_type": "point_instancer",
            "index": i,
            "lat": lat,
            "lon": lon,
            "x": x_scene,
            "y": y_scene,
            "z": z_scene,
            "elevation_meters": z_scene,
            "prototype_prim": prim_name,
            "placement_method": "point_instancer",
        }

        # Consumers require scale_3d and orientation on every feature. A source
        # without them (e.g. point GeoJSON) gets the same identity scale and
        # zero rotation the USD instancer uses when those attributes are unset.
        scale = [1.0, 1.0, 1.0]
        if veg.scales is not None and i < len(veg.scales):
            components = [float(v) for v in veg.scales[i]]
            if all(np.isfinite(components)):
                scale = components
        props["scale_3d"] = scale

        orientation = 0.0
        if veg.orientations is not None and i < len(veg.orientations):
            orientation = float(veg.orientations[i])
        props["orientation"] = orientation if np.isfinite(orientation) else 0.0

        if veg.global_surface_hash is not None and i < len(veg.global_surface_hash):
            props["GlobalSurfaceHash"] = str(int(veg.global_surface_hash[i]))

        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [lon, lat, z_scene],
            },
            "properties": props,
        })

    out = Path(path)
    templates: list[dict] = []
    if proto is not None:
        try:
            asset_rel = str(Path(proto.path).relative_to(out.parent))
        except ValueError:
            asset_rel = str(Path(proto.path).name)
        templates.append({
            "prototype_prim_name": prim_name,
            "prototype_asset_path": asset_rel,
            "trunk_radius_meters": round(proto.trunk_radius_m, 3),
            "trunk_height_meters": round(proto.trunk_height_m, 3),
            "canopy_radius_meters": round(proto.canopy_radius_m, 3),
            "canopy_height_meters": round(proto.canopy_height_m, 3),
            "total_height_meters": round(proto.total_height_m, 3),
        })

    _check_prim_name_invariant(templates, features)

    metadata = _build_metadata(
        scene=scene,
        frame=frame,
        mpu=mpu,
        total_trees=n,
        templates=templates,
    )

    geojson: dict = {
        "type": "FeatureCollection",
        "crs": {
            "type": "name",
            "properties": {"name": "EPSG:4326"},
        },
        "meters_per_unit": mpu,
        "metadata": metadata,
        "features": features,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(geojson, f, indent=2)
    logger.info("Exported vegetation GeoJSON: %s (%d trees)", path, n)


def _build_metadata(
    *,
    scene: "SceneBuilder",
    frame,
    mpu: float,
    total_trees: int,
    templates: list[dict],
) -> dict:
    """Assemble the top-level ``metadata`` block for the GeoJSON file."""
    metadata: dict = {
        "export_timestamp": datetime.now(timezone.utc).isoformat(),
        "export_source": "AODT GIS Pipeline",
        "total_trees": total_trees,
    }

    if frame is not None:
        if frame.scene_crs is not None:
            metadata["source_crs"] = frame.scene_crs
        if frame.anchor_lat is not None and frame.anchor_lon is not None:
            metadata["scene_center"] = {
                "latitude": float(frame.anchor_lat),
                "longitude": float(frame.anchor_lon),
            }
        if frame.vertical_datum:
            metadata["vertical_datum"] = frame.vertical_datum

    metadata["scene_units"] = {
        "meters_per_unit": mpu,
        "linear_unit": _linear_unit_label(mpu),
    }
    metadata["coordinate_system"] = {
        "description": "Scene coordinate system: X=East, Y=North, Z=Up",
        "x_axis": "East-West (positive = East)",
        "y_axis": "North-South (positive = North)",
        "z_axis": "Elevation (positive = Up)",
    }
    metadata["orientation"] = {
        "description": (
            "Z-axis rotation in degrees (0-360), measured counter-clockwise from above"
        ),
        "units": "degrees",
        "reference": (
            "0\u00b0 = East (+X), 90\u00b0 = North (+Y), "
            "180\u00b0 = West (-X), 270\u00b0 = South (-Y)"
        ),
    }
    metadata["templates"] = templates
    return metadata


def _check_prim_name_invariant(
    templates: list[dict], features: list[dict]
) -> None:
    """Raise if any feature's ``prototype_prim`` is not a known template name.

    The consumer uses ``properties.prototype_prim`` as a key into the templates
    map (``prototype_prim_name``); a mismatch causes import to fail with a
    ``KeyError``.  Catching it at export time gives a far more useful error.
    """
    if not templates:
        return
    template_names = {t["prototype_prim_name"] for t in templates}
    for f in features:
        ppr = f["properties"].get("prototype_prim")
        if ppr not in template_names:
            raise ValueError(
                f"GeoJSON invariant broken: feature prototype_prim={ppr!r} "
                f"is not present in template prototype_prim_name set "
                f"{sorted(template_names)!r}"
            )


def _compute_geographic_positions(veg, frame) -> np.ndarray:
    """Return (N, 2) array of [lon, lat] for each vegetation instance."""
    if veg.positions_geo is not None and len(veg.positions_geo) == veg.count:
        return veg.positions_geo

    if frame is None or frame.scene_crs is None:
        raise ValueError(
            "Cannot compute geographic positions: no SceneFrame or CRS available"
        )

    result = np.empty((veg.count, 2), dtype=np.float64)
    for i in range(veg.count):
        lat, lon = frame.ov2geo(
            float(veg.positions_local[i, 0]),
            float(veg.positions_local[i, 1]),
        )
        result[i] = [lon, lat]
    return result

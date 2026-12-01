# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data classes for scene layers and metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class LayerFrame(str, Enum):
    """Coordinate frame a layer's vertices/positions are expressed in."""

    SOURCE = "source"   # absolute coordinates in the layer's own source_crs
    SCENE = "scene"     # absolute coordinates in frame.scene_crs
    LOCAL = "local"     # anchor-local: (0,0) == (frame.anchor_lat, frame.anchor_lon) in scene_crs


@dataclass
class TerrainMesh:
    """Triangle mesh for a terrain layer in scene or source coordinates."""

    vertices: np.ndarray  # (N, 3) float64
    indices: np.ndarray   # (M,) uint32
    frame: LayerFrame = LayerFrame.SOURCE
    source_crs: str | None = None      # canonical string from crs.normalize_crs
    vertical_crs: str | None = None    # "EPSG:<vertical code>" | "ellipsoid" | None
    synthetic: bool = False            # True for the placeholder flat plane generated when no terrain was imported

    @property
    def vertex_count(self) -> int:
        """Number of vertices in the mesh."""
        return self.vertices.shape[0]

    @property
    def triangle_count(self) -> int:
        """Number of triangles in the mesh."""
        return self.indices.shape[0] // 3

    @property
    def is_empty(self) -> bool:
        """True when the mesh has no vertices or no indices."""
        return self.vertices.size == 0 or self.indices.size == 0

    @property
    def bounds_lower(self) -> np.ndarray:
        """Axis-aligned minimum corner of the vertex AABB."""
        return self.vertices.min(axis=0)

    @property
    def bounds_upper(self) -> np.ndarray:
        """Axis-aligned maximum corner of the vertex AABB."""
        return self.vertices.max(axis=0)


@dataclass
class BuildingMesh:
    """Triangle mesh and optional textures for a single building."""

    name: str
    vertices: np.ndarray        # (N, 3) float64
    indices: np.ndarray          # (M,) uint32
    surface_tags: Optional[np.ndarray] = None
    material_tags: Optional[np.ndarray] = None
    textures: Optional[list] = None
    polygon_uv: Optional[np.ndarray] = None
    polygon_index: Optional[np.ndarray] = None
    texture_index: Optional[np.ndarray] = None
    global_surface_hash: Optional[np.ndarray] = None  # per-face uint64
    # Export-contract outcome (set by shell_gate): status, repaired, residual
    contract: Optional[dict] = None
    # Pre-z-slice snapshot for texture export (set by build_interiors)
    _tex_vertices: Optional[np.ndarray] = None
    _tex_indices: Optional[np.ndarray] = None
    _tex_uv: Optional[np.ndarray] = None
    _tex_texture_index: Optional[np.ndarray] = None

    def _empty_bounds_default(self) -> np.ndarray:
        """Return a zero AABB corner matching the vertex column count."""
        cols = self.vertices.shape[1] if self.vertices.ndim >= 2 else 0
        return np.zeros(cols, dtype=np.float64)

    @property
    def lower(self) -> np.ndarray:
        """Axis-aligned minimum corner, or zeros if the mesh is empty."""
        if self.vertices.size == 0 or self.vertices.shape[0] == 0:
            return self._empty_bounds_default()
        return self.vertices.min(axis=0)

    @property
    def upper(self) -> np.ndarray:
        """Axis-aligned maximum corner, or zeros if the mesh is empty."""
        if self.vertices.size == 0 or self.vertices.shape[0] == 0:
            return self._empty_bounds_default()
        return self.vertices.max(axis=0)


@dataclass
class BuildingCollection:
    """Named collection of :class:`BuildingMesh` objects."""

    buildings: dict[str, BuildingMesh] = field(default_factory=dict)
    frame: LayerFrame = LayerFrame.SOURCE
    source_crs: str | None = None      # canonical string from crs.normalize_crs
    vertical_crs: str | None = None    # "EPSG:<vertical code>" | "ellipsoid" | None
    heights_absolute: bool = True      # False for extruded footprints (OSM); gates the base-vs-terrain disagreement warning

    def __len__(self) -> int:
        return len(self.buildings)

    def __iter__(self):
        return iter(self.buildings.values())

    def __getitem__(self, name: str) -> BuildingMesh:
        return self.buildings[name]

    def add(self, building: BuildingMesh) -> None:
        """Insert or replace a building keyed by ``building.name``."""
        self.buildings[building.name] = building

    @property
    def names(self) -> list[str]:
        """Building names currently in the collection."""
        return list(self.buildings.keys())

    @property
    def bounds_lower(self) -> np.ndarray:
        """Union AABB minimum across all buildings."""
        if not self.buildings:
            raise ValueError("Cannot compute bounds: no buildings in BuildingCollection")
        lowers = np.array([b.lower for b in self.buildings.values()])
        return lowers.min(axis=0)

    @property
    def bounds_upper(self) -> np.ndarray:
        """Union AABB maximum across all buildings."""
        if not self.buildings:
            raise ValueError("Cannot compute bounds: no buildings in BuildingCollection")
        uppers = np.array([b.upper for b in self.buildings.values()])
        return uppers.max(axis=0)


@dataclass
class InteriorMesh:
    """Triangle mesh for a generated building interior volume."""

    name: str
    vertices: np.ndarray   # (N, 3) float64
    indices: np.ndarray    # (M,) uint32

    @property
    def vertex_count(self) -> int:
        """Number of vertices in the interior mesh."""
        return self.vertices.shape[0]

    @property
    def triangle_count(self) -> int:
        """Number of triangles in the interior mesh."""
        return self.indices.shape[0] // 3

    @property
    def is_empty(self) -> bool:
        """True when the interior mesh has no vertices or no indices."""
        return self.vertices.size == 0 or self.indices.size == 0


@dataclass
class GroundPatchMesh:
    """Copy of the terrain inside one building's footprint, lifted above it.

    Built by ``generators.ground_patches`` from the terrain triangles under
    the footprint; the terrain mesh itself is never changed.
    """

    name: str              # the building's name
    vertices: np.ndarray   # (N, 3) float64
    indices: np.ndarray    # (M,) uint32

    @property
    def triangle_count(self) -> int:
        """Number of triangles in the patch."""
        return self.indices.shape[0] // 3

    @property
    def is_empty(self) -> bool:
        """True when the patch has no vertices or no indices."""
        return self.vertices.size == 0 or self.indices.size == 0


@dataclass
class MobilityMesh:
    """Triangle mesh used as the mobility domain (exterior vs interior faces)."""

    vertices: np.ndarray      # (N, 3) float64
    indices: np.ndarray       # (M,) uint32
    mobility_type: np.ndarray  # per-face type: 0=exterior, 1=interior


@dataclass
class Prototype:
    """Reusable instancable asset with geometric metrics.

    Use ``Prototype.from_usda(...)`` to auto-compute metrics from the asset
    geometry.
    """
    name: str
    path: str
    total_height_m: float
    total_width_m: float           # full diameter (2 * max horizontal extent)
    ground_offset_m: float         # distance from origin to base
    object_type: str
    trunk_radius_m: float = 0.0
    trunk_height_m: float = 0.0
    canopy_radius_m: float = 0.0
    canopy_height_m: float = 0.0

    @classmethod
    def from_usda(
        cls,
        name: str,
        path: str,
        object_type: str,
    ) -> "Prototype":
        """Open a USDA file and derive geometric metrics from its meshes."""
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(path))
        if not stage:
            raise RuntimeError(f"Cannot open prototype USDA: {path}")

        mpu = float(UsdGeom.GetStageMetersPerUnit(stage))

        z_vals: list[float] = []
        xy_dists: list[float] = []

        trunk_z: list[float] = []
        trunk_xy: list[float] = []
        canopy_z: list[float] = []
        canopy_xy: list[float] = []

        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            vis = mesh.ComputeVisibility(Usd.TimeCode.Default())
            if vis == UsdGeom.Tokens.invisible:
                continue
            pts = mesh.GetPointsAttr().Get()
            if not pts:
                continue
            arr = np.array(pts, dtype=np.float64)
            z_vals.extend(arr[:, 2].tolist())
            xy_dists.extend(np.sqrt(arr[:, 0] ** 2 + arr[:, 1] ** 2).tolist())

            prim_name = prim.GetName().lower()
            if "trunk" in prim_name:
                trunk_z.extend(arr[:, 2].tolist())
                trunk_xy.extend(np.sqrt(arr[:, 0] ** 2 + arr[:, 1] ** 2).tolist())
            elif "canopy" in prim_name:
                canopy_z.extend(arr[:, 2].tolist())
                canopy_xy.extend(np.sqrt(arr[:, 0] ** 2 + arr[:, 1] ** 2).tolist())

        if not z_vals:
            return cls(
                name=name, path=str(path), object_type=object_type,
                total_height_m=0.0, total_width_m=0.0, ground_offset_m=0.0,
            )

        z_min, z_max = min(z_vals), max(z_vals)
        max_xy = max(xy_dists)

        trunk_radius = max(trunk_xy) * mpu if trunk_xy else 0.0
        trunk_height = (max(trunk_z) - min(trunk_z)) * mpu if trunk_z else 0.0
        canopy_radius = max(canopy_xy) * mpu if canopy_xy else 0.0
        canopy_height = (max(canopy_z) - min(canopy_z)) * mpu if canopy_z else 0.0

        return cls(
            name=name,
            path=str(path),
            object_type=object_type,
            total_height_m=(z_max - z_min) * mpu,
            total_width_m=2.0 * max_xy * mpu,
            ground_offset_m=(-z_min * mpu) if z_min < 0 else 0.0,
            trunk_radius_m=trunk_radius,
            trunk_height_m=trunk_height,
            canopy_radius_m=canopy_radius,
            canopy_height_m=canopy_height,
        )


@dataclass
class InstanceLayer:
    """Collection of point-instanced objects (trees, furniture, etc.)."""
    positions_geo: np.ndarray               # (N, 2) float64 — lon, lat per instance
    usd_path: str                           # USD scope path (e.g. "/World/vegetation")
    positions_local: np.ndarray | None = None  # (N, 3) float64 — scene-local x, y, z
    scales: np.ndarray | None = None        # (N, 3) float64 — per-instance scale
    orientations: np.ndarray | None = None  # (N,) float64 — Z rotation in degrees
    global_surface_hash: np.ndarray | None = None  # (N,) uint64
    prototype: Prototype | None = None
    frame: LayerFrame = LayerFrame.SOURCE  # describes positions_local only
    source_crs: str | None = "EPSG:4326"   # CRS positions_geo originated in
    vertical_crs: str | None = None
    attributes: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def count(self) -> int:
        """Number of instances in the layer."""
        return self.positions_geo.shape[0]

    @property
    def is_empty(self) -> bool:
        """True when the layer has no instance positions."""
        return self.positions_geo.size == 0

    @property
    def object_type(self) -> str:
        """Prototype object type, or ``"unknown"`` when none is set."""
        return self.prototype.object_type if self.prototype else "unknown"


VegetationLayer = InstanceLayer


@dataclass
class SceneBounds:
    """Axis-aligned scene bounds in local coordinates."""

    lower: np.ndarray   # (3,)
    upper: np.ndarray   # (3,)
    center: np.ndarray  # (3,) always zeros — the anchor-local scene origin


@dataclass
class SceneFrame:
    """Canonical scene frame.

    The scene frame defines a single CRS and anchor (lat/lon) for mapping
    local scene coordinates to real-world coordinates.

    After normalization, ``anchor_x``/``anchor_y`` hold the projected-CRS
    coordinates of the scene origin, and ``anchor_lat``/``anchor_lon`` hold
    the corresponding WGS-84 position.  The ``ov2geo`` / ``geo2ov`` helpers
    convert between local (scene-centred) coordinates and geographic ones.
    """

    scene_crs: Optional[str] = None
    anchor_lat: Optional[float] = None
    anchor_lon: Optional[float] = None
    anchor_x: Optional[float] = None
    anchor_y: Optional[float] = None
    # Output-only: set by the normalizer to "ellipsoid" when every layer was
    # converted to ellipsoidal heights, else None (exported as "unknown").
    # Never read as input.
    vertical_datum: Optional[str] = None
    anchor_explicit: bool = False  # set by SceneBuilder.set_scene_anchor

    def _check_resolved(self) -> None:
        """Raise if scene CRS or projected anchor has not been resolved."""
        if self.scene_crs is None or self.anchor_x is None or self.anchor_y is None:
            raise ValueError(
                "SceneFrame is not fully resolved — call normalize() first"
            )

    def require_projected(self) -> None:
        """Raise if ``scene_crs`` is geographic (lat/lon is not a scene CRS)."""
        from .crs import require_projected
        if self.scene_crs is not None:
            require_projected(self.scene_crs, name="scene_crs")

    def to_geo(self, x, y):
        """Convert local (anchor-relative) coordinates to WGS-84 ``(lon, lat)``."""
        self._check_resolved()
        from .crs import get_transformer
        tx = get_transformer(self.scene_crs, "EPSG:4326")
        return tx.transform(np.asarray(x) + self.anchor_x,
                            np.asarray(y) + self.anchor_y)

    def to_local(self, lon, lat):
        """Convert WGS-84 ``(lon, lat)`` to local (anchor-relative) coordinates."""
        self._check_resolved()
        from .crs import get_transformer
        tx = get_transformer("EPSG:4326", self.scene_crs)
        x, y = tx.transform(np.asarray(lon), np.asarray(lat))
        return x - self.anchor_x, y - self.anchor_y

    def ov2geo(self, x, y) -> tuple[float, float]:
        """Convert local scene coordinates to geographic ``(lat, lon)``."""
        lon, lat = self.to_geo(x, y)
        return lat, lon

    def geo2ov(self, lat, lon) -> tuple[float, float]:
        """Convert geographic ``(lat, lon)`` to local scene coordinates."""
        return self.to_local(lon, lat)

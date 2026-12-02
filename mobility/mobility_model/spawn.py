# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""Spawn zones -- the regions actors are placed in.

Kept apart from the data model because convex hulls and surface sampling need
trimesh, and the data model stays free of third-party dependencies.
"""

from __future__ import annotations
from dataclasses import dataclass
from numpy.typing import NDArray
import numpy as np
import trimesh

from mobility_model.model import WP

# Distances below are tuned for scale=100 (stage units per metre, i.e.
# centimetres) and are multiplied by scale / 100, so they mean the same
# metres on every map (as RRTConfig.for_scale does for the RRT distances).
_DEFAULT_SCALE = 100.0
# thickness of the hull built from a flat footprint (1 cm)
_HULL_Z_THICKNESS = 1.0
# height above the spawn ring's highest vertex up to which a spawn zone
# built from a ring samples z: the indoor slices procedural indoor users
# can land on (10 m)
_RING_Z_HEADROOM = 1000.0


def _make_hull(verts: NDArray[np.float64], scale: float = _DEFAULT_SCALE) -> trimesh.Trimesh:
    """Build a thin 3D convex hull from 2D (coplanar) vertices.

    Duplicates the footprint at z and z + _HULL_Z_THICKNESS (scaled) so
    Qhull always gets a valid 3D point set. The z of the resulting mesh is
    overwritten by sample() anyway.
    """
    if verts.shape[1] == 2:
        z = 0.0
        verts_3d = np.column_stack([verts, np.full(len(verts), z)])
    else:
        z = verts[0, 2]
        verts_3d = verts.copy()
    top = verts_3d.copy()
    top[:, 2] = z + _HULL_Z_THICKNESS * scale / _DEFAULT_SCALE
    return trimesh.convex.convex_hull(np.vstack([verts_3d, top]))  # type: ignore[no-any-return]


@dataclass
class SpawnZone:
    """Spawn zone."""

    _mesh: trimesh.Trimesh
    _rng: np.random.Generator
    _z_bounds: tuple[float, float]

    @classmethod
    def from_vertices(
        cls,
        verts: NDArray[np.float64],
        z_bounds: tuple[float, float],
        rng: np.random.Generator,
        scale: float = _DEFAULT_SCALE,
    ) -> SpawnZone:
        """Create a spawn zone from vertices and z bounds (scale: stage units per metre)."""
        mesh = _make_hull(verts, scale)
        return cls(_mesh=mesh, _z_bounds=z_bounds, _rng=rng)

    @classmethod
    def from_ring(
        cls,
        ring: NDArray[np.float64],
        rng: np.random.Generator,
        z_bounds: tuple[float, float] | None = None,
        scale: float = _DEFAULT_SCALE,
    ) -> SpawnZone:
        """Create a spawn zone from a bounding area ring of shape (n, 3).

        ``scale`` is the stage units per metre of the map (100 for centimetres).
        """
        z_min, z_max = ring.min(axis=0)[2], ring.max(axis=0)[2]
        verts = np.asarray(ring, dtype=np.float64)
        # if z_bounds is not provided, sample z up to 10 m above the ring so that
        # indoor users can still be generated on the floors above the ground
        z_bounds = (
            z_bounds if z_bounds else (z_min, z_max + _RING_Z_HEADROOM * scale / _DEFAULT_SCALE)
        )
        mesh = _make_hull(verts, scale)
        return cls(_mesh=mesh, _z_bounds=z_bounds, _rng=rng)

    @classmethod
    def from_waypoints(
        cls,
        waypoints: NDArray[np.float64],
        rng: np.random.Generator,
        buffer: float = 500.0,
        z_bounds: tuple[float, float] | None = None,
        scale: float = _DEFAULT_SCALE,
    ) -> SpawnZone:
        """Create a spawn zone from waypoints and z bounds.

        ``buffer`` is in stage units (the callers pass 50 m times the scale);
        ``scale`` is the stage units per metre of the map.
        """
        vs = waypoints[:, WP.XYZ]
        x_min, x_max = np.min(vs[:, 0]) - buffer, np.max(vs[:, 0]) + buffer
        y_min, y_max = np.min(vs[:, 1]) - buffer, np.max(vs[:, 1]) + buffer
        z_min, z_max = np.min(vs[:, 2]) - buffer, np.max(vs[:, 2]) + buffer
        verts = np.array(
            [
                [x_min, y_min, z_min],
                [x_min, y_max, z_min],
                [x_max, y_min, z_min],
                [x_max, y_max, z_min],
            ]
        )
        z_bounds = z_bounds if z_bounds else (z_min, z_max)
        mesh = _make_hull(verts, scale)
        return cls(_mesh=mesh, _z_bounds=z_bounds, _rng=rng)

    def sample(self, n_samples: int = 1) -> NDArray[np.float64]:
        """Sample points uniformly from the spawn zone."""
        # Sample uniformly from the spawn zone mesh surface and z bounds
        polygon_sampling_seed = int(self._rng.integers(2**31))
        sampled_points = trimesh.sample.sample_surface(
            self._mesh, count=n_samples, seed=polygon_sampling_seed
        )[0]
        z_samples = self._rng.uniform(self._z_bounds[0], self._z_bounds[1], size=n_samples)
        sampled_points[:, 2] = z_samples
        return np.asarray(sampled_points, dtype=np.float64)

# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mobility manager."""

from __future__ import annotations

import logging
from itertools import compress
import numpy as np
from numpy.typing import NDArray
import trimesh
import warp as wp

from mobility_model.config import MobilityParams, MobilityError
from mobility_model.model import SMP, EngineOutput, MobilityScatterer, MobilityUser
from mobility_model.start_separation import MIN_START_SEPARATION_M, close_pairs
from mobility_model.engines.base import MobilityEngine
from mobility_model.engines.rrt.rrt_engine import RRT2Engine, RRT3Engine
from mobility_model.engines.sumo.sumo_engine import SumoEngine
from mobility_model.utils import (
    preprocess_mesh_list,
    clean_actor_ids,
)
from mobility_model.engines.gpx.gpx_engine import GPXEngine


def _batch_starts(users: list[MobilityUser], batches: int) -> list[NDArray[np.float64]]:
    """Return the start positions (x, y, z) of ``users`` per batch, (m, 3) each.

    Users without samples in a batch are left out of that batch.
    """
    return [
        np.array(
            [
                u.batches[b].samples[0, SMP.XYZ]
                for u in users
                if len(u.batches) > b and len(u.batches[b].samples) > 0
            ],
            dtype=np.float64,
        ).reshape(-1, 3)
        for b in range(batches)
    ]


def _triangle_count(meshes: list[trimesh.Trimesh]) -> int:
    """Return the number of triangles in a list of meshes."""
    return sum(len(mesh.faces) for mesh in meshes)


def _same_meshes(first: list[trimesh.Trimesh], second: list[trimesh.Trimesh]) -> bool:
    """Return whether both lists hold the same mesh objects in the same order."""
    return len(first) == len(second) and all(a is b for a, b in zip(first, second))


class MobilityManager:  # pylint: disable=too-few-public-methods
    """Mobility manager."""

    def __init__(
        self,
        mobility_params: MobilityParams,
    ) -> None:
        """Initialize the urban mobility model."""
        self._mobility_params = mobility_params
        self._wp_bldg_meshes: wp.Mesh | None = None
        self._wp_terrain_mesh: wp.Mesh | None = None
        self._wp_ground_mesh: wp.Mesh | None = None

    def _initialize_mobility_params(self) -> None:
        """Preprocess meshes and set up spawn zones on mobility params."""
        mp = self._mobility_params
        self._wp_bldg_meshes = preprocess_mesh_list(mp.building_meshes)
        self._wp_terrain_mesh = preprocess_mesh_list(mp.terrain_mesh)
        mp.buildings_mesh_id = self._wp_bldg_meshes.id
        mp.terrain_mesh_id = self._wp_terrain_mesh.id
        if mp.ground_mesh and not _same_meshes(mp.ground_mesh, mp.terrain_mesh):
            # The ground planes sit in both meshes: the terrain BVH (with the
            # interior floors, for the RRT solvers) and the ground BVH (for
            # the outdoor actors). The floors are the only extra triangles.
            self._wp_ground_mesh = preprocess_mesh_list(mp.ground_mesh)
            mp.ground_mesh_id = self._wp_ground_mesh.id
            logging.debug(
                f"Mobility meshes: terrain {_triangle_count(mp.terrain_mesh)} triangles, "
                f"ground {_triangle_count(mp.ground_mesh)} triangles, "
                f"buildings {_triangle_count(mp.building_meshes)} triangles"
            )
        else:
            # no interior floors: the terrain is the ground, one warp mesh serves both
            mp.ground_mesh_id = mp.terrain_mesh_id

    def _create_mobility_pipeline(self) -> list[MobilityEngine]:
        """Return the requested mobility type."""
        mp = self._mobility_params
        engines: list[MobilityEngine] = []

        # Add SUMO / RRT2 engine
        if mp.enable_urban_mobility:
            engines.append(SumoEngine(mp))

            # Add RRT2 engine if there are manual outdoor users or procedural indoor users
            if len(mp.manual_outdoor_2d_users) > 0 or mp.num_procedural_indoor_2d_users > 0:
                engines.append(RRT2Engine(mp))
        else:
            engines.append(RRT2Engine(mp))

        # Add RRT3 engine
        if len(mp.manual_outdoor_3d_users) > 0 or len(mp.manual_outdoor_3d_scatterers) > 0:
            engines.append(RRT3Engine(mp))

        # Add GPX engine
        if len(mp.gpx_mobility_requests) > 0:
            engines.append(GPXEngine(mp))

        return engines

    def _validate_actors(
        self, users: list[MobilityUser], scatterers: list[MobilityScatterer]
    ) -> tuple[list[MobilityUser], list[MobilityScatterer]]:
        """Validate all actors have valid batch samples and filter out invalid actors."""
        # early check if no users are generated at all
        if len(users) == 0:
            raise MobilityError(
                "No users found in mobility generation. "
                "This may occur if all manual users have no valid batch samples."
            )

        def has_samples(ent: MobilityUser | MobilityScatterer) -> bool:
            """Check if entity has valid batch samples."""
            return bool(ent.batches and len(ent.batches[0].samples) > 0)

        valid_users_mask = [has_samples(u) for u in users]
        valid_scatterers_mask = [has_samples(s) for s in scatterers]

        users_filtered = list(compress(users, valid_users_mask))
        scatterers_filtered = list(compress(scatterers, valid_scatterers_mask))

        if len(scatterers_filtered) < len(scatterers):
            logging.warning("One or more scatterers have no valid batch samples.")

        if len(users_filtered) < len(users):
            logging.warning("Some users have no valid batch samples, only prior users retained.")

        return users_filtered, scatterers_filtered

    def _warn_close_starts(self, users: list[MobilityUser]) -> None:
        """Log the user pairs whose start positions are closer than the minimum spacing.

        Every engine spaces its own procedural starts; this check covers their
        union (and manual users), per batch, in metres.
        """
        n_batches = max((len(u.batches) for u in users), default=0)
        for batch_idx in range(n_batches):
            placed = [
                u
                for u in users
                if len(u.batches) > batch_idx and len(u.batches[batch_idx].samples) > 0
            ]
            if len(placed) < 2:
                continue
            starts = np.array([u.batches[batch_idx].samples[0, SMP.XYZ] for u in placed])
            pairs = close_pairs(starts / self._mobility_params.scale, MIN_START_SEPARATION_M)
            if len(pairs) == 0:
                continue
            shown = ", ".join(f"{placed[i].user_id}-{placed[j].user_id}" for i, j in pairs[:10])
            more = ", ..." if len(pairs) > 10 else ""
            logging.warning(
                f"{len(pairs)} pair(s) of users start less than {MIN_START_SEPARATION_M} m "
                f"apart in batch {batch_idx} (user ids {shown}{more}); overlapping UEs "
                "may not be scheduled."
            )

    def generate_mobility(self) -> tuple[list[MobilityUser], list[MobilityScatterer]]:
        """Generate mobility with the appropriate engine and processor based on mobility type.

        Returns the generated users, sorted by ``user_id``, and the scatterers.
        """
        try:
            # all warp meshes, arrays and kernels below run on the configured device
            with wp.ScopedDevice(self._mobility_params.device):
                self._initialize_mobility_params()
                engine_pipeline = self._create_mobility_pipeline()

                engine_names = [e.__class__.__name__ for e in engine_pipeline]
                logging.debug(f"Mobility pipeline: {engine_names}")

                result = EngineOutput()
                for engine in engine_pipeline:
                    engine.placed_starts = _batch_starts(
                        result.manual_users + result.procedural_users,
                        self._mobility_params.batches,
                    )
                    result.extend(engine.run())

                all_users = clean_actor_ids(result.manual_users, result.procedural_users)
                all_scatterers = clean_actor_ids(
                    result.manual_scatterers, result.procedural_scatterers
                )

                users_filtered, scatterers_filtered = self._validate_actors(
                    all_users, all_scatterers
                )
                self._warn_close_starts(users_filtered)
                return (
                    sorted(users_filtered, key=lambda x: x.user_id),
                    scatterers_filtered,
                )

        except MobilityError as e:
            logging.error(e)
            raise

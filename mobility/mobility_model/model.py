# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""Mobility data model.

The array layouts and actor containers that every mobility backend produces.

This module deliberately depends on nothing but numpy and the standard library:
it is the contract shared by the python engines and, in future, by a native
(C++) implementation. Keep it that way -- anything needing a third-party
library belongs elsewhere.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import TypeVar
from numpy.typing import NDArray
import numpy as np


class WP:  # pylint: disable=too-few-public-methods
    """Waypoint constants."""

    ID = 0
    X, Y, Z = 1, 2, 3
    XYZ = slice(1, 4)
    STOP = 4
    SPEED = 5
    AZI_OFFSET = 6
    MECH_TILT = 7
    WIDTH = 8
    COLUMNS = (
        "id",
        "x",
        "y",
        "z",
        "stop",
        "speed",
        "azimuth_offset",
        "mech_tilt",
    )

    @staticmethod
    def build(
        positions: NDArray[np.float64],
        speeds: NDArray[np.float64],
        ids: NDArray[np.int32] | None = None,
        stops: NDArray[np.float64] | None = None,
        azimuth_offsets: NDArray[np.float64] | None = None,
        mech_tilts: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """
        Build waypoints array with shape (n, 8).

        Args:
            positions: Numpy array of shape (n, 3) representing waypoint positions
            speeds: Numpy array of shape (n,) representing waypoint speeds
            ids: Numpy array of shape (n,) representing waypoint ids
            stops: Numpy array of shape (n,) representing waypoint stops
            azimuth_offsets: Numpy array of shape (n,) representing waypoint azimuth offsets
            mech_tilts: Numpy array of shape (n,) representing waypoint mechanical tilts (deg)

        Returns:
            Numpy array of shape (n, 8) representing waypoints
            with columns: ids, x, y, z, stops, speeds, azimuth_offsets, mech_tilts
        """
        n = len(positions)
        if ids is None:
            ids = np.arange(n, dtype=np.int32)
        if stops is None:
            stops = np.zeros(n, dtype=np.float64)
        if azimuth_offsets is None:
            azimuth_offsets = np.zeros(n, dtype=np.float64)
        if mech_tilts is None:
            mech_tilts = np.zeros(n, dtype=np.float64)
        return np.column_stack((ids, positions, stops, speeds, azimuth_offsets, mech_tilts))


class SMP:  # pylint: disable=too-few-public-methods
    """Sample constants."""

    TIME = 0
    X, Y, Z = 1, 2, 3
    XYZ = slice(1, 4)
    OX, OY, OZ = 4, 5, 6
    ORI = slice(4, 7)
    SPEED = 7
    AZI_OFFSET = 8
    MECH_TILT = 9
    WIDTH = 10
    COLUMNS = (
        "time",
        "x",
        "y",
        "z",
        "ox",
        "oy",
        "oz",
        "speed",
        "azimuth_offset",
        "mech_tilt",
    )

    @staticmethod
    def build(
        timestamps: NDArray[np.float64],
        positions: NDArray[np.float64],
        orientations: NDArray[np.float64],
        speeds: NDArray[np.float64],
        azi_offsets: NDArray[np.float64],
        rotations: NDArray[np.float64] | None = None,
        mech_tilt_degs: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """
        Build samples array with shape (n, 10).

        Args:
            timestamps: Numpy array of shape (n,) representing sample timestamps
            positions: Numpy array of shape (n, 3) representing sample positions
            orientations: Numpy array of shape (n, 3) representing sample orientations
            speeds: Numpy array of shape (n,) representing sample speeds
            azi_offsets: Numpy array of shape (n,) representing sample azimuth offsets
            rotations: Numpy array of shape (n, 3) overriding orientations if provided
            mech_tilt_degs: Numpy array of shape (n,) representing sample mechanical tilts (deg)

        Returns:
            Numpy array of shape (n, 10) representing samples
            with columns: time, x, y, z, ox, oy, oz, speed, azimuth_offset, mech_tilt
        """
        if rotations is not None:
            orientations = rotations
        if mech_tilt_degs is None:
            mech_tilt_degs = np.zeros(len(timestamps), dtype=np.float64)
        return np.column_stack(
            (timestamps, positions, orientations, speeds, azi_offsets, mech_tilt_degs)
        )


@dataclass
class Batch:
    """A single mobility batch of an actor.

    Attributes:
        samples: Numpy array of shape (m, 10) with SMP columns. Always present.
        waypoints: Numpy array of shape (n, 8) with WP columns, the authored/generated route.
        trajectories: Numpy array of shape (n, 8) with WP columns, the realized path.
            Users only. Not necessarily identical to waypoints: for procedural actors it is
            the same route, while for manual actors waypoints is the authored route and
            trajectories is the smoothed path.

    Aliasing: for procedural actors ``waypoints`` and ``trajectories`` are the SAME
    array object (the engines assign one array to both), and may additionally alias
    the array the engine was handed. Nothing mutates them in place today, but copy
    before writing.
    """

    samples: NDArray[np.float64] = field(
        default_factory=lambda: np.empty((0, SMP.WIDTH), dtype=np.float64)
    )
    waypoints: NDArray[np.float64] | None = None
    trajectories: NDArray[np.float64] | None = None


@dataclass
class MobilityUser:
    """A mobile user and its per-batch mobility data."""

    user_id: int = 0
    is_manual: bool = False
    is_manual_mobility: bool = False
    is_indoor_mobility: bool = False
    is_3d: bool = False
    batches: list[Batch] = field(default_factory=list)


@dataclass
class MobilityScatterer:
    """A mobile scatterer and its per-batch mobility data."""

    scatterer_id: int = 0
    is_manual: bool = False
    is_3d: bool = False
    is_indoor_mobility: bool = False
    batches: list[Batch] = field(default_factory=list)


# Helpers that treat users and scatterers alike are generic over this, so a list
# of one kind of actor goes in and the same kind comes back out.
Actor = TypeVar("Actor", MobilityUser, MobilityScatterer)


@dataclass
class EngineOutput:
    """Engine output."""

    procedural_users: list[MobilityUser] = field(default_factory=list)
    procedural_scatterers: list[MobilityScatterer] = field(default_factory=list)
    manual_users: list[MobilityUser] = field(default_factory=list)
    manual_scatterers: list[MobilityScatterer] = field(default_factory=list)

    def extend(self, other: EngineOutput) -> None:
        """Extend the current output with another engine's output."""
        self.procedural_users.extend(other.procedural_users)
        self.procedural_scatterers.extend(other.procedural_scatterers)
        self.manual_users.extend(other.manual_users)
        self.manual_scatterers.extend(other.manual_scatterers)

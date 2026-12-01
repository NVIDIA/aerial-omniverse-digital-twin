# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared USD utilities for querying prims across single and tiled stages."""

from __future__ import annotations

from typing import Callable, Optional

from pxr import Usd, UsdGeom

ROLE_PATHS: dict[str, str] = {
    "exterior":     "buildings/exterior",
    "interior":     "buildings/interior",
    "ground_plane": "ground_plane",
    "vegetation":   "vegetation",
    "mobility":     "mobility_domain",
}

_CONTAINER_ROLES = frozenset({"exterior", "interior"})


def find_prims_by_role(
    stage: Usd.Stage,
    role: str,
    *,
    prim_filter: Optional[Callable[[Usd.Prim], bool]] = None,
) -> list[Usd.Prim]:
    """Find all prims matching *role*, regardless of single or tiled layout.

    Parameters
    ----------
    stage : Usd.Stage
        An opened USD stage (single scene or tiled master).
    role : str
        One of the keys in :data:`ROLE_PATHS`, e.g. ``"exterior"``.
    prim_filter : callable, optional
        Additional predicate applied to each candidate prim.  Only prims
        for which ``prim_filter(prim)`` returns ``True`` are included.

    Returns
    -------
    list[Usd.Prim]
        For container roles (``exterior``, ``interior``) the *children*
        of every matching scope are returned.  For leaf roles the
        matching prim itself is returned.
    """
    suffix = ROLE_PATHS.get(role)
    if suffix is None:
        raise ValueError(
            f"Unknown role '{role}'. Available: {sorted(ROLE_PATHS)}"
        )

    is_container = role in _CONTAINER_ROLES
    results: list[Usd.Prim] = []

    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.endswith(f"/{suffix}") and path != f"/{suffix}":
            continue
        if is_container:
            for child in prim.GetAllChildren():
                if prim_filter is None or prim_filter(child):
                    results.append(child)
        else:
            if prim_filter is None or prim_filter(prim):
                results.append(prim)

    return results

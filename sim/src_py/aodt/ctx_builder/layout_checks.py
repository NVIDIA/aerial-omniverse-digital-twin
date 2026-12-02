# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start-up checks of the RU and UE layout against the receiver sphere and the map.

Every receiver carries a detector sphere of radius r (``sim_em_sphere_radius``).
A layout that crowds these spheres -- many receivers per sphere footprint,
RUs inside receiver spheres, every RU in one small patch -- makes every ray
cross several spheres from its launch on, and the trace cost grows with it.
Such a layout can be intended (a hall or a stadium with a few square metres
per UE, two small cells a few metres apart) and is simulated as given; the
checks below report it with a WARNING that says what crowds the spheres and
what would change it, so that a unit mistake -- 111 RUs in a 12 m x 19 m box
and 1110 UEs within 20 m of them, which did not finish one slot in 17 hours
-- does not run unnoticed. A position off the map cannot be simulated and is
refused with an ERROR.

The thresholds are in units of r, so they follow the configured sphere.
"""

import logging
import math
from typing import Final, List, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from aodt.emsolver import TXInfo  # type: ignore[attr-defined]
from aodt.mobility import BoundingAreaInfo, User  # type: ignore[attr-defined]
from aodt.fetcher.scenario_prim import ScenarioPrim
from aodt.fetcher.world_prim import MapFootprint, WorldPrim
from aodt.utils.return_wrapper import Result, Success, Failure

#: Spawn-zone area each procedural UE needs, in receiver-sphere footprints
#: (pi r^2 each). At one footprint per UE the spheres of a uniform layout
#: add up to the whole zone, so a ray launched anywhere in it starts inside
#: or next to a receiver; below that the spheres overlap everywhere. The
#: unit mistake above had 0.13 m2 per UE against 12.6 m2 (r = 2 m).
SPAWN_AREA_PER_UE_IN_SPHERE_FOOTPRINTS: Final[float] = 1.0

#: All RUs inside a box whose diagonal is shorter than this many sphere radii
#: (8 m for r = 2 m) are reported: every transmitter is then within two sphere
#: diameters of every other one, which a deployment across sites rarely does
#: and a unit mistake does.
RU_BOX_DIAGONAL_IN_SPHERE_RADII: Final[float] = 4.0

#: RUs whose horizontal box has a diagonal of at most this many sphere radii
#: are one site (the sectors of one mast share a position); the box check
#: never reports a single site.
RU_SITE_DIAGONAL_IN_SPHERE_RADII: Final[float] = 1.0

#: An RU centre closer than this many sphere radii to a receiver centre lies
#: inside that receiver's sphere, so every ray the RU launches starts inside it.
RU_IN_RECEIVER_SPHERE_IN_SPHERE_RADII: Final[float] = 1.0

_LISTED: Final[int] = 20  # entries a message lists before "and N more"

_CROWDS: Final[str] = "This layout crowds the receiver spheres: "
_AS_GIVEN: Final[str] = " It is simulated as given; if that is not intended, "


def polygon_area(ring_xy: NDArray[np.float64]) -> float:
    """Area of a simple polygon given as an (n, 2) array (shoelace formula)."""
    if len(ring_xy) < 3:
        return 0.0
    x = ring_xy[:, 0]
    y = ring_xy[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def check_spawn_area(
    ring_xy_m: NDArray[np.float64], num_procedural_ues: int, sphere_radius_m: float
) -> bool:
    """Warn when the spawn zone gives a procedural UE less than one sphere footprint.

    Returns whether the WARNING was logged.
    """
    if num_procedural_ues <= 0:
        return False
    area = polygon_area(ring_xy_m)
    needed = SPAWN_AREA_PER_UE_IN_SPHERE_FOOTPRINTS * math.pi * sphere_radius_m**2
    per_ue = area / num_procedural_ues
    if per_ue >= needed:
        return False
    logging.warning(
        f"{_CROWDS}the spawn zone covers {area:.1f} m2 for {num_procedural_ues} "
        f"procedural UEs, {per_ue:.2f} m2 per UE, less than one receiver-sphere "
        f"footprint (pi x {sphere_radius_m:g}^2 = {needed:.2f} m2 for "
        f"sim_em_sphere_radius {sphere_radius_m:g} m).{_AS_GIVEN}enlarge "
        "gis.spawn_zone.points_ccw (cartesian points are metres) or lower "
        f"sim_num_procedural_ues to at most {int(area // needed)}."
    )
    return True


def check_ru_box(centres_m: NDArray[np.float64], sphere_radius_m: float) -> bool:
    """Warn when RUs at more than one site all lie in a box of a few sphere radii.

    Returns whether the WARNING was logged.
    """
    if len(centres_m) < 2:
        return False
    extent = centres_m.max(axis=0) - centres_m.min(axis=0)
    diagonal = float(np.linalg.norm(extent))
    limit = RU_BOX_DIAGONAL_IN_SPHERE_RADII * sphere_radius_m
    site = RU_SITE_DIAGONAL_IN_SPHERE_RADII * sphere_radius_m
    if diagonal >= limit or float(np.hypot(extent[0], extent[1])) <= site:
        return False
    logging.warning(
        f"{_CROWDS}all {len(centres_m)} RUs lie inside a box of {extent[0]:.2f} m x "
        f"{extent[1]:.2f} m x {extent[2]:.2f} m (diagonal {diagonal:.2f} m), less "
        f"than {RU_BOX_DIAGONAL_IN_SPHERE_RADII:g} receiver-sphere radii ({limit:.2f} m "
        f"for sim_em_sphere_radius {sphere_radius_m:g} m), at more than one site."
        f"{_AS_GIVEN}check the unit of the RU positions (cartesian x, y, z are "
        f"metres); RUs within {site:.2f} m of each other count as one site."
    )
    return True


def _spheres(count: int) -> str:
    """Return "1 sphere" or "N spheres"."""
    return f"{count} sphere" + ("" if count == 1 else "s")


def check_rus_in_receiver_spheres(
    ru_ids: Sequence[int],
    ru_centres_m: NDArray[np.float64],
    ue_ids: Sequence[int],
    ue_centres_m: NDArray[np.float64],
    sphere_radius_m: float,
) -> bool:
    """Warn about every RU that lies inside UE receiver spheres at the first sample.

    The RUs are listed with the most spheres first. Returns whether the
    WARNING was logged.
    """
    radius = RU_IN_RECEIVER_SPHERE_IN_SPHERE_RADII * sphere_radius_m
    if len(ue_centres_m) == 0:
        return False
    found: List[Tuple[int, float, str]] = []
    for ru_id, centre in zip(ru_ids, ru_centres_m):
        dist = np.linalg.norm(ue_centres_m - centre, axis=1)
        inside = np.flatnonzero(dist < radius)
        if len(inside) == 0:
            continue
        nearest = int(inside[np.argmin(dist[inside])])
        text = (
            f"RU {ru_id} in {_spheres(len(inside))} (nearest UE {ue_ids[nearest]} at "
            f"{dist[nearest]:.2f} m)"
        )
        found.append((len(inside), float(dist[nearest]), text))
    if not found:
        return False
    found.sort(key=lambda item: (-item[0], item[1]))
    logging.warning(
        f"{_CROWDS}{len(found)} RU(s) lie inside UE receiver spheres at the first "
        f"sample (sim_em_sphere_radius {sphere_radius_m:g} m), so every ray such an "
        f"RU launches starts inside them: {_listed([t for _, _, t in found])}."
        f"{_AS_GIVEN}place the UEs (the spawn zone, the waypoints) or the RUs at "
        f"least {radius:g} m apart (cartesian coordinates are metres)."
    )
    return True


def check_in_footprint(
    noun: str,
    ids: Sequence[int],
    xy_units: NDArray[np.float64],
    footprint: MapFootprint,
    meters_per_unit: float,
) -> Result[None]:
    """Refuse positions (stage units) outside the map footprint."""
    outside = [
        f"{noun} {i} at ({x * meters_per_unit:.2f}, {y * meters_per_unit:.2f}) m"
        for i, (x, y) in zip(ids, xy_units)
        if not footprint.contains(float(x), float(y))
    ]
    if not outside:
        return Success(None)
    logging.error(
        f"{len(outside)} {noun}(s) lie outside the map footprint "
        f"{footprint.describe_m(meters_per_unit)}: {_listed(outside)}. Place them on "
        "the map (cartesian coordinates are metres)."
    )
    return Failure(-1)


def _listed(entries: List[str]) -> str:
    """Join the first entries of a list and count the rest."""
    head = "; ".join(entries[:_LISTED])
    rest = len(entries) - _LISTED
    return head + (f"; and {rest} more" if rest > 0 else "")


def _ru_centres(ru_infos: Sequence[TXInfo]) -> Tuple[List[int], NDArray[np.float64]]:
    """Return the RU ids and transmitter centres (stage units) of the TXInfo list."""
    ids = [int(t.tx_id) for t in ru_infos]
    centres = np.array(
        [[t.tx_center.x, t.tx_center.y, t.tx_center.z] for t in ru_infos],
        dtype=np.float64,
    ).reshape(-1, 3)
    return ids, centres


def check_layout_before_mobility(
    ru_infos: Sequence[TXInfo],
    spawn_zone: BoundingAreaInfo,
    scenario: ScenarioPrim,
    world: WorldPrim,
) -> Result[None]:
    """Run the checks that need no UE position: RUs on the map (ERROR), then warn.

    The RU box and the spawn-zone area are reported with a WARNING only.
    """
    mpu = world.meters_per_unit
    ru_ids, ru_units = _ru_centres(ru_infos)
    footprint = world.footprint
    if footprint is not None:
        match check_in_footprint("RU", ru_ids, ru_units[:, :2], footprint, mpu):
            case Failure(code=c):
                return Failure(c)
    check_ru_box(ru_units * mpu, scenario.sim_em_sphere_radius)
    ring_units = np.array(
        [[p.x, p.y] for p in spawn_zone.ring], dtype=np.float64
    ).reshape(-1, 2)
    check_spawn_area(
        ring_units * mpu, scenario.sim_num_procedural_ues, scenario.sim_em_sphere_radius
    )
    return Success(None)


def check_layout_after_mobility(
    ru_infos: Sequence[TXInfo],
    users: Sequence[User],
    scenario: ScenarioPrim,
    world: WorldPrim,
) -> Result[None]:
    """Run the checks on the UE start positions: on the map (ERROR), then warn.

    RUs inside UE receiver spheres are reported with a WARNING only. A UE's
    receiver centre is its first sample's point raised by its height
    (``params.height``, metres), as the EM stage places it.
    """
    mpu = world.meters_per_unit
    ue_ids = [int(u.user_id) for u in users]
    ue_units = np.array(
        [
            [
                u.flattened_samples[0].point.x,
                u.flattened_samples[0].point.y,
                u.flattened_samples[0].point.z + float(u.params.height) / mpu,
            ]
            for u in users
        ],
        dtype=np.float64,
    ).reshape(-1, 3)
    footprint = world.footprint
    if footprint is not None:
        match check_in_footprint("UE", ue_ids, ue_units[:, :2], footprint, mpu):
            case Failure(code=c):
                return Failure(c)
    ru_ids, ru_units = _ru_centres(ru_infos)
    check_rus_in_receiver_spheres(
        ru_ids, ru_units * mpu, ue_ids, ue_units * mpu, scenario.sim_em_sphere_radius
    )
    return Success(None)

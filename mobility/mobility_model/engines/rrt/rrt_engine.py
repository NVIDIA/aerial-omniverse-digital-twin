# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RRT Mobility Engines."""

from __future__ import annotations

import logging
from functools import partial
from typing import Callable, cast
import numpy as np
from numpy.typing import NDArray
from mobility_model.model import (
    SMP,
    WP,
    Actor,
    Batch,
    EngineOutput,
    MobilityScatterer,
    MobilityUser,
)
from mobility_model.spawn import SpawnZone
from mobility_model.start_separation import (
    MIN_START_SEPARATION_M,
    count_close_pairs,
    select_separated_starts,
)
from mobility_model.engines.base import MobilityEngine
from mobility_model.config import MobilityParams, MobilityError
from mobility_model.engines.rrt.rrt_warp import (
    RRTSolver,
    RRTConfig,
    sample_2d_indoor_points,
    sample_2d_outdoor_points,
    sample_3d_outdoor_points,
)
from mobility_model.utils import (
    pad_actor_batches,
    sample_trajectory,
)

_rrt_cfg = RRTConfig()
# extension goals: how often a manual actor's route is re-drawn and re-planned
# before it is left at its authored waypoints, and how many of the nearest
# clear points stand in when none is joined to the actor
_EXTENSION_ATTEMPTS = 3
_FALLBACK_GOALS = 8
# procedural goals: how often an actor's goals are re-drawn and re-planned when
# the route ends short of them (a goal the tree did not reach), before the
# longest route found is kept
_PROCEDURAL_ATTEMPTS = 3
# indoor goals: points drawn on an indoor actor's own floor around its start,
# on top of the map-wide indoor pool, which holds only a few points per building
_LOCAL_INDOOR_SAMPLES = 1024
# an indoor goal lies within this fraction of the terrain tolerance of the
# start's z: on the same flat slab, never on the top of a stair ramp, which
# the terrain tolerance itself would still admit
_GOAL_FLOOR_BAND = 0.2


def _postprocess_waypoint_trajectory(
    waypoints: NDArray[np.float64],
    duration: float,
    interval: float,
    slot_symbol_mode: bool,
    slots_per_batch: int,
    samples_per_slot: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Postprocess waypoints to a waypoints array and a samples array."""
    ts, s_pos, s_ori, s_speeds, s_azi_offs, s_mech_tilts = sample_trajectory(
        positions=waypoints[:, WP.XYZ],
        speeds=waypoints[:, WP.SPEED],
        stops=waypoints[:, WP.STOP],
        azimuth_offsets=waypoints[:, WP.AZI_OFFSET],
        duration=duration,
        interval=interval,
        mech_tilts=waypoints[:, WP.MECH_TILT],
        slot_symbol_mode=slot_symbol_mode,
        slots_per_batch=slots_per_batch,
        samples_per_slot=samples_per_slot,
    )
    samples = SMP.build(
        timestamps=ts,
        positions=s_pos,
        orientations=s_ori,
        speeds=s_speeds,
        azi_offsets=s_azi_offs,
        rotations=None,
        mech_tilt_degs=s_mech_tilts,
    )
    # the incoming waypoints already use the WP column layout
    return waypoints, samples


def _goal_radius(speed: float, scale: float, duration: float) -> float:
    """How far from its position a procedural actor's next goal is drawn, in stage units.

    Goals are drawn near the current position rather than map-wide: the actor
    only ever walks speed*duration of the found path, so a distant goal spends
    RRT iterations on path it will never use. Twice the walkable distance
    leaves room for detours; the floor keeps short simulations non-degenerate.
    """
    return max(2.0 * speed * scale * duration, 10.0 * scale)


def _reachable_goal_pool(
    rrt_solver: RRTSolver,
    start: NDArray[np.float64],
    clear_points: NDArray[np.float64],
    goal_radius: float,
) -> NDArray[np.float64]:
    """Return the clear points a procedural actor starting at ``start`` may be sent to.

    The candidates are the distinct clear points within ``goal_radius`` of the
    start. For an indoor solver they are joined by points drawn on the start's
    floor around it (the map-wide indoor pool holds a few points per building)
    and kept to that floor, within ``_GOAL_FLOOR_BAND`` of the terrain
    tolerance in z: the slabs of a building are not joined by anything the
    solver can walk, and a slab is flat.
    ``RRTSolver.connected_points`` keeps the candidates a chain of clear legs
    joins to the start, so a goal is never behind a wall, in another building
    or across a courtyard, where the tree could not reach it. The result may
    be empty: the actor then stands at its start.
    """
    dists = np.linalg.norm(clear_points[:, :2] - start[:2], axis=1)
    candidates = clear_points[(dists > 0.0) & (dists <= goal_radius)]
    if rrt_solver.require_indoor:
        local = rrt_solver.local_indoor_points(start, goal_radius, _LOCAL_INDOOR_SAMPLES)
        candidates = np.unique(np.vstack([candidates, local]), axis=0)
        band = _GOAL_FLOOR_BAND * rrt_solver.terrain_tolerance_height
        on_floor = np.abs(candidates[:, 2] - start[2]) <= band
        apart = np.linalg.norm(candidates[:, :2] - start[:2], axis=1) > 0.0
        candidates = candidates[on_floor & apart]
    if len(candidates) == 0:
        return np.asarray(candidates, dtype=np.float64)
    joined = rrt_solver.connected_points(start, candidates)
    return np.asarray(candidates[joined], dtype=np.float64)


def _route_walks_to(path: NDArray[np.float64], waypoints: NDArray[np.float64]) -> bool:
    """Whether a route of ``waypoint_rrt`` reaches the last of its waypoints."""
    return len(path) > 0 and bool(
        np.allclose(path[-1, WP.XYZ], waypoints[-1, WP.XYZ], rtol=0.0, atol=1e-3)
    )


def _route_length(path: NDArray[np.float64]) -> float:
    """Return the distance walked along a route, in stage units."""
    return float(np.linalg.norm(np.diff(path[:, WP.XYZ], axis=0), axis=1).sum())


def build_procedural_waypoints(
    clear_points: NDArray[np.float64],
    speed: float,
    scale: float,
    duration: float,
    rng: np.random.Generator,
    start: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """
    Build procedural waypoints from clear points.

    Args:
        clear_points: Clear points to build waypoints from.
        speed: Speed of the waypoints.
        scale: Scale of the waypoints.
        duration: Duration of the waypoints.
        rng: Random number generator.
        start: Start position (x, y, z). Drawn from ``clear_points`` when None.

    Returns:
        Waypoints: NDArray of shape (num_waypoints, 8)
                    waypoint = [id, x, y, z, stop_sec, speed_mps,
                    azi_offset_rad, mech_tilt_deg].
    """
    effective_speed = speed * scale
    target_dist = effective_speed * duration
    goal_radius = _goal_radius(speed, scale, duration)
    total_dist = 0.0
    if start is None:
        start = clear_points[rng.choice(len(clear_points))]
    waypoint_positions = [start]
    while total_dist < target_dist:
        last = waypoint_positions[-1]
        dists = np.linalg.norm(clear_points[:, :2] - last[:2], axis=1)
        nearby = clear_points[(dists > 0.0) & (dists <= goal_radius)]
        if len(nearby) == 0:
            # sparse neighbourhood (map edge, dense block): fall back to the
            # whole pool; with no other point left the route ends here
            nearby = clear_points[dists > 0.0]
            if len(nearby) == 0:
                break
        goal = nearby[rng.choice(len(nearby))]
        total_dist += float(np.linalg.norm(last - goal))
        waypoint_positions.append(goal)

    positions = np.array(waypoint_positions)
    return np.column_stack(
        (
            np.arange(len(positions)),
            positions,
            np.zeros(len(positions)),
            np.full(len(positions), effective_speed),
            np.full(len(positions), 0.0),
            np.full(len(positions), 0.0),
        )
    )


def extend_waypoints(
    waypoints: NDArray[np.float64],
    clear_points: NDArray[np.float64],
    speed: float,
    duration: float,
    rng: np.random.Generator,
    goal_radius: float | None = None,
) -> NDArray[np.float64]:
    """
    Extend waypoints to the given duration.

    Args:
        waypoints: Waypoints to extend.
        clear_points: Clear points to extend waypoints to.
        speed: Speed of the extension legs when the last waypoint has none.
        duration: Duration to extend waypoints to.
        rng: Random number generator.
        goal_radius: When given, each goal is drawn from the clear points
            within that distance of the previous position (all of them when
            none is), in stage units.  The actor only walks ``speed * duration``
            of the route, so a goal far away costs planning for path it
            never uses.  None draws from all the clear points.

    A clear point the actor stands on is never drawn: it would add no
    distance.  When no other is left (a pool of one point, reached) the
    route ends there, short of the duration, and the actor stands at its
    end; drawing the same point again would have looped for ever.

    Returns:
        Extended waypoints: NDArray of shape (num_waypoints, 8)
                    waypoint = [id, x, y, z, stop_sec, speed_mps,
                    azi_offset_rad, mech_tilt_deg].
    """
    last_wp = waypoints[-1]
    last_speed = last_wp[WP.SPEED]
    last_speed = last_speed if last_speed > 0 else speed
    last_azi = last_wp[WP.AZI_OFFSET]
    last_tilt = last_wp[WP.MECH_TILT]
    last_pos = last_wp[WP.XYZ]
    positions = waypoints[:, WP.XYZ]
    extended = waypoints.tolist()
    target_dist = last_speed * duration
    total_dist = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    while total_dist < target_dist:
        apart = np.any(clear_points != last_pos, axis=1)
        if not apart.any():
            break
        candidates = clear_points[apart]
        if goal_radius is not None:
            dists = np.linalg.norm(candidates[:, :2] - last_pos[:2], axis=1)
            nearby = candidates[dists <= goal_radius]
            if len(nearby) > 0:
                candidates = nearby
        goal = candidates[rng.choice(len(candidates))]
        total_dist += float(np.linalg.norm(goal - last_pos))
        extended.append([-1, *goal, 0.0, last_speed, last_azi, last_tilt])
        last_pos = goal

    return np.array(extended)


def _generate_procedural_actors(
    mobility_data: list[tuple[int, int, NDArray[np.float64]]],
    duration: float,
    interval: float,
    slot_symbol_mode: bool,
    slots_per_batch: int,
    samples_per_slot: int,
    indoor: bool = False,
    scatterer: bool = False,
    is_3d: bool = False,
) -> list[MobilityUser | MobilityScatterer]:
    """Generate procedural actors from mobility data."""
    if len(mobility_data) == 0:
        return []
    actors_by_id: dict[int, MobilityUser | MobilityScatterer] = {}
    actor: MobilityUser | MobilityScatterer
    for row in mobility_data:
        batch_idx, actor_id, path_np = row
        waypoints, samples = _postprocess_waypoint_trajectory(
            waypoints=path_np,
            duration=duration,
            interval=interval,
            slot_symbol_mode=slot_symbol_mode,
            slots_per_batch=slots_per_batch,
            samples_per_slot=samples_per_slot,
        )
        # create actor only if it doesn't already exist
        if actor_id not in actors_by_id:
            if scatterer:
                actor = MobilityScatterer(is_manual=False, is_3d=is_3d, is_indoor_mobility=indoor)
                actor.scatterer_id = actor_id
            else:
                actor = MobilityUser(
                    is_manual=False,
                    is_manual_mobility=False,
                    is_indoor_mobility=indoor,
                    is_3d=is_3d,
                )
                actor.user_id = actor_id
            actors_by_id[actor_id] = actor

        actor = actors_by_id[actor_id]
        batch = Batch(samples=samples)
        if not scatterer:
            # procedural actors realize the generated route exactly, so the
            # trajectories and the waypoints are the same array
            batch.waypoints = waypoints
            batch.trajectories = waypoints
        if batch_idx < len(actor.batches):
            actor.batches[batch_idx] = batch
        else:
            actor.batches.append(batch)

    return list(actors_by_id.values())


def _generate_manual_actors(
    mobility_data: list[tuple[int, int, NDArray[np.float64]]],
    manual_actors: list[Actor],
    batches: int,
    duration: float,
    interval: float,
    slot_symbol_mode: bool,
    slots_per_batch: int,
    samples_per_slot: int,
) -> list[Actor]:
    """Generate manual actors from mobility data."""
    actors: list[Actor] = []
    if len(manual_actors) == 0 or len(mobility_data) == 0:
        return []
    for row in mobility_data:
        # Extract trajectory for manual actors and postprocess it
        batch_idx, actor_id, path_np = row
        waypoints, samples = _postprocess_waypoint_trajectory(
            waypoints=path_np,
            duration=duration,
            interval=interval,
            slot_symbol_mode=slot_symbol_mode,
            slots_per_batch=slots_per_batch,
            samples_per_slot=samples_per_slot,
        )
        # Find the actor by ID in the manual actors list
        actor = next(
            (
                a
                for a in manual_actors
                if (hasattr(a, "user_id") and a.user_id == actor_id)
                or (hasattr(a, "scatterer_id") and a.scatterer_id == actor_id)
            ),
            None,
        )
        if actor:
            if isinstance(actor, (MobilityUser, MobilityScatterer)):
                # the batch already carries the authored waypoints, only the
                # realized path and the samples are filled in here
                if batch_idx < len(actor.batches):
                    batch = actor.batches[batch_idx]
                else:
                    batch = Batch()
                    actor.batches.append(batch)
                batch.samples = samples
                if isinstance(actor, MobilityUser):
                    # only users carry a realized trajectory
                    batch.trajectories = waypoints
            actors.append(actor)
    # Manual actors need to be padded to match the number of batches
    padded_manual_actors = pad_actor_batches(actors, batches)

    return padded_manual_actors


# Start-point pool of a batch: distinct clear points wanted per procedural
# actor, and how often (and how large) the sampler is re-run to get them
# before any start is shared
_START_POOL_FACTOR = 2
_POOL_TOPUP_ROUNDS = 4
_POOL_TOPUP_MAX_SAMPLES = 65536


def _start_pool(
    clear_points: NDArray[np.float64],
    num_actors: int,
    sample_more: Callable[[int], NDArray[np.float64]] | None,
) -> NDArray[np.float64]:
    """Return the distinct clear points the starts of a batch are chosen from.

    The clear points are a fixed number of samples resampled with replacement,
    so a zone with little clear area yields few distinct points. ``sample_more``
    (the same sampler, taking the sample count) is then run up to
    ``_POOL_TOPUP_ROUNDS`` more times, each draw twice the previous one up to
    ``_POOL_TOPUP_MAX_SAMPLES``, until the pool holds ``_START_POOL_FACTOR``
    distinct points per actor.
    """
    pool = np.unique(clear_points, axis=0)
    n_samples = len(clear_points)
    for _ in range(_POOL_TOPUP_ROUNDS):
        if sample_more is None or len(pool) >= _START_POOL_FACTOR * num_actors:
            break
        n_samples = min(2 * n_samples, _POOL_TOPUP_MAX_SAMPLES)
        pool = np.unique(np.concatenate([pool, sample_more(n_samples)]), axis=0)
    return pool


def _placed_starts(
    trajectories: list[tuple[int, int, NDArray[np.float64]]], actors: list[Actor]
) -> NDArray[np.float64]:
    """Return the start positions (x, y, z) of the actors placed before the procedural ones.

    ``trajectories`` are routed manual actors (the first row of each route);
    ``actors`` are manual actors whose authored first waypoint is their start.
    """
    starts = [path[0, WP.XYZ] for _, _, path in trajectories]
    for actor in actors:
        wps = actor.batches[0].waypoints if actor.batches else None
        if wps is not None and len(wps):
            starts.append(wps[0, WP.XYZ])
    return np.asarray(starts, dtype=np.float64).reshape(-1, 3)


def _occupied_per_batch(
    manual_starts: NDArray[np.float64], placed_starts: list[NDArray[np.float64]], batches: int
) -> list[NDArray[np.float64]]:
    """Return, per batch, the manual starts joined with the starts placed by earlier engines."""
    return [
        (
            np.concatenate([manual_starts, placed_starts[b]])
            if b < len(placed_starts)
            else manual_starts
        )
        for b in range(batches)
    ]


def _with_trajectory_starts(
    occupied: list[NDArray[np.float64]],
    trajectories: list[tuple[int, int, NDArray[np.float64]]],
) -> list[NDArray[np.float64]]:
    """Return ``occupied`` with the start of every routed trajectory added to its batch."""
    taken = list(occupied)
    for batch_idx, _, path in trajectories:
        if batch_idx < len(taken):
            taken[batch_idx] = np.concatenate([taken[batch_idx], path[:1, WP.XYZ]])
    return taken


def _select_starts(
    points: NDArray[np.float64],
    num_actors: int,
    scale: float,
    rng: np.random.Generator,
    occupied: NDArray[np.float64] | None = None,
) -> NDArray[np.intp]:
    """Return indices into ``points`` of one batch's ``num_actors`` start points.

    The starts are at least ``MIN_START_SEPARATION_M`` apart from each other
    and from ``occupied`` (positions already taken) when the pool allows it;
    otherwise the best-spread choice is taken and a warning says so. With more
    actors than points, the surplus actors share points, each point reused as
    evenly as possible.
    """
    min_separation = MIN_START_SEPARATION_M * scale
    keep = select_separated_starts(points, num_actors, min_separation, rng, occupied)
    n_close = count_close_pairs(points[keep], min_separation)
    if n_close:
        logging.warning(
            f"RRT: {n_close} pair(s) of procedural actors start less than "
            f"{MIN_START_SEPARATION_M} m apart: the spawn zone has too few clear "
            f"points for {len(keep)} separated starts."
        )
    if len(keep) < num_actors:
        logging.warning(
            f"RRT: only {len(keep)} distinct clear points for {num_actors} procedural "
            "actors; the surplus actors share start points."
        )
        surplus = num_actors - len(keep)
        rounds = -(-surplus // len(points))
        keep = np.concatenate([keep, np.tile(rng.permutation(len(points)), rounds)[:surplus]])
    return keep


def _run_procedural_trajectories(
    *,
    rrt_solver: RRTSolver,
    clear_points: NDArray[np.float64],
    batches: int,
    num_actors: int,
    min_speed: float,
    max_speed: float,
    scale: float,
    duration: float,
    rng: np.random.Generator,
    goal_bias: float | None = None,
    occupied: list[NDArray[np.float64]] | None = None,
    sample_more: Callable[[int], NDArray[np.float64]] | None = None,
) -> list[tuple[int, int, NDArray[np.float64]]]:
    """Build procedural RRT trajectories (outdoor or indoor). One place for all engines.

    ``occupied`` are the starts of the actors placed before these (manual
    users, users of earlier engines), one array per batch; ``sample_more``
    draws further clear points when the pool is short.
    """
    if num_actors == 0 or len(clear_points) == 0:
        return []
    trajectories: list[tuple[int, int, NDArray[np.float64]]] = []
    # The clear points are a finite pool, so each batch's starts are chosen
    # from its distinct points (topped up when short) with a minimum spacing
    # between them and from the starts already placed: procedural actors that
    # spawn on or next to the same point overlap as UEs (NVBug 6900182).
    distinct_points = _start_pool(clear_points, num_actors, sample_more)
    for batch_idx in range(batches):
        taken = occupied[batch_idx] if occupied and batch_idx < len(occupied) else None
        keep = _select_starts(distinct_points, num_actors, scale, rng, taken)
        starts = distinct_points[keep]
        for p_actor_id in range(num_actors):
            p_actor_speed = rng.uniform(min_speed, max_speed)
            start = starts[p_actor_id]
            # Goals come from the points joined to the start, so the tree is
            # not sent after a goal it cannot reach. A route that still ends
            # short of its last goal is re-drawn a few times; the longest one
            # found is kept otherwise (the actor stands at its end).
            goal_pool = _reachable_goal_pool(
                rrt_solver,
                start,
                distinct_points,
                goal_radius=_goal_radius(p_actor_speed, scale, duration),
            )
            best: NDArray[np.float64] | None = None
            for _ in range(_PROCEDURAL_ATTEMPTS):
                p_actor_wps = build_procedural_waypoints(
                    clear_points=goal_pool,
                    speed=p_actor_speed,
                    scale=scale,
                    duration=duration,
                    rng=rng,
                    start=start,
                )
                path = rrt_solver.waypoint_rrt(
                    waypoints=p_actor_wps,
                    any_valid_path=True,
                    goal_bias=goal_bias,
                )
                if len(path) == 0:
                    continue
                if _route_walks_to(path, p_actor_wps):
                    best = path
                    break
                if best is None or _route_length(path) > _route_length(best):
                    best = path
            if best is None:
                logging.warning(
                    "RRT: No valid path found for procedural "
                    f"actor {p_actor_id} in batch {batch_idx}, skipping."
                )
                continue
            # A route that ends before the duration (an empty goal pool leaves
            # the start alone; a pool that runs out ends the route early) has
            # the actor standing at its end, not frozen at the drawn speed.
            trajectories.append((batch_idx, p_actor_id, _ends_standing(best)))
    return trajectories


def _sample_clear_points_from_waypoints(
    *,
    rrt_solver: RRTSolver,
    rrt_cfg: RRTConfig,
    waypoints: NDArray[np.float64],
    scale: float,
    is_3d: bool,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Sample collision-free clear points from a spawn zone around waypoints."""
    z_bounds = None
    if is_3d:
        zs = waypoints[:, WP.Z]
        z_margin = rrt_cfg.step_size * 10.0
        z_bounds = (float(zs.min() - z_margin), float(zs.max() + z_margin))
    local_spawn_zone = SpawnZone.from_waypoints(
        waypoints=waypoints, rng=rng, buffer=50.0 * scale, z_bounds=z_bounds, scale=scale
    )
    if is_3d:
        pts = sample_3d_outdoor_points(
            n_samples=rrt_cfg.n_outdoor_point_samples,
            buildings_mesh_id=rrt_solver._buildings_mesh_id,
            terrain_mesh_id=rrt_solver._terrain_mesh_id,
            spawn_zone=local_spawn_zone,
            point_clearance=rrt_cfg.point_clearance,
            raycast_dist=rrt_cfg.raycast_dist,
            raycast_overshoot=rrt_cfg.raycast_overshoot,
            rng=rng,
        )
    else:
        pts = sample_2d_outdoor_points(
            n_samples=rrt_cfg.n_outdoor_point_samples,
            buildings_mesh_id=rrt_solver._buildings_mesh_id,
            terrain_mesh_id=rrt_solver._terrain_mesh_id,
            spawn_zone=local_spawn_zone,
            point_clearance=rrt_cfg.point_clearance,
            z_offset=rrt_cfg.raycast_dist,
            raycast_dist=rrt_cfg.raycast_dist * 2.0,
            ground_offset=rrt_cfg.ground_offset,
            raycast_overshoot=rrt_cfg.raycast_overshoot,
            rng=rng,
        )
    return np.asarray(pts, dtype=np.float64)


def _manual_actor_id(m_actor: Actor) -> int:
    """Return the id an actor's trajectory is reported under."""
    return m_actor.user_id if isinstance(m_actor, MobilityUser) else m_actor.scatterer_id


# WARNING lines per class of manual-waypoint placement message; the rest of
# the class is logged at DEBUG, one line each, after a count line.
_PLACEMENT_WARNING_LINES = 20


def _log_capped(lines: list[str], what: str) -> None:
    """Log the first lines of one message class as WARNING, the rest as DEBUG."""
    for line in lines[:_PLACEMENT_WARNING_LINES]:
        logging.warning(line)
    rest = lines[_PLACEMENT_WARNING_LINES:]
    if rest:
        logging.warning(f"and {len(rest)} more {what} (each on a DEBUG line)")
        for line in rest:
            logging.debug(line)


def _xy_m(waypoint: NDArray[np.float64], scale: float) -> str:
    """Format the x, y of a waypoint in metres, for the log."""
    return f"({waypoint[WP.X] / scale:.2f}, {waypoint[WP.Y] / scale:.2f}) m"


def _authored_waypoints(
    manual_actors: list[Actor], users_only: bool
) -> list[tuple[int, NDArray[np.float64]]]:
    """Return the batch-0 waypoints of the actors that have any, by index in the list."""
    return [
        (idx, a.batches[0].waypoints)
        for idx, a in enumerate(manual_actors)
        if (isinstance(a, MobilityUser) or not users_only)
        and a.batches
        and a.batches[0].waypoints is not None
        and len(a.batches[0].waypoints) > 0
    ]


def _place_manual_2d_waypoints(
    rrt_solver: RRTSolver, manual_actors: list[Actor], scale: float
) -> dict[int, NDArray[np.float64]]:
    """Apply the outdoor rule to the authored waypoints of manual 2D users.

    Manual users are outdoor only.  A 2D waypoint is placed on the outdoor
    surface under its x, y (``RRTSolver.outdoor_surface``): the roof when
    x, y lies in a building footprint, the ground otherwise; x and y never
    change.  A user with any waypoint in a footprint is static at its first
    waypoint: its batch-0 waypoints become that waypoint alone, with speed
    0, the waypoints a user standing there is authored with.  A user with
    no waypoint in a footprint is left exactly as it is, and so is every
    scatterer in ``manual_actors``: the rule is for users.

    Logs a line per user placed on a roof and per user made static (see
    ``_log_capped``) and one summary line, none when there is no user.

    Returns:
        By index in ``manual_actors``, for the users whose first waypoint is
        placed on a roof only: the roof z of their remaining waypoint.
    """
    authored = _authored_waypoints(manual_actors, users_only=True)
    if not authored:
        return {}
    counts = [len(wps) for _, wps in authored]
    surface_z, on_roof = rrt_solver.outdoor_surface(np.vstack([w[:, WP.XYZ] for _, w in authored]))
    splits = np.cumsum(counts)[:-1]
    roof_lines: list[str] = []
    static_lines: list[str] = []
    dropped = 0
    placed: dict[int, NDArray[np.float64]] = {}
    for (idx, wps), zs, roofs in zip(
        authored, np.split(surface_z, splits), np.split(on_roof, splits)
    ):
        if not roofs.any():
            continue
        actor = manual_actors[idx]
        if len(wps) > 1 or wps[0, WP.SPEED] > 0.0:
            k = int(np.argmax(roofs))
            static_lines.append(
                f"UE {_manual_actor_id(actor)}: waypoint {k} at {_xy_m(wps[k], scale)} lies inside "
                "a building footprint; a rooftop UE is static, its movement is rejected "
                f"({len(wps) - 1} waypoints dropped)"
            )
            dropped += len(wps) - 1
            first = wps[:1].copy()
            first[0, WP.SPEED] = 0.0
            actor.batches[0].waypoints = first
            if not roofs[0]:
                continue
        roof_lines.append(
            f"UE {_manual_actor_id(actor)}: waypoint 0 at {_xy_m(wps[0], scale)} lies inside a "
            f"building footprint; placed on the roof at z = {zs[0] / scale:.2f} m "
            "(manual users are outdoor only)"
        )
        placed[idx] = zs[:1].copy()
    _log_capped(roof_lines, "manual 2-D waypoints placed on roofs")
    _log_capped(static_lines, "manual 2-D users made static")
    summary = (
        f"{len(roof_lines)} of {sum(counts)} manual 2-D waypoints placed on roofs; "
        f"{len(static_lines)} manual 2-D users made static ({dropped} waypoints dropped); "
        "manual users are outdoor only"
    )
    if roof_lines or static_lines:
        logging.warning(summary)
    else:
        logging.info(summary)
    return placed


def _flag_manual_3d_waypoints_inside(
    rrt_solver: RRTSolver, manual_actors: list[Actor], scale: float
) -> None:
    """Log the authored 3D waypoints of manual users that lie inside a building.

    A 3D waypoint is never moved: its z is the user's (a flying user).  A
    waypoint from which a ray straight up hits a building, the engine's
    inside test (``RRTSolver.inside_buildings``), gets a line (see
    ``_log_capped``); one summary line follows.  Scatterers are not checked.
    """
    authored = _authored_waypoints(manual_actors, users_only=True)
    if not authored:
        return
    counts = [len(wps) for _, wps in authored]
    inside = rrt_solver.inside_buildings(np.vstack([w[:, WP.XYZ] for _, w in authored]))
    lines = [
        f"UE {_manual_actor_id(manual_actors[idx])}: 3-D waypoint {k} at "
        f"({wps[k, WP.X] / scale:.2f}, {wps[k, WP.Y] / scale:.2f}, {wps[k, WP.Z] / scale:.2f}) m "
        "is inside a building; manual users are outdoor only, the position is kept"
        for (idx, wps), flags in zip(authored, np.split(inside, np.cumsum(counts)[:-1]))
        for k in np.flatnonzero(flags)
    ]
    _log_capped(lines, "manual 3-D waypoints inside buildings")
    summary = (
        f"{len(lines)} of {sum(counts)} manual 3-D waypoints inside buildings, positions kept; "
        "manual users are outdoor only"
    )
    if lines:
        logging.warning(summary)
    else:
        logging.info(summary)


def _surface_rows(surface_z: NDArray[np.float64] | None, n_rows: int) -> NDArray[np.float64]:
    """One z per row: the placed z of the leading (authored) rows, NaN elsewhere."""
    rows = np.full(n_rows, np.nan)
    if surface_z is not None:
        rows[: len(surface_z)] = surface_z
    return rows


def _manual_route(
    rrt_solver: RRTSolver,
    waypoints: NDArray[np.float64],
    spawn_zone: SpawnZone,
    surface_z: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """``waypoint_rrt`` of one manual actor, its placed waypoints kept where they are.

    Each leg is walked at exactly its waypoint's speed (``hold_waypoint_speeds``):
    a leg that detours around a building arrives later rather than walking
    faster than the authored speed. Pauses are held as authored.
    """
    if surface_z is None:
        return cast(
            NDArray[np.float64],
            rrt_solver.waypoint_rrt(
                waypoints=waypoints, local_spawn_zone=spawn_zone, hold_waypoint_speeds=True
            ),
        )
    return cast(
        NDArray[np.float64],
        rrt_solver.waypoint_rrt(
            waypoints=rrt_solver.project_waypoints(
                waypoints, _surface_rows(surface_z, len(waypoints))
            ),
            local_spawn_zone=spawn_zone,
            project_waypoints=False,
            hold_waypoint_speeds=True,
        ),
    )


def _static_manual_routes(
    rrt_solver: RRTSolver,
    static: list[tuple[int, NDArray[np.float64]]],
    placed: dict[int, NDArray[np.float64]],
) -> list[NDArray[np.float64]]:
    """``static_waypoint_paths`` of the deferred actors, placed waypoints kept where they are."""
    waypoints_list = [wps for _, wps in static]
    if not any(idx in placed for idx, _ in static):
        return cast(list[NDArray[np.float64]], rrt_solver.static_waypoint_paths(waypoints_list))
    surface_z = np.concatenate([_surface_rows(placed.get(idx), len(wps)) for idx, wps in static])
    projected = rrt_solver.project_waypoints(np.vstack(waypoints_list), surface_z)
    counts = [len(wps) for wps in waypoints_list]
    return cast(
        list[NDArray[np.float64]],
        rrt_solver.static_waypoint_paths(
            np.split(projected, np.cumsum(counts)[:-1]), project_waypoints=False
        ),
    )


def _stands_still(waypoints: NDArray[np.float64]) -> bool:
    """Whether a manual actor stands at its first waypoint as authored.

    One waypoint at speed <= 0, or two or more whose legs are all static
    (``RRTSolver.pairs_are_static``): the route is the static one at the
    authored waypoints whatever an extension would append, since the
    trajectory sampler stops at the first waypoint of speed 0.
    """
    if len(waypoints) == 1:
        return bool(waypoints[0, WP.SPEED] <= 0.0)
    return bool(RRTSolver.pairs_are_static(waypoints))


def _static_legs(
    idx: int, waypoints: NDArray[np.float64], placed: dict[int, NDArray[np.float64]]
) -> NDArray[np.float64]:
    """Return the waypoints of an actor that stands still as static legs.

    A lone waypoint becomes the static leg from it to itself, and a placed
    (roof) z of that waypoint, ``placed[idx]``, covers both rows; two or
    more waypoints are their own legs.
    """
    if len(waypoints) > 1:
        return waypoints
    if idx in placed:
        placed[idx] = np.repeat(placed[idx][:1], 2)
    return np.repeat(waypoints, 2, axis=0)


def _clear_points_unless_standing(
    *,
    rrt_solver: RRTSolver,
    rrt_cfg: RRTConfig,
    waypoints: NDArray[np.float64],
    scale: float,
    is_3d: bool,
    rng: np.random.Generator,
) -> NDArray[np.float64] | None:
    """Return the actor's outdoor clear points, None when it stands still and has none.

    ``_sample_clear_points_from_waypoints`` with the same draws.  When the
    sampling box around the waypoints holds no outdoor clear point, an
    actor that stands still as authored gets None (it needs no points);
    any other actor gets the sampling's MobilityError, as before.
    """
    try:
        return _sample_clear_points_from_waypoints(
            rrt_solver=rrt_solver,
            rrt_cfg=rrt_cfg,
            waypoints=waypoints,
            scale=scale,
            is_3d=is_3d,
            rng=rng,
        )
    except MobilityError:
        if _stands_still(waypoints):
            return None
        raise


def _extension_goals(
    rrt_solver: RRTSolver, waypoints: NDArray[np.float64], clear_points: NDArray[np.float64]
) -> tuple[NDArray[np.float64], bool]:
    """Return the clear points an actor's route may be extended to, and whether they are joined.

    The clear points are sampled in a box around the authored waypoints with
    no regard to what stands between: in a city of closed blocks most of them
    lie on the far side of a wall, in another courtyard or another street.
    ``RRTSolver.connected_points`` keeps the ones a chain of clear straight
    legs joins to the last authored waypoint.  When it joins none (an
    enclosure too tight for a clear point, or terrain the straight legs
    cannot follow), the ``_FALLBACK_GOALS`` nearest points are returned
    instead, for the RRT to try; the flag tells the two apart.
    """
    unique = np.unique(clear_points, axis=0)
    last = waypoints[-1, WP.XYZ]
    joined = rrt_solver.connected_points(last, unique)
    if joined.any():
        return unique[joined], True
    order = np.argsort(np.linalg.norm(unique[:, :2] - last[:2], axis=1))
    return unique[order[:_FALLBACK_GOALS]], False


def _route_without_extension(
    *,
    rrt_solver: RRTSolver,
    rrt_cfg: RRTConfig,
    m_actor: Actor,
    waypoints: NDArray[np.float64],
    scale: float,
    is_3d: bool,
    rng: np.random.Generator,
    placed_z: NDArray[np.float64] | None,
) -> NDArray[np.float64] | None:
    """Route an actor along its authored waypoints alone, once no extension could be routed.

    One waypoint: None, the caller makes the actor static there.  Two or
    more: their route, the actor stands at the last one for the rest of the
    duration (``sample_trajectory`` holds the last position).  Raises
    MobilityError when the authored legs themselves cannot be routed: that
    is an authoring problem, not a sampling one.
    """
    if len(waypoints) < 2:
        return None
    if RRTSolver.pairs_are_static(waypoints):
        return None
    zone = SpawnZone.from_waypoints(
        waypoints=waypoints,
        rng=rng,
        buffer=50.0 * scale,
        z_bounds=_z_bounds(waypoints, rrt_cfg, is_3d),
        scale=scale,
    )
    path = _manual_route(rrt_solver, waypoints, zone, placed_z)
    if len(path) == 0:
        raise MobilityError(
            f"RRT: No valid path found for manual actor {_manual_actor_id(m_actor)} between "
            "its authored waypoints. A waypoint cannot be reached from the one before it: "
            "it may be enclosed by buildings, off the terrain, or on the far side of a "
            "building beyond the 50 m planning window around the route. Manual actors are "
            "outdoor only; a waypoint inside a building cannot be reached."
            + (
                " This may also occur if a waypoint is too close to the terrain (alt=0); "
                "2D to 3D UEs are not currently supported."
                if is_3d
                else ""
            )
        )
    return path


def _routed_extension(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    rrt_solver: RRTSolver,
    rrt_cfg: RRTConfig,
    m_actor: Actor,
    waypoints: NDArray[np.float64],
    goals: NDArray[np.float64],
    joined: bool,
    default_speed: float,
    duration: float,
    scale: float,
    is_3d: bool,
    rng: np.random.Generator,
    placed_z: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Extend an actor's waypoints to the duration and route them, re-drawing on failure.

    Returns ``(path, None)`` when a route was found, ``(None, waypoints)``
    when the extended waypoints are all static (``RRTSolver.pairs_are_static``,
    the caller projects them with the other static actors) and
    ``(None, None)`` when no route was found in ``_EXTENSION_ATTEMPTS`` draws.
    The goals are drawn within ``max(2 * remaining, 10 m)`` of the route,
    ``remaining`` being what the actor still has to walk past its authored
    legs.  When the authored legs cover the duration already there is
    nothing to re-draw: one failed attempt is the answer.  When the goals
    are one point only, the extension ends on it short of the duration
    (``extend_waypoints``): the route is returned and the actor stands at
    its end, with a WARNING; a lone waypoint with no goal but itself gets
    ``(None, None)``, there is nothing to route.
    """
    authored_dist = float(np.linalg.norm(np.diff(waypoints[:, WP.XYZ], axis=0), axis=1).sum())
    leg_speed = waypoints[-1, WP.SPEED]
    remaining = (leg_speed if leg_speed > 0.0 else default_speed) * duration - authored_dist
    goal_radius = max(2.0 * remaining, 10.0 * scale)
    for attempt in range(_EXTENSION_ATTEMPTS):
        extended_wps = extend_waypoints(
            waypoints=waypoints,
            clear_points=goals,
            speed=default_speed,
            duration=duration,
            rng=rng,
            goal_radius=goal_radius,
        )
        if len(extended_wps) < 2:
            return None, None
        if RRTSolver.pairs_are_static(extended_wps):
            return None, extended_wps
        m_spawn_zone = SpawnZone.from_waypoints(
            waypoints=extended_wps,
            rng=rng,
            buffer=50.0 * scale,
            z_bounds=_z_bounds(extended_wps, rrt_cfg, is_3d),
            scale=scale,
        )
        route = _manual_route(rrt_solver, extended_wps, m_spawn_zone, placed_z)
        if len(route) > 0:
            extended_dist = float(
                np.linalg.norm(np.diff(extended_wps[:, WP.XYZ], axis=0), axis=1).sum()
            )
            if extended_dist < authored_dist + remaining - 1e-6:
                logging.warning(
                    f"UE {_manual_actor_id(m_actor)}: one clear point only is reachable from "
                    f"its last waypoint at {_xy_m(waypoints[-1], scale)}; the UE walks to it, "
                    f"at {_xy_m(extended_wps[-1], scale)}, and stands there for the rest of "
                    "the duration."
                )
            return route, None
        if len(extended_wps) == len(waypoints):
            # nothing was appended: the authored legs themselves failed
            return None, None
        logging.debug(
            f"RRT: manual actor {_manual_actor_id(m_actor)}: no route to extension goal at "
            f"{_xy_m(extended_wps[len(waypoints)], scale)} (attempt {attempt + 1} of "
            f"{_EXTENSION_ATTEMPTS}, {'joined' if joined else 'nearest'} candidates)"
        )
    return None, None


def _z_bounds(
    waypoints: NDArray[np.float64], rrt_cfg: RRTConfig, is_3d: bool
) -> tuple[float, float] | None:
    """The z bounds of a 3D actor's sampling zone around its waypoints; None in 2D."""
    if not is_3d:
        return None
    zs = waypoints[:, WP.Z]
    z_margin = rrt_cfg.step_size * 10.0
    return (float(zs.min() - z_margin), float(zs.max() + z_margin))


def _ends_standing(path: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the route with its final row at speed 0: the actor stands at its end.

    That row is the last waypoint, authored or drawn, whose SPEED is the pace
    of a leg that does not exist (``extend_waypoints`` reads it as the pace
    to extend at), and ``sample_trajectory`` reports the last row's speed at
    every sample once the schedule has run out.  A route that ends before
    the duration would otherwise freeze the actor at a speed > 0.  The route
    is ``waypoint_rrt``'s own array, never the authored waypoints.
    """
    path[-1, WP.SPEED] = 0.0
    return path


def _run_manual_trajectories(
    *,
    rrt_solver: RRTSolver,
    rrt_cfg: RRTConfig,
    manual_actors: list[Actor],
    min_speed: float,
    max_speed: float,
    scale: float,
    duration: float,
    is_3d: bool,
    rng: np.random.Generator,
) -> list[tuple[int, int, NDArray[np.float64]]]:
    """Build manual-user RRT trajectories. One place for all engines.

    The random draws happen actor by actor in the loop, in the same order
    whatever the actors are.  Actors whose legs are all static (see
    ``RRTSolver.pairs_are_static``) need no sampling; their waypoints are
    projected together after the loop, one launch for all of them.  An
    actor that stands still as authored (``_stands_still``) and has no
    outdoor clear point around it, a user on a roof wider than the
    sampling box, needs none: it joins them with its authored waypoints
    (``_static_legs``) instead of stopping the run.

    Manual users are outdoor only.  Before the loop, 2D users get the
    outdoor rule (``_place_manual_2d_waypoints``: a user with a waypoint in
    a building footprint becomes static at its first waypoint, on the roof
    when that waypoint is in a footprint) and 3D users are checked
    (``_flag_manual_3d_waypoints_inside``, nothing moves).  The draws use
    the authored waypoints as they are; a roof z is applied to the route
    only, after the terrain projection of the other waypoints, so an actor
    with no waypoint on a roof is routed exactly as without the rule.

    An actor whose authored route is shorter than ``speed * duration`` is
    extended with goals drawn from the clear points around it.  Only the
    clear points joined to its last waypoint by clear straight legs are
    candidates (``_extension_goals``), drawn near the route rather than
    anywhere in the sampling box; a route that still fails is re-drawn
    ``_EXTENSION_ATTEMPTS`` times.  When no extension can be routed (the
    waypoint is enclosed by buildings, a courtyard with no clear point in
    it), the actor follows its authored waypoints alone and stands at the
    last one, with a WARNING (``_route_without_extension``); only authored
    waypoints that cannot be reached raise MobilityError.

    Every route ends at speed 0 (``_ends_standing``): a route that ends
    before the duration, the authored legs alone or an extension to one
    reachable point, has the actor standing, not frozen at the last
    waypoint's speed.
    """
    if len(manual_actors) == 0:
        return []
    placed: dict[int, NDArray[np.float64]] = {}
    if is_3d:
        _flag_manual_3d_waypoints_inside(rrt_solver, manual_actors, scale)
    else:
        placed = _place_manual_2d_waypoints(rrt_solver, manual_actors, scale)
    paths: list[NDArray[np.float64] | None] = [None] * len(manual_actors)
    static: list[tuple[int, NDArray[np.float64]]] = []
    for idx, m_actor in enumerate(manual_actors):
        m_actor_wps = m_actor.batches[0].waypoints
        if m_actor_wps is None:
            raise MobilityError("Manual actor has no authored waypoints to follow")
        default_speed = rng.uniform(min_speed, max_speed) * scale
        actor_clear_pts = _clear_points_unless_standing(
            rrt_solver=rrt_solver,
            rrt_cfg=rrt_cfg,
            waypoints=m_actor_wps,
            scale=scale,
            is_3d=is_3d,
            rng=rng,
        )
        if actor_clear_pts is None:
            static.append((idx, _static_legs(idx, m_actor_wps, placed)))
            continue
        goals, joined = _extension_goals(rrt_solver, m_actor_wps, actor_clear_pts)
        path, static_wps = _routed_extension(
            rrt_solver=rrt_solver,
            rrt_cfg=rrt_cfg,
            m_actor=m_actor,
            waypoints=m_actor_wps,
            goals=goals,
            joined=joined,
            default_speed=default_speed,
            duration=duration,
            scale=scale,
            is_3d=is_3d,
            rng=rng,
            placed_z=placed.get(idx),
        )
        if static_wps is not None:
            static.append((idx, static_wps))
            continue
        if path is None:
            logging.warning(
                f"UE {_manual_actor_id(m_actor)}: no outdoor route from its last waypoint at "
                f"{_xy_m(m_actor_wps[-1], scale)} to any clear point around it "
                f"({len(goals)} candidates, {_EXTENSION_ATTEMPTS} attempts); the waypoint is "
                "probably enclosed by buildings. The UE follows its authored waypoints "
                "and stands at the last one."
            )
            path = _route_without_extension(
                rrt_solver=rrt_solver,
                rrt_cfg=rrt_cfg,
                m_actor=m_actor,
                waypoints=m_actor_wps,
                scale=scale,
                is_3d=is_3d,
                rng=rng,
                placed_z=placed.get(idx),
            )
            if path is None:
                static.append((idx, _static_legs(idx, m_actor_wps, placed)))
                continue
        paths[idx] = path
    static_paths = _static_manual_routes(rrt_solver, static, placed)
    for (idx, _), path in zip(static, static_paths):
        paths[idx] = path
    return [
        (0, _manual_actor_id(m_actor), _ends_standing(path))
        for m_actor, path in zip(manual_actors, paths)
        if path is not None
    ]


def _speed_bounds(params: MobilityParams) -> tuple[float, float]:
    """The (min, max) UE speed of ``params`` in stage units per second."""
    return (params.min_speed * params.scale, params.max_speed * params.scale)


class RRT2Engine(MobilityEngine):
    """RRT2 engine."""

    def __init__(self, params: MobilityParams):
        """Initialize the RRT2 engine."""
        super().__init__(params)
        self._rrt_cfg = _rrt_cfg.for_scale(self._params.scale)
        self._speed_bounds = _speed_bounds(self._params)
        self._rrt_solver = RRTSolver(
            is_3d=False,
            terrain_mesh_id=self._params.terrain_mesh_id,
            buildings_mesh_id=self._params.buildings_mesh_id,
            global_spawn_zone=self._params.global_spawn_zone,
            rrt_cfg=self._rrt_cfg,
            rng=self._params.rng,
            speed_bounds=self._speed_bounds,
        )

    def run(self) -> EngineOutput:
        """Run the RRT2 engine."""
        # Generate outdoor clear points to be used for manual / procedural outdoor users
        sample_outdoor = partial(
            sample_2d_outdoor_points,
            buildings_mesh_id=self._params.buildings_mesh_id,
            terrain_mesh_id=self._params.terrain_mesh_id,
            spawn_zone=self._params.global_spawn_zone,
            point_clearance=self._rrt_cfg.point_clearance,
            z_offset=self._rrt_cfg.raycast_dist,
            raycast_dist=self._rrt_cfg.raycast_dist * 2.0,
            ground_offset=self._rrt_cfg.ground_offset,
            raycast_overshoot=self._rrt_cfg.raycast_overshoot,
            rng=self._params.rng,
        )
        o_clear_pts = sample_outdoor(n_samples=self._rrt_cfg.n_outdoor_point_samples)

        # Generate manual trajectories and users
        manual_outdoor_users_trajectories = _run_manual_trajectories(
            rrt_solver=self._rrt_solver,
            rrt_cfg=self._rrt_cfg,
            manual_actors=self._params.manual_outdoor_2d_users,
            min_speed=self._params.min_speed,
            max_speed=self._params.max_speed,
            scale=self._params.scale,
            duration=self._params.duration,
            is_3d=False,
            rng=self._params.rng,
        )
        manual_outdoor_users = _generate_manual_actors(
            mobility_data=manual_outdoor_users_trajectories,
            manual_actors=self._params.manual_outdoor_2d_users,
            batches=self._params.batches,
            duration=self._params.duration,
            interval=self._params.interval,
            slot_symbol_mode=self._params.enable_slot_symbol_mode,
            slots_per_batch=self._params.slots_per_batch,
            samples_per_slot=self._params.samples_per_slot,
        )

        # Procedural starts keep clear of the manual users' starts and of the
        # users the engines before this one placed
        occupied = _occupied_per_batch(
            _placed_starts(manual_outdoor_users_trajectories, self._params.manual_outdoor_3d_users),
            self.placed_starts,
            self._params.batches,
        )

        # Generate procedural outdoor trajectories and users
        procedural_outdoor_users_trajectories = _run_procedural_trajectories(
            rrt_solver=self._rrt_solver,
            clear_points=o_clear_pts,
            batches=self._params.batches,
            num_actors=self._params.num_procedural_outdoor_2d_users,
            min_speed=self._params.min_speed,
            max_speed=self._params.max_speed,
            scale=self._params.scale,
            duration=self._params.duration,
            rng=self._params.rng,
            occupied=occupied,
            sample_more=sample_outdoor,
        )
        procedural_outdoor_users = _generate_procedural_actors(
            mobility_data=procedural_outdoor_users_trajectories,
            duration=self._params.duration,
            interval=self._params.interval,
            slot_symbol_mode=self._params.enable_slot_symbol_mode,
            slots_per_batch=self._params.slots_per_batch,
            samples_per_slot=self._params.samples_per_slot,
            indoor=False,
        )

        procedural_indoor_users = []
        if self._params.num_procedural_indoor_2d_users > 0:
            indoor_solver = RRTSolver(
                is_3d=False,
                terrain_mesh_id=self._params.terrain_mesh_id,
                buildings_mesh_id=self._params.buildings_mesh_id,
                global_spawn_zone=self._params.global_spawn_zone,
                rrt_cfg=self._rrt_cfg,
                rng=self._params.rng,
                require_indoor=True,
                speed_bounds=self._speed_bounds,
            )
            # Generate indoor clear points to be used for procedural indoor users
            sample_indoor = partial(
                sample_2d_indoor_points,
                buildings_mesh_id=self._params.buildings_mesh_id,
                terrain_mesh_id=self._params.terrain_mesh_id,
                spawn_zone=self._params.global_spawn_zone,
                point_clearance=self._rrt_cfg.point_clearance,
                z_offset=0.0,
                raycast_dist=self._rrt_cfg.raycast_dist,
                ground_offset=self._rrt_cfg.ground_offset,
                raycast_overshoot=self._rrt_cfg.raycast_overshoot,
                rng=self._params.rng,
            )
            i_clear_pts = sample_indoor(n_samples=self._rrt_cfg.n_indoor_point_samples)

            # Generate procedural indoor trajectories and users if there are any clear points found
            procedural_indoor_users_trajectories = _run_procedural_trajectories(
                rrt_solver=indoor_solver,
                clear_points=i_clear_pts,
                batches=self._params.batches,
                num_actors=self._params.num_procedural_indoor_2d_users,
                min_speed=self._params.min_speed,
                max_speed=self._params.max_speed,
                scale=self._params.scale,
                duration=self._params.duration,
                rng=self._params.rng,
                # indoor starts also keep clear of this run's outdoor starts
                occupied=_with_trajectory_starts(occupied, procedural_outdoor_users_trajectories),
                sample_more=sample_indoor,
            )
            procedural_indoor_users = _generate_procedural_actors(
                mobility_data=procedural_indoor_users_trajectories,
                duration=self._params.duration,
                interval=self._params.interval,
                slot_symbol_mode=self._params.enable_slot_symbol_mode,
                slots_per_batch=self._params.slots_per_batch,
                samples_per_slot=self._params.samples_per_slot,
                indoor=True,
            )
            # An indoor user whose samples leave building coverage is dropped,
            # as an actor without a route is: one bad route does not fail the run.
            covered_users: list[MobilityUser | MobilityScatterer] = []
            for user in cast(list[MobilityUser], procedural_indoor_users):
                if all(
                    np.all(indoor_solver.inside_buildings(batch.samples[:, SMP.XYZ]))
                    for batch in user.batches
                ):
                    covered_users.append(user)
                else:
                    logging.warning(
                        f"Indoor trajectory for user {user.user_id} leaves building "
                        "coverage, dropping the user."
                    )
            procedural_indoor_users = covered_users

        return EngineOutput(
            # both calls above leave `scatterer` at its default, so every actor
            # generated here is a user
            procedural_users=cast(
                list[MobilityUser], procedural_outdoor_users + procedural_indoor_users
            ),
            manual_users=manual_outdoor_users,
        )


class RRT3Engine(MobilityEngine):
    """RRT3 engine."""

    def __init__(self, params: MobilityParams):
        """Initialize the RRT3 engine."""
        super().__init__(params)
        self._rrt_cfg = _rrt_cfg.for_scale(self._params.scale)
        self._speed_bounds = _speed_bounds(self._params)
        self._rrt_solver = RRTSolver(
            is_3d=True,
            terrain_mesh_id=self._params.terrain_mesh_id,
            buildings_mesh_id=self._params.buildings_mesh_id,
            global_spawn_zone=self._params.global_spawn_zone,
            rrt_cfg=self._rrt_cfg,
            rng=self._params.rng,
            speed_bounds=self._speed_bounds,
        )

    def run(self) -> EngineOutput:
        """Run the RRT3 engine."""
        # Generate manual outdoor trajectories and users
        manual_outdoor_users_trajectories = _run_manual_trajectories(
            rrt_solver=self._rrt_solver,
            rrt_cfg=self._rrt_cfg,
            manual_actors=self._params.manual_outdoor_3d_users,
            min_speed=self._params.min_speed,
            max_speed=self._params.max_speed,
            scale=self._params.scale,
            duration=self._params.duration,
            is_3d=True,
            rng=self._params.rng,
        )
        manual_outdoor_users = _generate_manual_actors(
            mobility_data=manual_outdoor_users_trajectories,
            manual_actors=self._params.manual_outdoor_3d_users,
            batches=self._params.batches,
            duration=self._params.duration,
            interval=self._params.interval,
            slot_symbol_mode=self._params.enable_slot_symbol_mode,
            slots_per_batch=self._params.slots_per_batch,
            samples_per_slot=self._params.samples_per_slot,
        )

        # Generate manual outdoor scatterers trajectories and scatterers
        manual_outdoor_scatterers_trajectories = _run_manual_trajectories(
            rrt_solver=self._rrt_solver,
            rrt_cfg=self._rrt_cfg,
            manual_actors=self._params.manual_outdoor_3d_scatterers,
            min_speed=self._params.min_speed,
            max_speed=self._params.max_speed,
            scale=self._params.scale,
            duration=self._params.duration,
            is_3d=True,
            rng=self._params.rng,
        )
        manual_outdoor_scatterers = _generate_manual_actors(
            mobility_data=manual_outdoor_scatterers_trajectories,
            manual_actors=self._params.manual_outdoor_3d_scatterers,
            batches=self._params.batches,
            duration=self._params.duration,
            interval=self._params.interval,
            slot_symbol_mode=self._params.enable_slot_symbol_mode,
            slots_per_batch=self._params.slots_per_batch,
            samples_per_slot=self._params.samples_per_slot,
        )

        return EngineOutput(
            manual_users=manual_outdoor_users,
            manual_scatterers=manual_outdoor_scatterers,
        )

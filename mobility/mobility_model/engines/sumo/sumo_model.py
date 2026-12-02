# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SUMO model."""

from __future__ import annotations
import sys
import importlib
import subprocess
import json
import heapq
import logging
import numpy as np
from numpy.typing import NDArray
import xml.etree.ElementTree as eTree
from collections import defaultdict
from typing import Optional, List, TYPE_CHECKING
from pathlib import Path

from mobility_model.engines.sumo.sumo_config import SumoTools
from mobility_model.config import MobilityError
from mobility_model.start_separation import (
    MIN_START_SEPARATION_M,
    count_close_pairs,
    select_separated_starts,
)

if TYPE_CHECKING:
    # Type checkers see the real modules, so annotations below resolve normally.
    # At runtime they are loaded lazily instead -- SUMO's python bindings ship with
    # a SUMO installation rather than from PyPI, so importing them at module scope
    # would make this package unimportable on a machine without SUMO.
    import libsumo as traci
    import sumolib
    from tqdm import tqdm
else:

    class _LazySumoModule:  # pylint: disable=too-few-public-methods
        """Defer a SUMO import until the first attribute access."""

        def __init__(self, module_name):
            """Remember the module name; nothing is imported yet."""
            self._module_name = module_name
            self._module = None

        def __getattr__(self, attr):
            """Import the module on first use and forward the attribute lookup."""
            if self._module is None:
                try:
                    self._module = importlib.import_module(self._module_name)
                except ImportError as exc:
                    raise MobilityError(
                        f"SUMO urban mobility requires '{self._module_name}', which is "
                        "not installed. Install SUMO and put its tools directory on "
                        "PYTHONPATH (SUMO_HOME/tools), or disable urban mobility."
                    ) from exc
            return getattr(self._module, attr)

    traci = _LazySumoModule("libsumo")
    sumolib = _LazySumoModule("sumolib")

    try:
        from tqdm import tqdm
    except ImportError:  # progress bars are cosmetic

        def tqdm(iterable, **_kwargs):
            """No-op stand-in used when tqdm is not installed."""
            return iterable


# Allow enough time for all actors to complete their routes
SIMULATION_DURATION_MULTIPLIER = 5

# Overgenerate number of trips to ensure enough valid routes
VEHICLE_TRIP_MULTIPLIER = 100
PEDESTRIAN_TRIP_MULTIPLIER = 100

# Number of landmark edges whose shortest-path trees approximate each edge's
# longest route (higher gives more route variety at a small extra cost).
NUM_ROUTE_LANDMARKS = 8

# Minimum distance (metres) between the departure points of two kept
# pedestrians, measured on the lane centre line. randomTrips draws departure
# positions uniformly along the walkable edges, so on a small spawn zone a few
# of 100 pedestrians would otherwise start within centimetres of each other and
# overlap as UEs. At insertion SUMO moves each pedestrian sideways onto one of
# the sidewalk's stripes, up to about a metre off the centre line, so the
# spacing carries that margin on top of the start separation every engine keeps.
PEDESTRIAN_LATERAL_MARGIN_M = 1.0
PEDESTRIAN_MIN_START_SEPARATION_M = MIN_START_SEPARATION_M + PEDESTRIAN_LATERAL_MARGIN_M


def simulation_timesteps(duration: float, interval: float) -> tuple[int, int]:
    """Samples one trajectory needs, and the most SUMO steps run to find them.

    A trajectory sampled every ``interval`` seconds over ``duration`` seconds has
    a sample at both ends, so ``duration / interval + 1`` of them.
    """
    target_timesteps = round(duration / interval) + 1
    return target_timesteps, target_timesteps * SIMULATION_DURATION_MULTIPLIER


def _point_along_polyline(
    shape: list[tuple[float, float]] | NDArray[np.float64], offset: float
) -> tuple[float, float]:
    """Return the point at ``offset`` metres along a polyline, clamped to its ends."""
    pts = np.asarray(shape, dtype=np.float64)[:, :2]
    if len(pts) < 2:
        return float(pts[0, 0]), float(pts[0, 1])
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    offset = float(np.clip(offset, 0.0, cum[-1]))
    i = int(np.clip(np.searchsorted(cum, offset, side="right") - 1, 0, len(seg) - 1))
    frac = 0.0 if seg_len[i] == 0.0 else (offset - cum[i]) / seg_len[i]
    p = pts[i] + frac * seg[i]
    return float(p[0]), float(p[1])


def _pedestrian_start_positions(
    net: sumolib.net.Net, persons: list[eTree.Element]
) -> NDArray[np.float64]:
    """Return the departure x, y (network metres) of each person's walk; NaN where unknown.

    The point lies on the first walkable lane of the walk's first edge, at the
    person's ``departPos`` (the attribute randomTrips writes for
    ``--random-departpos``). The lateral stripe SUMO picks at insertion is not
    known here, so the point is on the lane centre line.
    """
    starts = np.full((len(persons), 2), np.nan)
    for i, person in enumerate(persons):
        walk = person.find("walk")
        edges = (walk.get("edges") or "").split() if walk is not None else []
        if not edges or not net.hasEdge(edges[0]):
            continue
        edge = net.getEdge(edges[0])
        lane = next((ln for ln in edge.getLanes() if ln.allows("pedestrian")), edge.getLane(0))
        try:
            depart_pos = float(person.get("departPos") or 0.0)
        except ValueError:
            depart_pos = 0.0
        starts[i] = _point_along_polyline(lane.getShape(), depart_pos)
    return starts


def _net_positions(net: sumolib.net.Net, latlon: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the network x, y (metres) of each (lat, lon) row."""
    rows = np.asarray(latlon, dtype=np.float64).reshape(-1, 2)
    xy = [net.convertLonLat2XY(lon, lat) for lat, lon in rows]
    return np.asarray(xy, dtype=np.float64).reshape(-1, 2)


def _generate_pedestrian_routes(
    sumo_random_trips_tool: Path,
    sumo_net_file_path: Path,
    trips_output_file_path: Path,
    routes_output_file_path: Path,
    num_pedestrians: int,
    duration: float,
    seed: int,
    max_distance: float | None = None,
    occupied_latlon: NDArray[np.float64] | None = None,
) -> None:
    """Generate pedestrian routes.

    ``occupied_latlon`` are (lat, lon) positions already taken by other users;
    the kept pedestrians depart at least the minimum spacing away from them.
    """
    if num_pedestrians <= 0:
        return

    ped_period = duration / (num_pedestrians * PEDESTRIAN_TRIP_MULTIPLIER)

    cmd_str = [
        sys.executable,
        str(sumo_random_trips_tool),
        "--net-file",
        str(sumo_net_file_path),
        "--begin",
        "0",
        "--end",
        f"{duration}",
        "--output-trip-file",
        str(trips_output_file_path),
        "--route-file",
        str(routes_output_file_path),
        "--prefix",
        "pedestrian_",
        "--period",
        f"{ped_period}",
        "--pedestrians",
        "--seed",
        str(seed),
        "--validate",
        "--random-departpos",
        "--random-arrivalpos",
    ]
    if max_distance:
        cmd_str += ["--max-distance", str(max_distance)]

    try:
        subprocess.run(cmd_str, check=True)
    except subprocess.CalledProcessError as e:
        raise MobilityError(
            f"Error generating pedestrian routes: {e}."
            f" This may be due to the road network not containing any walkable roads."
        ) from e

    try:
        # Parse and collect pedestrian routes from the generated XML file
        tree = eTree.parse(routes_output_file_path)
        root = tree.getroot()
        persons = root.findall("person")
        _rng = np.random.default_rng(seed)
        # Keep num_pedestrians (fewer if fewer were generated) whose departure
        # points are spread out, rather than an arbitrary subset.
        net = sumolib.net.readNet(str(sumo_net_file_path))
        starts = _pedestrian_start_positions(net, persons)
        occupied = None if occupied_latlon is None else _net_positions(net, occupied_latlon)
        keep = select_separated_starts(
            starts, num_pedestrians, PEDESTRIAN_MIN_START_SEPARATION_M, _rng, occupied
        )
        n_close = count_close_pairs(starts[keep], PEDESTRIAN_MIN_START_SEPARATION_M)
        if n_close:
            logging.warning(
                f"{n_close} pair(s) of pedestrians depart less than "
                f"{PEDESTRIAN_MIN_START_SEPARATION_M} m apart: the walkable network in "
                f"the spawn zone is too small for {len(keep)} separated starts."
            )
        indices_to_keep = set(int(i) for i in keep)
        for idx, person in enumerate(persons):
            if idx not in indices_to_keep:
                root.remove(person)
            else:
                person.set("depart", "0.00")  # All pedestrians depart at time 0
        tree.write(routes_output_file_path, encoding="utf-8")
    except (
        eTree.ParseError,
        IOError,
        OSError,
    ) as e:  # pylint: disable=broad-exception-caught
        raise MobilityError(f"Error parsing pedestrian routes: {e}") from e

    logging.info("Successfully generated pedestrian routes.")


def _generate_vehicle_routes(
    sumo_random_trips_tool: Path,
    sumo_net_file_path: Path,
    trips_output_file_path: Path,
    routes_output_file_path: Path,
    num_vehicles: int,
    duration: float,
    seed: int,
    max_distance: float | None = None,
) -> None:
    """Generate vehicle routes."""
    if num_vehicles <= 0:
        return

    veh_period = duration / (num_vehicles * VEHICLE_TRIP_MULTIPLIER)

    cmd_str = [
        sys.executable,
        str(sumo_random_trips_tool),
        "--net-file",
        str(sumo_net_file_path),
        "--begin",
        "0",
        "--end",
        f"{duration}",
        "--output-trip-file",
        str(trips_output_file_path),
        "--route-file",
        str(routes_output_file_path),
        "--prefix",
        "vehicle_",
        "--period",
        f"{veh_period}",
        "--seed",
        str(seed),
        "--validate",
        "--random-departpos",
        "--random-arrivalpos",
    ]
    if max_distance:
        cmd_str += ["--max-distance", str(max_distance)]

    try:
        subprocess.run(cmd_str, check=True)
    except subprocess.CalledProcessError as e:
        # Log the error message and pass, allowing the simulation to continue
        # without vehicles
        logging.warning(
            f"Error generating vehicle routes: {e}. This may be due to the road network "
            f"not containing any drivable roads."
        )
        return

    try:
        # Parse and collect vehicle routes from the generated XML file
        tree = eTree.parse(routes_output_file_path)
        root = tree.getroot()

        vtype = eTree.Element(
            "vType",
            attrib={
                "id": "car",
                "sigma": "0",  # perfect driving behavior
                "minGap": "5.00",  # extra long cars for a safer distance
            },
        )
        root.insert(0, vtype)

        for v in tqdm(root.findall("vehicle"), desc="Generating vehicle routes"):
            v.set("type", "car")
            v.set("depart", "0.00")  # All vehicles depart at time 0
            v.set("departLane", "best_prob")
            v.set("departPos", "last")
            v.set("departSpeed", "desired")
        tree.write(routes_output_file_path, encoding="utf-8")
        logging.info("Successfully generated vehicle routes.")
    except (
        eTree.ParseError,
        IOError,
        OSError,
    ) as e:  # pylint: disable=broad-exception-caught
        # Log the error message and pass, allowing the simulation to continue
        # without vehicles
        logging.warning(f"Error parsing vehicle routes: {e}")


def _generate_sumocfg(
    sumocfg_file_path: Path,
    pedestrian_routes_output_file_path: Path,
    vehicle_routes_output_file_path: Path,
    trajectory_output_file_path: Path,
    num_pedestrians: int,
    num_vehicles: int,
    duration: float,
    interval: float,
) -> None:
    """Generate SUMO configuration file."""
    if sumocfg_file_path.exists():
        sumocfg_file_path.unlink(missing_ok=True)

    try:
        root = eTree.Element("configuration")

        input_elem = eTree.SubElement(root, "input")
        eTree.SubElement(input_elem, "net-file", {"value": "osm.net.xml"})
        route_files = []
        if num_pedestrians > 0:
            route_files.append(str(pedestrian_routes_output_file_path))
        if num_vehicles > 0:
            route_files.append(str(vehicle_routes_output_file_path))
        eTree.SubElement(input_elem, "route-files", {"value": f"{','.join(route_files)}"})

        time_elem = eTree.SubElement(root, "time")
        eTree.SubElement(time_elem, "begin", {"value": "0"})
        # SUMO runs past the requested duration so that a window in which the
        # actors stay put can be found; _execute_simulation decides when to stop.
        _, max_timesteps = simulation_timesteps(duration, interval)
        eTree.SubElement(time_elem, "end", {"value": f"{max_timesteps * interval}"})
        eTree.SubElement(time_elem, "step-length", {"value": f"{interval}"})

        output_elem = eTree.SubElement(root, "output")
        eTree.SubElement(
            output_elem,
            "fcd-output",
            {"value": str(trajectory_output_file_path)},
        )

        tree = eTree.ElementTree(root)
        tree.write(sumocfg_file_path, encoding="utf-8")

    except eTree.ParseError as e:
        raise MobilityError(f"Failed to generate SUMO configuration file: {e}") from e

    logging.info("Successfully generated SUMO configuration file.")


def _load_route_cache(
    cache_path: Path,
    sumo_net_file_path: Path,
) -> tuple[dict[str, List[str] | None], dict[str, List[str] | None]] | None:
    """Load cached longest-route dicts if they are newer than the network file.

    Lets a rerun on the same bounding box skip preprocessing. The network file is
    rebuilt when the bounding box changes, which makes an older cache invalid.
    """
    if (
        not cache_path.exists()
        or cache_path.stat().st_mtime_ns <= sumo_net_file_path.stat().st_mtime_ns
    ):
        return None
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return (
            defaultdict(list, cached["vehicle"]),
            defaultdict(list, cached["pedestrian"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as e:
        logging.warning(f"Ignoring invalid SUMO route cache {cache_path}: {e}")
        return None


def _save_route_cache(
    cache_path: Path,
    vehicle_longest_route_dict: dict[str, List[str] | None],
    pedestrian_longest_route_dict: dict[str, List[str] | None],
) -> None:
    """Serialize longest-route dicts next to the network for reuse on later runs."""
    try:
        cache_path.write_text(
            json.dumps(
                {
                    "vehicle": vehicle_longest_route_dict,
                    "pedestrian": pedestrian_longest_route_dict,
                }
            ),
            encoding="utf-8",
        )
    except OSError as e:
        logging.warning(f"Failed to write SUMO route cache {cache_path}: {e}")


def _reverse_dijkstra(
    edges_by_id: dict[str, sumolib.net.edge.Edge], landmark_id: str, vclass: str
) -> tuple[dict[str, float], dict[str, str]]:
    """Shortest forward distance and next-hop from every edge toward a landmark.

    Runs Dijkstra on the reversed edge graph starting at ``landmark_id`` (relaxing
    predecessors), so a single pass labels all edges instead of one query per pair.
    """
    dist: dict[str, float] = {landmark_id: 0.0}
    successor: dict[str, str] = {}
    heap: list[tuple[float, str]] = [(0.0, landmark_id)]
    while heap:
        d, uid = heapq.heappop(heap)
        if d > dist.get(uid, float("inf")):
            continue
        for w in edges_by_id[uid].getIncoming():
            wid = w.getID()
            if wid not in edges_by_id or not w.allows(vclass):
                continue
            nd = d + w.getLength()
            if nd < dist.get(wid, float("inf")):
                dist[wid] = nd
                successor[wid] = uid
                heapq.heappush(heap, (nd, wid))
    return dist, successor


def _reconstruct_route(
    start_id: str, landmark_id: str, successor: dict[str, str]
) -> Optional[List[str]]:
    """Rebuild the edge path from ``start_id`` to ``landmark_id`` via next-hops."""
    route = [start_id]
    visited = {start_id}
    while route[-1] != landmark_id:
        nxt = successor.get(route[-1])
        if nxt is None or nxt in visited:
            return None
        visited.add(nxt)
        route.append(nxt)
    return route


def _graph_longest_routes(
    net: sumolib.net.Net, vclass: str, num_landmarks: int = NUM_ROUTE_LANDMARKS
) -> dict[str, List[str] | None]:
    """Approximate each edge's longest route via a few landmark shortest-path trees.

    O(landmarks * E log E) instead of the O(E^2) all-pairs search, at the cost of
    an approximate (rather than exact) longest route -- fine for a keep-moving hint.
    """
    routes: dict[str, List[str] | None] = defaultdict(list)
    edges = [e for e in net.getEdges() if e.allows(vclass)]
    if not edges:
        return routes

    edges_by_id = {e.getID(): e for e in net.getEdges()}
    rng = np.random.default_rng(0)
    idx = rng.choice(len(edges), size=min(num_landmarks, len(edges)), replace=False)
    landmark_ids = [edges[i].getID() for i in idx]

    best: dict[str, tuple[float, str]] = {}
    successors: dict[str, dict[str, str]] = {}
    for lid in tqdm(landmark_ids, desc="Processing road network"):
        dist, successors[lid] = _reverse_dijkstra(edges_by_id, lid, vclass)
        for eid, d in dist.items():
            if eid not in best or d > best[eid][0]:
                best[eid] = (d, lid)

    for eid, (_, lid) in best.items():
        routes[eid] = _reconstruct_route(eid, lid, successors[lid])
    return routes


def _preprocess_road_network(
    sumo_net_file_path: Path,
) -> tuple[dict[str, List[str] | None], dict[str, List[str] | None]]:
    """Preprocess the road network to calculate longest reachable routes for all edges."""
    cache_path = sumo_net_file_path.with_name(sumo_net_file_path.stem + ".routes.json")
    cached = _load_route_cache(cache_path, sumo_net_file_path)
    if cached is not None:
        logging.info(f"Loaded preprocessed SUMO route cache from {cache_path}")
        return cached

    net = sumolib.net.readNet(str(sumo_net_file_path))
    vehicle_longest_route_dict = _graph_longest_routes(net, "passenger")
    pedestrian_longest_route_dict = _graph_longest_routes(net, "pedestrian")

    _save_route_cache(cache_path, vehicle_longest_route_dict, pedestrian_longest_route_dict)
    return vehicle_longest_route_dict, pedestrian_longest_route_dict


def build_sumo_cmd(sumocfg_file_path: Path, seed: int, num_vehicles: int) -> List[str]:
    """Command line used to start SUMO (shared with the unit tests)."""
    return [
        "sumo",
        "-c",
        str(sumocfg_file_path),
        "--fcd-output.geo",
        # SUMO writes lon/lat with 6 decimals by default (~10 cm grid), which
        # makes every parsed trajectory zigzag; 9 decimals is ~0.1 mm.
        "--precision.geo",
        "9",
        "--precision",
        "4",
        # Pedestrians still jump sideways where SUMO re-maps their lateral offset
        # at junctions; sumo_processor smooths those. (--pedestrian.striping.
        # walkingarea-detail was tried and only turns one jump into a burst of
        # smaller ones that the smoother then cannot tell from walking.)
        "--extrapolate-departpos",
        "--seed",
        str(seed),
        "--no-warnings",
        "--eager-insert",
        "--ignore-route-errors",
        "--max-num-vehicles",
        f"{num_vehicles}",
    ]


def _execute_simulation(  # noqa: C901
    sumocfg_file_path: Path,
    sumo_net_file_path: Path,
    duration: float,
    interval: float,
    num_vehicles: int,
    seed: int,
) -> None:
    """Execute SUMO simulation."""
    if not sumocfg_file_path.exists():
        raise MobilityError("Mobility configuration file not found")

    sumo_cmd_str = build_sumo_cmd(sumocfg_file_path, seed=seed, num_vehicles=num_vehicles)

    try:
        traci.start(sumo_cmd_str)

        vehicle_longest_route_dict, pedestrian_longest_route_dict = _preprocess_road_network(
            sumo_net_file_path
        )

        stopped = []  # Actors that have stopped and cannot be moved
        reassigned = []  # Actors that have been reassigned to new routes

        target_timesteps, max_timesteps = simulation_timesteps(duration, interval)

        # The run may stop once the same actors have been present for a whole
        # trajectory and none has been seen in larger numbers before. Comparing
        # actor IDs rather than counts matters: with --max-num-vehicles a vehicle
        # that leaves the network is replaced by a new one under another ID, so
        # the count stays the same while no single vehicle covers the duration.
        prev_actors: frozenset[str] | None = None
        steps_with_same_actors = 0
        most_actors = 0

        # Run SUMO simulation
        for t in tqdm(range(max_timesteps), desc="Running SUMO simulation"):
            traci.simulationStep()

            actors = frozenset(traci.vehicle.getIDList()) | frozenset(traci.person.getIDList())
            steps_with_same_actors = steps_with_same_actors + 1 if actors == prev_actors else 1
            prev_actors = actors
            most_actors = max(most_actors, len(actors))

            if actors and len(actors) == most_actors and steps_with_same_actors >= target_timesteps:
                logging.info("SUMO: the same actors stayed for the whole duration.")
                break

            for vehicle_id in traci.vehicle.getIDList():
                current_edge = traci.vehicle.getRoadID(vehicle_id)
                current_route = traci.vehicle.getRoute(vehicle_id)

                if (
                    current_edge == current_route[-1]
                    and vehicle_id not in reassigned
                    and vehicle_id not in stopped
                ):
                    # Vehicle is about to reach destination, reassign to new route if found
                    new_route = vehicle_longest_route_dict[current_edge]
                    if new_route and len(new_route) > 1:
                        # Get current position on edge to maintain continuity
                        current_pos = traci.vehicle.getLanePosition(vehicle_id)
                        edge_length = traci.lane.getLength(traci.vehicle.getLaneID(vehicle_id))

                        # Only reassign if not too close to end (avoid immediate retriggering)
                        if current_pos < edge_length * 0.9:
                            traci.vehicle.setRoute(vehicle_id, new_route)
                            reassigned.append(vehicle_id)

            for person_id in traci.person.getIDList():
                if t == 0:
                    # Preemptively set a long waiting stage after walking stage to prevent
                    # pedestrians from disappearing immediately after reaching their destination
                    traci.person.appendWaitingStage(person_id, 10000)

                current_edge = traci.person.getRoadID(person_id)
                current_route = traci.person.getEdges(person_id)

                if (
                    current_edge == current_route[-1]
                    and person_id not in stopped
                    and person_id not in reassigned
                ):
                    # pedestrian is about to reach destination, reassign to new route if found
                    new_route = pedestrian_longest_route_dict[current_edge]
                    if new_route and len(new_route) > 1:
                        # The new walk follows the current one, so it starts where
                        # that walk ends (no position jump) and runs to the far end
                        # of its last edge. That end is given as the edge length:
                        # SUMO rejects the -1.0 shorthand on edges shorter than 1 m.
                        arrival_pos = traci.lane.getLength(f"{new_route[-1]}_0")
                        remaining_stages = traci.person.getRemainingStages(person_id)
                        traci.person.removeStage(person_id, remaining_stages - 1)
                        traci.person.appendWalkingStage(person_id, new_route, arrival_pos)
                        traci.person.appendWaitingStage(person_id, 10000)
                        reassigned.append(person_id)
                    else:
                        # if no new route found, mark pedestrian as stopped
                        stopped.append(person_id)

        logging.debug(f"Actors stopped: {len(stopped)}, Actors reassigned: {len(reassigned)}")

    except traci.TraCIException as e:  # pylint: disable=broad-exception-caught
        raise MobilityError(f"Error running SUMO simulation: {e}") from e

    finally:
        traci.close()

    logging.info("Successfully completed SUMO simulation.")


def run_sumo_simulation(
    sumo_tools: SumoTools,
    output_dir_path: Path,
    sumocfg_file_path: Path,
    sumo_net_file_path: Path,
    duration: float,
    interval: float,
    num_vehicles: int,
    num_pedestrians: int,
    seed: int,
    max_distance: float | None = None,
    occupied_latlon: NDArray[np.float64] | None = None,
) -> Path:
    """Run a complete SUMO simulation and return the path of its trajectory (FCD) output.

    ``occupied_latlon`` are (lat, lon) positions already taken by other users,
    which the pedestrians depart clear of.
    """
    pedestrian_routes_output_file_path = (output_dir_path / "pedestrian_routes.xml").absolute()
    pedestrian_trips_output_file_path = (output_dir_path / "pedestrian_trips.xml").absolute()
    vehicle_routes_output_file_path = (output_dir_path / "vehicle_routes.xml").absolute()
    vehicle_trips_output_file_path = (output_dir_path / "vehicle_trips.xml").absolute()
    trajectory_output_file_path = (output_dir_path / "trajectories.xml").absolute()

    # Generate pedestrian and vehicle routes
    _generate_pedestrian_routes(
        sumo_random_trips_tool=sumo_tools.random_trips,
        sumo_net_file_path=sumo_net_file_path,
        trips_output_file_path=pedestrian_trips_output_file_path,
        routes_output_file_path=pedestrian_routes_output_file_path,
        num_pedestrians=num_pedestrians,
        duration=duration,
        seed=seed,
        max_distance=max_distance,
        occupied_latlon=occupied_latlon,
    )

    _generate_vehicle_routes(
        sumo_random_trips_tool=sumo_tools.random_trips,
        sumo_net_file_path=sumo_net_file_path,
        trips_output_file_path=vehicle_trips_output_file_path,
        routes_output_file_path=vehicle_routes_output_file_path,
        num_vehicles=num_vehicles,
        duration=duration,
        seed=seed,
        max_distance=max_distance,
    )

    # Generate SUMO configuration file
    _generate_sumocfg(
        sumocfg_file_path=sumocfg_file_path,
        pedestrian_routes_output_file_path=pedestrian_routes_output_file_path,
        vehicle_routes_output_file_path=vehicle_routes_output_file_path,
        trajectory_output_file_path=trajectory_output_file_path,
        num_pedestrians=num_pedestrians,
        num_vehicles=num_vehicles,
        duration=duration,
        interval=interval,
    )

    # Execute SUMO simulation
    _execute_simulation(
        sumocfg_file_path=sumocfg_file_path,
        sumo_net_file_path=sumo_net_file_path,
        duration=duration,
        interval=interval,
        num_vehicles=num_vehicles,
        seed=seed,
    )

    return trajectory_output_file_path

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the spacing of SUMO pedestrian departure points (numpy only, no SUMO)."""

from __future__ import annotations

import xml.etree.ElementTree as eTree

import numpy as np
import pytest

from mobility_model.config import MobilityParams
from mobility_model.engines.sumo.sumo_engine import SumoEngine
from mobility_model.engines.sumo.sumo_model import (
    _net_positions,
    _pedestrian_start_positions,
    _point_along_polyline,
    select_separated_starts,
)
from mobility_model.model import WP, Batch, MobilityUser

MIN_SEP = 2.0


def _pairwise_min(points: np.ndarray) -> float:
    """Smallest distance between two distinct rows of ``points``."""
    d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    return float(d[np.triu_indices(len(points), 1)].min())


def test_select_keeps_one_start_per_cluster() -> None:
    """Three candidates per spot, 100 spots: one is kept per spot, all 2 m apart."""
    rng = np.random.default_rng(3)
    spots = np.column_stack((np.arange(100) * 5.0, np.zeros(100)))
    starts = np.repeat(spots, 3, axis=0) + rng.uniform(-0.1, 0.1, size=(300, 2))
    keep = select_separated_starts(starts, 100, MIN_SEP, rng)
    assert len(keep) == 100
    assert len(set(keep.tolist())) == 100
    assert _pairwise_min(starts[keep]) >= MIN_SEP
    assert sorted(keep // 3) == list(range(100))


def test_select_fills_up_when_spacing_is_impossible() -> None:
    """Fewer separable starts than requested: the count is still delivered, farthest-first."""
    rng = np.random.default_rng(0)
    starts = rng.uniform(0.0, 1.0, size=(10, 2))  # all within 1.5 m of each other
    keep = select_separated_starts(starts, 5, MIN_SEP, rng)
    assert len(keep) == 5
    assert len(set(keep.tolist())) == 5
    # the fill is farthest-first, so the kept set is at least as spread as a
    # random pick of the same size would be on average
    random_pick = np.mean(
        [_pairwise_min(starts[rng.choice(10, 5, replace=False)]) for _ in range(200)]
    )
    assert _pairwise_min(starts[keep]) >= random_pick


def test_select_uses_unknown_starts_last() -> None:
    """Rows without a departure point (NaN) are kept only when the known ones run out."""
    rng = np.random.default_rng(1)
    starts = np.array([[0.0, 0.0], [10.0, 0.0], [np.nan, np.nan], [np.nan, np.nan]])
    keep = select_separated_starts(starts, 2, MIN_SEP, rng)
    assert sorted(keep.tolist()) == [0, 1]
    keep = select_separated_starts(starts, 3, MIN_SEP, rng)
    assert len(keep) == 3 and {0, 1} <= set(keep.tolist())


@pytest.mark.parametrize("k", [0, 4, 7])
def test_select_caps_at_candidate_count(k: int) -> None:
    """Asking for more than there are candidates returns every candidate once."""
    rng = np.random.default_rng(2)
    starts = np.column_stack((np.arange(4) * 10.0, np.zeros(4)))
    keep = select_separated_starts(starts, k, MIN_SEP, rng)
    assert len(keep) == min(k, 4)
    assert len(set(keep.tolist())) == len(keep)


def test_select_is_deterministic_for_a_seed() -> None:
    """The same candidates and seed give the same selection."""
    starts = np.random.default_rng(5).uniform(0.0, 100.0, size=(400, 2))
    a = select_separated_starts(starts, 50, MIN_SEP, np.random.default_rng(9))
    b = select_separated_starts(starts, 50, MIN_SEP, np.random.default_rng(9))
    assert np.array_equal(a, b)


def test_point_along_polyline_interpolates_and_clamps() -> None:
    """Offsets interpolate along the segments and clamp to the polyline's ends."""
    shape = [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0)]
    assert _point_along_polyline(shape, 4.0) == (4.0, 0.0)
    assert _point_along_polyline(shape, 12.0) == (10.0, 2.0)
    assert _point_along_polyline(shape, -3.0) == (0.0, 0.0)
    assert _point_along_polyline(shape, 99.0) == (10.0, 5.0)
    assert _point_along_polyline([(3.0, 4.0)], 1.0) == (3.0, 4.0)


class _Lane:
    """Stand-in for a sumolib lane: a shape and whether pedestrians may use it."""

    def __init__(self, shape: list[tuple[float, float]], walkable: bool) -> None:
        """Keep the shape and the walkable flag."""
        self._shape, self._walkable = shape, walkable

    def allows(self, vclass: str) -> bool:
        """Pedestrians only on walkable lanes; every other class is allowed."""
        return self._walkable if vclass == "pedestrian" else True

    def getShape(self) -> list[tuple[float, float]]:  # noqa: N802 (sumolib API)
        """Lane centre line."""
        return self._shape


class _Edge:
    """Stand-in for a sumolib edge: an ordered list of lanes."""

    def __init__(self, lanes: list[_Lane]) -> None:
        """Keep the lanes."""
        self._lanes = lanes

    def getLanes(self) -> list[_Lane]:  # noqa: N802
        """All lanes."""
        return self._lanes

    def getLane(self, idx: int) -> _Lane:  # noqa: N802
        """Lane by index."""
        return self._lanes[idx]


class _Net:
    """Stand-in for a sumolib network: edges by id."""

    def __init__(self, edges: dict[str, _Edge]) -> None:
        """Keep the edges."""
        self._edges = edges

    def hasEdge(self, edge_id: str) -> bool:  # noqa: N802
        """Whether the edge exists."""
        return edge_id in self._edges

    def getEdge(self, edge_id: str) -> _Edge:  # noqa: N802
        """Edge by id."""
        return self._edges[edge_id]


def _person(edges: str | None, depart_pos: str | None) -> eTree.Element:
    """Route-file person element with an optional walk and departPos."""
    person = eTree.Element("person", {"id": "p"})
    if depart_pos is not None:
        person.set("departPos", depart_pos)
    if edges is not None:
        eTree.SubElement(person, "walk", {"edges": edges})
    return person


def test_pedestrian_start_positions_use_walkable_lane_and_departpos() -> None:
    """The start is on the first pedestrian lane of the walk's first edge at departPos."""
    net = _Net(
        {
            "road": _Edge(
                [
                    _Lane([(0.0, 0.0), (100.0, 0.0)], walkable=False),  # driving lane
                    _Lane([(0.0, 3.0), (100.0, 3.0)], walkable=True),  # sidewalk
                ]
            ),
            "path": _Edge([_Lane([(0.0, 50.0), (0.0, 80.0)], walkable=True)]),
        }
    )
    persons = [
        _person("road other", "25.5"),
        _person("path", None),  # no departPos: start of the edge
        _person("road", "not-a-number"),
        _person("missing", "1.0"),  # edge not in the network
        _person(None, "1.0"),  # no walk
    ]
    starts = _pedestrian_start_positions(net, persons)
    assert starts.shape == (5, 2)
    np.testing.assert_allclose(starts[0], (25.5, 3.0))
    np.testing.assert_allclose(starts[1], (0.0, 50.0))
    np.testing.assert_allclose(starts[2], (0.0, 3.0))
    assert np.all(np.isnan(starts[3])) and np.all(np.isnan(starts[4]))


class _GeoNet:
    """Stand-in for a sumolib network's lon/lat conversion: scaled lon/lat as x/y."""

    @staticmethod
    def convertLonLat2XY(lon: float, lat: float) -> tuple[float, float]:  # noqa: N802
        """Ten network metres per degree, so the result is easy to read."""
        return lon * 10.0, lat * 10.0


def test_net_positions_convert_lat_lon_rows() -> None:
    """(lat, lon) rows come back as network x, y; an empty set stays empty."""
    assert _net_positions(_GeoNet(), np.array([[35.0, 139.0]])).tolist() == [[1390.0, 350.0]]
    assert _net_positions(_GeoNet(), np.empty((0, 2))).shape == (0, 2)


def test_occupied_latlon_joins_manual_waypoints_and_earlier_starts_of_the_batch() -> None:
    """Manual users give their first waypoint for every batch; earlier starts per batch."""
    params = MobilityParams()
    wps = np.zeros((2, WP.WIDTH))  # first waypoint at the map centre
    with_wps = MobilityUser(user_id=1, batches=[Batch(samples=np.zeros((0, 10)), waypoints=wps)])
    without = MobilityUser(user_id=2, batches=[Batch(samples=np.zeros((0, 10)))])
    params.manual_outdoor_2d_users = [with_wps, without]
    params.manual_outdoor_3d_users = [with_wps]
    ct = params.coordinate_transformer
    centre, east = ct.ov2geo(0.0, 0.0), ct.ov2geo(10000.0, 0.0)
    placed = [np.empty((0, 3)), np.array([[10000.0, 0.0, 5.0]])]
    assert np.allclose(SumoEngine._occupied_latlon(params, placed, 0), [centre, centre])
    assert np.allclose(SumoEngine._occupied_latlon(params, placed, 1), [centre, centre, east])
    assert np.allclose(SumoEngine._occupied_latlon(params, [], 1), [centre, centre])
    params.manual_outdoor_2d_users, params.manual_outdoor_3d_users = [], []
    assert SumoEngine._occupied_latlon(params, placed, 0).shape == (0, 2)
    assert np.allclose(SumoEngine._occupied_latlon(params, placed, 1), [east])

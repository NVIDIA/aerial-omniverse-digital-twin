# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the start-up layout checks (`aodt.ctx_builder.layout_checks`)."""

import logging
import math
from types import SimpleNamespace
from typing import List

import numpy as np
from numpy.typing import NDArray
import pytest

from aodt.ctx_builder import layout_checks as lc
from aodt.fetcher.scenario_prim import ScenarioPrim
from aodt.fetcher.test_utils import make_projection_world
from aodt.fetcher.world_prim import GroundBounds, MapFootprint, WorldPrim
from aodt.utils.return_wrapper import Failure, Success

R = 2.0  # the shipped receiver sphere radius, metres


def _rect(half_x: float, half_y: float) -> NDArray[np.float64]:
    """Return a CCW rectangle centred on the origin, as a (4, 2) array."""
    return np.array(
        [[-half_x, -half_y], [half_x, -half_y], [half_x, half_y], [-half_x, half_y]],
        dtype=np.float64,
    )


def test_thresholds_are_derived_from_the_sphere() -> None:
    """One sphere footprint per UE, a box of 4 radii, a site of 1, inside within 1."""
    assert lc.SPAWN_AREA_PER_UE_IN_SPHERE_FOOTPRINTS == 1.0
    assert lc.RU_BOX_DIAGONAL_IN_SPHERE_RADII == 4.0
    assert lc.RU_SITE_DIAGONAL_IN_SPHERE_RADII == 1.0
    assert lc.RU_IN_RECEIVER_SPHERE_IN_SPHERE_RADII == 1.0


def test_polygon_area() -> None:
    """Shoelace area, either winding; degenerate rings are 0."""
    assert lc.polygon_area(_rect(2.0, 3.0)) == pytest.approx(24.0)
    assert lc.polygon_area(_rect(2.0, 3.0)[::-1]) == pytest.approx(24.0)
    assert lc.polygon_area(_rect(2.0, 3.0)[:2]) == 0.0


def test_spawn_area_warns_about_the_crowded_zone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """1110 UEs in 9.5 m x 15.2 m: 0.13 m2 each, under 12.57 m2 -- a WARNING, not a refusal."""
    caplog.set_level(logging.DEBUG)
    assert lc.check_spawn_area(_rect(4.7697240625, 7.587978125), 1110, R)
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert caplog.records[0].getMessage() == (
        "This layout crowds the receiver spheres: the spawn zone covers 144.8 m2 for "
        "1110 procedural UEs, 0.13 m2 per UE, less than one receiver-sphere footprint "
        "(pi x 2^2 = 12.57 m2 for sim_em_sphere_radius 2 m). It is simulated as given; "
        "if that is not intended, enlarge gis.spawn_zone.points_ccw (cartesian points "
        "are metres) or lower sim_num_procedural_ues to at most 11."
    )


def test_spawn_area_quiet_for_the_metre_zone(caplog: pytest.LogCaptureFixture) -> None:
    """The same numbers read as metres: 954 m x 1518 m, 1304 m2 per UE, no line."""
    caplog.set_level(logging.DEBUG)
    assert not lc.check_spawn_area(_rect(476.97240625, 758.7978125), 1110, R)
    assert not caplog.records


def test_spawn_area_threshold_edge() -> None:
    """Exactly one footprint per UE is quiet; any less warns."""
    # 100 footprints in a square (a hair more, so rounding cannot tip it)
    side = math.sqrt(math.pi * R**2 * 100) / 2 * (1 + 1e-9)
    assert not lc.check_spawn_area(_rect(side, side), 100, R)
    assert lc.check_spawn_area(_rect(side, side), 101, R)
    assert not lc.check_spawn_area(_rect(0.1, 0.1), 0, R)


@pytest.mark.parametrize(
    ("centres", "warns"),
    [
        ([[0.0, 0.0, 30.0]], False),
        ([[0.0, 0.0, 30.0], [0.0, 0.0, 31.0], [0.5, 0.5, 30.0]], False),
        ([[0.0, 0.0, 1.25], [3.0, 0.0, 1.25]], True),
        ([[-5.95, -9.35, 1.25], [5.91, 9.41, 1.25]], False),
        ([[0.0, 0.0, 1.25], [100.0, 0.0, 1.25]], False),
    ],
    ids=["one_ru", "one_site_three_sectors", "two_sites_3m", "box_22m", "sites_100m"],
)
def test_ru_box(
    caplog: pytest.LogCaptureFixture, centres: List[List[float]], warns: bool
) -> None:
    """Two sites inside an 8 m box are reported; one site (sectors) never is."""
    caplog.set_level(logging.DEBUG)
    assert lc.check_ru_box(np.array(centres, dtype=np.float64), R) == warns
    assert [r.levelno for r in caplog.records] == ([logging.WARNING] if warns else [])
    if warns:
        assert caplog.records[0].getMessage() == (
            "This layout crowds the receiver spheres: all 2 RUs lie inside a box of "
            "3.00 m x 0.00 m x 0.00 m (diagonal 3.00 m), less than 4 receiver-sphere "
            "radii (8.00 m for sim_em_sphere_radius 2 m), at more than one site. It is "
            "simulated as given; if that is not intended, check the unit of the RU "
            "positions (cartesian x, y, z are metres); RUs within 2.00 m of each other "
            "count as one site."
        )


def test_rus_in_receiver_spheres_are_warned_most_first(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One WARNING at any count, the RU inside the most spheres first, "1 sphere"."""
    caplog.set_level(logging.DEBUG)
    warned = lc.check_rus_in_receiver_spheres(
        [3, 1, 2],
        np.array([[0.0, 0.0, 2.5], [100.0, 0.0, 1.25], [500.0, 0.0, 1.25]]),
        [17, 18, 7, 8, 9],
        np.array(
            [
                [1.3, 0.0, 2.5],
                [50.0, 0.0, 1.5],
                [100.25, 0.0, 1.25],
                [100.0, 1.0, 1.5],
                [300.0, 5.0, 1.5],
            ]
        ),
        R,
    )
    assert warned
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert caplog.records[0].getMessage() == (
        "This layout crowds the receiver spheres: 2 RU(s) lie inside UE receiver "
        "spheres at the first sample (sim_em_sphere_radius 2 m), so every ray such an "
        "RU launches starts inside them: RU 1 in 2 spheres (nearest UE 7 at 0.25 m); "
        "RU 3 in 1 sphere (nearest UE 17 at 1.30 m). It is simulated as given; if that "
        "is not intended, place the UEs (the spawn zone, the waypoints) or the RUs at "
        "least 2 m apart (cartesian coordinates are metres)."
    )


def test_rus_in_receiver_spheres_list_twenty(caplog: pytest.LogCaptureFixture) -> None:
    """25 RUs each next to one UE: 20 are listed, then the count of the rest."""
    caplog.set_level(logging.WARNING)
    rus = np.array([[100.0 * i, 0.0, 2.5] for i in range(25)])
    ues = rus + np.array([1.0, 0.0, -1.0])
    assert lc.check_rus_in_receiver_spheres(
        list(range(25)), rus, list(range(100, 125)), ues, R
    )
    text = caplog.records[0].getMessage()
    assert text.count(" in 1 sphere (nearest UE ") == 20
    assert "; and 5 more. It is simulated as given" in text


def test_no_receiver_near_an_ru_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """A clear layout passes silently."""
    caplog.set_level(logging.DEBUG)
    assert not lc.check_rus_in_receiver_spheres(
        [1], np.array([[0.0, 0.0, 1.25]]), [5], np.array([[10.0, 0.0, 1.5]]), R
    )
    assert not caplog.records


def test_footprint_check_names_the_points(caplog: pytest.LogCaptureFixture) -> None:
    """Positions off the map are refused with their ids and metres."""
    caplog.set_level(logging.ERROR)
    footprint = MapFootprint(-100.0, -100.0, 100.0, 100.0)
    ok = lc.check_in_footprint("RU", [1], np.array([[99.0, -100.0]]), footprint, 0.01)
    bad = lc.check_in_footprint(
        "UE", [1, 2], np.array([[0.0, 0.0], [150.0, 0.0]]), footprint, 0.01
    )
    assert isinstance(ok, Success)
    assert isinstance(bad, Failure)
    assert (
        "1 UE(s) lie outside the map footprint x [-1.00, 1.00] m, y [-1.00, 1.00] m "
        "(2.00 m x 2.00 m): UE 2 at (1.50, 0.00) m."
    ) in caplog.text


def _world() -> WorldPrim:
    world = make_projection_world(meters_per_unit=0.01)
    world.ground_bounds = GroundBounds(
        -100000.0, -100000.0, 0.0, 100000.0, 100000.0, 0.0
    )
    return world


def _ru(ru_id: int, x: float, y: float, z: float) -> SimpleNamespace:
    return SimpleNamespace(tx_id=ru_id, tx_center=SimpleNamespace(x=x, y=y, z=z))


def test_layout_before_mobility_reads_stage_units() -> None:
    """RU centres and the ring are stage units; the checks see metres."""
    scenario = ScenarioPrim(sim_num_procedural_ues=1110, sim_em_sphere_radius=R)
    ring = [
        SimpleNamespace(x=x * 100, y=y * 100, z=0.0) for x, y in _rect(476.97, 758.8)
    ]
    crowded = [SimpleNamespace(x=x, y=y, z=0.0) for x, y in _rect(476.97, 758.8)]
    rus = [_ru(1, 0.0, 0.0, 125.0), _ru(2, 13577.0, 0.0, 125.0)]

    zone = SimpleNamespace(ring=ring)
    assert isinstance(
        lc.check_layout_before_mobility(rus, zone, scenario, _world()), Success
    )
    # a crowded zone is simulated as given (a WARNING); an RU off the map is refused
    crowded_zone = SimpleNamespace(ring=crowded)
    assert isinstance(
        lc.check_layout_before_mobility(rus, crowded_zone, scenario, _world()), Success
    )
    off_map = [_ru(1, 0.0, 0.0, 125.0), _ru(2, 2.0e6, 0.0, 125.0)]
    assert isinstance(
        lc.check_layout_before_mobility(off_map, zone, scenario, _world()), Failure
    )


def _user(
    user_id: int, x: float, y: float, z: float, height_m: float
) -> SimpleNamespace:
    return SimpleNamespace(
        user_id=user_id,
        flattened_samples=[SimpleNamespace(point=SimpleNamespace(x=x, y=y, z=z))],
        params=SimpleNamespace(height=height_m),
    )


def test_layout_after_mobility_raises_the_receiver_by_its_height(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A UE at ground under an RU 2.5 m up: 1.5 m height puts it 1 m away, inside."""
    caplog.set_level(logging.WARNING)
    scenario = ScenarioPrim(sim_em_sphere_radius=R)
    rus = [_ru(1, 0.0, 0.0, 250.0)]
    two = [_user(5, 0.0, 0.0, 0.0, 1.5), _user(6, 50.0, 0.0, 0.0, 1.5)]
    low = [_user(5, 0.0, 0.0, 0.0, 0.0), _user(6, 50.0, 0.0, 0.0, 0.0)]
    off_map = [_user(5, 0.0, 0.0, 0.0, 1.5), _user(6, 2.0e6, 0.0, 0.0, 1.5)]
    assert isinstance(
        lc.check_layout_after_mobility(rus, two, scenario, _world()), Success
    )
    assert "RU 1 in 2 spheres (nearest UE 5 at 1.00 m)" in caplog.text
    caplog.clear()
    # without the height the receivers are 2.5 m below the RU: outside the sphere
    assert isinstance(
        lc.check_layout_after_mobility(rus, low, scenario, _world()), Success
    )
    assert not caplog.records
    # a UE off the map is refused
    assert isinstance(
        lc.check_layout_after_mobility(rus, off_map, scenario, _world()), Failure
    )

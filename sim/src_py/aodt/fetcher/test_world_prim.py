# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for `aodt.fetcher.world_prim` in the YAML-first workflow."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import logging
import pytest
from pxr import Usd, Sdf, UsdGeom
from aodt.fetcher.world_prim import (
    GroundBounds,
    MapFootprint,
    WorldPrim,
    _build_coordinate_transformer,
    activate_interiors_for_indoor_users,
    config_xy_to_stage,
    log_cartesian_extents,
    proj_point_to_cartesian,
    read_ground_bounds,
    set_world_rf_properties,
)
from aodt.fetcher.test_utils import define_horizontal_mesh, make_projection_world
from aodt.fetcher.sim_config_parser import (
    AddNode,
    Position,
    SimConfigBase,
    SimConfigGis,
    SimConfigNode,
    SimConfigSim,
    SimConfigSpawnZone,
    UpdateAttrGroup,
)
from aodt.utils.return_wrapper import Success, Failure


@dataclass
class BuildCoordinateTransformerTestCase:
    """Test case for _build_coordinate_transformer."""

    name: str
    has_world_prim: bool
    crs: Optional[str]
    center_lat: Optional[float]
    center_lon: Optional[float]
    meters_per_unit: float
    expected_success: bool


TEST_CASES_BUILD_COORDINATE_TRANSFORMER = [
    BuildCoordinateTransformerTestCase(
        name="success_with_valid_attributes",
        has_world_prim=True,
        crs="EPSG:32654",
        center_lat=35.6812,
        center_lon=139.7671,
        meters_per_unit=0.01,
        expected_success=True,
    ),
    BuildCoordinateTransformerTestCase(
        name="success_with_different_crs",
        has_world_prim=True,
        crs="EPSG:4326",
        center_lat=0.0,
        center_lon=0.0,
        meters_per_unit=1.0,
        expected_success=True,
    ),
    BuildCoordinateTransformerTestCase(
        name="success_with_negative_center",
        has_world_prim=True,
        crs="EPSG:32618",
        center_lat=-34.6037,
        center_lon=-58.3816,
        meters_per_unit=0.01,
        expected_success=True,
    ),
    BuildCoordinateTransformerTestCase(
        name="failure_no_world_prim",
        has_world_prim=False,
        crs=None,
        center_lat=None,
        center_lon=None,
        meters_per_unit=0.01,
        expected_success=False,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_BUILD_COORDINATE_TRANSFORMER,
    ids=[tc.name for tc in TEST_CASES_BUILD_COORDINATE_TRANSFORMER],
)
def test_build_coordinate_transformer(
    test_case: BuildCoordinateTransformerTestCase,
) -> None:
    """Test _build_coordinate_transformer with various stage configurations."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, test_case.meters_per_unit)

    if test_case.has_world_prim:
        world_prim = stage.DefinePrim("/World")
        if test_case.crs is not None:
            world_prim.CreateAttribute("asim:crs", Sdf.ValueTypeNames.String).Set(
                test_case.crs
            )
        if test_case.center_lat is not None:
            world_prim.CreateAttribute(
                "asim:center_lat", Sdf.ValueTypeNames.Double
            ).Set(test_case.center_lat)
        if test_case.center_lon is not None:
            world_prim.CreateAttribute(
                "asim:center_lon", Sdf.ValueTypeNames.Double
            ).Set(test_case.center_lon)

    result = _build_coordinate_transformer(stage)

    if test_case.expected_success:
        match result:
            case Success(value=ct):
                assert ct is not None
                # Verify the coordinate transformer has correct properties
                assert test_case.center_lat is not None
                assert test_case.center_lon is not None
                x, y = ct.geo2ov(test_case.center_lat, test_case.center_lon)
                # At the center point, coordinates should be (0, 0)
                assert abs(x) < 1e-6
                assert abs(y) < 1e-6
            case Failure(code=c):
                raise AssertionError(f"_build_coordinate_transformer failed: {c}")
    else:
        match result:
            case Success(value=_):
                raise AssertionError("_build_coordinate_transformer should have failed")
            case Failure(code=c):
                assert c == -1


# ============================================================================
# proj_point_to_cartesian
# ============================================================================


@dataclass
class TerrainZTestCase:
    """Test case for terrain-only z lookup."""

    name: str
    x: float
    y: float
    expected_z: float


TEST_CASES_TERRAIN_Z = [
    TerrainZTestCase(
        name="building_roof_above_ground_plane",
        x=0.0,
        y=0.0,
        expected_z=5.0,
    ),
]


@dataclass
class ProjPointToCartesianTestCase:
    """Test case for proj_point_to_cartesian."""

    name: str
    point: Dict[str, float]
    dim: int
    expected_success: bool
    expected_xyz: tuple[float, float, float] | None


TEST_CASES_PROJ_POINT_TO_CARTESIAN = [
    # dim=2 accepts the two 2D forms
    ProjPointToCartesianTestCase(
        name="dim_2_xy_projects_to_map_surface",
        point={"x": 0.0, "y": 0.0},
        dim=2,
        expected_success=True,
        expected_xyz=(0.0, 0.0, 20.0),
    ),
    ProjPointToCartesianTestCase(
        name="dim_2_lat_lon_projects_to_map_surface",
        point={"lat": 0.0, "lon": 0.0},
        dim=2,
        expected_success=True,
        expected_xyz=(0.0, 0.0, 20.0),
    ),
    # dim=3 accepts the two 3D forms; x, y, z are metres, the stage is in cm
    ProjPointToCartesianTestCase(
        name="dim_3_xyz_preserves_z",
        point={"x": 0.01, "y": 0.02, "z": 1.23},
        dim=3,
        expected_success=True,
        expected_xyz=(1.0, 2.0, 123.0),
    ),
    ProjPointToCartesianTestCase(
        name="dim_2_xy_metres_to_stage_units",
        point={"x": 0.5, "y": -0.25},
        dim=2,
        expected_success=True,
        expected_xyz=(50.0, -25.0, 20.0),
    ),
    ProjPointToCartesianTestCase(
        name="dim_3_lat_lon_alt_uses_terrain_z",
        point={"lat": 0.0, "lon": 0.0, "alt": 1.5},
        dim=3,
        expected_success=True,
        expected_xyz=(0.0, 0.0, 155.0),
    ),
    # dim=2 rejects 3D forms and partials
    ProjPointToCartesianTestCase(
        name="dim_2_rejects_xyz",
        point={"x": 1.0, "y": 2.0, "z": 3.0},
        dim=2,
        expected_success=False,
        expected_xyz=None,
    ),
    ProjPointToCartesianTestCase(
        name="dim_2_rejects_lat_lon_alt",
        point={"lat": 0.0, "lon": 0.0, "alt": 1.0},
        dim=2,
        expected_success=False,
        expected_xyz=None,
    ),
    ProjPointToCartesianTestCase(
        name="dim_2_rejects_partial_x",
        point={"x": 1.0},
        dim=2,
        expected_success=False,
        expected_xyz=None,
    ),
    ProjPointToCartesianTestCase(
        name="dim_2_rejects_x_z",
        point={"x": 1.0, "z": 2.0},
        dim=2,
        expected_success=False,
        expected_xyz=None,
    ),
    ProjPointToCartesianTestCase(
        name="dim_2_rejects_partial_lat",
        point={"lat": 0.0},
        dim=2,
        expected_success=False,
        expected_xyz=None,
    ),
    # dim=3 rejects 2D forms and ambiguous keys
    ProjPointToCartesianTestCase(
        name="dim_3_rejects_xy",
        point={"x": 0.0, "y": 0.0},
        dim=3,
        expected_success=False,
        expected_xyz=None,
    ),
    ProjPointToCartesianTestCase(
        name="dim_3_rejects_lat_lon",
        point={"lat": 0.0, "lon": 0.0},
        dim=3,
        expected_success=False,
        expected_xyz=None,
    ),
    # unsupported dim values
    ProjPointToCartesianTestCase(
        name="dim_1_is_unsupported",
        point={"x": 0.0, "y": 0.0},
        dim=1,
        expected_success=False,
        expected_xyz=None,
    ),
    ProjPointToCartesianTestCase(
        name="dim_4_is_unsupported",
        point={"x": 0.0, "y": 0.0, "z": 0.0},
        dim=4,
        expected_success=False,
        expected_xyz=None,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_PROJ_POINT_TO_CARTESIAN,
    ids=[tc.name for tc in TEST_CASES_PROJ_POINT_TO_CARTESIAN],
)
def test_proj_point_to_cartesian(
    test_case: ProjPointToCartesianTestCase,
) -> None:
    """Projection accepts valid forms and rejects invalid key sets and dims."""
    world = make_projection_world(meters_per_unit=0.01)

    result = proj_point_to_cartesian(test_case.point, world, dim=test_case.dim)

    if test_case.expected_success:
        assert isinstance(result, Success)
        assert test_case.expected_xyz is not None
        assert result.value.to_tuple() == pytest.approx(test_case.expected_xyz)
    else:
        assert isinstance(result, Failure)


# ============================================================================
# Cartesian configuration coordinates are metres, checked against the map
# ============================================================================

# The projection world's meshes span +-100 stage units; its footprint here is
# the inner +-50 units (+-0.5 m at 1 cm per unit), so edge points still project.
FOOTPRINT_BOUNDS = GroundBounds(-50.0, -50.0, 5.0, 50.0, 50.0, 5.0)


def _world_with_footprint(meters_per_unit: float = 0.01) -> WorldPrim:
    """Return the projection world with its map footprint set."""
    world = make_projection_world(meters_per_unit=meters_per_unit)
    world.ground_bounds = FOOTPRINT_BOUNDS
    return world


def test_cartesian_metres_follow_the_stage_scale() -> None:
    """The same metres give 100 units on a centimetre stage and 1 on a metre stage."""
    cm = proj_point_to_cartesian(
        {"x": 0.5, "y": 0.25, "z": 0.1}, _world_with_footprint(), 3
    )
    m = proj_point_to_cartesian(
        {"x": 50.0, "y": 25.0, "z": 10.0}, _world_with_footprint(1.0), 3
    )
    assert isinstance(cm, Success) and isinstance(m, Success)
    assert cm.value.to_tuple() == pytest.approx((50.0, 25.0, 10.0))
    assert m.value.to_tuple() == pytest.approx((50.0, 25.0, 10.0))


def test_stage_unit_point_outside_the_map_is_refused(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A file in stage units (50 = 0.5 m) reads as 50 m, off a 1 m map: refused."""
    caplog.set_level(logging.ERROR)
    result = proj_point_to_cartesian(
        {"x": 50.0, "y": 0.0}, _world_with_footprint(), 2, label="RU 7 position.pos"
    )
    assert isinstance(result, Failure)
    text = caplog.text
    assert "RU 7 position.pos: cartesian coordinates are metres" in text
    assert "x = 50 m, y = 0 m lies outside the map footprint" in text
    assert "x [-0.50, 0.50] m, y [-0.50, 0.50] m (1.00 m x 1.00 m)" in text
    assert "divided by 100" in text


@pytest.mark.parametrize(
    "point",
    [{"x": 1.5, "y": 0.0, "z": 0.0}, {"x": 0.0, "y": -1.01}],
    ids=["3d_x_off", "2d_y_off"],
)
def test_every_cartesian_form_is_checked(point: Dict[str, float]) -> None:
    """Both cartesian forms are refused just outside the footprint."""
    assert isinstance(
        proj_point_to_cartesian(point, _world_with_footprint(), len(point)), Failure
    )


def test_point_on_the_footprint_edge_is_accepted() -> None:
    """The footprint includes its edges."""
    result = proj_point_to_cartesian({"x": 0.5, "y": -0.5}, _world_with_footprint(), 2)
    assert isinstance(result, Success)
    assert result.value.to_tuple() == pytest.approx((50.0, -50.0, 20.0))


def test_georef_path_is_unchanged_and_unchecked() -> None:
    """lat/lon keep their projection; the footprint check is for x, y only."""
    plain = proj_point_to_cartesian(
        {"lat": 0.0, "lon": 0.0}, make_projection_world(), 2
    )
    checked = proj_point_to_cartesian(
        {"lat": 0.0, "lon": 0.0}, _world_with_footprint(), 2
    )
    assert isinstance(plain, Success) and isinstance(checked, Success)
    assert plain.value.to_tuple() == checked.value.to_tuple()


def test_internal_stage_unit_caller_is_not_converted() -> None:
    """stage_units=True keeps x, y, z as given and skips the footprint."""
    flat = proj_point_to_cartesian(
        {"x": 50.0, "y": 0.0}, _world_with_footprint(), 2, stage_units=True
    )
    raised = proj_point_to_cartesian(
        {"x": 500.0, "y": 0.0, "z": 7.0}, _world_with_footprint(), 3, stage_units=True
    )
    assert isinstance(flat, Success) and isinstance(raised, Success)
    assert flat.value.to_tuple() == pytest.approx((50.0, 0.0, 20.0))
    assert raised.value.to_tuple() == pytest.approx((500.0, 0.0, 7.0))


def test_no_footprint_means_no_check() -> None:
    """A map without ground planes converts the metres and checks nothing."""
    result = proj_point_to_cartesian(
        {"x": 50.0, "y": 0.0, "z": 0.0}, make_projection_world(), 3
    )
    assert isinstance(result, Success)
    assert result.value.to_tuple() == pytest.approx((5000.0, 0.0, 0.0))


def test_config_xy_to_stage_forms() -> None:
    """The one conversion: metres over meters_per_unit, or the map projection."""
    world = make_projection_world()
    ct = world.coordinate_transformer
    assert config_xy_to_stage({"x": 1.5, "y": -2.0}, ct, 0.01) == pytest.approx(
        (150.0, -200.0)
    )
    assert config_xy_to_stage({"lat": 0.0, "lon": 0.0}, ct, 0.01) == pytest.approx(
        ct.geo2ov(0.0, 0.0)
    )
    with pytest.raises(KeyError):
        config_xy_to_stage({"alt": 1.0}, ct, 0.01)


def test_map_footprint_box() -> None:
    """contains() includes the edges; describe_m() prints metres."""
    footprint = MapFootprint(-59621.55, -94849.73, 59621.55, 94849.73)
    assert footprint.contains(59621.55, 0.0)
    assert not footprint.contains(59621.56, 0.0)
    assert footprint.describe_m(0.01) == (
        "x [-596.22, 596.22] m, y [-948.50, 948.50] m (1192.43 m x 1896.99 m)"
    )


def test_read_ground_bounds_of_the_window_tiles() -> None:
    """Only the window tiles' ground planes count; none is Failure(-2)."""
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World")
    stage.DefinePrim("/World/tile_0")
    stage.DefinePrim("/World/tile_1")
    define_horizontal_mesh(stage, "/World/tile_0/ground_plane", z_value=5.0, size=100.0)
    define_horizontal_mesh(stage, "/World/tile_1/ground_plane", z_value=9.0, size=300.0)
    result = read_ground_bounds(stage, {"tile_0"})
    assert isinstance(result, Success)
    assert result.value == GroundBounds(-100.0, -100.0, 5.0, 100.0, 100.0, 5.0)
    both = read_ground_bounds(stage, {"tile_0", "tile_1"})
    assert isinstance(both, Success)
    assert both.value.footprint == MapFootprint(-300.0, -300.0, 300.0, 300.0)
    none = read_ground_bounds(stage, {"tile_9"})
    assert isinstance(none, Failure) and none.code == -2


def test_cartesian_extents_line(caplog: pytest.LogCaptureFixture) -> None:
    """One INFO line: the cartesian extents in metres of each class and the map."""
    caplog.set_level(logging.INFO)
    rus = SimConfigNode(
        add=[
            AddNode(id=1, position=Position(pos={"x": -0.5, "y": 0.25})),
            AddNode(id=2, position=Position(pos={"lat": 0.0, "lon": 0.0})),
            AddNode(id=3, position=Position(pos={"x": 0.75, "y": -0.5, "z": 3.0})),
        ]
    )
    gis = SimConfigGis(
        spawn_zone=SimConfigSpawnZone(
            points_ccw=[{"x": -1.0, "y": -1.0}, {"x": 1.0, "y": 1.0}]
        )
    )
    log_cartesian_extents(_world_with_footprint(), rus, SimConfigNode(), gis)
    lines = [
        r.getMessage()
        for r in caplog.records
        if "coordinates are metres" in r.getMessage()
    ]
    assert lines == [
        "Cartesian configuration coordinates are metres: RU positions 2 point(s), "
        "x [-0.50, 0.75] m, y [-0.50, 0.25] m, z [3.00, 3.00] m; UE waypoints none; "
        "spawn zone 2 point(s), x [-1.00, 1.00] m, y [-1.00, 1.00] m. Map footprint "
        "x [-0.50, 0.50] m, y [-0.50, 0.50] m (1.00 m x 1.00 m)."
    ]


def test_cartesian_extents_line_is_always_printed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no cartesian point and no footprint the line still says so."""
    caplog.set_level(logging.INFO)
    log_cartesian_extents(
        make_projection_world(), SimConfigNode(), SimConfigNode(), SimConfigGis()
    )
    assert (
        "Cartesian configuration coordinates are metres: RU positions none; "
        "UE waypoints none; spawn zone none. Map footprint unknown (no ground_plane "
        "in the window tiles)."
    ) in caplog.text


# ============================================================================
# set_world_rf_properties
# ============================================================================

RFAttrPayload = Dict[str, bool | float]


def _create_stage_with_buildings(
    tile_bldgs: Dict[str, Dict[str, List[str]]],
) -> Usd.Stage:
    """Build an in-memory stage with tile/building mesh prims.

    ``tile_bldgs`` maps ``tile_name -> suffix -> [bldg_id, ...]``. A tile with
    no entry for a given suffix will have no ``buildings/<suffix>`` subtree,
    which is how we exercise the "missing subtree" failure path.
    """
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World")
    for tile_name, suffix_map in tile_bldgs.items():
        stage.DefinePrim(f"/World/{tile_name}")
        for suffix, bldg_ids in suffix_map.items():
            for bldg_id in bldg_ids:
                prim_path = f"/World/{tile_name}/buildings/{suffix}/{bldg_id}"
                mesh = UsdGeom.Mesh.Define(stage, prim_path)
                prim = mesh.GetPrim()
                for attr_name in (
                    "AerialRFMesh",
                    "AerialRFDiffuse",
                    "AerialRFDiffraction",
                    "AerialRFTransmission",
                ):
                    prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Bool).Set(True)
    return stage


def _make_sim_cfg(
    exterior_updates: List[UpdateAttrGroup],
    interior_updates: List[UpdateAttrGroup],
) -> SimConfigSim:
    """Build a SimConfigSim with only BldgExterior/BldgInterior populated."""
    cfg = SimConfigSim()
    cfg.BldgExterior = SimConfigBase(update=exterior_updates)
    cfg.BldgInterior = SimConfigBase(update=interior_updates)
    return cfg


@dataclass
class SetWorldRfPropertiesTestCase:
    """Test case for set_world_rf_properties."""

    name: str
    tile_bldgs: Dict[str, Dict[str, List[str]]]
    exterior_updates: List[UpdateAttrGroup]
    interior_updates: List[UpdateAttrGroup]
    expected_success: bool
    expected_attrs: Dict[str, RFAttrPayload]


TEST_CASES_SET_WORLD_RF_PROPERTIES = [
    SetWorldRfPropertiesTestCase(
        name="wildcard_updates_all_exterior",
        tile_bldgs={"tile_0": {"exterior": ["bldg_1", "bldg_2"]}},
        exterior_updates=[
            UpdateAttrGroup(ids=["*"], attributes={"AerialRFDiffuse": False}),
        ],
        interior_updates=[],
        expected_success=True,
        expected_attrs={
            "/World/tile_0/buildings/exterior/bldg_1": {"AerialRFDiffuse": False},
            "/World/tile_0/buildings/exterior/bldg_2": {"AerialRFDiffuse": False},
        },
    ),
    SetWorldRfPropertiesTestCase(
        name="non_matching_id_returns_failure",
        tile_bldgs={"tile_0": {"exterior": ["bldg_1"]}},
        exterior_updates=[
            UpdateAttrGroup(ids=["bldg_nope"], attributes={"AerialRFDiffuse": False}),
        ],
        interior_updates=[],
        expected_success=False,
        expected_attrs={},
    ),
    SetWorldRfPropertiesTestCase(
        name="exterior_and_interior_both_applied",
        tile_bldgs={
            "tile_0": {
                "exterior": ["bldg_ext"],
                "interior": ["bldg_int"],
            },
        },
        exterior_updates=[
            UpdateAttrGroup(ids=["bldg_ext"], attributes={"AerialRFDiffuse": False}),
        ],
        interior_updates=[
            UpdateAttrGroup(
                ids=["bldg_int"], attributes={"AerialRFTransmission": False}
            ),
        ],
        expected_success=True,
        expected_attrs={
            "/World/tile_0/buildings/exterior/bldg_ext": {"AerialRFDiffuse": False},
            "/World/tile_0/buildings/interior/bldg_int": {
                "AerialRFTransmission": False
            },
        },
    ),
    SetWorldRfPropertiesTestCase(
        name="wildcard_fails_when_exterior_subtree_missing",
        tile_bldgs={"tile_0": {}},
        exterior_updates=[
            UpdateAttrGroup(ids=["*"], attributes={"AerialRFDiffuse": False}),
        ],
        interior_updates=[],
        expected_success=False,
        expected_attrs={},
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_SET_WORLD_RF_PROPERTIES,
    ids=[tc.name for tc in TEST_CASES_SET_WORLD_RF_PROPERTIES],
)
def test_set_world_rf_properties(
    test_case: SetWorldRfPropertiesTestCase,
) -> None:
    """Test set_world_rf_properties over wildcard, missing-id, and mixed cases."""
    stage = _create_stage_with_buildings(test_case.tile_bldgs)
    world = make_projection_world(stage, meters_per_unit=0.01)
    sim_cfg = _make_sim_cfg(test_case.exterior_updates, test_case.interior_updates)

    result = set_world_rf_properties(world, sim_cfg)

    if test_case.expected_success:
        match result:
            case Success():
                for prim_path, attrs in test_case.expected_attrs.items():
                    prim = stage.GetPrimAtPath(prim_path)
                    assert prim.IsValid()
                    for attr_name, expected_value in attrs.items():
                        assert prim.GetAttribute(attr_name).Get() == expected_value
            case Failure(code=c):
                raise AssertionError(f"set_world_rf_properties failed: {c}")
    else:
        match result:
            case Success(value=_):
                raise AssertionError("set_world_rf_properties should have failed")
            case Failure(code=c):
                assert c == -1


def _add_plain_meshes(stage: Usd.Stage, paths: List[str]) -> None:
    """Define meshes that carry no RF attributes (not RF meshes)."""
    for path in paths:
        UsdGeom.Mesh.Define(stage, path)


def _skip_warnings(caplog: pytest.LogCaptureFixture) -> List[str]:
    """Return the WARNING lines about building prims left unchanged."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "building prim(s) unchanged" in record.getMessage()
    ]


def test_set_world_rf_properties_warns_once_per_group_for_skipped_prims(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Prims that are not RF meshes are counted, one WARNING per update group.

    The update still succeeds and still changes every RF mesh it covers;
    the prims without ``AerialRFMesh`` stay unchanged as before, and the
    group says so once, with the count and the first path.
    """
    stage = _create_stage_with_buildings({"tile_0": {"exterior": ["bldg_rf"]}})
    plain = [
        "/World/tile_0/buildings/exterior/bldg_plain_a",
        "/World/tile_0/buildings/exterior/bldg_plain_b",
    ]
    _add_plain_meshes(stage, plain)
    world = make_projection_world(stage, meters_per_unit=0.01)
    sim_cfg = _make_sim_cfg(
        [
            UpdateAttrGroup(ids=["*"], attributes={"AerialRFDiffuse": False}),
            UpdateAttrGroup(
                ids=["bldg_plain_b", "bldg_rf"],
                attributes={"AerialRFTransmission": False},
            ),
        ],
        [],
    )

    caplog.set_level(logging.WARNING)
    result = set_world_rf_properties(world, sim_cfg)

    assert isinstance(result, Success)
    rf_prim = stage.GetPrimAtPath("/World/tile_0/buildings/exterior/bldg_rf")
    assert rf_prim.GetAttribute("AerialRFDiffuse").Get() is False
    assert rf_prim.GetAttribute("AerialRFTransmission").Get() is False
    for path in plain:
        assert not stage.GetPrimAtPath(path).HasAttribute("AerialRFDiffuse")

    assert _skip_warnings(caplog) == [
        "sim.BldgExterior update group 0 left 2 building prim(s) unchanged: "
        "they are not RF meshes (a mesh carrying AerialRFMesh). "
        f"First: {plain[0]}",
        "sim.BldgExterior update group 1 left 1 building prim(s) unchanged: "
        "they are not RF meshes (a mesh carrying AerialRFMesh). "
        f"First: {plain[1]}",
    ]


def test_set_world_rf_properties_names_the_interior_section(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An interior update names its own section in the WARNING."""
    stage = _create_stage_with_buildings({"tile_0": {"interior": ["bldg_rf"]}})
    _add_plain_meshes(stage, ["/World/tile_0/buildings/interior/bldg_plain"])
    world = make_projection_world(stage, meters_per_unit=0.01)
    sim_cfg = _make_sim_cfg(
        [], [UpdateAttrGroup(ids=["*"], attributes={"AerialRFDiffuse": False})]
    )

    caplog.set_level(logging.WARNING)
    assert isinstance(set_world_rf_properties(world, sim_cfg), Success)

    lines = _skip_warnings(caplog)
    assert len(lines) == 1
    assert lines[0].startswith("sim.BldgInterior update group 0 left 1 ")
    assert lines[0].endswith("First: /World/tile_0/buildings/interior/bldg_plain")


def test_set_world_rf_properties_is_quiet_when_every_prim_is_an_rf_mesh(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No prim left unchanged, no WARNING."""
    stage = _create_stage_with_buildings(
        {"tile_0": {"exterior": ["bldg_1", "bldg_2"], "interior": ["bldg_3"]}}
    )
    world = make_projection_world(stage, meters_per_unit=0.01)
    sim_cfg = _make_sim_cfg(
        [UpdateAttrGroup(ids=["*"], attributes={"AerialRFDiffuse": False})],
        [UpdateAttrGroup(ids=["bldg_3"], attributes={"AerialRFDiffuse": False})],
    )

    caplog.set_level(logging.WARNING)
    assert isinstance(set_world_rf_properties(world, sim_cfg), Success)
    assert not _skip_warnings(caplog)


# ============================================================================
# activate_interiors_for_indoor_users
# ============================================================================

_EXTERIOR_PATH = "/World/tile_0/buildings/exterior/bldg_1"
_INTERIOR_PATH = "/World/tile_0/buildings/interior/bldg_1"


def _two_prim_stage() -> Usd.Stage:
    """One exterior prim and one RF-inactive interior prim (transmission on).

    This is the state the map exporter writes for interiors.
    """
    stage = _create_stage_with_buildings(
        {"tile_0": {"exterior": ["bldg_1"], "interior": ["bldg_1"]}}
    )
    stage.GetPrimAtPath(_INTERIOR_PATH).GetAttribute("AerialRFMesh").Set(False)
    return stage


def _activation_lines(caplog: pytest.LogCaptureFixture) -> List[str]:
    """Return the log lines of the automatic interior activation."""
    return [
        record.getMessage()
        for record in caplog.records
        if "interior prims activated for RF" in record.getMessage()
    ]


@dataclass
class ActivateInteriorsTestCase:  # pylint: disable=too-many-instance-attributes
    """Test case for activate_interiors_for_indoor_users."""

    name: str
    interior_updates: List[UpdateAttrGroup]
    perc_indoor: float
    num_procedural: int
    num_3d_manual: int
    expected_interior_rf_mesh: bool
    expected_activated: int
    expected_line: Optional[str]


TEST_CASES_ACTIVATE_INTERIORS = [
    ActivateInteriorsTestCase(
        name="indoor_procedural_users_activate",
        interior_updates=[],
        perc_indoor=20.0,
        num_procedural=10,
        num_3d_manual=0,
        expected_interior_rf_mesh=True,
        expected_activated=1,
        expected_line=(
            "interior prims activated for RF: 20 % of procedural users are indoor "
            "(1 prims; a sim.BldgInterior AerialRFMesh setting overrides this)"
        ),
    ),
    ActivateInteriorsTestCase(
        name="manual_user_with_3d_waypoints_activates",
        interior_updates=[],
        perc_indoor=0.0,
        num_procedural=0,
        num_3d_manual=1,
        expected_interior_rf_mesh=True,
        expected_activated=1,
        expected_line=(
            "interior prims activated for RF: 1 manual user(s) carry 3-D waypoints "
            "(1 prims; a sim.BldgInterior AerialRFMesh setting overrides this)"
        ),
    ),
    ActivateInteriorsTestCase(
        name="both_signals_are_named",
        interior_updates=[],
        perc_indoor=12.5,
        num_procedural=8,
        num_3d_manual=2,
        expected_interior_rf_mesh=True,
        expected_activated=1,
        expected_line=(
            "interior prims activated for RF: 12.5 % of procedural users are "
            "indoor; 2 manual user(s) carry 3-D waypoints (1 prims; a "
            "sim.BldgInterior AerialRFMesh setting overrides this)"
        ),
    ),
    ActivateInteriorsTestCase(
        name="no_indoor_user_leaves_interiors_untouched",
        interior_updates=[],
        perc_indoor=0.0,
        num_procedural=10,
        num_3d_manual=0,
        expected_interior_rf_mesh=False,
        expected_activated=0,
        expected_line=None,
    ),
    ActivateInteriorsTestCase(
        name="indoor_share_without_procedural_users_is_no_signal",
        interior_updates=[],
        perc_indoor=20.0,
        num_procedural=0,
        num_3d_manual=0,
        expected_interior_rf_mesh=False,
        expected_activated=0,
        expected_line=None,
    ),
    ActivateInteriorsTestCase(
        name="explicit_false_wins_over_indoor_users",
        interior_updates=[
            UpdateAttrGroup(ids=["*"], attributes={"AerialRFMesh": False}),
        ],
        perc_indoor=20.0,
        num_procedural=10,
        num_3d_manual=1,
        expected_interior_rf_mesh=False,
        expected_activated=0,
        expected_line=None,
    ),
    ActivateInteriorsTestCase(
        name="explicit_true_activates_without_the_automatic_line",
        interior_updates=[
            UpdateAttrGroup(ids=["*"], attributes={"AerialRFMesh": True}),
        ],
        perc_indoor=20.0,
        num_procedural=10,
        num_3d_manual=1,
        expected_interior_rf_mesh=True,
        expected_activated=0,
        expected_line=None,
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_ACTIVATE_INTERIORS,
    ids=[tc.name for tc in TEST_CASES_ACTIVATE_INTERIORS],
)
def test_activate_interiors_for_indoor_users(
    test_case: ActivateInteriorsTestCase, caplog: pytest.LogCaptureFixture
) -> None:
    """Indoor users activate RF-inactive interiors unless the config decides.

    The configuration is applied first (``set_world_rf_properties``), as in
    ``build_prim_container``. The exterior prim and the interior
    ``AerialRFTransmission`` are never changed by the rule.
    """
    stage = _two_prim_stage()
    world = make_projection_world(stage, meters_per_unit=0.01)
    sim_cfg = _make_sim_cfg([], test_case.interior_updates)
    caplog.set_level(logging.INFO)

    assert isinstance(set_world_rf_properties(world, sim_cfg), Success)
    result = activate_interiors_for_indoor_users(
        world,
        sim_cfg,
        test_case.perc_indoor,
        test_case.num_procedural,
        test_case.num_3d_manual,
    )

    assert result == Success(test_case.expected_activated)
    interior = stage.GetPrimAtPath(_INTERIOR_PATH)
    exterior = stage.GetPrimAtPath(_EXTERIOR_PATH)
    assert (
        interior.GetAttribute("AerialRFMesh").Get()
        is test_case.expected_interior_rf_mesh
    )
    assert interior.GetAttribute("AerialRFTransmission").Get() is True
    for attr_name in ("AerialRFMesh", "AerialRFTransmission"):
        assert exterior.GetAttribute(attr_name).Get() is True
    expected_lines = [test_case.expected_line] if test_case.expected_line else []
    assert _activation_lines(caplog) == expected_lines


def test_activate_interiors_keeps_transmission_off_and_active_prims() -> None:
    """An interior already active is not counted; transmission off stays off.

    Older maps carry interiors RF-active with transmission off: indoor users
    change nothing there and no line is written.
    """
    stage = _create_stage_with_buildings(
        {"tile_0": {"interior": ["bldg_on", "bldg_off"]}}
    )
    on = stage.GetPrimAtPath("/World/tile_0/buildings/interior/bldg_on")
    off = stage.GetPrimAtPath("/World/tile_0/buildings/interior/bldg_off")
    off.GetAttribute("AerialRFMesh").Set(False)
    for prim in (on, off):
        prim.GetAttribute("AerialRFTransmission").Set(False)
    _add_plain_meshes(stage, ["/World/tile_0/buildings/interior/bldg_plain"])
    world = make_projection_world(stage, meters_per_unit=0.01)

    result = activate_interiors_for_indoor_users(world, _make_sim_cfg([], []), 0, 0, 3)

    assert result == Success(1)
    for prim in (on, off):
        assert prim.GetAttribute("AerialRFMesh").Get() is True
        assert prim.GetAttribute("AerialRFTransmission").Get() is False
    plain = stage.GetPrimAtPath("/World/tile_0/buildings/interior/bldg_plain")
    assert not plain.HasAttribute("AerialRFMesh")


def test_activate_interiors_skips_a_tile_without_interiors() -> None:
    """A map exported without interiors is not an error."""
    stage = _create_stage_with_buildings({"tile_0": {"exterior": ["bldg_1"]}})
    world = make_projection_world(stage, meters_per_unit=0.01)

    result = activate_interiors_for_indoor_users(world, _make_sim_cfg([], []), 50, 4, 0)

    assert result == Success(0)

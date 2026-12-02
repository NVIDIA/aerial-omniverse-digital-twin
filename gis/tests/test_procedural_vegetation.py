# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for procedural vegetation: OSM parser, point sampler, and importer."""

from __future__ import annotations

import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon, box

from aodt_py.importers.osm_geometry import parse_osm_polygons, parse_osm_tree_positions
from aodt_py.importers.point_sampler import sample_points, sample_points_per_hectare
from aodt_py.importers.procedural_vegetation import ProceduralVegetationImporter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def osm_xml_path(tmp_path: Path) -> str:
    """Write a minimal OSM XML with one building and one road."""
    xml = textwrap.dedent("""\
        <?xml version='1.0' encoding='UTF-8'?>
        <osm version='0.6'>
          <node id="1" lat="48.0000" lon="11.0000"/>
          <node id="2" lat="48.0001" lon="11.0000"/>
          <node id="3" lat="48.0001" lon="11.0001"/>
          <node id="4" lat="48.0000" lon="11.0001"/>

          <node id="10" lat="48.0003" lon="11.0000"/>
          <node id="11" lat="48.0003" lon="11.0005"/>

          <way id="100">
            <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
            <tag k="building" v="yes"/>
          </way>

          <way id="200">
            <nd ref="10"/><nd ref="11"/>
            <tag k="highway" v="residential"/>
          </way>
        </osm>
    """)
    p = tmp_path / "test.osm"
    p.write_text(xml, encoding="utf-8")
    return str(p)


@pytest.fixture()
def simple_polygon() -> Polygon:
    return box(0, 0, 100, 100)


@pytest.fixture()
def polygon_with_hole() -> Polygon:
    outer = [(0, 0), (100, 0), (100, 100), (0, 100)]
    inner = [(40, 40), (60, 40), (60, 60), (40, 60)]
    return Polygon(outer, [inner])


# ---------------------------------------------------------------------------
# OSM parser tests
# ---------------------------------------------------------------------------

class TestParseOsmPolygons:

    def test_extracts_building(self, osm_xml_path: str):
        polys = parse_osm_polygons(osm_xml_path, {"building": None})
        assert len(polys) == 1
        poly = polys[0]
        assert poly.is_valid
        assert poly.area > 0

    def test_extracts_road_as_buffered_polygon(self, osm_xml_path: str):
        polys = parse_osm_polygons(osm_xml_path, {"highway": None})
        assert len(polys) == 1
        poly = polys[0]
        assert poly.is_valid
        assert poly.area > 0

    def test_returns_empty_for_unmatched_tags(self, osm_xml_path: str):
        polys = parse_osm_polygons(osm_xml_path, {"natural": ["water"]})
        assert len(polys) == 0

    def test_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            parse_osm_polygons(str(tmp_path / "missing.osm"), {"building": None})

    def test_multiple_tag_keys(self, osm_xml_path: str):
        polys = parse_osm_polygons(
            osm_xml_path,
            {"building": None, "highway": None},
        )
        assert len(polys) == 2


# ---------------------------------------------------------------------------
# Point sampler tests
# ---------------------------------------------------------------------------

class TestSamplePoints:

    def test_uniform_all_inside(self, simple_polygon: Polygon):
        pts = sample_points(simple_polygon, 500, rng=np.random.default_rng(42))
        assert pts.shape == (500, 2)
        for x, y in pts:
            assert simple_polygon.contains(Point(x, y))

    def test_zero_n_returns_empty(self, simple_polygon: Polygon):
        pts = sample_points(simple_polygon, 0)
        assert pts.shape == (0, 2)

    def test_empty_geometry_returns_empty(self):
        pts = sample_points(Polygon(), 100)
        assert pts.shape == (0, 2)

    def test_clustered_all_inside(self, simple_polygon: Polygon):
        pts = sample_points(
            simple_polygon, 200,
            cluster_size=5, cluster_sigma=5.0,
            rng=np.random.default_rng(42),
        )
        assert len(pts) > 0
        for x, y in pts:
            assert simple_polygon.contains(Point(x, y))

    def test_respects_holes(self, polygon_with_hole: Polygon):
        pts = sample_points(
            polygon_with_hole, 1000,
            rng=np.random.default_rng(42),
        )
        assert len(pts) > 0
        hole = box(40, 40, 60, 60)
        for x, y in pts:
            assert not hole.contains(Point(x, y)), f"Point ({x},{y}) is in the hole"

    def test_multipolygon(self):
        p1 = box(0, 0, 10, 10)
        p2 = box(50, 50, 60, 60)
        mp = MultiPolygon([p1, p2])
        pts = sample_points(mp, 200, rng=np.random.default_rng(42))
        assert len(pts) == 200
        for x, y in pts:
            assert mp.contains(Point(x, y))

    def test_reproducible_with_seed(self, simple_polygon: Polygon):
        pts1 = sample_points(simple_polygon, 50, rng=np.random.default_rng(123))
        pts2 = sample_points(simple_polygon, 50, rng=np.random.default_rng(123))
        np.testing.assert_array_equal(pts1, pts2)


class TestMinSpacing:

    def test_spacing_enforced(self, simple_polygon: Polygon):
        min_dist = 5.0
        pts = sample_points(
            simple_polygon, 500,
            min_spacing=min_dist,
            rng=np.random.default_rng(42),
        )
        assert len(pts) > 0
        from scipy.spatial import KDTree
        tree = KDTree(pts)
        pairs = tree.query_pairs(min_dist - 1e-9)
        assert len(pairs) == 0, f"Found {len(pairs)} pairs closer than {min_dist}"


class TestSamplePointsPerHectare:

    def test_density_approximately_matches(self):
        side = 1000.0  # 1km x 1km = 100 hectares
        poly = box(0, 0, side, side)
        density = 10.0
        pts = sample_points_per_hectare(
            poly, density,
            area_m2=side * side,
            rng=np.random.default_rng(42),
        )
        expected = density * (side * side / 10_000)
        assert abs(len(pts) - expected) / expected < 0.15, (
            f"Expected ~{expected}, got {len(pts)}"
        )


# ---------------------------------------------------------------------------
# Procedural vegetation importer tests
# ---------------------------------------------------------------------------

class TestProceduralVegetationImporter:

    def test_produces_instances(self, osm_xml_path: str):
        importer = ProceduralVegetationImporter()
        layer = importer.run(
            osm_file=osm_xml_path,
            bounds=(11.0, 48.0, 11.001, 48.001),
            density=200.0,
            scale_min=0.8,
            scale_max=1.2,
            seed=42,
        )
        assert layer.count > 0
        assert layer.scales is not None
        assert layer.orientations is not None
        assert layer.scales.shape == (layer.count, 3)
        assert layer.orientations.shape == (layer.count,)

    def test_no_trees_inside_building(self, osm_xml_path: str):
        building_polys = parse_osm_polygons(
            osm_xml_path, {"building": None},
        )
        assert len(building_polys) > 0
        building = building_polys[0]

        importer = ProceduralVegetationImporter()
        layer = importer.run(
            osm_file=osm_xml_path,
            bounds=(11.0, 48.0, 11.001, 48.001),
            density=500.0,
            seed=42,
        )
        if layer.count == 0:
            return

        for i in range(layer.count):
            lon, lat = layer.positions_geo[i]
            assert not building.contains(Point(lon, lat)), (
                f"Tree {i} at ({lon},{lat}) is inside a building"
            )

    def test_scales_within_range(self, osm_xml_path: str):
        importer = ProceduralVegetationImporter()
        layer = importer.run(
            osm_file=osm_xml_path,
            bounds=(11.0, 48.0, 11.001, 48.001),
            density=200.0,
            scale_min=0.5,
            scale_max=1.5,
            seed=42,
        )
        if layer.count == 0:
            return
        assert layer.scales[:, 0].min() >= 0.5 - 1e-9
        assert layer.scales[:, 0].max() <= 1.5 + 1e-9

    def test_empty_when_all_excluded(self):
        """If the entire area is one big building, no trees should be placed."""
        xml = textwrap.dedent("""\
            <?xml version='1.0' encoding='UTF-8'?>
            <osm version='0.6'>
              <node id="1" lat="48.0" lon="11.0"/>
              <node id="2" lat="48.001" lon="11.0"/>
              <node id="3" lat="48.001" lon="11.001"/>
              <node id="4" lat="48.0" lon="11.001"/>
              <way id="100">
                <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
                <tag k="building" v="yes"/>
              </way>
            </osm>
        """)
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".osm", delete=False, encoding="utf-8",
        ) as f:
            f.write(xml)
            path = f.name

        importer = ProceduralVegetationImporter()
        layer = importer.run(
            osm_file=path,
            bounds=(11.0, 48.0, 11.001, 48.001),
            density=200.0,
            seed=42,
        )
        assert layer.count == 0


# ---------------------------------------------------------------------------
# OSM tree position parsing tests
# ---------------------------------------------------------------------------

@pytest.fixture()
def osm_with_trees_path(tmp_path: Path) -> str:
    """OSM XML with individual trees, a tree row, and a building."""
    xml = textwrap.dedent("""\
        <?xml version='1.0' encoding='UTF-8'?>
        <osm version='0.6'>
          <node id="1" lat="48.0005" lon="11.0005">
            <tag k="natural" v="tree"/>
            <tag k="height" v="12"/>
          </node>
          <node id="2" lat="48.0006" lon="11.0006">
            <tag k="natural" v="tree"/>
          </node>
          <node id="3" lat="48.0007" lon="11.0004">
            <tag k="natural" v="tree"/>
            <tag k="height" v="8.5 m"/>
          </node>

          <node id="10" lat="48.0002" lon="11.0001"/>
          <node id="11" lat="48.0002" lon="11.0009"/>
          <way id="300">
            <nd ref="10"/><nd ref="11"/>
            <tag k="natural" v="tree_row"/>
            <tag k="height" v="15"/>
          </way>

          <node id="20" lat="48.0000" lon="11.0000"/>
          <node id="21" lat="48.0001" lon="11.0000"/>
          <node id="22" lat="48.0001" lon="11.0001"/>
          <node id="23" lat="48.0000" lon="11.0001"/>
          <way id="100">
            <nd ref="20"/><nd ref="21"/><nd ref="22"/><nd ref="23"/><nd ref="20"/>
            <tag k="building" v="yes"/>
          </way>
        </osm>
    """)
    p = tmp_path / "trees.osm"
    p.write_text(xml, encoding="utf-8")
    return str(p)


class TestParseOsmTreePositions:

    def test_finds_individual_trees(self, osm_with_trees_path: str):
        trees = parse_osm_tree_positions(osm_with_trees_path)
        individual = [(lon, lat, h) for lon, lat, h in trees
                      if abs(lat - 48.0005) < 0.001 and h is not None and abs(h - 12) < 0.01]
        assert len(individual) >= 1

    def test_total_count_includes_tree_row(self, osm_with_trees_path: str):
        trees = parse_osm_tree_positions(osm_with_trees_path)
        assert len(trees) > 3, (
            f"Expected >3 (3 individual + tree row interpolated), got {len(trees)}"
        )

    def test_parses_height_with_unit(self, osm_with_trees_path: str):
        trees = parse_osm_tree_positions(osm_with_trees_path)
        heights = [h for _, _, h in trees if h is not None]
        assert 8.5 in heights, f"Expected 8.5 in heights, got {heights}"

    def test_none_height_when_missing(self, osm_with_trees_path: str):
        trees = parse_osm_tree_positions(osm_with_trees_path)
        individual_no_height = [
            (lon, lat, h) for lon, lat, h in trees
            if abs(lat - 48.0006) < 0.0001 and h is None
        ]
        assert len(individual_no_height) == 1

    def test_tree_row_height_propagated(self, osm_with_trees_path: str):
        trees = parse_osm_tree_positions(osm_with_trees_path)
        row_trees = [
            (lon, lat, h) for lon, lat, h in trees
            if abs(lat - 48.0002) < 0.0001
        ]
        assert len(row_trees) >= 2
        for _, _, h in row_trees:
            assert h == 15.0

    def test_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            parse_osm_tree_positions(str(tmp_path / "missing.osm"))


# ---------------------------------------------------------------------------
# Mapped tree integration tests
# ---------------------------------------------------------------------------

class TestMappedTreeIntegration:

    def test_mapped_trees_appear_in_output(self, osm_with_trees_path: str):
        """Mapped tree positions should appear in the final InstanceLayer."""
        importer = ProceduralVegetationImporter()
        layer = importer.run(
            osm_file=osm_with_trees_path,
            bounds=(11.0, 48.0, 11.001, 48.001),
            density=50.0,
            seed=42,
        )
        assert layer.count > 0
        mapped_lats = {48.0005, 48.0006, 48.0007}
        found = 0
        for i in range(layer.count):
            lat = layer.positions_geo[i, 1]
            for ml in mapped_lats:
                if abs(lat - ml) < 1e-6:
                    found += 1
                    break
        assert found == 3, f"Expected 3 mapped trees in output, found {found}"

    def test_mapped_trees_with_height_get_derived_scale(self, osm_with_trees_path: str):
        """Trees with a height tag should get scale = height / prototype_height."""
        importer = ProceduralVegetationImporter()
        proto_h = 10.0
        layer = importer.run(
            osm_file=osm_with_trees_path,
            bounds=(11.0, 48.0, 11.001, 48.001),
            density=50.0,
            prototype_height_m=proto_h,
            scale_min=0.5,
            scale_max=2.0,
            seed=42,
        )
        for i in range(layer.count):
            lat = layer.positions_geo[i, 1]
            if abs(lat - 48.0005) < 1e-6:
                expected = 12.0 / proto_h
                assert abs(layer.scales[i, 0] - expected) < 1e-6, (
                    f"Expected scale {expected}, got {layer.scales[i, 0]}"
                )
                break

    def test_mapped_count_reduces_procedural(self, osm_with_trees_path: str):
        """With mapped trees, fewer procedural trees should be generated."""
        importer = ProceduralVegetationImporter()
        layer_with = importer.run(
            osm_file=osm_with_trees_path,
            bounds=(11.0, 48.0, 11.001, 48.001),
            density=50.0,
            seed=42,
        )
        xml_no_trees = textwrap.dedent("""\
            <?xml version='1.0' encoding='UTF-8'?>
            <osm version='0.6'>
              <node id="20" lat="48.0000" lon="11.0000"/>
              <node id="21" lat="48.0001" lon="11.0000"/>
              <node id="22" lat="48.0001" lon="11.0001"/>
              <node id="23" lat="48.0000" lon="11.0001"/>
              <way id="100">
                <nd ref="20"/><nd ref="21"/><nd ref="22"/><nd ref="23"/><nd ref="20"/>
                <tag k="building" v="yes"/>
              </way>
            </osm>
        """)
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".osm", delete=False, encoding="utf-8",
        ) as f:
            f.write(xml_no_trees)
            no_trees_path = f.name

        layer_without = importer.run(
            osm_file=no_trees_path,
            bounds=(11.0, 48.0, 11.001, 48.001),
            density=50.0,
            seed=42,
        )
        assert layer_with.count <= layer_without.count + 10, (
            "Mapped trees should not significantly inflate total count"
        )


# ---------------------------------------------------------------------------
# Overlap resolution tests
# ---------------------------------------------------------------------------

class TestOverlapResolution:

    def test_no_canopy_overlaps_when_enforced(self, osm_xml_path: str):
        """With enforce_no_overlap=True, no two canopies should intersect."""
        from scipy.spatial import KDTree

        proto_w = 6.0
        importer = ProceduralVegetationImporter()
        layer = importer.run(
            osm_file=osm_xml_path,
            bounds=(10.999, 47.999, 11.002, 48.002),
            density=300.0,
            scale_min=0.5,
            scale_max=1.5,
            prototype_width_m=proto_w,
            enforce_no_overlap=True,
            seed=42,
        )
        if layer.count < 2:
            return

        r_deg = (proto_w / 2.0) / 111_320.0
        positions = layer.positions_geo
        scales = layer.scales[:, 0]

        tree = KDTree(positions)
        max_search = 2 * scales.max() * r_deg
        pairs = tree.query_pairs(max_search)

        for i, j in pairs:
            dist = np.linalg.norm(positions[i] - positions[j])
            canopy_sum = (scales[i] + scales[j]) * r_deg
            assert dist >= canopy_sum - 1e-12, (
                f"Trees {i} and {j} overlap: dist={dist:.10f}, "
                f"canopy_sum={canopy_sum:.10f}"
            )

    def test_overlap_resolution_skipped_when_disabled(self, osm_xml_path: str):
        """With enforce_no_overlap=False, more trees may be placed."""
        importer = ProceduralVegetationImporter()
        layer_strict = importer.run(
            osm_file=osm_xml_path,
            bounds=(10.999, 47.999, 11.002, 48.002),
            density=500.0,
            scale_min=0.5,
            scale_max=1.5,
            enforce_no_overlap=True,
            seed=42,
        )
        layer_relaxed = importer.run(
            osm_file=osm_xml_path,
            bounds=(10.999, 47.999, 11.002, 48.002),
            density=500.0,
            scale_min=0.5,
            scale_max=1.5,
            enforce_no_overlap=False,
            seed=42,
        )
        assert layer_relaxed.count >= layer_strict.count, (
            "Relaxed mode should retain at least as many trees"
        )

    def test_scales_stay_above_minimum(self, osm_xml_path: str):
        """All surviving trees should have scale >= scale_min."""
        importer = ProceduralVegetationImporter()
        s_min = 0.6
        layer = importer.run(
            osm_file=osm_xml_path,
            bounds=(10.999, 47.999, 11.002, 48.002),
            density=300.0,
            scale_min=s_min,
            scale_max=1.5,
            enforce_no_overlap=True,
            seed=42,
        )
        if layer.count == 0:
            return
        assert layer.scales[:, 0].min() >= s_min - 1e-9, (
            f"Found scale {layer.scales[:, 0].min()} below minimum {s_min}"
        )


# ---------------------------------------------------------------------------
# Work-CRS (metres) tests — P3.1
# ---------------------------------------------------------------------------

@pytest.fixture()
def osm_60n_path(tmp_path: Path) -> str:
    """OSM XML with one ~45 m square building at 60° N."""
    xml = textwrap.dedent("""\
        <?xml version='1.0' encoding='UTF-8'?>
        <osm version='0.6'>
          <node id="1" lat="60.0000" lon="11.0000"/>
          <node id="2" lat="60.0004" lon="11.0000"/>
          <node id="3" lat="60.0004" lon="11.0008"/>
          <node id="4" lat="60.0000" lon="11.0008"/>
          <way id="100">
            <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
            <tag k="building" v="yes"/>
          </way>
        </osm>
    """)
    p = tmp_path / "north.osm"
    p.write_text(xml, encoding="utf-8")
    return str(p)


def _dense_boundary(poly, geod, n_per_edge: int = 50) -> np.ndarray:
    """Densify a WGS-84 polygon boundary along the geodesic."""
    coords = list(poly.exterior.coords)
    pts: list[tuple[float, float]] = []
    for (lon1, lat1), (lon2, lat2) in zip(coords, coords[1:]):
        pts.append((lon1, lat1))
        pts.extend(geod.npts(lon1, lat1, lon2, lat2, n_per_edge))
    return np.asarray(pts)


class TestWorkCrs:

    def test_building_buffer_isotropic_at_60n(self, osm_60n_path: str):
        """At 60° N the metre buffer must hold in BOTH axes; the old
        metres/111320 code left a 2x smaller E-W gap."""
        import pyproj

        proto_w = 6.0
        scale_max = 1.2
        canopy_buffer_m = 0.5 * scale_max * proto_w  # 3.6 m

        importer = ProceduralVegetationImporter()
        layer = importer.run(
            osm_file=osm_60n_path,
            bounds=(10.999, 59.9995, 11.003, 60.0015),
            density=400.0,
            scale_max=scale_max,
            prototype_width_m=proto_w,
            cluster_size=1,
            enforce_no_overlap=False,
            seed=0,
        )
        assert layer.count > 0

        building = parse_osm_polygons(osm_60n_path, {"building": None})[0]
        geod = pyproj.Geod(ellps="WGS84")
        boundary = _dense_boundary(building, geod)

        min_lon, min_lat, max_lon, max_lat = building.bounds
        ew_gaps: list[float] = []
        ns_gaps: list[float] = []
        for lon, lat in layer.positions_geo:
            _, _, dist = geod.inv(
                np.full(len(boundary), lon), np.full(len(boundary), lat),
                boundary[:, 0], boundary[:, 1],
            )
            d = float(np.min(dist))
            assert d >= canopy_buffer_m - 0.05, (
                f"Tree at ({lon},{lat}) only {d:.2f} m from building "
                f"(buffer {canopy_buffer_m} m)"
            )
            if min_lat <= lat <= max_lat:
                ew_gaps.append(d)
            if min_lon <= lon <= max_lon:
                ns_gaps.append(d)

        if ew_gaps:
            assert min(ew_gaps) >= 0.95 * canopy_buffer_m, (
                f"E-W gap {min(ew_gaps):.2f} m < 95% of {canopy_buffer_m} m"
            )
        if ns_gaps:
            assert min(ns_gaps) >= 0.95 * canopy_buffer_m

    def test_work_crs_passthrough_from_scene_builder(self, monkeypatch):
        """SceneBuilder forwards frame.scene_crs as work_crs."""
        from aodt_py.scene_builder import SceneBuilder
        from aodt_py.scene_data import InstanceLayer

        captured: dict = {}

        def fake_run(self, **kwargs):
            captured.update(kwargs)
            return InstanceLayer(
                positions_geo=np.empty((0, 2), dtype=np.float64),
                usd_path="/World/vegetation",
            )

        monkeypatch.setattr(ProceduralVegetationImporter, "run", fake_run)

        scene = SceneBuilder()
        scene.set_scene_crs("EPSG:32654")
        scene.import_vegetation(
            "procedural",
            bounds=(139.0, 35.0, 140.0, 36.0),
            extra_water_polys=None,
        )

        assert captured.get("work_crs") == "EPSG:32654"

    def test_reproducible_same_seed(self, osm_xml_path: str):
        importer = ProceduralVegetationImporter()
        kwargs = dict(
            osm_file=osm_xml_path,
            bounds=(10.999, 47.999, 11.002, 48.002),
            density=200.0,
            seed=7,
        )
        a = importer.run(**kwargs)
        b = importer.run(**kwargs)
        np.testing.assert_array_equal(a.positions_geo, b.positions_geo)


def test_work_crs_rejects_geographic():
    """work_crs=EPSG:4326 must fail before any OSM parsing happens."""
    importer = ProceduralVegetationImporter()
    with pytest.raises(ValueError, match="projected|metre"):
        importer.run(
            osm_file="/nonexistent/dummy.osm",
            bounds=(10.999, 47.999, 11.002, 48.002),
            work_crs="EPSG:4326",
        )


def test_work_crs_rejects_non_metre_units():
    """A projected CRS in US survey feet is not a metre work CRS."""
    importer = ProceduralVegetationImporter()
    with pytest.raises(ValueError, match="metre"):
        importer.run(
            osm_file="/nonexistent/dummy.osm",
            bounds=(10.999, 47.999, 11.002, 48.002),
            work_crs="EPSG:2263",
        )

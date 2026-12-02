# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the crs.py helper functions added in Phase 1."""

from __future__ import annotations

import numpy as np
import pyproj
import pytest

from aodt_py.crs import (
    crs_from_srsname,
    detect_axis_swap,
    get_transformer,
    named_vertical_crs,
    normalize_crs,
    to_xy_order,
    transform_bounds_wgs84,
    utm_crs_for,
    vertical_crs_of,
)


class TestCrsFromSrsName:
    @pytest.mark.parametrize(
        "srs,expected",
        [
            ("EPSG:6697", "EPSG:6697"),
            ("urn:ogc:def:crs:EPSG::6697", "EPSG:6697"),
            ("http://www.opengis.net/def/crs/EPSG/0/6697", "EPSG:6697"),
            ("urn:ogc:def:crs,crs:EPSG::6668,crs:EPSG::6695", "EPSG:6668+6695"),
        ],
    )
    def test_parseable_forms(self, srs, expected):
        assert crs_from_srsname(srs) == expected

    @pytest.mark.parametrize("bad", [None, "", "   ", "not-a-crs", "urn:x:1"])
    def test_unparseable_returns_none(self, bad):
        assert crs_from_srsname(bad) is None


class TestNormalizeCrsDatumFix:
    """Legacy PROJ strings carry ``+ellps=WGS84`` without a datum, which PROJ
    treats as an unknown datum (ballpark ops). normalize_crs must fix them."""

    LEGACY = (
        "+proj=tmerc +lat_0=35.681 +lon_0=139.767 +k=1 +x_0=0 +y_0=0 "
        "+ellps=WGS84 +units=m +no_defs"
    )

    def test_ellps_becomes_datum(self):
        out = normalize_crs(self.LEGACY)
        assert "+datum=WGS84" in out
        assert "+ellps=WGS84" not in out

    def test_towgs84_left_alone(self):
        s = self.LEGACY.replace("+ellps=WGS84", "+ellps=WGS84 +towgs84=1,2,3")
        assert normalize_crs(s) == s

    def test_datum_left_alone(self):
        s = self.LEGACY.replace("+ellps=WGS84", "+datum=WGS84")
        assert normalize_crs(s) == s

    def test_osm_tmerc_to_anchor_tmerc_not_ballpark(self):
        from aodt_py.cesium3dtiles.helpers import _local_tmerc_proj

        tx = get_transformer(
            normalize_crs(self.LEGACY), _local_tmerc_proj(139.767, 35.681),
        )
        assert "ballpark" not in (tx.description or "").lower()

    def test_epsg3857_to_osm_tmerc_not_ballpark(self):
        from aodt_py.importers.osm3d_buildings import _wgs84_tmerc_crs

        tx = get_transformer("EPSG:3857", _wgs84_tmerc_crs(35.681, 139.767))
        assert "ballpark" not in (tx.description or "").lower()


class TestDetectAxisSwap:
    def test_epsg3879_en_data(self):
        # hel.gml stores E,N although EPSG:3879's authority order is N,E.
        pts = np.array([[25496601.0, 6672832.0]])
        assert detect_axis_swap(pts, "EPSG:3879") is False

    def test_epsg6697_latlon_data(self):
        pts = np.array([[35.68, 139.76]])  # (lat, lon) as-given
        assert detect_axis_swap(pts, "EPSG:6697") is True

    def test_epsg32654_en_data(self):
        assert detect_axis_swap(np.array([[390000.0, 3950000.0]]), "EPSG:32654") is False

    def test_epsg6677_authority_data(self):
        tx = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:6677", always_xy=True)
        e, n = tx.transform(139.767, 35.681)
        assert detect_axis_swap(np.array([[n, e]]), "EPSG:6677") is True

    def test_empty_sample_falls_back_to_authority(self):
        assert detect_axis_swap(np.empty((0, 2)), "EPSG:6677") is True
        assert detect_axis_swap(np.empty((0, 2)), "EPSG:32654") is False

    def test_find_bounds_detects_en_order(self, monkeypatch):
        """EPSG:3879 data stored E,N: bounds must centre on Helsinki."""
        from aodt_py.importers import gml_cache

        verts = np.array([
            [25496601.0, 6672832.0, 0.0],
            [25496701.0, 6672832.0, 0.0],
            [25496701.0, 6672932.0, 10.0],
            [25496601.0, 6672932.0, 0.0],
        ])
        monkeypatch.setattr(
            gml_cache, "load_citygml",
            lambda p: {"b": {"kind": 0, "polygon_vertices": verts}},
        )
        monkeypatch.setattr(gml_cache, "_structure_is_terrain", lambda s: False)
        out = gml_cache.find_citygml_bounds_geographic(["x.gml"], "EPSG:3879")
        centre_lon = (out[0] + out[2]) / 2
        centre_lat = (out[1] + out[3]) / 2
        assert centre_lon == pytest.approx(24.946, abs=0.01)
        assert centre_lat == pytest.approx(60.170, abs=0.01)

    def test_find_bounds_keeps_an_antimeridian_crossing(self, monkeypatch):
        """A 2 km box across 180 E keeps its size and its UTM zone.

        The box (UTM 60N) comes back with west > east, and the GML job
        derives a UTM zone at 180 E, not one at 0.
        """
        from aodt_py.importers import gml_cache
        from aodt_py.jobs import gml as gml_job

        tx = pyproj.Transformer.from_crs(
            "EPSG:4326", "EPSG:32660", always_xy=True,
        )
        x, y = tx.transform(180.0, 52.0)
        verts = np.array([
            [x - 1000.0, y - 500.0, 0.0],
            [x + 1000.0, y + 500.0, 10.0],
        ])
        monkeypatch.setattr(
            gml_cache, "load_citygml",
            lambda p: {"b": {"kind": 0, "polygon_vertices": verts}},
        )
        monkeypatch.setattr(gml_cache, "_structure_is_terrain", lambda s: False)
        for margin in (None, 200.0):
            w, s_, e, n = gml_cache.find_citygml_bounds_geographic(
                ["x.gml"], "EPSG:32660", margin_meters=margin,
            )
            assert w > e
            assert (e - w) % 360.0 < 0.1
            assert s_ < 52.0 < n
        assert gml_job._derive_utm_epsg(["x.gml"], "EPSG:32660") in (
            "EPSG:32660", "EPSG:32601",
        )


class TestToXyOrder:
    @pytest.mark.parametrize(
        "crs,expected",
        [
            ("EPSG:4326", True),    # lat (north) first
            ("EPSG:6677", True),    # JGD2011 plane IX: northing first
            ("EPSG:32654", False),  # UTM: easting first
            ("EPSG:3857", False),   # Web Mercator: easting first
        ],
    )
    def test_axis_order(self, crs, expected):
        assert to_xy_order(crs) is expected


class TestUtmCrsFor:
    def test_jgd2011_tokyo(self):
        # JGD2011 compound CRS at Tokyo -> JGD2011 UTM zone 54 (EPSG:6691).
        assert utm_crs_for(139.767, 35.681, "EPSG:6668") == "EPSG:6691"

    @pytest.mark.parametrize("crs", ["EPSG:6697", "EPSG:6668+6695"])
    def test_jgd2011_compound(self, crs):
        # Compound JGD2011 + JGD2011 height, as declared by the GML srsName
        # (code or compound URN): the datum comes from the horizontal part.
        assert utm_crs_for(139.767, 35.681, crs) == "EPSG:6691"

    def test_wgs84_northern(self):
        assert utm_crs_for(139.767, 35.681, "EPSG:4326") == "EPSG:32654"

    def test_southern_hemisphere(self):
        code = utm_crs_for(151.2, -33.87, "EPSG:4326")
        assert code.startswith("EPSG:327")


class TestConvertWgsToUtmCode:
    @pytest.mark.parametrize(
        "lon,lat,expected",
        [
            (180.0, 10.0, 32660),   # antimeridian clamps to zone 60, not 1
            (-180.0, 10.0, 32601),
            (179.9, 10.0, 32660),
            (0.0, 10.0, 32631),
            (0.0, -10.0, 32731),
        ],
    )
    def test_zone_edges(self, lon, lat, expected):
        from aodt_py.crs import convert_wgs_to_utm_code

        assert convert_wgs_to_utm_code(lon, lat) == expected


class TestNamedVerticalCrs:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("egm96", "EPSG:5773"),
            ("egm2008", "EPSG:3855"),
            ("ellipsoid", "ellipsoid"),
            ("EPSG:5773", "EPSG:5773"),
        ],
    )
    def test_names(self, name, expected):
        assert named_vertical_crs(name) == expected

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            named_vertical_crs("bogus")


class TestVerticalCrsOf:
    def test_compound(self):
        assert vertical_crs_of("EPSG:6697") == "EPSG:6695"

    def test_non_compound(self):
        assert vertical_crs_of("EPSG:4326") is None
        assert vertical_crs_of("EPSG:32654") is None


class TestTransformBoundsWgs84:
    def test_projected_box_matches_densified_edge(self):
        # UTM 54N box around Tokyo.
        box = (370000.0, 3950000.0, 371000.0, 3951000.0)
        result = transform_bounds_wgs84(box, "EPSG:32654")

        # Brute-force: densify each edge and transform corner-to-corner.
        tx = pyproj.Transformer.from_crs(
            "EPSG:32654", "EPSG:4326", always_xy=True,
        )
        xs = np.concatenate([
            np.linspace(box[0], box[2], 50), np.full(50, box[2]),
            np.linspace(box[0], box[2], 50), np.full(50, box[0]),
        ])
        ys = np.concatenate([
            np.full(50, box[1]), np.linspace(box[1], box[3], 50),
            np.full(50, box[3]), np.linspace(box[1], box[3], 50),
        ])
        lons, lats = tx.transform(xs, ys)
        assert result[0] == pytest.approx(float(np.min(lons)), abs=1e-6)
        assert result[1] == pytest.approx(float(np.min(lats)), abs=1e-6)
        assert result[2] == pytest.approx(float(np.max(lons)), abs=1e-6)
        assert result[3] == pytest.approx(float(np.max(lats)), abs=1e-6)


class TestGetTransformer:
    def test_cached_same_object(self):
        a = get_transformer("EPSG:4326", "EPSG:32654")
        b = get_transformer("EPSG:4326", "EPSG:32654")
        assert a is b

    def test_horizontal_ballpark_raises(self):
        """A datum-less PROJ CRS -> WGS-84 is a ballpark op: hard error."""
        no_datum = (
            "+proj=tmerc +lat_0=0 +lon_0=0 +k=1 +x_0=0 +y_0=0 "
            "+a=6378137 +rf=298.257223563 +units=m +no_defs"
        )
        with pytest.raises(RuntimeError, match="Ballpark"):
            get_transformer(no_datum, "EPSG:4326")

    def test_vertical_ballpark_only_raises(self):
        """A vertical CRS with only a ballpark operation is a hard failure."""
        from aodt_py.crs import _grid_accurate_transformer

        # AIOC95 depth: PROJ knows no grid-based operation to WGS 84 at all.
        with pytest.raises(RuntimeError, match="ballpark"):
            _grid_accurate_transformer("EPSG:4326+5734", "EPSG:4979")

    def test_vertical_missing_grid_raises_offline(self, monkeypatch):
        """EGM96 needs us_nga_egm96_15.tif; without it and offline -> error."""
        from pathlib import Path

        from aodt_py.crs import _grid_accurate_transformer

        if list(Path(pyproj.datadir.get_data_dir()).glob("us_nga_egm96*.tif")):
            pytest.skip("EGM96 grid bundled locally")
        was = pyproj.network.is_network_enabled()
        pyproj.network.set_network_enabled(False)
        try:
            with pytest.raises(RuntimeError, match="missing grid"):
                _grid_accurate_transformer("EPSG:4326+5773", "EPSG:4979")
        finally:
            pyproj.network.set_network_enabled(was)

    def test_vertical_grid_available_applies_geoid(self):
        """With the grid reachable the transformer must be accepted and real.

        Guards against rejecting PROJ's multi-candidate transformer, which
        reports no description/accuracy even though it applies the grid.
        """
        import socket

        from aodt_py.crs import _grid_accurate_transformer

        try:
            socket.create_connection(("cdn.proj.org", 443), timeout=5).close()
        except OSError:
            pytest.skip("cdn.proj.org unreachable")
        was = pyproj.network.is_network_enabled()
        pyproj.network.set_network_enabled(True)
        try:
            tx = _grid_accurate_transformer("EPSG:4326+5773", "EPSG:4979")
            _, _, h = tx.transform(139.7, 35.7, 0.0)
        finally:
            pyproj.network.set_network_enabled(was)
        # EGM96 undulation at central Tokyo is ~+36.8 m; identity would be 0.
        assert 35.0 < h < 38.5


class TestRequireProjected:
    _ENGINEERING = (
        'ENGCRS["Local",EDATUM["site"],CS[Cartesian,2],'
        'AXIS["x",east,LENGTHUNIT["metre",1]],'
        'AXIS["y",north,LENGTHUNIT["metre",1]]]'
    )

    @pytest.mark.parametrize(
        "crs", ["EPSG:32654", "EPSG:6691+5773", "+proj=tmerc +lat_0=35 "
                "+lon_0=139 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m"],
    )
    def test_accepts_projected(self, crs):
        from aodt_py.crs import require_projected
        require_projected(crs)

    @pytest.mark.parametrize(
        "crs,kind",
        [
            ("EPSG:4326", "geographic"),
            ("EPSG:6697", "geographic"),
            ("EPSG:4978", "geocentric"),
            (_ENGINEERING, "engineering"),
        ],
    )
    def test_rejects_every_non_projected_crs(self, crs, kind):
        from aodt_py.crs import require_projected
        with pytest.raises(ValueError, match=f"projected CRS, got {kind}"):
            require_projected(crs, name="scene_crs")

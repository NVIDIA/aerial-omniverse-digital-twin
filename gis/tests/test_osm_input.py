# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for user-provided OSM/PBF input (``osm_input`` + job wiring)."""

from __future__ import annotations

import logging
import os
import pathlib
import sys

import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.cli_aodt_job import _validate
from aodt_py.osm_input import (
    assert_covers_bounds,
    collect_osm_file_validation_errors,
    convert_pbf_to_osm,
    prepare_user_osm,
    read_osm_extent,
    validate_osm_file_path,
)
import aodt_py.jobs.osm as osm_job
import aodt_py.jobs.gml as gml_job

osmium = pytest.importorskip("osmium")

OSM_FIXTURE_DIR = SCRIPT_DIR / "osm_src"
SAMPLE_OSM = OSM_FIXTURE_DIR / "sample_tiny.osm"
SAMPLE_PBF = OSM_FIXTURE_DIR / "sample_tiny.pbf"
SAMPLE_SCENE_BOUNDS = (-74.005, 40.702, -74.001, 40.708)
SAMPLE_FILE_EXTENT = (-74.010, 40.700, -74.000, 40.710)

MONACO_PBF = OSM_FIXTURE_DIR / "monaco.osm.pbf"
MONACO_SCENE_BOUNDS = (7.424, 43.738, 7.426, 43.739)
MONACO_OUTSIDE_BOUNDS = (7.000, 43.738, 7.426, 43.739)


def _write_osm_xml(
    path: pathlib.Path,
    *,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    with_bounds: bool = True,
) -> pathlib.Path:
    mid_lon = (min_lon + max_lon) / 2.0
    mid_lat = (min_lat + max_lat) / 2.0
    bounds = ""
    if with_bounds:
        bounds = (
            f'  <bounds minlat="{min_lat}" minlon="{min_lon}" '
            f'maxlat="{max_lat}" maxlon="{max_lon}"/>\n'
        )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<osm version="0.6">\n'
        f"{bounds}"
        f'  <node id="1" lat="{mid_lat}" lon="{mid_lon}" version="1" '
        'timestamp="2020-01-01T00:00:00Z"/>\n'
        f'  <node id="2" lat="{max_lat}" lon="{max_lon}" version="1" '
        'timestamp="2020-01-01T00:00:00Z"/>\n'
        f'  <node id="3" lat="{min_lat}" lon="{min_lon}" version="1" '
        'timestamp="2020-01-01T00:00:00Z"/>\n'
        "</osm>\n",
        encoding="utf-8",
    )
    return path


def _osm_to_pbf(osm_path: pathlib.Path, pbf_path: pathlib.Path) -> pathlib.Path:
    with osmium.SimpleWriter(str(pbf_path), overwrite=True) as writer:
        for obj in osmium.FileProcessor(str(osm_path)):
            writer.add(obj)
    return pbf_path


# ---------------------------------------------------------------------------
# Fixtures (tests/osm_src)
# ---------------------------------------------------------------------------


def test_fixture_files_exist():
    assert SAMPLE_OSM.is_file(), f"missing fixture: {SAMPLE_OSM}"
    assert SAMPLE_PBF.is_file(), f"missing fixture: {SAMPLE_PBF}"
    assert MONACO_PBF.is_file(), f"missing fixture: {MONACO_PBF}"


def test_fixture_osm_and_pbf_share_extent():
    assert read_osm_extent(SAMPLE_OSM) == pytest.approx(SAMPLE_FILE_EXTENT)
    assert read_osm_extent(SAMPLE_PBF) == pytest.approx(SAMPLE_FILE_EXTENT)


def test_prepare_user_osm_from_fixture_xml(tmp_path):
    dest = prepare_user_osm(SAMPLE_OSM, SAMPLE_SCENE_BOUNDS, tmp_path / "out")
    assert dest == tmp_path / "out" / "map.osm"
    assert dest.is_file()
    text = dest.read_text(encoding="utf-8")
    assert "<osm" in text
    assert 'k="building"' in text or "k='building'" in text


def test_prepare_user_osm_from_fixture_pbf(tmp_path):
    dest = prepare_user_osm(SAMPLE_PBF, SAMPLE_SCENE_BOUNDS, tmp_path / "out")
    assert dest == tmp_path / "out" / "map.osm"
    text = dest.read_text(encoding="utf-8")
    assert "<osm" in text
    assert "<node" in text


def test_validate_accepts_fixture_osm_file():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": list(SAMPLE_SCENE_BOUNDS),
        "osm_file": str(SAMPLE_OSM),
    }
    assert _validate(cfg) == []


def test_validate_accepts_fixture_pbf_file():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": list(SAMPLE_SCENE_BOUNDS),
        "osm_file": str(SAMPLE_PBF),
    }
    assert _validate(cfg) == []


def test_monaco_pbf_extent_covers_interior_scene():
    extent = read_osm_extent(MONACO_PBF)
    assert_covers_bounds(extent, MONACO_SCENE_BOUNDS, path=MONACO_PBF)
    with pytest.raises(ValueError, match="does not fully cover"):
        assert_covers_bounds(extent, MONACO_OUTSIDE_BOUNDS, path=MONACO_PBF)


def test_prepare_user_osm_monaco_interior_bbox(tmp_path):
    dest = prepare_user_osm(MONACO_PBF, MONACO_SCENE_BOUNDS, tmp_path / "out")
    assert dest == tmp_path / "out" / "map.osm"
    text = dest.read_text(encoding="utf-8")
    assert "<osm" in text
    assert "<node" in text
    # Clipped extract should be much smaller than full Monaco XML (~10 MB).
    assert 10_000 < dest.stat().st_size < 2_000_000


def test_prepare_user_osm_monaco_rejects_outside_bbox(tmp_path):
    with pytest.raises(ValueError, match="does not fully cover"):
        prepare_user_osm(MONACO_PBF, MONACO_OUTSIDE_BOUNDS, tmp_path / "out")


def test_validate_accepts_monaco_pbf_with_interior_coords():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": list(MONACO_SCENE_BOUNDS),
        "osm_file": str(MONACO_PBF),
    }
    assert _validate(cfg) == []


def test_validate_rejects_monaco_pbf_when_coords_outside():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": list(MONACO_OUTSIDE_BOUNDS),
        "osm_file": str(MONACO_PBF),
    }
    errors = _validate(cfg)
    assert any("does not fully cover" in e for e in errors)


# ---------------------------------------------------------------------------
# osm_input unit tests
# ---------------------------------------------------------------------------


def test_validate_osm_file_path_rejects_missing(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        validate_osm_file_path(tmp_path / "missing.osm")


def test_validate_osm_file_path_rejects_empty(tmp_path):
    empty = tmp_path / "empty.osm"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        validate_osm_file_path(empty)


def test_validate_osm_file_path_rejects_bad_extension(tmp_path):
    bad = tmp_path / "data.geojson"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="must be .osm"):
        validate_osm_file_path(bad)


def test_read_extent_from_osm_bounds(tmp_path):
    path = _write_osm_xml(
        tmp_path / "map.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
    )
    assert read_osm_extent(path) == (-74.0, 40.0, -73.9, 40.1)


def test_read_extent_from_osm_nodes_without_bounds(tmp_path):
    path = _write_osm_xml(
        tmp_path / "map.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
        with_bounds=False,
    )
    extent = read_osm_extent(path)
    assert extent == pytest.approx((-74.0, 40.0, -73.9, 40.1))


def test_assert_covers_bounds_accepts_equal_and_superset():
    file_extent = (-74.0, 40.0, -73.9, 40.1)
    assert_covers_bounds(file_extent, (-74.0, 40.0, -73.9, 40.1))
    assert_covers_bounds(file_extent, (-73.98, 40.02, -73.92, 40.08))


def test_assert_covers_bounds_rejects_partial_coverage():
    file_extent = (-74.0, 40.0, -73.9, 40.1)
    with pytest.raises(ValueError, match="does not fully cover"):
        assert_covers_bounds(file_extent, (-74.1, 40.0, -73.9, 40.1))


def test_prepare_user_osm_clips_xml_to_bbox(tmp_path):
    src = _write_osm_xml(
        tmp_path / "user.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
    )
    out_dir = tmp_path / "out"
    scene = (-73.98, 40.02, -73.92, 40.08)
    dest = prepare_user_osm(src, scene, out_dir)
    assert dest == out_dir / "map.osm"
    assert dest.is_file()
    assert dest.stat().st_size > 0
    assert dest.read_text(encoding="utf-8") != src.read_text(encoding="utf-8")
    assert "40.05" in dest.read_text(encoding="utf-8")


def test_prepare_user_osm_clips_pbf_to_bbox(tmp_path):
    osm_src = _write_osm_xml(
        tmp_path / "user.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
        with_bounds=False,
    )
    pbf = _osm_to_pbf(osm_src, tmp_path / "user.pbf")
    out_dir = tmp_path / "out"
    dest = prepare_user_osm(pbf, (-73.98, 40.02, -73.92, 40.08), out_dir)
    assert dest == out_dir / "map.osm"
    text = dest.read_text(encoding="utf-8")
    assert "<osm" in text
    assert "40.05" in text


def test_prepare_user_osm_fails_on_incomplete_coverage(tmp_path):
    src = _write_osm_xml(
        tmp_path / "small.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
    )
    with pytest.raises(ValueError, match="does not fully cover"):
        prepare_user_osm(src, (-75.0, 40.0, -73.9, 40.1), tmp_path / "out")


def test_convert_pbf_to_osm_roundtrip(tmp_path):
    osm_src = _write_osm_xml(
        tmp_path / "in.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
        with_bounds=False,
    )
    pbf = _osm_to_pbf(osm_src, tmp_path / "in.pbf")
    out = convert_pbf_to_osm(pbf, tmp_path / "converted.osm")
    assert out.is_file()
    assert "<node" in out.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Job validation
# ---------------------------------------------------------------------------


def test_validate_waives_area_limit_when_osm_file_covers(tmp_path):
    """Large bbox is allowed when a covering osm_file is provided."""
    src = _write_osm_xml(
        tmp_path / "large.osm",
        min_lon=-74.5, min_lat=40.0, max_lon=-73.5, max_lat=41.0,
    )
    cfg = {
        "job": "osm",
        "output": str(tmp_path / "x.usd"),
        "coords": [-74.5, 40.0, -73.5, 41.0],
        "osm_file": str(src),
    }
    assert _validate(cfg) == []


def test_validate_still_rejects_large_bbox_without_osm_file():
    large_cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.5, 40.0, -73.5, 41.0],
    }
    errors = _validate(large_cfg)
    assert any("area is too large" in e for e in errors)


def test_validate_rejects_osm_file_that_does_not_cover(tmp_path):
    src = _write_osm_xml(
        tmp_path / "small.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
    )
    cfg = {
        "job": "osm",
        "output": str(tmp_path / "x.usd"),
        "coords": [-74.2, 40.0, -73.9, 40.1],
        "osm_file": str(src),
    }
    errors = _validate(cfg)
    assert any("does not fully cover" in e for e in errors)


def test_validate_rejects_missing_osm_file(tmp_path):
    cfg = {
        "job": "osm",
        "output": str(tmp_path / "x.usd"),
        "coords": [-74.0, 40.0, -73.99, 40.01],
        "osm_file": str(tmp_path / "nope.osm"),
    }
    errors = _validate(cfg)
    assert any("not found" in e for e in errors)


def test_validate_gml_accepts_osm_file_path(tmp_path):
    src = _write_osm_xml(
        tmp_path / "map.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
    )
    cfg = {
        "job": "gml",
        "output": str(tmp_path / "x.usd"),
        "input_files": ["a.gml"],
        "osm_file": str(src),
    }
    assert _validate(cfg) == []


def test_collect_errors_path_only_for_gml_style():
    errors = collect_osm_file_validation_errors("/nonexistent/map.pbf")
    assert any("not found" in e for e in errors)


# ---------------------------------------------------------------------------
# Job run wiring
# ---------------------------------------------------------------------------


class _DummySources:
    def add(self, *args, **kwargs):
        pass


def _gml_extent(monkeypatch, bounds):
    """Give the GML job the extent its CityGML input would have.

    The inputs below are placeholders the job never reads, so the extent
    the job derives its UTM output CRS from is supplied here.
    """
    monkeypatch.setattr(gml_job, "find_citygml_bounds_geographic", lambda files, crs: bounds)


def test_run_osm_uses_prepare_user_osm_and_skips_overpass(monkeypatch, tmp_path):
    src = _write_osm_xml(
        tmp_path / "user.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
    )
    out_usd = tmp_path / "out" / "x.usd"
    staged = tmp_path / "out" / "map.osm"

    overpass_calls = []

    class _Boom:
        def download(self, *a, **k):
            overpass_calls.append((a, k))
            raise AssertionError("Overpass must not be called when osm_file is set")

    monkeypatch.setattr(osm_job, "OverpassDownloader", lambda *a, **k: _Boom())

    prepared = []

    def _fake_prepare(osm_file, bounds, output_dir):
        prepared.append((str(osm_file), bounds, pathlib.Path(output_dir)))
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
        staged.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        return staged

    monkeypatch.setattr(osm_job, "prepare_user_osm", _fake_prepare)

    seen = {}

    class DummyScene:
        def __init__(self):
            self.sources = _DummySources()
            self.osm_file = None
            self.buildings = {"b1": {}}
            self.terrain = None
            self.vegetation = None
            self.frame = None

        def set_download_extent(self, *args, **kwargs):
            pass

        def import_buildings(self, *args, **kwargs):
            seen["import_buildings"] = True

        def import_terrain(self, *args, **kwargs):
            pass

        def validate(self):
            pass

        def normalize(self, *args, **kwargs):
            pass

        def harmonize(self, **kwargs):
            pass

        def build_interiors(self):
            pass

        def generate_mobility(self, **kwargs):
            pass

        def export(self, *args, **kwargs):
            seen["export"] = args

        def compute_global_hashes(self, *args, **kwargs):
            pass

        def place_vegetation_on_terrain(self, *args, **kwargs):
            pass

    monkeypatch.setattr(osm_job, "SceneBuilder", DummyScene)
    monkeypatch.setattr(osm_job, "run_pipeline", lambda scene, config, output: None)

    cfg = {
        "job": "osm",
        "output": str(out_usd),
        "coords": [-73.98, 40.02, -73.92, 40.08],
        "osm_file": str(src),
    }
    osm_job.run(cfg)

    assert prepared
    assert prepared[0][0] == str(src)
    assert prepared[0][1] == (-73.98, 40.02, -73.92, 40.08)
    assert overpass_calls == []


def _geojson_scene(download_extent):
    """Minimal SceneBuilder double for the GML job with geojson vegetation."""

    class DummyScene:
        def __init__(self):
            self.sources = _DummySources()
            self.osm_file = None
            self.terrain = type("T", (), {"is_empty": True})()
            self.download_extent = download_extent
            self.crs_calls = []

        def import_buildings(self, *args, **kwargs):
            pass

        def set_crs(self, *args, **kwargs):
            self.crs_calls.append(args)

        def import_terrain(self, *args, **kwargs):
            pass

    return DummyScene


def _geojson_gml_cfg(tmp_path, **extra):
    cfg = {
        "job": "gml",
        "output": str(tmp_path / "x.usd"),
        "input_files": ["a.gml"],
        "epsg_in": 6697,
        "vegetation_source": "geojson",
    }
    cfg.update(extra)
    return cfg


def _setup_geojson_gml(monkeypatch, extent=(-74.0, 40.0, -73.9, 40.1)):
    scenes = []
    scene_cls = _geojson_scene(extent)

    def make_scene():
        scene = scene_cls()
        scenes.append(scene)
        return scene

    monkeypatch.setattr(gml_job, "SceneBuilder", make_scene)
    monkeypatch.setattr(gml_job, "run_pipeline", lambda *a, **k: None)
    _gml_extent(monkeypatch, extent)
    return scenes


class _NoOverpass:
    def download(self, *a, **k):
        raise AssertionError("Overpass must not be called")


def test_run_gml_geojson_stages_osm_file_as_map_osm(monkeypatch, tmp_path, caplog):
    """With geojson vegetation a user OSM file still becomes the map's map.osm."""
    src = _write_osm_xml(
        tmp_path / "user.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
    )
    prepared = []

    def _fake_prepare(osm_file, bounds, output_dir):
        prepared.append((str(osm_file), bounds))
        staged = pathlib.Path(output_dir) / "map.osm"
        staged.write_text("ok", encoding="utf-8")
        return staged

    monkeypatch.setattr(gml_job, "prepare_user_osm", _fake_prepare)
    monkeypatch.setattr(gml_job, "OverpassDownloader", lambda *a, **k: _NoOverpass())
    scenes = _setup_geojson_gml(monkeypatch)

    with caplog.at_level(logging.WARNING):
        gml_job.run(_geojson_gml_cfg(tmp_path, osm_file=str(src)))

    assert prepared == [(str(src), (-74.0, 40.0, -73.9, 40.1))]
    assert not any("Ignoring osm_file" in r.message for r in caplog.records)
    # Vegetation does not read OSM here, so the scene keeps no osm_file.
    assert scenes[0].osm_file is None
    # No epsg_out: derived from the input extent (no JGD2011 zone at New
    # York, so the WGS 84 zone).
    assert scenes[0].crs_calls == [("EPSG:6697", "EPSG:32618")]


def test_run_gml_geojson_downloads_map_osm_once(monkeypatch, tmp_path):
    downloads = []

    class _Recorder:
        def download(self, bounds, path):
            downloads.append((tuple(bounds), pathlib.Path(path)))
            pathlib.Path(path).write_text("ok", encoding="utf-8")
            return pathlib.Path(path)

    monkeypatch.setattr(gml_job, "OverpassDownloader", lambda *a, **k: _Recorder())
    _setup_geojson_gml(monkeypatch)

    gml_job.run(_geojson_gml_cfg(tmp_path))

    assert downloads == [((-74.0, 40.0, -73.9, 40.1), tmp_path / "map.osm")]


def test_run_gml_geojson_continues_when_map_osm_download_fails(monkeypatch, tmp_path, caplog):
    class _Down:
        def download(self, *a, **k):
            raise RuntimeError("All Overpass servers failed")

    monkeypatch.setattr(gml_job, "OverpassDownloader", lambda *a, **k: _Down())
    _setup_geojson_gml(monkeypatch)

    with caplog.at_level(logging.WARNING):
        gml_job.run(_geojson_gml_cfg(tmp_path))

    assert any("map.osm not written" in r.message for r in caplog.records)
    assert not (tmp_path / "map.osm").exists()


def test_run_gml_publish_map_osm_false_skips_download(monkeypatch, tmp_path, caplog):
    src = _write_osm_xml(
        tmp_path / "user.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
    )
    monkeypatch.setattr(gml_job, "OverpassDownloader", lambda *a, **k: _NoOverpass())
    monkeypatch.setattr(
        gml_job, "prepare_user_osm",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not stage")),
    )
    _setup_geojson_gml(monkeypatch)

    with caplog.at_level(logging.WARNING):
        gml_job.run(_geojson_gml_cfg(tmp_path, publish_map_osm=False, osm_file=str(src)))

    assert any("Ignoring osm_file" in r.message for r in caplog.records)


def test_run_gml_procedural_still_fails_without_map_osm(monkeypatch, tmp_path):
    class _Down:
        def download(self, *a, **k):
            raise RuntimeError("All Overpass servers failed")

    monkeypatch.setattr(gml_job, "OverpassDownloader", lambda *a, **k: _Down())
    _setup_geojson_gml(monkeypatch)

    with pytest.raises(RuntimeError, match="All Overpass servers failed"):
        gml_job.run(_geojson_gml_cfg(tmp_path, vegetation_source="procedural"))

def test_run_gml_procedural_uses_prepare_user_osm(monkeypatch, tmp_path):
    src = _write_osm_xml(
        tmp_path / "user.osm",
        min_lon=-74.0, min_lat=40.0, max_lon=-73.9, max_lat=40.1,
    )
    staged = tmp_path / "map.osm"
    prepared = []

    def _fake_prepare(osm_file, bounds, output_dir):
        prepared.append((str(osm_file), bounds))
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
        staged.write_text("ok", encoding="utf-8")
        return staged

    monkeypatch.setattr(gml_job, "prepare_user_osm", _fake_prepare)

    class _Boom:
        def download(self, *a, **k):
            raise AssertionError("Overpass must not be called")

    monkeypatch.setattr(gml_job, "OverpassDownloader", lambda *a, **k: _Boom())

    class DummyScene:
        def __init__(self):
            self.sources = _DummySources()
            self.osm_file = None
            self.terrain = type("T", (), {"is_empty": True})()
            self.download_extent = (-73.98, 40.02, -73.92, 40.08)

        def import_buildings(self, *args, **kwargs):
            pass

        def set_crs(self, *args, **kwargs):
            pass

        def import_terrain(self, *args, **kwargs):
            pass

    monkeypatch.setattr(gml_job, "SceneBuilder", DummyScene)
    monkeypatch.setattr(gml_job, "run_pipeline", lambda *a, **k: None)
    _gml_extent(monkeypatch, (-73.98, 40.02, -73.92, 40.08))

    cfg = {
        "job": "gml",
        "output": str(tmp_path / "x.usd"),
        "input_files": ["a.gml"],
        "epsg_in": 6697,
        "vegetation_source": "procedural",
        "osm_file": str(src),
    }
    gml_job.run(cfg)
    assert prepared
    assert prepared[0][0] == str(src)
    assert prepared[0][1] == (-73.98, 40.02, -73.92, 40.08)

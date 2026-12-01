# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import pathlib

import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.cli_aodt_job import _validate
from aodt_py.jobs.registry import run_job
import aodt_py.cli_aodt_job as cli_job
import aodt_py.jobs.osm as osm_job
import aodt_py.jobs.gml as gml_job


class _DummySources:
    """Stub for ``SceneBuilder.sources`` used by DummyScene fixtures.

    ``jobs/osm.py`` and ``jobs/gml.py`` both call ``scene.sources.add(...)``
    inside a ``try / except OSError`` block, so any DummyScene that doesn't
    provide a ``sources`` attribute raises an unhandled ``AttributeError``.
    """

    def add(self, *args, **kwargs):
        pass

    def add_glob(self, *args, **kwargs):
        pass


class _PipelineDummy:
    """No-ops for SceneBuilder methods that ``run_pipeline`` always calls."""

    def set_units(self, *args, **kwargs):
        pass

    def build_ground_patches(self):
        pass

    def clean_building_shells(self, *args, **kwargs):
        return {}


def _patch_osm_overpass(monkeypatch, osm_mod):
    monkeypatch.setattr(
        osm_mod,
        "OverpassDownloader",
        lambda *a, **k: type("_OD", (), {"download": lambda self, b, p: p})(),
    )


def test_validate_accepts_extended_osm_fields():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "include_elevation": True,
        "disable_interiors": False,
        "terraform": True,
        "pad_radius": 8.0,
        "pre_tessellation_length": 4.0,
        "pre_smooth_terrain": True,
        "pre_smooth_iters": 2,
        "pre_smooth_lambda": 0.5,
        "terraform_smooth": True,
        "terraform_smooth_iters": 8,
        "terraform_smooth_lambda": 0.6,
        "terraform_smooth_radius": 10.0,
        "building_base_method": "max",
        "base_merge_distance": 175.0,
        "base_influence_radius": 140.0,
        "base_influence_sigma": 80.0,
        "base_smooth_iters": 1,
        "adaptive_bands": True,
        "near_radius": 1.5,
        "near_tessellation_threshold": 5.0,
        "far_tessellation_threshold": 100.0,
        "reverse_cut": False,
        "remove_narrow_tri": True,
        "terrain_clip_margin": 100.0,
    }
    assert _validate(cfg) == []


def test_validate_rejects_unknown_field():
    cfg = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "unknown_flag": True,
    }
    errors = _validate(cfg)
    assert any("Unknown field 'unknown_flag'" in e for e in errors)


def test_validate_rejects_bad_base_method_and_negative_values():
    cfg = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "building_base_method": "median",
        "pad_radius": -1.0,
    }
    errors = _validate(cfg)
    assert any("building_base_method" in e for e in errors)
    assert any("'pad_radius' must be >= 0" in e for e in errors)


def test_validate_pad_radius_wrong_type_returns_errors_not_typeerror():
    cfg = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "pad_radius": "invalid",
    }
    errors = _validate(cfg)
    assert any("pad_radius" in e for e in errors)
    assert any("must be int or float" in e for e in errors)


def test_validate_rejects_nonfinite_pad_radius():
    cfg = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "pad_radius": float("nan"),
    }
    errors = _validate(cfg)
    assert any("finite" in e for e in errors)


def test_validate_rejects_out_of_range_and_reversed_coords():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [200, 95, 190, 96],
    }
    errors = _validate(cfg)
    assert any("minLon" in e for e in errors)
    assert any("latitude" in e for e in errors)
    assert any("longitude" in e for e in errors)


def test_validate_rejects_negative_vegetation_density():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.99, 40.01],
        "vegetation_density": -1,
    }
    errors = _validate(cfg)
    assert any("'vegetation_density' must be >= 0" in e for e in errors)


def test_run_osm_wires_parity_flags(monkeypatch):
    calls = []
    _patch_osm_overpass(monkeypatch, osm_job)

    class DummyScene(_PipelineDummy):
        def __init__(self):
            self.sources = _DummySources()
            self.osm_file = None

        def import_buildings(self, *args, **kwargs):
            calls.append(("import_buildings", args, kwargs))

        def import_terrain(self, *args, **kwargs):
            calls.append(("import_terrain", args, kwargs))

        def validate(self):
            calls.append(("validate", (), {}))

        def normalize(self, *args, **kwargs):
            calls.append(("normalize", args, kwargs))

        def harmonize(self, **kwargs):
            calls.append(("harmonize", (), kwargs))

        def build_interiors(self):
            calls.append(("build_interiors", (), {}))

        def generate_mobility(self, **kwargs):
            calls.append(("generate_mobility", (), kwargs))

        def export(self, *args, **kwargs):
            calls.append(("export", args, kwargs))

        vegetation = None
        frame = None

        sources = _DummySources()

        def set_download_extent(self, *args, **kwargs): pass

        def compute_global_hashes(self, *args, **kwargs): pass

        def place_vegetation_on_terrain(self, *args, **kwargs): pass

    monkeypatch.setattr(osm_job, "SceneBuilder", DummyScene)

    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "include_elevation": False,
        "disable_interiors": True,
        # Opt back in to mobility generation so the parity assertions
        # below exercise the generate_mobility kwargs plumbing.
        "disable_mobility": False,
        "terrain_clip_margin": 150.0,
        "reverse_cut": True,
        "remove_narrow_tri": True,
        "export_formats": ["usd", "cesium3dtiles"],
        "cesium3dtiles_output": "/tmp/x_tiles",
    }
    run_job(cfg)

    assert not any(c[0] == "build_interiors" for c in calls)

    normalize_calls = [c for c in calls if c[0] == "normalize"]
    assert len(normalize_calls) == 1
    assert normalize_calls[0][2]["terrain_clip_margin"] == 150.0

    mobility_calls = [c for c in calls if c[0] == "generate_mobility"]
    assert len(mobility_calls) == 1
    assert mobility_calls[0][2]["reverse_cut"] is True
    assert mobility_calls[0][2]["remove_narrow_tri"] is True

    import_buildings_calls = [c for c in calls if c[0] == "import_buildings"]
    assert len(import_buildings_calls) == 1
    assert "include_elevation" not in import_buildings_calls[0][2]

    export_calls = [c for c in calls if c[0] == "export"]
    assert len(export_calls) == 2
    assert export_calls[0][2]["fmt"] == "usd"
    assert export_calls[1][2]["fmt"] == "cesium3dtiles"
    assert export_calls[1][2]["source_usd"] == "/tmp/x.usd"


def test_mobility_skipped_by_default(monkeypatch):
    """Mobility generation must be off by default in the job system.

    Regression guard for the default-flip introduced when mobility was
    made opt-in (sim_ctrl_interface still opts back in via
    ``BaseTask.disable_mobility = False``).
    """
    import aodt_py.jobs.osm as osm_mod

    calls = []

    class DummyScene(_PipelineDummy):
        def import_buildings(self, *args, **kwargs):
            calls.append(("import_buildings", args, kwargs))

        def import_terrain(self, *args, **kwargs):
            calls.append(("import_terrain", args, kwargs))

        def validate(self):
            calls.append(("validate", (), {}))

        def normalize(self, *args, **kwargs):
            calls.append(("normalize", args, kwargs))

        def harmonize(self, **kwargs):
            calls.append(("harmonize", (), kwargs))

        def build_interiors(self):
            calls.append(("build_interiors", (), {}))

        def generate_mobility(self, **kwargs):
            calls.append(("generate_mobility", (), kwargs))

        def export(self, *args, **kwargs):
            calls.append(("export", args, kwargs))

        vegetation = None
        frame = None
        bounds = None
        buildings = None

        sources = _DummySources()

        def set_download_extent(self, *args, **kwargs): pass

        def compute_global_hashes(self, *args, **kwargs): pass

        def place_vegetation_on_terrain(self, *args, **kwargs): pass

    monkeypatch.setattr(osm_mod, "SceneBuilder", lambda: DummyScene())
    _patch_osm_overpass(monkeypatch, osm_mod)

    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "include_elevation": False,
        # NB: no "disable_mobility" key — exercising the default.
    }
    osm_mod.run(cfg)

    assert not any(c[0] == "generate_mobility" for c in calls), (
        "generate_mobility was called despite disable_mobility defaulting "
        "to True in PIPELINE_PARAMS"
    )


def test_mobility_runs_when_explicitly_enabled(monkeypatch):
    """Opt-in path: ``disable_mobility=False`` must still produce a mobility mesh."""
    import aodt_py.jobs.osm as osm_mod

    calls = []

    class DummyScene(_PipelineDummy):
        def import_buildings(self, *args, **kwargs): pass
        def import_terrain(self, *args, **kwargs): pass
        def validate(self): pass
        def normalize(self, *args, **kwargs): pass
        def harmonize(self, **kwargs): pass
        def build_interiors(self): pass

        def generate_mobility(self, **kwargs):
            calls.append(("generate_mobility", (), kwargs))

        def export(self, *args, **kwargs): pass

        vegetation = None
        frame = None
        bounds = None
        buildings = None

        sources = _DummySources()

        def set_download_extent(self, *args, **kwargs): pass
        def compute_global_hashes(self, *args, **kwargs): pass
        def place_vegetation_on_terrain(self, *args, **kwargs): pass

    monkeypatch.setattr(osm_mod, "SceneBuilder", lambda: DummyScene())
    _patch_osm_overpass(monkeypatch, osm_mod)

    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "include_elevation": False,
        "disable_mobility": False,
    }
    osm_mod.run(cfg)

    assert any(c[0] == "generate_mobility" for c in calls), (
        "generate_mobility was not called even though disable_mobility=False"
    )


def test_cesium3dtiles_defaults_to_glb_with_draco(monkeypatch):
    """The default is GLB with Draco; explicit overrides remain honored."""
    import aodt_py.jobs.osm as osm_mod

    seen_b3dm: list[bool] = []
    seen_draco: list[bool] = []

    class DummyScene(_PipelineDummy):
        def import_buildings(self, *args, **kwargs): pass
        def import_terrain(self, *args, **kwargs): pass
        def validate(self): pass
        def normalize(self, *args, **kwargs): pass
        def harmonize(self, **kwargs): pass
        def build_interiors(self): pass
        def generate_mobility(self, **kwargs): pass

        def export(self, *args, **kwargs):
            if kwargs.get("fmt") == "cesium3dtiles":
                seen_b3dm.append(kwargs.get("b3dm"))
                seen_draco.append(kwargs.get("draco"))

        vegetation = None
        frame = None
        bounds = None
        buildings = None
        sources = _DummySources()

        def set_download_extent(self, *args, **kwargs): pass
        def compute_global_hashes(self, *args, **kwargs): pass
        def place_vegetation_on_terrain(self, *args, **kwargs): pass

    monkeypatch.setattr(osm_mod, "SceneBuilder", lambda: DummyScene())
    _patch_osm_overpass(monkeypatch, osm_mod)

    base_cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "include_elevation": False,
        "export_formats": ["cesium3dtiles"],
        "cesium3dtiles_output": "/tmp/x_tiles",
    }

    seen_b3dm.clear()
    seen_draco.clear()
    osm_mod.run(dict(base_cfg))
    assert seen_b3dm == [False], (
        f"Cesium 3D Tiles should default to GLB; got b3dm={seen_b3dm}"
    )
    assert seen_draco == [True], (
        f"Draco should default to enabled for GLB tiles; got {seen_draco}"
    )

    seen_draco.clear()
    osm_mod.run(dict(base_cfg, cesium3dtiles_draco=False))
    assert seen_draco == [False], (
        f"Explicit cesium3dtiles_draco=false must override the default; "
        f"got {seen_draco}"
    )

    seen_draco.clear()
    osm_mod.run(dict(base_cfg, cesium3dtiles_b3dm=True))
    assert seen_draco == [False], (
        f"Draco must be disabled when cesium3dtiles_b3dm=True; got {seen_draco}"
    )


def test_cesium3dtiles_gzip_on_by_default(monkeypatch):
    """Gzip pre-compression must be on by default in the job system.

    Explicit ``cesium3dtiles_gzip=false`` must still be honored.
    """
    import aodt_py.jobs.osm as osm_mod

    seen_gzip: list[bool] = []

    class DummyScene(_PipelineDummy):
        def import_buildings(self, *args, **kwargs): pass
        def import_terrain(self, *args, **kwargs): pass
        def validate(self): pass
        def normalize(self, *args, **kwargs): pass
        def harmonize(self, **kwargs): pass
        def build_interiors(self): pass
        def generate_mobility(self, **kwargs): pass

        def export(self, *args, **kwargs):
            if kwargs.get("fmt") == "cesium3dtiles":
                seen_gzip.append(kwargs.get("gzip"))

        vegetation = None
        frame = None
        bounds = None
        buildings = None
        sources = _DummySources()

        def set_download_extent(self, *args, **kwargs): pass
        def compute_global_hashes(self, *args, **kwargs): pass
        def place_vegetation_on_terrain(self, *args, **kwargs): pass

    monkeypatch.setattr(osm_mod, "SceneBuilder", lambda: DummyScene())
    _patch_osm_overpass(monkeypatch, osm_mod)

    base_cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "include_elevation": False,
        "export_formats": ["cesium3dtiles"],
        "cesium3dtiles_output": "/tmp/x_tiles",
    }

    seen_gzip.clear()
    osm_mod.run(dict(base_cfg))
    assert seen_gzip == [True], (
        f"Gzip should default to True for cesium3dtiles export; got {seen_gzip}"
    )

    seen_gzip.clear()
    osm_mod.run(dict(base_cfg, cesium3dtiles_gzip=False))
    assert seen_gzip == [False], (
        f"Explicit cesium3dtiles_gzip=false must override the default; "
        f"got {seen_gzip}"
    )


def test_basetask_disables_mobility_by_default():
    """sim_ctrl_interface BaseTask must default to mobility-off so that all
    jobs (CLI and Temporal/worker-driven) skip /World/mobility_domain
    generation unless the caller explicitly opts in."""
    from aodt_py.sim_ctrl_interface.models import BaseTask
    fields = {f.name: f for f in BaseTask.__dataclass_fields__.values()}
    assert "disable_mobility" in fields, (
        "BaseTask must expose disable_mobility so callers can opt in"
    )
    assert fields["disable_mobility"].default is True, (
        "sim_ctrl_interface workflows must default to mobility-off "
        "(disable_mobility=True), matching the job system default"
    )


def test_run_osm_cesium_only_still_exports_intermediate_usd(monkeypatch):
    import aodt_py.jobs.osm as osm_mod

    calls = []
    _patch_osm_overpass(monkeypatch, osm_mod)

    class DummyTerrain:
        is_empty = False

    class DummyScene(_PipelineDummy):
        def __init__(self):
            self.sources = _DummySources()
            self.terrain = DummyTerrain()
            self.osm_file = None

        def import_buildings(self, *args, **kwargs):
            calls.append(("import_buildings", args, kwargs))

        def import_terrain(self, *args, **kwargs):
            calls.append(("import_terrain", args, kwargs))

        def validate(self):
            calls.append(("validate", (), {}))

        def normalize(self, *args, **kwargs):
            calls.append(("normalize", args, kwargs))

        def harmonize(self, **kwargs):
            calls.append(("harmonize", (), kwargs))

        def build_interiors(self):
            calls.append(("build_interiors", (), {}))

        def generate_mobility(self, **kwargs):
            calls.append(("generate_mobility", (), kwargs))

        def export(self, *args, **kwargs):
            calls.append(("export", args, kwargs))

        vegetation = None
        frame = None

        sources = _DummySources()

        def set_download_extent(self, *args, **kwargs): pass

        def compute_global_hashes(self, *args, **kwargs): pass

        def place_vegetation_on_terrain(self, *args, **kwargs): pass

    monkeypatch.setattr(osm_mod, "SceneBuilder", DummyScene)

    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "include_elevation": False,
        "export_formats": ["cesium3dtiles"],
        "cesium3dtiles_output": "/tmp/x_tiles",
    }
    osm_mod.run(cfg)

    export_calls = [c for c in calls if c[0] == "export"]
    assert len(export_calls) == 2
    assert export_calls[0][2]["fmt"] == "usd"
    assert export_calls[1][2]["fmt"] == "cesium3dtiles"
    assert export_calls[1][2]["source_usd"] == export_calls[0][1][0]


def test_run_osm_default_ground_source_is_terrarium(monkeypatch):
    """When --include_elevation is true and --ground_source is omitted,
    the OSM job must import terrain via Terrarium (not SRTM)."""
    import aodt_py.jobs.osm as osm_mod

    calls = []

    class DummyGeoref:
        scene_crs = "EPSG:32613"
        anchor_lat = 39.755
        anchor_lon = -105.22
        anchor_x = 0.0
        anchor_y = 0.0
        vertical_datum = None

    class DummySources:
        def add(self, *args, **kwargs):
            calls.append(("sources.add", args, kwargs))

        def add_glob(self, *args, **kwargs):
            calls.append(("sources.add_glob", args, kwargs))

    class DummyScene(_PipelineDummy):
        def __init__(self):
            self.frame = DummyGeoref()
            self.sources = DummySources()
            self._download_extent = (-105.230, 39.748, -105.210, 39.762)

        @property
        def download_extent(self):
            return self._download_extent

        def set_download_extent(self, *args, **kwargs):
            self._download_extent = tuple(args)

        def import_buildings(self, *args, **kwargs):
            calls.append(("import_buildings", args, kwargs))

        def import_terrain(self, *args, **kwargs):
            calls.append(("import_terrain", args, kwargs))

        def set_vertical_datum(self, datum):
            calls.append(("set_vertical_datum", (datum,), {}))

        def validate(self):
            calls.append(("validate", (), {}))

        def normalize(self, *args, **kwargs):
            calls.append(("normalize", args, kwargs))

        def harmonize(self, **kwargs):
            calls.append(("harmonize", (), kwargs))

        def build_interiors(self):
            calls.append(("build_interiors", (), {}))

        def generate_mobility(self, **kwargs):
            calls.append(("generate_mobility", (), kwargs))

        def export(self, *args, **kwargs):
            calls.append(("export", args, kwargs))

        def compute_global_hashes(self, *args, **kwargs): pass

        def place_vegetation_on_terrain(self, *args, **kwargs): pass

        vegetation = None
        bounds = None
        osm_file = None

    _patch_osm_overpass(monkeypatch, osm_mod)
    monkeypatch.setattr(osm_mod, "SceneBuilder", lambda: DummyScene())

    # DummyScene.import_terrain is a no-op recorder, so no real Terrarium
    # HTTP fetch happens — the test asserts the routing decision only.
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-105.230, 39.748, -105.210, 39.762],
        "include_elevation": True,
        # NB: no "ground_source" — exercising the default.
    }
    osm_mod.run(cfg)

    imp_t = [c for c in calls if c[0] == "import_terrain"]
    assert len(imp_t) == 1, (
        f"Expected one import_terrain call (Terrarium importer), "
        f"got {imp_t!r}. The default OSM ground source must route through "
        "the Terrarium importer."
    )
    assert imp_t[0][1][0] == "terrarium", (
        f"Default OSM elevation must use the terrarium importer, got "
        f"{imp_t[0][1][0]!r}."
    )

    set_vd = [c for c in calls if c[0] == "set_vertical_datum"]
    assert len(set_vd) == 1
    assert set_vd[0][1] == ("egm96",)


def test_run_osm_ground_source_srtm(monkeypatch):
    import aodt_py.jobs.osm as osm_mod

    calls = []

    class DummyGeoref:
        scene_crs = "EPSG:32628"
        anchor_lat = 64.142
        anchor_lon = -21.924
        anchor_x = 0.0
        anchor_y = 0.0
        vertical_datum = None

    class DummyScene(_PipelineDummy):
        def __init__(self):
            self.frame = DummyGeoref()
            self.sources = type("S", (), {"add": lambda *a, **k: None})()
            self._download_extent = (-21.94, 64.135, -21.91, 64.15)

        @property
        def download_extent(self):
            return self._download_extent

        def set_download_extent(self, *args, **kwargs):
            self._download_extent = tuple(args)

        def import_buildings(self, *args, **kwargs):
            calls.append(("import_buildings", args, kwargs))

        def import_terrain(self, *args, **kwargs):
            calls.append(("import_terrain", args, kwargs))

        def set_vertical_datum(self, datum):
            calls.append(("set_vertical_datum", (datum,), {}))

        def validate(self):
            calls.append(("validate", (), {}))

        def normalize(self, *args, **kwargs):
            calls.append(("normalize", args, kwargs))

        def harmonize(self, **kwargs):
            calls.append(("harmonize", (), kwargs))

        def build_interiors(self):
            calls.append(("build_interiors", (), {}))

        def generate_mobility(self, **kwargs):
            calls.append(("generate_mobility", (), kwargs))

        def export(self, *args, **kwargs):
            calls.append(("export", args, kwargs))

        def compute_global_hashes(self, *args, **kwargs): pass

        def place_vegetation_on_terrain(self, *args, **kwargs): pass

        vegetation = None
        osm_file = None

    monkeypatch.setattr(osm_mod, "SceneBuilder", lambda: DummyScene())
    monkeypatch.setattr(
        osm_mod,
        "OverpassDownloader",
        lambda *a, **k: type("D", (), {"download": lambda self, b, p: p})(),
    )

    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-21.94, 64.135, -21.91, 64.15],
        "include_elevation": True,
        "ground_source": "srtm",
    }
    osm_mod.run(cfg)

    imp_t = [c for c in calls if c[0] == "import_terrain"]
    assert len(imp_t) == 1
    assert imp_t[0][1][0] == "srtm"
    set_vd = [c for c in calls if c[0] == "set_vertical_datum"]
    assert len(set_vd) == 1
    assert set_vd[0][1] == ("egm96",)


def test_run_osm_ground_source_geotiff_switches_to_dem_importer(monkeypatch):
    import aodt_py.jobs.osm as osm_mod

    calls = []

    class DummyGeoref:
        scene_crs = "EPSG:32610"
        anchor_lat = 47.62
        anchor_lon = -122.35
        anchor_x = 0.0
        anchor_y = 0.0
        vertical_datum = None

    class DummyScene(_PipelineDummy):
        def __init__(self):
            self.frame = DummyGeoref()
            self.sources = _DummySources()
            self.osm_file = None

        def import_buildings(self, *args, **kwargs):
            calls.append(("import_buildings", args, kwargs))

        def import_terrain(self, *args, **kwargs):
            calls.append(("import_terrain", args, kwargs))

        def validate(self):
            calls.append(("validate", (), {}))

        def normalize(self, *args, **kwargs):
            calls.append(("normalize", args, kwargs))

        def harmonize(self, **kwargs):
            calls.append(("harmonize", (), kwargs))

        def build_interiors(self):
            calls.append(("build_interiors", (), {}))

        def generate_mobility(self, **kwargs):
            calls.append(("generate_mobility", (), kwargs))

        def export(self, *args, **kwargs):
            calls.append(("export", args, kwargs))

        vegetation = None

        sources = _DummySources()

        def set_download_extent(self, *args, **kwargs): pass

        def compute_global_hashes(self, *args, **kwargs): pass

        def place_vegetation_on_terrain(self, *args, **kwargs): pass

    _patch_osm_overpass(monkeypatch, osm_mod)
    monkeypatch.setattr(osm_mod, "SceneBuilder", lambda: DummyScene())

    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-122.36, 47.61, -122.34, 47.63],
        "include_elevation": True,
        "ground_source": "geotiff",
        "terrain_geotiff_path": "/tmp/dem.tif",
    }
    osm_mod.run(cfg)

    imp_b = [c for c in calls if c[0] == "import_buildings"]
    assert len(imp_b) == 1
    assert "include_elevation" not in imp_b[0][2]

    imp_t = [c for c in calls if c[0] == "import_terrain"]
    assert len(imp_t) == 1
    assert imp_t[0][1][0] == "geotiff"
    assert imp_t[0][2]["files"] == ["/tmp/dem.tif"]
    assert imp_t[0][2]["source_crs"] is None
    assert "target_crs" not in imp_t[0][2]
    assert "scene_origin_latlon" not in imp_t[0][2]


def test_parse_flags_to_config_osm():
    cfg = cli_job._parse_flags_to_config(
        [
            "--job", "osm",
            "--output", "/tmp/x.usd",
            "--coords", "-74.0", "40.0", "-73.9", "40.1",
            "--include_elevation", "true",
            "--terraform", "false",
            "--remove_narrow_tri", "true",
            "--ground_source", "geotiff",
            "--terrain_zoom", "13",
            "--export", "usd,tiled-usd,cesium3dtiles",
            "--tiledusd_output", "/tmp/tiled_master.usd",
            "--tiledusd_mode", "num_tiles",
            "--tiledusd_num_tiles", "2",
            "--cesium3dtiles_output", "/tmp/tiles",
        ]
    )
    assert cfg["job"] == "osm"
    assert cfg["output"] == "/tmp/x.usd"
    assert cfg["coords"] == [-74.0, 40.0, -73.9, 40.1]
    assert cfg["include_elevation"] is True
    assert cfg["terraform"] is False
    assert cfg["remove_narrow_tri"] is True
    assert cfg["ground_source"] == "geotiff"
    assert cfg["terrain_zoom"] == 13
    assert cfg["export_formats"] == ["usd", "tiled-usd", "cesium3dtiles"]
    assert cfg["tiledusd_output"] == "/tmp/tiled_master.usd"
    assert cfg["tiledusd_mode"] == "num_tiles"
    assert cfg["tiledusd_num_tiles"] == 2
    assert cfg["cesium3dtiles_output"] == "/tmp/tiles"


def test_parse_flags_to_config_gml():
    cfg = cli_job._parse_flags_to_config(
        [
            "--job", "gml",
            "--output", "/tmp/x.usd",
            "--input_files", "a.gml", "b.gml",
            "--epsg_in", "6697",
            "--include_elevation", "false",
            "--ground_source", "terrarium",
            "--export", "usd", "cesium3dtiles",
            "--cesium3dtiles_output", "/tmp/tiles",
        ]
    )
    assert cfg["job"] == "gml"
    assert cfg["output"] == "/tmp/x.usd"
    assert cfg["input_files"] == ["a.gml", "b.gml"]
    assert cfg["epsg_in"] == "6697"
    assert cfg["include_elevation"] is False
    assert cfg["ground_source"] == "terrarium"
    assert cfg["export_formats"] == ["usd", "cesium3dtiles"]


def test_resolve_dir_layout_defaults_tiledusd_mode(tmp_path):
    """--dir enables tiled-usd and must supply tiledusd_mode (Temporal path)."""
    cfg = {
        "dir": str(tmp_path / "proj"),
        "name": "scene",
    }
    cli_job._resolve_dir_layout(cfg)

    assert "tiled-usd" in cfg["export_formats"]
    assert cfg["tiledusd_mode"] == "num_tiles"
    assert cfg["tiledusd_num_tiles"] == 1
    assert cfg["tiledusd_output"] == str(tmp_path / "proj" / "sim" / "master.usd")
    assert "dir" not in cfg


def test_resolve_dir_layout_preserves_explicit_tiledusd_mode(tmp_path):
    cfg = {
        "dir": str(tmp_path / "proj"),
        "export_formats": ["tiled-usd"],
        "tiledusd_mode": "s2",
        "tiledusd_s2_level": 12,
    }
    cli_job._resolve_dir_layout(cfg)

    assert cfg["tiledusd_mode"] == "s2"
    assert cfg["tiledusd_s2_level"] == 12
    assert "tiledusd_num_tiles" not in cfg


def test_validate_accepts_osm_rough_and_rejects_large_bbox():
    ok_cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.99, 40.01],
        "rough": True,
    }
    assert _validate(ok_cfg) == []

    large_cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.5, 40.0, -73.5, 41.0],
    }
    errors = _validate(large_cfg)
    assert any("area is too large" in e for e in errors)


def test_validate_rejects_cesium_export_without_output():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "export_formats": ["usd", "cesium3dtiles"],
    }
    errors = _validate(cfg)
    assert any("cesium3dtiles_output" in e for e in errors)


def test_validate_rejects_tiled_usd_export_without_output():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "export_formats": ["usd", "tiled-usd"],
    }
    errors = _validate(cfg)
    assert any("tiledusd_output" in e for e in errors)


def test_validate_rejects_tiled_usd_without_mode():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "export_formats": ["usd", "tiled-usd"],
        "tiledusd_output": "/tmp/master.usd",
    }
    errors = _validate(cfg)
    assert any("tiledusd_mode" in e for e in errors)


def test_validate_rejects_s2_mode_without_level():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "export_formats": ["tiled-usd"],
        "tiledusd_output": "/tmp/master.usd",
        "tiledusd_mode": "s2",
    }
    errors = _validate(cfg)
    assert any("tiledusd_s2_level" in e for e in errors)


def test_validate_s2_noclip_large_extent_requires_osm_file():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-122.36, 47.61, -122.34, 47.63],
        "export_formats": ["tiled-usd"],
        "tiledusd_output": "/tmp/master.usd",
        "tiledusd_mode": "s2",
        "tiledusd_s2_level": 10,
        "clip": False,
    }
    errors = _validate(cfg)
    assert any("download_extent" in e or "osm_file" in e for e in errors)


def test_validate_rejects_quantizedmesh_export_without_output():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "export_formats": ["usd", "quantizedmesh"],
    }
    errors = _validate(cfg)
    assert any("quantizedmesh_output" in e for e in errors)


def test_validate_rejects_unknown_ground_source():
    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-74.0, 40.0, -73.9, 40.1],
        "ground_source": "invalid_source",
    }
    errors = _validate(cfg)
    assert any("ground_source" in e and "must be one of" in e for e in errors)


def test_validate_rejects_invalid_ground_source():
    cfg = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "ground_source": "foo",
    }
    errors = _validate(cfg)
    assert any("ground_source" in e and "must be one of" in e for e in errors)


def test_validate_gml_rejects_unknown_ground_source():
    cfg = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "ground_source": "invalid",
    }
    errors = _validate(cfg)
    assert any("ground_source" in e and "must be one of" in e for e in errors)


def test_validate_gml_accepts_epsg_prefix_and_proj():
    base = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
    }
    assert _validate({**base, "epsg_in": "EPSG:6697", "epsg_out": "EPSG:32654"}) == []
    assert _validate({**base, "epsg_in": "EPSG:EPSG:6697"}) == []
    proj = "+proj=utm +zone=54 +datum=WGS84 +units=m +no_defs +type=crs"
    assert _validate({**base, "epsg_in": proj, "epsg_out": proj}) == []


def test_validate_gml_rejects_invalid_crs():
    cfg = {
        "job": "gml",
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "epsg_in": "not-a-crs",
    }
    errors = _validate(cfg)
    assert any("epsg_in" in e and "not-a-crs" in e for e in errors)


def test_run_gml_without_elevation_allows_synthetic_ground(monkeypatch):
    calls = []

    class _Terrain:
        is_empty = True

    class DummyScene(_PipelineDummy):
        def __init__(self):
            self.terrain = None
            self.sources = _DummySources()

        def import_buildings(self, *args, **kwargs):
            calls.append(("import_buildings", args, kwargs))

        def import_terrain(self, *args, **kwargs):
            calls.append(("import_terrain", args, kwargs))
            self.terrain = _Terrain()

        def set_crs(self, *args, **kwargs):
            calls.append(("set_crs", args, kwargs))

        def validate(self):
            calls.append(("validate", (), {}))

        def normalize(self, *args, **kwargs):
            calls.append(("normalize", args, kwargs))

        def harmonize(self, **kwargs):
            calls.append(("harmonize", (), kwargs))

        def generate_mobility(self, **kwargs):
            calls.append(("generate_mobility", (), kwargs))

        def export(self, *args, **kwargs):
            calls.append(("export", args, kwargs))

        vegetation = None
        frame = None

        sources = _DummySources()

        def set_download_extent(self, *args, **kwargs): pass

        def compute_global_hashes(self, *args, **kwargs): pass

        def place_vegetation_on_terrain(self, *args, **kwargs): pass

    monkeypatch.setattr(gml_job, "SceneBuilder", DummyScene)

    cfg = {
        "job": "gml",
        "publish_map_osm": False,
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "epsg_in": "6697",
        "epsg_out": "32654",
        "include_elevation": False,
        "disable_interiors": True,
    }
    gml_job.run(cfg)

    assert any(c[0] == "validate" for c in calls)
    assert any(c[0] == "normalize" for c in calls)
    assert any(c[0] == "export" for c in calls)


def test_run_osm_quantizedmesh_export(monkeypatch):
    import aodt_py.jobs.osm as osm_mod

    calls = []
    _patch_osm_overpass(monkeypatch, osm_mod)

    class DummyScene(_PipelineDummy):
        def __init__(self):
            self.sources = _DummySources()
            self.osm_file = None

        def import_buildings(self, *args, **kwargs):
            calls.append(("import_buildings", args, kwargs))

        def import_terrain(self, *args, **kwargs):
            calls.append(("import_terrain", args, kwargs))

        def validate(self):
            calls.append(("validate", (), {}))

        def normalize(self, *args, **kwargs):
            calls.append(("normalize", args, kwargs))

        def harmonize(self, **kwargs):
            calls.append(("harmonize", (), kwargs))

        def build_interiors(self):
            calls.append(("build_interiors", (), {}))

        def generate_mobility(self, **kwargs):
            calls.append(("generate_mobility", (), kwargs))

        def export(self, *args, **kwargs):
            calls.append(("export", args, kwargs))

        vegetation = None
        frame = None

        sources = _DummySources()

        def set_download_extent(self, *args, **kwargs): pass

        def compute_global_hashes(self, *args, **kwargs): pass

        def place_vegetation_on_terrain(self, *args, **kwargs): pass

    monkeypatch.setattr(osm_mod, "SceneBuilder", DummyScene)

    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-122.36, 47.61, -122.34, 47.63],
        "include_elevation": False,
        "export_formats": ["quantizedmesh"],
        "quantizedmesh_output": "/tmp/qm",
        "quantizedmesh_max_depth": 13,
    }
    osm_mod.run(cfg)
    export_calls = [c for c in calls if c[0] == "export"]
    assert len(export_calls) == 1
    assert export_calls[0][2]["fmt"] == "quantizedmesh"
    assert export_calls[0][2]["max_depth"] == 13


def test_run_osm_tiled_usd_export(monkeypatch):
    import aodt_py.jobs.osm as osm_mod

    calls = []
    _patch_osm_overpass(monkeypatch, osm_mod)

    class DummyScene(_PipelineDummy):
        def __init__(self):
            self.sources = _DummySources()
            self.osm_file = None

        def import_buildings(self, *args, **kwargs):
            calls.append(("import_buildings", args, kwargs))

        def import_terrain(self, *args, **kwargs):
            calls.append(("import_terrain", args, kwargs))

        def validate(self):
            calls.append(("validate", (), {}))

        def normalize(self, *args, **kwargs):
            calls.append(("normalize", args, kwargs))

        def harmonize(self, **kwargs):
            calls.append(("harmonize", (), kwargs))

        def build_interiors(self):
            calls.append(("build_interiors", (), {}))

        def generate_mobility(self, **kwargs):
            calls.append(("generate_mobility", (), kwargs))

        def export(self, *args, **kwargs):
            calls.append(("export", args, kwargs))

        vegetation = None
        frame = None

        sources = _DummySources()

        def set_download_extent(self, *args, **kwargs): pass

        def compute_global_hashes(self, *args, **kwargs): pass

        def place_vegetation_on_terrain(self, *args, **kwargs): pass

    monkeypatch.setattr(osm_mod, "SceneBuilder", DummyScene)

    cfg = {
        "job": "osm",
        "output": "/tmp/x.usd",
        "coords": [-122.36, 47.61, -122.34, 47.63],
        "include_elevation": False,
        "export_formats": ["tiled-usd"],
        "tiledusd_output": "/tmp/x_master.usd",
        "tiledusd_mode": "num_tiles",
        "tiledusd_num_tiles": 2,
    }
    osm_mod.run(cfg)
    export_calls = [c for c in calls if c[0] == "export"]
    assert len(export_calls) == 1
    assert export_calls[0][2]["fmt"] == "tiled-usd"
    assert export_calls[0][2]["mode"] == "num_tiles"
    assert export_calls[0][2]["num_tiles"] == 2


def test_run_gml_ground_source_geotiff_requires_path(monkeypatch):
    class DummyScene(_PipelineDummy):
        def __init__(self):
            self.terrain = None
            self.frame = None
            self.sources = _DummySources()

        def import_buildings(self, *args, **kwargs):
            pass

        def import_terrain(self, *args, **kwargs):
            pass

        def set_crs(self, *args, **kwargs):
            pass

        vegetation = None
        bounds = None

    monkeypatch.setattr(gml_job, "SceneBuilder", DummyScene)
    monkeypatch.setattr(gml_job, "detect_gml_crs", lambda files: "EPSG:6697")

    cfg = {
        "job": "gml",
        "publish_map_osm": False,
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "ground_source": "geotiff",
        # Detected CRS is geographic (EPSG:6697); a projected epsg_out keeps
        # this test exercising the terrain path check, not the CRS error.
        "epsg_out": "EPSG:32654",
    }
    try:
        gml_job.run(cfg)
        assert False, "Expected RuntimeError"
    except RuntimeError as e:
        assert "terrain_geotiff_path" in str(e)


def test_run_gml_epsg_out_without_known_input_crs_raises(monkeypatch):
    """epsg_out with no epsg_in and no detectable srsName fails before import."""
    monkeypatch.setattr(gml_job, "detect_gml_crs", lambda files: None)

    class _NoScene:
        def __init__(self, *args, **kwargs):
            raise AssertionError("SceneBuilder must not be constructed")

    monkeypatch.setattr(gml_job, "SceneBuilder", _NoScene)

    cfg = {
        "job": "gml",
        "publish_map_osm": False,
        "output": "/tmp/x.usd",
        "input_files": ["a.gml"],
        "epsg_out": "32654",
    }
    try:
        gml_job.run(cfg)
        assert False, "Expected ValueError"
    except ValueError as e:
        assert "pass epsg_in" in str(e)


class TestUsdJobCenterZ:
    def _write_stage(self, tmp_path, center_z, name="in.usda"):
        pxr = pytest.importorskip("pxr")
        path = tmp_path / name
        stage = pxr.Usd.Stage.CreateNew(str(path))
        prim = stage.DefinePrim("/World", "Xform")
        prim.CreateAttribute("asim:crs", pxr.Sdf.ValueTypeNames.String).Set(
            "EPSG:32654"
        )
        if center_z is not None:
            prim.CreateAttribute(
                "asim:center_z", pxr.Sdf.ValueTypeNames.Double
            ).Set(center_z)
        stage.Save()
        return path

    def test_nan_center_z_raises(self, tmp_path):
        import aodt_py.jobs.usd as usd_job

        path = self._write_stage(tmp_path, float("nan"))
        with pytest.raises(ValueError, match="not finite"):
            usd_job._extract_georef_from_usd(str(path))

    def test_missing_center_z_defaults_to_zero(self, tmp_path):
        import aodt_py.jobs.usd as usd_job

        path = self._write_stage(tmp_path, None)
        *_, center_z = usd_job._extract_georef_from_usd(str(path))
        assert center_z == 0.0

    def test_inputs_with_different_center_z_raise(self, tmp_path, monkeypatch):
        """One center_z is restored on every merged mesh, so the inputs must agree."""
        import aodt_py.jobs.usd as usd_job

        a = self._write_stage(tmp_path, 10.0, "a.usda")
        b = self._write_stage(tmp_path, 25.0, "b.usda")
        c = self._write_stage(tmp_path, None, "c.usda")
        ran = []
        monkeypatch.setattr(usd_job, "run_pipeline", lambda *args, **kwargs: ran.append(1))
        for files in ([a, b], [a, c]):
            cfg = {"job": "usd", "output": str(tmp_path / "out.usd"),
                   "files": [str(f) for f in files]}
            with pytest.raises(ValueError, match="asim:center_z") as exc:
                usd_job.run(cfg)
            assert str(files[0]) in str(exc.value)
            assert str(files[1]) in str(exc.value)
        assert not ran
        cfg = {"job": "usd", "output": str(tmp_path / "out.usd"),
               "files": [str(a), str(a)]}
        usd_job.run(cfg)
        assert ran

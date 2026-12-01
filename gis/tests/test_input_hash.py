# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the input-hash fingerprint (params + source bytes)."""

from __future__ import annotations

import json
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

from aodt_py.code_version import collect_code_versions  # noqa: E402
from aodt_py.input_hash import (  # noqa: E402
    INPUT_HASH_RECIPE,
    canonicalize_params,
    compute_input_hash,
    write_manifest_sidecar,
)
from aodt_py.source_registry import SourceRegistry, hash_file  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gml_config(input_files: list[str], **overrides) -> dict:
    cfg: dict = {
        "job": "gml",
        "output": "/tmp/out.usd",
        "input_files": input_files,
        "epsg_in": "6697",
        "epsg_out": "32654",
        "include_elevation": True,
    }
    cfg.update(overrides)
    return cfg


def _osm_config(coords: list[float], **overrides) -> dict:
    cfg: dict = {
        "job": "osm",
        "output": "/tmp/out.usd",
        "coords": coords,
        "include_elevation": False,
    }
    cfg.update(overrides)
    return cfg


def _usd_config(files: list[str], **overrides) -> dict:
    cfg: dict = {
        "job": "usd",
        "output": "/tmp/out.usd",
        "files": files,
        "terrain_included": True,
        "cleanup": "auto",
    }
    cfg.update(overrides)
    return cfg


def _make_file(directory: pathlib.Path, name: str, content: bytes) -> pathlib.Path:
    p = directory / name
    p.write_bytes(content)
    return p


# ---------------------------------------------------------------------------
# hash_file
# ---------------------------------------------------------------------------

class TestHashFile:
    def test_known_sha256(self, tmp_path):
        p = _make_file(tmp_path, "x.bin", b"hello")
        size, sha = hash_file(p)
        assert size == 5
        # sha256("hello")
        assert sha == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"

    def test_chunking_handles_large_files(self, tmp_path):
        big = b"\x00" * (3 * 1024 * 1024 + 7)  # > 1 MiB chunk + odd tail
        p = _make_file(tmp_path, "big.bin", big)
        size, _ = hash_file(p)
        assert size == len(big)


# ---------------------------------------------------------------------------
# SourceRegistry
# ---------------------------------------------------------------------------

class TestSourceRegistry:
    def test_add_hashes_immediately(self, tmp_path):
        p = _make_file(tmp_path, "a.gml", b"abc")
        reg = SourceRegistry()
        reg.add("gml", p, origin="user")
        assert len(reg) == 1
        e = list(reg)[0]
        assert e["role"] == "gml"
        assert e["name"] == "a.gml"
        assert e["origin"] == "user"
        assert e["size"] == 3
        assert "sha256" in e and len(e["sha256"]) == 64

    def test_survives_file_deletion(self, tmp_path):
        # Files behind a TemporaryDirectory may vanish before hash compute time;
        # registry must hash at registration time.
        p = _make_file(tmp_path, "ephemeral.tif", b"data")
        reg = SourceRegistry()
        reg.add("terrain_tile", p, origin="terrarium", ref="tile_12_0_0.tif")
        p.unlink()
        out = reg.to_list()
        assert out[0]["sha256"]
        assert out[0]["ref"] == "tile_12_0_0.tif"

    def test_to_list_is_sorted(self, tmp_path):
        a = _make_file(tmp_path, "a.gml", b"a")
        b = _make_file(tmp_path, "b.gml", b"b")
        reg = SourceRegistry()
        reg.add("gml", b, origin="user")
        reg.add("gml", a, origin="user")
        names = [e["name"] for e in reg.to_list()]
        assert names == ["a.gml", "b.gml"]

    def test_add_glob_picks_up_matching_files(self, tmp_path):
        for n in ["tile_12_0_0.tif", "tile_12_0_1.tif", "mosaic.tif", "other.txt"]:
            _make_file(tmp_path, n, n.encode())
        reg = SourceRegistry()
        n = reg.add_glob("terrain_tile", tmp_path, "tile_*.tif", origin="terrarium")
        assert n == 2
        assert {e["name"] for e in reg} == {"tile_12_0_0.tif", "tile_12_0_1.tif"}


# ---------------------------------------------------------------------------
# canonicalize_params
# ---------------------------------------------------------------------------

class TestCanonicalizeParams:
    def test_drops_output_paths_and_runtime_keys(self):
        cfg = _gml_config(
            ["/abs/path/a.gml"],
            dir="/some/run/dir",
            tiledusd_output="/x/tiled.usd",
            cesium3dtiles_output="/x/cesium",
            quantizedmesh_output="/x/qm",
            vegetation_geojson_output="/x/veg.geojson",
            cesium3dtiles_mago_jar="/opt/mago-3d-tiler.jar",
            debug=True,
        )
        out = canonicalize_params("gml", cfg)
        for dropped in (
            "job", "output", "dir",
            "tiledusd_output", "cesium3dtiles_output", "quantizedmesh_output",
            "vegetation_geojson_output",
            "cesium3dtiles_mago_jar",
            "debug",
        ):
            assert dropped not in out, f"expected {dropped!r} to be dropped"

    def test_drops_path_keys_with_bytes_in_sources(self):
        cfg = _osm_config(
            [10.0, 20.0, 11.0, 21.0],
            osm_file="/abs/map.osm",
            terrain_geotiff_path="/abs/dem.tif",
            vegetation_file="/abs/veg.geojson",
        )
        out = canonicalize_params("osm", cfg)
        assert "osm_file" not in out
        assert "terrain_geotiff_path" not in out
        assert "vegetation_file" not in out

    def test_input_files_become_sorted_basenames(self):
        cfg = _gml_config(["/a/z.gml", "/b/m.gml", "/c/a.gml"])
        out = canonicalize_params("gml", cfg)
        assert out["input_files"] == ["a.gml", "m.gml", "z.gml"]

    def test_usd_files_become_sorted_basenames(self):
        cfg = _usd_config(["/a/z.usd", "/b/m.usd", "/c/a.usd"])
        out = canonicalize_params("usd", cfg)
        assert out["files"] == ["a.usd", "m.usd", "z.usd"]

    def test_epsg_keys_are_canonical_strings(self):
        cfg = _gml_config(["/a/x.gml"], epsg_in=6697, epsg_out=32654, terrain_epsg=4326)
        out = canonicalize_params("gml", cfg)
        assert out["epsg_in"] == "EPSG:6697"
        assert out["epsg_out"] == "EPSG:32654"
        assert out["terrain_epsg"] == "EPSG:4326"

    def test_epsg_prefixed_and_bare_codes_hash_the_same(self):
        a = canonicalize_params("gml", _gml_config(["/a/x.gml"], epsg_in=6697, epsg_out=32654))
        b = canonicalize_params(
            "gml", _gml_config(["/a/x.gml"], epsg_in="EPSG:6697", epsg_out="EPSG:32654")
        )
        assert a["epsg_in"] == b["epsg_in"] == "EPSG:6697"
        assert a["epsg_out"] == b["epsg_out"] == "EPSG:32654"

    def test_export_formats_sorted_lowercase(self):
        cfg = _gml_config(["/a/x.gml"], export_formats=["USD", "Cesium3dTiles", "tiled-usd"])
        out = canonicalize_params("gml", cfg)
        assert out["export_formats"] == ["cesium3dtiles", "tiled-usd", "usd"]

    def test_coords_coerced_to_float_list(self):
        cfg = _osm_config((1, 2, 3, 4))
        out = canonicalize_params("osm", cfg)
        assert out["coords"] == [1.0, 2.0, 3.0, 4.0]

    def test_s2_selectors_included_and_canonicalized(self):
        cfg = _osm_config(
            (-122.36, 47.61, -122.34, 47.63),
            tiledusd_mode="s2",
            tiledusd_s2_level=14,
            s2_interest_wgs84=(-122.36, 47.61, -122.34, 47.63),
            s2_cell_ids=[30, 10, 20],
        )
        out = canonicalize_params("osm", cfg)
        assert out["s2_interest_wgs84"] == [-122.36, 47.61, -122.34, 47.63]
        assert out["s2_cell_ids"] == [10, 20, 30]

        a = canonicalize_params(
            "osm",
            {**cfg, "s2_cell_ids": [1, 2]},
        )
        b = canonicalize_params(
            "osm",
            {**cfg, "s2_cell_ids": [1, 3]},
        )
        assert a != b

    def test_none_values_dropped(self):
        cfg = _gml_config(["/a/x.gml"], terrain_max_resolution=None)
        out = canonicalize_params("gml", cfg)
        assert "terrain_max_resolution" not in out

    def test_defaults_are_folded_in(self):
        # An explicit value equal to the default must produce the same canonical
        # form as omitting the key entirely.
        from aodt_py.jobs.common import HARMONIZE_PARAMS

        default_pad = HARMONIZE_PARAMS["pad_radius"].default
        a = canonicalize_params("gml", _gml_config(["/a/x.gml"]))
        b = canonicalize_params(
            "gml", _gml_config(["/a/x.gml"], pad_radius=default_pad),
        )
        assert a == b
        assert a["pad_radius"] == default_pad


# ---------------------------------------------------------------------------
# compute_input_hash
# ---------------------------------------------------------------------------

class TestComputeInputHash:
    def _registry_with(self, tmp_path: pathlib.Path, files: dict[str, bytes]) -> SourceRegistry:
        reg = SourceRegistry()
        for name, content in files.items():
            p = _make_file(tmp_path, name, content)
            reg.add("gml", p, origin="user")
        return reg

    def test_deterministic(self, tmp_path):
        reg = self._registry_with(tmp_path, {"a.gml": b"AAA", "b.gml": b"BBB"})
        cfg = _gml_config([str(tmp_path / "a.gml"), str(tmp_path / "b.gml")])
        d1, m1 = compute_input_hash("gml", cfg, reg)
        d2, m2 = compute_input_hash("gml", cfg, reg)
        assert d1 == d2
        assert m1 == m2
        assert m1["recipe"] == INPUT_HASH_RECIPE
        assert m1["job"] == "gml"

    def test_path_independent(self, tmp_path):
        d1 = tmp_path / "d1"
        d2 = tmp_path / "d2"
        d1.mkdir(); d2.mkdir()
        reg1 = self._registry_with(d1, {"a.gml": b"AAA"})
        reg2 = self._registry_with(d2, {"a.gml": b"AAA"})
        cfg1 = _gml_config([str(d1 / "a.gml")])
        cfg2 = _gml_config([str(d2 / "a.gml")])
        h1, _ = compute_input_hash("gml", cfg1, reg1)
        h2, _ = compute_input_hash("gml", cfg2, reg2)
        assert h1 == h2

    def test_source_order_independent(self, tmp_path):
        a = _make_file(tmp_path, "a.gml", b"AAA")
        b = _make_file(tmp_path, "b.gml", b"BBB")

        reg_ab = SourceRegistry()
        reg_ab.add("gml", a, origin="user")
        reg_ab.add("gml", b, origin="user")

        reg_ba = SourceRegistry()
        reg_ba.add("gml", b, origin="user")
        reg_ba.add("gml", a, origin="user")

        cfg = _gml_config([str(a), str(b)])
        h1, _ = compute_input_hash("gml", cfg, reg_ab)
        h2, _ = compute_input_hash("gml", cfg, reg_ba)
        assert h1 == h2

    def test_changing_source_bytes_changes_hash(self, tmp_path):
        a = _make_file(tmp_path, "a.gml", b"AAA")
        cfg = _gml_config([str(a)])

        reg1 = SourceRegistry()
        reg1.add("gml", a, origin="user")
        h1, _ = compute_input_hash("gml", cfg, reg1)

        a.write_bytes(b"AAB")
        reg2 = SourceRegistry()
        reg2.add("gml", a, origin="user")
        h2, _ = compute_input_hash("gml", cfg, reg2)
        assert h1 != h2

    def test_changing_param_changes_hash(self, tmp_path):
        a = _make_file(tmp_path, "a.gml", b"AAA")
        reg = SourceRegistry()
        reg.add("gml", a, origin="user")
        base = _gml_config([str(a)])
        h_base, _ = compute_input_hash("gml", base, reg)

        flipped = dict(base, terraform=True)
        h_flipped, _ = compute_input_hash("gml", flipped, reg)
        assert h_base != h_flipped

    def test_changing_only_output_path_does_not_change_hash(self, tmp_path):
        a = _make_file(tmp_path, "a.gml", b"AAA")
        reg = SourceRegistry()
        reg.add("gml", a, origin="user")
        cfg1 = _gml_config([str(a)], output="/tmp/run1.usd", dir="/tmp/run1")
        cfg2 = _gml_config([str(a)], output="/tmp/run2.usd", dir="/tmp/run2")
        h1, _ = compute_input_hash("gml", cfg1, reg)
        h2, _ = compute_input_hash("gml", cfg2, reg)
        assert h1 == h2

    def test_default_value_does_not_change_hash(self, tmp_path):
        from aodt_py.jobs.common import HARMONIZE_PARAMS

        a = _make_file(tmp_path, "a.gml", b"AAA")
        reg = SourceRegistry()
        reg.add("gml", a, origin="user")
        h_implicit, _ = compute_input_hash("gml", _gml_config([str(a)]), reg)
        h_explicit, _ = compute_input_hash(
            "gml",
            _gml_config([str(a)], pad_radius=HARMONIZE_PARAMS["pad_radius"].default),
            reg,
        )
        assert h_implicit == h_explicit

    def test_osm_hash_with_downloaded_source(self, tmp_path):
        # OSM jobs have no user-supplied files, but the downloaded map.osm is a source.
        osm = _make_file(tmp_path, "map.osm", b"<osm>...</osm>")
        reg = SourceRegistry()
        reg.add("osm", osm, origin="overpass", ref="(10.0, 20.0, 11.0, 21.0)")
        cfg = _osm_config([10.0, 20.0, 11.0, 21.0])
        digest, manifest = compute_input_hash("osm", cfg, reg)
        assert manifest["job"] == "osm"
        assert manifest["sources"][0]["origin"] == "overpass"
        assert manifest["params"]["coords"] == [10.0, 20.0, 11.0, 21.0]
        assert len(digest) == 64

    def test_terrarium_tiles_contribute_to_hash(self, tmp_path):
        a = _make_file(tmp_path, "a.gml", b"AAA")
        cfg = _gml_config([str(a)])

        reg_no_tiles = SourceRegistry()
        reg_no_tiles.add("gml", a, origin="user")
        h_no_tiles, _ = compute_input_hash("gml", cfg, reg_no_tiles)

        t1 = _make_file(tmp_path, "tile_12_0_0.tif", b"T1")
        t2 = _make_file(tmp_path, "tile_12_0_1.tif", b"T2")
        reg_with_tiles = SourceRegistry()
        reg_with_tiles.add("gml", a, origin="user")
        reg_with_tiles.add("terrain_tile", t1, origin="terrarium")
        reg_with_tiles.add("terrain_tile", t2, origin="terrarium")
        h_with_tiles, manifest = compute_input_hash("gml", cfg, reg_with_tiles)

        assert h_no_tiles != h_with_tiles
        roles = sorted({s["role"] for s in manifest["sources"]})
        assert roles == ["gml", "terrain_tile"]

    def test_changing_terrarium_tile_bytes_changes_hash(self, tmp_path):
        a = _make_file(tmp_path, "a.gml", b"AAA")
        t1 = _make_file(tmp_path, "tile_12_0_0.tif", b"T1")
        cfg = _gml_config([str(a)])

        reg1 = SourceRegistry()
        reg1.add("gml", a, origin="user")
        reg1.add("terrain_tile", t1, origin="terrarium")
        h1, _ = compute_input_hash("gml", cfg, reg1)

        t1.write_bytes(b"T1-CHANGED")
        reg2 = SourceRegistry()
        reg2.add("gml", a, origin="user")
        reg2.add("terrain_tile", t1, origin="terrarium")
        h2, _ = compute_input_hash("gml", cfg, reg2)
        assert h1 != h2

    def test_usd_job_hash_uses_files(self, tmp_path):
        u = _make_file(tmp_path, "scene.usd", b"USD-BYTES")
        reg = SourceRegistry()
        reg.add("usd", u, origin="user")
        cfg = _usd_config([str(u)])
        digest, manifest = compute_input_hash("usd", cfg, reg)
        assert manifest["job"] == "usd"
        assert manifest["params"]["files"] == ["scene.usd"]
        assert len(digest) == 64

    def test_iterable_sources_supported(self, tmp_path):
        a = _make_file(tmp_path, "a.gml", b"AAA")
        reg = SourceRegistry()
        reg.add("gml", a, origin="user")
        cfg = _gml_config([str(a)])
        h_reg, _ = compute_input_hash("gml", cfg, reg)
        h_list, _ = compute_input_hash("gml", cfg, reg.to_list())
        assert h_reg == h_list


# ---------------------------------------------------------------------------
# Sidecar
# ---------------------------------------------------------------------------

class TestManifestSidecar:
    def test_writes_next_to_usd(self, tmp_path):
        usd = tmp_path / "out.usd"
        usd.write_text("dummy")
        manifest = {"recipe": "v1", "job": "gml", "params": {}, "sources": []}
        out = write_manifest_sidecar(usd, manifest)
        assert out == tmp_path / "out_input_manifest.json"
        loaded = json.loads(out.read_text())
        assert loaded == manifest


# ---------------------------------------------------------------------------
# code_version
# ---------------------------------------------------------------------------

class TestCollectCodeVersions:
    def test_returns_dict_with_aodt_and_python(self):
        v = collect_code_versions()
        assert isinstance(v, dict)
        assert "aodt" in v and isinstance(v["aodt"], str)
        assert "python" in v and v["python"].count(".") == 2

    def test_all_values_are_strings(self):
        v = collect_code_versions()
        assert all(isinstance(val, str) for val in v.values()), v

    def test_serializable_and_stable(self):
        a = collect_code_versions()
        b = collect_code_versions()
        # Library versions don't change between two calls in the same process.
        assert a == b
        # And the result is JSON-stable.
        assert json.loads(json.dumps(a, sort_keys=True)) == a

    def test_does_not_raise_when_optional_libs_missing(self, monkeypatch):
        # Even if pyproj/rasterio/usd raise on import, collect_code_versions
        # must keep going and still return aodt + python at minimum.
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name in {"pyproj", "rasterio", "osgeo"} or name.startswith("pxr"):
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        v = collect_code_versions()
        assert "aodt" in v and "python" in v
        for forbidden in ("pyproj", "proj", "rasterio", "gdal", "usd"):
            assert forbidden not in v, f"{forbidden} should be omitted when import fails"


# ---------------------------------------------------------------------------
# Tiled-USD master propagation (gis:inputHash, gis:inputHashRecipe, gis:codeVersion)
# ---------------------------------------------------------------------------

class TestTiledUsdMasterStampsHash:
    """Verify the tiled-usd master USD carries the input hash + code version."""

    def _build_master_with(self, tmp_path, *, input_hash, input_hash_recipe):
        pytest.importorskip("pyproj")
        pytest.importorskip("pxr")
        from pxr import Usd, UsdGeom

        from aodt_py.exporters.tiled_usd_exporter import _TileGeo, _create_master

        # Minimal valid tile USD so AddReference resolves cleanly.
        tile_path = tmp_path / "tile_0_0.usd"
        tile_stage = Usd.Stage.CreateNew(str(tile_path))
        UsdGeom.Xform.Define(tile_stage, "/World")
        tile_stage.GetRootLayer().Save()

        tile = _TileGeo(
            path=tile_path,
            anchor_m=(0.0, 0.0),
            bounds_m=(0.0, 0.0, 0.0, 100.0, 100.0, 0.0),
            meters_per_unit=0.01,
            crs="EPSG:32654",
            center_lat=35.0,
            center_lon=139.0,
            center_z=0.0,
            vertical_datum=None,
            has_visual=False,
        )
        master_path = tmp_path / "master.usd"
        _create_master(
            master_path, [tile],
            input_hash=input_hash,
            input_hash_recipe=input_hash_recipe,
        )
        return master_path

    def test_master_customlayerdata_contains_hash(self, tmp_path):
        pytest.importorskip("pxr")
        from pxr import Usd
        master_path = self._build_master_with(
            tmp_path, input_hash="deadbeef", input_hash_recipe=INPUT_HASH_RECIPE,
        )
        stage = Usd.Stage.Open(str(master_path))
        cld = stage.GetRootLayer().customLayerData
        assert cld.get("gis:inputHash") == "deadbeef"
        assert cld.get("gis:inputHashRecipe") == INPUT_HASH_RECIPE
        assert cld.get("gis:mapCRS") == "EPSG:32654"
        assert isinstance(cld.get("gis:dateOfCreation"), str)
        assert "gis:codeVersion" in cld, cld
        cv = json.loads(cld["gis:codeVersion"])
        assert "aodt" in cv and "python" in cv

    def test_master_omits_hash_when_not_provided(self, tmp_path):
        pytest.importorskip("pxr")
        from pxr import Usd
        # When input_hash/recipe are both None, no metadata block is written.
        master_path = self._build_master_with(
            tmp_path, input_hash=None, input_hash_recipe=None,
        )
        stage = Usd.Stage.Open(str(master_path))
        cld = stage.GetRootLayer().customLayerData or {}
        assert "gis:inputHash" not in cld
        assert "gis:inputHashRecipe" not in cld
        assert "gis:codeVersion" not in cld


# ---------------------------------------------------------------------------
# Job-name guard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("job", ["gml", "osm", "usd"])
def test_recipe_includes_job_name(job, tmp_path):
    a = _make_file(tmp_path, "a.bin", b"x")
    reg = SourceRegistry()
    reg.add(job, a, origin="user")
    if job == "gml":
        cfg = _gml_config([str(a)])
    elif job == "osm":
        cfg = _osm_config([10.0, 20.0, 11.0, 21.0])
    else:
        cfg = _usd_config([str(a)])
    _, manifest = compute_input_hash(job, cfg, reg)
    assert manifest["job"] == job
    assert manifest["recipe"] == INPUT_HASH_RECIPE

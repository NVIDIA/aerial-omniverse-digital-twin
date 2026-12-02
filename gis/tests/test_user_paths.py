# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User-workflow e2e tests for aodt-job OSM / GML paths."""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(1, str(SCRIPT_DIR))

import aodt_py.jobs.gml as gml_job
import aodt_py.jobs.osm as osm_job

from helpers import (
    assert_buildings_touch_ground,
    assert_interior_within_exterior,
    assert_usd_schema,
    assert_vegetation_touches_ground,
    is_retryable_remote_error,
    open_stage,
    usd_vegetation_count,
)

GML_SINGLE = str(SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml")
GML_MULTI = [
    GML_SINGLE,
    str(SCRIPT_DIR / "gml_src" / "53393589_bldg_6697_2_op.gml"),
]
MONACO_PBF = str(SCRIPT_DIR / "osm_src" / "monaco.osm.pbf")
MONACO_COORDS = [7.424, 43.738, 7.426, 43.739]
OSM_NETWORK_COORDS = [-122.3525, 47.6208, -122.3507, 47.6220]
TOKYO_STUB_OSM = str(SCRIPT_DIR / "osm_src" / "tokyo_stub.osm")

GEOREF = {
    "gml_single": {"lat": 35.66241, "lon": 139.74377, "tol": 0.001},
    "gml_multi": {"lat": 35.65837, "lon": 139.7438, "tol": 0.001},
    "osm_pbf": {"lat": 43.7385, "lon": 7.425, "tol": 0.01},
    "osm_network": {"lat": 47.6215, "lon": -122.3516, "tol": 0.02},
}


def _base_veg_cfg(veg_geojson: pathlib.Path | None = None) -> dict:
    cfg = {
        "vegetation_source": "procedural",
        "vegetation_density": 40,
        "vegetation_seed": 42,
    }
    if veg_geojson is not None:
        cfg["vegetation_geojson_output"] = str(veg_geojson)
    return cfg


@pytest.fixture(scope="module")
def gml_single_usd(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gml_single")
    usd = tmp / "scene.usd"
    veg = tmp / "vegetation.geojson"
    gml_job.run({
        "job": "gml",
        "input_files": [GML_SINGLE],
        "output": str(usd),
        "epsg_in": 6697,
        "epsg_out": 32654,
        "export_formats": ["usd"],
        "osm_file": TOKYO_STUB_OSM,
        **_base_veg_cfg(veg),
    })
    return {
        "usd": usd,
        "veg_geojson": veg,
        "path_id": "gml_single",
        "has_veg": True,
        "expect_interiors": True,
    }


@pytest.fixture(scope="module")
def gml_multi_usd(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gml_multi")
    usd = tmp / "scene.usd"
    veg = tmp / "vegetation.geojson"
    gml_job.run({
        "job": "gml",
        "input_files": GML_MULTI,
        "output": str(usd),
        "epsg_in": 6697,
        "epsg_out": 32654,
        "export_formats": ["usd"],
        "osm_file": TOKYO_STUB_OSM,
        **_base_veg_cfg(veg),
    })
    return {
        "usd": usd,
        "veg_geojson": veg,
        "path_id": "gml_multi",
        "has_veg": True,
        "expect_interiors": True,
    }


@pytest.fixture(scope="module")
def osm_pbf_usd(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("osm_pbf")
    usd = tmp / "scene.usd"
    veg = tmp / "vegetation.geojson"
    osm_job.run({
        "job": "osm",
        "coords": MONACO_COORDS,
        "osm_file": MONACO_PBF,
        "output": str(usd),
        "include_elevation": False,
        "export_formats": ["usd"],
        **_base_veg_cfg(veg),
    })
    return {
        "usd": usd,
        "veg_geojson": veg,
        "path_id": "osm_pbf",
        "has_veg": True,
        "expect_interiors": True,
    }


@pytest.fixture(scope="module")
def osm_network_usd(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("osm_network")
    usd = tmp / "scene.usd"
    veg = tmp / "vegetation.geojson"
    try:
        osm_job.run({
            "job": "osm",
            "coords": OSM_NETWORK_COORDS,
            "output": str(usd),
            "include_elevation": True,
            "export_formats": ["usd"],
            **_base_veg_cfg(veg),
        })
    except Exception as exc:
        if is_retryable_remote_error(exc):
            pytest.skip(f"OSM Overpass/elevation unavailable: {exc}")
        raise
    return {
        "usd": usd,
        "veg_geojson": veg,
        "path_id": "osm_network",
        "has_veg": True,
        "expect_interiors": True,
    }


@pytest.fixture(scope="module")
def mr_path(request):
    return request.getfixturevalue(request.param)


@pytest.mark.parametrize(
    "mr_path",
    ["gml_single_usd", "gml_multi_usd", "osm_pbf_usd", "osm_network_usd"],
    indirect=True,
)
class TestUserPathUsd:
    def test_usd_schema(self, mr_path):
        geo = GEOREF[mr_path["path_id"]]
        assert_usd_schema(
            str(mr_path["usd"]),
            expect_mobility=False,
            expect_interiors=mr_path["expect_interiors"],
            expected_lat=geo["lat"],
            expected_lon=geo["lon"],
            georef_tolerance=geo["tol"],
        )

    def test_buildings_touch_ground(self, mr_path):
        stage = open_stage(str(mr_path["usd"]))
        assert_buildings_touch_ground(stage)

    def test_interior_within_exterior(self, mr_path):
        stage = open_stage(str(mr_path["usd"]))
        assert_interior_within_exterior(stage)

    def test_vegetation_touches_ground(self, mr_path):
        if not mr_path.get("has_veg"):
            pytest.skip("No vegetation on this path")
        stage = open_stage(str(mr_path["usd"]))
        count = usd_vegetation_count(mr_path["usd"])
        if count == 0:
            pytest.skip("Procedural vegetation produced 0 instances")
        assert_vegetation_touches_ground(stage)


class TestGmlMultiLargerThanSingle:
    def test_more_buildings(self, gml_single_usd, gml_multi_usd):
        s = open_stage(str(gml_single_usd["usd"]))
        m = open_stage(str(gml_multi_usd["usd"]))
        n_single = len(list(s.GetPrimAtPath("/World/buildings/exterior").GetAllChildren()))
        n_multi = len(list(m.GetPrimAtPath("/World/buildings/exterior").GetAllChildren()))
        assert n_multi > n_single, (
            f"Multi GML should have more buildings ({n_multi}) than single ({n_single})"
        )


def _aodt_job_available() -> bool:
    return shutil.which("aodt-job") is not None


@pytest.mark.skipif(not _aodt_job_available(), reason="aodt-job not on PATH")
class TestCliDirSmoke:
    def test_osm_pbf_dir_layout(self, tmp_path):
        root = tmp_path / "osm_proj"
        cmd = [
            "aodt-job",
            "--job", "osm",
            "--dir", str(root),
            "--name", "scene",
            "--coords", *[str(c) for c in MONACO_COORDS],
            "--osm_file", MONACO_PBF,
            "--export", "usd",
            "--include_elevation", "false",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"aodt-job failed:\n{proc.stdout}\n{proc.stderr}"
        usd = root / "sim" / "scene.usd"
        assert usd.exists(), f"Missing {usd}"
        assert_usd_schema(str(usd), expect_mobility=False)
        assert (root / "sim").is_dir()
        assert (root / "viz").is_dir()

    def test_gml_single_dir_layout(self, tmp_path):
        root = tmp_path / "gml_proj"
        cmd = [
            "aodt-job",
            "--job", "gml",
            "--dir", str(root),
            "--name", "scene",
            "--input_files", GML_SINGLE,
            "--epsg_in", "6697",
            "--epsg_out", "32654",
            "--export", "usd",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"aodt-job failed:\n{proc.stdout}\n{proc.stderr}"
        usd = root / "sim" / "scene.usd"
        assert usd.exists(), f"Missing {usd}"
        assert_usd_schema(
            str(usd),
            expect_mobility=False,
            expected_lat=GEOREF["gml_single"]["lat"],
            expected_lon=GEOREF["gml_single"]["lon"],
            georef_tolerance=GEOREF["gml_single"]["tol"],
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import pathlib

import pytest
from pxr import Usd

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str((SCRIPT_DIR.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

import aodt_py.jobs.gml as gml_job
import aodt_py.jobs.osm as osm_job
from aodt_py.utils import find_citygml_bounds_geographic


def _read_georef(usd_path: pathlib.Path):
    stage = Usd.Stage.Open(str(usd_path))
    assert stage is not None
    prim = stage.GetPrimAtPath("/World")
    if not prim or not prim.IsValid() or not prim.HasAttribute("asim:crs"):
        fallback = stage.GetPrimAtPath("/World/ground_plane")
        if fallback and fallback.IsValid():
            prim = fallback
    assert prim is not None and prim.IsValid()
    crs = prim.GetAttribute("asim:crs").Get() if prim.HasAttribute("asim:crs") else None
    lat = prim.GetAttribute("asim:center_lat").Get() if prim.HasAttribute("asim:center_lat") else None
    lon = prim.GetAttribute("asim:center_lon").Get() if prim.HasAttribute("asim:center_lon") else None
    return crs, lat, lon


def test_usd_georef_osm_seattle(tmp_path):
    out_usd = tmp_path / "seattle.usd"
    bbox = (-122.3525, 47.6208, -122.3507, 47.6220)
    osm_job.run(
        {
            "job": "osm",
            "output": str(out_usd),
            "coords": list(bbox),
            "include_elevation": False,
            "disable_interiors": True,
            "export_formats": ["usd"],
        }
    )
    crs, lat, lon = _read_georef(out_usd)
    assert crs is not None
    assert lat is not None and lon is not None
    exp_lat = 0.5 * (bbox[1] + bbox[3])
    exp_lon = 0.5 * (bbox[0] + bbox[2])
    assert lat == pytest.approx(exp_lat, abs=0.01)
    assert lon == pytest.approx(exp_lon, abs=0.01)


def test_usd_and_tiled_usd_georef_gml_two_tiles_tokyo(tmp_path):
    gml1 = SCRIPT_DIR / "gml_src" / "53393589_bldg_6697_2_op.gml"
    gml2 = SCRIPT_DIR / "gml_src" / "53393599_bldg_6697_2_op.gml"
    out_usd = tmp_path / "tokyo.usd"
    out_master = tmp_path / "tokyo_master.usd"

    gml_job.run(
        {
            "job": "gml",
            "publish_map_osm": False,
            "output": str(out_usd),
            "input_files": [str(gml1), str(gml2)],
            "epsg_in": 6697,
            "epsg_out": 32654,
            "include_elevation": False,
            "disable_interiors": True,
            "export_formats": ["usd", "tiled-usd"],
            "tiledusd_output": str(out_master),
            "tiledusd_mode": "num_tiles",
            "tiledusd_num_tiles": 2,
        }
    )

    crs, lat, lon = _read_georef(out_usd)
    assert crs == "EPSG:32654"
    assert lat is not None and lon is not None

    min_lon, min_lat, max_lon, max_lat = find_citygml_bounds_geographic([str(gml1), str(gml2)], 6697)
    exp_lat = 0.5 * (min_lat + max_lat)
    exp_lon = 0.5 * (min_lon + max_lon)
    assert lat == pytest.approx(exp_lat, abs=0.05)
    assert lon == pytest.approx(exp_lon, abs=0.05)

    tile_dir = out_master.parent / f"{out_master.stem}_tiles"
    tiles = sorted(tile_dir.glob("tile_*.usd"))
    assert len(tiles) >= 2, f"Expected >= 2 tiles, found {[t.name for t in tiles]}"
    for tile in tiles:
        t_crs, t_lat, t_lon = _read_georef(tile)
        assert t_crs == crs
        assert t_lat == pytest.approx(lat, abs=1e-6)
        assert t_lon == pytest.approx(lon, abs=1e-6)

    m_crs, m_lat, m_lon = _read_georef(out_master)
    assert m_crs == crs
    assert m_lat is not None and m_lon is not None
    # Master center is recomputed from tile union; keep it close to source scene center.
    assert m_lat == pytest.approx(lat, abs=0.05)
    assert m_lon == pytest.approx(lon, abs=0.05)

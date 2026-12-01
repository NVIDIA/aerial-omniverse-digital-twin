# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``include_elevation`` is the switch; ``ground_source`` only picks the DEM.

A GML request with ``include_elevation: false`` must produce a flat scene,
and asking for a DEM provider while disabling elevation is rejected up
front. Offline: the fixture has no TINRelief and the DEM importers are
stubbed.
"""

from __future__ import annotations

import pathlib

import pytest

import aodt_py.jobs.gml as gml_job
from aodt_py.jobs.registry import validate_job_config
from aodt_py.sim_ctrl_interface.gis_yaml_parser import parse_gis_prepare_map_request
from aodt_py.sim_ctrl_interface.map_generator import job_config_from_request

FIXTURE = pathlib.Path(__file__).parent / "gml_src" / "synthetic_utm19s.gml"


class _PipelineReached(Exception):
    """Raised by the stubbed pipeline tail to stop before the heavy export."""


@pytest.fixture
def stubbed_job(monkeypatch, tmp_path):
    """Stub the DEM importers and the pipeline tail; return the recorded calls."""
    calls: dict[str, object] = {"dem": [], "scene": None}

    def _record(name):
        def _fake(scene, config, bounds):
            calls["dem"].append(name)
        return _fake

    def _stop(scene, config, output, **kwargs):
        calls["scene"] = scene
        raise _PipelineReached()

    monkeypatch.setattr(gml_job, "_import_terrarium_terrain", _record("terrarium"))
    monkeypatch.setattr(gml_job, "_import_srtm_terrain", _record("srtm"))
    monkeypatch.setattr(gml_job, "run_pipeline", _stop)

    def _run(**overrides):
        config = {
            "job": "gml",
            "input_files": [str(FIXTURE)],
            "output": str(tmp_path / "scene.usd"),
            "vegetation_source": "geojson",
            **overrides,
        }
        with pytest.raises(_PipelineReached):
            gml_job.run(config)
        return calls

    return _run


def _gml_request_yaml(include_elevation: bool, ground_source: str | None = None) -> str:
    extra = f"\n  ground_source: {ground_source}" if ground_source else ""
    return (
        "task_type: gml\n"
        "request_id: t\n"
        "s3_config: {bucket: b, folder_key: maps/t, endpoint_url: http://s3:9000}\n"
        "gml_task:\n"
        "  input_files: [a.gml]\n"
        f"  include_elevation: {str(include_elevation).lower()}{extra}\n"
    )


def test_prepare_map_request_without_elevation_sends_no_ground_source():
    """The sim-ctrl schema default must not smuggle a DEM provider into the job."""
    request = parse_gis_prepare_map_request(_gml_request_yaml(include_elevation=False))
    _, config = job_config_from_request(request)
    assert config["include_elevation"] is False
    assert "ground_source" not in config


def test_prepare_map_request_rejects_dem_provider_without_elevation():
    with pytest.raises(ValueError, match="requires include_elevation=true"):
        parse_gis_prepare_map_request(
            _gml_request_yaml(include_elevation=False, ground_source="terrarium")
        )


def test_validate_rejects_dem_provider_with_elevation_disabled():
    errors = validate_job_config({
        "job": "gml",
        "input_files": ["a.gml"],
        "output": "x.usd",
        "include_elevation": False,
        "ground_source": "srtm",
    })
    assert any("requires include_elevation=true" in e for e in errors)


def test_include_elevation_false_stays_flat(stubbed_job):
    calls = stubbed_job(include_elevation=False)
    assert calls["dem"] == []
    assert calls["scene"].terrain is None, "no terrain: normalize() synthesizes a flat ground"


def test_include_elevation_true_without_tinrelief_falls_back_to_terrarium(stubbed_job):
    calls = stubbed_job(include_elevation=True)
    assert calls["dem"] == ["terrarium"]


def test_explicit_ground_source_with_elevation_is_used(stubbed_job):
    calls = stubbed_job(include_elevation=True, ground_source="srtm")
    assert calls["dem"] == ["srtm"]


def test_omitted_include_elevation_keeps_explicit_ground_source(stubbed_job):
    """CLI semantics: ``--ground_source`` alone still fetches that DEM.

    Only an explicit ``include_elevation: false`` conflicts with a DEM
    provider (and is rejected by validation); an omitted flag must not drop
    the provider the caller asked for.
    """
    calls = stubbed_job(ground_source="terrarium")
    assert calls["dem"] == ["terrarium"]

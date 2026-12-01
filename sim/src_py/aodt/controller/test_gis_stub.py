# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for gis_stub default Temporal host resolution."""

import importlib
from pytest import MonkeyPatch
from aodt.controller import gis_stub
from aodt.controller.gis_models import GMLTask, OSMTask, TaskType


def test_default_temporal_host_uses_env(monkeypatch: MonkeyPatch) -> None:
    """Test that the default Temporal host is used when the environment variable is set."""
    monkeypatch.setenv("TEMPORAL_HOST", "temporal:7233")
    reloaded = importlib.reload(gis_stub)
    assert reloaded.DEFAULT_TEMPORAL_HOST == "temporal:7233"


def test_default_temporal_host_falls_back_to_localhost(
    monkeypatch: MonkeyPatch,
) -> None:
    """Test that the default Temporal host is used when the environment variable is not set."""
    monkeypatch.delenv("TEMPORAL_HOST", raising=False)
    reloaded = importlib.reload(gis_stub)
    assert reloaded.DEFAULT_TEMPORAL_HOST == "localhost:7233"


def test_timeout_uses_gis_timeout_seconds_env(monkeypatch: MonkeyPatch) -> None:
    """Stub wait timeout must follow GIS_TIMEOUT_SECONDS like the gRPC handler."""
    monkeypatch.setenv("GIS_TIMEOUT_SECONDS", "1200")
    reloaded = importlib.reload(gis_stub)
    assert reloaded.TIMEOUT_SECONDS == 1200.0


def test_timeout_falls_back_to_one_hour(monkeypatch: MonkeyPatch) -> None:
    """Stub wait timeout defaults to one hour when GIS_TIMEOUT_SECONDS is unset."""
    monkeypatch.delenv("GIS_TIMEOUT_SECONDS", raising=False)
    reloaded = importlib.reload(gis_stub)
    assert reloaded.TIMEOUT_SECONDS == 3600.0


def _assert_gis_basetask_defaults(task: OSMTask | GMLTask) -> None:
    """Lock the smoke-test payload to GIS sim_ctrl_interface.models.BaseTask."""
    assert task.ground_source == "terrarium"
    assert task.vegetation_source == "procedural"
    assert task.vegetation_density == 50.0
    assert task.vegetation_scale_min == 0.8
    assert task.vegetation_scale_max == 1.2
    assert task.cesium3dtiles_b3dm is False
    assert task.cesium3dtiles_draco is True
    assert task.cesium3dtiles_gzip is True
    assert task.cesium3dtiles_chunk_size is None
    assert task.cesium3dtiles_veg_instanced is True
    assert task.rough is True
    assert task.include_elevation is True
    assert task.disable_interiors is False
    assert task.disable_mobility is True


def test_build_task_osm_matches_gis_basetask_defaults() -> None:
    """OSM smoke-test task uses GIS BaseTask defaults and the Seattle bbox."""
    task = gis_stub._build_task(TaskType.OSM)  # pylint: disable=protected-access
    _assert_gis_basetask_defaults(task)
    assert isinstance(task, OSMTask)
    assert task.coords == (-122.33, 47.61, -122.32, 47.62)


def test_build_task_gml_matches_gis_basetask_defaults() -> None:
    """GML smoke-test task uses GIS BaseTask defaults and EPSG 6697."""
    task = gis_stub._build_task(TaskType.GML)  # pylint: disable=protected-access
    _assert_gis_basetask_defaults(task)
    assert isinstance(task, GMLTask)
    assert task.epsg_in == "6697"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the per-feature properties of the vegetation GeoJSON export."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from aodt_py.exporters.vegetation_geojson_exporter import export_vegetation_geojson


def _scene(*, scales=None, orientations=None):
    """Minimal stand-in for a SceneBuilder holding two vegetation instances."""
    veg = SimpleNamespace(
        is_empty=False,
        count=2,
        positions_local=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        positions_geo=np.array([[10.0, 20.0], [10.001, 20.001]]),
        scales=scales,
        orientations=orientations,
        global_surface_hash=None,
        prototype=None,
        object_type="vegetation",
    )
    return SimpleNamespace(vegetation=veg, frame=None, meters_per_unit=0.01)


def _export(tmp_path, scene):
    path = tmp_path / "vegetation.geojson"
    export_vegetation_geojson(scene, str(path))
    return [f["properties"] for f in json.loads(path.read_text())["features"]]


def test_missing_orientations_and_scales_get_identity_defaults(tmp_path):
    props = _export(tmp_path, _scene())
    for p in props:
        assert p["orientation"] == 0.0
        assert p["scale_3d"] == [1.0, 1.0, 1.0]


def test_present_orientations_and_scales_are_written(tmp_path):
    scales = np.array([[2.0, 2.0, 3.0], [0.5, 0.5, 0.5]])
    props = _export(
        tmp_path, _scene(scales=scales, orientations=np.array([45.0, 270.0])),
    )
    assert [p["orientation"] for p in props] == [45.0, 270.0]
    assert [p["scale_3d"] for p in props] == [[2.0, 2.0, 3.0], [0.5, 0.5, 0.5]]


def test_non_finite_orientations_become_zero(tmp_path):
    props = _export(
        tmp_path, _scene(orientations=np.array([np.nan, np.inf])),
    )
    assert [p["orientation"] for p in props] == [0.0, 0.0]


def test_non_finite_scales_become_identity(tmp_path):
    scales = np.array([[2.0, np.nan, 2.0], [np.inf, 1.0, 1.0]])
    props = _export(tmp_path, _scene(scales=scales))
    assert [p["scale_3d"] for p in props] == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_scales_shorter_than_instances_default_the_rest(tmp_path):
    props = _export(tmp_path, _scene(scales=np.array([[2.0, 2.0, 3.0]])))
    assert [p["scale_3d"] for p in props] == [[2.0, 2.0, 3.0], [1.0, 1.0, 1.0]]


def test_orientations_shorter_than_instances_default_the_rest(tmp_path):
    props = _export(tmp_path, _scene(orientations=np.array([90.0])))
    assert [p["orientation"] for p in props] == [90.0, 0.0]


@pytest.mark.parametrize(
    "key",
    ["x", "y", "z", "scale_3d", "elevation_meters", "orientation", "prototype_prim"],
)
def test_every_feature_has_keys_required_by_the_simulator(tmp_path, key):
    for p in _export(tmp_path, _scene()):
        assert key in p

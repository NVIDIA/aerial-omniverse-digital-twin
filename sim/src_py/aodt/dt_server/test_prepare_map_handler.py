# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for prepare_map_handler Temporal host resolution."""

# pylint: disable=protected-access

import importlib

import pytest
from omegaconf import MISSING

from aodt.controller.gis_models import TerraformConfig as GisTerraformConfig
from aodt.dt_server import prepare_map_handler

# service_pb2 is generated at build time; skip mapping tests if absent.
try:
    from aodt.dt_server.service_pb2 import PrepareMapRequest

    _PROTO_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PROTO_AVAILABLE = False


def test_prepare_map_handler_temporal_host_uses_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use TEMPORAL_HOST when it is set."""
    monkeypatch.setenv("TEMPORAL_HOST", "temporal:7233")
    reloaded = importlib.reload(prepare_map_handler)
    assert reloaded.TEMPORAL_HOST == "temporal:7233"


def test_prepare_map_handler_temporal_host_falls_back_to_localhost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fall back to localhost when TEMPORAL_HOST is unset."""
    monkeypatch.delenv("TEMPORAL_HOST", raising=False)
    reloaded = importlib.reload(prepare_map_handler)
    assert reloaded.TEMPORAL_HOST == "localhost:7233"


pytestmark_proto = pytest.mark.skipif(
    not _PROTO_AVAILABLE,
    reason="service_pb2 not generated; run generate_proto.py",
)


def _make_osm_request_proto(
    *,
    with_terraform: bool,
    terraform_overrides: dict[str, object] | None = None,
) -> PrepareMapRequest:
    """Build an OSM PrepareMapRequest proto with optional terraform overrides."""
    req = PrepareMapRequest()
    req.task_type = "osm"
    req.request_id = "test-001"
    req.osm_task.output_folder_key = "out/maps"
    req.osm_task.min_lon = 0.0
    req.osm_task.min_lat = 0.0
    req.osm_task.max_lon = 1.0
    req.osm_task.max_lat = 1.0
    req.osm_task.include_elevation = True
    req.osm_task.vegetation_source = "procedural"
    req.osm_task.vegetation_density = 40.0
    req.osm_task.vegetation_scale_min = 0.8
    req.osm_task.vegetation_scale_max = 1.2
    req.osm_task.cesium3dtiles_veg_instanced = True
    if with_terraform:
        tf = req.osm_task.terraform_config
        for key, value in (terraform_overrides or {}).items():
            setattr(tf, key, value)
    return req


@pytestmark_proto
def test_proto_to_gis_base_task_omits_terraform_config_when_unset() -> None:
    """Without a terraform_config in the proto, the broker leaves it None."""
    req = _make_osm_request_proto(with_terraform=False)
    base = prepare_map_handler._proto_to_gis_base_task(req, "osm_task")
    assert base.terraform_config is None


@pytestmark_proto
def test_proto_to_gis_base_task_forwards_terraform_overrides() -> None:
    """Client-set terraform fields are forwarded; unset fields stay MISSING."""
    overrides = {
        "terraform": True,
        "pad_radius": 12.0,
        "terraform_smooth_iters": 16,
        "building_base_method": "average",
        "adaptive_bands": True,
        "near_radius": 2.5,
    }
    req = _make_osm_request_proto(with_terraform=True, terraform_overrides=overrides)
    base = prepare_map_handler._proto_to_gis_base_task(req, "osm_task")

    assert base.terraform_config is not None
    tf = base.terraform_config
    assert tf.terraform is True
    assert tf.pad_radius == 12.0
    assert tf.terraform_smooth_iters == 16
    assert tf.building_base_method == "average"
    assert tf.adaptive_bands is True
    assert tf.near_radius == 2.5
    assert tf.pre_smooth_iters is MISSING
    assert tf.terraform_smooth is MISSING
    assert tf.far_tessellation_threshold is MISSING


@pytestmark_proto
def test_proto_to_gis_base_task_rejects_invalid_building_base_method() -> None:
    """An unrecognized building_base_method must raise during dataclass build."""
    req = _make_osm_request_proto(
        with_terraform=True,
        terraform_overrides={"building_base_method": "median"},
    )
    with pytest.raises(ValueError, match="Invalid base task field assignment"):
        prepare_map_handler._proto_to_gis_base_task(req, "osm_task")


@pytestmark_proto
def test_build_prepare_map_request_preserves_terraform_dataclass_type() -> None:
    """terraform_config must remain a TerraformConfig instance after splatting BaseTask fields."""
    req = _make_osm_request_proto(
        with_terraform=True,
        terraform_overrides={"terraform": True, "pad_radius": 9.5},
    )
    prepare_req = prepare_map_handler._build_prepare_map_request(req)
    assert prepare_req.osm_task is not None
    assert isinstance(prepare_req.osm_task.terraform_config, GisTerraformConfig)
    assert prepare_req.osm_task.terraform_config.pad_radius == 9.5


_CESIUM_OPTIONAL_FLAGS = (
    "cesium3dtiles_b3dm",
    "cesium3dtiles_draco",
    "cesium3dtiles_gzip",
)


@pytestmark_proto
@pytest.mark.parametrize("field", _CESIUM_OPTIONAL_FLAGS)
def test_optional_cesium_flag_omitted_passes_missing(field: str) -> None:
    """When the client omits an optional cesium flag the broker must forward MISSING."""
    req = _make_osm_request_proto(with_terraform=False)
    base = prepare_map_handler._proto_to_gis_base_task(req, "osm_task")
    assert getattr(base, field) is MISSING


@pytestmark_proto
def test_proto_to_gis_base_task_accepts_srtm_ground_source() -> None:
    """Forward srtm as ground_source when the client sets it on the proto."""
    req = _make_osm_request_proto(with_terraform=False)
    req.osm_task.ground_source = "srtm"
    base = prepare_map_handler._proto_to_gis_base_task(req, "osm_task")
    assert base.ground_source == "srtm"


@pytestmark_proto
def test_proto_to_gis_base_task_omits_terrain_clip_margin_when_unset() -> None:
    """Without terrain_clip_margin in the proto, the broker leaves it None."""
    req = _make_osm_request_proto(with_terraform=False)
    base = prepare_map_handler._proto_to_gis_base_task(req, "osm_task")
    assert base.terrain_clip_margin is None


@pytestmark_proto
def test_proto_to_gis_base_task_forwards_terrain_clip_margin() -> None:
    """Client-set terrain_clip_margin must reach the dataclass unchanged."""
    req = _make_osm_request_proto(with_terraform=False)
    req.osm_task.terrain_clip_margin = 150.0
    base = prepare_map_handler._proto_to_gis_base_task(req, "osm_task")
    assert base.terrain_clip_margin == 150.0


@pytestmark_proto
def test_proto_to_gis_base_task_rejects_negative_terrain_clip_margin() -> None:
    """Negative terrain_clip_margin must raise during dataclass build."""
    req = _make_osm_request_proto(with_terraform=False)
    req.osm_task.terrain_clip_margin = -10.0
    with pytest.raises(ValueError, match="Invalid base task field assignment"):
        prepare_map_handler._proto_to_gis_base_task(req, "osm_task")


@pytestmark_proto
@pytest.mark.parametrize("field", _CESIUM_OPTIONAL_FLAGS)
@pytest.mark.parametrize("value", (True, False))
def test_optional_cesium_flag_set_is_preserved(field: str, value: bool) -> None:
    """Explicit client values (True or False) must reach the dataclass unchanged."""
    req = _make_osm_request_proto(with_terraform=False)
    setattr(req.osm_task, field, value)
    base = prepare_map_handler._proto_to_gis_base_task(req, "osm_task")
    assert getattr(base, field) is value


@pytestmark_proto
@pytest.mark.parametrize("value", (True, False))
def test_optional_disable_mobility_set_is_preserved(value: bool) -> None:
    """Explicit disable_mobility must reach the dataclass unchanged."""
    req = _make_osm_request_proto(with_terraform=False)
    req.osm_task.disable_mobility = value
    base = prepare_map_handler._proto_to_gis_base_task(req, "osm_task")
    assert base.disable_mobility is value


@pytestmark_proto
def test_optional_disable_mobility_omitted_passes_missing() -> None:
    """Unset disable_mobility must stay MISSING so GIS defaults to True."""
    req = _make_osm_request_proto(with_terraform=False)
    base = prepare_map_handler._proto_to_gis_base_task(req, "osm_task")
    assert base.disable_mobility is MISSING

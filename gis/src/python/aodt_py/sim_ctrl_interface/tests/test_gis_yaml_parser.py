# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for GIS prepare-map YAML parser."""

from dataclasses import dataclass
import pytest
from aodt_py.sim_ctrl_interface.gis_yaml_parser import parse_gis_prepare_map_request
from aodt_py.sim_ctrl_interface.models import TaskType


# ============ Valid YAML fixtures ============

VALID_GML_YAML = """
task_type: gml
s3_config:
  bucket: "bucket"
  folder_key: "output/maps"
  region: "us-east-1"
request_id: "gml-001"
gml_task:
  input_files:
    - "/data/a.gml"
  epsg_in: "4326"
  include_elevation: true
"""

VALID_OSM_YAML = """
task_type: osm
s3_config:
  bucket: "bucket"
  folder_key: "output/maps"
  region: "us-east-1"
request_id: "osm-001"
osm_task:
  coords: [139.740, 35.660, 139.750, 35.670]
  include_elevation: true
"""


# ============ Valid YAML tests ============

def test_parse_valid_gml_yaml() -> None:
    """Parse a valid GML YAML and check key fields."""
    request = parse_gis_prepare_map_request(VALID_GML_YAML)
    assert request.request_id == "gml-001"
    assert request.task_type == TaskType.GML
    assert request.gml_task is not None
    assert request.gml_task.input_files == ["/data/a.gml"]
    assert request.osm_task is None
    assert request.s3_config.s3_url == "s3://bucket/output/maps"


def test_parse_valid_osm_yaml() -> None:
    """Parse a valid OSM YAML and check key fields."""
    request = parse_gis_prepare_map_request(VALID_OSM_YAML)
    assert request.request_id == "osm-001"
    assert request.task_type == TaskType.OSM
    assert request.osm_task is not None
    assert tuple(request.osm_task.coords) == (139.740, 35.660, 139.750, 35.670)
    assert request.gml_task is None
    assert request.s3_config.s3_url == "s3://bucket/output/maps"


def test_parse_basetask_defaults_match_prepare_map_contract() -> None:
    """Omitted BaseTask fields must match client.h / GIS models.py defaults."""
    request = parse_gis_prepare_map_request(VALID_OSM_YAML)
    assert request.osm_task is not None
    task = request.osm_task
    assert task.ground_source is None
    assert task.vegetation_source == "procedural"
    assert task.cesium3dtiles_b3dm is False
    assert task.cesium3dtiles_draco is True
    assert task.cesium3dtiles_gzip is True
    assert task.disable_interiors is False
    assert task.disable_mobility is True


def test_parse_disable_mobility_false_is_preserved() -> None:
    yaml_str = """
task_type: osm
s3_config:
  bucket: "bucket"
  folder_key: "output/maps"
osm_task:
  coords: [139.740, 35.660, 139.750, 35.670]
  include_elevation: true
  disable_mobility: false
"""
    request = parse_gis_prepare_map_request(yaml_str)
    assert request.osm_task is not None
    assert request.osm_task.disable_mobility is False


def test_parse_terraform_config_block() -> None:
    yaml_str = """
task_type: osm
s3_config:
  bucket: "bucket"
  folder_key: "output/maps"
osm_task:
  coords: [139.740, 35.660, 139.750, 35.670]
  include_elevation: true
  terraform_config:
    terraform: true
    pad_radius: 12.0
    pre_smooth_iters: 4
    building_base_method: "average"
    adaptive_bands: true
    near_radius: 2.5
"""
    request = parse_gis_prepare_map_request(yaml_str)
    assert request.osm_task is not None
    tf = request.osm_task.terraform_config
    assert tf is not None
    assert tf.terraform is True
    assert tf.pad_radius == 12.0
    assert tf.pre_smooth_iters == 4
    assert tf.building_base_method == "average"
    assert tf.adaptive_bands is True
    assert tf.near_radius == 2.5
    assert tf.terraform_smooth is True
    assert tf.terraform_smooth_iters == 8


def test_parse_terrain_clip_margin() -> None:
    yaml_str = """
task_type: gml
s3_config:
  bucket: "bucket"
  folder_key: "output/maps"
gml_task:
  input_files:
    - "/data/a.gml"
  epsg_in: "4326"
  include_elevation: true
  terrain_clip_margin: 150.0
"""
    request = parse_gis_prepare_map_request(yaml_str)
    assert request.gml_task is not None
    assert request.gml_task.terrain_clip_margin == 150.0


def test_parse_omits_terrain_clip_margin_by_default() -> None:
    request = parse_gis_prepare_map_request(VALID_OSM_YAML)
    assert request.osm_task is not None
    assert request.osm_task.terrain_clip_margin is None


def test_parse_rejects_negative_terrain_clip_margin() -> None:
    yaml_str = """
task_type: osm
s3_config:
  bucket: "bucket"
  folder_key: "output/maps"
osm_task:
  coords: [139.740, 35.660, 139.750, 35.670]
  include_elevation: true
  terrain_clip_margin: -10.0
"""
    with pytest.raises(ValueError, match="terrain_clip_margin must be non-negative"):
        parse_gis_prepare_map_request(yaml_str)


def test_parse_omits_terraform_config_by_default() -> None:
    yaml_str = """
task_type: osm
s3_config:
  bucket: "bucket"
  folder_key: "output/maps"
osm_task:
  coords: [139.740, 35.660, 139.750, 35.670]
  include_elevation: true
"""
    request = parse_gis_prepare_map_request(yaml_str)
    assert request.osm_task is not None
    assert request.osm_task.terraform_config is None


def test_parse_default_request_id() -> None:
    """Default request_id to 'unknown' when not specified."""
    yaml_str = """
task_type: osm
s3_config:
  bucket: "bucket"
  folder_key: "output/maps"
osm_task:
  coords: [139.740, 35.660, 139.750, 35.670]
  include_elevation: true
"""
    request = parse_gis_prepare_map_request(yaml_str)
    assert request.request_id == "unknown"


# ============ Invalid YAML tests (parametrized) ============

@dataclass
class InvalidYamlCase:
    """Test case for YAML inputs that should be rejected."""

    name: str
    yaml_str: str
    match: str


TEST_CASES_INVALID_YAML: list[InvalidYamlCase] = [
    InvalidYamlCase(
        name="malformed_syntax",
        yaml_str="{{{{not valid yaml at all",
        match="Malformed YAML",
    ),
    InvalidYamlCase(
        name="empty_yaml",
        yaml_str="",
        match="must not be empty",
    ),
    InvalidYamlCase(
        name="non_mapping_top_level",
        yaml_str="- a\n- b\n",
        match="must be a mapping at top level",
    ),
    InvalidYamlCase(
        name="invalid_task_type",
        yaml_str=(
            "task_type: invalid\n"
            "s3_config:\n"
            "  bucket: 'bucket'\n"
            "  folder_key: 'output/maps'\n"
            "osm_task:\n"
            "  coords: [139.740, 35.660, 139.750, 35.670]\n"
        ),
        match="Invalid GIS request schema",
    ),
    InvalidYamlCase(
        name="missing_required_s3_bucket",
        yaml_str=(
            "task_type: osm\n"
            "s3_config:\n"
            "  folder_key: 'output/maps'\n"
            "osm_task:\n"
            "  coords: [139.740, 35.660, 139.750, 35.670]\n"
        ),
        match="Invalid GIS request schema",
    ),
    InvalidYamlCase(
        name="missing_task_for_selected_type",
        yaml_str=(
            "task_type: osm\n"
            "s3_config:\n"
            "  bucket: 'bucket'\n"
            "  folder_key: 'output/maps'\n"
            "gml_task:\n"
            "  input_files:\n"
            "    - '/data/a.gml'\n"
            "  epsg_in: '4326'\n"
            "  include_elevation: true\n"
        ),
        match="osm_task must be provided",
    ),
    InvalidYamlCase(
        name="both_tasks_present",
        yaml_str=(
            "task_type: gml\n"
            "s3_config:\n"
            "  bucket: 'bucket'\n"
            "  folder_key: 'output/maps'\n"
            "osm_task:\n"
            "  coords: [139.740, 35.660, 139.750, 35.670]\n"
            "  include_elevation: true\n"
            "gml_task:\n"
            "  input_files:\n"
            "    - '/data/a.gml'\n"
            "  epsg_in: '4326'\n"
            "  include_elevation: true\n"
        ),
        match=r"osm_task must not be provided when task_type is 'gml'",
    ),
    InvalidYamlCase(
        name="wrong_task_for_type",
        yaml_str=(
            "task_type: gml\n"
            "s3_config:\n"
            "  bucket: 'bucket'\n"
            "  folder_key: 'output/maps'\n"
            "osm_task:\n"
            "  coords: [139.740, 35.660, 139.750, 35.670]\n"
            "  include_elevation: true\n"
        ),
        match=r"osm_task must not be provided when task_type is 'gml'",
    ),
    InvalidYamlCase(
        name="coords_out_of_range_and_reversed",
        yaml_str=(
            "task_type: osm\n"
            "s3_config:\n"
            "  bucket: 'bucket'\n"
            "  folder_key: 'output/maps'\n"
            "osm_task:\n"
            "  coords: [200, 95, 190, 96]\n"
            "  include_elevation: true\n"
        ),
        match="Job config validation failed",
    ),
    InvalidYamlCase(
        name="negative_vegetation_density",
        yaml_str=(
            "task_type: osm\n"
            "s3_config:\n"
            "  bucket: 'bucket'\n"
            "  folder_key: 'output/maps'\n"
            "osm_task:\n"
            "  coords: [139.740, 35.660, 139.750, 35.670]\n"
            "  include_elevation: true\n"
            "  vegetation_density: -1\n"
        ),
        match="vegetation_density",
    ),
]


@pytest.mark.parametrize(
    "test_case",
    TEST_CASES_INVALID_YAML,
    ids=[tc.name for tc in TEST_CASES_INVALID_YAML],
)
def test_parse_rejects_invalid_yaml(test_case: InvalidYamlCase) -> None:
    """Parser rejects invalid YAML inputs with descriptive ValueError."""
    with pytest.raises(ValueError, match=test_case.match):
        parse_gis_prepare_map_request(test_case.yaml_str)


def test_cli_and_service_reject_the_same_bad_osm_fields() -> None:
    """CLI validate_job_config and the service parser report the same defects."""
    from aodt_py.cli_aodt_job import _validate

    coords = [200, 95, 190, 96]
    cli_errors = _validate(
        {
            "job": "osm",
            "output": "/tmp/x.usd",
            "coords": coords,
            "vegetation_density": -1,
            "include_elevation": True,
        }
    )
    yaml_str = """
task_type: osm
s3_config:
  bucket: "bucket"
  folder_key: "output/maps"
osm_task:
  coords: [200, 95, 190, 96]
  include_elevation: true
  vegetation_density: -1
"""
    with pytest.raises(ValueError) as exc:
        parse_gis_prepare_map_request(yaml_str)
    msg = str(exc.value)
    assert any("minLon" in e for e in cli_errors)
    assert "minLon" in msg
    assert any("latitude" in e for e in cli_errors)
    assert "latitude" in msg
    assert any("longitude" in e for e in cli_errors)
    assert "longitude" in msg
    assert any("vegetation_density" in e for e in cli_errors)
    assert "vegetation_density" in msg
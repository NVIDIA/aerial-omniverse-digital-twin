# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse GIS prepare-map YAML into structured request dataclasses."""

from typing import Any, cast
from dataclasses import replace
from pathlib import Path
import yaml
from omegaconf import OmegaConf
from aodt_py.jobs.registry import require_valid_job_config
from aodt_py.sim_ctrl_interface.map_generator import job_config_from_request
from aodt_py.sim_ctrl_interface.models import GisPrepareMapRequest, TaskType


def _validate_gis_request(gis_request: GisPrepareMapRequest) -> None:
    """Validate cross-field constraints not enforced by OmegaConf types."""
    match gis_request.task_type:
        case TaskType.OSM:
            if gis_request.osm_task is None:
                raise ValueError("osm_task must be provided when task_type is 'osm'")
            if gis_request.gml_task is not None:
                raise ValueError("gml_task must not be provided when task_type is 'osm'")
        case TaskType.GML:
            if gis_request.osm_task is not None:
                raise ValueError("osm_task must not be provided when task_type is 'gml'")
            if gis_request.gml_task is None:
                raise ValueError("gml_task must be provided when task_type is 'gml'")


def parse_gis_prepare_map_request(gis_request_yaml_str: str) -> GisPrepareMapRequest:
    """Parse GIS YAML string into ``GisPrepareMapRequest``.

    Raises:
        ValueError: If YAML is malformed or fails schema validation.
    """
    try:
        yaml_obj: Any = yaml.safe_load(gis_request_yaml_str)
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed YAML: {exc}") from exc

    if yaml_obj is None:
        raise ValueError("GIS request YAML must not be empty")
    if not isinstance(yaml_obj, dict):
        raise ValueError(
            "GIS request YAML must be a mapping at top level, "
            f"got {type(yaml_obj).__name__}"
        )

    # OmegaConf matches enum values by member name (uppercase), so normalise task_type.
    if isinstance(yaml_obj.get("task_type"), str):
        yaml_obj["task_type"] = yaml_obj["task_type"].upper()

    try:
        schema = OmegaConf.structured(GisPrepareMapRequest)
        merged_conf = OmegaConf.merge(schema, OmegaConf.create(yaml_obj))
        gis_request = cast(GisPrepareMapRequest, OmegaConf.to_object(merged_conf))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        raise ValueError(f"Invalid GIS request schema: {exc}") from exc

    _validate_gis_request(gis_request)
    _, job_config = job_config_from_request(gis_request)
    require_valid_job_config(job_config)
    return gis_request


def _sanitize_request_for_upload(
    request: GisPrepareMapRequest,
) -> GisPrepareMapRequest:
    """Return a request copy safe to persist as an output sidecar."""
    safe_s3_config = replace(
        request.s3_config,
        access_key="Hidden for security",
        secret_key="Hidden for security",
    )
    return replace(request, s3_config=safe_s3_config)


def write_gis_request_yaml_for_upload(
    request: GisPrepareMapRequest,
    output_path: Path,
) -> None:
    """Write sanitized parsed request YAML for upload with generated outputs."""
    safe_request = _sanitize_request_for_upload(request)
    yaml_text = OmegaConf.to_yaml(OmegaConf.structured(safe_request))
    output_path.write_text(yaml_text, encoding="utf-8")

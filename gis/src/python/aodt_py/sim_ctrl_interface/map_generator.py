# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin adapter: converts GisPrepareMapRequest into job runner calls.

Delegates to ``aodt_py.jobs.gml.run()`` or ``aodt_py.jobs.osm.run()``
based on task type.  ValueError from jobs propagates as-is (business
error); all other exceptions are wrapped in RuntimeError (infra error).
"""

import logging
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from aodt_py.cli_aodt_job import _resolve_dir_layout
from aodt_py.jobs.gml import run as run_gml_job
from aodt_py.jobs.osm import run as run_osm_job
from aodt_py.jobs.registry import require_valid_job_config
from aodt_py.sim_ctrl_interface.models import GisPrepareMapRequest, TaskType

_PLACEHOLDER_OUTPUT = "placeholder.usd"


def job_config_from_request(
    request: GisPrepareMapRequest,
    output_path: Path | None = None,
) -> tuple[Callable[[dict[str, Any]], None], dict[str, Any]]:
    """Flatten *request* into the same job-config dict the CLI validates.

    When *output_path* is set, ``--dir`` layout is applied (creates output
    dirs).  Otherwise a placeholder ``output`` is inserted so the shared
    schema can run before downloads or generation.
    """
    match request.task_type:
        case TaskType.OSM:
            if request.osm_task is None:
                raise RuntimeError("task_type is 'osm' but osm_task is missing")
            raw = asdict(request.osm_task)
            job = run_osm_job
            job_name = "osm"
        case TaskType.GML:
            if request.gml_task is None:
                raise RuntimeError("task_type is 'gml' but gml_task is missing")
            raw = asdict(request.gml_task)
            job = run_gml_job
            job_name = "gml"
        case _:
            raise RuntimeError(f"Invalid task type: {request.task_type}")

    terraform_cfg = raw.pop("terraform_config", None)
    config = {k: v for k, v in raw.items() if v is not None}
    if terraform_cfg is not None:
        config.update({k: v for k, v in terraform_cfg.items() if v is not None})
    if isinstance(config.get("coords"), tuple):
        config["coords"] = list(config["coords"])
    config["job"] = job_name
    if output_path is not None:
        config["dir"] = str(output_path)
        _resolve_dir_layout(config)
    else:
        config.setdefault("output", _PLACEHOLDER_OUTPUT)
    return job, config


def generate_usd_map(request: GisPrepareMapRequest, output_path: Path) -> None:
    """Generate a USD map file for an OSM or GML task.

    Args:
        request: Parsed map-preparation request.
        output_path: Local path to the output USD file.

    Raises:
        ValueError: If the flattened job config fails CLI-equivalent validation.
        RuntimeError: If generation fails for a non-validation reason.
    """
    try:
        job, config = job_config_from_request(request, output_path)
        require_valid_job_config(config)
        job(config)

    except ValueError:
        raise  # Business error — let activity handle as GISResult(success=False)
    except Exception as exc:
        logging.error(
            "USD generation failed for request '%s': %s",
            request.request_id,
            exc,
        )
        raise RuntimeError(f"USD generation failed: {exc}") from exc

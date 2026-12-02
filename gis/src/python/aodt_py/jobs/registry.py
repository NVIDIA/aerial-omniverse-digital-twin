# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from . import gml, osm, usd

VALID_JOB_TYPES = ("osm", "gml", "usd")

_JOB_HANDLERS = {
    "osm": osm,
    "gml": gml,
    "usd": usd,
}


def validate_job_config(config: dict[str, Any]) -> list[str]:
    """Dispatch config validation to the osm, gml, or usd handler for ``config['job']``."""
    if "job" not in config:
        return ["Missing required field: 'job'"]

    job = config["job"]
    if job not in VALID_JOB_TYPES:
        return [f"'job' must be one of {VALID_JOB_TYPES}, got '{job}'"]

    return _JOB_HANDLERS[job].validate(config)


def require_valid_job_config(config: dict[str, Any]) -> None:
    """Raise ``ValueError`` listing all validation errors, or return if valid."""
    errors = validate_job_config(config)
    if errors:
        raise ValueError(
            "Job config validation failed with "
            f"{len(errors)} error(s):\n" + "\n".join(f"  {e}" for e in errors)
        )


def run_job(config: dict[str, Any]) -> None:
    """Validate *config*, then dispatch to the osm, gml, or usd handler."""
    require_valid_job_config(config)
    job = config["job"]
    _JOB_HANDLERS[job].run(config)


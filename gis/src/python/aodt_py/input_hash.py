# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable fingerprint of a job's inputs (params + source bytes).

The hash is an *intent* fingerprint — same source files + same job parameters
produce the same digest, regardless of run order, working directory, or
absolute paths. Library / environment versions are deliberately excluded; see
``code_version.py``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

INPUT_HASH_RECIPE = "v1"
HASH_ALGO = "sha256"

_DROP_KEYS: frozenset[str] = frozenset({
    "job",
    "output",
    "dir",
    "tiledusd_output",
    "cesium3dtiles_output",
    "quantizedmesh_output",
    "vegetation_geojson_output",
    "cesium3dtiles_mago_jar",
    "debug",
    "osm_file",
    "terrain_geotiff_path",
    "vegetation_file",
})

_FILE_LIST_KEYS: frozenset[str] = frozenset({"input_files", "files"})

_CRS_KEYS: frozenset[str] = frozenset({"epsg_in", "epsg_out", "terrain_epsg", "crs"})


def canonicalize_params(job: str, config: dict[str, Any]) -> dict[str, Any]:
    """Return a normalized, hash-stable copy of *config* for *job*."""
    from .crs import normalize_crs
    from .jobs.common import (
        EXPORT_PARAMS,
        HARMONIZE_PARAMS,
        MOBILITY_PARAMS,
        PIPELINE_PARAMS,
        TERRAIN_SOURCE_PARAMS,
        resolve_params,
    )

    merged: dict[str, Any] = {}
    for registry in (
        HARMONIZE_PARAMS,
        MOBILITY_PARAMS,
        PIPELINE_PARAMS,
        TERRAIN_SOURCE_PARAMS,
        EXPORT_PARAMS,
    ):
        merged.update(resolve_params(config, registry))
    for k, v in config.items():
        if k not in merged:
            merged[k] = v

    out: dict[str, Any] = {}
    for k, v in merged.items():
        if k in _DROP_KEYS or v is None:
            continue
        if k in _FILE_LIST_KEYS and isinstance(v, list):
            out[k] = sorted(Path(p).name for p in v)
            continue
        if k in _CRS_KEYS:
            try:
                out[k] = normalize_crs(v, name=k)
            except (TypeError, ValueError):
                out[k] = str(v)
            continue
        if k == "export_formats" and isinstance(v, list):
            out[k] = sorted(str(x).lower() for x in v)
            continue
        if k == "coords" and isinstance(v, (list, tuple)):
            out[k] = [float(c) for c in v]
            continue
        if k == "s2_interest_wgs84" and isinstance(v, (list, tuple)):
            out[k] = [float(c) for c in v]
            continue
        if k == "s2_cell_ids" and isinstance(v, (list, tuple)):
            out[k] = sorted(int(c) for c in v)
            continue
        out[k] = v
    return out


def _canonical_sources(sources: Any) -> list[dict]:
    """Return sources as dicts sorted by role, name, and sha256."""
    if hasattr(sources, "to_list"):
        return sources.to_list()
    items = list(sources) if not isinstance(sources, list) else list(sources)
    return sorted(
        (dict(e) for e in items),
        key=lambda e: (e.get("role", ""), e.get("name", ""), e.get("sha256", "")),
    )


def compute_input_hash(
    job: str,
    config: dict[str, Any],
    sources: Any,
) -> tuple[str, dict]:
    """Compute the input-hash digest and return ``(digest, manifest)``."""
    params = canonicalize_params(job, config)
    src_list = _canonical_sources(sources)
    manifest = {
        "recipe": INPUT_HASH_RECIPE,
        "algo": HASH_ALGO,
        "job": str(job),
        "params": params,
        "sources": src_list,
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest, manifest


def write_manifest_sidecar(usd_path: str | Path, manifest: dict) -> Path:
    """Write *manifest* as ``<usd-stem>_input_manifest.json`` next to *usd_path*."""
    p = Path(usd_path)
    out = p.parent / f"{p.stem}_input_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return out

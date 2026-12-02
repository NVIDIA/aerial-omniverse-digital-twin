# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation utilities for quantized-mesh terrain outputs."""

from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path


def validate_terrain_header(filepath: Path) -> tuple[bool, str]:
    """Return ``(ok, message)`` after checking a quantized-mesh tile header."""
    try:
        try:
            with gzip.open(filepath, "rb") as f:
                header = f.read(88)
        except gzip.BadGzipFile:
            with open(filepath, "rb") as f:
                header = f.read(88)

        if len(header) < 88:
            return False, f"Header too small: {len(header)} bytes"

        center_x = struct.unpack("<d", header[0:8])[0]
        center_y = struct.unpack("<d", header[8:16])[0]
        center_z = struct.unpack("<d", header[16:24])[0]
        min_height = struct.unpack("<f", header[24:28])[0]
        max_height = struct.unpack("<f", header[28:32])[0]
        sphere_radius = struct.unpack("<d", header[56:64])[0]

        mag = math.sqrt(center_x**2 + center_y**2 + center_z**2)
        issues: list[str] = []
        if mag < 6_300_000 or mag > 6_450_000:
            issues.append(f"ECEF magnitude {mag:.0f} out of range")
        if not math.isfinite(min_height) or abs(min_height) > 100000:
            issues.append(f"Invalid minHeight {min_height}")
        if not math.isfinite(max_height) or abs(max_height) > 100000:
            issues.append(f"Invalid maxHeight {max_height}")
        if min_height > max_height:
            issues.append("minHeight > maxHeight")
        if sphere_radius < 0 or sphere_radius > 100000:
            issues.append(f"Invalid sphereRadius {sphere_radius}")
        if issues:
            return False, "; ".join(issues)
        return True, f"ok mag={mag:.0f} h=[{min_height:.2f},{max_height:.2f}]"
    except Exception as exc:
        return False, f"Error: {exc}"


def validate_layer_json(base_dir: Path) -> tuple[bool, str]:
    """Return ``(ok, message)`` after checking ``layer.json`` in *base_dir*."""
    layer = base_dir / "layer.json"
    if not layer.exists():
        return False, "Missing layer.json"
    try:
        with open(layer, "r") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return False, "layer.json is not an object"
        if "format" in data and "quantized" not in str(data["format"]).lower():
            return False, f"Unexpected format: {data['format']}"
        return True, "ok"
    except Exception as exc:
        return False, f"Invalid layer.json: {exc}"


def validate_terrain_directory(base_dir: Path, sample_per_zoom: int = 5) -> dict:
    """Sample ``.terrain`` tiles under *base_dir* and return a validity summary."""
    terrain_files = sorted(base_dir.rglob("*.terrain"))
    if not terrain_files:
        return {"valid": 0, "invalid": 1, "errors": ["No .terrain files found"]}

    by_zoom: dict[str, list[Path]] = {}
    for fp in terrain_files:
        try:
            z = fp.parent.parent.name
        except Exception:
            z = "unknown"
        by_zoom.setdefault(z, [])
        if len(by_zoom[z]) < sample_per_zoom:
            by_zoom[z].append(fp)

    errors: list[str] = []
    valid = 0
    invalid = 0
    for z, files in sorted(by_zoom.items()):
        for fp in files:
            ok, msg = validate_terrain_header(fp)
            if ok:
                valid += 1
            else:
                invalid += 1
                errors.append(f"{z}:{fp.name}: {msg}")

    layer_ok, layer_msg = validate_layer_json(base_dir)
    if not layer_ok:
        invalid += 1
        errors.append(layer_msg)
    else:
        valid += 1

    return {"valid": valid, "invalid": invalid, "errors": errors}

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import pathlib
import struct
import json

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.terrain_validation import validate_terrain_directory


def _write_fake_terrain(path: pathlib.Path, *, valid: bool) -> None:
    # 88-byte quantized-mesh header layout subset.
    if valid:
        center = (1000.0, 1000.0, 6_377_000.0)  # ECEF-like magnitude
        heights = (0.0, 10.0)
        sphere_radius = 100.0
    else:
        center = (1.0, 2.0, 3.0)
        heights = (1000.0, -1000.0)
        sphere_radius = -1.0
    header = bytearray(88)
    struct.pack_into("<d", header, 0, center[0])
    struct.pack_into("<d", header, 8, center[1])
    struct.pack_into("<d", header, 16, center[2])
    struct.pack_into("<f", header, 24, heights[0])
    struct.pack_into("<f", header, 28, heights[1])
    struct.pack_into("<d", header, 56, sphere_radius)
    path.write_bytes(bytes(header))


def test_validate_terrain_directory_valid(tmp_path):
    (tmp_path / "0" / "0").mkdir(parents=True, exist_ok=True)
    _write_fake_terrain(tmp_path / "0" / "0" / "0.terrain", valid=True)
    with open(tmp_path / "layer.json", "w") as f:
        json.dump({"format": "quantized-mesh-1.0"}, f)

    result = validate_terrain_directory(tmp_path)
    assert result["invalid"] == 0
    assert result["valid"] > 0


def test_validate_terrain_directory_invalid_header(tmp_path):
    (tmp_path / "0" / "0").mkdir(parents=True, exist_ok=True)
    _write_fake_terrain(tmp_path / "0" / "0" / "0.terrain", valid=False)
    with open(tmp_path / "layer.json", "w") as f:
        json.dump({"format": "quantized-mesh-1.0"}, f)

    result = validate_terrain_directory(tmp_path)
    assert result["invalid"] > 0
    assert result["errors"]

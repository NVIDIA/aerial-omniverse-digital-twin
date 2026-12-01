# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.importers.terrarium_geotiff_source import get_tiles_for_bbox, tile_bounds


def test_tile_bounds_has_valid_orientation():
    w, s, e, n = tile_bounds(12, 654, 1582)
    assert w < e
    assert s < n
    assert -180.0 <= w <= 180.0
    assert -180.0 <= e <= 180.0
    assert -90.0 <= s <= 90.0
    assert -90.0 <= n <= 90.0


def test_get_tiles_for_bbox_non_empty_and_contiguous():
    tiles = get_tiles_for_bbox(-122.36, 47.61, -122.34, 47.63, 12)
    assert tiles
    xs = sorted({x for x, _ in tiles})
    ys = sorted({y for _, y in tiles})
    assert xs[-1] - xs[0] + 1 == len(xs)
    assert ys[-1] - ys[0] + 1 == len(ys)

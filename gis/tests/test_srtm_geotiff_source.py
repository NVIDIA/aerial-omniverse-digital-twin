# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Skadi SRTM tile naming (no network)."""

from aodt_py.importers.srtm_geotiff_source import (
    get_skadi_tiles_for_bbox,
    skadi_tile_bounds,
    skadi_tile_name,
)


def test_skadi_tile_name():
    assert skadi_tile_name(64, -22) == "N64W022"
    assert skadi_tile_name(-33, 151) == "S33E151"


def test_skadi_tile_bounds():
    assert skadi_tile_bounds(64, -22) == (-22.0, 64.0, -21.0, 65.0)


def test_reykjavik_bbox_tiles():
    names = [t[0] for t in get_skadi_tiles_for_bbox(-21.94, 64.135, -21.91, 64.15)]
    assert names == ["N64W022"]


def test_degree_boundary_max_excludes_adjacent_tile():
    """Max on a meridian/parallel must not pull in the next 1° Skadi tile."""
    names = [t[0] for t in get_skadi_tiles_for_bbox(-22.0, 64.0, -21.0, 65.0)]
    assert names == ["N64W022"]

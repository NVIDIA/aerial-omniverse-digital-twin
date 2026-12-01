# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import pathlib

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
_src_python = os.environ.get("AODT_GIS_PYTHON") or str(
    (SCRIPT_DIR.parent / "src" / "python").resolve()
)
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)

from aodt_py.importers.geotiff_terrain import _sanitize_elevation


def test_sanitize_elevation_replaces_invalid_and_clamps_spikes():
    data = np.array(
        [
            [10.0, 11.0, -9999.0],
            [12.0, 13.0, 1e9],
            [14.0, np.nan, -32768.0],
        ],
        dtype=np.float64,
    )
    out = _sanitize_elevation(data, nodata=-9999.0)
    assert np.isfinite(out).all()
    # No sentinel/outlier values should survive.
    assert (out > -1e4).all()
    assert (out < 1e6).all()
    # Preserve terrain scale (do not flatten all cells).
    assert float(out.max() - out.min()) > 0.1

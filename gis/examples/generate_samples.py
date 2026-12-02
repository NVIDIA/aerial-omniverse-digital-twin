# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
from pathlib import Path
from argparse import ArgumentParser
from datetime import datetime

_src_python = os.environ.get("AODT_GIS_PYTHON") or str((Path(__file__).resolve().parent.parent / "src" / "python").resolve())
if _src_python not in sys.path:
    sys.path.insert(1, _src_python)
from aodt_py.config import drive
from aodt_py.jobs.osm import run as run_osm_job


def run_all_samples(src_folder, dest_folder):
    run_osm_job({
        "job": "osm",
        "coords": [-105.30510, 39.99745, -105.27480, 40.01219],
        "output": os.path.join(dest_folder, "nyc.usd"),
        "include_elevation": False,
    })


if __name__ == "__main__":
    starttime = datetime.now()

    parser = ArgumentParser()
    parser.add_argument("-i", "--src_folder", type=str, default=drive)
    parser.add_argument("-o", "--dest_folder", type=str, default=drive)
    args = parser.parse_args()

    run_all_samples(args.src_folder, args.dest_folder)

    print(f"All samples generated. Elapsed time: {datetime.now() - starttime}.")

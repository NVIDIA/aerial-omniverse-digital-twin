# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# get nvtx region summary

from util import *
import argparse

def convert_to_ms(time_ns) :
    return time_ns / 1000 / 1000;

if __name__ == "__main__":

    # create a parser object
    parser = argparse.ArgumentParser()
    # add arguments
    parser.add_argument("--input", required=True, help="input file")
    parser.add_argument("--regions", nargs="+", help="regions to analyze")

    # parse the arguments
    args = parser.parse_args()

    if (args.regions):
        top_level_nvtx_regions = args.regions
    else:
        top_level_nvtx_regions = ["runEMSolver", "asim_loop::schedule"]

    report_path = args.input
    nvtx_info = get_nvtx_info(report_path)
    nvtx_info["duration"] = nvtx_info["end"] - nvtx_info["start"]

    if len(nvtx_info) > 0:
        for nvtx_region in top_level_nvtx_regions:
            region_df = nvtx_info.query(f"text=='{nvtx_region}'")
            total_time_ms = convert_to_ms(region_df["duration"].sum())
            print(f"{nvtx_region} : {total_time_ms} [ms]")
    else:
        print(f"ERROR: No nvtx regions found in the report {report_path}")
        exit(1)

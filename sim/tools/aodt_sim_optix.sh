#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


if [[ -z "${ASIM_PROFILE}" ]]; then
    # Get the current date and time in the desired format
    date_time=$(date +"%Y-%m-%d_%H-%M-%S")

    # Concatenate "aodt" and the date_time
    report_name="aodt_optix_${date_time}"
else
    report_name="${ASIM_PROFILE}"
fi


set -x

ncu --import-source=on --set full --kernel-name="cmdlist (optixLaunch)" --nvtx --nvtx-include "runEMSolver/" --target-processes all -o ${report_name} --force-overwrite "$@"

set +x

# Command help
# ../tools/aodt_sim_optix.sh <optix launch related arguments for ncu> <aodt_sim_executable> [arguments...]

# sample commands
# TODO: sanitize before release
# ../tools/aodt_sim_optix.sh --launch-count=1 --launch-skip=2 "./aodt_sim" --headless --configs path/to/config.yml
#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


if [[ -z "${ASIM_KERNEL}" ]]; then
    echo "ASIM_KERNEL is no set."
    exit 1;
fi

if [[ -z "${ASIM_PROFILE}" ]]; then
    # Get the current date and time in the desired format
    date_time=$(date +"%Y-%m-%d_%H-%M-%S")

    # Concatenate "aodt" and the date_time
    report_name="aodt_${ASIM_KERNEL}_${date_time}"
else
    report_name="${ASIM_PROFILE}"
fi


set -x

ncu --kernel-name=regex:".*${ASIM_KERNEL}.*" --target-processes all -o ${report_name} --import-source=on --force-overwrite  "$@"

set +x

# Command help
# ../tools/aodt_sim_kernel.sh <optix launch related arguments for ncu> <aodt_sim_executable> [arguments...]

# sample commands
# TODO: sanitize before release
# ASIM_KERNEL=impulse_response_kernel ../tools/aodt_sim_kernel.sh --launch-count=1 "./aodt_sim" --headless --configs path/to/config.yml
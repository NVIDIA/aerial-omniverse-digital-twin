#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


if [[ -z "${ASIM_PROFILE}" ]]; then
    # Get the current date and time in the desired format
    date_time=$(date +"%Y-%m-%d_%H-%M-%S")

    # Concatenate "aodt" and the date_time
    report_name="aodt_${date_time}"
else
    report_name="${ASIM_PROFILE}"
fi

ncaptures="${ASIM_NSIM:=0}"

set -x

# seems like there is a bug with nvtx-capture
# NSYS_NVTX_PROFILER_REGISTER_ONLY=0 nsys profile --capture-range=nvtx --nvtx-capture=aodt_profile --force-overwrite true -o ${report_name} --trace cuda,nvtx,osrt --capture-range-end=repeat:${ncaptures} "$@"

NSYS_NVTX_PROFILER_REGISTER_ONLY=0 nsys profile --capture-range=cudaProfilerApi --force-overwrite true -o ${report_name} --trace cuda,nvtx,osrt --capture-range-end=repeat:${ncaptures} "$@"

set +x
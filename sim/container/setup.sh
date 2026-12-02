#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# AODT_VERSION_TAG/AODT_REGISTRY come from the single shared source of
# truth (also used by deploy/ and gis/container/setup.sh).
_SIM_SETUP_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${_SIM_SETUP_DIR}/../../deploy/setup.sh"
unset _SIM_SETUP_DIR

if [[ ! -v AODT_IMAGE_BASE_NAME ]]; then
   AODT_IMAGE_BASE_NAME=aodt-sim
fi


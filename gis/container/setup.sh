#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# AODT_VERSION_TAG/AODT_REGISTRY come from the single shared source of
# truth (also used by deploy/ and sim/container/setup.sh).
_GIS_SETUP_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${_GIS_SETUP_DIR}/../../deploy/setup.sh"
unset _GIS_SETUP_DIR

if [[ ! -v AODT_IMAGE_BASE_NAME ]]; then
   # Combined with AODT_REGISTRY/AODT_VERSION_TAG above to form the full
   # image reference (e.g. aodt-gis:1.6.0) that build.sh/run.sh tag against.
   AODT_IMAGE_BASE_NAME="aodt-gis"
fi

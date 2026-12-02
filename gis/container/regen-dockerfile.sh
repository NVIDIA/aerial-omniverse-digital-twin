#!/bin/bash -e
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Regenerates ../Dockerfile from asim_gis_recipe.py via hpccm.
#
# Usage: ./container/regen-dockerfile.sh (from the gis/ directory), or run
# this script directly from anywhere — it locates itself.
#
# gis:check-dockerfile-in-sync in CI runs this exact script to verify
# gis/Dockerfile hasn't drifted from the recipe, so this is the one place
# that defines how to regenerate it — keep docs/comments pointing here
# instead of duplicating the hpccm command elsewhere.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

{
    echo '# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.'
    echo '# SPDX-License-Identifier: Apache-2.0'
    echo '# Generated from container/asim_gis_recipe.py.'
    echo '# Regenerate: ./container/regen-dockerfile.sh (from the gis/ directory)'
    echo '# Build from the gis/ directory: docker build -t aodt-gis .'
    echo ''
    hpccm --recipe asim_gis_recipe.py --format docker
} > ../Dockerfile

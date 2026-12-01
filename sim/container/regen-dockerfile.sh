#!/bin/bash -e
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Regenerates Dockerfile.devel from aodt_sim_devel_recipe.py via hpccm.
#
# Usage: ./container/regen-dockerfile.sh (from the sim/ directory), or run
# this script directly from anywhere — it locates itself.
#
# sim:check-dockerfile-in-sync in CI runs this exact script to verify
# Dockerfile.devel hasn't drifted from the recipe, so this is the one place
# that defines how to regenerate it — keep docs/comments pointing here
# instead of duplicating the hpccm command elsewhere.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

{
    echo '# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.'
    echo '# SPDX-License-Identifier: Apache-2.0'
    echo '# Generated from aodt_sim_devel_recipe.py.'
    echo '# Regenerate: ./container/regen-dockerfile.sh (from the sim/ directory)'
    echo '# Build context is sim/ — see container/build.sh.'
    echo ''
    hpccm --recipe aodt_sim_devel_recipe.py --format docker
} > Dockerfile.devel

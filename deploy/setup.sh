#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Single source of truth for the version tag + registry every component's
# build script and deploy/ itself agree on. Sourced by deploy/up.sh,
# deploy/build.sh, sim/container/setup.sh, gis/container/setup.sh.
#
# AODT_REGISTRY is the registry to push built images to. If empty (the
# default on a from-source checkout), builds always stay local -- set it
# yourself to push, e.g.:
#   AODT_REGISTRY=my-registry.example.com/my-project PUSH_CONTAINER=1 ./deploy/build.sh
#
# AODT_VERSION_TAG is the tag applied to built images. If empty, every
# build/run script falls back to :latest, the shared local tag. Set your own
# to avoid overwriting that shared tag, e.g.:
#   AODT_VERSION_TAG=$USER ./deploy/build.sh
#   AODT_VERSION_TAG=1.6.0-$USER ./deploy/up.sh
#
# Either default only applies if the variable isn't already set -- export it
# yourself before sourcing this file (or before running any script that
# sources it) to override.
if [[ ! -v AODT_REGISTRY ]]; then
    AODT_REGISTRY=
fi
if [[ ! -v AODT_VERSION_TAG ]]; then
    AODT_VERSION_TAG=38eeac90
fi

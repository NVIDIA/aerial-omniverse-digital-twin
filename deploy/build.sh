#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build everything needed to run the AODT backend stack from source: the sim
# devel + runtime images, and the gis image. This is the one build entry
# point for building the stack from source; if pre-built images are already
# available (e.g. from a registry), skip this and run `deploy/up.sh` directly.
#
# By default, everything is built fresh from the workspace. Set an image
# env var explicitly to reuse an existing image and skip rebuilding that
# step (e.g. you already built the devel image and only changed runtime
# source).
#
# Usage:
#   ./deploy/build.sh                                # build sim (devel+runtime) + gis, all from source
#   DEVEL_IMAGE=aodt-sim-devel:myuser ./deploy/build.sh   # reuse an existing devel image
#   SKIP_GIS=1 ./deploy/build.sh                     # sim only
#   SKIP_RUNTIME=1 ./deploy/build.sh                 # devel (+ gis) images only
#
# If AODT_REGISTRY is set (the common internal case) and AODT_VERSION_TAG
# isn't, this refuses to build under the shared :latest tag -- that's the
# same reference deploy/up.sh uses to pull the real published image, so
# silently building over it would shadow it. Set AODT_VERSION_TAG=$USER (or
# similar), or FORCE_LATEST=1 to build under :latest anyway.

set -euo pipefail

SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
SIM_ROOT="${REPO_ROOT}/sim"
GIS_ROOT="${REPO_ROOT}/gis"

source "${SCRIPT_DIR}/setup.sh"

if [[ "${PUSH_CONTAINER:-0}" == "1" && -z "${AODT_REGISTRY:-}" ]]; then
    echo "Error: AODT_REGISTRY must be set when PUSH_CONTAINER=1." >&2
    exit 1
fi
if [[ -n "${AODT_REGISTRY:-}" && -z "${AODT_VERSION_TAG:-}" && "${FORCE_LATEST:-0}" != "1" ]]; then
    echo "Error: AODT_VERSION_TAG not set -- building would tag images as :latest," >&2
    echo "  the same reference deploy/up.sh uses to pull the real published image," >&2
    echo "  silently shadowing it. Set AODT_VERSION_TAG=\$USER (or similar), or" >&2
    echo "  FORCE_LATEST=1 to override." >&2
    exit 1
fi

# --- sim devel image ---------------------------------------------------------
# Build locally by default (no PUSH_CONTAINER) — this naturally targets
# whatever architecture the host is, so it also just works on ARM64 without
# the registry-default's amd64-only assumption.
if [[ -z "${DEVEL_IMAGE:-}" ]]; then
    echo "Building sim devel image..."
    bash "${SIM_ROOT}/container/build.sh"
    DEVEL_IMAGE="${AODT_REGISTRY:+${AODT_REGISTRY}/}aodt-sim-devel:${AODT_VERSION_TAG:-latest}"
fi
export DEVEL_IMAGE

# --- gis image ----------------------------------------------------------------
if [[ "${SKIP_GIS:-0}" != "1" && -z "${GIS_WORKER_IMAGE:-}" ]]; then
    echo "Building gis image..."
    bash "${GIS_ROOT}/container/build.sh"
    export GIS_WORKER_IMAGE="${AODT_REGISTRY:+${AODT_REGISTRY}/}aodt-gis:${AODT_VERSION_TAG:-latest}"
fi

# --- sim runtime image ---------------------------------------------------------
if [[ "${SKIP_RUNTIME:-0}" != "1" ]]; then
    if [[ -z "${RUNTIME_IMAGE:-}" ]]; then
        export RUNTIME_IMAGE="${AODT_REGISTRY:+${AODT_REGISTRY}/}aodt-sim-runtime:${AODT_VERSION_TAG:-latest}"
    fi
    bash "${SIM_ROOT}/container/build_runtime.sh"
fi

echo "Done. Start the stack with the images just built:"
echo "  DEVEL_IMAGE=${DEVEL_IMAGE} RUNTIME_IMAGE=${RUNTIME_IMAGE:-}${GIS_WORKER_IMAGE:+ GIS_WORKER_IMAGE=${GIS_WORKER_IMAGE}} ./deploy/up.sh"

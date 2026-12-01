#!/bin/bash -e
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build the AODT devel container image from the committed Dockerfile.devel
# (generated from aodt_sim_devel_recipe.py via hpccm — see that file's header
# for the regenerate command; sim:check-dockerfile-in-sync in CI verifies the
# two stay in sync).
#
# Usage:
#   ./container/build.sh                     # build devel image
#   PUSH_CONTAINER=1 ./container/build.sh    # build and push to registry
#
# If AODT_REGISTRY is set (the common internal case) and AODT_VERSION_TAG
# isn't, this refuses to build under the shared :latest tag -- that's the
# same reference deploy/up.sh/run.sh use to pull the real published image,
# so silently building over it would shadow it. Set AODT_VERSION_TAG=$USER
# (or similar), or FORCE_LATEST=1 to build under :latest anyway.

SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

if [[ ! -r "$SCRIPT_DIR/setup.sh" ]]; then
    echo "Error: setup.sh not found or not readable at $SCRIPT_DIR/setup.sh" >&2
    exit 1
fi
source "$SCRIPT_DIR/setup.sh"

if [[ $# -gt 0 ]]; then
    echo "Unknown flag: $1"; exit 1
fi

if [[ "${PUSH_CONTAINER:-0}" == "1" && -z "${AODT_REGISTRY:-}" ]]; then
    echo "Error: AODT_REGISTRY must be set when PUSH_CONTAINER=1." >&2
    exit 1
fi
if [[ -n "${AODT_REGISTRY:-}" && -z "${AODT_VERSION_TAG:-}" && "${FORCE_LATEST:-0}" != "1" ]]; then
    echo "Error: AODT_VERSION_TAG not set -- building would tag ${AODT_REGISTRY}/${AODT_IMAGE_BASE_NAME}-devel:latest," >&2
    echo "  the same reference deploy/up.sh/run.sh use to pull the real published image," >&2
    echo "  silently shadowing it. Set AODT_VERSION_TAG=\$USER (or similar), or" >&2
    echo "  FORCE_LATEST=1 to override." >&2
    exit 1
fi
DEVEL_IMAGE="${AODT_REGISTRY:+${AODT_REGISTRY}/}${AODT_IMAGE_BASE_NAME}-devel:${AODT_VERSION_TAG:-latest}"

build_image() {
    local image="$1"
    local dockerfile="$2"
    local context="$3"

    if [[ -n "${AODT_DOCKER_PLATFORM:-}" || -n "${AODT_DOCKER_BUILDER:-}" ]]; then
        local cmd=(docker buildx build)
        if [[ -n "${AODT_DOCKER_BUILDER:-}" ]]; then
            cmd+=(--builder "${AODT_DOCKER_BUILDER}")
        fi
        if [[ -n "${AODT_DOCKER_PLATFORM:-}" ]]; then
            cmd+=(--platform "${AODT_DOCKER_PLATFORM}")
        fi
        cmd+=(-t "${image}" -f "${dockerfile}")
        local metadata_file=""
        if [[ "${PUSH_CONTAINER:-0}" == "1" ]]; then
            metadata_file=$(mktemp)
            cmd+=(--push --metadata-file "${metadata_file}")
        else
            if [[ "${AODT_DOCKER_PLATFORM:-}" == *,* ]]; then
                echo "ERROR: multi-platform buildx builds require PUSH_CONTAINER=1" >&2
                exit 1
            fi
            cmd+=(--load)
        fi
        cmd+=("${context}")
        "${cmd[@]}"
        # Confirm the push landed via the digest buildx recorded, rather than a
        # separate registry read-back. A standalone imagetools inspect issues its
        # own registry auth and can spuriously fail to authorize on a short-lived
        # token even though the build's --push succeeded.
        if [[ "${PUSH_CONTAINER:-0}" == "1" ]]; then
            if ! grep -q 'containerimage.digest' "${metadata_file}"; then
                echo "ERROR: buildx did not record a pushed digest for ${image}" >&2
                rm -f "${metadata_file}"
                exit 1
            fi
            rm -f "${metadata_file}"
        fi
    else
        docker build -t "${image}" -f "${dockerfile}" "${context}"
        if [[ "${PUSH_CONTAINER:-0}" == "1" ]]; then
            docker push "${image}"
        fi
    fi
}

echo "Building devel image: ${DEVEL_IMAGE}"
build_image "${DEVEL_IMAGE}" "$SCRIPT_DIR/Dockerfile.devel" "$REPO_ROOT"

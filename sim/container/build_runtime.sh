#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build the AODT sim runtime (worker) image from source, given an existing
# devel image as the builder base.
# Wheel compilation and image assembly are done entirely inside Docker
# (Dockerfile.runtime builder stage) — no host build directory required.
#
# Called by deploy/build.sh (the general entry point) and by CI, which
# builds from the assembled staging tree. Not usually invoked directly.
#
# Usage:
#   DEVEL_IMAGE=aodt-sim-devel:myuser ./container/build_runtime.sh
#   DEVEL_IMAGE=aodt-sim-devel:myuser RUNTIME_IMAGE=my-runtime:tag ./container/build_runtime.sh
#   MOBILITY_WHEEL_DIR=/path/to/wheel/dir ./container/build_runtime.sh   # prebuilt wheel (CI)
#
# If AODT_REGISTRY is set (the common internal case) and AODT_VERSION_TAG
# isn't, this refuses to build RUNTIME_IMAGE under the shared :latest tag --
# that's the same reference deploy/up.sh/run.sh use to pull the real
# published image, so silently building over it would shadow it. Set
# AODT_VERSION_TAG=$USER (or similar), or FORCE_LATEST=1 to override.

set -euo pipefail

SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

source "${SCRIPT_DIR}/setup.sh"

# The published tree has no emsolver/calibration source: the build consumes
# prebuilt binaries from external/aerial_emsolver_api, which are fetched from
# NGC rather than stored in git. Fetch them if absent.
PREBUILT_DIR="${REPO_ROOT}/external/aerial_emsolver_api/$(uname -m)"
if [[ ! -d "${REPO_ROOT}/emsolver" ]] && \
   { [[ ! -f "${PREBUILT_DIR}/libaerial_emsolver.so" ]] || \
     ! compgen -G "${PREBUILT_DIR}/_calibration_emsolver*.so" > /dev/null; }; then
    echo "Prebuilt emsolver/calibration binaries not found; fetching from NGC..."
    "${REPO_ROOT}/../scripts/get_emsolver.sh"
fi

# The build context is this directory (sim/), self-contained. Dockerfile.runtime
# installs mobility from a prebuilt wheel under mobility_dist/ rather than
# COPYing a sibling mobility/ source directory, so stage one in here before
# building.
#   - MOBILITY_WHEEL_DIR set: it's the source of truth (CI handoff from the
#     mobility:build-wheel job) — always (re)copy from there, discarding any
#     stale mobility_dist/ left over from a previous local build.
#   - Unset, but already populated (an earlier CI step staged it directly
#     into the staging tree's mobility_dist/ before this script ran): use
#     as-is.
#   - Neither: build it on the fly from the sibling mobility/ checkout — the
#     common case for local dev, where sim/ and mobility/ are still real
#     siblings on disk. The build tool is installed into a throwaway venv so
#     nothing touches the host's system Python.
if [[ -n "${MOBILITY_WHEEL_DIR:-}" ]]; then
    rm -rf "${REPO_ROOT}/mobility_dist"
    mkdir -p "${REPO_ROOT}/mobility_dist"
    cp "${MOBILITY_WHEEL_DIR}"/*.whl "${REPO_ROOT}/mobility_dist/"
elif compgen -G "${REPO_ROOT}/mobility_dist/*.whl" > /dev/null; then
    :
else
    if ! python3 -c 'import venv, ensurepip' 2>/dev/null; then
        echo "ERROR: python3 venv module is missing (Debian/Ubuntu: apt install python3-venv)." >&2
        exit 1
    fi
    venv_dir=$(mktemp -d)
    trap 'rm -rf "${venv_dir}"' EXIT
    python3 -m venv "${venv_dir}"
    "${venv_dir}/bin/pip" install --quiet build
    rm -rf "${REPO_ROOT}/mobility_dist"
    mkdir -p "${REPO_ROOT}/mobility_dist"
    "${venv_dir}/bin/python" -m build --wheel \
        --outdir "${REPO_ROOT}/mobility_dist" "${REPO_ROOT}/../mobility"
fi

if [[ -z "${DEVEL_IMAGE:-}" ]]; then
    echo "ERROR: DEVEL_IMAGE must be set (an existing devel image to build from)." >&2
    echo "  ./container/build.sh                          # build one locally, then:" >&2
    echo "  DEVEL_IMAGE=aodt-sim-devel:\$USER ./container/build_runtime.sh" >&2
    exit 1
fi
export DEVEL_IMAGE

# Resolve RUNTIME_IMAGE — respect caller-supplied value, otherwise default based on context.
if [[ -z "${RUNTIME_IMAGE:-}" ]]; then
    if [[ "${PUSH_CONTAINER:-0}" == "1" && -z "${AODT_REGISTRY:-}" ]]; then
        echo "Error: AODT_REGISTRY must be set when PUSH_CONTAINER=1." >&2
        exit 1
    fi
    if [[ -n "${AODT_REGISTRY:-}" && -z "${AODT_VERSION_TAG:-}" && "${FORCE_LATEST:-0}" != "1" ]]; then
        echo "Error: AODT_VERSION_TAG not set -- building would tag ${AODT_REGISTRY}/${AODT_IMAGE_BASE_NAME}-runtime:latest," >&2
        echo "  the same reference deploy/up.sh/run.sh use to pull the real published image," >&2
        echo "  silently shadowing it. Set AODT_VERSION_TAG=\$USER (or similar), or" >&2
        echo "  FORCE_LATEST=1 to override." >&2
        exit 1
    fi
    RUNTIME_IMAGE="${AODT_REGISTRY:+${AODT_REGISTRY}/}${AODT_IMAGE_BASE_NAME}-runtime:${AODT_VERSION_TAG:-latest}"
fi
export RUNTIME_IMAGE

# Wheel compilation and runtime image build happen together inside Docker
# (Dockerfile.runtime builder stage) so no host build directory is required.
# This works in CI where Docker socket runners cannot bind-mount the workspace.
echo "Building runtime image: ${RUNTIME_IMAGE} (devel image: ${DEVEL_IMAGE})..."
if [[ -n "${AODT_DOCKER_PLATFORM:-}" || -n "${AODT_DOCKER_BUILDER:-}" ]]; then
    cmd=(docker buildx build)
    if [[ -n "${AODT_DOCKER_BUILDER:-}" ]]; then
        cmd+=(--builder "${AODT_DOCKER_BUILDER}")
    fi
    if [[ -n "${AODT_DOCKER_PLATFORM:-}" ]]; then
        cmd+=(--platform "${AODT_DOCKER_PLATFORM}")
    fi
    cmd+=(
        --build-arg "DEVEL_IMAGE=${DEVEL_IMAGE}"
        -t "${RUNTIME_IMAGE}"
        -f "${SCRIPT_DIR}/Dockerfile.runtime"
    )
    metadata_file=""
    if [[ "${AODT_DOCKER_PUSH:-0}" == "1" ]]; then
        metadata_file=$(mktemp)
        cmd+=(--push --metadata-file "${metadata_file}")
    else
        if [[ "${AODT_DOCKER_PLATFORM:-}" == *,* ]]; then
            echo "ERROR: multi-platform buildx builds require AODT_DOCKER_PUSH=1" >&2
            exit 1
        fi
        cmd+=(--load)
    fi
    cmd+=("${REPO_ROOT}")
    "${cmd[@]}"
    # Confirm the push landed via the digest buildx recorded, rather than a
    # separate registry read-back. A standalone imagetools inspect issues its
    # own registry auth and can spuriously fail to authorize on a short-lived
    # token even though the build's --push succeeded.
    if [[ "${AODT_DOCKER_PUSH:-0}" == "1" ]]; then
        if ! grep -q 'containerimage.digest' "${metadata_file}"; then
            echo "ERROR: buildx did not record a pushed digest for ${RUNTIME_IMAGE}" >&2
            rm -f "${metadata_file}"
            exit 1
        fi
        rm -f "${metadata_file}"
    fi
else
    docker build --build-arg "DEVEL_IMAGE=${DEVEL_IMAGE}" -t "${RUNTIME_IMAGE}" \
        -f "${SCRIPT_DIR}/Dockerfile.runtime" "${REPO_ROOT}"
fi

echo "Done. RUNTIME_IMAGE=${RUNTIME_IMAGE}"

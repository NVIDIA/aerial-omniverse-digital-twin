#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -e

# Defaults to :latest, the shared local tag (matches sim/container/build.sh
# and gis/container/build.sh's own default). Set AODT_VERSION_TAG=$USER (or
# similar) for your own non-shared tag instead, or pass an explicit tag
# (e.g. a registry one) as $1 to build that instead.
if [[ -z "${1:-}" && -z "${AODT_VERSION_TAG:-}" ]]; then
    echo "Warning: AODT_VERSION_TAG not set -- tagging as :latest, which" >&2
    echo "  may collide with other local builds/users on this machine." >&2
    echo "  Set AODT_VERSION_TAG=\$USER (or similar) for your own tag." >&2
fi
IMAGE="${1:-aodt-client-devel:${AODT_VERSION_TAG:-latest}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "Building CI container image: ${IMAGE}"
docker build -t "${IMAGE}" -f "${SCRIPT_DIR}/Dockerfile" "${REPO_ROOT}"
echo "Done. Image: ${IMAGE}"

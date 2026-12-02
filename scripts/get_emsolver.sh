#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#####
# get_emsolver.sh
#
# Downloads the prebuilt emsolver binaries from the NGC Catalog into
# sim/external/. Requires only curl.
#####

set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../sim" && pwd)"
VERSION=$(tr -d '[:space:]' < "$SIM_DIR/external/EMSOLVER_NGC_VERSION")
NGC_ORG="${NGC_ORG:-nvidia}"
NGC_TEAM="${NGC_TEAM:-aerial}"
FILE="aodt-emsolver/versions/${VERSION}/files/aodt-emsolver.tgz"

# Public resources download anonymously; an API key selects the authenticated
# endpoint, which also serves resources that are not public.
if [[ -n "${NGC_CLI_API_KEY:-}" ]]; then
    URL="https://api.ngc.nvidia.com/v2/org/${NGC_ORG}/team/${NGC_TEAM}/resources/${FILE}"
    AUTH=(-H "Authorization: Bearer ${NGC_CLI_API_KEY}")
else
    URL="https://api.ngc.nvidia.com/v2/resources/${NGC_ORG}/${NGC_TEAM}/${FILE}"
    AUTH=()
fi

echo "NOTICE: The EM solver is downloaded separately from NGC and is provided under the NVIDIA Aerial Pre-Release License,"
echo "which is available at https://developer.download.nvidia.com/aerial/nvidia-aerial-pre-release-license.pdf."

TARBALL=$(mktemp)
trap 'rm -f "$TARBALL"' EXIT

echo "Downloading ${NGC_ORG}/${NGC_TEAM}/${FILE%%/*}:${VERSION}"
if ! curl -fsSL --retry 3 ${AUTH[@]+"${AUTH[@]}"} -o "$TARBALL" "$URL"; then
    echo "ERROR: download failed. If the resource is not public, set NGC_CLI_API_KEY to an NGC API key with access to it." >&2
    exit 1
fi

# Replace the previous contents so binaries from an older version cannot linger.
rm -rf "$SIM_DIR/external/aerial_emsolver_api"
tar xzf "$TARBALL" -C "$SIM_DIR"
echo "Installed emsolver ${VERSION} into ${SIM_DIR}/external/"

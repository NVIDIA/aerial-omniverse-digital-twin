#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# Upload the Tokyo demo map (resource/demo_tokyo_map.zip) to [s3_prefix]
# (default test_data/maps/tokyo) and the asset pack (resource/assets.zip) to
# test_data/assets in the local S3 aerial-data bucket. The map path is the one
# client/tests/assets/quickstart_interactive.yaml's gis.scene.scene_url expects,
# with sim/ and viz/ as siblings as required — see
# deploy/README.md#getting-a-map-for-the-example-scenarios.
#
# Usage:
#   ./deploy/seed_demo_map.sh [s3_prefix]
#
# [s3_prefix] applies to the map only; the asset pack always goes to
# test_data/assets.
#
# Examples:
#   ./deploy/seed_demo_map.sh                      # map to test_data/maps/tokyo, assets to test_data/assets
#   ./deploy/seed_demo_map.sh test_data/maps/tokyo2 # map to a different prefix, assets unchanged
#
# Each archive is handled independently: if one is missing or cannot be
# unzipped, an error is printed, the other is still uploaded, and the script
# exits non-zero.
#
# The local stack must be running (./deploy/up.sh) before running this.
# See deploy/copy_to_s3.sh for the environment variables (S3_ENDPOINT,
# AODT_S3_ROOT_USER, AODT_S3_ROOT_PASSWORD) this script forwards to.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MAP_ZIP="${REPO_ROOT}/resource/demo_tokyo_map.zip"
MAP_PREFIX="${1:-test_data/maps/tokyo}"
ASSETS_ZIP="${REPO_ROOT}/resource/assets.zip"
ASSETS_PREFIX="test_data/assets"

if ! command -v unzip >/dev/null 2>&1; then
    if ! command -v apt-get >/dev/null 2>&1; then
        echo "Error: unzip is required but not installed; install it with your package manager and re-run."
        exit 1
    fi
    SUDO=""
    if [[ "$(id -u)" -ne 0 ]]; then
        if ! command -v sudo >/dev/null 2>&1; then
            echo "Error: unzip is required, but this user is not root and sudo is not installed. Install unzip manually and re-run."
            exit 1
        fi
        SUDO="sudo"
        echo "unzip is not installed. Installing it with 'sudo apt-get install unzip';"
        echo "you may be prompted for your sudo password."
    else
        echo "unzip is not installed. Installing it with 'apt-get install unzip'."
    fi
    ${SUDO} apt-get update -qq
    ${SUDO} apt-get install -y -qq unzip
fi

UNPACK_DIR="$(mktemp -d)"
trap 'rm -rf "$UNPACK_DIR"' EXIT

# seed_archive <zip> <extracted-subdir> <s3-prefix> <label>
# Returns non-zero (after printing an error) if the archive is missing or the
# unzip or upload fails, so the caller can carry on with the next archive.
seed_archive() {
    local zip_file="$1" subdir="$2" s3_prefix="$3" label="$4"

    if [[ ! -f "${zip_file}" ]]; then
        echo "Error: ${label} archive not found at ${zip_file}" >&2
        return 1
    fi

    echo "Unzipping ${zip_file}..."
    # -DD stamps extracted files with the current time instead of the archive's
    # stored times, so copy_to_s3.sh's `aws s3 sync` re-uploads every file on a
    # re-seed (sync skips files that are the same size and not newer).
    if ! unzip -q -DD "${zip_file}" -d "${UNPACK_DIR}"; then
        echo "Error: failed to unzip ${label} archive ${zip_file}" >&2
        return 1
    fi

    if ! "${SCRIPT_DIR}/copy_to_s3.sh" "${UNPACK_DIR}/${subdir}" "${s3_prefix}"; then
        echo "Error: failed to upload ${label} archive ${zip_file} to ${s3_prefix}" >&2
        return 1
    fi
}

failed=0
if ! seed_archive "${MAP_ZIP}" demo_tokyo_map "${MAP_PREFIX}" "demo map"; then
    failed=1
fi
if ! seed_archive "${ASSETS_ZIP}" assets "${ASSETS_PREFIX}" "asset"; then
    failed=1
fi
exit "${failed}"

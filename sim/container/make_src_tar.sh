#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -e
# Create a source tar of the repo, excluding build dirs and caches.
# The tar is placed one level above the repo root.
#
# First run (no marker): creates a full tar.
# Subsequent runs: creates an incremental tar with only files changed
# since the last sync. Pass --full to force a full tar.
#
# Run on the HOST. Then inside the container, run container/sync_to_local.sh.
#
# Usage:
#   ./container/make_src_tar.sh          # auto: full or incremental
#   ./container/make_src_tar.sh --full   # force full tar

SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
REPO_ROOT=$(dirname "$SCRIPT_DIR")
TAR_PATH=$(dirname "$REPO_ROOT")/aodt_sim_src.tgz
MARKER_PATH=$(dirname "$REPO_ROOT")/aodt_sim_src.marker

EXCLUDES=(
    --exclude='.git'
    --exclude='build'
    --exclude='build.*'
    --exclude='__pycache__'
    --exclude='.pytest_cache'
    --exclude='.mypy_cache'
    --exclude='.benchmarks'
    --exclude='logs'
    --exclude='*.pyc'
    --exclude='*.pyo'
    --exclude='*.log'
    --exclude='*.nsys-rep'
)

if [[ "$1" == "--full" ]] || [[ ! -f "$MARKER_PATH" ]]; then
    echo "Creating full tar: $TAR_PATH ..."
    tar -C "$REPO_ROOT" "${EXCLUDES[@]}" -czf "$TAR_PATH" .
    echo "Done: $TAR_PATH ($(du -sh "$TAR_PATH" | cut -f1))"
else
    # Check if anything changed since last sync
    changed=$(find "$REPO_ROOT" \
        -not -path '*/.git/*' \
        -not -path '*/build/*' \
        -not -path '*/build.*/*' \
        -not -path '*/__pycache__/*' \
        -newer "$MARKER_PATH" \
        -print -quit 2>/dev/null)

    if [[ -z "$changed" ]]; then
        echo "No changes since last sync, nothing to do."
        exit 0
    fi

    echo "Creating incremental tar (files newer than last sync): $TAR_PATH ..."
    tar -C "$REPO_ROOT" "${EXCLUDES[@]}" --newer="$MARKER_PATH" -czf "$TAR_PATH" .
    echo "Done: $TAR_PATH ($(du -sh "$TAR_PATH" | cut -f1))"
fi

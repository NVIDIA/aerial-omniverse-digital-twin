#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -e
# Extract the source tar into local container storage.
# Run this inside the container after make_src_tar.sh has been run on the host.
#
# Usage:
#   /opt/nvidia/aodt_sim_nfs/container/sync_to_local.sh

TAR=/opt/nvidia/nfs/aodt_sim_src.tgz
MARKER=/opt/nvidia/nfs/aodt_sim_src.marker
DST=/opt/nvidia/aodt_sim

if [[ ! -f "$TAR" ]]; then
    echo "ERROR: $TAR not found. Run ./container/make_src_tar.sh on the host first."
    exit 1
fi

sudo chown -R aerial:aerial "$DST"

echo "Extracting $TAR -> $DST ..."
tar -C "$DST" -xzf "$TAR"
touch "$MARKER"
echo "Done."

#!/bin/bash -e
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# List the AODT stack containers for the current user. A plain
# `docker compose -f deploy/compose.yml ps` won't find them — it needs the
# same COMPOSE_PROJECT_NAME deploy/up.sh used, or it looks in the wrong
# (default) project namespace and reports nothing.
#
# Usage:
#   ./deploy/ps.sh

SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")

export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-aodt_${USER}}"

echo "COMPOSE_PROJECT_NAME=${COMPOSE_PROJECT_NAME} docker compose -f $(basename ${SCRIPT_DIR})/compose.yml ps"
docker compose -f "${SCRIPT_DIR}/compose.yml" ps "$@"

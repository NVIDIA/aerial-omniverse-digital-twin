#!/bin/bash -e
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Stop and remove the full AODT stack containers for the current user.
#
# Usage:
#   ./deploy/down.sh          # stop containers, keep volumes
#   ./deploy/down.sh -v       # stop containers and remove volumes

SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")

export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-aodt_${USER}}"

# Stop devel containers (deploy/up.sh --devel / --devel-gis) first -- they're
# started via plain `docker run`, not compose, so `docker compose down` below
# has no idea they exist. Left running, they're still attached to the compose
# network (--network <project>_default), which then can't be cleanly removed.
# Both were started with --rm, so stopping also removes them.
CONTAINER_ID="${CI_JOB_ID:-${USER}}"
for c in "c_aodt_sim_${CONTAINER_ID}" "c_aodt_gis_${CONTAINER_ID}"; do
    if docker container inspect "${c}" &>/dev/null; then
        echo "Stopping devel container: ${c}"
        docker stop "${c}" >/dev/null
    fi
done

echo "Stopping stack (project: ${COMPOSE_PROJECT_NAME})..."
docker compose -f "${SCRIPT_DIR}/compose.yml" down "$@"

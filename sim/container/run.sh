#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Launch the AODT devel container for local development.
# Uses docker run directly — no compose file needed.
#
# Usage:
#   GPU=0 ./container/run.sh                    # interactive bash shell
#   GPU=0 ./container/run.sh cmake -Bbuild ...  # run a command and exit
#   DETACHED=1 GPU=0 ./container/run.sh         # start in background
#
# To connect to infrastructure services (ClickHouse, local S3, Nessie, Temporal)
# started via docker/compose.yml, set COMPOSE_PROJECT_NAME to match:
#   COMPOSE_PROJECT_NAME=aodt_$USER GPU=0 ./container/run.sh

SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
source "$SCRIPT_DIR/setup.sh"

# --- GPU detection -----------------------------------------------------------
if [[ -v GPU ]]; then
    GPU_FLAGS="--gpus device=${GPU} -e NVIDIA_DRIVER_CAPABILITIES=all"
else
    echo "No GPU specified — starting without GPU support (set GPU=N to enable)"
    GPU_FLAGS=""
fi

# --- Image -------------------------------------------------------------------
# Default: use the official shared registry image.
# Override with IMAGE= or DEVEL_IMAGE= to use a locally built image, e.g.:
#   DEVEL_IMAGE=aodt-devel:$USER GPU=0 ./container/run.sh
IMAGE="${IMAGE:-${DEVEL_IMAGE:-}}"
if [[ -n "${IMAGE:-}" ]]; then
    : # use as-is
else
    # No AODT_REGISTRY (see container/setup.sh -> ../../deploy/setup.sh) —
    # nothing to prefix with, fall back to the bare local tag instead of a
    # broken "/image:tag" reference.
    IMAGE="${AODT_REGISTRY:+${AODT_REGISTRY}/}${AODT_IMAGE_BASE_NAME}-devel:${AODT_VERSION_TAG:-latest}"
fi

# --- Interactive / detached --------------------------------------------------
if [[ "${DETACHED:-0}" == "1" ]]; then
    INTERACTIVE_FLAG="-d"
elif [[ -t 0 ]]; then
    INTERACTIVE_FLAG="-it"
else
    INTERACTIVE_FLAG="-i"
fi

BUILD_DIR="${BUILD_DIR:-build}"

# Use CI_JOB_ID when available so parallel CI jobs get unique container names.
CONTAINER_ID="${CI_JOB_ID:-${USER}}"

# --- Compose network ---------------------------------------------------------
# If COMPOSE_PROJECT_NAME is set, join the matching compose network so that
# service names (clickhouse, temporal, and in local mode local-s3/nessie) resolve
# via compose DNS.
if [[ -n "${COMPOSE_PROJECT_NAME:-}" ]]; then
    NETWORK_FLAGS="--network ${COMPOSE_PROJECT_NAME}_default"
    if [[ "${IS_AWS:-false}" == "true" ]]; then
        # AWS mode: real S3, no local object-store/Nessie containers exist to point at.
        # Credentials come from the EC2 instance profile (no keys needed),
        # same as compose.aws.yml's worker service.
        INFRA_ENV="-e CLICKHOUSE_URL=clickhouse:9000 -e TEMPORAL_HOST=temporal:7233"
    else
        INFRA_ENV="-e CLICKHOUSE_URL=clickhouse:9000 -e S3_ENDPOINT=http://local-s3:9000 -e NESSIE_URI=http://nessie:19120/iceberg -e TEMPORAL_HOST=temporal:7233 -e AWS_ENDPOINT_URL=http://local-s3:9000 -e AWS_ACCESS_KEY_ID=${AODT_S3_ROOT_USER:-aodtadmin} -e AWS_SECRET_ACCESS_KEY=${AODT_S3_ROOT_PASSWORD:-aodtadmin}"
    fi
else
    NETWORK_FLAGS=""
    INFRA_ENV=""
fi

echo "Running with image: $IMAGE"
exec docker run \
    --rm \
    --security-opt seccomp=unconfined \
    $INTERACTIVE_FLAG \
    $GPU_FLAGS \
    --name "c_aodt_sim_${CONTAINER_ID}" \
    --hostname "c_aodt_sim_${CONTAINER_ID}" \
    --add-host "c_aodt_sim_${CONTAINER_ID}:127.0.0.1" \
    --shm-size 4096m \
    --cap-add SYS_ADMIN \
    --cap-add SYS_PTRACE \
    -u "$(id -u):$(id -g)" \
    -w /opt/nvidia/aodt_sim \
    -v "${REPO_ROOT}:/opt/nvidia/aodt_sim" \
    -v "${REPO_ROOT}/../mobility:/opt/nvidia/mobility" \
    -e PYTHONPATH="/opt/nvidia/aodt_sim/${BUILD_DIR}/src_py/aodt:/opt/nvidia/aodt_sim/${BUILD_DIR}/examples:/opt/nvidia/aodt_sim/src_py:/opt/nvidia/mobility:/usr/share/sumo/tools" \
    -e AODT_SESSION_ID \
    -e AODT_PUBLIC_S3_ENDPOINT \
    -e AODT_PUBLIC_NESSIE_URI \
    -e AODT_UCX_PORT \
    -e AODT_UCX_HOST \
    -e UCX_TLS \
    -e UCX_NET_DEVICES \
    -e UCX_TCP_PORT_RANGE \
    -e UCX_SOCKADDR_TLS_PRIORITY \
    -e "UCX_TCP_CM_REUSEADDR=${UCX_TCP_CM_REUSEADDR:-y}" \
    --userns host \
    --ipc host \
    $NETWORK_FLAGS \
    $INFRA_ENV \
    "${IMAGE}" "${@:-bash}"

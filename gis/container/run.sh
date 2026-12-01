#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
source "$SCRIPT_DIR/setup.sh"

# Override with IMAGE= or GIS_WORKER_IMAGE= to use a specific image, e.g.:
#   GIS_WORKER_IMAGE=aodt-gis:$USER ./container/run.sh
IMAGE="${IMAGE:-${GIS_WORKER_IMAGE:-}}"
if [[ -n "${IMAGE:-}" ]]; then
    : # use as-is
else
    # No AODT_REGISTRY (see container/setup.sh -> ../../deploy/setup.sh) —
    # nothing to prefix with, fall back to the bare local tag instead of a
    # broken "/image:tag" reference.
    IMAGE="${AODT_REGISTRY:+${AODT_REGISTRY}/}${AODT_IMAGE_BASE_NAME}:${AODT_VERSION_TAG:-latest}"
fi

if [[ "${DETACHED:-0}" == "1" ]]; then
    INTERACTIVE_FLAG="-d"
elif [[ -t 0 ]]; then
    INTERACTIVE_FLAG="-it"
else
    INTERACTIVE_FLAG="-i"
fi

CONTAINER_ID="${CI_JOB_ID:-${USER}}"

if [[ -n "${COMPOSE_PROJECT_NAME:-}" ]]; then
    NETWORK_FLAGS="--network ${COMPOSE_PROJECT_NAME}_default"
    if [[ "${IS_AWS:-false}" == "true" ]]; then
        # AWS mode: real S3, no local object-store container to point at. Credentials come
        # from the EC2 instance profile (no keys needed), same as
        # compose.aws.yml's gis-worker service.
        INFRA_ENV=(
            -e TEMPORAL_HOST=temporal:7233
            -e "AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-east-1}"
        )
    else
        INFRA_ENV=(
            -e TEMPORAL_HOST=temporal:7233
            -e AWS_ENDPOINT_URL=http://local-s3:9000
            -e "AWS_ACCESS_KEY_ID=${AODT_S3_ROOT_USER:-aodtadmin}"
            -e "AWS_SECRET_ACCESS_KEY=${AODT_S3_ROOT_PASSWORD:-aodtadmin}"
            -e "AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-east-1}"
            -e AWS_S3_ADDRESSING_STYLE=path
        )
    fi
else
    NETWORK_FLAGS=""
    INFRA_ENV=()
fi

echo "Running with image: $IMAGE"
exec docker run \
    --rm \
    $INTERACTIVE_FLAG \
    -u "$(id -u):$(id -g)" \
    --name "c_aodt_gis_${CONTAINER_ID}" \
    -v "${REPO_ROOT}:/src/aodt_gis" \
    -w /src/aodt_gis \
    $NETWORK_FLAGS \
    "${INFRA_ENV[@]}" \
    "${IMAGE}" "${@:-bash}"

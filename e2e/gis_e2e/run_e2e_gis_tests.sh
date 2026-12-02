#!/bin/bash -e
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# E2E test: Temporal GIS prepare-map workflow.
#
# Starts the AODT support stack (local S3, Nessie, Temporal) and the GIS worker
# via docker compose, seeds S3 from sim/tests/s3_test_data/ using
# internal/Dockerfile.s3-seed (CI-safe; compose s3-init bind mounts
# do not reach the host Docker daemon), then submits prepare-map workflows
# via gis_stub.py.
#
# Runs OSM (Overpass download) and/or GML (seeded S3 inputs, also uses
# Overpass for procedural vegetation) tasks -- --task selects which.
# Devel mode mounts src_py from the live checkout instead of using the CI
# image.
#
# Usage (local dev, both tasks):
#   GIS_WORKER_IMAGE=<image> ./e2e/gis_e2e/run_e2e_gis_tests.sh
#
# Only one task (e.g. for a job that's gated to run when Overpass-dependent
# code changes -- see e2e:gis-test:osm / e2e:gis-test:gml):
#   GIS_WORKER_IMAGE=<image> ./e2e/gis_e2e/run_e2e_gis_tests.sh --task osm
#
# Devel mode — skip the CI image build, mount src_py from the live checkout:
#   GIS_WORKER_IMAGE=<image> ./e2e/gis_e2e/run_e2e_gis_tests.sh --devel
#
#   In devel mode the test driver mounts src_py/ from the repo directly into
#   the devel container, so changes to gis_stub.py take effect immediately
#   without rebuilding the CI image.
#
# Prerequisites:
#   - GIS worker image available: set GIS_WORKER_IMAGE
#   - Internet access for OSM data download by the GIS worker
#   - sim/tests/s3_test_data/ present (Git LFS objects pulled) for GML inputs
#
# Environment variables:
#   GIS_WORKER_IMAGE     — GIS worker image (required)
#   DEVEL_IMAGE          — image used to run gis_stub.py (default: from container/setup.sh)
#   COMPOSE_PROJECT_NAME — compose project name (default: aodt_gis_e2e_$USER)
#   WORKFLOW_TIMEOUT     — seconds to wait for workflow result
#                          (default: 3600, same as GIS_TIMEOUT_SECONDS)

SCRIPT=$(readlink -f "$0")
REPO_ROOT=$(cd "$(dirname "$SCRIPT")/../.." && pwd)
source "${REPO_ROOT}/sim/container/setup.sh"

# Parse --devel and --task <osm|gml> flags
DEVEL_MODE=false
TASK="both"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --devel)
            DEVEL_MODE=true
            shift
            ;;
        --task)
            TASK="${2:?--task requires a value (osm or gml)}"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done
case "${TASK}" in
    osm|gml|both) ;;
    *) echo "Invalid --task '${TASK}': must be osm, gml, or both" >&2; exit 1 ;;
esac
echo "DEVEL_MODE: ${DEVEL_MODE}, TASK: ${TASK}"

GIS_WORKER_IMAGE="${GIS_WORKER_IMAGE:?GIS_WORKER_IMAGE must be set to the GIS worker image}"
DEVEL_IMAGE="${DEVEL_IMAGE:-${AODT_REGISTRY:+${AODT_REGISTRY}/}${AODT_IMAGE_BASE_NAME}-devel:${AODT_VERSION_TAG:-latest}}"
COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-aodt_gis_e2e_${USER}}"
# OSM Cesium often finishes in ~1–2 min; quantized-mesh after that is silent
# and can take much longer. 600s cancelled a still-running worker.
WORKFLOW_TIMEOUT="${WORKFLOW_TIMEOUT:-3600}"

export COMPOSE_PROJECT_NAME
export GIS_WORKER_IMAGE

COMPOSE="docker compose -f ${REPO_ROOT}/deploy/compose.yml"

SUPPORT_SERVICES=(
    local-s3
    s3-init
    nessie
    temporal-postgresql
    temporal-schema
    temporal
    temporal-namespace
    gis-worker
)

GIS_DRIVER_IMAGE="gis-e2e-driver:${CI_PIPELINE_ID:-$$}"
WORKER_LOGS_PID=""

cleanup() {
    kill "${WORKER_LOGS_PID}" 2>/dev/null || true
    if [[ "${DEVEL_MODE}" == "false" ]]; then
        docker rmi "${GIS_DRIVER_IMAGE}" 2>/dev/null || true
    fi
    echo "Tearing down GIS E2E stack (project: ${COMPOSE_PROJECT_NAME})..."
    COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME}" "${REPO_ROOT}/deploy/down.sh" -v || true
}
trap cleanup EXIT

echo "Starting support services (project: ${COMPOSE_PROJECT_NAME})..."
$COMPOSE up -d "${SUPPORT_SERVICES[@]}"

echo "Waiting for support services to be healthy..."
TIMEOUT=120
ELAPSED=0
while true; do
    UNHEALTHY=$(${COMPOSE} ps --format json \
        | grep -c '"Health":"starting"\|"Health":"unhealthy"' || true)
    [[ "$UNHEALTHY" -eq 0 ]] && break
    if [[ "$ELAPSED" -ge "$TIMEOUT" ]]; then
        echo "ERROR: services did not become healthy within ${TIMEOUT}s" >&2
        $COMPOSE ps
        $COMPOSE logs temporal
        exit 1
    fi
    sleep 5
    ELAPSED=$((ELAPSED + 5))
done
echo "Support services healthy."

# Seed S3 with test data.
# Build a temporary image that has the test data baked in via COPY,
# then run it on the compose network. This avoids bind-mount path issues
# in CI, where the host Docker daemon cannot see the job-container checkout.
echo "Seeding S3 with test data..."
docker build -f "${REPO_ROOT}/internal/Dockerfile.s3-seed" -t "s3-seed:$$" "${REPO_ROOT}/sim"
docker run --rm \
    --network "${COMPOSE_PROJECT_NAME}_default" \
    -e AWS_ACCESS_KEY_ID="${AODT_S3_ROOT_USER:-aodtadmin}" \
    -e AWS_SECRET_ACCESS_KEY="${AODT_S3_ROOT_PASSWORD:-aodtadmin}" \
    "s3-seed:$$"
docker rmi "s3-seed:$$" || true
echo "S3 seeding done."

echo "--- GIS worker logs (live) ---"
$COMPOSE logs -f gis-worker &
WORKER_LOGS_PID=$!

# Create the warehouse bucket used by gis_stub.py for workflow output.
echo "Creating GIS output bucket in S3..."
docker run --rm \
    --network "${COMPOSE_PROJECT_NAME}_default" \
    -e AWS_ACCESS_KEY_ID="${AODT_S3_ROOT_USER:-aodtadmin}" \
    -e AWS_SECRET_ACCESS_KEY="${AODT_S3_ROOT_PASSWORD:-aodtadmin}" \
    -e AWS_DEFAULT_REGION=us-east-1 \
    -e AWS_EC2_METADATA_DISABLED=true \
    -e AWS_PAGER= \
    --entrypoint /bin/sh \
    public.ecr.aws/aws-cli/aws-cli:2.31.31@sha256:daec416541a042d97761ba68fa5f2f073f22ce0aec098d4ba05051e81211fe49 \
    -c "export AWS_CONFIG_FILE=/tmp/aws-config &&
        printf '%s\n' '[default]' 'region = us-east-1' 's3 =' '    addressing_style = path' > /tmp/aws-config &&
        (aws --endpoint-url http://local-s3:9000 s3api head-bucket --bucket warehouse ||
         aws --endpoint-url http://local-s3:9000 s3 mb s3://warehouse)"

echo "Submitting GIS prepare-map workflow (timeout: ${WORKFLOW_TIMEOUT}s)..."
if [[ "${DEVEL_MODE}" == "true" ]]; then
    # Skip the CI image build — mount src_py from the live checkout so changes
    # to gis_stub.py take effect immediately.
    # --user passes the host UID/GID so fixuid remaps the container user,
    # which is required for NFS bind mounts to work correctly.
    # gis_stub.py only submits one task per invocation, so "both" (the
    # default) falls back to osm here, matching prior devel-mode behavior.
    docker run --rm \
        --network "${COMPOSE_PROJECT_NAME}_default" \
        --user "$(id -u):$(id -g)" \
        -v "${REPO_ROOT}/sim/src_py:/opt/nvidia/aodt_sim/src_py:ro" \
        -e PYTHONPATH=/opt/nvidia/aodt_sim/src_py \
        -e TEMPORAL_HOST=temporal:7233 \
        "${DEVEL_IMAGE}" \
        python -m aodt.controller.gis_stub \
            --temporal-host temporal:7233 \
            --s3-endpoint-url http://local-s3:9000 \
            --timeout-seconds "${WORKFLOW_TIMEOUT}" \
            --task "${TASK/both/osm}"
else
    echo "Building GIS test driver image..."
    docker build \
        --build-arg DEVEL_IMAGE="${DEVEL_IMAGE}" \
        -f "${REPO_ROOT}/internal/Dockerfile.ci" \
        -t "${GIS_DRIVER_IMAGE}" \
        "${REPO_ROOT}"

    # Must match EXIT_OVERPASS_UNAVAILABLE in gis_stub.py — both tasks depend
    # on the public Overpass API, which is outside our control; a failure
    # caused by it being unreachable isn't a product/test bug, so it's
    # tracked separately from a normal (exit 1) failure instead of aborting
    # the script, so every task still gets a chance to run and the caller
    # can choose to tolerate an Overpass-only failure.
    EXIT_OVERPASS_UNAVAILABLE=75
    OVERPASS_UNAVAILABLE=0
    HARD_FAILURE_EXIT=0

    run_gis_task() {
        local task="$1"
        echo "Testing ${task} task..."
        set +e
        docker run --rm \
            --network "${COMPOSE_PROJECT_NAME}_default" \
            -e TEMPORAL_HOST=temporal:7233 \
            "${GIS_DRIVER_IMAGE}" \
            python -m aodt.controller.gis_stub \
                --temporal-host temporal:7233 \
                --s3-endpoint-url http://local-s3:9000 \
                --timeout-seconds "${WORKFLOW_TIMEOUT}" \
                --task "${task}"
        local exit_code=$?
        set -e
        if [[ "${exit_code}" -eq "${EXIT_OVERPASS_UNAVAILABLE}" ]]; then
            echo "WARNING: ${task} task failed because the public Overpass API was unreachable (not a code issue) — continuing."
            OVERPASS_UNAVAILABLE=1
        elif [[ "${exit_code}" -ne 0 ]] && [[ "${HARD_FAILURE_EXIT}" -eq 0 ]]; then
            HARD_FAILURE_EXIT="${exit_code}"
        fi
    }

    case "${TASK}" in
        osm) run_gis_task osm ;;
        gml) run_gis_task gml ;;
        both) run_gis_task osm; run_gis_task gml ;;
    esac
fi

if [[ "${HARD_FAILURE_EXIT:-0}" -ne 0 ]]; then
    echo "GIS E2E test failed."
    exit "${HARD_FAILURE_EXIT}"
fi

if [[ "${OVERPASS_UNAVAILABLE:-0}" -eq 1 ]]; then
    echo "GIS E2E test otherwise passed, but at least one task couldn't verify anything because the public Overpass API was unreachable."
    exit "${EXIT_OVERPASS_UNAVAILABLE}"
fi

echo "GIS E2E test passed."

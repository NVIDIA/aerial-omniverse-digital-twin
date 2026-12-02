#!/bin/bash -e
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Helper script to start the AODT backend stack (sim worker, gis worker,
# shared infrastructure). Auto-detects AWS vs local (Versity) environment.
#
# Prerequisites (runtime mode):
#   ./deploy/build.sh   # build wheel + runtime image before first use
#
# Modes:
#   ./deploy/up.sh                       # start infra + Temporal + gis worker + sim worker
#   ./deploy/up.sh --devel [command...]  # start infra + Temporal + gis worker + sim devel container
#   ./deploy/up.sh --devel-gis           # start infra + Temporal + sim worker + interactive gis devel shell
#
# "Local" vs "AWS" mode: auto-detected by probing the EC2 instance-metadata
# endpoint. Local mode runs Versity + Nessie as containers in the compose stack
# as a stand-in S3-compatible store. AWS mode runs on an EC2 instance and uses
# real S3 (AWS_S3_BUCKET) instead — compose.aws.yml starts no Versity/Nessie
# containers at all.
#
# Flags:
#   --devel      start a sim devel container instead of the runtime worker.
#                Requires GPU=<device> (e.g. GPU=0).
#                Launches via a plain `docker run` (sim/container/run.sh)
#                joined to the compose network, so it still reaches
#                clickhouse/temporal by service name; on AWS it skips the
#                local-only Versity/Nessie env wiring and picks up real S3
#                credentials from the EC2 instance profile instead, same as
#                compose.aws.yml's worker service.
#   --devel-gis  skip the runtime gis-worker; start a long-lived gis devel
#                container instead (after the sim side comes up). Used alone,
#                drops you straight into an interactive shell in it (like
#                --devel does for sim) -- run aodt-gis-worker --temporal-host
#                temporal:7233 yourself once inside. Combined with --devel,
#                sim gets the interactive shell instead (only one can), and
#                the gis container is left running for a separate:
#                  docker exec -it c_aodt_gis_$USER aodt-gis-worker --temporal-host temporal:7233
#   --internal   don't publish Versity/Nessie/worker ports to the host machine —
#                they stay reachable only from other containers in the same
#                compose project, not from the host's network or any other
#                machine. Has no effect on AWS mode: there are no Versity/Nessie
#                containers there to publish or not (real S3 is used instead),
#                so the flag is accepted but does nothing.
#                default: ports are published on the host (browser/tool access,
#                cross-network client/server); pass --internal on shared hosts
#                (e.g. CI) to avoid host-port conflicts between concurrent runs
#
# Examples:
#   ./deploy/up.sh                                     # bring up the full stack (local or AWS, auto-detected)
#   ./deploy/up.sh --internal                           # don't publish Versity/Nessie ports to the host
#   GPU=7 ./deploy/up.sh --devel                        # interactive sim devel shell with GPU 7
#   GPU=7 ./deploy/up.sh --devel --internal             # devel shell; Versity/Nessie ports not published to the host
#   GPU=7 ./deploy/up.sh --devel cmake --build build    # build inside sim devel container
#   ./deploy/up.sh --devel-gis                          # interactive gis devel shell
#   AWS_S3_BUCKET=my-bucket ./deploy/up.sh              # force AWS mode locally if auto-detect misses it
#
# Environment variables:
#   AWS_S3_BUCKET      — (AWS only, required) S3 bucket
#   AWS_REGION         — (AWS only) AWS region (default: us-east-1)
#   RUNTIME_IMAGE      — sim worker image to run. Defaults to the registry image for AODT_VERSION_TAG.
#   GIS_WORKER_IMAGE   — gis worker image to run. Defaults to the registry image for AODT_VERSION_TAG.
#   SERVER_IP            — public IP of this machine, used in published S3/WebUI URLs. Detected automatically.
#   AODT_S3_API_PORT     — host port for the local S3 API (default: 9000).
#   AODT_S3_WEBUI_PORT   — host port for the local S3 (Versity) WebUI (default: 9001).
#   AODT_S3_ROOT_USER    — local S3 root access key, also given to the sim and gis
#                          workers (runtime and --devel/--devel-gis) as AWS_ACCESS_KEY_ID
#                          (default: aodtadmin).
#   AODT_S3_ROOT_PASSWORD — local S3 root secret key, given to the workers as
#                          AWS_SECRET_ACCESS_KEY (default: aodtadmin).
#   NESSIE_PORT          — host port for Nessie Iceberg REST catalog (default: 19120).
#   LOG_LEVEL          — log level for the worker (default: INFO)

SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
SIM_ROOT="${REPO_ROOT}/sim"
GIS_ROOT="${REPO_ROOT}/gis"

source "${SCRIPT_DIR}/setup.sh"

# --- Parse flags -------------------------------------------------------------
MODE=runtime
PORTS=true
DEVEL_GIS=false
while [[ $# -gt 0 ]]; do
    case "${1}" in
        --devel)     MODE=devel;     shift ;;
        --devel-gis) DEVEL_GIS=true; shift ;;
        --internal)  PORTS=false;    shift ;;
        *)           break ;;
    esac
done

# Building sim doesn't need a GPU, but running aodt_sim does -- and --devel is
# for interactively running/testing it, unlike a bare sim/container/run.sh
# (also used for build-only tasks). Fail fast rather than let it surface
# later inside the container.
if [[ "${MODE}" == "devel" ]]; then
    : "${GPU:?--devel requires GPU=<device> to be set (e.g. GPU=0). List available GPUs with nvidia-smi -L.}"
fi

# ---------------------------------------------------------------------------
# Auto-detect AWS by probing the IMDSv2 endpoint (1 s timeout)
# ---------------------------------------------------------------------------
TOKEN=$(curl -s -m 1 -X PUT "http://169.254.169.254/latest/api/token" \
  -H "X-aws-ec2-metadata-token-ttl-seconds: 10" 2>/dev/null || true)

if [[ -n "$TOKEN" ]]; then
  IS_AWS=true
else
  IS_AWS=false
fi
export IS_AWS

if [[ "${IS_AWS}" == "true" ]]; then
  # AWS mode uses real S3 — compose.aws.yml has no Versity/Nessie to publish.
  PORTS=false
  : "${AWS_S3_BUCKET:?On AWS, AWS_S3_BUCKET is required. Example: AWS_S3_BUCKET=my-bucket ./deploy/up.sh}"
  export AWS_REGION="${AWS_REGION:-us-east-1}"
  BASE_COMPOSE="${SCRIPT_DIR}/compose.aws.yml"
  PUBLIC_IP=$(curl -s -m 1 \
    -H "X-aws-ec2-metadata-token: ${TOKEN}" \
    "http://169.254.169.254/latest/meta-data/public-ipv4" 2>/dev/null || true)
  export SERVER_IP="${SERVER_IP:-${PUBLIC_IP}}"
  echo "AWS detected — using S3 (bucket=${AWS_S3_BUCKET}, region=${AWS_REGION})"
else
  BASE_COMPOSE="${SCRIPT_DIR}/compose.yml"
  export SERVER_IP="${SERVER_IP:-$(ip route get 8.8.8.8 | awk '$1=="8.8.8.8" {for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}')}"
  echo "Local environment detected — using Versity"
fi

if [[ -z "${SERVER_IP}" ]]; then
  echo "ERROR: Could not determine SERVER_IP. Please set it explicitly:"
  echo "  SERVER_IP=<your-ip> ./deploy/up.sh"
  exit 1
fi

# Same construction sim/container/build.sh, gis/container/build.sh, and
# deploy/build.sh use, so build.sh-then-up.sh always finds what was just
# built. AODT_REGISTRY set means "prefix with it"; empty means a bare local
# tag. AODT_VERSION_TAG defaults to :latest -- the build scripts refuse to
# build under that default when AODT_REGISTRY is set (would shadow the real
# published image), so getting here with an unset AODT_VERSION_TAG and a
# registry configured means you deliberately want the registry's :latest.
export DEVEL_IMAGE="${DEVEL_IMAGE:-${AODT_REGISTRY:+${AODT_REGISTRY}/}aodt-sim-devel:${AODT_VERSION_TAG:-latest}}"
export RUNTIME_IMAGE="${RUNTIME_IMAGE:-${AODT_REGISTRY:+${AODT_REGISTRY}/}aodt-sim-runtime:${AODT_VERSION_TAG:-latest}}"
export GIS_WORKER_IMAGE="${GIS_WORKER_IMAGE:-${AODT_REGISTRY:+${AODT_REGISTRY}/}aodt-gis:${AODT_VERSION_TAG:-latest}}"
export AODT_S3_API_PORT="${AODT_S3_API_PORT:-9000}"
export AODT_S3_WEBUI_PORT="${AODT_S3_WEBUI_PORT:-9001}"
export NESSIE_PORT="${NESSIE_PORT:-19120}"
export AODT_UCX_HOST="${AODT_UCX_HOST:-${SERVER_IP}}"
export VERSITY_WEBUI_GATEWAYS="http://${SERVER_IP}:${AODT_S3_API_PORT}"
export VERSITY_CORS_ALLOW_ORIGIN="http://${SERVER_IP}:${AODT_S3_WEBUI_PORT}"
export LOG_LEVEL="${LOG_LEVEL:-INFO}"
export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-aodt_${USER}}"
CONTAINER_ID="${CI_JOB_ID:-${USER}}"
DEVEL_CONTAINER="c_aodt_sim_${CONTAINER_ID}"
GIS_DEVEL_CONTAINER="c_aodt_gis_${CONTAINER_ID}"

SUPPORT_SERVICES=(
    clickhouse
    local-s3
    s3-init
    nessie
    temporal-postgresql
    temporal-schema
    temporal
    temporal-namespace
)
if [[ "${IS_AWS}" == "true" ]]; then
    # compose.aws.yml has no local-s3/s3-init/nessie services.
    SUPPORT_SERVICES=(clickhouse temporal-postgresql temporal-schema temporal temporal-namespace)
fi
if [[ "${DEVEL_GIS}" == "false" ]]; then
    SUPPORT_SERVICES+=(gis-worker)
fi

is_valid_port() {
    local port="$1"

    [[ "${port}" =~ ^[0-9]{1,5}$ ]] || return 1
    (( 10#${port} >= 1 && 10#${port} <= 65535 ))
}

unset AODT_PUBLIC_S3_ENDPOINT
unset AODT_PUBLIC_NESSIE_URI
if [[ "${PORTS}" == "true" ]]; then
    if ! is_valid_port "${AODT_S3_API_PORT}"; then
        echo "AODT_S3_API_PORT must be between 1 and 65535: '${AODT_S3_API_PORT}'" >&2
        exit 2
    fi
    if ! is_valid_port "${NESSIE_PORT}"; then
        echo "NESSIE_PORT must be between 1 and 65535: '${NESSIE_PORT}'" >&2
        exit 2
    fi

    # Use SERVER_IP as already detected/overridden by routing; do not re-validate
    # its format here.
    export AODT_PUBLIC_S3_ENDPOINT="${VERSITY_WEBUI_GATEWAYS}"
    export AODT_PUBLIC_NESSIE_URI="http://${SERVER_IP}:${NESSIE_PORT}/iceberg"
fi

if [[ "${PORTS}" == "true" ]]; then
    COMPOSE="docker compose -f ${BASE_COMPOSE} -f ${SCRIPT_DIR}/compose.ports.yml"
    # Local S3 is bound on the host — advertise the host endpoint to external
    # clients (Nessie vends it in load-table responses, so host-side tools
    # can read the data files directly).  Nessie's own S3 access stays on
    # the compose-internal name (compose.yml default http://local-s3:9000).
    export NESSIE_S3_EXTERNAL_ENDPOINT="${NESSIE_S3_EXTERNAL_ENDPOINT:-http://${SERVER_IP}:${AODT_S3_API_PORT}}"
else
    COMPOSE="docker compose -f ${BASE_COMPOSE}"
    # No host ports — nothing host-reachable to advertise; both endpoints
    # keep the compose-internal default (http://local-s3:9000).
fi

# Pre-create HDF5 output directory so the bind mount inherits the caller's
# uid/gid instead of being created as root by Docker.
mkdir -p "${SCRIPT_DIR}/data"

# --- Start infrastructure services -------------------------------------------
# The local S3 volume outlives the containers, so only a brand-new volume gets
# seeded; see the demo map and asset pack step below.
S3_VOLUME_EXISTED=true
if ! docker volume inspect "${COMPOSE_PROJECT_NAME}_versity-data" >/dev/null 2>&1; then
    S3_VOLUME_EXISTED=false
fi

echo "Starting support services (project: ${COMPOSE_PROJECT_NAME})..."
set +e
$COMPOSE up -d "${SUPPORT_SERVICES[@]}"
status=$?
set -e
if [[ "${PORTS}" == "true" ]]; then
    echo ""
    echo "Host ports exposed (server: ${SERVER_IP}):"
    echo "  S3 API=${AODT_S3_API_PORT}, S3 WebUI=${AODT_S3_WEBUI_PORT}, Nessie=${NESSIE_PORT}"
    if [[ $status -ne 0 ]]; then
        echo "If these host ports conflict on your machine, set different values and retry."
        echo "Example:"
        echo "  AODT_S3_API_PORT=19000 AODT_S3_WEBUI_PORT=19001 NESSIE_PORT=29120 ./deploy/up.sh {--devel}"
        exit $status
    fi
fi
if [[ $status -ne 0 ]]; then
    exit $status
fi

# A fresh local S3 volume also gets the bundled Tokyo demo map (sim/ and viz/)
# and the asset pack (test_data/assets). This runs once: later runs leave the
# bucket as the user left it, and deploy/seed_demo_map.sh re-uploads both on
# request. It needs host access to local S3, so it is skipped with --internal
# and on AWS (real S3).
if [[ "${IS_AWS}" == "false" && "${S3_VOLUME_EXISTED}" == "false" ]]; then
    if [[ "${PORTS}" == "true" ]]; then
        S3_ENDPOINT="http://localhost:${AODT_S3_API_PORT}" "${SCRIPT_DIR}/seed_demo_map.sh" || \
            echo "WARNING: could not seed the Tokyo demo map and asset pack; run ./deploy/seed_demo_map.sh once resource/demo_tokyo_map.zip and resource/assets.zip are available (git lfs pull)."
    else
        echo "Skipping the Tokyo demo map and asset pack (--internal): run ./deploy/seed_demo_map.sh with S3_ENDPOINT set to reach local S3."
    fi
fi

ensure_devel_container() {
    local running

    running=$(docker container inspect -f '{{.State.Running}}' "${DEVEL_CONTAINER}" 2>/dev/null || true)
    if [[ "${running}" == "true" ]]; then
        echo "Reusing devel container: ${DEVEL_CONTAINER}"
        return
    fi

    echo "Creating devel container: ${DEVEL_CONTAINER}"
    export COMPOSE_PROJECT_NAME
    DETACHED=1 "${SIM_ROOT}/container/run.sh" sleep infinity
}

# Mirrors ensure_devel_container, for the gis side. Started after the sim
# side comes up (see call sites below) — sim is the primary target of this
# script, gis devel is the secondary one requested via --devel-gis.
ensure_gis_devel_container() {
    local running

    running=$(docker container inspect -f '{{.State.Running}}' "${GIS_DEVEL_CONTAINER}" 2>/dev/null || true)
    if [[ "${running}" == "true" ]]; then
        echo "Reusing gis devel container: ${GIS_DEVEL_CONTAINER}"
        return
    fi

    echo "Creating gis devel container: ${GIS_DEVEL_CONTAINER}"
    export COMPOSE_PROJECT_NAME
    DETACHED=1 "${GIS_ROOT}/container/run.sh" sleep infinity
}

if [[ "$MODE" == "runtime" ]]; then
    # --- Runtime: bring up the worker ----------------------------------------
    echo "Starting worker..."
    if [[ "${IS_AWS}" == "true" ]]; then
        # compose.aws.yml already bakes GPU access into the worker service.
        # gis-worker was already started as part of SUPPORT_SERVICES above.
        $COMPOSE up -d worker
    else
        $COMPOSE -f "${SCRIPT_DIR}/compose.gpu.yml" up -d worker
    fi
    if [[ "${DEVEL_GIS}" == "true" ]]; then
        # --devel-gis alone (no --devel): nothing else claims the interactive
        # foreground, so drop straight into a gis devel shell -- same as
        # --devel does for sim.
        ensure_gis_devel_container

        EXEC_FLAGS=(-i)
        if [[ -t 0 && -t 1 ]]; then
            EXEC_FLAGS=(-i -t)
        fi

        if [[ $# -eq 0 ]]; then
            exec docker exec "${EXEC_FLAGS[@]}" "${GIS_DEVEL_CONTAINER}" bash
        fi

        exec docker exec "${EXEC_FLAGS[@]}" "${GIS_DEVEL_CONTAINER}" "$@"
    fi
else
    # --- Devel: reuse the long-lived container joined to the compose network --
    ensure_devel_container

    if [[ "${DEVEL_GIS}" == "true" ]]; then
        # --devel + --devel-gis together: sim gets the interactive shell
        # below, so the gis devel container just needs to be running and
        # ready for a separate docker exec -- can't hand off two interactive
        # shells from one script invocation.
        ensure_gis_devel_container
        echo ""
        echo "GIS devel container ready (--devel-gis). To run your own worker:"
        echo "  docker exec -it ${GIS_DEVEL_CONTAINER} aodt-gis-worker --temporal-host temporal:7233"
        echo ""
    fi

    EXEC_FLAGS=(-i)
    if [[ -t 0 && -t 1 ]]; then
        EXEC_FLAGS=(-i -t)
    fi

    if [[ $# -eq 0 ]]; then
        exec docker exec "${EXEC_FLAGS[@]}" \
            -w /opt/nvidia/aodt_sim \
            "${DEVEL_CONTAINER}" \
            bash
    fi

    exec docker exec "${EXEC_FLAGS[@]}" \
        -w /opt/nvidia/aodt_sim \
        "${DEVEL_CONTAINER}" \
        "$@"
fi

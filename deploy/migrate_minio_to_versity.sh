#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Stream one S3 bucket from an old MinIO Docker volume to a running Versity
# endpoint. The old volume is never deleted.
#
# Workflow:
#   1. Collect settings from the environment or interactive prompts.
#   2. Validate Docker, ports, and exclusive access to the old volume.
#   3. Confirm that the destination bucket is reachable in Versity.
#   4. Start temporary MinIO on the old volume and inspect the source.
#   5. Show a non-secret summary and require explicit confirmation.
#   6. Stream objects directly from MinIO to Versity with rclone.
#   7. Verify the copy, stop temporary MinIO, and preserve the old volume.

set -Eeuo pipefail
exec 9>&2

# ---------------------------------------------------------------------------
# Shared state and helper functions
# ---------------------------------------------------------------------------

readonly TOTAL_STEPS=7
readonly TEMP_MINIO_CONTAINER="${TEMP_MINIO_CONTAINER:-aodt-old-minio}"
readonly DEFAULT_RCLONE_IMAGE="rclone/rclone:1.71.2@sha256:3103526c506266a9ecdf064efe99bf3677d92ef6407af124d8c56b4f49cbaa51"
readonly RCLONE_IMAGE="${RCLONE_IMAGE:-$DEFAULT_RCLONE_IMAGE}"

TEMP_STATE_DIR="$(
  mktemp -d "${TMPDIR:-/tmp}/aodt-minio-migration.XXXXXX"
)" || {
  printf 'error: could not create temporary state directory\n' >&2
  exit 1
}
readonly TEMP_STATE_DIR
readonly TEMP_MINIO_CIDFILE="${TEMP_STATE_DIR}/container.cid"

CURRENT_STEP=0
TEMP_MINIO_STARTED=0
TEMP_MINIO_ID=""
SOURCE_SIZE=""
DESTINATION_BUCKET_EXISTS=0
DESTINATION_SIZE=""
CONFIRMATION_TOKEN="MIGRATE"
RCLONE_IMAGE_ID=""
OLD_MINIO_IMAGE_REF="${OLD_MINIO_IMAGE:-}"
OLD_MINIO_IMAGE_ID=""
IMAGE_CANDIDATE_REFS=()
IMAGE_CANDIDATE_IDS=()
declare -A IMAGE_CANDIDATE_SEEN=()

step() {
  CURRENT_STEP=$((CURRENT_STEP + 1))
  printf '\n[%d/%d] %s\n' "$CURRENT_STEP" "$TOTAL_STEPS" "$1"
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

prompt_value() {
  local variable="$1"
  local label="$2"
  local default_value="$3"
  local value="${!variable-}"

  if [[ -z "$value" ]]; then
    printf '%s [%s]: ' "$label" "$default_value"
    IFS= read -r value || die "Could not read ${label}"
    value="${value:-$default_value}"
    printf -v "$variable" '%s' "$value"
  fi
  export "$variable"
}

prompt_secret() {
  local variable="$1"
  local label="$2"
  local default_value="$3"
  local value="${!variable-}"

  if [[ -z "$value" ]]; then
    printf '%s [%s] (input hidden): ' "$label" "$default_value"
    IFS= read -rs value || die "Could not read ${label}"
    printf '\n'
    value="${value:-$default_value}"
    printf -v "$variable" '%s' "$value"
  fi
  export "$variable"
}

generate_temporary_minio_credentials() {
  local random_id

  [[ -r /proc/sys/kernel/random/uuid ]] ||
    die "Cannot generate temporary MinIO credentials on this host"
  IFS= read -r random_id </proc/sys/kernel/random/uuid

  MINIO_ROOT_USER="aodt-migration"
  MINIO_ROOT_PASSWORD="aodt-${random_id}"
  export MINIO_ROOT_USER MINIO_ROOT_PASSWORD
}

validate_port() {
  local label="$1"
  local value="$2"
  local numeric
  [[ "$value" =~ ^[0-9]+$ ]] ||
    die "${label} must be an integer between 1 and 65535"
  numeric="$((10#${value}))"
  ((numeric >= 1 && numeric <= 65535)) ||
    die "${label} must be between 1 and 65535"
}

validate_positive_integer() {
  local label="$1"
  local value="$2"
  local numeric
  [[ "$value" =~ ^[0-9]+$ ]] ||
    die "${label} must be a positive integer"
  numeric="$((10#${value}))"
  ((numeric >= 1)) ||
    die "${label} must be a positive integer"
}

run_rclone() {
  docker run --rm --pull=never --network host \
    -e RCLONE_CONFIG_OLD_TYPE \
    -e RCLONE_CONFIG_OLD_PROVIDER \
    -e RCLONE_CONFIG_OLD_ENDPOINT \
    -e RCLONE_CONFIG_OLD_ACCESS_KEY_ID \
    -e RCLONE_CONFIG_OLD_SECRET_ACCESS_KEY \
    -e RCLONE_CONFIG_NEW_TYPE \
    -e RCLONE_CONFIG_NEW_PROVIDER \
    -e RCLONE_CONFIG_NEW_ENDPOINT \
    -e RCLONE_CONFIG_NEW_ACCESS_KEY_ID \
    -e RCLONE_CONFIG_NEW_SECRET_ACCESS_KEY \
    -e RCLONE_CONFIG_NEW_FORCE_PATH_STYLE \
    "$RCLONE_IMAGE_ID" "$@"
}

prepare_rclone_image() {
  if ! RCLONE_IMAGE_ID="$(
    docker image inspect --format '{{.Id}}' "$RCLONE_IMAGE" 2>/dev/null
  )"; then
    printf 'Pulling required rclone image %s...\n' "$RCLONE_IMAGE"
    if ! docker pull "$RCLONE_IMAGE"; then
      die "Could not pull required rclone image: ${RCLONE_IMAGE}"
    fi
    RCLONE_IMAGE_ID="$(
      docker image inspect --format '{{.Id}}' "$RCLONE_IMAGE"
    )" || die "Could not inspect pulled rclone image: ${RCLONE_IMAGE}"
  fi
  printf 'Using rclone image %s\n' "$RCLONE_IMAGE"
}

run_rclone_probe() {
  run_rclone "$@" \
    --retries 1 \
    --low-level-retries 1 \
    --contimeout 5s \
    --timeout 15s
}

explain_destination_failure() {
  local details="$1"

  printf '%s\n' "$details" >&2
  case "$details" in
    *NoSuchBucket*)
      die "Destination bucket ${S3_BUCKET} does not exist in Versity. Set S3_BUCKET to an existing destination bucket"
      ;;
    *AccessDenied* | *"StatusCode: 401"* | *"StatusCode: 403"*)
      die "Versity rejected the destination credentials. Check AODT_S3_ROOT_USER and AODT_S3_ROOT_PASSWORD"
      ;;
    *"StatusCode: 400"* | *BadRequest*)
      die "A service answered at ${RCLONE_CONFIG_NEW_ENDPOINT}, but it is not a valid Versity S3 endpoint. Set AODT_S3_API_PORT to Versity's published S3 API port"
      ;;
    *"connection refused"* | *"Connection refused"* | *"i/o timeout"* | \
      *"no such host"*)
      die "No S3 service is reachable at ${RCLONE_CONFIG_NEW_ENDPOINT}. Start the new Versity stack or correct AODT_S3_API_PORT"
      ;;
    *)
      die "Destination S3 check failed for ${RCLONE_CONFIG_NEW_ENDPOINT}/${S3_BUCKET}. Check the Versity stack, AODT_S3_API_PORT, destination credentials, and S3_BUCKET"
      ;;
  esac
}

bucket_is_missing() {
  local details="$1"
  [[ "$details" == *NoSuchBucket* ||
    "$details" == *"directory not found"* ]]
}

resolve_local_image_id() {
  docker image inspect --format '{{.Id}}' "$1" 2>/dev/null
}

image_is_minio_server() {
  local image_id="$1"
  local version_output

  version_output="$(
    docker run --rm --pull=never \
      --network none \
      --read-only \
      --cap-drop ALL \
      --security-opt no-new-privileges \
      --entrypoint minio \
      "$image_id" --version 2>&1
  )" || return 1

  [[ "${version_output,,}" == *"minio version release."* ]]
}

record_image_candidate() {
  local image_ref="$1"
  local image_id="$2"

  [[ -n "${IMAGE_CANDIDATE_SEEN[$image_id]+present}" ]] && return 0
  image_is_minio_server "$image_id" || return 0

  IMAGE_CANDIDATE_SEEN["$image_id"]=1
  IMAGE_CANDIDATE_REFS+=("$image_ref")
  IMAGE_CANDIDATE_IDS+=("$image_id")
}

add_image_candidate() {
  local image_ref="$1"
  local image_id

  image_id="$(resolve_local_image_id "$image_ref")" || return 0
  record_image_candidate "$image_ref" "$image_id"
}

choose_image_candidate() {
  local source="$1"
  local selection
  local index

  if ((${#IMAGE_CANDIDATE_IDS[@]} == 0)); then
    cat >&2 <<NO_IMAGE
No locally cached old MinIO image was found.
For safety, this script will not select or pull a replacement image.

Restore the exact image used by the old stack, for example:
  docker load -i <old-minio-image.tar>

Then rerun with:
  OLD_MINIO_IMAGE=<local-image-or-id> $0

If the original image is unavailable, obtain and validate a compatible
replacement through your approved software channels.
NO_IMAGE
    exit 1
  fi

  if ((${#IMAGE_CANDIDATE_IDS[@]} == 1)); then
    OLD_MINIO_IMAGE_REF="${IMAGE_CANDIDATE_REFS[0]}"
    OLD_MINIO_IMAGE_ID="${IMAGE_CANDIDATE_IDS[0]}"
    if [[ "$source" == "stopped container" ]]; then
      printf 'Found image from a stopped container attached to the old volume:\n'
    else
      printf 'Found one cached MinIO image:\n'
    fi
  else
    printf 'Multiple cached MinIO images found; choose the one used by the old stack:\n'
    for index in "${!IMAGE_CANDIDATE_IDS[@]}"; do
      printf '  %d) %s (%s)\n' "$((index + 1))" \
        "${IMAGE_CANDIDATE_REFS[$index]}" "${IMAGE_CANDIDATE_IDS[$index]}"
    done
    printf 'Selection [1-%d]: ' "${#IMAGE_CANDIDATE_IDS[@]}"
    IFS= read -r selection || die "Could not read MinIO image selection"
    [[ "$selection" =~ ^[0-9]+$ ]] ||
      die "MinIO image selection must be a number"
    selection="$((10#${selection}))"
    ((selection >= 1 && selection <= ${#IMAGE_CANDIDATE_IDS[@]})) ||
      die "MinIO image selection is out of range"
    index=$((selection - 1))
    OLD_MINIO_IMAGE_REF="${IMAGE_CANDIDATE_REFS[$index]}"
    OLD_MINIO_IMAGE_ID="${IMAGE_CANDIDATE_IDS[$index]}"
  fi

  printf '  Image: %s\n  Local ID: %s\n' \
    "$OLD_MINIO_IMAGE_REF" "$OLD_MINIO_IMAGE_ID"
  printf 'Using the local image only; nothing will be pulled.\n'
}

detect_old_minio_image() {
  local container_id
  local container_image_id
  local container_image_ref
  local resolved_image_id
  local image_ref
  local listed_id
  local repository
  local tag
  local -a attached_containers=()

  if [[ -n "${OLD_MINIO_IMAGE:-}" ]]; then
    OLD_MINIO_IMAGE_REF="$OLD_MINIO_IMAGE"
    if ! OLD_MINIO_IMAGE_ID="$(
      resolve_local_image_id "$OLD_MINIO_IMAGE_REF"
    )"; then
      die "OLD_MINIO_IMAGE is not cached locally: ${OLD_MINIO_IMAGE_REF}. Restore it with docker load before retrying"
    fi
    if ! image_is_minio_server "$OLD_MINIO_IMAGE_ID"; then
      die "OLD_MINIO_IMAGE does not appear to be a MinIO server image: ${OLD_MINIO_IMAGE_REF}"
    fi
    printf 'Using OLD_MINIO_IMAGE override:\n'
    printf '  Image: %s\n  Local ID: %s\n' \
      "$OLD_MINIO_IMAGE_REF" "$OLD_MINIO_IMAGE_ID"
    printf 'Using the local image only; nothing will be pulled.\n'
    return
  fi

  IMAGE_CANDIDATE_REFS=()
  IMAGE_CANDIDATE_IDS=()
  IMAGE_CANDIDATE_SEEN=()

  mapfile -t attached_containers < <(
    docker ps -a --filter "volume=${OLD_MINIO_VOLUME}" --format '{{.ID}}'
  )
  for container_id in "${attached_containers[@]}"; do
    [[ -z "$container_id" ]] && continue
    container_image_id="$(
      docker container inspect --format '{{.Image}}' "$container_id"
    )"
    container_image_ref="$(
      docker container inspect --format '{{.Config.Image}}' "$container_id"
    )"
    if resolved_image_id="$(resolve_local_image_id "$container_image_id")"; then
      record_image_candidate \
        "${container_image_ref:-$container_image_id}" "$resolved_image_id"
    fi
  done
  if ((${#IMAGE_CANDIDATE_IDS[@]} > 0)); then
    choose_image_candidate "stopped container"
    return
  fi

  while IFS=$'\t' read -r image_ref listed_id; do
    [[ -z "$image_ref" ]] && continue
    if [[ "$image_ref" == "<none>:<none>" ]]; then
      image_ref="$listed_id"
    fi
    add_image_candidate "$image_ref"
  done < <(
    docker image ls --filter label=name=MinIO \
      --format '{{.Repository}}:{{.Tag}}\t{{.ID}}'
  )

  if ((${#IMAGE_CANDIDATE_IDS[@]} == 0)); then
    while IFS=$'\t' read -r repository tag listed_id; do
      [[ -z "$repository" ]] && continue
      case "$repository" in
        minio/minio | quay.io/minio/minio | */minio/minio)
          if [[ "$tag" == "<none>" ]]; then
            image_ref="$listed_id"
          else
            image_ref="${repository}:${tag}"
          fi
          add_image_candidate "$image_ref"
          ;;
      esac
    done < <(
      docker image ls \
        --format '{{.Repository}}\t{{.Tag}}\t{{.ID}}'
    )
  fi

  choose_image_candidate "cached image"
}

temporary_minio_ref() {
  if [[ -n "$TEMP_MINIO_ID" ]]; then
    printf '%s\n' "$TEMP_MINIO_ID"
  elif [[ -s "$TEMP_MINIO_CIDFILE" ]]; then
    TEMP_MINIO_ID="$(<"$TEMP_MINIO_CIDFILE")"
    printf '%s\n' "$TEMP_MINIO_ID"
  else
    return 1
  fi
}

stop_temporary_minio() {
  local container_ref
  container_ref="$(temporary_minio_ref)" || return 0
  printf 'Stopping temporary MinIO container %s...\n' "$TEMP_MINIO_CONTAINER"
  docker stop "$container_ref" >/dev/null || return 1
  docker rm "$container_ref" >/dev/null || return 1
  rm -f "$TEMP_MINIO_CIDFILE"
  TEMP_MINIO_ID=""
  TEMP_MINIO_STARTED=0
}

temporary_minio_running() {
  local container_ref
  container_ref="$(temporary_minio_ref)" || return 1
  [[ "$(
    docker container inspect --format '{{.State.Running}}' \
      "$container_ref" 2>/dev/null
  )" == "true" ]]
}

print_temporary_minio_logs() {
  local container_ref
  container_ref="$(temporary_minio_ref)" || return 1
  printf '\nTemporary MinIO logs (last 30 lines):\n' >&9
  docker logs --tail 30 "$container_ref" >&9 2>&1 ||
    printf '  <logs unavailable>\n' >&9
}

cleanup() {
  local status=$?
  local container_ref=""
  trap - EXIT INT TERM
  container_ref="$(temporary_minio_ref 2>/dev/null || true)"
  if [[ -n "$container_ref" ]]; then
    printf '\n[cleanup] Stopping temporary MinIO container %s...\n' \
      "$TEMP_MINIO_CONTAINER" >&9
    if ! docker stop "$container_ref" >/dev/null 2>&1; then
      printf 'WARNING: Could not stop temporary MinIO container %s.\n' \
        "$TEMP_MINIO_CONTAINER" >&9
      printf 'Stop it manually with: docker stop %q\n' \
        "$container_ref" >&9
    fi
    if ! docker rm "$container_ref" >/dev/null 2>&1; then
      printf 'WARNING: Could not remove temporary MinIO container %s.\n' \
        "$TEMP_MINIO_CONTAINER" >&9
      printf 'Remove it manually with: docker rm -f %q\n' \
        "$container_ref" >&9
    fi
  fi
  rm -f "$TEMP_MINIO_CIDFILE"
  rmdir "$TEMP_STATE_DIR" 2>/dev/null || true
  exit "$status"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Step 1: Environment values win; prompt for anything missing.
collect_settings() {
  local default_user
  local default_project

  step "Collect migration settings"

  cat <<'PREREQUISITES'
Prerequisites:
  - IMPORTANT: Stop the old stack WITHOUT -v.
    This preserves its MinIO volume and prevents concurrent writers.
  - The new Versity stack must be running and reachable from this host.
PREREQUISITES

  default_user="${USER:-$(id -un)}"
  default_project="${COMPOSE_PROJECT_NAME:-aodt_${default_user}}"

  cat <<VOLUME_GUIDANCE
Volume-name default:
  If the old stack was started without a COMPOSE_PROJECT_NAME override, its
  project name defaults to aodt_${default_user}, so the default old volume would be:
    aodt_${default_user}_minio-data
  If a custom COMPOSE_PROJECT_NAME was used, enter <project>_minio-data instead.
VOLUME_GUIDANCE

  prompt_value OLD_MINIO_VOLUME "Old MinIO Docker volume name" \
    "${default_project}_minio-data"
  prompt_value OLD_S3_PORT \
    "Host port for temporary MinIO serving old data" "19000"
  generate_temporary_minio_credentials
  prompt_value AODT_S3_API_PORT "Versity S3 API host port" "9000"
  prompt_value AODT_S3_ROOT_USER "Versity access key" "aodtadmin"
  prompt_secret AODT_S3_ROOT_PASSWORD "Versity secret key" "aodtadmin"
  prompt_value S3_BUCKET "Bucket to migrate" "aerial-data"
  prompt_value RCLONE_TRANSFERS "Concurrent rclone transfers" "8"
}

# Step 2: Reject unsafe ports, volumes, containers, and values.
validate_setup() {
  local volume_users

  step "Validate Docker, ports, and the old volume"

  command -v docker >/dev/null 2>&1 || die "docker is not installed"
  docker info >/dev/null 2>&1 || die "Docker daemon is not available"
  prepare_rclone_image

  validate_port "Temporary MinIO host port (OLD_S3_PORT)" "$OLD_S3_PORT"
  validate_port "Versity S3 API host port (AODT_S3_API_PORT)" \
    "$AODT_S3_API_PORT"
  validate_positive_integer "Concurrent rclone transfers (RCLONE_TRANSFERS)" \
    "$RCLONE_TRANSFERS"

  OLD_S3_PORT="$((10#${OLD_S3_PORT}))"
  AODT_S3_API_PORT="$((10#${AODT_S3_API_PORT}))"
  RCLONE_TRANSFERS="$((10#${RCLONE_TRANSFERS}))"
  export OLD_S3_PORT AODT_S3_API_PORT RCLONE_TRANSFERS

  [[ "$OLD_S3_PORT" != "$AODT_S3_API_PORT" ]] ||
    die "Temporary MinIO host port (OLD_S3_PORT) and Versity S3 API host port (AODT_S3_API_PORT) must be different"
  [[ -n "$S3_BUCKET" && "$S3_BUCKET" != *:* && "$S3_BUCKET" != */* ]] ||
    die "Bucket name (S3_BUCKET) must identify one bucket"

  docker volume inspect "$OLD_MINIO_VOLUME" >/dev/null 2>&1 ||
    die "Old MinIO volume not found: ${OLD_MINIO_VOLUME}"

  volume_users="$(
    docker ps --filter "volume=${OLD_MINIO_VOLUME}" --format '{{.Names}}'
  )"
  [[ -z "$volume_users" ]] ||
    die "Old MinIO volume is used by running container: ${volume_users}. Stop the old stack without -v, then rerun this script"

  printf 'Detecting the locally cached old MinIO image...\n'
  detect_old_minio_image

  if docker container inspect "$TEMP_MINIO_CONTAINER" >/dev/null 2>&1; then
    die "Temporary MinIO container ${TEMP_MINIO_CONTAINER} already exists; remove it only after confirming it is safe"
  fi

  if (exec 3<>"/dev/tcp/127.0.0.1/${OLD_S3_PORT}") 2>/dev/null; then
    die "Host port ${OLD_S3_PORT} selected for temporary MinIO is already in use. Choose another OLD_S3_PORT"
  fi

  export RCLONE_CONFIG_OLD_TYPE=s3
  export RCLONE_CONFIG_OLD_PROVIDER=Minio
  export RCLONE_CONFIG_OLD_ENDPOINT="http://127.0.0.1:${OLD_S3_PORT}"
  export RCLONE_CONFIG_OLD_ACCESS_KEY_ID="$MINIO_ROOT_USER"
  export RCLONE_CONFIG_OLD_SECRET_ACCESS_KEY="$MINIO_ROOT_PASSWORD"

  export RCLONE_CONFIG_NEW_TYPE=s3
  export RCLONE_CONFIG_NEW_PROVIDER=Other
  export RCLONE_CONFIG_NEW_ENDPOINT="http://127.0.0.1:${AODT_S3_API_PORT}"
  export RCLONE_CONFIG_NEW_ACCESS_KEY_ID="$AODT_S3_ROOT_USER"
  export RCLONE_CONFIG_NEW_SECRET_ACCESS_KEY="$AODT_S3_ROOT_PASSWORD"
  export RCLONE_CONFIG_NEW_FORCE_PATH_STYLE=true
}

# Step 3: Validate Versity and classify the destination bucket.
inspect_destination() {
  local destination_error

  step "Validate the running Versity destination"

  printf 'Checking Versity endpoint %s...\n' "$RCLONE_CONFIG_NEW_ENDPOINT"
  if ! destination_error="$(run_rclone_probe lsd new: 2>&1)"; then
    explain_destination_failure "$destination_error"
  fi

  printf 'Checking destination bucket %s...\n' "$S3_BUCKET"
  if destination_error="$(
    run_rclone_probe lsd "new:${S3_BUCKET}" 2>&1
  )"; then
    DESTINATION_BUCKET_EXISTS=1
    if ! DESTINATION_SIZE="$(run_rclone size "new:${S3_BUCKET}")"; then
      die "Could not inspect existing Versity destination bucket ${S3_BUCKET}"
    fi
    printf 'Destination bucket already exists.\n%s\n' "$DESTINATION_SIZE"
    printf 'WARNING: Matching destination keys can be overwritten.\n'
    printf 'Overwrite confirmation will be required after source inspection.\n'
  elif bucket_is_missing "$destination_error"; then
    DESTINATION_BUCKET_EXISTS=0
    printf 'Destination bucket does not exist and will be created after confirmation.\n'
  else
    explain_destination_failure "$destination_error"
  fi
}

# Step 4: Serve the old volume temporarily and inspect its bucket.
start_and_inspect_source() {
  local last_source_error=""
  local source_bucket_error=""
  local source_buckets=""
  local source_ready=0

  step "Start temporary MinIO and inspect the source"

  printf 'Starting %s from volume %s on %s...\n' \
    "$TEMP_MINIO_CONTAINER" "$OLD_MINIO_VOLUME" \
    "$RCLONE_CONFIG_OLD_ENDPOINT"
  if ! docker create --pull=never --user 0:0 \
    --name "$TEMP_MINIO_CONTAINER" \
    --cidfile "$TEMP_MINIO_CIDFILE" \
    -p "127.0.0.1:${OLD_S3_PORT}:9000" \
    -v "${OLD_MINIO_VOLUME}:/data" \
    -e MINIO_ROOT_USER \
    -e MINIO_ROOT_PASSWORD \
    "$OLD_MINIO_IMAGE_ID" server /data >/dev/null; then
    die "Failed to create temporary MinIO container"
  fi
  TEMP_MINIO_ID="$(<"$TEMP_MINIO_CIDFILE")"
  TEMP_MINIO_STARTED=1
  if ! docker start "$TEMP_MINIO_ID" >/dev/null; then
    print_temporary_minio_logs
    die "Failed to start temporary MinIO"
  fi

  printf 'Waiting for temporary MinIO...'
  for _ in {1..30}; do
    if source_buckets="$(
      run_rclone_probe lsd old: 2>&1
    )"; then
      source_ready=1
      break
    else
      last_source_error="$source_buckets"
    fi
    if ! temporary_minio_running; then
      printf '\n' >&9
      printf '%s\n' "$last_source_error" >&9
      print_temporary_minio_logs
      die "Temporary MinIO exited before becoming ready"
    fi
    printf '.'
    sleep 2
  done
  printf '\n'
  if ((source_ready == 0)); then
    printf '%s\n' "$last_source_error" >&9
    print_temporary_minio_logs
    die "Temporary MinIO did not become ready"
  fi

  if ! source_bucket_error="$(
    run_rclone_probe lsd "old:${S3_BUCKET}" 2>&1
  )"; then
    if bucket_is_missing "$source_bucket_error"; then
      printf 'Source bucket %s was not found in temporary MinIO.\n' \
        "$S3_BUCKET" >&2
      printf 'Available source buckets:\n%s\n' \
        "${source_buckets:-  <none>}" >&2
      die "Select an available source bucket with S3_BUCKET"
    fi
    printf '%s\n' "$source_bucket_error" >&2
    die "Could not access old MinIO source bucket ${S3_BUCKET}"
  fi

  if ! SOURCE_SIZE="$(run_rclone size "old:${S3_BUCKET}")"; then
    die "Could not inspect old MinIO source bucket ${S3_BUCKET}"
  fi
  printf '%s\n' "$SOURCE_SIZE"
}

# Step 5: Show the plan and require a state-appropriate confirmation.
confirm_migration() {
  local confirmation
  local size_line

  step "Review and confirm the migration"

  cat <<SUMMARY
Source volume:    ${OLD_MINIO_VOLUME}
Source endpoint:  ${RCLONE_CONFIG_OLD_ENDPOINT}
Destination:      ${RCLONE_CONFIG_NEW_ENDPOINT}
Bucket:           ${S3_BUCKET}
Transfers:        ${RCLONE_TRANSFERS}
MinIO image:      ${OLD_MINIO_IMAGE_REF}
MinIO image ID:   ${OLD_MINIO_IMAGE_ID}
Rclone image:     ${RCLONE_IMAGE}
Verification:     byte-level rclone check --download

Destination-only objects and the old MinIO volume will be preserved.
SUMMARY

  if ((DESTINATION_BUCKET_EXISTS == 1)); then
    CONFIRMATION_TOKEN="MIGRATE INTO EXISTING"
    printf '\n================================================================\n'
    printf '!!! WARNING: DESTINATION BUCKET ALREADY EXISTS !!!\n'
    printf '================================================================\n'
    printf 'Destination bucket: %s\n' "$S3_BUCKET"
    while IFS= read -r size_line; do
      printf '  %s\n' "$size_line"
    done <<<"$DESTINATION_SIZE"
    printf '\nOBJECTS WITH MATCHING KEYS CAN BE OVERWRITTEN.\n'
    printf 'Destination-only objects will remain unchanged.\n'
    printf '================================================================\n'
    printf 'To accept this risk, type exactly:\n  %s\n> ' \
      "$CONFIRMATION_TOKEN"
  else
    CONFIRMATION_TOKEN="MIGRATE"
    printf '\nDestination bucket %s will be created before copying.\n' \
      "$S3_BUCKET"
    printf 'Type %s to continue: ' "$CONFIRMATION_TOKEN"
  fi

  IFS= read -r confirmation || die "Could not read confirmation"
  [[ "$confirmation" == "$CONFIRMATION_TOKEN" ]] ||
    die "Migration cancelled; expected exact confirmation: ${CONFIRMATION_TOKEN}"
}

# Step 6: Create a missing bucket if needed, then stream with rclone copy.
copy_objects() {
  local destination_error

  step "Stream objects from MinIO to Versity"

  if ((DESTINATION_BUCKET_EXISTS == 0)); then
    if destination_error="$(
      run_rclone_probe lsd "new:${S3_BUCKET}" 2>&1
    )"; then
      die "Destination bucket ${S3_BUCKET} appeared after confirmation. Rerun the script and confirm with MIGRATE INTO EXISTING"
    elif ! bucket_is_missing "$destination_error"; then
      explain_destination_failure "$destination_error"
    fi

    printf 'Creating destination bucket %s in Versity...\n' "$S3_BUCKET"
    if ! run_rclone mkdir "new:${S3_BUCKET}"; then
      die "Could not create destination bucket ${S3_BUCKET} in Versity"
    fi
    DESTINATION_BUCKET_EXISTS=1
  fi

  printf 'Copying old:%s to new:%s...\n' "$S3_BUCKET" "$S3_BUCKET"
  if ! run_rclone copy "old:${S3_BUCKET}" "new:${S3_BUCKET}" \
    --progress --transfers "$RCLONE_TRANSFERS"; then
    die "Streaming copy from old MinIO to Versity failed"
  fi
}

# Step 7: Verify source coverage, stop temporary MinIO, keep the old volume.
verify_and_finish() {
  step "Verify the copy and clean up temporary MinIO"

  printf 'Comparing every source object with Versity byte-for-byte...\n'
  if ! run_rclone check "old:${S3_BUCKET}" "new:${S3_BUCKET}" \
    --one-way --download; then
    die "Verification between old MinIO and Versity failed"
  fi

  stop_temporary_minio || die "Could not stop temporary MinIO"

  cat <<RESULT

Migration and byte-level verification completed.
The old data remains in Docker volume:
  ${OLD_MINIO_VOLUME}

After independently verifying the application, you may delete that old copy
with this optional destructive command:
  docker volume rm ${OLD_MINIO_VOLUME}
RESULT
}

main() {
  collect_settings
  validate_setup
  inspect_destination
  start_and_inspect_source
  confirm_migration
  copy_objects
  verify_and_finish
}

main "$@"

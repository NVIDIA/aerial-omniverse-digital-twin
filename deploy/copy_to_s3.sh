#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# Upload a local directory to the aerial-data bucket on local S3 (Versity).
#
# Usage:
#   ./deploy/copy_to_s3.sh <source_dir> [s3_prefix]
#
# Examples:
#   ./deploy/copy_to_s3.sh ~/my_assets test_data
#   ./deploy/copy_to_s3.sh ~/maps test_data/maps
#
# The local stack must be running (./deploy/up.sh) before copying.
#
# Environment variables:
#   S3_ENDPOINT         — S3 endpoint (default: http://localhost:9000)
#                         Set to the worker host when running remotely, e.g.:
#                         S3_ENDPOINT=http://worker-host:9000 ./deploy/copy_to_s3.sh ...
#   AODT_S3_ROOT_USER     — local S3 access key (default: aodtadmin)
#   AODT_S3_ROOT_PASSWORD — local S3 secret key (default: aodtadmin)

set -e

SOURCE_DIR="${1:?Usage: $0 <source_dir> [s3_prefix]}"
S3_PREFIX="${2:-test_data}"
BUCKET="aerial-data"

S3_ENDPOINT="${S3_ENDPOINT:-http://localhost:9000}"
AODT_S3_ROOT_USER="${AODT_S3_ROOT_USER:-aodtadmin}"
AODT_S3_ROOT_PASSWORD="${AODT_S3_ROOT_PASSWORD:-aodtadmin}"

AWS_CLI_IMAGE="public.ecr.aws/aws-cli/aws-cli:2.31.31@sha256:daec416541a042d97761ba68fa5f2f073f22ce0aec098d4ba05051e81211fe49"

SOURCE_DIR="$(realpath "${SOURCE_DIR}")"

if [[ ! -d "${SOURCE_DIR}" ]]; then
    echo "Error: source directory does not exist: ${SOURCE_DIR}"
    exit 1
fi

echo "Copying to S3:"
echo "  Source : ${SOURCE_DIR}"
echo "  Target : ${S3_ENDPOINT}/${BUCKET}/${S3_PREFIX}"
echo ""

# Write AWS config to a temp directory so credentials are never passed as
# command-line arguments (visible in ps/audit logs) or injected into the
# container environment.  The directory is removed on exit via trap.
AWS_DIR="$(mktemp -d)"
trap 'rm -rf "$AWS_DIR"' EXIT
chmod 700 "$AWS_DIR"
cat > "$AWS_DIR/credentials" <<EOF
[default]
aws_access_key_id = ${AODT_S3_ROOT_USER}
aws_secret_access_key = ${AODT_S3_ROOT_PASSWORD}
EOF
cat > "$AWS_DIR/config" <<EOF
[default]
region = us-east-1
s3 =
    addressing_style = path
EOF
chmod 600 "$AWS_DIR/credentials" "$AWS_DIR/config"

# Use the AWS CLI via Docker to avoid requiring a local install.
DOCKER_NETWORK=()
if [[ "${S3_ENDPOINT}" =~ localhost|127\.0\.0\.1 ]]; then
    DOCKER_NETWORK=(--network host)
fi

docker run --rm \
    "${DOCKER_NETWORK[@]}" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e AWS_SHARED_CREDENTIALS_FILE=/aws/credentials \
    -e AWS_CONFIG_FILE=/aws/config \
    -e AWS_EC2_METADATA_DISABLED=true \
    -e AWS_PAGER= \
    -e "S3_ENDPOINT=${S3_ENDPOINT}" \
    -e "BUCKET=${BUCKET}" \
    -e "S3_PREFIX=${S3_PREFIX}" \
    -v "${AWS_DIR}:/aws:ro" \
    -v "${SOURCE_DIR}:/data:ro" \
    --entrypoint /bin/sh \
    "${AWS_CLI_IMAGE}" \
    -c '(aws --endpoint-url "$S3_ENDPOINT" s3api head-bucket --bucket "$BUCKET" ||
         aws --endpoint-url "$S3_ENDPOINT" s3 mb "s3://$BUCKET") &&
        aws --endpoint-url "$S3_ENDPOINT" s3 sync /data "s3://$BUCKET/$S3_PREFIX" &&
        echo Done.'

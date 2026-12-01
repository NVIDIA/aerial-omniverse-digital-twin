#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# Upload a local directory to S3, auto-detecting gzipped files and setting
# Content-Encoding + Content-Type headers appropriately.
#
# Every file is uploaded. Gzip-compressed files get Content-Encoding: gzip.
#
# Usage:
#   S3_ENDPOINT=<url> AWS_ACCESS_KEY_ID=<key> AWS_SECRET_ACCESS_KEY=<secret> \
#     ./scripts/upload_tiles_s3.sh <local_dir> <s3://bucket/prefix>
#
# Examples:
#   ./scripts/upload_tiles_s3.sh "$AODT_GIS_DATA/tokyo/viz" s3://scenes/tokyo
#   ./scripts/upload_tiles_s3.sh "$AODT_GIS_DATA/golden/viz/tiles" s3://scenes/golden/tiles
#   ./scripts/upload_tiles_s3.sh "$AODT_GIS_DATA/output" s3://bucket/output
#
# Prerequisites:
#   - AWS CLI installed
#
# Defaults when variables are omitted:
#   S3_ENDPOINT=http://localhost:9000
#   AWS_ACCESS_KEY_ID=aodtadmin
#   AWS_SECRET_ACCESS_KEY=aodtadmin

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <local_dir> <s3://bucket/prefix>"
    echo "  local_dir : any local directory to upload"
    echo "  dest      : S3 URI, e.g. s3://bucket/prefix"
    exit 1
fi

SRC="${1%/}"
DEST="${2%/}"

if [[ ! -d "$SRC" ]]; then
    echo "ERROR: directory not found: $SRC"
    exit 1
fi

if [[ "${DEST}" != s3://* ]]; then
    echo "ERROR: destination must be an s3:// URI, got: ${DEST}"
    exit 1
fi

S3_ENDPOINT="${S3_ENDPOINT:-http://localhost:9000}"
export AWS_ACCESS_KEY_ID="${AWS_ACCESS_KEY_ID:-aodtadmin}"
export AWS_SECRET_ACCESS_KEY="${AWS_SECRET_ACCESS_KEY:-aodtadmin}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
export AWS_EC2_METADATA_DISABLED=true
export AWS_PAGER=""

# Isolate path-style addressing so this helper does not rewrite ~/.aws/config.
# Local Versity does not serve virtual-hosted URLs such as bucket.localhost.
AWS_DIR="$(mktemp -d)"
trap 'rm -rf "$AWS_DIR"' EXIT
cat > "$AWS_DIR/config" <<EOF
[default]
region = ${AWS_DEFAULT_REGION}
s3 =
    addressing_style = path
EOF
export AWS_CONFIG_FILE="$AWS_DIR/config"

is_gzipped() {
    # Gzip magic bytes: 1f 8b
    local magic
    magic=$(head -c 2 "$1" | od -A n -t x1 -N 2 | tr -d ' \n' 2>/dev/null) || true
    [[ "$magic" = "1f8b" ]]
}

content_type_for() {
    case "$1" in
        *.json)    echo "application/json" ;;
        *.b3dm)    echo "application/octet-stream" ;;
        *.glb)     echo "model/gltf-binary" ;;
        *.gltf)    echo "model/gltf+json" ;;
        *.terrain) echo "application/vnd.quantized-mesh" ;;
        *.png)     echo "image/png" ;;
        *.jpg|*.jpeg) echo "image/jpeg" ;;
        *.tif|*.tiff) echo "image/tiff" ;;
        *.xml)     echo "application/xml" ;;
        *.html)    echo "text/html" ;;
        *.css)     echo "text/css" ;;
        *.js)      echo "application/javascript" ;;
        *)         echo "application/octet-stream" ;;
    esac
}

uploaded=0
gzipped=0

echo "Uploading from: $SRC"
echo "            to: $DEST"
echo ""

while IFS= read -r -d '' file; do
    rel="${file#$SRC/}"
    ct=$(content_type_for "$file")
    extra=(--content-type "${ct}" --cache-control no-cache)

    if is_gzipped "$file"; then
        extra+=(--content-encoding gzip)
        gzipped=$((gzipped + 1))
    fi

    aws --endpoint-url "${S3_ENDPOINT}" s3 cp "$file" "$DEST/$rel" "${extra[@]}"
    uploaded=$((uploaded + 1))
done < <(find "$SRC" -type f -print0)

echo ""
echo "Done: $uploaded files uploaded ($gzipped gzip-encoded)"

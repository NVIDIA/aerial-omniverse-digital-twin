#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# Query Iceberg Catalog
#
# This script provides easy access to query Iceberg tables using different
# catalog backends: SQLite (local), Nessie REST (multi-node), or AWS Glue.
#
# Examples:
#   ./query_iceberg_catalog.sh sql --list-only
#   ./query_iceberg_catalog.sh rest --table default.cirs --limit 10
#   ./query_iceberg_catalog.sh rest --table default.cirs --columns "ue_id,cir" --where "ue_id = 3"
#   ./query_iceberg_catalog.sh glue --describe --table default.cfrs
#

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/query_iceberg_catalog.py"

# Default values (modify as needed for your environment)
# SQLite path is relative to project root
SQLITE_URI="sqlite:///${PROJECT_ROOT}/src_py/iceberg_catalog.db"
# Nessie Iceberg REST endpoint (requires Nessie with REST enabled)
NESSIE_URI=""
S3_ENDPOINT=""
S3_ACCESS_KEY=""
S3_SECRET_KEY=""
WAREHOUSE=""
AWS_REGION="us-east-1"

show_help() {
    cat << EOF
Query Iceberg Catalog

Usage: $0 <catalog-type> [options]

Catalog Types:
  sql     SQLite local catalog (for local testing)
  rest    Nessie/Polaris REST catalog (for multi-node)
  glue    AWS Glue catalog (for AWS)

Options (passed to Python script):
  --list-only           Only list namespaces and tables
  --summary             Show summary with databases, tables, and row counts
  --table <name>        Query specific table (e.g., default.cirs)
  --describe            Show table schema and metadata
  --limit <n>           Row limit for queries (default: 10)
  --namespace <name>    Filter by namespace
  --columns <cols>      Comma-separated columns to select (e.g., 'ue_id,cir,t_start')
  --where <clause>      SQL WHERE clause for filtering (e.g., 'ue_id = 3')
  --drop <table>        Drop a table (use to clean up stale metadata)
  --drop-namespace <ns> Drop all tables in a namespace, then drop the namespace

Environment Variables:
  SQLITE_URI            SQLite catalog URI (default: sqlite:///iceberg_catalog.db)
  NESSIE_URI            Nessie server URI (default: http://localhost:19120/iceberg/)
  S3_ENDPOINT           S3 endpoint (default: http://localhost:9000)
  S3_ACCESS_KEY         S3 access key (default: aodtadmin)
  S3_SECRET_KEY         S3 secret key (default: aodtadmin)
  WAREHOUSE             S3 warehouse path (default: s3://sim-data)
  AWS_REGION            AWS region for Glue (default: us-east-1)

Examples:
  # List all tables in SQLite catalog
  $0 sql --list-only

  # Show summary with row counts from Nessie
  $0 rest --summary

  # Query cirs table from SQLite catalog
  $0 sql --table default.cirs --limit 10

  # Describe table schema from Nessie
  $0 rest --table default.cirs --describe

  # Query from AWS Glue
  $0 glue --table default.cfrs

  # Drop a stale table
  $0 rest --drop default.cfrs

  # Drop an entire namespace and all its tables
  $0 sql --drop-namespace default

  # Query with column selection and filtering
  $0 rest --table default.cirs --columns "ue_id,cir" --where "ue_id = 3"

EOF
}

# Check if Python script exists
if [[ ! -f "$PYTHON_SCRIPT" ]]; then
    echo "Error: Python script not found: $PYTHON_SCRIPT"
    exit 1
fi

# Parse catalog type
CATALOG_TYPE="${1:-}"
shift 2>/dev/null || true

case "$CATALOG_TYPE" in
    sql|sqlite)
        echo "=== SQLite Local Catalog ==="
        echo "URI: ${SQLITE_URI}"
        echo "Warehouse: ${WAREHOUSE}"
        echo "S3 Endpoint: ${S3_ENDPOINT}"
        echo ""
        python3 "$PYTHON_SCRIPT" \
            --catalog-type sql \
            --catalog-uri "${SQLITE_URI}" \
            --warehouse "${WAREHOUSE}" \
            --s3-endpoint "${S3_ENDPOINT}" \
            --s3-access-key "${S3_ACCESS_KEY}" \
            --s3-secret-key "${S3_SECRET_KEY}" \
            "$@"
        ;;

    rest|nessie)
        echo "=== Nessie REST Catalog ==="
        echo "URI: ${NESSIE_URI}"
        echo "Warehouse: ${WAREHOUSE}"
        echo "S3 Endpoint: ${S3_ENDPOINT}"
        echo ""
        python3 "$PYTHON_SCRIPT" \
            --catalog-type rest \
            --catalog-uri "${NESSIE_URI}" \
            --warehouse "${WAREHOUSE}" \
            --s3-endpoint "${S3_ENDPOINT}" \
            --s3-access-key "${S3_ACCESS_KEY}" \
            --s3-secret-key "${S3_SECRET_KEY}" \
            "$@"
        ;;

    glue|aws)
        echo "=== AWS Glue Catalog ==="
        echo "Region: ${AWS_REGION}"
        echo "Warehouse: ${WAREHOUSE}"
        echo ""
        python3 "$PYTHON_SCRIPT" \
            --catalog-type glue \
            --aws-region "${AWS_REGION}" \
            --warehouse "${WAREHOUSE}" \
            --s3-access-key "${S3_ACCESS_KEY}" \
            --s3-secret-key "${S3_SECRET_KEY}" \
            "$@"
        ;;

    help|-h|--help)
        show_help
        ;;

    "")
        echo "Error: No catalog type specified"
        echo ""
        show_help
        exit 1
        ;;

    *)
        echo "Error: Unknown catalog type '$CATALOG_TYPE'"
        echo ""
        show_help
        exit 1
        ;;
esac

#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build the quickstart ISAC database, then run the ISAC example against it.
# The example runs only if the full simulation exits successfully.
set -euo pipefail

# Run from the client directory, which is the parent of this script's directory.
cd "$(dirname "$0")/.."

# Use the Python bindings from the local build when they are not installed.
export PYTHONPATH="${PWD}/build:${PWD}/build/config${PYTHONPATH:+:${PYTHONPATH}}"

YAML_FILE="tests/assets/quickstart_isac.yaml"

# The S3 object store and the Iceberg REST catalog are separate services.
#
# The example that reads the database runs on this machine and defaults to the
# local quickstart ports. S3_ENDPOINT and ICEBERG_URI in the environment
# override those defaults.
#
# The simulation worker writes the database from its own container, where
# "localhost" is the worker itself, so the service names in the YAML file are
# left alone by default. When S3_ENDPOINT or ICEBERG_URI is set, it replaces the
# matching address in the scenario, so the writer and the reader target the same
# deployment; set it to an address that both the worker and this machine reach.
READ_S3_ENDPOINT="${S3_ENDPOINT:-http://localhost:9000}"
READ_ICEBERG_URI="${ICEBERG_URI:-http://localhost:19120/iceberg}"

SIM_ARGS=()
if [[ -n "${S3_ENDPOINT:-}" ]]; then
    SIM_ARGS+=(--s3_endpoint "${S3_ENDPOINT}")
fi
if [[ -n "${ICEBERG_URI:-}" ]]; then
    SIM_ARGS+=(--iceberg_uri "${ICEBERG_URI}")
fi

python3 examples/example_full_sim.py \
    --import_option file \
    --yaml_file "${YAML_FILE}" \
    --s3_provider s3compatible \
    ${SIM_ARGS[@]+"${SIM_ARGS[@]}"}

python3 examples/example_isac.py \
    --s3_endpoint "${READ_S3_ENDPOINT}" \
    --iceberg_uri "${READ_ICEBERG_URI}"

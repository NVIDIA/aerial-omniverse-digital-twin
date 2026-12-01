#!/bin/bash -e
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

SCRIPT=$(readlink -f $0)
SCRIPT_DIR=$(dirname $SCRIPT)
PROJECT_DIR=$(dirname "$(dirname "$SCRIPT_DIR")")
WORK_DIR=$PROJECT_DIR/src_py

# Base directory for test assets (JSON configs, USD scenes, etc.).
# Override by setting AODT_ASSETS_ROOT in the environment before running this script.
# In CI and when running with compose, s3_handler.py downloads assets from
# aerial-data/test_data/ and rewrites paths in-place, so AODT_ASSETS_ROOT is
# only used as a local fallback (e.g. for offline dev).
export AODT_ASSETS_ROOT=${AODT_ASSETS_ROOT:-$PROJECT_DIR/tests}

# Serve the SUMO road network from a local OSM extract when one is available,
# so the tests don't depend on network access. Set AODT_SUMO_OSM_SOURCE_FILE
# to use a different extract. Without a usable extract, the road network is
# downloaded from the public Overpass API. A file that isn't gzip data (such
# as an un-fetched Git LFS pointer) is not usable.
DEFAULT_OSM_SOURCE_FILE="$SCRIPT_DIR/data/tokyo.osm.gz"
if [[ -z "${AODT_SUMO_OSM_SOURCE_FILE:-}" ]] && [[ -f "$DEFAULT_OSM_SOURCE_FILE" ]]; then
    if [[ "$(head -c 2 "$DEFAULT_OSM_SOURCE_FILE" | od -An -tx1 | tr -d ' \n')" = "1f8b" ]]; then
        export AODT_SUMO_OSM_SOURCE_FILE="$DEFAULT_OSM_SOURCE_FILE"
    else
        echo "WARNING: $DEFAULT_OSM_SOURCE_FILE is not gzip data (Git LFS object not fetched?); downloading OSM data from Overpass instead."
    fi
fi

# Set timeout for each test (in seconds) - adjust as needed
TIMEOUT_SECONDS=360

# Skip tests by filename pattern (use | to separate multiple patterns)
# Examples: SKIP_PATTERN="large_scene|memory_intensive|gpu_heavy"
SKIP_PATTERN="2RU_4UE_64T64R" # out of memory for dgx

pushd "$WORK_DIR"

# Initialize counters and failed tests list
total_tests=0
passed_tests=0
failed_tests=0
failed_test_files=()

echo "PYTHONPATH: $PYTHONPATH"
echo "TIMEOUT_SECONDS: $TIMEOUT_SECONDS"

if [[ -n "$SKIP_PATTERN" ]]; then
    echo "SKIP_PATTERN: $SKIP_PATTERN"
fi

echo "Running E2E tests..."
# Find all yml files in SCRIPT_DIR and loop through them
for yml_file in "$SCRIPT_DIR"/*.yml; do
    if [[ -f "$yml_file" ]]; then
        # Check if this test should be skipped by pattern
        if [[ -n "$SKIP_PATTERN" ]] && echo "$(basename "$yml_file")" | grep -qE "$SKIP_PATTERN"; then
            echo "⏭️  SKIPPING: E2E test with config: $(basename "$yml_file") (matches skip pattern)"
            continue
        fi
        
        echo "Running E2E test with config: $(basename "$yml_file")..."
        
        # Calculate relative path from WORK_DIR to the yml file
        relative_config=$(realpath --relative-to="$WORK_DIR" "$yml_file")

        # The checked-in fixtures share a sim_id so each case can reuse this database name.
        echo "Clear db data if exists..."
        clickhouse-client --host clickhouse -q "DROP DATABASE IF EXISTS em_cicd_e2e_test;"

        # Drop Iceberg namespace from Nessie so the next run can reuse the same S3 paths.
        # Without this, Nessie rejects writes to paths it already tracks even after the S3
        # objects are deleted, causing "Cannot add files that are already referenced" errors.
        ICEBERG_BASE="${NESSIE_URI:-http://nessie:19120/iceberg}"
        echo "Cleaning Nessie Iceberg namespace: em_cicd_e2e_test..."
        tables=$(curl -sf "${ICEBERG_BASE}/v1/namespaces/em_cicd_e2e_test/tables" 2>/dev/null \
            | python3 -c "import sys,json; [print(i[-1]) for i in json.load(sys.stdin).get('identifiers',[])]" \
            2>/dev/null || true)
        for table in $tables; do
            echo "  Dropping Iceberg table: ${table}"
            curl -sf -X DELETE "${ICEBERG_BASE}/v1/namespaces/em_cicd_e2e_test/tables/${table}?purgeRequested=true" \
                >/dev/null 2>&1 || true
        done
        curl -sf -X DELETE "${ICEBERG_BASE}/v1/namespaces/em_cicd_e2e_test" >/dev/null 2>&1 || true

        # Run command with timeout, show logs, and check for errors.
        # Write stdout/stderr directly to log file and tail it for live visibility.
        # This avoids the tee pipeline which hides Python's exit code ($! captures
        # tee's PID in a pipeline, not Python's).
        > /tmp/test_output.log
        python -m aodt.app.sim \
        --headless \
        --log=debug \
        --configs="$relative_config" > /tmp/test_output.log 2>&1 &

        python_pid=$!

        # Tail log to stdout so CI shows live progress
        tail -f /tmp/test_output.log &
        tail_pid=$!
        
        # Wait for completion or timeout
        wait_count=0
        timeout_exit_code=0
        
        while [[ $wait_count -lt $TIMEOUT_SECONDS ]]; do
            if ! kill -0 $python_pid 2>/dev/null; then
                # Process finished, get exit code
                wait $python_pid
                timeout_exit_code=$?
                break
            fi
            sleep 1
            wait_count=$((wait_count + 1))
        done
        
        # If still running after timeout, force kill it
        if kill -0 $python_pid 2>/dev/null; then
            echo "❌ TIMEOUT: Killing process $python_pid after ${TIMEOUT_SECONDS}s"

            # Force kill immediately with SIGKILL to avoid hanging
            kill -9 $python_pid 2>/dev/null || true
            # Also kill any remaining aodt processes
            pkill -9 -f "aodt.app.sim" 2>/dev/null || true

            timeout_exit_code=124
        fi

        # Stop the tail process
        kill $tail_pid 2>/dev/null || true
        wait $tail_pid 2>/dev/null || true
        
        echo "Process monitoring completed. Exit code: $timeout_exit_code"
        
        # Check for errors in the output
        if [[ $timeout_exit_code -eq 124 ]]; then
            echo "❌ TIMEOUT: E2E test with config: $(basename "$yml_file") exceeded ${TIMEOUT_SECONDS}s timeout"
            db_replay_return_code=1
            simulation_finished=0
        elif [[ $timeout_exit_code -ne 0 ]]; then
            # Handle other non-zero exit codes (crashes, core dumps, etc.)
            echo "❌ CRASH/ERROR: E2E test with config: $(basename "$yml_file") exited with code $timeout_exit_code"
            db_replay_return_code=1
            simulation_finished=0
        else
            if grep -q "replay_sim_from_db returned [^0]" /tmp/test_output.log; then
                db_replay_return_code=1
            else
                db_replay_return_code=0
            fi

            # also check if "Simulation has finished" is in the log
            if grep -q "Simulation finished" /tmp/test_output.log; then
                simulation_finished=1
            else
                simulation_finished=0
                echo "❌ ERROR: Simulation did not finish!"
            fi
        fi

        
        # Read the value laws off the tables the run left behind: every
        # value finite, one row per key, the frequency bins the transform
        # of the taps of the same key, and every exported path at the
        # delay of one of its taps.  A run that finished with a table of
        # not-a-number used to pass.  The mode is read from the line the
        # run itself logged: fast mode exports the panel-centre paths, so
        # the delay bound widens by the panel apertures there.
        tables_return_code=0
        if [[ $db_replay_return_code -eq 0 ]] && [[ $simulation_finished -eq 1 ]]; then
            mode_flag=""
            if grep -q "EM solver fast mode: on" /tmp/test_output.log; then
                mode_flag="--fast-mode"
            fi
            python3 "$SCRIPT_DIR/check_tables.py" \
                --host clickhouse --port 9000 --database em_cicd_e2e_test $mode_flag \
                || tables_return_code=1
        fi

        # Clean up temp file
        rm -f /tmp/test_output.log
        
        total_tests=$((total_tests + 1))
        
        if [[ $db_replay_return_code -eq 0 ]] && [[ $simulation_finished -eq 1 ]] \
           && [[ $tables_return_code -eq 0 ]]; then
            echo "✅ SUCCESS: E2E test with config: $(basename "$yml_file")"
            passed_tests=$((passed_tests + 1))
        else
            echo "❌ FAILED: E2E test with config: $(basename "$yml_file") (exit code: $db_replay_return_code, timeout: $timeout_exit_code, tables: $tables_return_code)"
            failed_tests=$((failed_tests + 1))
            failed_test_files+=("$(basename "$yml_file")")
            
            # Exit on first failure unless CONTINUE_ON_FAILURE is set
            if [[ -z "${CONTINUE_ON_FAILURE}" ]]; then
                exit 1
            fi

        fi
        echo "----------------------------------------------"
    fi
done

echo "-------------Completed E2E Test---------------------------"
echo "📊 SUMMARY:"
echo "  Total tests: $total_tests"
echo "  Passed: $passed_tests"
echo "  Failed: $failed_tests"

if [[ $failed_tests -gt 0 ]]; then
    echo "❌ Overall result: FAILED ($failed_tests out of $total_tests failed)"
    echo "Failed test files:"
    for failed_file in "${failed_test_files[@]}"; do
        echo "  - $failed_file"
    done

    popd
    exit 1
else
    echo "✅ Overall result: ALL TESTS PASSED"
    popd
    exit 0
fi

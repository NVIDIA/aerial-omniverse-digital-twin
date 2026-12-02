#! /bin/bash -ex
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


echo Running FE Tests

# grab current working directory
root_dir=$(pwd)

cd build
echo PYTHONPATH=$PYTHONPATH
echo Running python bindings tests
time {
    python --version
    flake8 --version
    black --version
    mypy --version
    pylint --version
    cmake --build . -t test_fetcher_all
    cmake --build . -t test_ctx_builder_all
    cmake --build . -t test_em_all
    cmake --build . -t test_db_all
    cmake --build . -t test_connector_all
    cmake --build . -t test_stage_all
    cmake --build . -t test_utils_all
    cmake --build . -t test_sim_all
    cmake --build . -t test_logger_all
    cmake --build . -t test_calibration_all
    cmake --build . -t test_dt_server_all
    cmake --build . -t app_all
    cmake --build . -t sphinx_docs
    cmake --build . -t aodt_wheel_test
}
echo Done running python binding tests

echo Running C++ unit tests
time {
    ./tests/tests "[clickhouse]"
    echo tests clickhouse return $?
    ./tests/tests "[emsolver]"
    echo tests emsolver return $?

    # Retain the registered native logger test that previously ran as a side
    # effect of the removed broad sanitizer selector.
    ctest --output-on-failure --no-tests=error \
        -R '^asim\.logger$'

    ../tests/clear_tables.sh
    echo clear_tables return $?
}
echo Done running C++ unit tests

echo Running example tests
time {
    cd ../examples
    PYTHONPATH=$PYTHONPATH:../build/examples/ python3 -m pytest test_extract_CIR_CFR.py
}
echo Done running example tests

echo Running profiler
# was unable to put the export in the time block, so leaving it out
pushd $root_dir/build
export NSYS_RECIPES_PATH=$(dirname $(realpath `which nsys`))/python/packages:\
$(dirname $(realpath `which nsys`))/python/packages/nsys_recipe/recipes:\
/opt/nvidia/aodt_sim/tools:$PYTHONPATH

date_time=$(date +"%Y-%m-%d_%H-%M-%S")
time {
    nsys profile -o "tests_emsolver_${date_time}" ./tests/tests "[emsolver]"
    PYTHONPATH=$NSYS_RECIPES_PATH python ../tools/top_level_nvtx_summary.py --input "tests_emsolver_${date_time}.nsys-rep" --regions "runEMSolver" "runEMCalculation for Tx 1"
}
popd
echo Done running profiler

cd  ..
time {
    echo Running E2E tests...
    ./tests/headless_e2e/run_e2e_tests.sh
    echo E2E tests completed
}

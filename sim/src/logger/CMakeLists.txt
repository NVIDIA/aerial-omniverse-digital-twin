# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(logger lib/logger.cpp)
target_include_directories(logger PUBLIC api)
# Staging-only: co-locate liblogger.so with the prebuilt calibration
# .so files (sim/src_py/aodt/calibration/CMakeLists.txt) so their baked
# $ORIGIN RPATH finds it -- see internal/publish_code.sh for why this
# patch is applied here instead of living in the source CMakeLists.txt.
set_target_properties(logger PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/src_py/aodt")

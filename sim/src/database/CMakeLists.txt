# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_library(ZSTD_LIB NAMES zstd zstdstatic
    HINTS /usr/local/lib /usr/lib/x86_64-linux-gnu REQUIRED)

add_library(clickhouse lib/clickhouse.cpp lib/database.cpp)
target_link_libraries(clickhouse
  PRIVATE CUDA::cudart aerial_emsolver aerial_mm logger shared_headers
  PUBLIC clickhouse-cpp-lib lz4 ${ZSTD_LIB} cityhash)
target_include_directories(clickhouse PUBLIC api)
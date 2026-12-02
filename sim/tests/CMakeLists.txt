# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

Include(FetchContent)

set(CMAKE_CXX_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

add_executable(tests
  test_clickhouse.cpp
  test_emsolver.cpp
  database_tests.cpp
)

target_link_libraries(tests
  logger
  aerial_emsolver
  aerial_mm
  CUDA::cudart
  clickhouse
  shared_headers
  Catch2::Catch2WithMain
)

target_compile_options(tests
  PRIVATE
  -Wno-deprecated
)

add_executable(create_db_tables
  create_db_tables_main.cpp
)

target_link_libraries(create_db_tables
  clickhouse
  aerial_mm
  aerial_emsolver
  shared_headers
  logger
  CUDA::cudart
)

target_compile_options(create_db_tables
  PRIVATE
  -Wno-deprecated
)

add_subdirectory(logger)

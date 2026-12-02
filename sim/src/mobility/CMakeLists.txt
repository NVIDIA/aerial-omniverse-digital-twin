# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(aerial_mm STATIC)
set_property(TARGET aerial_mm PROPERTY POSITION_INDEPENDENT_CODE ON)
target_sources(
  aerial_mm
  PRIVATE lib/mobility_state.cpp
          lib/mobility_state_impl.cpp
          lib/generate_trajectories.cpp
          lib/generate_users.cpp
          lib/sample_trajectories.cpp
          lib/sample.cpp
          lib/user.cpp
          lib/scatterer.cpp
          lib/urban_mobility_utils.cpp
          lib/utils.cpp
          lib/waypoint.cpp)

target_include_directories(aerial_mm PUBLIC api PRIVATE lib lib/navigation_mesh)

target_link_libraries(
  aerial_mm
  PRIVATE logger 
          CUDA::cudart)

target_link_libraries(
        aerial_mm
        PUBLIC
        shared_headers
        fmt::fmt-header-only
        tl::expected
        range-v3)

if(BUILD_ASIM_TESTS)
    enable_testing()
    add_executable(mobility_tests tests/user_tests.cpp tests/path_tests.cpp)

    target_include_directories(mobility_tests PRIVATE lib)

    target_link_libraries(
            mobility_tests
            PRIVATE
            aerial_mm
            CUDA::cudart # cuda_runtime.h
            logger # logger
            Catch2::Catch2WithMain)

    add_test(NAME aodt.mobility COMMAND mobility_tests)
endif()

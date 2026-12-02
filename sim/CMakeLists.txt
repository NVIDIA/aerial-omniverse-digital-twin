# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.26.0)

# Must run before project(... LANGUAGES CUDA).
#
# Defaulting to "native" would abort configure in any GPU-less container.
# Default to a fixed multi-arch list instead.
include(cmake/cuda_architectures.cmake)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES ${AODT_DEFAULT_CUDA_ARCHITECTURES} CACHE STRING
      "Specify CUDA Architecture to compile")
elseif("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "native")
  # Resolved below, once CMAKE_CUDA_ARCHITECTURES_NATIVE exists post-project().
else()
  message(STATUS "Initial CURRENT CMAKE_CUDA_ARCH=${CMAKE_CUDA_ARCHITECTURES}")
endif()

project(aerial_ov_optix LANGUAGES CXX CUDA)

# On detection failure CMAKE_CUDA_ARCHITECTURES_NATIVE is empty (older CMake
# put an error string there instead), so check for a real value, not text.
if ("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "native")
  if (NOT CMAKE_CUDA_ARCHITECTURES_NATIVE MATCHES "^[0-9]")
    message(WARNING
      "-DCMAKE_CUDA_ARCHITECTURES=native requested but no GPU is visible; "
      "falling back to ${AODT_DEFAULT_CUDA_ARCHITECTURES}.")
    set(CMAKE_CUDA_ARCHITECTURES ${AODT_DEFAULT_CUDA_ARCHITECTURES})
  endif ()
endif ()

# cmake-cpm/CPM.cmake - a CMake FetchContent wrapper
# per: https://github.com/cpm-cmake/CPM.cmake/wiki/Downloading-CPM.cmake-in-CMake
# download CPM.cmake
file(
        DOWNLOAD
        https://github.com/cpm-cmake/CPM.cmake/releases/download/v0.40.0/CPM.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/cmake/CPM.cmake
        EXPECTED_HASH SHA256=7b354f3a5976c4626c876850c93944e52c83ec59a159ae5de5be7983f0e17a2a
)
include(${CMAKE_CURRENT_BINARY_DIR}/cmake/CPM.cmake)

# emsolver defaults USE_CXX11_ABI to 0; override it here so
# the emsolver and all other targets use the same ABI (compiler default = 1).
set(USE_CXX11_ABI 1 CACHE BOOL "Use CXX11 ABI" FORCE)

include(cmake/3rdparty.cmake)

# Clang format handling here. external/clang-format-tools is a monorepo-root
# submodule (../external/clang-format-tools from here) — not present inside
# the sim-only Docker build context used by ci/build_prebuilts.sh, so this is
# optional rather than a hard include.
find_program(_CLANG_FORMAT clang-format)
if(_CLANG_FORMAT AND EXISTS "${PROJECT_SOURCE_DIR}/../external/clang-format-tools/cmake/clang-format-util.cmake")
    include("${PROJECT_SOURCE_DIR}/../external/clang-format-tools/cmake/clang-format-util.cmake")
    # Read directories from config file
    set(directories "${PROJECT_SOURCE_DIR}/tools/format-directories.txt")
    execute_process(
            COMMAND cat ${directories}
            OUTPUT_VARIABLE directories_content
            OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    string(REPLACE "\n" ";" all_dirs "${directories_content}")
    add_clang_format_target(TARGET_PREFIX aodt
                            DIRS          ${all_dirs})
else()
    message(STATUS "clang-format not found or clang-format-tools missing, formatting target disabled")
endif()


find_package(CUDAToolkit REQUIRED)
message(STATUS "AODT Root CURRENT CMAKE_CUDA_ARCH=${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "AODT Root CMAKE_CUDA_ARCHITECTURES_NATIVE: ${CMAKE_CUDA_ARCHITECTURES_NATIVE}")

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development)

option(BUILD_SHARED_LIBS "Build shared libs" ON)

option(ENABLE_CCACHE "Enable compiler cache" ON)
if (ENABLE_CCACHE)
  find_program(CCACHE_FOUND "ccache")
  if (NOT CCACHE_FOUND)
      message(FATAL_ERROR "Failed to find program ccache.  You may need to install it.")
  endif()

  set(CMAKE_C_COMPILER_LAUNCHER ccache)
  set(CMAKE_CXX_COMPILER_LAUNCHER ccache)
  set(CMAKE_CUDA_COMPILER_LAUNCHER ccache)
  message(STATUS "Enabled ccache")
endif()

set(CMAKE_INSTALL_RPATH $ORIGIN)
set(CMAKE_SKIP_INSTALL_ALL_DEPENDENCY ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Choose the type of build, options are: Debug Release RelWithDebInfo." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo")
endif(NOT CMAKE_BUILD_TYPE)

message(STATUS "Using CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")

if(WIN32)
	add_compile_definitions(NOMINMAX)
endif()

include(CTest)

# Discover USD (pxr) C++ headers and libs.
# Prefer the USD_INCLUDE_DIR/USD_LIB_DIR env vars (set by Dockerfile when
# building from source), then fall back to the usd-core pip package location.
if(DEFINED ENV{USD_INCLUDE_DIR} AND DEFINED ENV{USD_LIB_DIR})
  set(USD_INCLUDE_DIR "$ENV{USD_INCLUDE_DIR}" CACHE PATH "USD/pxr include directory" FORCE)
  set(USD_LIB_DIR     "$ENV{USD_LIB_DIR}"     CACHE PATH "USD/pxr library directory" FORCE)
else()
  execute_process(
    COMMAND python3 -c "import pxr, os; print(os.path.dirname(pxr.__file__))"
    OUTPUT_VARIABLE PXR_PYTHON_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PXR_PYTHON_RESULT
  )
  if(NOT PXR_PYTHON_RESULT EQUAL 0)
    message(FATAL_ERROR "Could not find USD headers. Set USD_INCLUDE_DIR/USD_LIB_DIR or install usd-core.")
  endif()
  set(USD_INCLUDE_DIR "${PXR_PYTHON_DIR}/include" CACHE PATH "USD/pxr include directory" FORCE)
  set(USD_LIB_DIR     "${PXR_PYTHON_DIR}/libs"    CACHE PATH "USD/pxr library directory" FORCE)
endif()
message(STATUS "USD include: ${USD_INCLUDE_DIR}")
message(STATUS "USD libs:    ${USD_LIB_DIR}")


add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Werror>)
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wno-error=cpp>)
add_compile_options($<$<COMPILE_LANGUAGE:C>:-Werror>)
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings>)
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

option(PROFILING_ENABLED "Enable line-information for profiling kernels as well as nvtx regions")
if (PROFILING_ENABLED)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
  set (NVTX_ENABLED ON CACHE BOOL "Enable NVTX" FORCE)
endif()
if(CMAKE_BUILD_TYPE MATCHES "Debug")
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
endif()
################################################################################
# Connector part

# Preserve the dependency versions already used by the pure-EM build path.
include(FetchContent)
FetchContent_Declare(
    clickhouse-cpp-lib
    GIT_REPOSITORY https://github.com/ClickHouse/clickhouse-cpp
    GIT_TAG        v2.5.1)
FetchContent_MakeAvailable(clickhouse-cpp-lib)
set_property(TARGET clickhouse-cpp-lib PROPERTY POSITION_INDEPENDENT_CODE ON)
FetchContent_Declare(
    fmt
    GIT_REPOSITORY https://github.com/fmtlib/fmt.git
    GIT_TAG        10.2.1)
FetchContent_MakeAvailable(fmt)

if (PROFILING_ENABLED)
  add_definitions(-DAERIALSIM_NVTX_ON)
endif()

# The fetched dependencies' own tests stay out of this build.
set(BUILD_TESTING OFF) # to turn off enable_testing() in all subdirectories

# pybind11 for the Python modules (src_py/aodt, examples, the calibration
# binding): the CMake package of the interpreter's own pybind11 (the devel
# image installs it), found here so its targets reach every subdirectory, as
# client/ and the calibration's configure find it.
execute_process(
  COMMAND ${Python_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
  OUTPUT_VARIABLE _PYBIND11_CMAKE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
if(_PYBIND11_CMAKE_DIR)
  set(pybind11_DIR "${_PYBIND11_CMAKE_DIR}")
endif()
find_package(pybind11 CONFIG REQUIRED)

# Handle the case of using a pre-built emsolver
if (IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/emsolver)
  message(STATUS "using emsolver")
  add_subdirectory(emsolver)
  set(EMSOLVER_INSTALL_TARGET aerial_emsolver)
else()
  set(EMSOLVER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/external/aerial_emsolver_api)
  if (NOT IS_DIRECTORY ${EMSOLVER_DIR})
    message(FATAL_ERROR "Did not find ${EMSOLVER_DIR}")
  endif()
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(_EMSOLVER_ARCH "aarch64")
  else()
    set(_EMSOLVER_ARCH "x86_64")
  endif()
  set(PREBUILT_EMSOLVER_SO ${EMSOLVER_DIR}/${_EMSOLVER_ARCH}/libaerial_emsolver.so)
  message(STATUS "Using pre-built emsolver ${PREBUILT_EMSOLVER_SO} (arch: ${_EMSOLVER_ARCH})")
  add_library(aerial_emsolver INTERFACE)
  target_link_libraries(aerial_emsolver INTERFACE ${PREBUILT_EMSOLVER_SO})
  target_include_directories(aerial_emsolver INTERFACE ${EMSOLVER_DIR}/api)

  # IMPORTED cmake targets cannot have an install target so we install(FILES) instead
  set(EMSOLVER_INSTALL_TARGET "")
  install(FILES ${PREBUILT_EMSOLVER_SO} COMPONENT aodt_all DESTINATION ${CMAKE_BINARY_DIR}/install)
  install(FILES ${PREBUILT_EMSOLVER_SO} COMPONENT py_all DESTINATION ${CMAKE_BINARY_DIR}/py_install/aodt/emsolver)
endif()

# backend components
option(BUILD_ASIM_TESTS "Build ASIM Tests" OFF)
option(ASIM_EMSOLVER_DUMP_ENABLED "Add dumping to asim_loop" OFF)

# HDF5 is installed in the container. On Ubuntu 22.04 it lands in a
# non-standard path that we need to add to CMAKE_PREFIX_PATH.
list(APPEND CMAKE_PREFIX_PATH /usr/lib/x86_64-linux-gnu/hdf5/serial)
find_package(HDF5 REQUIRED COMPONENTS C CXX)
message(STATUS "Using HDF5 CXX libraries: ${HDF5_CXX_LIBRARIES}")

set(BUILD_DOCS OFF)
set(BUILD_EXTERNALS ON)

add_subdirectory(src)
add_subdirectory(examples)
add_subdirectory(src_py/aodt)

if(BUILD_ASIM_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

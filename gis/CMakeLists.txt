# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.17)
cmake_policy(SET CMP0135 NEW)
cmake_policy(SET CMP0072 NEW)


project(aodt_gis LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING
    "Choose the type of build, options are: Debug Release RelWithDebInfo."
    FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
    "Debug" "Release" "RelWithDebInfo")
endif(NOT CMAKE_BUILD_TYPE)

include(FetchContent)

set(LIBCITYGML_USE_GDAL OFF CACHE BOOL "Disable GDAL usage by LIBCITYGML" FORCE)
set(LIBCITYGML_TESTS OFF CACHE BOOL "Disable LIBCITYGML test" FORCE)
set(LIBCITYGML_USE_OPENGL OFF CACHE BOOL "Disable OPENGL" FORCE)
set(LIBCITYGML_TESTS OFF)

FetchContent_Declare(
  libcitygml
  GIT_REPOSITORY https://github.com/jklimke/libcitygml.git
  GIT_TAG        v2.5.3
)


FetchContent_MakeAvailable(libcitygml)

# Header-only deps: populate sources without configuring their CMake projects.
FetchContent_Declare(
  libosmium
  GIT_REPOSITORY https://github.com/osmcode/libosmium.git
  GIT_TAG        v2.23.1
)
FetchContent_Declare(
  protozero
  GIT_REPOSITORY https://github.com/mapbox/protozero.git
  GIT_TAG        v1.8.1
)
FetchContent_GetProperties(libosmium)
if(NOT libosmium_POPULATED)
  FetchContent_Populate(libosmium)
endif()
FetchContent_GetProperties(protozero)
if(NOT protozero_POPULATED)
  FetchContent_Populate(protozero)
endif()

# 2D polygon booleans (building_part_compose): compile the Clipper2 lib.
set(CLIPPER2_UTILS OFF CACHE BOOL "" FORCE)
set(CLIPPER2_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CLIPPER2_TESTS OFF CACHE BOOL "" FORCE)
set(CLIPPER2_USINGZ OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  Clipper2
  GIT_REPOSITORY https://github.com/AngusJohnson/Clipper2.git
  GIT_TAG        Clipper2_1.4.0
  SOURCE_SUBDIR  CPP
)
FetchContent_MakeAvailable(Clipper2)

# Robust, guaranteed-2-manifold 3D mesh booleans (building_part_compose): union
# per-part prisms into a single watertight shell. We only use the 3D API
# (Extrude + BatchBoolean), so disable the 2D CrossSection module -- that is the
# only part that pulls in Clipper2, and disabling it avoids both a target clash
# with our own Clipper2 and manifold's pinned-Clipper2 version requirement.
# Build it static (into the pybind module) with no tests/bindings.
set(MANIFOLD_CROSS_SECTION OFF CACHE BOOL "" FORCE)
set(MANIFOLD_TEST OFF CACHE BOOL "" FORCE)
set(MANIFOLD_CBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_PYBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_PAR OFF CACHE BOOL "" FORCE)
set(MANIFOLD_DOWNLOADS OFF CACHE BOOL "" FORCE)
set(_AODT_SAVED_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
FetchContent_Declare(
  manifold
  GIT_REPOSITORY https://github.com/elalish/manifold.git
  GIT_TAG        v3.5.2
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(manifold)
set(BUILD_SHARED_LIBS ${_AODT_SAVED_BUILD_SHARED_LIBS})

find_package(pxr REQUIRED PATHS /usr/local/OpenUSD/)

if(WIN32)
  add_compile_definitions(NOMINMAX)
endif()

add_subdirectory(src/python)

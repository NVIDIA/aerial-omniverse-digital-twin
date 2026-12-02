# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FetchContent_Declare(
  pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG v2.12.0
)

FetchContent_MakeAvailable(pybind11)

pybind11_add_module(geometry_tools
  geometry_tools.cpp
)

target_include_directories(geometry_tools
  PRIVATE
)

target_compile_definitions(geometry_tools
PUBLIC
  -DNO_CUDA
)


pybind11_add_module(tessellation_tools
  tessellation_tools.cpp
)

target_include_directories(tessellation_tools
  PRIVATE
  ${CMAKE_SOURCE_DIR}/src
)

target_compile_definitions(tessellation_tools
PUBLIC
  -DNO_CUDA
)

pybind11_add_module(triangulation_tools
  triangulation_tools.cpp
)

target_include_directories(triangulation_tools
  PRIVATE
  ${CMAKE_SOURCE_DIR}/src
)

target_compile_definitions(triangulation_tools
PUBLIC
  -DNO_CUDA
)

pybind11_add_module(pycitygml
  citygml.cpp
)

target_include_directories(pycitygml
PRIVATE
  ${libcitygml_SOURCE_DIR}/sources/include/
)

target_link_libraries(pycitygml
PUBLIC
  citygml
)

target_compile_definitions(pycitygml
PUBLIC
  -DNO_CUDA
)

find_package(ZLIB REQUIRED)
find_package(BZip2 REQUIRED)
find_package(EXPAT REQUIRED)

pybind11_add_module(osm3d
  osm3d.cpp
)

target_include_directories(osm3d SYSTEM
PRIVATE
  ${libosmium_SOURCE_DIR}/include
  ${protozero_SOURCE_DIR}/include
)

target_link_libraries(osm3d
PUBLIC
  ZLIB::ZLIB
  BZip2::BZip2
  EXPAT::EXPAT
)

pybind11_add_module(building_compose
  building_compose.cpp
)

target_include_directories(building_compose SYSTEM
PRIVATE
  ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(building_compose
PUBLIC
  Clipper2
  manifold::manifold
)

target_compile_definitions(building_compose
PUBLIC
  -DNO_CUDA
)
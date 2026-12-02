# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Material calibration PyBind11 extension (_calibration_emsolver).
# The calibration implementation lives inside libaerial_emsolver.so, next to
# the solver, and this module binds the calibration API of that one library.
# Packaged-only layout: the .so is installed into py_install/aodt/calibration/
# by src_py/aodt/CMakeLists.txt, matching the convention used by aodt.emsolver
# and aodt.mobility. Imported as
# ``from aodt.calibration import _calibration_emsolver``.

# ── Prebuilt-vs-source detection ─────────────────────────────────────────────
# The published tree ships the pybind11 wrapper prebuilt at
# external/aerial_emsolver_api/<arch>/_calibration_emsolver.cpython-*.so, next
# to the prebuilt libaerial_emsolver.so that holds its native code (plus
# api/*.h headers for C++ consumers). When the wrapper is present, skip the
# source build, copy it next to the other src_py/aodt/* extensions and install
# it to py_install/aodt/calibration/.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(_CALIB_ARCH "aarch64")
else()
    set(_CALIB_ARCH "x86_64")
endif()
file(GLOB _PREBUILT_CALIB_SO
    "${CMAKE_SOURCE_DIR}/external/aerial_emsolver_api/${_CALIB_ARCH}/_calibration_emsolver*.so")
if(_PREBUILT_CALIB_SO)
    list(GET _PREBUILT_CALIB_SO 0 _CALIB_SO)
    message(STATUS "Using pre-built calibration: ${_CALIB_SO}")
    get_filename_component(_CALIB_SO_NAME "${_CALIB_SO}" NAME)
    file(COPY "${_CALIB_SO}" DESTINATION "${CMAKE_BINARY_DIR}/src_py/aodt")
    # Staging-only: co-locate the prebuilt emsolver .so too -- see
    # internal/publish_code.sh for why this patch is applied here
    # instead of living in the source CMakeLists.txt.
    if(DEFINED PREBUILT_EMSOLVER_SO AND EXISTS "${PREBUILT_EMSOLVER_SO}")
        file(COPY "${PREBUILT_EMSOLVER_SO}"
            DESTINATION "${CMAKE_BINARY_DIR}/src_py/aodt")
    endif()
    install(FILES "${_CALIB_SO}"
        COMPONENT py_all
        DESTINATION "${CMAKE_BINARY_DIR}/py_install/aodt/calibration")
    # Declare an IMPORTED target so generator expressions like
    # $<TARGET_FILE_DIR:_calibration_emsolver> — used by python_tools.cmake
    # to build PYTHONPATH for create_pytest/create_py_module lint targets in
    # src_py/aodt/CMakeLists.txt — resolve to the .so's directory.
    # install(TARGETS ...) calls there are guarded against IMPORTED targets.
    add_library(_calibration_emsolver MODULE IMPORTED GLOBAL)
    set_target_properties(_calibration_emsolver PROPERTIES
        IMPORTED_LOCATION "${CMAKE_BINARY_DIR}/src_py/aodt/${_CALIB_SO_NAME}")
    return()
endif()

if(NOT TARGET calibration_core)
    message(STATUS "Calibration implementation not present, skipping _calibration_emsolver")
    return()
endif()

# Match the torch ABI (PyTorch requires ABI=1).
remove_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

if(NOT TARGET CUDA::nvToolsExt)
  add_library(CUDA::nvToolsExt INTERFACE IMPORTED)
endif()

if(DEFINED TORCH_CMAKE_PREFIX_PATH)
  set(CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX_PATH}" ${CMAKE_PREFIX_PATH})
else()
  set(CMAKE_PREFIX_PATH
      "/usr/local/lib/python3.12/dist-packages/torch/share/cmake/Torch"
      "$ENV{HOME}/.local/lib/python3.12/site-packages/torch/share/cmake/Torch"
      "/usr/local/lib/libtorch"
      ${CMAKE_PREFIX_PATH})
endif()

find_package(Torch REQUIRED)

foreach(lib ${TORCH_LIBRARIES})
  if(EXISTS "${lib}")
    get_filename_component(TORCH_LIB_DIR "${lib}" DIRECTORY)
    break()
  endif()
endforeach()

find_library(TORCH_PYTHON_LIBRARY
    NAMES torch_python libtorch_python
    PATHS "${TORCH_LIB_DIR}"
    NO_DEFAULT_PATH
    REQUIRED)

# Derive pybind11_DIR from the pip package: find_package(pybind11) in Config
# mode has no reason to look inside site-packages on its own. find_package(Python3) here (not inherited from
# the parent scope) because add_subdirectory(calibration) in
# src_py/aodt/CMakeLists.txt runs before that file's own find_package(Python3).
find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE _PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(_PYBIND11_CMAKE_DIR)
    set(pybind11_DIR "${_PYBIND11_CMAKE_DIR}")
endif()
find_package(pybind11 REQUIRED)

pybind11_add_module(_calibration_emsolver calibration_bindings.cpp)

target_include_directories(_calibration_emsolver PRIVATE
    "${CMAKE_SOURCE_DIR}/emsolver/src/calibration/lib"
)

target_link_libraries(_calibration_emsolver PRIVATE
    calibration_core
    pybind11::module
    ${TORCH_PYTHON_LIBRARY}
)

target_compile_features(_calibration_emsolver PRIVATE cxx_std_17)

set_target_properties(_calibration_emsolver PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/src_py/aodt"
    # libaerial_emsolver.so installs to py_install/aodt/emsolver/.
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../emsolver;$ORIGIN/../logger"
)

# Prebuilt-staging install rule: `cmake --install build --component
# calibration_prebuilt` populates external/aerial_emsolver_api/<arch>/ with the
# pybind .so. Going through install(TARGETS) rather than a raw copy bakes the
# $ORIGIN-relative INSTALL_RPATH into the .so.
install(TARGETS _calibration_emsolver
    COMPONENT calibration_prebuilt
    LIBRARY DESTINATION ${CMAKE_SOURCE_DIR}/external/aerial_emsolver_api/${_CALIB_ARCH}
    RUNTIME DESTINATION ${CMAKE_SOURCE_DIR}/external/aerial_emsolver_api/${_CALIB_ARCH})

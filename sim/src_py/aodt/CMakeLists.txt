# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(${CMAKE_SOURCE_DIR}/cmake/python_tools.cmake)

# material calibration — the _calibration_emsolver PyBind11 extension
add_subdirectory(calibration)
set(calibration_binding)
if(TARGET _calibration_emsolver)
  set(calibration_binding _calibration_emsolver)
endif()

# utils
pybind11_add_module(_utils utils/utils_bindings.cpp)
target_link_libraries(_utils PRIVATE fmt::fmt-header-only CUDA::cudart)
set(all_utils_bindings _utils)
create_pytest(test_utils ${CMAKE_CURRENT_SOURCE_DIR}/utils "${all_utils_bindings}")

# logger
pybind11_add_module(_logger logger/logger_bindings.cpp)
target_link_libraries(_logger PRIVATE logger fmt::fmt-header-only)
target_include_directories(_logger PUBLIC logger)
set(all_logger_bindings _logger)
create_pytest(test_logger ${CMAKE_CURRENT_SOURCE_DIR}/logger "${all_logger_bindings}")

# emsolver
pybind11_add_module(_emsolver emsolver/emsolver_bindings.cpp emsolver/emsolver_conversions.cpp)
target_link_libraries(_emsolver PRIVATE aerial_emsolver logger fmt::fmt-header-only CUDA::nvtx3 CUDA::cudart)
target_include_directories(_emsolver PUBLIC utils PRIVATE emsolver)
if (ASIM_EMSOLVER_DUMP_ENABLED)
  target_compile_definitions(_emsolver PRIVATE ASIM_EMSOLVER_DUMP_ENABLED)
endif()
set(all_emsolver_bindings _utils _emsolver)
create_pytest(test_em ${CMAKE_CURRENT_SOURCE_DIR}/emsolver "${all_emsolver_bindings}")

# mobility
pybind11_add_module(_mobility mobility/mobility_bindings.cpp)
target_link_libraries(_mobility PRIVATE aerial_mm fmt::fmt-header-only CUDA::cudart)
target_include_directories(_mobility PUBLIC utils)

# database
pybind11_add_module(_database database/database_bindings.cpp)
target_link_libraries(_database PRIVATE shared_headers clickhouse aerial_emsolver aerial_mm fmt::fmt-header-only CUDA::cudart)
target_include_directories(_database PUBLIC utils)
set_target_properties(_database PROPERTIES
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../emsolver;$ORIGIN/../logger"
)
set(all_database_bindings _utils _emsolver _mobility _database)
create_pytest(test_db ${CMAKE_CURRENT_SOURCE_DIR}/database "${all_database_bindings}")

set(all_connector_bindings _utils _emsolver _mobility _database)
create_pytest(test_connector ${CMAKE_CURRENT_SOURCE_DIR}/connector "${all_connector_bindings}")

set(all_fetcher_bindings ${calibration_binding} _utils)
create_pytest(test_fetcher ${CMAKE_CURRENT_SOURCE_DIR}/fetcher "${all_fetcher_bindings}")

set(all_ctx_builder_bindings _utils)
create_pytest(test_ctx_builder ${CMAKE_CURRENT_SOURCE_DIR}/ctx_builder "${all_ctx_builder_bindings}")

set(all_controller_bindings)
create_pytest(test_controller ${CMAKE_CURRENT_SOURCE_DIR}/controller "${all_controller_bindings}")

set(all_stage_bindings _database _utils _emsolver _mobility)
create_pytest(test_stage ${CMAKE_CURRENT_SOURCE_DIR}/stage "${all_stage_bindings}")

# calibration
set(all_calibration_bindings ${calibration_binding} _utils _emsolver _mobility)
create_pytest(test_calibration ${CMAKE_CURRENT_SOURCE_DIR}/calibration "${all_calibration_bindings}")

# sim
set(all_sim_bindings ${calibration_binding} _database _utils _emsolver _mobility)
create_pytest(test_sim ${CMAKE_CURRENT_SOURCE_DIR}/sim "${all_sim_bindings}")

# dt_server: Generate python protobuf files
set(PROTO_FILE ${CMAKE_CURRENT_SOURCE_DIR}/dt_server/service.proto)
set(PROTO_GEN_SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/dt_server/generate_proto.py)
set(PROTO_OUTPUT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dt_server)
set(PROTO_PY_FILES
    ${PROTO_OUTPUT_DIR}/service_pb2.py
    ${PROTO_OUTPUT_DIR}/service_pb2_grpc.py
)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_custom_command(
    OUTPUT ${PROTO_PY_FILES}
    COMMAND ${Python3_EXECUTABLE} ${PROTO_GEN_SCRIPT}
    DEPENDS ${PROTO_FILE} ${PROTO_GEN_SCRIPT}
    COMMENT "Generating Python protobuf files for dt_server"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/dt_server
)

add_custom_target(dt_server_proto ALL DEPENDS ${PROTO_PY_FILES})

# DT server transport unit tests (depends on generated proto).
#
# The bindings list is what puts THIS tree's build directories on PYTHONPATH.
# Leaving it empty does not mean "no extensions needed" -- it means the macro
# contributes no directories at all, so the ambient $ENV{PYTHONPATH} becomes
# the only source of every extension module. In a worktree that env points at
# the main checkout, so `aodt.dt_server.server` resolved a stale
# _calibration_emsolver.so from there and collection died on a symbol this
# tree has and that one does not. The tests reach the same extension surface
# as sim/ via aodt.dt_server.server and aodt.emsolver, so share its list.
set(dt_server_bindings "${all_sim_bindings}")
create_pytest(test_dt_server ${CMAKE_CURRENT_SOURCE_DIR}/dt_server "${dt_server_bindings}")
add_dependencies(test_dt_server_flake8 dt_server_proto)
add_dependencies(test_dt_server_mypy dt_server_proto)
add_dependencies(test_dt_server_pylint dt_server_proto)
add_dependencies(test_dt_server_pytest dt_server_proto)

# app
set(all_app_bindings "${all_sim_bindings}")
create_py_module(app ${CMAKE_CURRENT_SOURCE_DIR}/app "${all_app_bindings}")

# all targets
set(test_py_all_deps test_utils_all test_em_all
                     test_db_all test_connector_all test_stage_all
                     test_logger_all test_calibration_all test_fetcher_all
                     test_ctx_builder_all test_controller_all test_dt_server_all
                     test_sim_all app_all)
set(test_py_lint_deps test_utils_lint test_em_lint
                      test_db_lint test_connector_lint test_stage_lint
                      test_logger_lint test_calibration_lint
                      test_fetcher_lint test_ctx_builder_lint test_controller_lint
                      test_dt_server_lint test_sim_lint app_all)
add_custom_target(test_py_all DEPENDS ${test_py_all_deps})
add_custom_target(test_py_lint DEPENDS ${test_py_lint_deps})

# sphinx docs
set(all_bindings _emsolver _mobility _utils _database)
# quote all_bindings since it's a list
run_sphinx(${CMAKE_CURRENT_SOURCE_DIR}/emsolver ${CMAKE_CURRENT_SOURCE_DIR}/docs "${all_bindings}")


# packaging
set(mobility_targets _mobility logger)
set(database_targets _database clickhouse logger clickhouse-cpp-lib)
set(emsolver_targets _emsolver ${EMSOLVER_INSTALL_TARGET})
set(utils_targets _utils)
set(logger_targets _logger logger)
set(py_install_targets ${mobility_targets} ${database_targets}
                      ${emsolver_targets} ${utils_targets}
                      ${logger_targets})
# _calibration_emsolver is a real (buildable) target only in source-build mode.
# In the prebuilt path src_py/aodt/calibration/CMakeLists.txt defines it as
# IMPORTED (for generator-expression resolution) and installs the .so via
# install(FILES); install(TARGETS) doesn't accept IMPORTED targets.
if(TARGET _calibration_emsolver)
  get_target_property(_calib_is_imported _calibration_emsolver IMPORTED)
  if(NOT _calib_is_imported)
    list(APPEND py_install_targets _calibration_emsolver)
  endif()
endif()
# install dependent libraries and python bindings in the right module directory
set(aodt_install_dir ${CMAKE_BINARY_DIR}/py_install/aodt)
install(TARGETS ${mobility_targets} COMPONENT py_all DESTINATION ${aodt_install_dir}/mobility)
install(TARGETS ${database_targets} COMPONENT py_all DESTINATION ${aodt_install_dir}/database)
install(TARGETS ${emsolver_targets} COMPONENT py_all DESTINATION ${aodt_install_dir}/emsolver)
install(TARGETS ${utils_targets} COMPONENT py_all DESTINATION ${aodt_install_dir}/utils)
install(TARGETS ${logger_targets} COMPONENT py_all DESTINATION ${aodt_install_dir}/logger)
if(TARGET _calibration_emsolver)
  get_target_property(_calib_is_imported _calibration_emsolver IMPORTED)
  if(NOT _calib_is_imported)
    install(TARGETS _calibration_emsolver COMPONENT py_all
            LIBRARY DESTINATION ${aodt_install_dir}/calibration
            RUNTIME DESTINATION ${aodt_install_dir}/calibration)
  endif()
endif()
# UCX native transport library (server-side, wire-compatible with C++ client)
find_library(UCP_LIBRARY ucp)
find_library(UCS_LIBRARY ucs)
if(UCP_LIBRARY AND UCS_LIBRARY)
    add_library(ucx_transport SHARED dt_server/ucx_transport_native.cpp)
    target_link_libraries(ucx_transport PRIVATE ${UCP_LIBRARY} ${UCS_LIBRARY})
    set_target_properties(ucx_transport PROPERTIES
        OUTPUT_NAME "ucx_transport"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/dt_server"
    )
    list(APPEND py_install_targets ucx_transport)
    install(TARGETS ucx_transport COMPONENT py_all
            DESTINATION ${aodt_install_dir}/dt_server)
else()
    message(WARNING "UCX libraries not found - UCX transport will not be built")
endif()

add_custom_target(py_all DEPENDS ${py_install_targets})

# install python files
set(py_install_exclude_patterns
        PATTERN "__pycache__" EXCLUDE
        PATTERN ".benchmarks" EXCLUDE
        PATTERN ".pytest_cache" EXCLUDE
        PATTERN ".mypy_cache" EXCLUDE)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMPONENT py_all
        DESTINATION ${CMAKE_BINARY_DIR}/py_install/
        FILES_MATCHING PATTERN "*.py"
        ${py_install_exclude_patterns})

# create custom install target for python packages based on component py_all
add_custom_target(install_py_all
    COMMAND ${CMAKE_COMMAND} --install ${CMAKE_BINARY_DIR} --component py_all
    DEPENDS py_all dt_server_proto)

# building wheel should depend on installation
set(wheel_deps install_py_all)
set(wheel_setup_dir ${CMAKE_CURRENT_SOURCE_DIR})
set(wheel_out_dir ${CMAKE_BINARY_DIR}/py_install)
# The wheel test venv only inherits system site-packages, not the ambient
# PYTHONPATH, so the sibling mobility/ component has to be named explicitly --
# aodt.connector.omni_messages imports mobility_model at module scope, and the
# wheel does not vendor it.
#
# Prefer the copy in THIS tree, the way generate_pythonpath_from_target_list
# already does. The old code named only /opt/nvidia/mobility, the devel/CI
# container's install location; in a worktree that path does not exist, the
# EXISTS guard silently failed, and every wheel test died on
# ModuleNotFoundError: No module named 'mobility_model'.
set(wheel_test_paths "")
if(DEFINED ENV{SUMO_HOME})
    list(APPEND wheel_test_paths "$ENV{SUMO_HOME}/tools")
endif()
if(EXISTS ${CMAKE_SOURCE_DIR}/../mobility/mobility_model)
    list(APPEND wheel_test_paths "${CMAKE_SOURCE_DIR}/../mobility")
elseif(EXISTS /opt/nvidia/mobility/mobility_model)
    list(APPEND wheel_test_paths "/opt/nvidia/mobility")
endif()
string(JOIN ":" wheel_test_pythonpath ${wheel_test_paths})
create_wheel("aodt" ${wheel_deps} ${wheel_setup_dir} ${wheel_out_dir} "${wheel_test_pythonpath}")

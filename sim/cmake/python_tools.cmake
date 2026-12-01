# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Macro will create an output string ${pythonpath} that is compatible with
# the env var PYTHONPATH.  The path will be a list of build directories
# extracted from the names of the the targets specified in ${bindings_list}.
#
# usage example:
# set(all_bindings em mobility)
# usage example: generate_pythonpath_from_target_list("${all_bindings}")
# message(STATUS "PYTHONPATH=${pythonpath}")
macro(generate_pythonpath_from_target_list bindings_list)
    set(directories "")

    foreach(target IN LISTS bindings_list)
        # find build dir of the target, example for a shared library
        set(target_dir $<TARGET_FILE_DIR:${target}>)
        if (target_dir)
            list(APPEND directories ${target_dir})
        else()
            message(SEND_ERROR "Unable to get build directory for target: ${target}")
        endif()
    endforeach()

    # append location of shared objects to PYTHONPATH
    # also include SUMO tools if available (needed for libsumo)
    if(DEFINED ENV{SUMO_HOME})
        list(APPEND directories "$ENV{SUMO_HOME}/tools")
    endif()
    if(DEFINED ENV{PYTHONPATH})
        list(APPEND directories "$ENV{PYTHONPATH}")
    endif()
    string(JOIN ":" pythonpath ${directories})
endmacro()

# Function will run black on python files in ${dir} and create a
# dependency target ${target_prefix}_black.
#
# usage example: create_black_target("my_target", ${CMAKE_CURRENT_SOURCE_DIR})
# cmake --build <build dir> --target my_target_black
function(create_black_target target_prefix dir)
    find_program(BLACK black REQUIRED)
    add_custom_target(
        ${target_prefix}_black
        COMMAND ${BLACK} ${dir}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Running black on ${dir} from working dir ${CMAKE_CURRENT_SOURCE_DIR}"
        VERBATIM)
endfunction()

# Function will run flake8 on python files in ${dir} and create a
# dependency target ${target_prefix}_flake8.
#
# usage example: create_flake8_target("my_target", ${CMAKE_CURRENT_SOURCE_DIR})
# cmake --build <build dir> --target my_target_flake8
function(create_flake8_target target_prefix dir)

    generate_pythonpath_from_target_list("${bindings_list}")

    find_program(FLAKE8 flake8 REQUIRED)
    add_custom_target(
        ${target_prefix}_flake8
        COMMAND PYTHONPATH=${pythonpath} ${FLAKE8} --config ${CMAKE_CURRENT_SOURCE_DIR}/.flake8 ${dir}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Running flake8 on ${dir} with PYTHONPATH=${pythonpath} from working dir ${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS ${bindings_list} # binding targets must be built first
        VERBATIM)
endfunction()

# Function will run pylint on python files in ${dir} and create a
# dependency target ${target_prefix}_pylint.  Uses the pylint config
# file ${CMAKE_CURRENT_SOURCE_DIR}/.pylintrc.
#
# set(all_bindings em mobility)
# usage example: create_pylint_target("my_target", ${CMAKE_CURRENT_SOURCE_DIR} "${all_bindings}")
# cmake --build <build dir> --target my_target_pylint
function(create_pylint_target target_prefix dir bindings_list)
    find_program(PYLINT pylint REQUIRED)

    generate_pythonpath_from_target_list("${bindings_list}")

    add_custom_target(
        ${target_prefix}_pylint
        COMMAND PYTHONPATH=${pythonpath} ${PYLINT} --rcfile=${CMAKE_CURRENT_SOURCE_DIR}/.pylintrc ${dir}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Running pylint on ${dir} with PYTHONPATH=${pythonpath} from working dir ${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS ${bindings_list} # binding targets must be built first
        VERBATIM)
endfunction()

# Function will run mypy on python files in ${dir} and create a
# dependency target ${target_prefix}_mypy.  Uses --strict argument
# and a config-file ${CMAKE_CURRENT_SOURCE_DIR}/mypy.ini
#
# usage example: create_mypy_target("my_target", ${CMAKE_CURRENT_SOURCE_DIR})
# cmake --build <build dir> --target my_target_mypy
function(create_mypy_target target_prefix dir)
    find_program(MYPY mypy REQUIRED)

    generate_pythonpath_from_target_list("${bindings_list}")

    add_custom_target(
        ${target_prefix}_mypy
        COMMAND PYTHONPATH=${pythonpath} ${MYPY} ${dir} --config-file ${CMAKE_CURRENT_SOURCE_DIR}/mypy.ini --strict --show-traceback
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Running mypy on ${dir} with PYTHONPATH=${pythonpath} from working dir ${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS ${bindings_list} # binding targets must be built first
        VERBATIM)
endfunction()

# Function will run pytest on python test files in ${test_dir} and create a
# dependency target ${target_prefix}_pytest.  Automatically adds the
# build directories for the targets in ${bindings_list}
#
# set(all_bindings em mobility)
# usage example: create_pytest_target("my_target", ${CMAKE_CURRENT_SOURCE_DIR} "${all_bindings}")
# cmake --build <build dir> --target my_target_pytest
function(create_pytest_target target_prefix test_dir bindings_list)
    find_program(PYTEST pytest REQUIRED)

    generate_pythonpath_from_target_list("${bindings_list}")

    add_custom_target(
        ${target_prefix}_pytest
        COMMAND PYTHONPATH=${pythonpath} python -m pytest ${test_dir} -sv --log-cli-level=DEBUG
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Running pytest on ${test_dir} with PYTHONPATH=${pythonpath} from working dir ${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS ${bindings_list} # binding targets must be built first
        VERBATIM)
endfunction()

# Function to run pytest with an explicit PYTHONPATH and custom DEPENDS (e.g. proto
# generation). Use when the test has no pybind modules but needs generated files
# or other path/deps. Creates ${target_prefix}_pytest and ${target_prefix}_all.
#
# usage: create_pytest_with_path("test_dt_server" ${CMAKE_CURRENT_SOURCE_DIR}/dt_server "${PROJECT_BINARY_DIR}/src_py/aodt" "dt_server_proto")
function(create_pytest_with_path target_prefix test_dir pythonpath_value depends_list)
    find_program(PYTEST pytest REQUIRED)

    add_custom_target(
        ${target_prefix}_pytest
        COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${pythonpath_value}"
            python -m pytest ${test_dir} -sv --log-cli-level=DEBUG
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Running pytest on ${test_dir} with PYTHONPATH=${pythonpath_value}"
        DEPENDS ${depends_list}
        VERBATIM)
    add_custom_target(${target_prefix}_all
        DEPENDS ${target_prefix}_pytest
        COMMENT "Running pytest for ${target_prefix}")
endfunction()

# Function will create a target for sphinx docs for all python
# files under ${dir} using the file ${conf_dir}/conf.py and targets
# in ${bindings_list}
#
# set(all_bindings em mobility)
# usage example: run_sphinx(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/conf "${all_bindings}")
# cmake --build <build dir> --target sphinx_docs
function(run_sphinx dir conf_dir bindings_list)
    set(sphinx_build_dir "${CMAKE_CURRENT_BINARY_DIR}/docs/html")

    find_program(sphinx_executable sphinx-build REQUIRED)
    find_program(sphinx_quickstart_executable sphinx-quickstart REQUIRED)

    # (1) create pythonpath from bindings
    generate_pythonpath_from_target_list("${bindings_list}")

    # (2) create directories for output if they don't exist
    file(MAKE_DIRECTORY ${sphinx_build_dir})

    # (3) generate .rst files from Python docstrings using sphinx-apidoc
    add_custom_command(
        OUTPUT ${conf_dir}/modules.rst
        COMMAND sphinx-apidoc -o ${conf_dir} ${dir}
        DEPENDS ${dir}
        COMMENT "Generating reStructuredText (.rst) files from Python docstrings with sphinx-apidoc")

    # (4) generate HTML documentation from .rst files using sphinx-build
    add_custom_command(
        OUTPUT ${sphinx_build_dir}/index.html
        COMMAND PYTHONPATH=${pythonpath} ${sphinx_executable} -c ${conf_dir} -b html ${conf_dir} ${sphinx_build_dir}
        WORKING_DIRECTORY ${conf_dir}
        COMMENT "Building HTML documentation with sphinx with PYTHONPATH=${pythonpath} from working dir ${conf_dir}"
        DEPENDS ${conf_dir}/modules.rst ${bindings_list})

    # (5) create a custom target for building the documentation
    add_custom_target(sphinx_docs
        DEPENDS ${sphinx_build_dir}/index.html
        COMMENT "Sphinx documentation generated")
endfunction()

# Function will create an aggregated target name ${target_prefix}_all
# for a python module combining flake8, black, mypy, pylint targets.
#
# set(all_bindings em mobility)
# usage example: create_py_module("my_module", ${CMAKE_CURRENT_SOURCE_DIR} "${all_bindings}")
# cmake --build <build dir> --target my_module_all
function(create_py_module target_prefix dir bindings_list)
    create_flake8_target(${target_prefix} ${dir})
    create_black_target(${target_prefix} ${dir})
    create_mypy_target(${target_prefix} ${dir})
    # note bindings_list must be quoted since it's a list
    create_pylint_target(${target_prefix} ${dir} "${bindings_list}")
    add_custom_target(${target_prefix}_all
        DEPENDS ${target_prefix}_flake8 ${target_prefix}_pylint ${target_prefix}_black ${target_prefix}_mypy
        COMMENT "Running all targets for python module ${target_prefix} in ${dir}")
endfunction()

# Function will create an aggregated target name ${target_prefix}_all
# for a python test combining flake8, black, mypy, pylint, pytest targets.
#
# set(all_bindings em mobility)
# usage example: create_pytest("my_test", ${CMAKE_CURRENT_SOURCE_DIR} "${all_bindings}")
# cmake --build <build dir> --target my_test_all
function(create_pytest target_prefix dir bindings_list)
    create_black_target(${target_prefix} ${dir})
    create_mypy_target(${target_prefix} ${dir})
    create_flake8_target(${target_prefix} ${dir})
    # note bindings_list must be quoted since it's a list
    create_pylint_target(${target_prefix} ${dir} "${bindings_list}")
    create_pytest_target(${target_prefix} ${dir} "${bindings_list}")
    add_custom_target(${target_prefix}_lint
        DEPENDS  ${target_prefix}_black ${target_prefix}_flake8 ${target_prefix}_pylint ${target_prefix}_mypy
        COMMENT "Running lint targets for python test ${target_prefix} in ${dir} with bindings ${bindings_list}")
    add_custom_target(${target_prefix}_all
        DEPENDS ${target_prefix}_lint ${target_prefix}_pytest
        COMMENT "Running all targets for python test ${target_prefix} in ${dir} with bindings ${bindings_list}")
endfunction()

# Function will create a wheel target named ${package}_wheel_build that packages
# python modules and their dependencies into a distributable wheel package.
# It will also create a target named ${package}_wheel_test that installs that wheel
# and runs its unit tests in a python virtualenv.
#
# Parameters:
#   package - Package name for the wheel (e.g., 'aodt' creates 'aodt_wheel_buil' and 'aodt_wheel_test')
#   dependency_targets - List of targets that must complete before building wheel (e.g., py_all)
#   source_dir - Directory containing setup.py and pyproject.toml packaging files
#   dest_dir - Directory where packaging files will be copied and wheel will be built
#   test_pythonpath - PYTHONPATH when running unit tests on installed wheel
#
# Usage example:
#   create_wheel("aodt" py_all ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/py_install ${packman_dir})
function(create_wheel package dependency_targets source_dir dest_dir test_pythonpath)
    add_custom_target(${package}_wheel_build
        COMMAND ${CMAKE_COMMAND} -E echo "Removing previous build artifacts ${dest_dir}/dist and ${dest_dir}/build."
        COMMAND ${CMAKE_COMMAND} -E remove_directory ${dest_dir}/dist
        COMMAND ${CMAKE_COMMAND} -E remove_directory ${dest_dir}/build
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${source_dir}/pyproject.toml
                ${dest_dir}/pyproject.toml
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${source_dir}/setup.py
                ${dest_dir}/setup.py
        COMMAND ${CMAKE_COMMAND} -E echo "Installing build dependencies."
        COMMAND python -m pip install --upgrade pip build wheel setuptools
        COMMAND ${CMAKE_COMMAND} -E echo "Building ${package} wheel."
        COMMAND cd ${dest_dir} && python -m build --wheel
        COMMENT "Building python wheel ${package}"
        DEPENDS ${dependency_targets}
    )

    set(venv_dir ${dest_dir}/venv_${package})
    # The installed wheel test runs outside the build tree, so expose torch's
    # native libraries explicitly for extension modules linked against libtorch.
    execute_process(
        COMMAND python -c "from pathlib import Path; import torch; print(Path(torch.__file__).parent / 'lib')"
        OUTPUT_VARIABLE wheel_test_torch_lib
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )

    add_custom_target(${package}_wheel_test
        COMMAND ${CMAKE_COMMAND} -E echo "Cleaning up any existing virtual environment ${venv_dir}."
        COMMAND ${CMAKE_COMMAND} -E remove_directory ${venv_dir}
        COMMAND ${CMAKE_COMMAND} -E echo "Creating virtual environment ${venv_dir} to install ${package} wheel."
        COMMAND python -m venv --system-site-packages ${venv_dir}
        COMMAND ${CMAKE_COMMAND} -E echo "Installing ${package} wheel."
        COMMAND ${venv_dir}/bin/python -m pip install ${dest_dir}/dist/${package}*.whl
        COMMAND ${CMAKE_COMMAND} -E echo "Running tests on installed ${package} wheel."
        COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${test_pythonpath}"
                "LD_LIBRARY_PATH=${wheel_test_torch_lib}:$ENV{LD_LIBRARY_PATH}"
                ${venv_dir}/bin/python -m pytest --pyargs ${package} -sv
        DEPENDS ${package}_wheel_build
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Testing python wheel ${package} from working dir ${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()
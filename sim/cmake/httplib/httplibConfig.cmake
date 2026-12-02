# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Minimal cmake config for cpp-httplib (header-only).
# The apt package libcpp-httplib-dev installs the header but no cmake config,
# so we provide one here. Pass -Dhttplib_DIR=cmake/httplib to cmake.

find_path(HTTPLIB_INCLUDE_DIR httplib.h)

if(NOT HTTPLIB_INCLUDE_DIR)
    message(FATAL_ERROR "httplib: httplib.h not found. Is libcpp-httplib-dev installed?")
endif()

if(NOT TARGET httplib::httplib)
    add_library(httplib::httplib INTERFACE IMPORTED)
    set_target_properties(httplib::httplib PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${HTTPLIB_INCLUDE_DIR}"
    )
endif()

set(httplib_FOUND TRUE)

# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

CPMAddPackage("gh:ericniebler/range-v3#53c40dd628450c977ee1558285ff43e0613fa7a9")
# 3.0.1 fails to compile under GCC 13 (Ubuntu 24.04's default) — missing
# <cstdint> include triggers 'TestCaseProperties'-class errors. 3.16.0 builds
# cleanly; the test macros/matchers this repo uses have been API-stable
# since v3.0.
CPMAddPackage("gh:catchorg/Catch2@3.16.0")
CPMAddPackage(NAME tl_expected
              GITHUB_REPOSITORY TartanLlama/expected
              VERSION 1.1.0
              OPTIONS "EXPECTED_BUILD_TESTS OFF"
)
if (NOT TARGET nlohmann_json::nlohmann_json)
    CPMAddPackage("gh:nlohmann/json#v3.7.3") # omniclient
endif()

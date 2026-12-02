# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(logger_tests logger_tests.cpp)

target_link_libraries(
        logger_tests
        PRIVATE
        logger # logger
        Catch2::Catch2WithMain)

add_test(asim.logger logger_tests)

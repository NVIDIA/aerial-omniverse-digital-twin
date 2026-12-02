/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "catch2/catch_all.hpp"

#include "logger.hpp"

namespace {
void setup_logging() {
  const asim::log_settings settings{
      .min_log_level = DEBUG,
      .min_callback_level = WARNING,
  };
  asim::register_log_settings(settings);
}
} // namespace

/**
 * Basic test of asim::is_loglevel_enabled based on the setup_logging above.
 */
TEST_CASE("Test Logger", "[logger]") {
  setup_logging();
  CHECK(!asim::is_loglevel_enabled(VERBOSE));
  CHECK(asim::is_loglevel_enabled(DEBUG));
}

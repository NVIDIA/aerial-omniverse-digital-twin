/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdlib>
#include <string>

#include "logger.hpp"

#include "clickhouse.hpp"

int main() {
  std::string address = "localhost";
  uint16_t port = 9000;
  if (const char *ch_url = std::getenv("CLICKHOUSE_URL")) {
    std::string url(ch_url);
    auto colon = url.find(':');
    if (colon != std::string::npos) {
      address = url.substr(0, colon);
      port = static_cast<uint16_t>(std::stoi(url.substr(colon + 1)));
    } else {
      address = url;
    }
  }
  int32_t ret = 0;
  aerial::sim::db_settings dbs{
      .address = address, .name = "asim_test", .port = port};
  if ((ret = createDatabaseAndTables(dbs)) != 0) {
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}

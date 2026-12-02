/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "catch2/catch_all.hpp"
#include "catch2/matchers/catch_matchers_string.hpp"
#include <vector>

#include "database.hpp"

using namespace aerial::sim;

TEST_CASE("Set and Get Database Settings", "[db_data]") {
  db_data db;
  db_settings set{.address = "localhost", .name = "TestDatabase", .port = 1234};
  db.set_settings(set);
  auto get = db.settings();
  REQUIRE(get.name == "TestDatabase");
  REQUIRE(get.address == "localhost");
  REQUIRE(get.port == 1234);
}

/** Test setting and getting opt-in tables (valid and invalid tables) */
TEST_CASE("Set and Get Opt-In Tables", "[db_data]") {
  db_data db;
  std::vector<std::string> tables = {"cfrs", "cirs", "invalid_table"};
  db.set_opt_in_tables(tables);

  // Check if valid tables are set correctly
  REQUIRE(db.is_opt_in_table(db_data::table_name::CFRS) == true);
  REQUIRE(db.is_opt_in_table(db_data::table_name::CIRS) == true);

  // Check if invalid tables are marked as UNKNOWN
  REQUIRE(db.is_opt_in_table(db_data::table_name::RAYPATHS) ==
          false); // Not opted in
  REQUIRE(db.is_opt_in_table(db_data::table_name::UNKNOWN) ==
          true); // Invalid table is UNKNOWN
}

/** Test behavior when no opt-in tables are set */
TEST_CASE("No Opt-In Tables Behavior", "[db_data]") {
  db_data db;
  // Without any opt-in table setup
  REQUIRE(db.is_opt_in_table(db_data::table_name::CFRS) == false);
}

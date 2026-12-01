/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include "database.hpp"

namespace aerial::sim {

void db_data::set_settings(const db_settings &settings) {
  m_settings = settings;
}

void db_data::set_opt_in_tables(
    const std::vector<std::string> &opt_in_table_strings) {
  static const std::unordered_map<std::string, aerial::sim::db_data::table_name>
      string_to_enum_map{
          {"cfrs", aerial::sim::db_data::table_name::CFRS},
          {"cirs", aerial::sim::db_data::table_name::CIRS},
          {"raypaths", aerial::sim::db_data::table_name::RAYPATHS}};

  m_opt_in_tables.clear();
  for (const auto &str : opt_in_table_strings) {
    auto it = string_to_enum_map.find(str);
    if (it != string_to_enum_map.end()) {
      m_opt_in_tables.push_back(it->second);
    } else {
      m_opt_in_tables.push_back(table_name::UNKNOWN);
    }
  }
}

db_settings db_data::settings() const noexcept { return m_settings; }

bool db_data::is_opt_in_table(table_name table) const noexcept {
  return std::find(m_opt_in_tables.begin(), m_opt_in_tables.end(), table) !=
         m_opt_in_tables.end();
}

void db_data::set_raypaths_insert_only_first_antenna(
    const bool value) noexcept {
  m_raypaths_insert_only_first_antenna = value;
}

bool db_data::raypaths_insert_only_first_antenna() const noexcept {
  return m_raypaths_insert_only_first_antenna;
}

} // namespace aerial::sim

/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <vector>
#include <unordered_map>
#include <map>
#include <string>
#include "aerial_export.hpp"
#include "shared_types.hpp"

namespace aerial::sim {
struct db_settings final {
  std::string address{};
  std::string name{};
  int32_t port{};
};

struct db_data final {
  enum class table_name { UNKNOWN, CFRS, CIRS, RAYPATHS };

private:
  db_settings m_settings{};
  std::vector<table_name> m_opt_in_tables{};
  bool m_raypaths_insert_only_first_antenna{true};

public:
  ASIM_EXPORT void set_settings(const db_settings &settings);
  ASIM_EXPORT void
  // Not a thread safe operation since the function modifies m_opt_in_tables in
  // place.
  set_opt_in_tables(const std::vector<std::string> &opt_in_table_strings);
  ASIM_EXPORT void set_raypaths_insert_only_first_antenna(bool value) noexcept;
  ASIM_EXPORT [[nodiscard]] bool
  raypaths_insert_only_first_antenna() const noexcept;

  ASIM_EXPORT [[nodiscard]] db_settings settings() const noexcept;
  ASIM_EXPORT [[nodiscard]] bool
  is_opt_in_table(table_name table) const noexcept;
};

} // namespace aerial::sim

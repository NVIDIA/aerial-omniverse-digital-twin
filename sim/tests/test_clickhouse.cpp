/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>
#include <iostream>
#include <cstdlib>
#include <functional>
#include <clickhouse/client.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/catch_approx.hpp>

#include "aerial_emsolver_api.h"
#include "mobility_api.hpp"
#include "logger.hpp"
#include "clickhouse.hpp"
#include "database.hpp"

namespace {
using aerial::sim::mm::sample;
using aerial::sim::mm::user;
using aerial::sim::mm::waypoint;
using Catch::Approx;
using std::vector;

void setup_default_log_settings() {
  const asim::log_settings settings{.show_func_line = true,
                                    .log_to_stdout = true,
                                    .min_log_level = DEBUG,
                                    .min_callback_level = WARNING,
                                    .callback_func = nullptr};
  asim::register_log_settings(settings);
}

[[nodiscard]] auto default_settings() {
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
  return aerial::sim::db_settings{
      .address = address, .name = "asim_test", .port = port};
}

void test_insert_read_db_info(const std::vector<db_info> &exp) {
  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "db_info") == 0);
  REQUIRE(insert_db_info(dbs, exp) == 0);
  const auto act = read_db_info(dbs);
  size_t i = 0;
  for (auto &e : exp) {
    using Catch::Matchers::Equals;
    using Catch::Matchers::UnorderedEquals;
    auto &a = act.at(i);
    REQUIRE_THAT(a.scene_url, Equals(e.scene_url));
    REQUIRE_THAT(a.scene_timestamp, Equals(e.scene_timestamp));
    REQUIRE_THAT(a.db_author, Equals(e.db_author));
    REQUIRE_THAT(a.db_notes, Equals(e.db_notes));
    REQUIRE_THAT(a.db_timestamp, Equals(e.db_timestamp));
    REQUIRE_THAT(a.db_schemas_version, Equals(e.db_schemas_version));
    REQUIRE_THAT(a.db_content, Equals(e.db_content));
    REQUIRE_THAT(a.du_asset_path, Equals(e.du_asset_path));
    REQUIRE_THAT(a.ru_asset_path, Equals(e.ru_asset_path));
    REQUIRE_THAT(a.ue_asset_path, Equals(e.ue_asset_path));
    REQUIRE_THAT(a.vehicle_asset_path, Equals(e.vehicle_asset_path));
    REQUIRE_THAT(a.material_asset_path, Equals(e.material_asset_path));

    REQUIRE(a.vegetation_asset_path.size() == e.vegetation_asset_path.size());
    for (size_t j = 0; j < e.vegetation_asset_path.size(); ++j) {
      REQUIRE_THAT(a.vegetation_asset_path[j],
                   Equals(e.vegetation_asset_path[j]));
    }

    REQUIRE_THAT(a.vegetation_material_asset_path,
                 Equals(e.vegetation_material_asset_path));

    REQUIRE(a.opt_in_tables.size() == e.opt_in_tables.size());
    for (size_t j = 0; j < e.opt_in_tables.size(); ++j) {
      REQUIRE_THAT(a.opt_in_tables[j], Equals(e.opt_in_tables[j]));
    }

    REQUIRE(a.opt_in_tables_options.size() == e.opt_in_tables_options.size());
    for (size_t j = 0; j < e.opt_in_tables_options.size(); ++j) {
      REQUIRE_THAT(a.opt_in_tables_options[j].first,
                   Equals(e.opt_in_tables_options[j].first));
      REQUIRE_THAT(a.opt_in_tables_options[j].second,
                   Equals(e.opt_in_tables_options[j].second));
    }

    ++i;
  }
}

TEST_CASE("Test db info", "[clickhouse]") {
  setup_default_log_settings();
  std::vector<db_info> v{
      {.scene_url = "scene",
       .scene_timestamp = "timestamp",
       .db_author = "author",
       .db_notes = "notes",
       .db_timestamp = "timestamp",
       .db_schemas_version = "version",
       .db_content = "content",
       .du_asset_path = "/path/to/du/assets",
       .ru_asset_path = "/path/to/ru/assets",
       .ue_asset_path = "/path/to/ue/assets",
       .vehicle_asset_path = "/path/to/vehicle/assets",
       .material_asset_path = "/path/to/material/assets",
       .vegetation_asset_path = {"/path/to/vegetation/assets1",
                                 "/path/to/vegetation/assets2"},
       .vegetation_material_asset_path = "/path/to/vegetation_material/assets",
       .opt_in_tables = {"table1", "table2", "table3"},
       .opt_in_tables_options = {{"table1", "option1"},
                                 {"table2", "option2"},
                                 {"table3", "option3"}}}};
  test_insert_read_db_info(v);
}

void test_insert_time_info(const std::vector<time_info> &exp) {
  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "time_info") == 0);
  REQUIRE(insert_time_info(dbs, exp) == 0);
  const auto act = read_time_info(dbs);

  size_t i = 0;
  for (auto &e : exp) {
    using Catch::Matchers::Equals;
    auto &a = act.at(i);
    REQUIRE(a.time == e.time);
    REQUIRE(a.batch == e.batch);
    REQUIRE(a.slot == e.slot);
    REQUIRE(a.symbol == e.symbol);
    ++i;
  }
}

TEST_CASE("Test time info", "[clickhouse]") {
  setup_default_log_settings();
  std::vector<time_info> v{{.time = 1, .batch = 2, .slot = 3, .symbol = 4},
                           {.time = 5, .batch = 6, .slot = 7, .symbol = 8}};
  test_insert_time_info(v);
}

void test_insert_materials(const std::vector<material> &exp) {
  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "materials") == 0);
  REQUIRE(insert_materials(dbs, exp) == 0);
  const auto act = read_materials(dbs);

  size_t i = 0;
  for (auto &e : exp) {
    using Catch::Matchers::Equals;
    auto &a = act.at(i);
    REQUIRE_THAT(a.label, Equals(e.label));
    REQUIRE(a.itu_r_p2040_a == e.itu_r_p2040_a);
    REQUIRE(a.itu_r_p2040_b == e.itu_r_p2040_b);
    REQUIRE(a.itu_r_p2040_c == e.itu_r_p2040_c);
    REQUIRE(a.itu_r_p2040_d == e.itu_r_p2040_d);
    REQUIRE(a.scattering_xpd == e.scattering_xpd);
    REQUIRE(a.rms_roughness == e.rms_roughness);
    REQUIRE(a.scattering_coeff == e.scattering_coeff);
    REQUIRE(a.exponent_alpha_r == e.exponent_alpha_r);
    REQUIRE(a.exponent_alpha_i == e.exponent_alpha_i);
    REQUIRE(a.lambda_r == e.lambda_r);
    REQUIRE(a.thickness_m == e.thickness_m);
    ++i;
  }
}

TEST_CASE("Test materials", "[clickhouse]") {
  setup_default_log_settings();
  std::vector<material> v{{.label = "material1",
                           .itu_r_p2040_a = 1.2,
                           .itu_r_p2040_b = 1.3,
                           .itu_r_p2040_c = 1.4,
                           .itu_r_p2040_d = 1.5,
                           .scattering_xpd = 1.6,
                           .rms_roughness = 1.7,
                           .scattering_coeff = 1.8,
                           .exponent_alpha_r = 1,
                           .exponent_alpha_i = 2,
                           .lambda_r = 1.9,
                           .thickness_m = 0.01},

                          {.label = "material2",
                           .itu_r_p2040_a = 2.1,
                           .itu_r_p2040_b = 2.2,
                           .itu_r_p2040_c = 2.3,
                           .itu_r_p2040_d = 2.4,
                           .scattering_xpd = 2.5,
                           .rms_roughness = 2.6,
                           .scattering_coeff = 2.7,
                           .exponent_alpha_r = 3,
                           .exponent_alpha_i = 4,
                           .lambda_r = 2.8,
                           .thickness_m = 0.02}};
  test_insert_materials(v);
}

void test_insert_world(const std::vector<world> &exp) {
  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "world") == 0);
  REQUIRE(insert_world(dbs, exp) == 0);
  const auto act = read_world(dbs);

  size_t i = 0;
  for (auto &e : exp) {
    using Catch::Matchers::Equals;
    auto &a = act.at(i);
    REQUIRE_THAT(a.prim_path, Equals(e.prim_path));
    REQUIRE_THAT(a.material, Equals(e.material));
    REQUIRE(a.is_rf_active == e.is_rf_active);
    REQUIRE(a.is_rf_diffuse == e.is_rf_diffuse);
    REQUIRE(a.is_rf_diffraction == e.is_rf_diffraction);
    REQUIRE(a.is_rf_transmission == e.is_rf_transmission);
    ++i;
  }
}

TEST_CASE("Test world", "[clickhouse]") {
  setup_default_log_settings();

  std::vector<world> v{{.prim_path = "path1",
                        .material = "material1",
                        .is_rf_active = false,
                        .is_rf_diffuse = true,
                        .is_rf_diffraction = true,
                        .is_rf_transmission = false},
                       {.prim_path = "path2",
                        .material = "material2",
                        .is_rf_active = true,
                        .is_rf_diffuse = false,
                        .is_rf_diffraction = false,
                        .is_rf_transmission = false},
                       {.prim_path = "path3",
                        .material = "material3",
                        .is_rf_active = false,
                        .is_rf_diffuse = false,
                        .is_rf_diffraction = false,
                        .is_rf_transmission = true},
                       {.prim_path = "path4",
                        .material = "material4",
                        .is_rf_active = true,
                        .is_rf_diffuse = true,
                        .is_rf_diffraction = true,
                        .is_rf_transmission = true}};

  test_insert_world(v);
}

void test_insert_scenario(const std::vector<scenario> &exp) {
  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "scenario") == 0);
  REQUIRE(insert_scenario(dbs, exp) == 0);
  const auto act = read_scenario(dbs);

  size_t i = 0;
  for (auto &e : exp) {
    using Catch::Matchers::Equals;
    auto &a = act.at(i);
    REQUIRE_THAT(a.default_ue_panel, Equals(e.default_ue_panel));
    REQUIRE_THAT(a.default_ru_panel, Equals(e.default_ru_panel));
    REQUIRE(a.num_emitted_rays_in_thousands == e.num_emitted_rays_in_thousands);
    REQUIRE(a.num_scene_interactions_per_ray ==
            e.num_scene_interactions_per_ray);
    REQUIRE(a.diffuse_type == e.diffuse_type);
    REQUIRE(a.rx_sphere_radius_m == e.rx_sphere_radius_m);
    REQUIRE(a.max_paths_per_ru_ue_pair == e.max_paths_per_ru_ue_pair);
    REQUIRE(a.ray_sparsity == e.ray_sparsity);
    REQUIRE(a.num_batches == e.num_batches);
    REQUIRE(a.slots_per_batch == e.slots_per_batch);
    REQUIRE(a.symbols_per_slot == e.symbols_per_slot);
    REQUIRE(a.duration == e.duration);
    REQUIRE(a.interval == e.interval);
    REQUIRE(a.enable_wideband_cfrs == e.enable_wideband_cfrs);
    REQUIRE(a.num_ues == e.num_ues);
    REQUIRE(a.ue_height == e.ue_height);
    REQUIRE(a.ue_min_speed == e.ue_min_speed);
    REQUIRE(a.ue_max_speed == e.ue_max_speed);
    REQUIRE(a.is_seeded == e.is_seeded);
    REQUIRE(a.seed == e.seed);
    REQUIRE(a.percentage_indoor_ues == e.percentage_indoor_ues);
    ++i;
  }
}

TEST_CASE("Test scenario", "[clickhouse]") {
  setup_default_log_settings();

  std::vector<scenario> v{
      {
          .default_ue_panel = "ue1",
          .default_ru_panel = "ru1",
          .num_emitted_rays_in_thousands = 1,
          .num_scene_interactions_per_ray = 2,
          .rx_sphere_radius_m = 1.0,
          .diffuse_type = emsolver::EM_DIFFUSE_TYPE::Lambertian,
          .max_paths_per_ru_ue_pair = 3,
          .ray_sparsity = 4,
          .num_batches = 5,
          .slots_per_batch = 6,
          .symbols_per_slot = 7,
          .duration = 8,
          .interval = 9,
          .enable_wideband_cfrs = true,
          .num_ues = 11,
          .percentage_indoor_ues = 10.1,
          .ue_height = 12,
          .ue_min_speed = 13,
          .ue_max_speed = 14,
          .is_seeded = false,
          .seed = 16,
      },

      {
          .default_ue_panel = "ue2",
          .default_ru_panel = "ru2",
          .num_emitted_rays_in_thousands = 10,
          .num_scene_interactions_per_ray = 20,
          .rx_sphere_radius_m = 1.0,
          .diffuse_type = emsolver::EM_DIFFUSE_TYPE::Lambertian,
          .max_paths_per_ru_ue_pair = 30,
          .ray_sparsity = 40,
          .num_batches = 50,
          .slots_per_batch = 60,
          .symbols_per_slot = 70,
          .duration = 80,
          .interval = 90,
          .enable_wideband_cfrs = false,
          .num_ues = 110,
          .percentage_indoor_ues = 20.1,
          .ue_height = 120,
          .ue_min_speed = 130,
          .ue_max_speed = 140,
          .is_seeded = true,
          .seed = 16,
      },
  };

  test_insert_scenario(v);
}

void test_insert_rus(const std::vector<emsolver::TXInfo> &exp) {
  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "rus") == 0);
  REQUIRE(insertRUs(dbs, exp) == 0);
  const auto act = readRUs(dbs);

  size_t i = 0;
  for (auto &e : exp) {
    using Catch::Matchers::Equals;
    auto &a = act.at(i);
    REQUIRE(a.tx_ID == e.tx_ID);
    REQUIRE(a.subcarrier_spacing == e.subcarrier_spacing);
    REQUIRE(a.fft_size == e.fft_size);
    REQUIRE(a.radiated_power == e.radiated_power);
    REQUIRE(a.height == e.height);
    REQUIRE(a.mech_azimuth_deg == e.mech_azimuth_deg);
    REQUIRE(a.mech_tilt_deg == e.mech_tilt_deg);
    REQUIRE(a.tx_center.x == e.tx_center.x);
    REQUIRE(a.tx_center.y == e.tx_center.y);
    REQUIRE(a.tx_center.z == e.tx_center.z);
    REQUIRE_THAT(a.panel_id, Equals(e.panel_id));

    ++i;
  }
}

TEST_CASE("Test rus", "[clickhouse]") {
  setup_default_log_settings();
  using namespace emsolver;
  std::vector<emsolver::TXInfo> v{
      {
          .tx_ID = 1,
          .tx_center = make_float3(9.0, 10.0, 11.0),
          .panel_id = {14, 15, 16, 17},
          .height = 6,
          .mech_azimuth_deg = 7,
          .mech_tilt_deg = 8,
          .carrier_freq = 3,
          .subcarrier_spacing = 4,
          .fft_size = 5,
          .radiated_power = 2.0,
      },
      {
          .tx_ID = 10,
          .tx_center = make_float3(90.0, 100.0, 110.0),
          .panel_id = {140, 150, 160, 170},
          .height = 60,
          .mech_azimuth_deg = 70,
          .mech_tilt_deg = 80,
          .carrier_freq = 30,
          .subcarrier_spacing = 40,
          .fft_size = 50,
          .radiated_power = 20.0,
      },
  };
  test_insert_rus(v);
}

// Runs a statement against the test database, outside the library's API.
void execute_sql(const aerial::sim::db_settings &dbs, const std::string &sql) {
  clickhouse::Client client(
      clickhouse::ClientOptions().SetHost(dbs.address).SetPort(dbs.port));
  client.Execute(sql);
}

// prepare_table, when given, runs after the ues table is created and
// truncated and before the rows are inserted.
void test_insert_ues(const std::vector<aerial::sim::mm::user> &exp,
                     const double scale,
                     const std::function<void(const aerial::sim::db_settings &)>
                         &prepare_table = {}) {
  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "ues") == 0);
  if (prepare_table) {
    prepare_table(dbs);
  }
  REQUIRE(insertUEs(dbs, exp, scale) == 0);
  const auto act = readUEs(dbs, scale);

  size_t i = 0;
  for (auto &e : exp) {
    using Catch::Matchers::Equals;
    auto &a = act.at(i);
    REQUIRE(a.uID == e.uID);
    REQUIRE(a.is_manual == e.is_manual);
    REQUIRE(a.is_manual_mobility == e.is_manual_mobility);
    REQUIRE(a.is_indoor_mobility == e.is_indoor_mobility);
    REQUIRE(a.params.radiated_power_w == e.params.radiated_power_w);
    REQUIRE(a.params.height == e.params.height);
    REQUIRE(a.params.panel == e.params.panel);
    REQUIRE(a.params.mech_tilt_degs == e.params.mech_tilt_degs);

    auto e_indices = e.batch_indices();
    auto a_indices = a.batch_indices();
    REQUIRE(e_indices.size() == a_indices.size());
    size_t ii = 0;
    for (auto &ebi : e_indices) {
      auto abi = a_indices.at(ii);
      REQUIRE(abi == ebi);
      ++ii;
    }

    size_t j = 0;
    REQUIRE(e.batch_waypoints.size() == a.batch_waypoints.size());
    for (auto &ews : e.batch_waypoints) {
      auto &aws = a.batch_waypoints.at(j);
      REQUIRE(ews.size() == aws.size());
      size_t k = 0;
      for (auto &ew : ews) {
        auto &aw = aws.at(k);
        REQUIRE(aw.ID == ew.ID);
        REQUIRE(aw.speed_mps == ew.speed_mps);
        REQUIRE(aw.stop_sec == ew.stop_sec);
        REQUIRE(aw.point.x == ew.point.x);
        REQUIRE(aw.point.y == ew.point.y);
        REQUIRE(aw.point.z == ew.point.z);

        ++k;
      }

      ++j;
    }

    j = 0;
    REQUIRE(e.batch_trajectories.size() == a.batch_trajectories.size());
    for (auto &ets : e.batch_trajectories) {
      auto &ats = a.batch_trajectories.at(j);
      REQUIRE(ets.size() == ats.size());
      size_t k = 0;
      for (auto &et : ets) {
        auto &at = ats.at(k);
        REQUIRE(at.ID == et.ID);
        REQUIRE(at.speed_mps == et.speed_mps);
        REQUIRE(at.stop_sec == et.stop_sec);
        REQUIRE(at.point.x == et.point.x);
        REQUIRE(at.point.y == et.point.y);
        REQUIRE(at.point.z == et.point.z);

        ++k;
      }

      ++j;
    }

    j = 0;
    REQUIRE(e.batch_samples.size() == a.batch_samples.size());
    for (auto &ebs : e.batch_samples) {
      size_t k = 0;
      auto &abs = a.batch_samples.at(j);
      REQUIRE(ebs.size() == abs.size());
      for (auto &es : ebs) {
        auto &as = abs.at(k);
        REQUIRE(as.point.x == es.point.x);
        REQUIRE(as.point.y == es.point.y);
        REQUIRE(as.point.z == es.point.z);
        REQUIRE(as.orientation.x == es.orientation.x);
        REQUIRE(as.orientation.y == es.orientation.y);
        REQUIRE(as.orientation.z == es.orientation.z);
        REQUIRE(as.time == es.time);
        REQUIRE(as.speed_mps == es.speed_mps);
        ++k;
      }

      ++j;
    }

    ++i;
  }
}

TEST_CASE("Test ues", "[clickhouse]") {
  setup_default_log_settings();

  using aerial::sim::mm::sample;
  using aerial::sim::mm::user;
  using aerial::sim::mm::user_equipment;
  using aerial::sim::mm::waypoint;

  waypoint wp0{};
  wp0.ID = 1;
  wp0.point = make_float3(1.0, 2.0, 3.0);
  wp0.speed_mps = 10.0;
  wp0.stop_sec = 9.0;

  waypoint wp1{};
  wp1.ID = 2;
  wp1.point = make_float3(10.0, 20.0, 30.0);
  wp1.speed_mps = 11.0;
  wp1.stop_sec = 10.0;

  sample s0(make_float3(4.0, 5.0, 6.0), 2.0, 3.0, 0.0);
  s0.orientation = make_float3(7.0, 8.0, 9.0);

  sample s1(make_float3(9.0, 10.0, 11.0), 3.0, 4.0, 0.0);
  s1.orientation = make_float3(10.0, 11.0, 12.0);

  user ue0(false, true, false);
  ue0.uID = 1;
  ue0.deploy(user_equipment{
      .radiated_power_w = 1, .height = 2, .mech_tilt_degs = 3, .panel = 4});
  ue0.add_waypoint(0, wp0);
  ue0.batch_trajectories.emplace_back(std::vector<waypoint>());
  ue0.batch_trajectories.back().emplace_back(wp1);
  ue0.batch_samples.emplace_back(std::vector<sample>());
  ue0.batch_samples.back().emplace_back(s1);
  ue0.flattened_samples.emplace_back(s1);

  user ue1(true, false, true);
  ue1.uID = 10;
  ue1.deploy(user_equipment{
      .radiated_power_w = 10, .height = 20, .mech_tilt_degs = 30, .panel = 40});
  ue1.add_waypoint(0, wp1);
  ue1.batch_trajectories.emplace_back(std::vector<waypoint>());
  ue1.batch_trajectories.back().emplace_back(wp0);
  ue1.batch_samples.emplace_back(std::vector<sample>());
  ue1.batch_samples.back().emplace_back(s0);
  ue1.flattened_samples.emplace_back(s0);

  std::vector<aerial::sim::mm::user> v{ue0, ue1};
  constexpr auto scale = 2.0;
  test_insert_ues(v, scale);

  // A ues table created by an earlier build can carry a column this build no
  // longer writes, placed between the columns it does write.  The read must
  // find every column by name and ignore the extra one.
  const auto add_legacy_column = [](const aerial::sim::db_settings &dbs) {
    execute_sql(dbs, "ALTER TABLE " + dbs.name +
                         ".ues ADD COLUMN IF NOT EXISTS legacy_column Float32 "
                         "DEFAULT 0 AFTER route_times");
  };
  test_insert_ues(v, scale, add_legacy_column);
  execute_sql(default_settings(),
              "ALTER TABLE " + default_settings().name +
                  ".ues DROP COLUMN IF EXISTS legacy_column");
}

void test_insert_rays(const std::vector<emsolver::RayPath> &insert_rays,
                      const std::vector<emsolver::RayPath> &exp,
                      const int time_idx,
                      const bool insert_only_first_ant_pair) {

  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "raypaths") == 0);
  REQUIRE(insertRaypaths(dbs, insert_rays, time_idx,
                         insert_only_first_ant_pair) == 0);
  const auto act = readRayPaths(dbs, time_idx);

  using Catch::Matchers::Equals;

  size_t i = 0;
  REQUIRE(act.size() == exp.size());
  for (auto &e : exp) {
    auto &a = act.at(i);
    REQUIRE(a.tx_id == e.tx_id);
    REQUIRE(a.rx_id == e.rx_id);

    REQUIRE(a.tx_ij[0] == e.tx_ij[0]);
    REQUIRE(a.tx_ij[1] == e.tx_ij[1]);
    REQUIRE(a.rx_ij[0] == e.rx_ij[0]);
    REQUIRE(a.rx_ij[1] == e.rx_ij[1]);

    size_t j = 0;
    for (auto &ep : e.points) {
      REQUIRE(a.points[j].x == ep.x);
      REQUIRE(a.points[j].y == ep.y);
      REQUIRE(a.points[j].z == ep.z);
      ++j;
    }

    j = 0;
    for (auto &ep_t : e.point_types) {
      REQUIRE(a.point_types[j] == ep_t);
      ++j;
    }

    j = 0;
    for (auto &en : e.normals) {
      REQUIRE(a.normals[j].x == en.x);
      REQUIRE(a.normals[j].y == en.y);
      REQUIRE(a.normals[j].z == en.z);
      ++j;
    }

    j = 0;
    for (auto &en : e.object_ids) {
      REQUIRE(a.object_ids[j] == en);
      ++j;
    }

    j = 0;
    for (auto &en : e.prim_ids) {
      REQUIRE(a.prim_ids[j] == en);
      ++j;
    }

    j = 0;
    for (auto &en : e.cir_ampl) {
      REQUIRE(a.cir_ampl[j] == en);
      ++j;
    }

    ++i;
  }
}

TEST_CASE("Test rays", "[clickhouse]") {
  setup_default_log_settings();

  using namespace emsolver;

  int tx_ij0[] = {0, 0};
  int rx_ij0[] = {0, 0};
  float3 points0[] = {{3.5, 6.7, 8.9}, {6.7, 4.4, 3.3}, {4.5, 3.2, 1.1}};
  emsolver::EM_INTERACT_TYPE point_types0[] = {Emission, Reflection, Reception};
  int object_ids0[] = {-1, 0, -1};
  int prim_ids0[] = {-1, 7, -1};
  float3 normals0[] = {
      {3.57, 68.7, 8.96}, {6.47, 4.04, -3.3}, {41.5, 32.2, 12.1}};
  float vegetation_depths0[] = {0.0, 0.0, 0.0};
  emsolver::RayPath r0(tx_ij0, rx_ij0, points0, point_types0, object_ids0,
                       prim_ids0, normals0, vegetation_depths0, 1, 2, 0, 3);
  r0.cir_ampl[0] = emsolver::d_complex(1.2, 2.0);
  r0.cir_ampl[1] = emsolver::d_complex(3.5, 4.4);
  r0.cir_ampl[2] = emsolver::d_complex(5.1, 6.2);
  r0.cir_ampl[3] = emsolver::d_complex(7.0, 8.1);

  int tx_ij1[] = {0, 0};
  int rx_ij1[] = {0, 0};
  float3 points1[] = {{34.5, 6.7, 8.9}, {64.7, 4.4, 3.3}, {4.5, 3.2, 1.1}};
  EM_INTERACT_TYPE point_types1[] = {Emission, Reflection, Reception};
  int object_ids1[] = {-1, 0, -1};
  int prim_ids1[] = {-1, 7, -1};
  float3 normals1[] = {
      {3.57, 68.7, 8.96}, {6.447, 4.604, -3.3}, {41.5, 32.2, 12.1}};
  float vegetation_depths1[] = {0.0, 0.0, 0.0};
  emsolver::RayPath r1(tx_ij1, rx_ij1, points1, point_types1, object_ids1,
                       prim_ids1, normals1, vegetation_depths1, 12, 23, 1, 3);
  r1.cir_ampl[0] = emsolver::d_complex(4.1, 4.8);
  r1.cir_ampl[1] = emsolver::d_complex(3.1, 6.4);
  r1.cir_ampl[2] = emsolver::d_complex(4.1, 2.4);
  r1.cir_ampl[3] = emsolver::d_complex(1.5, 9.4);

  int tx_ij2[] = {1, 2};
  int rx_ij2[] = {3, 4};
  float3 points2[] = {{54.5, 2.7, 18.9}, {6.7, 45.4, 13.3}, {4.4, 3.3, 2.1}};
  EM_INTERACT_TYPE point_types2[] = {Emission, Reflection, Reception};
  int object_ids2[] = {-1, 0, -1};
  int prim_ids2[] = {-1, 9, -1};
  float3 normals2[] = {
      {3.57, 28.7, 8.99}, {1.447, 3.604, -3.3}, {51.5, 32.4, 22.1}};
  float vegetation_depths2[] = {0.0, 0.0, 0.0};
  emsolver::RayPath r2(tx_ij2, rx_ij2, points2, point_types2, object_ids2,
                       prim_ids2, normals2, vegetation_depths2, 12, 23, 1, 3);
  r2.cir_ampl[0] = emsolver::d_complex(1.2, 2.8);
  r2.cir_ampl[1] = emsolver::d_complex(2.5, 7.3);
  r2.cir_ampl[2] = emsolver::d_complex(3.9, 4.8);
  r2.cir_ampl[3] = emsolver::d_complex(5.4, 8.1);

  std::vector<emsolver::RayPath> rays{r0, r1, r2};
  std::vector<emsolver::TXInfo> txs(1);
  std::vector<emsolver::RXInfo> rxs(1);
  std::vector<uint32_t> txi(1);
  std::vector<std::vector<uint32_t>> rxi{std::vector<uint32_t>(1)};
  auto use_first_ant_pair = true;
  constexpr auto time_idx = 5;

  std::vector<emsolver::RayPath> exp_rays_first_pair{r0, r1};
  test_insert_rays(rays, exp_rays_first_pair, time_idx, use_first_ant_pair);

  use_first_ant_pair = false;
  std::vector<emsolver::RayPath> exp_rays_second_pair{r0, r1, r2};
  test_insert_rays(rays, exp_rays_second_pair, time_idx, use_first_ant_pair);
}

void test_insert_cirs(const std::vector<emsolver::RayPath> &exp,
                      const std::vector<emsolver::TXInfo> &tx_info,
                      const std::vector<emsolver::RXInfo> &rx_info,
                      const std::vector<uint32_t> &tx_indices,
                      const std::vector<std::vector<uint32_t>> &rx_indices,
                      const bool use_first_ant_pair, const int time_idx) {

  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "cirs") == 0);
  REQUIRE(insertCIRs(dbs, exp, tx_info, rx_info, tx_indices, rx_indices,
                     use_first_ant_pair, time_idx) == 0);
  const auto act = readCIRs(dbs, time_idx);

  size_t i = 0;
  for (auto &e : exp) {
    using Catch::Matchers::Equals;
    auto &a = act.at(i);
    REQUIRE(a.tx_id == e.tx_id);
    REQUIRE(a.rx_id == e.rx_id);
    REQUIRE(a.tx_ij[0] == e.tx_ij[0]);
    REQUIRE(a.tx_ij[1] == e.tx_ij[1]);
    REQUIRE(a.rx_ij[0] == e.rx_ij[0]);
    REQUIRE(a.rx_ij[1] == e.rx_ij[1]);
    REQUIRE(a.cir_delay == e.cir_delay);

    size_t j = 0;
    for (auto &ep : e.cir_ampl) {
      REQUIRE(a.cir_ampl[j].real() == ep.real());
      REQUIRE(a.cir_ampl[j].imag() == ep.imag());
      ++j;
    }

    ++i;
  }
}

TEST_CASE("Test cirs", "[clickhouse]") {
  setup_default_log_settings();

  using namespace emsolver;

  int tx_ij0[] = {0, 0};
  int rx_ij0[] = {0, 0};
  float3 points0[] = {{3.5, 6.7, 8.9}, {6.7, 4.4, 3.3}, {4.5, 3.2, 1.1}};
  emsolver::EM_INTERACT_TYPE point_types0[] = {Reception, Reception};
  int object_ids0[] = {-1, 0, -1};
  int prim_ids0[] = {-1, 7, -1};
  float3 normals0[] = {
      {3.57, 68.7, 8.96}, {6.47, 4.04, -3.3}, {41.5, 32.2, 12.1}};
  float vegetation_depths0[] = {0.0, 0.0, 0.0};
  emsolver::RayPath r0(tx_ij0, rx_ij0, points0, point_types0, object_ids0,
                       prim_ids0, normals0, vegetation_depths0, 0, 0, 0, 3);

  std::vector<emsolver::RayPath> rays{r0};
  std::vector<emsolver::TXInfo> txs(1);
  std::vector<emsolver::RXInfo> rxs(1);
  std::vector<uint32_t> txi(1);
  std::vector<std::vector<uint32_t>> rxi{std::vector<uint32_t>(1)};
  constexpr auto use_first_ant_pair = true;
  constexpr auto time_idx = 5;

  test_insert_cirs(rays, txs, rxs, txi, rxi, use_first_ant_pair, time_idx);
}

void test_insert_cfrs(const std::vector<std::vector<emsolver::d_complex>> &exp,
                      const int time_idx,
                      const std::vector<emsolver::TXInfo> &tx_info,
                      const std::vector<emsolver::RXInfo> &rx_info,
                      const std::vector<uint32_t> &tx_indices,
                      const std::vector<std::vector<uint32_t>> &rx_indices,
                      const bool use_first_ant_pair,
                      const int samples_per_slot) {

  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "cfrs") == 0);
  REQUIRE(insertCFRs(dbs, exp, tx_info, rx_info, tx_indices, rx_indices,
                     use_first_ant_pair, samples_per_slot, time_idx) == 0);
  const auto act = readCFRs(dbs, time_idx, tx_info, rx_info, tx_indices,
                            rx_indices, use_first_ant_pair, samples_per_slot);

  size_t i = 0;
  for (auto &et : exp) {
    auto &a = act.at(i);

    size_t j = 0;
    for (auto &e : et) {
      REQUIRE(a.at(j).real() == e.real());
      REQUIRE(a.at(j).imag() == e.imag());
      ++j;
    }

    ++i;
  }
}

TEST_CASE("Test cfrs", "[clickhouse]") {
  setup_default_log_settings();

  using namespace emsolver;

  const std::vector<std::vector<emsolver::d_complex>> exp{
      std::vector<d_complex>{(1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)}};
  std::vector<emsolver::TXInfo> txs(1);
  std::vector<emsolver::RXInfo> rxs(1);
  std::vector<uint32_t> txi(1);
  txs.back().fft_size = 4;
  std::vector<std::vector<uint32_t>> rxi{std::vector<uint32_t>(1)};
  constexpr auto use_first_ant_pair = true;
  constexpr auto time_idx = 5;
  constexpr auto symbols = 1;

  test_insert_cfrs(exp, time_idx, txs, rxs, txi, rxi, use_first_ant_pair,
                   symbols);
}

void test_insert_panels(const std::vector<emsolver::AntennaPanel> &exp) {

  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "panels") == 0);
  REQUIRE(insertPanels(dbs, exp) == 0);
  const auto act = readPanels(dbs);

  using Catch::Matchers::Equals;
  using Catch::Matchers::WithinAbs;

  size_t i = 0;
  for (auto &e : exp) {
    auto &a = act.at(i);
    REQUIRE_THAT(a.panel_name, Equals(e.panel_name));
    REQUIRE_THAT(a.antenna_names, Equals(e.antenna_names));
    REQUIRE_THAT(a.antenna_pattern_indices, Equals(e.antenna_pattern_indices));
    REQUIRE_THAT(a.frequencies, Equals(e.frequencies));
    REQUIRE_THAT(a.thetas, Equals(e.thetas));
    REQUIRE_THAT(a.phis, Equals(e.phis));
    REQUIRE(a.reference_freq == e.reference_freq);
    REQUIRE(a.dual_polarized == e.dual_polarized);
    REQUIRE(a.num_loc_antenna_horz == e.num_loc_antenna_horz);
    REQUIRE(a.num_loc_antenna_vert == e.num_loc_antenna_vert);
    constexpr auto tol = 1.0e-6F;
    REQUIRE_THAT(a.antenna_spacing_horz,
                 WithinAbs(e.antenna_spacing_horz, tol));
    REQUIRE_THAT(a.antenna_spacing_vert,
                 WithinAbs(e.antenna_spacing_vert, tol));
    REQUIRE_THAT(a.antenna_roll_angle_first_polz,
                 WithinAbs(e.antenna_roll_angle_first_polz, tol));
    REQUIRE_THAT(a.antenna_roll_angle_second_polz,
                 WithinAbs(e.antenna_roll_angle_second_polz, tol));

    ++i;
  }
}

TEST_CASE("Test panels", "[clickhouse]") {
  setup_default_log_settings();

  using namespace emsolver;
  AntennaPanel rx_panel{.panel_name = "panel_01",
                        .antenna_names = {"isotropic", "isotropic"},
                        .antenna_pattern_indices = {0, 0},
                        .frequencies = {1.0 * 1e9},
                        .thetas = {},
                        .phis = {},
                        .reference_freq = 1.0 * 1e9,
                        .dual_polarized = false,
                        .num_loc_antenna_horz = 1,
                        .num_loc_antenna_vert = 2,
                        .antenna_spacing_horz = 0.0,
                        .antenna_spacing_vert = 4.2,
                        .antenna_roll_angle_first_polz = 0.0,
                        .antenna_roll_angle_second_polz = M_PI_2};

  AntennaPanel tx_panel{
      .panel_name = "panel_02",
      .antenna_names = {"infinitesimal dipole", "infinitesimal dipole",
                        "infinitesimal dipole", "infinitesimal dipole"},
      .antenna_pattern_indices = {1, 1, 1, 1},
      .frequencies = {1.0 * 1e9},
      .thetas = {},
      .phis = {},
      .reference_freq = 1.0 * 1e9,
      .dual_polarized = true,
      .num_loc_antenna_horz = 2,
      .num_loc_antenna_vert = 1,
      .antenna_spacing_horz = 4.2,
      .antenna_spacing_vert = 0.0,
      .antenna_roll_angle_first_polz = 0.0,
      .antenna_roll_angle_second_polz = M_PI_2};

  std::vector<AntennaPanel> panels = {rx_panel, tx_panel};

  test_insert_panels(panels);
}

void test_insert_patterns(const std::vector<emsolver::AntennaPattern> &exp) {

  const auto dbs = default_settings();
  REQUIRE(createDatabaseAndTables(dbs) == 0);
  REQUIRE(clearTable(dbs, "patterns") == 0);
  REQUIRE(insertPatterns(dbs, exp) == 0);
  const auto act = readPatterns(dbs);

  using Catch::Matchers::Equals;

  size_t i = 0;
  for (auto &e : exp) {
    auto &a = act.at(i);
    REQUIRE(a.pattern_type == e.pattern_type);
    REQUIRE_THAT(a.ampls_theta, Equals(e.ampls_theta));
    REQUIRE_THAT(a.ampls_phi, Equals(e.ampls_phi));
    ++i;
  }
}

TEST_CASE("Test patterns", "[clickhouse]") {
  setup_default_log_settings();

  using namespace emsolver;
  AntennaPattern pattern0{
      .pattern_type = 0, .ampls_theta = {{}}, .ampls_phi = {{}}};

  AntennaPattern pattern1{
      .pattern_type = 100,
      .ampls_theta = {{d_complex(0.0, 0.0), d_complex(0.0, 0.0),
                       d_complex(0.0, 0.0), d_complex(0.0, 1.2240),
                       d_complex(0.0, 1.2247), d_complex(0.0, 1.225),
                       d_complex(0.0, 0.0), d_complex(0.0, 0.0),
                       d_complex(0.0, 0.0)}},
      .ampls_phi = {{d_complex(0.0, 0.0), d_complex(0.0, 0.0),
                     d_complex(0.0, 0.0), d_complex(0.0, 0.000001),
                     d_complex(0.0, 0.000002), d_complex(0.0, 0.000003),
                     d_complex(0.0, 0.0), d_complex(0.0, 0.0),
                     d_complex(0.0, 0.0)}}};

  std::vector<AntennaPattern> patterns = {pattern0, pattern1};

  test_insert_patterns(patterns);
}

} // namespace

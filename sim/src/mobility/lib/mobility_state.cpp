/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <iostream>
#include <chrono>
#include <iomanip>
#include "mobility_api.hpp"
#include "mobility_state_impl.hpp"
#include "generate_users.hpp"
#include "sample_trajectories.hpp"
#include "utils.hpp"

namespace aerial::sim::mm {

mobility_state::mobility_state(const std::vector<float3> &ext_vertices,
                               const std::vector<int3> &ext_triangles_oudoor,
                               const std::vector<int3> &ext_triangles_indoor)
    : impl_(std::make_unique<impl>(ext_vertices, ext_triangles_oudoor,
                                   ext_triangles_indoor)) {}
mobility_state::~mobility_state() = default;

const std::vector<float3> &mobility_state::get_mesh_vertices() const {
  return impl_->get_mesh_vertices();
}
const std::vector<user> &mobility_state::get_mobility_users() const {
  return impl_->get_mobility_users();
}

const std::vector<scatterer> &mobility_state::get_mobility_scatterers() const {
  return impl_->get_mobility_scatterers();
}

const config &mobility_state::get_mm_config() const {
  return impl_->get_mm_config();
}

void mobility_state::set_mm_config(const config &cfg) {
  return impl_->set_mm_config(cfg);
}

int32_t mobility_state::deploy_user_equipment(const size_t ue_idx,
                                              const user_equipment &equipment) {
  if (ue_idx >= impl_->get_mobility_users().size()) {
    return -1;
  }

  impl_->get_mobility_users().at(ue_idx).deploy(equipment);

  return 0;
}

int32_t mobility_state::add_manual_user(
    const std::vector<float3> &waypoints, unsigned int ID,
    waypoint_config wp_cfg, const std::vector<waypoint_params> &wp_params_list,
    std::vector<user> &prior_users) {
  const auto &cfg = impl_->get_mm_config();
  // Manual users will be placed outdoor only for now.
  const auto *nav_mesh_ptr = impl_->get_nav_mesh_outdoor();
  return aerial::sim::mm::add_manual_user(
      waypoints, ID, cfg, wp_cfg, wp_params_list, prior_users, nav_mesh_ptr);
}

int32_t
mobility_state::generate_ue_mobility(const bounding_area_info *spawn_zone,
                                     std::vector<user> &prior_users) {
  return impl_->generate_ue_mobility(spawn_zone, prior_users);
}

void mobility_state::set_mobility_data(const std::vector<user> &ext_users) {
  impl_->set_mobility_data(ext_users);
}

void mobility_state::set_mobility_scatterers(
    const std::vector<scatterer> &ext_scatterers) {
  impl_->set_mobility_scatterers(ext_scatterers);
}

} // namespace aerial::sim::mm

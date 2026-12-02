/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <random>
#include <iostream>
#include "mobility_state_impl.hpp"
#include "generate_users.hpp"
#include "helper_math.h"
#include "utils.hpp"
#include "logger.hpp"
#include "navigation_mesh/NavigationMesh.h"

namespace aerial::sim::mm {

int32_t
add_manual_user(const std::vector<float3> &waypoints, unsigned int ID,
                const config &cfg, const waypoint_config wp_cfg,
                const std::vector<waypoint_params> &wp_params_list,
                std::vector<user> &prior_users,
                const navmesh::NavigationMesh<float, int> *nav_mesh_ptr) {
  float dist_threshold = 1.0 * cfg.scale;
  if (waypoints.empty()) {
    LOG(ERROR) << "Got empty waypoints vector for user " << ID;
    return -1;
  }
  if (wp_cfg == waypoint_config::none && waypoints.size() != 1) {
    LOG(ERROR) << "Got non-user-defined waypoint config with waypoints of size "
               << waypoints.size() << ".  Expected only one waypoint.";
    return -1;
  }

  std::uniform_real_distribution<> dis(cfg.speed.x, cfg.speed.y);
  std::random_device rd;
  auto seed =
      cfg.is_seeded ? std::seed_seq{cfg.seed + ID} : std::seed_seq{rd()};
  std::mt19937 gen(seed);
  auto wp_params_list_size = wp_params_list.size();
  float3 point = waypoints.at(0);
  auto loc = nav_mesh_ptr->closestLocationSnap(point);
  waypoint wp{};
  {
    waypoint_params wp_params = (wp_params_list_size > 0)
                                    ? wp_params_list[0]
                                    : waypoint_params{0.0f, 0.0f, 0.0f};
    wp.ID = static_cast<uint32_t>(nav_mesh_ptr->getTriangleIndex(loc));
    wp.point = make_float3(loc[0], loc[1], loc[2]);
    wp.speed_mps =
        wp_params.speed_mps != 0.0 ? wp_params.speed_mps : cfg.scale * dis(gen);
    wp.stop_sec = wp_params.pause_duration_seconds;
    wp.azimuth_offset_rad = wp_params.azimuth_offset_rad;
    wp.arrival_time_seconds = wp_params.arrival_time_seconds;
    wp.mech_tilt_deg = wp_params.mech_tilt_deg;
  }

  constexpr auto is_manual = true;
  const auto is_manual_mobility = (wp_cfg == waypoint_config::user_defined);
  const auto is_indoor = false; // all manual UEs are outdoor for now
  user manual_user(ID, wp, gen, is_manual, is_manual_mobility, is_indoor);

  // If the user did not manually define additional waypoints then this loop
  // will not execute. Only the initial waypoint will be used to define the
  // placement of the user.
  for (unsigned int k = 1; k < waypoints.size(); k++) {
    auto prev_wp_loc = loc;
    float3 point = waypoints.at(k);
    waypoint_params wp_params = (wp_params_list_size > k)
                                    ? wp_params_list[k]
                                    : waypoint_params{0.0f, 0.0f, 0.0f};
    loc = nav_mesh_ptr->closestReachableLocationSnap(prev_wp_loc, point);
    if (dist_threshold < distance(point, make_float3(loc[0], loc[1], loc[2]))) {
      LOG(WARNING)
          << "Waypoint " << k
          << " has been misplaced being replaced by reachable waypoint";
    }

    // Return if no reachable location found from previous waypoint
    // Note loc is a type Location_t that has a bool() operator,
    // which returns whether the location is valid or not.
    if (!bool(loc)) {
      LOG(ERROR) << "Navmesh returned invalid location for user " << ID
                 << ", waypoint=" << k;
      return -1;
    }
    waypoint wp{};
    wp.ID = static_cast<uint32_t>(nav_mesh_ptr->getTriangleIndex(loc));
    wp.point = make_float3(loc[0], loc[1], loc[2]);
    wp.speed_mps =
        wp_params.speed_mps != 0.0 ? wp_params.speed_mps : cfg.scale * dis(gen);
    wp.stop_sec = wp_params.pause_duration_seconds;
    wp.azimuth_offset_rad = wp_params.azimuth_offset_rad;
    wp.arrival_time_seconds = wp_params.arrival_time_seconds;
    wp.mech_tilt_deg = wp_params.mech_tilt_deg;

    constexpr size_t these_users_only_persist_for_one_batch = 0;
    manual_user.add_waypoint(these_users_only_persist_for_one_batch, wp);
  }

  prior_users.push_back(manual_user);

  return 0;
}

} // namespace aerial::sim::mm

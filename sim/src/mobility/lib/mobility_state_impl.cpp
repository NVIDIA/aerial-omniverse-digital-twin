/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <iostream>
#include <unordered_set>
#include <chrono>
#include <iomanip>
#include <cmath>
#include "mobility_api.hpp"
#include "generate_trajectories.hpp"
#include "generate_users.hpp"
#include "sample_trajectories.hpp"
#include "utils.hpp"
#include "logger.hpp"
#include "mobility_state_impl.hpp"
#include "helper_math.h"
#include "fmt/format.h"

namespace {
// Check spawn zone has at least two triangles so we can place at least two
// waypoints.
bool is_valid_spawn_zone(const std::vector<double> &spawn_zone) {
  auto non_zero_count = 0;
  for (auto area : spawn_zone) {
    if (area != 0.0) {
      ++non_zero_count;
    }
  }
  const auto percent =
      spawn_zone.empty()
          ? 0.0
          : static_cast<double>(non_zero_count * 100.0) / spawn_zone.size();
  LOG(DEBUG) << "UE spawn zone contains " << non_zero_count << "/"
             << spawn_zone.size() << std::fixed << std::setprecision(2) << " ("
             << percent << "%) triangles";

  constexpr auto min_triangles = 2;
  return non_zero_count >= min_triangles;
}

// We keep track of existing ue ids in a set so as to not duplicate the id when
// adding a new one. There may be gaps in the list if the end user deleted a ue.
// If so, we fill in the gap.
[[nodiscard]] uint32_t
find_next_available_ue_id(const std::unordered_set<uint32_t> &ids) {
  uint32_t k = 0;
  for (k = 0; k < ids.size(); ++k) {
    constexpr auto user_id_counting_starts_from_one = 1;
    const auto id = k + user_id_counting_starts_from_one;
    const auto found_gap_in_user_id_list = ids.find(id) == ids.cend();
    if (found_gap_in_user_id_list) {
      return id;
    }
  }

  return ids.size() + 1;
}

void sort_mobility_users(std::vector<aerial::sim::mm::user> &users) {
  std::sort(users.begin(), users.end(),
            [](const aerial::sim::mm::user &a, const aerial::sim::mm::user &b)
                -> bool { return a.uID < b.uID; });
}
} // namespace

namespace aerial::sim::mm {
mobility_state::impl::impl(const std::vector<float3> &ext_vertices,
                           const std::vector<int3> &ext_triangles_outdoor,
                           const std::vector<int3> &ext_triangles_indoor)
    : vertices(ext_vertices), triangles_outdoor(ext_triangles_outdoor),
      triangles_indoor(ext_triangles_indoor),
      nav_mesh_outdoor_ptr(
          std::make_unique<navmesh::NavigationMesh<float, int>>(
              ext_vertices, ext_triangles_outdoor)),
      nav_mesh_indoor_ptr(std::make_unique<navmesh::NavigationMesh<float, int>>(
          ext_vertices, ext_triangles_indoor)) {}

void mobility_state::impl::set_mobility_data(
    const std::vector<aerial::sim::mm::user> &ext_users) {
  users = ext_users;
}

void mobility_state::impl::set_mobility_scatterers(
    const std::vector<aerial::sim::mm::scatterer> &ext_scatterers) {
  scatterers = ext_scatterers;
}

int32_t mobility_state::impl::append_mobility_data(
    const std::vector<aerial::sim::mm::user> &ext_users) {
  if (ext_users.size() != users.size()) {
    LOG(ERROR) << "external users size (" << std::to_string(ext_users.size())
               << ") does not match users size ("
               << std::to_string(users.size()) << ")";
    return -1;
  }

  for (size_t u = 0; u < ext_users.size(); ++u) {
    auto &ext_ue = ext_users.at(u);
    auto &my_ue = users.at(u);

    auto &fs = ext_ue.flattened_samples;
    my_ue.flattened_samples.insert(my_ue.flattened_samples.end(), fs.cbegin(),
                                   fs.cend());

    constexpr size_t these_users_only_persist_for_one_batch = 0;
    my_ue.batch_samples.emplace_back(fs);
    my_ue.batch_waypoints.emplace_back(
        ext_ue.batch_waypoints.at(these_users_only_persist_for_one_batch));
    my_ue.batch_trajectories.emplace_back(
        ext_ue.batch_trajectories.at(these_users_only_persist_for_one_batch));
  }

  return 0;
}

tl::expected<std::vector<user>, std::string>
mobility_state::impl::generate_users(
    const config &cfg, std::vector<user> &prior_users,
    navmesh::NavigationMesh<float, int> &nav_mesh_outdoor,
    navmesh::NavigationMesh<float, int> &clipped_nav_mesh_outdoor,
    navmesh::NavigationMesh<float, int> &clipped_nav_mesh_indoor,
    const uint32_t batch, const uint32_t num_procedural_users) {

  std::uniform_real_distribution<> dis(cfg.speed.x, cfg.speed.y);
  int32_t num_indoor_users = 0;
  if (clipped_nav_mesh_indoor.getIndices().size()) {
    num_indoor_users = static_cast<int32_t>(
        std::round(num_procedural_users * cfg.percentage_indoor_users / 100.0));
    const auto iusers = static_cast<int32_t>(cfg.users);
    num_indoor_users = std::min(iusers, num_indoor_users);
  }
  std::vector<user> users;
  constexpr size_t these_users_only_persist_for_one_batch = 0;
  std::unordered_set<uint32_t> user_ids{};
  for (auto &prior_user : prior_users) {
    users.push_back(prior_user);
    user_ids.insert(prior_user.uID);
    // We need to re-run the prior user's generator every time we add a
    // user, otherwise all users that are created from it end up with
    // the same initial generator state.
    std::ignore = prior_user.generator();

    // If applicable, remove other waypoints for this user and modify the first
    // waypoint for new drop.
    auto &user = users.back();
    const bool redrop_this_user =
        (batch > 0) && !(user.is_manual && user.is_manual_mobility);
    if (redrop_this_user) {
      auto *clipped_nav_mesh = &clipped_nav_mesh_outdoor;
      if (user.is_manual) {
        // If the user is manual, we use the original nav_mesh_outdoor
        // to be able to generate users even outside the spawn zone
        clipped_nav_mesh = &nav_mesh_outdoor;
      } else if (num_indoor_users > 0 && !user.is_manual &&
                 user.is_indoor_mobility) {
        clipped_nav_mesh = &clipped_nav_mesh_indoor;
        num_indoor_users--;
      }

      auto loc = clipped_nav_mesh->randomLocation();
      // batch_waypoints is a 2D vector with dimensions: [batch, waypoints]
      // first clear all other batches, except the first
      // and then clear all but the first waypoint in this batch
      user.batch_waypoints.resize(1);
      user.batch_waypoints.at(these_users_only_persist_for_one_batch).resize(1);

      auto &first_wp =
          user.batch_waypoints.at(these_users_only_persist_for_one_batch).at(0);
      first_wp.ID =
          static_cast<uint32_t>(clipped_nav_mesh->getTriangleIndex(loc));
      first_wp.point = make_float3(loc[0], loc[1], loc[2]);
      first_wp.speed_mps = cfg.scale * dis(user.generator);
      first_wp.stop_sec = 0.0;
      first_wp.azimuth_offset_rad = 0.0;
    }
  }

  // Create procedural ues.  Note if batch > 0, the procedural ues
  // were already created and they are in the prior_users vector already,
  // so this loop will not run.
  for (unsigned int k = users.size(); k < cfg.users; k++) {
    std::random_device rd;
    auto seed =
        cfg.is_seeded ? std::seed_seq{cfg.seed + k} : std::seed_seq{rd()};
    std::mt19937 gen(seed);
    auto *clipped_nav_mesh = &clipped_nav_mesh_outdoor;
    bool is_indoor_mobility = false;
    if (num_indoor_users > 0) {
      clipped_nav_mesh = &clipped_nav_mesh_indoor;
      is_indoor_mobility = true;
      num_indoor_users--;
    }
    clipped_nav_mesh->randomSeed(gen());
    auto loc = clipped_nav_mesh->randomLocation();
    waypoint wp{};
    wp.ID = static_cast<uint32_t>(clipped_nav_mesh->getTriangleIndex(loc));
    wp.point = make_float3(loc[0], loc[1], loc[2]);
    wp.speed_mps = cfg.scale * dis(gen);
    wp.stop_sec = 0.0;
    wp.azimuth_offset_rad = 0;

    const auto id = find_next_available_ue_id(user_ids);
    user_ids.insert(id);
    users.push_back(user(id, wp, gen, false, false, is_indoor_mobility));
  }

  for (auto &user : users) {
    auto *clipped_nav_mesh = user.is_indoor_mobility
                                 ? &clipped_nav_mesh_indoor
                                 : &clipped_nav_mesh_outdoor;

    float elapsed = user.elapsed(these_users_only_persist_for_one_batch);
    const auto prev_wp =
        user.batch_waypoints.at(these_users_only_persist_for_one_batch).back();
    auto prev_wp_loc = clipped_nav_mesh->closestLocation(prev_wp.point);
    auto loc = prev_wp_loc;
    if (!prev_wp_loc) {
      prev_wp_loc = clipped_nav_mesh->closestLocationSnap(prev_wp.point);
    }

    while (elapsed < cfg.duration) {
      auto attempts = 0;
      constexpr auto max_attempts = 30;
      do {
        loc = clipped_nav_mesh->randomReachableLocation(prev_wp_loc);
        if (length(make_float3(loc[0], loc[1], loc[2]) -
                   make_float3(prev_wp_loc[0], prev_wp_loc[1],
                               prev_wp_loc[2])) != 0.0) {
          break;
        }
      } while (++attempts < max_attempts);

      if (attempts == max_attempts) {
        LOG(WARNING) << "Cannot find new waypoints for user=" << user.uID;
        break;
      }

      waypoint wp{};
      wp.ID = static_cast<uint32_t>(clipped_nav_mesh->getTriangleIndex(loc));
      wp.point = make_float3(loc[0], loc[1], loc[2]);
      wp.speed_mps = cfg.scale * dis(user.generator);
      wp.stop_sec = 0.0;
      wp.azimuth_offset_rad = 0.0;

      user.add_waypoint(these_users_only_persist_for_one_batch, wp);
      elapsed = user.elapsed(these_users_only_persist_for_one_batch);
      prev_wp_loc = loc;
    }
  }
  return users;
}

int32_t
mobility_state::impl::generate_ue_mobility(const bounding_area_info *spawn_zone,
                                           std::vector<user> &prior_users) {

  constexpr auto max_num_ues = 10000;
  if (mm_cfg.users > max_num_ues) {
    LOG(ERROR)
        << "The number of UEs is larger than the maximum allowed number of "
           "UEs that can be run simultaneously (currently set to "
        << max_num_ues << ")";
    return -1;
  }

  LOG(DEBUG) << "Vertices: " << vertices.size()
             << ", Triangles outdoor: " << triangles_outdoor.size()
             << ", Triangles indoor: " << triangles_indoor.size();
  navmesh::NavigationMesh<float, int> clipped_nav_mesh_outdoor =
      *nav_mesh_outdoor_ptr;
  navmesh::NavigationMesh<float, int> clipped_nav_mesh_indoor =
      *nav_mesh_indoor_ptr;
  if (spawn_zone != nullptr) {
    // derive spawn zone clipping planes from the convex ring

    auto &ring = spawn_zone->ring;

    // four consecutive floats (p0-p3) define a clipping plane
    // p0 * x + p1 * y + p2 * z = p3
    // the positive side of the plane is considered outside

    std::vector<float> clip_planes(4 * ring.size());
    for (size_t i = 0; i < ring.size(); ++i) {
      size_t j = (i + 1) % ring.size();
      float dx = ring[j].x - ring[i].x;
      float dy = ring[j].y - ring[i].y;
      clip_planes[4 * i + 0] = dy;
      clip_planes[4 * i + 1] = -dx;
      clip_planes[4 * i + 2] = 0;
      clip_planes[4 * i + 3] = ring[i].x * dy - ring[i].y * dx;
    }

    // apply the clipping planes to the meshes

    constexpr uint8_t MIN_TRIANGLE_INDICES = 6;
    clipped_nav_mesh_outdoor = nav_mesh_outdoor_ptr->applyBounds(
        clip_planes.data(), clip_planes.size() / 4);
    // Invalid spawn zone use existing nav_mesh
    if (!triangles_outdoor.empty() &&
        clipped_nav_mesh_outdoor.getIndices().size() < MIN_TRIANGLE_INDICES) {
      LOG(WARNING) << "Invalid spawn zone: provided by user. Using orignal "
                      "outdoor navigation mesh";
      clipped_nav_mesh_outdoor = *nav_mesh_outdoor_ptr;
    }

    clipped_nav_mesh_indoor = nav_mesh_indoor_ptr->applyBounds(
        clip_planes.data(), clip_planes.size() / 4);
    // Invalid spawn zone use existing nav_mesh
    if (!triangles_indoor.empty() &&
        clipped_nav_mesh_indoor.getIndices().size() < MIN_TRIANGLE_INDICES) {
      LOG(WARNING)
          << "Invalid spawn zone: provided by user. Using original indoor "
             "navigation mesh";
      clipped_nav_mesh_indoor = *nav_mesh_indoor_ptr;
    }
  }

  const auto iusers = static_cast<int32_t>(mm_cfg.users);
  const auto imanual = static_cast<int32_t>(prior_users.size());
  const auto num_procedural_users = std::max(0, iusers - imanual);
  LOG(DEBUG) << "Generating total_users=" << mm_cfg.users
             << ", manual_users=" << imanual
             << ", procedural_users=" << num_procedural_users;

  for (size_t b = 0; b < mm_cfg.batches; ++b) {
    auto users_ret = generate_users(
        mm_cfg, prior_users, *nav_mesh_outdoor_ptr, clipped_nav_mesh_outdoor,
        clipped_nav_mesh_indoor, b, num_procedural_users);
    if (!users_ret) {
      LOG(ERROR) << users_ret.error();
      return -1;
    }
    auto &users = *users_ret;
    prior_users = users;

    for (auto &u : users) {
      constexpr size_t these_users_only_persist_for_one_batch = 0;
      const auto &waypoints =
          u.batch_waypoints.at(these_users_only_persist_for_one_batch);
      navmesh::NavigationMesh<float, int> *clipped_nav_mesh = nullptr;

      // If the user is manual, we use the original nav_mesh_outdoor
      // to generate the trajectory even outside the spawn zone
      if (u.is_manual) {
        clipped_nav_mesh = nav_mesh_outdoor_ptr.get();
      } else if (u.is_indoor_mobility) {
        clipped_nav_mesh = &clipped_nav_mesh_indoor;
      } else {
        clipped_nav_mesh = &clipped_nav_mesh_outdoor;
      }
      const auto [trajectory, err] =
          generate_trajectory(waypoints, *clipped_nav_mesh);
      if (err != 0) {
        LOG(ERROR) << "generate_trajectory returned an error: " << err;
        return -1;
      }
      const auto samples = sample_trajectory(trajectory, mm_cfg);
      const auto truncated_trajectory =
          truncate_trajectory(trajectory, samples);
      u.batch_samples.emplace_back(samples);
      u.batch_trajectories.emplace_back(truncated_trajectory);
      u.flattened_samples = u.batch_samples.back();
    }

    if (b == 0) {
      set_mobility_data(users);
    } else {
      int32_t ret = 0;
      if ((ret = append_mobility_data(users)) != 0) {
        return ret;
      }
    }
  }

  // sort users by ID, required by EMSolver
  sort_mobility_users(users);

  return 0;
}

} // namespace aerial::sim::mm

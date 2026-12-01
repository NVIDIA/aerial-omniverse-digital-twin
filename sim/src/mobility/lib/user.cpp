/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>

#include "range/v3/all.hpp"

#include "mobility_api.hpp"
#include "user_v2.hpp"
#include "helper_math.h"
#include "utils.hpp" // find_which_triangle_or_snap_to_closest
#include "logger.hpp"

namespace {
template <typename T, template <typename> class CONTAINER>
void print(const CONTAINER<T> &c) noexcept {
  for (const auto &inner : c) {
    LOG(DEBUG) << inner << '\n';
  }
}
template <typename T, template <typename> class CONTAINER>
void print(const CONTAINER<CONTAINER<T>> &c) noexcept {
  for (const auto &outer : c) {
    print(outer);
    LOG(DEBUG) << "\n";
  }
}
} // namespace

namespace aerial::sim::mm {

user::user(bool is_m, bool is_mm, bool is_indoor)
    : is_manual(is_m), is_manual_mobility(is_mm),
      is_indoor_mobility(is_indoor) {
  batch_waypoints.emplace_back(std::vector<waypoint>());
}

user::user(bool is_m, bool is_mm, bool is_indoor, bool is_3d_mobility)
    : is_manual(is_m), is_manual_mobility(is_mm), is_indoor_mobility(is_indoor),
      is_3d(is_3d_mobility) {
  batch_waypoints.emplace_back(std::vector<waypoint>());
}

user::user(const unsigned int ID, const waypoint &wp, std::mt19937 &gen,
           const bool is_m, const bool is_mm, const bool is_indoor_mobility)
    : uID(ID), generator(gen), is_manual(is_m), is_manual_mobility(is_mm),
      is_indoor_mobility(is_indoor_mobility) {
  batch_waypoints.emplace_back(std::vector<waypoint>());
  batch_waypoints.back().emplace_back(wp);
}

void user::add_waypoint(const size_t batch, const waypoint &wp) {
  batch_waypoints.at(batch).emplace_back(wp);
}

void user::set_indoor_mobility(const bool is_indoor) {
  is_indoor_mobility = is_indoor;
}

float user::elapsed(const size_t batch) {
  float duration = 0;

  for (size_t k = 1; k < batch_waypoints.at(batch).size(); k++) {
    duration += batch_waypoints.at(batch).at(k - 1).stop_sec;
    float distance = length(batch_waypoints.at(batch).at(k).point -
                            batch_waypoints.at(batch).at(k - 1).point);
    duration += distance / batch_waypoints.at(batch).at(k - 1).speed_mps;
  }

  duration += batch_waypoints.at(batch).back().stop_sec;

  return duration;
}

std::vector<uint32_t> user::batch_indices() const {
  // num_batches is the first dimension of batch_waypoints_,
  // and batch_indices is in the range [0, num_batches)
  const auto num_batches = batch_waypoints.size();
  std::vector<uint32_t> indices(num_batches);
  std::iota(indices.begin(), indices.end(), 0);
  return indices;
}

namespace v2 {
bool user::add_waypoints(const config &cfg,
                         navmesh::NavigationMesh<float, int> &nav_mesh,
                         const std::vector<float3> &waypoints) {
  for (const auto &w : waypoints) {
    const float3 point = w;
    auto loc = nav_mesh.closestLocationSnap(point.x, point.y, point.z);
    waypoint wp{};
    wp.ID = nav_mesh.getTriangleIndex(loc);
    wp.point = make_float3(loc[0], loc[1], loc[2]);
    wp.speed_mps = get_speed(cfg.scale, {cfg.speed.x, cfg.speed.y}, rnd_);
    wp.stop_sec = 0;
    wp.azimuth_offset_rad = 0.0f;
    constexpr size_t these_users_only_persist_for_one_batch = 0;
    add_waypoint(these_users_only_persist_for_one_batch, wp);
  }
  return true;
}

void user::add_batch_sample(std::vector<sample> s) {
  std::ignore = batch_samples_.emplace_back(std::move(s));
  flattened_samples_ =
      batch_samples_ | ranges::views::join | ranges::to<std::vector<sample>>;
}

void user::add_waypoint(const size_t batch, const waypoint &wp) {
  batch_waypoints_.at(batch).push_back(wp);
}

float user::elapsed(const std::size_t batch) {
  float duration = 0;

  const auto &wpsvec = batch_waypoints_.at(batch);
  for (size_t k = 1; k < wpsvec.size(); k++) {
    duration += wpsvec.at(k - 1).stop_sec;
    float distance = length(wpsvec.at(k).point - wpsvec.at(k - 1).point);
    const auto speed = wpsvec.at(k - 1).speed_mps;
    if (0 == speed) {
      throw std::invalid_argument("Speed is zero, cannot divide by zero");
    }
    duration += distance / speed;
  }

  duration += wpsvec.back().stop_sec;

  return duration;
}

void user::dump() const noexcept {
  LOG(DEBUG) << "User ID " << uID_ << '\n' << "waypoints ";
  print(batch_waypoints_);
  LOG(DEBUG) << "samples ";
  print(batch_samples_);
  LOG(DEBUG) << "trajectories ";
  print(batch_trajectories_);
  LOG(DEBUG) << "flatten samples ";
  print(flattened_samples_);
}

} // namespace v2

} // namespace aerial::sim::mm

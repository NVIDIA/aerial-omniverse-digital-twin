/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "generate_trajectories.hpp"
#include "logger.hpp"
#include "helper_math.h" // for length() on float3

namespace aerial::sim::mm {
[[nodiscard]] std::pair<std::vector<waypoint>, int32_t>
generate_trajectory(const std::vector<waypoint> &waypoints,
                    navmesh::NavigationMesh<float, int> &nav_mesh) {
  std::vector<waypoint> trajectory;
  trajectory.reserve(waypoints.size());
  if (waypoints.size() < 2) {
    return std::make_pair(trajectory, -1);
  }
  auto wp1 = waypoints.at(0);
  auto from =
      nav_mesh.closestLocationSnap(wp1.point.x, wp1.point.y, wp1.point.z);

  for (unsigned int w = 1; w < waypoints.size(); w++) {
    waypoint wp2 = waypoints.at(w);
    auto to =
        nav_mesh.closestLocationSnap(wp2.point.x, wp2.point.y, wp2.point.z);
    // try to just draw a straight line without any pathfinding
    auto path = nav_mesh.straightPath(from, to);

    if (!path) {
      // try a* instead
      path = nav_mesh.a_star(from, to);
      if (!path) {
        // skip this waypoint since no path is available
        LOG(WARNING) << "Cannot find A* path from: (" << from[0] << ", "
                     << from[1] << ", " << from[2] << ") to: (" << to[0] << ", "
                     << to[1] << ", " << to[2] << ")";
        break;
      } else {
        // if we found one make it nicer
        path = nav_mesh.straightenPath(*path);
      }
    }

    trajectory.push_back(wp1);
    if (path) {
      for (auto iter = path->begin() + 1; iter != path->end(); ++iter) {
        auto loc = *iter;
        waypoint wp{};
        wp.ID = -1;
        wp.point = make_float3(loc[0], loc[1], loc[2]);
        // Set stop_sec to 0 to indicate that the vehicle should not stop at
        // this non user defined waypoint, instead, it will reach this point
        // after the stop time is over on the user defined waypoint.
        wp.stop_sec = 0;
        wp.speed_mps = wp1.speed_mps;
        wp.azimuth_offset_rad = wp1.azimuth_offset_rad;
        trajectory.push_back(wp);
      }
    }
    wp1 = wp2;
    from = to;
  }

  trajectory.push_back(waypoints.back());

  // re compute speeds if we have non-negative arrival time (case of GPX, etc.)
  // if trajectory has at least 2 waypoints, we can compute distance and
  // thererfore speed, otherwise trajectory is returned as is
  if (trajectory.size() >= 2) {
    size_t anchor_wp_idx = 0; // most recent main waypoint

    if (trajectory.front().arrival_time_seconds < 0) {
      trajectory.front().arrival_time_seconds = 0;
    }

    for (size_t i = 1; i < trajectory.size(); ++i) {
      if (trajectory[i].arrival_time_seconds >= 0) {
        // compute the distance of segment that is between two anchor waypoints
        float dist = 0.0f;
        for (size_t k = anchor_wp_idx; k < i; ++k) {
          dist += length(trajectory[k + 1].point - trajectory[k].point);
        }

        float dt = trajectory[i].arrival_time_seconds -
                   trajectory[anchor_wp_idx].arrival_time_seconds -
                   trajectory[anchor_wp_idx].stop_sec;

        // if dt is degen
        constexpr float min_dt = 1e-3f;
        if (dt < min_dt) {
          dt = min_dt;
        }

        const float updated_speed = dist / dt;

        // update  intermediate with recalc of speed
        for (size_t k = anchor_wp_idx; k < i; ++k) {
          trajectory[k].speed_mps = updated_speed;
        }

        anchor_wp_idx = i;
      }
    }
  }

  return std::make_pair(trajectory, 0);
}

} // namespace aerial::sim::mm

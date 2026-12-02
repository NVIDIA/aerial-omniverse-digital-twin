/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fstream>
#include <iostream>

#include "sample_trajectories.hpp"
#include "utils.hpp"
#include "mobility_api.hpp"
#include "logger.hpp"
#include "helper_math.h"
#include "math_utils.hpp"

namespace aerial::sim::mm {

void trajectory_traverse(double &time, double &time_since_waypoint,
                         const double interval,
                         const std::vector<waypoint> &trajectory,
                         std::vector<sample> &sampled_trajectory,
                         unsigned int &idx_next, waypoint &last, waypoint &next,
                         float3 &current, bool is_search) {
  if (time_since_waypoint < last.stop_sec) {
    // Use exact values from current waypoint (no interpolation)
    sampled_trajectory.emplace_back(sample(current, time, last.speed_mps,
                                           last.azimuth_offset_rad,
                                           last.mech_tilt_deg));
  } else {
    float delta_t;

    if (time_since_waypoint - last.stop_sec < interval) {
      delta_t = time_since_waypoint - last.stop_sec;
    } else {
      delta_t = interval;
    }

    float delta_s = last.speed_mps * delta_t;

    float3 r = unit_vector(last.point, next.point);
    current += delta_s * r;

    if (distance(last.point, current) < distance(last.point, next.point)) {
      // Use exact values from current waypoint (no interpolation)
      sampled_trajectory.emplace_back(sample(current, time, last.speed_mps,
                                             last.azimuth_offset_rad,
                                             last.mech_tilt_deg));
    } else {
      current -= delta_s * r;

      float dst = distance(current, next.point);

      if (is_search) {
        time_since_waypoint -= dst / last.speed_mps;
      } else {
        time_since_waypoint = interval - dst / last.speed_mps;
      }

      if (idx_next < trajectory.size() - 1) {
        last = next;
        idx_next += 1;
        next = trajectory.at(idx_next);

        current = last.point;

        trajectory_traverse(time, time_since_waypoint, interval, trajectory,
                            sampled_trajectory, idx_next, last, next, current,
                            true);
      } else {
        // Use exact values from current waypoint (no interpolation)
        sampled_trajectory.emplace_back(sample(next.point, time, last.speed_mps,
                                               last.azimuth_offset_rad,
                                               last.mech_tilt_deg));
        return;
      }
    }
  }
  return;
}

std::vector<sample> sample_trajectory(const std::vector<waypoint> &trajectory,
                                      const config &cfg) {
  std::vector<sample> sampled_trajectory;

  const auto interval = static_cast<double>(cfg.interval);
  const auto duration = static_cast<double>(cfg.duration);
  // only add end sample to duration if not in slot symbol mode
  size_t total_iterations_per_batch =
      static_cast<size_t>(std::ceil((duration + interval) / interval));
  if (cfg.slot_symbol_mode) {
    total_iterations_per_batch = cfg.slots_per_batch * cfg.samples_per_slot;
  }

  double time = 0.0;
  double time_since_waypoint = 0.0;

  waypoint last = trajectory.front();

  unsigned int idx_next = 1;
  waypoint next = trajectory.at(idx_next);

  float3 current = last.point;

  // Use exact values from first waypoint (no interpolation)
  sampled_trajectory.emplace_back(sample(
      current, 0, last.speed_mps, last.azimuth_offset_rad, last.mech_tilt_deg));

  for (size_t i = 0; i < total_iterations_per_batch; i++) {
    time = (i + 1) * interval;
    time_since_waypoint += interval;

    trajectory_traverse(time, time_since_waypoint, interval, trajectory,
                        sampled_trajectory, idx_next, last, next, current,
                        false);
  }

  for (unsigned int s = 0; s < sampled_trajectory.size() - 1; s++) {
    sample next = sampled_trajectory.at(s + 1);
    sample current = sampled_trajectory.at(s);

    if (current.point == next.point) {
      // keep orientation fixed and choose initial value if stationary
      sampled_trajectory.at(s).orientation =
          (s > 0)
              ? sampled_trajectory.at(s - 1).orientation
              : rotate(current.azimuth_offset_rad, make_float3(1.0, 0.0, 0.0));
    } else {
      // calculate new orientation from movement direction
      sampled_trajectory.at(s).orientation = rotate(
          current.azimuth_offset_rad, unit_vector(current.point, next.point));
    }
  }

  // remove the extra sample used to calculate the last user orientation
  if (!sampled_trajectory.empty()) {
    sampled_trajectory.pop_back();
  }

  return sampled_trajectory;
}

std::vector<waypoint>
truncate_trajectory(const std::vector<waypoint> &trajectory,
                    const std::vector<sample> &sampled) {
  double sampled_length = 0;
  for (unsigned int s = 0; s < sampled.size() - 1; s++) {
    sampled_length += distance(sampled.at(s).point, sampled.at(s + 1).point);
  }

  std::vector<waypoint> truncated_trajectory;

  double truncated_length = 0;

  for (unsigned int w = 0; w < trajectory.size() - 1; w++) {
    truncated_trajectory.push_back(trajectory.at(w));

    double delta = distance(trajectory.at(w).point, trajectory.at(w + 1).point);

    if (truncated_length + delta < sampled_length) {
      truncated_length += delta;
    } else {
      double dist_wp1_wp2 =
          distance(trajectory.at(w).point, trajectory.at(w + 1).point);
      double dist_wp1_ep =
          distance(trajectory.at(w).point, sampled.back().point);
      double dist_wp2_ep =
          distance(trajectory.at(w + 1).point, sampled.back().point);

      if ((dist_wp1_ep <= dist_wp1_wp2) && (dist_wp2_ep <= dist_wp1_wp2)) {
        waypoint wp;

        wp.ID = -1;
        wp.point = sampled.back().point;
        wp.speed_mps = trajectory.at(w).speed_mps;
        wp.stop_sec = 0;
        wp.azimuth_offset_rad = 0.0f;
        wp.mech_tilt_deg = 0.0f;
        wp.arrival_time_seconds = -1;

        truncated_trajectory.push_back(wp);
        break;
      } else {
        LOG(DEBUG) << "Attempted to truncate, but something went wrong!";
        truncated_length +=
            distance(trajectory.at(w).point, trajectory.at(w + 1).point);
      }
    }
  }

  return truncated_trajectory;
}

} // namespace aerial::sim::mm

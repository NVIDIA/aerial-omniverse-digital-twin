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
#include "sample_trajectories.hpp"

namespace aerial::sim::mm {
std::vector<sample> urban_mobility_utils::sample_waypoint_trajectory(
    const std::vector<waypoint> &trajectory, const config &cfg) {
  return sample_trajectory(trajectory, cfg);
}

std::vector<waypoint> urban_mobility_utils::truncate_waypoint_trajectory(
    const std::vector<waypoint> &trajectory,
    const std::vector<sample> &samples) {
  return truncate_trajectory(trajectory, samples);
}

} // namespace aerial::sim::mm

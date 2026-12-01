/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "math_utils.hpp"
#include "mobility_api.hpp"

namespace aerial::sim::mm {
bool aerial::sim::mm::waypoint::operator==(
    const aerial::sim::mm::waypoint &wp) const noexcept {
  return std::tie(ID, point, stop_sec, speed_mps, azimuth_offset_rad,
                  arrival_time_seconds, mech_tilt_deg) ==
         std::tie(wp.ID, wp.point, wp.stop_sec, wp.speed_mps,
                  wp.azimuth_offset_rad, wp.arrival_time_seconds,
                  wp.mech_tilt_deg);
}

std::ostream &operator<<(std::ostream &os,
                         const aerial::sim::mm::waypoint &wp) noexcept {
  os << "id: " << wp.ID << ", point " << wp.point << ", stop" << wp.stop_sec
     << ", speed " << wp.speed_mps << ", azimuth_offset "
     << wp.azimuth_offset_rad << ", arrival_time " << wp.arrival_time_seconds
     << ", mech_tilt " << wp.mech_tilt_deg;
  return os;
}
} // namespace aerial::sim::mm

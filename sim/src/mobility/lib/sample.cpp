/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "math_utils.hpp"
#include "mobility_api.hpp"

namespace aerial::sim::mm {
std::ostream &operator<<(std::ostream &os, const sample &s) noexcept {
  os << "point: " << s.point << ", orientation: " << s.orientation
     << ", time: " << s.time << ", speed: " << s.speed_mps
     << ", azimuth_offset: " << s.azimuth_offset_rad
     << ", mech_tilt_deg: " << s.mech_tilt_deg << '\n';
  return os;
}
} // namespace aerial::sim::mm
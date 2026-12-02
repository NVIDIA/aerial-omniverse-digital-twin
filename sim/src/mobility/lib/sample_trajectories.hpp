/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef SAMPLE_TRAJECTORIES_HPP
#define SAMPLE_TRAJECTORIES_HPP

#include "mobility_api.hpp"
#include <vector>

namespace aerial::sim::mm {

[[nodiscard]] std::vector<sample>
sample_trajectory(const std::vector<waypoint> &trajectory, const config &cfg);

[[nodiscard]] std::vector<waypoint>
truncate_trajectory(const std::vector<waypoint> &trajectory,
                    const std::vector<sample> &samples);

} // namespace aerial::sim::mm
#endif

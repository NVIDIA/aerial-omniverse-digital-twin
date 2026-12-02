/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GENERATE_TRAJECTORIES_HPP
#define GENERATE_TRAJECTORIES_HPP

#include <vector>
#include "mobility_api.hpp"
#include "navigation_mesh/NavigationMesh.h"

namespace aerial::sim::mm {

[[nodiscard]] std::pair<std::vector<waypoint>, int32_t>
generate_trajectory(const std::vector<waypoint> &waypoints,
                    navmesh::NavigationMesh<float, int> &nav_mesh);

} // namespace aerial::sim::mm

#endif

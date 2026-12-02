/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GENERATE_USERS_HPP
#define GENERATE_USERS_HPP

#include <vector>
#include <cuda_runtime.h>
#include "mobility_api.hpp"

namespace aerial::sim::mm {

[[nodiscard]] int32_t
add_manual_user(const std::vector<float3> &waypoints, unsigned int ID,
                const config &cfg, const waypoint_config wp_cfg,
                const std::vector<waypoint_params> &wp_params_list,
                std::vector<user> &prior_users,
                const navmesh::NavigationMesh<float, int> *nav_mesh_ptr);

} // namespace aerial::sim::mm

#endif

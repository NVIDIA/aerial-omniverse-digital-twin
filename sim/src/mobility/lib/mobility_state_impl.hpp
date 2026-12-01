/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef MOBILITY_STATE_IMPL_HPP
#define MOBILITY_STATE_IMPL_HPP

#include <tuple>
#include <cstdint>
#include <cuda_runtime.h>

#include "mobility_api.hpp"
#include "tl/expected.hpp"
#include "navigation_mesh/NavigationMesh.h"
namespace aerial::sim::mm {

class mobility_state::impl final {
public:
  impl(const std::vector<float3> &ext_vertices,
       const std::vector<int3> &ext_triangles_outdoor,
       const std::vector<int3> &ext_triangles_indoor);

  [[nodiscard]] inline const std::vector<float3> &get_mesh_vertices() const {
    return vertices;
  }

  [[nodiscard]] inline std::vector<aerial::sim::mm::user> &
  get_mobility_users() {
    return users;
  }

  [[nodiscard]] inline std::vector<aerial::sim::mm::scatterer> &
  get_mobility_scatterers() {
    return scatterers;
  }

  [[nodiscard]] inline config &get_mm_config() { return mm_cfg; }
  inline void set_mm_config(const config &cfg) { mm_cfg = cfg; }
  void set_mobility_data(const std::vector<aerial::sim::mm::user> &ext_user);
  void set_mobility_scatterers(
      const std::vector<aerial::sim::mm::scatterer> &ext_scatterers);
  [[nodiscard]] int32_t
  append_mobility_data(const std::vector<aerial::sim::mm::user> &ext_users);
  [[nodiscard]] int32_t
  generate_ue_mobility(const bounding_area_info *spawn_zone,
                       std::vector<user> &prior_users);

  [[nodiscard]] auto get_nav_mesh_outdoor() const {
    return nav_mesh_outdoor_ptr.get();
  }

  [[nodiscard]] auto get_nav_mesh_indoor() const {
    return nav_mesh_indoor_ptr.get();
  }

private:
  [[nodiscard]] tl::expected<std::vector<user>, std::string>
  generate_users(const config &cfg, std::vector<user> &prior_users,
                 navmesh::NavigationMesh<float, int> &nav_mesh_outdoor,
                 navmesh::NavigationMesh<float, int> &clipped_nav_mesh_outdoor,
                 navmesh::NavigationMesh<float, int> &clipped_nav_mesh_indoor,
                 const uint32_t batch, const uint32_t num_procedural_users);

  aerial::sim::mm::config mm_cfg{};
  std::unique_ptr<navmesh::NavigationMesh<float, int>> nav_mesh_outdoor_ptr;
  std::unique_ptr<navmesh::NavigationMesh<float, int>> nav_mesh_indoor_ptr;
  std::vector<int3> triangles_outdoor{};
  std::vector<int3> triangles_indoor{};
  std::vector<float3> vertices{};
  std::vector<aerial::sim::mm::user> users{};
  std::vector<aerial::sim::mm::scatterer> scatterers{};
};

} // namespace aerial::sim::mm

#endif
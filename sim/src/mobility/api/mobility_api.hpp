/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef MOBILITY_API_HPP
#define MOBILITY_API_HPP

#include <vector>
#include <ostream>
#include <random>
#include <memory>
#include <cstdint>
#include <cuda_runtime.h>
#include "aerial_export.hpp"

namespace aerial::sim::mm {

enum class waypoint_config { none = 0, user_defined = 1 };
enum class mobility_type { outdoor = 0, indoor = 1 };

struct config {
  double duration{};
  double interval{};
  bool slot_symbol_mode{};
  int32_t batches{};
  int32_t slots_per_batch{};
  int32_t samples_per_slot{};
  uint32_t users{};
  float percentage_indoor_users{};
  float2 speed{};
  bool is_seeded{};
  uint32_t seed{};
  double scale{};
  std::string panel_gnb;
  std::string panel_ue;
  float height_ue{};
};

struct bounding_area_info final {
  // the bounding area is defined by the N vertices of
  // a convex N sided polygon (ring).
  std::vector<float3> ring;
  // precomputed bounding box of the ring
  float3 bb_min{};
  float3 bb_max{};
};

struct user_equipment {
  double radiated_power_w{};
  double height{};
  double mech_tilt_degs{};
  uint32_t panel{};
};

struct waypoint_params {
  float speed_mps{};
  float pause_duration_seconds{};
  float azimuth_offset_rad{};
  float arrival_time_seconds{-1};
  float mech_tilt_deg{0.0F};
};

struct sample final {
  float3 point{};
  float3 orientation{};

  float time{};
  float speed_mps{};
  float azimuth_offset_rad{};
  float mech_tilt_deg{0.0F};

  sample() = default;

  explicit sample(const float3 in_point, const float in_time,
                  const float speed_mps, const float azimuth_offset_rad,
                  const float mech_tilt_deg = 0.0F)
      : point(in_point), orientation(float3{0.0F, 0.0F, 0.0F}), time(in_time),
        speed_mps(speed_mps), azimuth_offset_rad(azimuth_offset_rad),
        mech_tilt_deg(mech_tilt_deg) {}

  explicit sample(const float3 in_point, const float3 in_orientation,
                  const float in_time, const float speed,
                  const float azimuth_offset_rad,
                  const float mech_tilt_deg = 0.0F)
      : point(in_point), orientation(in_orientation), time(in_time),
        speed_mps(speed), azimuth_offset_rad(azimuth_offset_rad),
        mech_tilt_deg(mech_tilt_deg) {}

  friend std::ostream &operator<<(std::ostream &os, const sample &s) noexcept;
};

struct waypoint final {
  uint32_t ID{};
  float3 point{};
  float stop_sec{};
  float speed_mps{};
  float azimuth_offset_rad{};
  float arrival_time_seconds{-1};
  float mech_tilt_deg{0.0F};
  [[nodiscard]] bool operator==(const waypoint &wp) const noexcept;
  friend std::ostream &operator<<(std::ostream &os,
                                  const waypoint &wp) noexcept;
};

class scatterer {
public:
  uint32_t sID{};
  std::vector<std::vector<waypoint>> batch_waypoints{}; // [batch, waypoint]
  std::vector<std::vector<sample>> batch_samples{};
  bool is_manual{};
  bool is_3d{};
  bool is_indoor_mobility{};

  ASIM_EXPORT scatterer(const bool is_manual, const bool is_3d,
                        const bool is_indoor_mobility);
  ASIM_EXPORT scatterer(const uint32_t sID, const bool is_manual,
                        const bool is_3d, const bool is_indoor_mobility);

  ASIM_EXPORT [[nodiscard]] std::vector<uint32_t> batch_indices() const;
  ASIM_EXPORT void add_sample(size_t batch, const sample &s);
};

class user {
public:
  uint32_t uID{};
  std::vector<std::vector<waypoint>> batch_waypoints{};    // [batch, waypoint]
  std::vector<std::vector<waypoint>> batch_trajectories{}; // [batch, waypoint]
  std::vector<std::vector<sample>> batch_samples{};        // [batch, sample]
  std::vector<sample> flattened_samples{}; // [samples flattened across batches]
  std::mt19937 generator{};
  bool is_manual{};
  bool is_manual_mobility{};
  bool is_indoor_mobility{};
  bool is_3d{};
  user_equipment params{};

  ASIM_EXPORT user(bool is_m, bool is_mm, bool is_indoor_mobility);
  ASIM_EXPORT user(bool is_m, bool is_mm, bool is_indoor_mobility, bool is_3d);
  ASIM_EXPORT user(const uint32_t ID, const waypoint &wp, std::mt19937 &gen,
                   const bool is_m, const bool is_mm,
                   const bool is_indoor_mobility);

  ASIM_EXPORT [[nodiscard]] std::vector<uint32_t> batch_indices() const;
  ASIM_EXPORT void add_waypoint(size_t batch, const waypoint &wp);
  ASIM_EXPORT void set_indoor_mobility(const bool is_indoor);
  ASIM_EXPORT inline void deploy(const user_equipment &ue_params) {
    params = ue_params;
  };
  ASIM_EXPORT float elapsed(size_t batch);
};

class mobility_state final {
public:
  mobility_state(const std::vector<float3> &ext_vertices,
                 const std::vector<int3> &ext_triangles_outdoor,
                 const std::vector<int3> &ext_triangles_indoor);
  ~mobility_state();

  [[nodiscard]] const std::vector<float3> &get_mesh_vertices() const;
  [[nodiscard]] const std::vector<user> &get_mobility_users() const;
  [[nodiscard]] const std::vector<scatterer> &get_mobility_scatterers() const;
  [[nodiscard]] const config &get_mm_config() const;

  void set_mm_config(const config &cfg);
  void set_mobility_data(const std::vector<user> &ext_users);
  void set_mobility_scatterers(const std::vector<scatterer> &ext_scatterers);

  [[nodiscard]] int32_t deploy_user_equipment(size_t ue_idx,
                                              const user_equipment &equipment);

  [[nodiscard]] int32_t
  add_manual_user(const std::vector<float3> &waypoints, uint32_t ID,
                  waypoint_config wp_cfg,
                  const std::vector<waypoint_params> &wp_params_list,
                  std::vector<user> &prior_users);
  [[nodiscard]] int32_t
  generate_ue_mobility(const bounding_area_info *spawn_zone,
                       std::vector<user> &prior_users);

private:
  class impl;
  std::unique_ptr<impl> impl_;
};

class urban_mobility_utils {
public:
  [[nodiscard]] std::vector<sample>
  sample_waypoint_trajectory(const std::vector<waypoint> &trajectory,
                             const config &cfg);

  [[nodiscard]] std::vector<waypoint>
  truncate_waypoint_trajectory(const std::vector<waypoint> &trajectory,
                               const std::vector<sample> &samples);
};

} // namespace aerial::sim::mm

#endif

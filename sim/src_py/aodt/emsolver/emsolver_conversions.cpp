/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "emsolver_conversions.hpp"
#include "aerial_emsolver_api.h"

namespace {
[[nodiscard]] auto
calculate_antenna_positions(const emsolver::AntennaPanel &panel,
                            float meters_per_unit) {
  std::vector<float3> antenna_positions{};
  std::vector<std::pair<int32_t, int32_t>> antennas_ij{};
  const float scale_loc =
      0.01f / meters_per_unit; // spacing in cm, scale to unit

  const float horz_offset =
      -(panel.num_loc_antenna_horz - 1) / 2.0f * panel.antenna_spacing_horz;
  const float vert_offset =
      -(panel.num_loc_antenna_vert - 1) / 2.0f * panel.antenna_spacing_vert;

  for (int32_t i = 0; i < panel.num_loc_antenna_horz; ++i) {
    const float loc_i = horz_offset + i * panel.antenna_spacing_horz;

    for (int32_t j = 0; j < panel.num_loc_antenna_vert; ++j) {
      const float loc_j = vert_offset + j * panel.antenna_spacing_vert;

      antenna_positions.push_back(
          make_float3(0.0f, loc_i * scale_loc, loc_j * scale_loc));
      antennas_ij.push_back(std::make_pair(i, j));
    }
  }

  return std::make_pair(antenna_positions, antennas_ij);
}

[[nodiscard]] auto apply_rotation(const emsolver::Matrix4x4 &xform,
                                  const float3 &pos) {
  const auto tx = xform.m[0][0] * pos.x + xform.m[0][1] * pos.y +
                  xform.m[0][2] * pos.z + xform.m[0][3];
  const auto ty = xform.m[1][0] * pos.x + xform.m[1][1] * pos.y +
                  xform.m[1][2] * pos.z + xform.m[1][3];
  const auto tz = xform.m[2][0] * pos.x + xform.m[2][1] * pos.y +
                  xform.m[2][2] * pos.z + xform.m[2][3];
  return make_float3(tx, ty, tz);
}

[[nodiscard]] auto build_transform_matrix(const float3 &translation,
                                          float mech_az_rads,
                                          float mech_tilt_rads) {
  const float cos_alpha = std::cos(mech_az_rads);
  const float sin_alpha = std::sin(mech_az_rads);
  const float cos_beta = std::cos(mech_tilt_rads);
  const float sin_beta = std::sin(mech_tilt_rads);

  emsolver::Matrix4x4 xform{.m = {{cos_alpha * cos_beta, -sin_alpha,
                                   cos_alpha * sin_beta, translation.x},
                                  {sin_alpha * cos_beta, cos_alpha,
                                   sin_alpha * sin_beta, translation.y},
                                  {-sin_beta, 0.0f, cos_beta, translation.z},
                                  {0.0f, 0.0f, 0.0f, 1.0f}}};

  return xform;
}

} // anonymous namespace

namespace asim {
std::tuple<emsolver::RXInfo, int32_t>
build_ue_info(int32_t user_id, const float3 &point, const float3 &orientation,
              float user_height_m, float user_mech_tilt_deg,
              float radiated_power_w, const emsolver::AntennaPanel &rx_panel,
              int32_t rx_panel_id, float meters_per_unit,
              const float3 &velocity_3d) {

  auto total_antennas =
      rx_panel.num_loc_antenna_horz * rx_panel.num_loc_antenna_vert;
  if (rx_panel.dual_polarized) {
    total_antennas *= 2;
  }
  const auto max_ue_ants = 64;
  if (total_antennas > max_ue_ants) { // exceeds max antennas
    return std::make_tuple(emsolver::RXInfo{}, -1);
  }

  const auto translation =
      make_float3(point.x, point.y, point.z + user_height_m / meters_per_unit);

  float mech_el_rads{};
  float mech_az_rads{};
  if (orientation.z > 1.0f - 1e-5f) {
    mech_el_rads = M_PI / 2.0f;
    mech_az_rads = 0.0f;
  } else if (orientation.z < -1.0f + 1e-5f) {
    mech_el_rads = -M_PI / 2.0f;
    mech_az_rads = 0.0f;
  } else {
    mech_el_rads = M_PI / 2.0f - std::acos(orientation.z);
    mech_az_rads = std::atan2(orientation.y, orientation.x);
  }

  const float mech_tilt_rads =
      -mech_el_rads + M_PI / 180.0f * user_mech_tilt_deg;

  const auto xform =
      build_transform_matrix(translation, mech_az_rads, mech_tilt_rads);

  emsolver::RXInfo rx_info{};
  rx_info.rx_center = translation;
  rx_info.Trx = xform;
  rx_info.rx_ID = user_id;
  rx_info.radiated_power = radiated_power_w;
  rx_info.panel_id.push_back(rx_panel_id);
  rx_info.antenna_names = rx_panel.antenna_names;
  rx_info.antenna_pattern_indices = rx_panel.antenna_pattern_indices;
  rx_info.num_loc_antenna_horz = rx_panel.num_loc_antenna_horz;
  rx_info.num_loc_antenna_vert = rx_panel.num_loc_antenna_vert;

  auto [antenna_positions, antennas_ij] =
      calculate_antenna_positions(rx_panel, meters_per_unit);

  std::vector<float3> transformed_antennas{};
  transformed_antennas.reserve(antenna_positions.size());

  for (const auto &pos : antenna_positions) {
    transformed_antennas.push_back(apply_rotation(xform, pos));
  }

  rx_info.antenna_rotation_angles.push_back(make_float3(
      rx_panel.antenna_roll_angle_first_polz, mech_tilt_rads, mech_az_rads));

  rx_info.dual_polarized_antenna = rx_panel.dual_polarized;
  if (rx_panel.dual_polarized) {
    rx_info.antenna_rotation_angles.push_back(make_float3(
        rx_panel.antenna_roll_angle_second_polz, mech_tilt_rads, mech_az_rads));
  }

  rx_info.loc_antenna = transformed_antennas;
  rx_info.ij_antenna = antennas_ij;

  rx_info.velocity_3d = velocity_3d;

  return std::make_tuple(rx_info, 0);
}

[[nodiscard]] auto
build_transform_matrix_from_trans_and_rots(const float3 &translation,
                                           const float3 &rotations) {
  // convert to radians
  const float rx = rotations.x * M_PI / 180.0f;
  const float ry = rotations.y * M_PI / 180.0f;
  const float rz = rotations.z * M_PI / 180.0f;

  const float cx = std::cos(rx);
  const float sx = std::sin(rx);
  const float cy = std::cos(ry);
  const float sy = std::sin(ry);
  const float cz = std::cos(rz);
  const float sz = std::sin(rz);

  // rotation matrix R = Rz * Ry * Rx
  const float r00 = cy * cz;
  const float r01 = cz * sx * sy - cx * sz;
  const float r02 = cx * cz * sy + sx * sz;

  const float r10 = cy * sz;
  const float r11 = cx * cz + sx * sy * sz;
  const float r12 = cx * sy * sz - cz * sx;

  const float r20 = -sy;
  const float r21 = cy * sx;
  const float r22 = cx * cy;

  // fill row-major transform matrix
  emsolver::Matrix4x4 xform{.m = {{r00, r01, r02, translation.x},
                                  {r10, r11, r12, translation.y},
                                  {r20, r21, r22, translation.z},
                                  {0.0f, 0.0f, 0.0f, 1.0f}}};
  return xform;
}

std::tuple<emsolver::ScattererInfo, int32_t>
build_scatterer_info(int32_t scatterer_id, const float3 &point,
                     const float3 &rotations, const float3 &velocity_3d) {

  emsolver::ScattererInfo scatterer_info{};
  scatterer_info.id = scatterer_id;
  scatterer_info.type = emsolver::SCATTERER_TYPE::Vehicle;
  scatterer_info.mesh_ind = 0; // only support one vehicle mesh for now

  scatterer_info.transform =
      build_transform_matrix_from_trans_and_rots(point, rotations);

  scatterer_info.velocity_3d = velocity_3d;

  return std::make_tuple(scatterer_info, 0);
}
} // namespace asim
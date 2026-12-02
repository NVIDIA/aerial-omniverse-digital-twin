/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>
#include <array>
#include <iostream>
#include <sstream>
#include <string>
#include <complex>
#include <cuda_runtime.h>

const float M_PI_F = static_cast<float>(M_PI);
const int SPEED_OF_LIGHT = 299792458;

namespace aerialsim {
#define ASIM_STRINGIFY(s) #s

#define LOG_AND_GOTO_CLEANUP_IF_FALSE(condition)                               \
  do {                                                                         \
    if (!(condition)) {                                                        \
      LOG(ERROR) << "Assertion '" ASIM_STRINGIFY(condition) "' failed.";       \
      goto cleanup;                                                            \
    }                                                                          \
  } while (false)

#define LOG_AND_GOTO_CLEANUP_IF_STATEMENT_THROWS(statement)                    \
  try {                                                                        \
    statement;                                                                 \
  } catch (const AerialSimException &e) {                                      \
    LOG(ERROR) << "Statement '" ASIM_STRINGIFY(                                \
                      statement) "' threw exception '"                         \
               << e.what() << "'";                                             \
    ret = -1;                                                                  \
    goto cleanup;                                                              \
  }

#define LOG_AND_GOTO_CLEANUP_IF_NONZERO_RETURN(statement)                      \
  do {                                                                         \
    ret = statement;                                                           \
    if (ret != 0) {                                                            \
      LOG(ERROR) << "Statement '" ASIM_STRINGIFY(statement) "' returned "      \
                 << ret;                                                       \
      goto cleanup;                                                            \
    }                                                                          \
  } while (false)

#define ASIM_CUDA_CHECK(A)                                                     \
  do {                                                                         \
    cudaError_t err = A;                                                       \
    if (err != cudaSuccess) {                                                  \
      throw std::runtime_error(cudaGetErrorString(err));                       \
    }                                                                          \
  } while (false)

#define CUDA_CHECK_NOEXCEPT(A)                                                 \
  do {                                                                         \
    cudaError_t err = A;                                                       \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA_CHECK_ERROR!: %s\n", cudaGetErrorString(err));     \
    }                                                                          \
  } while (false)
} // namespace aerialsim
struct db_info {
  std::string scene_url{};
  std::string scene_timestamp{};
  std::string db_author{};
  std::string db_notes{};
  std::string db_timestamp{};
  std::string db_schemas_version{};
  std::string db_content{};
  std::string du_asset_path{};
  std::string ru_asset_path{};
  std::string ue_asset_path{};
  std::string vehicle_asset_path{};
  std::string material_asset_path{};
  std::vector<std::string> vegetation_asset_path{};
  std::string vegetation_material_asset_path{};
  std::vector<std::string> opt_in_tables{};
  std::vector<std::pair<std::string, std::string>> opt_in_tables_options{};
};

struct time_info {
  uint32_t time{};
  uint32_t batch{};
  uint32_t slot{};
  uint32_t symbol{};
};

struct scenario {
  std::string default_ue_panel{};
  std::string default_ru_panel{};
  int32_t num_emitted_rays_in_thousands{};
  int32_t num_scene_interactions_per_ray{};
  float rx_sphere_radius_m{};
  int32_t diffuse_type{};
  uint32_t max_paths_per_ru_ue_pair{};
  int32_t ray_sparsity{};
  int32_t num_batches{};
  int32_t slots_per_batch{};
  int32_t symbols_per_slot{};
  float duration{};
  float interval{};
  bool enable_wideband_cfrs{};
  uint32_t num_ues{};
  float percentage_indoor_ues{};
  float ue_height{};
  float ue_min_speed{};
  float ue_max_speed{};
  bool is_seeded{};
  uint32_t seed{};
};

struct world {
  std::string prim_path{};
  std::string material{};
  bool is_rf_active{};
  bool is_rf_diffuse{};
  bool is_rf_diffraction{};
  bool is_rf_transmission{};
};

struct material {
  std::string label{};
  double itu_r_p2040_a{};
  double itu_r_p2040_b{};
  double itu_r_p2040_c{};
  double itu_r_p2040_d{};
  double scattering_xpd{};
  double rms_roughness{};
  double scattering_coeff{};
  int32_t exponent_alpha_r{};
  int32_t exponent_alpha_i{};
  double lambda_r{};
  double thickness_m{};
};

struct du_info {
  int id{};
  float subcarrier_spacing{}; // in Hz
  int fft_size{};
  int num_antennas{};
  float reference_freq{};        // in MHz
  float max_channel_bandwidth{}; // in MHz
  float3 center{};
  std::vector<uint16_t>
      tx_info_idx; // vector of indices in tx_info which are assigned to this DU
};

// DU-related information on an RU.
struct ru_du_info {
  int du_id{};
  bool du_manual_assign{};
};

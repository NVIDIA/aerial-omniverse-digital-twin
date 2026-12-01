/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <numeric>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "aerial_emsolver_api.h"
#include "clickhouse.hpp"
#include "logger.hpp"
#include "shared_types.hpp"

using namespace emsolver;
using Catch::Approx;

namespace {
void setup_default_log_settings() {
  const asim::log_settings settings{.show_func_line = true,
                                    .log_to_stdout = true,
                                    .min_log_level = DEBUG,
                                    .min_callback_level = WARNING,
                                    .callback_func = nullptr};
  asim::register_log_settings(settings);
}

[[nodiscard]] auto default_rt_config() {
  emsolver::RTConfig rt_cfg{};
  rt_cfg.num_rays_in_thousands = 100;
  rt_cfg.max_num_bounces = 3;
  rt_cfg.use_only_first_antenna_pair = false;
  rt_cfg.write_tau_mins = false;
  // Deprecated ABI member: retained EM product constructors always leave it
  // false.
  rt_cfg.simulate_ran = false;
  rt_cfg.em_diffuse_type = emsolver::EM_DIFFUSE_TYPE::Lambertian;
  rt_cfg.rx_sphere_radius_cm = 200.0; // cm
  rt_cfg.max_num_paths_per_ant_pair = 500;

  return rt_cfg;
}
} // namespace

Matrix4x4 getXform(const float mech_azimuth_rads, const float mech_tilt_rads,
                   const float3 translation) {
  const float cos_alpha = std::cos(mech_azimuth_rads);
  const float sin_alpha = std::sin(mech_azimuth_rads);
  const float cos_beta = std::cos(mech_tilt_rads);
  const float sin_beta = std::sin(mech_tilt_rads);

  Matrix4x4 xform = {cos_alpha * cos_beta,
                     -sin_alpha,
                     cos_alpha * sin_beta,
                     translation.x,
                     sin_alpha * cos_beta,
                     cos_alpha,
                     sin_alpha * sin_beta,
                     translation.y,
                     -sin_beta,
                     0.0,
                     cos_beta,
                     translation.z,
                     0.0,
                     0.0,
                     0.0,
                     1.0};
  return xform;
}

TEST_CASE("Test EMSolver Free-space", "[emsolver]") {

  setup_default_log_settings();

  auto rt_cfg = default_rt_config();
  rt_cfg.copy_ray_paths_to_host = true;

  const auto samples_per_slot = 1;

  // deployment parameters
  const float link_distance_cm = 1e3 * 100.0;
  const float freq = 1.0 * 1e9;
  const float height_cm = 500.0;

  const float antenna_roll_angle_first_polz = 0.0;
  const float antenna_roll_angle_second_polz = static_cast<float>(M_PI_2);
  const float mech_azimuth_rads = 0.0;
  const float mech_tilt_rads = 0.0;

  // create rx_info
  const int num_rxs = 1;
  std::vector<RXInfo> rx_info(num_rxs);
  auto &rx0 = rx_info[0];
  rx0.rx_ID = 1;
  rx0.rx_center = make_float3(link_distance_cm, 0.0, height_cm);
  rx0.Trx = getXform(mech_azimuth_rads, mech_tilt_rads, rx0.rx_center);

  rx0.panel_id = {0};
  rx0.radiated_power = 1;
  rx0.antenna_names = {"infinitesimal_dipole", "infinitesimal_dipole"};
  rx0.antenna_pattern_indices = {0, 0};
  rx0.dual_polarized_antenna = true;
  rx0.antenna_rotation_angles = {make_float3(antenna_roll_angle_first_polz,
                                             mech_tilt_rads, mech_azimuth_rads),
                                 make_float3(antenna_roll_angle_second_polz,
                                             mech_tilt_rads,
                                             mech_azimuth_rads)};
  rx0.num_loc_antenna_horz = 1;
  rx0.num_loc_antenna_vert = 1;
  rx0.loc_antenna = {rx0.rx_center};
  rx0.ij_antenna = {std::make_pair(0, 0)};

  // create tx_info
  const int num_txs = 1;
  std::vector<TXInfo> tx_info(num_txs);
  auto &tx0 = tx_info[0];
  tx0.tx_ID = 1;
  tx0.tx_center = make_float3(0.0, 0.0, height_cm);
  tx0.Ttx = getXform(mech_azimuth_rads, mech_tilt_rads, tx0.tx_center);

  tx0.panel_id = {1};
  tx0.height = 0.0;
  tx0.mech_azimuth_deg = 0.0;
  tx0.mech_tilt_deg = 0.0;

  tx0.carrier_freq = freq;
  tx0.carrier_bandwidth = 100 * 1e6;
  tx0.subcarrier_spacing = 30 * 1e3;
  tx0.fft_size = 4096;
  tx0.radiated_power =
      1; // total radiated power across all antennas acorss all polarizations
  tx0.antenna_names = {"infinitesimal_dipole", "infinitesimal_dipole"};
  tx0.antenna_pattern_indices = {0, 0};
  tx0.dual_polarized_antenna = true;
  tx0.antenna_rotation_angles = {make_float3(antenna_roll_angle_first_polz,
                                             mech_tilt_rads, mech_azimuth_rads),
                                 make_float3(antenna_roll_angle_second_polz,
                                             mech_tilt_rads,
                                             mech_azimuth_rads)};

  tx0.num_loc_antenna_horz = 1;
  tx0.num_loc_antenna_vert = 1;
  tx0.loc_antenna = {tx0.tx_center};
  tx0.ij_antenna = {std::make_pair(0, 0)};

  // create antenna info
  AntennaInfo antenna_info;

  AntennaPanel rx_panel{
      .panel_name = "panel_01",
      .antenna_names = {"infinitesimal_dipole", "infinitesimal_dipole"},
      .antenna_pattern_indices = {0, 0},
      .frequencies = {freq},
      .thetas = {},
      .phis = {},
      .reference_freq = freq,
      .dual_polarized = true,
      .num_loc_antenna_horz = 1,
      .num_loc_antenna_vert = 1,
      .antenna_spacing_horz = 0.0,
      .antenna_spacing_vert = 0.0,
      .antenna_roll_angle_first_polz = antenna_roll_angle_first_polz,
      .antenna_roll_angle_second_polz = antenna_roll_angle_second_polz};

  AntennaPanel tx_panel{
      .panel_name = "panel_02",
      .antenna_names = {"infinitesimal_dipole", "infinitesimal_dipole"},
      .antenna_pattern_indices = {0, 0},
      .frequencies = {freq},
      .thetas = {},
      .phis = {},
      .reference_freq = freq,
      .dual_polarized = true,
      .num_loc_antenna_horz = 1,
      .num_loc_antenna_vert = 1,
      .antenna_spacing_horz = 0.0,
      .antenna_spacing_vert = 0.0,
      .antenna_roll_angle_first_polz = antenna_roll_angle_first_polz,
      .antenna_roll_angle_second_polz = antenna_roll_angle_second_polz};
  antenna_info.panels = {rx_panel, tx_panel};

  antenna_info.patterns = {{.pattern_type = ANTENNA_TYPE::Infinitesimal_dipole,
                            .ampls_theta = {},
                            .ampls_phi = {}}};

  // create geometry info: empty for this free-space test
  GeometryInfo geometry_info;

  // create cuda stream
  cudaStream_t stream;
  ASIM_CUDA_CHECK(cudaStreamCreate(&stream));

  // create aerial_emsolver object
  auto aerial_emsolver = std::make_unique<AerialEMSolver>(
      tx_info, rx_info, antenna_info, geometry_info, rt_cfg, stream);

  // create selected tx_indices and rx_indices for which we want to run the
  // EMSolver
  std::vector<uint32_t> tx_indices = {0};
  std::vector<std::vector<uint32_t>> rx_indices = {{0}};

  // EMSolver results
  std::vector<RayPath> all_ray_path_results;
  std::vector<d_complex *> d_all_cfr_results(tx_indices.size(), nullptr);
  std::vector<float *> d_all_tau_mins(tx_indices.size(), nullptr);
  std::vector<emsolver::CIRResult> empty_cir_results;
  REQUIRE(aerial_emsolver->runEMSolver(
              0, tx_info, rx_info, antenna_info, geometry_info, tx_indices,
              rx_indices, rt_cfg, 0, samples_per_slot, all_ray_path_results,
              d_all_cfr_results, d_all_tau_mins, empty_cir_results) == 0);

  // check FS path loss. The solver returns a unit-power channel (1 W per
  // element and polarization): the taps carry the antenna gains only, the
  // transmit power is the caller's step (emsolver::applyTxPower).
  const float tx_power_and_ant_gain_dBW = 10 * log10(1.5) * 2;
  REQUIRE(-10 * log10(cuda::std::norm(all_ray_path_results[0].cir_ampl[0])) +
              tx_power_and_ant_gain_dBW ==
          Approx(92.448));
  REQUIRE(-10 * log10(cuda::std::norm(all_ray_path_results[0].cir_ampl[3])) +
              tx_power_and_ant_gain_dBW ==
          Approx(92.448));
  REQUIRE(cuda::std::norm(all_ray_path_results[0].cir_ampl[0]) ==
          Approx(cuda::std::norm(all_ray_path_results[0].cir_ampl[3])));

  constexpr float eps = 1.e-20;
  REQUIRE_THAT(0,
               Catch::Matchers::WithinAbs(
                   cuda::std::norm(all_ray_path_results[0].cir_ampl[1]), eps));
  REQUIRE_THAT(0,
               Catch::Matchers::WithinAbs(
                   cuda::std::norm(all_ray_path_results[0].cir_ampl[2]), eps));

  // check delay
  REQUIRE(all_ray_path_results[0].cir_delay * SPEED_OF_LIGHT ==
          Approx(link_distance_cm * 1e-2f));
}

TEST_CASE("Test EMSolver Antenna Rotations", "[emsolver]") {

  setup_default_log_settings();

  auto rt_cfg = default_rt_config();
  rt_cfg.copy_ray_paths_to_host = true;

  const auto samples_per_slot = 1;

  // deployment parameters
  const float link_distance_cm = 1e3 * 100.0;
  const float freq = 1.0 * 1e9;
  const float height_cm = 500.0;

  // create rx_info
  const float mech_azimuth_rx = M_PI_F;
  const float mech_tilt_rx = 0.0;
  const float antenna_roll_angle_first_polz_rx = 0.0;
  const float antenna_roll_angle_second_polz_rx = M_PI_F / 2;

  const int num_rxs = 1;
  std::vector<RXInfo> rx_info(num_rxs);
  auto &rx0 = rx_info[0];
  rx0.rx_ID = 1;
  rx0.rx_center = make_float3(link_distance_cm, 0.0, height_cm);
  rx0.Trx = getXform(mech_azimuth_rx, mech_tilt_rx, rx0.rx_center);

  rx0.panel_id = {0};
  rx0.radiated_power = 1;
  rx0.antenna_names = {"infinitesimal_dipole", "infinitesimal_dipole"};
  rx0.antenna_pattern_indices = {0, 0};
  rx0.dual_polarized_antenna = true;
  rx0.antenna_rotation_angles = {make_float3(antenna_roll_angle_first_polz_rx,
                                             mech_tilt_rx, mech_azimuth_rx),
                                 make_float3(antenna_roll_angle_second_polz_rx,
                                             mech_tilt_rx, mech_azimuth_rx)};
  rx0.num_loc_antenna_horz = 1;
  rx0.num_loc_antenna_vert = 1;
  rx0.loc_antenna = {rx0.rx_center};
  rx0.ij_antenna = {std::make_pair(0, 0)};

  // create tx_info
  const float mech_azimuth_tx = 0.0;
  const float mech_tilt_tx = 0.0;
  const float antenna_roll_angle_first_polz_tx = 0.0;
  const float antenna_roll_angle_second_polz_tx = M_PI_F / 2.0;

  const int num_txs = 1;
  std::vector<TXInfo> tx_info(num_txs);
  auto &tx0 = tx_info[0];
  tx0.tx_ID = 1;
  tx0.tx_center = make_float3(0.0, 0.0, height_cm);
  tx0.Ttx = getXform(mech_azimuth_tx, mech_tilt_tx, tx0.tx_center);

  tx0.panel_id = {1};
  tx0.height = 0.0;
  tx0.mech_azimuth_deg = 0.0;
  tx0.mech_tilt_deg = 0.0;

  tx0.carrier_freq = freq;
  tx0.carrier_bandwidth = 100 * 1e6;
  tx0.subcarrier_spacing = 30 * 1e3;
  tx0.fft_size = 1;
  tx0.radiated_power =
      1; // total radiated power across all antennas acorss all polarizations
  tx0.antenna_names = {"infinitesimal_dipole"};
  tx0.antenna_pattern_indices = {0};
  tx0.dual_polarized_antenna = false;
  tx0.antenna_rotation_angles = {make_float3(antenna_roll_angle_first_polz_tx,
                                             mech_tilt_tx, mech_azimuth_tx)};

  tx0.num_loc_antenna_horz = 1;
  tx0.num_loc_antenna_vert = 1;
  tx0.loc_antenna = {tx0.tx_center};
  tx0.ij_antenna = {std::make_pair(0, 0)};

  // create antenna info
  AntennaInfo antenna_info;

  AntennaPanel rx_panel{
      .panel_name = "panel_01",
      .antenna_names = {"infinitesimal_dipole", "infinitesimal_dipole"},
      .antenna_pattern_indices = {0, 0},
      .frequencies = {freq},
      .thetas = {},
      .phis = {},
      .reference_freq = freq,
      .dual_polarized = true,
      .num_loc_antenna_horz = 1,
      .num_loc_antenna_vert = 1,
      .antenna_spacing_horz = 0.0,
      .antenna_spacing_vert = 0.0,
      .antenna_roll_angle_first_polz = antenna_roll_angle_first_polz_rx,
      .antenna_roll_angle_second_polz = antenna_roll_angle_first_polz_rx};

  AntennaPanel tx_panel{
      .panel_name = "panel_02",
      .antenna_names = {"infinitesimal_dipole"},
      .antenna_pattern_indices = {0},
      .frequencies = {freq},
      .thetas = {},
      .phis = {},
      .reference_freq = freq,
      .dual_polarized = false,
      .num_loc_antenna_horz = 1,
      .num_loc_antenna_vert = 1,
      .antenna_spacing_horz = 0.0,
      .antenna_spacing_vert = 0.0,
      .antenna_roll_angle_first_polz = antenna_roll_angle_first_polz_tx,
      .antenna_roll_angle_second_polz = antenna_roll_angle_second_polz_tx};
  antenna_info.panels = {rx_panel, tx_panel};

  antenna_info.patterns = {
      {.pattern_type = ANTENNA_TYPE::Infinitesimal_dipole,
       .ampls_theta = {},
       .ampls_phi = {}},
  };

  // create geometry info: empty for this free-space test
  GeometryInfo geometry_info;

  // create cuda stream
  cudaStream_t stream;
  ASIM_CUDA_CHECK(cudaStreamCreate(&stream));

  // create aerial_emsolver object
  auto aerial_emsolver = std::make_unique<AerialEMSolver>(
      tx_info, rx_info, antenna_info, geometry_info, rt_cfg, stream);

  const int num_samples = 8;
  std::vector<float4> rx_pow(num_samples);
  std::vector<float4> rx_arg(num_samples);

  for (int time_idx = 0; time_idx < num_samples; time_idx++) {
    // rotate the roll angle of tx antenna (first polarization)
    tx_info[0].antenna_rotation_angles[0].x = time_idx * M_PI_F / 4;

    // create selected tx_indices and rx_indices for which we want to run the
    // EMSolver in each time slot
    std::vector<uint32_t> tx_indices = {0};
    std::vector<std::vector<uint32_t>> rx_indices = {{0}};

    // EMSolver results
    std::vector<RayPath> all_ray_path_results;
    std::vector<d_complex *> d_all_cfr_results(tx_indices.size(), nullptr);
    std::vector<float *> d_all_tau_mins(tx_indices.size(), nullptr);
    std::vector<emsolver::CIRResult> empty_cir_results;
    REQUIRE(aerial_emsolver->runEMSolver(
                time_idx, tx_info, rx_info, antenna_info, geometry_info,
                tx_indices, rx_indices, rt_cfg, 0, samples_per_slot,
                all_ray_path_results, d_all_cfr_results, d_all_tau_mins,
                empty_cir_results) == 0);

    rx_pow[time_idx] =
        make_float4(cuda::std::norm(all_ray_path_results[0].cir_ampl[0]),
                    cuda::std::norm(all_ray_path_results[0].cir_ampl[1]),
                    cuda::std::norm(all_ray_path_results[0].cir_ampl[2]),
                    cuda::std::norm(all_ray_path_results[0].cir_ampl[3]));
    rx_arg[time_idx] =
        make_float4(cuda::std::arg(all_ray_path_results[0].cir_ampl[0]),
                    cuda::std::arg(all_ray_path_results[0].cir_ampl[1]),
                    cuda::std::arg(all_ray_path_results[0].cir_ampl[2]),
                    cuda::std::arg(all_ray_path_results[0].cir_ampl[3]));
  }

  // check polarization loss factor
  const float eps = std::numeric_limits<float>::epsilon();

  const float rx_pow_copol = rx_pow[0].x;
  REQUIRE(rx_pow[0].z / rx_pow_copol == Approx(0).margin(eps));

  REQUIRE(rx_pow[1].x / rx_pow_copol == Approx(0.5));
  REQUIRE(rx_pow[1].z / rx_pow_copol == Approx(0.5));

  REQUIRE(rx_pow[2].x / rx_pow_copol == Approx(0).margin(eps));
  REQUIRE(rx_pow[2].z / rx_pow_copol == Approx(1.0));

  REQUIRE(rx_pow[3].x / rx_pow_copol == Approx(0.5));
  REQUIRE(rx_pow[3].z / rx_pow_copol == Approx(0.5));

  REQUIRE(rx_pow[4].x / rx_pow_copol == Approx(1.0));
  REQUIRE(rx_pow[4].z / rx_pow_copol == Approx(0).margin(eps));

  REQUIRE(rx_pow[5].x / rx_pow_copol == Approx(0.5));
  REQUIRE(rx_pow[5].z / rx_pow_copol == Approx(0.5));

  REQUIRE(rx_pow[6].x / rx_pow_copol == Approx(0).margin(eps));
  REQUIRE(rx_pow[6].z / rx_pow_copol == Approx(1.0));

  REQUIRE(rx_pow[7].x / rx_pow_copol == Approx(0.5));
  REQUIRE(rx_pow[7].z / rx_pow_copol == Approx(0.5));
}

TEST_CASE("Test write_cfr_results", "[emsolver]") {

  setup_default_log_settings();

  auto rt_cfg = default_rt_config();
  rt_cfg.write_cfr_results = true;

  const auto samples_per_slot = 1;
  const int num_time_steps = 1;
  const float freq = 1.0 * 1e9;
  const float height_cm = 500.0;
  const float link_distance_cm = 1e3 * 100.0;

  std::vector<RXInfo> rx_info(1);
  auto &rx0 = rx_info[0];
  rx0.rx_center = make_float3(link_distance_cm, 0.0, height_cm);
  rx0.Trx = getXform(0.0, 0.0, rx0.rx_center);
  rx0.panel_id = {0};
  rx0.antenna_names = {"infinitesimal_dipole"};
  rx0.antenna_pattern_indices = {0};
  rx0.antenna_rotation_angles = {make_float3(0.0, 0.0, 0.0)};
  rx0.num_loc_antenna_horz = 1;
  rx0.num_loc_antenna_vert = 1;
  rx0.loc_antenna = {rx0.rx_center};
  rx0.ij_antenna = {std::make_pair(0, 0)};

  std::vector<TXInfo> tx_info(1);
  auto &tx0 = tx_info[0];
  tx0.tx_center = make_float3(0.0, 0.0, height_cm);
  tx0.Ttx = getXform(0.0, 0.0, tx0.tx_center);
  tx0.panel_id = {1};
  tx0.carrier_freq = freq;
  tx0.subcarrier_spacing = 30 * 1e3;
  tx0.fft_size = 1;
  tx0.antenna_names = {"infinitesimal_dipole"};
  tx0.antenna_pattern_indices = {0};
  tx0.antenna_rotation_angles = {make_float3(0.0, 0.0, 0.0)};
  tx0.num_loc_antenna_horz = 1;
  tx0.num_loc_antenna_vert = 1;
  tx0.loc_antenna = {tx0.tx_center};
  tx0.ij_antenna = {std::make_pair(0, 0)};

  AntennaInfo antenna_info;
  AntennaPanel rx_panel{.panel_name = "panel_01",
                        .antenna_names = {"infinitesimal_dipole"},
                        .antenna_pattern_indices = {0},
                        .frequencies = {freq},
                        .thetas = {},
                        .phis = {},
                        .reference_freq = freq,
                        .dual_polarized = false,
                        .num_loc_antenna_horz = 1,
                        .num_loc_antenna_vert = 1,
                        .antenna_spacing_horz = 0.0,
                        .antenna_spacing_vert = 0.0,
                        .antenna_roll_angle_first_polz = 0.0,
                        .antenna_roll_angle_second_polz = 0.0};
  AntennaPanel tx_panel = rx_panel;
  tx_panel.panel_name = "panel_02";
  antenna_info.panels = {rx_panel, tx_panel};
  antenna_info.patterns = {{.pattern_type = ANTENNA_TYPE::Infinitesimal_dipole,
                            .ampls_theta = {},
                            .ampls_phi = {}}};
  GeometryInfo geometry_info;
  cudaStream_t stream;
  ASIM_CUDA_CHECK(cudaStreamCreate(&stream));
  auto aerial_emsolver = std::make_unique<AerialEMSolver>(
      tx_info, rx_info, antenna_info, geometry_info, rt_cfg, stream);

  std::vector<uint32_t> tx_indices = {0};
  std::vector<std::vector<uint32_t>> rx_indices = {{0}};
  std::vector<d_complex *> d_all_cfr_results(tx_indices.size(), nullptr);
  std::vector<float *> d_all_tau_mins(tx_indices.size(), nullptr);
  MultiTimeStepCIRResult d_all_cir_results;

  REQUIRE(aerial_emsolver->allocateDeviceMemForResults(
              tx_info, rx_info, tx_indices, rx_indices, rt_cfg,
              samples_per_slot, num_time_steps, d_all_cfr_results,
              d_all_tau_mins, d_all_cir_results) == 0);
  REQUIRE(d_all_cfr_results[0] != nullptr);

  std::vector<RayPath> all_ray_path_results;
  std::vector<emsolver::CIRResult> empty_cir_results;
  REQUIRE(aerial_emsolver->runEMSolver(
              0, tx_info, rx_info, antenna_info, geometry_info, tx_indices,
              rx_indices, rt_cfg, 0, samples_per_slot, all_ray_path_results,
              d_all_cfr_results, d_all_tau_mins, empty_cir_results) == 0);

  REQUIRE(aerial_emsolver->deAllocateDeviceMemForResults(
              rt_cfg, d_all_cfr_results, d_all_tau_mins, d_all_cir_results) ==
          0);
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "aerial_emsolver_api.h"

namespace asim {
/**
 * @brief Build User Equipment (UE) information object by combining user and
 * panel configuration.
 *
 * Creates an RXInfo object containing a complete UE configuration including the
 * transformed antenna positions, rotation angles, and panel parameters.
 *
 * @param user_id Unique identifier for the user
 * @param point Position of the UE in 3D space (x,y,z)
 * @param orientation Normalized direction vector the UE is facing (x,y,z)
 * @param user_height_m Height of the UE above ground in meters
 * @param user_mech_tilt_deg Additional mechanical tilt angle in degrees
 * @param radiated_power_w Transmission power in W
 * @param rx_panel Antenna panel configuration containing array geometry and
 * properties
 * @param rx_panel_id Unique identifier for the antenna panel
 * @param meters_per_unit Conversion between stage units and meters
 *
 * @return A tuple containing:
 *   - RXInfo: Complete UE configuration including transformed antenna positions
 *     and rotation angles
 *   - int32_t: Error code (0 for success, -1 if the number of antennas exceeds
 * the maximum allowed)
 */
[[nodiscard]] std::tuple<emsolver::RXInfo, int32_t>
build_ue_info(int32_t user_id, const float3 &point, const float3 &orientation,
              float user_height_m, float user_mech_tilt_deg,
              float radiated_power_w, const emsolver::AntennaPanel &rx_panel,
              int32_t rx_panel_id, float meters_per_unit,
              const float3 &velocity_3d);

[[nodiscard]] std::tuple<emsolver::ScattererInfo, int32_t>
build_scatterer_info(int32_t scatterer_id, const float3 &point,
                     const float3 &rotations, const float3 &velocity_3d);

} // namespace asim
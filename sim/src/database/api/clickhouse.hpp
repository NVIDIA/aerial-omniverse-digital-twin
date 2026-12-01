/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <vector>

#include "mobility_api.hpp"
#include "aerial_emsolver_api.h"
#include "shared_types.hpp"
#include "database.hpp"

ASIM_EXPORT [[nodiscard]] int32_t
createDatabaseAndTables(const aerial::sim::db_settings &settings);
ASIM_EXPORT [[nodiscard]] int32_t
clearTable(const aerial::sim::db_settings &settings, const std::string &suffix);
ASIM_EXPORT [[nodiscard]] int32_t
clear_raytracing_results(const aerial::sim::db_settings &settings);
ASIM_EXPORT [[nodiscard]] int32_t
clear_sim_results_from_db(const aerial::sim::db_settings &settings,
                          const std::vector<std::string> &tables_to_exclude =
                              std::vector<std::string>{});

ASIM_EXPORT [[nodiscard]] int32_t
insert_db_info(const aerial::sim::db_settings &settings,
               const std::vector<db_info> &di);
ASIM_EXPORT [[nodiscard]] std::vector<db_info>
read_db_info(const aerial::sim::db_settings &settings);

ASIM_EXPORT [[nodiscard]] int32_t
insert_time_info(const aerial::sim::db_settings &settings,
                 const std::vector<time_info> &ti);
ASIM_EXPORT [[nodiscard]] std::vector<time_info>
read_time_info(const aerial::sim::db_settings &settings);

ASIM_EXPORT [[nodiscard]] int32_t
insert_scenario(const aerial::sim::db_settings &settings,
                const std::vector<scenario> &scenario);
ASIM_EXPORT [[nodiscard]] std::vector<scenario>
read_scenario(const aerial::sim::db_settings &settings);

ASIM_EXPORT [[nodiscard]] int32_t
insert_world(const aerial::sim::db_settings &settings,
             const std::vector<world> &world);
ASIM_EXPORT [[nodiscard]] std::vector<world>
read_world(const aerial::sim::db_settings &settings);

ASIM_EXPORT [[nodiscard]] int32_t
insert_materials(const aerial::sim::db_settings &settings,
                 const std::vector<material> &materials);
ASIM_EXPORT [[nodiscard]] std::vector<material>
read_materials(const aerial::sim::db_settings &settings);

// Rows of the raypaths table.  The solver's fast mode exports, after the
// per-antenna-pair records of each RU, one centre record per traced path
// (every element id -1); with insert_only_centre_records those rows alone are
// written, one per path per RU-UE pair, and the pair option is not consulted.
// Otherwise the per-pair records are written (element pair (0, 0) only when
// insert_only_first_antenna_pair) and centre records are never written. An
// export without any centre record (a solver without the centre export) makes
// the centre selection fall back to element pair (0, 0) of every path, with a
// warning in the log.
ASIM_EXPORT [[nodiscard]] int32_t
insertRaypaths(const aerial::sim::db_settings &settings,
               const std::vector<emsolver::RayPath> &rays, const int time_idx,
               const bool insert_only_first_antenna_pair,
               const bool insert_only_centre_records = false);
ASIM_EXPORT [[nodiscard]] int32_t
insertCIRs(const aerial::sim::db_settings &settings,
           const std::vector<emsolver::RayPath> &rays,
           const std::vector<emsolver::TXInfo> &tx_info,
           const std::vector<emsolver::RXInfo> &rx_info,
           const std::vector<uint32_t> &tx_indices,
           const std::vector<std::vector<uint32_t>> &rx_indices,
           bool use_only_first_antenna_pair, const int time_idx);
ASIM_EXPORT [[nodiscard]] std::vector<emsolver::RayPath>
readRayPaths(const aerial::sim::db_settings &settings, const int time_idx);
ASIM_EXPORT [[nodiscard]] std::vector<emsolver::RayPath>
readCIRs(const aerial::sim::db_settings &settings, const int time_idx);

ASIM_EXPORT [[nodiscard]] int32_t
insertCFRs(const aerial::sim::db_settings &settings,
           const std::vector<std::vector<emsolver::d_complex>> &CFRs,
           const std::vector<emsolver::TXInfo> &tx_info,
           const std::vector<emsolver::RXInfo> &rx_info,
           const std::vector<uint32_t> &tx_indices,
           const std::vector<std::vector<uint32_t>> &rx_indices,
           bool use_only_first_antenna_pair, int samples_per_slot,
           const int time_idx_at_end_of_slot);
ASIM_EXPORT [[nodiscard]] std::vector<std::vector<emsolver::d_complex>>
readCFRs(const aerial::sim::db_settings &settings, const int time_idx,
         const std::vector<emsolver::TXInfo> &tx_info,
         const std::vector<emsolver::RXInfo> &rx_info,
         const std::vector<uint32_t> &tx_indices,
         const std::vector<std::vector<uint32_t>> &rx_indices,
         const bool use_only_first_antenna_pair, const int samples_per_slot);

ASIM_EXPORT [[nodiscard]] int32_t
insertScatterers(const aerial::sim::db_settings &settings,
                 const std::vector<aerial::sim::mm::scatterer> &scatterers,
                 double scale);
ASIM_EXPORT [[nodiscard]] std::vector<aerial::sim::mm::scatterer>
readScatterers(const aerial::sim::db_settings &settings, double scale);

ASIM_EXPORT [[nodiscard]] int32_t
insertUEs(const aerial::sim::db_settings &settings,
          const std::vector<aerial::sim::mm::user> &users, double scale);
ASIM_EXPORT [[nodiscard]] std::vector<aerial::sim::mm::user>
readUEs(const aerial::sim::db_settings &settings, double scale);

ASIM_EXPORT [[nodiscard]] int32_t
insertRUs(const aerial::sim::db_settings &settings,
          const std::vector<emsolver::TXInfo> &tx_info);
ASIM_EXPORT [[nodiscard]] std::vector<emsolver::TXInfo>
readRUs(const aerial::sim::db_settings &settings);

ASIM_EXPORT [[nodiscard]] int32_t
insertPanels(const aerial::sim::db_settings &settings,
             const std::vector<emsolver::AntennaPanel> &panels);
ASIM_EXPORT [[nodiscard]] std::vector<emsolver::AntennaPanel>
readPanels(const aerial::sim::db_settings &settings);

ASIM_EXPORT [[nodiscard]] int32_t
insertPatterns(const aerial::sim::db_settings &settings,
               const std::vector<emsolver::AntennaPattern> &patterns);
ASIM_EXPORT [[nodiscard]] std::vector<emsolver::AntennaPattern>
readPatterns(const aerial::sim::db_settings &settings);

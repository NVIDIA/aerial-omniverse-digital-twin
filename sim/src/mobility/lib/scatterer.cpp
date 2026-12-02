/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>

#include "range/v3/all.hpp"

#include "mobility_api.hpp"
#include "user_v2.hpp"
#include "helper_math.h"
#include "utils.hpp" // find_which_triangle_or_snap_to_closest
#include "logger.hpp"

namespace {
template <typename T, template <typename> class CONTAINER>
void print(const CONTAINER<T> &c) noexcept {
  for (const auto &inner : c) {
    LOG(DEBUG) << inner << '\n';
  }
}
template <typename T, template <typename> class CONTAINER>
void print(const CONTAINER<CONTAINER<T>> &c) noexcept {
  for (const auto &outer : c) {
    print(outer);
    LOG(DEBUG) << "\n";
  }
}
} // namespace

namespace aerial::sim::mm {

scatterer::scatterer(const bool is_manual, const bool is_3d,
                     const bool is_indoor_mobility)
    : is_manual(is_manual), is_3d(is_3d),
      is_indoor_mobility(is_indoor_mobility) {}

scatterer::scatterer(const uint32_t sID, const bool is_manual, const bool is_3d,
                     const bool is_indoor_mobility)
    : sID(sID), is_manual(is_manual), is_3d(is_3d),
      is_indoor_mobility(is_indoor_mobility) {}

std::vector<uint32_t> scatterer::batch_indices() const {
  // num_samples is the first dimension of batch_samples_,
  // and batch_indices is in the range [0, num_samples)
  const auto num_samples = batch_samples.size();
  std::vector<uint32_t> indices(num_samples);
  std::iota(indices.begin(), indices.end(), 0);
  return indices;
}

void scatterer::add_sample(const size_t batch, const sample &wp) {
  batch_samples.at(batch).emplace_back(wp);
}

} // namespace aerial::sim::mm

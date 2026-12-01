/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef USER_V2_HPP
#define USER_V2_HPP

#include <vector>
#include <random>
#include <memory>

#include "mobility_api.hpp"
#include "random.hpp"
#include "aerial_export.hpp"
#include "navigation_mesh/NavigationMesh.h"
namespace aerial::sim::mm {

struct config;

namespace v2 {
/**
 * @class user maintain a state of a single user.
 *        It is being used/aggregated by class users
 *        Non thread safe. Copyable/moveable.
 *
 * user's state consists of:
 * - ID
 * - random generator engine
 * - batches of waypoint vector. Each batch may contain 1 or more waypoints.
 * - batches of samples. Each batch may contain 1 or more samples.
 * - batches of trajectory. Each batch may contain 1 or more trajectories.
 * - flatten view of samples across all batches
 */
class user final {
public:
  ASIM_EXPORT user(const bool is_m, const bool is_mm)
      : rnd_(0, std::nullopt), batch_waypoints_(1), is_manual_(is_m),
        is_manual_mobility_(is_mm) {}

  ASIM_EXPORT user(const unsigned int ID, const waypoint &wp, const random &rnd,
                   const bool is_m, const bool is_mm)
      : uID_{ID}, rnd_{rnd}, is_manual_(is_m), is_manual_mobility_(is_mm) {
    batch_waypoints_.emplace_back(std::vector{wp});
  }

  /**
   * Given Config, vertices, triangles and waypoints, compute a new waypoint
   * and add it to batch0 as a new one.
   * The function is using other various util functions to compute the new
   * waypoint from the arrays: float3, int3, float3
   * @param cfg - used to compute speed
   * @param vertices - used to compute new waypoint.point for each new waypoint.
   * @param triangles - same as vertices. Used to index into vertices.
   * @param waypoints - waypoints to iterate over and extract new waypoint from
   * each.
   * @return true for success. False otherwise.
   */
  [[nodiscard]] bool
  add_waypoints(const config &cfg,
                navmesh::NavigationMesh<float, int> &nav_mesh,
                const std::vector<float3> &waypoints);

  /**
   * @return User ID.
   */
  [[nodiscard]] auto uID() const noexcept { return uID_; }

  /**
   * Return non consts& to internal Random engine that is needed in other
   * context
   */
  [[nodiscard]] random &get_random() { return rnd_; }

  /**
   * Advance state of Random internal engine.
   */
  void advance_random_gen_state() { rnd_.advance_state(); }

  /**
   * Add waypoint to an existing batch
   * @param batch batch. If no batch, function will throw
   * @param wp append waypoint to the vector of this batch
   */
  void add_waypoint(size_t batch, const waypoint &wp);

  /**
   * Given a batch number, return the vector of waypoints corresponding to this
   * batch.
   * @param batch number
   * @return by value of std::vector<waypoint>
   * @throws std::out_of_range if non existing batch id is used.
   */
  [[nodiscard]] std::vector<waypoint>
  waypoints_at_batch(const std::size_t batch) const {
    return batch_waypoints_.at(batch);
  }

  /**
   * Given a batch, and a waypoint index, assign the provided waypoint
   * (override)
   * @param batch idx - throw if does not exist
   * @param wp_idx - throw if does not exist
   * @param wp - waypoint to override with.
   */
  void set_waypoint_at_batch_and_idx(const std::size_t batch,
                                     const std::size_t wp_idx,
                                     const waypoint &wp) {
    auto &wpvec = batch_waypoints_.at(batch);
    wpvec.at(wp_idx) = wp;
  }

  /**
   * Resize the batch vector. Excess batches are trimmed. Or new, empty are
   * added
   * @param sz new size of the waypoint batch
   */
  void set_batch_waypoints_size(const std::size_t sz) {
    batch_waypoints_.resize(sz);
  }

  /**
   * Resize the waypoint vector of a specific batch. Excess waypoints are
   * trimmed, empty are added.
   * @param batch to resize its vector of waypoints
   * @param wpsz new size of waypoint's vector
   * @throws std::out_of_range if non existing batch id is used.
   */
  void set_batch_waypoints_size(const std::size_t batch,
                                const std::size_t wpsz) {
    auto &wpvec = batch_waypoints_.at(batch);
    wpvec.resize(wpsz);
  }

  /**
   * Given a vector of sample, add it as another new batch.
   * Flattened_samples_ is updated to be a flatten vector of all samples across
   * batches.
   * @param s vector of samples to add as another new batch.
   */
  void add_batch_sample(std::vector<sample> s);

  /**
   * Given a batch, return the samples of this batch
   * @param batch to use
   * @return vector by value of samples
   * @throws std::out_of_range if non existing batch id is used.
   */
  [[nodiscard]] auto samples_at_batch(const std::size_t batch) const {
    return batch_samples_.at(batch);
  }

  /**
   * @return Provides the flattened samples by value
   */
  [[nodiscard]] auto flattened_samples() const { return flattened_samples_; }

  /**
   * Given a waypoint vector, add it as a new trajectory batch .
   * @param wp waypoint to use for the trajectory vector
   */
  void add_trajectory(std::vector<waypoint> wp) {
    std::ignore = batch_trajectories_.emplace_back(std::move(wp));
  }

  /**
   * Given a batch, return the trajectory vector of this batch
   * @param batch to use
   * @return trajectory vector by value
   * @throws std::out_of_range if non existing batch id is used.
   */
  auto trajectory(const std::size_t batch) {
    return batch_trajectories_.at(batch);
  }

  /**
   * Compute duration elapsed using the waypoints in this batch.
   * For this to compute elapsed duration, it needs waypoints.size>1
   * @param batch to use for waypoints
   * @return computed duration
   * Throws if out of range in requested batch
   */
  [[nodiscard]] float elapsed(std::size_t batch);

  [[nodiscard]] auto is_manual() const noexcept { return is_manual_; }
  [[nodiscard]] auto is_manual_mobility() const noexcept {
    return is_manual_mobility_;
  }

  /**
   * LOG(DEBUG) the content of the user state
   */
  void dump() const noexcept;

private:
  unsigned int uID_{};
  random rnd_;
  std::vector<std::vector<waypoint>> batch_waypoints_;    // [batch, waypoint]
  std::vector<std::vector<sample>> batch_samples_;        // [batch, sample]
  std::vector<std::vector<waypoint>> batch_trajectories_; // [batch, waypoint]
  std::vector<sample> flattened_samples_; // [samples flattened across batches]

  bool is_manual_{};
  bool is_manual_mobility_{};
};
} // namespace v2
} // namespace aerial::sim::mm

#endif
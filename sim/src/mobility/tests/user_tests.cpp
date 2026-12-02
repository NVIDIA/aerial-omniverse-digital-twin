/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "catch2/catch_all.hpp"
#include "catch2/matchers/catch_matchers_floating_point.hpp"

#include "random.hpp"
#include "user_v2.hpp"
#include "logger.hpp"
#include "mobility_api.hpp"
#include "navigation_mesh/NavigationMesh.h"

namespace {
void setup_logging() {
  const asim::log_settings settings{.show_func_line = false,
                                    .log_to_stdout = true,
                                    .min_log_level = DEBUG,
                                    .min_callback_level = WARNING,
                                    .callback_func = nullptr};
  asim::register_log_settings(settings);
}
} // namespace

/**
 * Though there is no real way to test random (unless mocking the engine
 * and making it predictable), the following test just exercise the interface.
 */
TEST_CASE("Test Random", "[mobility]") {
  constexpr auto ID = 17UL;
  constexpr auto seed = 42UL;
  aerial::sim::mm::random rnd(ID, seed);
  constexpr auto min = 1.0;
  constexpr auto max = 10.0;
  {
    // uniform_real_distribution
    const auto res = rnd.get(min, max);
    CHECK((res >= min && res <= max));
  }
  // just a dummy call to advance state of engine
  rnd.advance_state();
  {
    // discrete_distribution
    std::vector input{1, 2, 3, 4, 5};
    const auto res = rnd.get(input);
    CHECK((res >= min && res <= max));
  }
}

/**
 * Just dump user info
 */
TEST_CASE("Test user dump", "[mobility]") {
  // Boilerplate code to create a user instance.
  constexpr auto ID = 17UL;
  constexpr aerial::sim::mm::waypoint empty_wp{};
  constexpr auto seed = 42UL;
  constexpr auto is_m{false};
  constexpr auto is_mm{false};
  aerial::sim::mm::random rnd(ID, seed);
  // user is born with a single waypoint
  aerial::sim::mm::v2::user u(ID, empty_wp, rnd, is_m, is_mm);

  setup_logging();
  u.dump();
}

/**
 * Testing the waypoint related API of the user.
 * Test ID, mobility flags, waypoint in batch0 or non existing batch ID.
 */
TEST_CASE("Test user waypoints", "[mobility]") {
  // Boilerplate code to create a user instance.
  constexpr auto ID = 17UL;
  constexpr aerial::sim::mm::waypoint empty_wp{};
  constexpr auto seed = 42UL;
  constexpr auto is_m{false};
  constexpr auto is_mm{false};
  aerial::sim::mm::random rnd(ID, seed);
  // user is born with a single waypoint
  aerial::sim::mm::v2::user u(ID, empty_wp, rnd, is_m, is_mm);
  CHECK(u.uID() == ID);
  CHECK_FALSE(u.is_manual());
  CHECK_FALSE(u.is_manual_mobility());

  // retrieve waypoint at batch 0
  constexpr auto batch0 = 0UL;
  const auto &wp0 = u.waypoints_at_batch(batch0);
  CHECK_FALSE(wp0.empty()); // at least one waypoint
  CHECK(wp0[0] == empty_wp);

  // try to retrieve a non-existing batch 1
  constexpr auto batch1 = 1UL;
  CHECK_THROWS(u.waypoints_at_batch(batch1));

  // resize batch
  u.set_batch_waypoints_size(2);
  // now batch1 exists. {batch0{wp0}, batch1{empty}}
  const auto &wp1 = u.waypoints_at_batch(batch1);
  // it will be empty
  CHECK(wp1.empty());

  // Throw, since batch1 has empty wp vector
  CHECK_THROWS(u.set_waypoint_at_batch_and_idx(batch1, 0, empty_wp));

  // fix it
  constexpr auto wpsize1 = 1UL;
  u.set_batch_waypoints_size(batch1, wpsize1);
  // not iw till not throw. vector is not empty
  // now batch1 exists. {batch0{wp0}, batch1{wp0}}
  u.set_waypoint_at_batch_and_idx(batch1, 0, empty_wp);

  // add waypoint to batch0
  CHECK_NOTHROW(u.add_waypoint(batch0, empty_wp));
  // should throw
  constexpr auto batch2 = 2UL;
  CHECK_THROWS(u.add_waypoint(batch2, empty_wp));
}

/**
 * Test user::add_waypoints
 */
TEST_CASE("Test user add waypoints", "[mobility]") {
  // Boilerplate code to create a user instance.
  constexpr auto ID = 17UL;
  constexpr aerial::sim::mm::waypoint empty_wp{};
  constexpr auto seed = 42UL;
  constexpr auto is_m{false};
  constexpr auto is_mm{false};
  aerial::sim::mm::random rnd(ID, seed);
  // user is born with a single waypoint
  aerial::sim::mm::v2::user u(ID, empty_wp, rnd, is_m, is_mm);
  aerial::sim::mm::config cfg;
  const std::vector vertices{float3{1., 2., 3.}};
  // triangles need to be {0,0,0} since it is accessing the vertices[id]
  // which is just a single element of float3
  const std::vector triangles{int3{0, 0, 0}};
  const std::vector<float3> waypoints{float3{1., 2., 3.}};
  navmesh::NavigationMesh<float, int> nav_mesh(vertices, triangles);
  CHECK(waypoints.size() == 1);
  const auto res = u.add_waypoints(cfg, nav_mesh, waypoints);
  CHECK(res);

  setup_logging();
  u.dump();
  constexpr auto batch0 = 0;
  const auto &wpvec = u.waypoints_at_batch(batch0);
  CHECK(wpvec.size() == 2);
  const aerial::sim::mm::waypoint wp_2_compare{0, {1., 2., 3.}, 0, 0};
  CHECK(wpvec[1] == wp_2_compare);
}

TEST_CASE("Test user samples", "[mobility]") {
  // Boilerplate code to create a user instance.
  constexpr auto ID = 17UL;
  constexpr aerial::sim::mm::waypoint empty_wp{};
  constexpr auto seed = 42UL;
  constexpr auto is_m{false};
  constexpr auto is_mm{false};
  aerial::sim::mm::random rnd(ID, seed);
  // user is born with a single waypoint
  aerial::sim::mm::v2::user u(ID, empty_wp, rnd, is_m, is_mm);
  u.add_batch_sample({});
  const auto sample = u.samples_at_batch(0);
  CHECK(sample.empty());
  const auto flatten = u.flattened_samples();
  CHECK(flatten.empty());
}

TEST_CASE("Test user trajectory", "[mobility]") {
  // Boilerplate code to create a user instance.
  constexpr auto ID = 17UL;
  constexpr aerial::sim::mm::waypoint empty_wp{};
  constexpr auto seed = 42UL;
  constexpr auto is_m{false};
  constexpr auto is_mm{false};
  aerial::sim::mm::random rnd(ID, seed);
  // user is born with a single waypoint
  aerial::sim::mm::v2::user u(ID, empty_wp, rnd, is_m, is_mm);
  u.add_trajectory({});
  constexpr auto batch = 0ULL;
  const auto traj = u.trajectory(batch);
  CHECK(traj.empty());
}

TEST_CASE("Test user elapsed", "[mobility]") {
  // Boilerplate code to create a user instance.
  constexpr auto ID = 17UL;
  constexpr auto seed = 42UL;
  constexpr auto is_m{false};
  constexpr auto is_mm{false};
  aerial::sim::mm::random rnd(ID, seed);
  // user is born with a single waypoint
  aerial::sim::mm::v2::user u(ID, {0, {2, 3, 4}, 0, 2}, rnd, is_m, is_mm);
  constexpr auto batch0 = 0;
  u.add_waypoint(batch0, {0, {1, 2, 3}, 0, 1});
  const auto elapsed = u.elapsed(batch0);
  const auto epsilon = 0.00001f;
  const auto expected = 0.86603f;
  CHECK_THAT(elapsed, Catch::Matchers::WithinAbs(expected, epsilon));
}
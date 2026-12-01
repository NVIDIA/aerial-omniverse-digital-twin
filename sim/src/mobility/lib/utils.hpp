/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef UTILS_HPP
#define UTILS_HPP

#include <cuda_runtime.h>
#include <vector>
#include "mobility_api.hpp"
#include "random.hpp"

namespace aerial::sim::mm {

/**
 * Given scale, pair of floats(x,y), and random engine wrapper, return speed.
 * Random engine is using uniform_real_distribution<double> as the distribution.
 * @param scale Used: scale * random, where random obtained using the x,y pair
 * and uniform dist.
 * @param speedxy - pair of floats to pass into random engine and uniform real
 * distribution.
 * @param rnd Random engine capable of returning random number using various
 * distributions.
 * @return Computed speed.
 */
[[nodiscard]] double
get_speed(double scale, const std::pair<float, float> &speedxy, random &rnd);

[[nodiscard]] int32_t closest_vertex(const unsigned int index,
                                     const std::vector<float3> &vertices,
                                     const std::vector<int3> &triangles,
                                     const float3 &point);

// Returns the point and which triangle that point is in.
// If point is not any of the triangles, then returns the
// closest triangle and the closest point in that triangle.
std::pair<int, float3>
find_which_triangle_or_snap_to_closest(const float3 &point,
                                       const std::vector<float3> &vertices,
                                       const std::vector<int3> &triangles);

float3 unit_vector(const float3 &first, const float3 &second);
float3 rotate(float azimuth_offset_rad, float3 vec);

float distance(const float3 &first, const float3 &second);

std::vector<double> weights(const std::vector<float3> &vertices,
                            const std::vector<int3> &triangles);

// Create weights for triangles that are within the bounding box.
// Other triangles are given zero weight.
// IMPORTANT: Vertices and bounding box min/max must be in local coordinates,
// not world coordinates.  This way we just need a simple comparison
// to determine if the triangle is contained within the box.
std::vector<double>
weights_within_bounding_box(const std::vector<float3> &vertices,
                            const std::vector<int3> &triangles, float3 bb_min,
                            float3 bb_max);
} // namespace aerial::sim::mm

#endif

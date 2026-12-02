/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils.hpp"
#include <limits>
#include <array>
#include <optional>
#include "helper_math.h"
#include "logger.hpp"
#include "mobility_api.hpp"
#include <cassert>

namespace aerial::sim::mm {
double get_speed(const double scale, const std::pair<float, float> &speedxy,
                 random &rnd) {
  const auto [x, y] = speedxy;
  return scale * rnd.get(x, y);
}

int32_t closest_vertex(const unsigned int index,
                       const std::vector<float3> &vertices,
                       const std::vector<int3> &triangles,
                       const float3 &point) {
  int32_t result = -1;

  int3 triangle = triangles.at(index);

  float min_distance = std::numeric_limits<float>::max();

  std::array<std::pair<int, float>, 3> check;

  check[0] = std::pair<int, float>(triangle.x,
                                   length(point - vertices.at(triangle.x)));
  check[1] = std::pair<int, float>(triangle.y,
                                   length(point - vertices.at(triangle.y)));
  check[2] = std::pair<int, float>(triangle.z,
                                   length(point - vertices.at(triangle.z)));

  for (unsigned int k = 0; k < 3; k++) {
    if (check[k].second < min_distance) {
      min_distance = check[k].second;
      result = check[k].first;
    }
  }

  if (result == -1) {
    LOG(ERROR) << __func__ << ":" << __LINE__
               << " Possible error in mesh.  Unable to find closest vertex for "
                  "triangle=("
               << triangle.x << ", " << triangle.y << ", " << triangle.z
               << "), " << "point=(" << point.x << ", " << point.y << ", "
               << point.z << ").";
    return -1;
  }
  return result;
}

float sign(const float3 &p1, const float3 &p2, const float3 &p3) {
  return (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y);
}

float pointTriDistance3(const float3 &point, const float3 &a, const float3 &b,
                        const float3 &c, float3 &closest, bool &inside) {
  // Source:
  // https://www.geometrictools.com/Documentation/DistancePoint3Triangle3.pdf
  // Cast the problem as a quadratic program with linear constraints to find
  // barycentric coordinates

  inside = false;

  float bb = dot(b - a, b - a);
  float bc = dot(b - a, c - a);
  float cc = dot(c - a, c - a);
  float bp = dot(b - a, a - point);
  float cp = dot(c - a, a - point);
  // float pp = dot(a - point, a - point);

  float det = fabsf(bb * cc - bc * bc); // should always be positive, so
                                        // negative value is numerical error

  // Compute global minimum of barycentric coordinates (before det division)
  float u = bc * cp - cc * bp;
  float v = bc * bp - bb * cp;

  // Check barycentric constraints and find boundary point if appropriate
  int edge = 0;
  if (u + v <= det) {
    if (u < 0.f) {
      if (v < 0.f) {
        // region 4 - constrained min either on edge 2 (vertical) or 3
        // (horizontal)
        edge = bp < 0.f ? 3 : 2;
      } else {
        // region 3 - constrained min on edge 2 (vertical)
        edge = 2;
      }
    } else if (v < 0.f) {
      // region 5 - constrained min on edge 3 (horizontal)
      edge = 3;
    } else {
      // region 0 - global min in triangle
      // edge = 0;
    }
  } else {
    if (u < 0.f) {
      // region 2 - constrained min on edge 1 (diagonal) or 2 (vertical)
      float dirdivVertical = -cc - cp;
      edge = dirdivVertical < 0.f ? 2 : 1;
    } else if (v < 0.f) {
      // region 6 - constrained min on edge 1 (diagonal) or 3 (horizontal)
      float dirdivHorizontal = -bb - bp;
      edge = dirdivHorizontal < 0.f ? 3 : 1;
    } else {
      // region 1 - constrained min on edge 1 (diagonal)
      edge = 1;
    }
  }

  switch (edge) {
  case 0: // inside triangle
    u /= det;
    v /= det;
    inside = true;
    break;
  case 1: {
    // edge u+v=1
    float numerator = (cc + cp) - (bc + bp);
    float denominator = bb - 2.f * bc + cc;
    if (numerator <= 0.f) {
      u = 0.f;
    } else if (numerator >= denominator) {
      u = 1.f;
    } else {
      u = numerator / denominator;
    }
    v = 1.f - u;
    break;
  }
  case 2: {
    // edge u=0
    u = 0.f;
    if (cp >= 0.f) {
      v = 0.f;
    } else if (-cp >= cc) {
      v = 1.f;
    } else {
      v = -cp / cc;
    }
    break;
  }
  case 3: {
    // edge v=0
    v = 0.f;
    if (bp >= 0.f) {
      u = 0.f;
    } else if (-bp >= bb) {
      u = 1.f;
    } else {
      u = -bp / bb;
    }
    break;
  }
  }

  closest = a + u * (b - a) + v * (c - a);
  float3 dist = closest - point;
  return sqrt(dist.x * dist.x + dist.y * dist.y + dist.z * dist.z);
}

float pointTriDistance2(const float2 &point, const float2 &a, const float2 &b,
                        const float2 &c, float2 &closest, bool &inside) {
  float3 closest3{closest.x, closest.y, 0.0};
  auto dist =
      pointTriDistance3({point.x, point.y, 0.0}, {a.x, a.y, 0.0},
                        {b.x, b.y, 0.0}, {c.x, c.y, 0.0}, closest3, inside);
  closest.x = closest3.x;
  closest.y = closest3.y;
  return dist;
}

bool is_point_in_triangle(const float3 &pt, const float3 &v1, const float3 &v2,
                          const float3 &v3) {
  float d1, d2, d3;
  bool has_neg, has_pos;

  d1 = sign(pt, v1, v2);
  d2 = sign(pt, v2, v3);
  d3 = sign(pt, v3, v1);

  has_neg = (d1 < 0) || (d2 < 0) || (d3 < 0);
  has_pos = (d1 > 0) || (d2 > 0) || (d3 > 0);

  return !(has_neg && has_pos);
}

bool is_point_in_bounding_box(float3 p, float3 min, float3 max) {
  const bool is_x = p.x >= min.x && p.x <= max.x;
  const bool is_y = p.y >= min.y && p.y <= max.y;
  const bool is_z = p.z >= min.z && p.z <= max.z;
  return is_x && is_y && is_z;
}

bool is_triangle_in_bounding_box(float3 v0, float3 v1, float3 v2, float3 min,
                                 float3 max) {
  const auto is_v0 = is_point_in_bounding_box(v0, min, max);
  const auto is_v1 = is_point_in_bounding_box(v1, min, max);
  const auto is_v2 = is_point_in_bounding_box(v2, min, max);
  return is_v0 && is_v1 && is_v2;
}

std::pair<int, float3>
find_which_triangle_or_snap_to_closest(const float3 &point,
                                       const std::vector<float3> &vertices,
                                       const std::vector<int3> &triangles) {
  int triangle_id = -1;
  float3 ret_point = point;
  float3 closest_point = point;

  float min_distance = std::numeric_limits<float>::max();
  int min_idx = -1;

  for (unsigned int k = 0; k < triangles.size(); k++) {
    int3 triangle = triangles.at(k);

    float3 p1 = vertices.at(triangle.x);
    float3 p2 = vertices.at(triangle.y);
    float3 p3 = vertices.at(triangle.z);

    if (is_point_in_triangle(point, p1, p2, p3)) {
      triangle_id = k;
      break;
    }

    float3 closest{};
    bool inside{};
    float dist = pointTriDistance3(point, p1, p2, p3, closest, inside);
    if (dist < min_distance) {
      min_distance = dist;
      min_idx = k;
      closest_point = closest;
    }
  }

  const bool point_outside_all_triangles = triangle_id == -1;
  if (point_outside_all_triangles) {
    triangle_id = min_idx;
    ret_point = closest_point;
    LOG(DEBUG)
        << "The point=(" << point.x << ", " << point.y << ", " << point.z << ")"
        << " was not found in list of triangles so snapping to triangle_id="
        << triangle_id << ", new_point=(" << ret_point.x << ", " << ret_point.y
        << ", " << ret_point.z << ")";
  }

  const bool still_not_found = triangle_id == -1;
  if (still_not_found) {
    LOG(WARNING)
        << "Still could not find closest triangle so assigning triangle 0";
    triangle_id = 0;
    const auto triangle = triangles.at(triangle_id);
    ret_point = make_float3(triangle.x, triangle.y, triangle.z);
  }

  return std::make_pair(triangle_id, ret_point);
}

float3 unit_vector(const float3 &first, const float3 &second) {
  // We convert to double to avoid precision issues for intermediate
  // calculations with very small numbers and avoid divide by 0 if first and
  // second are equal.
  const auto dfirst = make_double3(first.x, first.y, first.z);
  const auto dsecond = make_double3(second.x, second.y, second.z);
  const auto diff = make_double3(dsecond.x - dfirst.x, dsecond.y - dfirst.y,
                                 dsecond.z - dfirst.z);
  const auto dlength =
      std::sqrt(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z);

  constexpr auto avoid_div_by_zero = 1e-20;
  const auto len = std::max(dlength, avoid_div_by_zero);
  const auto norm_diff = make_double3(diff.x / len, diff.y / len, diff.z / len);

  return make_float3(norm_diff.x, norm_diff.y, norm_diff.z);
}

float distance(const float3 &first, const float3 &second) {
  return length(first - second);
}

std::vector<double>
weights_within_bounding_box(const std::vector<float3> &vertices,
                            const std::vector<int3> &triangles,
                            const float3 bb_min, const float3 bb_max) {
  std::vector<double> custom;
  custom.reserve(triangles.size());
  const auto min =
      make_float3(std::min(bb_min.x, bb_max.x), std::min(bb_min.y, bb_max.y),
                  std::min(bb_min.z, bb_max.z));
  const auto max =
      make_float3(std::max(bb_min.x, bb_max.x), std::max(bb_min.y, bb_max.y),
                  std::max(bb_min.z, bb_max.z));

  double sum = 0;
  for (auto triangle : triangles) {
    float3 v0 = vertices.at(triangle.x);
    float3 v1 = vertices.at(triangle.y);
    float3 v2 = vertices.at(triangle.z);

    double area = 0.0;
    if (is_triangle_in_bounding_box(v0, v1, v2, min, max)) {
      area = 0.5 * length(cross(v1 - v0, v2 - v0));
    }

    sum += area;
    custom.push_back(area);
  }

  for (auto &area : custom) {
    area = (sum > 0) ? area / sum : 0;
  }

  return custom;
}

std::vector<double> weights_helper(const std::vector<float3> &vertices,
                                   const std::vector<int3> &triangles,
                                   const std::optional<float3> point,
                                   const std::optional<double> dist) {
  std::vector<double> custom;
  custom.reserve(triangles.size());

  double sum = 0;
  for (auto triangle : triangles) {
    float3 point_a = vertices.at(triangle.x);
    float3 point_b = vertices.at(triangle.y);
    float3 point_c = vertices.at(triangle.z);

    double area = 0.5 * length(cross(point_b - point_a, point_c - point_a));

    if (point.has_value() && dist.has_value()) {
      const auto dist_a = distance(point_a, point.value());
      const auto dist_b = distance(point_b, point.value());
      const auto dist_c = distance(point_c, point.value());
      const auto min_dist = std::min(std::min(dist_a, dist_b), dist_c);
      const bool in_triangle =
          is_point_in_triangle(point.value(), point_a, point_b, point_c);
      const bool triangle_too_far_so_disable_it =
          min_dist > dist.value() && !in_triangle;
      if (triangle_too_far_so_disable_it) {
        area = 0.0;
      }
    }

    sum += area;
    custom.push_back(area);
  }

  for (auto &area : custom) {
    area = (sum > 0) ? area / sum : 0;
  }

  return custom;
}

std::vector<double> weights(const std::vector<float3> &vertices,
                            const std::vector<int3> &triangles) {
  return weights_helper(vertices, triangles, std::nullopt, std::nullopt);
}

float3 rotate(float azimuth_offset_rad, float3 vec) {
  std::array<float3, 3> rot{};
  float3 result{};
  rot[0].x = std::cos(azimuth_offset_rad);
  rot[0].y = -std ::sin(azimuth_offset_rad);
  rot[0].z = 0.0f;

  rot[1].x = std::sin(azimuth_offset_rad);
  rot[1].y = std::cos(azimuth_offset_rad);
  rot[1].z = 0.0f;

  rot[2].x = 0.0f;
  rot[2].y = 0.0f;
  rot[2].z = 1.0f;

  result.x = rot[0].x * vec.x + rot[0].y * vec.y + rot[0].z * vec.z;
  result.y = rot[1].x * vec.x + rot[1].y * vec.y + rot[1].z * vec.z;
  result.z = rot[2].x * vec.x + rot[2].y * vec.y + rot[2].z * vec.z;

  return result;
}
} // namespace aerial::sim::mm

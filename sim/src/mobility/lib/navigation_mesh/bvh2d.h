/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef BVH2D_H
#define BVH2D_H

#include <float.h>
#include <inttypes.h>
#include <cmath>
#include <array>

namespace bvh2d {

struct bvh_node {
  std::array<float, 4> bounds;
  uint32_t begin;
  uint32_t end;
};

static inline std::array<float, 4> bounds_combine(std::array<float, 4> a,
                                                  std::array<float, 4> b) {
  return std::array<float, 4>{std::fminf(a[0], b[0]), std::fminf(a[1], b[1]),
                              std::fmaxf(a[2], b[2]), std::fmaxf(a[3], b[3])};
}

template <typename T>
static std::array<float, 4> bounds_add(std::array<float, 4> a, T v) {
  return std::array<float, 4>{std::fminf(a[0], v[0]), std::fminf(a[1], v[1]),
                              std::fmaxf(a[2], v[0]), std::fmaxf(a[3], v[1])};
}

template <typename T>
static std::array<float, 4> bounds_add(std::array<float, 4> a, T x, T y) {
  return std::array<float, 4>{std::fminf(a[0], x), std::fminf(a[1], y),
                              std::fmaxf(a[2], x), std::fmaxf(a[3], y)};
}

static inline std::array<float, 2> bounds_center(std::array<float, 4> a) {
  return std::array<float, 2>{0.5f * (a[0] + a[2]), 0.5f * (a[1] + a[3])};
}

static inline float bounds_area(std::array<float, 4> a) {
  return (a[2] - a[0]) * (a[3] - a[1]);
}

static inline int bounds_contain(std::array<float, 4> a,
                                 std::array<float, 4> b) {
  return a[0] <= b[0] && a[1] <= b[1] && a[2] >= b[2] && a[3] >= b[3];
}

template <typename T> static int bounds_contain(std::array<float, 4> a, T b) {
  return a[0] <= b[0] && a[1] <= b[1] && a[2] >= b[0] && a[3] >= b[1];
}

static inline int bounds_dist2(std::array<float, 4> a, std::array<float, 4> b) {
  float xmax = std::fmaxf(a[0] - b[2], b[0] - a[2]);
  float ymax = std::fmaxf(a[1] - b[3], b[1] - a[3]);
  xmax = std::fmaxf(xmax, 0.0f);
  ymax = std::fmaxf(ymax, 0.0f);
  return xmax * xmax + ymax * ymax;
}

static inline int bounds_overlap(std::array<float, 4> a,
                                 std::array<float, 4> b) {
  return !(a[2] < b[0] || b[2] < a[0] || a[3] < b[1] || b[3] < a[1]);
}

static inline uint32_t morton2d(uint32_t a, uint32_t b) {
  static const uint32_t lut[256] = {
      0x0000u, 0x0001u, 0x0004u, 0x0005u, 0x0010u, 0x0011u, 0x0014u, 0x0015u,
      0x0040u, 0x0041u, 0x0044u, 0x0045u, 0x0050u, 0x0051u, 0x0054u, 0x0055u,
      0x0100u, 0x0101u, 0x0104u, 0x0105u, 0x0110u, 0x0111u, 0x0114u, 0x0115u,
      0x0140u, 0x0141u, 0x0144u, 0x0145u, 0x0150u, 0x0151u, 0x0154u, 0x0155u,
      0x0400u, 0x0401u, 0x0404u, 0x0405u, 0x0410u, 0x0411u, 0x0414u, 0x0415u,
      0x0440u, 0x0441u, 0x0444u, 0x0445u, 0x0450u, 0x0451u, 0x0454u, 0x0455u,
      0x0500u, 0x0501u, 0x0504u, 0x0505u, 0x0510u, 0x0511u, 0x0514u, 0x0515u,
      0x0540u, 0x0541u, 0x0544u, 0x0545u, 0x0550u, 0x0551u, 0x0554u, 0x0555u,
      0x1000u, 0x1001u, 0x1004u, 0x1005u, 0x1010u, 0x1011u, 0x1014u, 0x1015u,
      0x1040u, 0x1041u, 0x1044u, 0x1045u, 0x1050u, 0x1051u, 0x1054u, 0x1055u,
      0x1100u, 0x1101u, 0x1104u, 0x1105u, 0x1110u, 0x1111u, 0x1114u, 0x1115u,
      0x1140u, 0x1141u, 0x1144u, 0x1145u, 0x1150u, 0x1151u, 0x1154u, 0x1155u,
      0x1400u, 0x1401u, 0x1404u, 0x1405u, 0x1410u, 0x1411u, 0x1414u, 0x1415u,
      0x1440u, 0x1441u, 0x1444u, 0x1445u, 0x1450u, 0x1451u, 0x1454u, 0x1455u,
      0x1500u, 0x1501u, 0x1504u, 0x1505u, 0x1510u, 0x1511u, 0x1514u, 0x1515u,
      0x1540u, 0x1541u, 0x1544u, 0x1545u, 0x1550u, 0x1551u, 0x1554u, 0x1555u,
      0x4000u, 0x4001u, 0x4004u, 0x4005u, 0x4010u, 0x4011u, 0x4014u, 0x4015u,
      0x4040u, 0x4041u, 0x4044u, 0x4045u, 0x4050u, 0x4051u, 0x4054u, 0x4055u,
      0x4100u, 0x4101u, 0x4104u, 0x4105u, 0x4110u, 0x4111u, 0x4114u, 0x4115u,
      0x4140u, 0x4141u, 0x4144u, 0x4145u, 0x4150u, 0x4151u, 0x4154u, 0x4155u,
      0x4400u, 0x4401u, 0x4404u, 0x4405u, 0x4410u, 0x4411u, 0x4414u, 0x4415u,
      0x4440u, 0x4441u, 0x4444u, 0x4445u, 0x4450u, 0x4451u, 0x4454u, 0x4455u,
      0x4500u, 0x4501u, 0x4504u, 0x4505u, 0x4510u, 0x4511u, 0x4514u, 0x4515u,
      0x4540u, 0x4541u, 0x4544u, 0x4545u, 0x4550u, 0x4551u, 0x4554u, 0x4555u,
      0x5000u, 0x5001u, 0x5004u, 0x5005u, 0x5010u, 0x5011u, 0x5014u, 0x5015u,
      0x5040u, 0x5041u, 0x5044u, 0x5045u, 0x5050u, 0x5051u, 0x5054u, 0x5055u,
      0x5100u, 0x5101u, 0x5104u, 0x5105u, 0x5110u, 0x5111u, 0x5114u, 0x5115u,
      0x5140u, 0x5141u, 0x5144u, 0x5145u, 0x5150u, 0x5151u, 0x5154u, 0x5155u,
      0x5400u, 0x5401u, 0x5404u, 0x5405u, 0x5410u, 0x5411u, 0x5414u, 0x5415u,
      0x5440u, 0x5441u, 0x5444u, 0x5445u, 0x5450u, 0x5451u, 0x5454u, 0x5455u,
      0x5500u, 0x5501u, 0x5504u, 0x5505u, 0x5510u, 0x5511u, 0x5514u, 0x5515u,
      0x5540u, 0x5541u, 0x5544u, 0x5545u, 0x5550u, 0x5551u, 0x5554u, 0x5555u,
  };

  return (lut[a & 0xFFu]) | (lut[b & 0xFFu] << 1u) |
         (lut[(a >> 8u) & 0xFFu] << 16u) | (lut[(b >> 8u) & 0xFFu] << 17u);
}

static inline uint32_t morton3d(uint32_t a, uint32_t b, uint32_t c) {
  static const uint32_t lut[32] = {
      0x0000, 0x0001, 0x0008, 0x0009, 0x0040, 0x0041, 0x0048, 0x0049,
      0x0200, 0x0201, 0x0208, 0x0209, 0x0240, 0x0241, 0x0248, 0x0249,
      0x1000, 0x1001, 0x1008, 0x1009, 0x1040, 0x1041, 0x1048, 0x1049,
      0x1200, 0x1201, 0x1208, 0x1209, 0x1240, 0x1241, 0x1248, 0x1249,
  };
  return (lut[a & 0x1Fu]) | (lut[b & 0x1Fu] << 1u) | (lut[c & 0x1Fu] << 2u) |
         (lut[(a >> 5u) & 0x1Fu] << 15) | (lut[(b >> 5u) & 0x1Fu] << 16u) |
         (lut[(c >> 5u) & 0x1Fu] << 17u);
}

template <typename T>
static uint32_t vertex_index(std::array<float, 4> bounds, T vertex) {
  float normx = (vertex[0] - bounds[0]) / (bounds[2] - bounds[0]);
  float normy = (vertex[1] - bounds[1]) / (bounds[3] - bounds[1]);
  return morton2d(uint32_t(normx * 0xFFFFu), uint32_t(normy * 0xFFFFu));
}

template <typename T>
static std::vector<bvh_node>
bvh_init_nodes_from_triangles(const std::vector<T> &vertices,
                              const std::vector<unsigned int> &indices) {
  std::vector<bvh_node> nodes;
  nodes.reserve(indices.size() / 3);
  for (size_t i = 0; i < indices.size(); i += 3) {
    bvh_node node;
    node.bounds = std::array<float, 4>{FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX};
    node.begin = i;
    node.end = i;
    for (size_t j = i; j < i + 3; ++j) {
      node.bounds = bounds_add(node.bounds, float(vertices[indices[j]][0]),
                               float(vertices[indices[j]][1]));
    }
    nodes.push_back(node);
  }
  return nodes;
}

template <typename T, typename I>
static std::vector<bvh_node>
bvh_init_nodes_from_triangles(const std::vector<T> &vertices, size_t stride,
                              const std::vector<I> &indices) {
  std::vector<bvh_node> nodes;
  nodes.reserve(indices.size() / 3);
  for (size_t i = 0; i < indices.size(); i += 3) {
    bvh_node node;
    node.bounds = std::array<float, 4>{FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX};
    node.begin = i;
    node.end = i;
    for (size_t j = i; j < i + 3; ++j) {
      node.bounds =
          bounds_add(node.bounds, float(vertices[indices[j] * stride + 0]),
                     float(vertices[indices[j] * stride + 1]));
    }
    nodes.push_back(node);
  }
  return nodes;
}

template <typename T, typename I>
static std::vector<bvh_node>
bvh_init_nodes_from_triangles(const T *vertices, size_t stride,
                              const I *indices, size_t index_count) {
  std::vector<bvh_node> nodes;
  nodes.reserve(index_count / 3);
  for (size_t i = 0; i < index_count; i += 3) {
    bvh_node node;
    node.bounds = std::array<float, 4>{FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX};
    node.begin = i;
    node.end = i;
    for (size_t j = i; j < i + 3; ++j) {
      node.bounds =
          bounds_add(node.bounds, float(vertices[stride * indices[j] + 0]),
                     float(vertices[stride * indices[j] + 1]));
    }
    nodes.push_back(node);
  }
  return nodes;
}

static inline void bvh_build(std::vector<bvh_node> &nodes) {
  if (nodes.empty()) {
    return;
  }
  std::array<float, 4> centerbounds{FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX};
  for (size_t i = 0; i < nodes.size(); ++i) {
    centerbounds = bounds_add(centerbounds, bounds_center(nodes[i].bounds));
  }
  std::sort(std::begin(nodes), std::end(nodes),
            [&](const bvh_node &a, const bvh_node &b) {
              uint32_t indexa =
                  vertex_index(centerbounds, bounds_center(a.bounds));
              uint32_t indexb =
                  vertex_index(centerbounds, bounds_center(b.bounds));
              return indexa < indexb;
            });

  bvh_node current;
  current.begin = 0;
  current.bounds = nodes[0].bounds;
  for (size_t i = 1; i < nodes.size(); ++i) {
    std::array<float, 4> combined =
        bounds_combine(current.bounds, nodes[i].bounds);
    if (current.begin + 7 < i ||
        (current.begin + 1 < i &&
         bounds_area(combined) > 100 * bounds_area(current.bounds))) {
      current.end = i;
      nodes.push_back(current);
      current.begin = i;
      current.bounds = nodes[i].bounds;
    } else {
      current.bounds = combined;
    }
  }
  if (current.begin + 1 < nodes.size()) {
    current.end = nodes.size();
    nodes.push_back(current);
  }
}

template <typename F>
bool bvh_traverse(const std::vector<bvh_node> &nodes, uint32_t node,
                  std::array<float, 4> v, F f) {
  if (bounds_overlap(nodes[node].bounds, v)) {
    if (nodes[node].begin == nodes[node].end) {
      return f(nodes[node].begin);
    } else {
      for (uint32_t i = nodes[node].begin; i < nodes[node].end; ++i) {
        if (bvh_traverse(nodes, i, v, f)) {
          return true;
        }
      }
    }
  }
  return false;
}

template <typename F>
void bvh_query(const std::vector<bvh_node> &nodes, std::array<float, 4> v,
               F f) {
  if (!nodes.empty()) {
    bvh_traverse(nodes, nodes.size() - 1, v, f);
  }
}

template <typename T, typename F>
void bvh_query(const std::vector<bvh_node> &nodes, T x, T y, F f) {
  if (!nodes.empty()) {
    bvh_traverse(nodes, nodes.size() - 1,
                 std::array<float, 4>{float(x), float(y), float(x), float(y)},
                 f);
  }
}

static inline void bvh_distance_traverse(const std::vector<bvh_node> &nodes,
                                         uint32_t node, std::array<float, 4> v,
                                         float &dist, uint32_t &index) {
  float d = bounds_dist2(nodes[node].bounds, v);
  if (d < dist) {
    if (nodes[node].begin == nodes[node].end) {
      dist = d;
      index = nodes[node].begin;
    } else {
      for (uint32_t i = nodes[node].begin; i < nodes[node].end; ++i) {
        bvh_distance_traverse(nodes, i, v, dist, index);
      }
    }
  }
}

static inline float bvh_query_distance(const std::vector<bvh_node> &nodes,
                                       std::array<float, 4> v, uint32_t &index,
                                       float distance = FLT_MAX) {
  if (distance < FLT_MAX) {
    distance *= distance;
  }
  if (!nodes.empty()) {
    bvh_distance_traverse(nodes, nodes.size() - 1, v, distance, index);
  }
  return sqrtf(distance);
}

template <typename F>
static inline void
bvh_distance_traverse_func(const std::vector<bvh_node> &nodes, uint32_t node,
                           std::array<float, 4> v, float &dist, uint32_t &index,
                           F f) {
  float d = bounds_dist2(nodes[node].bounds, v);
  if (d < dist) {
    if (nodes[node].begin == nodes[node].end) {
      float actual_d = f(nodes[node].begin);
      if (actual_d * actual_d < dist) {
        dist = actual_d * actual_d;
        index = nodes[node].begin;
      }
    } else {
      for (uint32_t i = nodes[node].begin; i < nodes[node].end; ++i) {
        bvh_distance_traverse_func(nodes, i, v, dist, index, f);
      }
    }
  }
}

template <typename F>
static inline float bvh_query_distance_func(const std::vector<bvh_node> &nodes,
                                            std::array<float, 4> v,
                                            uint32_t &index, F f,
                                            float distance = FLT_MAX) {
  if (distance < FLT_MAX) {
    distance *= distance;
  }
  if (!nodes.empty()) {
    bvh_distance_traverse_func(nodes, nodes.size() - 1, v, distance, index, f);
  }
  return sqrtf(distance);
}

} // end namespace bvh2d

#endif
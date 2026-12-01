/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <stdint.h>

#include <iostream>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <queue>
#include <tuple>

#include "winged_edge.h"
#include "CutMesh.h"
#include "bvh2d.h"

template <typename T, typename E>
T edgelength2(const T *vertices, size_t stride, E e) {
  const T *a = vertices + stride * e.from;
  const T *b = vertices + stride * e.to;
  std::array<T, 3> diff = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  return diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
}

// tessellates a mesh until no edge is longer than threshold
// by subdividing the longest edge iteratively
template <typename T>
void tessellateMesh(std::vector<T> &vertices, std::vector<uint32_t> &indices,
                    T threshold) {
  const size_t stride = 3;

  // build winged edge data structure
  // this requires that at most two triangles share an edge
  using edges_t = static_winged_edges<uint32_t>;

  edges_t edges(indices);

  struct edge_t {
    uint32_t from;
    uint32_t to;
  };

  auto cmp = [&vertices](edge_t a, edge_t b) {
    return edgelength2(vertices.data(), stride, a) <
           edgelength2(vertices.data(), stride, b);
  };
  // keep a priority list to find the currently longest edge
  std::priority_queue<edge_t, std::vector<edge_t>, decltype(cmp)> splitqueue(
      cmp);
  // insert all edges above the threshold length
  for (auto [from, to, left, right] : edges) {
    edge_t edge{from, to};
    if (edgelength2(vertices.data(), stride, edge) > threshold * threshold) {
      splitqueue.push(edge);
    }
  }
  // splite edges
  while (!splitqueue.empty()) {
    auto e = splitqueue.top();
    splitqueue.pop();
    // determine split point
    const T *a = &vertices[stride * e.from];
    const T *b = &vertices[stride * e.to];
    std::array<T, 3> mid = {T(0.5) * (a[0] + b[0]), T(0.5) * (a[1] + b[1]),
                            T(0.5) * (a[2] + b[2])};

    // obtain new index for the newly inserted vertex
    uint32_t idx = vertices.size() / stride;
    vertices.insert(vertices.end(), mid.begin(), mid.end());

    // find affected vertices
    uint32_t l = edges.left(e.from, e.to);
    uint32_t r = edges.right(e.from, e.to);

    // split the edge at the new vertex
    edges.splitEdge(e.from, e.to, idx);

    // go through all newly created edges and reinsert
    // them into the queue if they are above threshold
    edge_t e1{e.from, idx};
    edge_t e2{e.to, idx};
    edge_t e3{l, idx};
    edge_t e4{r, idx};
    if (edgelength2(vertices.data(), stride, e1) > threshold * threshold) {
      splitqueue.push(e1);
    }
    if (edgelength2(vertices.data(), stride, e2) > threshold * threshold) {
      splitqueue.push(e2);
    }
    if (l != edges_t::NONE &&
        edgelength2(vertices.data(), stride, e3) > threshold * threshold) {
      splitqueue.push(e3);
    }
    if (r != edges_t::NONE &&
        edgelength2(vertices.data(), stride, e4) > threshold * threshold) {
      splitqueue.push(e4);
    }
  }
  // turn winged edge data back into index array
  indices = edges.toTriangles();
}

size_t cyclic_dec(size_t i, size_t count) {
  return (i == 0) ? count - 1 : i - 1;
}
size_t cyclic_inc(size_t i, size_t count) {
  return (i + 1 == count) ? 0 : i + 1;
}

size_t cyclic_dec(size_t i, size_t begin, size_t end) {
  return (i == begin) ? end - 1 : i - 1;
}
size_t cyclic_inc(size_t i, size_t begin, size_t end) {
  return (i + 1 == end) ? begin : i + 1;
}

template <typename T> T dot2(const T *a, const T *b) {
  return a[0] * b[0] + a[1] * b[1];
}

template <typename T> T dot3(const T *a, const T *b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <typename T> T cross2(const T *a, const T *b) {
  return a[0] * b[1] - a[1] * b[0];
}

template <typename T> T *cross3(T *out, const T *a, const T *b) {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
  return out;
}

template <typename T> T *cross3(T *out, const T *a, const T *b, const T *c) {
  out[0] = (a[1] - c[1]) * (b[2] - c[2]) - (a[2] - c[2]) * (b[1] - c[1]);
  out[1] = (a[2] - c[2]) * (b[0] - c[0]) - (a[0] - c[0]) * (b[2] - c[2]);
  out[2] = (a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0]);
  return out;
}

template <typename T> T areaXY(const T *a, const T *b, const T *c) {
  std::array<T, 2> v = {b[0] - a[0], b[1] - a[1]};
  std::array<T, 2> u = {c[0] - a[0], c[1] - a[1]};
  return cross2(v.data(), u.data());
}

template <typename T> bool normalize2(T *a) {
  T d = dot2(a, a);
  if (d > 0) {
    d = T(1) / std::sqrt(d);
    a[0] *= d;
    a[1] *= d;
    return true;
  } else {
    return false;
  }
}

template <typename T> bool normalize3(T *a) {
  T d = dot3(a, a);
  if (d > 0) {
    d = T(1) / std::sqrt(d);
    a[0] *= d;
    a[1] *= d;
    a[2] *= d;
    return true;
  } else {
    return false;
  }
}

template <typename T>
bool separatingAxisXY(const T *axis1, const T *axis2, const T *point,
                      const T *b1, const T *b2, const T *b3) {

  std::array<T, 2> perp = {axis1[1] - axis2[1], axis2[0] - axis1[0]};
  T base = dot2(perp.data(), axis1);
  T h = dot2(perp.data(), point);
  if (h < base) {
    base -= 0.01 * (base - h);
    return dot2(perp.data(), b1) >= base && dot2(perp.data(), b2) >= base &&
           dot2(perp.data(), b3) >= base;
  } else {
    base += 0.01 * (h - base);
    return dot2(perp.data(), b1) <= base && dot2(perp.data(), b2) <= base &&
           dot2(perp.data(), b3) <= base;
  }
}

template <typename T>
bool separatingAxisXY(const T *a, const T *b, const T *c, const T *p) {
  std::array<T, 2> perp = {a[1] - b[1], b[0] - a[0]};
  T base = (a[0] == b[0] && a[1] < b[1]) || a[0] < b[0] ? dot2(perp.data(), a)
                                                        : dot2(perp.data(), b);
  if (dot2(perp.data(), c) > base) {
    perp[0] = -perp[0];
    perp[1] = -perp[1];
    base = -base;
  }
  return dot2(perp.data(), p) > base;
}

template <typename T> T baryXY(const T *a, const T *b, const T *c, const T *p) {
  std::array<T, 2> perp = {a[1] - b[1], b[0] - a[0]};
  double base = dot2(perp.data(), a);
  T l = dot2(perp.data(), c) - base;
  if (l != T(0)) {
    return (dot2(perp.data(), p) - base) / l;
  } else {
    return T(0);
  }
}

template <typename T>
bool triangleOverlapXY(const T *a1, const T *a2, const T *a3, const T *b1,
                       const T *b2, const T *b3) {
  if (areaXY(a1, a2, a3) < 0) {
    std::swap(a1, a2);
  }
  if (areaXY(b1, b2, b3) < 0) {
    std::swap(b1, b2);
  }
  return !(separatingAxisXY(a1, a2, a3, b1, b2, b3) ||
           separatingAxisXY(a2, a3, a1, b1, b2, b3) ||
           separatingAxisXY(a3, a1, a2, b1, b2, b3) ||
           separatingAxisXY(b1, b2, b3, a1, a2, a3) ||
           separatingAxisXY(b2, b3, b1, a1, a2, a3) ||
           separatingAxisXY(b3, b1, b2, a1, a2, a3));
}

template <typename T>
bool separatingAxisXY2(const T *a, const T *b, const T *p) {
  bool flip = (a[0] == b[0] && a[1] < b[1]) || a[0] < b[0];
  if (flip) {
    std::swap(a, b);
  }
  std::array<T, 2> perp = {a[1] - b[1], b[0] - a[0]};
  T base = dot2(perp.data(), a);
  return (dot2(perp.data(), p) > base) == flip;
}

template <typename T>
bool pointInTriangleXY(const T *a, const T *b, const T *c, const T *p) {
  return !(separatingAxisXY2(a, b, p) || separatingAxisXY2(b, c, p) ||
           separatingAxisXY2(c, a, p));
}

template <typename T>
void pointProjectToTriangleZ(const T *a, const T *b, const T *c, T *point) {
  std::array<T, 3> v0 = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
  std::array<T, 3> v1 = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};

  std::array<T, 3> n;
  cross3(n.data(), v0.data(), v1.data());

  if (T threshold = std::numeric_limits<T>::epsilon();
      std::abs(n[2]) <= threshold) {
    if (dot2(v0.data(), v0.data()) > threshold) {
      v1[0] = v0[1];
      v1[1] = -v0[0];
    } else if (dot2(v1.data(), v1.data()) > threshold) {
      v0[0] = v1[1];
      v0[1] = -v1[0];
    } else {
      point[2] = a[2];
      return;
    }
    cross3(n.data(), v0.data(), v1.data());
  }

  point[2] = (dot3(n.data(), a) - dot2(n.data(), point)) / n[2];
}

template <typename T>
void addVertices(std::vector<T> &vertices, std::vector<uint32_t> &indices,
                 const std::vector<uint32_t> &added) {
  size_t vertex_stride = 3;

  // build a bvh for the initially existing triangles
  uint32_t initial_triangles = indices.size();
  auto bvh_nodes = bvh2d::bvh_init_nodes_from_triangles(
      vertices.data(), vertex_stride, indices.data(), indices.size());
  bvh2d::bvh_build(bvh_nodes);

  const T z_tol = 0.001;

  for (uint32_t i : added) {
    uint32_t triangle = indices.size();
    T *vi = &vertices[vertex_stride * i];
    T z_diff = std::numeric_limits<T>::max();

    auto closest_fun = [&vertices, &indices, &z_diff, &triangle, vertex_stride,
                        vi, z_tol](uint32_t k) {
      T *va = &vertices[vertex_stride * indices[k + 0]];
      T *vb = &vertices[vertex_stride * indices[k + 1]];
      T *vc = &vertices[vertex_stride * indices[k + 2]];

      if (!pointInTriangleXY(va, vb, vc, vi)) {
        return false;
      }

      std::array<T, 3> proj = {vi[0], vi[1], vi[2]};
      pointProjectToTriangleZ(va, vb, vc, proj.data());
      T d = std::abs(vi[2] - proj[2]);
      if (d >= z_diff) {
        return false;
      }

      triangle = k;
      z_diff = d;
      return z_diff <= z_tol;
    };

    T x = vertices[vertex_stride * i + 0];
    T y = vertices[vertex_stride * i + 1];

    float tol = 0.1;
    bvh2d::bounds4f bounds{float(x - tol), float(y - tol), float(x + tol),
                           float(y + tol)};

    bvh2d::bvh_query(bvh_nodes, bounds, closest_fun);
    if (z_diff > z_tol) {
      for (uint32_t k = initial_triangles; k < indices.size(); k += 3) {
        closest_fun(k);
      }
    }

    if (triangle < indices.size()) {
      // split the found triangle at the vertex
      uint32_t a = indices[triangle + 0];
      uint32_t b = indices[triangle + 1];
      uint32_t c = indices[triangle + 2];

      if (i == a || i == b || i == c) {
        continue;
      }

      T *va = &vertices[vertex_stride * a];
      T *vb = &vertices[vertex_stride * b];
      T *vc = &vertices[vertex_stride * c];

      pointProjectToTriangleZ(va, vb, vc, vi);

      indices[triangle + 2] = i;

      // add the other two at the end
      indices.push_back(b);
      indices.push_back(c);
      indices.push_back(i);

      indices.push_back(c);
      indices.push_back(a);
      indices.push_back(i);
    } else {
      // the vertex isn't inside any triangle?
      // do nothing
    }
  }
}

template <typename T>
std::vector<uint32_t> guessFootprint(const std::vector<T> &vertices,
                                     const std::vector<uint32_t> &indices) {
  size_t vertex_stride = 3;

  std::vector<uint32_t> footprint;

  T min_z = std::numeric_limits<T>::max();
  size_t bottom_triangle = 0;
  for (size_t i = 0; i < indices.size(); i += 3) {
    const T *a = &vertices[vertex_stride * indices[i + 0]];
    const T *b = &vertices[vertex_stride * indices[i + 1]];
    const T *c = &vertices[vertex_stride * indices[i + 2]];
    T z = std::max(std::max(a[2], b[2]), c[2]);
    if (z < min_z) {
      std::array<T, 3> n;
      cross3(n.data(), a, b, c);
      if (n[2] < 0) {
        min_z = z;
        bottom_triangle = i;
      }
    }
  }

  if (min_z == std::numeric_limits<T>::max()) {
    return footprint;
  }

  for (size_t i = 0; i < indices.size(); i += 3) {
    const T *a = &vertices[vertex_stride * indices[i + 0]];
    const T *b = &vertices[vertex_stride * indices[i + 1]];
    const T *c = &vertices[vertex_stride * indices[i + 2]];
    T z = std::max(std::max(a[2], b[2]), c[2]);
    if (z < min_z + 0.1) {
      std::array<T, 3> n;
      cross3(n.data(), a, b, c);
      if (n[2] < 0) {
        footprint.push_back(indices[i + 0]);
        footprint.push_back(indices[i + 1]);
        footprint.push_back(indices[i + 2]);
      }
    }
  }

  return footprint;
}

// Non-owning view of mesh arrays passed into footprint cutting.
// component_count counts the xyz components, not the vertices.
template <typename T> struct mesh_arrays {
  const T *vertices = nullptr;
  size_t component_count = 0;
  const uint32_t *indices = nullptr;
  size_t index_count = 0;
};

// The arrays come straight from Python buffers, so reject triangle lists and
// indices that would read outside the vertex data.
template <typename T>
bool valid_triangle_mesh(const mesh_arrays<T> &mesh, size_t stride) {
  if (mesh.index_count % 3 != 0) {
    return false;
  }
  if (mesh.component_count % stride != 0) {
    return false;
  }
  size_t vertex_count = mesh.component_count / stride;
  for (size_t i = 0; i < mesh.index_count; ++i) {
    if (mesh.indices[i] >= vertex_count) {
      return false;
    }
  }
  return true;
}

template <typename T>
std::vector<uint32_t> cutFootprints(const mesh_arrays<T> &terrain,
                                    const mesh_arrays<T> &footprint) {

  size_t terrain_stride = 3;
  size_t footprint_stride = 3;

  if (!valid_triangle_mesh(terrain, terrain_stride) ||
      !valid_triangle_mesh(footprint, footprint_stride)) {
    throw std::invalid_argument("cutFootprints: malformed triangle mesh");
  }

  std::vector<bvh2d::bvh_node> bvh_nodes = bvh2d::bvh_init_nodes_from_triangles(
      footprint.vertices, footprint_stride, footprint.indices,
      footprint.index_count);

  bvh2d::bvh_build(bvh_nodes);

  std::vector<uint32_t> out_indices;
  for (size_t i = 0; i < terrain.index_count; i += 3) {
    bvh2d::bounds4f bounds{FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (size_t j = i; j < i + 3; ++j) {
      bounds = bvh2d::bounds_add(
          bounds,
          float(terrain.vertices[terrain_stride * terrain.indices[j] + 0]),
          float(terrain.vertices[terrain_stride * terrain.indices[j] + 1]));
    }

    bool intersect = false;
    bvh2d::bvh_query(
        bvh_nodes, bounds,
        [terrain, footprint, &intersect, terrain_stride, footprint_stride,
         i](uint32_t j) {
          if (triangleOverlapXY(
                  &terrain.vertices[terrain_stride * terrain.indices[i + 0]],
                  &terrain.vertices[terrain_stride * terrain.indices[i + 1]],
                  &terrain.vertices[terrain_stride * terrain.indices[i + 2]],
                  &footprint
                       .vertices[footprint_stride * footprint.indices[j + 0]],
                  &footprint
                       .vertices[footprint_stride * footprint.indices[j + 1]],
                  &footprint.vertices[footprint_stride *
                                      footprint.indices[j + 2]])) {
            intersect = true;
            return true;
          }
          return false;
        });

    if (!intersect) {
      out_indices.push_back(terrain.indices[i + 0]);
      out_indices.push_back(terrain.indices[i + 1]);
      out_indices.push_back(terrain.indices[i + 2]);
    }
  }
  return out_indices;
}

template <typename T> T clip_plane_dist(const T *x, const T *plane) {
  return dot3(x, plane) - plane[3];
}

template <typename T>
uint32_t add_intersect(std::vector<T> &vertices, uint32_t v0, uint32_t v1,
                       const T *plane) {
  if (v0 > v1) {
    std::swap(v0, v1);
  }
  T d0 = clip_plane_dist(&vertices[3 * v0], plane);
  T d1 = clip_plane_dist(&vertices[3 * v1], plane);

  uint32_t idx = vertices.size() / 3;
  T s = std::abs(d0) / std::abs(d1 - d0);
  vertices.push_back(vertices[3 * v0 + 0] +
                     s * (vertices[3 * v1 + 0] - vertices[3 * v0 + 0]));
  vertices.push_back(vertices[3 * v0 + 1] +
                     s * (vertices[3 * v1 + 1] - vertices[3 * v0 + 1]));
  vertices.push_back(vertices[3 * v0 + 2] +
                     s * (vertices[3 * v1 + 2] - vertices[3 * v0 + 2]));
  return idx;
}

template <typename T>
void clip_triangle_bits(std::vector<T> &vertices,
                        std::vector<uint32_t> &local_out, uint32_t a,
                        uint32_t b, uint32_t c, const T *plane, uint32_t bits) {
  if (bits == 7u) {
    local_out.push_back(a);
    local_out.push_back(b);
    local_out.push_back(c);
    return;
  }
  if (bits == 1u) {
    local_out.push_back(a);
    local_out.push_back(add_intersect(vertices, a, b, plane));
    local_out.push_back(add_intersect(vertices, a, c, plane));
    return;
  }
  if (bits == 2u) {
    local_out.push_back(b);
    local_out.push_back(add_intersect(vertices, b, c, plane));
    local_out.push_back(add_intersect(vertices, b, a, plane));
    return;
  }
  if (bits == 4u) {
    local_out.push_back(c);
    local_out.push_back(add_intersect(vertices, c, a, plane));
    local_out.push_back(add_intersect(vertices, c, b, plane));
    return;
  }
  if (bits == 6u) {
    uint32_t ca = add_intersect(vertices, c, a, plane);
    uint32_t ba = add_intersect(vertices, b, a, plane);
    local_out.push_back(c);
    local_out.push_back(ca);
    local_out.push_back(b);
    local_out.push_back(b);
    local_out.push_back(ca);
    local_out.push_back(ba);
    return;
  }
  if (bits == 5u) {
    uint32_t ab = add_intersect(vertices, a, b, plane);
    uint32_t cb = add_intersect(vertices, c, b, plane);
    local_out.push_back(a);
    local_out.push_back(ab);
    local_out.push_back(c);
    local_out.push_back(c);
    local_out.push_back(ab);
    local_out.push_back(cb);
    return;
  }
  if (bits == 3u) {
    uint32_t ac = add_intersect(vertices, a, c, plane);
    uint32_t bc = add_intersect(vertices, b, c, plane);
    local_out.push_back(b);
    local_out.push_back(bc);
    local_out.push_back(a);
    local_out.push_back(a);
    local_out.push_back(bc);
    local_out.push_back(ac);
  }
  // bits == 0: fully outside, emit nothing
}

template <typename T>
void clip_triangles_against_plane(std::vector<T> &vertices,
                                  std::vector<uint32_t> &local_in,
                                  std::vector<uint32_t> &local_out,
                                  const T *plane) {
  constexpr size_t vertex_stride = 3;
  std::swap(local_out, local_in);
  local_out.clear();
  for (size_t j = 0; j < local_in.size(); j += 3) {
    uint32_t a = local_in[j + 0];
    uint32_t b = local_in[j + 1];
    uint32_t c = local_in[j + 2];
    T da = clip_plane_dist(&vertices[vertex_stride * a], plane);
    T db = clip_plane_dist(&vertices[vertex_stride * b], plane);
    T dc = clip_plane_dist(&vertices[vertex_stride * c], plane);
    uint32_t bits = (da <= T(0) ? 1u : 0u) | (db <= T(0) ? 2u : 0u) |
                    (dc <= T(0) ? 4u : 0u);
    clip_triangle_bits(vertices, local_out, a, b, c, plane, bits);
  }
}

template <typename T>
std::vector<uint32_t> clipMesh(std::vector<T> &vertices,
                               const std::vector<uint32_t> &indices,
                               const T *planes, size_t plane_size) {
  std::vector<uint32_t> out_indices;
  std::vector<uint32_t> local_in;
  std::vector<uint32_t> local_out;

  for (size_t i = 0; i < indices.size(); i += 3) {
    // filling local_out since this will be swapped right away
    local_out.clear();
    local_out.insert(local_out.begin(), indices.begin() + i,
                     indices.begin() + i + 3);

    for (int p = 0; p < plane_size && !local_out.empty(); p += 4) {
      clip_triangles_against_plane(vertices, local_in, local_out, planes + p);
    }
    out_indices.insert(out_indices.end(), local_out.begin(), local_out.end());
  }

  return out_indices;
}

template <typename T>
uint32_t z_intersection_vertex(std::vector<T> &vertices, uint32_t a, uint32_t b,
                               T z) {
  const T *va = &vertices[3 * size_t(a)];
  const T *vb = &vertices[3 * size_t(b)];
  if (va[2] == z) {
    return a;
  }
  if (vb[2] == z) {
    return b;
  }
  T s = (z - va[2]) / (vb[2] - va[2]);
  std::array<T, 3> point{va[0] + s * (vb[0] - va[0]),
                         va[1] + s * (vb[1] - va[1]), z};
  uint32_t index = vertices.size() / 3;
  vertices.insert(vertices.end(), point.begin(), point.end());
  return index;
}

template <typename T>
std::vector<uint32_t> extract_z_contours(std::vector<T> &vertices,
                                         const std::vector<uint32_t> &indices,
                                         const std::vector<T> &z_slices) {
  if (indices.size() % 3 != 0) {
    throw std::invalid_argument(
        "Triangle indices must have a multiple of three entries");
  }
  if (!std::ranges::all_of(vertices,
                           [](T value) { return std::isfinite(value); }) ||
      !std::ranges::all_of(z_slices,
                           [](T value) { return std::isfinite(value); })) {
    throw std::invalid_argument("Vertices and slice heights must be finite");
  }
  if (!std::ranges::is_sorted(z_slices)) {
    throw std::invalid_argument("Slice heights must be sorted");
  }
  if (std::ranges::any_of(indices, [&](uint32_t index) {
        return index >= vertices.size() / 3;
      })) {
    throw std::invalid_argument("Triangle index is outside the vertex array");
  }

  std::vector<uint32_t> contours;
  auto Z = [&](uint32_t index) { return vertices[3 * size_t(index) + 2]; };
  for (size_t i = 0; i < indices.size(); i += 3) {
    uint32_t a = indices[i], b = indices[i + 1], c = indices[i + 2];
    bool flipped = false;
    // Sort corners by z, tracking whether that flips triangle orientation.
    if (Z(b) < Z(a)) {
      std::swap(b, a);
      flipped = !flipped;
    }
    if (Z(c) < Z(a)) {
      std::swap(c, a);
      flipped = !flipped;
    }
    if (Z(c) < Z(b)) {
      std::swap(c, b);
      flipped = !flipped;
    }
    auto level = std::lower_bound(z_slices.begin(), z_slices.end(), Z(a));
    for (; level != z_slices.end() && *level < Z(c); ++level) {
      auto first = *level < Z(b)
                       ? z_intersection_vertex(vertices, a, b, *level)
                       : z_intersection_vertex(vertices, b, c, *level);
      auto second = z_intersection_vertex(vertices, a, c, *level);
      if (vertices[3 * size_t(first)] == vertices[3 * size_t(second)] &&
          vertices[3 * size_t(first) + 1] == vertices[3 * size_t(second) + 1]) {
        continue;
      }
      if (!flipped) {
        std::swap(first, second);
      }
      contours.push_back(first);
      contours.push_back(second);
    }
  }
  return contours;
}

template <typename T>
std::tuple<std::array<T, 2>, std::array<T, 2>, std::array<T, 2>>
building_orientation(const std::vector<T> &vertices,
                     const std::vector<uint32_t> &rings, T extend = 2) {

  if (rings.empty()) {
    return std::make_tuple(std::array<T, 2>{}, std::array<T, 2>{},
                           std::array<T, 2>{});
  }

  std::vector<T> angles;
  angles.reserve(rings.size() / 2);

  for (size_t i = 0; i < rings.size(); i += 2) {
    const T *v0 = &vertices[3 * rings[i]];
    const T *v1 = &vertices[3 * rings[i + 1]];
    std::array<T, 2> dir = {v1[0] - v0[0], v1[1] - v0[1]};
    if (dir[0] < 0) {
      // flip 180 degrees if x<0
      dir[0] = -dir[0];
      dir[1] = -dir[1];
    }
    if (dir[1] < 0) {
      // rotate 90 degrees if y<0
      T tmp = dir[0];
      dir[0] = -dir[1];
      dir[1] = tmp;
    }
    // now the vector (or its orthogonal) is
    // in the is in the positive quadrant
    if (dir[0] + dir[1] < std::numeric_limits<T>::epsilon()) {
      continue;
    }

    T s = dir[0] / (dir[0] + dir[1]);

    angles.push_back(s);
  }

  T threshold = 0.01;
  std::ranges::sort(angles);
  size_t start = 0;
  size_t end = 0;
  size_t max_range = 0;
  T median = angles[0];
  while (end < angles.size()) {
    if (angles[end] - angles[start] < threshold) {
      end += 1;
    } else {
      start += 1;
    }
    if (max_range < end - start) {
      max_range = end - start;
      median = angles[std::midpoint(start, end)];
    }
  }
  T f = T(1) / std::sqrt(median * median + (1 - median) * (1 - median));

  std::array<T, 2> e1{median * f, (1 - median) * f};
  std::array<T, 2> e2{-e1[1], e1[0]};

  T e1_min = std::numeric_limits<T>::max();
  T e2_min = std::numeric_limits<T>::max();
  T e1_max = -std::numeric_limits<T>::max();
  T e2_max = -std::numeric_limits<T>::max();
  for (size_t ring_idx : rings) {
    const T *v = &vertices[3 * ring_idx];
    T x = dot2(v, e1.data());
    T y = dot2(v, e2.data());
    e1_min = std::min(e1_min, x);
    e2_min = std::min(e2_min, y);
    e1_max = std::max(e1_max, x);
    e2_max = std::max(e2_max, y);
  }

  e1_min -= extend;
  e2_min -= extend;
  e1_max += extend;
  e2_max += extend;

  std::array<T, 2> p{
      e1[0] * e1_min + e2[0] * e2_min,
      e1[1] * e1_min + e2[1] * e2_min,
  };

  e1[0] *= e1_max - e1_min;
  e1[1] *= e1_max - e1_min;
  e2[0] *= e2_max - e2_min;
  e2[1] *= e2_max - e2_min;

  return std::make_tuple(p, e1, e2);
}

// Bilinear patch corners plus the sample resolution shared by every z slice.
template <typename T> struct GridPatch {
  std::array<T, 2> a{};
  std::array<T, 2> b{};
  std::array<T, 2> c{};
  std::array<T, 2> d{};
  size_t N = 0;
  size_t M = 0;
  T N_inv = T(0);
  T M_inv = T(0);
};

template <typename T>
void append_grid_slice_vertices(std::vector<T> &vertices,
                                const GridPatch<T> &patch, T h) {
  for (size_t i = 0; i < patch.N; ++i) {
    for (size_t j = 0; j < patch.M; ++j) {
      T u = i * patch.N_inv;
      T v = j * patch.M_inv;
      vertices.push_back(patch.a[0] * (u * v) + patch.b[0] * ((1 - u) * v) +
                         patch.c[0] * (u * (1 - v)) +
                         patch.d[0] * ((1 - u) * (1 - v)));
      vertices.push_back(patch.a[1] * (u * v) + patch.b[1] * ((1 - u) * v) +
                         patch.c[1] * (u * (1 - v)) +
                         patch.d[1] * ((1 - u) * (1 - v)));
      vertices.push_back(h);
    }
  }
}

void append_grid_quad(std::vector<uint32_t> &indices, uint32_t i00,
                      uint32_t i01, uint32_t i10, uint32_t i11,
                      bool alternate) {
  if (alternate) {
    indices.push_back(i00);
    indices.push_back(i11);
    indices.push_back(i01);
    indices.push_back(i00);
    indices.push_back(i10);
    indices.push_back(i11);
    return;
  }
  indices.push_back(i00);
  indices.push_back(i10);
  indices.push_back(i01);
  indices.push_back(i10);
  indices.push_back(i11);
  indices.push_back(i01);
}

void append_grid_slice_indices(std::vector<uint32_t> &indices, size_t offset,
                               size_t N, size_t M) {
  for (size_t i = 0; i < N - 1; ++i) {
    for (size_t j = 0; j < M - 1; ++j) {
      uint32_t i00 = offset + i * M + j;
      uint32_t i01 = offset + i * M + j + 1;
      uint32_t i10 = offset + (i + 1) * M + j;
      uint32_t i11 = offset + (i + 1) * M + j + 1;
      append_grid_quad(indices, i00, i01, i10, i11, ((i + j) & 1u) != 0);
    }
  }
}

template <typename T>
std::tuple<std::vector<T>, std::vector<uint32_t>>
generate_grid_stack(const std::vector<T> &slices, std::array<T, 2> p,
                    std::array<T, 2> e1, std::array<T, 2> e2) {
  std::vector<T> vertices;
  std::vector<uint32_t> indices;

  T l1 = std::sqrt(dot2(e1.data(), e1.data()));
  T l2 = std::sqrt(dot2(e2.data(), e2.data()));

  GridPatch<T> patch;
  patch.a = {p[0], p[1]};
  patch.b = {p[0] + e1[0], p[1] + e1[1]};
  patch.c = {p[0] + e2[0], p[1] + e2[1]};
  patch.d = {p[0] + e1[0] + e2[0], p[1] + e1[1] + e2[1]};
  patch.N = std::max(size_t(l1 / 2), size_t(4));
  patch.M = std::max(size_t(l2 / 2), size_t(4));
  patch.N_inv = T(1) / (patch.N - 1);
  patch.M_inv = T(1) / (patch.M - 1);

  for (size_t k = 0; k < slices.size(); ++k) {
    T h = slices[k];
    size_t offset = vertices.size() / 3;
    append_grid_slice_vertices(vertices, patch, h);
    append_grid_slice_indices(indices, offset, patch.N, patch.M);
  }

  return std::make_tuple(vertices, indices);
}

template <typename T> T diffdot2(const T *a, const T *b, const T *c) {
  return (b[0] - a[0]) * (c[0] - a[0]) + (b[1] - a[1]) * (c[1] - a[1]);
}

using staircase_quad = std::array<uint32_t, 4>;

// Lexicographic vertex order, which puts vertices sharing exact x/y coordinates
// in consecutive, bottom-to-top runs so the vertex above another can be found
// with a single lookup.
template <typename T> class vertical_vertex_order {
public:
  static constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();

  explicit vertical_vertex_order(const std::vector<T> &vertices)
      : vertices_(vertices), sorted_(vertices.size() / 3),
        lut_(vertices.size() / 3) {
    std::iota(sorted_.begin(), sorted_.end(), 0);
    std::ranges::sort(sorted_, [&vertices](uint32_t a, uint32_t b) {
      auto iter_a = vertices.begin() + 3 * a;
      auto iter_b = vertices.begin() + 3 * b;
      return std::lexicographical_compare(iter_a, iter_a + 3, iter_b,
                                          iter_b + 3);
    });
    for (size_t i = 0; i < lut_.size(); ++i) {
      lut_[sorted_[i]] = i;
    }
  }

  uint32_t above(uint32_t i) const {
    size_t rank = lut_[i];
    if (rank + 1 >= sorted_.size()) {
      return NONE;
    }
    uint32_t j = sorted_[rank + 1];
    // A duplicate vertex shares all three coordinates and is not above i.
    bool same_column = vertices_[3 * j] == vertices_[3 * i] &&
                       vertices_[3 * j + 1] == vertices_[3 * i + 1];
    bool higher = vertices_[3 * j + 2] > vertices_[3 * i + 2];
    return same_column && higher ? j : NONE;
  }

private:
  const std::vector<T> &vertices_;
  std::vector<uint32_t> sorted_;
  std::vector<uint32_t> lut_;
};

// A quad is a staircase candidate when it lies below min_z and its corners form
// a rectangle (all four corner angles square within threshold).
template <typename T>
bool is_flat_rectangle(const std::vector<T> &vertices,
                       const staircase_quad &quad, T min_z) {
  const T threshold = T(0.00001);
  const T *v0 = &vertices[3 * quad[0]];
  const T *v1 = &vertices[3 * quad[1]];
  const T *v2 = &vertices[3 * quad[2]];
  if (const T *v3 = &vertices[3 * quad[3]];
      v0[2] < min_z && v1[2] < min_z && v2[2] < min_z && v3[2] < min_z &&
      std::abs(diffdot2(v0, v3, v1)) < threshold &&
      std::abs(diffdot2(v1, v0, v2)) < threshold &&
      std::abs(diffdot2(v2, v1, v3)) < threshold &&
      std::abs(diffdot2(v3, v2, v0)) < threshold) {
    return true;
  }
  return false;
}

// The quad stacked directly on top of `quad`, if it exists, is connected the
// same way and is within one storey height.
template <typename T, typename Edges>
bool next_stacked_quad(const std::vector<T> &vertices, const Edges &edges,
                       const vertical_vertex_order<T> &order,
                       const staircase_quad &quad, staircase_quad &next) {
  const T max_storey_height = T(3.1);
  next = {order.above(quad[0]), order.above(quad[1]), order.above(quad[2]),
          order.above(quad[3])};
  if (std::ranges::find(next, Edges::NONE) != next.end()) {
    return false;
  }
  if (next[1] != edges.left(next[0], next[2])) {
    return false;
  }
  if (next[3] != edges.right(next[0], next[2])) {
    return false;
  }
  return vertices[3 * next[0] + 2] - vertices[3 * quad[0] + 2] <=
         max_storey_height;
}

template <typename T, typename Edges>
int count_stacked_levels(const std::vector<T> &vertices, const Edges &edges,
                         const vertical_vertex_order<T> &order,
                         staircase_quad quad) {
  int levels = 0;
  staircase_quad next{};
  while (next_stacked_quad(vertices, edges, order, quad, next)) {
    quad = next;
    levels++;
  }
  return levels;
}

// Replace the stack of quads above `bottom` by a single set of side walls.
template <typename T, typename Edges>
void collapse_stacked_levels(const std::vector<T> &vertices, Edges &edges,
                             const vertical_vertex_order<T> &order,
                             staircase_quad quad) {
  edges.removeTriangle(quad[0], quad[1], quad[2]);
  edges.removeTriangle(quad[0], quad[2], quad[3]);

  staircase_quad next{};
  while (next_stacked_quad(vertices, edges, order, quad, next)) {
    edges.removeTriangle(next[0], next[1], next[2]);
    edges.removeTriangle(next[0], next[2], next[3]);

    edges.addTriangle(quad[0], quad[1], next[2]);
    edges.addTriangle(quad[0], next[2], next[3]);

    quad = next;
  }
}

template <typename T> T lowest_z(const std::vector<T> &vertices) {
  T min_z = std::numeric_limits<T>::max();
  for (size_t i = 2; i < vertices.size(); i += 3) {
    min_z = std::min(min_z, vertices[i]);
  }
  return min_z;
}

template <typename T>
std::vector<uint32_t>
add_staircase(const std::vector<T> &vertices,
              const std::vector<uint32_t> &indices,
              [[maybe_unused]] const std::vector<double> &slices) {
  vertical_vertex_order<T> order(vertices);

  using Edges_t = static_winged_edges<uint32_t>;
  Edges_t edges(indices);

  const T min_z = lowest_z(vertices) + 1;

  staircase_quad best{};
  int max_levels = 0;

  for (const auto [from, to, left, right] : edges) {
    if (left == Edges_t::NONE || right == Edges_t::NONE) {
      continue;
    }
    // rectangle made up by triangles (quad[0], quad[1], quad[2])
    // and (quad[3], quad[2], quad[1])
    staircase_quad quad{from, left, to, right};
    if (!is_flat_rectangle(vertices, quad, min_z)) {
      continue;
    }
    int levels = count_stacked_levels(vertices, edges, order, quad);
    if (levels > max_levels) {
      max_levels = levels;
      best = quad;
    }
  }

  if (max_levels > 0) {
    collapse_stacked_levels(vertices, edges, order, best);
  }

  return edges.toTriangles();
}

// Rotates around `pivot` to the last face before an open edge. On a mesh
// whose faces around `pivot` disagree in winding the rotation can come back
// to a vertex it already left and would then cycle for ever; a rotation that
// ends visits each vertex at most once, so `max_steps` (the index count, more
// than the vertices it can visit) bounds every walk that ends.
template <typename Edges>
uint32_t walk_leftmost_candidate(const Edges &edges, uint32_t pivot,
                                 uint32_t next, size_t max_steps) {
  uint32_t candidate = edges.left(pivot, next);
  for (size_t steps = 0; candidate != Edges::NONE; ++steps) {
    if (steps == max_steps) {
      throw std::invalid_argument(
          "extractEdges: the faces around vertex " + std::to_string(pivot) +
          " do not reach an open edge (inconsistent face winding)");
    }
    next = candidate;
    candidate = edges.left(pivot, next);
  }
  return next;
}

template <typename Edges>
void walk_boundary_loop(const Edges &edges, edge_set<uint32_t> &visited,
                        std::vector<uint32_t> &open, uint32_t from, uint32_t to,
                        size_t max_steps) {
  uint32_t pivot = from;
  uint32_t next = to;
  do {
    if (visited.contains(pivot, next)) {
      pybind11::print("loop");
      break;
    }
    visited.insert(pivot, next);
    open.push_back(pivot);
    open.push_back(next);

    std::swap(pivot, next);
    next = walk_leftmost_candidate(edges, pivot, next, max_steps);
    // Only stop once the full starting edge is reached again; matching a single
    // endpoint can cut the loop short.
  } while (!(pivot == from && next == to));
}

template <typename Edges>
void collect_open_edge_loop(const Edges &edges, edge_set<uint32_t> &visited,
                            std::vector<uint32_t> &open, uint32_t from,
                            uint32_t to, size_t max_steps) {
  if (edges.left(from, to) != Edges::NONE) {
    return;
  }
  if (visited.contains(from, to)) {
    return;
  }
  walk_boundary_loop(edges, visited, open, from, to, max_steps);
}

// The winged-edge table keeps one face on each side of an edge, so a third
// face on an edge overwrites a side and the boundary walk around that edge's
// vertices can cycle for ever. Such input is rejected before the walk.
void require_two_faces_per_edge(const std::vector<uint32_t> &indices) {
  std::unordered_map<uint64_t, uint32_t> faces_on_edge;
  faces_on_edge.reserve(indices.size());
  size_t overfull = 0;
  uint64_t first = 0;
  for (size_t i = 0; i + 2 < indices.size(); i += 3) {
    for (size_t j = 0; j < 3; ++j) {
      const uint32_t a = indices[i + j];
      const uint32_t b = indices[i + (j + 1) % 3];
      const uint64_t key =
          (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
      if (++faces_on_edge[key] != 3)
        continue;
      if (overfull == 0)
        first = key;
      ++overfull;
    }
  }
  if (overfull > 0) {
    throw std::invalid_argument(
        "extractEdges: non-manifold input: " + std::to_string(overfull) +
        " edge(s) shared by more than two faces, the first between vertices " +
        std::to_string(first >> 32) + " and " +
        std::to_string(first & 0xFFFFFFFFu) + " (" +
        std::to_string(faces_on_edge[first]) + " faces)");
  }
}

std::vector<uint32_t> extractEdges(const std::vector<uint32_t> &indices) {
  std::vector<uint32_t> open;

  require_two_faces_per_edge(indices);
  using edges_t = static_winged_edges<uint32_t>;
  edges_t edges(indices);
  edge_set<uint32_t> visited;
  for (size_t i = 0; i < indices.size(); i += 3) {
    for (size_t j = 0; j < 3; ++j) {
      uint32_t from = indices[i + j];
      uint32_t to = indices[i + (j + 1) % 3];
      collect_open_edge_loop(edges, visited, open, from, to, indices.size());
    }
  }

  return open;
}

template <typename T>
int corner_expansion_vector(T *dir, const std::vector<T> &vertices, uint32_t i,
                            uint32_t j, uint32_t k) {
  uint32_t vertex_stride = 3;
  const T *a = &vertices[vertex_stride * i];
  const T *b = &vertices[vertex_stride * j];
  const T *c = &vertices[vertex_stride * k];

  std::array<T, 2> e1 = {b[0] - a[0], b[1] - a[1]};
  std::array<T, 2> e2 = {c[0] - b[0], c[1] - b[1]};

  std::array<T, 2> n1 = {e1[1], -e1[0]};
  std::array<T, 2> n2 = {e2[1], -e2[0]};
  if (!(normalize2(n1.data()) && normalize2(n2.data()))) {
    return 0;
  }

  dir[0] = n1[0] + n2[0];
  dir[1] = n1[1] + n2[1];
  T dirscale = dot2(dir, n1.data());

  if (dirscale > T(0)) {
    dirscale = T(1) / dirscale;
    dir[0] *= dirscale;
    dir[1] *= dirscale;
    return 1;
  } else {
    return 0;
  }
}

template <typename T> bool scale_to_normal(T *dir, T *n) {
  T dirscale = dot2(dir, n);
  if (dirscale > T(0)) {
    dirscale = T(1) / dirscale;
    dir[0] *= dirscale;
    dir[1] *= dirscale;
    return true;
  } else {
    return false;
  }
}

template <typename T>
int corner_expansion_vectors(T *dir, const std::vector<T> &vertices, uint32_t i,
                             uint32_t j, uint32_t k) {
  uint32_t vertex_stride = 3;
  const T *a = &vertices[vertex_stride * i];
  const T *b = &vertices[vertex_stride * j];
  const T *c = &vertices[vertex_stride * k];

  std::array<T, 2> e1 = {b[0] - a[0], b[1] - a[1]};
  std::array<T, 2> e2 = {c[0] - b[0], c[1] - b[1]};
  if (!(normalize2(e1.data()) && normalize2(e2.data()))) {
    return 0;
  }

  std::array<T, 2> n1 = {e1[1], -e1[0]};
  std::array<T, 2> n2 = {e2[1], -e2[0]};

  if (dot2(n1.data(), e2.data()) < T(0) &&
      dot2(e1.data(), e2.data()) < T(0.01)) {
    std::array<T, 2> mid;
    mid[0] = n1[0] + n2[0];
    mid[1] = n1[1] + n2[1];
    normalize2(mid.data());

    dir[0] = n1[0] + mid[0];
    dir[1] = n1[1] + mid[1];
    dir[2] = n2[0] + mid[0];
    dir[3] = n2[1] + mid[1];
    scale_to_normal(dir, mid.data());
    scale_to_normal(dir + 2, mid.data());
    return 2;
  } else {
    dir[0] = n1[0] + n2[0];
    dir[1] = n1[1] + n2[1];
    if (scale_to_normal(dir, n1.data())) {
      return 1;
    } else {
      return 0;
    }
  }
}

template <typename T>
bool collinear2(const T *a, const T *b, const T *c, T threshold) {
  std::array<T, 2> v1 = {b[0] - a[0], b[1] - a[1]};
  std::array<T, 2> v2 = {c[0] - a[0], c[1] - a[1]};

  T cross = cross2(v1.data(), v2.data());
  return cross * cross <
         threshold * dot2(v1.data(), v1.data()) * dot2(v2.data(), v2.data());
}

template <typename T>
bool short_segment_distance2(const T *a, const T *b, const T *c, T threshold) {
  std::array<T, 2> v1 = {b[0] - a[0], b[1] - a[1]};
  std::array<T, 2> v2 = {c[0] - a[0], c[1] - a[1]};

  if (dot2(v1.data(), v2.data()) < 0) {
    return false;
  }

  T l1 = dot2(v1.data(), v1.data());
  T l2 = dot2(v2.data(), v2.data());
  T d = cross2(v1.data(), v2.data());
  return d * d < threshold * threshold * std::max(l1, l2);
}

template <typename T>
void collapseEdgesTreshold(std::vector<T> &vertices, T threshold) {
  const uint32_t vertex_stride = 3;
  size_t vertex_count = vertices.size() / vertex_stride;

  T *a = &vertices[vertex_stride * cyclic_dec(0, vertex_count)];
  size_t insert = 0;
  for (size_t i = 0; i < vertex_count; ++i) {
    size_t next = cyclic_inc(i, vertex_count);
    T *b = &vertices[vertex_stride * i];
    T *c = &vertices[vertex_stride * next];
    std::array<T, 2> diff = {c[0] - b[0], c[1] - b[1]};
    if (dot2(diff.data(), diff.data()) > threshold * threshold &&
        !short_segment_distance2(b, a, c, threshold)) {
      for (size_t k = 0; k < vertex_stride; ++k) {
        vertices[vertex_stride * insert + k] = vertices[vertex_stride * i + k];
      }
      a = &vertices[vertex_stride * insert];
      insert++;
    }
  }

  vertices.resize(vertex_stride * insert);
}

template <typename T>
void append_corner_expansions(std::vector<T> &expansion, std::vector<T> &dir,
                              const std::vector<T> &vertices, size_t i,
                              int count, const std::array<T, 4> &d) {
  constexpr uint32_t vertex_stride = 3;
  for (int k = 0; k < count; ++k) {
    expansion.push_back(vertices[vertex_stride * i + 0]);
    expansion.push_back(vertices[vertex_stride * i + 1]);
    expansion.push_back(vertices[vertex_stride * i + 2]);
    dir.push_back(d[2 * k + 0]);
    dir.push_back(d[2 * k + 1]);
  }
}

template <typename T>
void consider_vanish_offset(T &max_pos_offset, size_t &max_pos_edge,
                            size_t edge_index, const T *from_vertex,
                            const T *to_vertex, const T *from_dir,
                            const T *to_dir) {
  std::array<T, 2> diff = {to_dir[0] - from_dir[0], to_dir[1] - from_dir[1]};
  if (dot2(diff.data(), diff.data()) == 0) {
    return;
  }
  std::array<T, 2> e = {to_vertex[0] - from_vertex[0],
                        to_vertex[1] - from_vertex[1]};
  T rate = dot2(e.data(), diff.data());
  if (!(rate < 0)) {
    return;
  }
  T vanish = -dot2(e.data(), e.data()) / rate;
  if (!(vanish < max_pos_offset)) {
    return;
  }
  max_pos_offset = vanish;
  max_pos_edge = edge_index;
}

template <typename T> T expandLoop(std::vector<T> &vertices, T offset) {
  const uint32_t vertex_stride = 3;

  // remove edges with zero length
  collapseEdgesTreshold(vertices, T(0.001));

  std::vector<T> dir;
  std::vector<T> expansion;
  while (offset > 0) {
    size_t vertex_count = vertices.size() / vertex_stride;

    dir.clear();
    expansion.clear();

    // calculate all expansion vectors
    for (size_t i = 0; i < vertex_count; ++i) {
      size_t prev = cyclic_dec(i, vertex_count);
      size_t next = cyclic_inc(i, vertex_count);
      std::array<T, 4> d = {T(0), T(0), T(0), T(0)};
      // for acute angles this can return multiples
      int count = corner_expansion_vectors(d.data(), vertices, prev, i, next);
      append_corner_expansions(expansion, dir, vertices, i, count, d);
    }

    T max_pos_offset = std::numeric_limits<T>::max();
    size_t max_pos_edge = 0;

    size_t expansion_count = expansion.size() / vertex_stride;
    // for each edge calculate the vanishing offset
    for (size_t i = 0; i < expansion_count; ++i) {
      size_t next = cyclic_inc(i, expansion_count);
      consider_vanish_offset(
          max_pos_offset, max_pos_edge, i, &expansion[vertex_stride * i],
          &expansion[vertex_stride * next], &dir[2 * i], &dir[2 * next]);
    }

    // figure out how far we can advance before
    // we either reach the requested expansion
    // or an edge vanishes
    T advance = std::min(offset, max_pos_offset);

    // advance that much
    for (size_t i = 0; i < expansion_count; ++i) {
      T *v = &expansion[vertex_stride * i];
      v[0] += advance * dir[2 * i + 0];
      v[1] += advance * dir[2 * i + 1];
    }

    vertices = expansion;

    if (offset < max_pos_offset) {
      offset = 0;
      return 0;
    }
    offset -= max_pos_offset;
    collapseEdgesTreshold(vertices, T(0.001));
  }
  return 0;
}

template <typename T>
std::vector<uint32_t> expandEdges(std::vector<T> &vertices,
                                  const std::vector<uint32_t> &indices,
                                  T amount) {
  uint32_t vertex_stride = 3;

  std::vector<uint32_t> out;

  std::vector<T> loop;
  for (size_t i = 0; i < indices.size(); i += 2) {
    uint32_t idx = indices[i];
    loop.push_back(vertices[vertex_stride * idx + 0]);
    loop.push_back(vertices[vertex_stride * idx + 1]);
    loop.push_back(vertices[vertex_stride * idx + 2]);

    // Keep accumulating until the next edge does not continue this loop.
    if (i + 2 < indices.size() && indices[i + 1] == indices[i + 2]) {
      continue;
    }

    T ex = amount;
    while (ex > 0) {
      ex = expandLoop(loop, ex);

      size_t offset = vertices.size() / 3;
      size_t loop_vertices = loop.size() / 3;

      vertices.insert(vertices.end(), loop.begin(), loop.end());
      for (size_t k = 0; k < loop_vertices; ++k) {
        out.push_back(offset + k);
        out.push_back(offset + (k + 1) % loop_vertices);
      }
    }

    loop.clear();
  }
  return out;
}

template <typename T>
std::vector<uint32_t> simplifyEdges(const std::vector<T> &vertices,
                                    const std::vector<uint32_t> &indices) {
  size_t vertex_stride = 3;
  uint32_t from = indices[0];
  uint32_t to = indices[1];

  std::vector<uint32_t> out;
  for (size_t i = 2; i < indices.size(); i += 2) {
    uint32_t next = indices[i + 1];

    if (to == indices[i] &&
        collinear2(&vertices[vertex_stride * from],
                   &vertices[vertex_stride * to],
                   &vertices[vertex_stride * next], T(0.00001))) {
      to = next;
    } else {
      out.push_back(from);
      out.push_back(to);

      from = indices[i + 0];
      to = indices[i + 1];
    }
  }
  out.push_back(from);
  out.push_back(to);

  return out;
}

using cut_edge_t = std::tuple<uint32_t, uint32_t>;

struct cut_edge_hash {
  size_t operator()(const cut_edge_t &e) const {
    const uint64_t C = UINT64_C(0xA9C7126E7144B399);
    uint64_t h = triangle_index_ordered(std::get<0>(e), std::get<1>(e));
    return size_t(C * h);
  }
};

using cut_edge_set = std::unordered_set<cut_edge_t, cut_edge_hash>;

// Records a cut edge; when the cut runs through an edge that is already part of
// the boundary, that edge is replaced by its two halves.
template <typename Mesh>
void track_cut_edge(cut_edge_set &edges, uint32_t from, uint32_t to,
                    uint32_t left, uint32_t right) {
  edges.insert(cut_edge_t{from, to});
  if (left == Mesh::NONE || right == Mesh::NONE) {
    return;
  }
  if (auto iter = edges.find(cut_edge_t{left, right}); iter != edges.end()) {
    edges.erase(iter);
    edges.insert(cut_edge_t{left, to});
    edges.insert(cut_edge_t{to, right});
  }
  if (auto iter = edges.find(cut_edge_t{right, left}); iter != edges.end()) {
    edges.erase(iter);
    edges.insert(cut_edge_t{right, to});
    edges.insert(cut_edge_t{to, left});
  }
}

template <typename T>
std::vector<uint32_t> collect_cut_starts(const std::vector<T> &vertices,
                                         const std::vector<uint32_t> &cuts,
                                         uint32_t none) {
  std::vector<uint32_t> cut_end(vertices.size() / 3, none);
  std::vector<uint32_t> start_vertices;
  for (size_t i = 0; i < cuts.size(); i += 2) {
    if (cut_end[cuts[i]] == none) {
      start_vertices.push_back(cuts[i]);
      cut_end[cuts[i]] = cuts[i + 1];
    }
  }

  // lexicographical sort avoids some edge cases
  std::ranges::sort(start_vertices, [&vertices](uint32_t a, uint32_t b) {
    return (vertices[3 * a] == vertices[3 * b] &&
            vertices[3 * a + 1] < vertices[3 * b + 1]) ||
           vertices[3 * a] < vertices[3 * b];
  });
  return start_vertices;
}

template <typename Mesh>
void apply_cuts(Mesh &mesh, const std::vector<uint32_t> &cuts,
                cut_edge_set &edges, std::vector<uint32_t> &inside) {
  auto forward = [&edges](uint32_t from, uint32_t to, uint32_t left,
                          uint32_t right) {
    track_cut_edge<Mesh>(edges, from, to, left, right);
  };
  auto reverse = [&edges](uint32_t from, uint32_t to, uint32_t left,
                          uint32_t right) {
    track_cut_edge<Mesh>(edges, to, from, right, left);
  };

  for (size_t i = 0; i < cuts.size(); i += 2) {
    bool cut_done = true;
    if (mesh.connected(cuts[i])) {
      cut_done = mesh.cut_new(cuts[i], cuts[i + 1], forward);
    } else if (mesh.connected(cuts[i + 1])) {
      cut_done = mesh.cut_new(cuts[i + 1], cuts[i], reverse);
      if (!cut_done) {
        pybind11::print("failed cut reverse");
      }
    } else {
      pybind11::print("disconnected cut");
    }
    if (!cut_done) {
      inside.push_back(cuts[i]);
      inside.push_back(cuts[i + 1]);
      inside.push_back(0);
    }
  }
}

void push_flipped_edge(cut_edge_set &edges, std::vector<cut_edge_t> &open_set,
                       uint32_t from, uint32_t to) {
  if (edges.contains(cut_edge_t{from, to})) {
    return;
  }
  cut_edge_t flipped{to, from};
  edges.insert(flipped);
  open_set.push_back(flipped);
}

// Remove all triangles enclosed by the cut boundary via a flood fill.
template <typename Mesh>
void remove_inside_triangles(Mesh &mesh, cut_edge_set &edges,
                             std::vector<uint32_t> &inside) {
  std::vector<cut_edge_t> open_set(edges.begin(), edges.end());
  while (!open_set.empty()) {
    auto [e_from, e_to] = open_set.back();
    open_set.pop_back();
    uint32_t r = mesh.getRight(e_from, e_to);
    if (r == Mesh::NONE) {
      continue;
    }

    push_flipped_edge(edges, open_set, e_to, r);
    push_flipped_edge(edges, open_set, r, e_from);

    mesh.removeTriangle(e_from, e_to, r);
    inside.push_back(e_from);
    inside.push_back(e_to);
    inside.push_back(r);
  }
}

template <typename T>
std::vector<uint32_t> cutLines(std::vector<T> &vertices,
                               std::vector<uint32_t> &indices,
                               const std::vector<uint32_t> &cuts) {
  using mesh_t = CutMesh<T, uint32_t>;

  std::vector<uint32_t> start_vertices =
      collect_cut_starts(vertices, cuts, mesh_t::NONE);
  addVertices(vertices, indices, start_vertices);

  mesh_t mesh(vertices, indices);

  std::vector<uint32_t> inside;
  cut_edge_set edges;
  apply_cuts(mesh, cuts, edges, inside);
  remove_inside_triangles(mesh, edges, inside);

  vertices = mesh.getVertices();
  indices = mesh.toTriangles();

  return inside;
}

bool check_dense(const pybind11::buffer_info &info) {
  int current = info.itemsize;
  for (int i = info.ndim - 1; i >= 0; --i) {
    if (info.strides[i] != current) {
      return false;
    }
    current *= info.shape[i];
  }
  return true;
}

template <typename T> T load_buffer_item(const char *address) {
  T value;
  std::memcpy(&value, address, sizeof(T));
  return value;
}

template <typename T>
void copy_strided_1d(std::vector<T> &result,
                     const pybind11::buffer_info &info) {
  auto base = static_cast<const char *>(info.ptr);
  size_t insert = 0;
  for (ssize_t i = 0; i < info.shape[0]; ++i) {
    result[insert++] = load_buffer_item<T>(base + info.strides[0] * i);
  }
}

template <typename T>
void copy_strided_2d(std::vector<T> &result,
                     const pybind11::buffer_info &info) {
  auto base = static_cast<const char *>(info.ptr);
  size_t insert = 0;
  for (ssize_t i = 0; i < info.shape[0]; ++i) {
    for (ssize_t j = 0; j < info.shape[1]; ++j) {
      result[insert++] =
          load_buffer_item<T>(base + info.strides[0] * i + info.strides[1] * j);
    }
  }
}

template <typename T> std::vector<T> as_vector(const pybind11::buffer &buf) {
  pybind11::buffer_info info = buf.request();
  if (info.format != pybind11::format_descriptor<T>::format()) {
    throw std::invalid_argument("incompatible format");
  }

  if (info.ndim > 2) {
    throw std::invalid_argument("ndim>2");
  }

  if (check_dense(info)) {
    std::vector<T> result(info.size);
    std::memcpy(result.data(), info.ptr,
                static_cast<size_t>(info.size) * sizeof(T));
    return result;
  }

  ssize_t count = 1;
  for (auto s : info.shape) {
    count *= s;
  }
  std::vector<T> result(static_cast<size_t>(count));
  if (info.ndim == 2) {
    copy_strided_2d(result, info);
  } else if (info.ndim == 1) {
    copy_strided_1d(result, info);
  }
  return result;
}

template <typename T, size_t I>
std::array<T, I> as_array(const pybind11::buffer &buf) {
  pybind11::buffer_info info = buf.request();
  if (info.format != pybind11::format_descriptor<T>::format()) {
    throw std::invalid_argument("incompatible format");
  }

  if (info.size != static_cast<ssize_t>(I)) {
    throw std::invalid_argument("incompatible size");
  }

  std::array<T, I> result{};
  if (check_dense(info)) {
    std::memcpy(result.data(), info.ptr, I * sizeof(T));
    return result;
  }

  if (info.ndim != 1) {
    throw std::invalid_argument("require dense array");
  }

  auto base = static_cast<const char *>(info.ptr);
  for (size_t i = 0; i < I; ++i) {
    result[i] =
        load_buffer_item<T>(base + info.strides[0] * static_cast<ssize_t>(i));
  }
  return result;
}

PYBIND11_MODULE(tessellation_tools, m) {
  m.doc() = "tessellation tools";

  m.def(
      "tessellateMesh",
      [](pybind11::buffer in_vertices, pybind11::buffer in_indices,
         double threshold) {
        pybind11::buffer_info vertices_info = in_vertices.request();

        std::vector<uint32_t> indices = as_vector<uint32_t>(in_indices);
        std::vector<double> vertices = as_vector<double>(in_vertices);

        tessellateMesh(vertices, indices, threshold);

        pybind11::array out_vertices = pybind11::array_t<double>(
            std::vector<pybind11::ssize_t>{ssize_t(vertices.size() / 3), 3},
            vertices.data());
        return std::make_tuple(
            out_vertices,
            pybind11::array_t<uint32_t>(indices.size(), indices.data()));
      },
      "Split longest edge in the mesh until all edges are shorter than "
      "threshold");

  m.def(
      "cutLines",
      [](pybind11::buffer in_vertices, pybind11::buffer in_indices,
         pybind11::buffer in_cuts) {
        pybind11::buffer_info vertices_info = in_vertices.request();

        std::vector<uint32_t> indices = as_vector<uint32_t>(in_indices);

        std::vector<double> vertices = as_vector<double>(in_vertices);
        std::vector<uint32_t> cuts = as_vector<uint32_t>(in_cuts);

        auto inside = cutLines(vertices, indices, cuts);

        pybind11::array out_vertices = pybind11::array_t<double>(
            std::vector<pybind11::ssize_t>{ssize_t(vertices.size() / 3), 3},
            vertices.data());
        return std::make_tuple(
            out_vertices,
            pybind11::array_t<uint32_t>(indices.size(), indices.data()),
            pybind11::array_t<uint32_t>(inside.size(), inside.data()));
      },
      "Split longest edge in the mesh until all edges are shorter than "
      "threshold");

  m.def(
      "simplifyEdges",
      [](pybind11::buffer in_vertices, pybind11::buffer in_indices) {
        pybind11::buffer_info vertices_info = in_vertices.request();

        std::vector<uint32_t> indices = as_vector<uint32_t>(in_indices);

        std::vector<double> vertices = as_vector<double>(in_vertices);

        simplifyEdges(vertices, indices);

        pybind11::array out_vertices = pybind11::array_t<double>(
            std::vector<pybind11::ssize_t>{ssize_t(vertices.size() / 3), 3},
            vertices.data());
        return std::make_tuple(
            out_vertices,
            pybind11::array_t<uint32_t>(indices.size(), indices.data()));
      },
      "Attempt to merge collinear edges");

  m.def(
      "cutFootprints",
      [](pybind11::buffer terrain_vertices, pybind11::buffer terrain_indices,
         pybind11::buffer footprint_vertices,
         pybind11::buffer footprint_indices) {
        std::vector<double> tv = as_vector<double>(terrain_vertices);
        std::vector<uint32_t> ti = as_vector<uint32_t>(terrain_indices);
        std::vector<double> fv = as_vector<double>(footprint_vertices);
        std::vector<uint32_t> fi = as_vector<uint32_t>(footprint_indices);

        auto out_indices = cutFootprints(
            mesh_arrays<double>{tv.data(), tv.size(), ti.data(), ti.size()},
            mesh_arrays<double>{fv.data(), fv.size(), fi.data(), fi.size()});

        return pybind11::array_t<uint32_t>(out_indices.size(),
                                           out_indices.data());
      },
      "Remove triangles in the terrain mesh if they overlap the footprint mesh "
      "in a 2d projection along z.");

  m.def(
      "clipMesh",
      [](pybind11::buffer in_vertices, pybind11::buffer in_indices,
         pybind11::buffer in_plane) {
        std::vector<double> vertices = as_vector<double>(in_vertices);
        std::vector<uint32_t> indices = as_vector<uint32_t>(in_indices);
        std::vector<double> plane = as_vector<double>(in_plane);

        auto out_indices =
            clipMesh(vertices, indices, plane.data(), plane.size());
        return std::make_tuple(
            pybind11::array_t<double>(
                std::vector<pybind11::ssize_t>{ssize_t(vertices.size() / 3), 3},
                vertices.data()),
            pybind11::array_t<uint32_t>(out_indices.size(),
                                        out_indices.data()));
      },
      "Remove triangles in the terrain mesh if they overlap the footprint mesh "
      "in a 2d projection along z.");

  m.def(
      "extract_z_contours",
      [](pybind11::buffer in_vertices, pybind11::buffer in_indices,
         pybind11::buffer in_slices) {
        auto vertices_info = in_vertices.request();
        if (vertices_info.ndim != 2 || vertices_info.shape[1] != 3) {
          throw std::invalid_argument("Vertices must have shape (N, 3)");
        }
        if (in_indices.request().ndim != 1 || in_slices.request().ndim != 1) {
          throw std::invalid_argument(
              "Triangle indices and slice heights must be one-dimensional");
        }
        auto vertices = as_vector<double>(in_vertices);
        auto contours =
            extract_z_contours(vertices, as_vector<uint32_t>(in_indices),
                               as_vector<double>(in_slices));
        return std::make_tuple(
            pybind11::array_t<double>(
                std::vector<pybind11::ssize_t>{ssize_t(vertices.size() / 3), 3},
                vertices.data()),
            pybind11::array_t<uint32_t>(contours.size(), contours.data()));
      },
      "Extract horizontal contours as vertices and ordered endpoint indices; "
      "preserve source vertex numbering without triangulation");

  m.def(
      "building_orientation",
      [](pybind11::buffer in_vertices, pybind11::buffer in_rings) {
        std::vector<double> vertices = as_vector<double>(in_vertices);
        std::vector<uint32_t> rings = as_vector<uint32_t>(in_rings);

        auto [p, e1, e2] = building_orientation(vertices, rings);
        return std::make_tuple(
            pybind11::array_t<double>(
                std::vector<pybind11::ssize_t>{ssize_t(p.size())}, p.data()),
            pybind11::array_t<double>(
                std::vector<pybind11::ssize_t>{ssize_t(e1.size())}, e1.data()),
            pybind11::array_t<double>(
                std::vector<pybind11::ssize_t>{ssize_t(e2.size())}, e2.data()));
      },
      "Guess main orientation of building");

  m.def(
      "generate_grid_stack",
      [](pybind11::buffer in_slices, pybind11::buffer in_p,
         pybind11::buffer in_e1, pybind11::buffer in_e2) {
        std::vector<double> slices = as_vector<double>(in_slices);
        std::array<double, 2> p = as_array<double, 2>(in_p);
        std::array<double, 2> e1 = as_array<double, 2>(in_e1);
        std::array<double, 2> e2 = as_array<double, 2>(in_e2);

        auto [out_vertices, out_indices] =
            generate_grid_stack(slices, p, e1, e2);
        return std::make_tuple(pybind11::array_t<double>(
                                   std::vector<pybind11::ssize_t>{
                                       ssize_t(out_vertices.size() / 3), 3},
                                   out_vertices.data()),
                               pybind11::array_t<uint32_t>(out_indices.size(),
                                                           out_indices.data()));
      },
      "Generate tessellated planes based on the z levels and spanning vectors");

  m.def(
      "add_staircase",
      [](pybind11::buffer in_vertices, pybind11::buffer in_indices,
         pybind11::buffer in_slices) {
        std::vector<double> vertices = as_vector<double>(in_vertices);
        std::vector<uint32_t> indices = as_vector<uint32_t>(in_indices);
        std::vector<double> slices = as_vector<double>(in_slices);

        auto out_indices = add_staircase(vertices, indices, slices);
        return pybind11::array_t<uint32_t>(out_indices.size(),
                                           out_indices.data());
      },
      "Insert tallest possible staircase");

  m.def(
      "extractEdges",
      [](pybind11::buffer in_indices) {
        std::vector<uint32_t> indices = as_vector<uint32_t>(in_indices);
        auto out_indices = extractEdges(indices);
        return pybind11::array_t<uint32_t>(out_indices.size(),
                                           out_indices.data());
      },
      "grab open edges from mesh");

  m.def(
      "expandEdges",
      [](pybind11::buffer in_vertices, pybind11::buffer in_indices,
         double amount) {
        std::vector<uint32_t> indices = as_vector<uint32_t>(in_indices);
        std::vector<double> vertices = as_vector<double>(in_vertices);
        auto out_indices = expandEdges(vertices, indices, amount);
        return std::make_tuple(
            pybind11::array_t<double>(
                std::vector<pybind11::ssize_t>{ssize_t(vertices.size() / 3), 3},
                vertices.data()),
            pybind11::array_t<uint32_t>(out_indices.size(),
                                        out_indices.data()));
      },
      "offset edges");

  m.def(
      "guessFootprint",
      [](pybind11::buffer in_vertices, pybind11::buffer in_indices) {
        std::vector<uint32_t> indices = as_vector<uint32_t>(in_indices);
        std::vector<double> vertices = as_vector<double>(in_vertices);
        auto out_indices = guessFootprint(vertices, indices);
        return pybind11::array_t<uint32_t>(out_indices.size(),
                                           out_indices.data());
      },
      "grab open edges from mesh");
}

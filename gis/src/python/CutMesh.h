/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CUT_MESH_H
#define CUT_MESH_H

#include "winged_edge.h"

#include <numeric>
#include <algorithm>
#include <vector>
#include <queue>
#include <unordered_map>

#include <array>
#include <iostream>
#include <iomanip>

template <typename T, typename I = unsigned int> class CutMesh {
  using index_t = I;
  using coord_t = T;

  std::vector<coord_t> vertices;
  std::vector<index_t> visited;
  index_t op_index;
  vertex_map<index_t> vertexEdges;
  static_winged_edges<index_t> wingedEdges;

public:
  static const index_t NONE = static_winged_edges<index_t>::NONE;
  static const index_t FOLLOW = NONE - 1;
  bool accept(index_t value, index_t to) const {
    return value == to || value == FOLLOW;
  }

  void splitEdge(index_t from, index_t to, index_t split) {
    auto l = wingedEdges.left(from, to);
    auto r = wingedEdges.right(from, to);
    vertexEdges.splitEdge(from, to, split);
    if (l != NONE) {
      vertexEdges.addEdge(split, l);
    }
    if (r != NONE) {
      vertexEdges.addEdge(split, r);
    }
    wingedEdges.splitEdge(from, to, split);
  }
  void splitTriangle(index_t a, index_t b, index_t c, index_t split) {
    wingedEdges.splitTriangle(a, b, c, split);
    vertexEdges.addEdge(a, split);
    vertexEdges.addEdge(b, split);
    vertexEdges.addEdge(c, split);
  }
  bool removeTriangle(index_t a, index_t b, index_t c) {
    return wingedEdges.removeTriangle(a, b, c);
  }
  typename vertex_map<index_t>::iterator vertex_start(index_t i) {
    return vertexEdges.start(i);
  }
  bool connected(index_t i) { return vertexEdges.connected(i); }
  index_t getRight(index_t i, index_t j) const {
    return wingedEdges.right(i, j);
  }
  index_t getLeft(index_t i, index_t j) const { return wingedEdges.left(i, j); }
  index_t getOpposing(index_t i, index_t j, index_t k) const {
    return wingedEdges.opposing(i, j, k);
  }

  std::vector<index_t> toTriangles() { return wingedEdges.toTriangles(); }

  const std::vector<coord_t> &getVertices() const { return vertices; }

  coord_t dist(index_t a, index_t b) {
    coord_t d = 0;
    for (int i = 0; i < 3; ++i) {
      coord_t x = vertices[3 * a + i] - vertices[3 * b + i];
      d += x * x;
    }
    return std::sqrt(d);
  }
  coord_t dist(index_t a, const coord_t *b) {
    coord_t d = 0;
    for (int i = 0; i < 3; ++i) {
      coord_t x = vertices[3 * a + i] - b[i];
      d += x * x;
    }
    return std::sqrt(d);
  }
  coord_t absmax_dist(const coord_t *a, const coord_t *b) {
    coord_t d = 0;
    for (int i = 0; i < 3; ++i) {
      d = std::max(d, std::abs(a[i] - b[i]));
    }
    return d;
  }
  coord_t dot2(const coord_t *a, const coord_t *b) {
    return a[0] * b[0] + a[1] * b[1];
  }
  coord_t dot3(const coord_t *a, const coord_t *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  coord_t cross2(const coord_t *a, const coord_t *b) {
    return a[0] * b[1] - a[1] * b[0];
  }
  coord_t *cross(coord_t *dst, const coord_t *a, const coord_t *b) {
    dst[0] = a[1] * b[2] - a[2] * b[1];
    dst[1] = a[2] * b[0] - a[0] * b[2];
    dst[2] = a[0] * b[1] - a[1] * b[0];
    return dst;
  }

  void plane_axis(coord_t *axis, index_t from, index_t to) {
    std::array<coord_t, 3> dir = {vertices[3 * to + 0] - vertices[3 * from + 0],
                                  vertices[3 * to + 1] - vertices[3 * from + 1],
                                  vertices[3 * to + 2] -
                                      vertices[3 * from + 2]};
    std::array<coord_t, 3> up = {coord_t(0.0), coord_t(0.0), coord_t(1.0)};
    cross(axis, up.data(), dir.data());
  }

  coord_t plane_dist(const coord_t *axis, index_t from, index_t to,
                     index_t idx) {
    std::array<coord_t, 3> v1 = {vertices[3 * idx + 0] - vertices[3 * from + 0],
                                 vertices[3 * idx + 1] - vertices[3 * from + 1],
                                 vertices[3 * idx + 2] -
                                     vertices[3 * from + 2]};
    std::array<coord_t, 3> v2 = {vertices[3 * idx + 0] - vertices[3 * to + 0],
                                 vertices[3 * idx + 1] - vertices[3 * to + 1],
                                 vertices[3 * idx + 2] - vertices[3 * to + 2]};
    coord_t d1 = dot3(axis, v1.data());
    coord_t d2 = dot3(axis, v2.data());
    return std::abs(d1) < std::abs(d2) ? d1 : d2;
  }

  void proportional_lerp(coord_t *p, coord_t low, coord_t high, index_t v1,
                         index_t v2) {
    if (high < -low) {
      coord_t s = high / (high - low);
      p[0] = vertices[3 * v2 + 0] +
             s * (vertices[3 * v1 + 0] - vertices[3 * v2 + 0]);
      p[1] = vertices[3 * v2 + 1] +
             s * (vertices[3 * v1 + 1] - vertices[3 * v2 + 1]);
      p[2] = vertices[3 * v2 + 2] +
             s * (vertices[3 * v1 + 2] - vertices[3 * v2 + 2]);
    } else {
      coord_t s = -low / (high - low);
      p[0] = vertices[3 * v1 + 0] +
             s * (vertices[3 * v2 + 0] - vertices[3 * v1 + 0]);
      p[1] = vertices[3 * v1 + 1] +
             s * (vertices[3 * v2 + 1] - vertices[3 * v1 + 1]);
      p[2] = vertices[3 * v1 + 2] +
             s * (vertices[3 * v2 + 2] - vertices[3 * v1 + 2]);
    }
  }

  CutMesh(const std::vector<coord_t> &in_vertices,
          const std::vector<index_t> &in_indices)
      : vertices(in_vertices), op_index(0), wingedEdges(in_indices) {
    visited.resize(vertices.size() / 3, 0);

    for (size_t i = 0; i < in_indices.size(); i += 3) {
      index_t a = in_indices[i + 0];
      index_t b = in_indices[i + 1];
      index_t c = in_indices[i + 2];
      vertexEdges.addEdge(a, b);
      vertexEdges.addEdge(b, c);
      vertexEdges.addEdge(c, a);
    }
  }

  bool visit(index_t i) {
    if (visited[i] == op_index) {
      return true;
    }
    visited[i] = op_index;
    return false;
  }

  index_t addVertex(const coord_t *v) {
    index_t idx = vertices.size() / 3;
    vertices.push_back(v[0]);
    vertices.push_back(v[1]);
    vertices.push_back(v[2]);
    visited.push_back(0);
    return idx;
  }

  index_t matching_step_endpoint(index_t low, index_t high,
                                 const coord_t *step) const {
    if (vertices[3 * low + 0] == step[0] && vertices[3 * low + 1] == step[1]) {
      return low;
    }
    if (vertices[3 * high + 0] == step[0] &&
        vertices[3 * high + 1] == step[1]) {
      return high;
    }
    return NONE;
  }

  index_t search_forward(const coord_t *axis, index_t from, index_t to,
                         index_t cur, index_t low, index_t high) {
    coord_t distlow = plane_dist(axis, from, to, low);
    coord_t disthigh = plane_dist(axis, from, to, high);

    for (int i = 0; i < 10000; ++i) {
      // get vertex at other side of this edge
      index_t mid = getOpposing(low, high, cur);

      std::array<coord_t, 3> step;
      proportional_lerp(step.data(), distlow, disthigh, low, high);

      // either of these means after interpolation we hit a preexisting point
      // this happens rarely but is a numerically important edge case
      index_t endpoint = matching_step_endpoint(low, high, step.data());
      if (endpoint != NONE) {
        return endpoint;
      }

      if (mid == NONE) {
        return dist(to, step.data()) < dist(to, from) ? FOLLOW : NONE;
      }

      // setup next step
      if (mid == to) {
        return mid;
      }

      coord_t distmid = plane_dist(axis, from, to, mid);

      if (distmid < 0) {
        cur = low;
        low = mid;
        distlow = distmid;
      } else if (distmid > 0) {
        cur = high;
        high = mid;
        disthigh = distmid;
      } else if (distmid == 0) {
        return mid;
      }
    }
    std::cerr << "search timeout" << std::endl;
    return NONE;
  }

  template <typename F>
  index_t split_forward(const coord_t *axis, index_t from, index_t to,
                        index_t cur, index_t low, index_t high, F f) {
    coord_t distlow = plane_dist(axis, from, to, low);
    coord_t disthigh = plane_dist(axis, from, to, high);

    for (;;) {
      // get vertex at other side of this edge
      index_t mid = getOpposing(low, high, cur);

      std::array<coord_t, 3> step;
      proportional_lerp(step.data(), distlow, disthigh, low, high);

      // either of these means after interpolation we hit a preexisting point
      // this happens rarely but is a numerically important edge case
      index_t endpoint = matching_step_endpoint(low, high, step.data());
      if (endpoint != NONE) {
        f(cur, endpoint, NONE, NONE);
        return endpoint;
      }
      // insert the new vertex
      index_t split = addVertex(step.data());

      // and split
      splitEdge(low, high, split);
      f(cur, split, low, high);
      cur = split;

      // setup next step
      if (mid == to) {
        f(cur, mid, NONE, NONE);
        return mid;
      }
      if (mid == NONE) {
        return NONE;
      }
      coord_t distmid = plane_dist(axis, from, to, mid);

      if (distmid < 0) {
        low = mid;
        distlow = distmid;
      } else if (distmid > 0) {
        high = mid;
        disthigh = distmid;
      } else if (distmid == 0) {
        f(cur, mid, NONE, NONE);
        return mid;
      }
    }
  }

  void
  insert_cut_candidate(std::vector<std::tuple<coord_t, index_t>> &candidates,
                       coord_t advance, index_t left) const {
    auto iter = candidates.begin();
    while (iter != candidates.end() && std::get<0>(*iter) > advance)
      ++iter;
    candidates.insert(iter, std::make_tuple(advance, left));
  }

  bool crosses_cut_plane(coord_t first, coord_t second) const {
    return (first < 0 && second > 0) || (first > 0 && second < 0);
  }

  std::vector<std::tuple<coord_t, index_t>>
  gather_cut_candidates(const coord_t *axis, index_t from, index_t to,
                        index_t cur) {
    std::vector<std::tuple<coord_t, index_t>> candidates;
    std::array<coord_t, 3> dir = {vertices[3 * to + 0] - vertices[3 * from + 0],
                                  vertices[3 * to + 1] - vertices[3 * from + 1],
                                  vertices[3 * to + 2] -
                                      vertices[3 * from + 2]};

    for (auto i = vertex_start(cur); i; ++i) {
      index_t left = *i;
      if (left == to) {
        candidates.clear();
        candidates.emplace_back(0, left);
        break;
      }

      coord_t advance = -std::numeric_limits<coord_t>::max();
      coord_t distleft = plane_dist(axis, from, to, left);

      if (distleft == 0) {
        advance = dot3(dir.data(), &vertices[3 * left]);
        insert_cut_candidate(candidates, advance, left);
        continue;
      }

      index_t right = getRight(cur, left);
      if (right == NONE) {
        continue;
      }
      if (right == to) {
        candidates.clear();
        candidates.emplace_back(0, left);
        break;
      }

      coord_t distright = plane_dist(axis, from, to, right);
      if (!crosses_cut_plane(distleft, distright)) {
        continue;
      }

      index_t neg = distleft < 0 ? left : right;
      index_t pos = distleft < 0 ? right : left;
      coord_t distneg = distleft < 0 ? distleft : distright;
      coord_t distpos = distleft < 0 ? distright : distleft;

      std::array<coord_t, 3> step;
      proportional_lerp(step.data(), distneg, distpos, neg, pos);
      advance = dot3(dir.data(), step.data());
      insert_cut_candidate(candidates, advance, left);
    }

    return candidates;
  }

  template <typename F>
  bool try_cut_candidate(const coord_t *axis, index_t from, index_t to,
                         index_t cur, index_t left, F f) {
    if (left == to) {
      f(cur, to, NONE, NONE);
      return true;
    }

    coord_t distleft = plane_dist(axis, from, to, left);
    if (distleft == 0 && accept(recursive_cut(axis, from, to, left, f), to)) {
      f(cur, left, NONE, NONE);
      return true;
    }

    index_t right = getRight(cur, left);
    if (right == NONE) {
      return false;
    }
    if (right == to) {
      f(cur, to, NONE, NONE);
      return true;
    }

    if (coord_t distright = plane_dist(axis, from, to, right);
        !crosses_cut_plane(distleft, distright)) {
      return false;
    }

    index_t neg = distleft < 0 ? left : right;
    index_t pos = distleft < 0 ? right : left;
    index_t next = search_forward(axis, from, to, cur, neg, pos);
    if (next == NONE) {
      return false;
    }
    if (!accept(next, to) &&
        !accept(recursive_cut(axis, from, to, next, f), to)) {
      return false;
    }

    split_forward(axis, from, to, cur, neg, pos, f);
    return true;
  }

  template <typename F>
  index_t recursive_cut(const coord_t *axis, index_t from, index_t to,
                        index_t cur, F f) {
    if (visit(cur)) {
      return NONE;
    }

    auto candidates = gather_cut_candidates(axis, from, to, cur);

    for (const auto &candidate : candidates) {
      index_t left = std::get<1>(candidate);
      if (try_cut_candidate(axis, from, to, cur, left, f)) {
        return to;
      }
    }
    return NONE;
  }

  template <typename F> bool cut_new(index_t from, index_t to, F f) {
    if (!connected(from)) {
      // this vertex is not connected to the mesh
      return false;
    }

    if (from == to) {
      return true;
    }

    op_index += 1;

    std::array<coord_t, 3> axis;
    plane_axis(axis.data(), from, to);
    index_t r = recursive_cut(axis.data(), from, to, from, f);
    return r == to;
  }
};

#endif
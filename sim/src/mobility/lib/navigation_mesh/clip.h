/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CLIP_H
#define CLIP_H

#include <vector>
#include <algorithm>
#include <cmath>
#include <map>

namespace nav_util {

template <typename T> T clip_plane_dist(const T *x, const T *plane) {
  return x[0] * plane[0] + x[1] * plane[1] + x[2] * plane[2] - plane[3];
}

template <typename T, typename I, typename C>
I add_intersect(std::vector<T> &vertices, C &table, I a, I b, const T *plane) {
  if (a > b) {
    std::swap(a, b);
  }
  T da = clip_plane_dist(&vertices[3 * a], plane);
  T db = clip_plane_dist(&vertices[3 * b], plane);

  T s = std::abs(da) / std::abs(db - da);

  std::array<T, 3> pos = {
      vertices[3 * a + 0] + s * (vertices[3 * b + 0] - vertices[3 * a + 0]),
      vertices[3 * a + 1] + s * (vertices[3 * b + 1] - vertices[3 * a + 1]),
      vertices[3 * a + 2] + s * (vertices[3 * b + 2] - vertices[3 * a + 2])};
  auto iter = table.find(pos);
  if (iter != table.end()) {
    return iter->second;
  } else {
    I idx = vertices.size() / 3;
    table.emplace(pos, idx);
    vertices.push_back(pos[0]);
    vertices.push_back(pos[1]);
    vertices.push_back(pos[2]);
    return idx;
  }
}

template <typename T, typename I>
std::tuple<std::vector<I>, std::vector<I>>
clipMesh(std::vector<T> &vertices, const std::vector<I> &indices,
         const T *planes, size_t plane_size) {
  std::vector<I> out_indices;
  std::vector<I> triangle_index;
  size_t vertex_stride = 3;
  std::vector<I> local_in;
  std::vector<I> local_out;

  auto cmp = [](const std::array<T, 3> &a, const std::array<T, 3> &b) {
    return std::lexicographical_compare(std::begin(a), std::end(a),
                                        std::begin(b), std::end(b));
  };
  std::map<std::array<T, 3>, I, decltype(cmp)> dedup(cmp);

  for (size_t i = 0; i < indices.size(); i += 3) {
    // first check if this one is entirely outside
    bool skip = false;
    const T *va = &vertices[vertex_stride * indices[i + 0]];
    const T *vb = &vertices[vertex_stride * indices[i + 1]];
    const T *vc = &vertices[vertex_stride * indices[i + 2]];
    for (size_t p = 0; p < plane_size && !local_out.empty(); p += 4) {
      const T *plane = planes + p;
      T da = clip_plane_dist(va, plane);
      T db = clip_plane_dist(vb, plane);
      T dc = clip_plane_dist(vc, plane);
      if (da > 0 && db > 0 && dc > 0) {
        skip = true;
        break;
      }
    }
    if (skip) {
      continue;
    }

    // populate local_out since this will be swapped right away to local_in
    local_out.clear();
    local_out.insert(local_out.begin(), indices.begin() + i,
                     indices.begin() + i + 3);

    for (size_t p = 0; p < plane_size && !local_out.empty(); p += 4) {
      const T *plane = planes + p;
      std::swap(local_out, local_in);
      local_out.clear();
      for (size_t j = 0; j < local_in.size(); j += 3) {
        I a = local_in[j + 0];
        I b = local_in[j + 1];
        I c = local_in[j + 2];
        T da = clip_plane_dist(&vertices[vertex_stride * a], plane);
        T db = clip_plane_dist(&vertices[vertex_stride * b], plane);
        T dc = clip_plane_dist(&vertices[vertex_stride * c], plane);
        I bits = (da <= T(0) ? 1u : 0u) | (db <= T(0) ? 2u : 0u) |
                 (dc <= T(0) ? 4u : 0u);
        if (bits == 7u) {
          // fully inside just emit the vertices
          local_out.push_back(a);
          local_out.push_back(b);
          local_out.push_back(c);
        } else if (bits == 1u) {
          // only a is inside
          local_out.push_back(a);
          local_out.push_back(add_intersect(vertices, dedup, a, b, plane));
          local_out.push_back(add_intersect(vertices, dedup, a, c, plane));
        } else if (bits == 2u) {
          // only b is inside
          local_out.push_back(b);
          local_out.push_back(add_intersect(vertices, dedup, b, c, plane));
          local_out.push_back(add_intersect(vertices, dedup, b, a, plane));
        } else if (bits == 4u) {
          // only c is inside
          local_out.push_back(c);
          local_out.push_back(add_intersect(vertices, dedup, c, a, plane));
          local_out.push_back(add_intersect(vertices, dedup, c, b, plane));
        } else if (bits == 6u) {
          // only a is outside
          I ca = add_intersect(vertices, dedup, c, a, plane);
          I ba = add_intersect(vertices, dedup, b, a, plane);
          local_out.push_back(c);
          local_out.push_back(ca);
          local_out.push_back(b);
          local_out.push_back(b);
          local_out.push_back(ca);
          local_out.push_back(ba);
        } else if (bits == 5u) {
          // only b is outside
          I ab = add_intersect(vertices, dedup, a, b, plane);
          I cb = add_intersect(vertices, dedup, c, b, plane);
          local_out.push_back(a);
          local_out.push_back(ab);
          local_out.push_back(c);
          local_out.push_back(c);
          local_out.push_back(ab);
          local_out.push_back(cb);
        } else if (bits == 3u) {
          // only c is outside
          I ac = add_intersect(vertices, dedup, a, c, plane);
          I bc = add_intersect(vertices, dedup, b, c, plane);
          local_out.push_back(b);
          local_out.push_back(bc);
          local_out.push_back(a);
          local_out.push_back(a);
          local_out.push_back(bc);
          local_out.push_back(ac);
        }
        // else {
        //   do nothing since the triangle is fully outside
        // }
      }
    }
    out_indices.insert(out_indices.end(), local_out.begin(), local_out.end());
    for (size_t k = 0; k < local_out.size(); k += 3) {
      triangle_index.push_back(i / 3);
    }
  }

  return std::make_tuple(out_indices, triangle_index);
}

} // namespace nav_util
#endif
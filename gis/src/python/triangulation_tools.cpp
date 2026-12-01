/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <stdint.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <tuple>
#include <vector>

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

template <typename T>
int poly_orientation(const std::vector<T> &vertices,
                     std::vector<uint32_t> &ring) {
  // find the "average normal"
  size_t a = ring[0];
  std::array<T, 3> c_sum = {T(0), T(0), T(0)};
  std::array<T, 3> vxu;
  for (size_t i = 1; i + 1 < ring.size(); ++i) {
    size_t b = ring[i];
    size_t c = ring[i + 1];
    std::array<T, 3> v = {vertices[3 * b] - vertices[3 * a],
                          vertices[3 * b + 1] - vertices[3 * a + 1],
                          vertices[3 * b + 2] - vertices[3 * a + 2]};
    std::array<T, 3> u = {vertices[3 * c] - vertices[3 * a],
                          vertices[3 * c + 1] - vertices[3 * a + 1],
                          vertices[3 * c + 2] - vertices[3 * a + 2]};
    cross3(vxu.data(), v.data(), u.data());
    c_sum[0] += vxu[0];
    c_sum[1] += vxu[1];
    c_sum[2] += vxu[2];
  }
  // determine which component is largest (preserve strict > ties from prior
  // logic)
  const T ax = std::abs(c_sum[0]);
  const T ay = std::abs(c_sum[1]);
  const T az = std::abs(c_sum[2]);
  if (ax > ay && ax > az) {
    return c_sum[0] > 0 ? 1 : -1;
  }
  if (ax > ay) {
    return c_sum[2] > 0 ? 3 : -3;
  }
  if (ay > az) {
    return c_sum[1] > 0 ? 2 : -2;
  }
  return c_sum[2] > 0 ? 3 : -3;
}

struct corner_t {
  uint32_t index;
  uint32_t prev;
  uint32_t next;
};

struct segment_t {
  uint32_t left_top;
  uint32_t left_bottom;
  uint32_t right_top;
  uint32_t right_bottom;
  std::vector<uint32_t> pivots;
};

void append_corners(std::vector<corner_t> &corners,
                    const std::vector<uint32_t> &ring) {
  for (size_t i = 0; i < ring.size(); ++i) {
    uint32_t prev = cyclic_dec(i, ring.size());
    uint32_t next = cyclic_inc(i, ring.size());
    corners.push_back(corner_t{ring[i], ring[prev], ring[next]});
  }
}

void start_segment(segment_t &s, uint32_t index, uint32_t left,
                   uint32_t right) {
  s.left_top = index;
  s.right_top = index;
  s.left_bottom = left;
  s.right_bottom = right;
  s.pivots.clear();
  s.pivots.push_back(index);
}

template <typename T, unsigned int STRIDE, unsigned int I, unsigned int J>
struct CornerTriangulator {
  std::vector<uint32_t> &indices;
  const std::vector<T> &vertices;
  std::vector<segment_t> active;

  static constexpr uint32_t LEFT = 1u;
  static constexpr uint32_t RIGHT = 2u;
  static constexpr uint32_t BOTTOM = 3u;

  bool cmp_less(uint32_t a, uint32_t b) const {
    if (vertices[STRIDE * a + I] == vertices[STRIDE * b + I]) {
      return vertices[STRIDE * a + J] < vertices[STRIDE * b + J];
    }
    return vertices[STRIDE * a + I] < vertices[STRIDE * b + I];
  }

  T convex(uint32_t prev, uint32_t index, uint32_t next) const {
    std::array<T, 2> v = {
        vertices[STRIDE * prev + I] - vertices[STRIDE * index + I],
        vertices[STRIDE * prev + J] - vertices[STRIDE * index + J]};
    std::array<T, 2> u = {
        vertices[STRIDE * next + I] - vertices[STRIDE * index + I],
        vertices[STRIDE * next + J] - vertices[STRIDE * index + J]};
    return cross2(u.data(), v.data());
  }

  T aspect(uint32_t a, uint32_t b, uint32_t c) const {
    std::array<T, 2> v = {vertices[STRIDE * a + I] - vertices[STRIDE * b + I],
                          vertices[STRIDE * a + J] - vertices[STRIDE * b + J]};
    std::array<T, 2> u = {vertices[STRIDE * c + I] - vertices[STRIDE * b + I],
                          vertices[STRIDE * c + J] - vertices[STRIDE * b + J]};
    std::array<T, 2> s = {vertices[STRIDE * c + I] - vertices[STRIDE * a + I],
                          vertices[STRIDE * c + J] - vertices[STRIDE * a + J]};
    T l = std::max(std::max(dot2(v.data(), v.data()), dot2(u.data(), u.data())),
                   dot2(s.data(), s.data()));
    if (!(l > 0)) {
      return T(0.0);
    }
    return T(2.30940107676) * cross2(u.data(), v.data()) / l;
  }

  uint32_t kind(const corner_t &a) const {
    return (cmp_less(a.index, a.prev) ? 1u : 0u) |
           (cmp_less(a.index, a.next) ? 2u : 0u);
  }

  void emit_triangle(uint32_t a, uint32_t b, uint32_t c) {
    indices.push_back(a);
    indices.push_back(b);
    indices.push_back(c);
  }

  template <typename Pred>
  std::tuple<size_t, size_t> find_segment(uint32_t index, Pred pred) {
    for (size_t i = 0; i < active.size(); ++i) {
      size_t j = i;
      const bool joined = i + 1 < active.size() &&
                          cmp_less(active[i].right_bottom, index) &&
                          active[i].right_bottom == active[i + 1].left_bottom;
      if (joined) {
        j = i + 1;
      }
      if (pred(i, j)) {
        return {i, j};
      }
      i = j;
    }
    return {active.size(), active.size()};
  }

  std::tuple<size_t, size_t> find_segment_contains(uint32_t index) {
    return find_segment(index, [this, index](size_t i, size_t j) {
      return convex(active[i].left_top, index, active[i].left_bottom) >= 0 &&
             convex(active[j].right_top, active[j].right_bottom, index) >= 0;
    });
  }

  std::tuple<size_t, size_t> find_segment_after(uint32_t index) {
    return find_segment(index, [this, index](size_t i, size_t /*j*/) {
      return convex(index, active[i].left_top, active[i].left_bottom) > 0;
    });
  }

  std::tuple<size_t, size_t> find_segment_left(uint32_t top, uint32_t index) {
    return find_segment(index, [this, top, index](size_t i, size_t /*j*/) {
      return active[i].left_bottom == index && active[i].left_top == top;
    });
  }

  std::tuple<size_t, size_t> find_segment_right(uint32_t top, uint32_t index) {
    return find_segment(index, [this, top, index](size_t /*i*/, size_t j) {
      return active[j].right_bottom == index && active[j].right_top == top;
    });
  }

  void emit_right_ear(segment_t &s, uint32_t bottom) {
    if (s.pivots.size() > 2 &&
        aspect(s.pivots[s.pivots.size() - 3], s.pivots[s.pivots.size() - 2],
               s.pivots.back()) >
            aspect(s.pivots[s.pivots.size() - 2], s.pivots.back(), bottom)) {
      emit_triangle(s.pivots[s.pivots.size() - 3],
                    s.pivots[s.pivots.size() - 2], s.pivots.back());
      emit_triangle(s.pivots[s.pivots.size() - 3], s.pivots.back(), bottom);
      s.pivots.pop_back();
      s.pivots.pop_back();
      return;
    }
    emit_triangle(s.pivots[s.pivots.size() - 2], s.pivots.back(), bottom);
    s.pivots.pop_back();
  }

  void triangulate_right(segment_t &s) {
    uint32_t top = s.right_top;
    uint32_t bottom = s.right_bottom;
    if (s.pivots.back() == top) {
      return;
    }
    s.pivots.push_back(top);
    if (s.pivots.size() > 1 &&
        aspect(s.pivots[s.pivots.size() - 2], s.pivots.back(), bottom) > 0.01) {
      emit_triangle(s.pivots[s.pivots.size() - 2], s.pivots.back(), bottom);
      s.pivots.pop_back();
    }
    while (s.pivots.size() > 1 &&
           convex(s.pivots.back(), bottom, s.left_bottom) <= 0 &&
           convex(s.pivots[s.pivots.size() - 2], s.pivots.back(), bottom) > 0) {
      emit_right_ear(s, bottom);
    }
  }

  void advance_right(segment_t &s, uint32_t index) {
    triangulate_right(s);
    s.right_top = s.right_bottom;
    s.right_bottom = index;
  }

  void close_right(segment_t &s) {
    triangulate_right(s);
    while (s.pivots.size() > 1) {
      emit_triangle(s.pivots[s.pivots.size() - 2],
                    s.pivots[s.pivots.size() - 1], s.right_bottom);
      s.pivots.pop_back();
    }
  }

  void emit_left_ear(segment_t &s, uint32_t bottom) {
    if (s.pivots.size() > 2 &&
        aspect(s.pivots[s.pivots.size() - 2], s.pivots[s.pivots.size() - 3],
               s.pivots.back()) >
            aspect(s.pivots.back(), s.pivots[s.pivots.size() - 2], bottom)) {
      emit_triangle(s.pivots[s.pivots.size() - 2],
                    s.pivots[s.pivots.size() - 3], s.pivots.back());
      emit_triangle(s.pivots.back(), s.pivots[s.pivots.size() - 3], bottom);
      s.pivots.pop_back();
      s.pivots.pop_back();
      return;
    }
    emit_triangle(s.pivots.back(), s.pivots[s.pivots.size() - 2], bottom);
    s.pivots.pop_back();
  }

  void triangulate_left(segment_t &s) {
    uint32_t top = s.left_top;
    uint32_t bottom = s.left_bottom;
    if (s.pivots.back() == top) {
      return;
    }
    s.pivots.push_back(top);
    if (s.pivots.size() > 1 &&
        aspect(s.pivots.back(), s.pivots[s.pivots.size() - 2], bottom) > 0.01) {
      emit_triangle(s.pivots.back(), s.pivots[s.pivots.size() - 2], bottom);
      s.pivots.pop_back();
    }
    while (s.pivots.size() > 1 &&
           convex(bottom, s.pivots.back(), s.right_bottom) <= 0 &&
           convex(s.pivots.back(), s.pivots[s.pivots.size() - 2], bottom) > 0) {
      emit_left_ear(s, bottom);
    }
  }

  void advance_left(segment_t &s, uint32_t index) {
    triangulate_left(s);
    s.left_top = s.left_bottom;
    s.left_bottom = index;
  }

  void close_left(segment_t &s) {
    triangulate_left(s);
    while (s.pivots.size() > 1) {
      emit_triangle(s.pivots[s.pivots.size() - 1],
                    s.pivots[s.pivots.size() - 2], s.left_bottom);
      s.pivots.pop_back();
    }
  }

  void clean_left(size_t i, size_t j, uint32_t index) {
    if (i != j) {
      advance_right(active[i], index);
      close_right(active[i]);
      advance_left(active[j], index);
      active.erase(active.begin() + i);
      j = i;
    }
    if (!cmp_less(active[i].left_top, active[i].right_top)) {
      return;
    }
    segment_t s;
    start_segment(s, active[i].right_top, active[i].left_bottom,
                  active[i].right_bottom);
    active[i].right_bottom = active[i].left_bottom;
    close_right(active[i]);
    active[i] = s;
  }

  void clean_right(size_t i, size_t j, uint32_t index) {
    if (i != j) {
      advance_left(active[j], index);
      close_left(active[j]);
      advance_right(active[i], index);
      active.erase(active.begin() + j);
      j = i;
    }
    if (!cmp_less(active[i].right_top, active[i].left_top)) {
      return;
    }
    segment_t s;
    start_segment(s, active[i].left_top, active[i].left_bottom,
                  active[i].right_bottom);
    active[i].left_bottom = active[i].right_bottom;
    close_left(active[i]);
    active[i] = s;
  }

  bool is_bottom_start(const corner_t &c) const {
    const T convexity = convex(c.prev, c.index, c.next);
    if (convexity > 0) {
      return true;
    }
    if (convexity < 0) {
      return false;
    }
    // convexity == 0: historical default kept start=true (open).
    return true;
  }

  void split_merged_segment(size_t i, size_t j, const corner_t &c) {
    if (active[i].right_bottom != c.index) {
      advance_right(active[i], c.index);
      advance_left(active[j], c.index);
    }
    advance_right(active[i], c.next);
    advance_left(active[j], c.prev);
  }

  void split_on_right_chain(size_t i, const corner_t &c) {
    if (active[i].right_top == c.index) {
      segment_t seg;
      start_segment(seg, active[i].right_top, c.prev, active[i].right_bottom);
      active[i].right_bottom = c.next;
      active.insert(active.begin() + i + 1, seg);
      return;
    }
    segment_t seg;
    start_segment(seg, active[i].right_top, c.index, active[i].right_bottom);
    active[i].right_bottom = c.index;
    active.insert(active.begin() + i + 1, seg);
    advance_right(active[i], c.next);
    advance_left(active[i + 1], c.prev);
  }

  void split_on_left_chain(size_t i, const corner_t &c) {
    if (active[i].left_top == c.index) {
      segment_t seg;
      start_segment(seg, active[i].left_top, active[i].left_bottom, c.next);
      active[i].left_bottom = c.prev;
      active.insert(active.begin() + i, seg);
      return;
    }
    segment_t seg;
    start_segment(seg, active[i].left_top, active[i].left_bottom, c.index);
    active[i].left_bottom = c.index;
    active.insert(active.begin() + i, seg);
    advance_right(active[i], c.next);
    advance_left(active[i + 1], c.prev);
  }

  bool resolve_split_segment(size_t &i, size_t &j) {
    if (i < active.size()) {
      return true;
    }
    if (active.size() != 1) {
      return false;
    }
    i = 0;
    j = 0;
    return true;
  }

  bool handle_bottom_split(const corner_t &c) {
    auto [i, j] = find_segment_contains(c.index);
    if (!resolve_split_segment(i, j)) {
      return false;
    }
    if (i != j) {
      split_merged_segment(i, j, c);
      return true;
    }
    if (cmp_less(active[i].left_top, active[i].right_top)) {
      split_on_right_chain(i, c);
    } else {
      split_on_left_chain(i, c);
    }
    return true;
  }

  bool handle_bottom(const corner_t &c) {
    if (!is_bottom_start(c)) {
      return handle_bottom_split(c);
    }
    segment_t seg;
    start_segment(seg, c.index, c.prev, c.next);
    auto [i, j] = find_segment_after(c.index);
    (void)j;
    active.insert(active.begin() + i, seg);
    return true;
  }

  bool handle_left(const corner_t &c) {
    auto [i, j] = find_segment_left(c.next, c.index);
    if (i >= active.size()) {
      return false;
    }
    clean_left(i, j, c.index);
    advance_left(active[i], c.prev);
    return true;
  }

  bool handle_right(const corner_t &c) {
    auto [i, j] = find_segment_right(c.prev, c.index);
    if (i >= active.size()) {
      return false;
    }
    clean_right(i, j, c.index);
    advance_right(active[i], c.next);
    return true;
  }

  void close_joined_top(size_t i, size_t j, const corner_t &c) {
    advance_right(active[i], c.index);
    close_right(active[i]);
    advance_left(active[j], c.index);
    close_left(active[j]);
  }

  void close_single_top(size_t i, const corner_t &c) {
    if (cmp_less(c.prev, c.next)) {
      close_left(active[i]);
      return;
    }
    close_right(active[i]);
  }

  void close_top_segments(size_t i, size_t j, const corner_t &c) {
    if (i != j) {
      close_joined_top(i, j, c);
    } else {
      close_single_top(i, c);
    }
    active.erase(active.begin() + i, active.begin() + j + 1);
  }

  bool merge_top_segments(size_t i, size_t j, const corner_t &c) {
    clean_left(i, j, c.index);
    auto [ri, rj] = find_segment_right(c.prev, c.index);
    if (ri >= active.size()) {
      return false;
    }
    clean_right(ri, rj, c.index);
    return true;
  }

  bool handle_top(const corner_t &c) {
    auto [i, j] = find_segment_left(c.next, c.index);
    if (i >= active.size()) {
      return false;
    }
    const bool closing =
        active[j].right_bottom == c.index && active[j].right_top == c.prev;
    if (closing) {
      close_top_segments(i, j, c);
      return true;
    }
    return merge_top_segments(i, j, c);
  }

  bool handle_corner(const corner_t &c) {
    const uint32_t k = kind(c);
    if (k == BOTTOM) {
      return handle_bottom(c);
    }
    if (k == LEFT) {
      return handle_left(c);
    }
    if (k == RIGHT) {
      return handle_right(c);
    }
    return handle_top(c);
  }

  bool run(std::vector<corner_t> &corners) {
    std::ranges::sort(corners, [this](const corner_t &a, const corner_t &b) {
      if (a.index != b.index) {
        return cmp_less(a.index, b.index);
      }
      return kind(a) < kind(b);
    });

    for (const corner_t &c : corners) {
      if (!handle_corner(c)) {
        return false;
      }
    }
    return active.empty();
  }
};

template <typename T, unsigned int STRIDE, unsigned int I, unsigned int J>
bool triangulate_corners(std::vector<uint32_t> &indices,
                         const std::vector<T> &vertices,
                         std::vector<corner_t> &corners) {
  if (corners.size() < 3) {
    return false;
  }
  CornerTriangulator<T, STRIDE, I, J> tri{indices, vertices, {}};
  return tri.run(corners);
}

template <typename T>
bool triangulate_oriented(std::vector<uint32_t> &out_indices,
                          const std::vector<T> &vertices,
                          std::vector<corner_t> &corners, int orientation) {
  switch (orientation) {
  case 1:
    return triangulate_corners<T, 3, 1, 2>(out_indices, vertices, corners);
  case 2:
    return triangulate_corners<T, 3, 2, 0>(out_indices, vertices, corners);
  case 3:
    return triangulate_corners<T, 3, 0, 1>(out_indices, vertices, corners);
  case -1:
    return triangulate_corners<T, 3, 2, 1>(out_indices, vertices, corners);
  case -2:
    return triangulate_corners<T, 3, 0, 2>(out_indices, vertices, corners);
  case -3:
    return triangulate_corners<T, 3, 1, 0>(out_indices, vertices, corners);
  default:
    return false;
  }
}

template <typename T>
void collect_polygon_corners(const std::vector<T> &vertices,
                             const std::vector<uint32_t> &indices,
                             const std::vector<uint32_t> &rings,
                             size_t poly_begin, size_t poly_end,
                             std::vector<corner_t> &corners, int &orientation) {
  for (size_t j = poly_begin; j < poly_end; ++j) {
    size_t ring_begin = rings[j];
    size_t ring_end = j + 1 < rings.size() ? rings[j + 1] : indices.size();
    std::vector<uint32_t> ring(indices.begin() + ring_begin,
                               indices.begin() + ring_end);
    auto last = std::ranges::unique(ring).begin();
    if (last - ring.begin() > 3 && ring[0] == *(last - 1)) {
      last -= 1;
    }
    ring.erase(last, ring.end());

    if (ring.empty()) {
      if (j == poly_begin) {
        // an empty outer ring cannot be oriented; reject the whole polygon
        orientation = 0;
        return;
      }
      continue; // degenerate inner ring
    }

    // chose triangulation plane depending on polygon orientation
    // this assumes the polygon is "rasonably  flat"
    if (j == poly_begin) {
      orientation = poly_orientation(vertices, ring);
    }
    append_corners(corners, ring);
  }
}

template <typename T>
std::tuple<std::vector<uint32_t>, std::vector<uint32_t>> triangulate_multi(
    const std::vector<T> &vertices, const std::vector<uint32_t> &indices,
    const std::vector<uint32_t> &rings, const std::vector<uint32_t> &polygons) {
  std::vector<uint32_t> out_indices;
  std::vector<uint32_t> out_polygons;
  for (size_t i = 0; i < polygons.size(); ++i) {
    size_t poly_begin = polygons[i];
    size_t poly_end = i + 1 < polygons.size() ? polygons[i + 1] : rings.size();
    std::vector<corner_t> corners;
    int orientation = 0;
    collect_polygon_corners(vertices, indices, rings, poly_begin, poly_end,
                            corners, orientation);

    // A failed triangulation may already have appended triangles; drop them so
    // the polygon contributes nothing rather than a partial shell.
    const size_t indices_mark = out_indices.size();
    if (!triangulate_oriented(out_indices, vertices, corners, orientation)) {
      out_indices.resize(indices_mark);
    }
    out_polygons.resize(out_indices.size() / 3, i);
  }
  return std::make_tuple(out_indices, out_polygons);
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

// Python buffer views can expose element addresses that are not aligned for T,
// so every read goes through memcpy instead of a pointer cast.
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
  for (auto dim : info.shape) {
    count *= dim;
  }
  std::vector<T> result(count);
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

  // todo: make this more premissive
  if (!check_dense(info)) {
    throw std::invalid_argument("require dense array");
  }
  if (info.size != static_cast<ssize_t>(I)) {
    throw std::invalid_argument("incompatible size");
  }
  std::array<T, I> result{};
  std::memcpy(result.data(), info.ptr, I * sizeof(T));
  return result;
}

PYBIND11_MODULE(triangulation_tools, m) {
  m.doc() = "triangulation tools";

  m.def(
      "triangulateMulti",
      [](pybind11::buffer in_vertices, pybind11::buffer in_indices,
         pybind11::buffer in_rings, pybind11::buffer in_polygons) {
        std::vector<double> vertices = as_vector<double>(in_vertices);
        std::vector<uint32_t> indices = as_vector<uint32_t>(in_indices);
        std::vector<uint32_t> rings = as_vector<uint32_t>(in_rings);
        std::vector<uint32_t> polygons = as_vector<uint32_t>(in_polygons);
        auto [out_indices, out_polygons] =
            triangulate_multi(vertices, indices, rings, polygons);
        return std::make_tuple(
            pybind11::array_t<uint32_t>(out_indices.size(), out_indices.data()),
            pybind11::array_t<uint32_t>(out_polygons.size(),
                                        out_polygons.data()));
      },
      "triangulate polygons");
}
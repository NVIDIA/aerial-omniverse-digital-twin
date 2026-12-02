/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <stdint.h>

#include <iostream>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <vector>
#include <unordered_set>
#include <tuple>
#include <string>

template <typename T, typename return_t = std::vector<T>>
return_t compactIndices(T *indices, size_t count) {
  if (count == 0) {
    return return_t{};
  }
  auto iter = std::max_element(indices, indices + count);
  if (*iter == std::numeric_limits<T>::max()) {
    throw std::invalid_argument("index out of range");
  }
  std::vector<T> lut(static_cast<size_t>(*iter) + 1, 0);
  // set all used vertices to 1
  size_t outsize = 0;
  for (size_t i = 0; i < count; ++i) {
    if (indices[i] >= lut.size()) {
      lut.resize(indices[i] + 1, 0);
    }
    if (lut[indices[i]] == 0) {
      lut[indices[i]] = 1;
      outsize += 1;
    }
  }

  return_t collect(outsize);

  // cumulative sum
  T sum = 0;
  for (size_t i = 0; i < lut.size(); ++i) {
    T val = lut[i];
    lut[i] = sum;
    if (val) {
      collect[sum] = i;
      sum += 1;
    }
  }

  // update the indices
  for (size_t i = 0; i < count; ++i) {
    indices[i] = lut[indices[i]];
  }
  return collect;
}

template <typename T, typename P>
size_t applyIndices(T data, const P &indices) {
  for (size_t i = 0; i < indices.size(); ++i) {
    data[i] = data[indices[i]];
  }
  return indices.size();
}

template <typename T> struct triangle_indices {
  T x;
  T y;
  T z;
  friend bool operator==(const triangle_indices &,
                         const triangle_indices &) = default;
};

// puts triangles in a canonical order
// by making sure the lowest index comes first
template <typename T>
triangle_indices<T> rotateLowestToX(triangle_indices<T> a) {
  if (a.y < a.x) {
    if (a.y < a.z) {
      return triangle_indices<T>{a.y, a.z, a.x};
    } else {
      return triangle_indices<T>{a.z, a.x, a.y};
    }
  } else if (a.z < a.x) {
    if (a.z < a.y) {
      return triangle_indices<T>{a.z, a.x, a.y};
    } else {
      return triangle_indices<T>{a.y, a.z, a.x};
    }
  } else {
    return a;
  }
}

template <typename T> struct std::hash<triangle_indices<T>> {
  static inline uint64_t rol64(uint64_t x, uint64_t r) {
    return (x << r) | (x >> (64u - r));
  }
  inline std::size_t operator()(const triangle_indices<T> &v) const noexcept {
    return rol64(v.x * UINT64_C(0xA9C7126E7144B399), 13u) ^
           rol64(v.y * UINT64_C(0xB4BBF8E1C3AADFF1), 29u) ^
           rol64(v.z * UINT64_C(0xCCA04CA40A52E9B1), 43u);
  }
};

// remove degenerate and redundant triangles
// degenerate means an index appears more than once in the triangle
// redundant means the same triangle appears multiple times
template <typename T, typename return_t = std::vector<T>>
std::tuple<return_t, return_t> cleanupTriangleIndices(const T *indices,
                                                      size_t count) {
  if (count % 3u != 0u) {
    throw std::invalid_argument("index count is not divisible by 3");
  }
  using tri_t = triangle_indices<T>;
  std::unordered_set<tri_t> triangle_set;

  return_t lut;
  return_t out_indices;

  for (size_t i = 0; i < count; i += 3) {
    tri_t tri{indices[i + 0], indices[i + 1], indices[i + 2]};
    // only handle non degenerate ones
    if (tri.x != tri.y && tri.y != tri.z && tri.z != tri.x) {
      // canonicalize ordering
      tri = rotateLowestToX(tri);
      // only add triangles that aren't already there
      if (!triangle_set.contains(tri)) {
        out_indices.push_back(tri.x);
        out_indices.push_back(tri.y);
        out_indices.push_back(tri.z);
        triangle_set.insert(tri);
        lut.push_back(i / 3);
      }
    }
  }
  return {out_indices, lut};
}

template <typename T> T square(T x) { return x * x; }

// merge vertices that are close to each other
template <typename T, typename F, typename return_t = std::vector<unsigned int>>
return_t collapseVertices(const T *vertices, size_t vertex_count, size_t stride,
                          T distance, F collapsible) {
  if (vertex_count == 0) {
    return return_t{};
  }
  if (stride < 3) {
    throw std::invalid_argument("vertices must have shape (N, 3)");
  }
  if (!std::isfinite(distance) || distance < T{0}) {
    throw std::invalid_argument("tolerance must be finite and non-negative");
  }
  for (size_t i = 0; i < vertex_count; ++i) {
    const T *v = vertices + stride * i;
    if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) {
      throw std::invalid_argument("non-finite vertex coordinate");
    }
  }
  std::vector<unsigned int> sorted(vertex_count);
  // indirect sort on x coordinate
  std::iota(sorted.begin(), sorted.end(), 0);
  std::ranges::sort(sorted, [&](unsigned int a, unsigned int b) {
    return vertices[stride * a] < vertices[stride * b];
  });

  return_t lut(vertex_count);
  std::iota(lut.begin(), lut.end(), 0);
  for (size_t i = 0; i < sorted.size(); ++i) {
    // only fold to indices that haven't been folded themselves
    if (lut[sorted[i]] != sorted[i]) {
      continue;
    }
    const T *vi = vertices + stride * sorted[i];
    for (size_t j = i + 1;
         j < sorted.size() && vertices[stride * sorted[j]] - *vi <= distance;
         ++j) {
      const T *vj = vertices + stride * sorted[j];
      const T dist2 =
          square(vj[0] - vi[0]) + square(vj[1] - vi[1]) + square(vj[2] - vi[2]);
      if (lut[sorted[j]] == sorted[j] && dist2 <= distance * distance &&
          collapsible(sorted[i], sorted[j])) {
        lut[sorted[j]] = sorted[i];
      }
    }
  }
  return lut;
}

PYBIND11_MODULE(geometry_tools, m) {
  m.doc() = "geometry tools";

  m.def(
      "compactIndices",
      [](pybind11::buffer indices) {
        pybind11::buffer_info indices_info = indices.request(/*writable=*/true);

        if (indices_info.format !=
            pybind11::format_descriptor<unsigned int>::format()) {
          throw std::invalid_argument("unsupported format");
        }

        if (indices_info.ndim != 1) {
          throw std::invalid_argument("dim != 1");
        }

        if (indices_info.shape[0] > 0 &&
            indices_info.strides[0] != sizeof(unsigned int)) {
          throw std::invalid_argument("unsupported stride");
        }

        auto *uintptr = static_cast<unsigned int *>(indices_info.ptr);
        auto lut =
            compactIndices(uintptr, static_cast<size_t>(indices_info.shape[0]));
        return pybind11::array_t<unsigned int>(lut.size(), lut.data());
      },
      "Compact the indices and return a look-up table");

  m.def(
      "cleanupTriangleIndices",
      [](pybind11::buffer indices) {
        pybind11::buffer_info indices_info = indices.request();

        if (indices_info.format !=
            pybind11::format_descriptor<unsigned int>::format()) {
          throw std::invalid_argument("unsupported format");
        }

        if (indices_info.ndim != 1) {
          throw std::invalid_argument("dim != 1");
        }

        if (indices_info.shape[0] > 0 &&
            indices_info.strides[0] != sizeof(unsigned int)) {
          throw std::invalid_argument("unsupported stride");
        }

        const auto *uintptr =
            static_cast<const unsigned int *>(indices_info.ptr);
        auto [out_indices, lut] = cleanupTriangleIndices(
            uintptr, static_cast<size_t>(indices_info.shape[0]));
        return std::make_tuple(
            pybind11::array_t<unsigned int>(out_indices.size(),
                                            out_indices.data()),
            pybind11::array_t<unsigned int>(lut.size(), lut.data()));
      },
      "Remove degenerate and duplicate triangles");

  m.def(
      "collapseVertices",
      [](pybind11::buffer vertices, double tolerance) {
        pybind11::buffer_info vertices_info = vertices.request();

        if (vertices_info.ndim != 2) {
          throw std::invalid_argument("dim != 2");
        }
        if (vertices_info.shape[1] != 3) {
          throw std::invalid_argument("vertices must have shape (N, 3)");
        }

        if (vertices_info.format ==
            pybind11::format_descriptor<double>::format()) {
          if (vertices_info.shape[0] > 0 &&
              (vertices_info.strides[0] != sizeof(double) * 3 ||
               vertices_info.strides[1] != sizeof(double))) {
            throw std::invalid_argument("unsupported stride");
          }

          const auto *ptr = static_cast<const double *>(vertices_info.ptr);
          auto lut = collapseVertices(
              ptr, static_cast<size_t>(vertices_info.shape[0]), 3, tolerance,
              [](unsigned int, unsigned int) { return true; });

          return pybind11::array_t<unsigned int>(lut.size(), lut.data());
        } else if (vertices_info.format ==
                   pybind11::format_descriptor<float>::format()) {
          if (vertices_info.shape[0] > 0 &&
              (vertices_info.strides[0] != sizeof(float) * 3 ||
               vertices_info.strides[1] != sizeof(float))) {
            throw std::invalid_argument("unsupported stride");
          }

          const auto *ptr = static_cast<const float *>(vertices_info.ptr);
          auto lut =
              collapseVertices(ptr, static_cast<size_t>(vertices_info.shape[0]),
                               3, static_cast<float>(tolerance),
                               [](unsigned int, unsigned int) { return true; });

          return pybind11::array_t<unsigned int>(lut.size(), lut.data());
        } else {
          throw std::invalid_argument("unsupported format");
        }
      },
      pybind11::arg("vertices"), pybind11::arg("tol") = 0.001,
      "Combine indices of duplicate vertices");
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef COMPACT_MESH_H
#define COMPACT_MESH_H

#include <algorithm>
#include <vector>

namespace nav_util {

template <typename T, typename return_t = std::vector<T>>
return_t compactIndices(T *indices, size_t count) {
  if (count == 0) {
    return return_t{};
  }

  auto iter = std::max_element(indices, indices + count);
  std::vector<T> lut(*iter + 1, 0);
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
size_t applyIndices(T &data, const P &indices, size_t stride = 1) {
  for (size_t i = 0; i < indices.size(); ++i) {
    for (size_t j = 0; j < stride; ++j) {
      data[stride * i + j] = data[stride * indices[i] + j];
    }
  }
  return indices.size();
}

} // namespace nav_util

#endif
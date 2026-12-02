/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef COMPONENT_LABELING_H
#define COMPONENT_LABELING_H

#include <vector>
#include <algorithm>
#include <limits>
#include <tuple>

namespace nav_util {

template <typename T>
int update_parent_component(std::vector<int> &components, T idx) {
  if (size_t(idx) >= components.size()) {
    return idx;
  } else if (components[idx] == idx) {
    return idx;
  } else {
    components[idx] = update_parent_component(components, components[idx]);
    return components[idx];
  }
}

template <typename T>
std::vector<int> label_triangle_mesh_components(const std::vector<T> &indices) {
  const int UNASSIGNED = std::numeric_limits<int>::max();

  std::vector<int> components;
  std::vector<int> component_index;
  for (size_t i = 0; i < indices.size(); i += 3) {
    T a = indices[i + 0];
    T b = indices[i + 1];
    T c = indices[i + 2];

    // resize if required
    T max_idx = std::max(a, std::max(b, c));
    if (max_idx >= component_index.size()) {
      component_index.resize(max_idx + 1, UNASSIGNED);
    }

    //  make sure we are using the up to date indices
    component_index[a] =
        update_parent_component(components, component_index[a]);
    component_index[b] =
        update_parent_component(components, component_index[b]);
    component_index[c] =
        update_parent_component(components, component_index[c]);

    // make sure a has the lowest component index
    if (component_index[b] < component_index[a]) {
      std::swap(a, b);
    }
    if (component_index[c] < component_index[a]) {
      std::swap(a, c);
    }

    if (component_index[a] == UNASSIGNED) { // this implies all are UNASSIGNED
      // start a new component
      int component = components.size();
      components.push_back(component);
      component_index[a] = component;
      component_index[b] = component;
      component_index[c] = component;
    } else {
      // a ist the main component
      int component = component_index[a];

      // update component table of child components if present
      if (component_index[b] != UNASSIGNED) {
        components[component_index[b]] = component;
      }
      if (component_index[c] != UNASSIGNED) {
        components[component_index[c]] = component;
      }

      // assign the lowest component index
      component_index[b] = component;
      component_index[c] = component;
    }
  }

  // perform final component index folding and compaction
  int compact = 0;
  for (size_t i = 0; i < components.size(); ++i) {
    if (components[i] == int(i)) {
      // if this is a proper component assign it a running index
      components[i] = compact++;
    } else {
      // if this is a child component assign the parent index
      components[i] = components[components[i]];
    }
    // this properly handles "recursion" because children always
    // have a higher index than parents
  }

  // update component indices to their folded and compacted form
  for (size_t i = 0; i < component_index.size(); ++i) {
    if (component_index[i] != UNASSIGNED) {
      component_index[i] = components[component_index[i]];
    }
  }

  return component_index;
}

template <typename F>
static std::pair<std::vector<int>, std::vector<int>>
compute_component_table(F f, size_t count) {
  // calculate a histogram of components
  std::vector<int> component_count;
  for (size_t i = 0; i < count; ++i) {
    int c = f(i);
    if (c != std::numeric_limits<int>::max()) {
      if (size_t(c) >= component_count.size()) {
        component_count.resize(c + 1, 0);
      }
      component_count[c] += 1;
    }
  }
  // scan (exclusive but with extra last element)
  std::vector<int> component_offset(component_count.size() + 1, 0);
  for (size_t i = 0; i < component_count.size(); ++i) {
    component_offset[i + 1] = component_offset[i] + component_count[i];
  }
  std::fill(component_count.begin(), component_count.end(), 0);

  std::vector<int> index_by_component(count, std::numeric_limits<int>::max());
  for (size_t i = 0; i < count; ++i) {
    int c = f(i);
    if (c != std::numeric_limits<int>::max()) {
      int target_index = component_offset[c] + component_count[c];
      component_count[c] += 1;
      index_by_component[target_index] = i;
    }
  }

  return std::make_pair(index_by_component, component_offset);
}

static inline std::pair<std::vector<int>, std::vector<int>>
compute_component_table_vertices(const std::vector<int> &component_index) {
  return compute_component_table(
      [&component_index](size_t i) { return component_index[i]; },
      component_index.size());
}

template <typename T>
static std::pair<std::vector<int>, std::vector<int>>
compute_component_table_triangles(const std::vector<int> &component_index,
                                  const std::vector<T> &indices) {
  return compute_component_table(
      [&component_index, &indices](size_t i) {
        return component_index[indices[3 * i]];
      },
      indices.size() / 3);
}

} // namespace nav_util
#endif
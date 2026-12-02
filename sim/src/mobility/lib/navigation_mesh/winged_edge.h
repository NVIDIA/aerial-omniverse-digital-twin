/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef WINGED_EDGE_H
#define WINGED_EDGE_H

#include <unordered_map>
#include <vector>

namespace nav_util {
// the winged edge data structure associates with each edge
// two additional vertices that define the left and right triangle.
// depending on the order in which the edge vertices are queried
// left and right switch as to always present a consistent view.

template <typename index_t = unsigned int> class static_winged_edges {
  struct entry_t {
    uint64_t index;
    index_t left;
    index_t right;
  };

  const static uint64_t C = UINT64_C(0xA9C7126E7144B399);
  const static uint64_t EMPTY = UINT64_C(0xFFFFFFFFFFFFFFFF);
  const static uint64_t DELETED = UINT64_C(0xFFFFFFFFFFFFFFFE);

  uint64_t digits;
  uint64_t mask;
  std::vector<entry_t> table;
  size_t load;
  size_t resize_threshold;

  static uint64_t calc_digits(size_t s) {
    uint64_t i = 1;
    while ((1u << i) < s) {
      i += 1u;
    }
    return i;
  }

  uint64_t triangle_index(uint64_t i, uint64_t j) const {
    return i * (i + 1u) / 2u + j;
  }

  uint64_t scramble(uint64_t x) const {
    x ^= x >> (64u - digits);
    return C * x >> (64u - digits);
  }

#define STATIC_WINGED_EDGES_FIND(I, J)                                         \
  bool order = I > J;                                                          \
  uint64_t index = order ? triangle_index(I, J) : triangle_index(J, I);        \
  uint64_t h = scramble(index);                                                \
  uint64_t h_deleted = EMPTY;                                                  \
  while (table[h].index != index && table[h].index != EMPTY) {                 \
    if (table[h].index == DELETED && h_deleted == EMPTY) {                     \
      h_deleted = h;                                                           \
    }                                                                          \
    h = (h + 1u) & mask;                                                       \
  }                                                                            \
  if (table[h].index == EMPTY && h_deleted != EMPTY) {                         \
    h = h_deleted;                                                             \
  }

  void setRight(index_t i, index_t j, index_t value) {
    STATIC_WINGED_EDGES_FIND(i, j)

    if (table[h].index >= DELETED) {
      table[h].index = index;
      load += 1;
    }

    if (order) {
      table[h].right = value;
    } else {
      table[h].left = value;
    }
    if (load > resize_threshold) {
      double_size();
    }
  }

  void setLeft(index_t i, index_t j, index_t value) {
    STATIC_WINGED_EDGES_FIND(i, j)

    if (table[h].index >= DELETED) {
      table[h].index = index;
      load += 1;
    }

    if (order) {
      table[h].left = value;
    } else {
      table[h].right = value;
    }
    if (load > resize_threshold) {
      double_size();
    }
  }

  void remove(index_t i, index_t j) {
    STATIC_WINGED_EDGES_FIND(i, j)
    if (table[h].index == index) {
      table[h].index = DELETED;
      table[h].left = NONE;
      table[h].right = NONE;
      load -= 1;
    }
  }

  void double_size() {
    digits += 1;
    mask = (1u << digits) - 1u;
    resize_threshold = (1u << digits) * 3 / 4;

    std::vector<entry_t> old = std::move(table);
    table.clear();
    table.resize(1u << digits, entry_t{EMPTY, NONE, NONE});
    for (size_t i = 0; i < old.size(); ++i) {
      if (old[i].index < DELETED) {
        uint64_t h = scramble(old[i].index);
        while (table[h].index != EMPTY) {
          h = (h + 1u) & mask;
        }
        table[h] = old[i];
      }
    }
  }

public:
  const static index_t NONE = std::numeric_limits<index_t>::max();

  explicit static_winged_edges(size_t capacity = 128)
      : digits(calc_digits(capacity)), mask((1u << digits) - 1u),
        table(1u << digits, entry_t{EMPTY, NONE, NONE}), load(0),
        resize_threshold(capacity * 3 / 4) {}

  explicit static_winged_edges(const std::vector<index_t> &indices)
      : digits(calc_digits(3 * indices.size() / 2)), mask((1u << digits) - 1u),
        table(1u << digits, entry_t{EMPTY, NONE, NONE}), load(0),
        resize_threshold((1u << digits) * 3 / 4)

  {
    for (size_t i = 0; i < indices.size(); i += 3) {
      for (size_t j = 0; j < 3; ++j) {
        index_t from = indices[i + j];
        index_t to = indices[i + (j + 1) % 3];
        index_t r = indices[i + (j + 2) % 3];
        setRight(from, to, r);
      }
    }
  }

  index_t right(index_t i, index_t j) const {
    STATIC_WINGED_EDGES_FIND(i, j)

    if (table[h].index == index) {
      if (order) {
        return table[h].right;
      } else {
        return table[h].left;
      }
    } else {
      return NONE;
    }
  }

  index_t left(index_t i, index_t j) const {
    STATIC_WINGED_EDGES_FIND(i, j)

    if (table[h].index == index) {
      if (order) {
        return table[h].left;
      } else {
        return table[h].right;
      }
    } else {
      return NONE;
    }
  }

  index_t opposing(index_t i, index_t j, index_t x) const {
    STATIC_WINGED_EDGES_FIND(i, j)

    if (table[h].index == index) {
      if (table[h].right == x) {
        return table[h].left;
      } else if (table[h].left == x) {
        return table[h].right;
      } else {
        return NONE;
      }
    } else {
      return NONE;
    }
  }
#undef STATIC_WINGED_EDGES_FIND
};

} // namespace nav_util

#endif

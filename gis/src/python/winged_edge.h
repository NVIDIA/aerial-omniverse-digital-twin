/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef WINGED_EDGE_H
#define WINGED_EDGE_H

#include <unordered_map>
#include <vector>
#include <cassert>

template <typename index_t = unsigned int> struct vertex_map {
  static const index_t NONE = ~index_t(0);
  struct entry_t {
    index_t vertex;
    index_t next;
  };
  std::vector<index_t> vertices;
  std::vector<entry_t> list;

  void ensure_size(index_t i) {
    if (vertices.size() <= i) {
      vertices.resize(i + 1, index_t(NONE));
    }
  }

  // look for en existing entry or add one
  index_t find(index_t from, index_t to) {
    ensure_size(std::max(from, to));
    if (vertices[from] == NONE) {
      // this is the first entry for this vertex
      vertices[from] = list.size();
      list.push_back(entry_t{to, NONE});
      return vertices[from];
    } else {
      // find the end of the list
      index_t i = vertices[from];
      while (list[i].next != NONE && list[i].vertex != to) {
        i = list[i].next;
      }
      if (list[i].vertex != to) {
        // if the vertex isn't already there extend the chain
        list[i].next = list.size();
        list.push_back(entry_t{to, NONE});
      }
      return i;
    }
  }

  void addEdge(index_t src, index_t dst) {
    find(src, dst);
    find(dst, src);
  }

  void splitEdge(index_t src, index_t dst, index_t split) {
    list[find(src, dst)].vertex = split;
    list[find(dst, src)].vertex = split;
    find(split, src);
    find(split, dst);
  }

  struct iterator {
    vertex_map *map;
    index_t i;
    index_t operator*() { return map->list[i].vertex; }
    iterator &operator++() {
      if (i != NONE) {
        i = map->list[i].next;
      }
      return *this;
    }
    explicit operator bool() { return i != NONE; }
  };

  iterator start(index_t i) {
    if (i < vertices.size()) {
      return iterator{this, vertices[i]};
    } else {
      return iterator{this, NONE};
    }
  }
  bool connected(index_t i) {
    if (i < vertices.size()) {
      return vertices[i] != NONE;
    } else {
      return false;
    }
  }
};

uint64_t triangle_index(uint64_t i, uint64_t j) {
  return i * (i + 1u) / 2u + j;
}

uint64_t triangle_index_ordered(uint64_t a, uint64_t b) {
  if (b < a) {
    return triangle_index(a, b) << 1u;
  } else {
    return (triangle_index(b, a) << 1u) | 1u;
  }
}

template <typename index_t = unsigned int> class edge_set {
  constexpr static uint64_t EMPTY = UINT64_C(0xFFFFFFFFFFFFFFFF);
  constexpr static uint64_t DELETED = UINT64_C(0xFFFFFFFFFFFFFFFE);
  constexpr static uint64_t C = UINT64_C(0xA9C7126E7144B399);

  struct entry_t {
    uint64_t index;
  };

  uint64_t digits = 8;
  uint64_t mask;
  std::vector<entry_t> table;
  uint64_t load = 0;
  uint64_t deleted = 0;

  void rehash(int change) {
    digits += change;
    mask = (1u << digits) - 1u;

    std::vector<entry_t> old = std::move(table);
    table.clear();
    table.resize(1u << digits, entry_t{EMPTY});
    for (size_t i = 0; i < old.size(); ++i) {
      if (old[i].index < DELETED) {
        uint64_t h = scramble(old[i].index);
        while (table[h].index != EMPTY) {
          h = (h + 1u) & mask;
        }
        table[h] = old[i];
      }
    }
    load -= deleted;
    deleted = 0;
  }

  uint64_t scramble(uint64_t x) const {
    x ^= x >> (64u - digits);
    return C * x >> (64u - digits);
  }

  size_t find(uint64_t h) const {
    uint64_t i = scramble(h) & mask;
    uint64_t i_deleted = EMPTY;
    while (table[i].index != h && table[i].index != EMPTY) {
      if (table[i].index == DELETED) {
        i_deleted = i;
      }
      i = (i + 1u) & mask;
    }
    if (table[i].index == EMPTY && i_deleted != EMPTY) {
      return i_deleted;
    } else {
      return i;
    }
  }

public:
  edge_set() : mask((1u << digits) - 1u), table(1u << digits, entry_t{EMPTY}) {}

  void insert(index_t from, index_t to) {
    uint64_t h = triangle_index_ordered(from, to);
    uint64_t idx = find(h);
    if (table[idx].index != h) {
      if (table[idx].index == DELETED) {
        deleted -= 1;
      } else {
        load += 1;
      }
      table[idx].index = h;
      if (4 * load > 3 * table.size()) {
        if (4 * deleted > load) {
          // if the table contains lots of deleted entries
          // just "defrag" the table
          rehash(0);
        } else {
          // otherwise resize
          rehash(1);
        }
      }
    }
  }
  void remove(index_t from, index_t to) {
    uint64_t h = triangle_index_ordered(from, to);
    uint64_t idx = find(h);
    if (table[idx].index == h) {
      deleted += 1;
      table[idx].index = DELETED;
    }
  }
  bool contains(index_t from, index_t to) const {
    uint64_t h = triangle_index_ordered(from, to);
    uint64_t idx = find(h);
    return table[idx].index == h;
  }
};

template <typename index_t = unsigned int> class static_winged_edges {
  struct entry_t {
    uint64_t index;
    index_t bigger;
    index_t left;
    index_t right;
  };

  const static uint64_t C = UINT64_C(0xA9C7126E7144B399);
  const static uint64_t EMPTY = UINT64_C(0xFFFFFFFFFFFFFFFF);
  const static uint64_t DELETED = UINT64_C(0xFFFFFFFFFFFFFFFE);

  uint64_t digits;
  uint64_t mask;
  std::vector<entry_t> table;
  size_t load = 0;
  size_t deleted = 0;
  size_t resize_threshold;

  static uint64_t calc_digits(size_t s) {
    uint64_t i = 1;
    while ((1u << i) < s) {
      i += 1u;
    }
    return i;
  }

  uint64_t scramble(uint64_t x) const {
    x ^= x >> (64u - digits);
    return C * x >> (64u - digits);
  }

  std::tuple<uint64_t, uint64_t, bool> find(index_t a, index_t b) const {
    bool order = a > b;
    uint64_t index = order ? triangle_index(a, b) : triangle_index(b, a);
    uint64_t h = scramble(index);
    uint64_t h_deleted = EMPTY;
    while (table[h].index != index && table[h].index != EMPTY) {
      if (table[h].index == DELETED && h_deleted == EMPTY) {
        h_deleted = h;
      }
      h = (h + 1u) & mask;
    }
    if (table[h].index == EMPTY && h_deleted != EMPTY) {
      h = h_deleted;
    }
    return std::make_tuple(h, index, order);
  }

  std::tuple<uint64_t, uint64_t, bool> insert(index_t i, index_t j) {
    auto [h, index, order] = find(i, j);
    if (table[h].index >= DELETED) {
      if (table[h].index == DELETED) {
        deleted -= 1;
      }
      load += 1;
      table[h].index = index;
      table[h].bigger = std::max(i, j);
    }
    return std::make_tuple(h, index, order);
  }

  void double_size() {
    digits += 1;
    mask = (1u << digits) - 1u;
    resize_threshold = (1u << digits) * 3 / 4;

    std::vector<entry_t> old = std::move(table);
    table.clear();
    table.resize(1u << digits, entry_t{EMPTY, 0, NONE, NONE});
    for (size_t i = 0; i < old.size(); ++i) {
      if (old[i].index < DELETED) {
        uint64_t h = scramble(old[i].index);
        while (table[h].index != EMPTY) {
          h = (h + 1u) & mask;
        }
        table[h] = old[i];
      }
    }
    deleted = 0;
  }

public:
  const static index_t NONE = std::numeric_limits<index_t>::max();

  void remove(index_t i, index_t j) {
    auto [h, index, order] = find(i, j);
    if (table[h].index == index) {
      table[h].index = DELETED;
      table[h].bigger = 0;
      table[h].left = NONE;
      table[h].right = NONE;
      load -= 1;
      deleted += 1;
    }
  }

  explicit static_winged_edges(size_t capacity = 128)
      : digits(calc_digits(capacity)), mask((1u << digits) - 1u),
        table(1u << digits, entry_t{EMPTY, 0, NONE, NONE}),
        resize_threshold(capacity * 3 / 4) {}

  explicit static_winged_edges(const std::vector<index_t> &indices)
      : digits(calc_digits(3 * indices.size() / 2)), mask((1u << digits) - 1u),
        table(1u << digits, entry_t{EMPTY, 0, NONE, NONE}),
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

  void setRight(index_t i, index_t j, index_t value) {
    // this would insert a degenerate triangle
    assert(i != value && j != value);

    auto [h, index, order] = insert(i, j);

    if (order) {
      table[h].right = value;
    } else {
      table[h].left = value;
    }
    if (load + deleted > resize_threshold) {
      double_size();
    }
  }

  void setLeft(index_t i, index_t j, index_t value) {
    // this would insert a degenerate triangle
    assert(i != value && j != value);

    auto [h, index, order] = insert(i, j);

    if (order) {
      table[h].left = value;
    } else {
      table[h].right = value;
    }
    if (load + deleted > resize_threshold) {
      double_size();
    }
  }

  index_t right(index_t i, index_t j) const {
    auto [h, index, order] = find(i, j);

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
    auto [h, index, order] = find(i, j);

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
    auto [h, index, order] = find(i, j);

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

  void splitEdge(index_t from, index_t to, index_t point) {
    index_t oldleft = left(from, to);
    index_t oldright = right(from, to);

    // update existing edges and add new ones
    if (oldleft != NONE) {
      setLeft(from, point, oldleft);
      setLeft(point, to, oldleft);

      setRight(from, oldleft, point);
      setRight(oldleft, to, point);

      setLeft(point, oldleft, from);
      setRight(point, oldleft, to);
    }
    if (oldright != NONE) {
      setRight(point, to, oldright);
      setRight(from, point, oldright);

      setLeft(from, oldright, point);
      setLeft(oldright, to, point);

      setLeft(point, oldright, to);
      setRight(point, oldright, from);
    }
    remove(from, to);
  }

  void splitTriangle(index_t a, index_t b, index_t c, index_t p) {
#define REWIRE_TRI(A, B, C, P)                                                 \
  if (right(A, B) == C) {                                                      \
    setRight(A, B, P);                                                         \
    setRight(B, P, A);                                                         \
    setRight(P, A, B);                                                         \
  } else if (left(A, B) == C) {                                                \
    setLeft(A, B, P);                                                          \
    setLeft(B, P, A);                                                          \
    setLeft(P, A, B);                                                          \
  } else {                                                                     \
  }

    REWIRE_TRI(a, b, c, p)
    REWIRE_TRI(b, c, a, p)
    REWIRE_TRI(c, a, b, p)

#undef REWIRE_TRI
  }

  bool removeTriangle(index_t a, index_t b, index_t c) {
    const bool ab_right = right(a, b) == c;
    const bool ab_left = left(a, b) == c;
    const bool bc_right = right(b, c) == a;
    const bool bc_left = left(b, c) == a;
    const bool ca_right = right(c, a) == b;
    const bool ca_left = left(c, a) == b;

    if (!(ab_right || ab_left) || !(bc_right || bc_left) ||
        !(ca_right || ca_left)) {
      return false;
    }

    if (ab_right) {
      setRight(a, b, NONE);
    } else {
      setLeft(a, b, NONE);
    }
    if (bc_right) {
      setRight(b, c, NONE);
    } else {
      setLeft(b, c, NONE);
    }
    if (ca_right) {
      setRight(c, a, NONE);
    } else {
      setLeft(c, a, NONE);
    }

    return true;
  }

  void addTriangle(index_t a, index_t b, index_t c) {
    setRight(a, b, c);
    setRight(b, c, a);
    setRight(c, a, b);
  }

  std::vector<index_t> toTriangles() const {
    std::vector<index_t> indices;
    for (size_t i = 0; i < table.size(); ++i) {
      if (table[i].index < DELETED) {
        index_t from = table[i].bigger;
        index_t to = table[i].index - triangle_index(from, 0);
        if (table[i].left < to) {
          indices.push_back(table[i].left);
          indices.push_back(to);
          indices.push_back(from);
        }
        if (table[i].right < to) {
          indices.push_back(table[i].right);
          indices.push_back(from);
          indices.push_back(to);
        }
      }
    }
    return indices;
  }

  struct edge_iterator {
    using iter_t = typename std::vector<entry_t>::const_iterator;
    iter_t iter;
    iter_t end;
    edge_iterator(iter_t i, iter_t e) : iter(i), end(e) {}
    std::array<index_t, 4> operator*() const {
      return std::array<index_t, 4>{
          iter->bigger, index_t(iter->index - triangle_index(iter->bigger, 0)),
          iter->left, iter->right};
    }
    edge_iterator &operator++() {
      do {
        ++iter;
      } while (iter < end && iter->index >= DELETED);
      return *this;
    }

    edge_iterator operator++(int) {
      auto tmp = *this;
      ++*this;
      return tmp;
    }

    bool operator==(const edge_iterator &other) const {
      return this->iter == other.iter;
    }
    bool operator!=(const edge_iterator &other) const {
      return this->iter != other.iter;
    }
  };

  edge_iterator begin() const {
    auto iter = table.begin();
    while (iter < table.end() && iter->index >= DELETED) {
      ++iter;
    }
    return edge_iterator(iter, table.end());
  }
  edge_iterator end() const { return edge_iterator(table.end(), table.end()); }
};

#endif

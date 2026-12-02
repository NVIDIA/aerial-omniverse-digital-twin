/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef NAVIGATION_MESH_H
#define NAVIGATION_MESH_H

#include <algorithm>
#include <array>
#include <vector>
#include <queue>
#include <type_traits>
#include <random>
#include <optional>

#include "bvh2d.h"
#include "winged_edge.h"
#include "clip.h"
#include "compact_mesh.h"
#include "component_labeling.h"

namespace navmesh {

// Locations are a 3d coordinate + information about the associated
// geometry (triangle, edge, vertex)
// Location objects are only valid for the NavigationMesh they came from
template <typename coord_t, typename index_t> struct Location_t {
  using vec_t = std::array<coord_t, 3>;

  // creates an unspecified location
  Location_t();

  // true if a valid location otherwise false
  explicit operator bool() const;

  // access coordinates 0,1,2
  coord_t operator[](int i) const;

  // convert to array type
  explicit operator vec_t() const;

private:
  // nothing to see here
  enum kind_t { NONE = 0, VERTEX = 1, EDGE = 2, TRIANGLE = 3 };

  vec_t position;
  std::array<index_t, 3> indices;
  kind_t kind;

  kind_t getKind() const;
  index_t vertex() const;
  std::tuple<index_t, index_t, index_t> edge() const;
  bool contains_vertex(index_t idx) const;
  bool contains_edge(std::tuple<index_t, index_t, index_t> edge) const;
  bool same_triangle(const Location_t &other) const;

  template <typename T, typename Y> friend class NavigationMesh;
};

template <typename coord_t = float, typename index_t = unsigned int>
class NavigationMesh {
public:
  using Location = Location_t<coord_t, index_t>;
  using vec_t = typename Location::vec_t;
  using random_engine = std::default_random_engine;

  // constructor
  // T can be a floating point scalar type in which case three consecutive
  // elements are interpreted as a 3d vector
  // otherwise T should be a vector type (has .x, .y, .z members or a
  // operator[])
  template <typename T, typename I>
  NavigationMesh(const std::vector<T> &in_vertices,
                 const std::vector<I> &in_indices);

  // apply the clip planes to this navigation mesh and return the clipped
  // version
  NavigationMesh applyBounds(coord_t *clip_planes,
                             index_t clip_plane_count) const;

  bool empty() const;

  // returns true if both locations are valid and can be connected by a path
  bool isReachable(Location a, Location b) const;

  // find a matching triangle in the x-y plane and project onto it along the z
  // axis. if multiple triangles contain the xy coordinate the one with the
  // closest z projection is returned
  template <typename T> Location closestLocation(const T &v) const;
  Location closestLocation(coord_t x, coord_t y, coord_t z) const;

  // same as above but within the same component
  template <typename T>
  Location closestReachableLocation(Location loc, const T &v) const;
  Location closestReachableLocation(Location loc, coord_t x, coord_t y,
                                    coord_t z) const;

  // find the closest vertex even if there is no overlap in the xy plane
  template <typename T> Location closestLocationSnap(const T &v) const;
  Location closestLocationSnap(coord_t x, coord_t y, coord_t z) const;

  // like closestLocationSnap but only find vertices that are reachable from loc
  template <typename T>
  Location closestReachableLocationSnap(Location loc, const T &v) const;
  Location closestReachableLocationSnap(Location loc, coord_t x, coord_t y,
                                        coord_t z) const;

  // randomly pick a location on the mesh
  Location randomLocation();

  // randomly pick a location on the mesh that is reachable from loc
  Location randomReachableLocation(Location loc);

  // find an a* path along the vertices and edges of the mesh
  // std::optional<std::vector<Location>> a_star(Location from, Location to)
  // const;

  struct one {
    coord_t operator()(index_t) const { return 1; }
  };

  // find an a* path along the vertices and edges of the mesh
  template <typename F = one>
  std::optional<std::vector<Location>> a_star(Location from, Location to,
                                              F f = one{}) const;

  // try to draw a straight line (in the x-y plane) only if the path is not
  // interrupted
  std::optional<std::vector<Location>> straightPath(Location from,
                                                    Location to) const;

  // try to draw a straight line (in the x-y plane) only if the path is not
  // interrupted, also returns the weight according to the weight function f
  template <typename F>
  std::optional<std::tuple<std::vector<Location>, coord_t>>
  straightPath(Location from, Location to, F f) const;

  // try to replace segments of the path by straighter ones. This is mostly
  // meant to "denoise" an a* path
  std::vector<Location>
  straightenPath(const std::vector<Location> &nodes) const;

  // sample path at equal distances
  std::vector<vec_t> samplePathEqualDistance(const std::vector<Location> &path,
                                             coord_t dx) const;

  // accessors for the underlying triangle mesh
  const std::vector<coord_t> &getVertices() const { return vertices; }
  const std::vector<index_t> &getIndices() const { return indices; }
  // per vertex component array. Vertices that have the same int value are
  // connected
  const std::vector<int> &getVertexComponents() const { return components; }

  index_t getTriangleIndex(Location loc) const;

  void randomSeed(random_engine::result_type seed);

private:
  NavigationMesh(const std::vector<coord_t> &in_vertices,
                 const std::vector<index_t> &in_indices,
                 const std::vector<index_t> &in_triangles);

  // nothing to see here
  using winged_t = nav_util::static_winged_edges<index_t>;

  std::vector<index_t> indices;
  std::vector<coord_t> vertices;
  std::vector<index_t> triangle_payload;
  std::vector<int> components;

  std::vector<index_t> vertex_edge_offset;
  std::vector<index_t> vertex_edges;

  std::vector<index_t> triangle_offset;
  std::vector<index_t> triangle_table;

  winged_t wingedEdges;
  std::vector<int> triangle_by_component;
  std::vector<int> component_offset;
  std::vector<coord_t> triangle_cumulative_weight;
  std::vector<bvh2d::bvh_node> bvh;
  random_engine rnd;

  void build_edge_table();
  void build_triangle_table();
  index_t pick_random_triangle(index_t from, index_t to);
  vec_t uniform_bary();
  coord_t triangle_weight(index_t i) const;
  index_t find_triangle(index_t a, index_t b, index_t c) const;
  index_t getTriangleIndex(index_t a, index_t b, index_t c) const;
  vec_t v(index_t i) const;
  vec_t diff(const vec_t &a, const vec_t &b) const;
  vec_t axpy(coord_t a, const vec_t &x, const vec_t &y) const;
  coord_t dot3(const vec_t &a, const vec_t &b) const;
  vec_t cross(const vec_t &a, const vec_t &b) const;
  coord_t cross2(const vec_t &a, const vec_t &b) const;
  vec_t lerp(const vec_t &a, const vec_t &b, coord_t s) const;
  vec_t berp(const vec_t &a, const vec_t &b, const vec_t &c,
             const vec_t &uvw) const;
  coord_t dist(const vec_t &a, const vec_t &b) const;
  bool in_triangle_xy(const vec_t &a, const vec_t &b, const vec_t &c,
                      const vec_t &p) const;
  vec_t bary_xy(const vec_t &a, const vec_t &b, const vec_t &c,
                const vec_t &p) const;
  vec_t snap_to_line(const vec_t &a, const vec_t &b, const vec_t &p) const;
  vec_t plane_axis(const vec_t &from, const vec_t &to) const;
  coord_t plane_dist(const vec_t &axis, const vec_t &base,
                     const vec_t &point) const;
  Location make_vertex_location(index_t a, index_t b, index_t c) const;
  Location make_edge_location(index_t a, index_t b, index_t c, coord_t wa,
                              coord_t wb) const;
  Location make_edge_location(index_t a, index_t b, index_t c, vec_t p) const;
  template <typename T>
  Location make_triangle_location(const std::array<index_t, 3> idx,
                                  const T &pos0) const;
  template <typename T>
  Location make_triangle_location(index_t a, index_t b, index_t c,
                                  const T &pos0) const;
  Location from_vertex(Location cur, const vec_t &dir, const vec_t &axis,
                       const vec_t &base) const;
  Location edge_to_edge(const vec_t &axis, const vec_t &base, index_t a,
                        index_t b, index_t c) const;
  Location from_edge(Location cur, const vec_t &dir, const vec_t &axis,
                     const vec_t &base) const;
  Location from_triangle(Location cur, const vec_t &dir, const vec_t &axis,
                         const vec_t &base) const;
  Location step(Location cur, const vec_t &dir, const vec_t &axis,
                const vec_t &base) const;
  bool arrived(Location cur, Location to) const;
};

#include "NavigationMesh.impl"

} // namespace navmesh

#endif
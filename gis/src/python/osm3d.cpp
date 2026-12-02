/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <osmium/io/any_input.hpp>
#include <osmium/osm/node.hpp>
#include <osmium/osm/relation.hpp>
#include <osmium/osm/way.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

using vec3_t = std::array<double, 3>;
using osm_id_t = osmium::object_id_type;
static_assert(sizeof(vec3_t) == sizeof(double[3]),
              "vec3_t must be densely packed for zero-copy numpy wrapping");

constexpr double DEFAULT_LEVEL_HEIGHT_M = 3.0;
constexpr long DEFAULT_BUILDING_LEVELS = 1;
// footprint bins for untagged buildings (deterministic).
constexpr double HOUSE_AREA_M2 = 200.0;
constexpr double ONE_LEVEL_BUILDING_AREA_M2 = 20.0;
// straightAngleThreshold = 175.5° → tan(180° - 175.5°) = tan(4.5°).
constexpr double STRAIGHT_ANGLE_TAN = 0.07870170744843033;
constexpr double DEG_TO_RAD = 0.017453292519943295;
constexpr double METERS_PER_DEG_LAT = 111320.0;

template <typename T> py::array_t<T> package_vector(const std::vector<T> &v) {
  return py::array_t<T>(v.size(), v.data());
}

template <typename T, std::size_t N>
py::array_t<T> package_vector(const std::vector<std::array<T, N>> &v) {
  if (v.empty()) {
    // Explicit ShapeContainer: the single-argument {0, N} form is ambiguous
    // under GCC 13 between this and the array_t(buffer_info&) overload.
    return py::array_t<T>(py::array::ShapeContainer{std::size_t{0}, N});
  }
  return py::array_t<T>({v.size(), N}, v[0].data());
}

double parse_double_tag(const char *value, double default_value) {
  if (!value)
    return default_value;
  char *end = nullptr;
  const double parsed = std::strtod(value, &end);
  return (end == value) ? default_value : parsed;
}

long parse_long_tag(const char *value, long default_value) {
  if (!value)
    return default_value;
  char *end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  return (end == value) ? default_value : parsed;
}

bool is_extrudable_building_tag(const char *val) {
  return val && std::strcmp(val, "no") != 0;
}

double signed_area_xy(const std::vector<vec3_t> &poly) {
  const std::size_t n = poly.size();
  if (n < 3)
    return 0.0;
  double area = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto &a = poly[i];
    const auto &b = poly[(i + 1) % n];
    area += a[0] * b[1] - b[0] * a[1];
  }
  return 0.5 * area;
}

void ensure_winding(std::vector<vec3_t> &poly, bool want_ccw) {
  const bool is_ccw = signed_area_xy(poly) > 0.0;
  if (is_ccw != want_ccw) {
    std::reverse(poly.begin(), poly.end());
  }
}

// Drop consecutive duplicate XY positions (open ring, no closing vertex).
void dedupe_consecutive_ring(std::vector<vec3_t> &ring) {
  if (ring.size() < 2) {
    return;
  }
  std::vector<vec3_t> out;
  out.reserve(ring.size());
  out.push_back(ring.front());
  for (std::size_t i = 1; i < ring.size(); ++i) {
    const double dx = ring[i][0] - out.back()[0];
    const double dy = ring[i][1] - out.back()[1];
    if (dx * dx + dy * dy > 0.0) {
      out.push_back(ring[i]);
    }
  }
  ring.swap(out);
}

// Polygon.removeStraightAngles: drop verts that form a near-180° corner.
void remove_collinear_ring(std::vector<vec3_t> &ring) {
  const std::size_t n0 = ring.size();
  if (n0 < 3) {
    return;
  }

  auto at = [&](std::size_t i) -> const vec3_t & { return ring[i % n0]; };

  double ux = at(0)[0] - at(n0 - 1)[0];
  double uy = at(0)[1] - at(n0 - 1)[1];

  std::vector<std::size_t> kept_indices;
  kept_indices.reserve(n0);
  for (std::size_t i = 0; i < n0; ++i) {
    const double _ux = ux;
    const double _uy = uy;
    ux = at(i + 1)[0] - at(i)[0];
    uy = at(i + 1)[1] - at(i)[1];

    const bool zero_edge = (ux == 0.0 && uy == 0.0);
    const double dot = _ux * ux + _uy * uy;
    const double cross = _ux * uy - _uy * ux;
    const bool straight =
        zero_edge || (dot != 0.0 && std::abs(cross / dot) < STRAIGHT_ANGLE_TAN);

    if (!straight) {
      kept_indices.push_back(i);
    }
  }

  if (kept_indices.size() == n0) {
    return;
  }
  if (kept_indices.size() < 3) {
    ring.clear();
    return;
  }
  std::vector<vec3_t> out;
  out.reserve(kept_indices.size());
  for (std::size_t i : kept_indices) {
    out.push_back(ring[i]);
  }
  ring.swap(out);
}

// Footprint prep before extrude. Returns false if ring is unusable.
bool sanitize_ring(std::vector<vec3_t> &ring) {
  dedupe_consecutive_ring(ring);
  remove_collinear_ring(ring);
  return ring.size() >= 3;
}

struct BuildingHeights {
  double base;
  double top;
};

const char *tag_get(const std::unordered_map<std::string, std::string> &tags,
                    const char *key) {
  auto it = tags.find(key);
  return it == tags.end() ? nullptr : it->second.c_str();
}

bool tag_equals(const std::unordered_map<std::string, std::string> &tags,
                const char *key, const char *value) {
  const char *v = tag_get(tags, key);
  return v && std::strcmp(v, value) == 0;
}

// Extrudable building:part (anything except absent / "no").
bool has_extrudable_part_tag(
    const std::unordered_map<std::string, std::string> &tags) {
  const char *part = tag_get(tags, "building:part");
  return part && std::strcmp(part, "no") != 0;
}

bool is_part_no(const std::unordered_map<std::string, std::string> &tags) {
  return tag_equals(tags, "building:part", "no");
}

// Approximate footprint area in m² from a lon/lat ring (equirectangular).
double ring_area_m2(const std::vector<vec3_t> &ring) {
  if (ring.size() < 3) {
    return 0.0;
  }
  double lat0 = 0.0;
  for (const auto &p : ring) {
    lat0 += p[1];
  }
  lat0 /= static_cast<double>(ring.size());
  const double m_per_deg_lon = METERS_PER_DEG_LAT * std::cos(lat0 * DEG_TO_RAD);

  double area = 0.0;
  for (std::size_t i = 0; i < ring.size(); ++i) {
    const auto &a = ring[i];
    const auto &b = ring[(i + 1) % ring.size()];
    const double ax = a[0] * m_per_deg_lon;
    const double ay = a[1] * METERS_PER_DEG_LAT;
    const double bx = b[0] * m_per_deg_lon;
    const double by = b[1] * METERS_PER_DEG_LAT;
    area += ax * by - bx * ay;
  }
  return std::abs(area) * 0.5;
}

long default_levels_from_area_m2(double area_m2) {
  if (area_m2 <= ONE_LEVEL_BUILDING_AREA_M2) {
    return 1;
  }
  if (area_m2 <= HOUSE_AREA_M2) {
    return 2;
  }
  return 3;
}

BuildingHeights resolve_heights_from_tags(
    const std::unordered_map<std::string, std::string> &tags,
    double footprint_area_m2 = -1.0) {
  const char *height_tag = tag_get(tags, "height");
  const char *levels_tag = tag_get(tags, "building:levels");

  long levels = DEFAULT_BUILDING_LEVELS;
  if (levels_tag) {
    levels = parse_long_tag(levels_tag, DEFAULT_BUILDING_LEVELS);
  } else if (!height_tag && footprint_area_m2 >= 0.0) {
    levels = default_levels_from_area_m2(footprint_area_m2);
  }

  const double level_height =
      DEFAULT_LEVEL_HEIGHT_M * static_cast<double>(levels);
  const double top = parse_double_tag(height_tag, level_height);

  const long min_level = parse_long_tag(tag_get(tags, "building:min_level"), 0);
  const double min_level_height =
      DEFAULT_LEVEL_HEIGHT_M * static_cast<double>(min_level);
  const double base =
      parse_double_tag(tag_get(tags, "min_height"), min_level_height);

  return {base, top};
}

std::string way_outline_key(osm_id_t id) {
  return "bldg_" + std::to_string(id);
}

std::string rel_outline_key(osm_id_t id) {
  return "poly_" + std::to_string(id);
}

// part_<id> / part_poly_<id>, or <outline>_part_<id> /
// <outline>_part_poly_<id>.
std::string part_mesh_key(const std::optional<std::string> &outline_key,
                          osm_id_t id, bool is_relation) {
  const std::string suffix =
      is_relation ? ("poly_" + std::to_string(id)) : std::to_string(id);
  if (outline_key) {
    return *outline_key + "_part_" + suffix;
  }
  return is_relation ? ("part_poly_" + std::to_string(id))
                     : ("part_" + std::to_string(id));
}

std::unordered_map<std::string, std::string>
copy_tags(const osmium::OSMObject &obj) {
  std::unordered_map<std::string, std::string> tags;
  for (const auto &tag : obj.tags()) {
    tags.emplace(tag.key(), tag.value());
  }
  return tags;
}

// rings[0] = outer (CCW), rings[1..] = holes (CW). Single-prism LOD1 shell.
// Returns nullopt if footprint sanitization leaves no usable outer ring.
std::optional<py::dict>
emit_prism(const std::vector<std::vector<vec3_t>> &rings_in,
           const BuildingHeights &h) {
  std::vector<std::vector<vec3_t>> rings;
  rings.reserve(rings_in.size());
  for (std::size_t i = 0; i < rings_in.size(); ++i) {
    std::vector<vec3_t> ring = rings_in[i];
    if (!sanitize_ring(ring)) {
      if (i == 0) {
        return std::nullopt; // outer unusable
      }
      continue; // drop bad holes
    }
    rings.push_back(std::move(ring));
  }
  if (rings.empty()) {
    return std::nullopt;
  }

  std::size_t total_verts = 0;
  for (const auto &ring : rings) {
    total_verts += ring.size();
  }

  std::vector<vec3_t> vertices;
  std::vector<std::uint32_t> poly_rings;
  std::vector<std::uint32_t> poly_indices;

  vertices.reserve(2 * total_verts + 4 * total_verts);
  poly_rings.reserve(2 * rings.size() + total_verts);
  poly_indices.reserve(2 + total_verts);

  poly_indices.push_back(static_cast<std::uint32_t>(poly_rings.size()));
  for (const auto &ring : rings) {
    poly_rings.push_back(static_cast<std::uint32_t>(vertices.size()));
    for (const auto &p : ring) {
      vertices.push_back({p[0], p[1], h.base});
    }
  }

  poly_indices.push_back(static_cast<std::uint32_t>(poly_rings.size()));
  for (const auto &ring : rings) {
    const std::size_t count = ring.size();
    poly_rings.push_back(static_cast<std::uint32_t>(vertices.size()));
    for (std::size_t i = 0; i < count; ++i) {
      const std::size_t j = count - 1 - i;
      vertices.push_back({ring[j][0], ring[j][1], h.top});
    }
  }

  for (const auto &ring : rings) {
    const std::size_t count = ring.size();
    for (std::size_t i = 0; i < count; ++i) {
      const std::size_t j = (i + 1) < count ? (i + 1) : 0;
      const auto &a = ring[i];
      const auto &b = ring[j];

      poly_indices.push_back(static_cast<std::uint32_t>(poly_rings.size()));
      poly_rings.push_back(static_cast<std::uint32_t>(vertices.size()));
      vertices.push_back({a[0], a[1], h.base});
      vertices.push_back({a[0], a[1], h.top});
      vertices.push_back({b[0], b[1], h.top});
      vertices.push_back({b[0], b[1], h.base});
    }
  }

  py::dict structure;
  structure["lod"] = 0;
  structure["polygon_vertices"] = package_vector(vertices);
  structure["polygon_rings"] = package_vector(poly_rings);
  structure["polygon_indices"] = package_vector(poly_indices);
  return structure;
}

struct WayRecord {
  std::vector<osm_id_t> node_ids;
  std::unordered_map<std::string, std::string> tags;

  bool closed() const {
    return node_ids.size() >= 4 && node_ids.front() == node_ids.back();
  }

  std::size_t n() const { return node_ids.size(); }
};

struct RelationMemberRecord {
  char type = '?';
  osm_id_t ref = 0;
  std::string role;
};

struct RelationRecord {
  std::vector<RelationMemberRecord> members;
  std::unordered_map<std::string, std::string> tags;
};

// ---------------------------------------------------------------------------
// Multipolygon relation assembly (open-way stitch + closed rings).
// ---------------------------------------------------------------------------

struct Linestring {
  std::string role;
  // Single closed way: parts empty, way_id set.
  std::optional<osm_id_t> way_id;
  // Open / multi-way: nodeId -> (wayId, traverse_forward)
  std::unordered_map<osm_id_t, std::pair<osm_id_t, bool>> parts;
  osm_id_t start = 0;
  // nullopt => closed ring
  std::optional<osm_id_t> end;

  static std::shared_ptr<Linestring> from_closed(std::string role,
                                                 osm_id_t wid) {
    auto ls = std::make_shared<Linestring>();
    ls->role = std::move(role);
    ls->way_id = wid;
    return ls;
  }

  static std::shared_ptr<Linestring> from_open(std::string role, osm_id_t wid,
                                               osm_id_t start_id,
                                               osm_id_t end_id) {
    auto ls = std::make_shared<Linestring>();
    ls->role = std::move(role);
    ls->parts[start_id] = {wid, true};
    ls->start = start_id;
    ls->end = end_id;
    return ls;
  }

  bool is_closed() const { return !end.has_value(); }

  // Returns true if the start endpoint was extended.
  bool extend(osm_id_t wid, osm_id_t way_start, osm_id_t way_end,
              bool connect_way_start) {
    osm_id_t key = 0;
    bool direct = true;
    bool extended_start = false;
    if (connect_way_start) {
      if (way_start == start) {
        key = way_end;
        direct = false;
        start = way_end;
        extended_start = true;
      } else {
        key = way_start;
        direct = true;
        end = way_end;
        extended_start = false;
      }
    } else {
      if (way_end == start) {
        key = way_start;
        direct = true;
        start = way_start;
        extended_start = true;
      } else {
        key = way_end;
        direct = false;
        end = way_start;
        extended_start = false;
      }
    }
    parts[key] = {wid, direct};
    return extended_start;
  }

  void close(osm_id_t wid, osm_id_t way_start, osm_id_t way_end) {
    const bool direct = end.has_value() && way_start == *end;
    parts[direct ? way_start : way_end] = {wid, direct};
    end.reset();
  }

  void connect(const Linestring &other, bool connect_to_start,
               const std::unordered_map<osm_id_t, WayRecord> &ways) {
    auto copy_keep = [&]() {
      for (const auto &kv : other.parts) {
        parts[kv.first] = kv.second;
      }
    };
    auto copy_reverse = [&]() {
      for (const auto &kv : other.parts) {
        const osm_id_t wid = kv.second.first;
        const bool direct = kv.second.second;
        const auto &w = ways.at(wid);
        const osm_id_t new_key =
            direct ? w.node_ids.back() : w.node_ids.front();
        parts[new_key] = {wid, !direct};
      }
    };

    if (connect_to_start) {
      if (other.end.has_value() && *other.end == start) {
        copy_keep();
        start = other.start;
      } else {
        copy_reverse();
        start = other.end.value_or(other.start);
      }
    } else {
      if (end.has_value() && other.start == *end) {
        copy_keep();
        end = other.end;
      } else {
        copy_reverse();
        end = other.start;
      }
    }
  }

  std::vector<osm_id_t>
  node_ids(const std::unordered_map<osm_id_t, WayRecord> &ways) const {
    std::vector<osm_id_t> out;
    if (way_id.has_value()) {
      const auto &w = ways.at(*way_id);
      out = w.node_ids;
      return out;
    }

    osm_id_t node_id = start;
    const osm_id_t break_id = end.value_or(start);
    while (true) {
      auto it = parts.find(node_id);
      if (it == parts.end()) {
        break;
      }
      const osm_id_t wid = it->second.first;
      const bool direct = it->second.second;
      const auto &w = ways.at(wid);
      const auto &nids = w.node_ids;
      if (direct) {
        for (std::size_t i = 0; i + 1 < nids.size(); ++i) {
          out.push_back(nids[i]);
        }
        node_id = nids.back();
      } else {
        for (std::size_t i = nids.size(); i-- > 1;) {
          out.push_back(nids[i]);
        }
        node_id = nids.front();
      }
      if (node_id == break_id) {
        if (end.has_value()) {
          out.push_back(node_id);
        }
        break;
      }
    }
    return out;
  }
};

using LinestringPtr = std::shared_ptr<Linestring>;

struct AssembledRing {
  std::string role;
  std::vector<vec3_t> coords;
  std::vector<osm_id_t> node_ids; // open ring (no duplicate closing node)
};

void bridge_linestrings(std::unordered_map<osm_id_t, LinestringPtr> &endpoints,
                        const std::unordered_map<osm_id_t, WayRecord> &ways,
                        const LinestringPtr &first, const LinestringPtr &second,
                        osm_id_t way_ref, osm_id_t start, osm_id_t end) {
  const bool prefer_first = first->parts.size() >= second->parts.size();
  LinestringPtr target = prefer_first ? first : second;
  LinestringPtr source = prefer_first ? second : first;
  const bool connect_way_start = prefer_first;
  const bool extended_start =
      target->extend(way_ref, start, end, connect_way_start);
  target->connect(*source, extended_start, ways);
  const osm_id_t endpoint =
      extended_start ? target->start : target->end.value_or(target->start);
  endpoints[endpoint] = target;
}

void close_or_bridge_linestrings(
    std::unordered_map<osm_id_t, LinestringPtr> &endpoints,
    std::vector<LinestringPtr> &polygons,
    const std::unordered_map<osm_id_t, WayRecord> &ways, osm_id_t way_ref,
    const WayRecord &way, osm_id_t start, osm_id_t end) {
  LinestringPtr first = endpoints[start];
  LinestringPtr second = endpoints[end];
  if (first.get() != second.get()) {
    bridge_linestrings(endpoints, ways, first, second, way_ref, start, end);
    endpoints.erase(start);
    endpoints.erase(end);
    return;
  }

  // Avoid accepting a degenerate two-edge ring.
  const auto &first_part = first->parts[first->start];
  const std::size_t first_size = ways.at(first_part.first).n();
  if (first->parts.size() > 1 || (first_size + way.n()) > 4) {
    first->close(way_ref, start, end);
    polygons.push_back(first);
  }
  endpoints.erase(start);
  endpoints.erase(end);
}

// Inner vs outer; empty role is the common OSM shorthand for outer.
std::string normalized_ring_role(const std::string &role) {
  return role == "inner" ? "inner" : "outer";
}

// Integrate one open way member into the endpoint / polygon stitch state.
void integrate_open_way(std::unordered_map<osm_id_t, LinestringPtr> &endpoints,
                        std::vector<LinestringPtr> &polygons,
                        const std::unordered_map<osm_id_t, WayRecord> &ways,
                        osm_id_t way_ref, const WayRecord &way,
                        const std::string &role) {
  const osm_id_t start = way.node_ids.front();
  const osm_id_t end = way.node_ids.back();
  const bool start_hit = endpoints.count(start) > 0;
  const bool end_hit = endpoints.count(end) > 0;

  if (start_hit && end_hit) {
    close_or_bridge_linestrings(endpoints, polygons, ways, way_ref, way, start,
                                end);
    return;
  }

  if (start_hit) {
    LinestringPtr l = endpoints[start];
    l->extend(way_ref, start, end, true);
    endpoints.erase(start);
    endpoints[end] = l;
    return;
  }

  if (end_hit) {
    LinestringPtr l = endpoints[end];
    l->extend(way_ref, start, end, false);
    endpoints.erase(end);
    endpoints[start] = l;
    return;
  }

  LinestringPtr l = Linestring::from_open(role, way_ref, start, end);
  endpoints[start] = l;
  endpoints[end] = l;
}

std::optional<AssembledRing> linestring_to_assembled_ring(
    const LinestringPtr &ls,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, vec3_t> &nodes) {
  auto nids = ls->node_ids(ways);
  // Stitched closed rings omit the duplicate closing node;
  // single closed ways include it. Normalize to a closed id list.
  if (nids.size() >= 3 && nids.front() != nids.back()) {
    nids.push_back(nids.front());
  }
  if (nids.size() < 4 || nids.front() != nids.back()) {
    return std::nullopt;
  }

  std::vector<vec3_t> coords;
  coords.reserve(nids.size() - 1);
  for (std::size_t i = 0; i + 1 < nids.size(); ++i) {
    auto nit = nodes.find(nids[i]);
    if (nit == nodes.end()) {
      return std::nullopt;
    }
    coords.push_back(nit->second);
  }
  if (coords.size() < 3) {
    return std::nullopt;
  }

  const bool want_ccw = (ls->role != "inner");
  ensure_winding(coords, want_ccw);
  std::vector<osm_id_t> open_ids(nids.begin(), nids.end() - 1);
  return AssembledRing{ls->role, std::move(coords), std::move(open_ids)};
}

// Assemble closed rings from multipolygon way members (open or closed).
// Returns empty if incomplete / broken (buildings reject broken multipolygons,
// matching acceptBroken = False).
std::vector<AssembledRing>
assemble_multipolygon_rings(const RelationRecord &rel,
                            const std::unordered_map<osm_id_t, WayRecord> &ways,
                            const std::unordered_map<osm_id_t, vec3_t> &nodes) {
  // Chains are stitched per normalized role: inner and outer rings may share
  // nodes, and bridging across roles would give the ring the wrong role.
  std::unordered_map<std::string, std::unordered_map<osm_id_t, LinestringPtr>>
      endpoints_by_role;
  std::vector<LinestringPtr> polygons;
  bool has_outer = false;

  for (const auto &member : rel.members) {
    if (member.type != 'w') {
      continue;
    }
    auto wit = ways.find(member.ref);
    if (wit == ways.end()) {
      continue; // incomplete member → may leave broken leftovers
    }
    const WayRecord &way = wit->second;
    if (way.node_ids.size() < 2) {
      continue;
    }

    const std::string &role = member.role;
    const std::string normalized = normalized_ring_role(role);
    if (normalized == "outer") {
      has_outer = true;
    }

    if (way.closed()) {
      polygons.push_back(Linestring::from_closed(role, member.ref));
      continue;
    }

    integrate_open_way(endpoints_by_role[normalized], polygons, ways,
                       member.ref, way, role);
  }

  const bool open_chains_left =
      std::any_of(endpoints_by_role.begin(), endpoints_by_role.end(),
                  [](const auto &entry) { return !entry.second.empty(); });

  // Buildings: reject broken leftovers (acceptBroken=False).
  if (!has_outer || open_chains_left || polygons.empty()) {
    return {};
  }

  std::vector<AssembledRing> rings;
  rings.reserve(polygons.size());
  for (const auto &ls : polygons) {
    auto ring = linestring_to_assembled_ring(ls, ways, nodes);
    if (!ring) {
      return {};
    }
    rings.push_back(std::move(*ring));
  }
  return rings;
}

// Even-odd ray cast in XY (lon/lat). Ring must not repeat the closing vertex.
bool point_in_ring(double x, double y, const std::vector<vec3_t> &ring) {
  if (ring.size() < 3) {
    return false;
  }
  bool inside = false;
  for (std::size_t i = 0, j = ring.size() - 1; i < ring.size(); j = i++) {
    const double xi = ring[i][0];
    const double yi = ring[i][1];
    const double xj = ring[j][0];
    const double yj = ring[j][1];
    const bool intersect =
        ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi);
    if (intersect) {
      inside = !inside;
    }
  }
  return inside;
}

std::optional<std::size_t>
smallest_containing_outer(const std::vector<vec3_t> &hole,
                          const std::vector<std::vector<vec3_t>> &outers) {
  if (hole.empty()) {
    return std::nullopt;
  }
  const double x = hole.front()[0];
  const double y = hole.front()[1];
  std::optional<std::size_t> best;
  double best_area = 0.0;
  for (std::size_t i = 0; i < outers.size(); ++i) {
    if (!point_in_ring(x, y, outers[i])) {
      continue;
    }
    const double area = std::abs(signed_area_xy(outers[i]));
    if (!best.has_value() || area < best_area) {
      best = i;
      best_area = area;
    }
  }
  return best;
}

std::vector<std::vector<std::vector<vec3_t>>>
assign_holes_to_outers(std::vector<std::vector<vec3_t>> &inners,
                       const std::vector<std::vector<vec3_t>> &outers) {
  std::vector<std::vector<std::vector<vec3_t>>> assigned(outers.size());
  for (auto &hole : inners) {
    auto outer_index = smallest_containing_outer(hole, outers);
    if (outer_index.has_value()) {
      assigned[*outer_index].push_back(std::move(hole));
    }
  }
  return assigned;
}

struct OutlineInfo {
  std::string key;
  std::vector<osm_id_t> node_ids;
  std::vector<vec3_t> outer_ring; // for containment
  const std::unordered_map<std::string, std::string> *tags = nullptr;
};

bool ring_from_closed_way(const std::vector<osm_id_t> &node_ids,
                          const std::unordered_map<osm_id_t, vec3_t> &nodes,
                          std::vector<vec3_t> &out_ring) {
  out_ring.clear();
  if (node_ids.size() < 4 || node_ids.front() != node_ids.back()) {
    return false;
  }
  out_ring.reserve(node_ids.size() - 1);
  for (std::size_t i = 0; i + 1 < node_ids.size(); ++i) {
    auto it = nodes.find(node_ids[i]);
    if (it == nodes.end()) {
      out_ring.clear();
      return false;
    }
    out_ring.push_back(it->second);
  }
  return out_ring.size() >= 3;
}

// Outer 0 keeps the bare key so single-outer relations and outline links are
// unchanged; additional outers are addressed independently as <key>_<index>.
std::string outer_sub_key(const std::string &base, std::size_t index) {
  return index == 0 ? base : base + "_" + std::to_string(index);
}

// Assemble multipolygon → one or more prism dicts under key / key_i.
void emit_multipolygon_prisms(
    const RelationRecord &rel,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, vec3_t> &nodes, const BuildingHeights &h,
    const std::string &key, py::dict &result,
    const std::unordered_set<std::string> *skipped_keys) {
  auto assembled = assemble_multipolygon_rings(rel, ways, nodes);
  if (assembled.empty()) {
    return;
  }

  std::vector<std::vector<vec3_t>> outers;
  std::vector<std::vector<vec3_t>> inners;
  for (auto &ring : assembled) {
    if (ring.role == "inner") {
      inners.push_back(std::move(ring.coords));
    } else {
      outers.push_back(std::move(ring.coords));
    }
  }
  if (outers.empty()) {
    return;
  }

  // Assign each inner to its smallest containing outer (skip uncontained).
  auto holes_per_outer = assign_holes_to_outers(inners, outers);

  for (std::size_t i = 0; i < outers.size(); ++i) {
    const std::string sub = outer_sub_key(key, i);
    if (skipped_keys && skipped_keys->count(sub)) {
      continue;
    }
    std::vector<std::vector<vec3_t>> rings;
    rings.reserve(1 + holes_per_outer[i].size());
    rings.push_back(std::move(outers[i]));
    for (auto &hole : holes_per_outer[i]) {
      rings.push_back(std::move(hole));
    }
    if (auto structure = emit_prism(rings, h)) {
      result[py::str(sub)] = *structure;
    }
  }
}

bool is_extrudable_building(
    const std::unordered_map<std::string, std::string> &tags) {
  auto building = tags.find("building");
  return building != tags.end() &&
         is_extrudable_building_tag(building->second.c_str());
}

double first_outer_area_m2(const std::vector<AssembledRing> &assembled) {
  for (const auto &ring : assembled) {
    if (ring.role != "inner") {
      return ring_area_m2(ring.coords);
    }
  }
  return -1.0;
}

std::vector<osm_id_t> collect_part_node_ids(const WayRecord &way) {
  // Open ways cannot emit a prism later; exclude them from orphan matching
  // so they do not suppress outline generation.
  if (!way.closed()) {
    return {};
  }
  return {way.node_ids.begin(), way.node_ids.end() - 1};
}

std::vector<osm_id_t>
collect_part_rel_node_ids(const RelationRecord &rel,
                          const std::unordered_map<osm_id_t, WayRecord> &ways,
                          const std::unordered_map<osm_id_t, vec3_t> &nodes) {
  auto assembled = assemble_multipolygon_rings(rel, ways, nodes);
  std::vector<osm_id_t> ids;
  for (const auto &ring : assembled) {
    ids.insert(ids.end(), ring.node_ids.begin(), ring.node_ids.end());
  }
  return ids;
}

struct OrphanCandidates {
  std::unordered_map<std::string, int> shared;
  int max_shared = 0;
  std::vector<std::string> best;
  std::optional<osm_id_t> free_node;
};

void record_shared_outline(OrphanCandidates &state,
                           const std::string &outline_key) {
  const int count = ++state.shared[outline_key];
  if (count > state.max_shared) {
    state.max_shared = count;
    state.best = {outline_key};
    return;
  }
  if (count == state.max_shared &&
      std::find(state.best.begin(), state.best.end(), outline_key) ==
          state.best.end()) {
    state.best.push_back(outline_key);
  }
}

OrphanCandidates collect_orphan_candidates(
    const std::vector<osm_id_t> &part_nodes,
    const std::unordered_map<osm_id_t, std::vector<std::string>>
        &node_to_outlines) {
  OrphanCandidates state;
  for (osm_id_t nid : part_nodes) {
    auto nit = node_to_outlines.find(nid);
    if (nit == node_to_outlines.end() || nit->second.empty()) {
      if (!state.free_node.has_value()) {
        state.free_node = nid;
      }
      continue;
    }
    for (const std::string &outline_key : nit->second) {
      record_shared_outline(state, outline_key);
    }
  }
  return state;
}

std::optional<std::string> find_containing_outline(
    osm_id_t node_id, const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<std::string, OutlineInfo> &outlines) {
  auto nit = nodes.find(node_id);
  if (nit == nodes.end()) {
    return std::nullopt;
  }
  const double x = nit->second[0];
  const double y = nit->second[1];

  // Prefer the smallest containing outline; break ties by key for stability
  // (unordered_map iteration order is not deterministic).
  std::optional<std::string> best_key;
  double best_area = 0.0;
  for (const auto &[outline_key, outline] : outlines) {
    if (!point_in_ring(x, y, outline.outer_ring)) {
      continue;
    }
    const double area = std::abs(signed_area_xy(outline.outer_ring));
    if (!best_key.has_value() || area < best_area ||
        (area == best_area && outline_key < *best_key)) {
      best_key = outline_key;
      best_area = area;
    }
  }
  return best_key;
}

std::optional<std::string> choose_orphan_outline(
    const OrphanCandidates &candidates,
    const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<std::string, OutlineInfo> &outlines) {
  if (candidates.best.size() == 1) {
    return candidates.best.front();
  }
  if (!candidates.free_node.has_value()) {
    return std::nullopt;
  }
  // Ambiguous or no shared nodes: containment (BVH ray-cast).
  return find_containing_outline(*candidates.free_node, nodes, outlines);
}

void match_orphan_part(
    const std::string &part_key, const std::vector<osm_id_t> &part_nodes,
    const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<osm_id_t, std::vector<std::string>>
        &node_to_outlines,
    const std::unordered_map<std::string, OutlineInfo> &outlines,
    std::unordered_map<std::string, std::string> &part_to_outline,
    std::unordered_set<std::string> &outlines_with_parts) {
  if (part_to_outline.count(part_key) || part_nodes.empty()) {
    return;
  }

  OrphanCandidates candidates =
      collect_orphan_candidates(part_nodes, node_to_outlines);
  auto chosen = choose_orphan_outline(candidates, nodes, outlines);
  if (chosen) {
    part_to_outline[part_key] = *chosen;
    outlines_with_parts.insert(*chosen);
  }
}

void emit_closed_way_prism(
    const std::vector<osm_id_t> &node_ids,
    const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<std::string, std::string> &tags,
    const std::string &key, py::dict &result) {
  std::vector<vec3_t> ring;
  if (!ring_from_closed_way(node_ids, nodes, ring)) {
    return;
  }
  ensure_winding(ring, /*want_ccw=*/true);

  const BuildingHeights h = resolve_heights_from_tags(tags, ring_area_m2(ring));
  if (h.top - h.base <= 0.0) {
    return;
  }
  if (auto structure = emit_prism({ring}, h)) {
    result[py::str(key)] = *structure;
  }
}

void emit_relation_multipolygon_prism(
    const RelationRecord &rel,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, vec3_t> &nodes, const std::string &key,
    py::dict &result,
    const std::unordered_set<std::string> *skipped_keys = nullptr) {
  auto assembled = assemble_multipolygon_rings(rel, ways, nodes);
  const BuildingHeights h =
      resolve_heights_from_tags(rel.tags, first_outer_area_m2(assembled));
  if (h.top - h.base <= 0.0) {
    return;
  }
  emit_multipolygon_prisms(rel, ways, nodes, h, key, result, skipped_keys);
}

std::optional<std::string>
member_outline_key(const RelationMemberRecord &member) {
  if (member.type == 'w') {
    return way_outline_key(member.ref);
  }
  if (member.type == 'r') {
    return rel_outline_key(member.ref);
  }
  return std::nullopt;
}

bool part_member_is_emit_able(
    const RelationMemberRecord &member,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, RelationRecord> &relations,
    const std::unordered_map<osm_id_t, vec3_t> &nodes) {
  if (member.type == 'w') {
    auto wit = ways.find(member.ref);
    return wit != ways.end() && wit->second.closed();
  }
  if (member.type == 'r') {
    auto rit = relations.find(member.ref);
    if (rit == relations.end()) {
      return false;
    }
    return !assemble_multipolygon_rings(rit->second, ways, nodes).empty();
  }
  return false;
}

void link_building_relation_parts(
    const RelationRecord &relation,
    const std::unordered_map<std::string, OutlineInfo> &outlines,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, RelationRecord> &relations,
    const std::unordered_map<osm_id_t, vec3_t> &nodes,
    std::unordered_map<std::string, std::string> &part_to_outline,
    std::unordered_set<std::string> &outlines_with_parts) {
  if (!tag_equals(relation.tags, "type", "building")) {
    return;
  }

  std::optional<std::string> outline_key;
  for (const auto &member : relation.members) {
    if (member.role == "outline") {
      outline_key = member_outline_key(member);
    }
  }
  if (!outline_key || !outlines.count(*outline_key)) {
    return;
  }

  bool linked_emit_able_part = false;
  for (const auto &member : relation.members) {
    if (member.role != "part") {
      continue;
    }
    auto part_key = member_outline_key(member);
    if (!part_key) {
      continue;
    }
    if (!part_member_is_emit_able(member, ways, relations, nodes)) {
      continue;
    }
    part_to_outline[*part_key] = *outline_key;
    linked_emit_able_part = true;
  }
  if (linked_emit_able_part) {
    outlines_with_parts.insert(*outline_key);
  }
}

template <typename Item>
void ingest_osm_item(const Item &item,
                     std::unordered_map<osm_id_t, vec3_t> &nodes,
                     std::unordered_map<osm_id_t, WayRecord> &ways,
                     std::unordered_map<osm_id_t, RelationRecord> &relations) {
  if (item.type() == osmium::item_type::node) {
    const auto &node = static_cast<const osmium::Node &>(item);
    if (node.location().valid()) {
      nodes[node.id()] = {
          node.location().lon(),
          node.location().lat(),
          0.0,
      };
    }
    return;
  }

  if (item.type() == osmium::item_type::way) {
    const auto &way = static_cast<const osmium::Way &>(item);
    WayRecord record;
    record.node_ids.reserve(way.nodes().size());
    for (const auto &ref : way.nodes()) {
      record.node_ids.push_back(ref.ref());
    }
    record.tags = copy_tags(way);
    ways[way.id()] = std::move(record);
    return;
  }

  if (item.type() == osmium::item_type::relation) {
    const auto &relation = static_cast<const osmium::Relation &>(item);
    RelationRecord record;
    record.tags = copy_tags(relation);
    record.members.reserve(relation.members().size());
    for (const auto &member : relation.members()) {
      record.members.push_back({
          osmium::item_type_to_char(member.type()),
          member.ref(),
          std::string(member.role() ? member.role() : ""),
      });
    }
    relations[relation.id()] = std::move(record);
  }
}

void register_outline(
    OutlineInfo info, std::unordered_map<std::string, OutlineInfo> &outlines,
    std::unordered_map<osm_id_t, std::vector<std::string>> &node_to_outlines) {
  for (osm_id_t node_id : info.node_ids) {
    node_to_outlines[node_id].push_back(info.key);
  }
  outlines.emplace(info.key, std::move(info));
}

void add_way_outline(
    osm_id_t way_id, const WayRecord &way,
    const std::unordered_map<osm_id_t, vec3_t> &nodes,
    std::unordered_map<std::string, OutlineInfo> &outlines,
    std::unordered_map<osm_id_t, std::vector<std::string>> &node_to_outlines) {
  if (!is_extrudable_building(way.tags)) {
    return;
  }
  std::vector<vec3_t> ring;
  if (!ring_from_closed_way(way.node_ids, nodes, ring)) {
    return;
  }
  ensure_winding(ring, /*want_ccw=*/true);

  OutlineInfo info;
  info.key = way_outline_key(way_id);
  info.node_ids.assign(way.node_ids.begin(), way.node_ids.end() - 1);
  info.outer_ring = std::move(ring);
  info.tags = &way.tags;
  register_outline(std::move(info), outlines, node_to_outlines);
}

void add_relation_outline(
    osm_id_t relation_id, const RelationRecord &relation,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, vec3_t> &nodes,
    std::unordered_map<std::string, OutlineInfo> &outlines,
    std::unordered_map<osm_id_t, std::vector<std::string>> &node_to_outlines) {
  if (!is_extrudable_building(relation.tags) ||
      !tag_equals(relation.tags, "type", "multipolygon")) {
    return;
  }
  auto assembled = assemble_multipolygon_rings(relation, ways, nodes);

  std::vector<std::size_t> outer_indices;
  for (std::size_t i = 0; i < assembled.size(); ++i) {
    if (assembled[i].role != "inner" && assembled[i].coords.size() >= 3) {
      outer_indices.push_back(i);
    }
  }
  if (outer_indices.empty()) {
    return;
  }

  // First outer keeps bare rel_outline_key so type=building outline links
  // and emit skip checks still resolve; additional outers are indexed
  // independently under suffixed keys.
  const std::string base_key = rel_outline_key(relation_id);
  for (std::size_t oi = 0; oi < outer_indices.size(); ++oi) {
    const AssembledRing &outer = assembled[outer_indices[oi]];
    OutlineInfo info;
    info.key = outer_sub_key(base_key, oi);
    info.node_ids = outer.node_ids;
    info.outer_ring = outer.coords;
    info.tags = &relation.tags;
    register_outline(std::move(info), outlines, node_to_outlines);
  }
}

struct CompositionIndex {
  std::unordered_map<std::string, OutlineInfo> outlines;
  std::unordered_map<osm_id_t, std::vector<std::string>> node_to_outlines;
  std::unordered_map<std::string, std::string> part_to_outline;
  std::unordered_set<std::string> outlines_with_parts;
  std::unordered_set<std::string> skipped_outlines;
};

void register_candidate_outlines(
    CompositionIndex &index, const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, RelationRecord> &relations) {
  for (const auto &[way_id, way] : ways) {
    add_way_outline(way_id, way, nodes, index.outlines, index.node_to_outlines);
  }
  for (const auto &[relation_id, relation] : relations) {
    add_relation_outline(relation_id, relation, ways, nodes, index.outlines,
                         index.node_to_outlines);
  }
}

void associate_relation_parts(
    CompositionIndex &index, const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, RelationRecord> &relations) {
  for (const auto &entry : relations) {
    link_building_relation_parts(entry.second, index.outlines, ways, relations,
                                 nodes, index.part_to_outline,
                                 index.outlines_with_parts);
  }
}

void associate_orphan_parts(
    CompositionIndex &index, const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, RelationRecord> &relations) {
  for (const auto &[way_id, way] : ways) {
    if (!has_extrudable_part_tag(way.tags)) {
      continue;
    }
    match_orphan_part(way_outline_key(way_id), collect_part_node_ids(way),
                      nodes, index.node_to_outlines, index.outlines,
                      index.part_to_outline, index.outlines_with_parts);
  }
  for (const auto &[relation_id, relation] : relations) {
    if (!has_extrudable_part_tag(relation.tags) ||
        !tag_equals(relation.tags, "type", "multipolygon")) {
      continue;
    }
    match_orphan_part(rel_outline_key(relation_id),
                      collect_part_rel_node_ids(relation, ways, nodes), nodes,
                      index.node_to_outlines, index.outlines,
                      index.part_to_outline, index.outlines_with_parts);
  }
}

void mark_skipped_outlines(CompositionIndex &index) {
  for (const std::string &outline_key : index.outlines_with_parts) {
    auto outline = index.outlines.find(outline_key);
    if (outline == index.outlines.end()) {
      continue;
    }
    if (!outline->second.tags ||
        !has_extrudable_part_tag(*outline->second.tags)) {
      index.skipped_outlines.insert(outline_key);
    }
  }
}

CompositionIndex build_composition_index(
    const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, RelationRecord> &relations) {
  CompositionIndex index;
  register_candidate_outlines(index, nodes, ways, relations);
  associate_relation_parts(index, nodes, ways, relations);
  associate_orphan_parts(index, nodes, ways, relations);
  mark_skipped_outlines(index);
  return index;
}

std::optional<std::string> outline_for_part(const CompositionIndex &index,
                                            const std::string &element_key) {
  auto outline = index.part_to_outline.find(element_key);
  if (outline == index.part_to_outline.end()) {
    return std::nullopt;
  }
  return outline->second;
}

void emit_building_parts(
    py::dict &result, const CompositionIndex &index,
    const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, RelationRecord> &relations) {
  for (const auto &[way_id, way] : ways) {
    if (!has_extrudable_part_tag(way.tags)) {
      continue;
    }
    const std::string element_key = way_outline_key(way_id);
    const std::string key =
        part_mesh_key(outline_for_part(index, element_key), way_id, false);
    emit_closed_way_prism(way.node_ids, nodes, way.tags, key, result);
  }

  for (const auto &[relation_id, relation] : relations) {
    if (!has_extrudable_part_tag(relation.tags) ||
        !tag_equals(relation.tags, "type", "multipolygon")) {
      continue;
    }
    const std::string element_key = rel_outline_key(relation_id);
    const std::string key =
        part_mesh_key(outline_for_part(index, element_key), relation_id, true);
    emit_relation_multipolygon_prism(relation, ways, nodes, key, result);
  }
}

void emit_building_outlines(
    py::dict &result, const CompositionIndex &index,
    const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, RelationRecord> &relations) {
  for (const auto &[way_id, way] : ways) {
    if (!is_extrudable_building(way.tags) ||
        has_extrudable_part_tag(way.tags)) {
      continue;
    }
    const std::string key = way_outline_key(way_id);
    if (index.skipped_outlines.count(key)) {
      continue;
    }
    emit_closed_way_prism(way.node_ids, nodes, way.tags, key, result);
  }

  for (const auto &[relation_id, relation] : relations) {
    if (!is_extrudable_building(relation.tags) ||
        !tag_equals(relation.tags, "type", "multipolygon") ||
        has_extrudable_part_tag(relation.tags)) {
      continue;
    }
    // Each registered outer (poly_<id>, poly_<id>_<i>) is suppressed
    // independently when its own parts cover it.
    emit_relation_multipolygon_prism(relation, ways, nodes,
                                     rel_outline_key(relation_id), result,
                                     &index.skipped_outlines);
  }
}

py::dict compose_osm_buildings(
    const std::unordered_map<osm_id_t, vec3_t> &nodes,
    const std::unordered_map<osm_id_t, WayRecord> &ways,
    const std::unordered_map<osm_id_t, RelationRecord> &relations) {
  CompositionIndex index = build_composition_index(nodes, ways, relations);
  py::dict result;
  emit_building_parts(result, index, nodes, ways, relations);
  emit_building_outlines(result, index, nodes, ways, relations);
  return result;
}

} // namespace

py::dict load_osm(const std::filesystem::path &filename) {
  const osmium::io::File input_file{filename.string()};
  osmium::io::Reader reader{input_file, osmium::osm_entity_bits::nwr};

  std::unordered_map<osm_id_t, vec3_t> nodes;
  std::unordered_map<osm_id_t, WayRecord> ways;
  std::unordered_map<osm_id_t, RelationRecord> relations;

  while (osmium::memory::Buffer buffer = reader.read()) {
    for (const auto &item : buffer) {
      ingest_osm_item(item, nodes, ways, relations);
    }
  }
  reader.close();

  return compose_osm_buildings(nodes, ways, relations);
}

PYBIND11_MODULE(osm3d, m) {
  m.doc() =
      "load_osm(path) -> dict keyed by 'bldg_<way_id>' / 'poly_<rel_id>' /\n"
      "'[bldg|poly]_<outline>_part[_poly]_<id>', values shaped as\n"
      "{polygon_vertices, polygon_rings, polygon_indices} matching\n"
      "pycitygml.load_city_gml_non_triangulated. Vertices are (lon, lat, z).\n"
      "building:part=* shells use each part's min_height/height. Outlines "
      "with\n"
      "associated parts are skipped unless building:part is set and != 'no'\n"
      "(outline rule). Orphan parts are matched via shared nodes / "
      "containment.\n"
      "Untagged heights use footprint-area bins (≤20 m²→1 lvl, ≤200 m²→2,\n"
      "else 3; 3 m/level). Footprints drop consecutive duplicate and\n"
      "near-collinear vertices before extrusion. Multipolygon members are\n"
      "stitched; broken leftovers are rejected.";

  m.def("load_osm", &load_osm, py::arg("path"));
}

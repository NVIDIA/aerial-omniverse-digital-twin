/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <clipper2/clipper.h>
#include <manifold/manifold.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace py = pybind11;
using namespace Clipper2Lib;

namespace {

using Vec3 = std::array<double, 3>;
using Tri = std::array<std::uint32_t, 3>;

// Roles mirror mesh surface semantics used for per-face material tags.
enum Role : std::uint8_t { ROLE_WALL = 0, ROLE_ROOF = 1, ROLE_FLOOR = 2 };

struct Part {
  Paths64 paths; // outer (positive) + holes (negative), integer-scaled
  Rect64 bounds; // bbox of outer, integer-scaled
  double base = 0.0;
  double top = 0.0;
};

struct MeshOut {
  std::vector<Vec3> vertices;
  std::vector<Tri> triangles;
  std::vector<std::uint8_t> roles;
  std::vector<int> part_ids;
};

// ---- Union-Find -----------------------------------------------------------
struct DSU {
  std::vector<int> parent;
  explicit DSU(int n) : parent(n) {
    std::iota(parent.begin(), parent.end(), 0);
  }
  int find(int x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  void unite(int a, int b) { parent[find(a)] = find(b); }
};

// ---- helpers --------------------------------------------------------------

Path64 scale_ring(const double *pts, std::size_t n, double scale) {
  Path64 path;
  path.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    path.push_back(Point64(std::llround(pts[2 * i] * scale),
                           std::llround(pts[2 * i + 1] * scale)));
  }
  return path;
}

Rect64 outer_bounds(const Path64 &outer) {
  Rect64 r(false);
  for (const auto &p : outer) {
    r.left = std::min(r.left, p.x);
    r.right = std::max(r.right, p.x);
    r.top = std::min(r.top, p.y);
    r.bottom = std::max(r.bottom, p.y);
  }
  return r;
}

// Saturating add (pad is never negative) so a huge tolerance cannot overflow
// the padded comparisons below.
std::int64_t add_pad(std::int64_t v, std::int64_t pad) {
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
  return v > kMax - pad ? kMax : v + pad;
}

bool bounds_overlap(const Rect64 &a, const Rect64 &b, std::int64_t pad) {
  return !(add_pad(a.right, pad) < b.left || add_pad(b.right, pad) < a.left ||
           add_pad(a.bottom, pad) < b.top || add_pad(b.bottom, pad) < a.top);
}

// Classify a triangle's role from its face normal's z-component.
std::uint8_t role_from_normal(const Vec3 &a, const Vec3 &b, const Vec3 &c) {
  double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
  double wx = c[0] - a[0], wy = c[1] - a[1], wz = c[2] - a[2];
  double nx = uy * wz - uz * wy;
  double ny = uz * wx - ux * wz;
  double nz = ux * wy - uy * wx;
  double len = std::sqrt(nx * nx + ny * ny + nz * nz);
  if (len <= 0.0)
    return ROLE_WALL;
  double nzn = nz / len;
  if (nzn > 0.7)
    return ROLE_ROOF;
  if (nzn < -0.7)
    return ROLE_FLOOR;
  return ROLE_WALL;
}

// Nudge elevated parts down so face-touching stacks have volume overlap for
// Manifold BatchBoolean (zero-volume face contact is unreliable).
constexpr double ELEVATED_PART_OVERLAP_M = 0.05;

// Filled lobes of a part: every positive path (a self-intersecting outline
// resolves to several). Holes are negative and left out, as before.
Paths64 outer_lobes(const Part &p) {
  Paths64 lobes;
  for (const Path64 &path : p.paths)
    if (Area(path) > 0)
      lobes.push_back(path);
  return lobes;
}

// True if any lobe of `a` overlaps any lobe of `b`.
bool footprints_overlap(const Part &a, const Part &b) {
  if (a.paths.empty() || b.paths.empty())
    return false;
  if (!bounds_overlap(a.bounds, b.bounds, 0))
    return false;
  Paths64 inter = Intersect(outer_lobes(a), outer_lobes(b), FillRule::NonZero);
  return !inter.empty();
}

// True if another member starts below this part and reaches its base in XY.
bool has_vertical_support(int self, const std::vector<int> &members,
                          const std::vector<Part> &parts) {
  const Part &p = parts[self];
  for (int m : members) {
    if (m == self)
      continue;
    const Part &other = parts[m];
    if (!(other.top > other.base))
      continue;
    if (!(other.base < p.base))
      continue;
    if (other.top + ELEVATED_PART_OVERLAP_M < p.base)
      continue;
    if (footprints_overlap(p, other))
      return true;
  }
  return false;
}

manifold::Polygons paths_to_polygons(const Paths64 &paths, double scale) {
  using manifold::Polygons;
  using manifold::SimplePolygon;

  Polygons polys;
  polys.reserve(paths.size());
  for (const Path64 &path : paths) {
    if (path.size() < 3)
      continue;
    SimplePolygon sp;
    sp.reserve(path.size());
    for (const Point64 &pt : path)
      sp.emplace_back(static_cast<double>(pt.x) / scale,
                      static_cast<double>(pt.y) / scale);
    polys.push_back(std::move(sp));
  }
  return polys;
}

double effective_part_base(int self, const std::vector<int> &members,
                           const std::vector<Part> &parts) {
  double base = parts[self].base;
  if (base > 0.0 && !has_vertical_support(self, members, parts)) {
    base = 0.0;
  }
  return (base > 0.0) ? std::max(0.0, base - ELEVATED_PART_OVERLAP_M) : base;
}

void append_part_prism(std::vector<manifold::Manifold> &solids, int m,
                       const std::vector<int> &members,
                       const std::vector<Part> &parts, double scale) {
  using manifold::Manifold;

  const Part &p = parts[m];
  if (p.paths.empty() || !(p.top > p.base))
    return;

  manifold::Polygons polys = paths_to_polygons(p.paths, scale);
  if (polys.empty())
    return;

  const double eff_base = effective_part_base(m, members, parts);
  const double height = p.top - eff_base;
  if (!(height > 0.0))
    return;

  Manifold prism = Manifold::Extrude(polys, height);
  if (prism.Status() != Manifold::Error::NoError || prism.IsEmpty())
    return;
  solids.push_back(prism.Translate(manifold::vec3(0.0, 0.0, eff_base)));
}

void fill_mesh_from_manifold(MeshOut &out, const manifold::Manifold &merged) {
  manifold::MeshGL64 mesh = merged.GetMeshGL64();
  const std::uint32_t np = mesh.numProp;
  if (np < 3)
    return;

  const std::size_t nv = mesh.vertProperties.size() / np;
  out.vertices.reserve(nv);
  for (std::size_t i = 0; i < nv; ++i) {
    out.vertices.push_back({mesh.vertProperties[i * np + 0],
                            mesh.vertProperties[i * np + 1],
                            mesh.vertProperties[i * np + 2]});
  }

  // Manifold keeps coincident-but-distinct vertices and records the true
  // topology in mergeFromVert/mergeToVert; apply the merge (with path
  // compression) so emitted indices reference the welded vertex.
  std::vector<std::uint32_t> remap(nv);
  std::iota(remap.begin(), remap.end(), 0);
  if (!mesh.mergeFromVert.empty()) {
    auto find = [&remap](std::uint32_t x) {
      while (remap[x] != x) {
        remap[x] = remap[remap[x]];
        x = remap[x];
      }
      return x;
    };
    for (std::size_t i = 0; i < mesh.mergeFromVert.size(); ++i) {
      remap[find(mesh.mergeFromVert[i])] = find(mesh.mergeToVert[i]);
    }
    for (std::uint32_t i = 0; i < nv; ++i) {
      remap[i] = find(i);
    }
  }

  const std::size_t nt = mesh.triVerts.size() / 3;
  out.triangles.reserve(nt);
  out.roles.reserve(nt);
  for (std::size_t t = 0; t < nt; ++t) {
    std::uint32_t a = static_cast<std::uint32_t>(mesh.triVerts[3 * t + 0]);
    std::uint32_t b = static_cast<std::uint32_t>(mesh.triVerts[3 * t + 1]);
    std::uint32_t c = static_cast<std::uint32_t>(mesh.triVerts[3 * t + 2]);
    a = remap[a];
    b = remap[b];
    c = remap[c];
    out.triangles.push_back({a, b, c});
    out.roles.push_back(
        role_from_normal(out.vertices[a], out.vertices[b], out.vertices[c]));
  }
}

// Manifold-union part prisms into one shell. Empty on error (fallback).
// Unsupported elevated parts collapse to ground (base → 0).
MeshOut build_cluster(const std::vector<int> &members,
                      const std::vector<Part> &parts, double scale,
                      double simplify_tol_m) {
  using manifold::Manifold;

  MeshOut out;
  out.part_ids = members;

  std::vector<Manifold> solids;
  solids.reserve(members.size());
  for (int m : members) {
    append_part_prism(solids, m, members, parts, scale);
  }
  if (solids.empty())
    return out;

  Manifold merged = (solids.size() == 1)
                        ? solids.front()
                        : Manifold::BatchBoolean(solids, manifold::OpType::Add);
  if (merged.Status() != Manifold::Error::NoError || merged.IsEmpty())
    return out;

  if (simplify_tol_m > 0.0) {
    Manifold simplified = merged.Simplify(simplify_tol_m);
    if (simplified.Status() == Manifold::Error::NoError &&
        !simplified.IsEmpty())
      merged = simplified;
  }

  fill_mesh_from_manifold(out, merged);
  return out;
}

py::dict mesh_to_dict(const MeshOut &m) {
  const std::size_t nv = m.vertices.size();
  const std::size_t nt = m.triangles.size();

  py::array_t<double> verts(
      {static_cast<py::ssize_t>(nv), static_cast<py::ssize_t>(3)});
  auto v = verts.mutable_unchecked<2>();
  for (std::size_t i = 0; i < nv; ++i) {
    v(i, 0) = m.vertices[i][0];
    v(i, 1) = m.vertices[i][1];
    v(i, 2) = m.vertices[i][2];
  }

  py::array_t<std::uint32_t> tris(
      {static_cast<py::ssize_t>(nt), static_cast<py::ssize_t>(3)});
  auto t = tris.mutable_unchecked<2>();
  for (std::size_t i = 0; i < nt; ++i) {
    t(i, 0) = m.triangles[i][0];
    t(i, 1) = m.triangles[i][1];
    t(i, 2) = m.triangles[i][2];
  }

  py::array_t<std::uint8_t> roles(static_cast<py::ssize_t>(nt));
  auto r = roles.mutable_unchecked<1>();
  for (std::size_t i = 0; i < nt; ++i)
    r(i) = m.roles[i];

  py::array_t<std::int32_t> pids(static_cast<py::ssize_t>(m.part_ids.size()));
  auto pp = pids.mutable_unchecked<1>();
  for (std::size_t i = 0; i < m.part_ids.size(); ++i)
    pp(i) = static_cast<std::int32_t>(m.part_ids[i]);

  py::dict d;
  d["vertices"] = verts;
  d["triangles"] = tris;
  d["roles"] = roles;
  d["part_ids"] = pids;
  return d;
}

bool is_valid_ring2d(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &arr) {
  if (arr.ndim() != 2 || arr.shape(1) != 2 || arr.shape(0) < 3) {
    return false;
  }
  // NaN/Inf would poison llround-based scaling and the extrusion that follows.
  const double *pts = arr.data();
  const std::size_t n = static_cast<std::size_t>(arr.shape(0)) * 2;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(pts[i])) {
      return false;
    }
  }
  return true;
}

Part parse_part(
    const py::array_t<double, py::array::c_style | py::array::forcecast>
        &outer_arr,
    const std::vector<
        py::array_t<double, py::array::c_style | py::array::forcecast>> &holes,
    double base, double top, double scale, bool *out_valid) {
  *out_valid = false;
  Part part;

  // Keep a default placeholder so caller indices stay aligned.
  if (!is_valid_ring2d(outer_arr)) {
    return part;
  }

  if (!std::isfinite(base) || !std::isfinite(top)) {
    return part;
  }

  part.base = base;
  part.top = top;
  if (!(part.top > part.base)) {
    return part;
  }

  Path64 outer = scale_ring(
      outer_arr.data(), static_cast<std::size_t>(outer_arr.shape(0)), scale);
  if (Area(outer) < 0)
    std::reverse(outer.begin(), outer.end());
  // OSM outlines can self-intersect (bowtie/spike nodes); extruding one
  // produces overlapping coplanar cap triangles. Resolve the ring to the
  // region it actually covers and keep every filled lobe, largest first.
  Paths64 fixed = Union(Paths64{outer}, FillRule::NonZero);
  if (!fixed.empty()) {
    // Largest lobe first. Overlap tests and welding use every lobe.
    std::stable_sort(fixed.begin(), fixed.end(),
                     [](const Path64 &a, const Path64 &b) {
                       return std::abs(Area(a)) > std::abs(Area(b));
                     });
    if (Area(fixed.front()) < 0)
      for (auto &p : fixed)
        std::reverse(p.begin(), p.end());
    part.bounds = outer_bounds(fixed.front());
    for (const auto &p : fixed) {
      if (Area(p) > 0) {
        Rect64 r = outer_bounds(p);
        part.bounds.left = std::min(part.bounds.left, r.left);
        part.bounds.right = std::max(part.bounds.right, r.right);
        part.bounds.top = std::min(part.bounds.top, r.top);
        part.bounds.bottom = std::max(part.bounds.bottom, r.bottom);
      }
      part.paths.push_back(p);
    }
  } else {
    part.bounds = outer_bounds(outer);
    part.paths.push_back(outer);
  }

  for (const auto &harr : holes) {
    if (!is_valid_ring2d(harr))
      continue;
    Path64 hole =
        scale_ring(harr.data(), static_cast<std::size_t>(harr.shape(0)), scale);
    if (Area(hole) > 0)
      std::reverse(hole.begin(), hole.end());
    part.paths.push_back(std::move(hole));
  }

  *out_valid = true;
  return part;
}

std::vector<std::vector<int>>
cluster_connected_parts(const std::vector<Part> &parts,
                        const std::vector<int> &valid, double weld_tol_m,
                        double scale) {
  const std::size_t np = parts.size();
  // Both the offset and the bbox pad derive from this product, which can
  // overflow to infinity even though each factor is finite.
  const double weld_tol_scaled = weld_tol_m * scale;
  if (!std::isfinite(weld_tol_scaled)) {
    throw std::runtime_error(
        "compose_buildings: weld_tol_m * scale must be finite");
  }
  // Round up: the bbox test is a pre-filter for the inflated-path intersection,
  // so under-approximating the tolerance would drop valid candidate pairs.
  // Saturate instead of converting out-of-range doubles: a pad that large
  // already makes every bbox pair overlap.
  const double pad_rounded = std::ceil(weld_tol_scaled);
  const double pad_limit =
      static_cast<double>(std::numeric_limits<std::int64_t>::max());
  const std::int64_t pad = pad_rounded >= pad_limit
                               ? std::numeric_limits<std::int64_t>::max()
                               : static_cast<std::int64_t>(pad_rounded);

  std::vector<Paths64> inflated(np);
  for (int i : valid) {
    inflated[i] = InflatePaths(outer_lobes(parts[i]), 0.5 * weld_tol_scaled,
                               JoinType::Miter, EndType::Polygon);
  }

  DSU dsu(static_cast<int>(np));
  for (std::size_t a = 0; a < valid.size(); ++a) {
    for (std::size_t b = a + 1; b < valid.size(); ++b) {
      int i = valid[a], j = valid[b];
      if (!bounds_overlap(parts[i].bounds, parts[j].bounds, pad))
        continue;
      Paths64 inter = Intersect(inflated[i], inflated[j], FillRule::NonZero);
      if (!inter.empty())
        dsu.unite(i, j);
    }
  }

  std::vector<std::vector<int>> clusters;
  std::vector<int> root_of(np, -1);
  for (int i : valid) {
    int root = dsu.find(i);
    if (root_of[root] == -1) {
      root_of[root] = static_cast<int>(clusters.size());
      clusters.emplace_back();
    }
    clusters[root_of[root]].push_back(i);
  }
  for (auto &c : clusters)
    std::sort(c.begin(), c.end());
  std::sort(clusters.begin(), clusters.end(),
            [](const std::vector<int> &x, const std::vector<int> &y) {
              return x.front() < y.front();
            });
  return clusters;
}

py::list compose_buildings(
    const std::vector<
        py::array_t<double, py::array::c_style | py::array::forcecast>>
        &part_outer,
    const std::vector<std::vector<
        py::array_t<double, py::array::c_style | py::array::forcecast>>>
        &part_holes,
    py::array_t<double, py::array::c_style | py::array::forcecast> part_base,
    py::array_t<double, py::array::c_style | py::array::forcecast> part_top,
    double weld_tol_m, double scale, double simplify_tol_m) {

  const std::size_t np = part_outer.size();
  if (part_holes.size() != np ||
      static_cast<std::size_t>(part_base.size()) != np ||
      static_cast<std::size_t>(part_top.size()) != np) {
    throw std::runtime_error("compose_buildings: input length mismatch");
  }
  if (!std::isfinite(scale) || !(scale > 0.0)) {
    throw std::runtime_error(
        "compose_buildings: scale must be finite and positive");
  }
  if (!std::isfinite(weld_tol_m) || weld_tol_m < 0.0) {
    throw std::runtime_error(
        "compose_buildings: weld_tol_m must be finite and non-negative");
  }
  if (!std::isfinite(simplify_tol_m)) {
    throw std::runtime_error(
        "compose_buildings: simplify_tol_m must be finite");
  }

  auto base_r = part_base.unchecked<1>();
  auto top_r = part_top.unchecked<1>();

  std::vector<Part> parts;
  parts.reserve(np);
  std::vector<int> valid;

  for (std::size_t i = 0; i < np; ++i) {
    bool ok = false;
    Part part = parse_part(part_outer[i], part_holes[i], base_r(i), top_r(i),
                           scale, &ok);
    parts.push_back(std::move(part));
    if (ok)
      valid.push_back(static_cast<int>(i));
  }

  std::vector<std::vector<int>> clusters =
      cluster_connected_parts(parts, valid, weld_tol_m, scale);

  py::list result;
  for (const auto &members : clusters) {
    MeshOut m = build_cluster(members, parts, scale, simplify_tol_m);
    // Emit even an empty mesh (build_cluster hit a manifold error) as long as
    // it carries part_ids, so the Python orchestrator can recover it via the
    // per-part fallback instead of silently dropping buildings.
    if (m.triangles.empty() && m.part_ids.empty())
      continue;
    result.append(mesh_to_dict(m));
  }
  return result;
}

} // namespace

PYBIND11_MODULE(building_compose, m) {
  m.doc() = "Watertight stepped composition of OSM building parts "
            "(connectivity clustering + manifold 3D union of per-part prisms).";

  m.def("compose_buildings", &compose_buildings, py::arg("part_outer"),
        py::arg("part_holes"), py::arg("part_base"), py::arg("part_top"),
        py::arg("weld_tol_m") = 0.05, py::arg("scale") = 1000.0,
        py::arg("simplify_tol_m") = 0.01,
        "Compose parts into watertight per-cluster shells.\n\n"
        "part_outer: list of (Ni,2) float64 outer rings (meters)\n"
        "part_holes: list of list of (Mij,2) float64 hole rings (meters)\n"
        "part_base/part_top: (P,) float64 vertical extents (meters)\n"
        "simplify_tol_m: post-union Manifold::Simplify tolerance in meters "
        "(<=0 disables sliver/short-edge decimation)\n"
        "Returns a list of dicts: {vertices (V,3) f64, triangles (T,3) u32, "
        "roles (T,) u8 [0=wall,1=roof,2=floor], part_ids (K,) i32}.");
}

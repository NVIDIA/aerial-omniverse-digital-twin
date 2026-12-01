/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include "fmt/format.h"
#include "utils_bindings.hpp"
#include "pybind_utils.hpp"
#include "emsolver_conversions.hpp"
#include "aerial_emsolver_api.h"
#include "pickler.hpp"

namespace {
#ifdef ASIM_EMSOLVER_DUMP_ENABLED
// Static counter for API replay dump operations
static int dump_counter = 0;
#endif

// Helper for allocate_device_mem_for_results - handles iptr conversion and
// copy-back. TxIndices: std::vector<uint32_t> (broadcast) or
// std::vector<std::vector<uint32_t>> (per-ts) RxIndices:
// std::vector<std::vector<uint32_t>> (broadcast) or
// std::vector<std::vector<std::vector<uint32_t>>> (per-ts)
template <typename TxIndices, typename RxIndices>
int32_t allocate_device_mem_helper(
    emsolver::AerialEMSolver &em, const std::vector<emsolver::TXInfo> &tx_info,
    const std::vector<emsolver::RXInfo> &rx_info, const TxIndices &tx_indices,
    const RxIndices &rx_indices, const emsolver::RTConfig &rt_cfg,
    int symbols_per_slot, std::vector<intptr_t> &d_cfrs,
    std::vector<intptr_t> &d_tau_mins,
    emsolver::MultiTimeStepCIRResult &cir_result, int num_time_steps,
    bool use_async_alloc, bool allow_host_resident_results) {
  auto dacr = asim::iptr_to_vec<emsolver::d_complex *>(d_cfrs);
  auto datm = asim::iptr_to_vec<float *>(d_tau_mins);

  int32_t ret = em.allocateDeviceMemForResults(
      tx_info, rx_info, tx_indices, rx_indices, rt_cfg, symbols_per_slot,
      num_time_steps, dacr, datm, cir_result, use_async_alloc,
      allow_host_resident_results);

  asim::copy_back_iptrs(dacr, d_cfrs);
  asim::copy_back_iptrs(datm, d_tau_mins);

  return ret;
}

/// Member-wise equality over every EMMaterial member (exact float compares).
[[nodiscard]] bool compare_materials(const emsolver::EMMaterial &a,
                                     const emsolver::EMMaterial &b) {
  return a.abcd.x == b.abcd.x && a.abcd.y == b.abcd.y && a.abcd.z == b.abcd.z &&
         a.abcd.w == b.abcd.w && a.roughness_rms == b.roughness_rms &&
         a.k_xpol == b.k_xpol && a.scattering_coeff == b.scattering_coeff &&
         a.exponent_alpha_R == b.exponent_alpha_R &&
         a.exponent_alpha_I == b.exponent_alpha_I && a.lambda_R == b.lambda_R &&
         a.thickness_m == b.thickness_m;
}

[[nodiscard]] bool compare_vegetation_ITUR_materials(
    const emsolver::EMVegetationMaterial_ITUR &a,
    const emsolver::EMVegetationMaterial_ITUR &b) {
  return a.A == b.A && a.B == b.B && a.C == b.C && a.E == b.E && a.G == b.G &&
         a.scattering_power_factor == b.scattering_power_factor &&
         a.k_xpol == b.k_xpol;
}

[[nodiscard]] bool compare_float3(const float3 &a, const float3 &b) {
  return a.x == b.x && a.y == b.y && a.z == b.z;
}

[[nodiscard]] bool compare_float3_vectors(const std::vector<float3> &a,
                                          const std::vector<float3> &b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); i++) {
    if (a[i].x != b[i].x || a[i].y != b[i].y || a[i].z != b[i].z) {
      return false;
    }
  }
  return true;
};

[[nodiscard]] bool compare_patterns(const emsolver::AntennaPattern &a,
                                    const emsolver::AntennaPattern &b) {
  return a.pattern_type == b.pattern_type && a.ampls_theta == b.ampls_theta &&
         a.ampls_phi == b.ampls_phi;
}

[[nodiscard]] bool compare_panels(const emsolver::AntennaPanel &a,
                                  const emsolver::AntennaPanel &b) {
  return a.panel_name == b.panel_name && a.antenna_names == b.antenna_names &&
         a.antenna_pattern_indices == b.antenna_pattern_indices &&
         a.frequencies == b.frequencies && a.thetas == b.thetas &&
         a.phis == b.phis && a.reference_freq == b.reference_freq &&
         a.dual_polarized == b.dual_polarized &&
         a.num_loc_antenna_horz == b.num_loc_antenna_horz &&
         a.num_loc_antenna_vert == b.num_loc_antenna_vert &&
         a.antenna_spacing_horz == b.antenna_spacing_horz &&
         a.antenna_spacing_vert == b.antenna_spacing_vert &&
         a.antenna_roll_angle_first_polz == b.antenna_roll_angle_first_polz &&
         a.antenna_roll_angle_second_polz == b.antenna_roll_angle_second_polz;
}

[[nodiscard]] bool compare_meshes(const emsolver::Mesh &a,
                                  const emsolver::Mesh &b) {
  return compare_float3_vectors(a.mesh_vertices, b.mesh_vertices) &&
         a.triangle_material_ids == b.triangle_material_ids &&
         a.is_diffusion == b.is_diffusion &&
         a.is_diffraction == b.is_diffraction &&
         a.is_transmission == b.is_transmission &&
         a.diffuse_dS_sqm == b.diffuse_dS_sqm;
}

[[nodiscard]] bool compare_building_edges(const emsolver::BuildingEdge &a,
                                          const emsolver::BuildingEdge &b) {
  return compare_float3(a.p1, b.p1) && compare_float3(a.p2, b.p2) &&
         compare_float3(a.e, b.e) && compare_float3(a.e1, b.e1) &&
         compare_float3(a.e2, b.e2) && compare_float3(a.n1, b.n1) &&
         compare_float3(a.n2, b.n2) && a.triangle_id1 == b.triangle_id1 &&
         a.triangle_id2 == b.triangle_id2 && a.material_id1 == b.material_id1 &&
         a.material_id2 == b.material_id2 &&
         a.diffuse_attr_1 == b.diffuse_attr_1 &&
         a.diffuse_attr_2 == b.diffuse_attr_2;
}

template <typename MaterialT>
[[nodiscard]] bool compare_material_maps(
    const std::unordered_map<std::string, std::pair<int, MaterialT>> &a,
    const std::unordered_map<std::string, std::pair<int, MaterialT>> &b) {
  if (a.size() != b.size()) {
    return false;
  }

  for (const auto &[key, value_a] : a) {
    auto it = b.find(key);
    if (it == b.end()) {
      return false;
    }
    const auto &value_b = it->second;

    if (value_a.first != value_b.first ||
        !compare_materials(value_a.second, value_b.second)) {
      return false;
    }
  }
  return true;
}

template <typename K, typename V>
std::vector<std::pair<K, V>>
map_to_vector(const std::unordered_map<K, V> &map) {
  return std::vector<std::pair<K, V>>(map.begin(), map.end());
}

template <typename K, typename V>
std::unordered_map<K, V>
vector_to_map(const std::vector<std::pair<K, V>> &vec) {
  return std::unordered_map<K, V>(vec.begin(), vec.end());
}
} // namespace

namespace py = pybind11;

// The following types are member variables of the emsolver structs.
// PYBIND11_MAKE_OPAQUE allows for bindings to references of these types,
// rather than making a copy each time when converting from Python to C++.
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::AntennaPanel>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::AntennaPattern>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::Mesh>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::BuildingEdge>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::RayPath>);
PYBIND11_MAKE_OPAQUE(
    std::unordered_map<std::string, std::pair<int, emsolver::EMMaterial>>);
PYBIND11_MAKE_OPAQUE(
    std::unordered_map<std::string,
                       std::pair<int, emsolver::EMVegetationMaterial_ITUR>>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::TXInfo>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::RXInfo>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::ScattererInfo>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::CIRResult>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::VegetationInfo>);

namespace {
// One member of a struct bound below: its Python name and its member
// pointer. The pickle tuple, __eq__ and __repr__ of RTConfig and
// VegetationInfo are all generated from one list of these, so a member added
// to the struct is one line in its list.
template <typename Owner, typename T> struct BoundField {
  const char *name;
  T Owner::*member;
};

template <typename Owner, typename T>
constexpr BoundField<Owner, T> bound_field(const char *name, T Owner::*member) {
  return {name, member};
}

// Converts to any member type; only used in unevaluated brace
// initialisations to count the members of an aggregate.
struct AnyMemberInit {
  template <typename T> operator T() const; // NOLINT: declared only
};

template <typename Owner, typename... Args>
constexpr auto
brace_initialisable(int) -> decltype(Owner{std::declval<Args>()...}, true) {
  return true;
}

template <typename Owner, typename... Args>
constexpr bool brace_initialisable(...) {
  return false;
}

/// Number of members of the aggregate Owner: the largest N for which
/// Owner{x1, ..., xN} is well formed. Every member of the structs checked
/// here is a scalar, an enum or a class the initialiser converts to, so no
/// brace elision can make the count larger than the member count.
template <typename Owner, typename... Args>
constexpr std::size_t aggregate_member_count() {
  if constexpr (brace_initialisable<Owner, Args..., AnyMemberInit>(0)) {
    return aggregate_member_count<Owner, Args..., AnyMemberInit>();
  } else {
    return sizeof...(Args);
  }
}

/// Every RTConfig member, in the order of its pickle tuple. The first 19
/// entries are the tuple of the first pickled layout and never move (slot 6,
/// simulate_ran, stays for the pickles that carry it as False); a new member
/// is APPENDED here, and the static_assert below fails until it is.
constexpr auto kRtConfigFields = std::make_tuple(
    bound_field("num_rays_in_thousands",
                &emsolver::RTConfig::num_rays_in_thousands),
    bound_field("max_num_bounces", &emsolver::RTConfig::max_num_bounces),
    bound_field("rx_sphere_radius_cm",
                &emsolver::RTConfig::rx_sphere_radius_cm),
    bound_field("em_diffuse_type", &emsolver::RTConfig::em_diffuse_type),
    bound_field("use_only_first_antenna_pair",
                &emsolver::RTConfig::use_only_first_antenna_pair),
    bound_field("write_tau_mins", &emsolver::RTConfig::write_tau_mins),
    bound_field("simulate_ran", &emsolver::RTConfig::simulate_ran),
    bound_field("max_num_paths_per_ant_pair",
                &emsolver::RTConfig::max_num_paths_per_ant_pair),
    bound_field("em_vegetation_model",
                &emsolver::RTConfig::em_vegetation_model),
    bound_field("fast_mode", &emsolver::RTConfig::fast_mode),
    bound_field("copy_ray_paths_to_host",
                &emsolver::RTConfig::copy_ray_paths_to_host),
    bound_field("max_num_transmissions",
                &emsolver::RTConfig::max_num_transmissions),
    bound_field("write_cfr_results", &emsolver::RTConfig::write_cfr_results),
    bound_field("write_cir_results", &emsolver::RTConfig::write_cir_results),
    bound_field("write_delay_moments",
                &emsolver::RTConfig::write_delay_moments),
    bound_field("write_truncation_receipts",
                &emsolver::RTConfig::write_truncation_receipts),
    bound_field("truncation_scope", &emsolver::RTConfig::truncation_scope),
    bound_field("write_cir_angles", &emsolver::RTConfig::write_cir_angles),
    bound_field("vram_budget_bytes", &emsolver::RTConfig::vram_budget_bytes),
    // Appended after the first pickled layout, in header order.
    bound_field("rx_sphere_radius_max_cm",
                &emsolver::RTConfig::rx_sphere_radius_max_cm),
    bound_field("truncation_policy", &emsolver::RTConfig::truncation_policy),
    bound_field("edge_min_dihedral_deg",
                &emsolver::RTConfig::edge_min_dihedral_deg),
    bound_field("edge_capsule_radius_cm",
                &emsolver::RTConfig::edge_capsule_radius_cm),
    bound_field("edge_capsule_radius_max_cm",
                &emsolver::RTConfig::edge_capsule_radius_max_cm),
    bound_field("keller_exact_children",
                &emsolver::RTConfig::keller_exact_children),
    bound_field("diffraction_coefficient",
                &emsolver::RTConfig::diffraction_coefficient),
    bound_field("diffuse_after_reflections",
                &emsolver::RTConfig::diffuse_after_reflections),
    bound_field("scatter_first_reflections",
                &emsolver::RTConfig::scatter_first_reflections),
    bound_field("aimed_los_rays", &emsolver::RTConfig::aimed_los_rays),
    bound_field("relaunch_election", &emsolver::RTConfig::relaunch_election),
    bound_field("building_contact_tol_cm",
                &emsolver::RTConfig::building_contact_tol_cm),
    bound_field("building_inside_guard",
                &emsolver::RTConfig::building_inside_guard));

// Size of the first pickled RTConfig tuple; a shorter tuple is refused.
constexpr std::size_t kRtConfigFirstPickleSize = 19;

static_assert(std::tuple_size_v<decltype(kRtConfigFields)> ==
                  aggregate_member_count<emsolver::RTConfig>(),
              "RTConfig gained or lost a member: append it to "
              "kRtConfigFields, whose order is the pickle tuple order");

/// Every VegetationInfo member, in the order of its pickle tuple; the first
/// four are the first pickled layout, a new member is appended.
constexpr auto kVegetationInfoFields = std::make_tuple(
    bound_field("id", &emsolver::VegetationInfo::id),
    bound_field("type", &emsolver::VegetationInfo::type),
    bound_field("mesh_ind", &emsolver::VegetationInfo::mesh_ind),
    bound_field("transform", &emsolver::VegetationInfo::transform),
    // Appended after the first pickled layout.
    bound_field("vegetation_material_id",
                &emsolver::VegetationInfo::vegetation_material_id));

// Size of the first pickled VegetationInfo tuple; a shorter one is refused.
constexpr std::size_t kVegetationInfoFirstPickleSize = 4;

static_assert(std::tuple_size_v<decltype(kVegetationInfoFields)> ==
                  aggregate_member_count<emsolver::VegetationInfo>(),
              "VegetationInfo gained or lost a member: append it to "
              "kVegetationInfoFields, whose order is the pickle tuple order");

/// The names of a field list, in list order (exposed as the class attribute
/// `_fields` so a test can check the list against the bound properties).
template <typename Fields>
[[nodiscard]] py::tuple field_names(const Fields &fields) {
  return std::apply(
      [](const auto &...field) { return py::make_tuple(field.name...); },
      fields);
}

/// Member-wise equality over every entry of the field list.
template <typename Owner, typename Fields>
[[nodiscard]] bool fields_equal(const Owner &a, const Owner &b,
                                const Fields &fields) {
  return std::apply(
      [&](const auto &...field) {
        return ((a.*(field.member) == b.*(field.member)) && ...);
      },
      fields);
}

/// The value of one member as __repr__ prints it: enums as their integer,
/// numbers and booleans through fmt, a bound class through its own repr.
template <typename T> [[nodiscard]] std::string repr_value(const T &value) {
  if constexpr (std::is_enum_v<T>) {
    return fmt::format("{}", static_cast<int64_t>(value));
  } else if constexpr (std::is_arithmetic_v<T>) {
    return fmt::format("{}", value);
  } else {
    return py::repr(py::cast(value)).template cast<std::string>();
  }
}

/// "<Type(name=value, ...)>" over every entry of the field list.
template <typename Owner, typename Fields>
[[nodiscard]] std::string fields_repr(const char *type_name, const Owner &obj,
                                      const Fields &fields) {
  std::string body;
  std::apply(
      [&](const auto &...field) {
        ((body += (body.empty() ? "" : ", ") + std::string(field.name) + "=" +
                  repr_value(obj.*(field.member))),
         ...);
      },
      fields);
  return fmt::format("<{}({})>", type_name, body);
}

/// The pickle state: every member, in field-list order.
template <typename Owner, typename Fields>
[[nodiscard]] py::tuple fields_to_tuple(const Owner &obj,
                                        const Fields &fields) {
  return std::apply(
      [&](const auto &...field) {
        return py::make_tuple(obj.*(field.member)...);
      },
      fields);
}

template <typename Owner, typename T>
void assign_from_state(Owner &obj, const BoundField<Owner, T> &field,
                       const py::tuple &state, std::size_t index) {
  if (index < state.size()) {
    obj.*(field.member) = state[index].template cast<T>();
  }
}

/// Rebuilds an object from its pickle state. A tuple written before members
/// were appended to the list is shorter: its members are read in order and
/// the appended ones keep the struct defaults. A tuple shorter than the first
/// pickled layout, or longer than the list, is refused.
template <typename Owner, typename Fields>
[[nodiscard]] Owner
fields_from_tuple(const py::tuple &state, const Fields &fields,
                  std::size_t first_pickle_size, const char *type_name) {
  constexpr std::size_t kCount = std::tuple_size_v<Fields>;
  if (state.size() < first_pickle_size || state.size() > kCount) {
    throw std::runtime_error(
        fmt::format("{} tuple must have between {} and {} entries, got {}",
                    type_name, first_pickle_size, kCount, state.size()));
  }
  Owner obj{};
  std::size_t index = 0;
  std::apply(
      [&](const auto &...field) {
        (assign_from_state(obj, field, state, index++), ...);
      },
      fields);
  return obj;
}
} // namespace

PYBIND11_MODULE(_emsolver, m) {
  m.import("aodt.utils");

  py::bind_vector<std::vector<emsolver::AntennaPanel>>(
      m, "PanelVec", "Opaque type for List(AntennaPanel)")
      .def(py::pickle(
          [](const std::vector<emsolver::AntennaPanel> &v) {
            py::list result;
            for (const auto &panel : v) {
              result.append(py::cast(panel));
            }
            return result;
          },
          [](py::list l) {
            std::vector<emsolver::AntennaPanel> result;
            result.reserve(py::len(l));
            for (const auto &item : l) {
              result.push_back(item.cast<emsolver::AntennaPanel>());
            }
            return result;
          }));

  py::bind_vector<std::vector<emsolver::AntennaPattern>>(m, "PatternVec",
                                                         "List(AntennaPattern)")
      .def(py::pickle(
          [](const std::vector<emsolver::AntennaPattern> &v) {
            py::list result;
            for (const auto &pattern : v) {
              result.append(py::cast(pattern));
            }
            return result;
          },
          [](py::list l) {
            std::vector<emsolver::AntennaPattern> result;
            result.reserve(py::len(l));
            for (const auto &item : l) {
              result.push_back(item.cast<emsolver::AntennaPattern>());
            }
            return result;
          }));

  py::bind_vector<std::vector<emsolver::Mesh>>(m, "MeshVec",
                                               "Opaque type for List(Mesh)")
      .def(py::pickle(
          [](const std::vector<emsolver::Mesh> &v) {
            py::list result;
            for (const auto &mesh : v) {
              result.append(py::cast(mesh));
            }
            return result;
          },
          [](py::list l) {
            std::vector<emsolver::Mesh> result;
            result.reserve(py::len(l));
            for (const auto &item : l) {
              result.push_back(item.cast<emsolver::Mesh>());
            }
            return result;
          }));

  py::bind_vector<std::vector<emsolver::BuildingEdge>>(
      m, "BuildingEdgeVec", "Opaque type for List(BuildingEdge)")
      .def(py::pickle(
          [](const std::vector<emsolver::BuildingEdge> &v) {
            py::list result;
            for (const auto &edge : v) {
              result.append(py::cast(edge));
            }
            return result;
          },
          [](py::list l) {
            std::vector<emsolver::BuildingEdge> result;
            result.reserve(py::len(l));
            for (const auto &item : l) {
              result.push_back(item.cast<emsolver::BuildingEdge>());
            }
            return result;
          }));

  py::bind_vector<std::vector<emsolver::RayPath>>(
      m, "RayPathVec", "Opaque type for List(RayPath)")
      .def(py::pickle(
          [](const std::vector<emsolver::RayPath> &v) -> py::tuple {
            const size_t num_paths = v.size();
            if (num_paths == 0) {
              return py::make_tuple();
            }

            using rp = emsolver::RayPath;
            const size_t tx_ij_len = sizeof(rp::tx_ij) / sizeof(rp::tx_ij[0]);
            const size_t rx_ij_len = sizeof(rp::rx_ij) / sizeof(rp::rx_ij[0]);
            const size_t point_types_len =
                sizeof(rp::point_types) / sizeof(rp::point_types[0]);
            const size_t points_len =
                sizeof(rp::points) / sizeof(rp::points[0]);
            const size_t object_ids_len =
                sizeof(rp::object_ids) / sizeof(rp::object_ids[0]);
            const size_t prim_ids_len =
                sizeof(rp::prim_ids) / sizeof(rp::prim_ids[0]);
            const size_t normals_len =
                sizeof(rp::normals) / sizeof(rp::normals[0]);
            const size_t vegetation_depths_len =
                sizeof(rp::vegetation_depths) /
                sizeof(rp::vegetation_depths[0]);
            const size_t cir_ampl_len =
                sizeof(rp::cir_ampl) / sizeof(rp::cir_ampl[0]);

            auto tx_ids = py::array_t<int32_t>(num_paths);
            auto rx_ids = py::array_t<int32_t>(num_paths);
            auto rx_indices = py::array_t<int32_t>(num_paths);
            auto tx_ijs = py::array_t<int32_t>({num_paths, tx_ij_len});
            auto rx_ijs = py::array_t<int32_t>({num_paths, rx_ij_len});
            auto num_points_arr = py::array_t<int32_t>(num_paths);
            auto point_types =
                py::array_t<int32_t>({num_paths, point_types_len});
            auto points = py::array_t<float>(
                {num_paths, points_len, static_cast<size_t>(3)});
            auto object_ids = py::array_t<int32_t>({num_paths, object_ids_len});
            auto prim_ids = py::array_t<int32_t>({num_paths, prim_ids_len});
            auto normals = py::array_t<float>(
                {num_paths, normals_len, static_cast<size_t>(3)});
            auto vegetation_depths =
                py::array_t<float>({num_paths, vegetation_depths_len});
            auto cir_value =
                py::array_t<std::complex<float>>({num_paths, cir_ampl_len});
            auto cir_delays = py::array_t<float>(num_paths);

            auto tx_ids_ptr = tx_ids.mutable_data();
            auto rx_ids_ptr = rx_ids.mutable_data();
            auto rx_indices_ptr = rx_indices.mutable_data();
            auto num_points_ptr = num_points_arr.mutable_data();
            auto cir_delays_ptr = cir_delays.mutable_data();

            auto tx_ijs_buf = tx_ijs.mutable_unchecked<2>();
            auto rx_ijs_buf = rx_ijs.mutable_unchecked<2>();
            auto point_types_buf = point_types.mutable_unchecked<2>();
            auto points_buf = points.mutable_unchecked<3>();
            auto object_ids_buf = object_ids.mutable_unchecked<2>();
            auto prim_ids_buf = prim_ids.mutable_unchecked<2>();
            auto normals_buf = normals.mutable_unchecked<3>();
            auto vegetation_depths_buf =
                vegetation_depths.mutable_unchecked<2>();
            auto cir_value_buf = cir_value.mutable_unchecked<2>();

            for (size_t i = 0; i < num_paths; i++) {
              const auto &path = v[i];

              tx_ids_ptr[i] = path.tx_id;
              rx_ids_ptr[i] = path.rx_id;
              rx_indices_ptr[i] = path.rx_index;
              num_points_ptr[i] = path.num_points;
              cir_delays_ptr[i] = path.cir_delay;

              std::copy(path.tx_ij, path.tx_ij + tx_ij_len, &tx_ijs_buf(i, 0));
              std::copy(path.rx_ij, path.rx_ij + rx_ij_len, &rx_ijs_buf(i, 0));
              std::copy(path.point_types, path.point_types + point_types_len,
                        &point_types_buf(i, 0));
              std::copy(path.object_ids, path.object_ids + object_ids_len,
                        &object_ids_buf(i, 0));
              std::copy(path.prim_ids, path.prim_ids + prim_ids_len,
                        &prim_ids_buf(i, 0));
              std::copy(path.vegetation_depths,
                        path.vegetation_depths + vegetation_depths_len,
                        &vegetation_depths_buf(i, 0));

              for (size_t j = 0; j < points_len; j++) {
                points_buf(i, j, 0) = path.points[j].x;
                points_buf(i, j, 1) = path.points[j].y;
                points_buf(i, j, 2) = path.points[j].z;
              }

              for (size_t j = 0; j < normals_len; j++) {
                normals_buf(i, j, 0) = path.normals[j].x;
                normals_buf(i, j, 1) = path.normals[j].y;
                normals_buf(i, j, 2) = path.normals[j].z;
              }
              for (size_t j = 0; j < cir_ampl_len; j++) {
                cir_value_buf(i, j) = std::complex<float>(
                    path.cir_ampl[j].real(), path.cir_ampl[j].imag());
              }
            }

            return py::make_tuple(num_paths, tx_ids, rx_ids, rx_indices, tx_ijs,
                                  rx_ijs, num_points_arr, point_types, points,
                                  object_ids, prim_ids, normals,
                                  vegetation_depths, cir_value, cir_delays);
          },
          [](py::tuple t) {
            if (t.size() == 0)
              return std::vector<emsolver::RayPath>();

            const size_t num_paths = t[0].cast<size_t>();

            using rp = emsolver::RayPath;
            const size_t tx_ij_len = sizeof(rp::tx_ij) / sizeof(rp::tx_ij[0]);
            const size_t rx_ij_len = sizeof(rp::rx_ij) / sizeof(rp::rx_ij[0]);
            const size_t point_types_len =
                sizeof(rp::point_types) / sizeof(rp::point_types[0]);
            const size_t points_len =
                sizeof(rp::points) / sizeof(rp::points[0]);
            const size_t object_ids_len =
                sizeof(rp::object_ids) / sizeof(rp::object_ids[0]);
            const size_t prim_ids_len =
                sizeof(rp::prim_ids) / sizeof(rp::prim_ids[0]);
            const size_t normals_len =
                sizeof(rp::normals) / sizeof(rp::normals[0]);
            const size_t vegetation_depths_len =
                sizeof(rp::vegetation_depths) /
                sizeof(rp::vegetation_depths[0]);
            const size_t cir_ampl_len =
                sizeof(rp::cir_ampl) / sizeof(rp::cir_ampl[0]);

            auto tx_ids_ptr = t[1].cast<py::array_t<int32_t>>().data();
            auto rx_ids_ptr = t[2].cast<py::array_t<int32_t>>().data();
            auto rx_indices_ptr = t[3].cast<py::array_t<int32_t>>().data();
            auto tx_ijs = t[4].cast<py::array_t<int32_t>>().unchecked<2>();
            auto rx_ijs = t[5].cast<py::array_t<int32_t>>().unchecked<2>();
            auto num_points_ptr = t[6].cast<py::array_t<int32_t>>().data();
            auto point_types = t[7].cast<py::array_t<int32_t>>().unchecked<2>();
            auto points = t[8].cast<py::array_t<float>>().unchecked<3>();
            auto object_ids = t[9].cast<py::array_t<int32_t>>().unchecked<2>();
            auto prim_ids = t[10].cast<py::array_t<int32_t>>().unchecked<2>();
            auto normals = t[11].cast<py::array_t<float>>().unchecked<3>();
            auto vegetation_depths =
                t[12].cast<py::array_t<float>>().unchecked<2>();
            auto cir_value =
                t[13].cast<py::array_t<std::complex<float>>>().unchecked<2>();
            auto cir_delays_ptr = t[14].cast<py::array_t<float>>().data();

            std::vector<emsolver::RayPath> result;
            result.reserve(num_paths);

            for (size_t i = 0; i < num_paths; i++) {
              emsolver::RayPath path{};

              path.tx_id = tx_ids_ptr[i];
              path.rx_id = rx_ids_ptr[i];
              path.rx_index = rx_indices_ptr[i];
              path.num_points = num_points_ptr[i];
              path.cir_delay = cir_delays_ptr[i];

              std::copy(&tx_ijs(i, 0), &tx_ijs(i, 0) + tx_ij_len, path.tx_ij);
              std::copy(&rx_ijs(i, 0), &rx_ijs(i, 0) + rx_ij_len, path.rx_ij);
              std::copy(reinterpret_cast<const emsolver::EM_INTERACT_TYPE *>(
                            &point_types(i, 0)),
                        reinterpret_cast<const emsolver::EM_INTERACT_TYPE *>(
                            &point_types(i, 0) + point_types_len),
                        path.point_types);
              std::copy(&object_ids(i, 0), &object_ids(i, 0) + object_ids_len,
                        path.object_ids);
              std::copy(&prim_ids(i, 0), &prim_ids(i, 0) + prim_ids_len,
                        path.prim_ids);
              std::copy(&vegetation_depths(i, 0),
                        &vegetation_depths(i, 0) + vegetation_depths_len,
                        path.vegetation_depths);

              for (size_t j = 0; j < points_len; j++) {
                path.points[j] = {points(i, j, 0), points(i, j, 1),
                                  points(i, j, 2)};
              }

              for (size_t j = 0; j < normals_len; j++) {
                path.normals[j] = {normals(i, j, 0), normals(i, j, 1),
                                   normals(i, j, 2)};
              }

              for (size_t j = 0; j < cir_ampl_len; j++) {
                const auto &c = cir_value(i, j);
                path.cir_ampl[j] = emsolver::d_complex(c.real(), c.imag());
              }

              result.push_back(std::move(path));
            }

            return result;
          }));

  py::bind_vector<std::vector<emsolver::TXInfo>>(m, "TXInfoVec",
                                                 "Opaque type for List(TXInfo)")
      .def(py::pickle(
          [](const std::vector<emsolver::TXInfo> &v) {
            py::list result;
            for (const auto &tx : v) {
              result.append(py::cast(tx));
            }
            return result;
          },
          [](py::list l) {
            std::vector<emsolver::TXInfo> result;
            result.reserve(py::len(l));
            for (const auto &item : l) {
              result.push_back(item.cast<emsolver::TXInfo>());
            }
            return result;
          }));

  py::bind_vector<std::vector<emsolver::RXInfo>>(m, "RXInfoVec",
                                                 "Opaque type for List(RXInfo)")
      .def(py::pickle(
          [](const std::vector<emsolver::RXInfo> &v) {
            py::list result;
            for (const auto &rx : v) {
              result.append(py::cast(rx));
            }
            return result;
          },
          [](py::list l) {
            std::vector<emsolver::RXInfo> result;
            result.reserve(py::len(l));
            for (const auto &item : l) {
              result.push_back(item.cast<emsolver::RXInfo>());
            }
            return result;
          }));

  py::bind_vector<std::vector<emsolver::ScattererInfo>>(
      m, "ScattererInfoVec", "Opaque type for List(ScattererInfo)")
      .def(py::pickle(
          [](const std::vector<emsolver::ScattererInfo> &v) {
            py::list result;
            for (const auto &si : v) {
              result.append(py::cast(si));
            }
            return result;
          },
          [](py::list l) {
            std::vector<emsolver::ScattererInfo> result;
            result.reserve(py::len(l));
            for (const auto &item : l) {
              result.push_back(item.cast<emsolver::ScattererInfo>());
            }
            return result;
          }));

  py::bind_vector<std::vector<emsolver::CIRResult>>(
      m, "CIRResultVec", "Opaque type for List(CIRResult)")
      .def(py::pickle(
          [](const std::vector<emsolver::CIRResult> &v) {
            py::list result;
            for (const auto &cir : v) {
              result.append(py::cast(cir));
            }
            return result;
          },
          [](py::list l) {
            std::vector<emsolver::CIRResult> result;
            result.reserve(py::len(l));
            for (const auto &item : l) {
              result.push_back(item.cast<emsolver::CIRResult>());
            }
            return result;
          }));

  py::bind_vector<std::vector<emsolver::VegetationInfo>>(
      m, "VegetationInfoVec", "Opaque type for List(VegetationInfo)")
      .def(py::pickle(
          [](const std::vector<emsolver::VegetationInfo> &v) {
            py::list result;
            for (const auto &si : v) {
              result.append(py::cast(si));
            }
            return result;
          },
          [](const py::list &l) {
            std::vector<emsolver::VegetationInfo> result;
            result.reserve(py::len(l));
            for (const auto &item : l) {
              result.push_back(item.cast<emsolver::VegetationInfo>());
            }
            return result;
          }));

  py::bind_map<
      std::unordered_map<std::string, std::pair<int, emsolver::EMMaterial>>>(
      m, "MaterialMap", "Opaque type for dict(str, (int, EMMaterial))")
      .def(py::pickle(
          [](const std::unordered_map<
              std::string, std::pair<int, emsolver::EMMaterial>> &m) {
            return py::make_tuple(map_to_vector(m));
          },
          [](py::tuple t) {
            if (t.size() != 1) {
              throw std::runtime_error("MaterialMap tuple must be of size 1");
            }

            auto vec = t[0].cast<std::vector<std::pair<
                std::string, std::pair<int, emsolver::EMMaterial>>>>();
            return vector_to_map(vec);
          }));

  py::bind_map<std::unordered_map<
      std::string, std::pair<int, emsolver::EMVegetationMaterial_ITUR>>>(
      m, "VegetationMaterialITURMap",
      "Opaque type for dict(str, (int, EMVegetationMaterial_ITUR))")
      .def(py::pickle(
          [](const std::unordered_map<
              std::string, std::pair<int, emsolver::EMVegetationMaterial_ITUR>>
                 &m) { return py::make_tuple(map_to_vector(m)); },
          [](py::tuple t) {
            if (t.size() != 1) {
              throw std::runtime_error(
                  "VegetationMaterialITURMap tuple must be of size 1");
            }

            auto vec = t[0].cast<std::vector<std::pair<
                std::string,
                std::pair<int, emsolver::EMVegetationMaterial_ITUR>>>>();
            return vector_to_map(vec);
          }));

  py::enum_<emsolver::EM_INTERACT_TYPE>(m, "EMInteractType",
                                        py::module_local(false),
                                        "Types of electromagnetic interactions")
      .value("EMISSION", emsolver::EM_INTERACT_TYPE::Emission)
      .value("REFLECTION", emsolver::EM_INTERACT_TYPE::Reflection)
      .value("DIFFRACTION", emsolver::EM_INTERACT_TYPE::Diffraction)
      .value("DIFFUSE", emsolver::EM_INTERACT_TYPE::Diffuse)
      .value("RECEPTION", emsolver::EM_INTERACT_TYPE::Reception)
      .value("TRANSMISSION", emsolver::EM_INTERACT_TYPE::Transmission)
      .value("DIFFUSE_VEGETATION",
             emsolver::EM_INTERACT_TYPE::Diffuse_Vegetation)
      .value("TRANSMISSION_VEGETATION_IN",
             emsolver::EM_INTERACT_TYPE::Transmission_Vegetation_In)
      .value("TRANSMISSION_VEGETATION_OUT",
             emsolver::EM_INTERACT_TYPE::Transmission_Vegetation_Out)
      .value("RESERVED", emsolver::EM_INTERACT_TYPE::Reserved)
      .export_values()
      .def(py::pickle(
          [](const emsolver::EM_INTERACT_TYPE &e) -> py::object {
            return py::cast(static_cast<int32_t>(e));
          },
          [](py::object o) {
            return static_cast<emsolver::EM_INTERACT_TYPE>(o.cast<int32_t>());
          }));

  py::enum_<emsolver::EM_DIFFUSE_TYPE>(m, "EMDiffuseType",
                                       py::module_local(false),
                                       "Electromagnetic diffusion models")
      .value("LAMBERTIAN", emsolver::EM_DIFFUSE_TYPE::Lambertian)
      .value("DIRECTIONAL", emsolver::EM_DIFFUSE_TYPE::Directional)
      .export_values()
      .def(py::pickle(
          [](const emsolver::EM_DIFFUSE_TYPE &e) -> py::object {
            return py::cast(static_cast<int32_t>(e));
          },
          [](py::object o) {
            return static_cast<emsolver::EM_DIFFUSE_TYPE>(o.cast<int32_t>());
          }));

  py::enum_<emsolver::EM_DIFFRACTION_COEFFICIENT>(
      m, "EMDiffractionCoefficient", py::module_local(false),
      "UTD wedge diffraction coefficients")
      .value("WEIGHT_FREE", emsolver::EM_DIFFRACTION_COEFFICIENT::WeightFree)
      .value("EXACT_WEIGHTS",
             emsolver::EM_DIFFRACTION_COEFFICIENT::ExactWeights)
      .export_values()
      .def(py::pickle(
          [](const emsolver::EM_DIFFRACTION_COEFFICIENT &c) -> py::object {
            return py::cast(static_cast<int32_t>(c));
          },
          [](py::object state) {
            return static_cast<emsolver::EM_DIFFRACTION_COEFFICIENT>(
                state.cast<int32_t>());
          }));

  py::enum_<emsolver::EM_VEGETATION_MODEL>(m, "EMVegetationModel",
                                           py::module_local(false),
                                           "Electromagnetic vegetation models")
      .value("ITU_R", emsolver::EM_VEGETATION_MODEL::ITU_R)
      .export_values()
      .def(py::pickle(
          [](const emsolver::EM_VEGETATION_MODEL &e) -> py::object {
            return py::cast(static_cast<int32_t>(e));
          },
          [](py::object o) {
            return static_cast<emsolver::EM_VEGETATION_MODEL>(
                o.cast<int32_t>());
          }));

  py::enum_<emsolver::EM_TRUNCATION_SCOPE>(
      m, "EMTruncationScope", py::module_local(false),
      "Scope used when truncating retained paths")
      .value("POOLED", emsolver::EM_TRUNCATION_SCOPE::Pooled)
      .value("COMMON_SET", emsolver::EM_TRUNCATION_SCOPE::CommonSet)
      .export_values()
      .def(py::pickle(
          [](const emsolver::EM_TRUNCATION_SCOPE &scope) -> py::object {
            return py::cast(static_cast<int32_t>(scope));
          },
          [](py::object state) {
            return static_cast<emsolver::EM_TRUNCATION_SCOPE>(
                state.cast<int32_t>());
          }));

  py::enum_<emsolver::EM_TRUNCATION_POLICY>(
      m, "EMTruncationPolicy", py::module_local(false),
      "Order in which candidate paths are admitted when the per-pair cap "
      "binds")
      .value("WEIGHTED_STABLE", emsolver::EM_TRUNCATION_POLICY::WeightedStable)
      .value("NON_DIFFUSE_FIRST",
             emsolver::EM_TRUNCATION_POLICY::NonDiffuseFirst)
      .value("STRONGEST_POWER", emsolver::EM_TRUNCATION_POLICY::StrongestPower)
      .export_values()
      .def(py::pickle(
          [](const emsolver::EM_TRUNCATION_POLICY &policy) -> py::object {
            return py::cast(static_cast<int32_t>(policy));
          },
          [](py::object state) {
            return static_cast<emsolver::EM_TRUNCATION_POLICY>(
                state.cast<int32_t>());
          }));

  py::enum_<emsolver::ANTENNA_TYPE>(m, "AntennaType", py::module_local(false),
                                    "Antenna types")
      .value("ISOTROPIC", emsolver::ANTENNA_TYPE::Isotropic)
      .value("INFINITESIMAL_DIPOLE",
             emsolver::ANTENNA_TYPE::Infinitesimal_dipole)
      .value("HALFWAVE_DIPOLE", emsolver::ANTENNA_TYPE::Halfwave_dipole)
      .value("REC_MICROSTRIP_PATCH",
             emsolver::ANTENNA_TYPE::Rec_microstrip_patch)
      .value("THREEGPP_38901", emsolver::ANTENNA_TYPE::ThreeGPP_38901)
      .value("POLARIZED_ISOTROPIC", emsolver::ANTENNA_TYPE::Polarized_Isotropic)
      .export_values()
      .def(py::pickle(
          [](const emsolver::ANTENNA_TYPE &e) -> py::object {
            return py::cast(static_cast<int32_t>(e));
          },
          [](py::object o) {
            return static_cast<emsolver::ANTENNA_TYPE>(o.cast<int32_t>());
          }));

  py::enum_<emsolver::EMLogLevel>(m, "EMLogLevel", py::module_local(false),
                                  "Log levels")
      .value("ERROR", emsolver::EMLogLevel::ERROR)
      .value("NOTIFY", emsolver::EMLogLevel::NOTIFY)
      .value("WARNING", emsolver::EMLogLevel::WARNING)
      .value("INFO", emsolver::EMLogLevel::INFO)
      .value("DEBUG", emsolver::EMLogLevel::DEBUG)
      .value("VERBOSE", emsolver::EMLogLevel::VERBOSE)
      .export_values()
      .def(py::pickle(
          [](const emsolver::EMLogLevel &e) -> py::object {
            return py::cast(static_cast<int32_t>(e));
          },
          [](py::object o) {
            return static_cast<emsolver::EMLogLevel>(o.cast<int32_t>());
          }));

  py::class_<emsolver::Matrix4x4>(m, "Matrix4x4", py::module_local(false))
      .def(py::init<>())
      .def_property(
          "m",
          [](emsolver::Matrix4x4 &p) {
            return asim::c_2d_array_getter(p, p.m);
          },
          [](emsolver::Matrix4x4 &p, py::array_t<float> np_arr) {
            asim::c_2d_array_setter<float>(p.m, np_arr);
          },
          "4x4 matrix of type float32")
      .def("__repr__",
           [](const emsolver::Matrix4x4 &m) {
             return fmt::format("<Matrix4x4([{:.5f}, {:.5f}, {:.5f}, {:.5f},\n"
                                "          {:.5f}, {:.5f}, {:.5f}, {:.5f},\n"
                                "          {:.5f}, {:.5f}, {:.5f}, {:.5f},\n"
                                "          {:.5f}, {:.5f}, {:.5f}, {:.5f})>",
                                m.m[0][0], m.m[0][1], m.m[0][2], m.m[0][3],
                                m.m[1][0], m.m[1][1], m.m[1][2], m.m[1][3],
                                m.m[2][0], m.m[2][1], m.m[2][2], m.m[2][3],
                                m.m[3][0], m.m[3][1], m.m[3][2], m.m[3][3]);
           })
      .def("__eq__",
           [](const emsolver::Matrix4x4 &a, const emsolver::Matrix4x4 &b) {
             for (int i = 0; i < 4; i++) {
               for (int j = 0; j < 4; j++) {
                 if (a.m[i][j] != b.m[i][j]) {
                   return false;
                 }
               }
             }
             return true;
           })
      .def(py::pickle(
          [](const emsolver::Matrix4x4 &m) {
            return py::make_tuple(asim::c_2d_array_getter(m, m.m));
          },
          [](py::tuple t) {
            emsolver::Matrix4x4 m{};
            asim::c_2d_array_setter(m.m, t[0].cast<py::array_t<float>>());
            return m;
          }));

  py::class_<emsolver::EMMaterial>(m, "EMMaterial", py::module_local(false),
                                   "Electromagnetic material properties")
      .def(py::init<>())
      .def(py::init<float, float, float, float, float, float, float, int, int,
                    float, float>(),
           py::arg("a"), py::arg("b"), py::arg("c"), py::arg("d"),
           py::arg("roughness_rms"), py::arg("k_xpol"),
           py::arg("scattering_coeff"), py::arg("exponent_alpha_R"),
           py::arg("exponent_alpha_I"), py::arg("lambda_R"),
           py::arg("thickness_m"))
      .def_property(
          "a",
          [](const emsolver::EMMaterial &material) { return material.abcd.x; },
          [](emsolver::EMMaterial &material, const float a) {
            material.abcd.x = a;
          },
          "ITU-R P2040 a parameter for calculating the relative permittivity "
          "(float32)")
      .def_property(
          "b",
          [](const emsolver::EMMaterial &material) { return material.abcd.y; },
          [](emsolver::EMMaterial &material, const float b) {
            material.abcd.y = b;
          },
          "ITU-R P2040 b parameter for calculating the relative permittivity "
          "(float32)")
      .def_property(
          "c",
          [](const emsolver::EMMaterial &material) { return material.abcd.z; },
          [](emsolver::EMMaterial &material, const float c) {
            material.abcd.z = c;
          },
          "ITU-R P2040 c parameter for calculating the relative permittivity "
          "(float32)")
      .def_property(
          "d",
          [](const emsolver::EMMaterial &material) { return material.abcd.w; },
          [](emsolver::EMMaterial &material, const float d) {
            material.abcd.w = d;
          },
          "ITU-R P2040 d parameter for calculating the relative permittivity "
          "(float32)")
      .def_readwrite(
          "roughness_rms", &emsolver::EMMaterial::roughness_rms,
          "Root mean square of the surface roughness in meters (float32)")
      .def_readwrite(
          "k_xpol", &emsolver::EMMaterial::k_xpol,
          "Scattering cross-polarization/co-polarization power ratio (float32)")
      .def_readwrite("scattering_coeff",
                     &emsolver::EMMaterial::scattering_coeff,
                     "scattering coefficient in the effective roughness (ER) "
                     "model (float32)")
      .def_readwrite(
          "exponent_alpha_R", &emsolver::EMMaterial::exponent_alpha_R,
          "Integer exponent of the forward scattering lobe (in the specular "
          "reflection direction) in the directional diffuse model (int32)")
      .def_readwrite(
          "exponent_alpha_I", &emsolver::EMMaterial::exponent_alpha_I,
          "Integer exponent of the backward scattering lobe (in the incidence "
          "direction) in the directional diffuse model (int32)")
      .def_readwrite(
          "lambda_R", &emsolver::EMMaterial::lambda_R,
          "Ratio between the forward scattering power and the total scattering "
          "power in the directional diffuse model (float32)")
      .def_readwrite("thickness_m", &emsolver::EMMaterial::thickness_m,
                     "Thickness of the material in meters (float32)")
      .def("__repr__",
           [](const emsolver::EMMaterial &m) {
             return fmt::format(
                 "<EMMaterial(a={:.5f}, b={:.5f}, c={:.5f}, d={:.5f}, "
                 "roughness_rms={:.5f}, k_xpol={:.5f}, "
                 "scattering_coeff={:.5f}, exponent_alpha_R={}, "
                 "exponent_alpha_I={}, lambda_R={:.5f}, thickness_m={:.5f})>",
                 m.abcd.x, m.abcd.y, m.abcd.z, m.abcd.w, m.roughness_rms,
                 m.k_xpol, m.scattering_coeff, m.exponent_alpha_R,
                 m.exponent_alpha_I, m.lambda_R, m.thickness_m);
           })
      .def("__eq__",
           [](const emsolver::EMMaterial &a, const emsolver::EMMaterial &b) {
             return compare_materials(a, b);
           })
      .def(py::pickle(
          [](const emsolver::EMMaterial &m) {
            return py::make_tuple(m.abcd.x, m.abcd.y, m.abcd.z, m.abcd.w,
                                  m.roughness_rms, m.k_xpol, m.scattering_coeff,
                                  m.exponent_alpha_R, m.exponent_alpha_I,
                                  m.lambda_R, m.thickness_m);
          },
          [](py::tuple t) {
            emsolver::EMMaterial m{};
            m.abcd.x = t[0].cast<float>();
            m.abcd.y = t[1].cast<float>();
            m.abcd.z = t[2].cast<float>();
            m.abcd.w = t[3].cast<float>();
            m.roughness_rms = t[4].cast<float>();
            m.k_xpol = t[5].cast<float>();
            m.scattering_coeff = t[6].cast<float>();
            m.exponent_alpha_R = t[7].cast<int32_t>();
            m.exponent_alpha_I = t[8].cast<int32_t>();
            m.lambda_R = t[9].cast<float>();
            m.thickness_m = t[10].cast<float>();
            return m;
          }));

  py::class_<emsolver::EMVegetationMaterial_ITUR>(
      m, "EMVegetationMaterial_ITUR", py::module_local(false),
      "Electromagnetic vegetation material properties")
      .def(py::init<>())
      .def(py::init<float, float, float, float, float, float, float>(),
           py::arg("A"), py::arg("B"), py::arg("C"), py::arg("E"), py::arg("G"),
           py::arg("scattering_power_factor"), py::arg("k_xpol"))
      .def_readwrite("A", &emsolver::EMVegetationMaterial_ITUR::A,
                     "ITU-R P833-10 vegetation empirical parameter A (float32)")
      .def_readwrite("B", &emsolver::EMVegetationMaterial_ITUR::B,
                     "ITU-R P833-10 vegetation empirical parameter B (float32)")
      .def_readwrite("C", &emsolver::EMVegetationMaterial_ITUR::C,
                     "ITU-R P833-10 vegetation empirical parameter C (float32)")
      .def_readwrite("E", &emsolver::EMVegetationMaterial_ITUR::E,
                     "ITU-R P833-10 vegetation empirical parameter E (float32)")
      .def_readwrite("G", &emsolver::EMVegetationMaterial_ITUR::G,
                     "ITU-R P833-10 vegetation empirical parameter G (float32)")
      .def_readwrite(
          "scattering_power_factor",
          &emsolver::EMVegetationMaterial_ITUR::scattering_power_factor,
          "Scattering power factor (float32)")
      .def_readwrite(
          "k_xpol", &emsolver::EMVegetationMaterial_ITUR::k_xpol,
          "Scattering cross-polarization/co-polarization power ratio (float32)")
      .def("__repr__",
           [](const emsolver::EMVegetationMaterial_ITUR &m) {
             return fmt::format(
                 "<EMMaterial(A={:.5f}, B={:.5f}, C={:.5f}, E={:.5f}, "
                 "G={:.5f}, scattering_power_factor={:.5f}, k_xpol={:.5f})>",
                 m.A, m.B, m.C, m.E, m.G, m.scattering_power_factor, m.k_xpol);
           })
      .def("__eq__",
           [](const emsolver::EMVegetationMaterial_ITUR &a,
              const emsolver::EMVegetationMaterial_ITUR &b) {
             return a.A == b.A && a.B == b.B && a.C == b.C && a.E == b.E &&
                    a.G == b.G &&
                    a.scattering_power_factor == b.scattering_power_factor &&
                    a.k_xpol == b.k_xpol;
           })
      .def(py::pickle(
          [](const emsolver::EMVegetationMaterial_ITUR &m) {
            return py::make_tuple(m.A, m.B, m.C, m.E, m.G,
                                  m.scattering_power_factor, m.k_xpol);
          },
          [](py::tuple t) {
            emsolver::EMVegetationMaterial_ITUR m{};
            m.A = t[0].cast<float>();
            m.B = t[1].cast<float>();
            m.C = t[2].cast<float>();
            m.E = t[3].cast<float>();
            m.G = t[4].cast<float>();
            m.scattering_power_factor = t[5].cast<float>();
            m.k_xpol = t[6].cast<float>();
            return m;
          }));

  py::class_<emsolver::RayPath>(
      m, "RayPath", py::module_local(false),
      "Stores geometry and EM data of a propagation path")
      .def(py::init<>())
      .def_readwrite("tx_id", &emsolver::RayPath::tx_id, "ID of the RU (int32)")
      .def_readwrite("rx_id", &emsolver::RayPath::rx_id, "ID of the UE (int32)")
      .def_readwrite("rx_index", &emsolver::RayPath::rx_index,
                     "Index of the UE (int32)")
      .def_readwrite("num_points", &emsolver::RayPath::num_points,
                     "Number of interaction points from the RU to UE (int32)")
      .def_readwrite("cir_delay", &emsolver::RayPath::cir_delay,
                     "Propagation delay of the path in seconds (float32)")
      .def_property(
          "tx_ij",
          [](emsolver::RayPath &p) { return asim::c_array_getter(p, p.tx_ij); },
          [](emsolver::RayPath &p, py::array_t<int32_t> np_arr) {
            asim::c_array_setter(p.tx_ij, np_arr);
          },
          "Pair of indices of the antenna element on the RU panel "
          "(i=horizontal, j=vertical) (np.NDArray[np.int32])")
      .def_property(
          "rx_ij",
          [](emsolver::RayPath &p) { return asim::c_array_getter(p, p.rx_ij); },
          [](emsolver::RayPath &p, py::array_t<int32_t> np_arr) {
            asim::c_array_setter(p.rx_ij, np_arr);
          },
          "Pair of indices of the antenna element on the UE panel "
          "(i=horizontal, j=vertical) (np.NDArray[np.int32])")
      .def_property(
          "object_ids",
          [](emsolver::RayPath &p) {
            return asim::c_array_getter(p, p.object_ids);
          },
          [](emsolver::RayPath &p, py::array_t<int32_t> np_arr) {
            asim::c_array_setter(p.object_ids, np_arr);
          },
          "Array of indices of the geometry object at the interactions "
          "points: 0 for interactions on building and terrain mesh, and "
          "scatterer id starting from 1 for scatterers "
          "-1 otherwise (np.NDArray[np.int32])")
      .def_property(
          "prim_ids",
          [](emsolver::RayPath &p) {
            return asim::c_array_getter(p, p.prim_ids);
          },
          [](emsolver::RayPath &p, py::array_t<int32_t> np_arr) {
            asim::c_array_setter(p.prim_ids, np_arr);
          },
          "Array of indices of the geometry primitive at the interactions "
          "points: the hit triangle index for a reflection, hit edge index for "
          "a diffraction, -1 otherwise (np.NDArray[np.int32])")
      .def_property(
          "point_types",
          [](emsolver::RayPath &p) {
            return asim::c_array_getter(p, p.point_types);
          },
          [](emsolver::RayPath &p,
             py::array_t<emsolver::EM_INTERACT_TYPE> np_arr) {
            asim::c_array_setter(p.point_types, np_arr);
          },
          "Array of EM interaction types for points along the propagation path "
          "(np.NDArray[EM_INTERACT_TYPE])")
      .def_property(
          "points",
          [](emsolver::RayPath &p) {
            return asim::float3_c_array_getter(p, p.points);
          },
          [](emsolver::RayPath &p, py::array_t<float> np_arr) {
            asim::float3_c_array_setter(p.points, np_arr);
          },
          "Array of float3 storing the (x, y, z) coordinates of interaction "
          "points, in centimeters (np.NDArray[np.float32])")
      .def_property(
          "normals",
          [](emsolver::RayPath &p) {
            return asim::float3_c_array_getter(p, p.normals);
          },
          [](emsolver::RayPath &p, py::array_t<float> np_arr) {
            asim::float3_c_array_setter(p.normals, np_arr);
          },
          "Array of float3 storing the normals at the interaction points "
          "(np.NDArray[np.float32])")
      .def_property(
          "vegetation_depths",
          [](emsolver::RayPath &p) {
            return asim::c_array_getter(p, p.vegetation_depths);
          },
          [](emsolver::RayPath &p, py::array_t<float> np_arr) {
            asim::c_array_setter(p.vegetation_depths, np_arr);
          },
          "Array of float storing the vegetation depth at the vegetation "
          "interactions points (np.NDArray[np.float32])")
      .def_property(
          "cir_ampl",
          [](emsolver::RayPath &p) {
            return asim::cf_c_array_getter(p, p.cir_ampl);
          },
          [](emsolver::RayPath &p, py::array_t<std::complex<float>> np_arr) {
            asim::cf_c_array_setter(p.cir_ampl, np_arr);
          },
          "Array of four complex-valued elements storing the path CIR "
          "amplitude for four UE-RU polarization combinations "
          "(np.NDArray[np.complex64]), where cir_ampl[i*2+j] is for the UE's "
          "i-th polarization and the RU's jth polarization")
      .def("__repr__",
           [](const emsolver::RayPath &p) {
             std::string points_str;
             for (int i = 0; i < p.num_points; i++) {
               points_str +=
                   fmt::format("({:.4f}, {:.4f}, {:.4f}), ", p.points[i].x,
                               p.points[i].y, p.points[i].z);
             }
             return fmt::format("<RayPath(tx_id={}, rx_id={}, rx_index={}, "
                                "tx_ij=[{}, {}], rx_ij=[{}, {}], "
                                "num_points={}, points=[{}], "
                                "cir_delay={:.5e}, "
                                "cir_ampl=[{:.5e}+{:.5e}j, {:.5e}+{:.5e}j, "
                                "{:.5e}+{:.5e}j, {:.5e}+{:.5e}j])>",
                                p.tx_id, p.rx_id, p.rx_index, p.tx_ij[0],
                                p.tx_ij[1], p.rx_ij[0], p.rx_ij[1],
                                p.num_points, points_str, p.cir_delay,
                                p.cir_ampl[0].real(), p.cir_ampl[0].imag(),
                                p.cir_ampl[1].real(), p.cir_ampl[1].imag(),
                                p.cir_ampl[2].real(), p.cir_ampl[2].imag(),
                                p.cir_ampl[3].real(), p.cir_ampl[3].imag());
           })
      .def("__eq__",
           [](const emsolver::RayPath &a, const emsolver::RayPath &b) {
             if (a.tx_id != b.tx_id || a.rx_id != b.rx_id ||
                 a.rx_index != b.rx_index || a.num_points != b.num_points ||
                 a.cir_delay != b.cir_delay)
               return false;

             for (size_t i = 0; i < sizeof(a.tx_ij) / sizeof(*a.tx_ij); i++) {
               if (a.tx_ij[i] != b.tx_ij[i] || a.rx_ij[i] != b.rx_ij[i])
                 return false;
             }

             for (int i = 0; i < a.num_points; i++) {
               if (a.point_types[i] != b.point_types[i] ||
                   a.object_ids[i] != b.object_ids[i] ||
                   a.prim_ids[i] != b.prim_ids[i] ||
                   a.vegetation_depths[i] != b.vegetation_depths[i])
                 return false;

               if (a.points[i].x != b.points[i].x ||
                   a.points[i].y != b.points[i].y ||
                   a.points[i].z != b.points[i].z ||
                   a.normals[i].x != b.normals[i].x ||
                   a.normals[i].y != b.normals[i].y ||
                   a.normals[i].z != b.normals[i].z)
                 return false;
             }

             for (size_t i = 0; i < sizeof(a.cir_ampl) / sizeof(*a.cir_ampl);
                  i++) {
               if (a.cir_ampl[i].real() != b.cir_ampl[i].real() ||
                   a.cir_ampl[i].imag() != b.cir_ampl[i].imag())
                 return false;
             }
             return true;
           })
      .def(py::pickle(
          [](const emsolver::RayPath &p) {
            return py::make_tuple(
                p.tx_id, p.rx_id, p.rx_index, asim::c_array_getter(p, p.tx_ij),
                asim::c_array_getter(p, p.rx_ij), p.num_points,
                asim::c_array_getter(p, p.point_types),
                asim::float3_c_array_getter(p, p.points),
                asim::c_array_getter(p, p.object_ids),
                asim::c_array_getter(p, p.prim_ids),
                asim::float3_c_array_getter(p, p.normals),
                asim::c_array_getter(p, p.vegetation_depths),
                asim::cf_c_array_getter(p, p.cir_ampl), p.cir_delay);
          },
          [](py::tuple t) {
            emsolver::RayPath p{};
            p.tx_id = t[0].cast<int32_t>();
            p.rx_id = t[1].cast<int32_t>();
            p.rx_index = t[2].cast<int32_t>();
            asim::c_array_setter(p.tx_ij, t[3].cast<py::array_t<int32_t>>());
            asim::c_array_setter(p.rx_ij, t[4].cast<py::array_t<int32_t>>());
            p.num_points = t[5].cast<int32_t>();
            asim::c_array_setter(
                p.point_types,
                t[6].cast<py::array_t<emsolver::EM_INTERACT_TYPE>>());
            asim::float3_c_array_setter(p.points,
                                        t[7].cast<py::array_t<float>>());
            asim::c_array_setter(p.object_ids,
                                 t[8].cast<py::array_t<int32_t>>());
            asim::c_array_setter(p.prim_ids, t[9].cast<py::array_t<int32_t>>());

            asim::float3_c_array_setter(p.normals,
                                        t[10].cast<py::array_t<float>>());
            asim::c_array_setter(p.vegetation_depths,
                                 t[11].cast<py::array_t<float>>());
            asim::cf_c_array_setter(
                p.cir_ampl, t[12].cast<py::array_t<std::complex<float>>>());
            p.cir_delay = t[13].cast<float>();

            return p;
          }));
  // Host bytes per RayPath record, for sizing copy_ray_paths_to_host output.
  m.attr("RAY_PATH_NBYTES") = py::int_(sizeof(emsolver::RayPath));

  py::class_<emsolver::AntennaPattern>(
      m, "AntennaPattern", py::module_local(false),
      "Radiation pattern for a given antenna element, for either a built-in or "
      "custom antenna type.  Currently only supports pattern at a single "
      "frequency.")
      .def(py::init<>())
      .def(py::init<int32_t, std::vector<std::vector<emsolver::d_complex>>,
                    std::vector<std::vector<emsolver::d_complex>>>(),
           py::arg("pattern_type"), py::arg("ampls_theta"),
           py::arg("ampls_phi"))
      .def_readwrite("pattern_type", &emsolver::AntennaPattern::pattern_type,
                     "An integer indicating the radiation pattern type as "
                     "defined in the ANTENNA_TYPE enumeration (int32)")
      .def_readwrite("ampls_theta", &emsolver::AntennaPattern::ampls_theta,
                     "Two-dimensional List storing the complex-valued "
                     "amplitudes of the antenna radiated field along the theta "
                     "(elevation) direction, where each inner vector stores "
                     "the amplitude for one frequency (List(List(complex64)))")
      .def_readwrite("ampls_phi", &emsolver::AntennaPattern::ampls_phi,
                     "Two-dimensional List storing the complex-valued "
                     "amplitudes of the antenna radiated field along the phi "
                     "(azimuthal) direction, where each inner vector stores "
                     "the amplitude for one frequency (List(List(complex64)))")
      .def("__repr__",
           [](const emsolver::AntennaPattern &p) {
             return fmt::format(
                 "<AntennaPattern(type={}, num_freqs={}, samples_theta={}, "
                 "samples_phi={})>",
                 p.pattern_type, p.ampls_theta.size(),
                 p.ampls_theta.empty() ? 0 : p.ampls_theta[0].size(),
                 p.ampls_phi.empty() ? 0 : p.ampls_phi[0].size());
           })
      .def("__eq__",
           [](const emsolver::AntennaPattern &a,
              const emsolver::AntennaPattern &b) {
             return compare_patterns(a, b);
           })
      .def(py::pickle(
          [](const emsolver::AntennaPattern &p) {
            return py::make_tuple(p.pattern_type, p.ampls_theta, p.ampls_phi);
          },
          [](py::tuple t) {
            emsolver::AntennaPattern p{};
            p.pattern_type = t[0].cast<int>();
            p.ampls_theta =
                t[1].cast<std::vector<std::vector<emsolver::d_complex>>>();
            p.ampls_phi =
                t[2].cast<std::vector<std::vector<emsolver::d_complex>>>();
            return p;
          }));

  py::class_<emsolver::AntennaPanel>(
      m, "AntennaPanel", py::module_local(false),
      "Antenna panel information, where the number of elements in the panel is "
      "given by num_loc_antenna_horz*num_loc_antenna_vert*num_polarizations")
      .def(py::init<>())
      .def(py::init<std::string, std::vector<std::string>, std::vector<int32_t>,
                    std::vector<float>, std::vector<float>, std::vector<float>,
                    double, bool, int32_t, int32_t, double, double, double,
                    double>(),
           py::arg("panel_name"), py::arg("antenna_names"),
           py::arg("antenna_pattern_indices"), py::arg("frequencies"),
           py::arg("thetas"), py::arg("phis"), py::arg("reference_freq"),
           py::arg("dual_polarized"), py::arg("num_loc_antenna_horz"),
           py::arg("num_loc_antenna_vert"), py::arg("antenna_spacing_horz"),
           py::arg("antenna_spacing_vert"),
           py::arg("antenna_roll_angle_first_polz"),
           py::arg("antenna_roll_angle_second_polz"))
      .def_readwrite("panel_name", &emsolver::AntennaPanel::panel_name,
                     "Name of the panel (str)")
      .def_readwrite(
          "antenna_names", &emsolver::AntennaPanel::antenna_names,
          "List of names of all antenna elements in the panel (List(str))")
      .def_readwrite("antenna_pattern_indices",
                     &emsolver::AntennaPanel::antenna_pattern_indices,
                     "List of indices to the patterns list for the antenna "
                     "elements in the panel (List(int32))")
      .def_readwrite(
          "frequencies", &emsolver::AntennaPanel::frequencies,
          "List of frequencies for the antenna radiation patterns of the "
          "antenna elements in the panel, in Hertz (List(float32))")
      .def_readwrite(
          "thetas", &emsolver::AntennaPanel::thetas,
          "List of elevation angles of the radiation pattern for all antenna "
          "elements in the panel, in radians (List(float32))")
      .def_readwrite(
          "phis", &emsolver::AntennaPanel::phis,
          "List of azimuthal angles of the radiation pattern for all antenna "
          "elements in the panel, in radians (List(float32))")
      .def_readwrite("reference_freq", &emsolver::AntennaPanel::reference_freq,
                     "Center frequency of the panel, in Hertz (float64)")
      .def_readwrite("dual_polarized", &emsolver::AntennaPanel::dual_polarized,
                     "Indicates if the panel antennas are dual- or "
                     "single-polarized (bool)")
      .def_readwrite("num_loc_antenna_horz",
                     &emsolver::AntennaPanel::num_loc_antenna_horz,
                     "Number of antenna element locations in the planar array "
                     "along a row (int32)")
      .def_readwrite("num_loc_antenna_vert",
                     &emsolver::AntennaPanel::num_loc_antenna_vert,
                     "Number of antenna element locations in the planar array "
                     "along a column (int32)")
      .def_readwrite(
          "antenna_spacing_horz", &emsolver::AntennaPanel::antenna_spacing_horz,
          "Horizontal antenna element spacing, in centimeters (float64)")
      .def_readwrite(
          "antenna_spacing_vert", &emsolver::AntennaPanel::antenna_spacing_vert,
          "Vertical antenna element spacing, in centimeters (float64)")
      .def_readwrite("antenna_roll_angle_first_polz",
                     &emsolver::AntennaPanel::antenna_roll_angle_first_polz,
                     "Angular displacement of the antenna element for the "
                     "first polarization, in radians (float64)")
      .def_readwrite("antenna_roll_angle_second_polz",
                     &emsolver::AntennaPanel::antenna_roll_angle_second_polz,
                     "Angular displacement of the antenna element for the "
                     "second polarization, in radians (float64)")
      .def("__repr__",
           [](const emsolver::AntennaPanel &p) {
             return fmt::format(
                 "<AntennaPanel(name='{}', num_elements={}x{}, "
                 "reference_freq={:.5e}, dual_polarized={}, "
                 "num_patterns={}, num_freqs={})>",
                 p.panel_name, p.num_loc_antenna_horz, p.num_loc_antenna_vert,
                 p.reference_freq, p.dual_polarized,
                 p.antenna_pattern_indices.size(), p.frequencies.size());
           })
      .def("__eq__",
           [](const emsolver::AntennaPanel &a,
              const emsolver::AntennaPanel &b) { return compare_panels(a, b); })
      .def(py::pickle(
          [](const emsolver::AntennaPanel &p) {
            return py::make_tuple(
                p.panel_name, p.antenna_names, p.antenna_pattern_indices,
                p.frequencies, p.thetas, p.phis, p.reference_freq,
                p.dual_polarized, p.num_loc_antenna_horz,
                p.num_loc_antenna_vert, p.antenna_spacing_horz,
                p.antenna_spacing_vert, p.antenna_roll_angle_first_polz,
                p.antenna_roll_angle_second_polz);
          },
          [](py::tuple t) {
            emsolver::AntennaPanel p{};
            p.panel_name = t[0].cast<std::string>();
            p.antenna_names = t[1].cast<std::vector<std::string>>();
            p.antenna_pattern_indices = t[2].cast<std::vector<int>>();
            p.frequencies = t[3].cast<std::vector<float>>();
            p.thetas = t[4].cast<std::vector<float>>();
            p.phis = t[5].cast<std::vector<float>>();
            p.reference_freq = t[6].cast<double>();
            p.dual_polarized = t[7].cast<bool>();
            p.num_loc_antenna_horz = t[8].cast<int>();
            p.num_loc_antenna_vert = t[9].cast<int>();
            p.antenna_spacing_horz = t[10].cast<double>();
            p.antenna_spacing_vert = t[11].cast<double>();
            p.antenna_roll_angle_first_polz = t[12].cast<double>();
            p.antenna_roll_angle_second_polz = t[13].cast<double>();
            return p;
          }));

  py::class_<emsolver::AntennaInfo>(m, "AntennaInfo", py::module_local(false))
      .def(py::init<>())
      .def_readwrite("panels", &emsolver::AntennaInfo::panels,
                     "List of panels (List(AntennaPanel))")
      .def_readwrite("patterns", &emsolver::AntennaInfo::patterns,
                     "List of patterns (List(AntennaPattern))")
      .def("__repr__",
           [](const emsolver::AntennaInfo &i) {
             return fmt::format("<AntennaInfo(num_panels={}, num_patterns={})>",
                                i.panels.size(), i.patterns.size());
           })
      .def("__eq__",
           [](const emsolver::AntennaInfo &a, const emsolver::AntennaInfo &b) {
             if (a.panels.size() != b.panels.size()) {
               return false;
             }
             if (a.patterns.size() != b.patterns.size()) {
               return false;
             }

             const auto pattern_len = a.patterns.size();
             for (size_t i = 0; i < pattern_len; ++i) {
               if (!compare_patterns(a.patterns.at(i), b.patterns.at(i))) {
                 return false;
               }
             }

             const auto panel_len = a.panels.size();
             for (size_t i = 0; i < panel_len; ++i) {
               if (!compare_panels(a.panels.at(i), b.panels.at(i))) {
                 return false;
               }
             }

             return true;
           })
      .def(py::pickle(
          [](const emsolver::AntennaInfo &i) {
            return py::make_tuple(i.panels, i.patterns);
          },
          [](py::tuple t) {
            emsolver::AntennaInfo i;
            i.panels = t[0].cast<std::vector<emsolver::AntennaPanel>>();
            i.patterns = t[1].cast<std::vector<emsolver::AntennaPattern>>();
            return i;
          }));

  py::class_<emsolver::TXInfo>(m, "TXInfo", py::module_local(false),
                               "RU information")
      .def(py::init<>())
      .def_readwrite("tx_id", &emsolver::TXInfo::tx_ID, "ID of the RU (int32)")
      .def_readwrite("tx_center", &emsolver::TXInfo::tx_center,
                     "(x, y, z) coordinates of the RU center, in centimeters "
                     "(List(float3))")
      .def_readwrite("t_tx", &emsolver::TXInfo::Ttx,
                     "A 4x4 transformation matrix for the RU combining "
                     "translation and rotation, in centimeters (Matrix4x4)")
      .def_readwrite("panel_id", &emsolver::TXInfo::panel_id,
                     "List of indices identifying the panels used by the RU.  "
                     "Currently only len 1 is supported. (List(int32))")
      .def_readwrite(
          "height", &emsolver::TXInfo::height,
          "Height from RU base to the RU center, in centimeters (float32)")
      .def_readwrite("mech_azimuth_deg", &emsolver::TXInfo::mech_azimuth_deg,
                     "Mechanical azimuth of the RU, in degrees (float32)")
      .def_readwrite("mech_tilt_deg", &emsolver::TXInfo::mech_tilt_deg,
                     "Mechanical tilt of the RU, in degrees (float32)")
      .def_readwrite("carrier_freq", &emsolver::TXInfo::carrier_freq,
                     "RU carrier frequency, in Hertz (float32)")
      .def_readwrite("carrier_bandwidth", &emsolver::TXInfo::carrier_bandwidth,
                     "RU carrier bandwidth, in Hertz (float32)")
      .def_readwrite("subcarrier_spacing_hz",
                     &emsolver::TXInfo::subcarrier_spacing,
                     "RU subcarrier spacing, in Hertz (float32)")
      .def_readwrite("fft_size", &emsolver::TXInfo::fft_size,
                     "RU FFT size used for the wideband channel frequency "
                     "response calculation (int32)")
      .def_readwrite("radiated_power_w", &emsolver::TXInfo::radiated_power,
                     "Radiated power of the RU, in Watts (float32)")
      .def_readwrite("antenna_names", &emsolver::TXInfo::antenna_names,
                     "List of antenna names for all antenna elements in the RU "
                     "panel (List(str))")
      .def_readwrite("antenna_pattern_indices",
                     &emsolver::TXInfo::antenna_pattern_indices,
                     "List of indices to the patterns list for the antenna "
                     "elements in the panel (List(int32))")
      .def_readwrite("dual_polarized_antenna",
                     &emsolver::TXInfo::dual_polarized_antenna,
                     "Indicates if the panel antennas are dual- or "
                     "single-polarized (bool)")
      .def_readwrite(
          "antenna_rotation_angles", &emsolver::TXInfo::antenna_rotation_angles,
          "A List of length 2 with triplets storing rotation angles of the "
          "antennas: the first triplet is for the first polarization, and in "
          "case of dual-polarized antennas, the second triplet is for the "
          "second polarization (List(float3))")
      .def_readwrite("num_loc_antenna_horz",
                     &emsolver::TXInfo::num_loc_antenna_horz,
                     "Number of antenna element locations in the planar array "
                     "along a row (int32)")
      .def_readwrite("num_loc_antenna_vert",
                     &emsolver::TXInfo::num_loc_antenna_vert,
                     "Number of antenna element locations in the planar array "
                     "along a column (int32)")
      .def_readwrite("loc_antenna", &emsolver::TXInfo::loc_antenna,
                     "A List of (x, y, z) of the antenna positions within the "
                     "RU antenna panel, in centimers (List(float3))")
      .def_readwrite(
          "ij_antenna", &emsolver::TXInfo::ij_antenna,
          "A List of pairs of indices storing horizontal and vertical indices "
          "of the antenna elements in the panel (List(int32))")
      .def("__repr__",
           [](const emsolver::TXInfo &tx) {
             return fmt::format(
                 "<TXInfo(tx_id={}, center=({:.5f}, {:.5f}, {:.5f}), "
                 "height={:.5f}, azimuth={:.5f}°, tilt={:.5f}°, "
                 "freq={:.5e}Hz, bw={:.5e}Hz, array={}x{})>",
                 tx.tx_ID, tx.tx_center.x, tx.tx_center.y, tx.tx_center.z,
                 tx.height, tx.mech_azimuth_deg, tx.mech_tilt_deg,
                 tx.carrier_freq, tx.carrier_bandwidth, tx.num_loc_antenna_horz,
                 tx.num_loc_antenna_vert);
           })
      .def("__eq__",
           [](const emsolver::TXInfo &a, const emsolver::TXInfo &b) {
             for (int i = 0; i < 4; i++) {
               for (int j = 0; j < 4; j++) {
                 if (a.Ttx.m[i][j] != b.Ttx.m[i][j]) {
                   return false;
                 }
               }
             }
             return a.tx_ID == b.tx_ID &&
                    (a.tx_center.x == b.tx_center.x &&
                     a.tx_center.y == b.tx_center.y &&
                     a.tx_center.z == b.tx_center.z) &&
                    a.panel_id == b.panel_id && a.height == b.height &&
                    a.mech_azimuth_deg == b.mech_azimuth_deg &&
                    a.mech_tilt_deg == b.mech_tilt_deg &&
                    a.carrier_freq == b.carrier_freq &&
                    a.carrier_bandwidth == b.carrier_bandwidth &&
                    a.subcarrier_spacing == b.subcarrier_spacing &&
                    a.fft_size == b.fft_size &&
                    a.radiated_power == b.radiated_power &&
                    a.antenna_names == b.antenna_names &&
                    a.antenna_pattern_indices == b.antenna_pattern_indices &&
                    a.dual_polarized_antenna == b.dual_polarized_antenna &&
                    compare_float3_vectors(a.antenna_rotation_angles,
                                           b.antenna_rotation_angles) &&
                    a.num_loc_antenna_horz == b.num_loc_antenna_horz &&
                    a.num_loc_antenna_vert == b.num_loc_antenna_vert &&
                    compare_float3_vectors(a.loc_antenna, b.loc_antenna) &&
                    a.ij_antenna == b.ij_antenna;
           })
      .def(py::pickle(
          [](const emsolver::TXInfo &tx) {
            return py::make_tuple(
                tx.tx_ID,
                py::make_tuple(tx.tx_center.x, tx.tx_center.y, tx.tx_center.z),
                tx.Ttx, tx.panel_id, tx.height, tx.mech_azimuth_deg,
                tx.mech_tilt_deg, tx.carrier_freq, tx.carrier_bandwidth,
                tx.subcarrier_spacing, tx.fft_size, tx.radiated_power,
                tx.antenna_names, tx.antenna_pattern_indices,
                tx.dual_polarized_antenna, tx.antenna_rotation_angles,
                tx.num_loc_antenna_horz, tx.num_loc_antenna_vert,
                tx.loc_antenna, tx.ij_antenna);
          },
          [](py::tuple t) {
            emsolver::TXInfo tx{};
            tx.tx_ID = t[0].cast<int>();

            auto center = t[1].cast<py::tuple>();
            tx.tx_center.x = center[0].cast<float>();
            tx.tx_center.y = center[1].cast<float>();
            tx.tx_center.z = center[2].cast<float>();

            tx.Ttx = t[2].cast<emsolver::Matrix4x4>();
            tx.panel_id = t[3].cast<std::vector<int>>();
            tx.height = t[4].cast<float>();
            tx.mech_azimuth_deg = t[5].cast<float>();
            tx.mech_tilt_deg = t[6].cast<float>();
            tx.carrier_freq = t[7].cast<float>();
            tx.carrier_bandwidth = t[8].cast<float>();
            tx.subcarrier_spacing = t[9].cast<float>();
            tx.fft_size = t[10].cast<int>();
            tx.radiated_power = t[11].cast<float>();
            tx.antenna_names = t[12].cast<std::vector<std::string>>();
            tx.antenna_pattern_indices = t[13].cast<std::vector<int>>();
            tx.dual_polarized_antenna = t[14].cast<bool>();
            tx.antenna_rotation_angles = t[15].cast<std::vector<float3>>();
            tx.num_loc_antenna_horz = t[16].cast<int>();
            tx.num_loc_antenna_vert = t[17].cast<int>();
            tx.loc_antenna = t[18].cast<std::vector<float3>>();
            tx.ij_antenna = t[19].cast<std::vector<std::pair<int, int>>>();
            return tx;
          }));

  py::class_<emsolver::RXInfo>(m, "RXInfo", py::module_local(false))
      .def(py::init<>())
      .def_readwrite("rx_id", &emsolver::RXInfo::rx_ID, "ID of the UE (int32)")
      .def_readwrite(
          "rx_center", &emsolver::RXInfo::rx_center,
          "(x, y, z) coordinates of the UE center, in centimeters (float3)")
      .def_readwrite("t_rx", &emsolver::RXInfo::Trx,
                     "A 4x4 transformation matrix for the UE combining "
                     "translation and rotation, in centimeters (Matrix4x4)")
      .def_readwrite("panel_id", &emsolver::RXInfo::panel_id,
                     "A List of indices identifying the pnales used by the UE. "
                     " Currently only len 1 is supported. (List(int32))")
      .def_readwrite("radiated_power_w", &emsolver::RXInfo::radiated_power,
                     "Radiated power of the UE, in Watts (float32)")
      .def_readwrite(
          "antenna_names", &emsolver::RXInfo::antenna_names,
          "A List of names of all antenna elements in the UE panel (List(str))")
      .def_readwrite("antenna_pattern_indices",
                     &emsolver::RXInfo::antenna_pattern_indices,
                     "List of indices to the patterns list for the antenna "
                     "elements in the panel (List(int32))")
      .def_readwrite("dual_polarized_antenna",
                     &emsolver::RXInfo::dual_polarized_antenna,
                     "Indicates if the panel antennas are dual- or "
                     "single-polarized (bool)")
      .def_readwrite(
          "antenna_rotation_angles", &emsolver::RXInfo::antenna_rotation_angles,
          "A List of length 2 with triplets storing rotation angles of the "
          "antennas: the first triplet is for the first polarization, and in "
          "case of dual-polarized antennas, the second triplet is for the "
          "second polarization (List(float3))")
      .def_readwrite("num_loc_antenna_horz",
                     &emsolver::RXInfo::num_loc_antenna_horz,
                     "Number of antenna element locations in the planar array "
                     "along a row (int32)")
      .def_readwrite("num_loc_antenna_vert",
                     &emsolver::RXInfo::num_loc_antenna_vert,
                     "Number of antenna element locations in the planar array "
                     "along a column (int32)")
      .def_readwrite("loc_antenna", &emsolver::RXInfo::loc_antenna,
                     "A List of (x, y, z) of the antenna positions within the "
                     "RU antenna panel, in centimers (List(float3))")
      .def_readwrite(
          "ij_antenna", &emsolver::RXInfo::ij_antenna,
          "A List of pairs of indices storing horizontal and vertical indices "
          "of the antenna elements in the panel (List(int32))")
      .def("__repr__",
           [](const emsolver::RXInfo &rx) {
             return fmt::format(
                 "<RXInfo(rx_id={}, center=({:.5f}, {:.5f}, {:.5f}), "
                 "power={:.5e}W, array={}x{}, num_antennas={})>",
                 rx.rx_ID, rx.rx_center.x, rx.rx_center.y, rx.rx_center.z,
                 rx.radiated_power, rx.num_loc_antenna_horz,
                 rx.num_loc_antenna_vert, rx.antenna_names.size());
           })
      .def("__eq__",
           [](const emsolver::RXInfo &a, const emsolver::RXInfo &b) {
             for (int i = 0; i < 4; i++) {
               for (int j = 0; j < 4; j++) {
                 if (a.Trx.m[i][j] != b.Trx.m[i][j]) {
                   return false;
                 }
               }
             }
             return a.rx_ID == b.rx_ID &&
                    (a.rx_center.x == b.rx_center.x &&
                     a.rx_center.y == b.rx_center.y &&
                     a.rx_center.z == b.rx_center.z) &&
                    a.panel_id == b.panel_id &&
                    a.radiated_power == b.radiated_power &&
                    a.antenna_names == b.antenna_names &&
                    a.antenna_pattern_indices == b.antenna_pattern_indices &&
                    a.dual_polarized_antenna == b.dual_polarized_antenna &&
                    compare_float3_vectors(a.antenna_rotation_angles,
                                           b.antenna_rotation_angles) &&
                    a.num_loc_antenna_horz == b.num_loc_antenna_horz &&
                    a.num_loc_antenna_vert == b.num_loc_antenna_vert &&
                    compare_float3_vectors(a.loc_antenna, b.loc_antenna) &&
                    a.ij_antenna == b.ij_antenna;
           })
      .def(py::pickle(
          [](const emsolver::RXInfo &rx) {
            return py::make_tuple(
                rx.rx_ID,
                py::make_tuple(rx.rx_center.x, rx.rx_center.y, rx.rx_center.z),
                rx.Trx, rx.panel_id, rx.radiated_power, rx.antenna_names,
                rx.antenna_pattern_indices, rx.dual_polarized_antenna,
                rx.antenna_rotation_angles, rx.num_loc_antenna_horz,
                rx.num_loc_antenna_vert, rx.loc_antenna, rx.ij_antenna);
          },
          [](py::tuple t) {
            emsolver::RXInfo rx{};
            rx.rx_ID = t[0].cast<int>();

            auto center = t[1].cast<py::tuple>();
            rx.rx_center.x = center[0].cast<float>();
            rx.rx_center.y = center[1].cast<float>();
            rx.rx_center.z = center[2].cast<float>();

            rx.Trx = t[2].cast<emsolver::Matrix4x4>();
            rx.panel_id = t[3].cast<std::vector<int>>();
            rx.radiated_power = t[4].cast<float>();
            rx.antenna_names = t[5].cast<std::vector<std::string>>();
            rx.antenna_pattern_indices = t[6].cast<std::vector<int>>();
            rx.dual_polarized_antenna = t[7].cast<bool>();
            rx.antenna_rotation_angles = t[8].cast<std::vector<float3>>();
            rx.num_loc_antenna_horz = t[9].cast<int>();
            rx.num_loc_antenna_vert = t[10].cast<int>();
            rx.loc_antenna = t[11].cast<std::vector<float3>>();
            rx.ij_antenna = t[12].cast<std::vector<std::pair<int, int>>>();
            return rx;
          }));

  py::class_<emsolver::Mesh>(
      m, "Mesh", py::module_local(false),
      "Information about the triangular mesh of the scene")
      .def(py::init<>())
      .def_readwrite("mesh_vertices", &emsolver::Mesh::mesh_vertices,
                     "A List of vertices of the triangular mesh, in "
                     "centimeters (List(float3))")
      .def_readwrite(
          "triangle_material_ids", &emsolver::Mesh::triangle_material_ids,
          "A List of materical indices of the mesh triangles (List(int32)")
      .def_readwrite("is_diffusion", &emsolver::Mesh::is_diffusion,
                     "Indicates if the mesh is enabled for diffusion (bool)")
      .def_readwrite("is_diffraction", &emsolver::Mesh::is_diffraction,
                     "Indicates if the mesh is enabled for diffraction (bool)")
      .def_readwrite("is_transmission", &emsolver::Mesh::is_transmission,
                     "Indicates if the mesh is enabled for transmission (bool)")
      .def_readwrite("diffuse_dS_sqm", &emsolver::Mesh::diffuse_dS_sqm,
                     "Average diffuse surface element area in square meters. "
                     "Default 1.0. (float32)")
      .def("__repr__",
           [](const emsolver::Mesh &m) {
             return fmt::format(
                 "<Mesh(num_vertices={}, num_triangles={}, is_diffusion={}, "
                 "is_diffraction={}, is_transmission={}, diffuse_dS_sqm={})>",
                 m.mesh_vertices.size(), m.triangle_material_ids.size(),
                 m.is_diffusion, m.is_diffraction, m.is_transmission,
                 m.diffuse_dS_sqm);
           })
      .def("__eq__",
           [](const emsolver::Mesh &a, const emsolver::Mesh &b) {
             return compare_meshes(a, b);
           })
      .def(py::pickle(
          [](const emsolver::Mesh &m) {
            return py::make_tuple(m.mesh_vertices, m.triangle_material_ids,
                                  m.is_diffusion, m.is_diffraction,
                                  m.is_transmission, m.diffuse_dS_sqm);
          },
          [](py::tuple t) {
            emsolver::Mesh m{};
            m.mesh_vertices = t[0].cast<std::vector<float3>>();
            m.triangle_material_ids = t[1].cast<std::vector<int>>();
            m.is_diffusion = t[2].cast<bool>();
            m.is_diffraction = t[3].cast<bool>();
            m.is_transmission = t[4].cast<bool>();
            m.diffuse_dS_sqm = t[5].cast<float>();
            return m;
          }));

  py::class_<emsolver::BuildingEdge>(
      m, "BuildingEdge", py::module_local(false),
      "Information about a building edge extracted from scene geometry")
      .def(py::init<>())
      .def_readwrite("p1", &emsolver::BuildingEdge::p1,
                     "First edge endpoint (float3)")
      .def_readwrite("p2", &emsolver::BuildingEdge::p2,
                     "Second edge endpoint (float3)")
      .def_readwrite("e", &emsolver::BuildingEdge::e, "Edge direction (float3)")
      .def_readwrite("e1", &emsolver::BuildingEdge::e1,
                     "Direction vector for face 1 (float3)")
      .def_readwrite("e2", &emsolver::BuildingEdge::e2,
                     "Direction vector for face 2 (float3)")
      .def_readwrite("n1", &emsolver::BuildingEdge::n1,
                     "Normal vector for face 1 (float3)")
      .def_readwrite("n2", &emsolver::BuildingEdge::n2,
                     "Normal vector for face 2 (float3)")
      .def_readwrite("triangle_id1", &emsolver::BuildingEdge::triangle_id1,
                     "Triangle ID for face 1 (int32)")
      .def_readwrite("triangle_id2", &emsolver::BuildingEdge::triangle_id2,
                     "Triangle ID for face 2 (int32)")
      .def_readwrite("material_id1", &emsolver::BuildingEdge::material_id1,
                     "Material ID for face 1 (int32)")
      .def_readwrite("material_id2", &emsolver::BuildingEdge::material_id2,
                     "Material ID for face 2 (int32)")
      .def_readwrite("diffuse_attr_1", &emsolver::BuildingEdge::diffuse_attr_1,
                     "Diffuse attribute for face 1 (int32)")
      .def_readwrite("diffuse_attr_2", &emsolver::BuildingEdge::diffuse_attr_2,
                     "Diffuse attribute for face 2 (int32)")
      .def("__repr__",
           [](const emsolver::BuildingEdge &edge) {
             return fmt::format(
                 "<BuildingEdge(p1=({}, {}, {}), p2=({}, {}, {}), "
                 "triangle_id1={}, triangle_id2={}, material_id1={}, "
                 "material_id2={}, diffuse_attr_1={}, diffuse_attr_2={})>",
                 edge.p1.x, edge.p1.y, edge.p1.z, edge.p2.x, edge.p2.y,
                 edge.p2.z, edge.triangle_id1, edge.triangle_id2,
                 edge.material_id1, edge.material_id2, edge.diffuse_attr_1,
                 edge.diffuse_attr_2);
           })
      .def(
          "__eq__",
          [](const emsolver::BuildingEdge &a, const emsolver::BuildingEdge &b) {
            return compare_building_edges(a, b);
          })
      .def(py::pickle(
          [](const emsolver::BuildingEdge &edge) {
            return py::make_tuple(
                edge.p1, edge.p2, edge.e, edge.e1, edge.e2, edge.n1, edge.n2,
                edge.triangle_id1, edge.triangle_id2, edge.material_id1,
                edge.material_id2, edge.diffuse_attr_1, edge.diffuse_attr_2);
          },
          [](py::tuple t) {
            if (t.size() != 13) {
              throw std::runtime_error("BuildingEdge tuple must be of size 13");
            }

            emsolver::BuildingEdge edge{};
            edge.p1 = t[0].cast<float3>();
            edge.p2 = t[1].cast<float3>();
            edge.e = t[2].cast<float3>();
            edge.e1 = t[3].cast<float3>();
            edge.e2 = t[4].cast<float3>();
            edge.n1 = t[5].cast<float3>();
            edge.n2 = t[6].cast<float3>();
            edge.triangle_id1 = t[7].cast<int>();
            edge.triangle_id2 = t[8].cast<int>();
            edge.material_id1 = t[9].cast<int>();
            edge.material_id2 = t[10].cast<int>();
            edge.diffuse_attr_1 = t[11].cast<int>();
            edge.diffuse_attr_2 = t[12].cast<int>();
            return edge;
          }));

  py::enum_<emsolver::SCATTERER_TYPE>(
      m, "ScattererType", py::module_local(false), "Types of scatterers")
      .value("VEHICLE", emsolver::SCATTERER_TYPE::Vehicle)
      .export_values()
      .def(py::pickle(
          [](const emsolver::SCATTERER_TYPE &e) -> py::object {
            return py::cast(static_cast<int32_t>(e));
          },
          [](py::object o) {
            return static_cast<emsolver::SCATTERER_TYPE>(o.cast<int32_t>());
          }));

  py::class_<emsolver::ScattererInfo>(m, "ScattererInfo",
                                      py::module_local(false))
      .def(py::init<>())
      .def_readwrite("id", &emsolver::ScattererInfo::id,
                     "ID of the scatterer (int32)")
      .def_readwrite("type", &emsolver::ScattererInfo::type,
                     "Type of the scatterer (SCATTERER_TYPE)")
      .def_readwrite("mesh_ind", &emsolver::ScattererInfo::mesh_ind,
                     "Index to the array geometry_info.scatterer_mesh (int32)")
      .def_readwrite("transform", &emsolver::ScattererInfo::transform,
                     "A 4x4 transformation matrix for the scatterer combining "
                     "translation and rotation, in centimeters (Matrix4x4)")
      .def("__repr__",
           [](const emsolver::ScattererInfo &scatterer_info) {
             return fmt::format("<ScattererInfo(id={}, type={}, mesh_ind={})>",
                                scatterer_info.id,
                                static_cast<int32_t>(scatterer_info.type),
                                scatterer_info.mesh_ind);
           })
      .def("__eq__",
           [](const emsolver::ScattererInfo &a,
              const emsolver::ScattererInfo &b) {
             for (int i = 0; i < 4; i++) {
               for (int j = 0; j < 4; j++) {
                 if (a.transform.m[i][j] != b.transform.m[i][j]) {
                   return false;
                 }
               }
             }
             return a.id == b.id && a.type == b.type &&
                    a.mesh_ind == b.mesh_ind;
           })
      .def(py::pickle(
          [](const emsolver::ScattererInfo &scatterer_info) {
            return py::make_tuple(scatterer_info.id, scatterer_info.type,
                                  scatterer_info.mesh_ind,
                                  scatterer_info.transform);
          },
          [](py::tuple t) {
            emsolver::ScattererInfo scatterer_info{};
            scatterer_info.id = t[0].cast<int>();
            scatterer_info.type = t[1].cast<emsolver::SCATTERER_TYPE>();
            scatterer_info.mesh_ind = t[2].cast<int>();
            scatterer_info.transform = t[3].cast<emsolver::Matrix4x4>();
            return scatterer_info;
          }));

  py::enum_<emsolver::VEGETATION_TYPE>(
      m, "VegetationType", py::module_local(false), "Types of vegetation")
      .value("STREET_TREE", emsolver::VEGETATION_TYPE::Street_Tree)
      .export_values()
      .def(py::pickle(
          [](const emsolver::VEGETATION_TYPE &e) -> py::object {
            return py::cast(static_cast<int32_t>(e));
          },
          [](py::object o) {
            return static_cast<emsolver::VEGETATION_TYPE>(o.cast<int32_t>());
          }));

  py::class_<emsolver::VegetationInfo>(m, "VegetationInfo",
                                       py::module_local(false))
      .def(py::init<>())
      .def_readwrite("id", &emsolver::VegetationInfo::id,
                     "ID of the vegetation (int32)")
      .def_readwrite("type", &emsolver::VegetationInfo::type,
                     "Type of the vegetation (VEGETATION_TYPE)")
      .def_readwrite("vegetation_material_id",
                     &emsolver::VegetationInfo::vegetation_material_id,
                     "ID of the vegetation material (int32)")
      .def_readwrite("mesh_ind", &emsolver::VegetationInfo::mesh_ind,
                     "Index to the array geometry_info.vegetation_mesh (int32)")
      .def_readwrite("transform", &emsolver::VegetationInfo::transform,
                     "A 4x4 transformation matrix for the scatterer combining "
                     "translation and rotation, in centimeters (Matrix4x4)")
      .def("__repr__",
           [](const emsolver::VegetationInfo &vegetation_info) {
             return fields_repr("VegetationInfo", vegetation_info,
                                kVegetationInfoFields);
           })
      .def("__eq__",
           [](const emsolver::VegetationInfo &a,
              const emsolver::VegetationInfo &b) {
             return fields_equal(a, b, kVegetationInfoFields);
           })
      .def_property_readonly_static(
          "_fields",
          [](const py::object & /*cls*/) {
            return field_names(kVegetationInfoFields);
          },
          "Every VegetationInfo member, in the order of the pickle tuple")
      .def(py::pickle(
          [](const emsolver::VegetationInfo &vegetation_info) {
            return fields_to_tuple(vegetation_info, kVegetationInfoFields);
          },
          [](const py::tuple &state) {
            return fields_from_tuple<emsolver::VegetationInfo>(
                state, kVegetationInfoFields, kVegetationInfoFirstPickleSize,
                "VegetationInfo");
          }));

  py::class_<emsolver::GeometryInfo>(m, "GeometryInfo", py::module_local(false),
                                     "Information about the scene geometry")
      .def(py::init<>())
      .def_readwrite("building_mesh", &emsolver::GeometryInfo::building_mesh,
                     "A List of building meshes in the scene (List(Mesh))")
      .def_readwrite("terrain_mesh", &emsolver::GeometryInfo::terrain_mesh,
                     "A List of terrain meshes in the scene (List(Mesh))")
      .def_readwrite("scatterer_mesh", &emsolver::GeometryInfo::scatterer_mesh,
                     "A List of scatterer meshes in the scene (List(Mesh))")
      .def_readwrite(
          "scatterer_info", &emsolver::GeometryInfo::scatterer_info,
          "A List of scatterer info in the scene (List(ScattererInfo))")
      .def_readwrite("vegetation_mesh",
                     &emsolver::GeometryInfo::vegetation_mesh,
                     "A List of vegetation meshes in the scene (List(Mesh))")
      .def_readwrite(
          "vegetation_info", &emsolver::GeometryInfo::vegetation_info,
          "A List of vegetation info in the scene (List(VegetationInfo))")
      .def_readwrite("material_dict", &emsolver::GeometryInfo::material_dict,
                     "A dict storing all materials in the scene: key is "
                     "material name, value is a tuple of material ID and "
                     "EMMaterial (dict(str, (int32, EMMaterial)))")
      .def_readwrite(
          "vegetation_material_ITUR_dict",
          &emsolver::GeometryInfo::vegetation_material_ITUR_dict,
          "A dict storing all ITUR vegetation materials in the scene: key is "
          "material name, value is a tuple of material ID and "
          "EMVegetionMaterial_ITUR (dict(str, (int32, "
          "EMVegetationMaterial_ITUR)))")
      .def_readwrite("meters_per_unit",
                     &emsolver::GeometryInfo::meters_per_unit,
                     "Meters per unit used to convert between stages in "
                     "different units.  Default 0.01. (float32)")
      .def(
          "__repr__",
          [](const emsolver::GeometryInfo &g) {
            return fmt::format(
                "<GeometryInfo(num_buildings={}, num_terrains={}, "
                "num_scatterers={}, num_materials={}, meters_per_unit={:.5f})>",
                g.building_mesh.size(), g.terrain_mesh.size(),
                g.scatterer_info.size(), g.vegetation_mesh.size(),
                g.vegetation_info.size(), g.material_dict.size(),
                g.vegetation_material_ITUR_dict.size(), g.meters_per_unit);
          })
      .def(
          "__eq__",
          [](const emsolver::GeometryInfo &a, const emsolver::GeometryInfo &b) {
            if (a.building_mesh.size() != b.building_mesh.size()) {
              return false;
            }
            if (a.terrain_mesh.size() != b.terrain_mesh.size()) {
              return false;
            }
            const auto building_len = a.building_mesh.size();
            for (size_t i = 0; i < building_len; ++i) {
              if (!compare_meshes(a.building_mesh[i], b.building_mesh[i])) {
                return false;
              }
            }
            const auto terrain_len = a.terrain_mesh.size();
            for (size_t i = 0; i < terrain_len; ++i) {
              if (!compare_meshes(a.terrain_mesh[i], b.terrain_mesh[i])) {
                return false;
              }
            }
            const auto scatterer_mesh_len = a.scatterer_mesh.size();
            for (size_t i = 0; i < scatterer_mesh_len; ++i) {
              if (!compare_meshes(a.scatterer_mesh[i], b.scatterer_mesh[i])) {
                return false;
              }
            }
            const auto scatterer_info_len = a.scatterer_info.size();
            for (size_t i = 0; i < scatterer_info_len; ++i) {
              if (!(a.scatterer_info[i] == b.scatterer_info[i])) {
                return false;
              }
            }
            const auto vegetation_mesh_len = a.vegetation_mesh.size();
            for (size_t i = 0; i < vegetation_mesh_len; ++i) {
              if (!compare_meshes(a.vegetation_mesh[i], b.vegetation_mesh[i])) {
                return false;
              }
            }
            const auto vegetation_info_len = a.vegetation_info.size();
            for (size_t i = 0; i < vegetation_info_len; ++i) {
              if (!(a.vegetation_info[i] == b.vegetation_info[i])) {
                return false;
              }
            }

            return true;
          })
      .def(py::pickle(
          [](const emsolver::GeometryInfo &g) {
            auto material_vec = map_to_vector(g.material_dict);
            auto vegetation_material_vec =
                map_to_vector(g.vegetation_material_ITUR_dict);

            return py::make_tuple(
                g.building_mesh, g.terrain_mesh, g.scatterer_mesh,
                g.scatterer_info, g.vegetation_mesh, g.vegetation_info,
                material_vec, vegetation_material_vec, g.meters_per_unit);
          },
          [](py::tuple t) {
            if (t.size() != 9) {
              throw std::runtime_error("GeometryInfo tuple must be of size 9");
            }

            emsolver::GeometryInfo g{};
            g.building_mesh = t[0].cast<std::vector<emsolver::Mesh>>();
            g.terrain_mesh = t[1].cast<std::vector<emsolver::Mesh>>();
            g.scatterer_mesh = t[2].cast<std::vector<emsolver::Mesh>>();
            g.scatterer_info =
                t[3].cast<std::vector<emsolver::ScattererInfo>>();
            g.vegetation_mesh = t[4].cast<std::vector<emsolver::Mesh>>();
            g.vegetation_info =
                t[5].cast<std::vector<emsolver::VegetationInfo>>();

            auto material_vec = t[6].cast<std::vector<std::pair<
                std::string, std::pair<int, emsolver::EMMaterial>>>>();
            g.material_dict = vector_to_map(material_vec);

            auto vegetation_material_vec = t[7].cast<std::vector<std::pair<
                std::string,
                std::pair<int, emsolver::EMVegetationMaterial_ITUR>>>>();
            g.vegetation_material_ITUR_dict =
                vector_to_map(vegetation_material_vec);

            g.meters_per_unit = t[8].cast<float>();
            return g;
          }));

  const emsolver::RTConfig rt_config_defaults{};

  py::class_<emsolver::RTConfig>(m, "RTConfig", py::module_local(false),
                                 "Configuration of ray tracing parameters")
      .def(py::init<const emsolver::RTConfig &>()) // copy constructor
      .def(py::init([](int num_rays_in_thousands, int max_num_bounces,
                       int max_num_transmissions, float rx_sphere_radius_cm,
                       emsolver::EM_DIFFUSE_TYPE em_diffuse_type,
                       bool use_only_first_antenna_pair, bool write_cfr_results,
                       bool write_tau_mins, bool simulate_ran,
                       int max_num_paths_per_ant_pair,
                       emsolver::EM_VEGETATION_MODEL em_vegetation_model,
                       bool write_cir_results, bool copy_ray_paths_to_host,
                       bool write_delay_moments, bool write_truncation_receipts,
                       emsolver::EM_TRUNCATION_SCOPE truncation_scope,
                       bool write_cir_angles, bool fast_mode,
                       size_t vram_budget_bytes) {
             emsolver::RTConfig config{};
             config.num_rays_in_thousands = num_rays_in_thousands;
             config.max_num_bounces = max_num_bounces;
             config.max_num_transmissions = max_num_transmissions;
             config.rx_sphere_radius_cm = rx_sphere_radius_cm;
             config.em_diffuse_type = em_diffuse_type;
             config.use_only_first_antenna_pair = use_only_first_antenna_pair;
             config.write_cfr_results = write_cfr_results;
             config.write_tau_mins = write_tau_mins;
             config.simulate_ran = simulate_ran;
             config.max_num_paths_per_ant_pair = max_num_paths_per_ant_pair;
             config.em_vegetation_model = em_vegetation_model;
             config.write_cir_results = write_cir_results;
             config.copy_ray_paths_to_host = copy_ray_paths_to_host;
             config.write_delay_moments = write_delay_moments;
             config.write_truncation_receipts = write_truncation_receipts;
             config.truncation_scope = truncation_scope;
             config.write_cir_angles = write_cir_angles;
             config.fast_mode = fast_mode;
             config.vram_budget_bytes = vram_budget_bytes;
             return config;
           }),
           py::arg("num_rays_in_thousands") =
               rt_config_defaults.num_rays_in_thousands,
           py::arg("max_num_bounces") = rt_config_defaults.max_num_bounces,
           py::arg("max_num_transmissions") =
               rt_config_defaults.max_num_transmissions,
           py::arg("rx_sphere_radius_cm") =
               rt_config_defaults.rx_sphere_radius_cm,
           py::arg("em_diffuse_type") = rt_config_defaults.em_diffuse_type,
           py::arg("use_only_first_antenna_pair") =
               rt_config_defaults.use_only_first_antenna_pair,
           py::arg("write_cfr_results") = rt_config_defaults.write_cfr_results,
           py::arg("write_tau_mins") = rt_config_defaults.write_tau_mins,
           py::arg("simulate_ran") = rt_config_defaults.simulate_ran,
           py::arg("max_num_paths_per_ant_pair") =
               rt_config_defaults.max_num_paths_per_ant_pair,
           py::arg("em_vegetation_model") =
               rt_config_defaults.em_vegetation_model,
           py::arg("write_cir_results") = rt_config_defaults.write_cir_results,
           py::arg("copy_ray_paths_to_host") =
               rt_config_defaults.copy_ray_paths_to_host,
           py::arg("write_delay_moments") =
               rt_config_defaults.write_delay_moments,
           py::arg("write_truncation_receipts") =
               rt_config_defaults.write_truncation_receipts,
           py::arg("truncation_scope") = rt_config_defaults.truncation_scope,
           py::arg("write_cir_angles") = rt_config_defaults.write_cir_angles,
           py::arg("fast_mode") = rt_config_defaults.fast_mode,
           py::arg("vram_budget_bytes") = rt_config_defaults.vram_budget_bytes)
      .def_readwrite("num_rays_in_thousands",
                     &emsolver::RTConfig::num_rays_in_thousands,
                     "Number of emitted rays in thousands (int32)")
      .def_readwrite("max_num_bounces", &emsolver::RTConfig::max_num_bounces,
                     "Maximum number of scattering events for each emitted ray "
                     "type (int32)")
      .def_readwrite(
          "max_num_transmissions", &emsolver::RTConfig::max_num_transmissions,
          "Maximum number of building-wall transmissions per path (int32)")
      .def_readwrite("rx_sphere_radius_cm",
                     &emsolver::RTConfig::rx_sphere_radius_cm,
                     "Reception sphere radius, in centimeters (float)")
      .def_readwrite("rx_sphere_radius_max_cm",
                     &emsolver::RTConfig::rx_sphere_radius_max_cm,
                     "Cap of the range-dependent receiver detector window, in "
                     "centimeters: the window grows with the unfolded path "
                     "length from the floor rx_sphere_radius_cm up to this "
                     "value, and 0 keeps the fixed sphere of every earlier "
                     "release; read at solver construction and frozen there "
                     "(float)")
      .def_readwrite("em_diffuse_type", &emsolver::RTConfig::em_diffuse_type,
                     "Diffuse type to indicate the diffuse scattering model "
                     "(EM_DIFFUSE_TYPE)")
      .def_readwrite("use_only_first_antenna_pair",
                     &emsolver::RTConfig::use_only_first_antenna_pair,
                     "True=only trace results for the first RU-UE antenn pair, "
                     "False=trace all antennas (bool)")
      .def_readwrite("write_cfr_results",
                     &emsolver::RTConfig::write_cfr_results,
                     "Indicates whether or not to calculate channel frequency "
                     "response (bool)")
      .def_readwrite("write_tau_mins", &emsolver::RTConfig::write_tau_mins,
                     "Indicates whether or not to return the minimum "
                     "propagation delays during tracing (bool)")
      .def_readwrite("write_delay_moments",
                     &emsolver::RTConfig::write_delay_moments,
                     "Allocate/write 11 pre-truncation delay/direction moments "
                     "per receiver")
      .def_readwrite("write_truncation_receipts",
                     &emsolver::RTConfig::write_truncation_receipts,
                     "Emit slow-mode truncation diagnostics at INFO level")
      .def_readwrite("simulate_ran", &emsolver::RTConfig::simulate_ran,
                     "Deprecated compatibility member; in-process RAN mode "
                     "has been removed and this value must remain False (bool)")
      .def_readwrite("max_num_paths_per_ant_pair",
                     &emsolver::RTConfig::max_num_paths_per_ant_pair,
                     "Maximum number of paths per antenna pair (int32)")
      .def_readwrite("keller_exact_children",
                     &emsolver::RTConfig::keller_exact_children,
                     "Exact Keller children toward the receivers at each "
                     "capsule diffraction record: 1 (the default) solves them, "
                     "0 keeps the sampled fan only; other values are refused "
                     "(int32)")
      .def_readwrite("diffraction_coefficient",
                     &emsolver::RTConfig::diffraction_coefficient,
                     "UTD wedge diffraction coefficient of every diffraction "
                     "record (EM_DIFFRACTION_COEFFICIENT): EXACT_WEIGHTS (the "
                     "default) the exact-weight impedance-wedge coefficient, "
                     "WEIGHT_FREE the weight-free Kouyoumjian-Pathak body "
                     "kept for A/B comparison")
      .def_readwrite("diffuse_after_reflections",
                     &emsolver::RTConfig::diffuse_after_reflections,
                     "After how many specular reflections a wall hit may still "
                     "end the chain in one diffuse scatter toward each "
                     "intervisible receiver: -1 (the default) any depth within "
                     "max_num_bounces, 0 the first surface hit only (the "
                     "program before this field, for A/B), k >= 1 up to k "
                     "reflections before the scatter; values outside "
                     "[-1, MAX_NUM_BOUNCES - 1] are refused (int32)")
      .def_readwrite("scatter_first_reflections",
                     &emsolver::RTConfig::scatter_first_reflections,
                     "Scatter-first chains, a diffuse scatter first and the "
                     "specular reflections after it: 1 (the default) one "
                     "reflection after the scatter, k >= 1 up to k of them, "
                     "-1 any depth within max_num_bounces, 0 the program "
                     "before this field; values outside "
                     "[-1, MAX_NUM_BOUNCES - 1] are refused; read at solver "
                     "construction and frozen there (int32)")
      .def_readwrite("truncation_scope", &emsolver::RTConfig::truncation_scope,
                     "Slow-mode path-retention scope")
      .def_readwrite("truncation_policy",
                     &emsolver::RTConfig::truncation_policy,
                     "Order in which candidate paths are admitted when the "
                     "per-pair cap binds; read at solver construction and "
                     "frozen there (EMTruncationPolicy)")
      .def_readwrite("em_vegetation_model",
                     &emsolver::RTConfig::em_vegetation_model,
                     "Vegetation model (EM_VEGETATION_MODEL)")
      .def_readwrite("write_cir_results",
                     &emsolver::RTConfig::write_cir_results,
                     "Indicates whether or not to write CIR results to output "
                     "(bool)")
      .def_readwrite(
          "write_cir_angles", &emsolver::RTConfig::write_cir_angles,
          "Allocate/write CIR angle-of-departure and arrival buffers")
      .def_readwrite(
          "fast_mode", &emsolver::RTConfig::fast_mode,
          "Indicates whether or not to use fast mode for the EM Solver (bool)")
      .def_readwrite(
          "copy_ray_paths_to_host", &emsolver::RTConfig::copy_ray_paths_to_host,
          "Indicates whether or not to copy ray paths back to host memory "
          "(bool)")
      .def_readwrite(
          "vram_budget_bytes", &emsolver::RTConfig::vram_budget_bytes,
          "Solver VRAM planning budget in bytes; zero selects automatic sizing")
      .def_readwrite("edge_min_dihedral_deg",
                     &emsolver::RTConfig::edge_min_dihedral_deg,
                     "Smallest angle between two faces, in degrees, that makes "
                     "their shared edge a diffracting edge; read at solver "
                     "construction and frozen there (float)")
      .def_readwrite("edge_capsule_radius_cm",
                     &emsolver::RTConfig::edge_capsule_radius_cm,
                     "Radius of the detector cylinder around every diffracting "
                     "edge chain, in centimetres; read at solver construction "
                     "and frozen there (float)")
      .def_readwrite("edge_capsule_radius_max_cm",
                     &emsolver::RTConfig::edge_capsule_radius_max_cm,
                     "Cap of the range-dependent detector window around a "
                     "diffracting edge chain, in centimetres: the window grows "
                     "with the unfolded path length from the floor "
                     "edge_capsule_radius_cm up to this value, and 0 keeps the "
                     "fixed radius of every earlier release; read at solver "
                     "construction and frozen there (float)")
      .def_readwrite("aimed_los_rays", &emsolver::RTConfig::aimed_los_rays,
                     "One line-of-sight probe per receiver beside the ray "
                     "lattice: 1 (the default) casts it and finds every "
                     "unoccluded link at any ray budget, 0 is the program "
                     "before the field; other values are refused; read at "
                     "solver construction and frozen there (int32)")
      .def_readwrite("relaunch_election",
                     &emsolver::RTConfig::relaunch_election,
                     "One exact relaunch per discovered interaction chain and "
                     "receiver: 1 (the default) lets the smallest launch rank "
                     "relaunch and skips the duplicates, 0 relaunches on every "
                     "sphere crossing; the delivered path set is the same "
                     "either way; other values are refused; read at solver "
                     "construction and frozen there (int32)")
      .def_readwrite("building_contact_tol_cm",
                     &emsolver::RTConfig::building_contact_tol_cm,
                     "Contact tolerance of the building guards, in "
                     "centimeters: 20 (the default) reads two faces closer "
                     "than this as touching and drops the detector over the "
                     "pieces of an edge chain a neighbouring mesh covers, 0 "
                     "is the program before this field; other values must be "
                     "within [1, 100]; read at solver construction and frozen "
                     "there (float)")
      .def_readwrite("building_inside_guard",
                     &emsolver::RTConfig::building_inside_guard,
                     "Inside-building state for rays that crossed a wall: 2 "
                     "(the default) skips the faces of other building meshes "
                     "until the ray leaves the mesh it entered and counts a "
                     "wall drawn twice once, 1 is the same without that "
                     "party-wall rule, 0 the program before this field; 2 "
                     "needs building_contact_tol_cm > 0; other values are "
                     "refused; read at solver construction and frozen there "
                     "(int32)")
      .def("__repr__",
           [](const emsolver::RTConfig &rt) {
             return fields_repr("RTConfig", rt, kRtConfigFields);
           })
      .def("__eq__",
           [](const emsolver::RTConfig &a, const emsolver::RTConfig &b) {
             return fields_equal(a, b, kRtConfigFields);
           })
      .def_property_readonly_static(
          "_fields",
          [](const py::object & /*cls*/) {
            return field_names(kRtConfigFields);
          },
          "Every RTConfig member, in the order of the pickle tuple")
      .def(py::pickle(
          [](const emsolver::RTConfig &c) {
            return fields_to_tuple(c, kRtConfigFields);
          },
          [](const py::tuple &state) {
            return fields_from_tuple<emsolver::RTConfig>(
                state, kRtConfigFields, kRtConfigFirstPickleSize, "RTConfig");
          }));

  py::class_<emsolver::EMLogCallback>(m, "EMLogCallback",
                                      py::module_local(false))
      .def(py::init<>())
      .def(
          "__call__",
          [](emsolver::EMLogCallback &callback, emsolver::EMLogLevel level,
             const std::string &message) { callback(level, message); },
          "Log callback to be used by the EM solver library, for example when "
          "logging errors");

  m.def("supported_cuda_architectures", &emsolver::supported_cuda_architectures,
        "Returns list of supported cuda architectures based on emsolver "
        "library compilation, e.g. [80, 86, 89, 90, 100, 120, 121]");

  py::class_<emsolver::AerialEMSolver>(
      m, "AerialEMSolver", py::module_local(false), "EM solver class")
      .def(py::init([](const std::vector<emsolver::TXInfo> &txi,
                       const std::vector<emsolver::RXInfo> &rxi,
                       const emsolver::AntennaInfo &ai,
                       const emsolver::GeometryInfo &gi,
                       const emsolver::RTConfig &rtc, uintptr_t stream_handle) {
#ifdef ASIM_EMSOLVER_DUMP_ENABLED
             // Dump constructor parameters for API replay
             dump(dump_counter, txi, rxi, ai, gi, rtc);
             dump_counter++;
#endif

             auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
             return std::make_unique<emsolver::AerialEMSolver>(txi, rxi, ai, gi,
                                                               rtc, stream);
           }),
           py::arg("tx_info"), py::arg("rx_info"), py::arg("antenna_info"),
           py::arg("geometry_info"), py::arg("rt_cfg"), py::arg("cuda_stream"),
           R"pbdoc(
           Initializes an AerialEMSolver instance.

           Args:
               tx_info (TXInfoVec): A list of RU information structures.
               rx_info (RXInfoVec): A list of UE information structures.
               antenna_info (AntennaInfo): Information about the antenna panels and radiation patterns.
               geometry_info (GeometryInfo): Information regarding the scene geometry and materials.
               rt_cfg (RTConfig): Ray tracing configuration settings.
               cuda_stream (uintptr): Handle to the CUDA stream (cudaStream_t).

           Returns:
               A new instance of AerialEMSolver.
         )pbdoc")
      .def("register_log_callback",
           &emsolver::AerialEMSolver::registerLogCallback, py::arg("func"),
           R"pbdoc(
           Register an log callback for the EM solver library.

           Args:
               func (EMLogCallback): Function callback on logging events in the EM solver library.
         )pbdoc")
      .def(
          "register_py_logger",
          [](emsolver::AerialEMSolver &solver) {
            py::module logging = py::module::import("logging");
            py::object getLogger = logging.attr("getLogger");
            py::object logger = getLogger("emsolver");

            std::unordered_map<emsolver::EMLogLevel, int> level_map = {
                {emsolver::EMLogLevel::ERROR, 40},   // logging.ERROR
                {emsolver::EMLogLevel::NOTIFY, 20},  // logging.INFO
                {emsolver::EMLogLevel::WARNING, 30}, // logging.WARNING
                {emsolver::EMLogLevel::INFO, 20},    // logging.INFO
                {emsolver::EMLogLevel::DEBUG, 10},   // logging.DEBUG
                {emsolver::EMLogLevel::VERBOSE, 5}   // logging.VERBOSE (custom)
            };

            auto default_callback = [logger,
                                     level_map](emsolver::EMLogLevel level,
                                                const std::string &message) {
              auto log_level = level_map.at(level);
              logger.attr("log")(log_level, message);
            };
            return solver.registerLogCallback(
                emsolver::EMLogCallback(default_callback));
          },
          R"pbdoc(Register Python's default logger as the callback.)pbdoc")
      .def(
          "deregister_py_logger",
          [](emsolver::AerialEMSolver &solver) {
            return solver.deregisterLogCallback();
          },
          R"pbdoc(Deregister Python's default logger as the callback.)pbdoc")
      .def("get_building_edges", &emsolver::AerialEMSolver::getBuildingEdges,
           R"pbdoc(
      Returns the building edges extracted from the current scene geometry.

      Returns:
          BuildingEdgeVec: Copy of the solver's current building-edge data.
    )pbdoc")
      .def(
          "copy_results_from_device_to_host",
          [](emsolver::AerialEMSolver &em,
             const std::vector<uint32_t> &tx_indices,
             const std::vector<std::vector<uint32_t>> &rx_indices,
             const emsolver::RTConfig &rt_cfg, const int symbols_per_slot,
             std::vector<intptr_t> &d_cfrs,
             std::vector<std::vector<emsolver::d_complex>> &h_cfrs) {
            auto dacr = asim::iptr_to_vec<emsolver::d_complex *>(d_cfrs);

            if (h_cfrs.size() != d_cfrs.size()) {
              throw std::invalid_argument(
                  "Device and host result size mismatch");
            }

            auto ret =
                em.copyResultsFromDeviceToHost(tx_indices, rx_indices, rt_cfg,
                                               symbols_per_slot, dacr, &h_cfrs);

            return ret;
          },
          py::arg("tx_indices"), py::arg("rx_indices"), py::arg("rt_cfg"),
          py::arg("symbols_per_slot"), py::arg("d_cfrs"), py::arg("h_cfrs"),
          R"pbdoc(
            Copies results from device memory to host memory.

            This function retrieves the results from the device, based on the provided RU transmit (TX)
            and UE receive (RX) indices, RTConfig configuration, and the specified number of symbols per slot.
            The results are stored in a host-side complex floating-point array.

            Parameters:
                tx_indices (List(uint32)): List of RU indices.
                rx_indices (List(List(uint32))): List of selected UE indices for each RU.
                rt_cfg (RTConfig): The raytracing configuration.
                symbols_per_slot (int32): Number of symbols per slot (either 1 or 14).
                d_cfrs (List(intptr_t)): List of device pointers for CFR results.  The order of the list follows the RU indices from tx_indices.
                h_cfrs (DeviceComplex2DVec): (Output parameter) Results are copied to this 2D complex vector of CFRs on the host.
            Returns:
                tuple: A pair containing:
                    - ret (int32): Return code (== 0 for success, < 0 for error).
        )pbdoc")
      // Overload 1: Broadcast style - same RU/UE config for all time steps
      // tx_indices: U32Vec (1D), rx_indices: U32VecVec (2D)
      .def(
          "allocate_device_mem_for_results",
          [](emsolver::AerialEMSolver &em,
             const std::vector<emsolver::TXInfo> &tx_info,
             const std::vector<emsolver::RXInfo> &rx_info,
             const std::vector<uint32_t> &tx_indices,
             const Jagged2D<uint32_t> &rx_indices,
             const emsolver::RTConfig &rt_cfg, const int symbols_per_slot,
             std::vector<intptr_t> &d_cfrs, std::vector<intptr_t> &d_tau_mins,
             emsolver::MultiTimeStepCIRResult &cir_result, int num_time_steps,
             bool use_async_alloc, bool allow_host_resident_results) {
            return allocate_device_mem_helper(
                em, tx_info, rx_info, tx_indices, rx_indices.data, rt_cfg,
                symbols_per_slot, d_cfrs, d_tau_mins, cir_result,
                num_time_steps, use_async_alloc, allow_host_resident_results);
          },
          py::arg("tx_info"), py::arg("rx_info"), py::arg("tx_indices"),
          py::arg("rx_indices"), py::arg("rt_cfg"), py::arg("symbols_per_slot"),
          py::arg("d_cfrs"), py::arg("d_tau_mins"), py::arg("cir_result"),
          py::arg("num_time_steps") = 1, py::arg("use_async_alloc") = true,
          py::arg("allow_host_resident_results") = false,
          R"pbdoc(
            Allocates device memory for storing results (broadcast mode).

            Uses the same RU/UE configuration for all time steps.

            Parameters:
                tx_info (TxInfoVec): List of RU information.
                rx_info (RXInfoVec): List of UE information.
                tx_indices (U32Vec): RU indices (1D).
                rx_indices (U32VecVec): UE indices per RU (2D).
                rt_cfg (RTConfig): The raytracing configuration.
                symbols_per_slot (int32): Number of symbols per slot (1 or 14).
                d_cfrs (IPtrVec): (Output) Device pointers for CFR results.
                d_tau_mins (IPtrVec): (Output) Device pointers for tau minimums.
                cir_result (MultiTimeStepCIRResult): (Output) CIR allocation.
                num_time_steps (int32): Number of time steps (default=1).
                use_async_alloc (bool): The allocator only: cudaMallocAsync
                    (default=True) or cudaMalloc, the memory CUDA IPC
                    handles export (False). It does not decide where the
                    buffers live.
                allow_host_resident_results (bool): A reservation the
                    device cannot hold is placed in host-resident memory
                    (True) or refused with a return code < 0 (default=False).
                    True needs use_async_alloc=True.

            Returns:
                int32: Return code (== 0 for success, < 0 for error).
        )pbdoc")

      // Overload 2: Per-time-step style - variable RU/UE config per time step
      // tx_indices: U32VecVec (2D), rx_indices: U32Vec3D (3D)
      .def(
          "allocate_device_mem_for_results",
          [](emsolver::AerialEMSolver &em,
             const std::vector<emsolver::TXInfo> &tx_info,
             const std::vector<emsolver::RXInfo> &rx_info,
             const Jagged2D<uint32_t> &tx_indices,
             const Jagged3D<uint32_t> &rx_indices,
             const emsolver::RTConfig &rt_cfg, const int symbols_per_slot,
             std::vector<intptr_t> &d_cfrs, std::vector<intptr_t> &d_tau_mins,
             emsolver::MultiTimeStepCIRResult &cir_result, int num_time_steps,
             bool use_async_alloc, bool allow_host_resident_results) {
            return allocate_device_mem_helper(
                em, tx_info, rx_info, tx_indices.data, rx_indices.data, rt_cfg,
                symbols_per_slot, d_cfrs, d_tau_mins, cir_result,
                num_time_steps, use_async_alloc, allow_host_resident_results);
          },
          py::arg("tx_info"), py::arg("rx_info"), py::arg("tx_indices"),
          py::arg("rx_indices"), py::arg("rt_cfg"), py::arg("symbols_per_slot"),
          py::arg("d_cfrs"), py::arg("d_tau_mins"), py::arg("cir_result"),
          py::arg("num_time_steps") = 1, py::arg("use_async_alloc") = true,
          py::arg("allow_host_resident_results") = false,
          R"pbdoc(
            Allocates device memory for storing results (per-time-step mode).

            Uses variable RU/UE configuration for each time step.

            Parameters:
                tx_info (TxInfoVec): List of RU information.
                rx_info (RXInfoVec): List of UE information.
                tx_indices (U32VecVec): RU indices per time step (2D).
                rx_indices (U32Vec3D): UE indices per RU per time step (3D).
                rt_cfg (RTConfig): The raytracing configuration.
                symbols_per_slot (int32): Number of symbols per slot (1 or 14).
                d_cfrs (IPtrVec): (Output) Device pointers for CFR results.
                d_tau_mins (IPtrVec): (Output) Device pointers for tau minimums.
                cir_result (MultiTimeStepCIRResult): (Output) CIR allocation.
                num_time_steps (int32): Number of time steps (default=1).
                use_async_alloc (bool): The allocator only: cudaMallocAsync
                    (default=True) or cudaMalloc, the memory CUDA IPC
                    handles export (False). It does not decide where the
                    buffers live.
                allow_host_resident_results (bool): A reservation the
                    device cannot hold is placed in host-resident memory
                    (True) or refused with a return code < 0 (default=False).
                    True needs use_async_alloc=True.

            Returns:
                int32: Return code (== 0 for success, < 0 for error).
        )pbdoc")

      // Legacy overload: single time step with CIRResultVec output
      .def(
          "allocate_device_mem_for_results",
          [](emsolver::AerialEMSolver &em,
             const std::vector<emsolver::TXInfo> &tx_info,
             const std::vector<emsolver::RXInfo> &rx_info,
             const std::vector<uint32_t> &tx_indices,
             const Jagged2D<uint32_t> &rx_indices,
             const emsolver::RTConfig &rt_cfg, const int symbols_per_slot,
             std::vector<intptr_t> &d_cfrs, std::vector<intptr_t> &d_tau_mins,
             std::vector<emsolver::CIRResult> &d_cir_results) {
            auto dacr = asim::iptr_to_vec<emsolver::d_complex *>(d_cfrs);
            auto datm = asim::iptr_to_vec<float *>(d_tau_mins);

#ifdef ASIM_EMSOLVER_DUMP_ENABLED
            // Dump allocate parameters for API replay
            dump(dump_counter, tx_info, rx_info, tx_indices, rx_indices.data,
                 rt_cfg, symbols_per_slot, dacr, datm);
            dump_counter++;
#endif
            int32_t ret = em.allocateDeviceMemForResults(
                tx_info, rx_info, tx_indices, rx_indices.data, rt_cfg,
                symbols_per_slot, dacr, datm, d_cir_results);

            asim::copy_back_iptrs(dacr, d_cfrs);
            asim::copy_back_iptrs(datm, d_tau_mins);

            return ret;
          },
          py::arg("tx_info"), py::arg("rx_info"), py::arg("tx_indices"),
          py::arg("rx_indices"), py::arg("rt_cfg"), py::arg("symbols_per_slot"),
          py::arg("d_cfrs"), py::arg("d_tau_mins"), py::arg("d_cir_results"),
          R"pbdoc(
            Allocates device memory for storing results (legacy single time step).

            Legacy API that returns CIRResultVec instead of MultiTimeStepCIRResult.
            Provided for backwards compatibility.

            Parameters:
                tx_info (TxInfoVec): List of RU information.
                rx_info (RXInfoVec): List of UE information.
                tx_indices (U32Vec): RU indices (1D).
                rx_indices (U32VecVec): UE indices per RU (2D).
                rt_cfg (RTConfig): The raytracing configuration.
                symbols_per_slot (int32): Number of symbols per slot (1 or 14).
                d_cfrs (IPtrVec): (Output) Device pointers for CFR results.
                d_tau_mins (IPtrVec): (Output) Device pointers for tau minimums.
                d_cir_results (CIRResultVec): (Output) CIR results per RU.

            Returns:
                int32: Return code (== 0 for success, < 0 for error).
        )pbdoc")
      .def(
          "deallocate_device_mem_for_results",
          [](emsolver::AerialEMSolver &em, const emsolver::RTConfig &rt_cfg,
             std::vector<intptr_t> &d_cfrs, std::vector<intptr_t> &d_tau_mins,
             emsolver::MultiTimeStepCIRResult &cir_result) {
            auto dacr = asim::iptr_to_vec<emsolver::d_complex *>(d_cfrs);
            auto datm = asim::iptr_to_vec<float *>(d_tau_mins);

            int32_t ret = em.deAllocateDeviceMemForResults(rt_cfg, dacr, datm,
                                                           cir_result);

            asim::copy_back_iptrs(dacr, d_cfrs);
            asim::copy_back_iptrs(datm, d_tau_mins);

            return ret;
          },
          py::arg("rt_cfg"), py::arg("d_cfrs"), py::arg("d_tau_mins"),
          py::arg("cir_result"),
          R"pbdoc(
            Deallocates device memory for results.

            This function releases device memory that was previously allocated for storing
            CFR results and tau minimums. Single-step allocations use num_time_steps=1.

            Parameters:
                rt_cfg (RTConfig): The raytracing configuration.
                d_cfrs (List(intptr_t)): List of device pointers for CFR results.
                d_tau_mins (List(intptr_t)): List of device pointers for tau minimums.
                cir_result (MultiTimeStepCIRResult): CIR allocation to deallocate.

            Returns:
                int32: Return code (== 0 for success, < 0 for error).
        )pbdoc")

      // Legacy deallocation: single time step with CIRResultVec
      .def(
          "deallocate_device_mem_for_results",
          [](emsolver::AerialEMSolver &em, const emsolver::RTConfig &rt_cfg,
             std::vector<intptr_t> &d_cfrs, std::vector<intptr_t> &d_tau_mins,
             std::vector<emsolver::CIRResult> &d_cir_results) {
            auto dacr = asim::iptr_to_vec<emsolver::d_complex *>(d_cfrs);
            auto datm = asim::iptr_to_vec<float *>(d_tau_mins);

            int32_t ret = em.deAllocateDeviceMemForResults(rt_cfg, dacr, datm,
                                                           d_cir_results);

            asim::copy_back_iptrs(dacr, d_cfrs);
            asim::copy_back_iptrs(datm, d_tau_mins);

            return ret;
          },
          py::arg("rt_cfg"), py::arg("d_cfrs"), py::arg("d_tau_mins"),
          py::arg("d_cir_results"),
          R"pbdoc(
            Deallocates device memory for results (legacy single time step).

            Legacy API that takes CIRResultVec instead of MultiTimeStepCIRResult.
            Provided for backwards compatibility.

            Parameters:
                rt_cfg (RTConfig): The raytracing configuration.
                d_cfrs (List(intptr_t)): List of device pointers for CFR results.
                d_tau_mins (List(intptr_t)): List of device pointers for tau minimums.
                d_cir_results (CIRResultVec): CIR results to deallocate.

            Returns:
                int32: Return code (== 0 for success, < 0 for error).
        )pbdoc")
      .def(
          "run_em_solver",
          [](emsolver::AerialEMSolver &em, const unsigned int time_idx,
             const std::vector<emsolver::TXInfo> &tx_info,
             const std::vector<emsolver::RXInfo> &rx_info,
             const emsolver::AntennaInfo &antenna_info,
             const emsolver::GeometryInfo &geometry_info,
             const std::vector<uint32_t> &tx_indices,
             std::vector<std::vector<uint32_t>> &rx_indices,
             const emsolver::RTConfig &rt_cfg, const int symbol_idx,
             const int symbols_per_slot,
             std::vector<emsolver::RayPath> &ray_paths,
             std::vector<intptr_t> &d_cfrs, std::vector<intptr_t> &d_tau_mins,
             std::vector<emsolver::CIRResult> &d_cir_results) {
            auto dacr = asim::iptr_to_vec<emsolver::d_complex *>(d_cfrs);
            auto datm = asim::iptr_to_vec<float *>(d_tau_mins);
            for (const auto &rx : rx_indices) {
              if (!std::is_sorted(rx.cbegin(), rx.cend())) {
                throw std::invalid_argument(
                    "rx_indices must be sorted by UE ID");
              }
            }

#ifdef ASIM_EMSOLVER_DUMP_ENABLED
            // Dump run parameters for API replay
            dump(dump_counter, time_idx, tx_info, rx_info, antenna_info,
                 geometry_info, tx_indices, rx_indices, rt_cfg, symbol_idx,
                 symbols_per_slot, ray_paths, dacr, datm);
            dump_counter++;
#endif

            return em.runEMSolver(time_idx, tx_info, rx_info, antenna_info,
                                  geometry_info, tx_indices, rx_indices, rt_cfg,
                                  symbol_idx, symbols_per_slot, ray_paths, dacr,
                                  datm, d_cir_results);
          },
          py::arg("time_idx"), py::arg("tx_info"), py::arg("rx_info"),
          py::arg("antenna_info"), py::arg("geometry_info"),
          py::arg("tx_indices"), py::arg("rx_indices"), py::arg("rt_cfg"),
          py::arg("symbol_idx"), py::arg("symbols_per_slot"),
          py::arg("ray_paths"), py::arg("d_cfrs"), py::arg("d_tau_mins"),
          py::arg("d_cir_results"),
          R"pbdoc(
                 Run the electromagnetic solver.

                 Parameters:
                     time_idx (int32): The time index in the simulation.
                     tx_info (TXInfoVec): List of RU information.
                     rx_info (RXInfoVec): List of UE information.
                     antenna_info (AntennaInfo): Antenna information.
                     geometry_info (GeometryInfo): Geometry information.
                     tx_indices (List(uint32)): List of RU indices.
                     rx_indices (List(List(uint32))): List of selected UE indices for each RU.
                     rt_cfg (RTConfig): Ray tracing configuration.
                     symbol_idx (int32): Symbol index in the slot.
                     symbols_per_slot (int32): Number of symbols per slot (either 1 or 14).
                     ray_paths (List(RayPath)): (Output parameter) List of raypath propagation results from all selected RUs to their associated UEs.
                     d_cfrs (List(complex64)): (Output parameter) List of device pointers for CFR results.  The order of the list follows the RU indices from tx_indices.
                     d_tau_mins (List(float32)): (Output parameter) List of device pointers holding the minimum propagation delay of the UEs associated to a given RU.  Listed in the same order as tx_indices.
                     d_cir_results (List(CIRResult)): (Output parameter) List of device pointers for CIR results.  The order of the list follows the RU indices from tx_indices.
                 Returns:
                     int32: Return code (== 0 for success, < 0 for error).
             )pbdoc");

  m.def(
      "apply_tx_power",
      [](const std::vector<emsolver::TXInfo> &tx_info,
         const std::vector<emsolver::RXInfo> &rx_info,
         const std::vector<uint32_t> &tx_indices,
         const std::vector<std::vector<uint32_t>> &rx_indices,
         const emsolver::RTConfig &rt_cfg, const int symbol_idx,
         const int symbols_per_slot,
         const std::vector<float> &amplitude_factors,
         std::vector<emsolver::RayPath> &ray_paths,
         const std::vector<intptr_t> &d_cfrs,
         const std::vector<emsolver::CIRResult> &d_cir_results,
         uintptr_t stream_handle) {
        const auto dacr = asim::iptr_to_vec<emsolver::d_complex *>(d_cfrs);
        return emsolver::applyTxPower(
            tx_info, rx_info, tx_indices, rx_indices, rt_cfg, symbol_idx,
            symbols_per_slot, amplitude_factors, ray_paths, dacr, d_cir_results,
            reinterpret_cast<cudaStream_t>(stream_handle));
      },
      py::arg("tx_info"), py::arg("rx_info"), py::arg("tx_indices"),
      py::arg("rx_indices"), py::arg("rt_cfg"), py::arg("symbol_idx"),
      py::arg("symbols_per_slot"), py::arg("amplitude_factors"),
      py::arg("ray_paths"), py::arg("d_cfrs"), py::arg("d_cir_results"),
      py::arg("cuda_stream"),
      R"pbdoc(
          Apply the transmit power to the outputs of one run_em_solver call.

          The solver returns a unit-power channel (1 W per element and
          polarization). This multiplies, in place, the CIR taps and CFR
          values of the call's symbol column and the ray-path amplitudes of
          the call by one real factor per RU, sqrt(radiated_power_w /
          elements / polarizations). Call it exactly once per solver call,
          right after it returns and before anything reads the outputs.

          Parameters:
              tx_info (TXInfoVec): The RU list the call received.
              rx_info (RXInfoVec): The UE list the call received.
              tx_indices (List(uint32)): The call's RU indices.
              rx_indices (List(List(uint32))): The call's UE indices per RU.
              rt_cfg (RTConfig): The call's ray tracing configuration.
              symbol_idx (int32): The call's symbol index in the slot.
              symbols_per_slot (int32): The call's symbols per slot.
              amplitude_factors (List(float32)): One factor per entry of tx_indices.
              ray_paths (RayPathVec): The call's ray paths (scaled in place).
              d_cfrs (List(intptr_t)): The call's CFR device pointers.
              d_cir_results (CIRResultVec): The call's CIR results.
              cuda_stream (uintptr): Handle to the solver's CUDA stream.

          Returns:
              int64: Number of complex values scaled, 0 when every factor is 1,
              -1 on inconsistent input (nothing is scaled then).
      )pbdoc");

  m.def("build_ue_info", &asim::build_ue_info, py::arg("user_id"),
        py::arg("point"), py::arg("orientation"), py::arg("user_height_m"),
        py::arg("user_mech_tilt_deg"), py::arg("radiated_power_w"),
        py::arg("rx_panel"), py::arg("rx_panel_id"), py::arg("meters_per_unit"),
        py::arg("velocity_3d"),
        R"pbdoc(
          Build User Equipment (UE) information object by combining user and panel configuration.

          Parameters:
              user_id (int32): Unique identifier for the user
              point (float3): Position of the UE in 3D space (x,y,z)
              orientation (float3): Normalized direction vector the UE is facing (x,y,z)
              user_height_m (float32): Height of the UE above ground in meters
              user_mech_tilt_deg (float32): Additional mechanical tilt angle in degrees
              radiated_power_w (float32): Transmission power in W
              rx_panel (AntennaPanel): Antenna panel configuration containing array geometry and properties
              rx_panel_id (int32): Unique identifier for the antenna panel
              meters_per_unit (float32): Conversion between stage units and meters
              velocity_3d (float3): Velocity of the UE in 3D space (x,y,z)
          Returns:
              tuple: (RXInfo, int32) where:
                  - RXInfo: Contains complete UE configuration including transformed antenna positions
                    and rotation angles. None if an error occurs.
                  - int: Error code (0 for success, < 0 if an error).
      )pbdoc");

  m.def("build_scatterer_info", &asim::build_scatterer_info,
        py::arg("scatterer_id"), py::arg("point"), py::arg("rotations"),
        py::arg("velocity_3d"),
        R"pbdoc(
          Build scatterer information object.

          Parameters:
              scatterer_id (int32): Unique identifier for the scatterer
              point (float3): Position of the scatterer in 3D space (x,y,z)
              rotations (float3): Euler rotation angles (in degrees) of the scatterer
              velocity_3d (float3): Velocity of the scatterer in 3D space (x,y,z)

          Returns:
              tuple: (ScattererInfo, int32) where:
                  - ScattererInfo: Contains complete scatterer information. None if an error occurs.
                  - int: Error code (0 for success, < 0 if an error).
      )pbdoc");

  // Binding for CIRResult
  py::class_<emsolver::CIRResult>(
      m, "CIRResult", py::module_local(false),
      "Channel Impulse Response (CIR) results structure")
      .def(py::init([](uintptr_t cir_values_ptr, uintptr_t cir_delays_ptr,
                       uintptr_t angles_of_departure_ptr,
                       uintptr_t angles_of_arrival_ptr, int num_rx,
                       int num_samples, int num_tx_horz, int num_tx_vert,
                       int num_tx_pol, int num_rx_horz, int num_rx_vert,
                       int num_rx_pol, int num_taps) {
             auto d_cir_value =
                 reinterpret_cast<emsolver::d_complex *>(cir_values_ptr);
             auto d_cir_delays = reinterpret_cast<float *>(cir_delays_ptr);
             auto d_angles_of_departure =
                 reinterpret_cast<float2 *>(angles_of_departure_ptr);
             auto d_angles_of_arrival =
                 reinterpret_cast<float2 *>(angles_of_arrival_ptr);

             return emsolver::CIRResult(
                 d_cir_value, d_cir_delays, d_angles_of_departure,
                 d_angles_of_arrival, num_rx, num_samples, num_tx_horz,
                 num_tx_vert, num_tx_pol, num_rx_horz, num_rx_vert, num_rx_pol,
                 num_taps);
           }),
           py::arg("cir_values_ptr"), py::arg("cir_delays_ptr"),
           py::arg("angles_of_departure_ptr"), py::arg("angles_of_arrival_ptr"),
           py::arg("num_rx"), py::arg("num_samples"), py::arg("num_tx_horz"),
           py::arg("num_tx_vert"), py::arg("num_tx_pol"),
           py::arg("num_rx_horz"), py::arg("num_rx_vert"),
           py::arg("num_rx_pol"), py::arg("num_taps"),
           "Initialize CIRResult with device memory pointers")
      .def_readonly("num_rx", &emsolver::CIRResult::num_rx,
                    "Number of receivers (int32)")
      .def_readonly("num_samples", &emsolver::CIRResult::num_samples,
                    "Number of time samples (1 or 14 per slot) (int32)")
      .def_readonly("num_tx_horz", &emsolver::CIRResult::num_tx_horz,
                    "Number of TX antenna elements (horizontal) (int32)")
      .def_readonly("num_tx_vert", &emsolver::CIRResult::num_tx_vert,
                    "Number of TX antenna elements (vertical) (int32)")
      .def_readonly("num_tx_pol", &emsolver::CIRResult::num_tx_pol,
                    "Number of TX polarizations (int32)")
      .def_readonly("num_rx_horz", &emsolver::CIRResult::num_rx_horz,
                    "Number of RX antenna elements (horizontal) (int32)")
      .def_readonly("num_rx_vert", &emsolver::CIRResult::num_rx_vert,
                    "Number of RX antenna elements (vertical) (int32)")
      .def_readonly("num_rx_pol", &emsolver::CIRResult::num_rx_pol,
                    "Number of RX polarizations (int32)")
      .def_readonly("num_taps", &emsolver::CIRResult::num_taps,
                    "Number of taps (paths) (int32)")
      .def("cir_value_size", &emsolver::CIRResult::cir_value_size,
           "Get total number of elements in the CIR value arrays")
      .def("cir_delay_size", &emsolver::CIRResult::cir_delay_size,
           "Get total number of elements in the CIR delay arrays")
      .def("angle_of_departure_size",
           &emsolver::CIRResult::angle_of_departure_size,
           "Get total number of float2 entries in the AOD array")
      .def("angle_of_arrival_size", &emsolver::CIRResult::angle_of_arrival_size,
           "Get total number of float2 entries in the AOA array")
      .def("has_angles", &emsolver::CIRResult::has_angles,
           "True when this result carries AOD/AOA arrays")
      .def(
          "get_cir_values_ptr",
          [](emsolver::CIRResult &cir) {
            return reinterpret_cast<uintptr_t>(cir.cir_values);
          },
          "Get device pointer to CIR values array")
      .def(
          "get_cir_delays_ptr",
          [](emsolver::CIRResult &cir) {
            return reinterpret_cast<uintptr_t>(cir.cir_delays);
          },
          "Get device pointer to CIR delays array")
      .def(
          "get_angles_of_departure_ptr",
          [](emsolver::CIRResult &cir) {
            return reinterpret_cast<uintptr_t>(cir.angles_of_departure);
          },
          "Get device pointer to AOD array")
      .def(
          "get_angles_of_arrival_ptr",
          [](emsolver::CIRResult &cir) {
            return reinterpret_cast<uintptr_t>(cir.angles_of_arrival);
          },
          "Get device pointer to AOA array")
      .def(
          "angles_to_numpy",
          [](emsolver::CIRResult &cir) {
            if (!cir.has_angles()) {
              throw py::value_error("CIR angles are unavailable: allocate with "
                                    "write_cir_angles=True");
            }
            const size_t aod_size = cir.angle_of_departure_size();
            const size_t aoa_size = cir.angle_of_arrival_size();
            std::vector<float2> h_aod(aod_size);
            std::vector<float2> h_aoa(aoa_size);

            cudaError_t err =
                cudaMemcpy(h_aod.data(), cir.angles_of_departure,
                           aod_size * sizeof(float2), cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
              throw std::runtime_error(
                  std::string("Failed to copy AODs from device to host: ") +
                  cudaGetErrorString(err));
            }
            err = cudaMemcpy(h_aoa.data(), cir.angles_of_arrival,
                             aoa_size * sizeof(float2), cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
              throw std::runtime_error(
                  std::string("Failed to copy AOAs from device to host: ") +
                  cudaGetErrorString(err));
            }

            std::vector<ssize_t> shape = {static_cast<ssize_t>(cir.num_rx),
                                          static_cast<ssize_t>(cir.num_samples),
                                          static_cast<ssize_t>(cir.num_rx_horz),
                                          static_cast<ssize_t>(cir.num_rx_vert),
                                          static_cast<ssize_t>(cir.num_tx_horz),
                                          static_cast<ssize_t>(cir.num_tx_vert),
                                          static_cast<ssize_t>(cir.num_taps),
                                          2};

            py::array_t<float> aod(static_cast<ssize_t>(aod_size * 2));
            py::array_t<float> aoa(static_cast<ssize_t>(aoa_size * 2));
            auto aod_ptr = aod.mutable_data();
            auto aoa_ptr = aoa.mutable_data();

            for (size_t i = 0; i < aod_size; i++) {
              aod_ptr[2 * i] = h_aod[i].x;
              aod_ptr[2 * i + 1] = h_aod[i].y;
            }
            for (size_t i = 0; i < aoa_size; i++) {
              aoa_ptr[2 * i] = h_aoa[i].x;
              aoa_ptr[2 * i + 1] = h_aoa[i].y;
            }

            return py::make_tuple(aod.reshape(shape), aoa.reshape(shape));
          },
          "Convert angle results to numpy arrays (aod, aoa) with shape "
          "(num_rx, num_samples, num_rx_horz, num_rx_vert, num_tx_horz, "
          "num_tx_vert, num_taps, 2)")
      .def(
          "to_numpy",
          [](emsolver::CIRResult &cir) {
            // The delay array carries no polarization axes, so it is shorter
            // than the value array by num_rx_pol * num_tx_pol; each copy uses
            // its own element count.
            const size_t value_size = cir.cir_value_size();
            const size_t delay_size = cir.cir_delay_size();

            // Allocate host memory
            std::vector<emsolver::d_complex> h_cir_value(value_size);
            std::vector<float> h_delays(delay_size);

            // Copy from device
            cudaError_t err =
                cudaMemcpy(h_cir_value.data(), cir.cir_values,
                           value_size * sizeof(emsolver::d_complex),
                           cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
              throw std::runtime_error(
                  std::string("Failed to copy CIR values from device ") +
                  std::string("to host in CIRResult.to_numpy: ") +
                  cudaGetErrorString(err));
            }
            err =
                cudaMemcpy(h_delays.data(), cir.cir_delays,
                           delay_size * sizeof(float), cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
              throw std::runtime_error(
                  std::string("Failed to copy CIR delays from device ") +
                  std::string("to host in CIRResult.to_numpy: ") +
                  cudaGetErrorString(err));
            }

            // Create numpy arrays with proper shape
            std::vector<ssize_t> value_shape = {
                static_cast<ssize_t>(cir.num_rx),
                static_cast<ssize_t>(cir.num_samples),
                static_cast<ssize_t>(cir.num_rx_horz),
                static_cast<ssize_t>(cir.num_rx_vert),
                static_cast<ssize_t>(cir.num_rx_pol),
                static_cast<ssize_t>(cir.num_tx_horz),
                static_cast<ssize_t>(cir.num_tx_vert),
                static_cast<ssize_t>(cir.num_tx_pol),
                static_cast<ssize_t>(cir.num_taps)};
            // cir_delay_index order: the value order minus the two
            // polarization extents.
            std::vector<ssize_t> delay_shape = {
                static_cast<ssize_t>(cir.num_rx),
                static_cast<ssize_t>(cir.num_samples),
                static_cast<ssize_t>(cir.num_rx_horz),
                static_cast<ssize_t>(cir.num_rx_vert),
                static_cast<ssize_t>(cir.num_tx_horz),
                static_cast<ssize_t>(cir.num_tx_vert),
                static_cast<ssize_t>(cir.num_taps)};

            py::array_t<std::complex<float>> cir_value(value_shape);
            py::array_t<float> cir_delays(delay_shape);

            auto cir_values_ptr = cir_value.mutable_data();
            auto cir_delays_ptr = cir_delays.mutable_data();

            for (size_t i = 0; i < value_size; i++) {
              cir_values_ptr[i] = std::complex<float>(h_cir_value[i].real(),
                                                      h_cir_value[i].imag());
            }
            for (size_t i = 0; i < delay_size; i++) {
              cir_delays_ptr[i] = h_delays[i];
            }

            return py::make_tuple(cir_value, cir_delays);
          },
          "Convert CIR results to numpy arrays (cir_value, cir_delays).\n"
          "cir_value has shape (num_rx, num_samples, num_rx_horz, num_rx_vert, "
          "num_rx_pol, num_tx_horz, num_tx_vert, num_tx_pol, num_taps).\n"
          "cir_delays has no polarization axes and has shape (num_rx, "
          "num_samples, num_rx_horz, num_rx_vert, num_tx_horz, num_tx_vert, "
          "num_taps), the cir_delay_index order of the solver header; its "
          "element count is cir_delay_size().")
      .def("__repr__",
           [](const emsolver::CIRResult &cir) {
             return fmt::format(
                 "<CIRResult(num_rx={}, num_samples={}, "
                 "tx_array={}x{} ({} pols), rx_array={}x{} ({} pols), "
                 "num_taps={}, total_size={})>",
                 cir.num_rx, cir.num_samples, cir.num_tx_horz, cir.num_tx_vert,
                 cir.num_tx_pol, cir.num_rx_horz, cir.num_rx_vert,
                 cir.num_rx_pol, cir.num_taps, cir.cir_value_size());
           })
      .def(py::pickle(
          [](const emsolver::CIRResult &cir) {
            return py::make_tuple(
                reinterpret_cast<uintptr_t>(cir.cir_values),
                reinterpret_cast<uintptr_t>(cir.cir_delays),
                reinterpret_cast<uintptr_t>(cir.angles_of_departure),
                reinterpret_cast<uintptr_t>(cir.angles_of_arrival), cir.num_rx,
                cir.num_samples, cir.num_tx_horz, cir.num_tx_vert,
                cir.num_tx_pol, cir.num_rx_horz, cir.num_rx_vert,
                cir.num_rx_pol, cir.num_taps);
          },
          [](py::tuple t) {
            auto d_cir_values =
                reinterpret_cast<emsolver::d_complex *>(t[0].cast<uintptr_t>());
            auto d_cir_delays =
                reinterpret_cast<float *>(t[1].cast<uintptr_t>());
            auto d_angles_of_departure =
                reinterpret_cast<float2 *>(t[2].cast<uintptr_t>());
            auto d_angles_of_arrival =
                reinterpret_cast<float2 *>(t[3].cast<uintptr_t>());

            return emsolver::CIRResult(
                d_cir_values, d_cir_delays, d_angles_of_departure,
                d_angles_of_arrival, t[4].cast<int>(), t[5].cast<int>(),
                t[6].cast<int>(), t[7].cast<int>(), t[8].cast<int>(),
                t[9].cast<int>(), t[10].cast<int>(), t[11].cast<int>(),
                t[12].cast<int>());
          }));

  // Binding for MultiTimeStepCIRResult
  py::class_<emsolver::MultiTimeStepCIRResult>(
      m, "MultiTimeStepCIRResult", py::module_local(false),
      "Multi-time-step CIR batch allocation with contiguous GPU memory")
      .def(py::init<>())
      .def_readonly("num_time_steps",
                    &emsolver::MultiTimeStepCIRResult::num_time_steps,
                    "Number of time steps allocated (int32)")
      .def_readonly("total_values_bytes",
                    &emsolver::MultiTimeStepCIRResult::total_values_bytes,
                    "Total size of values buffer in bytes (size_t)")
      .def_readonly("total_delays_bytes",
                    &emsolver::MultiTimeStepCIRResult::total_delays_bytes,
                    "Total size of delays buffer in bytes (size_t)")
      .def_readonly(
          "total_angles_of_departure_bytes",
          &emsolver::MultiTimeStepCIRResult::total_angles_of_departure_bytes,
          "Total size of AOD buffer in bytes (size_t)")
      .def_readonly(
          "total_angles_of_arrival_bytes",
          &emsolver::MultiTimeStepCIRResult::total_angles_of_arrival_bytes,
          "Total size of AOA buffer in bytes (size_t)")
      .def_property_readonly("has_angles",
                             &emsolver::MultiTimeStepCIRResult::has_angles,
                             "True when both CIR angle buffers were allocated")
      .def_readonly(
          "use_async_alloc", &emsolver::MultiTimeStepCIRResult::use_async_alloc,
          "True if allocated with cudaMallocAsync (better performance), "
          "False if cudaMalloc (IPC compatible)")
      .def(
          "get_values_buffer_ptr",
          [](emsolver::MultiTimeStepCIRResult &r) {
            return reinterpret_cast<uintptr_t>(r.d_cir_values_buffer);
          },
          "Get device pointer to contiguous CIR values buffer")
      .def(
          "get_delays_buffer_ptr",
          [](emsolver::MultiTimeStepCIRResult &r) {
            return reinterpret_cast<uintptr_t>(r.d_cir_delays_buffer);
          },
          "Get device pointer to contiguous CIR delays buffer")
      .def(
          "get_angles_of_departure_buffer_ptr",
          [](emsolver::MultiTimeStepCIRResult &r) {
            return reinterpret_cast<uintptr_t>(r.d_angles_of_departure_buffer);
          },
          "Get device pointer to contiguous AOD buffer")
      .def(
          "get_angles_of_arrival_buffer_ptr",
          [](emsolver::MultiTimeStepCIRResult &r) {
            return reinterpret_cast<uintptr_t>(r.d_angles_of_arrival_buffer);
          },
          "Get device pointer to contiguous AOA buffer")
      .def("__len__",
           [](const emsolver::MultiTimeStepCIRResult &r) {
             return r.num_time_steps;
           })
      .def(
          "__getitem__",
          [](emsolver::MultiTimeStepCIRResult &r, int ts_pos) {
            if (ts_pos < 0 || ts_pos >= r.num_time_steps) {
              throw py::index_error("ts_pos out of range");
            }
            return r.cir_results[ts_pos];
          },
          py::arg("ts_pos"),
          "Get CIRResultVec at ts_pos (enables result[0] syntax)")
      .def(
          "get_cir_result",
          [](emsolver::MultiTimeStepCIRResult &r, int ts_pos, int ru_pos) {
            return r.get(ts_pos, ru_pos);
          },
          py::arg("ts_pos"), py::arg("ru_pos"),
          "Get CIRResult for a specific (ts_pos, ru_pos)")
      .def("get_num_rus", &emsolver::MultiTimeStepCIRResult::get_num_rus,
           py::arg("ts_pos"),
           "Get number of RUs for a specific time step position")
      .def("get_values_offset",
           &emsolver::MultiTimeStepCIRResult::get_values_offset,
           py::arg("ts_pos"), py::arg("ru_pos"),
           "Get element offset for values buffer at (ts_pos, ru_pos)")
      .def("get_delays_offset",
           &emsolver::MultiTimeStepCIRResult::get_delays_offset,
           py::arg("ts_pos"), py::arg("ru_pos"),
           "Get element offset for delays buffer at (ts_pos, ru_pos)")
      .def_readonly("values_time_step_offsets",
                    &emsolver::MultiTimeStepCIRResult::values_time_step_offsets,
                    "Cumulative element offsets for each ts_pos (values)")
      .def_readonly("delays_time_step_offsets",
                    &emsolver::MultiTimeStepCIRResult::delays_time_step_offsets,
                    "Cumulative element offsets for each ts_pos (delays)")
      .def_readonly(
          "angles_of_departure_time_step_offsets",
          &emsolver::MultiTimeStepCIRResult::
              angles_of_departure_time_step_offsets,
          "Cumulative element offsets for each ts_pos (AOD, float2 units)")
      .def_readonly(
          "angles_of_arrival_time_step_offsets",
          &emsolver::MultiTimeStepCIRResult::
              angles_of_arrival_time_step_offsets,
          "Cumulative element offsets for each ts_pos (AOA, float2 units)")
      .def_readonly("values_ru_offsets",
                    &emsolver::MultiTimeStepCIRResult::values_ru_offsets,
                    "Per-RU element offsets within each ts_pos (values)")
      .def_readonly("delays_ru_offsets",
                    &emsolver::MultiTimeStepCIRResult::delays_ru_offsets,
                    "Per-RU element offsets within each ts_pos (delays)")
      .def_readonly(
          "angles_of_departure_ru_offsets",
          &emsolver::MultiTimeStepCIRResult::angles_of_departure_ru_offsets,
          "Per-RU element offsets within each ts_pos (AOD, float2 units)")
      .def_readonly(
          "angles_of_arrival_ru_offsets",
          &emsolver::MultiTimeStepCIRResult::angles_of_arrival_ru_offsets,
          "Per-RU element offsets within each ts_pos (AOA, float2 units)")
      .def_readonly("tx_indices_per_ts",
                    &emsolver::MultiTimeStepCIRResult::tx_indices_per_ts,
                    "TX (RU) indices per time step")
      .def_readonly("rx_indices_per_ts",
                    &emsolver::MultiTimeStepCIRResult::rx_indices_per_ts,
                    "RX (UE) indices per RU per time step")
      .def("__repr__", [](const emsolver::MultiTimeStepCIRResult &r) {
        return fmt::format(
            "<MultiTimeStepCIRResult(num_time_steps={}, "
            "total_values_bytes={}, total_delays_bytes={}, "
            "total_angles_of_departure_bytes={}, "
            "total_angles_of_arrival_bytes={})>",
            r.num_time_steps, r.total_values_bytes, r.total_delays_bytes,
            r.total_angles_of_departure_bytes, r.total_angles_of_arrival_bytes);
      });
  // Bind serialize_dict: serialize a Python dict to a pickle file
  m.def("serialize_dict", &serialize_dict, py::arg("filename"), py::arg("data"),
        R"pbdoc(
        Serialize a Python dictionary to a pickle file.

        Args:
            filename (str): Path to the output pickle file.
            data (dict): Dictionary containing emsolver objects to serialize.
                         Keys should be strings, values can be TXInfo, RXInfo,
                         AntennaInfo, GeometryInfo, RTConfig, or lists of these.

        Returns:
            bool: True if serialization succeeded, False otherwise.

        Example:
            >>> data = {
            ...     "tx_info": [TXInfo(), TXInfo()],
            ...     "rx_info": [RXInfo()],
            ...     "rt_cfg": RTConfig()
            ... }
            >>> serialize_dict("params.pkl", data)
      )pbdoc");

  // Bind deserialize_dict: deserialize a Python dict from a pickle file
  m.def("deserialize_dict", &deserialize_dict, py::arg("filename"),
        R"pbdoc(
        Deserialize a Python dictionary from a pickle file.

        Args:
            filename (str): Path to the input pickle file.

        Returns:
            dict: Dictionary containing the deserialized emsolver objects.
                  Returns empty dict on error.

        Example:
            >>> data = deserialize_dict("params.pkl")
            >>> tx_info = data["tx_info"]
      )pbdoc");

  // Bind dump for constructor using lambda wrapper
  m.def(
      "dump_constructor",
      [](int counter, const std::vector<emsolver::TXInfo> &tx_info,
         const std::vector<emsolver::RXInfo> &rx_info,
         const emsolver::AntennaInfo &antenna_info,
         const emsolver::GeometryInfo &geometry_info,
         const emsolver::RTConfig &rt_cfg) {
        dump(counter, tx_info, rx_info, antenna_info, geometry_info, rt_cfg);
      },
      py::arg("counter"), py::arg("tx_info"), py::arg("rx_info"),
      py::arg("antenna_info"), py::arg("geometry_info"), py::arg("rt_cfg"),
      R"pbdoc(
        Dump emsolver constructor parameters for API replay.

        Creates a directory named after the counter and serializes each
        parameter to a separate pickle file within that directory.

        Args:
            counter (int): Dump counter/identifier used as directory name.
            tx_info (TXInfoVec): List of transmitter information.
            rx_info (RXInfoVec): List of receiver information.
            antenna_info (AntennaInfo): Antenna configuration.
            geometry_info (GeometryInfo): Scene geometry and materials.
            rt_cfg (RTConfig): Ray tracing configuration.

        Example:
            >>> dump_constructor(0, tx_info, rx_info, antenna_info, geometry_info, rt_cfg)
            # Creates directory "0/" with files: tx_info, rx_info, antenna_info,
            # geometry_info, rt_cfg
      )pbdoc");
}

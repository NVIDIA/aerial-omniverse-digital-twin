/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/numpy.h>
#include <string>
#include <vector>
#include "fmt/format.h"
#include "pybind_utils.hpp"
#include "mobility_api.hpp"
#include "clickhouse.hpp"
#include "shared_types.hpp"
#include "aerial_emsolver_api.h"
#include "utils_bindings.hpp"

namespace py = pybind11;

// The following types are member variables of the db structs.
// PYBIND11_MAKE_OPAQUE allows for bindings to references of these types,
// rather than making a copy each time when converting from Python to C++.
PYBIND11_MAKE_OPAQUE(std::vector<db_info>);
PYBIND11_MAKE_OPAQUE(std::vector<time_info>);
PYBIND11_MAKE_OPAQUE(std::vector<scenario>);
PYBIND11_MAKE_OPAQUE(std::vector<world>);
PYBIND11_MAKE_OPAQUE(std::vector<material>);
PYBIND11_MAKE_OPAQUE(std::unordered_map<int, du_info>);
PYBIND11_MAKE_OPAQUE(std::vector<du_info>);
PYBIND11_MAKE_OPAQUE(std::unordered_map<int, ru_du_info>);

// The result-table inserts take the ray paths and the node lists the solver
// produced.  Without these three declarations pybind11 falls back to its stl
// list caster: it walks the vector through the Python sequence protocol and
// copies every element into a fresh std::vector before the call, and it does
// that with the GIL held, because argument conversion happens before the call
// guard releases it.  The three vectors are bound as RayPathVec / TXInfoVec /
// RXInfoVec in the emsolver module, so declaring them opaque here as well
// hands the same C++ objects to the insert, with no copy and no GIL.
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::RayPath>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::TXInfo>);
PYBIND11_MAKE_OPAQUE(std::vector<emsolver::RXInfo>);

namespace {
// The three vector types above are bound module-locally in the emsolver
// module (py::bind_vector makes the binding local when the element type is
// not registered yet, which is the order that module uses), so this module
// can take one as an argument but cannot build one to return.  The readers
// below therefore keep handing back a plain Python list of records, exactly
// what the list caster produced before the declarations above.
template <typename T>
[[nodiscard]] py::list to_record_list(const std::vector<T> &records) {
  py::list result;
  for (const auto &record : records) {
    result.append(py::cast(record, py::return_value_policy::copy));
  }
  return result;
}

// The mirror image, for the setup-table calls that are handed a plain Python
// list of records: they are called once per run with a handful of nodes, so
// they keep taking any sequence, as they did before the declarations above.
template <typename T>
[[nodiscard]] std::vector<T> to_record_vector(const py::sequence &records) {
  std::vector<T> result;
  result.reserve(py::len(records));
  for (const auto &record : records) {
    result.push_back(record.cast<T>());
  }
  return result;
}
} // namespace

PYBIND11_MODULE(_database, m) {

  m.import("aodt.utils");
  m.import("aodt.mobility");
  // Registers RayPathVec / TXInfoVec / RXInfoVec, the Python types the opaque
  // declarations above resolve to.
  m.import("aodt.emsolver");

  py::bind_vector<std::vector<db_info>>(m, "DBInfoVec",
                                        "Opaque type for List(DBInfo)");
  py::bind_vector<std::vector<time_info>>(m, "TimeInfoVec",
                                          "Opaque type for List(TimeInfo)");
  py::bind_vector<std::vector<scenario>>(m, "ScenarioVec",
                                         "Opaque type for List(Scenario)");
  py::bind_vector<std::vector<world>>(m, "WorldVec",
                                      "Opaque type for List(World)");
  py::bind_vector<std::vector<material>>(m, "MaterialVec",
                                         "Opaque type for List(Material)");

  py::bind_map<std::unordered_map<int, du_info>>(
      m, "DUInfoMap", "Opaque type for Map(int32, DUInfo)")
      .def(py::pickle(
          [](const std::unordered_map<int, du_info> &m) {
            py::dict result;
            for (const auto &[key, value] : m) {
              result[py::cast(key)] = py::cast(value);
            }
            return result;
          },
          [](py::dict d) {
            std::unordered_map<int, du_info> result;
            for (const auto &item : d) {
              int key = item.first.cast<int>();
              result[key] = item.second.cast<du_info>();
            }
            return result;
          }));

  py::bind_map<std::unordered_map<int, ru_du_info>>(
      m, "RUDUInfoMap", "Opaque type for Map(int32, RUDUInfo)")
      .def(py::pickle(
          [](const std::unordered_map<int, ru_du_info> &m) {
            py::dict result;
            for (const auto &[key, value] : m) {
              result[py::cast(key)] = py::cast(value);
            }
            return result;
          },
          [](py::dict d) {
            std::unordered_map<int, ru_du_info> result;
            for (const auto &item : d) {
              int key = item.first.cast<int>();
              result[key] = item.second.cast<ru_du_info>();
            }
            return result;
          }));

  py::bind_vector<std::vector<du_info>>(m, "DUInfoVec",
                                        "Opaque type for List(du_info)")
      .def(py::pickle(
          [](const std::vector<du_info> &v) {
            py::list result;
            for (const auto &du : v) {
              result.append(py::cast(du));
            }
            return result;
          },
          [](py::list l) {
            std::vector<du_info> result;
            result.reserve(py::len(l));
            for (const auto &item : l) {
              result.push_back(item.cast<du_info>());
            }
            return result;
          }));

  py::class_<aerial::sim::db_settings>(m, "DBSettings")
      .def(py::init<std::string, std::string, int32_t>(), py::arg("address"),
           py::arg("name"), py::arg("port"))
      .def_readwrite("address", &aerial::sim::db_settings::address)
      .def_readwrite("name", &aerial::sim::db_settings::name)
      .def_readwrite("port", &aerial::sim::db_settings::port)
      .def("__repr__",
           [](const aerial::sim::db_settings &s) {
             return fmt::format(
                 "<DBSettings(address='{}', name='{}', port={})>", s.address,
                 s.name, s.port);
           })
      .def("__eq__",
           [](const aerial::sim::db_settings &a,
              const aerial::sim::db_settings &b) {
             return a.address == b.address && a.name == b.name &&
                    a.port == b.port;
           })
      .def(py::pickle(
          [](const aerial::sim::db_settings &s) {
            return py::make_tuple(s.address, s.name, s.port);
          },
          [](py::tuple t) {
            aerial::sim::db_settings s;
            s.address = t[0].cast<std::string>();
            s.name = t[1].cast<std::string>();
            s.port = t[2].cast<int32_t>();
            return s;
          }));

  py::class_<db_info>(m, "DBInfo")
      .def(py::init<>())
      .def(py::init<
               const std::string &, const std::string &, const std::string &,
               const std::string &, const std::string &, const std::string &,
               const std::string &, const std::string &, const std::string &,
               const std::string &, const std::string &, const std::string &,
               const std::vector<std::string> &, const std::string &,
               const std::vector<std::string> &,
               const std::vector<std::pair<std::string, std::string>> &>(),
           py::arg("scene_url") = "", py::arg("scene_timestamp") = "",
           py::arg("db_author") = "", py::arg("db_notes") = "",
           py::arg("db_timestamp") = "", py::arg("db_schemas_version") = "",
           py::arg("db_content") = "", py::arg("du_asset_path") = "",
           py::arg("ru_asset_path") = "", py::arg("ue_asset_path") = "",
           py::arg("vehicle_asset_path") = "",
           py::arg("material_asset_path") = "",
           py::arg("vegetation_asset_path") = std::vector<std::string>(),
           py::arg("vegetation_material_asset_path") = "",
           py::arg("opt_in_tables") = std::vector<std::string>(),
           py::arg("opt_in_tables_options") =
               std::vector<std::pair<std::string, std::string>>())
      .def_readwrite(
          "scene_url", &db_info::scene_url,
          "URL of the scene associated with the database entry (str)")
      .def_readwrite("scene_timestamp", &db_info::scene_timestamp,
                     "Timestamp of the scene (str)")
      .def_readwrite("db_author", &db_info::db_author,
                     "Author of the database entry (str)")
      .def_readwrite("db_notes", &db_info::db_notes,
                     "Additional notes about the database entry (str)")
      .def_readwrite("db_timestamp", &db_info::db_timestamp,
                     "Timestamp when the database entry was made (str)")
      .def_readwrite("db_schemas_version", &db_info::db_schemas_version,
                     "Schema version of the database entry (str)")
      .def_readwrite("db_content", &db_info::db_content,
                     "Database serialized content (str)")
      .def_readwrite("du_asset_path", &db_info::du_asset_path,
                     "Path to DU assets (str)")
      .def_readwrite("ru_asset_path", &db_info::ru_asset_path,
                     "Path to RU assets (str)")
      .def_readwrite("ue_asset_path", &db_info::ue_asset_path,
                     "Path to UE assets (str)")
      .def_readwrite("vehicle_asset_path", &db_info::vehicle_asset_path,
                     "Path to vehicle assets (str)")
      .def_readwrite("material_asset_path", &db_info::material_asset_path,
                     "Path to material assets (str)")
      .def_readwrite("vegetation_asset_path", &db_info::vegetation_asset_path,
                     "Paths to vegetation assets (List[str])")
      .def_readwrite("vegetation_material_asset_path",
                     &db_info::vegetation_material_asset_path,
                     "Path to vegetation material assets (str)")
      .def_readwrite("opt_in_tables", &db_info::opt_in_tables,
                     "List of opt-in table names (List[str])")
      .def_readwrite("opt_in_tables_options", &db_info::opt_in_tables_options,
                     "List of opt-in table options (List[Tuple[str, str]])")
      .def("__eq__",
           [](const db_info &self, const db_info &other) {
             auto to_map = [](const auto &vec) {
               return std::unordered_map<std::string, std::string>(vec.begin(),
                                                                   vec.end());
             };

             return self.scene_url == other.scene_url &&
                    self.scene_timestamp == other.scene_timestamp &&
                    self.db_author == other.db_author &&
                    self.db_notes == other.db_notes &&
                    self.db_timestamp == other.db_timestamp &&
                    self.db_schemas_version == other.db_schemas_version &&
                    self.db_content == other.db_content &&
                    self.du_asset_path == other.du_asset_path &&
                    self.ru_asset_path == other.ru_asset_path &&
                    self.ue_asset_path == other.ue_asset_path &&
                    self.vehicle_asset_path == other.vehicle_asset_path &&
                    self.material_asset_path == other.material_asset_path &&
                    self.vegetation_asset_path == other.vegetation_asset_path &&
                    self.vegetation_material_asset_path ==
                        other.vegetation_material_asset_path &&
                    self.opt_in_tables == other.opt_in_tables &&
                    to_map(self.opt_in_tables_options) ==
                        to_map(other.opt_in_tables_options);
           })
      .def("__repr__", [](const db_info &di) {
        return "<DBInfo(scene_url='" + di.scene_url + "', scene_timestamp='" +
               di.scene_timestamp + "', db_author='" + di.db_author +
               "', db_notes='" + di.db_notes + "', db_timestamp='" +
               di.db_timestamp + "', db_schemas_version='" +
               di.db_schemas_version + "', du_asset_path='" + di.du_asset_path +
               "', ru_asset_path='" + di.ru_asset_path + "', ue_asset_path='" +
               di.ue_asset_path + "', vehicle_asset_path='" +
               di.vehicle_asset_path + "', material_asset_path='" +
               di.material_asset_path + "', vegetation_asset_path=" +
               std::to_string(di.vegetation_asset_path.size()) +
               " items, vegetation_material_asset_path='" +
               di.vegetation_material_asset_path +
               "', opt_in_tables=" + std::to_string(di.opt_in_tables.size()) +
               " items, opt_in_tables_options=" +
               std::to_string(di.opt_in_tables_options.size()) + " items)>";
      });

  py::class_<time_info>(m, "TimeInfo")
      .def(py::init<>())
      .def(py::init<uint32_t, uint32_t, uint32_t, uint32_t>(), py::arg("time"),
           py::arg("batch"), py::arg("slot"), py::arg("symbol"))
      .def_readwrite("time", &time_info::time, "Time index (uint32)")
      .def_readwrite("batch", &time_info::batch, "Batch index (uint32)")
      .def_readwrite("slot", &time_info::slot, "Slot index (uint32)")
      .def_readwrite("symbol", &time_info::symbol,
                     "Symbol index in the slot (uint32)")
      .def("__repr__", [](const time_info &ti) {
        return fmt::format("<TimeInfo(time={}, batch={}, slot={}, symbol={})>",
                           ti.time, ti.batch, ti.slot, ti.symbol);
      });

  py::class_<scenario>(m, "Scenario")
      .def(py::init<const std::string &, const std::string &, int32_t, int32_t,
                    float, int32_t, uint32_t, int32_t, int32_t, int32_t,
                    int32_t, float, float, bool, uint32_t, float, float, float,
                    float, bool, uint32_t>(),
           py::arg("default_ue_panel"), py::arg("default_ru_panel"),
           py::arg("num_emitted_rays_in_thousands"),
           py::arg("num_scene_interactions_per_ray"),
           py::arg("rx_sphere_radius_m"), py::arg("diffuse_type"),
           py::arg("max_paths_per_ru_ue_pair"), py::arg("ray_sparsity"),
           py::arg("num_batches"), py::arg("slots_per_batch"),
           py::arg("symbols_per_slot"), py::arg("duration"),
           py::arg("interval"), py::arg("enable_wideband_cfrs"),
           py::arg("num_ues"), py::arg("percentage_indoor_ues"),
           py::arg("ue_height"), py::arg("ue_min_speed"),
           py::arg("ue_max_speed"), py::arg("is_seeded"), py::arg("seed"))
      .def(py::init<>())
      .def_readwrite("default_ue_panel", &scenario::default_ue_panel,
                     "The default panel ID assigned to UEs (str)")
      .def_readwrite("default_ru_panel", &scenario::default_ru_panel,
                     "The default panel ID assigned to RUs (str)")
      .def_readwrite("num_emitted_rays_in_thousands",
                     &scenario::num_emitted_rays_in_thousands,
                     "Number of emitted rays (x1000) (int32)")
      .def_readwrite(
          "num_scene_interactions_per_ray",
          &scenario::num_scene_interactions_per_ray,
          "Number of interactions that a ray has with the "
          "environment.  0 = no interactions (line of sight) (int32).")
      .def_readwrite("rx_sphere_radius_m", &scenario::rx_sphere_radius_m,
                     "Reception sphere radius, in meters (float32)")
      .def_readwrite("diffuse_type", &scenario::diffuse_type,
                     "Diffuse type.  Lambertian = 0, Directional = 1. (int32)")
      .def_readwrite("max_paths_per_ru_ue_pair",
                     &scenario::max_paths_per_ru_ue_pair,
                     "Maximum number of raypaths per RU/UE pair (int32)")
      .def_readwrite("ray_sparsity", &scenario::ray_sparsity,
                     "Ratio of total computed rays to rays shown in the user "
                     "interface (int32)")
      .def_readwrite("num_batches", &scenario::num_batches,
                     "Nunmber of batches, where each batch represents a "
                     "re-drop of the UE in a different position (int32)")
      .def_readwrite("slots_per_batch", &scenario::slots_per_batch,
                     "Number of slots to simulate for each batch (int32)")
      .def_readwrite("symbols_per_slot", &scenario::symbols_per_slot,
                     "Number of symbols in a slot.  Either 1 or 14 (int32)")
      .def_readwrite("duration", &scenario::duration,
                     "The duraction (in seconds) of the simulation (float32)")
      .def_readwrite(
          "interval", &scenario::interval,
          "The sampling time (in seconds) of the simulation (float32)")
      .def_readwrite(
          "enable_wideband_cfrs", &scenario::enable_wideband_cfrs,
          "True => CFRs contain frequency points for the entire FFT size.  "
          "False => CFRs contain one frequency point at the center frequency. "
          "(bool)")
      .def_readwrite("num_ues", &scenario::num_ues,
                     "The total number of UEs in the simulation (uint32)")
      .def_readwrite(
          "percentage_indoor_ues", &scenario::percentage_indoor_ues,
          "The percentage of indoor UEs in the simulation.  Currently only "
          "indoor procedural UEs are supported. (float)")
      .def_readwrite("ue_height", &scenario::ue_height,
                     "The UE height, in meters (float32)")
      .def_readwrite("ue_min_speed", &scenario::ue_min_speed,
                     "The minimum UE speed in m/s (float32)")
      .def_readwrite("ue_max_speed", &scenario::ue_max_speed,
                     "The maximum UE speed in m/s (float32)")
      .def_readwrite("is_seeded", &scenario::is_seeded,
                     "Indicates if the mobility is seeded or not (bool)")
      .def_readwrite("seed", &scenario::seed,
                     "The seed used to define the randomness of the UE batch "
                     "drops and trajectories (uint64)")
      .def("__repr__", [](const scenario &si) {
        return fmt::format(
            "<Scenario(default_ue_panel='{}', default_ru_panel='{}', "
            "num_emitted_rays_in_thousands={}, "
            "num_scene_interactions_per_ray={}, rx_sphere_radius_m={}, "
            "diffuse_type={}, max_paths_per_ru_ue_pair={}, ray_sparsity={}, "
            "num_batches={}, slots_per_batch={}, symbols_per_slot={}, "
            "duration={}, interval={}, enable_wideband_cfrs={}, num_ues={}, "
            "ue_height={}, ue_min_speed={}, ue_max_speed={}, is_seeded={}, "
            "seed={})>",
            si.default_ue_panel, si.default_ru_panel,
            si.num_emitted_rays_in_thousands, si.num_scene_interactions_per_ray,
            si.rx_sphere_radius_m, si.diffuse_type, si.max_paths_per_ru_ue_pair,
            si.ray_sparsity, si.num_batches, si.slots_per_batch,
            si.symbols_per_slot, si.duration, si.interval,
            si.enable_wideband_cfrs, si.num_ues, si.ue_height, si.ue_min_speed,
            si.ue_max_speed, si.is_seeded, si.seed);
      });

  py::class_<world>(m, "World")
      .def(py::init<const std::string &, const std::string &, bool, bool, bool,
                    bool>(),
           py::arg("prim_path"), py::arg("material"), py::arg("is_rf_active"),
           py::arg("is_rf_diffuse"), py::arg("is_rf_diffraction"),
           py::arg("is_rf_transmission"))
      .def(py::init<>())
      .def_readwrite("prim_path", &world::prim_path,
                     "The path to the prim (str)")
      .def_readwrite("material", &world::material,
                     "The material of the prim (str)")
      .def_readwrite("is_rf_active", &world::is_rf_active,
                     "If this prim is to be considered by the EM solver (bool)")
      .def_readwrite("is_rf_diffuse", &world::is_rf_diffuse,
                     "If this prim is to be considered by the EM solver for "
                     "diffusion (bool)")
      .def_readwrite("is_rf_diffraction", &world::is_rf_diffraction,
                     "If this prim is to be considered by the EM solver for "
                     "diffraction (bool)")
      .def_readwrite("is_rf_transmission", &world::is_rf_transmission,
                     "If this prim is to be considered by the EM solver for "
                     "transmission (bool)")
      .def("__repr__", [](const world &w) {
        return fmt::format("<World(prim_path='{}', material='{}', "
                           "is_rf_active={}, is_rf_diffuse={}, "
                           "is_rf_diffraction={}, is_rf_transmission={})>",
                           w.prim_path, w.material, w.is_rf_active,
                           w.is_rf_diffuse, w.is_rf_diffraction,
                           w.is_rf_transmission);
      });

  py::class_<material>(m, "Material")
      .def(py::init<const std::string &, double, double, double, double, double,
                    double, double, int32_t, int32_t, double, double>(),
           py::arg("label"), py::arg("itu_r_p2040_a"), py::arg("itu_r_p2040_b"),
           py::arg("itu_r_p2040_c"), py::arg("itu_r_p2040_d"),
           py::arg("scattering_xpd"), py::arg("rms_roughness"),
           py::arg("scattering_coeff"), py::arg("exponent_alpha_r"),
           py::arg("exponent_alpha_i"), py::arg("lambda_r"),
           py::arg("thickness_m"))
      .def(py::init<>())
      .def_readwrite("label", &material::label,
                     "Captures the material set in the UI stage (str)")
      .def_readwrite("itu_r_p2040_a", &material::itu_r_p2040_a,
                     "ITU-R P2040 a parameter (float64)")
      .def_readwrite("itu_r_p2040_b", &material::itu_r_p2040_b,
                     "ITU-R P2040 b parameter (float64)")
      .def_readwrite("itu_r_p2040_c", &material::itu_r_p2040_c,
                     "ITU-R P2040 c parameter (float64)")
      .def_readwrite("itu_r_p2040_d", &material::itu_r_p2040_d,
                     "ITU-R P2040 d parameter (float64)")
      .def_readwrite(
          "scattering_xpd", &material::scattering_xpd,
          "Scattering cross-polarization/co-polarization power ratio (float64)")
      .def_readwrite(
          "rms_roughness", &material::rms_roughness,
          "Root mean squared of the surface roughness in meters (float64)")
      .def_readwrite("scattering_coeff", &material::scattering_coeff,
                     "Scattering coefficient (float64)")
      .def_readwrite("exponent_alpha_r", &material::exponent_alpha_r,
                     "Integer exponent parameter for the forward scattering "
                     "lobe in the Directional diffuse model (int32)")
      .def_readwrite("exponent_alpha_i", &material::exponent_alpha_i,
                     "Integer exponent parameter for the barward scattering "
                     "lobe in the Directional diffuse model (int32)")
      .def_readwrite(
          "lambda_r", &material::lambda_r,
          "Ratio between the forward scattering power and the total scattering "
          "power in the Directional diffuse model (float64)")
      .def_readwrite("thickness_m", &material::thickness_m,
                     "Thickness of the material in meters (float64)")
      .def("__repr__", [](const material &m) {
        return fmt::format(
            "<Material(label='{}', itu_r_p2040_a={}, itu_r_p2040_b={}, "
            "itu_r_p2040_c={}, itu_r_p2040_d={}, scattering_xpd={}, "
            "rms_roughness={}, scattering_coeff={}, exponent_alpha_r={}, "
            "exponent_alpha_i={}, lambda_r={}, thickness_m={})>",
            m.label, m.itu_r_p2040_a, m.itu_r_p2040_b, m.itu_r_p2040_c,
            m.itu_r_p2040_d, m.scattering_xpd, m.rms_roughness,
            m.scattering_coeff, m.exponent_alpha_r, m.exponent_alpha_i,
            m.lambda_r, m.thickness_m);
      });

  py::class_<ru_du_info>(m, "RUDUInfo")
      .def(py::init<int, bool>(), py::arg("du_id"), py::arg("du_manual_assign"))
      .def(py::init<>())
      .def_readwrite("du_id", &ru_du_info::du_id,
                     "DU ID associated with this RU (int32)")
      .def_readwrite("du_manual_assign", &ru_du_info::du_manual_assign,
                     "If this RU was manually assigned a DU (bool)")
      .def("__repr__",
           [](const ru_du_info &rdi) {
             return fmt::format("<RUDUInfo(du_id={}, du_manual_assign={})>",
                                rdi.du_id, rdi.du_manual_assign);
           })
      .def("__eq__",
           [](const ru_du_info &a, const ru_du_info &b) {
             return a.du_id == b.du_id &&
                    a.du_manual_assign == b.du_manual_assign;
           })
      .def(py::pickle(
          [](const ru_du_info &c) {
            return py::make_tuple(c.du_id, c.du_manual_assign);
          },
          [](py::tuple t) {
            ru_du_info c{};
            c.du_id = t[0].cast<int>();
            c.du_manual_assign = t[1].cast<bool>();
            return c;
          }));

  py::class_<du_info>(m, "DUInfo")
      .def(py::init<int, float, int, int, float, float, const float3 &,
                    const std::vector<uint16_t> &>(),
           py::arg("id"), py::arg("subcarrier_spacing_hz"), py::arg("fft_size"),
           py::arg("num_antennas"), py::arg("reference_freq"),
           py::arg("max_channel_bandwidth"), py::arg("center"),
           py::arg("ru_info_indices"))
      .def(py::init<>())
      .def_readwrite("id", &du_info::id,
                     "DU ID as specified in the stage widget (int32)")
      .def_readwrite("subcarrier_spacing_hz", &du_info::subcarrier_spacing,
                     "DU subcarrier spacing, in Hz (float32)")
      .def_readwrite("fft_size", &du_info::fft_size,
                     "Number of frequency samples used in the wideband CFR "
                     "calculation (int32)")
      .def_readwrite("num_antennas", &du_info::num_antennas,
                     "Number of antennas associated with this DU (int32)")
      .def_readwrite("reference_freq", &du_info::reference_freq,
                     "Center/reference frequency, in MHz (float32)")
      .def_readwrite("max_channel_bandwidth", &du_info::max_channel_bandwidth,
                     "Maximum channel bandwidth, in MHz (float32)")
      .def_readwrite(
          "center", &du_info::center,
          "The (x, y, z) coordinates of the DU in centimers (Float3)")
      .def_readwrite("ru_info_indices", &du_info::tx_info_idx,
                     "The vector of indices of tx_info which are assigned to "
                     "this DU (U16Vec)")
      .def("__repr__",
           [](const du_info &du) {
             return fmt::format(
                 "<DUInfo(id={}, subcarrier_spacing_hz={}, fft_size={}, "
                 "num_antennas={}, "
                 "reference_freq={}, max_channel_bandwidth={}, "
                 "center=<float3(x={}, y={}, z={})>, ru_info_indices_size={})>",
                 du.id, du.subcarrier_spacing, du.fft_size, du.num_antennas,
                 du.reference_freq, du.max_channel_bandwidth, du.center.x,
                 du.center.y, du.center.z, du.tx_info_idx.size());
           })
      .def("__eq__",
           [](const du_info &a, const du_info &b) {
             return a.id == b.id &&
                    a.subcarrier_spacing == b.subcarrier_spacing &&
                    a.fft_size == b.fft_size &&
                    a.num_antennas == b.num_antennas &&
                    a.reference_freq == b.reference_freq &&
                    a.max_channel_bandwidth == b.max_channel_bandwidth &&
                    a.center.x == b.center.x && a.center.y == b.center.y &&
                    a.center.z == b.center.z && a.tx_info_idx == b.tx_info_idx;
           })
      .def(py::pickle(
          [](const du_info &c) {
            return py::make_tuple(c.id, c.subcarrier_spacing, c.fft_size,
                                  c.num_antennas, c.reference_freq,
                                  c.max_channel_bandwidth, c.center,
                                  c.tx_info_idx);
          },
          [](py::tuple t) {
            du_info c{};
            c.id = t[0].cast<int>();
            c.subcarrier_spacing = t[1].cast<float>();
            c.fft_size = t[2].cast<int>();
            c.num_antennas = t[3].cast<int>();
            c.reference_freq = t[4].cast<float>();
            c.max_channel_bandwidth = t[5].cast<float>();
            c.center = t[6].cast<float3>();
            c.tx_info_idx = t[7].cast<std::vector<uint16_t>>();
            return c;
          }));

  m.def("create_database_and_tables", &createDatabaseAndTables,
        py::arg("settings"),
        R"pbdoc(
        create_database_and_tables(settings: DBSettings) -> int32

        Creates a new database and the necessary tables using the specified settings.

        Parameters:
            settings (DBSettings): The database connection settings.

        Returns:
            int32: A status code indicating the success or failure of the operation.
                   0 indicates success, and non-zero values indicate failure.
    )pbdoc");

  m.def("clear_table", &clearTable, py::arg("settings"), py::arg("suffix"),
        R"pbdoc(
        clear_table(settings: DBSettings, suffix: str) -> int32

        Clears the specified table from the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            suffix (str): The suffix or identifier of the table to be cleared.

        Returns:
            int32: A status code indicating the success or failure of the operation.
                   0 indicates success, and non-zero values indicate failure.
    )pbdoc");

  m.def("clear_raytracing_results", &clear_raytracing_results,
        py::arg("settings"),
        R"pbdoc(
        clear_raytracing_results(settings: DBSettings) -> int32

        Clear raytracing results tables, namely raypaths, cfrs, and cirs 

        Parameters:
            settings (DBSettings): The database connection settings.

        Returns:
            int32: A status code indicating the success or failure of the operation.
                   0 indicates success, and non-zero values indicate failure.
    )pbdoc");

  m.def("clear_sim_results_from_db", &clear_sim_results_from_db,
        py::arg("settings"),
        py::arg("tables_to_exclude") = std::vector<std::string>{},
        R"pbdoc(
    clear_sim_results_from_db(settings: DBSettings, tables_to_exclude: StringVec = []) -> int32
    Clear all tables except for ues and any tables specified in tables_to_exclude

    Parameters:
        settings (DBSettings): The database connection settings.
        tables_to_exclude (StringVec, optional): List of table names to exclude from clearing. Defaults to empty list.

    Returns:
        int32: A status code indicating the success or failure of the operation.
               0 indicates success, and non-zero values indicate failure.
    )pbdoc");

  m.def("insert_db_info", &insert_db_info, py::arg("settings"),
        py::arg("db_info_list"),
        R"pbdoc(
        insert_db_info(settings: DBSettings, db_info_list: DBInfoVec) -> int32

        Inserts a list of `DBInfo` entries into the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            db_info_list (DBInfoVec): A list of `DBInfo` entries to be inserted.

        Returns:
            int32: A status code indicating the success or failure of the operation.
                   0 indicates success, and non-zero values indicate failure.
    )pbdoc");

  m.def("read_db_info", &read_db_info, py::arg("settings"),
        R"pbdoc(
        read_db_info(settings: DBSettings) -> DBInfoVec

        Reads a list of `DBInfo` entries from the database.

        Parameters:
            settings (DBSettings): The database connection settings.

        Returns:
            DBInfoVec: A list of `DBInfo` entries read from the database.
    )pbdoc");

  m.def("insert_time_info", &insert_time_info, py::arg("settings"),
        py::arg("time_info_list"),
        R"pbdoc(
        insert_time_info(settings: DBSettings, time_info_list: TimeInfoVec) -> int32

        Inserts a list of `TimeInfo` entries into the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            time_info_list (TimeInfoVec): A list of `TimeInfo` objects to be inserted.

        Returns:
            int32: A status code indicating the success or failure of the operation.
                   0 indicates success, and non-zero values indicate failure.
    )pbdoc");

  m.def("read_time_info", &read_time_info, py::arg("settings"),
        R"pbdoc(
        read_time_info(settings: DBSettings) -> TimeInfoVec

        Reads a list of `TimeInfo` entries from the database.

        Parameters:
            settings (DBSettings): The database connection settings.

        Returns:
            TimeInfoVec: A list of `TimeInfo` objects read from the database.
    )pbdoc");

  m.def("insert_scenario", &insert_scenario, py::arg("settings"),
        py::arg("scenario_list"),
        R"pbdoc(
        insert_scenario(settings: DBSettings, scenario_list: ScenarioVec) -> int32

        Inserts a list of scenarios into the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            scenario_list (ScenarioVec): A list of `Scenario` objects to be inserted.

        Returns:
            int32: A status code indicating the success or failure of the operation.
                   0 indicates success, and non-zero values indicate failure.
    )pbdoc");

  m.def("read_scenario", &read_scenario, py::arg("settings"),
        R"pbdoc(
        read_scenario(settings: DBSettings) -> ScenarioVec

        Reads a list of scenarios from the database.

        Parameters:
            settings (DBSettings): The database connection settings.

        Returns:
            ScenarioVec: A list of `Scenario` objects read from the database.
    )pbdoc");

  m.def("insert_materials", &insert_materials, py::arg("settings"),
        py::arg("material_list"),
        R"pbdoc(
        insert_materials(settings: DBSettings, material_list: MaterialVec) -> int32

        Inserts a list of materials into the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            material_list (MaterialVec): A list of `Material` objects to be inserted.

        Returns:
            int32: A status code indicating the success or failure of the operation.
                   0 indicates success, and non-zero values indicate failure.
    )pbdoc");

  m.def("read_materials", &read_materials, py::arg("settings"),
        R"pbdoc(
        read_materials(settings: DBSettings) -> MaterialVec

        Reads a list of materials from the database.

        Parameters:
            settings (DBSettings): The database connection settings.

        Returns:
            MaterialVec: A list of `Material` objects read from the database.
    )pbdoc");

  m.def("insert_world", &insert_world, py::arg("settings"),
        py::arg("world_list"),
        R"pbdoc(
        insert_world(settings: DBSettings, world_list: WorldVec) -> int32

        Inserts a list of worlds into the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            world_list (WorldVec): A list of `World` objects to be inserted.

        Returns:
            int32: A status code indicating the success or failure of the operation.
                   0 indicates success, and non-zero values indicate failure.
    )pbdoc");

  m.def("read_world", &read_world, py::arg("settings"),
        R"pbdoc(
        read_world(settings: DBSettings) -> WorldVec

        Reads a list of worlds from the database.

        Parameters:
            settings (DBSettings): The database connection settings.

        Returns:
            WorldVec: A list of `World` objects read from the database.
    )pbdoc");

  m.def("insert_scatterers", &insertScatterers, py::arg("settings"),
        py::arg("scatterers"), py::arg("scale"),
        R"pbdoc(
        Insert scatterer data into the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            scatterers (ReadOnlyScattererVec): The list of scatterers to be inserted.
            scale (double): The scaling factor to apply during insertion.

        Returns:
            int32: Status code indicating success (0) or failure.
    )pbdoc");

  m.def("read_scatterers", &readScatterers, py::arg("settings"),
        py::arg("scale"),
        R"pbdoc(
        Read scatterer data from the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            scale (double): The scaling factor to apply when reading data.

        Returns:
            ScattererVec: A list of scatterer objects read from the database.
    )pbdoc");

  m.def("insert_ues", &insertUEs, py::arg("settings"), py::arg("users"),
        py::arg("scale"),
        R"pbdoc(
        Insert user equipment data into the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            users (ReadOnlyUserVec): The list of user equipment to be inserted.
            scale (double): The scaling factor to apply during insertion.

        Returns:
            int32: Status code indicating success (0) or failure.
    )pbdoc");

  m.def("read_ues", &readUEs, py::arg("settings"), py::arg("scale"),
        R"pbdoc(
        Read user equipment data from the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            scale (double): The scaling factor to apply when reading data.

        Returns:
            UserVec: A list of user equipment objects read from the database.
    )pbdoc");

  // The three result-table inserts below take opaque C++ vectors and touch no
  // Python object, so they run with the GIL released: the caller can hand the
  // rows to a worker thread inside this process instead of pickling them into
  // a worker process.  Their log lines go through the Python logger callback,
  // which takes the GIL back itself.
  m.def("insert_raypaths", &insertRaypaths, py::arg("settings"),
        py::arg("rays"), py::arg("time_idx"),
        py::arg("insert_only_first_antenna_pair"),
        py::arg("insert_only_centre_records") = false,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
        Inserts ray paths into the database.
        
        Parameters:
            settings (DBSettings): The database connection settings.
            rays (RayPathVec): The ray paths to be inserted.
            time_idx (int32): The time index at which the ray paths are inserted.
            insert_only_first_antenna_pair (bool): Whether to insert only the first antenna pair.
            insert_only_centre_records (bool): Whether to insert only the fast-mode centre records
                (element ids all -1), one row per path per RU-UE pair with the centre path's own
                amplitude, written as element pair (0, 0); the pair option is then not consulted.
                An export without any centre record (a solver without the centre export) falls
                back to element pair (0, 0) of every path and logs a warning.
                Otherwise centre records are never inserted. Default is False.
        
        Returns:
            int32: Status code indicating success or failure.
    )pbdoc");

  m.def(
      "insert_cirs",
      [](const aerial::sim::db_settings &settings,
         const std::vector<emsolver::RayPath> &rays,
         const std::vector<emsolver::TXInfo> &tx_info,
         const std::vector<emsolver::RXInfo> &rx_info,
         const std::vector<uint32_t> &tx_indices,
         const std::vector<std::vector<uint32_t>> &rx_indices,
         bool use_only_first_antenna_pair, int32_t time_idx) {
        return insertCIRs(settings, rays, tx_info, rx_info, tx_indices,
                          rx_indices, use_only_first_antenna_pair, time_idx);
      },
      py::arg("settings"), py::arg("rays"), py::arg("tx_info"),
      py::arg("rx_info"), py::arg("tx_indices"), py::arg("rx_indices"),
      py::arg("use_only_first_antenna_pair"), py::arg("time_idx"),
      py::call_guard<py::gil_scoped_release>(),
      R"pbdoc(
        Inserts Channel Impulse Responses (CIRs) into the database.
        
        Parameters:
            settings (DBSettings): The database connection settings.
            rays (RayPathVec): The ray paths related to the CIRs.
            tx_info (TXInfoVec): List of TXInfo objects describing the RUs.
            rx_info (RXInfoVec): List of RXInfo objects describing the UEs.
            tx_indices (List(uint32)): List of RU indices.
            rx_indices (List(List(uint32))): List of selected UE indices for each RU.
            use_only_first_antenna_pair (bool): Whether to use only the first antenna pair.
            time_idx (int32): The time index at which the CIRs are inserted.
        
        Returns:
            int32: Status code indicating success or failure.
    )pbdoc");

  m.def(
      "read_raypaths",
      [](const aerial::sim::db_settings &settings, const int time_idx) {
        return to_record_list(readRayPaths(settings, time_idx));
      },
      py::arg("settings"), py::arg("time_idx"),
      R"pbdoc(
        Reads ray paths from the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            time_idx (int32): The time index for reading the ray paths.

        Returns:
            List[RayPath]: The list of ray paths read from the database.
    )pbdoc");

  m.def(
      "read_cirs",
      [](const aerial::sim::db_settings &settings, const int time_idx) {
        return to_record_list(readCIRs(settings, time_idx));
      },
      py::arg("settings"), py::arg("time_idx"),
      R"pbdoc(
        Reads Channel Impulse Responses (CIRs) from the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            time_idx (int32): The time index for reading the CIRs.

        Returns:
            List[RayPath]: The list of ray paths related to the CIRs read from the database.
    )pbdoc");

  m.def(
      "insert_cfrs",
      [](const aerial::sim::db_settings &settings,
         const std::vector<std::vector<emsolver::d_complex>> &cfrs,
         const std::vector<emsolver::TXInfo> &tx_info,
         const std::vector<emsolver::RXInfo> &rx_info,
         const std::vector<uint32_t> &tx_indices,
         const std::vector<std::vector<uint32_t>> &rx_indices,
         bool use_only_first_antenna_pair, int32_t samples_per_slot,
         int32_t time_idx_at_end_of_slot) {
        return insertCFRs(settings, cfrs, tx_info, rx_info, tx_indices,
                          rx_indices, use_only_first_antenna_pair,
                          samples_per_slot, time_idx_at_end_of_slot);
      },
      py::arg("settings"), py::arg("cfrs"), py::arg("tx_info"),
      py::arg("rx_info"), py::arg("tx_indices"), py::arg("rx_indices"),
      py::arg("use_only_first_antenna_pair"), py::arg("samples_per_slot"),
      py::arg("time_idx_at_end_of_slot"),
      py::call_guard<py::gil_scoped_release>(),
      R"pbdoc(
        Inserts Channel Frequency Response (CFR) data into the database.
        
        Args:
            settings (DBSettings): The database connection settings.
            cfrs (DeviceComplex2DVec): 2D list of complex numbers representing the CFR data.
            tx_info (TXInfoVec): List of TXInfo objects describing the RUs.
            rx_info (RXInfoVec): List of RXInfo objects describing the UEs.
            tx_indices (List(uint32)): List of RU indices.
            rx_indices (List(List(uint32))): List of selected UE indices for each RU.
            use_only_first_antenna_pair (bool): Whether to use only the first antenna pair.
            samples_per_slot (int32): Number of samples per slot.
            time_idx_at_end_of_slot (int32): Time index (at the end of slot when slot mode) associated with the CFR data.
        
        Returns:
            int32: 0 on success, otherwise an error code.
        )pbdoc");

  m.def(
      "read_cfrs",
      [](const aerial::sim::db_settings &settings, const uint32_t time_idx,
         const py::sequence &tx_info, const py::sequence &rx_info,
         const std::vector<uint32_t> &tx_indices,
         const std::vector<std::vector<uint32_t>> &rx_indices,
         bool use_only_first_antenna_pair, int32_t samples_per_slot) {
        return readCFRs(
            settings, time_idx, to_record_vector<emsolver::TXInfo>(tx_info),
            to_record_vector<emsolver::RXInfo>(rx_info), tx_indices, rx_indices,
            use_only_first_antenna_pair, samples_per_slot);
      },
      py::arg("settings"), py::arg("time_idx"), py::arg("tx_info"),
      py::arg("rx_info"), py::arg("tx_indices"), py::arg("rx_indices"),
      py::arg("use_only_first_antenna_pair"), py::arg("samples_per_slot"),
      R"pbdoc(
        Reads Channel Frequency Response (CFR) data from the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            time_idx (int32): Time index associated with the CFR data.
            tx_info (List[TXInfo]): List of TXInfo objects describing the transmitters.
            rx_info (List[RXInfo]): List of RXInfo objects describing the receivers.
            tx_indices (List(uint32)): List of RU indices.
            rx_indices (List(List(uint32))): List of selected UE indices for each RU.
            use_only_first_antenna_pair (bool): Whether to use only the first antenna pair.
            samples_per_slot (int32): Number of samples per slot.

        Returns:
            DeviceComplex2DVec: 2D list of complex numbers representing the retrieved CFR data.
    )pbdoc");

  m.def("insert_patterns", &insertPatterns, py::arg("settings"),
        py::arg("pattern_list"),
        R"pbdoc(
        Insert patterns into the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            pattern_list (PatternVec): List of AntennaPattern objects.

        Returns:
            int32: Status code indicating success or failure.
    )pbdoc");

  m.def("read_patterns", &readPatterns, py::arg("settings"),
        R"pbdoc(
        Read patterns from the database.

        Parameters:
            settings (DBSettings): The database connection settings.

        Returns:
            PatternVec: A list of AntennaPattern objects read from the database.
    )pbdoc");

  m.def("insert_panels", &insertPanels, py::arg("settings"),
        py::arg("panel_list"),
        R"pbdoc(
        Insert panels into the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            panel_list (PanelVec): List of AntennaPanel objects.

        Returns:
            int32: Status code indicating success or failure.
    )pbdoc");

  m.def("read_panels", &readPanels, py::arg("settings"),
        R"pbdoc(
        Read panels from the database.

        Parameters:
            settings (DBSettings): The database connection settings.

        Returns:
            PanelVec: A list of AntennaPanel objects read from the database.
    )pbdoc");

  m.def(
      "insert_rus",
      [](const aerial::sim::db_settings &settings,
         const py::sequence &tx_info) {
        return insertRUs(settings, to_record_vector<emsolver::TXInfo>(tx_info));
      },
      py::arg("settings"), py::arg("tx_info"),
      R"pbdoc(
        Insert RUs into the database.

        Parameters:
            settings (DBSettings): The database connection settings.
            tx_info (List[TXInfo]): List of TXInfo objects.

        Returns:
            int32: Status code indicating success or failure.
    )pbdoc");

  m.def(
      "read_rus",
      [](const aerial::sim::db_settings &settings) {
        return to_record_list(readRUs(settings));
      },
      py::arg("settings"),
      R"pbdoc(
        Read RUs from the database.

        Parameters:
            settings (DBSettings): The database connection settings.

        Returns:
            List[TXInfo]: A list of TXInfo objects read from the database.
    )pbdoc");
}

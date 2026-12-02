/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/numpy.h>
#include "fmt/format.h"
#include "utils_bindings.hpp"
#include "pybind_utils.hpp"
#include "mobility_api.hpp"

namespace py = pybind11;
namespace mob = aerial::sim::mm;

// The following types are member variables of the mobility structs.
// PYBIND11_MAKE_OPAQUE allows for bindings to references of these types,
// rather than making a copy each time when converting from Python to C++.
PYBIND11_MAKE_OPAQUE(std::vector<mob::waypoint>);
PYBIND11_MAKE_OPAQUE(std::vector<mob::waypoint_params>);
PYBIND11_MAKE_OPAQUE(std::vector<mob::sample>);
PYBIND11_MAKE_OPAQUE(std::vector<std::vector<mob::waypoint>>);
PYBIND11_MAKE_OPAQUE(std::vector<std::vector<mob::sample>>);
PYBIND11_MAKE_OPAQUE(std::vector<mob::user>);
PYBIND11_MAKE_OPAQUE(std::vector<mob::scatterer>);

PYBIND11_MODULE(_mobility, m) {
  m.import("aodt.utils");

  asim::bind_picklable_vector<mob::waypoint>(m, "WaypointVec",
                                             "Opaque type for List[Waypoint]");
  asim::bind_picklable_vector<mob::sample>(m, "SampleVec",
                                           "Opaque type for List[Sample]");
  asim::bind_picklable_vector_2d<mob::waypoint>(
      m, "Waypoint2DVec", "Opaque type for List[List[Waypoint]]");
  asim::bind_picklable_vector_2d<mob::sample>(
      m, "Sample2DVec", "Opaque type for List[List[Sample]]");

  py::bind_vector<std::vector<mob::user>>(m, "UserVec",
                                          "Opaque type for List[User]");
  py::bind_vector<std::vector<mob::scatterer>>(
      m, "ScattererVec", "Opaque type for List[Scatterer]");

  py::enum_<mob::waypoint_config>(m, "WaypointConfig",
                                  "Waypoint configuration enum")
      .value("NONE", mob::waypoint_config::none,
             "User did not manually place waypoints (int32)")
      .value("USER_DEFINED", mob::waypoint_config::user_defined,
             "User manually placed waypoints (int32)")
      .export_values()
      .def(py::pickle(
          [](const mob::waypoint_config &e) -> py::object {
            return py::cast(static_cast<int>(e));
          },
          [](py::object o) {
            return static_cast<mob::waypoint_config>(o.cast<int>());
          }));

  py::bind_vector<std::vector<mob::waypoint_params>>(
      m, "WaypointParamsVec", "Opaque type for List[waypoint_params]");

  py::class_<mob::bounding_area_info>(m, "BoundingAreaInfo",
                                      "Bounding Area class")
      .def(py::init([](py::list r) {
        mob::bounding_area_info b;
        for (const auto &p : r) {
          b.ring.push_back(p.cast<float3>());
        }
        if (!b.ring.empty()) {
          b.bb_min = b.ring[0];
          b.bb_max = b.ring[0];
          for (size_t i = 1; i < b.ring.size(); ++i) {
            b.bb_min.x = std::min(b.bb_min.x, b.ring[i].x);
            b.bb_min.y = std::min(b.bb_min.y, b.ring[i].y);
            b.bb_min.z = std::min(b.bb_min.z, b.ring[i].z);
            b.bb_max.x = std::max(b.bb_max.x, b.ring[i].x);
            b.bb_max.y = std::max(b.bb_max.y, b.ring[i].y);
            b.bb_max.z = std::max(b.bb_max.z, b.ring[i].z);
          }
        }
        return b;
      }))
      .def_readonly("ring", &mob::bounding_area_info::ring,
                    "Vertices of a convex polygon whose projection in the xy "
                    "plane bounds the spawn zone")
      .def_readonly("bb_min", &mob::bounding_area_info::bb_min,
                    "Minimum bounding box coordinates (Float3)")
      .def_readonly("bb_max", &mob::bounding_area_info::bb_max,
                    "Maximum bounding box coordinates (Float3)")
      .def("__repr__",
           [](const mob::bounding_area_info &b) {
             return fmt::format(
                 "<BoundingAreaInfo(vertices={}, bb_min=({}, {}, {}), "
                 "bb_max=({}, {}, {}))>",
                 b.ring.size(), b.bb_min.x, b.bb_min.y, b.bb_min.z, b.bb_max.x,
                 b.bb_max.y, b.bb_max.z);
           })
      .def(py::pickle(
          [](const mob::bounding_area_info &b) {
            py::tuple t(b.ring.size());
            for (size_t i = 0; i < b.ring.size(); ++i) {
              t[i] = py::make_tuple(b.ring[i].x, b.ring[i].y, b.ring[i].z);
            }
            return py::make_tuple(
                t, py::make_tuple(b.bb_min.x, b.bb_min.y, b.bb_min.z),
                py::make_tuple(b.bb_max.x, b.bb_max.y, b.bb_max.z));
          },
          [](py::tuple t) {
            mob::bounding_area_info b;
            if (py::len(t) != 3) {
              throw std::invalid_argument(
                  "BoundingAreaInfo pickle expects 3-tuple");
            }
            auto ring = t[0].cast<py::tuple>();
            for (size_t i = 0; i < ring.size(); ++i) {
              if (!py::isinstance<py::tuple>(ring[i]) || py::len(ring[i]) != 3)
                throw std::invalid_argument(
                    "BoundingAreaInfo pickle expects sequence of 3-tuples");

              py::tuple v = ring[i].cast<py::tuple>();
              b.ring.push_back(float3{v[0].cast<float>(), v[1].cast<float>(),
                                      v[2].cast<float>()});
            }

            auto min_tuple = t[1].cast<py::tuple>();
            auto max_tuple = t[2].cast<py::tuple>();

            if (py::len(min_tuple) != 3 || py::len(max_tuple) != 3) {
              throw std::invalid_argument(
                  "BoundingAreaInfo pickle expects 3-tuple for min/max");
            }
            b.bb_min =
                float3{min_tuple[0].cast<float>(), min_tuple[1].cast<float>(),
                       min_tuple[2].cast<float>()};
            b.bb_max =
                float3{max_tuple[0].cast<float>(), max_tuple[1].cast<float>(),
                       max_tuple[2].cast<float>()};
            return b;
          }));

  py::class_<mob::config>(m, "MobilityConfig", "Mobility configuration class")
      .def(py::init<>())
      .def(
          py::init<double, double, bool, int, int, int, uint32_t, float, float2,
                   bool, uint32_t, double, std::string, std::string, float>(),
          py::arg("duration"), py::arg("interval"), py::arg("slot_symbol_mode"),
          py::arg("batches"), py::arg("slots_per_batch"),
          py::arg("samples_per_slot"), py::arg("users"),
          py::arg("percentage_indoor_users"), py::arg("speed"),
          py::arg("is_seeded"), py::arg("seed"), py::arg("scale"),
          py::arg("panel_gnb"), py::arg("panel_ue"), py::arg("height_ue"))
      .def_readwrite("duration", &mob::config::duration,
                     "Duration of the simulation (in seconds) (float64)")
      .def_readwrite("interval", &mob::config::interval,
                     "Sampling interval time (in seconds) (float64)")
      .def_readwrite("slot_symbol_mode", &mob::config::slot_symbol_mode,
                     "Whether slot and symbol mode is enabled (bool)")
      .def_readwrite("batches", &mob::config::batches,
                     "Number of batches (int32)")
      .def_readwrite("slots_per_batch", &mob::config::slots_per_batch,
                     "Number of slots per batch (int32)")
      .def_readwrite("samples_per_slot", &mob::config::samples_per_slot,
                     "Number of samples per slot (int32)")
      .def_readwrite("users", &mob::config::users, "Number of users (uint32)")
      .def_readwrite("percentage_indoor_users",
                     &mob::config::percentage_indoor_users,
                     "Percentage of procedural users that are indoor (float32)")
      .def_readwrite("speed", &mob::config::speed,
                     "Speed (in m/s) range as a float2 object.  Min speed is "
                     "first, max speed is second.  (Float2)")
      .def_readwrite("is_seeded", &mob::config::is_seeded,
                     "Whether the the mobility is seeded (bool)")
      .def_readwrite("seed", &mob::config::seed,
                     "Seed value for randomization (uint32)")
      .def_readwrite("scale", &mob::config::scale,
                     "Scale value to convert from stage units (float64)")
      .def_readwrite("panel_gnb", &mob::config::panel_gnb,
                     "gNB antenna panel identifier (str)")
      .def_readwrite("panel_ue", &mob::config::panel_ue,
                     "UE antenna panel UE identifier (str)")
      .def_readwrite("height_ue", &mob::config::height_ue,
                     "Height (in m) of the UE panel (float32)")
      .def("__repr__",
           [](const mob::config &c) {
             return fmt::format(
                 "<MobilityConfig(duration={}, interval={}, "
                 "slot_symbol_mode={}, "
                 "batches={}, slots_per_batch={}, "
                 "samples_per_slot={}, users={}, "
                 "percentage_indoor_users={}, "
                 "speed=({}, {}), is_seeded={}, seed={}, "
                 "scale={}, panel_gnb='{}', "
                 "panel_ue='{}', height_ue={})>",
                 c.duration, c.interval, c.slot_symbol_mode, c.batches,
                 c.slots_per_batch, c.samples_per_slot, c.users,
                 c.percentage_indoor_users, c.speed.x, c.speed.y, c.is_seeded,
                 c.seed, c.scale, c.panel_gnb, c.panel_ue, c.height_ue);
           })
      .def("__eq__",
           [](const mob::config &a, const mob::config &b) {
             return a.duration == b.duration && a.interval == b.interval &&
                    a.slot_symbol_mode == b.slot_symbol_mode &&
                    a.batches == b.batches &&
                    a.slots_per_batch == b.slots_per_batch &&
                    a.samples_per_slot == b.samples_per_slot &&
                    a.users == b.users &&
                    a.percentage_indoor_users == b.percentage_indoor_users &&
                    a.speed.x == b.speed.x && a.speed.y == b.speed.y &&
                    a.is_seeded == b.is_seeded && a.seed == b.seed &&
                    a.scale == b.scale && a.panel_gnb == b.panel_gnb &&
                    a.panel_ue == b.panel_ue && a.height_ue == b.height_ue;
           })
      .def(py::pickle(
          [](const mob::config &c) {
            return py::make_tuple(
                c.duration, c.interval, c.slot_symbol_mode, c.batches,
                c.slots_per_batch, c.samples_per_slot, c.users,
                c.percentage_indoor_users, c.speed, c.is_seeded, c.seed,
                c.scale, c.panel_gnb, c.panel_ue, c.height_ue);
          },
          [](py::tuple t) {
            mob::config c{};
            c.duration = t[0].cast<double>();
            c.interval = t[1].cast<double>();
            c.slot_symbol_mode = t[2].cast<bool>();
            c.batches = t[3].cast<int32_t>();
            c.slots_per_batch = t[4].cast<int32_t>();
            c.samples_per_slot = t[5].cast<int32_t>();
            c.users = t[6].cast<uint32_t>();
            c.percentage_indoor_users = t[7].cast<float>();
            c.speed = t[8].cast<float2>();
            c.is_seeded = t[9].cast<bool>();
            c.seed = t[10].cast<uint32_t>();
            c.scale = t[11].cast<double>();
            c.panel_gnb = t[12].cast<std::string>();
            c.panel_ue = t[13].cast<std::string>();
            c.height_ue = t[14].cast<float>();
            return c;
          }));

  py::class_<mob::user_equipment>(m, "UserEquipment", "User Equipment Class")
      .def(py::init<>())
      .def(py::init<double, double, double, uint32_t>(),
           py::arg("radiated_power_w") = 0.0, py::arg("height") = 0.0,
           py::arg("mech_tilt_degs") = 0.0, py::arg("panel") = 0)
      .def_readwrite(
          "radiated_power_w", &mob::user_equipment::radiated_power_w,
          "The radiated power of the user equipment, in Watts (float64)")
      .def_readwrite("height", &mob::user_equipment::height,
                     "The height of the user equipment, in meters (float64))")
      .def_readwrite(
          "mech_tilt_degs", &mob::user_equipment::mech_tilt_degs,
          "The mechanical tilt of the user equipment, in degrees (float64)")
      .def_readwrite("panel", &mob::user_equipment::panel,
                     "The antenna panel index of the user equipment (uint32)")
      .def("__repr__",
           [](const mob::user_equipment &ue) {
             return fmt::format(
                 "<UserEquipment(radiated_power_w={}, height={}, "
                 "mech_tilt_degs={}, panel={})>",
                 ue.radiated_power_w, ue.height, ue.mech_tilt_degs, ue.panel);
           })
      .def("__eq__",
           [](const mob::user_equipment &a, const mob::user_equipment &b) {
             return a.radiated_power_w == b.radiated_power_w &&
                    a.height == b.height &&
                    a.mech_tilt_degs == b.mech_tilt_degs && a.panel == b.panel;
           })
      .def(py::pickle(
          [](const mob::user_equipment &ue) {
            return py::make_tuple(ue.radiated_power_w, ue.height,
                                  ue.mech_tilt_degs, ue.panel);
          },
          [](py::tuple t) {
            mob::user_equipment ue{};
            ue.radiated_power_w = t[0].cast<double>();
            ue.height = t[1].cast<double>();
            ue.mech_tilt_degs = t[2].cast<double>();
            ue.panel = t[3].cast<uint32_t>();
            return ue;
          }));

  py::class_<mob::waypoint_params>(m, "WaypointParams", "Params of wapoints")
      .def(py::init<>())
      .def(py::init<float, float, float>(), py::arg("speed_mps"),
           py::arg("pause_duration_seconds"), py::arg("azimuth_offset_rad"),
           "Constructs a new Waypoint object")
      .def(py::init([](float speed_mps, float pause_duration_seconds,
                       float azimuth_offset_rad, float arrival_time_seconds,
                       float mech_tilt_deg) {
             mob::waypoint_params w{};
             w.speed_mps = speed_mps;
             w.pause_duration_seconds = pause_duration_seconds;
             w.azimuth_offset_rad = azimuth_offset_rad;
             w.arrival_time_seconds = arrival_time_seconds;
             w.mech_tilt_deg = mech_tilt_deg;
             return w;
           }),
           py::arg("speed_mps"), py::arg("pause_duration_seconds"),
           py::arg("azimuth_offset_rad"), py::arg("arrival_time_seconds"),
           py::arg("mech_tilt_deg") = 0.0F)
      .def_readwrite("speed_mps", &mob::waypoint_params::speed_mps,
                     "Speed of waypoint in meters per second (float32)")
      .def_readwrite("pause_duration_seconds",
                     &mob::waypoint_params::pause_duration_seconds,
                     "Duration of pause in seconds on a waypoint (float32)")
      .def_readwrite(
          "azimuth_offset_rad", &mob::waypoint_params::azimuth_offset_rad,
          "Offset of mechanical azimuth at waypoint in radians (float32)")
      .def_readwrite("arrival_time_seconds",
                     &mob::waypoint_params::arrival_time_seconds,
                     "Arrival time at waypoint in seconds (float32)")
      .def_readwrite("mech_tilt_deg", &mob::waypoint_params::mech_tilt_deg,
                     "Mechanical tilt at waypoint in degrees (float32)")
      .def("__repr__",
           [](const mob::waypoint_params &w) {
             return fmt::format("<WaypointParams(speed_mps={}, "
                                "pause_duration_seconds={}, "
                                "azimuth_offset_rad={}, "
                                "arrival_time_seconds={}, "
                                "mech_tilt_deg={})>",
                                w.speed_mps, w.pause_duration_seconds,
                                w.azimuth_offset_rad, w.arrival_time_seconds,
                                w.mech_tilt_deg);
           })
      .def("__eq__",
           [](const mob::waypoint_params &a, const mob::waypoint_params &b) {
             return a.speed_mps == b.speed_mps &&
                    a.pause_duration_seconds == b.pause_duration_seconds &&
                    a.azimuth_offset_rad == b.azimuth_offset_rad &&
                    a.arrival_time_seconds == b.arrival_time_seconds &&
                    a.mech_tilt_deg == b.mech_tilt_deg;
           })
      .def(py::pickle(
          [](const mob::waypoint_params &w) {
            return py::make_tuple(w.speed_mps, w.pause_duration_seconds,
                                  w.azimuth_offset_rad, w.arrival_time_seconds,
                                  w.mech_tilt_deg);
          },
          [](py::tuple t) {
            mob::waypoint_params w{};
            w.speed_mps = t[0].cast<float>();
            w.pause_duration_seconds = t[1].cast<float>();
            w.azimuth_offset_rad = t[2].cast<float>();
            w.arrival_time_seconds = t[3].cast<float>();
            // Backward compatibility: default to 0.0 if field missing
            w.mech_tilt_deg = (t.size() > 4) ? t[4].cast<float>() : 0.0f;
            return w;
          }));

  py::class_<mob::sample>(m, "Sample", "User mobility sample class")
      .def(py::init<>())
      .def(py::init<const float3 &, float, float, float, float>(),
           py::arg("point"), py::arg("time"), py::arg("speed_mps"),
           py::arg("azimuth_offset_rad"), py::arg("mech_tilt_deg") = 0.0F)
      .def(py::init<const float3 &, const float3 &, float, float, float,
                    float>(),
           py::arg("point"), py::arg("orientation"), py::arg("time"),
           py::arg("speed_mps"), py::arg("azimuth_offset_rad"),
           py::arg("mech_tilt_deg") = 0.0F)
      .def_readwrite("point", &mob::sample::point,
                     "The 3D point of the sample (Float3)")
      .def_readwrite("orientation", &mob::sample::orientation,
                     "The orientation of the sample (Float3)")
      .def_readwrite(
          "time", &mob::sample::time,
          "The time at which the sample was recorded, in seconds (float32)")
      .def_readwrite("speed_mps", &mob::sample::speed_mps,
                     "The speed associated with the sample, in m/s (float32)")
      .def_readwrite("azimuth_offset_rad", &mob::sample::azimuth_offset_rad,
                     "The offset associated with the mechanical azimuth of "
                     "sample, in radians (float32)")
      .def_readwrite("mech_tilt_deg", &mob::sample::mech_tilt_deg,
                     "The mechanical tilt of the sample, in degrees (float32)")
      .def("__repr__",
           [](const mob::sample &s) {
             return fmt::format("<Sample(point=({}, {}, {}), orientation=({}, "
                                "{}, {}), time={}, "
                                "speed_mps={}, azimuth_offset_rad={}, "
                                "mech_tilt_deg={})>",
                                s.point.x, s.point.y, s.point.z,
                                s.orientation.x, s.orientation.y,
                                s.orientation.z, s.time, s.speed_mps,
                                s.azimuth_offset_rad, s.mech_tilt_deg);
           })
      .def("__eq__",
           [](const mob::sample &a, const mob::sample &b) {
             return a.point.x == b.point.x && a.point.y == b.point.y &&
                    a.point.z == b.point.z &&
                    a.orientation.x == b.orientation.x &&
                    a.orientation.y == b.orientation.y &&
                    a.orientation.z == b.orientation.z && a.time == b.time &&
                    a.speed_mps == b.speed_mps &&
                    a.azimuth_offset_rad == b.azimuth_offset_rad &&
                    a.mech_tilt_deg == b.mech_tilt_deg;
           })
      .def(py::pickle(
          [](const mob::sample &s) {
            return py::make_tuple(s.point, s.orientation, s.time, s.speed_mps,
                                  s.azimuth_offset_rad, s.mech_tilt_deg);
          },
          [](py::tuple t) {
            mob::sample s{};
            s.point = t[0].cast<float3>();
            s.orientation = t[1].cast<float3>();
            s.time = t[2].cast<float>();
            s.speed_mps = t[3].cast<float>();
            s.azimuth_offset_rad = t[4].cast<float>();
            // Backward compatibility: default to 0.0 if field missing
            s.mech_tilt_deg = (t.size() > 5) ? t[5].cast<float>() : 0.0f;
            return s;
          }));

  py::class_<mob::waypoint>(m, "Waypoint", "User mobility waypoint class")
      .def(py::init<>())
      .def(py::init([](uint32_t id, const float3 &point, float stop,
                       float speed_mps, float azimuth_offset_rad,
                       float arrival_time_seconds, float mech_tilt_deg) {
             mob::waypoint w{};
             w.ID = id;
             w.point = point;
             w.stop_sec = stop;
             w.speed_mps = speed_mps;
             w.azimuth_offset_rad = azimuth_offset_rad;
             w.arrival_time_seconds = arrival_time_seconds;
             w.mech_tilt_deg = mech_tilt_deg;
             return w;
           }),
           py::arg("id"), py::arg("point"), py::arg("stop"),
           py::arg("speed_mps"), py::arg("azimuth_offset_rad"),
           py::arg("arrival_time_seconds") = -1.0F,
           py::arg("mech_tilt_deg") = 0.0F, "Constructs a new Waypoint object")
      .def_readwrite("id", &mob::waypoint::ID,
                     "The ID of the waypoint (uint32)")
      .def_readwrite("point", &mob::waypoint::point,
                     "The 3D point of the waypoint (Float3)")
      .def_readwrite(
          "stop_sec", &mob::waypoint::stop_sec,
          "The stop time at the waypoint, in units of time index, (float32)")
      .def_readwrite("speed_mps", &mob::waypoint::speed_mps,
                     "The speed associated with the waypoint, in m/s (float32)")
      .def_readwrite("azimuth_offset_rad", &mob::waypoint::azimuth_offset_rad,
                     "The offset of mechanical azimuth associated with the "
                     "waypoint, in m/s (float32)")
      .def_readwrite("arrival_time_seconds",
                     &mob::waypoint::arrival_time_seconds,
                     "Arrival time at waypoint in seconds (float32)")
      .def_readwrite("mech_tilt_deg", &mob::waypoint::mech_tilt_deg,
                     "Mechanical tilt at waypoint in degrees (float32)")
      .def("__repr__",
           [](const mob::waypoint &wp) {
             return fmt::format(
                 "<Waypoint(id={}, point=({}, {}, {}), stop_sec={}, "
                 "speed_mps={}, azimuth_offset_rad={}, "
                 "arrival_time_seconds={}, mech_tilt_deg={})>",
                 wp.ID, wp.point.x, wp.point.y, wp.point.z, wp.stop_sec,
                 wp.speed_mps, wp.azimuth_offset_rad, wp.arrival_time_seconds,
                 wp.mech_tilt_deg);
           })
      .def("__eq__",
           [](const mob::waypoint &a, const mob::waypoint &b) {
             return a.ID == b.ID && a.point.x == b.point.x &&
                    a.point.y == b.point.y && a.point.z == b.point.z &&
                    a.stop_sec == b.stop_sec && a.speed_mps == b.speed_mps &&
                    a.azimuth_offset_rad == b.azimuth_offset_rad &&
                    a.arrival_time_seconds == b.arrival_time_seconds &&
                    a.mech_tilt_deg == b.mech_tilt_deg;
           })
      .def(py::pickle(
          [](const mob::waypoint &w) {
            return py::make_tuple(w.ID, w.point, w.stop_sec, w.speed_mps,
                                  w.azimuth_offset_rad, w.arrival_time_seconds,
                                  w.mech_tilt_deg);
          },
          [](py::tuple t) {
            mob::waypoint w{};
            w.ID = t[0].cast<uint32_t>();
            w.point = t[1].cast<float3>();
            w.stop_sec = t[2].cast<float>();
            w.speed_mps = t[3].cast<float>();
            w.azimuth_offset_rad = t[4].cast<float>();
            w.arrival_time_seconds = t[5].cast<float>();
            // Backward compatibility: default to 0.0 if field missing
            w.mech_tilt_deg = (t.size() > 6) ? t[6].cast<float>() : 0.0f;
            return w;
          }));

  py::class_<mob::scatterer>(m, "Scatterer", "Scatterer mobility class")
      .def(py::init<bool, bool, bool>(), py::arg("is_manual"), py::arg("is_3d"),
           py::arg("is_indoor_mobility"),
           "Constructor initializing a scatterer with mobility flags.")
      .def(py::init<uint32_t, bool, bool, bool>(), py::arg("scatterer_id"),
           py::arg("is_manual"), py::arg("is_3d"),
           py::arg("is_indoor_mobility"),
           "Constructor initializing a scatterer with mobility flags and "
           "scatterer ID.")
      .def_readwrite("scatterer_id", &mob::scatterer::sID,
                     "Scatterer ID (uint32)")
      .def_readwrite("batch_waypoints", &mob::scatterer::batch_waypoints,
                     "Waypoints for each batch. Indexed by [batch, waypoint] "
                     "(Waypoint2DVec)")
      .def_readwrite("batch_samples", &mob::scatterer::batch_samples,
                     "Samples for each batch. Indexed by [batch, sample] "
                     "(Sample2DVec)")
      .def_readwrite(
          "is_indoor_mobility", &mob::scatterer::is_indoor_mobility,
          "Flag indicating whether the scatterer has indoor mobility (bool)")
      .def_readwrite(
          "is_manual", &mob::scatterer::is_manual,
          "Flag indicating whether the scatterer was manually placed (bool)")
      .def_readwrite(
          "is_3d", &mob::scatterer::is_3d,
          "Flag indicating whether the scatterer has 3D mobility (bool)")
      .def_property_readonly("batch_indices", &mob::scatterer::batch_indices,
                             R"pbdoc(Get indices of all batches.

          Returns:
          U32Vec: A vector of unsigned 32-bit integers representing the indices of all simulation batches.)pbdoc")
      .def("add_sample", &mob::scatterer::add_sample, py::arg("batch"),
           py::arg("smp"),
           R"pbdoc(Add a sample to the specified batch.

          Args:
          batch (uint64): The index of the batch to which the sample is added.
          smp (Sample): The sample to add.)pbdoc");

  py::class_<mob::user>(m, "User", "User mobility class")
      .def(py::init<bool, bool, bool>(), py::arg("is_manual"),
           py::arg("is_manual_mobility"), py::arg("is_indoor_mobility"),
           "Constructor initializing a user with manual control flags.  "
           "is_manual indicates if the UE was generated manually or "
           "procedurally.  is_manual_mobility indices whether or not the UE "
           "has waypoints explicitly added by the user.  is_indoor_mobility "
           "indicates whether or not the UE has mobility indoors.")
      .def(py::init<bool, bool, bool, bool>(), py::arg("is_manual"),
           py::arg("is_manual_mobility"), py::arg("is_indoor_mobility"),
           py::arg("is_3d"),
           "Constructor initializing a user with manual control flags.  "
           "is_manual indicates if the UE was generated manually or "
           "procedurally.  is_manual_mobility indices whether or not the UE "
           "has waypoints explicitly added by the user.  is_indoor_mobility "
           "indicates whether or not the UE has mobility indoors.  is_3d "
           "indicates whether or not the UE has 3D mobility.")
      .def_readwrite("user_id", &mob::user::uID, "User ID (uint32)")
      .def_readwrite("batch_waypoints", &mob::user::batch_waypoints,
                     "Waypoints for each batch. Indexed by [batch, waypoint] "
                     "(Waypoint2DVec)")
      .def_readwrite("batch_trajectories", &mob::user::batch_trajectories,
                     "Trajectories for each batch. Indexed by [batch, "
                     "waypoint] (Waypoint2DVec)")
      .def_readwrite(
          "batch_samples", &mob::user::batch_samples,
          "Samples for each batch. Indexed by [batch, sample] (Sample2DVec)")
      .def_readwrite("flattened_samples", &mob::user::flattened_samples,
                     "Flattened list of samples across all batches (SampleVec)")
      .def_readonly(
          "is_manual", &mob::user::is_manual,
          "Flag indicating whether the user was manually placed (bool)")
      .def_readonly(
          "is_manual_mobility", &mob::user::is_manual_mobility,
          "Flag indicating whether the user has manual waypoints (bool)")
      .def_readonly(
          "is_indoor_mobility", &mob::user::is_indoor_mobility,
          "Flag indicating whether the user has indoor mobility (bool)")
      .def_readonly("is_3d", &mob::user::is_3d,
                    "Flag indicating whether the user has 3D mobility (bool)")
      .def_readwrite("params", &mob::user::params,
                     "User equipment parameters (UserEquipment)")
      .def("batch_indices", &mob::user::batch_indices,
           R"pbdoc(Get indices of all batches.

          Returns:
          U32Vec: A vector of unsigned 32-bit integers representing the indices of all simulation batches.)pbdoc")
      .def("add_waypoint", &mob::user::add_waypoint, py::arg("batch"),
           py::arg("wp"),
           R"pbdoc(Add a waypoint to the specified batch.

          Args:
          batch (uint64): The index of the batch to which the waypoint is added.
          wp (Waypoint): The waypoint to add.)pbdoc")
      .def("deploy", &mob::user::deploy, py::arg("ue_params"),
           R"pbdoc(Deploy the user with new equipment parameters.

          Args:
          ue_params (UserEquipment): The new equipment parameters for the user.)pbdoc")
      .def("elapsed", &mob::user::elapsed, py::arg("batch"),
           R"pbdoc(Get the elapsed time for a given batch.

          Args:
          batch (uint64): The index of the batch for which to retrieve the elapsed time.

          Returns:
          float32: The elapsed time for the specified batch.)pbdoc")
      .def("set_indoor_mobility", &mob::user::set_indoor_mobility,
           py::arg("is_indoor"),
           R"pbdoc(Set the indoor mobility flag for the user.

          Args:
          is_indoor (bool): The new indoor mobility flag.)pbdoc");

  py::class_<asim::read_only_container_ref<std::vector<mob::user>>>(
      m, "ReadOnlyUserVec")
      .def(py::init([](const std::vector<mob::user> &users) {
        return std::make_unique<
            asim::read_only_container_ref<std::vector<mob::user>>>(users);
      }))
      .def("__len__",
           &asim::read_only_container_ref<std::vector<mob::user>>::size)
      .def("__getitem__",
           &asim::read_only_container_ref<std::vector<mob::user>>::get,
           py::arg("index"), py::return_value_policy::reference)
      // the py::keep_alive<0, 1> makes sure the child <0> (py::iterator) stays
      // alive as long as the parent <1> (self)
      .def(
          "__iter__",
          [](const asim::read_only_container_ref<std::vector<mob::user>>
                 &self) {
            return py::make_iterator(self.cbegin(), self.cend());
          },
          py::keep_alive<0, 1>());

  py::class_<asim::read_only_container_ref<std::vector<mob::scatterer>>>(
      m, "ReadOnlyScattererVec")
      .def(py::init([](const std::vector<mob::scatterer> &scatterers) {
        return std::make_unique<
            asim::read_only_container_ref<std::vector<mob::scatterer>>>(
            scatterers);
      }))
      .def("__len__",
           &asim::read_only_container_ref<std::vector<mob::scatterer>>::size)
      .def("__getitem__",
           &asim::read_only_container_ref<std::vector<mob::scatterer>>::get,
           py::arg("index"), py::return_value_policy::reference)
      // the py::keep_alive<0, 1> makes sure the child <0> (py::iterator) stays
      // alive as long as the parent <1> (self)
      .def(
          "__iter__",
          [](const asim::read_only_container_ref<std::vector<mob::scatterer>>
                 &self) {
            return py::make_iterator(self.cbegin(), self.cend());
          },
          py::keep_alive<0, 1>());

  py::class_<asim::read_only_container_ref<std::vector<float3>>>(
      m, "ReadOnlyFloat3Vec")
      .def("__len__", &asim::read_only_container_ref<std::vector<float3>>::size)
      .def("__getitem__",
           &asim::read_only_container_ref<std::vector<float3>>::get,
           py::arg("index"), py::return_value_policy::reference)
      // the py::keep_alive<0, 1> makes sure the child <0> (py::iterator) stays
      // alive as long as the parent <1> (self)
      .def(
          "__iter__",
          [](const asim::read_only_container_ref<std::vector<float3>> &self) {
            return py::make_iterator(self.cbegin(), self.cend());
          },
          py::keep_alive<0, 1>());

  py::class_<mob::mobility_state>(m, "MobilityState")
      .def(py::init<const std::vector<float3> &, const std::vector<int3> &,
                    const std::vector<int3> &>(),
           py::arg("ext_vertices"), py::arg("ext_triangles_outdoor"),
           py::arg("ext_triangles_indoor"),
           R"pbdoc(Constructor for mobility_state.
             Args:
             ext_vertices (Float3Vec): The external mesh vertices as a list of float3 objects.
             ext_triangles_outdoor (Int3Vec): The external triangles of outdoor mesh as a list of int3 objects.
             ext_triangles_indoor (Int3Vec): The external triangles of indoor mesh as a list of int3 objects.
             Returns:
             mobility_state: A new mobility_state object.)pbdoc")
      .def_property_readonly(
          "mesh_vertices",
          [](const mob::mobility_state &ms) {
            return asim::read_only_container_ref<std::vector<float3>>(
                ms.get_mesh_vertices());
          },
          R"pbdoc(Get the mesh vertices as a read-only Float3Vec.

            Returns:
            Float3Vec: A read-only list of float3 objects.)pbdoc")
      .def_property_readonly(
          "mobility_users",
          [](const mob::mobility_state &ms) {
            return asim::read_only_container_ref<std::vector<mob::user>>(
                ms.get_mobility_users());
          },
          R"pbdoc(Get the mobility users as a read-only UserVec.

            Returns:
            UserVec: A read-only list of user objects.)pbdoc")
      .def_property_readonly(
          "mobility_scatterers",
          [](const mob::mobility_state &ms) {
            return asim::read_only_container_ref<std::vector<mob::scatterer>>(
                ms.get_mobility_scatterers());
          },
          R"pbdoc(Get the mobility scatterers as a read-only ScattererVec.

            Returns:
            ScattererVec: A read-only list of scatterer objects.)pbdoc")
      .def_property_readonly(
          "mm_config",
          [](const mob::mobility_state &ms) -> const mob::config & {
            return ms.get_mm_config();
          },
          R"pbdoc(Get the mobility configuration.

            Returns:
            config: The read-only mobility configuration.)pbdoc")
      .def("set_mm_config", &mob::mobility_state::set_mm_config, py::arg("cfg"),
           R"pbdoc(Set the mobility configuration.

             Args:
             cfg (MobilityConfig): The new mobility configuration.)pbdoc")
      .def("deploy_user_equipment", &mob::mobility_state::deploy_user_equipment,
           py::arg("ue_idx"), py::arg("equipment"),
           R"pbdoc(Deploy user equipment for a specific user index.

             Args:
             ue_idx (int32): The index of the user to add the user equipment to.
             equipment (UserEquipment): The user equipment to deploy.

             Returns:
             int32: Return code (== 0 for success, < 0 for error).)pbdoc")
      .def(
          "add_manual_user", &mob::mobility_state::add_manual_user,
          py::arg("waypoints"), py::arg("id"), py::arg("wp_cfg"),
          py::arg("waypoint_params"), py::arg("prior_users"),
          R"pbdoc(Add a manual user with specified waypoints, ID, and configuration to the list of prior users.

             Args:
             waypoints (Float3Vec): The waypoints for the manual user.
             id (uint32): The ID of the manual user.
             wp_cfg (WaypointConfig): The waypoint configuration.
             waypoint_params (WaypointParamsVec): Params of each waypoint of user
             prior_users (UserVec): The list of prior users.  The new user will be appended to this list.

             Returns:
             int32: Return code (== 0 for success, < 0 for error).)pbdoc")
      .def("generate_ue_mobility", &mob::mobility_state::generate_ue_mobility,
           py::arg("spawn_zone"), py::arg("prior_users"),
           R"pbdoc(Generate user equipment mobility within a spawn zone.

             Args:
             spawn_zone (BoundingAreaInfo): The bounding area defining the spawn zone.
             prior_users (UserVec): The list of prior users.

             Returns:
             int32: Return code (== 0 for success, < 0 for error).)pbdoc")
      .def("set_mobility_data", &mob::mobility_state::set_mobility_data,
           py::arg("ext_users"),
           R"pbdoc(Set the mobility data.

             Args:
             ext_users (UserVec): The list of users to set.)pbdoc")
      .def("set_mobility_scatterers",
           &mob::mobility_state::set_mobility_scatterers,
           py::arg("ext_scatterers"),
           R"pbdoc(Set the mobility scatterers data.

             Args:
             ext_scatterers (ScattererVec): The list of scatterers to set.)pbdoc");

  py::class_<mob::urban_mobility_utils>(m, "UrbanMobilityUtils")
      .def(py::init<>())
      .def("sample_waypoint_trajectory",
           &mob::urban_mobility_utils::sample_waypoint_trajectory,
           py::arg("trajectory"), py::arg("cfg"))
      .def("truncate_waypoint_trajectory",
           &mob::urban_mobility_utils::truncate_waypoint_trajectory,
           py::arg("trajectory"), py::arg("samples"));
}

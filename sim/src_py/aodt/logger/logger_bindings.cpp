/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include "logger.hpp"

namespace py = pybind11;

namespace {
LOGLEVEL py_level_to_cpp_level(int py_log_level) {
  switch (py_log_level) {
  case 5:
    return VERBOSE; // TRACE (custom)
  case 10:
    return DEBUG;
  case 20:
    return INFO;
  case 30:
    return WARNING;
  case 40:
    return ERROR;
  case 50:
    return ERROR; // CRITICAL maps to ERROR
  default:
    throw std::invalid_argument("invalid python log level: " +
                                std::to_string(py_log_level));
  }
}
} // namespace

PYBIND11_MODULE(_logger, m) {
  m.def(
       "register_py_logger",
       [](int py_log_level) {
         py::module logging = py::module::import("logging");
         py::object getLogger = logging.attr("getLogger");
         py::object logger = getLogger("emsolver");

         const auto cpp_min_level = py_level_to_cpp_level(py_log_level);

         std::unordered_map<LOGLEVEL, int> level_map = {
             {ERROR, 40},   // logging.ERROR
             {WARNING, 30}, // logging.WARNING
             {INFO, 20},    // logging.INFO
             {DEBUG, 10},   // logging.DEBUG
             {VERBOSE, 5}   // logging.TRACE (custom)
         };

         auto default_callback = [logger,
                                  level_map](const LOGLEVEL level,
                                             const std::string &message) {
           // The callback runs on whichever thread emitted the C++ log line.
           // Database inserts release the GIL while they build and send their
           // block, so a log line from one of them arrives here with no GIL
           // held; take it back before touching the Python logger.  Taking it
           // when this thread already holds it is a no-op.
           const py::gil_scoped_acquire gil;
           auto log_level = level_map.at(level);
           logger.attr("log")(log_level, message);
         };

         const asim::log_settings settings{.show_func_line = false,
                                           .log_to_stdout = false,
                                           .min_log_level = cpp_min_level,
                                           .min_callback_level = cpp_min_level,
                                           .callback_func = default_callback};
         asim::register_log_settings(settings);
       },
       py::arg("log_level") = 20, // Default to INFO level
       R"pbdoc(
            Register Python's default logger as the callback.
            Args:
                log_level: Python logging level (default=20/INFO)
        )pbdoc")
      .def(
          "deregister_py_logger", []() { asim::deregister_log_settings(); },
          R"pbdoc(
            Deregister the Python logger callback.
        )pbdoc");
}
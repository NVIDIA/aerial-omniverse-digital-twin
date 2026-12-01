/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/// This header is for handling asim_emsolver serialization via python from C++

#include "aerial_emsolver_api.h"
#include <filesystem>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/embed.h> // For embedding Python interpreter
#include "logger.hpp"

template <typename T> int serialize(const T &obj, const std::string &filename) {
  namespace py = pybind11;
  try {
    auto emsolver_bindings = py::module::import("_emsolver");
    auto pickle = py::module::import("pickle");
    auto builtins = py::module::import("builtins");
    auto ofile = builtins.attr("open")(filename, "wb");
    pickle.attr("dump")(py::cast(obj), ofile);
    ofile.attr("close")();
    return true;
  } catch (const py::error_already_set &e) {
    std::cerr << "Python error: " << e.what() << std::endl;
    return false;
  }
}

template <typename T> int deserialize(T &obj, const std::string &filename) {
  namespace py = pybind11;
  try {
    auto emsolver_bindings = py::module::import("_emsolver");
    auto pickle = py::module::import("pickle");
    auto builtins = py::module::import("builtins");
    auto ifile = builtins.attr("open")(filename, "rb");
    obj = (pickle.attr("load")(ifile)).cast<T>();
    ifile.attr("close")();
    return true;
  } catch (const py::error_already_set &e) {
    std::cerr << "Python error: " << e.what() << std::endl;
    return false;
  }
}

enum class supported_functions { CONSTRUCTOR, ALLOCATE, RUN };

// Serialize a Python dict to a single pickle file
inline bool serialize_dict(const std::string &filename,
                           const pybind11::dict &data) {
  namespace py = pybind11;
  try {
    auto emsolver_bindings = py::module::import("_emsolver");
    auto pickle = py::module::import("pickle");
    auto builtins = py::module::import("builtins");
    auto ofile = builtins.attr("open")(filename, "wb");
    pickle.attr("dump")(data, ofile);
    ofile.attr("close")();
    return true;
  } catch (const py::error_already_set &e) {
    std::cerr << "Python error in serialize_dict: " << e.what() << std::endl;
    return false;
  }
}

// Deserialize a Python dict from a pickle file
inline pybind11::dict deserialize_dict(const std::string &filename) {
  namespace py = pybind11;
  try {
    auto emsolver_bindings = py::module::import("_emsolver");
    auto pickle = py::module::import("pickle");
    auto builtins = py::module::import("builtins");
    auto ifile = builtins.attr("open")(filename, "rb");
    auto data = pickle.attr("load")(ifile);
    ifile.attr("close")();
    return data.cast<py::dict>();
  } catch (const py::error_already_set &e) {
    std::cerr << "Python error in deserialize_dict: " << e.what() << std::endl;
    return py::dict();
  }
}

// Asim_emsolver constructor
inline void dump(int counter, const std::vector<emsolver::TXInfo> &tx_info,
                 const std::vector<emsolver::RXInfo> &rx_info,
                 const emsolver::AntennaInfo &antenna_info,
                 const emsolver::GeometryInfo &geometry_info,
                 const emsolver::RTConfig &rt_cfg) {

  const auto counter_str = std::to_string(counter);

  if (!std::filesystem::exists(counter_str)) {
    std::filesystem::create_directories(counter_str);
  }

  if (!serialize(tx_info, counter_str + "/tx_info") ||
      (!serialize(rx_info, counter_str + "/rx_info")) ||
      (!serialize(antenna_info, counter_str + "/antenna_info")) ||
      (!serialize(geometry_info, counter_str + "/geometry_info")) ||
      (!serialize(rt_cfg, counter_str + "/rt_cfg"))) {
    LOG(DEBUG) << "Error serializing constructor" << std::endl;
  }
}

inline supported_functions slot_dump_type(const std::string &path) {
  if (std::filesystem::exists(std::filesystem::path(path + "/symbol_idx"))) {
    return supported_functions::RUN;
  } else if (std::filesystem::exists(
                 std::filesystem::path(path + "/d_all_tau_mins"))) {
    return supported_functions::ALLOCATE;
  } else {
    return supported_functions::CONSTRUCTOR;
  }
}

template <supported_functions func> auto restore(int counter) {

  if constexpr (func == supported_functions::CONSTRUCTOR) {

    std::vector<emsolver::TXInfo> tx_info_r;
    std::vector<emsolver::RXInfo> rx_info_r;
    emsolver::AntennaInfo antenna_info_r;
    emsolver::GeometryInfo geometry_info_r;
    emsolver::RTConfig rt_cfg_r;

    const auto counter_str = std::to_string(counter);

    if (!deserialize(tx_info_r, counter_str + "/tx_info") ||
        (!deserialize(rx_info_r, counter_str + "/rx_info")) ||
        (!deserialize(antenna_info_r, counter_str + "/antenna_info")) ||
        (!deserialize(geometry_info_r, counter_str + "/geometry_info")) ||
        (!deserialize(rt_cfg_r, counter_str + "/rt_cfg"))) {
      LOG(DEBUG) << "Error deserializing constructor" << std::endl;
    }

    return std::make_tuple(tx_info_r, rx_info_r, antenna_info_r,
                           geometry_info_r, rt_cfg_r);
  } else if constexpr (func == supported_functions::ALLOCATE) {

    std::vector<emsolver::TXInfo> current_tx_info;
    std::vector<emsolver::RXInfo> current_rx_info;
    std::vector<uint32_t> tx_indices;
    std::vector<std::vector<uint32_t>> rx_indices;
    emsolver::RTConfig rt_cfg;
    int symbols_per_slot;

    const auto counter_str = std::to_string(counter);

    if (!deserialize(current_tx_info, counter_str + "/tx_info") ||
        (!deserialize(current_rx_info, counter_str + "/rx_info")) ||
        (!deserialize(tx_indices, counter_str + "/tx_indices")) ||
        (!deserialize(rx_indices, counter_str + "/rx_indices")) ||
        (!deserialize(rt_cfg, counter_str + "/rt_cfg")) ||
        (!deserialize(symbols_per_slot, counter_str + "/samples_per_slot"))) {
      LOG(DEBUG) << "Error deserializing allocation" << std::endl;
    }

    return std::make_tuple(current_tx_info, current_rx_info, tx_indices,
                           rx_indices, rt_cfg, symbols_per_slot);
  } else {

    std::vector<emsolver::TXInfo> current_tx_info;
    std::vector<emsolver::RXInfo> current_rx_info;
    emsolver::AntennaInfo antenna_info;
    emsolver::GeometryInfo geometry_info;
    std::vector<uint32_t> tx_indices;
    std::vector<std::vector<uint32_t>> rx_indices;
    emsolver::RTConfig current_rt_cfg;

    int symbol_idx;
    int symbols_per_slot;

    const auto counter_str = std::to_string(counter);

    if (!deserialize(current_tx_info, counter_str + "/tx_info") ||
        (!deserialize(current_rx_info, counter_str + "/rx_info")) ||
        (!deserialize(antenna_info, counter_str + "/antenna_info")) ||
        (!deserialize(geometry_info, counter_str + "/geometry_info")) ||
        (!deserialize(tx_indices, counter_str + "/tx_indices")) ||
        (!deserialize(rx_indices, counter_str + "/rx_indices")) ||
        (!deserialize(current_rt_cfg, counter_str + "/rt_cfg")) ||
        (!deserialize(symbol_idx, counter_str + "/symbol_idx")) ||
        (!deserialize(symbols_per_slot, counter_str + "/samples_per_slot"))) {
      LOG(ERROR) << "Error deserializing runEMSolver" << std::endl;
    }

    return std::make_tuple(current_tx_info, current_rx_info, antenna_info,
                           geometry_info, tx_indices, rx_indices,
                           current_rt_cfg, symbol_idx, symbols_per_slot);
  }
}

// allocateDeviceMemForResults
void dump(int counter, const std::vector<emsolver::TXInfo> &current_tx_info,
          const std::vector<emsolver::RXInfo> &current_rx_info,
          const std::vector<uint32_t> &tx_indices,
          const std::vector<std::vector<uint32_t>> &rx_indices,
          const emsolver::RTConfig &rt_cfg, const int symbols_per_slot,
          std::vector<emsolver::d_complex *> &d_all_cfr_results,
          std::vector<float *> &d_all_tau_mins) {

  const auto counter_str = std::to_string(counter);

  if (!std::filesystem::exists(counter_str)) {
    std::filesystem::create_directories(counter_str);
  }

  if (!serialize(current_tx_info, counter_str + "/tx_info") ||
      (!serialize(current_rx_info, counter_str + "/rx_info")) ||
      (!serialize(tx_indices, counter_str + "/tx_indices")) ||
      (!serialize(rx_indices, counter_str + "/rx_indices")) ||
      (!serialize(rt_cfg, counter_str + "/rt_cfg")) ||
      (!serialize(symbols_per_slot, counter_str + "/samples_per_slot"))) {
    LOG(DEBUG) << "Error serializing allocateDevices" << std::endl;
  }
}

// runEMSolver
inline void dump(int counter, const unsigned int time_idx,
                 const std::vector<emsolver::TXInfo> &current_tx_info,
                 const std::vector<emsolver::RXInfo> &current_rx_info,
                 const emsolver::AntennaInfo &antenna_info,
                 const emsolver::GeometryInfo &geometry_info,
                 const std::vector<uint32_t> &tx_indices,
                 std::vector<std::vector<uint32_t>> &rx_indices,
                 const emsolver::RTConfig &current_rt_cfg, const int symbol_idx,
                 const int symbols_per_slot,
                 std::vector<emsolver::RayPath> &all_ray_path_results,
                 std::vector<emsolver::d_complex *> &d_all_cfr_results,
                 std::vector<float *> &d_all_tau_mins) {

  const auto counter_str = std::to_string(counter);

  if (!std::filesystem::exists(counter_str)) {
    std::filesystem::create_directories(counter_str);
  }

  if (!serialize(current_tx_info, counter_str + "/tx_info") ||
      (!serialize(current_rx_info, counter_str + "/rx_info")) ||
      (!serialize(antenna_info, counter_str + "/antenna_info")) ||
      (!serialize(geometry_info, counter_str + "/geometry_info")) ||
      (!serialize(tx_indices, counter_str + "/tx_indices")) ||
      (!serialize(rx_indices, counter_str + "/rx_indices")) ||
      (!serialize(current_rt_cfg, counter_str + "/rt_cfg")) ||
      (!serialize(symbol_idx, counter_str + "/symbol_idx")) ||
      (!serialize(symbols_per_slot, counter_str + "/samples_per_slot"))) {
    LOG(DEBUG) << "Error serializing runEMSolver" << std::endl;
  }
}

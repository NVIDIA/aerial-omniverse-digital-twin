/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/*
Output of the scripts is a nested dictionary: e.g. the complex CIR are.
 data[sample_idx]: dictionary with, sample index(integer) as the  label
 data[sample_idx][ru_id]: dictionary at sample 'sample_idx' with, RU id
(integer) as the  label data[sample_idx][ru_id][ue_id]: dictionary at sample
'sample_idx' and 'ru_id' with, UE id (integer) as the  label
 data[sample_idx][ru_id][ue_id][k,ue_el,ru_el]: 3D array indexed by the
subcarrier, k, receive antenna index , transmit antenna index. The transmit and
receive antenna index are flattened in the following order:  [(h0,v0_p0)
(h0,v0_p1), ... (h0,vMax_p0), (h0,vMax_p1) ,(h1,v0_p0) (h1,v0_p1), ...
(hMax,vMax_p0), (hMax,vMax_p1)] delays are organized in a similar hierarchy
*/

#include <pybind11/pybind11.h>
#include <pybind11/stl_bind.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <clickhouse/client.h>
#include <iostream>
#include <unordered_map>
#include <complex>
#include <map>
#include <stdexcept>
#include "clickhouse.hpp"

using namespace clickhouse;

struct panels_info {
  std::vector<unsigned int> ids;
  std::unordered_map<unsigned int, unsigned int> num_pols;
  std::unordered_map<unsigned int, unsigned int> num_hor_els;
  std::unordered_map<unsigned int, unsigned int> num_ver_els;

  explicit panels_info(const unsigned int size) : ids(size) {}

  panels_info() = default;
};

using RU_NFFT_map = std::unordered_map<int, std::size_t>;
using table_scheme_map =
    std::unordered_map<std::string, size_t>; // <column_name_string, index>

[[nodiscard]] auto client_options(const aerial::sim::db_settings &dbs) {
  return ClientOptions()
      .SetHost(dbs.address)
      .SetDefaultDatabase(dbs.name)
      .SetPort(dbs.port);
}

[[nodiscard]] table_scheme_map
get_table_schema(const aerial::sim::db_settings &dbs,
                 const std::string &table_name) {
  Client client(client_options(dbs));

  table_scheme_map table_map;

  // Describe each table
  client.Select("DESCRIBE " + table_name, [&table_map](const Block &columns) {
    for (size_t j = 0; j < columns.GetRowCount(); ++j) {
      const std::string column_name(columns[0]->As<ColumnString>()->At(j));
      table_map[column_name] = j;
    }
  });

  return table_map;
}

[[nodiscard]] RU_NFFT_map read_ru_nfft(const aerial::sim::db_settings &dbs) {
  Client client(client_options(dbs));
  RU_NFFT_map ru2nfft;

  const std::string ss("SELECT * FROM rus");

  const table_scheme_map ru_map = get_table_schema(dbs, "rus");

  client.Select(ss, [&ru2nfft, &ru_map](const Block &block) {
    auto rows = block.GetRowCount();
    if (rows > 0) {
      auto ID = block[ru_map.at("ID")]->As<ColumnUInt32>();
      auto NFFT = block[ru_map.at("fft_size")]->As<ColumnUInt32>();
      for (size_t c = 0; c < rows; c++) {
        int id = ID->At(c);
        int ru_n_fft = NFFT->At(c);
        ru2nfft.emplace(id, ru_n_fft);
      }
    }
  });

  return ru2nfft;
}

[[nodiscard]] panels_info read_panels(const aerial::sim::db_settings &dbs,
                                      const std::string &db_table) {
  Client client(client_options(dbs));

  panels_info info;

  const std::string ss("SELECT * FROM " + db_table);

  const table_scheme_map panel_map = get_table_schema(dbs, db_table);

  client.Select(ss, [&info, &panel_map](const Block &block) {
    auto rows = block.GetRowCount();
    if (rows > 0) {

      info.ids.resize(rows);

      auto ID = block[panel_map.at("panel_id")]->As<ColumnUInt32>();
      auto num_pol = block[panel_map.at("dual_polarized")]->As<ColumnUInt8>();
      auto num_hor_el =
          block[panel_map.at("num_loc_antenna_horz")]->As<ColumnUInt32>();
      auto num_ver_el =
          block[panel_map.at("num_loc_antenna_vert")]->As<ColumnUInt32>();

      for (size_t c = 0; c < rows; c++) {
        info.ids[c] = ID->At(c);
        int id = ID->At(c);
        int n_p = num_pol->At(c) ? 2 : 1;
        int n_h = num_hor_el->At(c);
        int n_v = num_ver_el->At(c);
        info.num_pols.insert(
            std::make_pair<unsigned int, unsigned int>(id, n_p));
        info.num_hor_els.insert(
            std::make_pair<unsigned int, unsigned int>(id, n_h));
        info.num_ver_els.insert(
            std::make_pair<unsigned int, unsigned int>(id, n_v));
      }
    }
  });

  return info;
}

[[nodiscard]] panels_info read_ue_ru_panels(const aerial::sim::db_settings &dbs,
                                            const std::string &db_table) {
  Client client(client_options(dbs));
  panels_info all_panels = read_panels(dbs, "panels");

  const table_scheme_map table_map =
      get_table_schema(dbs, (db_table == "ues") ? "ues" : "rus");

  panels_info info;
  int panelId_block;
  panelId_block = table_map.at("panel");

  const std::string ss("SELECT * FROM " + dbs.name + "." + db_table);
  client.Select(
      ss, [&info, panelId_block, all_panels, &table_map](const Block &block) {
        auto rows = block.GetRowCount();
        if (rows > 0) {

          info.ids.resize(rows);

          auto ID_col = block[table_map.at("ID")]->As<ColumnUInt32>();
          auto panelID_arr = block[panelId_block]->As<ColumnArray>();

          for (size_t c = 0; c < rows; c++) {
            int ID = ID_col->At(c);
            info.ids[c] = ID;

            auto panelID_col = panelID_arr->GetAsColumn(c);

            int panelID = (*panelID_col->As<ColumnUInt32>()).At(0);

            int n_p = all_panels.num_pols.at(panelID);
            int n_h = all_panels.num_hor_els.at(panelID);
            int n_v = all_panels.num_ver_els.at(panelID);

            info.num_pols.insert(
                std::make_pair<unsigned int, unsigned int>(ID, n_p));
            info.num_hor_els.insert(
                std::make_pair<unsigned int, unsigned int>(ID, n_h));
            info.num_ver_els.insert(
                std::make_pair<unsigned int, unsigned int>(ID, n_v));
          }
        }
      });

  return info;
}

PYBIND11_MAKE_OPAQUE(std::vector<std::vector<float>>);
namespace py = pybind11;

py::dict read_cfrs_db(const std::string &db_host, const std::string &db_name,
                      const int32_t db_port) {
  const aerial::sim::db_settings dbs{
      .address = db_host, .name = db_name, .port = db_port};
  py::dict data; // Python binded output

  const table_scheme_map cfr_table_map = get_table_schema(dbs, "cfrs");

  typedef std::map<unsigned int,
                   py::array_t<std::complex<float>, py::array::c_style>>
      buffer_ue;
  typedef std::map<unsigned int, buffer_ue> buffer_ru;
  typedef std::map<unsigned int, buffer_ru> buffer_data;
  buffer_data buffer_sample_map;

  Client client(client_options(dbs));

  panels_info ru_panels = read_ue_ru_panels(dbs, "rus");
  panels_info ue_panels = read_ue_ru_panels(dbs, "ues");
  RU_NFFT_map ru2nfft = read_ru_nfft(dbs);

  const std::string ss("SELECT * FROM " + dbs.name + ".cfrs");

  client.Select(ss, [&buffer_sample_map, &ru_panels, &ue_panels, &ru2nfft,
                     &cfr_table_map](const Block &block) {
    auto rows = block.GetRowCount();
    if (rows > 0) {
      auto time_idx_col =
          block[cfr_table_map.at("time_idx")]->As<ColumnUInt32>();
      auto ru_id_col = block[cfr_table_map.at("ru_id")]->As<ColumnUInt32>();
      auto ue_id_col = block[cfr_table_map.at("ue_id")]->As<ColumnUInt32>();
      auto ru_ant_el_col =
          block[cfr_table_map.at("ru_ant_el")]->As<ColumnTuple>();
      auto ue_ant_el_col =
          block[cfr_table_map.at("ue_ant_el")]->As<ColumnTuple>();
      auto cfr_re_colArr = block[cfr_table_map.at("cfr_re")]->As<ColumnArray>();
      auto cfr_im_colArr = block[cfr_table_map.at("cfr_im")]->As<ColumnArray>();
      for (size_t c = 0; c < rows; ++c) {

        int ru_id = ru_id_col->At(c);
        int ue_id = ue_id_col->At(c);
        int time_idx = time_idx_col->At(c);
        std::size_t n_FFT = ru2nfft.at(ru_id);

        auto ru_h = (*ru_ant_el_col)[0]->AsStrict<ColumnUInt32>()->At(c);
        auto ru_v = (*ru_ant_el_col)[1]->AsStrict<ColumnUInt32>()->At(c);
        auto ru_p = (*ru_ant_el_col)[2]->AsStrict<ColumnUInt32>()->At(c);
        auto ue_h = (*ue_ant_el_col)[0]->AsStrict<ColumnUInt32>()->At(c);
        auto ue_v = (*ue_ant_el_col)[1]->AsStrict<ColumnUInt32>()->At(c);
        auto ue_p = (*ue_ant_el_col)[2]->AsStrict<ColumnUInt32>()->At(c);

        int ru_cm_idx = (ru_panels.num_ver_els[ru_id] * ru_h + ru_v) *
                            ru_panels.num_pols[ru_id] +
                        ru_p;
        int ue_cm_idx = (ue_panels.num_ver_els[ue_id] * ue_h + ue_v) *
                            ue_panels.num_pols[ue_id] +
                        ue_p;

        if (buffer_sample_map.count(time_idx) <= 0) {
          buffer_sample_map[time_idx];
        }

        if (buffer_sample_map[time_idx].count(ru_id) <= 0) {
          buffer_sample_map[time_idx][ru_id];
        }

        auto cfr_re_col = cfr_re_colArr->GetAsColumn(c);
        auto cfr_im_col = cfr_im_colArr->GetAsColumn(c);

        if (buffer_sample_map[time_idx][ru_id].count(ue_id) <= 0) {
          std::size_t n_ru_dims = ru_panels.num_hor_els[ru_id] *
                                  ru_panels.num_ver_els[ru_id] *
                                  ru_panels.num_pols[ru_id];
          std::size_t n_ue_dims = ue_panels.num_hor_els[ue_id] *
                                  ue_panels.num_ver_els[ue_id] *
                                  ue_panels.num_pols[ue_id];

          py::array_t<std::complex<float>, py::array::c_style> buffer(
              {n_FFT, n_ue_dims, n_ru_dims});

          for (ssize_t i_freq = 0; i_freq < n_FFT; ++i_freq) {
            for (ssize_t i_ue = 0; i_ue < n_ue_dims; ++i_ue) {
              for (ssize_t i_ru = 0; i_ru < n_ru_dims; ++i_ru) {
                buffer.mutable_unchecked<3>()(i_freq, i_ue, i_ru) =
                    std::complex<float>(0.0f, 0.0f);
              }
            }
          }
          buffer_sample_map[time_idx][ru_id][ue_id] = buffer;
        }

        for (size_t freq_idx = 0; freq_idx < cfr_re_col->Size(); ++freq_idx) {
          const auto cfr_re = (*cfr_re_col->As<ColumnFloat32>())[freq_idx];
          const auto cfr_im = (*cfr_im_col->As<ColumnFloat32>())[freq_idx];
          auto buffer = buffer_sample_map[time_idx][ru_id][ue_id];
          auto ref = buffer.mutable_unchecked<3>();
          ref(freq_idx, ue_cm_idx, ru_cm_idx) =
              std::complex<float>(cfr_re, cfr_im);
        }
      }
    }
  });

  data = py::cast(buffer_sample_map);
  return data;
}

py::list read_cirs_db(const std::string &db_host, const std::string &db_name,
                      const int32_t db_port) {
  const aerial::sim::db_settings dbs{
      .address = db_host, .name = db_name, .port = db_port};
  const table_scheme_map cir_table_map = get_table_schema(dbs, "cirs");

  typedef std::map<unsigned int,
                   py::array_t<std::complex<float>, py::array::c_style>>
      buffer_ue;
  typedef std::map<unsigned int, buffer_ue> buffer_ru;
  typedef std::map<unsigned int, buffer_ru> buffer_data;
  buffer_data buffer_sample_map;

  typedef std::map<unsigned int, py::array_t<float, py::array::c_style>>
      buffer_ue_delay;
  typedef std::map<unsigned int, buffer_ue_delay> buffer_ru_delay;
  typedef std::map<unsigned int, buffer_ru_delay> buffer_data_delay;
  buffer_data_delay buffer_sample_map_delay;

  Client client(client_options(dbs));

  panels_info ru_panels = read_ue_ru_panels(dbs, "rus");
  panels_info ue_panels = read_ue_ru_panels(dbs, "ues");

  const std::string ss("SELECT * FROM " + dbs.name + ".cirs");

  client.Select(ss, [&buffer_sample_map, &buffer_sample_map_delay, &ru_panels,
                     &ue_panels, &cir_table_map](const Block &block) {
    auto rows = block.GetRowCount();
    if (rows > 0) {
      const auto time_idx_col =
          block[cir_table_map.at("time_idx")]->As<ColumnUInt32>();
      const auto ru_id_col =
          block[cir_table_map.at("ru_id")]->As<ColumnUInt32>();
      const auto ue_id_col =
          block[cir_table_map.at("ue_id")]->As<ColumnUInt32>();
      const auto ru_ant_el_col =
          block[cir_table_map.at("ru_ant_el")]->As<ColumnTuple>();
      const auto ue_ant_el_col =
          block[cir_table_map.at("ue_ant_el")]->As<ColumnTuple>();
      const auto cir_re_colArr =
          block[cir_table_map.at("cir_re")]->As<ColumnArray>();
      const auto cir_im_colArr =
          block[cir_table_map.at("cir_im")]->As<ColumnArray>();
      const auto delay_colArr =
          block[cir_table_map.at("cir_delay")]->As<ColumnArray>();

      for (size_t c = 0; c < rows; ++c) {
        int ru_id = ru_id_col->At(c);
        int ue_id = ue_id_col->At(c);
        int time_idx = time_idx_col->At(c);

        auto ru_h = (*ru_ant_el_col)[0]->AsStrict<ColumnUInt32>()->At(c);
        auto ru_v = (*ru_ant_el_col)[1]->AsStrict<ColumnUInt32>()->At(c);
        auto ru_p = (*ru_ant_el_col)[2]->AsStrict<ColumnUInt32>()->At(c);
        auto ue_h = (*ue_ant_el_col)[0]->AsStrict<ColumnUInt32>()->At(c);
        auto ue_v = (*ue_ant_el_col)[1]->AsStrict<ColumnUInt32>()->At(c);
        auto ue_p = (*ue_ant_el_col)[2]->AsStrict<ColumnUInt32>()->At(c);

        int ru_cm_idx = (ru_panels.num_ver_els[ru_id] * ru_h + ru_v) *
                            ru_panels.num_pols[ru_id] +
                        ru_p;
        int ue_cm_idx = (ue_panels.num_ver_els[ue_id] * ue_h + ue_v) *
                            ue_panels.num_pols[ue_id] +
                        ue_p;

        if (buffer_sample_map.count(time_idx) <= 0) {
          buffer_sample_map[time_idx];
        }

        if (buffer_sample_map[time_idx].count(ru_id) <= 0) {
          buffer_sample_map[time_idx][ru_id];
        }
        auto cir_re_col = cir_re_colArr->GetAsColumn(c);
        auto cir_im_col = cir_im_colArr->GetAsColumn(c);
        auto delay_col = delay_colArr->GetAsColumn(c);

        if (buffer_sample_map[time_idx][ru_id].count(ue_id) <= 0) {
          std::size_t n_ru_dims = ru_panels.num_hor_els[ru_id] *
                                  ru_panels.num_ver_els[ru_id] *
                                  ru_panels.num_pols[ru_id];
          std::size_t n_ue_dims = ue_panels.num_hor_els[ue_id] *
                                  ue_panels.num_ver_els[ue_id] *
                                  ue_panels.num_pols[ue_id];

          constexpr std::size_t MAX_PATHS = 1024;
          py::array_t<std::complex<float>, py::array::c_style> buffer_cir(
              {MAX_PATHS, n_ue_dims, n_ru_dims});
          py::array_t<float, py::array::c_style> buffer_delay(
              {MAX_PATHS, n_ue_dims, n_ru_dims}, 0);
          buffer_cir[py::make_tuple(py::ellipsis())] =
              std::complex<float>(0, 0);
          ;
          buffer_delay[py::make_tuple(py::ellipsis())] = 0.f;

          buffer_sample_map[time_idx][ru_id][ue_id] = buffer_cir;
          buffer_sample_map_delay[time_idx][ru_id][ue_id] = buffer_delay;
        }

        for (size_t tau = 0; tau < cir_re_col->Size(); ++tau) {
          float cir_re = (*cir_re_col->As<ColumnFloat32>())[tau];
          float cir_im = (*cir_im_col->As<ColumnFloat32>())[tau];
          float delay = (*delay_col->As<ColumnFloat32>())[tau];

          auto buffer_cir = buffer_sample_map[time_idx][ru_id][ue_id];
          auto ref_cir = buffer_cir.mutable_unchecked<3>();
          ref_cir(tau, ue_cm_idx, ru_cm_idx) =
              std::complex<float>(cir_re, cir_im);

          auto buffer_del = buffer_sample_map_delay[time_idx][ru_id][ue_id];
          auto ref_del = buffer_del.mutable_unchecked<3>();
          ref_del(tau, ue_cm_idx, ru_cm_idx) = delay;
        }
      }
    }
  });

  py::list li;

  li.append(buffer_sample_map);
  li.append(buffer_sample_map_delay);
  return li;
}

int create_clickhouse_db(const std::string &db_host, const std::string &db_name,
                         const int32_t db_port) {
  const aerial::sim::db_settings dbs{
      .address = db_host, .name = db_name, .port = db_port};
  if (createDatabaseAndTables(dbs) != 0) {
    throw std::runtime_error(
        "ERROR: call createDatabaseAndTables failed for hostname = " +
        dbs.address + " db_name = " + dbs.name);
  }

  return 0;
}

PYBIND11_MODULE(chapi_bindings, m) {
  m.doc() = "Aerial Sim clickhouse read module"; // optional module docstring
  m.def("read_cfrs_db", &read_cfrs_db);
  m.def("read_cirs_db", &read_cirs_db);
  m.def("create_clickhouse_db", &create_clickhouse_db);
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <type_traits>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <complex>
#include <iostream>
#include <thread>
#include <clickhouse/client.h>
#include "mobility_api.hpp"
#include "clickhouse.hpp"
#include "clickhouse/columns/array.h"
#include "clickhouse/columns/column.h"
#include "clickhouse/columns/enum.h"
#include "clickhouse/columns/numeric.h"
#include "logger.hpp"

using namespace clickhouse;
using dbs = aerial::sim::db_settings;

namespace {
// The columns of a SELECT result, addressed by name.  A table created by an
// earlier build can carry columns this build no longer writes, or carry them
// in another order, so reading a column by its position would return the
// wrong one and the cast to the expected column type would yield a null
// pointer.  A lookup by name either finds the right column or reports which
// column is missing or has an unexpected type.
class named_columns final {
public:
  named_columns(const Block &block, std::string table)
      : m_table(std::move(table)) {
    for (size_t i = 0; i < block.GetColumnCount(); ++i) {
      m_columns.emplace(block.GetColumnName(i), block[i]);
    }
  }

  template <typename Column>
  [[nodiscard]] std::shared_ptr<Column> get(const std::string &name) const {
    const auto it = m_columns.find(name);
    if (it == m_columns.end()) {
      throw std::runtime_error("table " + m_table + " has no column `" + name +
                               "`");
    }
    auto column = it->second->As<Column>();
    if (!column) {
      throw std::runtime_error("column `" + name + "` of table " + m_table +
                               " has type " + it->second->Type()->GetName() +
                               ", which is not the type this build expects");
    }
    return column;
  }

private:
  std::string m_table;
  std::unordered_map<std::string, ColumnRef> m_columns;
};

[[nodiscard]] auto default_client_options(const dbs &settings) {
  // use chunk size with empirically equivalent runtime to no compression
  constexpr uint32_t KB = 1024;
  constexpr uint32_t MB = KB * KB;
  constexpr uint32_t chunk_size = 1 * MB;

  // The clickhouse client buffers calls to the system call send() when in
  // compression mode. That is, the bytes in the table are broken up and written
  // to the socket chunk-by-chunk. If not in compression mode, the clickhouse
  // client may try to write a very large amount of data into the socket send()
  // call, more than the operating system is willing to write in one system
  // call. For example, this leads to an error in Ubuntu 22.04 Linux
  // kernel 5.15.0-1028-nvidia with calls to send() that exceed ~2GB, which may
  // occur for writes of very large tables, such as CFRs.
  // TCP keepalive, because the insert path keeps the connection it opened and
  // reuses it for the next insert: an idle connection whose peer disappeared
  // without a FIN or a RST (host loss, an idle timeout in a firewall) would
  // otherwise leave the next insert blocked in recv() with no timeout at all,
  // and the retry loop would never run.  The library probes after 60 s idle,
  // every 5 s, three times, so such a connection fails within about 75 s and
  // the retry opens a new one.  A live connection pays nothing for it.
  return ClientOptions()
      .SetCompressionMethod(CompressionMethod::LZ4)
      .SetMaxCompressionChunkSize(chunk_size)
      .TcpKeepAlive(true)
      .SetHost(settings.address)
      .SetPort(settings.port);
}

// One clickhouse Client owns one TCP connection: it is opened by the
// constructor and closed by the destructor.  Building one per call made every
// bulk insert pay a connect and a handshake, and a time sample writes one
// block per result table.  The insert path therefore keeps the client it
// opened and hands the same one to the next insert with the same settings.
//
// Ownership is thread-local, because a Client is not thread safe and the
// database worker may run the inserts on a pool thread.  The cache also
// remembers which process opened it: a process that inherited the cache
// across fork() must not write into a socket its parent is still using, so it
// destroys the inherited client, which closes the child's copy of the
// descriptor and writes nothing on it, and opens its own.
struct cached_insert_client final {
  std::unique_ptr<Client> client{};
  std::string key{};
  pid_t owner_pid{};
};

[[nodiscard]] std::string client_cache_key(const dbs &settings) {
  return settings.address + ":" + std::to_string(settings.port) + "/" +
         settings.name;
}

[[nodiscard]] cached_insert_client &insert_client_cache() {
  static thread_local cached_insert_client cache{};
  return cache;
}

// Returns the thread's client for these settings, opening one if the thread
// has none, if the settings changed, or if the cache was inherited by another
// process.  Throws what the Client constructor throws, so the caller's retry
// loop sees a failed connect exactly as it did when it built the client
// itself.
[[nodiscard]] Client &shared_insert_client(const dbs &settings) {
  auto &cache = insert_client_cache();
  const auto key = client_cache_key(settings);
  const auto pid = getpid();
  if (cache.client && cache.owner_pid != pid) {
    // Inherited across fork(): close our copy of the descriptor; the parent
    // keeps the connection, which the close() in the destructor leaves alone.
    cache.client.reset();
    cache.key.clear();
  }
  if (!cache.client || cache.key != key) {
    cache.client = std::make_unique<Client>(default_client_options(settings));
    cache.key = key;
    cache.owner_pid = pid;
  }
  return *cache.client;
}

// Drops the thread's client so the next attempt reconnects.  Called on any
// insert failure: the connection may be the reason for it.
void reset_insert_client() noexcept {
  auto &cache = insert_client_cache();
  cache.client.reset();
  cache.key.clear();
}

[[nodiscard]] int32_t insert_with_retries(const dbs &settings,
                                          const std::string &table_name,
                                          Block &block) {

  constexpr auto attempts = 5;
  uint32_t a = 0;
  for (a = 0; a < attempts; ++a) {
    try {
      shared_insert_client(settings).Insert(settings.name + "." + table_name,
                                            block);
      break;
    } catch (const std::exception &e) {
      reset_insert_client();
      LOG(WARNING) << "Failed to insert table " << table_name
                   << " into DB (attempt=" << (a + 1) << "/" << attempts
                   << "): " << e.what();
      if (a > 3) {
        // sleep before resetting connection
        std::this_thread::sleep_for(std::chrono::seconds(1));
      }
    }
  }

  const auto failed = (a == attempts);
  if (failed) {
    LOG(ERROR)
        << "Unable to insert table " << table_name
        << " into DB.  There may be something wrong with your DB connection.";
    return -1;
  }

  return 0;
}

template <typename Func>
[[nodiscard]] int32_t
select_with_retries(const dbs &settings, Func read_func,
                    const std::string &table_name,
                    const std::optional<int32_t> time_idx = std::nullopt) {

  std::stringstream ss;
  if (time_idx == std::nullopt) {
    ss << "SELECT * FROM " + settings.name + "." + table_name;
  } else {
    ss << "SELECT * FROM " + settings.name + "." + table_name +
              " WHERE (time_idx == "
       << time_idx.value() << ")";
  }

  try {
    Client client(default_client_options(settings));
    client.Select(ss.str(), read_func);
  } catch (std::exception &e) {
    LOG(WARNING) << "Failed to read table: " << table_name << " " << e.what();
    return -1;
  }

  return 0;
}

using TableColumnToIdxMap =
    std::unordered_map<std::string, size_t>; // <column_name_string, index>

[[nodiscard]] TableColumnToIdxMap
get_table_schema(const dbs &settings, const std::string &table_name) {
  TableColumnToIdxMap table_scheme{};

  constexpr auto attempts = 5;
  for (uint32_t a = 0; a < attempts; ++a) {
    try {
      Client client(default_client_options(settings));

      // Describe the table and store the column names and indices in the map
      client.Select("DESCRIBE " + settings.name + "." + table_name,
                    [&table_scheme](const Block &columns) {
                      for (size_t j = 0; j < columns.GetRowCount(); ++j) {
                        const std::string column_name(
                            columns[0]->As<ColumnString>()->At(j));
                        table_scheme[column_name] = j;
                      }
                    });

      return table_scheme;
    } catch (const std::exception &e) {
      LOG(WARNING) << "Failed to get table schema for table " << table_name
                   << " (attempt=" << (a + 1) << "/" << attempts
                   << "): " << e.what();
    }
  }

  LOG(ERROR)
      << "Unable to get table schema for table " << table_name
      << " from DB.  There may be something wrong with your DB connection.";
  return {};
}

template <typename T>
std::shared_ptr<const T> get_column(const TableColumnToIdxMap &table_schema,
                                    const Block &block,
                                    const std::string &column_name) {
  const auto it = table_schema.find(column_name);
  if (it == table_schema.end()) {
    return nullptr;
  }

  if (const auto &column = block[it->second]) {
    // As<T>() returns std::shared_ptr<T>, which is convertible to
    // std::shared_ptr<const T>. This correctly shares ownership from the block.
    return column->As<T>();
  }

  return nullptr;
}

[[nodiscard]] double
elapsed_ms(const std::chrono::steady_clock::time_point &t) {
  const std::chrono::duration<double, std::milli> d =
      std::chrono::steady_clock::now() - t;
  return d.count();
}

// One line per bulk insert: how long the clickhouse block took to fill in and
// how long the insert itself (network plus server) took.  These two costs
// dominate a simulation step once a scenario opts into the result tables.
void log_insert_timing(const char *name, const size_t rows,
                       const double build_ms, const double insert_ms) {
  LOG(INFO) << name << ": rows=" << rows << " build_ms=" << std::fixed
            << std::setprecision(1) << build_ms << " insert_ms=" << insert_ms;
}

// A fast-mode centre record: the solver exports, after the expanded
// per-antenna-pair records of each RU, one record per traced centre path
// whose four element ids are all kCentrePathElementId (no element has that
// index; the solver API declares the same constant next to RayPath).  Its
// amplitude is the centre path's own, before the per-pair steering.
constexpr int kCentrePathElementId = -1;

bool is_centre_record(const emsolver::RayPath &r) {
  return r.tx_ij[0] == kCentrePathElementId &&
         r.tx_ij[1] == kCentrePathElementId &&
         r.rx_ij[0] == kCentrePathElementId &&
         r.rx_ij[1] == kCentrePathElementId;
}

bool is_first_antenna_pair(const emsolver::RayPath &r) {
  return r.tx_ij[0] == 0 && r.tx_ij[1] == 0 && r.rx_ij[0] == 0 &&
         r.rx_ij[1] == 0;
}

// Key of one CIR row: the (tx, rx, tx antenna, rx antenna) cell a RayPath
// record belongs to.  Centre records key to the (-1, -1, -1, -1) cell of
// their link, which no CIR row asks for, so the CIR rows are built from the
// expanded records alone.  The fields are the RayPath fields themselves (all
// int), so equality here is exactly the per-row predicate insertCIRs used to
// scan the record vector with.
struct CirCellKey {
  int tx_id{};
  int rx_id{};
  int tx_i{};
  int tx_j{};
  int rx_i{};
  int rx_j{};

  bool operator==(const CirCellKey &o) const {
    return tx_id == o.tx_id && rx_id == o.rx_id && tx_i == o.tx_i &&
           tx_j == o.tx_j && rx_i == o.rx_i && rx_j == o.rx_j;
  }
};

struct CirCellKeyHash {
  size_t operator()(const CirCellKey &k) const noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (const int v : {k.tx_id, k.rx_id, k.tx_i, k.tx_j, k.rx_i, k.rx_j}) {
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(v));
      h *= 0xbf58476d1ce4e5b9ULL;
      h ^= h >> 31;
    }
    return static_cast<size_t>(h);
  }
};

// Index of the RayPath records by cell, built in one pass and stored in CSR
// form: bucket b owns records_[offsets_[b], offsets_[b+1]), in the original
// record order.  Memory is one uint32 per record plus two per distinct cell,
// with no per-cell heap block, which is what keeps it small at tens of
// millions of records.
class CirCellIndex {
public:
  explicit CirCellIndex(const std::vector<emsolver::RayPath> &rays) {
    std::vector<uint32_t> bucket_of_record(rays.size());
    std::vector<uint32_t> counts;
    for (size_t i = 0; i < rays.size(); i++) {
      const auto &r = rays[i];
      const CirCellKey key{r.tx_id,    r.rx_id,    r.tx_ij[0],
                           r.tx_ij[1], r.rx_ij[0], r.rx_ij[1]};
      const auto [it, inserted] =
          bucket_of_key_.try_emplace(key, static_cast<uint32_t>(counts.size()));
      if (inserted) {
        counts.push_back(0);
      }
      counts[it->second]++;
      bucket_of_record[i] = it->second;
    }
    offsets_.assign(counts.size() + 1, 0);
    for (size_t b = 0; b < counts.size(); b++) {
      offsets_[b + 1] = offsets_[b] + counts[b];
    }
    std::vector<uint32_t> cursor(offsets_.begin(), offsets_.end() - 1);
    records_.resize(rays.size());
    for (size_t i = 0; i < rays.size(); i++) {
      records_[cursor[bucket_of_record[i]]++] = static_cast<uint32_t>(i);
    }
  }

  // Record indices of one cell in their original order; empty when the cell
  // has no record.
  [[nodiscard]] std::pair<const uint32_t *, const uint32_t *>
  records(const CirCellKey &key) const {
    const auto it = bucket_of_key_.find(key);
    if (it == bucket_of_key_.end()) {
      return {nullptr, nullptr};
    }
    return {records_.data() + offsets_[it->second],
            records_.data() + offsets_[it->second + 1]};
  }

private:
  std::unordered_map<CirCellKey, uint32_t, CirCellKeyHash> bucket_of_key_{};
  std::vector<uint32_t> offsets_{};
  std::vector<uint32_t> records_{};
};

} // namespace

int32_t createDatabaseAndTables(const dbs &settings) {
  try {
    Client client(default_client_options(settings));

    client.Execute("create database IF NOT EXISTS " + settings.name);

    client.Execute(
        "create table IF NOT EXISTS " + settings.name +
        ".db_info ("
        "`scene_url` String,"
        "`scene_timestamp` String," // This is the time of the last
                                    // modification. Can be acquired
                                    // with readLastCheckpoint(const
                                    // std::string& stageUrl)
        "`db_author` String,"
        "`db_notes` String,"
        "`db_timestamp` String," // This is the time stamp of when
                                 // the DB was last updated
        "`db_schemas_version` String,"
        "`db_content` String,"          // Serialized prims from the simulation
                                        // for DB replay
        "`du_asset_path` String,"       // Path to DU assets
        "`ru_asset_path` String,"       // Path to RU assets
        "`ue_asset_path` String,"       // Path to UE assets
        "`vehicle_asset_path` String,"  // Path to vehicle assets
        "`material_asset_path` String," // Path to material assets
        "`vegetation_asset_path` Array(String),"   // Paths to vegetation assets
        "`vegetation_material_asset_path` String," // Path to vegetation
                                                   // material assets
        "`opt_in_tables` Array(String)," // List of optional tables that are
                                         // saved in DB
        "`opt_in_tables_options` Array(Tuple(String, String))," // List of
                                                                // options for
                                                                // each optional
                                                                // table
        ")"
        " ENGINE = MergeTree() ORDER BY db_timestamp");

    client.Execute("create table IF NOT EXISTS " + settings.name +
                   ".time_info ("
                   "`time_idx` UInt32,"
                   "`batch_idx` UInt32,"
                   "`slot_idx` UInt32,"
                   "`symbol_idx` UInt32,"
                   ")"
                   " ENGINE = MergeTree() ORDER BY (time_idx)");

    client.Execute(
        "create table IF NOT EXISTS " + settings.name +
        ".raypaths ("
        "`time_idx` UInt32,"                // 4
        "`ru_id` UInt32,"                   // 4
        "`ue_id` UInt32,"                   // 4
        "`ru_ant_el` Tuple(UInt32,UInt32)," // 8
        "`ue_ant_el` Tuple(UInt32,UInt32)," // 8
        "`interaction_types` Array(Enum8('emission' = 0, 'reflection' = 1, "
        "'diffraction' = 2, 'diffuse' = 3, 'reception' = 4, 'transmission' = "
        "5, 'diffuse_vegetation' = 6, 'transmission_vegetation_in' = 7, "
        "'transmission_vegetation_out' = 8)),"               // 12 * 8
        "`points` Array(Tuple(Float32, Float32, Float32)),"  // 12 * 3 * 4
        "`normals` Array(Tuple(Float32, Float32, Float32))," // 12 * 3 * 4
        "`ampl_re` Array(Float32),"  // 4 (polarization) * 4
        "`ampl_im` Array(Float32),"  // 4 (polarization) * 4
        "`prim_ids` Array(Int32),"   // 12 * 4 (including emission and reception
                                     // prim ids which are -1)
        "`object_ids` Array(Int32)," // 12 * 4 (including emission and reception
                                     // object ids which are -1)
        "`vegetation_depths` Array(Float32)," // 12 * 4
        ")"
        " ENGINE = MergeTree() ORDER BY (time_idx)");

    client.Execute("create table IF NOT EXISTS " + settings.name +
                   ".cirs ("
                   "`time_idx` UInt32,"
                   "`ru_id` UInt32,"
                   "`ue_id` UInt32,"
                   "`ru_ant_el` Tuple(UInt32,UInt32,UInt32),"
                   "`ue_ant_el` Tuple(UInt32,UInt32,UInt32),"
                   "`cir_re` Array(Float32),"
                   "`cir_im` Array(Float32),"
                   "`cir_delay` Array(Float32),"
                   ")"
                   " ENGINE = MergeTree() ORDER BY (time_idx)");

    client.Execute("create table IF NOT EXISTS " + settings.name +
                   ".cfrs ("
                   "`time_idx` UInt32,"
                   "`ru_id` UInt32,"
                   "`ue_id` UInt32,"
                   "`ru_ant_el` Tuple(UInt32,UInt32,UInt32),"
                   "`ue_ant_el` Tuple(UInt32,UInt32,UInt32),"
                   "`cfr_re` Array(Float32),"
                   "`cfr_im` Array(Float32),"
                   ")"
                   " ENGINE = MergeTree() ORDER BY (time_idx)");

    client.Execute(
        "create table IF NOT EXISTS " + settings.name +
        ".ues ("
        "`ID` UInt32,"
        "`is_manual` Boolean,"
        "`is_manual_mobility` Boolean,"
        "`radiated_power` Float32,"
        "`height` Float32,"
        "`mech_tilt` Float32,"
        "`panel` Array(UInt32),"
        "`batch_indices` Array(UInt32),"       // [batch]
        "`waypoint_ids` Array(Array(UInt32))," // [batch, waypoint->ID]
        "`waypoint_points` Array(Array(Tuple(Float32, Float32, "
        "Float32)))," // [batch, waypoint->point, float3_point]
        "`waypoint_stops` Array(Array(Float32)),"  // [batch,
                                                   // waypoint->stop_sec]
        "`waypoint_speeds` Array(Array(Float32))," // [batch,
                                                   // waypoint->speed_mps]
        "`trajectory_ids` Array(Array(UInt32)),"   // [batch,
                                                   // waypoint->ID]
        "`trajectory_points` Array(Array(Tuple(Float32, Float32, "
        "Float32)))," // [batch, waypoint->point, float3_point]
        "`trajectory_stops` Array(Array(Float32)),"  // [batch,
                                                     // waypoint->stop_sec]
        "`trajectory_speeds` Array(Array(Float32))," // [batch,
                                                     // waypoint->speed_mps]
        "`route_positions` Array(Array(Tuple(Float32, Float32, "
        "Float32)))," // [batch, sample->position, float3_point]
        "`route_orientations` Array(Array(Tuple(Float32, Float32, "
        "Float32)))," // [batch, sample->orientation, float3_point]
        "`route_speeds` Array(Array(Float32))," // [batch,
                                                // sample->speed_mps]
        "`route_times` Array(Array(Float32)),"  // [batch, sample->time]
        "`is_indoor_mobility` Boolean,"
        ")"
        " ENGINE = MergeTree() ORDER BY ID");

    client.Execute(
        "create table IF NOT EXISTS " + settings.name +
        ".scatterers ("
        "`ID` UInt32,"
        "`is_indoor_mobility` Boolean,"
        "`is_3d` Boolean,"
        "`is_manual` Boolean,"
        "`batch_indices` Array(UInt32)," // [batch]
        "`route_positions` Array(Array(Tuple(Float32, Float32, "
        "Float32)))," // [batch, sample->position, float3_point]
        "`route_orientations` Array(Array(Tuple(Float32, Float32, "
        "Float32)))," // [batch, sample->orientation, float3_point]
        "`route_speeds` Array(Array(Float32))," // [batch,
                                                // sample->speed_mps]
        "`route_times` Array(Array(Float32)),"  // [batch, sample->time]
        ")"
        " ENGINE = MergeTree() ORDER BY ID");

    client.Execute("create table IF NOT EXISTS " + settings.name +
                   ".rus ("
                   "`ID` UInt32,"
                   "`subcarrier_spacing` Float32,"
                   "`fft_size` UInt32,"
                   "`radiated_power` Float32,"
                   "`height` Float32,"
                   "`mech_azimuth` Float32,"
                   "`mech_tilt` Float32,"
                   "`panel` Array(UInt32),"
                   "`position` Array(Float32),"
                   ")"
                   " ENGINE = MergeTree() ORDER BY ID");

    client.Execute("create table IF NOT EXISTS " + settings.name +
                   ".scenario ("
                   "`default_ue_panel` String,"
                   "`default_ru_panel` String,"
                   "`num_emitted_rays_in_thousands` Int32,"
                   "`num_scene_interactions_per_ray` Int32,"
                   "`max_paths_per_ru_ue_pair` UInt32,"
                   "`ray_sparsity` Int32,"
                   "`num_batches` Int32,"
                   "`slots_per_batch` Int32,"
                   "`symbols_per_slot` Int32,"
                   "`duration` Float32,"
                   "`interval` Float32,"
                   "`enable_wideband_cfrs` Boolean,"
                   "`num_ues` UInt32,"
                   "`ue_height` Float32,"
                   "`ue_min_speed` Float32,"
                   "`ue_max_speed` Float32,"
                   "`is_seeded` UInt8,"
                   "`seed` UInt32,"
                   "`diffuse_type` Enum8('Lambertian' = 0, 'Directional' = 1),"
                   "`rx_sphere_radius_m` Float32,"
                   "`percentage_indoor_ues` Float32,"
                   ")"
                   " ENGINE = MergeTree() ORDER by duration");

    client.Execute("create table IF NOT EXISTS " + settings.name +
                   ".panels ("
                   "`panel_id` UInt32,"
                   "`panel_name` String,"
                   "`antenna_names` Array(String),"
                   "`antenna_pattern_indices` Array(UInt32),"
                   "`frequencies` Array(Float32),"
                   "`thetas` Array(Float32),"
                   "`phis` Array(Float32),"
                   "`reference_freq` Float32,"
                   "`dual_polarized` UInt8,"
                   "`num_loc_antenna_horz` UInt32,"
                   "`num_loc_antenna_vert` UInt32,"
                   "`antenna_spacing_horz` Float32,"
                   "`antenna_spacing_vert` Float32,"
                   "`antenna_roll_angle_first_polz` Float32,"
                   "`antenna_roll_angle_second_polz` Float32,"
                   ")"
                   " ENGINE = MergeTree() ORDER BY panel_id");

    client.Execute(
        "create table IF NOT EXISTS " + settings.name +
        ".patterns ("
        "`pattern_id` UInt32,"
        "`pattern_type` UInt32,"
        "`e_theta_re` Array(Array(Float32))," // 2D array [freq, e_theta_re]
        "`e_theta_im` Array(Array(Float32))," // 2D array [freq, e_theta_im]
        "`e_phi_re` Array(Array(Float32)),"   // 2D array [freq, e_phi_re]
        "`e_phi_im` Array(Array(Float32)),"   // 2D array [freq, e_phi_im]
        ")"
        " ENGINE = MergeTree() ORDER BY pattern_id");

    client.Execute("create table IF NOT EXISTS " + settings.name +
                   ".world ("
                   "`prim_path` String,"
                   "`material` String,"
                   "`is_rf_active` UInt8,"
                   "`is_rf_diffuse` UInt8,"
                   "`is_rf_diffraction` UInt8,"
                   "`is_rf_transmission` UInt8,"
                   ")"
                   " ENGINE = MergeTree() ORDER BY (prim_path)");

    client.Execute("create table IF NOT EXISTS " + settings.name +
                   ".materials ("
                   "`label` String,"
                   "`itu_r_p2040_a` Float64,"
                   "`itu_r_p2040_b` Float64,"
                   "`itu_r_p2040_c` Float64,"
                   "`itu_r_p2040_d` Float64,"
                   "`scattering_xpd` Float64,"
                   "`rms_roughness` Float64,"
                   "`scattering_coeff` Float64,"
                   "`exponent_alpha_r` Int32,"
                   "`exponent_alpha_i` Int32,"
                   "`lambda_r` Float64,"
                   "`thickness_m` Float64,"
                   ")"
                   " ENGINE = MergeTree() ORDER BY (label)");

  } catch (const std::exception &e) {
    LOG(ERROR) << "Error creating database tables: " << e.what() << ".\n"
               << "Please check our database and connection.";
    return -1;
  }

  return 0;
}

int32_t clearTable(const dbs &settings, const std::string &suffix) {
  try {
    LOG(DEBUG) << "Clearing table " << suffix;
    Client client(default_client_options(settings));
    client.Execute("truncate table IF EXISTS " + settings.name + "." + suffix);
  } catch (const std::exception &e) {
    LOG(ERROR) << "Error clearing database tables for DB " << settings.name
               << ": " << e.what() << ".\n"
               << "Please check your database and connection.";
    return -1;
  }

  return 0;
}

int32_t clear_raytracing_results(const dbs &settings) {
  int32_t ret = 0;
  if ((ret = clearTable(settings, "raypaths")) != 0) {
    return ret;
  }
  if ((ret = clearTable(settings, "cfrs")) != 0) {
    return ret;
  }
  if ((ret = clearTable(settings, "cirs")) != 0) {
    return ret;
  }

  return ret;
}

int32_t
clear_sim_results_from_db(const dbs &settings,
                          const std::vector<std::string> &tables_to_exclude) {
  // all tables, except db_info
  constexpr std::array tables{
      "raypaths",  "cirs",     "cfrs",  "rus",       "panels", "patterns",
      "time_info", "scenario", "world", "materials", "ues",    "scatterers"};

  for (const auto &t : tables) {
    // skip if table is in the exclusion list
    if (std::find(tables_to_exclude.cbegin(), tables_to_exclude.cend(), t) !=
        tables_to_exclude.cend()) {
      continue;
    }

    int32_t ret = 0;
    if ((ret = clearTable(settings, t)) != 0) {
      return ret;
    }
  }
  return 0;
}

int32_t insert_db_info(const dbs &settings, const std::vector<db_info> &di) {
  if (di.empty()) {
    return 0;
  }
  LOG(VERBOSE) << "Adding " << di.size() << " db info results to clickhouse DB";

  using Tuple = ColumnTupleT<ColumnString, ColumnString>;
  using Array = ColumnArrayT<Tuple>;
  using StringArray = ColumnArrayT<ColumnString>;

  auto scene_url = std::make_shared<ColumnString>();
  auto scene_timestamp = std::make_shared<ColumnString>();
  auto db_author = std::make_shared<ColumnString>();
  auto db_notes = std::make_shared<ColumnString>();
  auto db_timestamp = std::make_shared<ColumnString>();
  auto db_schemas_version = std::make_shared<ColumnString>();
  auto db_content = std::make_shared<ColumnString>();
  auto du_asset_path = std::make_shared<ColumnString>();
  auto ru_asset_path = std::make_shared<ColumnString>();
  auto ue_asset_path = std::make_shared<ColumnString>();
  auto vehicle_asset_path = std::make_shared<ColumnString>();
  auto material_asset_path = std::make_shared<ColumnString>();
  auto vegetation_asset_path =
      std::make_shared<ColumnArray>(std::make_shared<ColumnString>());
  auto vegetation_material_asset_path = std::make_shared<ColumnString>();
  auto opt_in_tables =
      std::make_shared<ColumnArray>(std::make_shared<ColumnString>());
  auto opt_in_tables_options =
      std::make_shared<Array>(std::make_shared<Tuple>(std::make_tuple(
          std::make_shared<ColumnString>(), std::make_shared<ColumnString>())));

  for (const auto &d : di) {
    scene_url->Append(d.scene_url);
    scene_timestamp->Append(d.scene_timestamp);
    db_author->Append(d.db_author);
    db_notes->Append(d.db_notes);
    db_timestamp->Append(d.db_timestamp);
    db_schemas_version->Append(d.db_schemas_version);
    db_content->Append(d.db_content);
    du_asset_path->Append(d.du_asset_path);
    ru_asset_path->Append(d.ru_asset_path);
    ue_asset_path->Append(d.ue_asset_path);
    vehicle_asset_path->Append(d.vehicle_asset_path);
    material_asset_path->Append(d.material_asset_path);

    auto vegetation_asset_path_column = std::make_shared<ColumnString>();
    for (const auto &path : d.vegetation_asset_path) {
      vegetation_asset_path_column->Append(path);
    }
    vegetation_asset_path->AppendAsColumn(vegetation_asset_path_column);

    vegetation_material_asset_path->Append(d.vegetation_material_asset_path);
    auto tables_column = std::make_shared<ColumnString>();
    for (const auto &table : d.opt_in_tables) {
      tables_column->Append(table);
    }
    opt_in_tables->AppendAsColumn(tables_column);

    auto options_column = std::make_shared<Tuple>(std::make_tuple(
        std::make_shared<ColumnString>(), std::make_shared<ColumnString>()));
    for (const auto &option : d.opt_in_tables_options) {
      options_column->Append(std::make_tuple(option.first, option.second));
    }
    opt_in_tables_options->AppendAsColumn(options_column);
  }

  Block block{};
  block.AppendColumn("scene_url", scene_url);
  block.AppendColumn("scene_timestamp", scene_timestamp);
  block.AppendColumn("db_author", db_author);
  block.AppendColumn("db_notes", db_notes);
  block.AppendColumn("db_timestamp", db_timestamp);
  block.AppendColumn("db_schemas_version", db_schemas_version);
  block.AppendColumn("db_content", db_content);
  block.AppendColumn("du_asset_path", du_asset_path);
  block.AppendColumn("ru_asset_path", ru_asset_path);
  block.AppendColumn("ue_asset_path", ue_asset_path);
  block.AppendColumn("vehicle_asset_path", vehicle_asset_path);
  block.AppendColumn("material_asset_path", material_asset_path);
  block.AppendColumn("vegetation_asset_path", vegetation_asset_path);
  block.AppendColumn("vegetation_material_asset_path",
                     vegetation_material_asset_path);
  block.AppendColumn("opt_in_tables", opt_in_tables);
  block.AppendColumn("opt_in_tables_options", opt_in_tables_options);

  return insert_with_retries(settings, "db_info", block);
}

std::vector<db_info> read_db_info(const dbs &settings) {
  std::vector<db_info> di{};
  const auto table_schema = get_table_schema(settings, "db_info");
  if (table_schema.empty()) {
    return {};
  }

  auto read_func = [&di, &table_schema](const Block &block) {
    const auto rows = block.GetRowCount();
    LOG(VERBOSE) << "db info result has " << rows << " rows selected";
    if (rows <= 0) {
      return;
    }
    di.reserve(rows);

    auto scene_url = block[table_schema.at("scene_url")]->As<ColumnString>();
    auto scene_timestamp =
        block[table_schema.at("scene_timestamp")]->As<ColumnString>();
    auto db_author = block[table_schema.at("db_author")]->As<ColumnString>();
    auto db_notes = block[table_schema.at("db_notes")]->As<ColumnString>();
    auto db_timestamp =
        block[table_schema.at("db_timestamp")]->As<ColumnString>();
    auto db_schemas_version =
        block[table_schema.at("db_schemas_version")]->As<ColumnString>();
    auto db_content = block[table_schema.at("db_content")]->As<ColumnString>();
    auto du_asset_path =
        block[table_schema.at("du_asset_path")]->As<ColumnString>();
    auto ru_asset_path =
        block[table_schema.at("ru_asset_path")]->As<ColumnString>();
    auto ue_asset_path =
        block[table_schema.at("ue_asset_path")]->As<ColumnString>();
    auto vehicle_asset_path =
        get_column<ColumnString>(table_schema, block, "vehicle_asset_path");
    auto material_asset_path =
        get_column<ColumnString>(table_schema, block, "material_asset_path");
    auto vegetation_asset_path =
        get_column<ColumnArray>(table_schema, block, "vegetation_asset_path");
    auto vegetation_material_asset_path = get_column<ColumnString>(
        table_schema, block, "vegetation_material_asset_path");
    auto opt_in_tables =
        block[table_schema.at("opt_in_tables")]->As<ColumnArray>();
    auto opt_in_tables_options =
        get_column<ColumnArray>(table_schema, block, "opt_in_tables_options");

    for (size_t r = 0; r < rows; r++) {
      db_info d{};
      d.scene_url = scene_url->At(r);
      d.scene_timestamp = scene_timestamp->At(r);
      d.db_author = db_author->At(r);
      d.db_notes = db_notes->At(r);
      d.db_timestamp = db_timestamp->At(r);
      d.db_schemas_version = db_schemas_version->At(r);
      d.db_content = db_content->At(r);
      d.du_asset_path = du_asset_path->At(r);
      d.ru_asset_path = ru_asset_path->At(r);
      d.ue_asset_path = ue_asset_path->At(r);
      if (vehicle_asset_path) {
        d.vehicle_asset_path = vehicle_asset_path->At(r);
      }
      if (material_asset_path) {
        d.material_asset_path = material_asset_path->At(r);
      }
      if (vegetation_asset_path) {
        auto veg_asset_path_column = vegetation_asset_path->GetAsColumn(r);
        for (size_t i = 0; i < veg_asset_path_column->Size(); ++i) {
          d.vegetation_asset_path.emplace_back(
              veg_asset_path_column->As<ColumnString>()->At(i));
        }
      }
      if (vegetation_material_asset_path) {
        d.vegetation_material_asset_path =
            vegetation_material_asset_path->At(r);
      }
      auto tables_col = opt_in_tables->GetAsColumn(r);
      d.opt_in_tables.reserve(tables_col->Size());
      for (size_t i = 0; i < tables_col->Size(); ++i) {
        d.opt_in_tables.emplace_back(tables_col->As<ColumnString>()->At(i));
      }

      if (opt_in_tables_options) {
        auto options_col = opt_in_tables_options->GetAsColumn(r);
        d.opt_in_tables_options.reserve(options_col->Size());
        // options_col is a tuple of two columns: first is the table name,
        // second is the option value
        for (size_t i = 0; i < options_col->Size(); ++i) {
          auto ct = options_col->As<ColumnTuple>();
          auto table_name = (*ct)[0]->AsStrict<ColumnString>()->At(i);
          auto table_option = (*ct)[1]->AsStrict<ColumnString>()->At(i);
          d.opt_in_tables_options.emplace_back(std::string(table_name),
                                               std::string(table_option));
        }
      }

      di.push_back(d);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "db_info");
  return di;
}

int32_t insert_time_info(const dbs &settings,
                         const std::vector<time_info> &ti) {
  if (ti.empty()) {
    return 0;
  }

  LOG(DEBUG) << "Adding " << ti.size() << " time info results to clickhouse DB";

  auto time = std::make_shared<ColumnUInt32>();
  auto batch = std::make_shared<ColumnUInt32>();
  auto slot = std::make_shared<ColumnUInt32>();
  auto symbol = std::make_shared<ColumnUInt32>();

  for (const auto &t : ti) {
    time->Append(t.time);
    batch->Append(t.batch);
    slot->Append(t.slot);
    symbol->Append(t.symbol);
  }

  Block block{};
  block.AppendColumn("time_idx", time);
  block.AppendColumn("batch_idx", batch);
  block.AppendColumn("slot_idx", slot);
  block.AppendColumn("symbol_idx", symbol);

  return insert_with_retries(settings, "time_info", block);
}

std::vector<time_info> read_time_info(const dbs &settings) {
  std::vector<time_info> ti{};
  auto read_func = [&ti](const Block &block) {
    const auto rows = block.GetRowCount();
    LOG(VERBOSE) << "time info result has " << rows << " rows selected";
    if (rows <= 0) {
      return;
    }

    ti.reserve(rows);

    auto time = block[0]->As<ColumnUInt32>();
    auto batch = block[1]->As<ColumnUInt32>();
    auto slot = block[2]->As<ColumnUInt32>();
    auto symbol = block[3]->As<ColumnUInt32>();

    for (size_t r = 0; r < rows; r++) {
      time_info t{};
      t.time = time->At(r);
      t.batch = batch->At(r);
      t.slot = slot->At(r);
      t.symbol = symbol->At(r);
      ti.push_back(t);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "time_info");

  return ti;
}

int32_t insert_materials(const dbs &settings,
                         const std::vector<material> &materials) {
  if (materials.empty()) {
    return 0;
  }

  LOG(DEBUG) << "Adding " << materials.size() << " materials to clickhouse DB";

  auto label = std::make_shared<ColumnString>();
  auto itu_r_p2040_a = std::make_shared<ColumnFloat64>();
  auto itu_r_p2040_b = std::make_shared<ColumnFloat64>();
  auto itu_r_p2040_c = std::make_shared<ColumnFloat64>();
  auto itu_r_p2040_d = std::make_shared<ColumnFloat64>();
  auto scattering_xpd = std::make_shared<ColumnFloat64>();
  auto rms_roughness = std::make_shared<ColumnFloat64>();
  auto scattering_coeff = std::make_shared<ColumnFloat64>();
  auto exponent_alpha_r = std::make_shared<ColumnInt32>();
  auto exponent_alpha_i = std::make_shared<ColumnInt32>();
  auto lambda_r = std::make_shared<ColumnFloat64>();
  auto thickness_m = std::make_shared<ColumnFloat64>();

  for (const auto &m : materials) {
    label->Append(m.label);
    itu_r_p2040_a->Append(m.itu_r_p2040_a);
    itu_r_p2040_b->Append(m.itu_r_p2040_b);
    itu_r_p2040_c->Append(m.itu_r_p2040_c);
    itu_r_p2040_d->Append(m.itu_r_p2040_d);
    scattering_xpd->Append(m.scattering_xpd);
    rms_roughness->Append(m.rms_roughness);
    scattering_coeff->Append(m.scattering_coeff);
    exponent_alpha_r->Append(m.exponent_alpha_r);
    exponent_alpha_i->Append(m.exponent_alpha_i);
    lambda_r->Append(m.lambda_r);
    thickness_m->Append(m.thickness_m);
  }

  Block block{};
  block.AppendColumn("label", label);
  block.AppendColumn("itu_r_p2040_a", itu_r_p2040_a);
  block.AppendColumn("itu_r_p2040_b", itu_r_p2040_b);
  block.AppendColumn("itu_r_p2040_c", itu_r_p2040_c);
  block.AppendColumn("itu_r_p2040_d", itu_r_p2040_d);
  block.AppendColumn("scattering_xpd", scattering_xpd);
  block.AppendColumn("rms_roughness", rms_roughness);
  block.AppendColumn("scattering_coeff", scattering_coeff);
  block.AppendColumn("exponent_alpha_r", exponent_alpha_r);
  block.AppendColumn("exponent_alpha_i", exponent_alpha_i);
  block.AppendColumn("lambda_r", lambda_r);
  block.AppendColumn("thickness_m", thickness_m);

  return insert_with_retries(settings, "materials", block);
}

std::vector<material> read_materials(const dbs &settings) {
  std::vector<material> mi{};
  auto read_func = [&mi](const Block &block) {
    const auto rows = block.GetRowCount();
    LOG(VERBOSE) << "materials result has " << rows << " rows selected";
    if (rows <= 0) {
      return;
    }

    mi.reserve(rows);

    auto label = block[0]->As<ColumnString>();
    auto itu_r_p2040_a = block[1]->As<ColumnFloat64>();
    auto itu_r_p2040_b = block[2]->As<ColumnFloat64>();
    auto itu_r_p2040_c = block[3]->As<ColumnFloat64>();
    auto itu_r_p2040_d = block[4]->As<ColumnFloat64>();
    auto scattering_xpd = block[5]->As<ColumnFloat64>();
    auto rms_roughness = block[6]->As<ColumnFloat64>();
    auto scattering_coeff = block[7]->As<ColumnFloat64>();
    auto exponent_alpha_r = block[8]->As<ColumnInt32>();
    auto exponent_alpha_i = block[9]->As<ColumnInt32>();
    auto lambda_r = block[10]->As<ColumnFloat64>();
    auto thickness_m = block[11]->As<ColumnFloat64>();

    for (size_t r = 0; r < rows; r++) {
      material m{};
      m.label = label->At(r);
      m.itu_r_p2040_a = itu_r_p2040_a->At(r);
      m.itu_r_p2040_b = itu_r_p2040_b->At(r);
      m.itu_r_p2040_c = itu_r_p2040_c->At(r);
      m.itu_r_p2040_d = itu_r_p2040_d->At(r);
      m.scattering_xpd = scattering_xpd->At(r);
      m.rms_roughness = rms_roughness->At(r);
      m.scattering_coeff = scattering_coeff->At(r);
      m.exponent_alpha_r = exponent_alpha_r->At(r);
      m.exponent_alpha_i = exponent_alpha_i->At(r);
      m.lambda_r = lambda_r->At(r);
      m.thickness_m = thickness_m->At(r);
      mi.push_back(m);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "materials");

  return mi;
}

int32_t insert_world(const dbs &settings, const std::vector<world> &world) {
  if (world.empty()) {
    return 0;
  }

  LOG(DEBUG) << "Adding " << world.size() << " world results to clickhouse DB";

  auto prim_path = std::make_shared<ColumnString>();
  auto material = std::make_shared<ColumnString>();
  auto is_rf_active = std::make_shared<ColumnUInt8>();  // Boolean
  auto is_rf_diffuse = std::make_shared<ColumnUInt8>(); // Boolean
  auto is_rf_diffraction = std::make_shared<ColumnUInt8>();
  auto is_rf_transmission = std::make_shared<ColumnUInt8>();

  for (const auto &w : world) {
    prim_path->Append(w.prim_path);
    material->Append(w.material);
    is_rf_active->Append(w.is_rf_active);
    is_rf_diffuse->Append(w.is_rf_diffuse);
    is_rf_diffraction->Append(w.is_rf_diffraction);
    is_rf_transmission->Append(w.is_rf_transmission);
  }

  Block block{};
  block.AppendColumn("prim_path", prim_path);
  block.AppendColumn("material", material);
  block.AppendColumn("is_rf_active", is_rf_active);
  block.AppendColumn("is_rf_diffuse", is_rf_diffuse);
  block.AppendColumn("is_rf_diffraction", is_rf_diffraction);
  block.AppendColumn("is_rf_transmission", is_rf_transmission);

  return insert_with_retries(settings, "world", block);
}

std::vector<world> read_world(const dbs &settings) {
  std::vector<world> wi{};
  auto read_func = [&wi](const Block &block) {
    const auto rows = block.GetRowCount();
    LOG(VERBOSE) << "world result has " << rows << " rows selected";
    if (rows <= 0) {
      return;
    }

    wi.reserve(rows);

    auto prim_path = block[0]->As<ColumnString>();
    auto material = block[1]->As<ColumnString>();
    auto is_rf_active = block[2]->As<ColumnUInt8>();
    auto is_rf_diffuse = block[3]->As<ColumnUInt8>();
    auto is_rf_diffraction = block[4]->As<ColumnUInt8>();
    auto is_rf_transmission = block[5]->As<ColumnUInt8>();

    for (size_t r = 0; r < rows; r++) {
      world w;
      w.prim_path = prim_path->At(r);
      w.material = material->At(r);
      w.is_rf_active = is_rf_active->At(r);
      w.is_rf_diffuse = is_rf_diffuse->At(r);
      w.is_rf_diffraction = is_rf_diffraction->At(r);
      w.is_rf_transmission = is_rf_transmission->At(r);

      wi.push_back(w);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "world");

  return wi;
}

int32_t insert_scenario(const dbs &settings,
                        const std::vector<scenario> &scenario) {
  if (scenario.empty()) {
    return 0;
  }

  LOG(DEBUG) << "Adding " << scenario.size()
             << " scenario results to clickhouse DB";

  auto default_ue_panel = std::make_shared<ColumnString>();
  auto default_ru_panel = std::make_shared<ColumnString>();
  auto num_emitted_rays_in_thousands = std::make_shared<ColumnInt32>();
  auto num_scene_interactions_per_ray = std::make_shared<ColumnInt32>();
  auto max_paths_per_ru_ue_pair = std::make_shared<ColumnUInt32>();
  auto ray_sparsity = std::make_shared<ColumnInt32>();
  auto num_batches = std::make_shared<ColumnInt32>();
  auto slots_per_batch = std::make_shared<ColumnInt32>();
  auto symbols_per_slot = std::make_shared<ColumnInt32>();
  auto duration = std::make_shared<ColumnFloat32>();
  auto interval = std::make_shared<ColumnFloat32>();
  auto enable_wideband_cfrs = std::make_shared<ColumnUInt8>(); // Boolean
  auto num_ues = std::make_shared<ColumnUInt32>();
  auto ue_height = std::make_shared<ColumnFloat32>();
  auto ue_min_speed = std::make_shared<ColumnFloat32>();
  auto ue_max_speed = std::make_shared<ColumnFloat32>();
  auto is_seeded = std::make_shared<ColumnUInt8>(); // Boolean
  auto seed = std::make_shared<ColumnUInt32>();
  auto diffuse_type = std::make_shared<ColumnEnum8>(
      Type::CreateEnum8({{"Lambertian", 0}, {"Directional", 1}}));
  auto rx_sphere_radius_m = std::make_shared<ColumnFloat32>();
  auto percentage_indoor_ues = std::make_shared<ColumnFloat32>();

  for (const auto &s : scenario) {
    default_ue_panel->Append(s.default_ue_panel);
    default_ru_panel->Append(s.default_ru_panel);
    num_emitted_rays_in_thousands->Append(s.num_emitted_rays_in_thousands);
    num_scene_interactions_per_ray->Append(s.num_scene_interactions_per_ray);
    max_paths_per_ru_ue_pair->Append(s.max_paths_per_ru_ue_pair);
    ray_sparsity->Append(s.ray_sparsity);
    num_batches->Append(s.num_batches);
    slots_per_batch->Append(s.slots_per_batch);
    symbols_per_slot->Append(s.symbols_per_slot);
    duration->Append(s.duration);
    interval->Append(s.interval);
    enable_wideband_cfrs->Append(s.enable_wideband_cfrs);
    num_ues->Append(s.num_ues);
    ue_height->Append(s.ue_height);
    ue_min_speed->Append(s.ue_min_speed);
    ue_max_speed->Append(s.ue_max_speed);
    is_seeded->Append(s.is_seeded);
    seed->Append(s.seed);
    diffuse_type->Append(s.diffuse_type);
    rx_sphere_radius_m->Append(s.rx_sphere_radius_m);
    percentage_indoor_ues->Append(s.percentage_indoor_ues);
  }

  Block block{};
  block.AppendColumn("default_ue_panel", default_ue_panel);
  block.AppendColumn("default_ru_panel", default_ru_panel);
  block.AppendColumn("num_emitted_rays_in_thousands",
                     num_emitted_rays_in_thousands);
  block.AppendColumn("num_scene_interactions_per_ray",
                     num_scene_interactions_per_ray);
  block.AppendColumn("max_paths_per_ru_ue_pair", max_paths_per_ru_ue_pair);
  block.AppendColumn("ray_sparsity", ray_sparsity);
  block.AppendColumn("num_batches", num_batches);
  block.AppendColumn("slots_per_batch", slots_per_batch);
  block.AppendColumn("symbols_per_slot", symbols_per_slot);
  block.AppendColumn("duration", duration);
  block.AppendColumn("interval", interval);
  block.AppendColumn("enable_wideband_cfrs", enable_wideband_cfrs);
  block.AppendColumn("num_ues", num_ues);
  block.AppendColumn("ue_height", ue_height);
  block.AppendColumn("ue_min_speed", ue_min_speed);
  block.AppendColumn("ue_max_speed", ue_max_speed);
  block.AppendColumn("is_seeded", is_seeded);
  block.AppendColumn("seed", seed);
  block.AppendColumn("diffuse_type", diffuse_type);
  block.AppendColumn("rx_sphere_radius_m", rx_sphere_radius_m);
  block.AppendColumn("percentage_indoor_ues", percentage_indoor_ues);

  return insert_with_retries(settings, "scenario", block);
}

std::vector<scenario> read_scenario(const dbs &settings) {
  std::vector<scenario> si{};
  auto read_func = [&si](const Block &block) {
    const auto rows = block.GetRowCount();
    LOG(VERBOSE) << "world result has " << rows << " rows selected";
    if (rows <= 0) {
      return;
    }

    si.reserve(rows);

    auto default_ue_panel = block[0]->As<ColumnString>();
    auto default_ru_panel = block[1]->As<ColumnString>();
    auto num_emitted_rays_in_thousands = block[2]->As<ColumnInt32>();
    auto num_scene_interactions_per_ray = block[3]->As<ColumnInt32>();
    auto max_paths_per_ru_ue_pair = block[4]->As<ColumnUInt32>();
    auto ray_sparsity = block[5]->As<ColumnInt32>();
    auto num_batches = block[6]->As<ColumnInt32>();
    auto slots_per_batch = block[7]->As<ColumnInt32>();
    auto symbols_per_slot = block[8]->As<ColumnInt32>();
    auto duration = block[9]->As<ColumnFloat32>();
    auto interval = block[10]->As<ColumnFloat32>();
    auto enable_wideband_cfrs = block[11]->As<ColumnUInt8>(); // Boolean
    auto num_ues = block[12]->As<ColumnUInt32>();
    auto ue_height = block[13]->As<ColumnFloat32>();
    auto ue_min_speed = block[14]->As<ColumnFloat32>();
    auto ue_max_speed = block[15]->As<ColumnFloat32>();
    auto is_seeded = block[16]->As<ColumnUInt8>(); // Boolean
    auto seed = block[17]->As<ColumnUInt32>();
    auto diffuse_type = block[18]->As<ColumnEnum8>();
    auto rx_sphere_radius_m = block[19]->As<ColumnFloat32>();
    auto percentage_indoor_ues = block[20]->As<ColumnFloat32>();

    for (size_t r = 0; r < rows; r++) {
      scenario s;
      s.default_ue_panel = default_ue_panel->At(r);
      s.default_ru_panel = default_ru_panel->At(r);
      s.num_emitted_rays_in_thousands = num_emitted_rays_in_thousands->At(r);
      s.num_scene_interactions_per_ray = num_scene_interactions_per_ray->At(r);
      s.diffuse_type =
          static_cast<emsolver::EM_DIFFUSE_TYPE>(diffuse_type->At(r));
      s.rx_sphere_radius_m = rx_sphere_radius_m->At(r);
      s.max_paths_per_ru_ue_pair = max_paths_per_ru_ue_pair->At(r);
      s.ray_sparsity = ray_sparsity->At(r);
      s.num_batches = num_batches->At(r);
      s.slots_per_batch = slots_per_batch->At(r);
      s.symbols_per_slot = symbols_per_slot->At(r);
      s.duration = duration->At(r);
      s.interval = interval->At(r);
      s.enable_wideband_cfrs = enable_wideband_cfrs->At(r);
      s.num_ues = num_ues->At(r);
      s.ue_height = ue_height->At(r);
      s.ue_min_speed = ue_min_speed->At(r);
      s.ue_max_speed = ue_max_speed->At(r);
      s.is_seeded = is_seeded->At(r);
      s.seed = seed->At(r);
      s.percentage_indoor_ues = percentage_indoor_ues->At(r);

      si.push_back(s);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "scenario");

  return si;
}

int32_t
insertScatterers(const dbs &settings,
                 const std::vector<aerial::sim::mm::scatterer> &scatterers,
                 const double scale) {
  if (scale == 0.0) {
    LOG(ERROR) << "Cannot insert UE into DB: scale must be > 0" << scale;
    return -1;
  }

  if (scatterers.empty()) {
    return 0;
  }

  Block block{};

  LOG(DEBUG) << "Adding " << scatterers.size()
             << " scatterers to clickhouse DB";

  using std::make_shared;
  using std::make_tuple;
  using Tuple = ColumnTupleT<ColumnFloat32, ColumnFloat32, ColumnFloat32>;

  auto ID = make_shared<ColumnUInt32>();
  auto is_indoor_mobility = make_shared<ColumnUInt8>(); // Boolean
  auto is_3d = make_shared<ColumnUInt8>();              // Boolean
  auto is_manual = make_shared<ColumnUInt8>();          // Boolean
  auto batch_indices = make_shared<ColumnArray>(make_shared<ColumnUInt32>());
  auto route_positions =
      make_shared<ColumnArray>(make_shared<ColumnArray>(make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()))));
  auto route_orientations =
      make_shared<ColumnArray>(make_shared<ColumnArray>(make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()))));
  auto route_speeds = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));
  auto route_times = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));

  for (const auto &s : scatterers) {
    ID->Append(s.sID);
    is_indoor_mobility->Append(s.is_indoor_mobility);
    is_3d->Append(s.is_3d);
    is_manual->Append(s.is_manual);
    auto s_batch_indices = make_shared<ColumnUInt32>();
    auto s_route_positions = make_shared<ColumnArray>(make_shared<Tuple>(
        make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                   make_shared<ColumnFloat32>())));
    auto s_route_orientations = make_shared<ColumnArray>(make_shared<Tuple>(
        make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                   make_shared<ColumnFloat32>())));
    auto s_route_speeds =
        make_shared<ColumnArray>(make_shared<ColumnFloat32>());
    auto s_route_times = make_shared<ColumnArray>(make_shared<ColumnFloat32>());

    const auto b_indices = s.batch_indices();
    for (const auto &b : b_indices) {
      s_batch_indices->Append(b);

      auto b_route_positions = make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()));
      auto b_route_orientations = make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()));
      auto b_route_speeds = make_shared<ColumnFloat32>();
      auto b_route_times = make_shared<ColumnFloat32>();

      for (const auto &smp : s.batch_samples[b]) {
        b_route_positions->Append(
            make_tuple(smp.point.x, smp.point.y, smp.point.z));
        b_route_orientations->Append(make_tuple(
            smp.orientation.x, smp.orientation.y, smp.orientation.z));
        b_route_speeds->Append(smp.speed_mps / scale);
        b_route_times->Append(smp.time);
      }

      s_route_positions->AppendAsColumn(b_route_positions);
      s_route_orientations->AppendAsColumn(b_route_orientations);
      s_route_speeds->AppendAsColumn(b_route_speeds);
      s_route_times->AppendAsColumn(b_route_times);
    }

    batch_indices->AppendAsColumn(s_batch_indices);
    route_positions->AppendAsColumn(s_route_positions);
    route_orientations->AppendAsColumn(s_route_orientations);
    route_speeds->AppendAsColumn(s_route_speeds);
    route_times->AppendAsColumn(s_route_times);
  }

  block.AppendColumn("ID", ID);
  block.AppendColumn("is_indoor_mobility", is_indoor_mobility);
  block.AppendColumn("is_3d", is_3d);
  block.AppendColumn("is_manual", is_manual);
  block.AppendColumn("batch_indices", batch_indices);
  block.AppendColumn("route_positions", route_positions);
  block.AppendColumn("route_orientations", route_orientations);
  block.AppendColumn("route_speeds", route_speeds);
  block.AppendColumn("route_times", route_times);

  return insert_with_retries(settings, "scatterers", block);
}

std::vector<aerial::sim::mm::scatterer> readScatterers(const dbs &settings,
                                                       const double scale) {
  using aerial::sim::mm::sample;
  using aerial::sim::mm::scatterer;

  std::vector<scatterer> scatterers;
  auto read_func = [&scatterers, scale](const Block &block) {
    auto rows = block.GetRowCount();
    LOG(DEBUG) << "scatterers: " << rows << " rows selected";

    if (rows <= 0) {
      return;
    }

    scatterers.reserve(rows);

    auto ID = block[0]->As<ColumnUInt32>();
    auto is_indoor_mobility = block[1]->As<ColumnUInt8>(); // Boolean
    auto is_3d = block[2]->As<ColumnUInt8>();              // Boolean
    auto is_manual = block[3]->As<ColumnUInt8>();          // Boolean
    auto batch_indices = block[4]->As<ColumnArray>();
    auto route_positions = block[5]->As<ColumnArray>();
    auto route_orientations = block[6]->As<ColumnArray>();
    auto route_speed = block[7]->As<ColumnArray>();
    auto route_time = block[8]->As<ColumnArray>();
    for (int c = 0; c < rows; ++c) {

      const bool indoor = is_indoor_mobility->At(c);
      const bool is3d = is_3d->At(c);
      const bool manual = is_manual->At(c);
      scatterer scatterer(ID->At(c), indoor, is3d, manual);

      // route
      auto route_speed_row = route_speed->GetAsColumn(c);
      for (size_t b = 0; b < route_speed_row->Size(); ++b) {
        scatterer.batch_samples.emplace_back(std::vector<sample>());
        auto route_speed_batch =
            route_speed_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < route_speed_batch->Size(); ++i) {
          scatterer.batch_samples.at(b).emplace_back(sample{});
          scatterer.batch_samples.at(b).at(i).speed_mps =
              scale * route_speed_batch->As<ColumnFloat32>()->At(i);
        }
      }

      auto route_time_row = route_time->GetAsColumn(c);
      for (size_t b = 0; b < route_time_row->Size(); ++b) {
        auto route_time_batch =
            route_time_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < route_time_batch->Size(); ++i) {
          scatterer.batch_samples.at(b).at(i).time =
              route_time_batch->As<ColumnFloat32>()->At(i);
        }
      }

      auto route_positions_row = route_positions->GetAsColumn(c);
      for (size_t b = 0; b < route_positions_row->Size(); ++b) {
        auto route_positions_batch =
            route_positions_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < route_positions_batch->Size(); ++i) {
          auto ct = route_positions_batch->As<ColumnTuple>();
          auto x = (*ct)[0]->AsStrict<ColumnFloat32>()->At(i);
          auto y = (*ct)[1]->AsStrict<ColumnFloat32>()->At(i);
          auto z = (*ct)[2]->AsStrict<ColumnFloat32>()->At(i);
          scatterer.batch_samples.at(b).at(i).point = make_float3(x, y, z);
        }
      }

      auto route_orientations_row = route_orientations->GetAsColumn(c);
      for (size_t b = 0; b < route_orientations_row->Size(); ++b) {
        auto route_orientations_batch =
            route_orientations_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < route_orientations_batch->Size(); ++i) {
          auto ct = route_orientations_batch->As<ColumnTuple>();
          auto x = (*ct)[0]->AsStrict<ColumnFloat32>()->At(i);
          auto y = (*ct)[1]->AsStrict<ColumnFloat32>()->At(i);
          auto z = (*ct)[2]->AsStrict<ColumnFloat32>()->At(i);
          scatterer.batch_samples.at(b).at(i).orientation =
              make_float3(x, y, z);
        }
      }

      scatterers.push_back(scatterer);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "scatterers");
  LOG(DEBUG) << "DB found " << scatterers.size() << " Scatterers";

  return scatterers;
}

int32_t insertUEs(const dbs &settings,
                  const std::vector<aerial::sim::mm::user> &users,
                  const double scale) {
  if (scale == 0.0) {
    LOG(ERROR) << "Cannot insert UE into DB: scale must be > 0" << scale;
    return -1;
  }

  Block block{};

  LOG(DEBUG) << "Adding " << users.size() << " users to clickhouse DB";

  using std::make_shared;
  using std::make_tuple;
  using Tuple = ColumnTupleT<ColumnFloat32, ColumnFloat32, ColumnFloat32>;

  auto ID = make_shared<ColumnUInt32>();
  auto is_manual = make_shared<ColumnUInt8>();          // Boolean
  auto is_manual_mobility = make_shared<ColumnUInt8>(); // Boolean
  auto is_indoor_mobility = make_shared<ColumnUInt8>(); // Boolean
  auto radiated_power = make_shared<ColumnFloat32>();
  auto height = make_shared<ColumnFloat32>();
  auto mech_tilt = make_shared<ColumnFloat32>();
  auto panel = make_shared<ColumnArray>(make_shared<ColumnUInt32>());
  auto batch_indices = make_shared<ColumnArray>(make_shared<ColumnUInt32>());
  auto waypoint_ids = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnUInt32>()));
  auto waypoint_points =
      make_shared<ColumnArray>(make_shared<ColumnArray>(make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()))));
  auto waypoint_stops = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));
  auto waypoint_speeds = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));
  auto trajectory_ids = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnUInt32>()));
  auto trajectory_points =
      make_shared<ColumnArray>(make_shared<ColumnArray>(make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()))));
  auto trajectory_stops = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));
  auto trajectory_speeds = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));
  auto route_positions =
      make_shared<ColumnArray>(make_shared<ColumnArray>(make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()))));
  auto route_orientations =
      make_shared<ColumnArray>(make_shared<ColumnArray>(make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()))));
  auto route_speed = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));
  auto route_time = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));

  for (const auto &u : users) {
    ID->Append(u.uID);
    is_manual->Append(u.is_manual);
    is_manual_mobility->Append(u.is_manual_mobility);
    is_indoor_mobility->Append(u.is_indoor_mobility);
    radiated_power->Append(u.params.radiated_power_w);
    height->Append(u.params.height); // in m
    mech_tilt->Append(u.params.mech_tilt_degs);

    auto u_panel = make_shared<ColumnUInt32>();
    u_panel->Append(u.params.panel);

    auto u_batch_indices = make_shared<ColumnUInt32>();

    const auto b_indices = u.batch_indices();

    auto u_waypoint_ids = make_shared<ColumnArray>(make_shared<ColumnUInt32>());
    auto u_waypoint_points = make_shared<ColumnArray>(make_shared<Tuple>(
        make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                   make_shared<ColumnFloat32>())));
    auto u_waypoint_stops =
        make_shared<ColumnArray>(make_shared<ColumnFloat32>());
    auto u_waypoint_speeds =
        make_shared<ColumnArray>(make_shared<ColumnFloat32>());
    auto u_trajectory_ids =
        make_shared<ColumnArray>(make_shared<ColumnUInt32>());
    auto u_trajectory_points = make_shared<ColumnArray>(make_shared<Tuple>(
        make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                   make_shared<ColumnFloat32>())));
    auto u_trajectory_stops =
        make_shared<ColumnArray>(make_shared<ColumnFloat32>());
    auto u_trajectory_speeds =
        make_shared<ColumnArray>(make_shared<ColumnFloat32>());
    auto u_route_positions = make_shared<ColumnArray>(make_shared<Tuple>(
        make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                   make_shared<ColumnFloat32>())));
    auto u_route_orientations = make_shared<ColumnArray>(make_shared<Tuple>(
        make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                   make_shared<ColumnFloat32>())));
    auto u_route_speed = make_shared<ColumnArray>(make_shared<ColumnFloat32>());
    auto u_route_time = make_shared<ColumnArray>(make_shared<ColumnFloat32>());

    for (const auto &b : b_indices) {
      u_batch_indices->Append(b);

      auto b_waypoint_ids = make_shared<ColumnUInt32>();
      auto b_waypoint_points = make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()));
      auto b_waypoint_stops = make_shared<ColumnFloat32>();
      auto b_waypoint_speeds = make_shared<ColumnFloat32>();

      for (const auto &wp : u.batch_waypoints[b]) {
        b_waypoint_ids->Append(wp.ID);
        b_waypoint_points->Append(
            make_tuple(wp.point.x, wp.point.y, wp.point.z));
        b_waypoint_stops->Append(wp.stop_sec);
        b_waypoint_speeds->Append(wp.speed_mps / scale);
      }

      u_waypoint_ids->AppendAsColumn(b_waypoint_ids);
      u_waypoint_points->AppendAsColumn(b_waypoint_points);
      u_waypoint_stops->AppendAsColumn(b_waypoint_stops);
      u_waypoint_speeds->AppendAsColumn(b_waypoint_speeds);

      auto b_trajectory_ids = make_shared<ColumnUInt32>();
      auto b_trajectory_points = make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()));
      auto b_trajectory_stops = make_shared<ColumnFloat32>();
      auto b_trajectory_speeds = make_shared<ColumnFloat32>();

      for (const auto &wp : u.batch_trajectories[b]) {
        b_trajectory_ids->Append(wp.ID);
        b_trajectory_points->Append(
            make_tuple(wp.point.x, wp.point.y, wp.point.z));
        b_trajectory_stops->Append(wp.stop_sec);
        b_trajectory_speeds->Append(wp.speed_mps / scale);
      }

      u_trajectory_ids->AppendAsColumn(b_trajectory_ids);
      u_trajectory_points->AppendAsColumn(b_trajectory_points);
      u_trajectory_stops->AppendAsColumn(b_trajectory_stops);
      u_trajectory_speeds->AppendAsColumn(b_trajectory_speeds);

      auto b_route_positions = make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()));
      auto b_route_orientations = make_shared<Tuple>(
          make_tuple(make_shared<ColumnFloat32>(), make_shared<ColumnFloat32>(),
                     make_shared<ColumnFloat32>()));
      auto b_route_speed = make_shared<ColumnFloat32>();
      auto b_route_time = make_shared<ColumnFloat32>();

      for (const auto &s : u.batch_samples[b]) {
        b_route_positions->Append(make_tuple(s.point.x, s.point.y, s.point.z));
        b_route_orientations->Append(
            make_tuple(s.orientation.x, s.orientation.y, s.orientation.z));
        b_route_time->Append(s.time);
        b_route_speed->Append(s.speed_mps / scale);
      }

      u_route_positions->AppendAsColumn(b_route_positions);
      u_route_orientations->AppendAsColumn(b_route_orientations);
      u_route_time->AppendAsColumn(b_route_time);
      u_route_speed->AppendAsColumn(b_route_speed);
    }

    panel->AppendAsColumn(u_panel);

    batch_indices->AppendAsColumn(u_batch_indices);

    waypoint_ids->AppendAsColumn(u_waypoint_ids);
    waypoint_points->AppendAsColumn(u_waypoint_points);
    waypoint_stops->AppendAsColumn(u_waypoint_stops);
    waypoint_speeds->AppendAsColumn(u_waypoint_speeds);

    trajectory_ids->AppendAsColumn(u_trajectory_ids);
    trajectory_points->AppendAsColumn(u_trajectory_points);
    trajectory_stops->AppendAsColumn(u_trajectory_stops);
    trajectory_speeds->AppendAsColumn(u_trajectory_speeds);

    route_positions->AppendAsColumn(u_route_positions);
    route_orientations->AppendAsColumn(u_route_orientations);
    route_time->AppendAsColumn(u_route_time);
    route_speed->AppendAsColumn(u_route_speed);
  }

  block.AppendColumn("ID", ID);
  block.AppendColumn("is_manual", is_manual);
  block.AppendColumn("is_manual_mobility", is_manual_mobility);
  block.AppendColumn("is_indoor_mobility", is_indoor_mobility);
  block.AppendColumn("radiated_power", radiated_power);
  block.AppendColumn("height", height);
  block.AppendColumn("mech_tilt", mech_tilt);
  block.AppendColumn("panel", panel);
  block.AppendColumn("batch_indices", batch_indices);
  block.AppendColumn("waypoint_ids", waypoint_ids);
  block.AppendColumn("waypoint_points", waypoint_points);
  block.AppendColumn("waypoint_stops", waypoint_stops);
  block.AppendColumn("waypoint_speeds", waypoint_speeds);
  block.AppendColumn("trajectory_ids", trajectory_ids);
  block.AppendColumn("trajectory_points", trajectory_points);
  block.AppendColumn("trajectory_stops", trajectory_stops);
  block.AppendColumn("trajectory_speeds", trajectory_speeds);
  block.AppendColumn("route_positions", route_positions);
  block.AppendColumn("route_orientations", route_orientations);
  block.AppendColumn("route_speeds", route_speed);
  block.AppendColumn("route_times", route_time);

  return insert_with_retries(settings, "ues", block);
}

std::vector<aerial::sim::mm::user> readUEs(const dbs &settings,
                                           const double scale) {
  using aerial::sim::mm::sample;
  using aerial::sim::mm::user;
  using aerial::sim::mm::user_equipment;
  using aerial::sim::mm::waypoint;

  std::vector<user> ues;
  auto read_func = [&ues, scale](const Block &block) {
    auto rows = block.GetRowCount();
    LOG(DEBUG) << "ues: " << rows << " rows selected";

    if (rows <= 0) {
      return;
    }

    ues.reserve(rows);

    const named_columns cols(block, "ues");
    auto ID = cols.get<ColumnUInt32>("ID");
    auto is_manual = cols.get<ColumnUInt8>("is_manual"); // Boolean
    auto is_manual_mobility =
        cols.get<ColumnUInt8>("is_manual_mobility"); // Boolean
    auto radiated_power = cols.get<ColumnFloat32>("radiated_power");
    auto height = cols.get<ColumnFloat32>("height");
    auto mech_tilt = cols.get<ColumnFloat32>("mech_tilt");
    auto panel = cols.get<ColumnArray>("panel");
    auto batch_indices = cols.get<ColumnArray>("batch_indices");
    auto waypoint_ids = cols.get<ColumnArray>("waypoint_ids");
    auto waypoint_points = cols.get<ColumnArray>("waypoint_points");
    auto waypoint_stops = cols.get<ColumnArray>("waypoint_stops");
    auto waypoint_speeds = cols.get<ColumnArray>("waypoint_speeds");
    auto trajectory_ids = cols.get<ColumnArray>("trajectory_ids");
    auto trajectory_points = cols.get<ColumnArray>("trajectory_points");
    auto trajectory_stops = cols.get<ColumnArray>("trajectory_stops");
    auto trajectory_speeds = cols.get<ColumnArray>("trajectory_speeds");
    auto route_positions = cols.get<ColumnArray>("route_positions");
    auto route_orientations = cols.get<ColumnArray>("route_orientations");
    auto route_speed = cols.get<ColumnArray>("route_speeds");
    auto route_time = cols.get<ColumnArray>("route_times");
    auto is_indoor_mobility =
        cols.get<ColumnUInt8>("is_indoor_mobility"); // Boolean

    for (int c = 0; c < rows; ++c) {

      // manual and user equipment
      const bool manual = is_manual->At(c);
      const bool manual_mobility = is_manual_mobility->At(c);
      const bool indoor = is_indoor_mobility->At(c);
      user ue(manual, manual_mobility, indoor);
      ue.uID = ID->At(c);

      user_equipment params{};
      params.radiated_power_w = radiated_power->At(c);
      params.height = height->At(c); // in m
      params.mech_tilt_degs = mech_tilt->At(c);

      auto panel_row = panel->GetAsColumn(c);
      // for now read first panel
      if (panel_row->Size() > 0) {
        params.panel = panel_row->As<ColumnUInt32>()->At(0);
      }
      ue.deploy(params);

      // waypoints
      auto waypoint_ids_row = waypoint_ids->GetAsColumn(c);
      for (size_t b = 0; b < waypoint_ids_row->Size(); ++b) {
        if (b > 0) { // first batch waypoint is added in user constructor
          ue.batch_waypoints.emplace_back(std::vector<waypoint>());
        }
        auto waypoint_ids_batch =
            waypoint_ids_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < waypoint_ids_batch->Size(); ++i) {
          ue.batch_waypoints.at(b).emplace_back(waypoint{});
          ue.batch_waypoints.at(b).at(i).ID =
              waypoint_ids_batch->As<ColumnUInt32>()->At(i);
        }
      }

      auto waypoint_speeds_row = waypoint_speeds->GetAsColumn(c);
      for (size_t b = 0; b < waypoint_speeds_row->Size(); ++b) {
        auto waypoint_speeds_batch =
            waypoint_speeds_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < waypoint_speeds_batch->Size(); ++i) {
          ue.batch_waypoints.at(b).at(i).speed_mps =
              scale * waypoint_speeds_batch->As<ColumnFloat32>()->At(i);
        }
      }
      auto waypoint_stops_row = waypoint_stops->GetAsColumn(c);
      for (size_t b = 0; b < waypoint_stops_row->Size(); ++b) {
        auto waypoint_stops_batch =
            waypoint_stops_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < waypoint_stops_batch->Size(); ++i) {
          ue.batch_waypoints.at(b).at(i).stop_sec =
              waypoint_stops_batch->As<ColumnFloat32>()->At(i);
        }
      }

      auto waypoint_points_row = waypoint_points->GetAsColumn(c);
      for (size_t b = 0; b < waypoint_points_row->Size(); ++b) {
        auto waypoint_points_batch =
            waypoint_points_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < waypoint_points_batch->Size(); ++i) {
          auto ct = waypoint_points_batch->As<ColumnTuple>();
          auto x = (*ct)[0]->AsStrict<ColumnFloat32>()->At(i);
          auto y = (*ct)[1]->AsStrict<ColumnFloat32>()->At(i);
          auto z = (*ct)[2]->AsStrict<ColumnFloat32>()->At(i);
          ue.batch_waypoints.at(b).at(i).point = make_float3(x, y, z);
        }
      }

      // trajectory
      auto trajectory_ids_row = trajectory_ids->GetAsColumn(c);
      for (size_t b = 0; b < trajectory_ids_row->Size(); ++b) {
        ue.batch_trajectories.emplace_back(std::vector<waypoint>());
        auto trajectory_ids_batch =
            trajectory_ids_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < trajectory_ids_batch->Size(); ++i) {
          ue.batch_trajectories.at(b).emplace_back(waypoint{});
          ue.batch_trajectories.at(b).at(i).ID =
              trajectory_ids_batch->As<ColumnUInt32>()->At(i);
        }
      }

      auto trajectory_speeds_row = trajectory_speeds->GetAsColumn(c);
      for (size_t b = 0; b < trajectory_speeds_row->Size(); ++b) {
        auto trajectory_speeds_batch =
            trajectory_speeds_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < trajectory_speeds_batch->Size(); ++i) {
          ue.batch_trajectories.at(b).at(i).speed_mps =
              scale * trajectory_speeds_batch->As<ColumnFloat32>()->At(i);
        }
      }

      auto trajectory_stops_row = trajectory_stops->GetAsColumn(c);
      for (size_t b = 0; b < trajectory_stops_row->Size(); ++b) {
        auto trajectory_stops_batch =
            trajectory_stops_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < trajectory_stops_batch->Size(); ++i) {
          ue.batch_trajectories.at(b).at(i).stop_sec =
              trajectory_stops_batch->As<ColumnFloat32>()->At(i);
        }
      }

      auto trajectory_points_row = trajectory_points->GetAsColumn(c);
      for (size_t b = 0; b < trajectory_points_row->Size(); ++b) {
        auto trajectory_points_batch =
            trajectory_points_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < trajectory_points_batch->Size(); ++i) {
          auto ct = trajectory_points_batch->As<ColumnTuple>();
          auto x = (*ct)[0]->AsStrict<ColumnFloat32>()->At(i);
          auto y = (*ct)[1]->AsStrict<ColumnFloat32>()->At(i);
          auto z = (*ct)[2]->AsStrict<ColumnFloat32>()->At(i);
          ue.batch_trajectories.at(b).at(i).point = make_float3(x, y, z);
        }
      }

      // route
      auto route_speed_row = route_speed->GetAsColumn(c);
      for (size_t b = 0; b < route_speed_row->Size(); ++b) {
        ue.batch_samples.emplace_back(std::vector<sample>());
        auto route_speed_batch =
            route_speed_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < route_speed_batch->Size(); ++i) {
          ue.batch_samples.at(b).emplace_back(sample{});
          ue.batch_samples.at(b).at(i).speed_mps =
              scale * route_speed_batch->As<ColumnFloat32>()->At(i);
        }
      }

      auto route_time_row = route_time->GetAsColumn(c);
      for (size_t b = 0; b < route_time_row->Size(); ++b) {
        auto route_time_batch =
            route_time_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < route_time_batch->Size(); ++i) {
          ue.batch_samples.at(b).at(i).time =
              route_time_batch->As<ColumnFloat32>()->At(i);
        }
      }

      auto route_positions_row = route_positions->GetAsColumn(c);
      for (size_t b = 0; b < route_positions_row->Size(); ++b) {
        auto route_positions_batch =
            route_positions_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < route_positions_batch->Size(); ++i) {
          auto ct = route_positions_batch->As<ColumnTuple>();
          auto x = (*ct)[0]->AsStrict<ColumnFloat32>()->At(i);
          auto y = (*ct)[1]->AsStrict<ColumnFloat32>()->At(i);
          auto z = (*ct)[2]->AsStrict<ColumnFloat32>()->At(i);
          ue.batch_samples.at(b).at(i).point = make_float3(x, y, z);
        }
      }

      auto route_orientations_row = route_orientations->GetAsColumn(c);
      for (size_t b = 0; b < route_orientations_row->Size(); ++b) {
        auto route_orientations_batch =
            route_orientations_row->As<ColumnArray>()->GetAsColumn(b);
        for (size_t i = 0; i < route_orientations_batch->Size(); ++i) {
          auto ct = route_orientations_batch->As<ColumnTuple>();
          auto x = (*ct)[0]->AsStrict<ColumnFloat32>()->At(i);
          auto y = (*ct)[1]->AsStrict<ColumnFloat32>()->At(i);
          auto z = (*ct)[2]->AsStrict<ColumnFloat32>()->At(i);
          ue.batch_samples.at(b).at(i).orientation = make_float3(x, y, z);
        }
      }

      ues.push_back(ue);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "ues");
  LOG(DEBUG) << "DB found " << ues.size() << " UEs";

  return ues;
}

int32_t insertRaypaths(const dbs &settings,
                       const std::vector<emsolver::RayPath> &rays,
                       const int time_idx,
                       const bool insert_only_first_antenna_pair,
                       const bool insert_only_centre_records) {
  const auto build_start = std::chrono::steady_clock::now();
  Block block{};

  auto time_id = std::make_shared<ColumnUInt32>();
  auto ru_id = std::make_shared<ColumnUInt32>();
  auto ue_id = std::make_shared<ColumnUInt32>();

  using Tuple2 = ColumnTupleT<ColumnUInt32, ColumnUInt32>;
  auto ru_ant_el = std::make_shared<Tuple2>(std::make_tuple(
      std::make_shared<ColumnUInt32>(), std::make_shared<ColumnUInt32>()));
  auto ue_ant_el = std::make_shared<Tuple2>(std::make_tuple(
      std::make_shared<ColumnUInt32>(), std::make_shared<ColumnUInt32>()));

  using Tuple = ColumnTupleT<ColumnFloat32, ColumnFloat32, ColumnFloat32>;
  using Array = ColumnArrayT<Tuple>;
  // The interaction-type enum is one type object shared by every record; the
  // per-record columns of the old build are replaced by direct appends into
  // the array columns (same values, same order, same offsets).
  const auto interaction_type =
      Type::CreateEnum8({{"emission", 0},
                         {"reflection", 1},
                         {"diffraction", 2},
                         {"diffuse", 3},
                         {"reception", 4},
                         {"transmission", 5},
                         {"diffuse_vegetation", 6},
                         {"transmission_vegetation_in", 7},
                         {"transmission_vegetation_out", 8}});
  auto interaction_types = std::make_shared<ColumnArrayT<ColumnEnum8>>(
      std::make_shared<ColumnEnum8>(interaction_type));
  auto points = std::make_shared<Array>(std::make_shared<Tuple>(std::make_tuple(
      std::make_shared<ColumnFloat32>(), std::make_shared<ColumnFloat32>(),
      std::make_shared<ColumnFloat32>())));
  auto normals =
      std::make_shared<Array>(std::make_shared<Tuple>(std::make_tuple(
          std::make_shared<ColumnFloat32>(), std::make_shared<ColumnFloat32>(),
          std::make_shared<ColumnFloat32>())));
  auto ampl_re = std::make_shared<ColumnArrayT<ColumnFloat32>>(
      std::make_shared<ColumnFloat32>());
  auto ampl_im = std::make_shared<ColumnArrayT<ColumnFloat32>>(
      std::make_shared<ColumnFloat32>());

  auto prim_ids = std::make_shared<ColumnArrayT<ColumnInt32>>(
      std::make_shared<ColumnInt32>());
  auto object_ids = std::make_shared<ColumnArrayT<ColumnInt32>>(
      std::make_shared<ColumnInt32>());
  auto vegetation_depths = std::make_shared<ColumnArrayT<ColumnFloat32>>(
      std::make_shared<ColumnFloat32>());

  std::vector<std::tuple<float, float, float>> row_xyz;
  std::vector<float> row_re;
  std::vector<float> row_im;
  size_t num_clamped = 0;

  // The table receives either the centre set or the expanded set, never
  // both: a centre row stands for the whole RU-UE pair and would double the
  // expanded rows it was derived from. An export without a single centre
  // record comes from a solver that does not carry the fast-mode centre set;
  // the centre selection then falls back to element pair (0, 0) of every
  // path -- still one row per path per RU-UE pair, with that pair's
  // amplitude -- and says so, rather than leaving the table empty.
  bool only_centre = insert_only_centre_records;
  bool only_first_pair = insert_only_first_antenna_pair;
  if (only_centre && !rays.empty() &&
      std::none_of(rays.begin(), rays.end(), is_centre_record)) {
    LOG(WARNING) << "insertRaypaths: the centre records were requested but "
                    "none of the "
                 << rays.size()
                 << " exported records is one (solver without the fast-mode "
                    "centre export); writing element pair (0, 0) of every "
                    "path instead, with that pair's amplitude";
    only_centre = false;
    only_first_pair = true;
  }
  for (const auto &r : rays) {
    const bool centre = is_centre_record(r);
    if (only_centre
            ? !centre
            : centre || (only_first_pair && !is_first_antenna_pair(r))) {
      continue;
    }

    time_id->Append(time_idx);
    ru_id->Append(r.tx_id);
    ue_id->Append(r.rx_id);
    // The element columns are unsigned; a centre row is written as element
    // pair (0, 0), the shape the "first" option produces, and stands for the
    // link's centroid ray rather than for that element pair's ray.
    const int tx_h = centre ? 0 : r.tx_ij[0];
    const int tx_v = centre ? 0 : r.tx_ij[1];
    const int rx_h = centre ? 0 : r.rx_ij[0];
    const int rx_v = centre ? 0 : r.rx_ij[1];
    ru_ant_el->Append(std::make_tuple(tx_h, tx_v)); // <h, v>
    ue_ant_el->Append(std::make_tuple(rx_h, rx_v)); // <h, v>

    // Every per-point array of a ray path has the same fixed length, so a
    // point count outside that range would read past the end of all of them.
    // The solver never produces one; a hand-built ray path can, and this
    // insert is reachable from Python.
    constexpr int max_num_points =
        static_cast<int>(std::extent_v<decltype(emsolver::RayPath::points)>);
    const int n = std::clamp(r.num_points, 0, max_num_points);
    num_clamped += static_cast<size_t>(n != r.num_points);

    interaction_types->Append(r.point_types, r.point_types + n);

    row_xyz.clear();
    for (int i = 0; i < n; i++) {
      const auto &p = r.points[i];
      row_xyz.emplace_back(p.x, p.y, p.z);
    }
    points->Append(row_xyz);

    row_xyz.clear();
    for (int i = 0; i < n; i++) {
      const auto &nrm = r.normals[i];
      row_xyz.emplace_back(nrm.x, nrm.y, nrm.z);
    }
    normals->Append(row_xyz);

    prim_ids->Append(r.prim_ids, r.prim_ids + n);
    object_ids->Append(r.object_ids, r.object_ids + n);
    vegetation_depths->Append(r.vegetation_depths, r.vegetation_depths + n);

    row_re.clear();
    row_im.clear();
    for (const auto &cir_val : r.cir_ampl) {
      row_re.push_back(cir_val.real());
      row_im.push_back(cir_val.imag());
    }
    ampl_re->Append(row_re);
    ampl_im->Append(row_im);
  }

  if (num_clamped > 0) {
    LOG(WARNING) << "insertRaypaths: " << num_clamped
                 << " ray path(s) carried a point count outside the range the "
                    "record holds; those rows were written with the points "
                    "that fit.";
  }

  block.AppendColumn("time_idx", time_id);
  block.AppendColumn("ru_id", ru_id);
  block.AppendColumn("ue_id", ue_id);
  block.AppendColumn("ru_ant_el", ru_ant_el);
  block.AppendColumn("ue_ant_el", ue_ant_el);
  block.AppendColumn("interaction_types", interaction_types);
  block.AppendColumn("points", points);
  block.AppendColumn("normals", normals);
  block.AppendColumn("ampl_re", ampl_re);
  block.AppendColumn("ampl_im", ampl_im);
  block.AppendColumn("prim_ids", prim_ids);
  block.AppendColumn("object_ids", object_ids);
  block.AppendColumn("vegetation_depths", vegetation_depths);

  const double build_ms = elapsed_ms(build_start);
  const auto insert_start = std::chrono::steady_clock::now();
  const int32_t ret = insert_with_retries(settings, "raypaths", block);
  log_insert_timing("insertRaypaths", block.GetRowCount(), build_ms,
                    elapsed_ms(insert_start));
  return ret;
}

int32_t insertCIRs(const dbs &settings,
                   const std::vector<emsolver::RayPath> &rays,
                   const std::vector<emsolver::TXInfo> &tx_info,
                   const std::vector<emsolver::RXInfo> &rx_info,
                   const std::vector<uint32_t> &tx_indices,
                   const std::vector<std::vector<uint32_t>> &rx_indices,
                   const bool use_only_first_antenna_pair, const int time_idx) {
  const auto build_start = std::chrono::steady_clock::now();
  Block block{};

  auto time_id = std::make_shared<ColumnUInt32>();
  auto ru_id = std::make_shared<ColumnUInt32>();
  auto ue_id = std::make_shared<ColumnUInt32>();

  using Tuple = ColumnTupleT<ColumnUInt32, ColumnUInt32, ColumnUInt32>;
  auto ru_ant_el = std::make_shared<Tuple>(std::make_tuple(
      std::make_shared<ColumnUInt32>(), std::make_shared<ColumnUInt32>(),
      std::make_shared<ColumnUInt32>()));
  auto ue_ant_el = std::make_shared<Tuple>(std::make_tuple(
      std::make_shared<ColumnUInt32>(), std::make_shared<ColumnUInt32>(),
      std::make_shared<ColumnUInt32>()));

  using FloatArray = ColumnArrayT<ColumnFloat32>;
  auto cir_re = std::make_shared<FloatArray>(std::make_shared<ColumnFloat32>());
  auto cir_im = std::make_shared<FloatArray>(std::make_shared<ColumnFloat32>());
  auto cir_delay =
      std::make_shared<FloatArray>(std::make_shared<ColumnFloat32>());

  // One pass over the records builds the cell index; every row below then
  // copies its taps straight out of its bucket, in record order, instead of
  // scanning the whole record vector once per row.
  const CirCellIndex cell_index(rays);
  std::vector<float> row_re;
  std::vector<float> row_im;
  std::vector<float> row_delay;

  const int num_txs = tx_indices.size();

  for (int tx_idx = 0; tx_idx < num_txs; tx_idx++) {
    const auto &txi = tx_info[tx_indices[tx_idx]];

    const int num_tx_ants =
        use_only_first_antenna_pair ? 1 : txi.loc_antenna.size();
    const int num_tx_loc_antenna_vert =
        use_only_first_antenna_pair ? 1 : txi.num_loc_antenna_vert;
    const int num_tx_pols = txi.dual_polarized_antenna ? 2 : 1;

    // All UEs of this RU are assumed to share the antenna configuration of
    // the first one (rx0): its antenna count, vertical count and polarization
    // define the rows emitted for every UE of the RU.
    const auto &rx0 = rx_info[rx_indices[tx_idx][0]];
    const int num_rxs = rx_indices[tx_idx].size();
    const int num_rx_ants =
        use_only_first_antenna_pair ? 1 : rx0.loc_antenna.size();
    const int num_rx_loc_antenna_vert =
        use_only_first_antenna_pair ? 1 : rx0.num_loc_antenna_vert;
    const int num_rx_pols = rx0.dual_polarized_antenna ? 2 : 1;

    for (int rx_idx = 0; rx_idx < num_rxs; rx_idx++) {
      const auto &rxi = rx_info[rx_indices[tx_idx][rx_idx]];

      for (int rx_ant_idx = 0; rx_ant_idx < num_rx_ants; rx_ant_idx++) {
        const int rx_i = rx_ant_idx / num_rx_loc_antenna_vert;
        const int rx_j = rx_ant_idx % num_rx_loc_antenna_vert;

        for (int tx_ant_idx = 0; tx_ant_idx < num_tx_ants; tx_ant_idx++) {
          const int tx_i = tx_ant_idx / num_tx_loc_antenna_vert;
          const int tx_j = tx_ant_idx % num_tx_loc_antenna_vert;

          const auto [rec_begin, rec_end] = cell_index.records(
              CirCellKey{txi.tx_ID, rxi.rx_ID, tx_i, tx_j, rx_i, rx_j});

          for (int rx_pol_idx = 0; rx_pol_idx < num_rx_pols; rx_pol_idx++) {
            for (int tx_pol_idx = 0; tx_pol_idx < num_tx_pols; tx_pol_idx++) {
              time_id->Append(time_idx);
              ru_id->Append(txi.tx_ID);
              ue_id->Append(rxi.rx_ID);
              ru_ant_el->Append(std::make_tuple(tx_i, tx_j, tx_pol_idx));
              ue_ant_el->Append(std::make_tuple(rx_i, rx_j, rx_pol_idx));

              const unsigned int cir_idx = rx_pol_idx * 2 + tx_pol_idx;

              row_re.clear();
              row_im.clear();
              row_delay.clear();
              for (auto rec = rec_begin; rec != rec_end; ++rec) {
                const auto &r = rays[*rec];
                row_re.push_back(r.cir_ampl[cir_idx].real());
                row_im.push_back(r.cir_ampl[cir_idx].imag());
                row_delay.push_back(r.cir_delay);
              }

              cir_re->Append(row_re);
              cir_im->Append(row_im);
              cir_delay->Append(row_delay);
            }
          }
        }
      }
    }
  }

  block.AppendColumn("time_idx", time_id);
  block.AppendColumn("ru_id", ru_id);
  block.AppendColumn("ue_id", ue_id);
  block.AppendColumn("ru_ant_el", ru_ant_el);
  block.AppendColumn("ue_ant_el", ue_ant_el);
  block.AppendColumn("cir_re", cir_re);
  block.AppendColumn("cir_im", cir_im);
  block.AppendColumn("cir_delay", cir_delay);

  const double build_ms = elapsed_ms(build_start);
  const auto insert_start = std::chrono::steady_clock::now();
  const int32_t ret = insert_with_retries(settings, "cirs", block);
  log_insert_timing("insertCIRs", block.GetRowCount(), build_ms,
                    elapsed_ms(insert_start));
  return ret;
}

std::vector<emsolver::RayPath> readRayPaths(const dbs &settings,
                                            const int time_idx) {
  std::vector<emsolver::RayPath> raypaths;

  auto read_func = [&raypaths](const Block &block) {
    auto rows = block.GetRowCount();
    LOG(DEBUG) << "raypaths: " << rows << " rows selected";

    if (rows <= 0) {
      return;
    }

    raypaths.reserve(rows);

    auto time_id = block[0]->As<ColumnUInt32>();
    auto ru_id = block[1]->As<ColumnUInt32>();
    auto ue_id = block[2]->As<ColumnUInt32>();
    auto ru_ant_el = block[3]->As<ColumnTuple>();
    auto ue_ant_el = block[4]->As<ColumnTuple>();
    auto point_types = block[5]->As<ColumnArray>();
    auto points = block[6]->As<ColumnArray>();
    auto normals = block[7]->As<ColumnArray>();
    auto ampl_re = block[8]->As<ColumnArray>();
    auto ampl_im = block[9]->As<ColumnArray>();
    auto prim_ids = block[10]->As<ColumnArray>();
    auto object_ids = block[11]->As<ColumnArray>();
    auto vegetation_depths = block[12]->As<ColumnArray>();

    for (int c = 0; c < rows; c++) {
      emsolver::RayPath rp{};
      rp.tx_id = ru_id->At(c);
      rp.rx_id = ue_id->At(c);

      for (int i = 0; i < std::size(rp.tx_ij); i++) {
        rp.tx_ij[i] = (*ru_ant_el)[i]->AsStrict<ColumnUInt32>()->At(c);
        rp.rx_ij[i] = (*ue_ant_el)[i]->AsStrict<ColumnUInt32>()->At(c);
      }

      auto point_types_col = point_types->GetAsColumn(c);
      for (size_t i = 0; i < point_types_col->Size(); ++i) {
        rp.point_types[i] =
            (emsolver::EM_INTERACT_TYPE)(*point_types_col->As<ColumnEnum8>())
                .At(i);
      }

      auto points_col = points->GetAsColumn(c);
      for (size_t i = 0; i < points_col->Size(); ++i) {
        auto ct = points_col->As<ColumnTuple>();
        auto x = (*ct)[0]->AsStrict<ColumnFloat32>()->At(i);
        auto y = (*ct)[1]->AsStrict<ColumnFloat32>()->At(i);
        auto z = (*ct)[2]->AsStrict<ColumnFloat32>()->At(i);
        rp.points[i] = make_float3(x, y, z);
      }

      auto normals_col = normals->GetAsColumn(c);
      for (size_t i = 0; i < normals_col->Size(); ++i) {
        auto ct = normals_col->As<ColumnTuple>();
        auto x = (*ct)[0]->AsStrict<ColumnFloat32>()->At(i);
        auto y = (*ct)[1]->AsStrict<ColumnFloat32>()->At(i);
        auto z = (*ct)[2]->AsStrict<ColumnFloat32>()->At(i);
        rp.normals[i] = make_float3(x, y, z);
      }

      auto prim_ids_col = prim_ids->GetAsColumn(c);
      for (size_t i = 0; i < prim_ids_col->Size(); ++i) {
        rp.prim_ids[i] = (*prim_ids_col->As<ColumnInt32>()).At(i);
      }

      auto object_ids_col = object_ids->GetAsColumn(c);
      for (size_t i = 0; i < object_ids_col->Size(); ++i) {
        rp.object_ids[i] = (*object_ids_col->As<ColumnInt32>()).At(i);
      }

      auto vegetation_depths_col = vegetation_depths->GetAsColumn(c);
      for (size_t i = 0; i < vegetation_depths_col->Size(); ++i) {
        rp.vegetation_depths[i] =
            (*vegetation_depths_col->As<ColumnFloat32>()).At(i);
      }

      auto ampl_re_col = ampl_re->GetAsColumn(c);
      auto ampl_im_col = ampl_im->GetAsColumn(c);

      for (int i = 0; i < std::size(rp.cir_ampl); i++) {
        rp.cir_ampl[i] =
            emsolver::d_complex(ampl_re_col->As<ColumnFloat32>()->At(i),
                                ampl_im_col->As<ColumnFloat32>()->At(i));
      }

      raypaths.push_back(rp);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "raypaths", time_idx);

  LOG(DEBUG) << "DB found " << raypaths.size() << " raypaths at time index "
             << time_idx;
  return raypaths;
}

std::vector<emsolver::RayPath> readCIRs(const dbs &settings,
                                        const int time_idx) {
  std::vector<emsolver::RayPath> raypaths;

  auto read_func = [&raypaths](const Block &block) {
    auto rows = block.GetRowCount();
    LOG(DEBUG) << "cirs: " << rows << " rows selected";

    if (rows <= 0) {
      return;
    }

    raypaths.reserve(rows);

    using Tuple = ColumnTupleT<ColumnUInt32, ColumnUInt32, ColumnUInt32>;

    auto time_id = block[0]->As<ColumnUInt32>();
    auto ru_id = block[1]->As<ColumnUInt32>();
    auto ue_id = block[2]->As<ColumnUInt32>();
    auto ru_ant_el = block[3]->As<ColumnTuple>();
    auto ue_ant_el = block[4]->As<ColumnTuple>();
    auto cir_re = block[5]->As<ColumnArray>();
    auto cir_im = block[6]->As<ColumnArray>();
    auto cir_delay = block[7]->As<ColumnArray>();

    for (int c = 0; c < rows; c++) {
      emsolver::RayPath rp{};
      rp.tx_id = ru_id->At(c);
      rp.rx_id = ue_id->At(c);

      auto tx_i = (*ru_ant_el)[0]->AsStrict<ColumnUInt32>()->At(c);
      auto tx_j = (*ru_ant_el)[1]->AsStrict<ColumnUInt32>()->At(c);
      auto tx_pol_idx = (*ru_ant_el)[2]->AsStrict<ColumnUInt32>()->At(c);

      auto rx_i = (*ue_ant_el)[0]->AsStrict<ColumnUInt32>()->At(c);
      auto rx_j = (*ue_ant_el)[1]->AsStrict<ColumnUInt32>()->At(c);
      auto rx_pol_idx = (*ue_ant_el)[2]->AsStrict<ColumnUInt32>()->At(c);

      rp.tx_ij[0] = tx_i;
      rp.tx_ij[1] = tx_j;
      rp.rx_ij[0] = rx_i;
      rp.rx_ij[1] = rx_j;

      unsigned int cir_idx = rx_pol_idx * 2 + tx_pol_idx;

      auto cir_re_col = cir_re->GetAsColumn(c);
      auto cir_im_col = cir_im->GetAsColumn(c);
      auto cir_delay_col = cir_delay->GetAsColumn(c);

      const auto re = cir_re_col->As<ColumnFloat32>()->At(0);
      const auto im = cir_im_col->As<ColumnFloat32>()->At(0);
      rp.cir_ampl[cir_idx] = emsolver::d_complex(re, im);
      rp.cir_delay = cir_delay_col->As<ColumnFloat32>()->At(0);

      raypaths.push_back(rp);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "cirs", time_idx);

  LOG(DEBUG) << "DB found " << raypaths.size() << " cirs at time index "
             << time_idx;
  return raypaths;
}

int32_t insertCFRs(const dbs &settings,
                   const std::vector<std::vector<emsolver::d_complex>> &CFRs,
                   const std::vector<emsolver::TXInfo> &tx_info,
                   const std::vector<emsolver::RXInfo> &rx_info,
                   const std::vector<uint32_t> &tx_indices,
                   const std::vector<std::vector<uint32_t>> &rx_indices,
                   const bool use_only_first_antenna_pair,
                   const int samples_per_slot,
                   const int time_idx_at_end_of_slot) {
  const auto build_start = std::chrono::steady_clock::now();
  Block block{};

  using std::make_shared;
  using std::make_tuple;

  auto time_id = make_shared<ColumnUInt32>();
  auto ru_id = make_shared<ColumnUInt32>();
  auto ue_id = make_shared<ColumnUInt32>();

  using Tuple = ColumnTupleT<ColumnUInt32, ColumnUInt32, ColumnUInt32>;
  auto ru_ant_el = make_shared<Tuple>(make_tuple(make_shared<ColumnUInt32>(),
                                                 make_shared<ColumnUInt32>(),
                                                 make_shared<ColumnUInt32>()));
  auto ue_ant_el = make_shared<Tuple>(make_tuple(make_shared<ColumnUInt32>(),
                                                 make_shared<ColumnUInt32>(),
                                                 make_shared<ColumnUInt32>()));

  auto cfr_re = make_shared<ColumnArray>(make_shared<ColumnFloat32>());
  auto cfr_im = make_shared<ColumnArray>(make_shared<ColumnFloat32>());

  const int num_txs = tx_indices.size();

  for (int tx_idx = 0; tx_idx < num_txs; tx_idx++) {
    const auto &txi = tx_info.at(tx_indices.at(tx_idx));
    if (tx_idx >= CFRs.size()) {
      LOG(DEBUG) << "Skipping CFR insert for tx_idx: " << tx_idx
                 << ".  No CFRs for this RU, possibly due to no UEs associated "
                    "with it.";
      continue;
    }

    const auto &CFRs_txi = CFRs.at(tx_idx);

    const int fft_size = txi.fft_size;

    const int num_tx_ants =
        use_only_first_antenna_pair ? 1 : txi.loc_antenna.size();
    const int num_tx_loc_antenna_vert =
        use_only_first_antenna_pair ? 1 : txi.num_loc_antenna_vert;
    const int num_tx_pols = txi.dual_polarized_antenna ? 2 : 1;

    // for now assume all UEs have the same antenna configurations
    auto rx0 = rx_info.at(rx_indices.at(tx_idx).at(0));
    const int num_rxs = rx_indices.at(tx_idx).size();
    const int num_rx_ants =
        use_only_first_antenna_pair ? 1 : rx0.loc_antenna.size();
    const int num_rx_loc_antenna_vert =
        use_only_first_antenna_pair ? 1 : rx0.num_loc_antenna_vert;
    const int num_rx_pols = rx0.dual_polarized_antenna ? 2 : 1;

    // (ue_size) x (symbol_size) x (fft_size) x (ue_panel_ant_size) x
    // (ue_panel_ant_pol_size) x (ru_panel_ant_size) x (ru_panel_ant_pol_size)
    const size_t num_CFRs_txi = CFRs.at(tx_idx).size();
    const size_t num_CFRs_per_rx = num_CFRs_txi / num_rxs;
    const size_t num_CFRs_per_symbol = num_CFRs_per_rx / samples_per_slot;
    const size_t num_CFRs_per_freq = num_CFRs_per_symbol / fft_size;
    const size_t num_CFRs_per_rx_ant = num_CFRs_per_freq / num_rx_ants;
    const size_t num_CFRs_per_rx_pol = num_CFRs_per_rx_ant / num_rx_pols;
    const size_t num_CFRs_per_tx_ant = num_CFRs_per_rx_pol / num_tx_ants;
    const size_t num_CFRs_per_tx_pol = num_CFRs_per_tx_ant / num_tx_pols; // = 1

    if (num_CFRs_per_tx_pol != 1) {
      LOG(ERROR) << "CFR results have wrong dimensions (cfrs_per_tx_pol="
                 << num_CFRs_per_tx_pol << " != 1)";
      return -1;
    }

    for (int rx_idx = 0; rx_idx < num_rxs; rx_idx++) {
      const auto &rxi = rx_info.at(rx_indices.at(tx_idx).at(rx_idx));
      const size_t rx_idx_offset = rx_idx * num_CFRs_per_rx;

      for (int symbol_idx = 0; symbol_idx < samples_per_slot; symbol_idx++) {
        const size_t symbol_idx_offset = symbol_idx * num_CFRs_per_symbol;

        for (int rx_ant_idx = 0; rx_ant_idx < num_rx_ants; rx_ant_idx++) {
          const size_t rx_ant_idx_offset = rx_ant_idx * num_CFRs_per_rx_ant;

          const int rx_i = rx_ant_idx / num_rx_loc_antenna_vert;
          const int rx_j = rx_ant_idx % num_rx_loc_antenna_vert;

          for (int rx_pol_idx = 0; rx_pol_idx < num_rx_pols; rx_pol_idx++) {
            const size_t rx_pol_idx_offset = rx_pol_idx * num_CFRs_per_rx_pol;

            for (int tx_ant_idx = 0; tx_ant_idx < num_tx_ants; tx_ant_idx++) {
              const size_t tx_ant_idx_offset = tx_ant_idx * num_CFRs_per_tx_ant;

              const int tx_i = tx_ant_idx / num_tx_loc_antenna_vert;
              const int tx_j = tx_ant_idx % num_tx_loc_antenna_vert;

              for (int tx_pol_idx = 0; tx_pol_idx < num_tx_pols; tx_pol_idx++) {
                auto cfr_re_inner = make_shared<ColumnFloat32>();
                auto cfr_im_inner = make_shared<ColumnFloat32>();

                time_id->Append(
                    time_idx_at_end_of_slot - samples_per_slot + 1 +
                    symbol_idx); // in case of 14 symbol mode, current sample
                                 // idx is the last of the slot

                ru_id->Append(txi.tx_ID);
                ue_id->Append(rxi.rx_ID);

                ru_ant_el->Append(make_tuple(tx_i, tx_j, tx_pol_idx));
                ue_ant_el->Append(make_tuple(rx_i, rx_j, rx_pol_idx));

                for (int f_idx = 0; f_idx < fft_size; f_idx++) {
                  const size_t f_idx_offset = f_idx * num_CFRs_per_freq;

                  // frequency response index
                  const size_t cfr_idx = rx_idx_offset + symbol_idx_offset +
                                         f_idx_offset + rx_ant_idx_offset +
                                         rx_pol_idx_offset + tx_ant_idx_offset +
                                         tx_pol_idx;

                  cfr_re_inner->Append(CFRs_txi[cfr_idx].real());
                  cfr_im_inner->Append(CFRs_txi[cfr_idx].imag());
                }

                cfr_re->AppendAsColumn(cfr_re_inner);
                cfr_im->AppendAsColumn(cfr_im_inner);
              }
            }
          }
        }
      }
    }
  }

  block.AppendColumn("time_idx", time_id);
  block.AppendColumn("ru_id", ru_id);
  block.AppendColumn("ue_id", ue_id);
  block.AppendColumn("ru_ant_el", ru_ant_el);
  block.AppendColumn("ue_ant_el", ue_ant_el);
  block.AppendColumn("cfr_re", cfr_re);
  block.AppendColumn("cfr_im", cfr_im);

  const double build_ms = elapsed_ms(build_start);
  const auto insert_start = std::chrono::steady_clock::now();
  const int32_t ret = insert_with_retries(settings, "cfrs", block);
  log_insert_timing("insertCFRs", block.GetRowCount(), build_ms,
                    elapsed_ms(insert_start));
  return ret;
}

std::vector<std::vector<emsolver::d_complex>>
readCFRs(const dbs &settings, const int time_idx,
         const std::vector<emsolver::TXInfo> &tx_info,
         const std::vector<emsolver::RXInfo> &rx_info,
         const std::vector<uint32_t> &tx_indices,
         const std::vector<std::vector<uint32_t>> &rx_indices,
         const bool use_only_first_antenna_pair, const int samples_per_slot) {
  const int num_txs = tx_indices.size();
  std::vector<std::vector<emsolver::d_complex>> all_cfr_results;

  int CFRs_offset = 0;
  for (int tx_idx = 0; tx_idx < num_txs; tx_idx++) {
    const auto &txi = tx_info.at(tx_indices.at(tx_idx));
    const auto tx_id = txi.tx_ID;

    const int num_tx_ants =
        use_only_first_antenna_pair ? 1 : txi.loc_antenna.size();
    const int num_tx_pols = txi.dual_polarized_antenna ? 2 : 1;

    // for now assume all UEs have the same antenna configurations
    auto rx0 = rx_info.at(rx_indices.at(tx_idx).at(0));
    const int num_rxs = rx_indices.at(tx_idx).size();
    const int num_rx_ants =
        use_only_first_antenna_pair ? 1 : rx0.loc_antenna.size();
    const int num_rx_pols = rx0.dual_polarized_antenna ? 2 : 1;

    const int num_CFRs_txi = num_rxs * samples_per_slot * num_rx_ants *
                             num_tx_ants * num_rx_pols * num_tx_pols;

    auto read_func = [&all_cfr_results, tx_idx, num_CFRs_txi,
                      &CFRs_offset](const Block &block) {
      auto rows = block.GetRowCount();
      if (rows <= 0) {
        return;
      }

      const auto rows_to_read = num_CFRs_txi;
      auto cfr_re = block[5]->As<ColumnArray>();
      auto cfr_im = block[6]->As<ColumnArray>();

      // First calculate the total number of CFR elements to reserve
      all_cfr_results.emplace_back();
      size_t cfrs_to_reserve = 0;
      for (size_t c = CFRs_offset; c < CFRs_offset + rows_to_read; ++c) {
        auto cfr_re_row = cfr_re->GetAsColumn(c);
        auto cfr_im_row = cfr_im->GetAsColumn(c);

        if (cfr_re_row->Size() != cfr_im_row->Size()) {
          LOG(ERROR) << "CFR re and im rows have different sizes";
          return;
        }

        cfrs_to_reserve += cfr_re_row->Size();
      }

      // Then append the CFR elements to the vector
      all_cfr_results.at(tx_idx).reserve(cfrs_to_reserve);
      for (size_t c = CFRs_offset; c < CFRs_offset + rows_to_read; ++c) {
        auto cfr_re_row = cfr_re->GetAsColumn(c);
        auto cfr_im_row = cfr_im->GetAsColumn(c);

        for (size_t i = 0; i < cfr_re_row->Size(); ++i) {
          float re = cfr_re_row->As<ColumnFloat32>()->At(i);
          float im = cfr_im_row->As<ColumnFloat32>()->At(i);
          all_cfr_results.at(tx_idx).emplace_back(re, im);
        }
      }

      CFRs_offset += rows_to_read;
    };
    std::ignore = select_with_retries(settings, read_func, "cfrs", time_idx);
  }

  LOG(DEBUG) << "DB found " << CFRs_offset << " CFRs";
  return all_cfr_results;
}

int32_t insertRUs(const dbs &settings,
                  const std::vector<emsolver::TXInfo> &tx_info) {
  Block block{};

  using std::make_shared;

  auto ID = make_shared<ColumnUInt32>();
  auto subcarrier_spacing = make_shared<ColumnFloat32>();
  auto fft_size = make_shared<ColumnUInt32>();
  auto radiated_power = make_shared<ColumnFloat32>();
  auto height = make_shared<ColumnFloat32>();
  auto mech_azimuth = make_shared<ColumnFloat32>();
  auto mech_tilt = make_shared<ColumnFloat32>();
  auto panel = make_shared<ColumnArray>(make_shared<ColumnUInt32>());
  auto position = make_shared<ColumnArray>(make_shared<ColumnFloat32>());

  for (const auto &txi : tx_info) {
    ID->Append(txi.tx_ID);
    subcarrier_spacing->Append(txi.subcarrier_spacing);
    fft_size->Append(txi.fft_size);
    radiated_power->Append(txi.radiated_power);
    height->Append(txi.height);
    mech_azimuth->Append(txi.mech_azimuth_deg);
    mech_tilt->Append(txi.mech_tilt_deg);

    auto paneli = make_shared<ColumnUInt32>();
    for (int k = 0; k < txi.panel_id.size(); k++) {
      paneli->Append(txi.panel_id[k]);
    }
    panel->AppendAsColumn(paneli);

    auto tx_centeri = make_shared<ColumnFloat32>();
    tx_centeri->Append(txi.tx_center.x);
    tx_centeri->Append(txi.tx_center.y);
    tx_centeri->Append(txi.tx_center.z);
    position->AppendAsColumn(tx_centeri);
  }

  block.AppendColumn("ID", ID);
  block.AppendColumn("subcarrier_spacing", subcarrier_spacing);
  block.AppendColumn("fft_size", fft_size);
  block.AppendColumn("radiated_power", radiated_power);
  block.AppendColumn("height", height);
  block.AppendColumn("mech_azimuth", mech_azimuth);
  block.AppendColumn("mech_tilt", mech_tilt);
  block.AppendColumn("panel", panel);
  block.AppendColumn("position", position);

  return insert_with_retries(settings, "rus", block);
}

std::vector<emsolver::TXInfo> readRUs(const dbs &settings) {
  std::vector<emsolver::TXInfo> rus;

  auto read_func = [&rus](const Block &block) {
    auto rows = block.GetRowCount();
    LOG(DEBUG) << "rus: " << rows << " rows selected";

    if (rows <= 0) {
      return;
    }

    rus.reserve(rows);

    auto ID = block[0]->As<ColumnUInt32>();
    auto subcarrier_spacing = block[1]->As<ColumnFloat32>();
    auto fft_size = block[2]->As<ColumnUInt32>();
    auto radiated_power = block[3]->As<ColumnFloat32>();
    auto height = block[4]->As<ColumnFloat32>();
    auto mech_azimuth = block[5]->As<ColumnFloat32>();
    auto mech_tilt = block[6]->As<ColumnFloat32>();
    auto panel = block[7]->As<ColumnArray>();
    auto position = block[8]->As<ColumnArray>();

    for (int c = 0; c < rows; c++) {
      emsolver::TXInfo ru{};

      ru.tx_ID = ID->At(c);
      ru.subcarrier_spacing = subcarrier_spacing->At(c);
      ru.fft_size = fft_size->At(c);
      ru.radiated_power = radiated_power->At(c);
      ru.height = height->At(c);
      ru.mech_azimuth_deg = mech_azimuth->At(c);
      ru.mech_tilt_deg = mech_tilt->At(c);

      auto panel_row = panel->GetAsColumn(c);
      for (int i = 0; i < panel_row->Size(); i++) {
        ru.panel_id.push_back(panel_row->As<ColumnUInt32>()->At(i));
      }

      float3 pos{};
      auto position_row = position->GetAsColumn(c);
      pos.x = position_row->As<ColumnFloat32>()->At(0);
      pos.y = position_row->As<ColumnFloat32>()->At(1);
      pos.z = position_row->As<ColumnFloat32>()->At(2);

      ru.tx_center = pos;

      rus.push_back(ru);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "rus");
  LOG(DEBUG) << "DB found " << rus.size() << " RUs";
  return rus;
}

int32_t insertPanels(const dbs &settings,
                     const std::vector<emsolver::AntennaPanel> &panels) {
  Block block{};

  using std::make_shared;

  auto panel_id = make_shared<ColumnUInt32>();
  auto panel_name = make_shared<ColumnString>();
  auto antenna_names = make_shared<ColumnArray>(make_shared<ColumnString>());
  auto antenna_pattern_indices =
      make_shared<ColumnArray>(make_shared<ColumnUInt32>());
  auto frequencies = make_shared<ColumnArray>(make_shared<ColumnFloat32>());
  auto thetas = make_shared<ColumnArray>(make_shared<ColumnFloat32>());
  auto phis = make_shared<ColumnArray>(make_shared<ColumnFloat32>());
  auto reference_freq = make_shared<ColumnFloat32>();
  auto dual_polarized = make_shared<ColumnUInt8>();
  auto num_loc_antenna_horz = make_shared<ColumnUInt32>();
  auto num_loc_antenna_vert = make_shared<ColumnUInt32>();
  auto antenna_spacing_horz = make_shared<ColumnFloat32>();
  auto antenna_spacing_vert = make_shared<ColumnFloat32>();
  auto antenna_roll_angle_first_polz = make_shared<ColumnFloat32>();
  auto antenna_roll_angle_second_polz = make_shared<ColumnFloat32>();

  LOG(DEBUG) << "Inserting " << panels.size() << " panels into DB";
  for (uint32_t i = 0; i < panels.size(); i++) {
    const auto &panel = panels.at(i);

    panel_id->Append(i);
    panel_name->Append(panel.panel_name);

    auto p_antenna_names = make_shared<ColumnString>();
    for (const auto &name : panel.antenna_names) {
      p_antenna_names->Append(name);
    }
    antenna_names->AppendAsColumn(p_antenna_names);

    auto p_antenna_pattern_indices = make_shared<ColumnUInt32>();
    for (const auto &idx : panel.antenna_pattern_indices) {
      p_antenna_pattern_indices->Append(idx);
    }
    antenna_pattern_indices->AppendAsColumn(p_antenna_pattern_indices);

    auto p_frequencies = make_shared<ColumnFloat32>();
    for (const auto &freq : panel.frequencies) {
      p_frequencies->Append(freq);
    }
    frequencies->AppendAsColumn(p_frequencies);

    auto p_thetas = make_shared<ColumnFloat32>();
    for (const auto &theta : panel.thetas) {
      p_thetas->Append(theta);
    }
    thetas->AppendAsColumn(p_thetas);

    auto p_phis = make_shared<ColumnFloat32>();
    for (const auto &phi : panel.phis) {
      p_phis->Append(phi);
    }
    phis->AppendAsColumn(p_phis);

    reference_freq->Append(static_cast<float>(panel.reference_freq));
    dual_polarized->Append(panel.dual_polarized);
    num_loc_antenna_horz->Append(panel.num_loc_antenna_horz);
    num_loc_antenna_vert->Append(panel.num_loc_antenna_vert);
    antenna_spacing_horz->Append(
        static_cast<float>(panel.antenna_spacing_horz));
    antenna_spacing_vert->Append(
        static_cast<float>(panel.antenna_spacing_vert));
    antenna_roll_angle_first_polz->Append(
        static_cast<float>(panel.antenna_roll_angle_first_polz));
    antenna_roll_angle_second_polz->Append(
        static_cast<float>(panel.antenna_roll_angle_second_polz));
  }

  block.AppendColumn("panel_id", panel_id);
  block.AppendColumn("panel_name", panel_name);
  block.AppendColumn("antenna_names", antenna_names);
  block.AppendColumn("antenna_pattern_indices", antenna_pattern_indices);
  block.AppendColumn("frequencies", frequencies);
  block.AppendColumn("thetas", thetas);
  block.AppendColumn("phis", phis);
  block.AppendColumn("reference_freq", reference_freq);
  block.AppendColumn("dual_polarized", dual_polarized);
  block.AppendColumn("num_loc_antenna_horz", num_loc_antenna_horz);
  block.AppendColumn("num_loc_antenna_vert", num_loc_antenna_vert);
  block.AppendColumn("antenna_spacing_horz", antenna_spacing_horz);
  block.AppendColumn("antenna_spacing_vert", antenna_spacing_vert);
  block.AppendColumn("antenna_roll_angle_first_polz",
                     antenna_roll_angle_first_polz);
  block.AppendColumn("antenna_roll_angle_second_polz",
                     antenna_roll_angle_second_polz);

  return insert_with_retries(settings, "panels", block);
}

std::vector<emsolver::AntennaPanel> readPanels(const dbs &settings) {
  std::vector<emsolver::AntennaPanel> panels;

  auto read_func = [&panels](const Block &block) {
    auto rows = block.GetRowCount();
    LOG(DEBUG) << "panels: " << rows << " rows selected";

    if (rows <= 0) {
      return;
    }

    panels.reserve(rows);

    // block[0] is for panel_id that is not part of AntennaPanel
    auto panel_name = block[1]->As<ColumnString>();
    auto antenna_names = block[2]->As<ColumnArray>();
    auto antenna_pattern_indices = block[3]->As<ColumnArray>();
    auto frequencies = block[4]->As<ColumnArray>();
    auto thetas = block[5]->As<ColumnArray>();
    auto phis = block[6]->As<ColumnArray>();
    auto reference_freq = block[7]->As<ColumnFloat32>();
    auto dual_polarized = block[8]->As<ColumnUInt8>();
    auto num_loc_antenna_horz = block[9]->As<ColumnUInt32>();
    auto num_loc_antenna_vert = block[10]->As<ColumnUInt32>();
    auto antenna_spacing_horz = block[11]->As<ColumnFloat32>();
    auto antenna_spacing_vert = block[12]->As<ColumnFloat32>();
    auto antenna_roll_angle_first_polz = block[13]->As<ColumnFloat32>();
    auto antenna_roll_angle_second_polz = block[14]->As<ColumnFloat32>();

    for (int c = 0; c < rows; c++) {
      emsolver::AntennaPanel ant_panel;
      ant_panel.panel_name = panel_name->At(c);

      auto ant_names_row = antenna_names->GetAsColumn(c);
      for (int i = 0; i < ant_names_row->Size(); i++) {
        auto tmp = ant_names_row->As<ColumnString>()->At(i);
        ant_panel.antenna_names.push_back(static_cast<std::string>(tmp));
      }

      auto ant_pattern_indices_row = antenna_pattern_indices->GetAsColumn(c);
      for (int i = 0; i < ant_pattern_indices_row->Size(); i++) {
        auto tmp = ant_pattern_indices_row->As<ColumnUInt32>()->At(i);
        ant_panel.antenna_pattern_indices.push_back(tmp);
      }

      auto frequencies_row = frequencies->GetAsColumn(c);
      for (int i = 0; i < frequencies_row->Size(); i++) {
        auto tmp = frequencies_row->As<ColumnFloat32>()->At(i);
        ant_panel.frequencies.push_back(tmp);
      }

      auto thetas_row = thetas->GetAsColumn(c);
      for (int i = 0; i < thetas_row->Size(); i++) {
        auto tmp = thetas_row->As<ColumnFloat32>()->At(i);
        ant_panel.thetas.push_back(tmp);
      }

      auto phis_row = phis->GetAsColumn(c);
      for (int i = 0; i < phis_row->Size(); i++) {
        auto tmp = phis_row->As<ColumnFloat32>()->At(i);
        ant_panel.phis.push_back(tmp);
      }

      ant_panel.reference_freq = reference_freq->At(c);
      ant_panel.dual_polarized = dual_polarized->At(c);
      ant_panel.num_loc_antenna_horz = num_loc_antenna_horz->At(c);
      ant_panel.num_loc_antenna_vert = num_loc_antenna_vert->At(c);
      ant_panel.antenna_spacing_horz = antenna_spacing_horz->At(c);
      ant_panel.antenna_spacing_vert = antenna_spacing_vert->At(c);
      ant_panel.antenna_roll_angle_first_polz =
          antenna_roll_angle_first_polz->At(c);
      ant_panel.antenna_roll_angle_second_polz =
          antenna_roll_angle_second_polz->At(c);

      panels.push_back(ant_panel);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "panels");
  LOG(DEBUG) << "DB found " << panels.size() << " panels";
  return panels;
}

int32_t insertPatterns(const dbs &settings,
                       const std::vector<emsolver::AntennaPattern> &patterns) {
  Block block{};

  using std::make_shared;

  auto pattern_id = make_shared<ColumnUInt32>();
  auto pattern_type = make_shared<ColumnUInt32>();
  auto e_theta_re = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));
  auto e_theta_im = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));
  auto e_phi_re = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));
  auto e_phi_im = make_shared<ColumnArray>(
      make_shared<ColumnArray>(make_shared<ColumnFloat32>()));

  LOG(DEBUG) << "Inserting " << patterns.size() << " patterns into DB";
  for (uint32_t i = 0; i < patterns.size(); i++) {
    const auto &pat = patterns.at(i);

    pattern_id->Append(i);
    pattern_type->Append(pat.pattern_type);

    auto p_e_theta_re = make_shared<ColumnArray>(make_shared<ColumnFloat32>());
    auto p_e_theta_im = make_shared<ColumnArray>(make_shared<ColumnFloat32>());
    auto p_e_phi_re = make_shared<ColumnArray>(make_shared<ColumnFloat32>());
    auto p_e_phi_im = make_shared<ColumnArray>(make_shared<ColumnFloat32>());

    if (pat.ampls_theta.size() == 0) { // a built-in pattern
      // append empty columns
      p_e_theta_re->AppendAsColumn(make_shared<ColumnFloat32>());
      p_e_theta_im->AppendAsColumn(make_shared<ColumnFloat32>());
      p_e_phi_re->AppendAsColumn(make_shared<ColumnFloat32>());
      p_e_phi_im->AppendAsColumn(make_shared<ColumnFloat32>());
      e_theta_re->AppendAsColumn(p_e_theta_re);
      e_theta_im->AppendAsColumn(p_e_theta_im);
      e_phi_re->AppendAsColumn(p_e_phi_re);
      e_phi_im->AppendAsColumn(p_e_phi_im);
      continue;
    }

    const int num_freqs = pat.ampls_theta.size();
    for (int f = 0; f < num_freqs; f++) {
      const auto &f_pat_theta = pat.ampls_theta.at(f);
      const auto &f_pat_phi = pat.ampls_phi.at(f);

      auto f_e_theta_re = make_shared<ColumnFloat32>();
      auto f_e_theta_im = make_shared<ColumnFloat32>();
      auto f_e_phi_re = make_shared<ColumnFloat32>();
      auto f_e_phi_im = make_shared<ColumnFloat32>();

      const int num_samples = pat.ampls_theta[f].size();
      for (int s = 0; s < num_samples; s++) {
        f_e_theta_re->Append(f_pat_theta.at(s).real());
        f_e_theta_im->Append(f_pat_theta.at(s).imag());
        f_e_phi_re->Append(f_pat_phi.at(s).real());
        f_e_phi_im->Append(f_pat_phi.at(s).imag());
      }
      p_e_theta_re->AppendAsColumn(f_e_theta_re);
      p_e_theta_im->AppendAsColumn(f_e_theta_im);
      p_e_phi_re->AppendAsColumn(f_e_phi_re);
      p_e_phi_im->AppendAsColumn(f_e_phi_im);
    }
    e_theta_re->AppendAsColumn(p_e_theta_re);
    e_theta_im->AppendAsColumn(p_e_theta_im);
    e_phi_re->AppendAsColumn(p_e_phi_re);
    e_phi_im->AppendAsColumn(p_e_phi_im);
  }

  block.AppendColumn("pattern_id", pattern_id);
  block.AppendColumn("pattern_type", pattern_type);
  block.AppendColumn("e_theta_re", e_theta_re);
  block.AppendColumn("e_theta_im", e_theta_im);
  block.AppendColumn("e_phi_re", e_phi_re);
  block.AppendColumn("e_phi_im", e_phi_im);

  return insert_with_retries(settings, "patterns", block);
}

std::vector<emsolver::AntennaPattern> readPatterns(const dbs &settings) {
  std::vector<emsolver::AntennaPattern> patterns;

  auto read_func = [&patterns](const Block &block) {
    auto rows = block.GetRowCount();
    LOG(DEBUG) << "patterns: " << rows << " rows selected";

    if (rows <= 0) {
      return;
    }

    patterns.reserve(rows);

    // block[0] is for pattern_id that is not part of AntennaPattern
    auto pattern_type = block[1]->As<ColumnUInt32>();
    auto e_theta_re = block[2]->As<ColumnArray>();
    auto e_theta_im = block[3]->As<ColumnArray>();
    auto e_phi_re = block[4]->As<ColumnArray>();
    auto e_phi_im = block[5]->As<ColumnArray>();

    for (int c = 0; c < rows; c++) {
      emsolver::AntennaPattern ant_pat;
      ant_pat.pattern_type = pattern_type->At(c);

      auto e_theta_re_row = e_theta_re->GetAsColumn(c);
      auto e_theta_im_row = e_theta_im->GetAsColumn(c);
      auto e_phi_re_row = e_phi_re->GetAsColumn(c);
      auto e_phi_im_row = e_phi_im->GetAsColumn(c);

      const int num_freqs = e_theta_re_row->Size();

      ant_pat.ampls_theta.resize(num_freqs);
      ant_pat.ampls_phi.resize(num_freqs);

      for (int f = 0; f < num_freqs; f++) {
        auto e_theta_re_row_f =
            e_theta_re_row->As<ColumnArray>()->GetAsColumn(f);
        auto e_theta_im_row_f =
            e_theta_im_row->As<ColumnArray>()->GetAsColumn(f);
        auto e_phi_re_row_f = e_phi_re_row->As<ColumnArray>()->GetAsColumn(f);
        auto e_phi_im_row_f = e_phi_im_row->As<ColumnArray>()->GetAsColumn(f);

        const int num_samples = e_theta_re_row_f->Size();
        ant_pat.ampls_theta.at(f).resize(num_samples);
        ant_pat.ampls_phi.at(f).resize(num_samples);

        for (int s = 0; s < num_samples; s++) {
          ant_pat.ampls_theta.at(f).at(s) =
              emsolver::d_complex(e_theta_re_row_f->As<ColumnFloat32>()->At(s),
                                  e_theta_im_row_f->As<ColumnFloat32>()->At(s));
          ant_pat.ampls_phi.at(f).at(s) =
              emsolver::d_complex(e_phi_re_row_f->As<ColumnFloat32>()->At(s),
                                  e_phi_im_row_f->As<ColumnFloat32>()->At(s));
        }
      }

      patterns.push_back(ant_pat);
    }
  };

  std::ignore = select_with_retries(settings, read_func, "patterns");
  LOG(DEBUG) << "DB found " << patterns.size() << " patterns";
  return patterns;
}

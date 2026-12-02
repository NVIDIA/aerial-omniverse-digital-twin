#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Range-Doppler straight from the AODT CIRs stored in Iceberg.

The stored CIR taps are evaluated on the SRS comb tones,

    H[k] = sum_m a_m exp(-j 2 pi f_k tau_m),

and the map is formed from that response alone. There is no SRS transmit
model, no least-squares despread, and no ``rd_map_and_peak``:

1. remove the time mean of the aperture (zero Doppler),
2. delay IFFT over the tones, which gives range,
3. Doppler FFT over the slots of the aperture, which gives velocity,
4. root-sum-square over the RU/UE element pairs,
5. crop, normalize to the peak, and refine the peak parabolically.

Usage: ``python example_isac.py [--s3_endpoint URL] [--iceberg_uri URI]``. The
S3 object store and the Iceberg REST catalog are separate services with their
own addresses, and they default to the local quickstart deployment. Both must
point at the services that hold ``DATABASE``: the catalog gives the parquet
file paths and the S3 endpoint serves their bucket. Unless ``SNR_DB`` is
``None``, white Gaussian noise is added to the channel response before
processing, at that per-sample SNR; the ground truth is unaffected.

The Iceberg tables ``rus``, ``ues``, ``scatterers``, ``time_info``, and
``cirs`` are read with the REST catalog and DuckDB. ``ALL_ANTENNAS`` switches
between one element pair and every pair.

Outputs
-------
Files are written to ``analysis_output`` next to this script:

* ``range-doppler.gif``: one frame per sliding aperture (``APERTURE_SLOTS``
  slots, advancing ``WINDOW_STEP`` slots). Each frame shows the range-Doppler
  map, the peak estimate, the true scatterer position as a blue dot, and a text
  box with the estimated range, the true range, and their difference.
* ``range.gif``: the matching range profile of each aperture before and after
  the zero-Doppler removal, with markers for the range estimate, the direct
  path, and each scatterer.
* ``rd_map.npz``: the first aperture only. ``frequencies_hz``, ``time_idx``,
  ``range_m``, and ``velocity_mps`` are the axes. ``time_idx`` holds the time
  indices of the aperture's ``APERTURE_SLOTS`` samples, matching the slot axis
  of ``h_comb_<key>``, and ``time_idx_all`` the time indices of every selected
  sample. ``h_comb_<key>`` is the comb channel, ``rd_map_<key>`` the map, ``peak_range_m_<key>`` and
  ``peak_velocity_mps_<key>`` the refined peak, and ``direct_path_m_<key>`` and
  ``direct_path_velocity_mps_<key>`` the direct-path truth.
  ``scatterer_range_m_<id>`` and ``scatterer_velocity_mps_<id>`` hold each
  scatterer's truth. ``<key>`` is ``ru<RU_ID>_ue<UE_ID>``. All ranges are
  bistatic path lengths in meters.

The console reports the peak range and velocity, the range and velocity bin
sizes, and the direct-path and scatterer truth of the first aperture.

Range bias on a car scatterer
-----------------------------
The scatterer is a car mesh, but its true range is computed from the single
position stored for it, ``|RU - S| + |S - UE|``, which is the mesh origin. The
simulated reflection happens on the car surface, at the point facing the RU
and UE. The car is about 3.9 m long, 1.7 m wide, and 1.3 m tall, so that point
lies up to a couple of meters from the origin, and the true bistatic path is
shorter than the origin-based value by a few meters. The estimated peak
therefore sits at a smaller range than the true-range marker. The offset
depends on the car's heading and on where the reflection point lands, and it
changes slowly, so the velocity estimate is unaffected. It is not an estimator
error: for a point scatterer the peak lands on the true path length.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from pyiceberg.catalog import load_catalog  # noqa: E402

DATABASE = "isac_sim_db"
RU_ID = 0  
UE_ID = 0
DEFAULT_S3_ENDPOINT = "http://localhost:9000"  # object store that holds the parquet files
DEFAULT_ICEBERG_URI = "http://localhost:19120/iceberg"  # REST catalog of the same warehouse
ACCESS_KEY = "aodtadmin"
SECRET_KEY = "aodtadmin"
WAREHOUSE = "s3://aerial-data"
REGION = "us-east-1"

NUM_PRB = 273
COMB_SIZE = 2
COMB_OFFSET = 0
SYMBOL_INDEX = 0
SCS_HZ = 30e3
FFT_SIZE = 4096
FFT_SIZE_DELAY = 4096
FFT_SIZE_DOPPLER = 128
RANGE_MODE = "bistatic"
MAX_RANGE_M = 300.0
RD_PLOT_MAX_RANGE_M = 100.0  # range axis limit of the range-Doppler plots
MAX_VELOCITY_MPS = 50.0
CARRIER_HZ = 3.6e9
SPEED_OF_LIGHT = 299_792_458.0
SCENE_TO_M = 0.01  # stored rus/ues coordinates are centimeters
SCATTERER_COLOR = "dodgerblue"  # true scatterer marker on the range-Doppler plots

START_SLOT = 0  # first slot of the single-aperture map
APERTURE_SLOTS = 128  # slots in the Doppler FFT, one window
WINDOW_STEP = 8  # slots between consecutive windows in the animation
ALL_ANTENNAS = False  # True: every RU/UE element pair, combined by root-sum-square
SNR_DB = 30  # per-sample SNR of the added noise in dB; None adds no noise
NOISE_SEED = 0  # seed of the added noise
OUT_DIR = Path(__file__).resolve().parent / "analysis_outputs" 


def open_catalog(iceberg_uri: str, s3_endpoint: str):
    """REST catalog for the aerial-data warehouse.

    Args:
        iceberg_uri: URI of the Iceberg REST catalog.
        s3_endpoint: URL of the S3 object store that holds the catalog's
            warehouse, used to read table metadata.

    Returns:
        The loaded catalog.
    """
    for key in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        os.environ.pop(key, None)
    catalog = load_catalog(
        "default",
        **{
            "warehouse": WAREHOUSE,
            "type": "rest",
            "uri": iceberg_uri,
            "s3.endpoint": s3_endpoint,
            "s3.access-key-id": ACCESS_KEY,
            "s3.secret-access-key": SECRET_KEY,
            "s3.region": REGION,
            "client.access-key-id": ACCESS_KEY,
            "client.secret-access-key": SECRET_KEY,
            "client.region": REGION,
        },
    )
    for key in ("client.profile-name", "s3.profile-name"):
        catalog.properties.pop(key, None)
    return catalog


def open_duckdb(s3_endpoint: str):
    """DuckDB connection that can read the warehouse parquet files.

    Args:
        s3_endpoint: URL of the S3 object store that serves the bucket named in
            the catalog's parquet file paths.

    Returns:
        The DuckDB connection with the S3 settings applied.
    """
    host = s3_endpoint.removeprefix("http://").removeprefix("https://")
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"SET s3_endpoint = {host!r}")
    con.execute("SET s3_url_style = 'path'")
    con.execute(f"SET s3_use_ssl = {str(s3_endpoint.startswith('https://')).lower()}")
    con.execute(f"SET s3_access_key_id = {ACCESS_KEY!r}")
    con.execute(f"SET s3_secret_access_key = {SECRET_KEY!r}")
    con.execute(f"SET s3_region = {REGION!r}")
    return con


def parquet_source(catalog, table: str) -> str:
    """SQL list of parquet paths for one table in ``DATABASE``.

    The paths are ``s3://`` URIs from the catalog. DuckDB reads them through the
    endpoint given to ``open_duckdb``, which must serve the same bucket.
    """
    iceberg = catalog.load_table((DATABASE, table))
    files = [task.file.file_path for task in iceberg.scan().plan_files()]
    if not files:
        raise RuntimeError(f"{DATABASE}.{table} has no parquet files")
    return "[" + ", ".join("'" + path.replace("'", "''") + "'" for path in files) + "]"


def _nums(value) -> list[float]:
    if value is None:
        return []
    if isinstance(value, dict):
        if "y" in value and "z" in value:
            return [float(value.get("x", value.get("1", 0))), float(value["y"]), float(value["z"])]
        keys = sorted(value, key=lambda key: int(key) if str(key).isdigit() else str(key))
        return [float(value[key]) for key in keys]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return [float(value)]


def as_tuple3(value) -> tuple[int, int, int]:
    """Antenna element ``(horizontal, vertical, polarization)``."""
    coords = _nums(value)
    while len(coords) < 3:
        coords.append(0.0)
    return int(coords[0]), int(coords[1]), int(coords[2])


def _plain(value):
    """Turn a NumPy value into a list or dict before inspecting it."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _xyz(value) -> np.ndarray | None:
    """First ``(x, y, z)`` found in a point, a list of points, or a route."""
    value = _plain(value)
    if isinstance(value, dict):
        if "y" in value and "z" in value:
            coords = [value.get("x", value.get("1", 0.0)), value["y"], value["z"]]
        else:
            keys = sorted(value, key=lambda key: int(key) if str(key).isdigit() else str(key))
            coords = [value[key] for key in keys]
        numbers = [
            float(item)
            for item in coords
            if isinstance(item, (int, float)) and not isinstance(item, bool)
        ]
        if len(numbers) >= 3:
            return np.asarray(numbers[:3], dtype=np.float64)
        for item in coords:
            found = _xyz(item)
            if found is not None:
                return found
        return None
    if isinstance(value, (list, tuple)):
        numbers = [
            float(item)
            for item in value
            if isinstance(item, (int, float)) and not isinstance(item, bool)
        ]
        if len(numbers) >= 3 and len(numbers) == len(value):
            return np.asarray(numbers[:3], dtype=np.float64)
        for item in value:
            found = _xyz(item)
            if found is not None:
                return found
    return None


def _is_point(value) -> bool:
    """True when ``value`` is one xyz point rather than a list of points."""
    value = _plain(value)
    if isinstance(value, dict):
        leaves = [item for item in value.values() if not isinstance(item, (list, tuple, dict))]
        numbers = [item for item in leaves if isinstance(item, (int, float)) and not isinstance(item, bool)]
        return len(numbers) >= 3
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value[:3])
    return False


def _batch_points(nested, batch: int) -> np.ndarray:
    """Positions of one batch, shape ``[sample, 3]``."""
    value = _plain(nested)
    if _is_point(value):
        return _xyz(value).reshape(1, 3)
    if not isinstance(value, list) or not value:
        return np.zeros((0, 3), dtype=np.float64)
    head = _plain(value[0])
    samples = value if _is_point(head) else _plain(value[min(batch, len(value) - 1)])
    if _is_point(samples):
        return _xyz(samples).reshape(1, 3)
    if not isinstance(samples, list):
        return np.zeros((0, 3), dtype=np.float64)
    points = [_xyz(item) for item in samples if _is_point(item)]
    if not points:
        return np.zeros((0, 3), dtype=np.float64)
    return np.stack(points, axis=0)


def _positions_at(nested, batches: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """Route position at each ``(batch, slot)``, shape ``[slot, 3]``."""
    cache: dict[int, np.ndarray] = {}
    out = np.zeros((len(slots), 3), dtype=np.float64)
    for index, (batch, slot) in enumerate(zip(batches, slots, strict=True)):
        key = int(batch)
        if key not in cache:
            cache[key] = _batch_points(nested, key)
        points = cache[key]
        if len(points) == 0:
            out[index] = np.nan
        else:
            out[index] = points[min(int(slot), len(points) - 1)]
    return out


def _print_positions(rus, ues, scatterers) -> None:
    print(f"RUs ({len(rus)}):")
    for row in rus.itertuples(index=False):
        pos = _xyz(row.position)
        text = "none" if pos is None else f"({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})"
        print(f"  RU {int(row.ID)}: {text}")
    print(f"UEs ({len(ues)}):")
    for row in ues.itertuples(index=False):
        pos = _xyz(getattr(row, "route_positions", None))
        if pos is None:
            pos = _xyz(getattr(row, "waypoint_points", None))
        text = "none" if pos is None else f"({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})"
        print(f"  UE {int(row.ID)}: {text}")
    print(f"Scatterers ({len(scatterers)}):")
    for row in scatterers.itertuples(index=False):
        pos = _xyz(row.route_positions)
        text = "none" if pos is None else f"({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})"
        print(f"  id {int(row.ID)}: {text}")


def load_positions(con, catalog):
    rus = con.execute(
        "SELECT ID, position, subcarrier_spacing, fft_size "
        f"FROM parquet_scan({parquet_source(catalog, 'rus')}) ORDER BY ID"
    ).fetchdf()
    ues = con.execute(
        "SELECT ID, waypoint_points, route_positions "
        f"FROM parquet_scan({parquet_source(catalog, 'ues')}) ORDER BY ID"
    ).fetchdf()
    scatterers = con.execute(
        "SELECT ID, route_positions "
        f"FROM parquet_scan({parquet_source(catalog, 'scatterers')}) ORDER BY ID"
    ).fetchdf()
    return rus, ues, scatterers


def _longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    """Start and stop indices of the longest run of True steps in ``mask``.

    A run of ``n`` True steps covers ``n + 1`` samples, so ``stop - start`` is
    the step count. The first run wins a tie, and an all-False mask gives
    ``(0, 0)``.
    """
    best_start, best_stop, start = 0, 0, None
    for index, ok in enumerate([*mask.tolist(), False]):
        if ok and start is None:
            start = index
        elif not ok and start is not None:
            if index - start > best_stop - best_start:
                best_start, best_stop = start, index
            start = None
    return best_start, best_stop


def uniform_run(
    time_ids: list[int], batches: np.ndarray | None, slots: np.ndarray | None
) -> tuple[list[int], int]:
    """Longest run of CIR samples that are evenly spaced in time.

    The Doppler FFT treats consecutive samples as one sampling interval apart,
    so a missing slot would distort the velocity axis. Every step observed
    between consecutive samples is a candidate spacing. For each one, a step is
    regular when its time-index difference matches the candidate and, inside one
    batch, its slot difference does too. A step across a batch boundary is
    checked on the time index only. The result is the longest run over all
    candidates, so a long run is kept even when another spacing has more
    transitions in short runs. Ties go to the spacing with more regular steps,
    then to the smaller one.

    Args:
        time_ids: Increasing time indices of the samples.
        batches: Batch of each sample, or None when ``time_info`` is unknown.
        slots: Slot within the batch of each sample, or None when unknown. Time
            indices stand in for slot numbers when either is None.

    Returns:
        The time indices of the longest regular run and the number of slots
        between its consecutive samples.

    Raises:
        RuntimeError: If no observed step has a positive slot step.
    """
    ids = np.asarray(time_ids, dtype=np.int64)
    if ids.size < 2:
        return [int(value) for value in ids], 1
    if batches is None or slots is None:
        batches, slots = np.zeros(ids.size, dtype=np.int64), ids
    id_step = np.diff(ids)
    slot_step = np.diff(np.asarray(slots, dtype=np.int64))
    same_batch = np.asarray(batches)[1:] == np.asarray(batches)[:-1]
    if same_batch.any():
        steps = zip(id_step[same_batch].tolist(), slot_step[same_batch].tolist(), strict=True)
    else:
        steps = ((step, 1) for step in id_step.tolist())
    candidates = sorted(step for step in set(steps) if step[1] >= 1)
    if not candidates:
        raise RuntimeError("CIR samples have no positive slot step between them")

    best_key, best_start, best_stop, ref_slot = (-1, -1), 0, 0, 1
    for ref_id, slot_ref in candidates:
        regular = (id_step == ref_id) & (~same_batch | (slot_step == slot_ref))
        start, stop = _longest_true_run(regular)
        key = (stop - start, int(regular.sum()))
        if key > best_key:
            best_key, best_start, best_stop, ref_slot = key, start, stop, slot_ref
    run = ids[best_start : best_stop + 1]
    if run.size < ids.size:
        print(
            f"CIR time indices have gaps or uneven spacing; using the longest even run, "
            f"{run.size} of {ids.size} samples."
        )
    return [int(value) for value in run], int(ref_slot)


def selected_times(con, catalog) -> tuple[list[int], int]:
    """Evenly spaced SRS-symbol time indices that contain the selected RU / UE CIR.

    Returns:
        The time indices, which ``uniform_run`` has verified to be evenly
        spaced, and the number of slots between consecutive ones.
    """
    present = con.execute(
        "SELECT DISTINCT time_idx "
        f"FROM parquet_scan({parquet_source(catalog, 'cirs')}) "
        f"WHERE ru_id = {RU_ID} AND ue_id = {UE_ID} ORDER BY time_idx"
    ).fetchdf()
    ids = [int(value) for value in present["time_idx"].tolist()]
    try:
        frame = con.execute(
            "SELECT time_idx, symbol_idx, batch_idx, slot_idx "
            f"FROM parquet_scan({parquet_source(catalog, 'time_info')})"
        ).fetchdf()
    except Exception as exc:
        print(f"time_info unavailable ({exc}); using every stored time index.")
        return uniform_run(ids, None, None)
    if frame.empty:
        return uniform_run(ids, None, None)
    symbols = sorted({int(value) for value in frame["symbol_idx"]})
    chosen = SYMBOL_INDEX if SYMBOL_INDEX in symbols else symbols[0]
    if chosen != SYMBOL_INDEX:
        print(f"symbol {SYMBOL_INDEX} is not in time_info {symbols}; using symbol {chosen}.")
    allowed = set(frame.loc[frame["symbol_idx"].astype(int) == chosen, "time_idx"].astype(int))
    ids = [time_id for time_id in ids if time_id in allowed] or ids
    where = {
        int(row.time_idx): (int(row.batch_idx), int(row.slot_idx))
        for row in frame.itertuples(index=False)
    }
    if not all(time_id in where for time_id in ids):
        return uniform_run(ids, None, None)
    batches = np.asarray([where[time_id][0] for time_id in ids], dtype=np.int64)
    slots = np.asarray([where[time_id][1] for time_id in ids], dtype=np.int64)
    return uniform_run(ids, batches, slots)


def load_cirs(con, catalog, time_ids: list[int]):
    source = parquet_source(catalog, "cirs")
    if not time_ids:
        raise RuntimeError(f"{DATABASE}.cirs has no time indices for RU {RU_ID} UE {UE_ID}")
    id_list = ", ".join(str(int(item)) for item in time_ids)
    return con.execute(
        "SELECT time_idx, ru_id, ue_id, ru_ant_el, ue_ant_el, cir_re, cir_im, cir_delay "
        f"FROM parquet_scan({source}) "
        f"WHERE ru_id = {RU_ID} AND ue_id = {UE_ID} AND time_idx IN ({id_list}) "
        "ORDER BY time_idx"
    ).fetchdf()


def comb_frequencies(rus) -> np.ndarray:
    """Baseband frequencies of the SRS comb, centered on DC."""
    scs_hz = SCS_HZ
    fft_size = FFT_SIZE
    if len(rus):
        spacing = float(rus.iloc[0]["subcarrier_spacing"] or 30.0)
        scs_hz = spacing * 1e3 if spacing < 1e3 else spacing
        size = int(rus.iloc[0]["fft_size"] or 0)
        if size > 0:
            fft_size = size
    occupied = min(fft_size, NUM_PRB * 12)
    tones = np.arange(COMB_OFFSET, occupied, COMB_SIZE, dtype=np.float64)
    return (tones - occupied / 2) * scs_hz


def _link_taps(frame, time_ids: list[int], rx_ports: list[tuple[int, int, int]]):
    """Pad one element's taps to ``[rx, slot, tap]``."""
    time_of = {time_id: index for index, time_id in enumerate(time_ids)}
    port_of = {port: index for index, port in enumerate(rx_ports)}
    grouped: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    for row in frame.itertuples(index=False):
        key = (time_of[int(row.time_idx)], port_of[as_tuple3(row.ru_ant_el)])
        real = np.asarray(row.cir_re, dtype=np.float32).reshape(-1)
        imag = np.asarray(row.cir_im, dtype=np.float32).reshape(-1)
        delay = np.asarray(row.cir_delay, dtype=np.float32).reshape(-1)
        count = min(real.size, imag.size, delay.size)
        grouped.setdefault(key, []).append((real[:count] + 1j * imag[:count], delay[:count]))
    width = max((sum(item[0].size for item in parts) for parts in grouped.values()), default=0)
    coeff = np.zeros((len(rx_ports), len(time_ids), width), dtype=np.complex64)
    delay = np.zeros((len(rx_ports), len(time_ids), width), dtype=np.float32)
    for (slot, port), parts in grouped.items():
        coeff[port, slot, : sum(part[0].size for part in parts)] = np.concatenate(
            [part[0] for part in parts]
        )
        delay[port, slot, : sum(part[1].size for part in parts)] = np.concatenate(
            [part[1] for part in parts]
        )
    return coeff, delay


def frequency_response(coeff: np.ndarray, delay: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Evaluate ``sum_m a_m exp(-j 2 pi f tau_m)`` as ``[rx, slot, tone]``."""
    n_rx, n_slot, _n_tap = coeff.shape
    response = np.zeros((n_rx, n_slot, freqs.size), dtype=np.complex64)
    for start in range(0, n_slot, 4):
        stop = min(start + 4, n_slot)
        phase = np.exp(-1j * 2.0 * np.pi * delay[:, start:stop, :, None] * freqs)
        response[:, start:stop] = np.sum(coeff[:, start:stop, :, None] * phase, axis=2).astype(
            np.complex64
        )
    return response


def add_noise(response: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add complex white Gaussian noise to a channel response at a given SNR.

    The SNR is per sample: the mean power of ``response`` over all antennas,
    slots, and tones divided by the variance of the noise added to each sample.
    It is set before the delay and Doppler FFTs, which then add processing gain.

    Args:
        response: Channel on the SRS comb, ``[antenna, slot, tone]``, complex.
        snr_db: Per-sample signal-to-noise ratio in decibels.
        rng: Random generator that draws the noise.

    Returns:
        ``response`` plus noise, same shape, ``complex64``.
    """
    signal_power = float(np.mean(np.abs(response) ** 2))
    noise_power = signal_power / 10.0 ** (snr_db / 10.0)
    scale = np.sqrt(noise_power / 2.0)
    noise = scale * (
        rng.standard_normal(response.shape) + 1j * rng.standard_normal(response.shape)
    )
    return (response + noise).astype(np.complex64)


def slot_rate_hz(rus) -> float:
    """OFDM slot rate, ``scs / 15``, in hertz."""
    spacing = 30.0
    if len(rus):
        spacing = float(rus.iloc[0]["subcarrier_spacing"] or 30.0)
    scs = spacing * 1e3 if spacing < 1e3 else spacing
    return scs / 15.0


def slot_index(
    con, catalog, time_ids: list[int]
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Batch and slot of each CIR time index.

    Args:
        con: DuckDB connection.
        catalog: Iceberg catalog that holds ``time_info``.
        time_ids: Time indices of the CIR samples.

    Returns:
        The batch and slot of each sample, ``[sample]``, and whether they come
        from a ``time_info`` that covers every time index. Otherwise the time
        indices stand in for slot numbers in batch 0. That is the mapping
        ``selected_times`` uses to space the samples, but nothing confirms it.
    """
    fallback = (np.zeros(len(time_ids), dtype=int), np.asarray(time_ids, dtype=int), False)
    try:
        frame = con.execute(
            "SELECT time_idx, batch_idx, slot_idx "
            f"FROM parquet_scan({parquet_source(catalog, 'time_info')})"
        ).fetchdf()
    except Exception as exc:
        print(f"time_info has no slot index ({exc}); using the time indices as slot numbers.")
        return fallback
    if frame.empty:
        print("time_info is empty; using the time indices as slot numbers.")
        return fallback
    lookup = {
        int(row.time_idx): (int(row.batch_idx), int(row.slot_idx))
        for row in frame.itertuples(index=False)
    }
    if not all(time_id in lookup for time_id in time_ids):
        print("time_info does not cover every CIR time index; using the time indices as slot numbers.")
        return fallback
    batches = np.asarray([lookup[time_id][0] for time_id in time_ids], dtype=int)
    slots = np.asarray([lookup[time_id][1] for time_id in time_ids], dtype=int)
    return batches, slots, True


def routes_cover_slots(routes, batches: np.ndarray, slots: np.ndarray) -> bool:
    """True when every ``(batch, slot)`` lies inside each stored route.

    Args:
        routes: Stored ``route_positions`` values, one per moving object.
        batches: Batch of each sample, ``[sample]``.
        slots: Slot of each sample, ``[sample]``.

    Returns:
        False when a route is empty or ends before a sample's slot, so that
        reading positions there would repeat the last point.
    """
    for route in routes:
        for batch in np.unique(batches):
            last_slot = int(slots[batches == batch].max())
            if len(_batch_points(route, int(batch))) <= last_slot:
                return False
    return True


def monostatic_rate(length_m: np.ndarray, rate_hz: float) -> float | None:
    """Map a path-length series onto the ``f_D * λ / 2`` axis.

    The series uses the same scaling as the range axis and covers the slots of
    one window. A lengthening path is a negative velocity.
    """
    n = int(length_m.size)
    if n < 2 or rate_hz <= 0.0:
        return None
    segment = np.asarray(length_m, dtype=np.float64)
    if not np.isfinite(segment).all():
        return None
    factor = 1.0 if RANGE_MODE == "monostatic" else 0.5
    return -factor * float(segment[-1] - segment[0]) * rate_hz / (n - 1)


def direct_path_series(ru_pos, ue_route, batches, slots) -> np.ndarray:
    """Stored UE-RU length at each slot, on the same scale as the range axis."""
    ue = _positions_at(ue_route, batches, slots) * SCENE_TO_M
    ru = np.asarray(ru_pos, dtype=np.float64) * SCENE_TO_M
    scale = 0.5 if RANGE_MODE == "monostatic" else 1.0
    return scale * np.linalg.norm(ue - ru, axis=1)


def scatterer_path_m(ru_pos, ue_route, scatterers, batches, slots) -> dict[int, np.ndarray]:
    """``|RU - scatterer| + |scatterer - UE|`` at each slot, in meters."""
    ue = _positions_at(ue_route, batches, slots) * SCENE_TO_M
    ru = np.asarray(ru_pos, dtype=np.float64) * SCENE_TO_M
    scale = 0.5 if RANGE_MODE == "monostatic" else 1.0
    paths: dict[int, np.ndarray] = {}
    for row in scatterers.itertuples(index=False):
        place = _positions_at(row.route_positions, batches, slots) * SCENE_TO_M
        length = np.linalg.norm(ru - place, axis=1) + np.linalg.norm(ue - place, axis=1)
        paths[int(row.ID)] = scale * length
    return paths


def antenna_pairs(frame) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """``(RU element, UE element)`` pairs in index order.

    ``ALL_ANTENNAS`` keeps every pair; otherwise only the first pair is kept.
    """
    pairs = sorted({
        (as_tuple3(ru), as_tuple3(ue))
        for ru, ue in zip(frame["ru_ant_el"], frame["ue_ant_el"], strict=True)
    })
    if not pairs:
        raise RuntimeError("CIR has no antenna elements")
    return pairs if ALL_ANTENNAS else pairs[:1]


def parabolic_refine_1d(y: np.ndarray, peak_bin: int) -> float:
    """Sub-bin refinement of a 1D peak by parabolic interpolation.

    Args:
        y: 1D real array, such as a magnitude spectrum.
        peak_bin: Index of the coarse peak (argmax).

    Returns:
        Refined fractional bin index, clamped to ``[0, len(y) - 1]``.
    """
    n = len(y)
    if n < 3:
        return float(peak_bin)
    i = int(np.clip(peak_bin, 0, n - 1))
    y0 = y[i - 1] if i >= 1 else y[i]
    y1 = y[i]
    y2 = y[i + 1] if i + 1 < n else y[i]
    denom = y0 - 2 * y1 + y2
    if np.abs(denom) < 1e-12:
        return float(i)
    delta = 0.5 * (y0 - y2) / denom
    refined = i + np.clip(delta, -1.0, 1.0)
    return float(np.clip(refined, 0.0, n - 1))


def parabolic_refine_2d(
    z: np.ndarray, peak_vel_bin: int, peak_range_bin: int
) -> tuple[float, float]:
    """Sub-bin refinement of a 2D peak by 1D parabolic interpolation per axis.

    Args:
        z: 2D real array, ``[velocity bin, range bin]``.
        peak_vel_bin: Velocity (row) index of the coarse peak.
        peak_range_bin: Range (column) index of the coarse peak.

    Returns:
        Refined velocity bin index and refined range bin index.
    """
    vel_refined = parabolic_refine_1d(z[:, peak_range_bin], peak_vel_bin)
    range_refined = parabolic_refine_1d(z[peak_vel_bin, :], peak_range_bin)
    return vel_refined, range_refined


def cir_range_doppler(
    response: np.ndarray, spacing_hz: float, rate_hz: float, start: int = START_SLOT
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """Range-Doppler map and peak from one aperture of a comb channel response.

    Args:
        response: Channel on the SRS comb, ``[antenna, slot, tone]``, complex.
        spacing_hz: Frequency spacing between comb tones, in hertz.
        rate_hz: Slot rate, in hertz.
        start: First slot of the ``APERTURE_SLOTS``-slot aperture.

    Returns:
        Range axis in meters, velocity axis in m/s (``f_D * λ / 2``), the
        cropped peak-normalized magnitude ``[velocity bin, range bin]``, and the
        refined ``(range, velocity)`` of its peak.
    """
    aperture = response[:, start : start + APERTURE_SLOTS]
    if aperture.shape[1] < APERTURE_SLOTS:
        raise RuntimeError(
            f"{aperture.shape[1]} slots from slot {start} is fewer than "
            f"the {APERTURE_SLOTS}-slot aperture"
        )
    cleaned = aperture - aperture.mean(axis=1, keepdims=True)
    delay = np.fft.ifft(cleaned, n=FFT_SIZE_DELAY, axis=-1)
    doppler = np.fft.fftshift(np.fft.fft(delay, n=FFT_SIZE_DOPPLER, axis=1), axes=1)
    magnitude = np.sqrt(np.sum(np.abs(doppler) ** 2, axis=0))
    magnitude = magnitude / max(float(magnitude.max()), 1e-12)

    scale = 0.5 if RANGE_MODE == "monostatic" else 1.0
    wavelength = SPEED_OF_LIGHT / CARRIER_HZ
    range_bins = np.arange(FFT_SIZE_DELAY, dtype=np.float64) * (
        SPEED_OF_LIGHT * scale / (FFT_SIZE_DELAY * spacing_hz)
    )
    velocity_bins = np.fft.fftshift(np.fft.fftfreq(FFT_SIZE_DOPPLER, d=1.0 / rate_hz)) * (
        wavelength / 2.0
    )
    keep_r = range_bins <= MAX_RANGE_M
    keep_v = np.abs(velocity_bins) <= MAX_VELOCITY_MPS
    cropped = magnitude[np.ix_(keep_v, keep_r)]
    range_axis, velocity_axis = range_bins[keep_r], velocity_bins[keep_v]

    row, col = (int(i) for i in np.unravel_index(int(np.argmax(cropped)), cropped.shape))
    refined_v, refined_r = parabolic_refine_2d(cropped, row, col)
    peak = (
        float(np.interp(refined_r, np.arange(range_axis.size), range_axis)),
        float(np.interp(refined_v, np.arange(velocity_axis.size), velocity_axis)),
    )
    return range_axis, velocity_axis, cropped, peak


def aperture_truth(direct_series, scatter_series, start: int, rate_hz: float):
    """Ground truth of one aperture, on the axes of the map.

    Args:
        direct_series: UE-RU path length per slot, meters, ``[slot]``, or None.
        scatter_series: Path length per slot for each scatterer id.
        start: First slot of the aperture.
        rate_hz: Slot rate, in hertz.

    Returns:
        Direct-path ``(range, velocity)`` or ``None``, and a dict mapping each
        scatterer id to ``(range, velocity)``. Range is the mean path length
        over the aperture and velocity comes from its change.
    """
    window = slice(start, start + APERTURE_SLOTS)
    truth = None
    if direct_series is not None:
        direct = direct_series[window]
        rate = monostatic_rate(direct, rate_hz)
        if rate is not None:
            truth = (float(np.nanmean(direct)), rate)
    scatter: dict[int, tuple[float, float]] = {}
    for sid, series in scatter_series.items():
        rate = monostatic_rate(series[window], rate_hz)
        if rate is not None:
            scatter[sid] = (float(np.nanmean(series[window])), rate)
    return truth, scatter


def window_profiles(response: np.ndarray, start: int, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Range profile of one aperture before and after the zero-Doppler removal.

    The profile is the root-mean-square over the aperture's slots, then the
    root-sum-square over antennas, on the first ``n_bins`` range bins.
    """
    aperture = response[:, start : start + APERTURE_SLOTS]
    cleaned = aperture - aperture.mean(axis=1, keepdims=True)

    def profile(channel: np.ndarray) -> np.ndarray:
        power = np.abs(np.fft.ifft(channel, n=FFT_SIZE_DELAY, axis=-1)[..., :n_bins]) ** 2
        return np.sqrt(np.sum(np.mean(power, axis=1), axis=0))

    return profile(aperture), profile(cleaned)


def save_rd_animation(
    rd_maps, ranges_m, velocity, peaks, scatter, labels, path: Path
) -> None:
    """Animate the range-Doppler map of every window with its peak estimate.

    Args:
        rd_maps: Magnitude ``[window, velocity bin, range bin]``.
        ranges_m: Range axis in meters, ``[range bin]``.
        velocity: Velocity axis in m/s, ``[velocity bin]``.
        peaks: Estimated ``(range, velocity)`` of each window, ``[window, 2]``.
        scatter: Maps each scatterer id to ``(range, velocity)`` arrays, one
            value per window.
        labels: Slot span of each window, for titles.
        path: Output GIF.

    The range axis stops at ``RD_PLOT_MAX_RANGE_M`` and all frames share one
    color scale. Each frame prints the estimated range, the true range of every
    scatterer, and their difference.
    """
    shown_r = ranges_m <= RD_PLOT_MAX_RANGE_M
    images = 20.0 * np.log10(rd_maps[:, :, shown_r] + 1e-30)
    top = float(images.max())
    axis_r, axis_v = ranges_m[shown_r], velocity
    fig, ax = plt.subplots(figsize=(8, 5))
    artist = ax.imshow(
        images[0],
        origin="lower",
        aspect="auto",
        extent=(float(axis_r[0]), float(axis_r[-1]), float(axis_v[0]), float(axis_v[-1])),
        vmin=top - 40.0,
        vmax=top,
        cmap="viridis",
    )
    star, = ax.plot(
        [peaks[0, 0]], [peaks[0, 1]],
        marker="*", color="C1", ms=12, ls="none", label="estimate",
    )
    dots = {
        scatterer_id: ax.plot(
            [values[0][0]], [values[1][0]],
            marker="o", mfc=SCATTERER_COLOR, mec="white", ms=7, ls="none",
            label=f"scatterer {scatterer_id}",
        )[0]
        for scatterer_id, values in scatter.items()
    }
    ax.set_xlabel(
        "Bistatic range (R_TX + R_RX) [m]" if RANGE_MODE == "bistatic" else "Range [m]"
    )
    ax.set_ylabel("Velocity (f_D λ / 2) [m/s]")
    ax.legend(loc="upper right")
    fig.colorbar(artist, ax=ax, label="|range-Doppler| [dB]")
    title = ax.set_title("RU\nrange velocity", fontsize=9)
    fig.tight_layout()
    range_text = ax.text(
        0.02, 0.97, "", transform=ax.transAxes, ha="left", va="top", fontsize=8,
        color="white", bbox={"boxstyle": "round", "facecolor": "black", "alpha": 0.6, "lw": 0},
    )

    def draw(frame: int):
        artist.set_data(images[frame])
        star.set_data([peaks[frame, 0]], [peaks[frame, 1]])
        for scatterer_id, dot in dots.items():
            dot.set_data([scatter[scatterer_id][0][frame]], [scatter[scatterer_id][1][frame]])
        title.set_text(
            f"RU {RU_ID} UE {UE_ID}   {labels[frame]}\n"
            f"range {peaks[frame, 0]:.2f} m   velocity {peaks[frame, 1]:.2f} m/s"
        )
        estimated = peaks[frame, 0]
        lines = [f"estimated range {estimated:.2f} m"]
        for scatterer_id, (true_range, _velocity) in scatter.items():
            lines.append(
                f"true range (scatterer {scatterer_id}) {true_range[frame]:.2f} m, "
                f"offset from mesh origin {estimated - true_range[frame]:+.2f} m"
            )
        range_text.set_text("\n".join(lines))
        return (artist, star, title, range_text, *dots.values())

    animation = FuncAnimation(fig, draw, frames=len(images), interval=80, blit=False)
    animation.save(path, writer=PillowWriter(fps=12))
    plt.close(fig)


def save_range_animation(
    axis, before, after, peaks, truth_m, scatter_m, labels, path: Path
) -> None:
    """Animate the window-mean range profile, before and after clutter suppression.

    ``before`` and ``after`` are ``[window, range bin]`` on ``axis``; ``peaks``,
    ``truth_m``, and each ``scatter_m`` series hold one range per window. A NaN
    in ``truth_m`` means the direct path is unknown for that window and its line
    is hidden; ``truth_m`` is None or all NaN when no direct path is known.
    """
    before_db = 20.0 * np.log10(before + 1e-30)
    after_db = 20.0 * np.log10(after + 1e-30)
    peak = float(max(before_db.max(), after_db.max()))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    line_before, = ax.plot(axis, before_db[0], lw=1.2, label="before")
    line_after, = ax.plot(axis, after_db[0], lw=1.2, label="after clutter suppression")
    mark = ax.axvline(peaks[0], color="C1", ls="-", lw=1.0, label="range estimate")
    truth_line = None
    if truth_m is not None and np.isfinite(truth_m).any():
        known = bool(np.isfinite(truth_m[0]))
        truth_line = ax.axvline(
            truth_m[0] if known else float(axis[0]),
            color="C3", ls="--", lw=1.0, label="direct path",
        )
        truth_line.set_visible(known)
    scatter_lines = [
        (
            scatterer_id,
            ax.axvline(series[0], color="C2", ls=":", lw=1.4, label=f"scatterer {scatterer_id}"),
            series,
        )
        for scatterer_id, series in scatter_m.items()
    ]
    ax.set_xlim(float(axis[0]), float(axis[-1]))
    ax.set_ylim(peak - 60.0, peak + 3.0)
    ax.set_xlabel("Bistatic range (R_TX + R_RX) [m]" if RANGE_MODE == "bistatic" else "Range [m]")
    ax.set_ylabel("|range profile| [dB]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    title = ax.set_title("RU\nrange scatterers", fontsize=9)

    def draw(frame: int):
        line_before.set_ydata(before_db[frame])
        line_after.set_ydata(after_db[frame])
        mark.set_xdata([peaks[frame], peaks[frame]])
        if truth_line is not None:
            known = bool(np.isfinite(truth_m[frame]))
            truth_line.set_visible(known)
            if known:
                truth_line.set_xdata([truth_m[frame], truth_m[frame]])
        for _sid, line, series in scatter_lines:
            line.set_xdata([series[frame], series[frame]])
        bounce = ", ".join(
            f"s{sid} {series[frame]:.1f} m" for sid, _line, series in scatter_lines
        )
        title.set_text(
            f"RU {RU_ID} UE {UE_ID}   {labels[frame]}\n"
            f"range {peaks[frame]:.2f} m   {bounce}"
        )
        artists = [line_before, line_after, mark, title]
        artists += [line for _sid, line, _series in scatter_lines]
        return (*artists, *([truth_line] if truth_line is not None else []))

    animation = FuncAnimation(fig, draw, frames=before.shape[0], interval=80, blit=False)
    fig.tight_layout()
    animation.save(path, writer=PillowWriter(fps=12))
    plt.close(fig)


def save_gif(
    response, spacing_hz, rate_hz, direct_series, scatter_series, rd_path: Path, range_path: Path
) -> None:
    """Animate the range-Doppler map and the range profile of every sliding aperture.

    Windows start every ``WINDOW_STEP`` slots and span ``APERTURE_SLOTS`` slots.
    The range-Doppler frames also print the estimated and true ranges.
    """
    n_slots = int(response.shape[1])
    if n_slots < APERTURE_SLOTS:
        raise RuntimeError(f"{n_slots} slots is fewer than the {APERTURE_SLOTS}-slot window")
    starts = np.arange(0, n_slots - APERTURE_SLOTS + 1, WINDOW_STEP)
    maps, peaks, velocities, ranges = [], [], [], []
    before, after = [], []
    scatter_r = {sid: np.zeros(starts.size) for sid in scatter_series}
    scatter_v = {sid: np.zeros(starts.size) for sid in scatter_series}
    direct_r = np.full(starts.size, np.nan)
    for index, start in enumerate(starts):
        range_m, velocity, rd_map, peak = cir_range_doppler(
            response, spacing_hz, rate_hz, start=int(start)
        )
        maps.append(rd_map)
        peaks.append(peak)
        ranges, velocities = range_m, velocity
        raw_profile, clean_profile = window_profiles(response, int(start), range_m.size)
        before.append(raw_profile)
        after.append(clean_profile)
        truth, scatter = aperture_truth(direct_series, scatter_series, int(start), rate_hz)
        if truth is not None:
            direct_r[index] = truth[0]
        for sid in scatter_series:
            if sid in scatter:
                scatter_r[sid][index], scatter_v[sid][index] = scatter[sid]
            else:
                scatter_r[sid][index] = scatter_v[sid][index] = np.nan
    peaks = np.asarray(peaks, dtype=np.float64)
    labels = [f"slots {int(s)}-{int(s) + APERTURE_SLOTS - 1}" for s in starts]
    save_rd_animation(
        np.stack(maps),
        ranges,
        velocities,
        peaks,
        {sid: (scatter_r[sid], scatter_v[sid]) for sid in scatter_series},
        labels,
        rd_path,
    )
    print(f"wrote {rd_path} ({starts.size} windows, step {WINDOW_STEP} slots)")
    save_range_animation(
        ranges,
        np.stack(before),
        np.stack(after),
        peaks[:, 0],
        direct_r if direct_series is not None else None,
        scatter_r,
        labels,
        range_path,
    )
    print(f"wrote {range_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--s3_endpoint",
        default=DEFAULT_S3_ENDPOINT,
        help="URL of the S3 object store that holds the parquet files "
        f"(default {DEFAULT_S3_ENDPOINT})",
    )
    parser.add_argument(
        "--iceberg_uri",
        default=DEFAULT_ICEBERG_URI,
        help=f"URI of the Iceberg REST catalog (default {DEFAULT_ICEBERG_URI})",
    )
    args = parser.parse_args(argv)
    s3_endpoint = args.s3_endpoint.strip()
    iceberg_uri = args.iceberg_uri.strip()
    if not s3_endpoint or not iceberg_uri:
        parser.error("--s3_endpoint and --iceberg_uri must not be empty")
    print(f"S3 endpoint {s3_endpoint}, catalog {iceberg_uri}")

    catalog = open_catalog(iceberg_uri, s3_endpoint)
    con = open_duckdb(s3_endpoint)
    rus, ues, scatterers = load_positions(con, catalog)
    _print_positions(rus, ues, scatterers)

    time_ids, slot_step = selected_times(con, catalog)
    print(f"CIR times: {len(time_ids)} sample(s), {slot_step} slot(s) apart")
    if not time_ids:
        print("No CIR times to read.")
        return 1
    cirs = load_cirs(con, catalog, time_ids)
    print(f"CIR rows: {len(cirs)}")
    if cirs.empty:
        return 1

    freqs = comb_frequencies(rus)
    spacing_hz = float(freqs[1] - freqs[0])
    print(f"Comb: {freqs.size} tones, spacing {spacing_hz:.0f} Hz")

    channels = []
    for ru_ant, ue_ant in antenna_pairs(cirs):
        chosen = [
            as_tuple3(ru) == ru_ant and as_tuple3(ue) == ue_ant
            for ru, ue in zip(cirs["ru_ant_el"], cirs["ue_ant_el"], strict=True)
        ]
        part = cirs.loc[chosen].reset_index(drop=True)
        print(f"Antenna: RU element {ru_ant}, UE element {ue_ant}")
        coeff, delay = _link_taps(part, time_ids, [ru_ant])
        channels.append(frequency_response(coeff, delay, freqs)[0])
    response = np.stack(channels, axis=0)
    if SNR_DB is not None:
        response = add_noise(response, SNR_DB, np.random.default_rng(NOISE_SEED))
        print(f"Added white Gaussian noise: per-sample SNR {SNR_DB:g} dB, seed {NOISE_SEED}")

    rate_hz = slot_rate_hz(rus) / slot_step
    range_m, velocity, rd_map, peak = cir_range_doppler(response, spacing_hz, rate_hz)
    print(
        f"RU {RU_ID} UE {UE_ID}: H {tuple(response.shape)}, "
        f"Doppler FFT {APERTURE_SLOTS} of {response.shape[1]} slots from slot {START_SLOT}"
    )
    print(f"Peak: range {peak[0]:.2f} m, velocity {peak[1]:+.2f} m/s")
    print(
        f"Bin: {range_m[1] - range_m[0]:.3f} m, "
        f"{abs(float(velocity[1] - velocity[0])):.3f} m/s"
    )

    batches, slots, from_time_info = slot_index(con, catalog, time_ids)
    ru_row = rus.loc[rus["ID"].astype(int) == RU_ID]
    ue_row = ues.loc[ues["ID"].astype(int) == UE_ID]
    direct_series, scatter_series = None, {}
    if not ru_row.empty and not ue_row.empty:
        ru_pos = _xyz(ru_row.iloc[0]["position"])
        if ru_pos is not None:
            route = ue_row.iloc[0]["route_positions"]
            routes = [route, *scatterers["route_positions"]]
            if from_time_info or routes_cover_slots(routes, batches, slots):
                direct_series = direct_path_series(ru_pos, route, batches, slots)
                scatter_series = scatterer_path_m(ru_pos, route, scatterers, batches, slots)
            else:
                print(
                    "Ground truth omitted: the time indices do not fit the stored routes "
                    "and time_info cannot map them to slots."
                )
    truth, scatter = aperture_truth(direct_series, scatter_series, START_SLOT, rate_hz)
    if truth is not None:
        print(f"Direct path: {truth[0]:.2f} m, {truth[1]:+.2f} m/s")
    for sid, (rng, vel) in scatter.items():
        print(f"Scatterer {sid}: {rng:.2f} m, {vel:+.2f} m/s")

    out_dir = OUT_DIR.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    key = f"ru{RU_ID}_ue{UE_ID}"
    aperture_ids = time_ids[START_SLOT : START_SLOT + APERTURE_SLOTS]
    saved = {
        "frequencies_hz": freqs,
        "time_idx": np.asarray(aperture_ids, dtype=np.int32),
        "time_idx_all": np.asarray(time_ids, dtype=np.int32),
        f"h_comb_{key}": response[:, START_SLOT : START_SLOT + APERTURE_SLOTS],
        "range_m": range_m,
        "velocity_mps": velocity,
        f"rd_map_{key}": rd_map,
        f"peak_range_m_{key}": np.asarray(peak[0], dtype=np.float64),
        f"peak_velocity_mps_{key}": np.asarray(peak[1], dtype=np.float64),
    }
    if truth is not None:
        saved[f"direct_path_m_{key}"] = np.asarray(truth[0], dtype=np.float64)
        saved[f"direct_path_velocity_mps_{key}"] = np.asarray(truth[1], dtype=np.float64)
    for sid, (rng, vel) in scatter.items():
        saved[f"scatterer_range_m_{sid}"] = np.asarray(rng, dtype=np.float64)
        saved[f"scatterer_velocity_mps_{sid}"] = np.asarray(vel, dtype=np.float64)

    save_gif(
        response,
        spacing_hz,
        rate_hz,
        direct_series,
        scatter_series,
        out_dir / "range-doppler.gif",
        out_dir / "range.gif",
    )
    npz_path = out_dir / "rd_map.npz"
    np.savez(npz_path, **saved)
    print(f"wrote {npz_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

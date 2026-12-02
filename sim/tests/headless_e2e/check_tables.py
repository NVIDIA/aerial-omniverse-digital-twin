#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Value laws of the tables a finished run leaves behind.

The end-to-end cases check that a run finishes and that its tables have
rows.  Nothing has ever read the values in them, so a table full of
not-a-number passes today.  This reads three laws off the tables of a
finished run:

FINITE    every amplitude, delay and frequency-response value is a
          finite number, and no delay is negative.
KEYS      a time sample, radio unit, user and antenna element pair name
          at most one row of each table; read on each of the tap and bin
          tables that exists, so one written alone is still checked.
FOURIER   where a row of taps and a row of frequency bins carry the same
          key, the bins are the transform of the taps: bin k equals the
          sum over the taps of a * exp(-2j*pi*f_k*tau), divided by the
          square root of the transform size, with f_k the offset of bin
          k from the centre bin.

DELAY     where the path table was written, every exported path has a
          tap of the same time sample, link and element position whose
          delay is the length of the exported polyline over c, within
          10 ps (3 mm); a row's class is the set of interactions it
          carries, and the verdict is read per class.  In fast mode the
          exported path is the one between the panel centres while the
          taps are per element pair, so the bound widens by the two
          panels' apertures over c (the path length of every specular
          class moves by at most the end points' offsets).

The transform law is reported as a power ratio in dB (the error energy
over the response energy) per row, and gated on the worst of them.  The
residual it never reaches zero on is the response of the materials
across the band: the taps carry one amplitude, taken at the carrier,
while the bins carry the material's own value at each bin.

A class of the delay law that is red on the day it is written is
registered in known_failures.json beside this file with the measured
value and two-sided bounds, the way the solver's conformance registry
does it: the class is still printed as a failure, named with its entry,
and it leaves the exit code alone as long as its worst value stays
inside the registered bounds.  Every other class is gated.

One class of row is counted apart rather than gated: a row whose taps
repeat, value for value, the taps of an earlier time sample of the same
link and element pair while its frequency bins do not.  Those are the
symbols after the first of a slot, whose bins follow each symbol's pose
while the taps of the slot are written once and repeated; the transform
of one symbol's taps cannot reproduce another symbol's bins, and the
count and the worst ratio are printed so the size of it stays visible.

Usage:
    check_tables.py --host H --port P --database D [--rows N] [--known-failures F]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, cast

import numpy as np
import numpy.typing as npt
from clickhouse_driver import Client

# The worst power ratio the transform law tolerates on a gated row.  The
# band-edge material response sets the floor: the bins carry the per-bin
# material response while a tap carries one value at the carrier, so at
# the shipped band and materials a true row measures -29.5 dB at worst over
# the first 64 rows of one run and -33.3 dB over 256 rows of a 1 x 1110 run
# (-38.2 dB on the small shapes).  A break of the transform convention (a
# missing or a doubled carrier term) lands at 0 dB and above (+3.0 dB
# measured with the exponent sign flipped), so the gate sits between the
# two rather than at either: 9.5 dB below the worst true row, 23 dB above a
# broken convention.  Set from the measurement, not from a law.
FOURIER_GATE_DB = -20.0

# The worst distance, in seconds, between a tap and the exported polyline
# of its path: 10 ps is 3 mm, thirty times the rounding of a point stored
# in single precision centimetres at a kilometre, and measured worst rows
# of the specular classes sit below 2 ps.
DELAY_BOUND_S = 1e-11

Key = Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int]]
KEY_COLUMNS = "time_idx, ru_id, ue_id, ru_ant_el, ue_ant_el"

# Length of a path's polyline in metres over c: the points are stored in
# centimetres, and the sum is taken in double precision by the database.
_POLYLINE_S = (
    "arraySum(arrayMap((p, q) -> sqrt(pow(p.1 - q.1, 2) + pow(p.2 - q.2, 2)"
    " + pow(p.3 - q.3, 2)), arraySlice(points, 1, length(points) - 1),"
    " arraySlice(points, 2, length(points) - 1))) / 100.0 / 299792458.0"
)
# The class of a path: its interactions, sorted and joined, the emission
# and reception ends left out, so a line of sight reads as the empty class.
_PATH_CLASS = (
    "arrayStringConcat(arraySort(arrayDistinct(arrayFilter("
    "t -> t NOT IN ('emission', 'reception'),"
    " arrayMap(x -> toString(x), interaction_types)))), '+')"
)
# The join of a path row to the tap row of the same time sample, link and
# element position: the path table keys element positions, the tap table
# keys positions and polarisation, so the first two components match.
_SAME_POSITION = (
    "r.time_idx = c.time_idx AND r.ru_id = c.ru_id AND r.ue_id = c.ue_id"
    " AND r.rp.1 = c.ru_ant_el.1 AND r.rp.2 = c.ru_ant_el.2"
    " AND r.up.1 = c.ue_ant_el.1 AND r.up.2 = c.ue_ant_el.2"
)


def _finite_failures(client: Client, table: str, columns: Sequence[str]) -> List[str]:
    """Return one message per column of the table holding a bad value."""
    failures: List[str] = []
    for column in columns:
        bad = client.execute(
            f"SELECT count() FROM {table} "
            f"WHERE arrayExists(v -> NOT isFinite(v), {column})"
        )[0][0]
        if bad:
            failures.append(f"{table}.{column}: {bad} row(s) hold a non-finite value")
    return failures


def check_finite(client: Client, database: str, present: Sequence[str]) -> List[str]:
    """Check every value the written tables carry is a finite number."""
    failures: List[str] = []
    if "cirs" in present:
        failures += _finite_failures(
            client, f"{database}.cirs", ("cir_re", "cir_im", "cir_delay")
        )
        negative = client.execute(
            f"SELECT count() FROM {database}.cirs "
            "WHERE arrayExists(v -> v < 0, cir_delay)"
        )[0][0]
        if negative:
            failures.append(
                f"{database}.cirs.cir_delay: {negative} row(s) hold a negative delay"
            )
    if "cfrs" in present:
        failures += _finite_failures(client, f"{database}.cfrs", ("cfr_re", "cfr_im"))
    if "raypaths" in present:
        failures += _finite_failures(
            client, f"{database}.raypaths", ("ampl_re", "ampl_im")
        )
        bad_points = client.execute(
            f"SELECT count() FROM {database}.raypaths WHERE arrayExists("
            "p -> NOT isFinite(p.1) OR NOT isFinite(p.2) OR NOT isFinite(p.3), points)"
        )[0][0]
        if bad_points:
            failures.append(
                f"{database}.raypaths.points: {bad_points} row(s) hold a non-finite point"
            )
    return failures


def check_keys(client: Client, database: str, keyed: Sequence[str]) -> List[str]:
    """Check no key names two rows of the same table, for every keyed table given."""
    failures: List[str] = []
    for table in keyed:
        rows, keys = client.execute(
            f"SELECT count(), uniqExact(({KEY_COLUMNS})) FROM {database}.{table}"
        )[0]
        if rows != keys:
            failures.append(
                f"{database}.{table}: {rows} rows carry {keys} distinct keys"
            )
    return failures


def _radio_units(client: Client, database: str) -> Dict[int, Tuple[float, int]]:
    """Return the subcarrier spacing and transform size of every radio unit."""
    return {
        int(row[0]): (float(row[1]), int(row[2]))
        for row in client.execute(
            f"SELECT ID, subcarrier_spacing, fft_size FROM {database}.rus"
        )
    }


def _ratio_db(
    taps: npt.NDArray[np.complex128],
    delays: npt.NDArray[np.float64],
    bins: npt.NDArray[np.complex128],
    spacing: float,
) -> float:
    """Return the error energy of the transform law over the bin energy, in dB."""
    size = bins.size
    energy = float(np.sum(np.abs(bins) ** 2))
    if energy <= 0.0:
        return float("-inf")
    offsets = (np.arange(size) - size // 2) * spacing
    phase = np.exp(-2j * np.pi * np.outer(offsets, delays))
    transform = phase.dot(taps) / np.sqrt(size)
    return float(10.0 * np.log10(float(np.sum(np.abs(bins - transform) ** 2)) / energy))


def _as_key(row: Sequence[object]) -> Key:
    """Return the table key of a row, as a hashable tuple."""
    ru_el = cast(Sequence[int], row[3])
    ue_el = cast(Sequence[int], row[4])
    return (
        cast(int, row[1]),
        cast(int, row[2]),
        (ru_el[0], ru_el[1], ru_el[2]),
        (ue_el[0], ue_el[1], ue_el[2]),
    )


def check_fourier(client: Client, database: str, rows: int) -> Tuple[List[str], str]:
    """Check the frequency bins are the transform of the taps of the same key.

    The rows are read link by link and element pair by element pair, so
    every time sample of the first links is seen and the repeated-tap
    rows described at the top of this file are found rather than missed
    by a cut that reads one time sample of many links.
    """
    units = _radio_units(client, database)
    order = f"ru_id, ue_id, ru_ant_el, ue_ant_el, time_idx LIMIT {rows}"
    taps = client.execute(
        f"SELECT {KEY_COLUMNS}, cir_re, cir_im, cir_delay "
        f"FROM {database}.cirs ORDER BY {order}"
    )
    bins = {
        _as_key(row) + (int(row[0]),): row
        for row in client.execute(
            f"SELECT {KEY_COLUMNS}, cfr_re, cfr_im FROM {database}.cfrs ORDER BY {order}"
        )
    }

    seen: Dict[Tuple[Key, bytes], bytes] = {}
    gated: List[float] = []
    repeated: List[float] = []
    failures: List[str] = []
    matched = 0
    for row in taps:
        key = _as_key(row) + (int(row[0]),)
        other = bins.get(key)
        if other is None:
            continue
        matched += 1
        spacing, size = units[int(row[1])]
        tap = np.asarray(row[5], dtype=np.float64) + 1j * np.asarray(row[6], np.float64)
        delays = np.asarray(row[7], dtype=np.float64)
        response = np.asarray(other[5], dtype=np.float64) + 1j * np.asarray(
            other[6], np.float64
        )
        if response.size != size:
            failures.append(f"{key}: {response.size} bins, transform size is {size}")
            continue
        if tap.size == 0:
            continue
        ratio = _ratio_db(tap, delays, response, spacing)
        if ratio == float("-inf"):
            continue
        fingerprint = (_as_key(row), tap.tobytes() + delays.tobytes())
        moved = seen.get(fingerprint)
        seen[fingerprint] = response.tobytes()
        if moved is not None and moved != response.tobytes():
            repeated.append(ratio)
            continue
        gated.append(ratio)
        if ratio > FOURIER_GATE_DB:
            failures.append(f"{key}: transform error {ratio:.2f} dB")

    if taps and bins and not matched:
        failures.append("no row of taps shares a key with a row of bins")
    note = (
        f"matched rows {matched}; gated rows {len(gated)}"
        + (f", worst {max(gated):.2f} dB" if gated else "")
        + f"; repeated-tap rows {len(repeated)}"
        + (f", worst {max(repeated):.2f} dB" if repeated else "")
    )
    return failures, note


Waiver = Tuple[str, float, float]


def load_known_failures(path: Path) -> Dict[str, Waiver]:
    """Return the registered delay-law waivers by path class.

    Each entry of the registry names the law, the classes it covers and
    the two-sided bounds its worst value has to stay inside; the entry's
    id is what the report prints beside the failing class.
    """
    if not path.is_file():
        return {}
    registry = json.loads(path.read_text(encoding="utf-8"))
    waivers: Dict[str, Waiver] = {}
    for finding, entry in registry.get("findings", {}).items():
        if entry.get("law") != "DELAY":
            continue
        low, high = entry["bounds"]["worst_s"]
        for path_class in entry["classes"]:
            waivers[path_class] = (finding, float(low), float(high))
    return waivers


def _aperture_s(client: Client, database: str) -> float:
    """Return the two panels' largest element offsets from centre, summed, over c.

    Fast mode traces the panel centres and derives the per-pair records,
    so a tap's path length differs from the exported centre path by at
    most the offsets of its two elements; the widest offset of the radio
    units' panels plus the widest of the users' bounds every pair.
    """
    offsets = {
        int(row[0]): float(row[1]) / 100.0
        for row in client.execute(
            "SELECT panel_id, sqrt(pow((num_loc_antenna_horz - 1) / 2"
            " * antenna_spacing_horz, 2) + pow((num_loc_antenna_vert - 1) / 2"
            f" * antenna_spacing_vert, 2)) FROM {database}.panels"
        )
    }
    widest = []
    for table in ("rus", "ues"):
        used = client.execute(f"SELECT arrayJoin(panel) FROM {database}.{table}")
        widest.append(max((offsets.get(int(row[0]), 0.0) for row in used), default=0.0))
    return sum(widest) / 299792458.0


def check_delay(
    client: Client, database: str, waivers: Dict[str, Waiver], fast_mode: bool
) -> Tuple[List[str], List[str], str]:
    """Check every exported path has a tap at the delay of its polyline.

    Returns the failures, the failures a registered entry covers, and a
    note with the bound and the per-class worst values.  A path whose
    link and element position have no tap row at all is counted in the
    note rather than gated: the two tables are cut by different budgets.
    """
    bound = DELAY_BOUND_S + (_aperture_s(client, database) if fast_mode else 0.0)
    per_class = client.execute(
        f"SELECT cls, count(), countIf(err > {bound}), max(err) FROM ("
        "SELECT r.cls AS cls, arrayMin(arrayMap(d -> abs(d - r.tof), c.cir_delay))"
        " AS err FROM (SELECT time_idx, ru_id, ue_id, ru_ant_el AS rp, ue_ant_el AS up,"
        f" {_PATH_CLASS} AS cls, {_POLYLINE_S} AS tof FROM {database}.raypaths"
        " WHERE length(points) >= 2) AS r"
        f" INNER JOIN {database}.cirs AS c ON {_SAME_POSITION}"
        " WHERE length(c.cir_delay) > 0) GROUP BY cls ORDER BY cls"
    )
    unmatched = client.execute(
        "SELECT count() FROM (SELECT time_idx, ru_id, ue_id, ru_ant_el AS rp,"
        f" ue_ant_el AS up FROM {database}.raypaths) AS r"
        f" LEFT ANTI JOIN {database}.cirs AS c ON {_SAME_POSITION}"
    )[0][0]

    failures: List[str] = []
    known: List[str] = []
    notes: List[str] = [f"{'fast' if fast_mode else 'slow'} mode, bound {bound:.3g} s"]
    for path_class, rows, beyond, worst in per_class:
        label = str(path_class) or "line-of-sight"
        notes.append(f"{label} {rows} rows, worst {float(worst):.3g} s")
        if not beyond:
            if path_class in waivers:
                notes.append(f"{waivers[path_class][0]} did not reproduce on {label}")
            continue
        message = (
            f"{label}: {beyond} of {rows} path(s) have no tap within"
            f" {bound:.3g} s of the exported polyline, worst {float(worst):.3g} s"
        )
        waiver = waivers.get(path_class)
        if waiver is None:
            failures.append(message)
        elif waiver[1] <= float(worst) <= waiver[2]:
            known.append(f"{waiver[0]}: {message} (registered bounds {waiver[1:]})")
        else:
            failures.append(
                f"{message}, outside the bounds {waiver[1:]} of {waiver[0]}"
            )
    notes.append(f"paths without a tap row {unmatched}")
    return failures, known, "; ".join(notes)


def main(argv: Sequence[str]) -> int:
    """Read the laws off one run's tables and report them one line each."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--database", required=True)
    parser.add_argument(
        "--rows",
        type=int,
        default=256,
        help="rows of taps to put through the transform law",
    )
    parser.add_argument(
        "--known-failures",
        type=Path,
        default=Path(__file__).with_name("known_failures.json"),
        help="registry of the delay-law classes that are known to fail",
    )
    parser.add_argument(
        "--fast-mode",
        action="store_true",
        help="the run traced panel centres: widen the delay bound by the apertures",
    )
    args = parser.parse_args(argv)

    laws: List[Tuple[str, List[str], List[str], str]] = []
    with Client(host=args.host, port=args.port) as client:
        present = sorted(
            name for (name,) in client.execute(f"SHOW TABLES FROM {args.database}")
        )
        written = [t for t in ("raypaths", "cirs", "cfrs") if t in present]
        if not written:
            print("[tables] no opt-in table was written: nothing to read")
            return 0
        laws.append(("FINITE", check_finite(client, args.database, written), [], ""))
        # The key law holds per table, so it is read on whichever of the
        # two keyed tables exists; only the transform law needs both.
        keyed = [t for t in ("cirs", "cfrs") if t in written]
        if keyed:
            keys_failures = check_keys(client, args.database, keyed)
            laws.append(("KEYS", keys_failures, [], "tables " + ", ".join(keyed)))
        if {"cirs", "cfrs"} <= set(written):
            failures, note = check_fourier(client, args.database, args.rows)
            laws.append(("FOURIER", failures, [], note))
        if {"raypaths", "cirs"} <= set(written):
            failures, known, note = check_delay(
                client,
                args.database,
                load_known_failures(args.known_failures),
                args.fast_mode,
            )
            laws.append(("DELAY", failures, known, note))

    bad = 0
    for name, failures, known, note in laws:
        parts = [f"FAIL ({len(failures)})"] if failures else []
        if known:
            ids = sorted({line.split(":", maxsplit=1)[0] for line in known})
            parts.append(f"FAIL (known: {', '.join(ids)})")
        verdict = " and ".join(parts) or "PASS"
        print(f"[tables] {name}: {verdict}{(' -- ' + note) if note else ''}")
        for line in (failures + known)[:5]:
            print(f"[tables]   {line}")
        bad += len(failures)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

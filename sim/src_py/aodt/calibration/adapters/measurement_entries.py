# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks on the calibration inputs as written in the YAML, before any download.

Measurement files and GPX routes are downloaded into one folder under their
file name; every RU and UE of the scene is measured, once per link, and every
measured UE follows a GPX route of its own with pathfinding off.
"""

import logging
import os
import posixpath
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import gpxpy
import gpxpy.gpx

from aodt.calibration.models import MeasurementLink
from aodt.fetcher.s3_handler import _is_local_file
from aodt.fetcher.sim_config_parser import GPXConfig, SimConfigContainer

__all__ = [
    "gpx_time_order_errors",
    "log_calibration_input_sources",
    "measurement_entry_errors",
    "node_id_errors",
    "read_gpx_times",
    "scene_input_files",
]


def log_calibration_input_sources(paths: List[str], bucket: Optional[str]) -> None:
    """Log, before any download, whether each input is read locally or from S3.

    Mirrors the downloader's rule: an existing local file wins over an S3 key
    of the same name, and without a bucket every path is local.
    """
    for path in paths:
        name = os.path.basename(path)
        if not bucket or _is_local_file(path):
            logging.info(f"calibration input {name} <- LOCAL {os.path.abspath(path)}")
        else:
            logging.info(f"calibration input {name} <- S3 {bucket}/{path}")


def node_id_errors(sim_config: SimConfigContainer) -> List[str]:
    """Every sim.RUs.add and sim.UEs.add entry has its own id.

    The scene keeps one node per id, so a repeated id drops all but one of
    its entries and the measurements of that id meet the wrong node.
    """
    errors = []
    for section, nodes in (
        ("RUs", sim_config.sim.RUs.add),
        ("UEs", sim_config.sim.UEs.add),
    ):
        counts = Counter(node.id for node in nodes)
        repeated = sorted(node_id for node_id, n in counts.items() if n > 1)
        if repeated:
            errors.append(
                f"[DUPLICATE_ID] sim.{section}.add lists id(s) {repeated} more "
                "than once; give each entry its own id"
            )
    return errors


def read_gpx_times(path: str) -> Optional[List[datetime]]:
    """Timestamps of a GPX route's trackpoints, one per mobility sample.

    Reads the points the mobility model samples: every track segment of two
    points or more, in file order. ``None`` when a point has no timestamp or
    the file does not parse; the mobility model reports an unreadable route.
    """
    try:
        with open(path, "r", encoding="utf-8") as gpx_file:
            gpx = gpxpy.parse(gpx_file)
    except (OSError, ValueError, gpxpy.gpx.GPXException):
        return None
    times = [
        point.time
        for track in gpx.tracks
        for segment in track.segments
        if len(segment.points) >= 2
        for point in segment.points
    ]
    if not times or any(time is None for time in times):
        return None
    return [time for time in times if time is not None]


def gpx_time_order_errors(ue_gpx_src: Dict[int, str]) -> List[str]:
    """Timestamped GPX routes of the measured UEs must strictly increase in time.

    ``ue_gpx_src`` maps each measured UE id to its local GPX file. A route
    whose timestamps go back or repeat gives the mobility model a negative or
    zero speed there, which turns the UE heading around. Routes without
    timestamps are not checked.
    """
    errors = []
    for ue_id, path in sorted(ue_gpx_src.items()):
        times = read_gpx_times(path)
        if times is None:
            continue
        bad = next((i for i in range(1, len(times)) if times[i] <= times[i - 1]), None)
        if bad is not None:
            errors.append(
                f"[GPX_TIME_ORDER] UE={ue_id} '{os.path.basename(path)}': "
                f"trackpoint {bad} time {times[bad].isoformat()} is not after "
                f"trackpoint {bad - 1} time {times[bad - 1].isoformat()}; GPX "
                "timestamps must strictly increase"
            )
    return errors


def _scene_errors(
    measurements: List[MeasurementLink],
    ru_ids: List[int],
    ue_gpx: Dict[int, GPXConfig],
) -> List[str]:
    """Every entry names a scene RU and UE, and every scene RU and UE is measured."""
    ue_ids = list(ue_gpx)
    errors: List[str] = []
    for entry in measurements:
        unknown = []
        if entry.ru_id not in ru_ids:
            unknown.append(f"RU {entry.ru_id} is not in sim.RUs (ids {sorted(ru_ids)})")
        if entry.ue_id not in ue_ids:
            unknown.append(f"UE {entry.ue_id} is not in sim.UEs (ids {sorted(ue_ids)})")
        if unknown:
            errors.append(
                f"[UNKNOWN_PAIR] RU={entry.ru_id} UE={entry.ue_id} "
                f"file='{os.path.basename(entry.measurement_file)}': "
                + ", ".join(unknown)
            )
    unmeasured_ues = sorted(set(ue_gpx) - {e.ue_id for e in measurements})
    if unmeasured_ues:
        errors.append(
            f"[UNMEASURED_UE] UEs {unmeasured_ues} have no cal.measurements entry; "
            "calibration needs every UE measured"
        )
    unmeasured_rus = sorted(set(ru_ids) - {e.ru_id for e in measurements})
    if unmeasured_rus:
        errors.append(
            f"[UNMEASURED_RU] RUs {unmeasured_rus} have no cal.measurements entry; "
            "calibration needs every RU measured"
        )
    return errors


def _gpx_errors(
    measurements: List[MeasurementLink], ue_gpx: Dict[int, GPXConfig]
) -> List[str]:
    """Every measured UE has its own GPX route with pathfinding off."""
    measured = sorted({e.ue_id for e in measurements} & set(ue_gpx))
    errors = [
        f"[STATIC_UE] UE={ue_id} has no GPX trajectory; calibration requires "
        "a GPX route for every measured UE"
        for ue_id in measured
        if not ue_gpx[ue_id].src
    ]
    # use_pathfinding without a gpx.src is only the parser default.
    errors += [
        f"[GPX_PATHFINDING] UE={ue_id}: calibration requires "
        "gpx.use_pathfinding: false"
        for ue_id in measured
        if ue_gpx[ue_id].src and ue_gpx[ue_id].use_pathfinding
    ]
    # The mobility model splits one GPX across the UEs that share it, so no
    # UE of the scene, measured or not, may share its route with another.
    ues_by_key: Dict[str, List[int]] = {}
    for ue_id, gpx in sorted(ue_gpx.items()):
        if gpx.src:
            ues_by_key.setdefault(gpx.src, []).append(ue_id)
    errors += [
        f"[SHARED_GPX] UEs {ues} share '{key}'; the mobility model splits one "
        "GPX across the UEs that share it, so calibration needs one GPX file "
        "per UE"
        for key, ues in ues_by_key.items()
        if len(ues) > 1
    ]
    # GPX routes land in one folder too: two different keys with one file
    # name would give both UEs the same route.
    gpx_by_name: Dict[str, Dict[str, List[int]]] = {}
    for ue_id in measured:
        key = ue_gpx[ue_id].src
        gpx_by_name.setdefault(os.path.basename(key), {}).setdefault(key, []).append(
            ue_id
        )
    return errors + [
        f"[DUPLICATE_FILENAME] '{name}' is used by "
        + ", ".join(f"UE={ue_id} '{key}'" for key, ues in keys.items() for ue_id in ues)
        + "; GPX files are downloaded into one folder, give each a unique name"
        for name, keys in gpx_by_name.items()
        if len(keys) > 1
    ]


def _file_errors(measurements: List[MeasurementLink]) -> List[str]:
    """One file per link, and no two files with one file name."""
    by_pair: Dict[Tuple[int, int], List[str]] = {}
    for entry in measurements:
        by_pair.setdefault((entry.ru_id, entry.ue_id), []).append(
            entry.measurement_file
        )
    errors = [
        f"[DUPLICATE_PAIR] RU={ru_id} UE={ue_id} is listed {len(files)} times: "
        f"{files}; one file per link"
        for (ru_id, ue_id), files in by_pair.items()
        if len(files) > 1
    ]
    by_name: Dict[str, List[MeasurementLink]] = {}
    for entry in measurements:
        by_name.setdefault(os.path.basename(entry.measurement_file), []).append(entry)
    return errors + [
        f"[DUPLICATE_FILENAME] '{name}' is used by "
        + ", ".join(
            f"RU={e.ru_id} UE={e.ue_id} '{e.measurement_file}'" for e in entries
        )
        + "; measurement files are downloaded into one folder, give each a "
        "unique name"
        for name, entries in by_name.items()
        if len(entries) > 1
    ]


def scene_input_files(sim_config: SimConfigContainer) -> List[Tuple[str, str]]:
    """Label and path of every scene input file the simulation config names.

    The map is named by a file inside its ``sim/`` folder, the folder the
    downloader fetches.
    """
    sim = sim_config.sim
    files = [
        (f"sim.{name}.default", base.default)
        for name, base in (
            ("Scenario", sim.Scenario),
            ("RUs", sim.RUs),
            ("UEs", sim.UEs),
            ("Panels", sim.Panels),
            ("Materials", sim.Materials),
            ("VegetationMaterials", sim.VegetationMaterials),
            ("Scatterers", sim.Scatterers),
        )
    ]
    files += [
        (f"sim.Panels.add id {p.id} panel_file", p.panel_file) for p in sim.Panels.add
    ]
    for name, materials in (
        ("Materials", sim.Materials),
        ("VegetationMaterials", sim.VegetationMaterials),
    ):
        files += [
            (f"sim.{name}.calibration.{kind}", path)
            for kind, paths in (
                ("definition", materials.calibration.definition),
                ("assignment", materials.calibration.assignment),
            )
            for path in paths
        ]
    vegetation = sim_config.gis.vegetation
    files += [("gis.vegetation.geojson", path) for path in vegetation.geojson]
    files += [
        ("gis.vegetation.vegetation_asset_path", path)
        for path in vegetation.vegetation_asset_path
    ]
    scene_url = sim_config.gis.scene.scene_url.rstrip("/")
    if scene_url:
        files.append(("gis.scene.scene_url map", f"{scene_url}/sim/master.usd"))
    return files


def _s3_scheme_errors(
    measurements: List[MeasurementLink],
    ue_gpx: Dict[int, GPXConfig],
    codebook_path: str,
    output_folder_key: str,
) -> List[str]:
    """Input paths and the output folder are S3 keys, never s3:// URIs."""
    measured = {e.ue_id for e in measurements}
    values = (
        [e.measurement_file for e in measurements]
        + [gpx.src for ue_id, gpx in sorted(ue_gpx.items()) if ue_id in measured]
        + [codebook_path, output_folder_key]
    )
    return [
        f"[S3_SCHEME] '{value}': write the key without s3:// and the bucket name"
        for value in values
        if value.strip().lower().startswith("s3://")
    ]


def _output_overlap_errors(
    output_folder_key: str,
    measurements: List[MeasurementLink],
    ue_gpx: Dict[int, GPXConfig],
    codebook_path: str,
    scene_files: Sequence[Tuple[str, str]],
) -> List[str]:
    """cal.output.folder_key must not equal, sit in, or contain an input folder.

    Local files and files at the bucket root have no S3 folder to overlap.
    """
    output = output_folder_key.strip("/")
    if not output:
        return []
    inputs = (
        [
            (f"RU={e.ru_id} UE={e.ue_id} measurement file", e.measurement_file)
            for e in measurements
        ]
        + [(f"UE={ue_id} GPX", gpx.src) for ue_id, gpx in sorted(ue_gpx.items())]
        + [("codebook", codebook_path)]
        + list(scene_files)
    )
    errors: List[str] = []
    for label, path in inputs:
        if not path or _is_local_file(path):
            continue
        folder = posixpath.dirname(path.strip("/"))
        if folder and (
            output == folder
            or output.startswith(folder + "/")
            or folder.startswith(output + "/")
        ):
            errors.append(
                f"[OUTPUT_OVERLAP] cal.output.folder_key '{output_folder_key}' "
                f"overlaps the folder '{folder}' of the {label} '{path}'; "
                "write the calibration output to a folder apart from its inputs"
            )
    return errors


def measurement_entry_errors(
    measurements: List[MeasurementLink],
    ru_ids: List[int],
    ue_gpx: Dict[int, GPXConfig],
    *,
    output_folder_key: str = "",
    codebook_path: str = "",
    scene_files: Sequence[Tuple[str, str]] = (),
    input_bucket: str = "",
    output_bucket: Optional[str] = None,
) -> List[str]:
    """Check the cal.measurements entries as written in the YAML.

    ``ru_ids`` are the sim.RUs ids; ``ue_gpx`` maps each sim.UEs id to its GPX
    source. ``output_folder_key`` (cal.output.folder_key) must not overlap the
    folder of any measurement file, GPX route, ``codebook_path`` or labeled
    ``scene_files`` path: the publish deletes every object under it that the
    run did not upload. The inputs are read from ``input_bucket`` and the
    output is published to ``output_bucket``; in different buckets they
    cannot overlap, and an unknown ``output_bucket`` (None) is checked.
    Returns every problem found, empty when the entries are valid.
    """
    errors = (
        _scene_errors(measurements, ru_ids, ue_gpx)
        + _gpx_errors(measurements, ue_gpx)
        + _file_errors(measurements)
        + _s3_scheme_errors(measurements, ue_gpx, codebook_path, output_folder_key)
    )
    if output_bucket is None or output_bucket == input_bucket:
        errors += _output_overlap_errors(
            output_folder_key, measurements, ue_gpx, codebook_path, scene_files
        )
    return errors

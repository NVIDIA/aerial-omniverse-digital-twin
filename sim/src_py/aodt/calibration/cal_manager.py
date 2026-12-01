# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Calibration setup and result-publication orchestration."""

# The seam logs with %-style arguments; the shared .pylintrc checks {}-style.

import logging
import math
import os
import shutil
import tempfile
import pprint
from copy import deepcopy
from omegaconf import MISSING

from aodt.sim.antenna_converter import to_emsolver_antenna_info
from aodt.connector.omni_messages import StartSimResult
from aodt.calibration.models import (
    SimConfigCalibration,
    require_codebook_path,
)
from aodt.calibration import CalTargets  # type: ignore[attr-defined]
from aodt.calibration.cal_records import CalibrationExportSettings, CalibrationParams
from aodt.calibration.adapters.config import to_time_axis
from aodt.calibration.adapters.prims import FetcherPrimContainer
from aodt.calibration.sim_config_merge import (
    validate_calibration_prim_contract,
    build_calibrated_sim_config,
)
from aodt.calibration.adapters import (
    resolve_campaign_extent,
    to_cal_output_target,
    to_cal_targets,
    to_cal_timeline,
    to_s3_access,
    prepare_prims_for_publish,
    upload_calibration_output_to_s3,
)
from aodt.calibration.adapters.output_debug import build_debug_output_writer
from aodt.calibration.adapters.measurements import validate_csv_consistency
from aodt.calibration.adapters.mobility import build_ue_baseline_angles
from aodt.calibration.codebook_ingest import (
    load_locked_codebook,
    scan_beam_ids,
)
from aodt.dt_server.simulation_objects_container import SimulationObjectsContainer
from aodt.fetcher.s3_handler import (
    handle_post_cal_sim_config_upload,
    normalize_s3_dir_prefix,
)
from aodt.fetcher.sim_config_parser import SimConfigContainer
from aodt.database.parquet_config import S3Config
from aodt.mobility import ReadOnlyUserVec  # type: ignore[attr-defined]
from aodt.emsolver import (  # type: ignore[attr-defined]
    AntennaInfo,
    PanelVec,
    PatternVec,
)
from aodt.utils.return_wrapper import Failure, Result, Success


# Staging directories this module minted with mkdtemp. A configured directory
# belongs to whoever configured it and is never removed. A minted one is
# removed when the run ends, unless its upload failed: then it leaves the set
# and stays on disk as the only copy of the artifacts.
_MINTED_STAGING_DIRS: set[str] = set()


def discard_minted_staging_dirs() -> None:
    """Remove every minted staging directory still held by this module."""
    # Clears every minted directory: one calibration runs per process at a
    # time. Key the set by run if runs ever overlap.
    while _MINTED_STAGING_DIRS:
        shutil.rmtree(_MINTED_STAGING_DIRS.pop(), ignore_errors=True)


def _make_run_output_dir(calib_params: CalibrationParams) -> str:
    """Create or reuse the local staging directory for run artifacts.

    A configured directory is created if needed. Otherwise, a temporary
    directory is created for an S3-backed run.

    Raises:
        RuntimeError: If neither a local directory nor an S3 target exists,
            or if the staging directory could not be created on disk.
    """
    configured = str(calib_params.export.local_staging_dir or "")
    if configured:
        try:
            os.makedirs(configured, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"Failed to create calibration staging directory "
                f"{configured!r}: {exc}"
            ) from exc
        return configured

    if calib_params.export.calibration_s3_config is None:
        raise RuntimeError(
            "Calibration artifact output is S3-only; configure "
            "calibration_s3_config instead of a local staging directory."
        )

    try:
        staging_dir = tempfile.mkdtemp(prefix="cal_staging_")
    except OSError as exc:
        raise RuntimeError(
            f"Failed to create a temporary calibration staging directory: {exc}"
        ) from exc
    _MINTED_STAGING_DIRS.add(staging_dir)
    logging.debug("Local staging directory: %s", staging_dir)
    return staging_dir


def _publish_display_root(calib_params: CalibrationParams) -> str:
    """Return the display-only publish location used in output summaries.

    An empty value tells the calibration core to show the local output
    directory instead.
    """
    s3_cfg = calib_params.export.calibration_s3_config
    if s3_cfg is None:
        return ""
    s3_access = calib_params.export.s3_access
    bucket = s3_access.bucket if s3_access is not None else ""
    return (
        f"s3://{bucket}/{s3_cfg.folder_key}" if bucket else f"s3://{s3_cfg.folder_key}"
    )


def require_one_frequency(ssr: StartSimResult) -> None:
    """Refuse RU carriers and RU/UE panel reference frequencies that differ.

    Every RU carrier and the reference frequency of every panel an RU or UE
    uses must agree within 1e-6 relative.

    Raises:
        ValueError: ``[FREQ_MISMATCH]`` listing each value and its source.
    """
    values: list[tuple[str, float]] = []
    for ru in getattr(ssr, "ru_infos", None) or []:
        panel_index = int(ru.panel_id[0])
        values.append((f"RU {ru.tx_id} carrier", float(ru.carrier_freq) / 1e6))
        values.append(
            (
                f"RU {ru.tx_id} panel {panel_index} reference_freq_mhz",
                float(ssr.panels[panel_index].reference_freq_mhz),
            )
        )
    for ue in getattr(ssr, "ue_infos", None) or []:
        panel_index = int(list(getattr(ue, "panel_id", None) or [0])[0])
        values.append(
            (
                f"UE {ue.rx_id} panel {panel_index} reference_freq_mhz",
                float(ssr.panels[panel_index].reference_freq_mhz),
            )
        )
    if any(not math.isclose(v, values[0][1], rel_tol=1e-6) for _, v in values):
        raise ValueError(
            "[FREQ_MISMATCH] "
            + ", ".join(f"{label}={value:.6f} MHz" for label, value in values)
        )


_BUILDING_MATERIAL_FIELDS = (
    "a",
    "b",
    "c",
    "d",
    "roughness_rms",
    "k_xpol",
    "scattering_coeff",
    "lambda_R",
    "thickness_m",
)
_VEGETATION_MATERIAL_FIELDS = (
    "A",
    "B",
    "C",
    "E",
    "G",
    "scattering_power_factor",
    "k_xpol",
)


def require_material_ranges(ssr: StartSimResult) -> None:
    """Refuse building or vegetation material parameters calibration cannot use.

    Every numeric parameter must be finite, a building scattering_coeff must
    lie in [0, 1] and a building roughness_rms must be >= 0.

    Raises:
        ValueError: ``[MATERIAL_RANGE]`` listing every offending parameter.
    """
    geometry = getattr(ssr, "geometry_info", None)
    if geometry is None:
        return
    problems: list[str] = []
    for materials, names in (
        (geometry.material_dict, _BUILDING_MATERIAL_FIELDS),
        (geometry.vegetation_material_ITUR_dict, _VEGETATION_MATERIAL_FIELDS),
    ):
        for material_name, (_, material) in materials.items():
            for name in names:
                value = float(getattr(material, name))
                if not math.isfinite(value):
                    problems.append(
                        f"material '{material_name}': {name}={value} outside finite values"
                    )
                elif names is _BUILDING_MATERIAL_FIELDS and (
                    (name == "scattering_coeff" and not 0.0 <= value <= 1.0)
                    or (name == "roughness_rms" and value < 0.0)
                ):
                    bound = "[0, 1]" if name == "scattering_coeff" else "[0, inf)"
                    problems.append(
                        f"material '{material_name}': {name}={value:g} outside {bound}"
                    )
    if problems:
        raise ValueError("[MATERIAL_RANGE] " + "; ".join(problems))


def require_single_element_ue_panels(ssr: StartSimResult) -> None:
    """Refuse a UE whose panel has more than one antenna element.

    Calibration models every UE as one antenna element.

    Args:
        ssr: StartSimResult with the scene panels and UE infos.

    Raises:
        ValueError: ``[UE_PANEL_NOT_SINGLE_ELEMENT]`` naming the UE, its panel
            index and the panel's element grid.
    """
    for ue in getattr(ssr, "ue_infos", None) or []:
        panel_ids = list(getattr(ue, "panel_id", None) or [0])
        panel_index = int(panel_ids[0])
        panel = ssr.panels[panel_index]
        n_hor = int(panel.num_loc_antenna_horz) or 1
        n_ver = int(panel.num_loc_antenna_vert) or 1
        if n_hor * n_ver != 1:
            raise ValueError(
                f"[UE_PANEL_NOT_SINGLE_ELEMENT] UE {ue.rx_id} uses panel "
                f"{panel_index} with {n_hor}x{n_ver} elements. Calibration needs "
                "a single-element (1x1) UE panel."
            )


def get_params_for_calibration(
    ssr: StartSimResult,
    cal_cfg: SimConfigCalibration,
    mobility_users: "ReadOnlyUserVec",
) -> tuple[CalibrationParams, PanelVec, PatternVec, AntennaInfo] | None:
    """Build calibration inputs from the simulation context.

    Args:
        ssr: StartSimResult with geometry and radio configuration.
        cal_cfg: Parsed calibration configuration.
        mobility_users: Read-only user vector from mobility state.

    Returns:
        Calibration parameters, converted panels, converted patterns, and
        antenna information on success. Returns ``None`` on failure. Antenna
        data is converted once and shared by scene input and native ray
        tracing.
    """
    if ssr.list_of_hashes is None or len(ssr.list_of_hashes) == 0 or not cal_cfg:
        logging.error(
            "get_params_for_calibration: requires both list_of_hashes and cal_cfg."
        )
        return None

    if cal_cfg.output is None:
        logging.error(
            "get_params_for_calibration: cal.output is required (S3 folder_key); "
            "calibration has no local-only output mode."
        )
        return None
    if not str(getattr(cal_cfg.output, "folder_key", "") or "").strip():
        logging.error(
            "get_params_for_calibration: cal.output.folder_key must be a "
            "non-empty string."
        )
        return None

    require_single_element_ue_panels(ssr)
    require_one_frequency(ssr)
    require_material_ranges(ssr)

    antenna_info, ret = to_emsolver_antenna_info(ssr.panels, ssr.patterns)
    if ret != 0:
        logging.error(f"to_emsolver_antenna_info returned {ret}")
        return None

    # Convert external types only after validating required inputs so malformed
    # input produces the intended validation failure.
    calib_target = to_cal_targets(cal_cfg.targets)
    timeline = to_cal_timeline(cal_cfg.timeline)
    native = cal_cfg.native
    # A missing cal.targets takes the YAML default (Materials on).
    native.targets = calib_target if calib_target is not None else CalTargets()
    native.ue_baseline_angles = build_ue_baseline_angles(
        mobility_users,
        getattr(ssr, "ue_infos", None),
        meters_per_unit=float(getattr(ssr.geometry_info, "meters_per_unit", 1.0)),
    )
    calib_params = CalibrationParams(
        native=native,
        time_axis=to_time_axis(
            timeline,
            [
                len(rows)
                for ue_id, rows in native.ue_baseline_angles.angles.items()
                if ue_id in {int(m.ue_id) for m in cal_cfg.measurements}
            ],
        ),
        export=CalibrationExportSettings(
            calibration_s3_config=to_cal_output_target(cal_cfg.output),
            s3_access=to_s3_access(ssr.parquet_export_config),
        ),
    )
    # Trajectory row counts take precedence over timeline-derived extent.
    calib_params.native.campaign_extent = resolve_campaign_extent(
        timeline.campaign_extent,
        calib_params.native.ue_baseline_angles,
    )

    if cal_cfg.coordinate_transformer is None:
        logging.warning(
            "No map CoordinateTransformer available for headless GPX export"
        )

    # Python owns staging because it writes and publishes run artifacts.
    calib_params.export.local_staging_dir = _make_run_output_dir(calib_params)

    # The beam scan below reads every measurement file: run the aggregated
    # pre-flight first so [FILE], [PARSE], [MEAS_LENGTH] and the other file
    # problems are reported together, not one by the scan.
    _measurement_preflight(cal_cfg, calib_params)

    # cal.beams.codebook: lock the RU beams to the user's codebook.
    _ingest_codebook(cal_cfg, ssr, calib_params)
    _check_beam_column_contract(cal_cfg, calib_params)

    # The output writer uses this value in its staging summary.
    calib_params.export.output_display_root = _publish_display_root(calib_params)

    # Live diagnostics must be written during execution. Post-run artifacts
    # are handled after the calibration pipeline returns.
    calib_params.export.debug_output_writer = build_debug_output_writer(calib_params)

    logging.debug(
        f"Calibration parameters (calib_params):\n{pprint.pformat(calib_params)}"
    )
    return calib_params, antenna_info.panels, antenna_info.patterns, antenna_info


def _measurement_preflight(
    cal_cfg: SimConfigCalibration, calib_params: CalibrationParams
) -> None:
    """Raise the aggregated measurement-file pre-flight errors, if any."""
    baseline = calib_params.native.ue_baseline_angles
    gpx_samples_per_ue = (
        {}
        if baseline is None
        else {int(ue_id): len(rows) for ue_id, rows in baseline.angles.items()}
    )
    status, message = validate_csv_consistency(
        sorted(cal_cfg.measurements, key=lambda entry: (entry.ru_id, entry.ue_id)),
        gpx_samples_per_ue,
        calib_params.time_axis,
    )
    if status != 0:
        raise ValueError(message or "CSV pre-flight check failed")


def _ingest_codebook(
    cal_cfg: SimConfigCalibration,
    ssr: StartSimResult,
    calib_params: CalibrationParams,
) -> None:
    """``cal.beams.codebook`` -> ``native.locked_codebook`` (rules R3, R4, R8, R9, R13).

    Order: parse and validate the codebook first (R1, R5, R6, R7, R14 errors
    stop the run whatever the measurements carry), then scan the
    measurements' beam ids (an empty, non-numeric or fractional beam cell
    stops the run, R9, and so do measurements without any beam id, R8),
    then fail on ids the codebook lacks (R4), disable RUsBeams training (R3:
    the codebook fixes the beams; RU training is untouched; a run left with no
    target is refused), and record the id-to-slot map the measurement parse
    applies (R13).
    """
    native = calib_params.native
    # native persists across RunCalibration calls in one server lifetime: drop
    # any previously locked weights before the early returns below.
    native.locked_codebook = None
    codebook = cal_cfg.beams.codebook if cal_cfg.beams is not None else None
    if codebook is None:
        return
    path = require_codebook_path(codebook.path)
    weights, id_to_slot = load_locked_codebook(
        path, ssr.panels, [int(ru.panel_id[0]) for ru in ssr.ru_infos]
    )
    # Every measurement entry's file is scanned here, before any is parsed.
    counts = scan_beam_ids(cal_cfg.measurements)
    if all(set(counter) <= {-1} for counter in counts.values()):
        raise ValueError(
            "[BEAMS_NO_COLUMNS] cal.beams.codebook is set but no measurement "
            "file has a beam column; a codebook needs the beam id of every "
            "measured row"
        )

    for ru_id, counter in sorted(counts.items()):
        unknown = sorted(k for k in counter if k >= 0 and k not in id_to_slot)
        if unknown:
            raise ValueError(
                f"[BEAMS_UNKNOWN_IDS] RU {ru_id}: beam ids {unknown} in the "
                f"measurements are not in the codebook "
                f"(ids {sorted(id_to_slot)}). A measured beam the codebook "
                "cannot explain voids the run: fix the codebook or the "
                "measurement files."
            )
    never_measured = sorted(
        k for k in id_to_slot if not any(k in counter for counter in counts.values())
    )
    if never_measured:
        logging.info(f"codebook beams never measured: {never_measured}")

    targets = native.targets
    if targets.RUsBeams:
        logging.warning(
            "cal.targets.RUsBeams is true but cal.beams.codebook is set: the "
            "beams are fixed by the codebook, RUsBeams training is disabled"
        )
        targets.RUsBeams = False
        if not (
            targets.Materials or targets.VegMaterials or targets.RUs or targets.UEs
        ):
            raise ValueError(
                "[BEAMS_NO_TARGET_LEFT] cal.beams.codebook fixes the RU beams, so "
                "cal.targets.RUsBeams is disabled and no calibration target is "
                "left. Select another target: Materials, VegMaterials, RUs or UEs."
            )
    native.targets = targets

    # The id-to-slot map stays in memory and is applied at parse time
    # (to_measured_links): the measurement files and the config are never
    # rewritten.
    calib_params.locked_beam_id_to_slot = dict(id_to_slot)
    native.locked_codebook = weights


def _check_beam_column_contract(
    cal_cfg: SimConfigCalibration, calib_params: CalibrationParams
) -> None:
    """Refuse a run whose beam column and beam source disagree.

    ``cal.targets.RUsBeams`` needs a beam column in every measurement file,
    and a beam column needs beam training or an ingested codebook. An
    ingested codebook fixes every beam and has already turned RUsBeams off,
    so those runs are not scanned again.
    """
    native = calib_params.native
    if native.locked_codebook is not None:
        return
    counts = scan_beam_ids(cal_cfg.measurements)
    beamed_rus = sorted(
        ru_id
        for ru_id, counter in counts.items()
        if any(beam_id >= 0 for beam_id in counter)
    )
    if native.targets.RUsBeams and not beamed_rus:
        files = sorted(
            {os.path.basename(entry.measurement_file) for entry in cal_cfg.measurements}
        )
        raise ValueError(
            f"[BEAMS_NO_BEAM_COLUMN] cal.targets.RUsBeams is true but the "
            f"measurement files {files} carry no beam column (PCI_<ru>_beam, "
            "beam_idx_PCI_<ru> or beam_idx<ru>, one per RSRP column family): "
            "every sample would train the same phantom beam. Add the beam column "
            "to the measurement files or set cal.targets.RUsBeams to false."
        )
    if beamed_rus and not native.targets.RUsBeams:
        files = sorted(
            {
                os.path.basename(entry.measurement_file)
                for entry in cal_cfg.measurements
                if int(entry.ru_id) in beamed_rus
            }
        )
        raise ValueError(
            f"[BEAMS_NO_CODEBOOK] RU {beamed_rus}: the measurement files {files} "
            "carry a beam column, so the measurements come from a beamformed "
            "array, but neither cal.beams.codebook nor cal.targets.RUsBeams is "
            "set: the forward would run the RU as one element at 1/N of the "
            "array power. Ingest the codebook (cal.beams.codebook) or train the "
            "beams (cal.targets.RUsBeams: true)."
        )


def _validate_finalize_inputs(
    soc: SimulationObjectsContainer,
) -> bool:
    """Validate inputs for finalize_calibration."""
    if soc.cal_config is None:
        logging.error("Unexpected missing calibration configs in finalize calibration.")
        return False
    output_cfg = soc.cal_config.output
    if not output_cfg or output_cfg == MISSING:
        logging.error("Empty output config is invalid in calibration.")
        return False

    if not soc.sim_cfg_submitted:
        logging.error("Simulation configuration is missing in calibration mode.")
        return False
    if _resolve_export_s3_config(soc) is None:
        logging.error(
            "parquet_export_config with a non-empty S3 bucket is required for "
            "calibration finalize uploads."
        )
        return False
    return True


def _resolve_export_s3_config(soc: SimulationObjectsContainer) -> S3Config | None:
    """Return the parquet-export S3 config used for finalize uploads."""
    ssr = soc.start_sim_result
    parquet_cfg = getattr(ssr, "parquet_export_config", None) if ssr else None
    export_s3: S3Config | None = (
        getattr(parquet_cfg, "s3_config", None) if parquet_cfg else None
    )
    if export_s3 is None or not export_s3.bucket:
        return None
    return export_s3


def _write_and_upload_calibrated_sim_config(
    soc: SimulationObjectsContainer,
    merged: SimConfigContainer,
) -> Result[None]:
    """Write and upload the calibrated SimConfig to S3."""
    submitted = soc.sim_cfg_submitted
    if not soc.cal_config or submitted is None:
        logging.error("Unexpected missing calibration or submitted simulation config.")
        return Failure(-1)
    raw_folder_key = soc.cal_config.output.folder_key
    folder_key = normalize_s3_dir_prefix(raw_folder_key)

    if not soc.sim_cfg_submitted:
        logging.error("Unexpected missing sim_cfg_submitted in calibration mode.")
        return Failure(-1)

    # Use the same S3 target as the artifact upload (parquet_export_config)
    # so YAML sidecars and parquet artifacts land in the same bucket.
    s3_config = _resolve_export_s3_config(soc)
    if s3_config is None:
        logging.error(
            "parquet_export_config with a non-empty S3 bucket is required for "
            "calibration SimConfig YAML uploads."
        )
        return Failure(-1)

    match handle_post_cal_sim_config_upload(
        deepcopy(submitted),
        "submitted",
        folder_key,
        s3_config,
    ):
        case Success():
            pass
        case _:
            return Failure(-1)

    match handle_post_cal_sim_config_upload(
        deepcopy(merged), "calibrated", folder_key, s3_config
    ):
        case Success():
            pass
        case _:
            return Failure(-1)

    return Success(None)


def _publish_calibrated_outputs(calib_params: CalibrationParams) -> int:
    """Push the finished calibrated tree to S3.

    Returns:
        0 on success or when no S3 target is configured; -1 on a failed
        upload, which fails the run rather than leaving a caller to believe
        artifacts were published when they were not.
    """
    s3_cfg = calib_params.export.calibration_s3_config
    if s3_cfg is None:
        return 0

    staging_dir = str(calib_params.export.local_staging_dir or "")
    if not staging_dir:
        logging.error("S3 upload: no staging directory on the params")
        return -1

    s3_conn = calib_params.export.s3_access
    if s3_conn is None:
        logging.error(
            "❌ cal.output.folder_key=%s is set, but no S3 access "
            "(parquet_export_config) is available to supply the S3 bucket "
            "and credentials — configure db.parquet_export in the "
            "simulation YAML",
            s3_cfg.folder_key,
        )
        return -1
    logging.info("📤 Uploading to %s ...", s3_cfg.folder_key)
    if upload_calibration_output_to_s3(staging_dir, s3_cfg, s3_conn=s3_conn) != 0:
        logging.error("❌ S3 upload failed — keeping local staging directory")
        _MINTED_STAGING_DIRS.discard(staging_dir)
        logging.warning("Calibration artifacts kept at %s", staging_dir)
        return -1
    # The artifacts are in S3, so a directory this module minted has no reader
    # left. A configured directory is not ours to delete and is not in the set.
    if staging_dir in _MINTED_STAGING_DIRS:
        shutil.rmtree(staging_dir, ignore_errors=True)
        _MINTED_STAGING_DIRS.discard(staging_dir)
    return 0


# pylint: disable-next=too-many-return-statements
def finalize_calibration(
    soc: SimulationObjectsContainer,
    cal_prims: FetcherPrimContainer,
    calib_params: CalibrationParams,
) -> Result[None]:
    """Publish the calibrated artifact tree and its SimConfig YAML sidecars.

    Ordering matters and is owned here rather than by the caller. The artifact
    publish prunes every object under ``cal.output.folder_key`` that it did not
    just upload, and the YAML sidecars live under that same prefix but are
    written from a temporary directory, so the publish always deletes the
    previous run's sidecars and this function must rewrite them. Every check
    that can fail without touching S3 therefore runs first: once the publish
    has pruned, a validation failure would leave the shared prefix holding new
    artifacts and no sidecars at all.
    """
    if not _validate_finalize_inputs(soc):
        return Failure(-1)
    sim_cfg = soc.sim_cfg_submitted
    if not sim_cfg or not soc.cal_config:
        logging.error(
            "Unexpected missing sim_config or sim_config.cal in calibration mode."
        )
        return Failure(-1)

    if not validate_calibration_prim_contract(sim_cfg, cal_prims):
        return Failure(-1)

    # Publication prefixes run-relative trajectory paths.
    output_cfg = getattr(soc.cal_config, "output", None)
    prims = prepare_prims_for_publish(
        cal_prims,
        str(getattr(output_cfg, "folder_key", "") or ""),
    )

    match build_calibrated_sim_config(soc.start_sim_result, sim_cfg, prims):
        case Success(value=merged):
            pass
        case _:
            return Failure(-1)

    # Nothing above this line touches S3; everything below does. The artifact
    # tree goes first because its prune would otherwise delete the sidecars.
    if _publish_calibrated_outputs(calib_params) != 0:
        return Failure(-1)

    match _write_and_upload_calibrated_sim_config(soc, merged):
        case Success():
            return Success(None)
        case _:
            return Failure(-1)

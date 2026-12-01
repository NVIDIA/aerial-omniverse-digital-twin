# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared calibration execution helpers."""

# The seam logs with %-style arguments; the shared .pylintrc checks {}-style.

from dataclasses import dataclass
import logging
import math
from typing import TYPE_CHECKING, Generator, List, Optional, cast


from aodt.calibration.adapters import (
    to_antenna_and_geometry_inputs,
    to_num_emitted_rays_in_thousands,
)
from aodt.calibration.adapters.measurements import to_measured_links
from aodt.calibration.adapters.scatterers import build_scatterer_steps, car_grid_error
from aodt.calibration.adapters.scene import check_scene_config
from aodt.calibration.cal_manager import (
    discard_minted_staging_dirs,
    finalize_calibration,
    get_params_for_calibration,
)
from aodt.calibration.export.calibrated_export import (
    build_calibrated_sim_prim_container,
)
from aodt.calibration.adapters.prims import FetcherPrimContainer
from aodt.calibration.export.output_records import collect_calibration_outputs
from aodt.calibration.export.output_writer import write_calibration_outputs
from aodt.dt_server.simulation_objects_container import SimulationObjectsContainer
from aodt.sim.sim_context_builder import validate_sim_obj_container
from aodt.calibration.cal_records import CalibrationParams, DebugOutputWriter
from aodt.utils.gpu_memory import release_torch_cupy_cached_device_memory
from aodt.calibration import (  # type: ignore[attr-defined]
    CalibrationTraceError,
    TrainerRecord,
    run_calibration_pipeline,
)
from aodt.calibration.runtime.runtime_setup import (
    GLOBAL_RNG_SEED,
    device_selection,
    log_calibration_recap,
    set_deterministic_seeds,
    validate_gpu_launch,
)
from aodt.utils.return_wrapper import Success

if TYPE_CHECKING:
    from aodt.calibration.export.calibrated_export import CalibrationResultProtocol


@dataclass(frozen=True)
class CalibrationProgressEvent:
    """Coarse progress event emitted while setting up calibration."""

    stage: str
    percent_complete: float
    message: str
    success: bool = False
    calibration_params: Optional["CalibrationParams"] = None


def _validate_calibration_container(soc: SimulationObjectsContainer) -> int:
    """Validate the shared simulation object container for calibration."""
    if validate_sim_obj_container(soc) != 0:
        return -1
    ssr = soc.start_sim_result
    if ssr.list_of_hashes is None or len(ssr.list_of_hashes) == 0:
        logging.error("list_of_hashes is missing; cannot run calibration.")
        return -1
    if soc.cal_config is None:
        logging.error("cal_config is None; cannot run calibration.")
        return -1
    logging.warning(
        "This is a calibration run. Settings for exporting result tables "
        "(CIR, CFR, raypaths) are ignored. No simulation result tables are "
        "exported to S3 in this run."
    )
    return 0


def _write_debug_records(
    records: List[TrainerRecord],
    writer: Optional[DebugOutputWriter],
    beam_ids: Optional[List[int]] = None,
) -> None:
    """Hand the run's diagnostic records to the injected writer.

    ``beam_ids`` maps a slot to the campaign's beam id for the writer.

    The pipeline returns the records instead of writing them, because the
    writer is a python callable. Guarded per record, and called before the
    status is inspected so failing runs keep their records too.
    """
    if writer is None:
        if records:
            logging.debug(
                "no debug output writer injected; skipping "
                f"{len(records)} debug artifact record(s)"
            )
        return
    for record in records:
        try:
            writer(record.debug, record.control, beam_ids)
        # pylint: disable-next=broad-exception-caught
        except Exception as error:
            logging.warning(f"Failed to write debug record: {error}")


def run_calibration_progress_steps(
    soc: SimulationObjectsContainer,
) -> Generator[CalibrationProgressEvent, None, None]:
    """Run calibration, yield coarse progress events, then release GPU caches.

    Thin wrapper around :func:`_calibration_progress_steps` whose ``finally``
    releases torch caching-allocator GPU caches on every path, including
    abandoned generators. Without it ``cudaMemGetInfo`` over-reports usage and
    later phases size EM-solver pools wrong.
    The same ``finally`` removes the run's minted staging directory, unless
    its upload failed.
    """
    try:
        yield from _calibration_progress_steps(soc)
    finally:
        discard_minted_staging_dirs()
        release_torch_cupy_cached_device_memory("Calibration teardown")


# pylint: disable-next=too-many-branches,too-many-return-statements
def _calibration_progress_steps(  # noqa: C901
    soc: SimulationObjectsContainer,
) -> Generator[CalibrationProgressEvent, None, None]:
    """Run calibration and yield coarse progress events."""
    yield CalibrationProgressEvent(
        stage="started",
        percent_complete=0.0,
        message="Calibration started",
    )

    if _validate_calibration_container(soc) != 0:
        yield CalibrationProgressEvent(
            stage="error",
            percent_complete=0.0,
            message="Invalid calibration context",
        )
        return

    cal_config = soc.cal_config
    if cal_config is None:
        logging.error("cal_config is None after validation; cannot run calibration.")
        yield CalibrationProgressEvent(
            stage="error",
            percent_complete=10.0,
            message="Invalid calibration context",
        )
        return

    try:
        params_and_antennas = get_params_for_calibration(
            ssr=soc.start_sim_result,
            cal_cfg=cal_config,
            mobility_users=soc.mobility_state.mobility_users,
        )
    except (ValueError, RuntimeError) as error:
        logging.error("cal: calibration parameter build failed: %s", error)
        yield CalibrationProgressEvent(
            stage="error", percent_complete=10.0, message=str(error)
        )
        return
    if params_and_antennas is None:
        yield CalibrationProgressEvent(
            stage="error",
            percent_complete=10.0,
            message="Failed to build calibration parameters",
        )
        return
    calib_params, em_panels, em_patterns, antenna_info = params_and_antennas

    # Configuration refusals run before the cars: generating them is the
    # expensive step of the setup.
    try:
        check_scene_config(soc.start_sim_result, em_panels)
    except ValueError as error:
        logging.error("cal: unsupported scene configuration: %s", error)
        yield CalibrationProgressEvent(
            stage="error", percent_complete=10.0, message=str(error)
        )
        return

    # The launch ray count is a physics input of the recompute. A missing
    # Scenario sim:em:rays becomes a progress error, not a ValueError.
    rays_in_thousands = to_num_emitted_rays_in_thousands(soc.start_sim_result)
    if rays_in_thousands is None or rays_in_thousands <= 0:
        logging.error(
            "Scenario sim:em:rays is missing or non-positive (%s); "
            "cannot calibrate without the run's launch-ray count.",
            rays_in_thousands,
        )
        yield CalibrationProgressEvent(
            stage="error",
            percent_complete=10.0,
            message="Missing sim launch-ray count (Scenario sim:em:rays)",
        )
        return

    ssr = soc.start_sim_result
    if ssr.geometry_info is None or ssr.rt_config is None:
        logging.error("start_sim_result.geometry_info / rt_config is None")
        yield CalibrationProgressEvent(
            stage="error",
            percent_complete=15.0,
            message="Failed to trace raypaths / build the ray bulk",
        )
        return
    ssr.rt_config.num_rays_in_thousands = int(rays_in_thousands)

    if not validate_gpu_launch(calib_params.num_gpus):
        yield CalibrationProgressEvent(
            stage="error",
            percent_complete=20.0,
            message="Invalid GPU launch context for calibration",
        )
        return

    time_settings = calib_params.time_axis
    try:
        car_error = car_grid_error(soc, time_settings)
        if car_error:
            raise ValueError(car_error)
        scatterer_timeline = build_scatterer_steps(soc, time_settings)
    except (ValueError, RuntimeError) as error:
        logging.error("cal: scatterer ingestion failed: %s", error)
        yield CalibrationProgressEvent(
            stage="error", percent_complete=10.0, message=str(error)
        )
        return

    # Unpack the StartSimResult envelope here: the pipeline entry only takes
    # explicit, decomposed inputs (built after get_params_for_calibration).
    # Input meshes are collected here; edges are not.
    scene_inputs = to_antenna_and_geometry_inputs(
        soc.start_sim_result, em_panels, em_patterns, scatterer_timeline
    )
    if scene_inputs is None:
        yield CalibrationProgressEvent(
            stage="error",
            percent_complete=10.0,
            message="Failed to build calibration scene inputs",
        )
        return

    # The CSV files are the seam's business: the core takes parsed links only.
    locked_codebook = calib_params.native.locked_codebook
    # One GPX sample per trajectory row. A measured UE without a trajectory
    # (or no trajectories at all) stops the run in the pre-flight.
    baseline = calib_params.native.ue_baseline_angles
    gpx_samples_per_ue = (
        {}
        if baseline is None
        else {int(ue_id): len(rows) for ue_id, rows in baseline.angles.items()}
    )
    try:
        measurements = to_measured_links(
            cal_config.measurements,
            None if locked_codebook is None else int(locked_codebook.shape[0]),
            locked_id_to_slot=calib_params.locked_beam_id_to_slot,
            gpx_samples_per_ue=gpx_samples_per_ue,
            time_window=calib_params.time_axis,
        )
    except (ValueError, OSError) as error:
        logging.error("cal: measurement parsing failed: %s", error)
        yield CalibrationProgressEvent(
            stage="error", percent_complete=15.0, message=str(error)
        )
        return

    yield CalibrationProgressEvent(
        stage="running",
        percent_complete=20.0,
        message="Running calibration pipeline",
    )

    # Runtime setup is the seam's: seeding the process-global RNGs and
    # resolving the device touch the process, not the scene. The entry
    # receives the resolved device and owns everything from there to the
    # trained result: it traces the rays
    # natively (no ray object crosses into python) and runs the native
    # pipeline. Its trace failure comes back as a typed exception and maps
    # onto the progress event that stage always reported.
    try:
        set_deterministic_seeds(GLOBAL_RNG_SEED)
        # Calibration is single-process: the device is always local rank 0's.
        device = str(device_selection(0))
        log_calibration_recap(
            len(measurements.links),
            calib_params.native.targets,
            calib_params.export.local_staging_dir,
        )
        outcome = run_calibration_pipeline(
            calib_params.native,
            measurements,
            scene_inputs.panels,
            scene_inputs.patterns,
            scene_inputs.ru_infos,
            scene_inputs.ue_infos,
            scene_inputs.hashes_per_prim,
            scene_inputs.scatterer_timeline,
            ssr.geometry_info,
            antenna_info,
            ssr.rt_config,
            time_start=time_settings.start,
            time_stop=time_settings.stop - 1,
            time_step=time_settings.step,
            device=device,
        )
    except CalibrationTraceError as error:
        logging.error("%s", error)
        yield CalibrationProgressEvent(
            stage="error",
            percent_complete=15.0,
            message="Failed to trace raypaths / build the ray bulk",
        )
        return
    # The core names beams by slot. A learned run maps slots to the campaign's
    # ids through the measurements; an ingested codebook's slots are its rows.
    beam_ids = list(measurements.beam_ids) or None
    locked_slots = calib_params.locked_beam_id_to_slot
    if beam_ids is None and locked_slots:
        beam_ids = sorted(locked_slots, key=locked_slots.__getitem__)
    # Unconditionally, and before the verdict: failing runs write their
    # records too.
    _write_debug_records(
        outcome.records, calib_params.export.debug_output_writer, beam_ids
    )
    status, loss_value, calibrated_model = (
        outcome.status,
        outcome.loss,
        outcome.result,
    )
    # Forward-pass wall time comes back as a value; 0.0 means no forward pass
    # was measured, so the report omits it.
    forward_seconds = outcome.forward_seconds

    if status != 0:
        yield CalibrationProgressEvent(
            stage="error",
            percent_complete=90.0,
            message=f"Calibration pipeline failed with code {status}",
        )
        return

    # The core returned trained state; the seam assembles the output records
    # from it and writes them into the staging tree. Assembly can raise
    # anything from a malformed parameter layout (ValueError/TypeError/
    # IndexError) to a codebook wiring bug that is deliberately left
    # unguarded inside collect_calibration_outputs to fail fast -- both are
    # real run failures, so this catches broadly and reports them the same
    # way as every other stage's error, instead of logging and continuing.
    calibrated_outputs = None
    try:
        calibrated_outputs = collect_calibration_outputs(
            cast("CalibrationResultProtocol", calibrated_model),
            calib_params,
            scene_inputs.hashes_per_prim,
            beam_ids=list(measurements.beam_ids) or None,
        )
    # pylint: disable-next=broad-exception-caught
    except Exception as error:
        logging.error("cal: assembling calibrated outputs failed: %s", error)
        yield CalibrationProgressEvent(
            stage="error", percent_complete=90.0, message=str(error)
        )
        return
    try:
        write_calibration_outputs(
            calibrated_outputs,
            calib_params,
            soc.mobility_state.mobility_users,
            cal_config.coordinate_transformer,
            cal_config.ue_gpx_times,
        )
    except (OSError, ValueError, RuntimeError) as error:
        logging.error("cal: writing calibrated outputs failed: %s", error)
        yield CalibrationProgressEvent(
            stage="error", percent_complete=90.0, message=str(error)
        )
        return

    # The calibrated prim container is assembled HERE, from the trained-state
    # handle: the core owns no prim type. `None` means the run produced no
    # batchified angle tensors to export from. Assembly stays ahead of the S3
    # push because it raises on a wiring bug (missing TX/RX info, unknown
    # panel, panel roll mismatch); publishing first would leave those
    # artifacts live for a run that then reports failure.
    cal_prims = build_calibrated_sim_prim_container(
        cast("CalibrationResultProtocol", calibrated_model),
        calib_params,
        scene_inputs.ru_infos,
        scene_inputs.ue_infos,
        scene_inputs.panels,
        float(ssr.geometry_info.meters_per_unit),
        {
            int(user.user_id): float(user.params.mech_tilt_degs)
            for user in soc.mobility_state.mobility_users or []
        },
    )
    # A training run is one whose result carries active groups (the core
    # derives is_training from the set; status 0 always builds a result).
    if cal_prims is None and calibrated_model.active_groups:
        logging.error("Calibration pipeline completed without calibrated prims.")
        yield CalibrationProgressEvent(
            stage="error",
            percent_complete=90.0,
            message="Calibration pipeline completed without calibrated prims",
        )
        return

    # The calibrated tree is complete on disk; publishing it is finalization's,
    # which validates and builds everything first and only then pushes the tree
    # and its YAML sidecars. A failed push fails the run.
    #
    # Non-training runs may reach here with no assembled prims (nothing was
    # requested); finalize with an empty container rather than crash on the
    # `.ue_prims`/`.ru_prims`/`.panel_prims` reads in the contract validator.
    match finalize_calibration(soc, cal_prims or FetcherPrimContainer(), calib_params):
        case Success():
            pass
        case _:
            yield CalibrationProgressEvent(
                stage="error",
                percent_complete=95.0,
                message="Failed to finalize calibration",
            )
            return

    # Report native outcome values through Python logging so the calibration
    # gate can collect them. Zero seconds means no forward probe was measured.
    forward_report = f" | forward={forward_seconds:.4f}s" if forward_seconds > 0 else ""
    has_loss = not math.isnan(loss_value)
    loss_report = f"{loss_value:.12f}" if has_loss else "None"
    if forward_seconds > 0:
        logging.info(
            "Calibration pipeline completed successfully. Forward: %.6fs | Loss: %s",
            forward_seconds,
            loss_report,
        )
    else:
        logging.info(
            "Calibration pipeline completed successfully. Loss: %s",
            loss_report,
        )
    yield CalibrationProgressEvent(
        stage="completed",
        percent_complete=100.0,
        message=(
            "Calibration pipeline completed successfully. "
            f"loss={loss_value}{forward_report}"
        ),
        success=True,
        calibration_params=calib_params,
    )

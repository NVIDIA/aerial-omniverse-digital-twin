# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AODT headless simulation entrypoint."""
import logging
from copy import deepcopy
from typing import Tuple, Optional

from aodt.fetcher.sim_config_parser import (
    parse_yaml_to_sim_config_container,
    SimConfigContainer,
)
from aodt.fetcher.s3_handler import (
    _export_bucket,
    cache_from_s3,
    upload_sim_config_yaml_to_s3,
)
from aodt.fetcher.prim_composer import build_prim_container
from aodt.sim.sim_context_builder import (
    build_sim_objects_container,
    ConfigContainerNonSim,
    validate_sim_obj_container,
)
from aodt.utils.return_wrapper import Success, Failure
from aodt.sim.sim_handler import (
    handler_play_sim,
)
from aodt.calibration.adapters.measurement_entries import (
    gpx_time_order_errors,
    log_calibration_input_sources,
    measurement_entry_errors,
    node_id_errors,
    read_gpx_times,
    scene_input_files,
)
from aodt.calibration.cal_runner import (
    run_calibration_progress_steps,
)
from aodt.dt_server.simulation_objects_container import SimulationObjectsContainer
from aodt.database import (  # type: ignore[attr-defined]
    clear_sim_results_from_db,
    DBSettings,
)


def _calibration_entry_preflight(sim_config: SimConfigContainer) -> int:
    """Check cal.measurements entries and log the calibration input sources.

    Returns 0 when the entries are valid, -1 after logging the errors.
    """
    assert sim_config.cal is not None
    entry_errors = node_id_errors(sim_config) + measurement_entry_errors(
        sim_config.cal.measurements,
        [ru.id for ru in sim_config.sim.RUs.add],
        {ue.id: ue.gpx for ue in sim_config.sim.UEs.add},
        output_folder_key=(
            sim_config.cal.output.folder_key if sim_config.cal.output else ""
        ),
        codebook_path=(
            sim_config.cal.beams.codebook.path
            if sim_config.cal.beams and sim_config.cal.beams.codebook
            else ""
        ),
        scene_files=scene_input_files(sim_config),
        input_bucket=(
            sim_config.db.s3_config.bucket if sim_config.db.s3_config else ""
        ),
        output_bucket=_export_bucket(sim_config),
    )
    if entry_errors:
        details = "\n  ".join(entry_errors)
        logging.error(f"Invalid cal.measurements:\n  {details}")
        return -1
    cal = sim_config.cal
    measured = {m.ue_id for m in cal.measurements}
    log_calibration_input_sources(
        [m.measurement_file for m in cal.measurements]
        + ([cal.beams.codebook.path] if cal.beams and cal.beams.codebook else [])
        + [ue.gpx.src for ue in sim_config.sim.UEs.add if ue.id in measured],
        sim_config.db.s3_config.bucket if sim_config.db.s3_config else None,
    )
    return 0


def _calibration_gpx_times(sim_config: SimConfigContainer) -> int:
    """Check the measured UEs' GPX time order and fill cal.ue_gpx_times.

    Returns 0 when the routes are ordered, -1 after logging the errors.
    """
    assert sim_config.cal is not None
    measured_ues = {m.ue_id for m in sim_config.cal.measurements}
    measured_gpx = {
        ue.id: ue.gpx.src
        for ue in sim_config.sim.UEs.add
        if ue.id in measured_ues and ue.gpx.src
    }
    order_errors = gpx_time_order_errors(measured_gpx)
    if order_errors:
        details = "\n  ".join(order_errors)
        logging.error(f"Invalid GPX routes:\n  {details}")
        return -1
    for ue_id, src in measured_gpx.items():
        times = read_gpx_times(src)
        if times is not None:
            sim_config.cal.ue_gpx_times[ue_id] = times
    return 0


def fetch_sim_context_from_configs(  # pylint: disable=too-many-return-statements
    sim_config_yaml_str: str,
) -> Tuple[Optional[SimulationObjectsContainer], int]:
    """Build SimulationObjectsContainer from YAML config string.

    Args:
        sim_config_yaml_str: YAML string containing simulation configuration

    Returns:
        Success: (SimulationObjectsContainer, 0)
        Failure: (None, -1)
    """
    match parse_yaml_to_sim_config_container(sim_config_yaml_str):
        case Success(value=sim_config):
            pass
        case Failure(code=_):
            logging.error("Failed to import SimConfig (in YAML)")
            return None, -1

    sim_cfg_submitted = deepcopy(sim_config)

    if sim_config.cal is not None and _calibration_entry_preflight(sim_config) != 0:
        return None, -1

    # Upload before cache_from_s3 so sidecars preserve submitted S3 paths.
    match upload_sim_config_yaml_to_s3(sim_config_yaml_str, sim_config):
        case Success():
            pass
        case Failure(code=_):
            logging.error("Failed to upload sim config YAML sidecars to S3")
            return None, -1

    # Download S3 assets/maps to local cache, rewrite paths in-place
    match cache_from_s3(sim_config):
        case Success():
            pass
        case Failure(code=_):
            logging.error("Failed to download S3 assets/maps")
            return None, -1

    if sim_config.cal is not None and _calibration_gpx_times(sim_config) != 0:
        return None, -1

    match build_prim_container(sim_config):
        case Success(value=prim_container):
            pass
        case Failure(code=_):
            logging.error("Failed to build prim container from YAML.")
            return None, -1

    if sim_config.cal is not None:
        sim_config.cal.coordinate_transformer = (
            prim_container.world_prim.coordinate_transformer
        )

    cfg_non_sim = ConfigContainerNonSim(
        db_cfg=sim_config.db,
        cal_cfg=sim_config.cal,
        sim_cfg_submitted=sim_cfg_submitted,
    )
    match build_sim_objects_container(prim_container, cfg_non_sim):
        case Success(value=sim_obj_container):
            return sim_obj_container, 0
        case Failure(code=_):
            logging.error("Failed to build sim objects container.")
            return None, -1


def _run_simulation(soc: SimulationObjectsContainer) -> int:
    """Run simulation from SimulationObjectsContainer.

    Args:
        soc: SimulationObjectsContainer containing simulation configuration

    Returns:
        int: 0 on success, negative error code on failure
    """
    if validate_sim_obj_container(soc) != 0:
        logging.error("Failed to validate SimulationObjectsContainer.")
        return -1
    ssr = soc.start_sim_result
    mobility_state = soc.mobility_state
    ss = soc.simulation_state
    if (
        clear_sim_results_from_db(
            DBSettings(address=ssr.db_host, name=ssr.sim_id, port=ssr.db_port)
        )
        != 0
    ):
        logging.error("Failed to clear sim results from db")
        return -1

    # # dump_constructor expects TXInfoVec/RXInfoVec; wrap Python lists if needed.
    # ssr = play_ctx.ssr
    # tx_info = TXInfoVec(ssr.ru_infos) if isinstance(ssr.ru_infos, list) else ssr.ru_infos
    # rx_info = RXInfoVec(ssr.ue_infos) if isinstance(ssr.ue_infos, list) else ssr.ue_infos
    # dump_constructor(0, tx_info, rx_info, play_ctx.antenna_info, ssr.geometry_info, ssr.rt_config)
    if (
        handler_play_sim(
            ss,
            ssr,
            mobility_state.mobility_users,
            mobility_state.mobility_scatterers,
        )
        != 0
    ):
        logging.error("Failed to run simulation")
        return -1

    return 0


def _run_calibration(soc: SimulationObjectsContainer) -> int:
    """Run calibration from SimulationObjectsContainer.

    Called by ``sim_headless_entrypoint`` when calibration geometry is present:
      1. ``build_calibration_params`` (EM solver edges + CalibrationParams).
      2. ``run_calibration_pipeline``.

    Args:
        soc: SimulationObjectsContainer containing simulation configuration.

    Returns:
        int: 0 on success, negative error code on failure
    """
    final_event = None
    for event in run_calibration_progress_steps(soc):
        final_event = event
        logging.info(event.message)
        if event.stage == "error":
            logging.error(event.message)
            return -1

    if final_event is not None and final_event.success:
        logging.info("Calibration pipeline completed successfully.")
        return 0

    logging.error("Calibration did not complete pipeline.")
    return -1


def sim_headless_entrypoint(sim_config_yaml_str: str) -> int:
    """Run headless simulation from YAML config.

    This function:
    1. Builds SimulationObjectsContainer from YAML config
    2. Clears sim results from db
    3. Calls handler_play_sim to run simulation

    Args:
        sim_config_yaml_str: YAML string containing simulation configuration

    Returns:
        int: 0 on success, negative error code on failure
    """
    # Step 1: Build SimContextContainer (keeps mstate alive)
    soc, ret = fetch_sim_context_from_configs(sim_config_yaml_str)
    if ret != 0 or not soc:
        logging.error("Failed to fetch sim container from configs")
        return -1

    ssr = soc.start_sim_result
    mobility_state = soc.mobility_state
    ss = soc.simulation_state
    if not ssr or not mobility_state or not ss:
        logging.error("Invalid SimulationObjectsContainer from parsing YAML config.")
        return -1

    has_hashes = ssr.list_of_hashes is not None and len(ssr.list_of_hashes) > 0
    match has_hashes:
        case True:
            if _run_calibration(soc) != 0:
                logging.error("Failed to run calibration")
                return -1
        case False:
            if _run_simulation(soc) != 0:
                logging.error("Failed to run simulation")
                return -1

    return 0

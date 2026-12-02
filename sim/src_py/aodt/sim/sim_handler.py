# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simulation handler functions.  Combines stage read functions with simulation functions."""

from __future__ import annotations

# pylint: disable=too-many-lines
import logging
import time
from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict, Generator
from pxr import Usd
import cupy as cp
import numpy as np
from aodt.stage.material_reader import read_geometry_info, read_materials
from aodt.stage.ue_reader import load_deployed_ues, update_ue_info
from aodt.sim.scatterer_reader import load_scatterers, update_scatterer_info
from aodt.stage.ru_reader import load_deployed_rus
from aodt.stage.du_reader import fill_du_info_map
from aodt.stage.antenna_reader import read_antenna_panels_and_patterns
from aodt.sim.antenna_converter import to_emsolver_panel, to_emsolver_antenna_info
from aodt.stage.scenario_reader import (
    read_mobility_params,
    read_enable_dynamic_scattering,
    read_rt_config,
    read_scenarios,
)
from aodt.database.db_worker import (
    DBWorker,
    CFRInsertArgs,
    RayInsertArgs,
    raypath_rows_for,
    OptInTablesOptions,
)
from aodt.database.parquet_export_worker import ParquetExportWorker
from aodt.database.parquet_config import ParquetExportConfig
from aodt.utils.cuda_checks import (
    get_os_mem_available_bytes,
    log_gpu_mem_usage,
    setup_cuda_device,
    check_nvml_health,
)
from aodt.connector.omni_messages import StartSimResult
from aodt.connector.sim_state import SimState, SimTrigger, SimulationState
from aodt.sim.time_sample import (
    TimeParams,
    add_time_info_to_db,
    calculate_batch,
    calculate_sample_within_slot,
    calculate_slot_within_batch,
    calculate_time_idx_in_batch,
    calculate_timesteps_per_batch,
    calculate_time_steps_and_params,
)
from aodt.utils import (  # type: ignore[attr-defined]
    IPtrVec,
    DeviceComplex2DVec,
    DeviceComplexVec,
    FloatVec,
    U32Vec,
    U32VecVec,
)
from aodt.emsolver import (  # type: ignore[attr-defined]
    RAY_PATH_NBYTES,
    RXInfo,
    TXInfo,
    AerialEMSolver,
    TXInfoVec,
    RXInfoVec,
    RayPathVec,
    AntennaInfo,
    RTConfig,
    ScattererInfoVec,
    CIRResultVec,
    apply_tx_power,
)
from aodt.mobility import (  # type: ignore[attr-defined]
    ReadOnlyUserVec,
    ReadOnlyScattererVec,
)
from aodt.database import (  # type: ignore[attr-defined]
    DBSettings,
    clear_sim_results_from_db,
    insert_ues,
    insert_scatterers,
    insert_scenario,
    insert_materials,
    insert_rus,
    insert_panels,
    insert_patterns,
    MaterialVec,
    ScenarioVec,
)

# Tables exported once during setup (before the simulation loop).
_SETUP_TABLES = ["ues", "scatterers", "rus", "panels", "patterns", "time_info"]


@dataclass
class SimDbContainer:  # pylint: disable=too-many-instance-attributes
    """Database settings and write configuration."""

    db_settings: DBSettings
    db_worker: DBWorker
    write_cfrs: bool
    write_cirs: bool
    write_raypaths: bool
    opt_in_tables_options: OptInTablesOptions

    parquet_worker: Optional[ParquetExportWorker] = None


@dataclass
class SimRuntimeContainer:
    """Runtime resources for the pure-EM simulation path."""

    solver: AerialEMSolver
    stream: cp.cuda.Stream
    d_cfrs: IPtrVec
    d_tau_mins: IPtrVec
    d_cir_results: CIRResultVec
    selected_rus: List[np.uint32]
    selected_ues: List[List[np.uint32]]


@dataclass
class SimProgressContainer:
    """Progress tracking state for simulation execution."""

    # Time calculation parameters
    tp: TimeParams

    # Simulation start time for performance tracking
    sim_start_time: float = 0.0

    # Completed steps (updated after each time step)
    completed_time_steps: int = 0


@dataclass
class StepTimers:  # pylint: disable=too-many-instance-attributes
    """Wall-clock cost of one simulation time step, in seconds.

    One instance is filled in while a time step runs and is then rendered as a
    single machine-readable log line (see format_line).  A stage that does not
    run in a given step - device allocation on a middle symbol, for example -
    keeps its initial zero.
    """

    t_step: float = 0.0
    t_ueinfo: float = 0.0
    t_marshal: float = 0.0
    t_alloc: float = 0.0
    t_run: float = 0.0
    t_cfrcopy: float = 0.0
    t_db_submit: float = 0.0
    t_dealloc: float = 0.0
    t_backpressure: float = 0.0
    n_raypaths: int = 0

    def format_line(self, step: int) -> str:
        """Render this step's timings as one machine-readable log line.

        Args:
            step: Time sample index the timings belong to

        Returns:
            str: "EM_STEP step=... t_step=... ..." with seconds to 3 decimals
        """
        return (
            f"EM_STEP step={step} "
            f"t_step={self.t_step:.3f} "
            f"t_ueinfo={self.t_ueinfo:.3f} "
            f"t_marshal={self.t_marshal:.3f} "
            f"t_alloc={self.t_alloc:.3f} "
            f"t_run={self.t_run:.3f} "
            f"t_cfrcopy={self.t_cfrcopy:.3f} "
            f"t_db_submit={self.t_db_submit:.3f} "
            f"t_dealloc={self.t_dealloc:.3f} "
            f"t_backpressure={self.t_backpressure:.3f} "
            f"n_raypaths={self.n_raypaths}"
        )


@dataclass
class PlaySimContext:  # pylint: disable=too-many-instance-attributes
    """
    Container for all objects created during play_sim setup.

    This context holds all the simulation state and objects needed for running
    the simulation loop. It allows separating setup from execution, enabling
    scenarios where setup is done once and execution can be done incrementally
    (e.g., single slot queries in DT server mode).
    """

    # Core simulation state
    ss: SimulationState
    ssr: StartSimResult
    users: ReadOnlyUserVec
    scatterers: ReadOnlyScattererVec

    # Antenna info (created during setup)
    antenna_info: AntennaInfo

    # Sub-containers
    db: SimDbContainer
    runtime: SimRuntimeContainer
    progress: SimProgressContainer

    # Derived values
    meters_per_unit: float = 1.0

    # Devices for GPU memory logging
    devices_to_log: List[int] = None  # type: ignore[assignment]
    device_names: List[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Initialize default values for mutable fields."""
        if self.devices_to_log is None:
            self.devices_to_log = [0]
        if self.device_names is None:
            self.device_names = [""]


# pylint: disable-next=too-many-return-statements, too-many-branches
def handler_play_stage(  # noqa: C901
    stage: Usd.Stage, sim_state: SimulationState, db_settings: DBSettings
) -> Tuple[StartSimResult, int]:
    """Start simulation handler that reads data from stage."""
    curr_state = sim_state.get_state()
    logging.debug(f"Current simulation state is {curr_state.name}.")

    start_handler = time.time()

    if curr_state not in (SimState.MOBILITY_AVAILABLE, SimState.PAUSED_SIM):
        logging.error(
            f"Not in a valid current state {curr_state.name} to start a sim.  "
            f"Must be in a paused state or have mobility available."
        )
        return StartSimResult(start_success=False), -1

    # Reset here instead of handler_play_sim so that the progress
    # is reset before the progress thread starts sending updates.
    sim_state.set_progress(0.0)

    mobility_params = read_mobility_params(stage)
    cfg = mobility_params.mcfg
    if cfg is None:
        logging.error("Mobility config is None.")
        return StartSimResult(start_success=False), -1

    om_panels, om_patterns, ret = read_antenna_panels_and_patterns(stage)
    if ret != 0:
        logging.error(f"read_antenna_panels_and_patterns returned {ret}")
        return StartSimResult(start_success=False), -2

    if len(om_panels) == 0:
        logging.error(
            "No panels found.  Please deploy at least one antenna panel and re-run the sim."
        )
        return StartSimResult(start_success=False), -3
    logging.debug(
        f"Read {len(om_panels)} antenna panels and {len(om_patterns)} antenna patterns from stage."
    )

    em_panels = [to_emsolver_panel(p) for p in om_panels]
    ue_infos, user_equipments, ret = load_deployed_ues(
        stage=stage, panels=em_panels, height_ue_m=cfg.height_ue
    )
    if ret != 0:
        logging.error(f"load_deployed_ues returned {ret}")
        return StartSimResult(start_success=False), -4

    if len(ue_infos) == 0:
        logging.error(
            "No UEs found.  Please deploy at least one UE and re-run the sim."
        )
        return StartSimResult(start_success=False), -5
    logging.debug(f"Read {len(ue_infos)} ue infos from stage.")

    ru_du_map, ru_infos, ret = load_deployed_rus(stage, em_panels)
    if ret != 0:
        logging.error(f"load_deployed_rus returned {ret}")
        return StartSimResult(start_success=False), -6
    if len(ru_infos) == 0:
        logging.error(
            "No RUs found.  Please deploy at least one RU and re-run the sim."
        )
        return StartSimResult(start_success=False), -7
    logging.debug(f"Read {len(ru_infos)} ru infos from stage.")

    du_ids = [info.du_id for info in dict(ru_du_map).values()]
    du_map, ret = fill_du_info_map(stage, du_ids)
    if ret != 0:
        logging.error(f"fill_du_info_map returned {ret}")
        return StartSimResult(start_success=False), -8
    if len(du_map) == 0 or len(du_ids) == 0:
        logging.error(
            "No DUs found.  Please deploy at least one DU and re-run the sim."
        )
        return StartSimResult(start_success=False), -9

    geometry_info, ret = read_geometry_info(stage)
    if ret != 0:
        logging.error(f"read_geometry_info returned {ret}")
        return StartSimResult(start_success=False), -10

    enable_dynamic_scattering = read_enable_dynamic_scattering(stage)
    logging.debug(
        f"Read enable_dynamic_scattering={enable_dynamic_scattering} from stage."
    )

    rt_config = read_rt_config(stage)
    logging.debug(f"Read {rt_config} from stage.")

    # We do not want to overwrite the database if we were in a paused state
    if curr_state != SimState.PAUSED_SIM:
        ret = clear_sim_results_from_db(db_settings)
        if ret != 0:
            logging.error(f"clear_sim_results_from_db returned {ret}")
            return StartSimResult(start_success=False), -11

        scenarios = read_scenarios(stage)
        if len(scenarios) == 0:
            logging.error("Failed to read scenario from stage.")
            return StartSimResult(start_success=False), -12

        materials = read_materials(stage)
        if len(materials) == 0:
            logging.error("Failed to read materials from stage.")
            return StartSimResult(start_success=False), -13

        ret = insert_scenario(db_settings, ScenarioVec(scenarios))
        if ret != 0:
            logging.error(f"insert_scenario returned {ret}")
            return StartSimResult(start_success=False), -14

        ret = insert_materials(db_settings, MaterialVec(materials))
        if ret != 0:
            logging.error(f"insert_materials returned {ret}")
            return StartSimResult(start_success=False), -15

        logging.debug("Finished updating scenario, materials in database.")

    ssr = StartSimResult(
        patterns=om_patterns,
        panels=om_panels,
        ue_infos=ue_infos,
        ru_infos=ru_infos,
        user_equipments=user_equipments,
        geometry_info=geometry_info,
        rt_config=rt_config,
        mobility_config=cfg,
        enable_dynamic_scattering=enable_dynamic_scattering,
        start_success=True,
    )

    logging.debug(
        f"handler_play_stage took {(time.time() - start_handler):.3f} seconds"
    )
    return ssr, 0


def transition_to_stop_state_if_sim_completed_or_error(
    state: SimulationState, num_time_steps: int, error_code: int = 0
) -> None:
    """
    Transition sim to stop state if sim completed or an error has occurred.

    Args:
        state: SimulationState instance managing the simulation state machine
        num_time_steps: Total number of time steps in the simulation
        error_code: Error code indicating simulation status. Non-zero
            indicates error (default: 0)
    """
    sim_completed = (
        state.get_state() == SimState.ONGOING_SIM
        and state.get_time_idx() == num_time_steps
    )

    if sim_completed or error_code != 0:
        state.consume(SimTrigger.SIM_STOP)


def cleanup_solver(
    solver: AerialEMSolver | None, cuda_stream: cp.cuda.Stream | None
) -> None:
    """Cleanup the solver."""
    if solver:
        # Explicitly destroy the emsolver so it can finish all stream operations,
        # otherwise there is a race condition if the garbage collector destroys
        # the cuda stream while the emsolver is still using it.
        # NOTE: after the handler_play_sim refactoring, `solver` is a local
        # copy of ctx.runtime.solver — `del` here no longer triggers
        # destruction. See cleanup_play_sim_context() for the real fix.
        del solver
    if cuda_stream:
        # Explicitly synchronize stream used by EM solver, to avoid any pending
        # operations or GPU memory cleanup from being deferred until the next
        # simulation starts.
        cuda_stream.synchronize()


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def perform_cleanup(  # noqa: C901
    sim_state: SimulationState,
    sim_id: str,
    rt_config: RTConfig,
    d_cfrs: IPtrVec,
    d_tau_mins: IPtrVec,
    d_cir_results: CIRResultVec,
    sim_start: float,
    num_time_steps: int,
    db_worker: Optional[DBWorker],
    solver: Optional[AerialEMSolver],
    cuda_stream: Optional[cp.cuda.Stream],
    return_code: int = 0,
    parquet_worker: Optional[ParquetExportWorker] = None,
) -> int:
    """
    Perform cleanup operations after simulation completion.

    Args:
        sim_state: Simulation state machine instance
        sim_id: Simulation ID for logging
        rt_config: Ray-tracing config (needed for GPU deallocation)
        d_cfrs: Device CFR result pointers owned by the runtime context
        d_tau_mins: Device delay result pointers owned by the runtime context
        d_cir_results: Device CIR results owned by the runtime context
        sim_start: Simulation start time in seconds (from time.time())
        num_time_steps: Total number of simulation time steps
        db_worker: Database worker to join and shutdown
        solver: EM solver to destroy
        cuda_stream: CuPy CUDA stream used for EM solver
        return_code: Return code from previous operations (default: 0)
        parquet_worker: Parquet export worker to join and shutdown

    Returns:
        int: The input return_code, passed through after cleanup operations
    """
    db_ret = 0

    # Join and shutdown parquet export worker
    if parquet_worker is not None:
        parquet_ret = parquet_worker.join_all()
        if parquet_ret != 0:
            logging.error("Some Parquet exports failed")
            return_code = return_code if return_code != 0 else parquet_ret

        summary = parquet_worker.get_summary()
        logging.info(
            f"Parquet export complete: {summary.success_count}/{summary.total_files} "
            f"files, {summary.total_rows} rows"
        )
        parquet_worker.shutdown()

    # If the sim was paused, maintain the progress state for when it is later resumed.
    if sim_state.get_state() != SimState.PAUSED_SIM:
        sim_almost_finished_but_db_worker_is_not_finished = 0.99
        sim_state.set_progress(sim_almost_finished_but_db_worker_is_not_finished)

    if db_worker is not None:
        logging.info(
            "Waiting for DB ray write threads to complete.  "
            "This may take a while if the simulation is very large."
        )
        final_results = db_worker.join_all()

        if (
            final_results.cirs_ret != 0
            or final_results.raypaths_ret != 0
            or final_results.cfrs_ret != 0
        ):
            db_ret = -1

        db_worker.shutdown()
        logging.info(f"Finished computing and storing results in database: {sim_id}")

    if sim_state.get_state() != SimState.PAUSED_SIM:
        # A stop/error can interrupt a slot before its normal last-symbol
        # deallocation. Keep ownership in the pure-EM runtime context and free
        # any remaining device results here.
        logging.debug(f"perform_cleanup: d_cfrs: {d_cfrs}, d_tau_mins: {d_tau_mins}")
        has_device_results = (
            any(ptr != 0 for ptr in d_cfrs)
            or any(ptr != 0 for ptr in d_tau_mins)
            or len(d_cir_results) > 0
        )
        logging.debug(f"perform_cleanup: has_device_results: {has_device_results}")
        if has_device_results and solver is not None:
            try:
                ret = solver.deallocate_device_mem_for_results(
                    rt_config, d_cfrs, d_tau_mins, d_cir_results
                )
                if ret != 0:
                    logging.error(f"deallocate_device_mem_for_results returned {ret}")
                    return_code = -1
            except RuntimeError as e:
                # If the simulation crashed with a CUDA error the context may
                # already be in a bad state; deallocation is not recoverable but
                # the OS will reclaim the memory on process exit.
                logging.error(f"deallocate_device_mem_for_results raised: {e}")

    cleanup_solver(solver, cuda_stream)

    sim_finished = -1.0
    sim_state.set_progress(sim_finished)

    transition_to_stop_state_if_sim_completed_or_error(
        sim_state, num_time_steps, return_code
    )

    logging.debug(f"Simulation finished in {(time.time() - sim_start):.3f} seconds")

    return return_code if return_code != 0 else db_ret


def _extract_opt_in_tables(tables: List[str]) -> Tuple[bool, bool, bool]:
    write_cfrs = "cfrs" in tables
    write_cirs = "cirs" in tables
    write_raypaths = "raypaths" in tables
    return write_cfrs, write_cirs, write_raypaths


def _describe_opt_in_tables(
    write_cfrs: bool, write_cirs: bool, write_raypaths: bool
) -> str:
    """Return the one-line setup summary of which result tables are written.

    Names the result tables this run writes, and always says where the
    channel frequency response table stands, because it is the one that is
    off unless it is asked for.
    """
    on = [
        name
        for name, enabled in (
            ("cirs", write_cirs),
            ("raypaths", write_raypaths),
            ("cfrs", write_cfrs),
        )
        if enabled
    ]
    cfr_note = (
        "cfrs opted in"
        if write_cfrs
        else "cfrs off by default; add it to db.opt_in_tables to enable"
    )
    return f"DB tables on: {', '.join(on) if on else 'none'} ({cfr_note})"


def _describe_em_mode(fast_mode: bool, samples_per_slot: int) -> str:
    """Return the one-line setup summary of how the solver produces its paths.

    Names the mode and, in one clause, what fast mode replaces with an
    approximation, so the log of a finished run answers "were these records
    traced or derived?" without anyone reading the configuration back.
    """
    if not fast_mode:
        return "EM solver fast mode: off (every antenna pair is traced at every symbol)"

    approximated = (
        "receiver centres are traced and the per-antenna-pair records are "
        "derived from those centre paths"
    )
    if samples_per_slot > 1:
        approximated += (
            f"; the {samples_per_slot - 1} symbols after the first in a slot "
            "reuse the first symbol's paths, re-anchored to each symbol's pose"
        )
    return f"EM solver fast mode: on ({approximated})"


def _describe_raypath_rows(
    fast_mode: bool, raypaths_option: str, option_given: bool = True
) -> str:
    """Return the one-line setup summary of which rows the raypaths table gets.

    In fast mode the table holds the centroid rays, one row per path per
    RU-UE pair with the centre path's own amplitude, and the raypaths option
    has nothing to select; the line says so, quoting the option the
    configuration asked for, so a run that asked for "full" and got one row
    per path can be read back from its log.  Slow mode names the option.

    A configuration without a raypaths option gets this process's fallback,
    "first" (element pair (0, 0) of every path).  The client SimConfig
    writes the option on its own, "full" unless changed, so the fallback is
    reached by a configuration written without it; the line says so, so the
    two defaults can be told apart in a log.
    """
    origin = (
        f"option raypaths={raypaths_option}"
        if option_given
        else f"no raypaths option in the configuration; fallback raypaths={raypaths_option}"
    )
    if fast_mode:
        note = "fast mode: the raypaths table holds the centroid rays"
        if raypaths_option != "first":
            note += '; "full" does not apply'
        return (
            "DB raypaths rows: one centroid ray per path per RU-UE pair "
            f"({note}; {origin})"
        )
    if raypaths_option == "first":
        return f"DB raypaths rows: element pair (0, 0) of every path ({origin})"
    return f"DB raypaths rows: every antenna element pair of every path ({origin})"


def _describe_path_cap(max_num_paths_per_ant_pair: int, source: str = "") -> str:
    """Return the one-line setup summary of the per-antenna-pair path cap.

    The cap is both the largest number of records a link can keep and the
    size of the result reservation made for it, so the log of a finished run
    answers "could this link have held more paths?" without anyone reading
    the configuration back.

    When the caller knows where the value came from, the line says so. The
    order is: the configuration file wins over the scenario asset, which
    wins over the client default -- so a configuration that omits the key
    gets whatever the asset carries, NOT the client default, which is worth
    seeing in the log of a run that was expected to use the default.
    """
    origin = f"; value from {source}" if source else ""
    return (
        f"EM path cap: {max_num_paths_per_ant_pair} records per antenna pair "
        f"(the strongest are kept, the rest are dropped{origin})"
    )


_TRUNCATION_POLICY_WORDS = {
    0: "weighted stable",
    1: "non-diffuse first",
    2: "strongest power",
}


def _describe_edge_model_and_ranking(rt_config: RTConfig) -> str:
    """Return the one-line setup summary of the frozen solver knobs.

    The fold threshold and the detector radius decide which building edges
    diffract and how they are found, and the ranking decides which records
    survive a binding cap. All three are read once, when the solver is
    built, so the log of a finished run should say which program produced
    its paths.
    """
    policy = int(rt_config.truncation_policy)
    return (
        "EM edge model: folds from "
        f"{float(rt_config.edge_min_dihedral_deg):.2f} deg, detector radius "
        f"{float(rt_config.edge_capsule_radius_cm):.1f} cm; path ranking: "
        f"{_TRUNCATION_POLICY_WORDS.get(policy, str(policy))}"
    )


def _describe_window_cap(radius_cm: float) -> str:
    """Return the words for one range-dependent detector window cap."""
    if radius_cm == 0.0:
        return "fixed"
    return f"{radius_cm:.1f} cm"


def _describe_discovery_model(rt_config: RTConfig) -> str:
    """Return the one-line setup summary of the four discovery knobs.

    The receiver detector and the detector around a diffracting edge grow
    with range up to a cap, the aimed probe delivers the line of sight of
    every unoccluded link whatever the ray budget, and the election solves
    one exact relaunch per discovered chain and receiver instead of one per
    sphere crossing. All four are read once, when the solver is built, and
    all four decide what a fixed ray budget finds, so the log of a finished
    run states them beside the edge model.
    """
    return (
        "EM discovery: receiver window cap "
        f"{_describe_window_cap(float(rt_config.rx_sphere_radius_max_cm))}, "
        "edge window cap "
        f"{_describe_window_cap(float(rt_config.edge_capsule_radius_max_cm))}; "
        f"aimed line-of-sight probe {'on' if rt_config.aimed_los_rays else 'off'}; "
        f"relaunch election {'on' if rt_config.relaunch_election else 'off'}"
    )


def _describe_scatter_first_depth(reflections: int) -> str:
    """Return the words for the depth of the scatter-first class."""
    if reflections == 0:
        return "off"
    if reflections < 0:
        return "any depth"
    if reflections == 1:
        return "1 reflection"
    return f"{reflections} reflections"


def _describe_chains_and_guards(rt_config: RTConfig) -> str:
    """Return the one-line setup summary of the class and the two guards.

    The scatter-first class builds the chains that start in a diffuse
    scatter, the contact tolerance decides which pieces of a diffracting
    edge chain keep a detector where two meshes touch, and the
    inside-building state decides what a ray that crossed a wall does with
    the faces of other buildings.  All three are read once, when the solver
    is built, and all three change which records a run can hold, so the log
    of a finished run states them beside the discovery knobs.
    """
    tolerance_cm = float(rt_config.building_contact_tol_cm)
    tolerance = "off" if tolerance_cm == 0.0 else f"{tolerance_cm:.1f} cm"
    inside_guard = {
        0: "off",
        1: "on",
        2: "on, a wall drawn twice read as one",
    }.get(int(rt_config.building_inside_guard), "unknown")
    return (
        "EM chains and guards: scatter-first chains "
        f"{_describe_scatter_first_depth(int(rt_config.scatter_first_reflections))}; "
        f"building contact tolerance {tolerance}; "
        f"inside-building state {inside_guard}"
    )


_DIFFRACTION_COEFFICIENT_WORDS = {
    0: "weight free",
    1: "exact weights",
}


def _describe_diffuse_termination_depth(reflections: int) -> str:
    """Return the words for the depth before a diffuse scatter ends a chain."""
    if reflections < 0:
        return "any depth"
    if reflections == 0:
        return "first surface hit only"
    if reflections == 1:
        return "up to 1 reflection"
    return f"up to {reflections} reflections"


def _describe_diffraction_and_diffuse(rt_config: RTConfig) -> str:
    """Return the one-line setup summary of the diffraction and diffuse knobs.

    The exact diffraction children add the direct diffraction paths toward
    each receiver beside the sampled fan, the coefficient sets the amplitude
    of every diffraction record, and the termination depth says after how
    many specular reflections a wall hit may still end a chain in a diffuse
    scatter.  All three are read once, when the solver is built, and all
    three change the records a run delivers, so the log of a finished run
    states them beside the other frozen knobs.
    """
    coefficient = int(rt_config.diffraction_coefficient)
    depth = int(rt_config.diffuse_after_reflections)
    return (
        "EM diffraction and diffuse: exact diffraction children "
        f"{'on' if rt_config.keller_exact_children else 'off'}; "
        "diffraction coefficient "
        f"{_DIFFRACTION_COEFFICIENT_WORDS.get(coefficient, str(coefficient))}; "
        f"diffuse end of specular chains {_describe_diffuse_termination_depth(depth)}"
    )


def _should_emsolver_copy_ray_paths_to_host(
    write_cirs_to_db: bool, write_raypaths_to_db: bool
) -> bool:
    """Return whether DB writes need host-side ray path results.

    ClickHouse CIR inserts are derived from the host RayPathVec, so both CIR
    and raypath table writes require the EM solver to copy ray paths to host.
    """
    return write_cirs_to_db or write_raypaths_to_db


def _worst_case_host_ray_path_bytes(
    ru_infos: List[TXInfo],
    ue_infos: List[RXInfo],
    max_num_paths_per_ant_pair: int,
    fast_mode: bool,
) -> int:
    """Return the most host bytes copy_ray_paths_to_host can need per time sample.

    The EM solver keeps every RU's RayPath records of one time sample in one
    host vector: up to max_num_paths_per_ant_pair records per antenna element
    pair of every RU-UE link, plus, in fast mode, one centre record per kept
    centre path of the link. Polarizations share a record. CFRs stay on the
    device and are not counted.
    """
    ue_elements = sum(len(ue.loc_antenna) for ue in ue_infos)
    records_per_path_slot = sum(len(ru.loc_antenna) for ru in ru_infos) * ue_elements
    if fast_mode:
        records_per_path_slot += len(ru_infos) * len(ue_infos)
    return records_per_path_slot * max_num_paths_per_ant_pair * int(RAY_PATH_NBYTES)


def _check_host_ray_path_memory(
    rt_config: RTConfig, ru_infos: List[TXInfo], ue_infos: List[RXInfo]
) -> int:
    """Refuse a run whose host ray-path copy cannot fit in host memory.

    Returns 0 when the run may proceed and -1 when even the worst case would
    exceed the available host memory. Above half of it, only warns: the
    worst case assumes every antenna pair fills its path cap.
    """
    if not rt_config.copy_ray_paths_to_host:
        return 0
    mem_available = get_os_mem_available_bytes()
    if mem_available is None:
        logging.warning("Host MemAvailable unknown; skipping the ray-path memory check")
        return 0
    worst_bytes = _worst_case_host_ray_path_bytes(
        ru_infos,
        ue_infos,
        int(rt_config.max_num_paths_per_ant_pair),
        bool(rt_config.fast_mode),
    )
    tib = float(1 << 40)
    message = (
        f"opt-in tables raypaths/cirs copy ray paths to host: up to "
        f"{worst_bytes / tib:.2f} TiB per time sample ({len(ru_infos)} RUs x "
        f"{len(ue_infos)} UEs x antenna pairs x "
        f"max_num_paths_per_ant_pair={rt_config.max_num_paths_per_ant_pair}), "
        f"host MemAvailable {mem_available / tib:.2f} TiB"
    )
    if worst_bytes > mem_available:
        logging.error(
            f"{message}. Simulation size is too large to save these tables: remove "
            "raypaths and cirs from opt_in_tables, or switch to interactive mode "
            "to request CIRs for slots and RU-UE pairs of interest"
        )
        return -1
    if 2 * worst_bytes > mem_available:
        logging.warning(f"{message}. The run may exhaust memory, continue to try")
    return 0


def _is_emsolver_uses_device_result_buffers(rt_config: RTConfig) -> bool:
    """Return whether EM solver device result buffers must be allocated."""
    return bool(rt_config.write_cfr_results) or bool(rt_config.write_cir_results)


def _extract_opt_in_tables_options(
    opt_in_tables_options: Dict[str, str],
) -> Tuple[OptInTablesOptions, int]:
    """Extract opt-in tables options from request."""
    try:
        return OptInTablesOptions(**opt_in_tables_options), 0
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to extract opt-in tables options: {e}")
        return OptInTablesOptions(), -1


def tx_power_amplitude_factors(
    tx_infos: TXInfoVec, selected_rus: List[np.uint32], rt_config: RTConfig
) -> List[float]:
    """Return the transmit power amplitude factor of every selected RU.

    The solver returns a unit-power channel (1 W per element and
    polarization).  The factor that gives a call's outputs the RU's power is
    sqrt(radiated_power_w / elements / polarizations), where elements is the
    RU's element count (1 when the call runs the first antenna pair only)
    and polarizations is 2 for a dual-polarized panel.  It is computed in
    float32, the same operations the kernels used when they applied the
    power themselves, from the TXInfo the call receives: the RU record the
    RU reader built from the configured dBm value.

    Args:
        tx_infos: The RU list passed to the solver call
        selected_rus: The call's RU indices into tx_infos
        rt_config: The call's ray tracing configuration

    Returns:
        List[float]: One factor per entry of selected_rus
    """
    factors = []
    for ru in selected_rus:
        tx = tx_infos[int(ru)]
        n_el = 1 if rt_config.use_only_first_antenna_pair else len(tx.loc_antenna)
        n_pol = 2 if tx.dual_polarized_antenna else 1
        per_port = (
            np.float32(tx.radiated_power_w) / np.float32(n_el) / np.float32(n_pol)
        )
        factors.append(float(np.sqrt(np.float32(per_port))))
    return factors


# pylint: disable-next=too-many-arguments, too-many-positional-arguments
def apply_tx_power_to_call(
    stream_ptr: int,
    tx_infos: TXInfoVec,
    rx_infos: RXInfoVec,
    sel_rus: U32Vec,
    sel_ues: U32VecVec,
    rt_config: RTConfig,
    symbol_idx: int,
    symbols_per_slot: int,
    raypaths: RayPathVec,
    d_cfrs: IPtrVec,
    d_cir_results: CIRResultVec,
) -> int:
    """Apply the RU transmit power to the outputs of one solver call.

    The solver returns a unit-power channel; this is the one step that gives
    the call's CIR taps, CFR values (the call's symbol column) and ray-path
    amplitudes the power of their RU (see tx_power_amplitude_factors).  It
    must run exactly once per solver call, right after the call returns and
    before any consumer reads the outputs (database insert, CFR copy, gRPC
    transfer).  The arguments are the ones the solver call received.

    Args:
        stream_ptr: The solver's CUDA stream handle
        tx_infos: The RU list passed to the solver call
        rx_infos: The UE list passed to the solver call
        sel_rus: The call's RU indices
        sel_ues: The call's UE indices per RU
        rt_config: The call's ray tracing configuration
        symbol_idx: The call's symbol index in the slot
        symbols_per_slot: The call's symbols per slot
        raypaths: The call's ray paths, scaled in place
        d_cfrs: The call's CFR device pointers
        d_cir_results: The call's CIR results

    Returns:
        int: 0 on success, -1 when the solver library refused the step
    """
    factors = tx_power_amplitude_factors(tx_infos, list(sel_rus), rt_config)
    ret = apply_tx_power(
        tx_infos,
        rx_infos,
        sel_rus,
        sel_ues,
        rt_config,
        symbol_idx,
        symbols_per_slot,
        FloatVec(factors),
        raypaths,
        d_cfrs,
        d_cir_results,
        stream_ptr,
    )
    if ret < 0:
        logging.error(f"error in apply_tx_power: {ret}")
        return -1
    return 0


# pylint: disable-next=too-many-arguments, too-many-positional-arguments
def allocate_device_mem_and_run_emsolver(
    solver: AerialEMSolver,
    tp_time_idx: int,
    ssr: StartSimResult,
    rt_config: RTConfig,
    ue_info_at_curr_time: List[RXInfo],
    antenna_info: AntennaInfo,
    lm_selected_rus: List[np.uint32],
    lm_selected_ues: List[List[np.uint32]],
    symbol_in_slot: int,
    symbols_per_slot: int,
    d_cfrs: IPtrVec,
    d_tau_mins: IPtrVec,
    d_cir_results: CIRResultVec,
    timers: Optional[StepTimers] = None,
    marshalled: Optional[Tuple[TXInfoVec, RXInfoVec, U32Vec, U32VecVec]] = None,
) -> Tuple[RayPathVec, int]:
    """
    Allocates device memory for results and runs the EM solver.

    This function performs two main steps:
    1. Allocates device memory for storing computation results
    2. Runs the electromagnetic solver with the provided parameters

    Args:
        solver: The AerialEMSolver object
        tp_time_idx: Time index for the computation
        ssr: StartSimResult object containing simulation parameters
        rt_config: Raytracing configuration
        ue_info_at_curr_time: List of current UE information
        antenna_info: Antenna configuration information
        lm_selected_rus: Array of selected RU indices
        lm_selected_ues: Array of selected UE indices
        symbol_in_slot: Current symbol within the slot
        symbols_per_slot: Total number of symbols per slot
        d_cfrs: Vector of CFR pointers
        d_tau_mins: Vector of minimum propagation delay values
        d_cir_results: Vector of CIR result pointers
        timers: Step timers to accumulate this call's stage costs into
        marshalled: The RU/UE vectors and index vectors already built by the
            caller (TXInfoVec, RXInfoVec, U32Vec, U32VecVec); built here from
            ssr, ue_info_at_curr_time and the selections when None
    Returns:
        Tuple containing:
            - RayPathVec: Vector of ray path results
            - int: Return code (0 for success, non-zero for failure)
    """
    if timers is None:
        timers = StepTimers()

    # Built once and reused by both calls below, so that the marshalling cost
    # of the RU/UE vectors is paid once and is visible on its own.
    if marshalled is None:
        t_stage = time.perf_counter()
        tx_infos = TXInfoVec(ssr.ru_infos)
        rx_infos = RXInfoVec(ue_info_at_curr_time)
        sel_rus = U32Vec(lm_selected_rus)
        sel_ues = U32VecVec(lm_selected_ues)
        timers.t_marshal += time.perf_counter() - t_stage
    else:
        tx_infos, rx_infos, sel_rus, sel_ues = marshalled

    t_stage = time.perf_counter()
    ret = solver.allocate_device_mem_for_results(
        tx_infos,
        rx_infos,
        sel_rus,
        sel_ues,
        rt_config,
        symbols_per_slot,
        d_cfrs,
        d_tau_mins,
        d_cir_results,
    )
    timers.t_alloc += time.perf_counter() - t_stage
    if ret != 0:
        logging.error(f"error in allocate_device_mem_for_results: {ret}")
        return RayPathVec([]), ret

    raypaths = RayPathVec([])
    t_stage = time.perf_counter()
    ret = solver.run_em_solver(
        tp_time_idx,
        tx_infos,
        rx_infos,
        antenna_info,
        ssr.geometry_info,
        sel_rus,
        sel_ues,
        rt_config,
        symbol_in_slot,
        symbols_per_slot,
        raypaths,
        d_cfrs,
        d_tau_mins,
        d_cir_results,
    )
    timers.t_run += time.perf_counter() - t_stage
    if ret != 0:
        logging.error(f"error in run_em_solver: {ret}")
        return RayPathVec([]), ret

    return raypaths, ret


# pylint: disable-next=too-many-arguments, too-many-positional-arguments
def write_em_results_to_db(
    db_worker: DBWorker,
    raypaths: RayPathVec,
    lm_selected_rus: List[np.uint32],
    lm_selected_ues: List[List[np.uint32]],
    tp_time_idx: int,
    ssr: StartSimResult,
    symbol_in_slot: int,
    symbols_per_slot: int,
    h_cfrs: DeviceComplex2DVec,
    write_cirs: bool,
    write_raypaths: bool,
    write_cfrs: bool,
    opt_in_tables_options: OptInTablesOptions,
) -> int:
    """
    Write emsolver results to the database.

    This function handles writing both ray path results and CFR data to the database
    through the provided database worker.

    Args:
        db_worker: Database worker for submitting insert tasks
        raypaths: Vector of ray path results
        lm_selected_rus: Array of selected RU indices
        lm_selected_ues: Array of selected UE indices
        tp_time_idx: Time index for the computation
        ssr: StartSimResult object containing simulation parameters
        symbol_in_slot: The symbol number in the slot
        symbols_per_slot: Total number of symbols per slot
        h_cfrs: Host-side CFR data container
        write_cirs: Flag to enable writing CIR data
        write_raypaths: Flag to enable writing ray path data
        write_cfrs: Flag to enable writing CFR data

    Returns:
        int: Return code (0 for success)
    """
    if ssr.rt_config is None:
        logging.error("Invalid raytracing config")
        return -1

    if all(len(ues) == 0 for ues in lm_selected_ues):
        logging.warning(
            f"No UEs selected at time {tp_time_idx}.  "
            "Skipping write emsolver results to database."
        )
        return 0

    # CFRs are bulk-inserted at the last symbol of the slot, but the parquet
    # export may fire earlier.  Reserve the slot's time_idx range so the export
    # waits for the CFR data to land in ClickHouse before proceeding.
    if symbol_in_slot == 0:
        db_worker.reserve_cfr_timesteps(tp_time_idx, symbols_per_slot)

    db_settings = DBSettings(address=ssr.db_host, name=ssr.sim_id, port=ssr.db_port)
    only_first_pair, only_centre_records = raypath_rows_for(
        bool(ssr.rt_config.fast_mode), opt_in_tables_options
    )
    ray_task_args = RayInsertArgs(
        db_settings=db_settings,
        ray_paths=raypaths,
        selected_rus=U32Vec(lm_selected_rus),
        selected_ues=U32VecVec(lm_selected_ues),
        time_idx=tp_time_idx,
        use_first_antenna_pair=ssr.rt_config.use_only_first_antenna_pair,
        write_cirs=write_cirs,
        write_raypaths=write_raypaths,
        insert_only_first_antenna_pair=only_first_pair,
        insert_only_centre_records=only_centre_records,
    )
    db_worker.submit_ray_insert(ray_task_args)

    # only write cfrs if last symbol in the slot
    if write_cfrs and symbol_in_slot == symbols_per_slot - 1:
        cfr_task_args = CFRInsertArgs(
            db_settings=db_settings,
            cfr_data=h_cfrs,
            selected_rus=U32Vec(lm_selected_rus),
            selected_ues=U32VecVec(lm_selected_ues),
            time_idx=tp_time_idx,
            use_first_antenna_pair=ssr.rt_config.use_only_first_antenna_pair,
            samples_per_slot=symbols_per_slot,
        )
        db_worker.submit_cfr_insert(cfr_task_args)

    return 0


def validate_play_sim_inputs(ssr: StartSimResult) -> int:
    """
    Validate inputs before simulation setup.

    Args:
        ssr: StartSimResult containing simulation configuration

    Returns:
        int: 0 on success, negative error code on failure
    """
    if ssr.rt_config is None:
        logging.error("Invalid raytracing config")
        return -1
    if ssr.mobility_config is None:
        logging.error("Invalid mobility config")
        return -2
    if not ssr.start_success:
        logging.error("Start simulation was not successful")
        return -3
    if not ssr.db_host or not ssr.sim_id or not ssr.db_port:
        logging.error(
            f"Invalid database settings. "
            f"host: {ssr.db_host}, "
            f"name: {ssr.sim_id}, "
            f"port: {ssr.db_port}"
        )
        return -4

    # Check if GPU device is still available
    ret = check_nvml_health("play simulation")
    if ret != 0:
        return ret

    return 0


def _init_parquet_worker(
    parquet_config: Optional[ParquetExportConfig],
    db_settings: DBSettings,
    opt_in_db_tables: Optional[List[str]],
) -> Tuple[Optional[ParquetExportWorker], int]:
    """Create and validate a ParquetExportWorker if parquet export is configured.

    Args:
        parquet_config: Per-node parquet export config, or None if not configured.
        db_settings: Database connection settings.
        opt_in_db_tables: Tables to export; empty list if None.

    Returns:
        (worker, 0) on success or when export is not configured (worker=None).
        (None, error_code) on failure.
    """
    if parquet_config is None:
        return None, 0

    try:
        worker = ParquetExportWorker(
            config=parquet_config,
            db_settings=db_settings,
            tables=list(opt_in_db_tables) if opt_in_db_tables else [],
        )
        # Warm up the process pool before any Iceberg catalog is opened.
        # Workers forked here inherit no SQLAlchemy/SQLite state, preventing a
        # CPython gen2 GC collection from hanging mid-deserialization of the
        # third export task.
        worker.warmup_processes()

        ret = worker.validate_bucket()
        if ret != 0:
            logging.error(
                f"Failed to validate bucket for node "
                f"{parquet_config.node_id}: {ret}"
            )
            return None, ret

        ret = worker.validate_clickhouse_s3_connectivity()
        if ret != 0:
            logging.error(
                f"ClickHouse -> S3 connectivity check failed for node "
                f"{parquet_config.node_id}"
            )
            return None, ret

        ret = worker.validate_iceberg_catalog()
        if ret != 0:
            return None, ret

        logging.info(
            f"Parquet export worker initialized for node " f"{parquet_config.node_id}"
        )
        return worker, 0
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning(f"Failed to initialize Parquet export worker: {e}")
        return None, -1


def prepare_em_solver(  # noqa: C901
    ssr: StartSimResult, antenna_info: AntennaInfo, stream: cp.cuda.Stream
) -> Optional[AerialEMSolver]:
    """Prepare the EM solver.

    Args:
        ssr: StartSimResult containing simulation configuration
        antenna_info: AntennaInfo containing antenna information
        stream: CUDA stream to use for the solver

    Returns:
        Success: AerialEMSolver
        Failure: None
    """
    # Create EM Solver
    logging.info("Creating EM Solver")
    solver = None
    try:
        solver = AerialEMSolver(
            TXInfoVec(ssr.ru_infos),
            RXInfoVec(ssr.ue_infos),
            antenna_info,
            ssr.geometry_info,
            ssr.rt_config,
            stream.ptr,
        )
    except RuntimeError as e:
        logging.error(
            f"Problem initializing EM solver: {str(e)}.\n"
            f"Recommend checking your scenario settings and GPU memory usage on compute node."
        )
        cleanup_solver(solver, stream)
        return None
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to create EM solver: {e}")
        cleanup_solver(solver, stream)
        return None

    return solver


# pylint: disable-next=too-many-branches, too-many-return-statements, too-many-statements, R0914
def prepare_play_sim_context(  # noqa: C901
    ss: SimulationState,
    ssr: StartSimResult,
    users: ReadOnlyUserVec,
    scatterers: ReadOnlyScattererVec,
) -> Tuple[Optional[PlaySimContext], int]:
    """
    One-time setup: creates solver, DBWorker, antenna_info, etc.

    This function performs all the expensive initialization that should only
    happen once per scenario. It creates the EM solver, sets up database
    connections, and prepares all objects needed for simulation execution.

    Args:
        ss: Simulation state machine
        ssr: StartSimResult containing simulation configuration
        users: User (UE) mobility data
        scatterers: Scatterer mobility data
    Returns:
        Tuple of (PlaySimContext or None, error_code)
        On success: (context, 0)
        On failure: (None, negative_error_code)
    """
    sim_start_time = time.time()
    assert ssr.mobility_config is not None
    _, tp = calculate_time_steps_and_params(users, scatterers, ssr.mobility_config)
    db_settings = DBSettings(address=ssr.db_host, name=ssr.sim_id, port=ssr.db_port)

    # Validate parquet export config early, before allocating GPU resources.
    parquet_worker, ret = _init_parquet_worker(
        ssr.parquet_export_config, db_settings, ssr.opt_in_db_tables
    )
    if ret != 0:
        return None, ret

    # Clean up files from previous run with same sim_id
    if parquet_worker is not None:
        ret = parquet_worker.cleanup_previous_run()
        if ret < 0:
            logging.error(f"Failed to cleanup previous run: {ret}")
            return None, ret

    # Convert antenna info
    antenna_info, ret = to_emsolver_antenna_info(ssr.panels, ssr.patterns)
    if ret != 0:
        logging.error(f"to_emsolver_antenna_info returned {ret}")
        return None, ret

    # Database initialization (only if not resuming from paused state)
    if ss.get_state() != SimState.PAUSED_SIM:
        ret = insert_ues(db_settings, users, ssr.mobility_config.scale)
        if ret != 0:
            logging.error(f"insert_ues returned {ret}")
            return None, ret

        ret = insert_scatterers(db_settings, scatterers, ssr.mobility_config.scale)
        if ret != 0:
            logging.error(f"insert_scatterers returned {ret}")
            return None, ret

        ret = add_time_info_to_db(db_settings, time_params=tp)
        if ret != 0:
            logging.error(f"add_time_info_to_db returned {ret}")
            return None, ret

        ret = insert_rus(db_settings, ssr.ru_infos)
        if ret != 0:
            logging.error(f"insert_rus returned {ret}")
            return None, ret

        ret = insert_panels(db_settings, antenna_info.panels)
        if ret != 0:
            logging.error(f"insert_panels returned {ret}")
            return None, ret

        ret = insert_patterns(db_settings, antenna_info.patterns)
        if ret != 0:
            logging.error(f"insert_patterns returned {ret}")
            return None, ret

        # Export setup tables (small, one-time).
        if parquet_worker is not None:
            ret = parquet_worker.export_setup_tables(_SETUP_TABLES)
            if ret < 0:
                logging.error("Parquet setup table export failed (Iceberg error)")
                return None, ret

    # Extract write flags from opt_in_db_tables
    write_cfrs_to_db, write_cirs_to_db, write_raypaths_to_db = _extract_opt_in_tables(
        ssr.opt_in_db_tables
    )

    logging.debug(f"write_cfrs_to_db: {write_cfrs_to_db}")
    logging.debug(f"fft_size: {ssr.ru_infos[0].fft_size}")

    logging.info(
        _describe_opt_in_tables(
            write_cfrs_to_db, write_cirs_to_db, write_raypaths_to_db
        )
    )

    logging.debug(f"opt in db tables: {list(ssr.opt_in_db_tables)}")
    # RTConfig is built before DB opt-in tables are available. Finalize these
    # result flags here so the solver allocates only the outputs this run needs.
    rt_config = ssr.rt_config
    assert rt_config is not None
    rt_config.write_cfr_results = write_cfrs_to_db
    rt_config.copy_ray_paths_to_host = _should_emsolver_copy_ray_paths_to_host(
        write_cirs_to_db, write_raypaths_to_db
    )
    logging.debug(f"write_cfr_results: {rt_config.write_cfr_results}")
    logging.debug(f"copy_ray_paths_to_host: {rt_config.copy_ray_paths_to_host}")
    ret = _check_host_ray_path_memory(rt_config, ssr.ru_infos, ssr.ue_infos)
    if ret != 0:
        return None, ret

    logging.info(_describe_em_mode(bool(rt_config.fast_mode), tp.samples_per_slot))
    logging.info(
        _describe_path_cap(
            int(rt_config.max_num_paths_per_ant_pair), ssr.em_path_cap_source
        )
    )
    logging.info(_describe_edge_model_and_ranking(rt_config))
    logging.info(_describe_discovery_model(rt_config))
    logging.info(_describe_chains_and_guards(rt_config))
    logging.info(_describe_diffraction_and_diffuse(rt_config))

    opt_in_tables_options, ret = _extract_opt_in_tables_options(
        ssr.opt_in_tables_options
    )
    if ret != 0:
        logging.error(f"Failed to extract opt-in tables options: {ret}")
        return None, ret
    logging.debug(f"opt_in_tables_options: {ssr.opt_in_tables_options}")
    if write_raypaths_to_db:
        logging.info(
            _describe_raypath_rows(
                bool(rt_config.fast_mode),
                opt_in_tables_options.raypaths,
                option_given="raypaths" in ssr.opt_in_tables_options,
            )
        )

    selected_rus = [np.uint32(idx) for idx in range(len(ssr.ru_infos))]
    selected_ues = [
        [np.uint32(idx) for idx in range(len(ssr.ue_infos))] for _ in selected_rus
    ]

    # CUDA device setup
    device_id = 0
    ret = setup_cuda_device(device_id)
    if ret != 0:
        return None, ret
    devices_to_log = [device_id]
    device_names = [""]

    if (
        log_gpu_mem_usage("[Before EM solver setup]", devices_to_log, device_names)
        is None
    ):
        logging.error(f"error in log_gpu_mem_usage for device {devices_to_log}")
        return None, -1

    try:
        stream = cp.cuda.Stream()
    except cp.cuda.runtime.CUDARuntimeError as e:
        logging.error(f"Failed to create stream for device {device_id}: {e}")
        return None, -1

    # Add scatterers into geometry_info before creating EMSolver object
    has_scatterer_mesh = bool(ssr.geometry_info.scatterer_mesh)  # type: ignore[union-attr]
    if not has_scatterer_mesh and len(scatterers) > 0:
        logging.error(
            "Vehicular scatterers are enabled but a scatterer mesh is not found"
        )
        return None, -1

    ssr.geometry_info.scatterer_info = ScattererInfoVec()  # type: ignore[union-attr]
    scatterer_info, ret = load_scatterers(scatterers)
    if ret != 0:
        logging.error(f"load_scatterers returned {ret}")
        return None, -1
    logging.debug(f"Load {len(scatterer_info)} scatterer info.")
    ssr.geometry_info.scatterer_info = scatterer_info  # type: ignore[union-attr]

    # Create EM Solver
    solver = prepare_em_solver(ssr, antenna_info, stream)
    if solver is None:
        logging.error("Failed to create EM solver")
        return None, -1

    ctx: Optional[PlaySimContext] = None
    try:
        if (
            log_gpu_mem_usage("[After EM solver setup]", devices_to_log, device_names)
            is None
        ):
            logging.error(f"error in log_gpu_mem_usage for device {devices_to_log}")
            return None, -1

        solver.register_py_logger()

        # Create database worker
        db_worker = DBWorker(
            db_settings=db_settings,
            write_cirs=write_cirs_to_db,
            write_raypaths=write_raypaths_to_db,
            write_cfrs=write_cfrs_to_db,
            ru_infos=ssr.ru_infos,
            ue_infos=ssr.ue_infos,
            worker_mode=ssr.db_worker_mode,
        )

        meters_per_unit = 1.0 / ssr.mobility_config.scale

        # Device result pointers remain owned by the runtime context so cleanup
        # can reclaim an allocation when a stop/error interrupts a slot.
        d_cfrs = IPtrVec([0] * len(selected_rus))
        d_tau_mins = IPtrVec([0] * len(selected_rus))

        d_cir_results = CIRResultVec([])

        logging.debug(
            f"prepare_play_sim_context setup took {time.time() - sim_start_time:.1f} seconds"
        )

        # Create and return the context
        ctx = PlaySimContext(
            ss=ss,
            ssr=ssr,
            users=users,
            scatterers=scatterers,
            antenna_info=antenna_info,
            db=SimDbContainer(
                db_settings=db_settings,
                db_worker=db_worker,
                write_cfrs=write_cfrs_to_db,
                write_cirs=write_cirs_to_db,
                write_raypaths=write_raypaths_to_db,
                opt_in_tables_options=opt_in_tables_options,
                parquet_worker=parquet_worker,
            ),
            runtime=SimRuntimeContainer(
                solver=solver,
                stream=stream,
                d_cfrs=d_cfrs,
                d_tau_mins=d_tau_mins,
                d_cir_results=d_cir_results,
                selected_rus=selected_rus,
                selected_ues=selected_ues,
            ),
            progress=SimProgressContainer(tp=tp, sim_start_time=sim_start_time),
            meters_per_unit=meters_per_unit,
            devices_to_log=devices_to_log,
            device_names=device_names,
        )

        return ctx, 0
    finally:
        if ctx is None:
            cleanup_solver(solver, stream)
            solver = None
            stream = None


def run_single_time_step(ctx: PlaySimContext) -> int:
    """
    Execute one time step of the simulation.

    This function processes a single time step:
    - Updates UE and scatterer positions
    - Runs the EM solver
    - Writes results to database

    The per-stage cost of the step is written to the log as a single EM_STEP
    line, also when the step fails, so a run can be read back from its log.

    Args:
        ctx: PlaySimContext containing all simulation state and objects

    Returns:
        int: 0 on success, negative error code on failure
    """
    timers = StepTimers()
    t_step_start = time.perf_counter()
    try:
        return _run_single_time_step(ctx, timers)
    finally:
        timers.t_step = time.perf_counter() - t_step_start
        logging.info(timers.format_line(ctx.progress.tp.time_idx))


# pylint: disable-next=too-many-branches, too-many-return-statements, too-many-statements
def _run_single_time_step(  # noqa: C901  # pylint: disable=too-many-branches
    ctx: PlaySimContext, timers: StepTimers
) -> int:
    """
    Run one time step and record the cost of each of its stages.

    Args:
        ctx: PlaySimContext containing all simulation state and objects
        timers: Step timers, filled in as the step progresses

    Returns:
        int: 0 on success, negative error code on failure
    """
    tp = ctx.progress.tp
    ss = ctx.ss
    ssr = ctx.ssr

    tp.time_idx = ss.get_time_idx()
    batch = calculate_batch(tp)
    slot = calculate_slot_within_batch(tp)
    symbol_in_slot = calculate_sample_within_slot(tp)
    progress = float(tp.time_idx + 1) / float(tp.num_time_steps)
    ss.set_progress(progress)

    time_log = (
        f"sample={tp.time_idx+1}/{tp.num_time_steps} "
        f"({progress * 100.0:.1f}%), batch={batch}"
    )
    if tp.slot_symbol_mode:
        time_log = (
            f"sample={tp.time_idx+1}/{tp.num_time_steps} ({progress*100.0:.1f}%), "
            f"batch={batch}, slot={slot}, symbol={symbol_in_slot}"
        )
    logging.info(f"Computing time {time_log}")

    if (
        log_gpu_mem_usage(f"[start {time_log}]", ctx.devices_to_log, ctx.device_names)
        is None
    ):
        logging.error(f"error in log_gpu_mem_usage for device {ctx.devices_to_log}")
        return -1

    # Update UE positions
    t_stage = time.perf_counter()
    ue_info_at_curr_time, ret = update_ue_info(
        tp.time_idx, ctx.users, ctx.antenna_info.panels, ctx.meters_per_unit
    )
    timers.t_ueinfo = time.perf_counter() - t_stage
    if ret != 0:
        logging.error(f"update_ue_info returned {ret}")
        return ret

    # Update scatterer positions
    has_scatterer_mesh = bool(ssr.geometry_info.scatterer_mesh)  # type: ignore[union-attr]
    if not has_scatterer_mesh and len(ctx.scatterers) > 0:
        logging.error(
            "Vehicular scatterers are enabled but a scatterer mesh is not found"
        )
        return -1
    ssr.geometry_info.scatterer_info = ScattererInfoVec()  # type: ignore[union-attr]
    scatterer_info_curr_time, ret = update_scatterer_info(
        tp.time_idx, ctx.scatterers, ctx.meters_per_unit
    )
    if ret != 0:
        logging.error(f"update_scatterer_info returned {ret}")
        return -1
    ssr.geometry_info.scatterer_info = scatterer_info_curr_time  # type: ignore[union-attr]

    ret = _run_time_step_em(
        ctx=ctx,
        ue_info_at_curr_time=ue_info_at_curr_time,
        symbol_in_slot=symbol_in_slot,
        timers=timers,
    )
    if ret != 0:
        return ret

    # Increment time index if simulation is still running
    if ss.get_state() in (SimState.ONGOING_SIM, SimState.PAUSED_SIM):
        ss.increment_time_idx()
        ctx.progress.completed_time_steps = ss.get_time_idx()

    # Check for DB worker errors.  This call blocks while the database
    # workers are saturated, which is the step's back-pressure cost.
    t_stage = time.perf_counter()
    results, _ = ctx.db.db_worker.check_completed()
    timers.t_backpressure = time.perf_counter() - t_stage
    if results.cirs_ret != 0 or results.raypaths_ret != 0 or results.cfrs_ret != 0:
        return -1

    if (
        log_gpu_mem_usage(f"[end {time_log}]", ctx.devices_to_log, ctx.device_names)
        is None
    ):
        logging.error(f"error in log_gpu_mem_usage for device {ctx.devices_to_log}")
        return -1

    # Trigger Parquet export check (uploads when timesteps_per_file reached)
    # Only exports data for timesteps confirmed written to DB
    if ctx.db.parquet_worker is not None:
        ctx.db.parquet_worker.on_timestep_complete(
            batch_idx=batch,
            time_idx_in_batch=calculate_time_idx_in_batch(tp),
            timesteps_per_batch=calculate_timesteps_per_batch(tp),
            db_completed_timesteps=ctx.db.db_worker.get_db_completed_timesteps(),
            wait_for_db=ctx.db.db_worker.join_all,
        )

    return 0


# pylint: disable-next=too-many-return-statements
def _run_time_step_em(  # noqa: C901
    ctx: PlaySimContext,
    ue_info_at_curr_time: List[RXInfo],
    symbol_in_slot: int,
    timers: StepTimers,
) -> int:
    """Run a single time step in pure EM mode.

    Uses a per-symbol lifecycle when device result buffers are needed:
    - First symbol: allocate device memory + run EM solver
    - Middle symbols: run EM solver only (memory already allocated)
    - Last symbol: run EM solver (if sps>1), copy CFR to host, deallocate
    - Every symbol: write results to DB (CFR write gated on last symbol internally)
    """
    symbols_per_slot = ctx.progress.tp.samples_per_slot
    is_first_sym = symbol_in_slot == 0
    is_last_sym = symbol_in_slot == symbols_per_slot - 1
    if ctx.ssr.rt_config is None:
        logging.error("Invalid raytracing config")
        return -1
    uses_device_result_buffers = _is_emsolver_uses_device_result_buffers(
        ctx.ssr.rt_config
    )

    raypaths = RayPathVec([])

    # The RU/UE vectors of this solver call, built once: the call and the
    # transmit power step after it take the same ones.
    t_stage = time.perf_counter()
    tx_infos = TXInfoVec(ctx.ssr.ru_infos)
    rx_infos = RXInfoVec(ue_info_at_curr_time)
    sel_rus = U32Vec(ctx.runtime.selected_rus)
    sel_ues = U32VecVec(ctx.runtime.selected_ues)
    timers.t_marshal += time.perf_counter() - t_stage

    if is_first_sym and uses_device_result_buffers:
        raypaths, ret = allocate_device_mem_and_run_emsolver(
            solver=ctx.runtime.solver,
            tp_time_idx=ctx.progress.tp.time_idx,
            ssr=ctx.ssr,
            rt_config=ctx.ssr.rt_config,
            ue_info_at_curr_time=ue_info_at_curr_time,
            antenna_info=ctx.antenna_info,
            lm_selected_rus=ctx.runtime.selected_rus,
            lm_selected_ues=ctx.runtime.selected_ues,
            symbol_in_slot=symbol_in_slot,
            symbols_per_slot=symbols_per_slot,
            d_cfrs=ctx.runtime.d_cfrs,
            d_tau_mins=ctx.runtime.d_tau_mins,
            d_cir_results=ctx.runtime.d_cir_results,
            timers=timers,
            marshalled=(tx_infos, rx_infos, sel_rus, sel_ues),
        )
        if ret != 0:
            logging.error(f"error in allocate_device_mem_and_run_emsolver: {ret}")
            return ret
    else:
        t_stage = time.perf_counter()
        ret = ctx.runtime.solver.run_em_solver(
            ctx.progress.tp.time_idx,
            tx_infos,
            rx_infos,
            ctx.antenna_info,
            ctx.ssr.geometry_info,
            sel_rus,
            sel_ues,
            ctx.ssr.rt_config,
            symbol_in_slot,
            symbols_per_slot,
            raypaths,
            ctx.runtime.d_cfrs,
            ctx.runtime.d_tau_mins,
            ctx.runtime.d_cir_results,
        )
        timers.t_run += time.perf_counter() - t_stage
        if ret != 0:
            logging.error(f"error in run_em_solver: {ret}")
            return ret  # type: ignore[no-any-return]

    # The one place every mode passes (slow; fast cold and warm symbols; CFR
    # and CIR buffers on or off): the solver's unit-power outputs of this
    # call get the RU transmit power here, before the CFR copy and the
    # database submit read them.  Counted in t_run, as part of the call.
    t_stage = time.perf_counter()
    ret = apply_tx_power_to_call(
        stream_ptr=ctx.runtime.stream.ptr,
        tx_infos=tx_infos,
        rx_infos=rx_infos,
        sel_rus=sel_rus,
        sel_ues=sel_ues,
        rt_config=ctx.ssr.rt_config,
        symbol_idx=symbol_in_slot,
        symbols_per_slot=symbols_per_slot,
        raypaths=raypaths,
        d_cfrs=ctx.runtime.d_cfrs,
        d_cir_results=ctx.runtime.d_cir_results,
    )
    timers.t_run += time.perf_counter() - t_stage
    if ret != 0:
        return ret

    timers.n_raypaths = len(raypaths)

    t_stage = time.perf_counter()
    h_cfrs = DeviceComplex2DVec([DeviceComplexVec()] * len(ctx.runtime.d_cfrs))
    if is_last_sym and ctx.db.write_cfrs:
        ret = ctx.runtime.solver.copy_results_from_device_to_host(
            U32Vec(ctx.runtime.selected_rus),
            U32VecVec(ctx.runtime.selected_ues),
            ctx.ssr.rt_config,
            symbols_per_slot,
            ctx.runtime.d_cfrs,
            h_cfrs,
        )
        if ret < 0:
            logging.error(f"error in copy_results_from_device_to_host: {ret}")
            return ret  # type: ignore[no-any-return]
    timers.t_cfrcopy = time.perf_counter() - t_stage

    t_stage = time.perf_counter()
    ret = write_em_results_to_db(
        db_worker=ctx.db.db_worker,
        raypaths=raypaths,
        lm_selected_rus=ctx.runtime.selected_rus,
        lm_selected_ues=ctx.runtime.selected_ues,
        tp_time_idx=ctx.progress.tp.time_idx,
        ssr=ctx.ssr,
        symbol_in_slot=symbol_in_slot,
        symbols_per_slot=symbols_per_slot,
        h_cfrs=h_cfrs,
        write_cirs=ctx.db.write_cirs,
        write_raypaths=ctx.db.write_raypaths,
        write_cfrs=ctx.db.write_cfrs,
        opt_in_tables_options=ctx.db.opt_in_tables_options,
    )
    timers.t_db_submit = time.perf_counter() - t_stage
    if ret != 0:
        logging.error(f"write_em_results_to_db returned {ret}")
        return ret

    t_stage = time.perf_counter()
    if is_last_sym and uses_device_result_buffers:
        ret = ctx.runtime.solver.deallocate_device_mem_for_results(
            ctx.ssr.rt_config,
            ctx.runtime.d_cfrs,
            ctx.runtime.d_tau_mins,
            CIRResultVec([]),
        )
        if ret != 0:
            logging.error(f"error in deallocate_device_mem_for_results: {ret}")
            return ret  # type: ignore[no-any-return]
    timers.t_dealloc = time.perf_counter() - t_stage

    return 0


def iter_simulation_loop(
    ctx: PlaySimContext,
) -> Generator[tuple[int, int, int], None, None]:
    """
    Drive the simulation loop one time step at a time.

    Yields (return_code, completed_steps, total_steps) after each time step.
    The caller can interleave progress reporting between iterations.

    Args:
        ctx: PlaySimContext containing all simulation state and objects

    Yields:
        tuple: (ret, completed, total) where ret is 0 on success
    """
    total = ctx.progress.tp.num_time_steps
    while ctx.ss.get_state() == SimState.ONGOING_SIM and ctx.ss.get_time_idx() < total:
        ret = run_single_time_step(ctx)
        completed = ctx.progress.completed_time_steps
        yield (ret, completed, total)
        if ret != 0:
            return


def run_simulation_loop(ctx: PlaySimContext) -> int:
    """
    Run the full simulation loop.

    This function runs the main simulation loop, iterating through all time steps
    and calling run_single_time_step for each one.

    Args:
        ctx: PlaySimContext containing all simulation state and objects

    Returns:
        int: 0 on success, negative error code on failure
    """
    ctx.ss.consume(SimTrigger.SIM_PLAY)

    # Call the generator function to drive the simulation loop
    # so it can also share progress in server/client mode
    for ret, _, _ in iter_simulation_loop(ctx):
        if ret != 0:
            return ret

    return 0


def _describe_timesteps(timesteps: List[int], limit: int = 20) -> str:
    """Name the timesteps, the first ``limit`` of them and a count of the rest."""
    if not timesteps:
        return "not recorded"
    shown = ", ".join(str(t) for t in timesteps[:limit])
    rest = len(timesteps) - limit
    return shown if rest <= 0 else f"{shown} and {rest} more"


def finalize_simulation(ctx: PlaySimContext) -> int:
    """
    Write final simulation results to database.

    This function should be called after the simulation loop completes successfully.
    It flushes retained EM results and optional Parquet exports.

    Args:
        ctx: PlaySimContext containing all simulation state and objects

    A failed database insert (the ``join_all`` result or the worker's failed
    timesteps) keeps the ClickHouse tables: the export stops at the first
    timestep that is not in the database, so clearing the tables would lose
    the rows not exported.  The failure is logged as an ERROR naming the
    timesteps and the function returns -1; without a failure the tables are
    cleared as ``clear_db_on_export_complete`` says.

    Returns:
        int: 0 on success, negative error code on failure
    """
    if ctx.ss.get_state() != SimState.ONGOING_SIM:
        # Simulation was stopped or paused, don't write final results
        return 0

    # Flush any remaining Parquet exports
    if ctx.db.parquet_worker is not None:
        insert_failed = False
        failed_timesteps: List[int] = []
        # Wait for all DB writes to complete before flushing Parquet exports
        # This ensures all data is in ClickHouse before export
        if ctx.db.db_worker:
            logging.info(
                "Waiting for all DB writes to complete before Parquet flush..."
            )
            insert_result = ctx.db.db_worker.join_all()
            insert_failed = any(code != 0 for code in insert_result)
            failed_timesteps = sorted(ctx.db.db_worker.get_db_failed_timesteps())
            logging.info("All DB writes complete")

        tp = ctx.progress.tp
        db_completed = ctx.db.db_worker.get_db_completed_timesteps()
        ctx.db.parquet_worker.flush_remaining(
            batch_idx=calculate_batch(tp),
            time_idx_in_batch=calculate_time_idx_in_batch(tp),
            timesteps_per_batch=calculate_timesteps_per_batch(tp),
            db_completed_timesteps=db_completed,
        )
        logging.info("Flushed remaining Parquet exports")

        parquet_ret = ctx.db.parquet_worker.join_all()
        if parquet_ret != 0:
            logging.error("Some Parquet exports failed during finalization")
            return parquet_ret

        summary = ctx.db.parquet_worker.get_summary()
        logging.info(
            f"Parquet export complete: {summary.success_count}/{summary.total_files} "
            f"files, {summary.total_rows} rows"
        )

        if insert_failed or failed_timesteps:
            logging.error(
                "Database inserts failed (timesteps: "
                f"{_describe_timesteps(failed_timesteps)}); the export stops at "
                "the first timestep missing from the database, so the ClickHouse "
                "tables are kept, not cleared"
            )
            return -1

        if ctx.db.parquet_worker.config.clear_db_on_export_complete:
            ret = clear_sim_results_from_db(ctx.db.db_settings)
            if ret != 0:
                logging.error("Failed to clear ClickHouse after export")
            else:
                logging.info("Cleared ClickHouse tables after export")

    return 0


def cleanup_play_sim_context(ctx: PlaySimContext, ret: int) -> int:
    """
    Cleanup wrapper around perform_cleanup().

    This function should be called in a finally block to ensure proper cleanup
    of all resources allocated during setup.

    Args:
        ctx: PlaySimContext containing all simulation state and objects
        ret: Return code from simulation execution

    Returns:
        int: Final return code after cleanup
    """
    try:
        result = perform_cleanup(
            ctx.ss,
            ctx.ssr.sim_id,
            ctx.ssr.rt_config,
            ctx.runtime.d_cfrs,
            ctx.runtime.d_tau_mins,
            ctx.runtime.d_cir_results,
            ctx.progress.sim_start_time,
            ctx.progress.tp.num_time_steps,
            ctx.db.db_worker,
            ctx.runtime.solver,
            ctx.runtime.stream,
            ret,
            parquet_worker=ctx.db.parquet_worker,
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"perform_cleanup failed: {e}")
        result = -1
    finally:
        # Destroy solver before stream — in case the solver's destructor uses the CUDA
        # stream (e.g. OptiX teardown). If Python's GC destroys the
        # stream first, the solver segfaults on the stale cudaStream_t pointer.
        ctx.runtime.solver = None
        ctx.runtime.stream = None
    return result


# pylint: disable-next=too-many-branches, too-many-return-statements, too-many-statements, R0914
def handler_play_sim(  # noqa: C901
    ss: SimulationState,
    ssr: StartSimResult,
    users: ReadOnlyUserVec,
    scatterers: ReadOnlyScattererVec,
) -> int:
    """
    Start the simulation, not including reading data from stage.

    This is the main entry point for running a simulation. It validates inputs,
    sets up the simulation context, runs the simulation loop, and handles cleanup.

    For more granular control (e.g., running single time steps), use the decomposed
    functions directly:
    - validate_play_sim_inputs() - Validate configuration
    - prepare_play_sim_context() - One-time setup
    - run_single_time_step() - Execute one time step
    - run_simulation_loop() - Run full simulation
    - finalize_simulation() - Write final results
    - cleanup_play_sim_context() - Cleanup resources

    Args:
        ss: Simulation state machine
        ssr: StartSimResult containing simulation configuration
        users: User (UE) mobility data
        scatterers: Scatterer mobility data
    Returns:
        int: 0 on success, negative error code on failure
    """
    # Validate inputs
    ret = validate_play_sim_inputs(ssr)
    if ret != 0:
        logging.error(f"Failed to validate play_sim inputs: {ret}")
        return ret

    # Prepare context (one-time setup)
    ctx, ret = prepare_play_sim_context(ss, ssr, users, scatterers)
    if ret != 0 or ctx is None:
        logging.error(f"Failed to prepare play_sim context: {ret}")
        return ret

    try:
        # Run simulation loop
        ret = run_simulation_loop(ctx)
        if ret != 0:
            logging.error(f"Simulation loop failed: {ret}")
            return ret

        # Finalize (write final results)
        ret = finalize_simulation(ctx)
        if ret != 0:
            logging.error(f"Failed to finalize simulation: {ret}")
            return ret
        return ret

    except Exception:  # pylint: disable=broad-exception-caught
        logging.error("Exception occurred during simulation", exc_info=True)
        ret = -1
        return ret
    finally:
        cleanup_play_sim_context(ctx, ret)

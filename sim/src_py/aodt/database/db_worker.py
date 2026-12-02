# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Database worker pool manager."""

from concurrent.futures import (
    Executor,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    Future,
    wait,
    FIRST_COMPLETED,
)
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Set, Tuple
import multiprocessing as mp
import logging
import time
import numpy as np
from aodt.utils import DeviceComplex2DVec  # type: ignore[attr-defined]
from aodt.emsolver import (  # type: ignore[attr-defined]
    RayPathVec,
    TXInfo,
    RXInfo,
    TXInfoVec,
    RXInfoVec,
)
from aodt.logger.log import setup_worker_process_logging
from aodt.database import (  # type: ignore[attr-defined]
    insert_cirs,
    insert_cfrs,
    insert_raypaths,
    DBSettings,
)

# How the insert tasks are carried out.  "thread", the default, runs each task
# on a worker thread of this process: the insert functions take the ray paths
# and the node lists as opaque C++ vectors and release the GIL for the whole
# build and send, so they overlap the simulation loop while reading the ray
# paths where the solver left them - no copy, no pickle, no pipe.  "process"
# hands each task to a forked worker process instead, which means the whole
# ray path vector is pickled into a pipe and rebuilt on the other side; at
# 1 RU x 1 110 UE that costs about a tenth of the loop.
#
# What "process" buys is crash isolation.  A fault inside the C++ insert takes
# down a pool child in process mode and the simulation itself in thread mode;
# process mode does not survive it gracefully either (the pool breaks and the
# next submit raises), but it does not lose the simulation state.  Select it
# with db.worker_mode: process.
WORKER_MODE_PROCESS = "process"
WORKER_MODE_THREAD = "thread"
WORKER_MODES = (WORKER_MODE_PROCESS, WORKER_MODE_THREAD)
DEFAULT_WORKER_MODE = WORKER_MODE_THREAD


def resolve_worker_mode(worker_mode: str) -> str:
    """Return the worker mode to use, falling back on an unknown name.

    Args:
        worker_mode: Requested mode, "process", "thread", or empty for the
            built-in default (thread)

    Returns:
        str: The requested mode when it is known, the default otherwise
    """
    if not worker_mode:
        return DEFAULT_WORKER_MODE
    if worker_mode in WORKER_MODES:
        return worker_mode
    logging.error(
        f"Unknown db.worker_mode '{worker_mode}'; "
        f"using '{DEFAULT_WORKER_MODE}'.  Known modes: {', '.join(WORKER_MODES)}"
    )
    return DEFAULT_WORKER_MODE


# A check_completed() call that waits longer than this for a database worker
# to free up is reported as back-pressure: the solver is producing results
# faster than they can be inserted.
_BACKPRESSURE_WARN_SECONDS = 1.0

# Placeholder that blocks a timestep from being marked "complete" until
# the real CFR future replaces it.  See reserve_cfr_timesteps / submit_cfr_insert.
_CFR_PLACEHOLDER: "Future[InsertResult]" = Future()


@dataclass
class OptInTablesOptions:
    """Options for writing opt-in tables to the database."""

    raypaths: str = "first"


def raypath_rows_for(fast_mode: bool, options: OptInTablesOptions) -> Tuple[bool, bool]:
    """Return which records the raypaths table receives, as the two insert flags.

    The pair is (insert_only_first_antenna_pair, insert_only_centre_records).
    In fast mode the solver traces one centre path per RU-UE pair and derives
    the per-antenna-pair records from it, so the table holds the centre
    records: one row per path per RU-UE pair, carrying the centre path's own
    amplitude, whatever the raypaths option says.  Slow mode follows the
    option: "first" writes element pair (0, 0) only, anything else every pair.
    """
    if fast_mode:
        return False, True
    return options.raypaths == "first", False


class InsertResult(NamedTuple):
    """
    Result from database insertion operations.

    Attributes:
        cirs_ret: Return code from CIR insertion (0 for success, non-zero for failure)
        raypaths_ret: Return code from raypath insertion
        cfrs_ret: Return code from CFR insertion
    """

    cirs_ret: int = 0
    raypaths_ret: int = 0
    cfrs_ret: int = 0


@dataclass
# pylint: disable-next=too-many-instance-attributes
class RayInsertArgs:
    """
    Task definition for raypath database insertions.

    Attributes:
        ray_paths: List of ray path data to be inserted
        selected_rus: List of selected transmitter indices
        selected_ues: List of lists containing receiver indices
        time_idx: Time index for the data
        use_first_antenna_pair: Whether to use only the first antenna pair
        write_cirs: Whether to write Channel Impulse Responses
        write_raypaths: Whether to write ray paths
        db_settings: Database connection settings
        insert_only_first_antenna_pair: Whether to insert only one antenna pair (default: True)
        insert_only_centre_records: Whether the raypaths table receives the fast-mode
            centre records only (one row per path per RU-UE pair); see raypath_rows_for

    """

    ray_paths: RayPathVec
    selected_rus: List[np.uint32]
    selected_ues: List[List[np.uint32]]
    time_idx: int
    use_first_antenna_pair: bool
    write_cirs: bool
    write_raypaths: bool
    db_settings: DBSettings
    insert_only_first_antenna_pair: bool
    insert_only_centre_records: bool = False


@dataclass
# pylint: disable-next=too-many-instance-attributes
class CFRInsertArgs:
    """
    Task definition for Channel Frequency Response database insertions.

    Attributes:
        cfr_data: List of lists containing complex CFR data
        selected_rus: List of selected transmitter indices
        selected_ues: List of lists containing receiver indices
        time_idx: Time index for the data
        use_first_antenna_pair: Whether to use only the first antenna pair
        samples_per_slot: Number of samples per time slot
        db_settings: Database connection settings
    """

    cfr_data: DeviceComplex2DVec
    selected_rus: List[np.uint32]
    selected_ues: List[List[np.uint32]]
    time_idx: int
    use_first_antenna_pair: bool
    samples_per_slot: int
    db_settings: DBSettings


def _handle_ray_inserts(
    task: RayInsertArgs, store: Optional["_ProcessLocalStore"] = None
) -> InsertResult:
    """Handle both CIR and raypath insertions in the same process.

    ``store`` carries the RU/UE vectors the inserts index.  A worker thread
    is handed the store of the pool it belongs to; a worker process is handed
    none and reads the one its own initializer filled.
    """
    nodes = _process_local if store is None else store
    start_time = time.time()
    t_cirs = 0.0
    t_raypaths = 0.0
    cirs_ret = 0
    raypaths_ret = 0

    try:
        if task.write_cirs:
            t_insert = time.perf_counter()
            logging.debug(
                f"[time_sample={task.time_idx}] Adding {len(task.ray_paths)} "
                "cir results to cirs table"
            )
            cirs_ret = insert_cirs(
                task.db_settings,
                task.ray_paths,
                nodes.ru_info_vec,
                nodes.ue_info_vec,
                task.selected_rus,
                task.selected_ues,
                task.use_first_antenna_pair,
                task.time_idx,
            )
            t_cirs = time.perf_counter() - t_insert

        if task.write_raypaths:
            t_insert = time.perf_counter()
            logging.debug(
                f"[time_sample={task.time_idx}] Adding {len(task.ray_paths)} "
                "ray results to raypaths table"
            )
            raypaths_ret = insert_raypaths(
                task.db_settings,
                task.ray_paths,
                task.time_idx,
                task.insert_only_first_antenna_pair,
                task.insert_only_centre_records,
            )
            t_raypaths = time.perf_counter() - t_insert

        elapsed_ms = (time.time() - start_time) * 1000
        logging.debug(
            f"[time_sample={task.time_idx}] Rays insert took {elapsed_ms:.1f} ms"
        )
        logging.info(
            f"DB_TASK step={task.time_idx} kind=rays "
            f"t_total={elapsed_ms / 1000.0:.3f} "
            f"t_cirs={t_cirs:.3f} "
            f"t_raypaths={t_raypaths:.3f} "
            "t_cfrs=0.000 "
            f"n_raypaths={len(task.ray_paths)}"
        )

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error in ray inserts: {str(e)}")
        if cirs_ret == 0:
            cirs_ret = -1
        if raypaths_ret == 0:
            raypaths_ret = -1

    return InsertResult(cirs_ret=cirs_ret, raypaths_ret=raypaths_ret)


def _handle_cfr_insert(
    task: CFRInsertArgs, store: Optional["_ProcessLocalStore"] = None
) -> InsertResult:
    """Handle CFR insertion; ``store`` as in ``_handle_ray_inserts``."""
    nodes = _process_local if store is None else store
    start_time = time.time()
    t_cfrs = 0.0
    cfrs_ret = 0

    try:
        logging.debug(f"[time_sample={task.time_idx}] Adding CFR results to database")
        t_insert = time.perf_counter()
        cfrs_ret = insert_cfrs(
            task.db_settings,
            task.cfr_data,
            nodes.ru_info_vec,
            nodes.ue_info_vec,
            task.selected_rus,
            task.selected_ues,
            task.use_first_antenna_pair,
            task.samples_per_slot,
            task.time_idx,
        )
        t_cfrs = time.perf_counter() - t_insert

        elapsed_ms = (time.time() - start_time) * 1000
        logging.debug(
            f"[time_sample={task.time_idx}] CFRs insert took {elapsed_ms:.1f} ms"
        )
        logging.info(
            f"DB_TASK step={task.time_idx} kind=cfrs "
            f"t_total={elapsed_ms / 1000.0:.3f} "
            "t_cirs=0.000 t_raypaths=0.000 "
            f"t_cfrs={t_cfrs:.3f} "
            "n_raypaths=0"
        )

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Error in CFR insert: {str(e)}")
        cfrs_ret = -1

    return InsertResult(cfrs_ret=cfrs_ret)


class _ProcessLocalStore:  # pylint: disable=too-few-public-methods
    """Worker-local RU/UE data, in the form the insert functions take.

    The insert functions want C++ vectors, and building one out of a Python
    list is one conversion per node, out of lists that never change while the
    simulation runs.  They are built once, when the worker is initialized,
    and every task reads them.

    A worker process has one of these, filled by the pool initializer and
    reached through the module-level ``_process_local``.  A thread-mode pool
    owns its own and hands it to each task, so two such pools alive together
    in one process keep their own node lists.
    """

    def __init__(self) -> None:
        self.ru_infos: List[TXInfo] = []
        self.ue_infos: List[RXInfo] = []
        self.ru_info_vec: TXInfoVec = TXInfoVec()
        self.ue_info_vec: RXInfoVec = RXInfoVec()

    def set_nodes(self, ru_infos: List[TXInfo], ue_infos: List[RXInfo]) -> None:
        """Store the RU/UE data and the C++ vectors the inserts read.

        Args:
            ru_infos: List of transmitter information
            ue_infos: List of receiver information
        """
        self.ru_infos = ru_infos
        self.ue_infos = ue_infos
        self.ru_info_vec = TXInfoVec(ru_infos)
        self.ue_info_vec = RXInfoVec(ue_infos)


_process_local = _ProcessLocalStore()


def _worker_init(
    ru_infos: List[TXInfo],
    ue_infos: List[RXInfo],
    log_level: int = logging.NOTSET,
) -> None:
    """Initialize worker-local state.

    Runs once per worker process via ProcessPoolExecutor initializer,
    guaranteeing every worker has ru_infos/ue_infos set before handling
    any tasks.

    Args:
        ru_infos: List of transmitter information
        ue_infos: List of receiver information
        log_level: Parent root log level; gives the worker the parent's
            console handlers and level so its log lines reach the server
            output. NOTSET leaves logging untouched.
    """
    if log_level != logging.NOTSET:
        setup_worker_process_logging(log_level)
    _process_local.set_nodes(ru_infos, ue_infos)


def _warmup_func(worker_idx: int) -> None:
    """Pre-spawn database worker process.

    Data is already initialized via _worker_init (ProcessPoolExecutor
    initializer).

    Args:
        worker_idx: Index of the worker process
    """
    process = mp.current_process()
    logging.info(f"DB worker {worker_idx} (PID: {process.pid}) initialized")


# pylint: disable-next=too-many-instance-attributes
class DBWorker:
    """
    Worker pool for handling database insertions concurrently.

    Manages concurrent database insertions for CIRs, raypaths, and CFRs
    with a maximum number of concurrent workers.  A worker is either a thread
    of this process, which reads the results in place (the default), or a
    separate process, which is handed a pickled copy of the task; see
    WORKER_MODE_THREAD and WORKER_MODE_PROCESS.

    Args:
        db_settings: Databse connection settings
        write_cirs: Whether to write Channel Impulse Responses
        write_raypaths: Whether to write ray paths
        write_cfrs: Whether to write Channel Frequency Responses
        ru_infos: List of transmitter information
        ue_infos: List of receiver information
        max_workers: Maximum number of concurrent workers
        mp_context_method: Multiprocessing start method ("forkserver", "spawn",
            or "fork"). Only used in process mode. The default is "forkserver"
            because the parent is multithreaded and "fork" can hand a child a
            lock that no thread will ever release.
        worker_mode: "process", "thread", or empty for the built-in default (thread)
    """

    # pylint: disable-next=too-many-arguments, too-many-positional-arguments
    def __init__(
        self,
        db_settings: DBSettings,
        write_cirs: bool,
        write_raypaths: bool,
        write_cfrs: bool,
        ru_infos: List[TXInfo],
        ue_infos: List[RXInfo],
        max_workers: int = 10,
        mp_context_method: str = "forkserver",
        worker_mode: str = "",
    ):
        """
        Initialize the database worker pool.

        Args:
            db_settings: Database connection settings
            write_cirs: Whether to write Channel Impulse Responses
            write_raypaths: Whether to write ray paths
            write_cfrs: Whether to write Channel Frequency Responses
            max_workers: Maximum number of concurrent workers
            mp_context_method: Multiprocessing context method ("fork", "spawn", or "forkserver")
            worker_mode: "process", "thread", or empty for the built-in default (thread)
        """
        self.worker_mode = resolve_worker_mode(worker_mode)
        self.executor: Executor
        self._store: Optional[_ProcessLocalStore] = None
        if self.worker_mode == WORKER_MODE_THREAD:
            # One process, so the RU/UE lists are simply the caller's and the
            # tasks carry references to the results instead of copies.  The
            # store belongs to this pool and travels with its tasks, so a
            # second pool built in the same process cannot take it away.
            self._store = _ProcessLocalStore()
            self._store.set_nodes(ru_infos, ue_infos)
            self.executor = ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="db_worker"
            )
        else:
            # The children fill their own store from the initializer, so the
            # tasks carry none and nothing of it is pickled into them.
            mp_context = mp.get_context(mp_context_method)
            self.executor = ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=mp_context,
                initializer=_worker_init,
                initargs=(ru_infos, ue_infos, logging.getLogger().getEffectiveLevel()),
            )
        self.max_workers = max_workers
        if self.worker_mode == WORKER_MODE_PROCESS:
            self._warmup_processes()
        logging.info(f"DB workers: mode={self.worker_mode}, max_workers={max_workers}")
        self.db_settings = db_settings
        self.write_cirs = write_cirs
        self.write_raypaths = write_raypaths
        self.write_cfrs = write_cfrs
        self.pending_futures: List[Future[InsertResult]] = []
        # Futures whose insert did not return 0, so the time steps they belong
        # to are not reported as written.  See _merge_future_result.  A future
        # leaves the set once every time step it belongs to has finished.
        self.failed_futures: Set[Future[InsertResult]] = set()
        # Track futures per timestep for completion tracking
        self.timestep_futures: Dict[int, List[Future[InsertResult]]] = {}
        self.db_completed_timesteps: Set[int] = set()
        # Time steps whose inserts have all finished, at least one of them
        # with a failure.  See _update_db_completed_timesteps.
        self.db_failed_timesteps: Set[int] = set()

    def _warmup_processes(self) -> None:
        """
        Pre-spawn all worker processes by submitting dummy tasks.

        This ensures all processes are created and ready before actual work begins.
        Worker data is initialized via the ProcessPoolExecutor initializer (_worker_init),
        which guarantees every spawned worker runs it before handling any task.
        """
        warmup_futures = []
        start_time = time.time()

        for i in range(self.max_workers):
            future = self.executor.submit(_warmup_func, i)
            warmup_futures.append(future)

        for future in warmup_futures:
            try:
                future.result()
            except Exception as e:  # pylint: disable=broad-exception-caught
                logging.error(f"Process warmup failed: {str(e)}")

        elapsed_ms = (time.time() - start_time) * 1000
        logging.info(f"DB process pool warmup completed in {elapsed_ms:.1f} ms")

    def submit_ray_insert(self, task: RayInsertArgs) -> None:
        """
        Submit CIR and/or raypath insertions as a single task.

        In process mode the task, ray paths included, is pickled into the
        worker process.  In thread mode the worker thread reads the ray paths
        where they are, so the caller must not modify them until the task is
        done; the simulation loop builds a new vector per time sample.

        Args:
            task: The ray insertion task containing CIR and raypath data
        """
        if not (self.write_cirs or self.write_raypaths):
            return

        future = self.executor.submit(_handle_ray_inserts, task, self._store)
        self.pending_futures.append(future)
        # Track by timestep for completion tracking
        time_idx = task.time_idx
        if time_idx not in self.timestep_futures:
            self.timestep_futures[time_idx] = []
        self.timestep_futures[time_idx].append(future)

    def reserve_cfr_timesteps(
        self, slot_start_time_idx: int, samples_per_slot: int
    ) -> None:
        """
        Prevent parquet export from running before CFR data is in ClickHouse.

        CFR data for an entire slot is bulk-inserted at the last symbol, but
        the parquet export checks for completed timesteps incrementally.
        Without reservation, early symbols would be exported before the CFR
        insert happens, resulting in missing CFR rows in parquet files.

        Appends _CFR_PLACEHOLDER (a never-resolved Future) to
        timestep_futures for each time_idx in the slot.  Since the
        placeholder is never done, _update_db_completed_timesteps will not
        mark these timesteps as complete.  submit_cfr_insert removes the
        placeholder and replaces it with the real CFR future.

        Args:
            slot_start_time_idx: Global time_idx of the first symbol in the slot
            samples_per_slot: Number of symbols per slot
        """
        if not self.write_cfrs:
            return
        for t in range(slot_start_time_idx, slot_start_time_idx + samples_per_slot):
            if t not in self.timestep_futures:
                self.timestep_futures[t] = []
            self.timestep_futures[t].append(_CFR_PLACEHOLDER)

    def submit_cfr_insert(self, task: CFRInsertArgs) -> None:
        """
        Submit CFR insertion task.

        In process mode the CFR data is pickled into the worker process; in
        thread mode the worker thread reads it in place.

        Args:
            task: The CFR insertion task
        """
        if not self.write_cfrs:
            return

        future = self.executor.submit(_handle_cfr_insert, task, self._store)
        self.pending_futures.append(future)
        # insertCFRs writes rows for the entire slot
        # [time_idx - samples_per_slot + 1, time_idx], so track the future
        # under every time_idx it covers.
        cfr_start = task.time_idx - task.samples_per_slot + 1
        for t in range(cfr_start, task.time_idx + 1):
            if t not in self.timestep_futures:
                self.timestep_futures[t] = []
            if _CFR_PLACEHOLDER in self.timestep_futures[t]:
                self.timestep_futures[t].remove(_CFR_PLACEHOLDER)
            self.timestep_futures[t].append(future)

    def _merge_future_result(
        self, future: "Future[InsertResult]", combined: InsertResult
    ) -> InsertResult:
        """
        Fold what one finished task returned into the result of the caller.

        Every path that consumes a future goes through here, so a task that
        failed while the pool was saturated is reported exactly like one that
        failed while there was room for it: its return codes reach the caller,
        and the time steps it was part of are not reported as written.

        Args:
            future: A finished future from the insert pool
            combined: Result of the futures consumed so far

        Returns:
            InsertResult: combined, with this future's return codes folded in
        """
        try:
            result = future.result()
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.error(f"Task failed with error: {str(e)}")
            self.failed_futures.add(future)
            return InsertResult(-1, -1, -1)

        if result.cirs_ret != 0 or result.raypaths_ret != 0 or result.cfrs_ret != 0:
            self.failed_futures.add(future)
        return InsertResult(
            cirs_ret=combined.cirs_ret or result.cirs_ret,
            raypaths_ret=combined.raypaths_ret or result.raypaths_ret,
            cfrs_ret=combined.cfrs_ret or result.cfrs_ret,
        )

    def _wait_for_free_worker(self) -> InsertResult:
        """
        Block while every worker is busy, and report a long wait.

        The simulation hands results to the pool faster than they can be
        inserted whenever the database is the bottleneck.  The step then
        stalls here, which used to be invisible in the log.

        The tasks that finish while the step waits are consumed here and
        nowhere else, so what they returned is collected here too.

        Returns:
            InsertResult: Combined result of the tasks consumed while waiting
        """
        wait_start = time.perf_counter()
        pending_at_entry = len(self.pending_futures)
        combined = InsertResult()

        while len(self.pending_futures) > self.max_workers:
            done, _ = wait(self.pending_futures, return_when=FIRST_COMPLETED)
            for future in done:
                # Surfaces a worker exception and a non-zero return code.
                combined = self._merge_future_result(future, combined)
                self.pending_futures.remove(future)

        waited = time.perf_counter() - wait_start
        if waited > _BACKPRESSURE_WARN_SECONDS:
            logging.warning(
                f"DB back-pressure: waited {waited:.3f} s "
                f"with {pending_at_entry} pending inserts"
            )
        return combined

    def check_completed(self) -> Tuple[InsertResult, bool]:
        """
        Check completed tasks and return their results.

        The result covers every task consumed by this call, the ones drained
        while waiting for a free worker included.

        Returns:
            - Combined results from completed tasks
            - Boolean indicating if all tasks are done
        """
        # Block if we have too many pending tasks, and keep what the tasks
        # consumed while blocked returned.
        combined = self._wait_for_free_worker()

        # Check remaining futures non-blocking
        completed_futures = []
        all_done = True

        for future in self.pending_futures:
            if future.done():
                completed_futures.append(future)
                combined = self._merge_future_result(future, combined)
            else:
                all_done = False

        for future in completed_futures:
            self.pending_futures.remove(future)

        # Update DB completed timestep tracking
        self._update_db_completed_timesteps()

        return combined, all_done

    def _update_db_completed_timesteps(self) -> None:
        """Retire the timesteps whose inserts have all finished.

        A timestep leaves timestep_futures once every insert it is part of
        has finished, whatever the outcome, so the tracking does not grow
        over the run.  It counts as written, and goes to
        db_completed_timesteps, when none of them failed: that set gates the
        parquet export, which must not export rows the database never
        received.  Otherwise it goes to db_failed_timesteps, and stays there.

        Its failed futures leave failed_futures once no timestep still
        waiting shares them: a CFR insert covers every timestep of its slot,
        and each of those must still see the failure when it finishes.
        """
        retired_failures: Set[Future[InsertResult]] = set()
        for time_idx, futures in list(self.timestep_futures.items()):
            if time_idx in self.db_completed_timesteps:
                continue  # Already marked complete
            if not futures or not all(f.done() for f in futures):
                continue
            del self.timestep_futures[time_idx]
            failed = self.failed_futures.intersection(futures)
            if failed or time_idx in self.db_failed_timesteps:
                self.db_failed_timesteps.add(time_idx)
                retired_failures |= failed
            else:
                self.db_completed_timesteps.add(time_idx)
        if retired_failures:
            for futures in self.timestep_futures.values():
                retired_failures.difference_update(futures)
            self.failed_futures -= retired_failures

    def get_db_completed_timesteps(self) -> Set[int]:
        """
        Get the set of timesteps for which all DB writes have completed.

        Returns:
            Set of completed timestep indices.
        """
        return self.db_completed_timesteps

    def get_db_failed_timesteps(self) -> Set[int]:
        """
        Get the set of timesteps for which a DB write failed.

        Every insert of such a timestep has finished and at least one did not
        return 0, so it is never in get_db_completed_timesteps().

        Returns:
            Set of failed timestep indices.
        """
        return self.db_failed_timesteps

    def join_all(self) -> InsertResult:
        """
        Wait for all pending tasks to complete and return final results.

        This should be called at the end of the simulation to ensure all
        database operations have completed.

        Returns:
            Combined results from all completed tasks
        """
        combined = InsertResult()

        for future in self.pending_futures:
            # future.result() inside blocks until the future completes.
            combined = self._merge_future_result(future, combined)

        self.pending_futures.clear()
        # Update tracking after all futures complete
        self._update_db_completed_timesteps()
        return combined

    def shutdown(self) -> None:
        """
        Shutdown the worker pool executor.

        Waits for all pending tasks to complete before shutting down.
        """
        self.executor.shutdown(wait=True)

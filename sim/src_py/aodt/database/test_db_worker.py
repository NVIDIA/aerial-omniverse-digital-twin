# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test database thread pool manager."""

from concurrent.futures import Future
from typing import Tuple
from unittest.mock import patch, Mock

import numpy as np
from aodt.utils import (  # type: ignore[attr-defined]
    DeviceComplex2DVec,
    DeviceComplexVec,
    DeviceComplex,
    U32Vec,
    U32VecVec,
)
from aodt.emsolver import (  # type: ignore[attr-defined]
    RayPathVec,
    TXInfo,
    RXInfo,
    RayPath,
    EMInteractType,
)
from aodt.database import create_database_and_tables, DBSettings  # type: ignore[attr-defined]
from aodt.database.db_worker import (
    DBWorker,
    InsertResult,
    OptInTablesOptions,
    RayInsertArgs,
    CFRInsertArgs,
    raypath_rows_for,
    resolve_worker_mode,
    DEFAULT_WORKER_MODE,
    WORKER_MODE_PROCESS,
    WORKER_MODE_THREAD,
)

from aodt.fetcher.utils import parse_clickhouse_url

_CH_HOST, _CH_PORT = parse_clickhouse_url()


def make_cfr_data() -> DeviceComplex2DVec:
    """Make test CFR data with fft size 4."""
    return DeviceComplex2DVec(
        [
            DeviceComplexVec(
                [
                    DeviceComplex(-1.0, -2.0),
                    DeviceComplex(-3.0, -4.0),
                    DeviceComplex(-5.0, -6.0),
                    DeviceComplex(-7.0, -8.0),
                ]
            )
        ]
    )


def make_raypath() -> RayPath:
    """Make test raypath."""
    r0 = RayPath()
    r0.tx_ij = [0, 0]
    r0.rx_ij = [0, 0]
    r0.points = np.zeros((12, 3), dtype=np.float32)
    r0.point_types = [
        EMInteractType.EMISSION,
        EMInteractType.REFLECTION,
        EMInteractType.RECEPTION,
        EMInteractType.REFLECTION,
        EMInteractType.REFLECTION,
        EMInteractType.EMISSION,
        EMInteractType.REFLECTION,
        EMInteractType.EMISSION,
        EMInteractType.REFLECTION,
        EMInteractType.EMISSION,
        EMInteractType.REFLECTION,
        EMInteractType.TRANSMISSION,
    ]
    r0.object_ids = [-1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    r0.prim_ids = [6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    r0.normals = np.zeros((12, 3), dtype=np.float32)
    r0.vegetation_depths = [0.0] * 12  # pylint: disable=duplicate-code
    r0.tx_id = 1
    r0.rx_id = 2
    r0.rx_index = 0
    r0.num_points = 3
    return r0


def setup_test_data(
    write_cirs: bool,
    write_raypaths: bool,
    write_cfrs: bool,
    insert_only_first_antenna_pair: bool = True,
    worker_mode: str = "",
) -> Tuple[RayInsertArgs, CFRInsertArgs, DBWorker]:
    """Set up test database and return common test data."""
    db_settings = DBSettings(address=_CH_HOST, name="asim_test", port=_CH_PORT)
    assert create_database_and_tables(db_settings) == 0

    ray_task = RayInsertArgs(
        ray_paths=RayPathVec([make_raypath()]),
        selected_rus=U32Vec([0]),
        selected_ues=U32VecVec([[0]]),
        time_idx=0,
        use_first_antenna_pair=True,
        write_cirs=write_cirs,
        write_raypaths=write_raypaths,
        db_settings=db_settings,
        insert_only_first_antenna_pair=insert_only_first_antenna_pair,
    )

    cfr_task = CFRInsertArgs(
        cfr_data=make_cfr_data(),
        selected_rus=U32Vec([0]),
        selected_ues=U32VecVec([[0]]),
        time_idx=0,
        use_first_antenna_pair=True,
        samples_per_slot=1,
        db_settings=db_settings,
    )

    ru_infos = [TXInfo()]
    ue_infos = [RXInfo()]
    for i, ru in enumerate(ru_infos):
        ru.fft_size = len(cfr_task.cfr_data[i])  # fft size equal to complex vector len

    pool = DBWorker(
        db_settings,
        write_cirs,
        write_raypaths,
        write_cfrs,
        ru_infos,
        ue_infos,
        worker_mode=worker_mode,
    )

    return ray_task, cfr_task, pool


def test_successful_ray_inserts() -> None:
    """Verify successful insertion of CIR and raypath data into the database.

    On worker processes, the mode that copies the task into a pool child;
    the default, worker threads, is covered below.
    """
    write_cirs = True
    write_raypaths = True
    write_cfrs = False
    ray_task, _, pool = setup_test_data(
        write_cirs, write_raypaths, write_cfrs, worker_mode=WORKER_MODE_PROCESS
    )
    assert pool.worker_mode == WORKER_MODE_PROCESS

    pool.submit_ray_insert(ray_task)
    results = pool.join_all()

    assert results.cirs_ret == 0
    assert results.raypaths_ret == 0
    assert results.cfrs_ret == 0

    pool.shutdown()


def test_successful_inserts_jagged_vectors() -> None:
    """Verify successful insertion of CIR, raypath, and CFR data with jagged UE vectors."""
    write_cirs = True
    write_raypaths = True
    write_cfrs = True

    db_settings = DBSettings(address=_CH_HOST, name="asim_test", port=_CH_PORT)
    assert create_database_and_tables(db_settings) == 0

    fft_size = 4
    # Jagged structure: RU0 -> [UE0, UE1, UE2], RU1 -> [UE0, UE2]
    selected_rus = U32Vec([0, 1])
    selected_ues = U32VecVec([[0, 1, 2], [0, 2]])  # Jagged: 3 UEs for RU0, 2 for RU1

    # Create raypaths for jagged structure
    # Total links: 3 + 2 = 5
    raypaths = []
    for tx_id, ue_list in [(0, [0, 1, 2]), (1, [0, 2])]:
        for rx_id in ue_list:
            rp = make_raypath()
            rp.tx_id = tx_id
            rp.rx_id = rx_id
            raypaths.append(rp)

    ray_task = RayInsertArgs(
        ray_paths=RayPathVec(raypaths),
        selected_rus=selected_rus,
        selected_ues=selected_ues,
        time_idx=0,
        use_first_antenna_pair=False,
        write_cirs=write_cirs,
        write_raypaths=write_raypaths,
        db_settings=db_settings,
        insert_only_first_antenna_pair=True,
    )

    # CFR data for jagged structure: RU0 -> [UE0, UE1, UE2], RU1 -> [UE0, UE2]
    # RU0 serves 3 UEs (12 complex values), RU1 serves 2 UEs (8 complex values)
    cfr_data = DeviceComplex2DVec(
        [
            DeviceComplexVec(
                [
                    # UE 0
                    DeviceComplex(-1.0, -2.0),
                    DeviceComplex(-3.0, -4.0),
                    DeviceComplex(-5.0, -6.0),
                    DeviceComplex(-7.0, -8.0),
                    # UE 1
                    DeviceComplex(1.0, 2.0),
                    DeviceComplex(3.0, 4.0),
                    DeviceComplex(5.0, 6.0),
                    DeviceComplex(7.0, 8.0),
                    # UE 2
                    DeviceComplex(9.0, 10.0),
                    DeviceComplex(11.0, 12.0),
                    DeviceComplex(13.0, 14.0),
                    DeviceComplex(15.0, 16.0),
                ]
            ),
            DeviceComplexVec(
                [
                    # UE 0
                    DeviceComplex(17.0, 18.0),
                    DeviceComplex(19.0, 20.0),
                    DeviceComplex(21.0, 22.0),
                    DeviceComplex(23.0, 24.0),
                    # UE 2
                    DeviceComplex(25.0, 26.0),
                    DeviceComplex(27.0, 28.0),
                    DeviceComplex(29.0, 30.0),
                    DeviceComplex(31.0, 32.0),
                ]
            ),
        ]
    )

    cfr_task = CFRInsertArgs(
        cfr_data=cfr_data,
        selected_rus=selected_rus,
        selected_ues=selected_ues,
        time_idx=0,
        use_first_antenna_pair=True,
        samples_per_slot=1,
        db_settings=db_settings,
    )

    # Setup ru_infos for 2 RUs and ue_infos for 3 UEs
    ru_infos = [TXInfo(), TXInfo()]
    for i, ru in enumerate(ru_infos):
        ru.tx_id = i
        ru.fft_size = fft_size
    ue_infos = [RXInfo(), RXInfo(), RXInfo()]
    for i, ue in enumerate(ue_infos):
        ue.rx_id = i

    pool = DBWorker(
        db_settings, write_cirs, write_raypaths, write_cfrs, ru_infos, ue_infos
    )

    pool.submit_ray_insert(ray_task)
    pool.submit_cfr_insert(cfr_task)
    results = pool.join_all()

    assert results.cirs_ret == 0
    assert results.raypaths_ret == 0
    assert results.cfrs_ret == 0

    pool.shutdown()


def test_successful_cfr_insert() -> None:
    """Verify successful insertion of CFR data into the database."""
    write_cirs = False
    write_raypaths = False
    write_cfrs = True
    _, cfr_task, pool = setup_test_data(write_cirs, write_raypaths, write_cfrs)

    pool.submit_cfr_insert(cfr_task)
    results = pool.join_all()

    assert results.cfrs_ret == 0
    pool.shutdown()


@patch("aodt.database.db_worker.insert_cirs")
def test_failed_cir_insert(mock_insert_cirs: Mock) -> None:  # type: ignore[misc]
    """Verify proper error handling when CIR insertion fails."""
    mock_insert_cirs.return_value = -1
    write_cirs = True
    write_raypaths = True
    write_cfrs = False
    ray_task, _, pool = setup_test_data(write_cirs, write_raypaths, write_cfrs)
    pool.submit_ray_insert(ray_task)

    results = pool.join_all()
    assert results.cirs_ret == -1
    pool.shutdown()


@patch("aodt.database.db_worker.insert_cfrs")
def test_failed_cfr_insert(mock_insert_cfrs: Mock) -> None:  # type: ignore[misc]
    """Verify proper error handling when CFR insertion fails."""
    mock_insert_cfrs.return_value = -1
    write_cirs = False
    write_raypaths = False
    write_cfrs = True
    _, cfr_task, pool = setup_test_data(write_cirs, write_raypaths, write_cfrs)
    pool.submit_cfr_insert(cfr_task)

    results = pool.join_all()
    assert results.cfrs_ret == -1
    pool.shutdown()


def test_check_completed_partial() -> None:
    """Verify partial task completion checking works correctly."""
    write_cirs = True
    write_raypaths = True
    write_cfrs = True
    ray_task, cfr_task, pool = setup_test_data(write_cirs, write_raypaths, write_cfrs)

    pool.submit_ray_insert(ray_task)
    pool.submit_cfr_insert(cfr_task)

    results, all_done = pool.check_completed()

    if all_done:
        assert results.cirs_ret == 0
        assert results.raypaths_ret == 0
        assert results.cfrs_ret == 0
    else:
        assert not all_done

    pool.shutdown()


def test_write_flags() -> None:
    """Verify write flags properly control task submission behavior."""
    write_cirs = False
    write_raypaths = False
    write_cfrs = False
    ray_task, cfr_task, pool = setup_test_data(write_cirs, write_raypaths, write_cfrs)

    pool.submit_ray_insert(ray_task)
    pool.submit_cfr_insert(cfr_task)

    assert len(pool.pending_futures) == 0
    pool.shutdown()


def test_multiple_tasks() -> None:
    """Verify handling of multiple concurrent tasks works correctly."""
    write_cirs = True
    write_raypaths = True
    write_cfrs = True
    ray_task, cfr_task, pool = setup_test_data(write_cirs, write_raypaths, write_cfrs)

    for _ in range(5):
        pool.submit_ray_insert(ray_task)
        pool.submit_cfr_insert(cfr_task)

    results = pool.join_all()

    assert results.cirs_ret == 0
    assert results.raypaths_ret == 0
    assert results.cfrs_ret == 0

    pool.shutdown()


def test_data_copying() -> None:
    """Verify input data is properly copied and modifications don't affect submitted tasks.

    Process mode: the task travels to the pool child as a copy.
    """
    write_cirs = True
    write_raypaths = True
    write_cfrs = True
    ray_task, _, pool = setup_test_data(
        write_cirs, write_raypaths, write_cfrs, worker_mode=WORKER_MODE_PROCESS
    )

    pool.submit_ray_insert(ray_task)

    ray_task.time_idx = 999

    results = pool.join_all()
    assert results.cirs_ret == 0

    pool.shutdown()


def test_check_completed_blocks_when_full() -> None:
    """Verify check_completed blocks when max workers are exceeded."""
    write_cirs = True
    write_raypaths = True
    write_cfrs = True
    max_workers = 2
    ray_task, _, pool = setup_test_data(write_cirs, write_raypaths, write_cfrs)
    pool.max_workers = max_workers

    # Submit more tasks than max_workers
    for _ in range(max_workers + 1):
        pool.submit_ray_insert(ray_task)

    # Verify we have exactly max_workers + 1 tasks pending
    assert len(pool.pending_futures) == max_workers + 1

    pool.check_completed()
    assert len(pool.pending_futures) <= max_workers

    pool.shutdown()


def test_resolve_worker_mode_falls_back_on_an_unknown_name() -> None:
    """Known names pass through; empty and unknown names give the default, thread."""
    assert DEFAULT_WORKER_MODE == WORKER_MODE_THREAD
    assert resolve_worker_mode(WORKER_MODE_PROCESS) == WORKER_MODE_PROCESS
    assert resolve_worker_mode(WORKER_MODE_THREAD) == WORKER_MODE_THREAD
    assert resolve_worker_mode("") == DEFAULT_WORKER_MODE
    assert resolve_worker_mode("threads") == DEFAULT_WORKER_MODE


def test_successful_ray_inserts_on_worker_threads() -> None:
    """Thread mode, the default, writes the same rows without copying the ray paths."""
    ray_task, _, pool = setup_test_data(
        write_cirs=True,
        write_raypaths=True,
        write_cfrs=False,
    )
    assert pool.worker_mode == WORKER_MODE_THREAD

    pool.submit_ray_insert(ray_task)
    results = pool.join_all()

    assert results.cirs_ret == 0
    assert results.raypaths_ret == 0
    assert results.cfrs_ret == 0

    pool.shutdown()


def test_successful_cfr_insert_on_worker_threads() -> None:
    """The CFR insert works on a worker thread too."""
    _, cfr_task, pool = setup_test_data(
        write_cirs=False,
        write_raypaths=False,
        write_cfrs=True,
        worker_mode=WORKER_MODE_THREAD,
    )

    pool.submit_cfr_insert(cfr_task)
    results = pool.join_all()

    assert results.cfrs_ret == 0

    pool.shutdown()


@patch("aodt.database.db_worker.insert_cirs")
def test_two_thread_pools_keep_their_own_nodes(  # type: ignore[misc]
    mock_insert_cirs: Mock,
) -> None:
    """A second thread-mode pool does not take the first one's node lists.

    Both pools live in one process.  The second is built with node lists of
    a different length while the first one still has work to submit; the
    insert the first one runs must still see its own one RU and one UE.
    """
    mock_insert_cirs.return_value = 0
    ray_task, _, first = setup_test_data(
        write_cirs=True,
        write_raypaths=False,
        write_cfrs=False,
        worker_mode=WORKER_MODE_THREAD,
    )
    second = DBWorker(
        ray_task.db_settings,
        True,
        False,
        False,
        [TXInfo(), TXInfo()],
        [RXInfo(), RXInfo(), RXInfo()],
        worker_mode=WORKER_MODE_THREAD,
    )

    first.submit_ray_insert(ray_task)
    assert first.join_all().cirs_ret == 0
    first.shutdown()
    second.shutdown()

    mock_insert_cirs.assert_called_once()
    ru_vec, ue_vec = mock_insert_cirs.call_args.args[2:4]
    assert (len(ru_vec), len(ue_vec)) == (1, 1)


def _finished_future(result: InsertResult) -> "Future[InsertResult]":
    """Make a future that is already done, as the insert pool leaves it."""
    future: "Future[InsertResult]" = Future()
    future.set_result(result)
    return future


def test_check_completed_reports_a_failure_from_the_back_pressure_wait() -> None:
    """An insert that fails while the pool is saturated reaches the caller.

    No database is needed: the futures are built by hand, so the pool never
    runs a task.
    """
    pool = DBWorker(
        DBSettings(address=_CH_HOST, name="asim_test", port=_CH_PORT),
        write_cirs=True,
        write_raypaths=True,
        write_cfrs=False,
        ru_infos=[TXInfo()],
        ue_infos=[RXInfo()],
        max_workers=1,
        worker_mode=WORKER_MODE_THREAD,
    )

    # One worker, three tasks: check_completed has to wait for a free worker,
    # and the two finished tasks are consumed inside that wait.
    failed = _finished_future(InsertResult(cirs_ret=-1))
    written = _finished_future(InsertResult())
    running: "Future[InsertResult]" = Future()
    pool.pending_futures = [failed, written, running]
    pool.timestep_futures = {7: [failed], 8: [written], 9: [running]}

    results, all_done = pool.check_completed()

    # Only the unfinished task is left, so the failure came from the wait.
    assert pool.pending_futures == [running]
    assert not all_done
    assert results.cirs_ret == -1
    assert results.raypaths_ret == 0
    assert results.cfrs_ret == 0

    # The step whose insert failed is not reported as written; the one that
    # succeeded is, exactly as before.
    assert 7 not in pool.get_db_completed_timesteps()
    assert 8 in pool.get_db_completed_timesteps()
    assert 9 not in pool.get_db_completed_timesteps()

    running.cancel()
    pool.shutdown()


def _pool_without_database() -> DBWorker:
    """Make a thread-mode pool for futures built by hand; it runs no task."""
    return DBWorker(
        DBSettings(address=_CH_HOST, name="asim_test", port=_CH_PORT),
        write_cirs=True,
        write_raypaths=True,
        write_cfrs=True,
        ru_infos=[TXInfo()],
        ue_infos=[RXInfo()],
        worker_mode=WORKER_MODE_THREAD,
    )


def test_a_step_with_a_failed_insert_is_retired_as_failed() -> None:
    """A step leaves the tracking once its inserts are done, failed or not.

    Step 3 has one failed and one successful insert: it is recorded as
    failed, not as written, and neither it nor its failed future is kept.
    Step 4 has only successful inserts and is recorded as written, as before.
    """
    pool = _pool_without_database()
    failed = _finished_future(InsertResult(raypaths_ret=-1))
    written = _finished_future(InsertResult())
    other = _finished_future(InsertResult())
    pool.pending_futures = [failed, written, other]
    pool.timestep_futures = {3: [failed, written], 4: [other]}

    results, all_done = pool.check_completed()

    # The caller still sees the failure.
    assert all_done
    assert results.raypaths_ret == -1
    assert not pool.timestep_futures
    assert pool.get_db_failed_timesteps() == {3}
    assert pool.get_db_completed_timesteps() == {4}
    assert not pool.failed_futures

    pool.shutdown()


def test_a_failed_insert_shared_by_a_slot_fails_every_step_it_covers() -> None:
    """A failed CFR insert fails every step of its slot, the late ones too.

    Steps 10 and 11 share the failed CFR insert, and step 11 still waits for
    its ray insert when step 10 is retired.  The failed future is kept until
    step 11 is retired as well, so step 11 is not reported as written.
    """
    pool = _pool_without_database()
    cfr = _finished_future(InsertResult(cfrs_ret=-1))
    ray_10 = _finished_future(InsertResult())
    ray_11: "Future[InsertResult]" = Future()
    pool.pending_futures = [ray_10, ray_11, cfr]
    pool.timestep_futures = {10: [ray_10, cfr], 11: [ray_11, cfr]}

    pool.check_completed()

    assert pool.get_db_failed_timesteps() == {10}
    assert list(pool.timestep_futures) == [11]
    assert pool.failed_futures == {cfr}

    ray_11.set_result(InsertResult())
    pool.join_all()

    assert pool.get_db_failed_timesteps() == {10, 11}
    assert not pool.get_db_completed_timesteps()
    assert not pool.timestep_futures
    assert not pool.failed_futures

    pool.shutdown()


def test_raypath_rows_follow_the_option_only_in_slow_mode() -> None:
    """Slow mode: "first" selects element pair (0, 0), anything else every pair.

    Fast mode: the centre records only, whatever the option says.
    """
    first, full = OptInTablesOptions(raypaths="first"), OptInTablesOptions("full")
    assert raypath_rows_for(False, first) == (True, False)
    assert raypath_rows_for(False, full) == (False, False)
    assert raypath_rows_for(True, first) == (False, True)
    assert raypath_rows_for(True, full) == (False, True)


@patch("aodt.database.db_worker.insert_raypaths")
def test_ray_insert_passes_the_centre_selection_to_the_insert(  # type: ignore[misc]
    mock_insert_raypaths: Mock,
) -> None:
    """The task's centre-records flag reaches insert_raypaths; it defaults to off."""
    mock_insert_raypaths.return_value = 0
    ray_task, _, pool = setup_test_data(False, True, False)
    assert ray_task.insert_only_centre_records is False
    ray_task.insert_only_centre_records = True
    pool.submit_ray_insert(ray_task)
    assert pool.join_all().raypaths_ret == 0
    pool.shutdown()
    mock_insert_raypaths.assert_called_once()
    assert mock_insert_raypaths.call_args.args[3:] == (True, True)

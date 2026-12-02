# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The transmit power step of the simulation handler.

The solver returns a unit-power channel; the handler applies each RU's
transmit power to the outputs of every solver call, exactly once, right after
the call and before any consumer (CFR copy, database submit) reads them.
"""

from types import SimpleNamespace
from typing import List, Tuple
from unittest.mock import Mock, patch

import numpy as np
import pytest

from aodt.emsolver import CIRResultVec, RTConfig, TXInfo  # type: ignore[attr-defined]
from aodt.sim.sim_handler import (
    StepTimers,
    _run_time_step_em,
    tx_power_amplitude_factors,
)
from aodt.utils import Float3, Float3Vec, IPtrVec  # type: ignore[attr-defined]


def _tx(tx_id: int, power_w: float, n_el: int, dual: bool) -> TXInfo:
    """Build a TXInfo carrying only what the power step reads."""
    tx = TXInfo()
    tx.tx_id = tx_id
    tx.radiated_power_w = power_w
    tx.dual_polarized_antenna = dual
    tx.loc_antenna = Float3Vec([Float3(float(i), 0.0, 0.0) for i in range(n_el)])
    return tx


def _expected_factor(power_w: float, n_el: int, n_pol: int) -> float:
    """sqrt(P / elements / polarizations) in float32, the kernels' old arithmetic."""
    per_port = np.float32(power_w) / np.float32(n_el) / np.float32(n_pol)
    return float(np.sqrt(np.float32(per_port)))


def test_tx_power_amplitude_factors_follow_the_ru_record() -> None:
    """One factor per selected RU, from its own power, elements and polarizations."""
    rus = [_tx(10, 159.6, 4, True), _tx(11, 20.0, 1, False), _tx(12, 1.0, 2, True)]
    cfg = RTConfig()
    cfg.use_only_first_antenna_pair = False
    got = tx_power_amplitude_factors(rus, [np.uint32(2), np.uint32(0)], cfg)
    assert got == [_expected_factor(1.0, 2, 2), _expected_factor(159.6, 4, 2)]
    # 43 dBm per port on a 2x2 dual-polarized panel: the per-port amplitude.
    assert got[1] == pytest.approx(np.sqrt(10.0**1.3 * 8 / 8), rel=1e-3)


def test_tx_power_amplitude_factors_count_one_element_on_the_first_pair() -> None:
    """A call on the first antenna pair runs one element: P / 1 / polarizations."""
    cfg = RTConfig()
    cfg.use_only_first_antenna_pair = True
    got = tx_power_amplitude_factors([_tx(1, 16.0, 8, True)], [np.uint32(0)], cfg)
    assert got == [_expected_factor(16.0, 1, 2)]


# (fast mode, symbol in slot, symbols per slot, write CFR, write CIR)
MODES: List[Tuple[bool, int, int, bool, bool]] = [
    (False, 0, 1, False, False),  # slow, no device buffers
    (False, 0, 1, True, False),  # slow, CFR on (allocate + run)
    (False, 0, 1, True, True),  # slow, CFR and CIR buffers
    (True, 0, 14, False, False),  # fast cold, no device buffers
    (True, 0, 14, True, False),  # fast cold, CFR on (allocate + run)
    (True, 5, 14, False, False),  # fast warm, no device buffers
    (True, 5, 14, True, False),  # fast warm, CFR on (buffers already held)
    (True, 13, 14, True, True),  # fast warm, last symbol: CFR copy + free
]


def _context(fast: bool, sps: int, write_cfr: bool, write_cir: bool) -> SimpleNamespace:
    """Build a play context with a mock solver, two RUs and their UE lists."""
    cfg = RTConfig()
    cfg.fast_mode = fast
    cfg.write_cfr_results = write_cfr
    cfg.write_cir_results = write_cir
    cfg.use_only_first_antenna_pair = False
    rus = [_tx(1, 20.0, 4, True), _tx(2, 0.5, 2, False)]
    solver = Mock()
    solver.allocate_device_mem_for_results.return_value = 0
    solver.run_em_solver.return_value = 0
    solver.copy_results_from_device_to_host.return_value = 1
    solver.deallocate_device_mem_for_results.return_value = 0
    return SimpleNamespace(
        ssr=SimpleNamespace(ru_infos=rus, rt_config=cfg, geometry_info=Mock()),
        antenna_info=Mock(),
        progress=SimpleNamespace(tp=SimpleNamespace(samples_per_slot=sps, time_idx=3)),
        runtime=SimpleNamespace(
            solver=solver,
            stream=SimpleNamespace(ptr=4242),
            selected_rus=[np.uint32(0), np.uint32(1)],
            selected_ues=[[np.uint32(0)], [np.uint32(0)]],
            d_cfrs=IPtrVec([0, 0]),
            d_tau_mins=IPtrVec([0, 0]),
            d_cir_results=CIRResultVec([]),
        ),
        db=SimpleNamespace(
            db_worker=Mock(),
            write_cfrs=True,
            write_cirs=True,
            write_raypaths=True,
            opt_in_tables_options=Mock(),
        ),
    )


@pytest.mark.parametrize(("fast", "symbol", "sps", "write_cfr", "write_cir"), MODES)
def test_every_solver_call_gets_the_power_step_once_before_any_consumer(
    fast: bool, symbol: int, sps: int, write_cfr: bool, write_cir: bool
) -> None:
    """Apply the power step once per solver call, before every consumer.

    Slow, fast cold and fast warm symbols, CFR on and off, device buffers on
    and off: one apply_tx_power per solver call, with each RU's factor, the
    call's symbol and stream, and the call's ray paths, before the CFR copy and
    the database submit.
    """
    ctx = _context(fast, sps, write_cfr, write_cir)
    order = Mock()
    step = Mock(return_value=7)
    submit = Mock(return_value=0)
    order.attach_mock(ctx.runtime.solver.run_em_solver, "run_em_solver")
    order.attach_mock(step, "apply_tx_power")
    order.attach_mock(ctx.runtime.solver.copy_results_from_device_to_host, "cfr_copy")
    order.attach_mock(submit, "db_submit")
    with patch("aodt.sim.sim_handler.apply_tx_power", step), patch(
        "aodt.sim.sim_handler.write_em_results_to_db", submit
    ):
        ret = _run_time_step_em(
            ctx=ctx,  # type: ignore[arg-type]
            ue_info_at_curr_time=[],
            symbol_in_slot=symbol,
            timers=StepTimers(),
        )
    assert ret == 0
    assert ctx.runtime.solver.run_em_solver.call_count == 1
    assert step.call_count == 1

    args = step.call_args.args
    run_args = ctx.runtime.solver.run_em_solver.call_args.args
    # tx_info, rx_info, tx_indices, rx_indices, rt_cfg are the call's own.
    assert args[0] is run_args[1] and args[1] is run_args[2]
    assert args[2] is run_args[5] and args[3] is run_args[6]
    assert args[4] is ctx.ssr.rt_config
    assert (args[5], args[6]) == (symbol, sps)
    assert list(args[7]) == [_expected_factor(20.0, 4, 2), _expected_factor(0.5, 2, 1)]
    assert args[8] is run_args[10]  # the call's ray paths
    assert args[9] is ctx.runtime.d_cfrs
    assert args[10] is ctx.runtime.d_cir_results
    assert args[11] == 4242

    names = [c[0] for c in order.mock_calls]
    assert names.index("run_em_solver") < names.index("apply_tx_power")
    assert names.index("apply_tx_power") < names.index("db_submit")
    if "cfr_copy" in names:
        assert names.index("apply_tx_power") < names.index("cfr_copy")
    uses_buffers = write_cfr or write_cir
    allocated = ctx.runtime.solver.allocate_device_mem_for_results.call_count
    assert allocated == (1 if symbol == 0 and uses_buffers else 0)


def test_a_refused_power_step_stops_the_step_before_the_database() -> None:
    """A refusal of the library (-1) fails the time step; nothing is submitted."""
    ctx = _context(False, 1, False, False)
    submit = Mock(return_value=0)
    with patch("aodt.sim.sim_handler.apply_tx_power", Mock(return_value=-1)), patch(
        "aodt.sim.sim_handler.write_em_results_to_db", submit
    ):
        ret = _run_time_step_em(
            ctx=ctx,  # type: ignore[arg-type]
            ue_info_at_curr_time=[],
            symbol_in_slot=0,
            timers=StepTimers(),
        )
    assert ret == -1
    submit.assert_not_called()

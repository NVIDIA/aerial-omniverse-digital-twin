# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scatterer sample selection must match the normal simulation pose conversion."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from mobility_model.adapters.aodt import _to_scatterer
from mobility_model.model import Batch, MobilityScatterer
from aodt.mobility import ScattererVec  # type: ignore[attr-defined]
from aodt.sim.scatterer_reader import update_scatterer_info
from aodt.calibration.adapters import scatterers
from aodt.calibration.adapters.scatterers import car_grid_error, scatterer_steps

if TYPE_CHECKING:
    from aodt.dt_server.simulation_objects_container import SimulationObjectsContainer


def _cars() -> ScattererVec:
    samples = np.zeros((3, 10))
    samples[:, 0] = [0.0, 0.1, 0.2]
    samples[:, 1] = [100.0, 120.0, 140.0]
    samples[:, 6] = [0.0, 45.0, 90.0]
    samples[:, 7] = 200.0
    return ScattererVec(
        [
            _to_scatterer(
                MobilityScatterer(
                    scatterer_id=7,
                    batches=[Batch(samples=samples), Batch(samples=samples + 1)],
                )
            )
        ]
    )


def test_pose_selection_spans_batches_and_keeps_simulation_conventions() -> None:
    """Preserve native poses when selecting across mobility batches."""
    cars = _cars()
    steps = scatterer_steps(cars, [1, 3, 5], 0.01)
    assert len(steps) == 3
    for raw_index, step in zip([1, 3, 5], steps, strict=True):
        expected, status = update_scatterer_info(raw_index, cars, 0.01)
        assert status == 0
        assert len(step) == len(expected) == 1
        assert step[0].id == 7
        assert step[0].mesh_ind == expected[0].mesh_ind
        np.testing.assert_array_equal(step[0].transform.m, expected[0].transform.m)
        assert step[0] == expected[0]
    assert not np.array_equal(steps[0][0].transform.m, steps[1][0].transform.m)


@pytest.mark.parametrize("indices", [[-1], [6]])
def test_missing_sample_rejected(indices: list[int]) -> None:
    """Reject indices outside the available mobility samples."""
    with pytest.raises(ValueError, match="unavailable"):
        scatterer_steps(_cars(), indices, 0.01)


def test_duplicate_ids_rejected() -> None:
    """Reject ambiguous actor identities."""
    cars = _cars()
    cars.append(cars[0])
    with pytest.raises(ValueError, match="duplicate"):
        scatterer_steps(cars, [0], 0.01)


def test_empty_scene_needs_no_timeline() -> None:
    """Allow an empty scatterer scene without generating poses."""
    assert scatterer_steps([], [0, 1], 0.01) == []


@pytest.mark.parametrize(
    "duration,interval,cars_on,window,error",
    [
        (
            0.9,
            0.1,
            True,
            range(0, 60),
            "gives 10 samples, last timeline index 59 needs 60",
        ),
        (60.0, 1.0, True, range(0, 60), ""),
        (0.9, 0.1, False, range(0, 60), ""),
        # step 2 over 0..10 samples index 10 at most: 11 samples are enough.
        (1.0, 0.1, True, range(0, 12, 2), ""),
    ],
)
def test_car_grid_must_cover_the_window(
    monkeypatch: pytest.MonkeyPatch,
    duration: float,
    interval: float,
    cars_on: bool,
    window: range,
    error: str,
) -> None:
    """A car grid shorter than the window stops the run; cars off are never checked."""
    scenario = SimpleNamespace(um_enable_urban_mobility=cars_on, um_num_vehicles=10)
    monkeypatch.setattr(scatterers, "_submitted_scenario", lambda _: scenario)
    mcfg = SimpleNamespace(slot_symbol_mode=False, duration=duration, interval=interval)
    soc = SimpleNamespace(
        start_sim_result=SimpleNamespace(
            mobility_config=mcfg, geometry_info=SimpleNamespace(scatterer_mesh=[1])
        ),
        sim_cfg_submitted=object(),
    )
    message = car_grid_error(cast("SimulationObjectsContainer", soc), window)
    if error:
        assert message.startswith("[CAR_GRID] cars need one sample per timeline step")
        assert error in message
    else:
        assert message == ""
